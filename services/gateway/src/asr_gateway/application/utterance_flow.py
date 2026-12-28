"""Own one turn's asynchronous allocation, writes, results and physical cleanup.

Buffering continues while allocation awaits. One accepted assignment stays fixed
for the turn. Hold final until all writes and response EOF/OK succeed; publish
one terminal outcome and keep in-flight PCM charged through actual write exit.
"""

import asyncio
import logging
from collections.abc import Callable
from time import perf_counter

from asr_contracts.allocation_diagnostics import AllocationTrace

from asr_gateway.application.audio_buffer import AudioSpan
from asr_gateway.application.audio_forwarding import WorkerAudioBuffer
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.allocation_budget import AllocationBudget
from asr_gateway.domain.errors import GatewayOverloaded, WorkerFailure
from asr_gateway.domain.protocol import SessionError
from asr_gateway.domain.session import AudioFormat
from asr_gateway.domain.utterance import Utterance, UtteranceState
from asr_gateway.ports.allocation import AcceptedUtterance, UtteranceAllocator
from asr_gateway.ports.session_pipeline import EventSink

logger = logging.getLogger(__name__)


class UtteranceFlow:
    # The manager owns acoustic boundaries; this flow owns one bounded worker-call lifetime.
    def __init__(
        self,
        model: Utterance,
        initial: AudioSpan,
        settings: GatewaySettings,
        allocator: UtteranceAllocator,
        emit: EventSink,
        clock: Callable[[], float],
        terminal: Callable[["UtteranceFlow"], None],
        retired: Callable[["UtteranceFlow"], None],
        fatal: Callable[[BaseException], None],
        can_handoff: Callable[["UtteranceFlow"], bool],
        *,
        onset_ns: int | None = None,
        allocation_clock: Callable[[], float] = perf_counter,
    ) -> None:
        self.model, self.settings, self.allocator = model, settings, allocator
        self.profiler = initial.account.budget.profiler
        self._onset_ns = self.profiler.now() if onset_ns is None else onset_ns
        self._accepted_ns = self._endpoint_ns = self._partial_received_ns = 0
        self._boundary_reason = "session_end"
        self._preroll_end = initial.sample_range.end
        self._flush_end = initial.sample_range.end
        self._preroll_flushed = self._buffered_flushed = self._partial_seen = False
        self.emit, self.clock = emit, clock
        self._terminal, self._retired, self._fatal = terminal, retired, fatal
        self._can_handoff = can_handoff
        self.buffer = WorkerAudioBuffer(initial.account, initial.sample_range.start)
        self.buffer.append(initial)
        self.start_sample, self.end_sample = initial.sample_range.start, initial.sample_range.end
        self.started_at = self.last_audio_at = clock()
        self.allocation_budget = AllocationBudget.start(
            settings.allocation_timeout_ms / 1000, allocation_clock
        )
        self._allocation_trace = (
            AllocationTrace(model.utterance_id) if settings.allocation_diagnostics else None
        )
        if self._allocation_trace is not None:
            self._allocation_trace.details["session_id"] = model.session_id
            self._allocation_trace.details["overall_deadline"] = self.allocation_budget.deadline
            self._allocation_trace.mark("utterance_created")
        self.sealed_at: float | None = None
        self.assignment: AcceptedUtterance | None = None
        self.task: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()
        self._finish_started = self._did_retire = False
        self.written = self.result_sequence = 0
        self._profile("utterance_created")

    # Correlate process-local stage records without adding metadata to worker/client messages.
    def _profile(
        self,
        event: str,
        *,
        at_ns: int | None = None,
        stage: str | None = None,
        started_ns: int | None = None,
        **fields: str | int | float | bool | None,
    ) -> None:
        if self.profiler.enabled:
            self.profiler.record(
                event,
                at_ns=at_ns,
                stage=stage,
                started_ns=started_ns,
                session_id=self.model.session_id,
                utterance_id=self.model.utterance_id,
                context=fields,
            )

    # Set domain state before scheduling allocation; no audio is sent by this synchronous start.
    def start(self) -> None:
        self.model.start_allocating()
        if self._allocation_trace is not None:
            self._allocation_trace.mark("flow_scheduled")
        self.task = asyncio.create_task(self._run(), name="gateway-utterance-flow")
        self.task.add_done_callback(self._observe)

    # Retain exact continuation without waiting for acceptance or worker progress.
    def append(self, span: AudioSpan) -> None:
        self.buffer.append(span)
        self.end_sample = span.sample_range.end
        self._wake.set()

    # Preserve finish intent before acceptance; wake the writer after endpoint PCM is owned.
    def seal(self, *, reason: str = "session_end") -> None:
        if self.sealed_at is None:
            self.model.request_finish()
            self.sealed_at = self.clock()
            self._endpoint_ns = self.profiler.now()
            self._boundary_reason = reason
            self._profile(
                "endpoint_detected" if reason == "vad" else "utterance_input_sealed",
                at_ns=self._endpoint_ns,
                sample_end=self.end_sample,
                boundary_reason=reason,
            )
            self.buffer.seal(self.end_sample)
            self._wake.set()

    # Mark failure before cancelling I/O; independent in-flight packet leases remain live.
    def fail(self, error: WorkerFailure) -> None:
        if self.model.state.is_terminal:
            return
        self._end_allocation_trace(error.code, str(error))
        self._profile("utterance_failed", error_code=error.code)
        if error.code == "CANCELLED":
            self.model.cancel()
        else:
            self.model.fail()
        self.buffer.close()
        try:
            if self.assignment is not None:
                self.assignment.call.cancel()
            self._terminal(self)
            self.emit(
                {
                    "type": "error",
                    "scope": "utterance",
                    "session_id": self.model.session_id,
                    "utterance_id": self.model.utterance_id,
                    "code": error.code,
                    "message": str(error),
                    "retryable": error.retryable,
                }
            )
        finally:
            self._wake.set()
            if self.task is not None and self.task is not asyncio.current_task():
                self.task.cancel()

    # Supervise one writer/reader pair; stale allocation cannot revive a failed or cancelled turn.
    async def _run(self) -> None:
        children: list[asyncio.Task] = []
        try:
            if self._allocation_trace is not None:
                self._allocation_trace.mark("flow_started")
            allocation_ns = self.profiler.now()
            self._profile("allocation_started", at_ns=allocation_ns)
            if self.allocation_budget.expired():
                raise TimeoutError("allocation deadline exceeded")
            # The manager watchdog owns overall expiry, even for a stalled allocator.
            # Do not install an independent unchecked asyncio timeout on this budget.
            assigned = await self.allocator.allocate(
                self.model.utterance_id,
                AudioFormat(),
                budget=self.allocation_budget,
                rpc_timeout_seconds=self.settings.max_utterance_seconds
                + self.settings.finalization_seconds
                + self.settings.allocation_timeout_ms / 1000,
            )
            self.assignment = assigned
            if self._allocation_trace is not None:
                self._allocation_trace.mark("allocator_returned")
                self._allocation_trace.attempt_id = assigned.attempt_id
                self._allocation_trace.worker_instance_id = assigned.endpoint.instance_id
            if self.model.state.is_terminal:
                assigned.call.cancel()
                return
            if not self._can_handoff(self):
                raise WorkerFailure("CANCELLED", "session no longer owns allocation")
            if assigned.utterance_id != self.model.utterance_id or not assigned.attempt_id:
                raise WorkerFailure("FAILED_PRECONDITION", "unrelated worker assignment")
            handoff_at = self.allocation_budget.clock()
            if handoff_at >= self.allocation_budget.deadline:
                raise TimeoutError("allocation deadline exceeded")
            self.model.accept()
            self._end_allocation_trace("accepted", at=handoff_at)
            self._accepted_ns = self.profiler.now()
            self._flush_end = self.end_sample
            self._profile(
                "assignment_accepted",
                at_ns=self._accepted_ns,
                stage="allocation",
                started_ns=allocation_ns,
                attempt_id=assigned.attempt_id,
                worker_instance_id=assigned.endpoint.instance_id,
                sample_start=self.start_sample,
                sample_end=self._flush_end,
            )
            logger.info(
                "worker assignment accepted",
                extra={
                    "event": "utterance_accepted",
                    "session_id": self.model.session_id,
                    "utterance_id": self.model.utterance_id,
                    "attempt_id": assigned.attempt_id,
                    "worker_instance_id": assigned.endpoint.instance_id,
                    "state": str(self.model.state),
                    "finish_pending": self.model.finish_pending,
                },
            )
            writer = asyncio.create_task(self._write(), name="gateway-worker-writer")
            reader = asyncio.create_task(self._read(), name="gateway-worker-reader")
            children = [writer, reader]
            _, final = await asyncio.gather(writer, reader)
            if not self.model.state.is_terminal:
                if (
                    self.sealed_at is None
                    or self.clock() >= self.sealed_at + self.settings.finalization_seconds
                ):
                    raise TimeoutError("finalization deadline exceeded")
                self.model.complete()
                self._terminal(self)
                self._transcript("final", final)
        except asyncio.CancelledError:
            self.fail(WorkerFailure("CANCELLED", "utterance cancelled"))
        except SessionError as exc:
            self._fatal(exc)
            self.fail(WorkerFailure("CANCELLED", "session output failed"))
        except WorkerFailure as exc:
            self.fail(exc)
        except GatewayOverloaded:
            self.fail(
                WorkerFailure(
                    "RESOURCE_EXHAUSTED", "utterance PCM capacity exceeded", retryable=True
                )
            )
        except TimeoutError:
            self.fail(
                WorkerFailure(
                    "DEADLINE_EXCEEDED",
                    "utterance allocation/write/finalization deadline exceeded",
                    retryable=True,
                )
            )
        except Exception:
            logger.exception(
                "utterance flow failed",
                extra={
                    "event": "utterance_flow_failed",
                    "session_id": self.model.session_id,
                    "utterance_id": self.model.utterance_id,
                },
            )
            self.fail(WorkerFailure("INTERNAL", "worker recognition failed"))
        finally:
            if self.assignment is not None and self.model.state is not UtteranceState.COMPLETED:
                self.assignment.call.cancel()
            for child in children:
                child.cancel()
            await asyncio.gather(*children, return_exceptions=True)
            self._retire()

    # Record the entire budget, including turns that never selected an eligible worker.
    def _end_allocation_trace(
        self, outcome: str, reason: str = "", *, at: float | None = None
    ) -> None:
        trace, self._allocation_trace = self._allocation_trace, None
        if trace is not None:
            now = self.allocation_budget.clock() if at is None else at
            trace.details["policy_decision_at"] = now
            trace.details["overall_remaining_ms"] = (self.allocation_budget.deadline - now) * 1000
            trace.mark("flow_decision")
            trace.emit(logger, "allocation_gateway_flow", outcome=outcome, reason=reason)

    # Packetize already available PCM up to the worker cap, independently of client framing.
    # Charge each packet through the complete write; Finish uses the actual successful write count.
    async def _write(self) -> None:
        assert self.assignment is not None
        while not self.model.state.is_terminal:
            while True:
                with self.profiler.loop_diagnostics.measure("WorkerAudioBuffer.pop_packet"):
                    packet = self.buffer.pop_packet(self.settings.worker_packet_max_samples)
                if packet is None:
                    break
                try:
                    send_ns = self.profiler.now()
                    position = packet.raw.sample_range
                    self._profile(
                        "audio_write_started",
                        at_ns=send_ns,
                        stage="audio_queue",
                        started_ns=packet.enqueued_ns,
                        sequence=self.written,
                        sample_start=position.start,
                        sample_end=position.end,
                        queue_samples=self.buffer.buffered_end - position.start,
                    )
                    if self.written == 0:
                        self._profile(
                            "first_audio_forwarding",
                            at_ns=send_ns,
                            sample_start=position.start,
                            sample_end=position.end,
                        )
                    async with asyncio.timeout(self.settings.worker_write_seconds):
                        await self.assignment.call.send_audio(self.written, packet.pcm)
                    sent_ns = self.profiler.now()
                    self._profile(
                        "audio_write_completed",
                        at_ns=sent_ns,
                        stage="audio_write",
                        started_ns=send_ns,
                        sequence=self.written,
                        sample_start=position.start,
                        sample_end=position.end,
                    )
                    if not self._preroll_flushed and position.end >= self._preroll_end:
                        self._preroll_flushed = True
                        self._profile(
                            "preroll_flush_completed",
                            at_ns=sent_ns,
                            stage="preroll_flush",
                            started_ns=self._accepted_ns,
                            sample_end=self._preroll_end,
                        )
                    if not self._buffered_flushed and position.end >= self._flush_end:
                        self._buffered_flushed = True
                        self._profile(
                            "buffered_flush_completed",
                            at_ns=sent_ns,
                            stage="buffered_flush",
                            started_ns=self._accepted_ns,
                            sample_end=self._flush_end,
                        )
                    if self.model.state.is_terminal:
                        return
                    logger.debug(
                        "utterance audio written",
                        extra={
                            "event": "utterance_audio_written",
                            "session_id": self.model.session_id,
                            "utterance_id": self.model.utterance_id,
                            "sequence": self.written,
                            "sample_start": packet.raw.sample_range.start,
                            "sample_end": packet.raw.sample_range.end,
                        },
                    )
                    self.written += 1
                finally:
                    with self.profiler.loop_diagnostics.measure("WorkerPacket.close"):
                        packet.close()
            if self.sealed_at is not None:
                self._finish_started = True
                async with asyncio.timeout(self.settings.worker_write_seconds):
                    await self.assignment.call.finish(self.written)
                return
            self._wake.clear()
            await self._wake.wait()

    # Validate identity/order and hold final text until successful iterator termination (RPC OK).
    async def _read(self) -> str:
        assigned = self.assignment
        assert assigned is not None
        final: str | None = None
        async for event in assigned.events:
            if self.model.state.is_terminal or self.assignment is not assigned:
                return ""
            if (
                event.utterance_id != self.model.utterance_id
                or event.kind == "accepted"
                or final is not None
            ):
                raise WorkerFailure(
                    "FAILED_PRECONDITION", "invalid worker response order or identity"
                )
            if event.kind == "partial":
                self._partial_received_ns = self.profiler.now()
                self._profile(
                    "partial_received",
                    at_ns=self._partial_received_ns,
                    result_sequence=self.result_sequence,
                )
                self._transcript("partial", event.text)
            elif event.kind == "final":
                if not self._finish_started:
                    raise WorkerFailure("FAILED_PRECONDITION", "worker finalized before Finish")
                final = event.text
            else:
                raise WorkerFailure("FAILED_PRECONDITION", "unknown worker response")
        if final is None or not self._finish_started:
            raise WorkerFailure(
                "FAILED_PRECONDITION", "worker ended without Finish and final success"
            )
        return final

    # Assign client transcript counters locally; the worker wire protocol has no result_sequence.
    def _transcript(self, kind: str, text: str) -> None:
        self.emit(
            {
                "type": kind,
                "session_id": self.model.session_id,
                "utterance_id": self.model.utterance_id,
                "result_sequence": self.result_sequence,
                "text": text,
            }
        )
        if kind == "partial":
            self._profile(
                "partial_forwarded",
                stage="partial_relay",
                started_ns=self._partial_received_ns,
                result_sequence=self.result_sequence,
            )
            if not self._partial_seen:
                self._partial_seen = True
                self._profile(
                    "first_partial_forwarded",
                    stage="onset_to_partial",
                    started_ns=self._onset_ns,
                    result_sequence=self.result_sequence,
                )
        elif kind == "final":
            self._profile(
                "final_forwarded",
                stage="endpoint_to_final" if self._boundary_reason == "vad" else "sealed_to_final",
                started_ns=self._endpoint_ns,
                result_sequence=self.result_sequence,
            )
        self.result_sequence += 1

    # Retire exactly once, including cancellation before the task gets its first event-loop turn.
    def _retire(self) -> None:
        if not self._did_retire:
            self._did_retire = True
            self.buffer.close()
            self._retired(self)

    # Surface undeliverable events/cleanup failures instead of leaving unobserved background tasks.
    def _observe(self, task: asyncio.Task[None]) -> None:
        try:
            if task.cancelled():
                self.fail(WorkerFailure("CANCELLED", "utterance cancelled"))
            elif (error := task.exception()) is not None:
                self._fatal(error)
        except BaseException as exc:
            self._fatal(exc)
        finally:
            self._retire()
