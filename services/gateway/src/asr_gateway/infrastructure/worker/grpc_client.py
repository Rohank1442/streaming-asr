"""Translate gateway worker ports to protobuf messages on independent grpc.aio RPCs.

One lock serializes Allocate/audio/Finish writes; one iterator reads concurrently.
Acceptance enables PCM writes. Finish half-closes input; only final plus OK/EOF
completes the iterator successfully. G5 assigns result_sequence and withholds
client final until that success. No retry, selection or discovery policy lives here.
"""

import asyncio
import logging
import math
import re
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from time import monotonic

import grpc
from asr_contracts.allocation_diagnostics import current_allocation
from asr_contracts.v1 import recognition_pb2 as pb
from asr_contracts.v1.rpc import recognition_rpc, worker_status_rpc

from asr_gateway.domain.errors import InvalidTransition, WorkerFailure
from asr_gateway.domain.session import AudioFormat
from asr_gateway.domain.worker_snapshot import WorkerEndpoint, WorkerSnapshot, WorkerState
from asr_gateway.infrastructure.worker.channels import WorkerChannelPool
from asr_gateway.metrics import GatewayMetrics
from asr_gateway.ports.worker_client import WorkerEvent
from asr_gateway.profiling import LatencyProfiler

logger = logging.getLogger(__name__)
_STATES = {
    pb.WORKER_LIFECYCLE_STATE_STARTING: WorkerState.STARTING,
    pb.WORKER_LIFECYCLE_STATE_READY: WorkerState.READY,
    pb.WORKER_LIFECYCLE_STATE_DRAINING: WorkerState.DRAINING,
    pb.WORKER_LIFECYCLE_STATE_STOPPED: WorkerState.STOPPED,
    pb.WORKER_LIFECYCLE_STATE_FAILED: WorkerState.FAILED,
}


# Preserve public gRPC codes without exposing server details or native stack traces.
def rpc_failure(code: grpc.StatusCode) -> WorkerFailure:
    return WorkerFailure(
        code.name,
        f"worker RPC failed ({code.name})",
        retryable=code
        in (
            grpc.StatusCode.UNAVAILABLE,
            grpc.StatusCode.RESOURCE_EXHAUSTED,
            grpc.StatusCode.DEADLINE_EXCEEDED,
        ),
    )


# Require a finite whole-call deadline, including allocation and finalization.
def validate_timeout(seconds: float) -> None:
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("worker RPC timeout must be finite and positive")


# Convert transport errors while preserving cancellation of the caller's own task.
@asynccontextmanager
async def rpc_errors(call: grpc.aio.Call) -> AsyncIterator[None]:
    try:
        yield
    except asyncio.CancelledError:
        task = asyncio.current_task()
        if task is not None and task.cancelling():
            call.cancel()
            raise
        raise rpc_failure(grpc.StatusCode.CANCELLED) from None
    except grpc.aio.AioRpcError as exc:
        raise rpc_failure(exc.code()) from None
    except asyncio.InvalidStateError:
        code = await call.code()
        raise rpc_failure(
            code if code != grpc.StatusCode.OK else grpc.StatusCode.FAILED_PRECONDITION
        ) from None


class GrpcUtteranceCall:
    # Own per-utterance protocol state; the pool owns the shared underlying channel.
    def __init__(
        self,
        call: grpc.aio.StreamStreamCall,
        utterance_id: str,
        endpoint: WorkerEndpoint,
        metrics: GatewayMetrics | None = None,
        profiler: LatencyProfiler | None = None,
    ) -> None:
        self._call, self.utterance_id, self.endpoint = call, utterance_id, endpoint
        self.profiler = profiler if profiler is not None else LatencyProfiler()
        self._acceptance_ns = 0
        self._writes = asyncio.Lock()
        self._accepted = self._finishing = self._cancelled = self._reading = False
        self._complete = False
        self.written = 0
        self.metrics, self._outcome_recorded = metrics, False

    # Send Allocate before returning the port; this does not claim worker acceptance.
    async def start(self, audio_format: AudioFormat) -> None:
        trace = current_allocation.get()
        started_ns = self.profiler.now()
        if self.profiler.enabled:
            self.profiler.record(
                "allocate_write_started",
                at_ns=started_ns,
                utterance_id=self.utterance_id,
                worker_instance_id=self.endpoint.instance_id,
            )
        async with self._writes, rpc_errors(self._call):
            request = pb.RecognizeRequest(
                allocate=pb.AllocateUtterance(
                    utterance_id=self.utterance_id,
                    audio_format=pb.AudioFormat(
                        sample_rate_hz=audio_format.sample_rate_hz,
                        channels=audio_format.channels,
                        encoding=pb.AUDIO_ENCODING_PCM_S16LE,
                    ),
                )
            )
            if trace is not None:
                trace.mark("request_write_started")
            await self._call.write(request)
            if trace is not None:
                trace.mark("request_write_returned")
        self._acceptance_ns = self.profiler.now()
        if self.profiler.enabled:
            self.profiler.record(
                "allocate_write_completed",
                at_ns=self._acceptance_ns,
                stage="allocate_write",
                started_ns=started_ns,
                utterance_id=self.utterance_id,
                worker_instance_id=self.endpoint.instance_id,
            )
        self._log("worker_allocate_sent")

    # Serialize sequenced PCM writes; write completion is not an application acknowledgement.
    async def send_audio(self, sequence: int, pcm: bytes) -> None:
        async with self._writes:
            self._require_writable()
            if type(sequence) is not int or sequence != self.written or sequence >= 2**32:
                raise ValueError("audio sequence must equal the next explicit uint32 count")
            if not isinstance(pcm, bytes) or not 2 <= len(pcm) <= 3200 or len(pcm) % 2:
                raise ValueError("PCM must contain 2..3200 sample-aligned bytes")
            started = monotonic()
            try:
                async with rpc_errors(self._call):
                    with self.profiler.loop_diagnostics.measure("GrpcUtteranceCall.audio_request"):
                        request = pb.RecognizeRequest(
                            audio=pb.AudioChunk(sequence=sequence, pcm=pcm)
                        )
                    await self._call.write(request)
            finally:
                if self.metrics is not None:
                    self.metrics.observe("worker_write_seconds", monotonic() - started)
            self.written += 1
            self._log("worker_audio_written", sequence=sequence)

    # Write the successful audio count then half-close; response reading remains active.
    async def finish(self, expected_chunk_count: int) -> None:
        async with self._writes:
            self._require_writable()
            if (
                type(expected_chunk_count) is not int
                or expected_chunk_count != self.written
                or not 0 < self.written < 2**32
            ):
                raise ValueError("Finish must match the positive successful audio count")
            self._finishing = True
            async with rpc_errors(self._call):
                await self._call.write(
                    pb.RecognizeRequest(
                        finish=pb.FinishUtterance(expected_chunk_count=expected_chunk_count)
                    )
                )
                await self._call.done_writing()
            self._log("worker_input_half_closed")

    # Enforce exactly one response reader, including allocation's acceptance read.
    def events(self) -> AsyncIterator[WorkerEvent]:
        if self._reading:
            raise InvalidTransition("worker RPC already has a response reader")
        self._reading = True
        return self._events()

    # Cancellation is a transport operation, never a fabricated protobuf request.
    def cancel(self) -> None:
        if not self._cancelled and not self._complete:
            self._cancelled = True
            self._call.cancel()
            self._log("worker_rpc_cancelled")

    # Validate protocol order and ignore output after cancellation; EOF alone is not success.
    async def _events(self) -> AsyncIterator[WorkerEvent]:
        complete = final_seen = False
        try:
            async with rpc_errors(self._call):
                while True:
                    self._check_cancelled()
                    trace = current_allocation.get() if not self._accepted else None
                    if trace is not None:
                        trace.mark("response_read_started")
                    event = await self._call.read()
                    if trace is not None:
                        trace.mark("response_read_returned")
                    self._check_cancelled()
                    if event is grpc.aio.EOF:
                        if not self._accepted or not final_seen:
                            raise WorkerFailure(
                                "INTERNAL", "worker ended without acceptance and final"
                            )
                        code = await self._call.code()
                        if code != grpc.StatusCode.OK:
                            raise rpc_failure(code)
                        complete = True
                        self._complete = True
                        self._log("worker_rpc_completed", grpc_status="OK")
                        return
                    kind = event.WhichOneof("payload")
                    if trace is not None:
                        trace.details["response_kind"] = kind
                    if event.utterance_id != self.utterance_id or final_seen:
                        raise WorkerFailure("INTERNAL", "worker returned invalid utterance output")
                    if kind == "accepted" and not self._accepted:
                        self._accepted = True
                        if self.profiler.enabled:
                            self.profiler.record(
                                "acceptance_received",
                                stage="acceptance_wait",
                                started_ns=self._acceptance_ns,
                                utterance_id=self.utterance_id,
                                worker_instance_id=self.endpoint.instance_id,
                            )
                        self._log("worker_utterance_accepted")
                        yield WorkerEvent(self.utterance_id, "accepted")
                    elif kind in ("partial", "final") and self._accepted:
                        text = getattr(event, kind).text
                        if kind == "final":
                            if not self._finishing:
                                raise WorkerFailure("INTERNAL", "worker finalized before Finish")
                            final_seen = True
                        elif not text:
                            raise WorkerFailure("INTERNAL", "worker returned an empty partial")
                        if self.profiler.enabled:
                            self.profiler.record(
                                f"worker_{kind}_received",
                                utterance_id=self.utterance_id,
                                worker_instance_id=self.endpoint.instance_id,
                            )
                        self._log(f"worker_{kind}_received")
                        yield WorkerEvent(self.utterance_id, kind, text)
                    else:
                        raise WorkerFailure("INTERNAL", "worker returned invalid event order")
        except WorkerFailure as exc:
            self._log("worker_rpc_failed", error_code=exc.code)
            raise
        finally:
            if not complete:
                self.cancel()

    # Fail local misuse before sending bytes that could corrupt an utterance's native state.
    def _require_writable(self) -> None:
        self._check_cancelled()
        if not self._accepted or self._finishing:
            raise InvalidTransition("audio/Finish requires acceptance and open input")

    # A buffered late event must not resurrect a cancelled attempt.
    def _check_cancelled(self) -> None:
        if self._cancelled:
            raise rpc_failure(grpc.StatusCode.CANCELLED)

    # Record control and sequence information, excluding PCM and transcript content.
    def _log(self, event: str, **fields: str | int) -> None:
        if self.metrics is not None and not self._outcome_recorded:
            code = {
                "worker_rpc_completed": "ok",
                "worker_rpc_cancelled": "cancelled",
                "worker_rpc_failed": str(fields.get("error_code", "internal")).lower(),
            }.get(event)
            if code is not None:
                self._outcome_recorded = True
                self.metrics.inc("rpc_outcomes", code)
        logger.debug(
            event.replace("_", " "),
            extra={
                "event": event,
                "utterance_id": self.utterance_id,
                "worker_instance_id": self.endpoint.instance_id,
                "forwarded_chunks": self.written,
                **fields,
            },
        )


class GrpcWorkerClient:
    # Reuse one caller-owned channel pool for independent streams and unary status polls.
    def __init__(
        self,
        channels: WorkerChannelPool,
        clock: Callable[[], float] | None = None,
        *,
        metrics: GatewayMetrics | None = None,
        profiler: LatencyProfiler | None = None,
    ) -> None:
        self.channels = channels
        self.metrics = metrics
        self.profiler = profiler if profiler is not None else LatencyProfiler()
        self._clock = clock or asyncio.get_running_loop().time

    # Hold the channel through actual RPC completion, even if the caller stops reading.
    async def allocate(
        self,
        endpoint: WorkerEndpoint,
        utterance_id: str,
        audio_format: AudioFormat,
        rpc_timeout_seconds: float,
    ) -> GrpcUtteranceCall:
        validate_timeout(rpc_timeout_seconds)
        if re.fullmatch(r"[A-Za-z0-9_-]{1,64}", utterance_id) is None:
            raise ValueError("utterance ID must contain 1..64 ASCII letters/digits/_/-")
        lease = self.channels.acquire(endpoint)
        trace = current_allocation.get()
        if trace is not None:
            trace.mark("channel_acquired")
        try:
            call = recognition_rpc(lease.channel)(timeout=rpc_timeout_seconds)
            call.add_done_callback(lambda _: lease.release())
            if trace is not None:
                trace.mark("rpc_created")
        except BaseException:
            lease.release()
            raise
        adapter = GrpcUtteranceCall(call, utterance_id, endpoint, self.metrics, self.profiler)
        try:
            await adapter.start(audio_format)
            return adapter
        except BaseException:
            adapter.cancel()
            raise

    # Timestamp poll start locally; the worker schema does not publish identity or timing.
    async def get_status(self, endpoint: WorkerEndpoint, timeout_seconds: float) -> WorkerSnapshot:
        validate_timeout(timeout_seconds)
        sampled_at = self._clock()
        lease = self.channels.acquire(endpoint)
        try:
            call = worker_status_rpc(lease.channel)(pb.GetStatusRequest(), timeout=timeout_seconds)
            call.add_done_callback(lambda _: lease.release())
        except BaseException:
            lease.release()
            raise
        async with rpc_errors(call):
            response = await call
        try:
            return WorkerSnapshot(
                endpoint=endpoint,
                state=_STATES[response.state],
                capacity=response.capacity,
                occupied_slots=response.occupied_slots,
                sampled_at=sampled_at,
                pending_audio_bytes=response.pending_audio_bytes,
                ready_queue_depth=response.ready_queue_depth,
                active_batch_size=response.active_batch_size,
            )
        except (KeyError, ValueError):
            raise WorkerFailure("INTERNAL", "worker returned malformed status") from None
