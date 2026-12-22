"""Orchestrate acoustic boundaries, turn overlap and session-owned deadlines.

VAD probabilities arrive in real sample order. The manager captures pre-roll
once, starts independent worker flows and keeps receiving while they allocate
or finalize. It owns suppression, bounded terminal IDs and logical outcomes.
"""

import asyncio
import logging
from collections import OrderedDict
from collections.abc import Callable
from time import monotonic
from uuid import uuid4

from asr_gateway.application.audio_pipeline import AudioPipeline, VadFrame
from asr_gateway.application.utterance_flow import UtteranceFlow
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.errors import WorkerFailure
from asr_gateway.domain.protocol import Event
from asr_gateway.domain.segmentation import SpeechBoundary, SpeechDetector
from asr_gateway.domain.utterance import Utterance, UtteranceState
from asr_gateway.ports.allocation import UtteranceAllocator
from asr_gateway.ports.session_pipeline import EventSink

logger = logging.getLogger(__name__)


class UtteranceManager:
    # All state belongs to one event-loop session and one shared G3 raw PCM account.
    def __init__(
        self,
        audio: AudioPipeline,
        settings: GatewaySettings,
        allocator: UtteranceAllocator,
        emit: EventSink,
        fatal: Callable[[BaseException], None],
        *,
        clock: Callable[[], float] = monotonic,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        self.audio, self.settings, self.allocator = audio, settings, allocator
        self.session_id = audio.account.session_id
        self._sink, self._fatal_hook, self.clock = emit, fatal, clock
        self._id_factory = id_factory or (lambda: uuid4().hex)
        self.detector = SpeechDetector(
            settings.onset_probability,
            settings.offset_probability,
            settings.onset_frames,
            settings.endpoint_silence_ms * settings.sample_rate_hz // 1000,
        )
        self._flows: dict[str, UtteranceFlow] = {}
        self._terminal_ids: OrderedDict[str, None] = OrderedDict()
        self.receiving: UtteranceFlow | None = None
        self.previous_end = 0
        self.suppressed = False
        self._last_audio = clock()
        self._muted = self._closing = False
        self._changed = asyncio.Event()
        self._watchdog: asyncio.Task[None] | None = None
        self._cleanup: asyncio.Task[None] | None = None

    # Count closing ownership too, preventing unbounded cancelled tasks awaiting slow cleanup.
    @property
    def owned_turns(self) -> int:
        return len(self._flows)

    # Incoming silence is activity too; update receiving-turn inactivity independently of VAD speed.
    def note_audio(self) -> None:
        self._last_audio = self.clock()
        if self.receiving is not None:
            self.receiving.last_audio_at = self._last_audio
        self._changed.set()

    # Process one ordered result before another frame advances the pre-roll window.
    def process(self, frame: VadFrame, probability: float) -> None:
        self.audio.profiler.entry(
            "UtteranceManager",
            "process",
            session_id=self.session_id,
            sample_start=frame.raw.sample_range.start,
            sample_end=frame.raw.sample_range.end,
            speech_probability=probability,
        )
        if self._closing:
            return
        position = frame.raw.sample_range
        if position.end != self.audio.analyzed_sample:
            raise ValueError("utterance result no longer matches the processed pre-roll boundary")
        boundary = self.detector.observe(probability, position)
        if boundary is SpeechBoundary.START:
            self._begin()
        elif self.receiving is not None:
            if (
                position.end - self.receiving.start_sample
                > self.settings.max_utterance_seconds * 16000
            ):
                self.receiving.fail(
                    WorkerFailure("RESOURCE_EXHAUSTED", "maximum utterance audio duration exceeded")
                )
            else:
                self.receiving.append(frame.raw)
        if boundary is SpeechBoundary.END:
            self._seal_receiving(reason="vad")
            self.previous_end = position.end
            self.suppressed = False
        self._changed.set()

    # Create one logical turn at onset, or reject it once and suppress until its acoustic endpoint.
    def _begin(self) -> None:
        onset_ns = self.audio.profiler.now()
        identity = self._id_factory()
        if not identity or identity in self._flows or identity in self._terminal_ids:
            raise ValueError("utterance IDs must be nonempty and unique")
        if self.audio.profiler.enabled:
            self.audio.profiler.record(
                "speech_onset_detected",
                at_ns=onset_ns,
                session_id=self.session_id,
                utterance_id=identity,
                sample_end=self.audio.analyzed_sample,
                frame_sequence=(self.audio.analyzed_sample - 1) // self.audio.frame_samples,
            )
        self._emit(
            {"type": "speech_started", "session_id": self.session_id, "utterance_id": identity}
        )
        if self.owned_turns >= self.settings.max_outstanding_utterances_per_session:
            self.suppressed = True
            self._remember(identity)
            self._emit(
                {"type": "speech_ended", "session_id": self.session_id, "utterance_id": identity}
            )
            self._emit(
                {
                    "type": "error",
                    "scope": "utterance",
                    "session_id": self.session_id,
                    "utterance_id": identity,
                    "code": "RESOURCE_EXHAUSTED",
                    "message": "session utterance capacity is full",
                    "retryable": True,
                }
            )
            return
        initial = self.audio.capture_pre_roll(self.previous_end)
        try:
            flow = UtteranceFlow(
                Utterance(self.session_id, identity),
                initial,
                self.settings,
                self.allocator,
                self._emit,
                self.clock,
                self._on_terminal,
                self._on_retired,
                self.fatal,
                onset_ns=onset_ns,
            )
        finally:
            initial.close()
        self._flows[identity] = self.receiving = flow
        flow.last_audio_at = self._last_audio
        flow.start()
        if flow.end_sample - flow.start_sample > self.settings.max_utterance_seconds * 16000:
            flow.fail(
                WorkerFailure("RESOURCE_EXHAUSTED", "maximum utterance audio duration exceeded")
            )
        if self._watchdog is None or self._watchdog.done():
            self._watchdog = asyncio.create_task(self._watch(), name="gateway-utterance-deadlines")
            self._watchdog.add_done_callback(self._observe)

    # Seal all owned endpoint PCM and announce its boundary without awaiting a final transcript.
    def _seal_receiving(self, *, reason: str = "session_end") -> None:
        flow, self.receiving = self.receiving, None
        if flow is not None:
            flow.seal(reason=reason)
            self.previous_end = max(self.previous_end, flow.end_sample)
            self._emit(
                {
                    "type": "speech_ended",
                    "session_id": self.session_id,
                    "utterance_id": flow.model.utterance_id,
                }
            )
            self._changed.set()

    # Terminal callbacks detach failed receiving turns; the detector still tracks suppressed speech.
    def _on_terminal(self, flow: UtteranceFlow) -> None:
        if self.receiving is flow:
            self.receiving = None
            self.previous_end = max(self.previous_end, flow.end_sample)
            self.suppressed = self.detector.active
            self._emit(
                {
                    "type": "speech_ended",
                    "session_id": self.session_id,
                    "utterance_id": flow.model.utterance_id,
                }
            )
        self._remember(flow.model.utterance_id)
        self._changed.set()

    # Remove only the exact owner after all its I/O tasks have actually stopped.
    def _on_retired(self, flow: UtteranceFlow) -> None:
        if self._flows.get(flow.model.utterance_id) is flow:
            self._flows.pop(flow.model.utterance_id)
        self._changed.set()

    # Retain bounded terminal IDs for idempotent controls; expired IDs become unknown controls.
    def _remember(self, identity: str) -> None:
        self._terminal_ids[identity] = None
        while len(self._terminal_ids) > self.settings.max_terminal_utterances:
            self._terminal_ids.popitem(last=False)

    # Expose logical states and physical cleanup owners through a bounded local snapshot.
    def resource_counts(self) -> dict[str, int]:
        return {
            "utterances_owned": len(self._flows),
            **{
                f"utterances_{state.value}": sum(
                    flow.model.state is state for flow in self._flows.values()
                )
                for state in (
                    UtteranceState.ALLOCATING,
                    UtteranceState.ACTIVE,
                    UtteranceState.FINALIZING,
                )
            },
        }

    # Unknown IDs are reported by transport; a repeated cancellation of a known terminal is a no-op.
    def forwarding_snapshot(self) -> list[dict[str, str | int]]:
        """Capture bounded turn cursors without changing buffers or counting shared bytes twice."""
        return [
            {
                "utterance_id": flow.model.utterance_id,
                "state": flow.model.state.value,
                "buffered_end_sample": flow.buffer.buffered_end,
                "next_packet_sample": flow.buffer.next_unsent_sample,
                "completed_writes": flow.written,
            }
            for flow in self._flows.values()
        ]

    # Unknown IDs are reported by transport; a repeated cancellation of a known terminal is a no-op.
    def cancel_utterance(self, identity: str) -> bool:
        flow = self._flows.get(identity)
        if flow is not None:
            flow.fail(WorkerFailure("CANCELLED", "utterance cancelled by client"))
            return True
        return identity in self._terminal_ids

    # Recover pending-buffer capacity by explicitly failing this receiving turn, never trimming it.
    def audio_overflow(self) -> None:
        if self.receiving is not None:
            self.receiving.fail(
                WorkerFailure("RESOURCE_EXHAUSTED", "session PCM capacity exceeded", retryable=True)
            )

    # Determine each flow's nearest deadline without a fixed polling task per frame.
    def _deadlines(self, flow: UtteranceFlow) -> list[tuple[float, str]]:
        deadlines = []
        if flow.model.state is UtteranceState.ALLOCATING:
            deadlines.append(
                (
                    flow.started_at + self.settings.allocation_timeout_ms / 1000,
                    "allocation deadline exceeded",
                )
            )
        if flow.sealed_at is not None:
            deadlines.append(
                (
                    flow.sealed_at + self.settings.finalization_seconds,
                    "finalization deadline exceeded",
                )
            )
        else:
            deadlines.append(
                (
                    flow.started_at + self.settings.max_utterance_seconds,
                    "maximum utterance lifetime exceeded",
                )
            )
            if self.receiving is flow:
                deadlines.append(
                    (
                        flow.last_audio_at + self.settings.inactivity_seconds,
                        "audio inactivity deadline exceeded",
                    )
                )
        return deadlines

    # Injected clocks let tests prove elapsed deadlines without sleep-based timing assertions.
    def check_deadlines(self) -> None:
        now = self.clock()
        for flow in tuple(self._flows.values()):
            if not flow.model.state.is_terminal:
                deadline, message = min(self._deadlines(flow))
                if now >= deadline:
                    flow.fail(WorkerFailure("DEADLINE_EXCEEDED", message, retryable=True))

    # One bounded session watchdog sleeps until a real deadline or a state/activity change.
    async def _watch(self) -> None:
        while self._flows and not self._closing:
            self.check_deadlines()
            times = [
                deadline
                for flow in self._flows.values()
                if not flow.model.state.is_terminal
                for deadline, _ in self._deadlines(flow)
            ]
            self._changed.clear()
            try:
                async with asyncio.timeout(max(0, min(times) - self.clock()) if times else None):
                    await self._changed.wait()
            except TimeoutError:
                pass

    # EOF seals the current turn after its real analysis tail; terminal events precede return.
    async def finish(self) -> None:
        self._seal_receiving()
        tasks = [flow.task for flow in self._flows.values() if flow.task is not None]
        try:
            async with asyncio.timeout(self.settings.shutdown_grace_seconds):
                results = await asyncio.gather(
                    *(asyncio.shield(task) for task in tasks), return_exceptions=True
                )
                for result in results:
                    if isinstance(result, BaseException) and not isinstance(
                        result, asyncio.CancelledError
                    ):
                        raise result
        except TimeoutError:
            for flow in tuple(self._flows.values()):
                flow.fail(WorkerFailure("DEADLINE_EXCEEDED", "session drain deadline exceeded"))
            raise

    # Session disconnect/output failure mutes late events before cancelling all remaining turns.
    def disable_output(self) -> None:
        self._muted = self._closing = True
        self._changed.set()

    # Mute output and cancel all owned turns before awaiting their physical I/O cleanup.
    def abort(self) -> None:
        self.disable_output()
        for flow in tuple(self._flows.values()):
            flow.fail(WorkerFailure("CANCELLED", "session closed"))

    # Share one cleanup task so cancelled close waiters do not abandon physical I/O ownership.
    async def aclose(self) -> None:
        if self._cleanup is None:
            self.abort()
            self._cleanup = asyncio.create_task(self._close(), name="gateway-utterance-cleanup")
            self._cleanup.add_done_callback(self._observe)
        await asyncio.shield(self._cleanup)

    # Cancel each flow and wait for its actual reader/writer/allocator cleanup before releasing it.
    async def _close(self) -> None:
        flows = tuple(self._flows.values())
        for flow in flows:
            flow.fail(WorkerFailure("CANCELLED", "session closed"))
        if self._watchdog is not None:
            self._watchdog.cancel()
        tasks = [flow.task for flow in flows if flow.task is not None]
        if self._watchdog is not None:
            tasks.append(self._watchdog)
        await asyncio.gather(*tasks, return_exceptions=True)

    # Keep IDs and acoustic state in logs; an output failure must wake the session supervisor.
    def _emit(self, event: Event) -> None:
        if self._muted:
            return
        logger.info(
            "utterance %s",
            event["type"],
            extra={
                "event": event["type"],
                "gateway_instance_id": self.audio.account.budget.instance_id,
                "session_id": self.session_id,
                "utterance_id": event.get("utterance_id"),
                "silence_samples": self.detector.silent_samples,
                "suppressed": self.suppressed,
                "owned_utterances": self.owned_turns,
            },
        )
        try:
            self._sink(event)
        except Exception as exc:
            self.fatal(exc)
            raise

    # Fatal background failures are session scoped and suppress subsequent misleading events.
    def fatal(self, error: BaseException) -> None:
        self.disable_output()
        self._fatal_hook(error)

    # Retrieve task exceptions and forward unexpected deadline/cleanup failures to transport.
    def _observe(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled() and (error := task.exception()) is not None:
            self.fatal(error)
