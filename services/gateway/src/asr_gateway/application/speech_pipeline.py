"""Connect session PCM, ordered VAD and utterance flows through injected ports.

The receiver only reserves/pushes PCM. One consumer handles VAD/results in
sample order while independent utterance tasks allocate and stream workers.
No production fake, discovery or gRPC adapter is supplied by this module.
"""

import asyncio
import logging
from collections.abc import Callable
from time import monotonic, perf_counter

from asr_gateway.application.audio_buffer import AudioAccount, AudioBudget
from asr_gateway.application.audio_pipeline import AudioPipeline
from asr_gateway.application.utterance_manager import UtteranceManager
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.errors import GatewayOverloaded
from asr_gateway.domain.protocol import SessionError
from asr_gateway.domain.session import Session
from asr_gateway.ports.allocation import UtteranceAllocator
from asr_gateway.ports.session_pipeline import EventSink
from asr_gateway.ports.vad import VadProvider, VadSession

logger = logging.getLogger(__name__)


class SpeechPipeline:
    # Create no acoustic event until receive_audio/finish wakes the initially idle consumer.
    def __init__(
        self,
        audio: AudioPipeline,
        vad: VadSession,
        settings: GatewaySettings,
        allocator: UtteranceAllocator,
        emit: EventSink,
        clock: Callable[[], float] = monotonic,
        *,
        allocation_clock: Callable[[], float] = perf_counter,
    ) -> None:
        self.audio, self.vad = audio, vad
        self.vad_completed_samples = 0
        self._failure: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._failure.add_done_callback(self._observe_failure)
        self.manager = UtteranceManager(
            audio,
            settings,
            allocator,
            emit,
            self._fatal,
            clock=clock,
            allocation_clock=allocation_clock,
        )
        self._wake = asyncio.Event()
        self._ending = self._closing = False
        self._cleanup: asyncio.Task[None] | None = None
        self._consumer = asyncio.create_task(self._consume(), name="gateway-speech-consumer")

    # Keep socket input responsive while VAD/allocation/finalization await elsewhere.
    async def receive_audio(self, pcm: bytes) -> None:
        self.audio.profiler.entry(
            "SpeechPipeline", "receive_audio", session_id=self.audio.account.session_id
        )
        if self._ending or self._closing:
            raise SessionError("FAILED_PRECONDITION", "session input is closed")
        if self._failure.done():
            await self._failure
        diagnostics = self.audio.profiler.loop_diagnostics
        with diagnostics.measure("UtteranceManager.note_audio"):
            self.manager.note_audio()
        try:
            with diagnostics.measure("AudioPipeline.push"):
                self.audio.push(pcm)
        except GatewayOverloaded:
            # Snapshot before overflow handling cancels turns and changes their ownership.
            self._log_audio_pressure(len(pcm))
            self.manager.audio_overflow()
            try:
                with diagnostics.measure("AudioPipeline.push"):
                    self.audio.push(pcm)
            except GatewayOverloaded as exc:
                self._fatal(exc)
                raise SessionError(
                    "RESOURCE_EXHAUSTED", "session PCM cannot progress safely"
                ) from exc
        self._wake.set()

    # Failure-only diagnostics preserve normal timings and never dump PCM or transcript content.
    def _log_audio_pressure(self, requested_bytes: int) -> None:
        logger.warning(
            "gateway audio ownership at incoming reservation failure",
            extra={
                "event": "gateway_audio_pressure",
                "session_id": self.audio.account.session_id,
                "retained_audio_bytes": self.audio.account.used_bytes,
                "requested_audio_bytes": requested_bytes,
                "audio_pressure": {
                    "received_samples": self.audio.next_sample,
                    "assembled_samples": self.audio.analyzed_sample,
                    "awaiting_vad_assembly_samples": self.audio.pending_samples,
                    "pre_roll_start_sample": self.audio.pre_roll_range.start,
                    "pre_roll_end_sample": self.audio.pre_roll_range.end,
                    "utterances": self.manager.forwarding_snapshot(),
                },
            },
        )

    # One consumer preserves context/result order and pre-roll ownership, never one task per frame.
    async def _consume(self) -> None:
        diagnostics = self.audio.profiler.loop_diagnostics
        try:
            while True:
                while True:
                    with diagnostics.measure("AudioPipeline.pop_frame"):
                        frame = self.audio.pop_frame()
                    if frame is None:
                        break
                    try:
                        submitted_ns = self.audio.profiler.now()
                        if self.audio.profiler.enabled:
                            self.audio.profiler.record(
                                "vad_frame_requested",
                                at_ns=submitted_ns,
                                session_id=self.audio.account.session_id,
                                frame_sequence=frame.raw.sample_range.start
                                // frame.analysis_samples,
                                sample_start=frame.raw.sample_range.start,
                                sample_end=frame.raw.sample_range.end,
                            )
                        probability = await self.vad.probability(frame)
                        self.vad_completed_samples = frame.raw.sample_range.end
                        if self.audio.profiler.enabled:
                            self.audio.profiler.record(
                                "vad_frame_completed",
                                stage="vad_roundtrip",
                                started_ns=submitted_ns,
                                session_id=self.audio.account.session_id,
                                frame_sequence=frame.raw.sample_range.start
                                // frame.analysis_samples,
                                sample_start=frame.raw.sample_range.start,
                                sample_end=frame.raw.sample_range.end,
                            )
                        with diagnostics.measure("UtteranceManager.process"):
                            self.manager.process(frame, probability)
                    finally:
                        with diagnostics.measure("VadFrame.close"):
                            frame.close()
                if self._ending:
                    await self.manager.finish()
                    return
                self._wake.clear()
                await self._wake.wait()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._fatal(exc)

    # Route controls without awaiting potentially slow worker/native cleanup.
    async def cancel_utterance(self, utterance_id: str) -> bool:
        return self.manager.cancel_utterance(utterance_id)

    # Seal input once, flush the real tail through VAD and await all terminal turn events.
    async def finish(self) -> None:
        if not self._ending:
            self._ending = True
            self.audio.finish_input()
            self._wake.set()
        await asyncio.shield(self._consumer)
        if self._failure.done():
            await self._failure

    # Transport watches this concurrently with its reader/writer to observe asynchronous failures.
    async def wait_failure(self) -> None:
        await asyncio.shield(self._failure)

    # Preserve safe public errors; unexpected native/application errors become session INTERNAL.
    def _fatal(self, error: BaseException) -> None:
        self.manager.disable_output()
        if not self._failure.done():
            logger.error(
                "speech pipeline failed",
                exc_info=(type(error), error, error.__traceback__),
                extra={
                    "event": "speech_pipeline_failed",
                    "session_id": self.audio.account.session_id,
                },
            )
            if isinstance(error, TimeoutError):
                self._failure.set_exception(
                    SessionError("DEADLINE_EXCEEDED", "speech pipeline drain deadline exceeded")
                )
                return
            public = (
                error
                if isinstance(error, SessionError)
                else SessionError(
                    "RESOURCE_EXHAUSTED" if isinstance(error, GatewayOverloaded) else "INTERNAL",
                    "speech pipeline capacity exceeded"
                    if isinstance(error, GatewayOverloaded)
                    else "speech pipeline failed",
                )
            )
            self._failure.set_exception(public)

    # Mute producers and request cancellation synchronously before the socket writer closes.
    def abort(self) -> None:
        self._closing = True
        self.manager.abort()
        self._consumer.cancel()

    # Share cleanup ownership across disconnect, end_session and cancellation of close waiters.
    async def aclose(self) -> None:
        if self._cleanup is None:
            self.abort()
            self._cleanup = asyncio.create_task(self._close(), name="gateway-speech-cleanup")
            self._cleanup.add_done_callback(self._observe_failure)
        await asyncio.shield(self._cleanup)

    # Wait for native ownership before releasing the final session raw account.
    async def _close(self) -> None:
        self._consumer.cancel()
        await asyncio.gather(self._consumer, return_exceptions=True)
        try:
            await self.manager.aclose()
        finally:
            try:
                await self.vad.aclose()
            finally:
                self.audio.close()

    # Mark detached-future exceptions observed while retaining them for supervisor awaiters.
    @staticmethod
    def _observe_failure(future: asyncio.Future[None]) -> None:
        if not future.cancelled():
            future.exception()


class SpeechPipelineFactory:
    # Inject one process-wide raw budget, VAD provider and allocator; never create hidden globals.
    def __init__(
        self,
        settings: GatewaySettings,
        budget: AudioBudget,
        vad: VadProvider,
        allocator: UtteranceAllocator,
        *,
        clock: Callable[[], float] = monotonic,
        allocation_clock: Callable[[], float] = perf_counter,
    ) -> None:
        self.settings, self.budget, self.vad, self.allocator = settings, budget, vad, allocator
        self.clock = clock
        self.allocation_clock = allocation_clock

    # Roll back native session and any raw-account ownership if construction is interrupted.
    async def open(self, session: Session, emit: EventSink) -> SpeechPipeline:
        native = await self.vad.open_session(session.session_id)
        account: AudioAccount | None = None
        audio: AudioPipeline | None = None
        try:
            account = self.budget.open_session(session.session_id)
            audio = AudioPipeline(
                account,
                frame_samples=self.settings.vad_frame_samples,
                pre_roll_samples=self.settings.pre_roll_ms * self.settings.sample_rate_hz // 1000,
            )
            return SpeechPipeline(
                audio,
                native,
                self.settings,
                self.allocator,
                emit,
                self.clock,
                allocation_clock=self.allocation_clock,
            )
        except BaseException:
            try:
                await native.aclose()
            finally:
                if audio is not None:
                    audio.close()
                elif account is not None:
                    account.close()
            raise
