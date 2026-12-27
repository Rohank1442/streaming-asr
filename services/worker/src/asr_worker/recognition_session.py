"""Manage each utterance from allocation through final transcript and cleanup.

Receive transport-independent requests, reserve a worker stream before
acceptance, and run separate tasks to buffer incoming audio and consume it in
order. Forward chunks for inference and emit accepted, partial, and final events.
"""

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from enum import Enum, auto

from asr_contracts.allocation_diagnostics import AllocationTrace, current_allocation

from asr_worker.config import WorkerSettings
from asr_worker.domain.errors import (
    InferenceFailed,
    InvalidAudio,
    InvalidSequence,
    RecognitionTimeout,
)
from asr_worker.domain.utterance import BYTES_PER_SECOND, CHANNELS, SAMPLE_RATE_HZ, Utterance
from asr_worker.inference_coordinator import NativeUtterance
from asr_worker.metrics import WorkerMetrics
from asr_worker.worker import InferenceWorker, WorkerStatus

logger = logging.getLogger(__name__)
_UTTERANCE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


@dataclass(frozen=True, slots=True)
class Allocate:
    utterance_id: str
    sample_rate_hz: int
    channels: int
    pcm_s16le: bool


@dataclass(frozen=True, slots=True)
class Audio:
    sequence: int | None
    pcm: bytes


@dataclass(frozen=True, slots=True)
class Finish:
    expected_chunk_count: int | None


Request = Allocate | Audio | Finish


class EventKind(Enum):
    ACCEPTED = auto()
    PARTIAL = auto()
    FINAL = auto()


@dataclass(frozen=True, slots=True)
class RecognitionEvent:
    utterance_id: str
    kind: EventKind
    text: str = ""


Emit = Callable[[RecognitionEvent], Awaitable[None]]


@dataclass(slots=True)
class _UtteranceTiming:
    first_audio_at: float | None = None
    finish_at: float | None = None


class RecognitionApplication:
    """Own the request lifecycle and audio buffers on the worker event loop."""

    # Connect admission/inference, configuration, and metrics, and track the live utterance buffers
    # owned by this application.
    def __init__(
        self,
        worker: InferenceWorker,
        settings: WorkerSettings,
        metrics: WorkerMetrics | None = None,
    ) -> None:
        self._worker = worker
        self._settings = settings
        self._metrics = metrics
        self._utterances: dict[NativeUtterance, Utterance] = {}

    # Sum buffered PCM across live utterances and combine it with the worker's capacity and
    # scheduling snapshot.
    def status(self) -> WorkerStatus:
        pending = sum(state.pending_audio_bytes for state in self._utterances.values())
        return self._worker.status(pending_audio_bytes=pending)

    # Own the full application flow for one utterance, from allocation and acceptance through
    # partials, finalization, and idempotent native cleanup.
    async def recognize(self, requests: AsyncIterator[Request], emit: Emit) -> None:
        utterance_id = ""
        reservation: NativeUtterance | None = None
        completed = False
        timing = _UtteranceTiming()
        state = Utterance(
            max_audio_bytes=self._settings.max_audio_seconds * BYTES_PER_SECOND,
            max_pending_audio_bytes=self._settings.max_pending_audio_ms * BYTES_PER_SECOND // 1_000,
        )
        try:
            first = await self._read(requests)
            if not isinstance(first, Allocate):
                raise InvalidSequence("the first message must be AllocateUtterance")
            if not _UTTERANCE_ID.fullmatch(first.utterance_id):
                raise InvalidAudio("utterance_id must be 1-64 ASCII letters, digits, _ or -")
            utterance_id = first.utterance_id
            trace = AllocationTrace(utterance_id) if self._settings.allocation_diagnostics else None
            token = current_allocation.set(trace) if trace is not None else None
            outcome = "accepted"
            if trace is not None:
                trace.mark("request_received")
            try:
                logger.info(
                    "received AllocateUtterance",
                    extra={"utterance_id": utterance_id, "event": "allocation_received"},
                )
                self._validate_format(first)
                reservation = await self._worker.allocate(utterance_id)
                state.accept()
                self._utterances[reservation] = state
                logger.info(
                    "worker capacity reserved and native stream open; sending UtteranceAccepted",
                    extra={"utterance_id": utterance_id, "event": "utterance_accepted"},
                )
                if trace is not None:
                    trace.mark("acceptance_emit_started")
                await emit(RecognitionEvent(utterance_id, EventKind.ACCEPTED))
                if trace is not None:
                    trace.mark("acceptance_emit_returned")
            except BaseException as exc:
                outcome = type(exc).__name__
                raise
            finally:
                if token is not None:
                    current_allocation.reset(token)
                if trace is not None:
                    trace.mark("allocation_exited")
                    trace.emit(logger, "allocation_worker", outcome=outcome)
            text = await self._recognize_audio(
                requests, emit, utterance_id, reservation, state, timing
            )
            state.complete()
            await emit(RecognitionEvent(utterance_id, EventKind.FINAL, text))
            if timing.finish_at is not None and self._metrics is not None:
                self._metrics.finalization(asyncio.get_running_loop().time() - timing.finish_at)
            logger.info(
                "sent final transcript",
                extra={
                    "utterance_id": utterance_id,
                    "event": "final_sent",
                    "text_length": len(text),
                    "state": state.state.name,
                    "chunk_count": state.chunk_count,
                    "audio_bytes": state.audio_bytes,
                },
            )
            completed = True
        except asyncio.CancelledError:
            state.cancel()
            logger.info(
                "utterance cancelled",
                extra={"utterance_id": utterance_id, "event": "utterance_cancelled"},
            )
            raise
        except InferenceFailed:
            logger.exception(
                "recognition failed",
                extra={"utterance_id": utterance_id, "event": "inference_failed"},
            )
            raise
        except Exception as exc:
            logger.warning(
                "utterance failed: %s",
                exc,
                extra={
                    "utterance_id": utterance_id,
                    "event": "utterance_failed",
                    "state": state.state.name,
                    "reason": str(exc),
                    "pending_audio_bytes": state.pending_audio_bytes,
                },
            )
            raise
        finally:
            state.fail()
            if reservation is not None:
                self._utterances.pop(reservation, None)
                logger.info(
                    "closing recognizer stream and releasing capacity",
                    extra={"utterance_id": utterance_id, "event": "cleanup_started"},
                )
                cleanup = self._worker.start_cleanup(reservation, utterance_id)
                # The worker owns cleanup so a transport can return a failure immediately.
                if completed:
                    await asyncio.shield(cleanup)

    # Run receiver and consumer tasks together under the finalization deadline. Cancel sibling tasks
    # when input, inference, or lifecycle processing ends.
    async def _recognize_audio(
        self,
        requests: AsyncIterator[Request],
        emit: Emit,
        utterance_id: str,
        reservation: NativeUtterance,
        state: Utterance,
        timing: _UtteranceTiming,
    ) -> str:
        audio_ready = asyncio.Event()
        finalization = asyncio.timeout(None)
        try:
            async with finalization:
                reader = asyncio.create_task(
                    self._receive_audio(
                        requests, utterance_id, state, audio_ready, finalization, timing
                    )
                )
                consumer = asyncio.create_task(
                    self._consume_audio(
                        emit, utterance_id, reservation, state, audio_ready, reader, timing
                    )
                )
                try:
                    _, text = await asyncio.gather(reader, consumer)
                    return text
                finally:
                    reader.cancel()
                    consumer.cancel()
                    await asyncio.gather(reader, consumer, return_exceptions=True)
        except TimeoutError as exc:
            if not finalization.expired():
                raise
            raise RecognitionTimeout("utterance finalization timed out") from exc

    # Validate and buffer incoming chunks while the consumer runs inference. Validate finish and
    # half-close, then signal that accepted input is complete.
    async def _receive_audio(
        self,
        requests: AsyncIterator[Request],
        utterance_id: str,
        state: Utterance,
        audio_ready: asyncio.Event,
        finalization: asyncio.Timeout,
        timing: _UtteranceTiming,
    ) -> None:
        loop = asyncio.get_running_loop()
        while (request := await self._read(requests)) is not None:
            if isinstance(request, Audio):
                state.add_audio(request.sequence, request.pcm)
                if timing.first_audio_at is None:
                    timing.first_audio_at = loop.time()
                self._log_buffer("audio_buffered", utterance_id, request.sequence, state)
                audio_ready.set()
                continue

            if not isinstance(request, Finish):
                raise InvalidSequence("expected AudioChunk or FinishUtterance")
            count = request.expected_chunk_count
            logger.info(
                "received FinishUtterance; validating chunk count",
                extra={
                    "utterance_id": utterance_id,
                    "expected_chunk_count": count,
                    "event": "finish_received",
                },
            )
            state.begin_finalization(count)
            timing.finish_at = loop.time()
            finalization.reschedule(timing.finish_at + self._settings.finalization_seconds)
            if await anext(requests, None) is not None:
                raise InvalidSequence("no messages are allowed after FinishUtterance")
            logger.info(
                "client half-closed input; draining accepted PCM within finalization deadline",
                extra={
                    "event": "input_half_closed",
                    "utterance_id": utterance_id,
                    "state": state.state.name,
                    "pending_audio_bytes": state.pending_audio_bytes,
                },
            )
            audio_ready.set()
            return

        raise InvalidSequence("request stream closed before FinishUtterance")

    # Drain buffered chunks in order, await inference, and emit changed partial snapshots. Finish
    # native input after the receiver ends and the PCM buffer empties.
    async def _consume_audio(
        self,
        emit: Emit,
        utterance_id: str,
        reservation: NativeUtterance,
        state: Utterance,
        audio_ready: asyncio.Event,
        reader: asyncio.Task[None],
        timing: _UtteranceTiming,
    ) -> str:
        previous = ""
        while True:
            if reader.done():
                reader.result()
            chunk = state.pop_audio()
            if chunk is None:
                if reader.done():
                    return await self._worker.finish(reservation)
                await audio_ready.wait()
                audio_ready.clear()
                continue

            self._log_buffer("audio_dequeued", utterance_id, chunk.sequence, state)
            text = await self._worker.accept_audio(reservation, chunk.pcm)
            if reader.done():
                reader.result()
            if text and text != previous:
                await emit(RecognitionEvent(utterance_id, EventKind.PARTIAL, text))
                if not previous and timing.first_audio_at is not None and self._metrics is not None:
                    self._metrics.first_partial(
                        asyncio.get_running_loop().time() - timing.first_audio_at
                    )
                logger.log(
                    logging.DEBUG if previous else logging.INFO,
                    "sent partial transcript",
                    extra={
                        "utterance_id": utterance_id,
                        "event": "partial_sent",
                        "text_length": len(text),
                    },
                )
                previous = text

    # Record chunk sequence and pending bytes at buffer entry and removal so DEBUG logs show audio
    # moving between receiver and consumer.
    @staticmethod
    def _log_buffer(event: str, utterance_id: str, sequence: int | None, state: Utterance) -> None:
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "utterance audio buffer changed",
                extra={
                    "event": event,
                    "utterance_id": utterance_id,
                    "chunk_sequence": sequence,
                    "pending_audio_bytes": state.pending_audio_bytes,
                },
            )

    # Read the next application request with an inactivity timeout so a stalled sender cannot hold
    # an utterance slot indefinitely.
    async def _read(self, requests: AsyncIterator[Request]) -> Request | None:
        try:
            async with asyncio.timeout(self._settings.inactivity_seconds):
                return await anext(requests, None)
        except TimeoutError as exc:
            raise RecognitionTimeout("audio input timed out") from exc

    # Check allocation audio settings before admission so all downstream buffering and inference use
    # the supported PCM format.
    @staticmethod
    def _validate_format(request: Allocate) -> None:
        if (
            request.sample_rate_hz != SAMPLE_RATE_HZ
            or request.channels != CHANNELS
            or not request.pcm_s16le
        ):
            raise InvalidAudio("required audio format is mono 16 kHz signed PCM16 little-endian")
