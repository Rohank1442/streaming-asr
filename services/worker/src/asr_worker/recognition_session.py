"""Run an utterance using transport-independent requests and events."""

import asyncio
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from enum import Enum, auto

from asr_worker.config import WorkerSettings
from asr_worker.domain.errors import (
    InferenceFailed,
    InvalidAudio,
    InvalidSequence,
    RecognitionTimeout,
)
from asr_worker.domain.utterance import BYTES_PER_SECOND, CHANNELS, SAMPLE_RATE_HZ, Utterance
from asr_worker.inference_coordinator import NativeUtterance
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


class RecognitionApplication:
    """Own the request lifecycle and audio buffers on the worker event loop."""

    def __init__(self, worker: InferenceWorker, settings: WorkerSettings) -> None:
        self._worker = worker
        self._settings = settings
        self._utterances: dict[NativeUtterance, Utterance] = {}

    def status(self) -> WorkerStatus:
        pending = sum(state.pending_audio_bytes for state in self._utterances.values())
        return self._worker.status(pending_audio_bytes=pending)

    async def recognize(self, requests: AsyncIterator[Request], emit: Emit) -> None:
        utterance_id = ""
        reservation: NativeUtterance | None = None
        completed = False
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
            logger.info("received AllocateUtterance", extra={"utterance_id": utterance_id})
            self._validate_format(first)
            reservation = await self._worker.allocate(utterance_id)
            state.accept()
            self._utterances[reservation] = state
            logger.info(
                "worker capacity reserved and native stream open; sending UtteranceAccepted",
                extra={"utterance_id": utterance_id},
            )
            await emit(RecognitionEvent(utterance_id, EventKind.ACCEPTED))
            text = await self._recognize_audio(requests, emit, utterance_id, reservation, state)
            state.complete()
            logger.info("sending final transcript", extra={"utterance_id": utterance_id})
            await emit(RecognitionEvent(utterance_id, EventKind.FINAL, text))
            completed = True
        except asyncio.CancelledError:
            state.cancel()
            raise
        except InferenceFailed:
            logger.exception("recognition failed", extra={"utterance_id": utterance_id})
            raise
        finally:
            state.fail()
            if reservation is not None:
                self._utterances.pop(reservation, None)
                logger.info(
                    "closing recognizer stream and releasing capacity",
                    extra={"utterance_id": utterance_id},
                )
                cleanup = self._worker.start_cleanup(reservation, utterance_id)
                # The worker owns cleanup so a transport can return a failure immediately.
                if completed:
                    await asyncio.shield(cleanup)

    async def _recognize_audio(
        self,
        requests: AsyncIterator[Request],
        emit: Emit,
        utterance_id: str,
        reservation: NativeUtterance,
        state: Utterance,
    ) -> str:
        audio_ready = asyncio.Event()
        finalization = asyncio.timeout(None)
        try:
            async with finalization:
                reader = asyncio.create_task(
                    self._receive_audio(requests, utterance_id, state, audio_ready, finalization)
                )
                consumer = asyncio.create_task(
                    self._consume_audio(emit, utterance_id, reservation, state, audio_ready, reader)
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

    async def _receive_audio(
        self,
        requests: AsyncIterator[Request],
        utterance_id: str,
        state: Utterance,
        audio_ready: asyncio.Event,
        finalization: asyncio.Timeout,
    ) -> None:
        while (request := await self._read(requests)) is not None:
            if isinstance(request, Audio):
                state.add_audio(request.sequence, request.pcm)
                audio_ready.set()
                continue

            if not isinstance(request, Finish):
                raise InvalidSequence("expected AudioChunk or FinishUtterance")
            count = request.expected_chunk_count
            logger.info(
                "received FinishUtterance; validating chunk count",
                extra={"utterance_id": utterance_id, "expected_chunk_count": count},
            )
            state.begin_finalization(count)
            finalization.reschedule(
                asyncio.get_running_loop().time() + self._settings.finalization_seconds
            )
            if await anext(requests, None) is not None:
                raise InvalidSequence("no messages are allowed after FinishUtterance")
            audio_ready.set()
            return

        raise InvalidSequence("request stream closed before FinishUtterance")

    async def _consume_audio(
        self,
        emit: Emit,
        utterance_id: str,
        reservation: NativeUtterance,
        state: Utterance,
        audio_ready: asyncio.Event,
        reader: asyncio.Task[None],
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

            trace_chunk = chunk.sequence == 0 or (chunk.sequence + 1) % 50 == 0
            if trace_chunk:
                logger.info(
                    "passing audio chunk to Sherpa",
                    extra={"utterance_id": utterance_id, "chunk_sequence": chunk.sequence},
                )
            text = await self._worker.accept_audio(reservation, chunk.pcm)
            if trace_chunk:
                logger.info(
                    "Sherpa processed audio chunk",
                    extra={"utterance_id": utterance_id, "chunk_sequence": chunk.sequence},
                )
            if reader.done():
                reader.result()
            if text and text != previous:
                previous = text
                logger.info("sending partial transcript", extra={"utterance_id": utterance_id})
                await emit(RecognitionEvent(utterance_id, EventKind.PARTIAL, text))

    async def _read(self, requests: AsyncIterator[Request]) -> Request | None:
        try:
            async with asyncio.timeout(self._settings.inactivity_seconds):
                return await anext(requests, None)
        except TimeoutError as exc:
            raise RecognitionTimeout("audio input timed out") from exc

    @staticmethod
    def _validate_format(request: Allocate) -> None:
        if (
            request.sample_rate_hz != SAMPLE_RATE_HZ
            or request.channels != CHANNELS
            or not request.pcm_s16le
        ):
            raise InvalidAudio("required audio format is mono 16 kHz signed PCM16 little-endian")
