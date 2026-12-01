"""Translate versioned gRPC messages into worker operations."""

import asyncio
import logging
import re
from collections.abc import AsyncIterator

import grpc

from asr_contracts.v1 import recognition_pb2 as pb
from asr_worker.config import WorkerSettings
from asr_worker.domain.errors import (
    AudioLimitExceeded,
    InvalidAudio,
    InvalidSequence,
    RecognitionTimeout,
    StreamCreationFailed,
    WorkerFull,
    WorkerUnavailable,
)
from asr_worker.domain.utterance import BYTES_PER_SECOND, CHANNELS, SAMPLE_RATE_HZ, Utterance
from asr_worker.inference_coordinator import NativeUtterance
from asr_worker.worker import InferenceWorker

logger = logging.getLogger(__name__)
_UTTERANCE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


class RecognitionService:
    def __init__(self, worker: InferenceWorker, settings: WorkerSettings) -> None:
        self._worker = worker
        self._settings = settings

    async def recognize(
        self, requests: AsyncIterator[pb.RecognizeRequest], context: grpc.aio.ServicerContext
    ) -> None:
        utterance_id = ""
        reservation: NativeUtterance | None = None
        state = Utterance(
            max_audio_bytes=self._settings.max_audio_seconds * BYTES_PER_SECOND,
            max_pending_audio_bytes=self._settings.max_pending_audio_ms * BYTES_PER_SECOND // 1_000,
        )
        try:
            first = await self._read(requests)
            if first is None or not first.HasField("allocate"):
                raise InvalidSequence("the first message must be AllocateUtterance")
            allocate = first.allocate
            if not _UTTERANCE_ID.fullmatch(allocate.utterance_id):
                raise InvalidAudio("utterance_id must be 1-64 ASCII letters, digits, _ or -")
            utterance_id = allocate.utterance_id
            logger.info("received AllocateUtterance", extra={"utterance_id": utterance_id})
            self._validate_format(allocate.audio_format)
            reservation = await self._worker.allocate(utterance_id)
            state.accept()
            logger.info(
                "worker capacity reserved and native stream open; sending UtteranceAccepted",
                extra={"utterance_id": utterance_id},
            )
            await context.write(
                pb.RecognizeEvent(utterance_id=utterance_id, accepted=pb.UtteranceAccepted())
            )
            text = await self._recognize_audio(requests, context, utterance_id, reservation, state)
            state.complete()
            logger.info("sending final transcript", extra={"utterance_id": utterance_id})
            await context.write(
                pb.RecognizeEvent(utterance_id=utterance_id, final=pb.Transcript(text=text))
            )
        except asyncio.CancelledError:
            state.cancel()
            raise
        except InvalidAudio as exc:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except InvalidSequence as exc:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, str(exc))
        except (AudioLimitExceeded, WorkerFull) as exc:
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, str(exc))
        except WorkerUnavailable as exc:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
        except RecognitionTimeout as exc:
            await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, str(exc))
        except StreamCreationFailed as exc:
            logger.exception(
                "could not allocate recognition stream", extra={"utterance_id": utterance_id}
            )
            await context.abort(grpc.StatusCode.INTERNAL, str(exc))
        except Exception:
            logger.exception("recognition failed", extra={"utterance_id": utterance_id})
            await context.abort(grpc.StatusCode.INTERNAL, "recognition failed")
        finally:
            # Completed or canceled utterances keep their terminal state on cleanup.
            state.fail()
            if reservation is not None:
                logger.info(
                    "closing recognizer stream and releasing capacity",
                    extra={"utterance_id": utterance_id},
                )
                await asyncio.shield(self._worker.start_cleanup(reservation, utterance_id))
                logger.info(
                    "recognizer stream closed; capacity released",
                    extra={"utterance_id": utterance_id},
                )

    async def _recognize_audio(
        self,
        requests: AsyncIterator[pb.RecognizeRequest],
        context: grpc.aio.ServicerContext,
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
                    self._consume_audio(
                        context, utterance_id, reservation, state, audio_ready, reader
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

    async def _receive_audio(
        self,
        requests: AsyncIterator[pb.RecognizeRequest],
        utterance_id: str,
        state: Utterance,
        audio_ready: asyncio.Event,
        finalization: asyncio.Timeout,
    ) -> None:
        while (request := await self._read(requests)) is not None:
            if request.HasField("audio"):
                chunk = request.audio
                state.add_audio(chunk.sequence if chunk.HasField("sequence") else None, chunk.pcm)
                audio_ready.set()
                continue

            if not request.HasField("finish"):
                raise InvalidSequence("expected AudioChunk or FinishUtterance")
            finish = request.finish
            count = finish.expected_chunk_count if finish.HasField("expected_chunk_count") else None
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
        context: grpc.aio.ServicerContext,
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
                await context.write(
                    pb.RecognizeEvent(utterance_id=utterance_id, partial=pb.Transcript(text=text))
                )

    async def _read(
        self, requests: AsyncIterator[pb.RecognizeRequest]
    ) -> pb.RecognizeRequest | None:
        try:
            async with asyncio.timeout(self._settings.inactivity_seconds):
                return await anext(requests, None)
        except TimeoutError as exc:
            raise RecognitionTimeout("audio input timed out") from exc

    @staticmethod
    def _validate_format(audio: pb.AudioFormat) -> None:
        if (
            audio.sample_rate_hz != SAMPLE_RATE_HZ
            or audio.channels != CHANNELS
            or audio.encoding != pb.AUDIO_ENCODING_PCM_S16LE
        ):
            raise InvalidAudio("required audio format is mono 16 kHz signed PCM16 little-endian")
