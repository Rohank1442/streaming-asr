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
    WorkerFull,
    WorkerUnavailable,
)
from asr_worker.domain.utterance import BYTES_PER_SECOND, CHANNELS, SAMPLE_RATE_HZ, Utterance
from asr_worker.worker import InferenceWorker, NativeUtterance

logger = logging.getLogger(__name__)
_UTTERANCE_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


class RecognitionService:
    def __init__(self, worker: InferenceWorker, settings: WorkerSettings) -> None:
        self._worker = worker
        self._settings = settings

    async def recognize(
        self, requests: AsyncIterator[pb.RecognizeRequest], context: grpc.aio.ServicerContext
    ) -> AsyncIterator[pb.RecognizeEvent]:
        utterance_id = ""
        reservation: NativeUtterance | None = None
        state = Utterance(self._settings.max_audio_seconds * BYTES_PER_SECOND)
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
            reservation = self._worker.reserve()
            state.accept()
            logger.info(
                "worker capacity reserved; sending UtteranceAccepted",
                extra={"utterance_id": utterance_id},
            )
            yield pb.RecognizeEvent(utterance_id=utterance_id, accepted=pb.UtteranceAccepted())
            async for event in self._recognize_audio(requests, utterance_id, reservation, state):
                yield event
        except (asyncio.CancelledError, GeneratorExit):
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
        utterance_id: str,
        reservation: NativeUtterance,
        state: Utterance,
    ) -> AsyncIterator[pb.RecognizeEvent]:
        previous = ""
        while (request := await self._read(requests)) is not None:
            if request.HasField("audio"):
                chunk = request.audio
                state.add_audio(chunk.sequence if chunk.HasField("sequence") else None, chunk.pcm)
                if chunk.sequence == 0 or (chunk.sequence + 1) % 50 == 0:
                    logger.info(
                        "passing audio chunk to Sherpa",
                        extra={"utterance_id": utterance_id, "chunk_sequence": chunk.sequence},
                    )
                text = await self._worker.accept_audio(reservation, chunk.pcm)
                if chunk.sequence == 0 or (chunk.sequence + 1) % 50 == 0:
                    logger.info(
                        "Sherpa processed audio chunk",
                        extra={"utterance_id": utterance_id, "chunk_sequence": chunk.sequence},
                    )
                if text and text != previous:
                    previous = text
                    logger.info("sending partial transcript", extra={"utterance_id": utterance_id})
                    yield pb.RecognizeEvent(
                        utterance_id=utterance_id, partial=pb.Transcript(text=text)
                    )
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
            text = await self._finish(requests, reservation)
            state.complete()
            logger.info("sending final transcript", extra={"utterance_id": utterance_id})
            yield pb.RecognizeEvent(utterance_id=utterance_id, final=pb.Transcript(text=text))
            return

        raise InvalidSequence("request stream closed before FinishUtterance")

    async def _read(
        self, requests: AsyncIterator[pb.RecognizeRequest]
    ) -> pb.RecognizeRequest | None:
        try:
            async with asyncio.timeout(self._settings.inactivity_seconds):
                return await anext(requests, None)
        except TimeoutError as exc:
            raise RecognitionTimeout("audio input timed out") from exc

    async def _finish(
        self, requests: AsyncIterator[pb.RecognizeRequest], reservation: NativeUtterance
    ) -> str:
        try:
            async with asyncio.timeout(self._settings.finalization_seconds):
                if await anext(requests, None) is not None:
                    raise InvalidSequence("no messages are allowed after FinishUtterance")
                return await self._worker.finish(reservation)
        except TimeoutError as exc:
            raise RecognitionTimeout("utterance finalization timed out") from exc

    @staticmethod
    def _validate_format(audio: pb.AudioFormat) -> None:
        if (
            audio.sample_rate_hz != SAMPLE_RATE_HZ
            or audio.channels != CHANNELS
            or audio.encoding != pb.AUDIO_ENCODING_PCM_S16LE
        ):
            raise InvalidAudio("required audio format is mono 16 kHz signed PCM16 little-endian")
