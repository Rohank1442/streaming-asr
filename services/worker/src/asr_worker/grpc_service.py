"""Adapt the gRPC recognition and status methods to the worker application.

Convert incoming Protobuf messages into Allocate, Audio, and Finish requests;
pass them to RecognitionApplication; and write acceptance and transcript events
back as Protobuf responses. Convert application failures into gRPC statuses.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing

import grpc
from asr_contracts.allocation_diagnostics import current_allocation
from asr_contracts.v1 import recognition_pb2 as pb

from asr_worker.domain.errors import (
    AudioLimitExceeded,
    InferenceFailed,
    InvalidAudio,
    InvalidSequence,
    RecognitionTimeout,
    StreamCreationFailed,
    WorkerFull,
    WorkerUnavailable,
)
from asr_worker.domain.lifecycle import WorkerState
from asr_worker.metrics import WorkerMetrics
from asr_worker.recognition_session import (
    Allocate,
    Audio,
    EventKind,
    Finish,
    RecognitionApplication,
    RecognitionEvent,
    Request,
)

logger = logging.getLogger(__name__)
_LIFECYCLE_STATES = {
    WorkerState.STARTING: pb.WORKER_LIFECYCLE_STATE_STARTING,
    WorkerState.READY: pb.WORKER_LIFECYCLE_STATE_READY,
    WorkerState.DRAINING: pb.WORKER_LIFECYCLE_STATE_DRAINING,
    WorkerState.STOPPED: pb.WORKER_LIFECYCLE_STATE_STOPPED,
    WorkerState.FAILED: pb.WORKER_LIFECYCLE_STATE_FAILED,
}


# Translate ordered Protobuf requests into Allocate, Audio, and Finish values so application logic
# can run independently of gRPC.
async def _map_requests(
    requests: AsyncIterator[pb.RecognizeRequest],
) -> AsyncGenerator[Request, None]:
    async for request in requests:
        if request.HasField("allocate"):
            allocate = request.allocate
            audio = allocate.audio_format
            yield Allocate(
                allocate.utterance_id,
                audio.sample_rate_hz,
                audio.channels,
                audio.encoding == pb.AUDIO_ENCODING_PCM_S16LE,
            )
        elif request.HasField("audio"):
            chunk = request.audio
            yield Audio(chunk.sequence if chunk.HasField("sequence") else None, chunk.pcm)
        elif request.HasField("finish"):
            finish = request.finish
            yield Finish(
                finish.expected_chunk_count if finish.HasField("expected_chunk_count") else None
            )
        else:
            raise InvalidSequence("recognition request payload is required")


# Translate an application acceptance or transcript event into its Protobuf response for the caller.
def _map_event(event: RecognitionEvent) -> pb.RecognizeEvent:
    if event.kind is EventKind.ACCEPTED:
        return pb.RecognizeEvent(utterance_id=event.utterance_id, accepted=pb.UtteranceAccepted())
    transcript = pb.Transcript(text=event.text)
    if event.kind is EventKind.PARTIAL:
        return pb.RecognizeEvent(utterance_id=event.utterance_id, partial=transcript)
    return pb.RecognizeEvent(utterance_id=event.utterance_id, final=transcript)


class RecognitionService:
    # Connect the transport adapter to the recognition application and optional RPC outcome metrics.
    def __init__(
        self, application: RecognitionApplication, metrics: WorkerMetrics | None = None
    ) -> None:
        self._application = application
        self._metrics = metrics

    # Handle one utterance's bidirectional RPC, delegate its lifecycle to the application, and map
    # failures to gRPC statuses.
    async def recognize(
        self, requests: AsyncIterator[pb.RecognizeRequest], context: grpc.aio.ServicerContext
    ) -> None:
        utterance_id = ""

        # Write each application event to the response stream and remember its utterance ID for the
        # terminal handler log.
        async def emit(event: RecognitionEvent) -> None:
            nonlocal utterance_id
            utterance_id = event.utterance_id
            response = _map_event(event)
            trace = current_allocation.get() if event.kind is EventKind.ACCEPTED else None
            if trace is not None:
                trace.mark("response_write_started")
            await context.write(response)
            if trace is not None:
                trace.mark("response_write_returned")

        code = grpc.StatusCode.OK
        logger.debug("Recognize RPC opened", extra={"event": "rpc_started"})
        try:
            async with aclosing(_map_requests(requests)) as mapped:
                await self._application.recognize(mapped, emit)
        except asyncio.CancelledError:
            code = grpc.StatusCode.CANCELLED
            raise
        except InvalidAudio as exc:
            code = grpc.StatusCode.INVALID_ARGUMENT
            await context.abort(code, str(exc))
        except InvalidSequence as exc:
            code = grpc.StatusCode.FAILED_PRECONDITION
            await context.abort(code, str(exc))
        except (AudioLimitExceeded, WorkerFull) as exc:
            code = grpc.StatusCode.RESOURCE_EXHAUSTED
            await context.abort(code, str(exc))
        except WorkerUnavailable as exc:
            code = grpc.StatusCode.UNAVAILABLE
            await context.abort(code, str(exc))
        except RecognitionTimeout as exc:
            code = grpc.StatusCode.DEADLINE_EXCEEDED
            await context.abort(code, str(exc))
        except StreamCreationFailed as exc:
            code = grpc.StatusCode.INTERNAL
            await context.abort(code, str(exc))
        except InferenceFailed:
            code = grpc.StatusCode.INTERNAL
            await context.abort(code, "recognition failed")
        except Exception:
            code = grpc.StatusCode.INTERNAL
            logger.exception("unexpected recognition RPC failure")
            await context.abort(code, "recognition failed")
        finally:
            logger.info(
                "Recognize handler finished with %s",
                code.name,
                extra={
                    "event": "rpc_finished",
                    "utterance_id": utterance_id,
                    "status_code": code.name,
                },
            )
            if self._metrics is not None:
                self._metrics.recognition_finished(code.name.lower())

    # Return an event loop load snapshot for worker selection and health checks while inference
    # continues on the native executor.
    async def get_status(
        self, _request: pb.GetStatusRequest, _context: grpc.aio.ServicerContext
    ) -> pb.GetStatusResponse:
        snapshot = self._application.status()
        logger.debug(
            "GetStatus sampled event loop state",
            extra={
                "event": "status_sampled",
                "state": snapshot.state.name,
                "capacity": snapshot.capacity,
                "occupied_slots": snapshot.occupied_slots,
                "pending_audio_bytes": snapshot.pending_audio_bytes,
                "ready_queue_depth": snapshot.ready_queue_depth,
                "active_batch_size": snapshot.active_batch_size,
            },
        )
        return pb.GetStatusResponse(
            state=_LIFECYCLE_STATES[snapshot.state],
            capacity=snapshot.capacity,
            occupied_slots=snapshot.occupied_slots,
            pending_audio_bytes=snapshot.pending_audio_bytes,
            ready_queue_depth=snapshot.ready_queue_depth,
            active_batch_size=snapshot.active_batch_size,
        )
