"""Assemble the worker and bind its local gRPC listener."""

import asyncio
import logging
from functools import partial

import grpc

from asr_contracts.v1.rpc import register_worker_handlers
from asr_worker.config import WorkerSettings
from asr_worker.domain.lifecycle import WorkerLifecycle
from asr_worker.grpc_service import RecognitionService
from asr_worker.inference_coordinator import InferenceCoordinator
from asr_worker.inference_executor import InferenceExecutor
from asr_worker.recognition_session import RecognitionApplication
from asr_worker.worker import InferenceWorker

MAX_MESSAGE_BYTES = 1024 * 1024
logger = logging.getLogger(__name__)


def make_server(worker: InferenceWorker, settings: WorkerSettings) -> grpc.aio.Server:
    server = grpc.aio.server(
        options=(
            ("grpc.so_reuseport", 0),
            ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
            ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
        ),
        # Leave room for status requests and structured allocation rejections.
        maximum_concurrent_rpcs=settings.capacity + 8,
    )
    service = RecognitionService(RecognitionApplication(worker, settings))
    register_worker_handlers(server, service.recognize, service.get_status)
    return server


async def serve(settings: WorkerSettings) -> None:
    lifecycle = WorkerLifecycle()
    cleanup_complete = False
    try:
        from asr_worker.sherpa import SherpaRecognizer

        async with InferenceExecutor() as executor:
            logger.info("loading Sherpa model from %s", settings.model_dir)
            recognizer = await executor.run(partial(SherpaRecognizer, settings.model_dir))
            logger.info("Sherpa model loaded; creating gRPC worker")
            coordinator = InferenceCoordinator(recognizer, executor, settings.batch_policy)
            worker = InferenceWorker(coordinator, settings.capacity, lifecycle)
            server = make_server(worker, settings)
            server.add_insecure_port(settings.address)
            await server.start()
            lifecycle.mark_ready()
            logger.info("worker listening on %s", settings.address)
            try:
                await server.wait_for_termination()
            finally:
                lifecycle.start_draining()
                await server.stop(settings.shutdown_grace_seconds)
                await worker.wait_for_cleanup()
                await coordinator.wait_for_idle()
                cleanup_complete = True
    except asyncio.CancelledError:
        # Ctrl+C cancels the serve task even when the drain finishes successfully.
        if cleanup_complete:
            lifecycle.mark_stopped()
        else:
            lifecycle.mark_failed()
        raise
    except Exception:
        lifecycle.mark_failed()
        raise
    else:
        lifecycle.mark_stopped()
