"""Assemble the worker and bind its local gRPC listener."""

import asyncio
import logging
from contextlib import AsyncExitStack
from functools import partial
from uuid import uuid4

import grpc

from asr_contracts.v1.rpc import register_worker_handlers
from asr_worker.config import WorkerSettings
from asr_worker.domain.lifecycle import WorkerLifecycle, WorkerState
from asr_worker.grpc_service import RecognitionService
from asr_worker.inference_coordinator import InferenceCoordinator
from asr_worker.inference_executor import InferenceExecutor
from asr_worker.recognition_session import RecognitionApplication
from asr_worker.runtime import run_worker
from asr_worker.worker import InferenceWorker
from asr_worker.worker_registration import WorkerRegistration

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
    instance_id = uuid4().hex
    context = {"instance_id": instance_id}
    try:
        from asr_worker.sherpa import SherpaRecognizer

        async with AsyncExitStack() as resources:
            executor = await resources.enter_async_context(InferenceExecutor())
            logger.info("loading Sherpa model from %s", settings.model_dir, extra=context)
            recognizer = await executor.run(partial(SherpaRecognizer, settings.model_dir))
            logger.info("Sherpa model loaded; creating gRPC worker", extra=context)
            coordinator = InferenceCoordinator(recognizer, executor, settings.batch_policy)
            worker = InferenceWorker(coordinator, settings.capacity, lifecycle)
            registration = None
            if settings.etcd_endpoint is not None:
                import httpx

                from asr_worker.etcd_registrar import EtcdLeaseRegistry

                client = await resources.enter_async_context(
                    httpx.AsyncClient(
                        base_url=settings.etcd_endpoint, timeout=None, trust_env=False
                    )
                )
                registration = WorkerRegistration(
                    EtcdLeaseRegistry(client),
                    instance_id=instance_id,
                    address=settings.registration_address,
                    ttl_seconds=settings.etcd_lease_ttl_seconds,
                    renew_interval_seconds=settings.etcd_renew_interval_seconds,
                    request_timeout_seconds=settings.etcd_request_timeout_seconds,
                )

            async def wait_for_cleanup() -> None:
                await worker.wait_for_cleanup()
                await coordinator.wait_for_idle()

            await run_worker(
                make_server(worker, settings),
                lifecycle,
                settings,
                instance_id=instance_id,
                active_since=lambda: executor.active_since,
                wait_for_cleanup=wait_for_cleanup,
                registration=registration,
            )
    except (asyncio.CancelledError, Exception):
        if lifecycle.state not in (WorkerState.FAILED, WorkerState.STOPPED):
            lifecycle.mark_failed()
        raise
