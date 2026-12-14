"""Assemble and start one worker process.

Create the dedicated executor, shared Sherpa recognizer, inference coordinator,
and recognition application, then register their gRPC handlers and run the
worker lifecycle. This is where the separate components are connected.
"""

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
from asr_worker.log_context import worker_instance_id
from asr_worker.metrics import WorkerMetrics
from asr_worker.model_profiles import model_files
from asr_worker.recognition_session import RecognitionApplication
from asr_worker.runtime import run_worker
from asr_worker.worker import InferenceWorker
from asr_worker.worker_registration import WorkerRegistration

MAX_MESSAGE_BYTES = 1024 * 1024
logger = logging.getLogger(__name__)


# Build the gRPC server and register recognition/status handlers around the application. Called by
# serve() after inference dependencies are assembled.
def make_server(
    application: RecognitionApplication,
    settings: WorkerSettings,
    metrics: WorkerMetrics | None = None,
) -> grpc.aio.Server:
    server = grpc.aio.server(
        options=(
            ("grpc.so_reuseport", 0),
            ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES),
            ("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
        ),
        # Leave room for status requests and structured allocation rejections.
        maximum_concurrent_rpcs=settings.capacity + 8,
    )
    service = RecognitionService(application, metrics)
    register_worker_handlers(server, service.recognize, service.get_status)
    return server


# Assemble and own the worker's dependencies, load Sherpa through the executor, and enter
# run_worker(). The exit stack closes resources after RPC and native cleanup finish.
async def serve(settings: WorkerSettings) -> None:
    lifecycle = WorkerLifecycle()
    instance_id = uuid4().hex
    token = worker_instance_id.set(instance_id)
    context = {"instance_id": instance_id}
    try:
        logger.info(
            "assembling worker; one shared recognizer with a native stream per utterance",
            extra={
                **context,
                "event": "worker_starting",
                "state": lifecycle.state.name,
                "capacity": settings.capacity,
                "max_batch_size": settings.batch_policy.max_batch_size,
                "batch_wait_ms": settings.batch_policy.batch_wait_ms,
                "max_pending_audio_ms": settings.max_pending_audio_ms,
            },
        )
        from asr_worker.sherpa import SherpaRecognizer

        async with AsyncExitStack() as resources:
            executor = await resources.enter_async_context(InferenceExecutor())
            logger.info(
                "loading Sherpa model from %s on the inference executor",
                settings.model_dir,
                extra={
                    **context,
                    "event": "model_loading",
                    "model_profile": settings.model_profile,
                    "model_directory": str(settings.model_dir),
                    "model_files": model_files("int8-encoder", settings.model_profile),
                },
            )
            recognizer = await executor.run(
                partial(SherpaRecognizer, settings.model_dir, settings.model_profile)
            )
            logger.info(
                "Sherpa model loaded; creating gRPC worker",
                extra={**context, "event": "model_loaded"},
            )
            metrics = WorkerMetrics() if settings.metrics_port is not None else None
            coordinator = InferenceCoordinator(recognizer, executor, settings.batch_policy, metrics)
            worker = InferenceWorker(coordinator, settings.capacity, lifecycle)
            application = RecognitionApplication(worker, settings, metrics)
            if settings.metrics_port is not None and metrics is not None:
                from asr_worker.metrics_endpoint import serve_metrics

                await resources.enter_async_context(
                    serve_metrics(
                        settings.metrics_port,
                        metrics,
                        application.status,
                        lambda: executor.active_since,
                    )
                )
                logger.info(
                    "worker metrics listening on 127.0.0.1:%s",
                    settings.metrics_port,
                    extra={"event": "metrics_listening"},
                )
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

            # Wait for owned stream cleanup and the coordinator's dispatcher before runtime shutdown
            # can finish.
            async def wait_for_cleanup() -> None:
                await worker.wait_for_cleanup()
                await coordinator.wait_for_idle()

            await run_worker(
                make_server(application, settings, metrics),
                lifecycle,
                settings,
                instance_id=instance_id,
                active_since=lambda: executor.active_since,
                wait_for_cleanup=wait_for_cleanup,
                registration=registration,
                metrics=metrics,
            )
    except (asyncio.CancelledError, Exception):
        if lifecycle.state not in (WorkerState.FAILED, WorkerState.STOPPED):
            lifecycle.mark_failed()
        raise
    finally:
        worker_instance_id.reset(token)
