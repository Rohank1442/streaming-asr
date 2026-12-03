"""Supervise worker startup, readiness, health, and shutdown.

Start the gRPC listener and optional discovery lease, watch for stalled native
inference, and drain accepted utterances and cleanup before stopping.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Protocol

from asr_worker.config import WorkerSettings
from asr_worker.domain.lifecycle import WorkerLifecycle
from asr_worker.metrics import WorkerMetrics
from asr_worker.worker_registration import WorkerRegistration

logger = logging.getLogger(__name__)


class WorkerServer(Protocol):
    # Define listener binding so the runtime can check the selected port before publishing
    # readiness.
    def add_insecure_port(self, address: str) -> int: ...

    # Define asynchronous listener startup behind the runtime's replaceable server boundary.
    async def start(self) -> None: ...

    # Define the server-lifetime wait supervised alongside discovery renewal and inference progress.
    async def wait_for_termination(self) -> bool: ...

    # Define listener shutdown with an optional grace period for draining accepted RPCs.
    async def stop(self, grace: float | None) -> None: ...


class InferenceStalled(RuntimeError):
    """A submitted native call exceeded the configured stall threshold."""


# Poll the active native submission's age and fail supervision when it exceeds the configured stall
# threshold.
async def watch_inference(
    active_since: Callable[[], float | None], *, poll_seconds: float, stall_seconds: float
) -> None:
    loop = asyncio.get_running_loop()
    while True:
        await asyncio.sleep(poll_seconds)
        started_at = active_since()
        if started_at is not None and loop.time() - started_at >= stall_seconds:
            raise InferenceStalled(f"native inference call exceeded {stall_seconds:g} seconds")


# Start the listener and optional lease before readiness, supervise their lifetime, then drain RPCs
# and native cleanup through one shutdown path.
async def run_worker(
    server: WorkerServer,
    lifecycle: WorkerLifecycle,
    settings: WorkerSettings,
    *,
    instance_id: str,
    active_since: Callable[[], float | None],
    wait_for_cleanup: Callable[[], Awaitable[None]],
    registration: WorkerRegistration | None = None,
    metrics: WorkerMetrics | None = None,
) -> None:
    """Wait for shutdown or a supervisor failure, then drain through one path."""
    ready = False
    failed = False
    tasks: list[asyncio.Task[None]] = []
    context = {"instance_id": instance_id}

    # Adapt the server's termination wait into a supervisor task so listener shutdown wakes
    # run_worker().
    async def wait_for_server() -> None:
        await server.wait_for_termination()

    try:
        if server.add_insecure_port(settings.address) != settings.port:
            raise RuntimeError(f"could not bind worker listener at {settings.address}")
        await server.start()
        logger.info(
            "gRPC listener bound at %s; completing startup before admitting utterances",
            settings.address,
            extra={**context, "event": "grpc_listening"},
        )
        if registration is not None:
            await registration.register()
            tasks.append(asyncio.create_task(registration.maintain()))
        lifecycle.mark_ready()
        ready = True
        logger.info(
            "worker listening on %s", settings.address, extra={**context, "event": "worker_ready"}
        )
        tasks.append(asyncio.create_task(wait_for_server()))
        tasks.append(
            asyncio.create_task(
                watch_inference(
                    active_since,
                    poll_seconds=settings.watchdog_interval_seconds,
                    stall_seconds=settings.inference_stall_seconds,
                )
            )
        )
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in tasks:
            if task in done:
                task.result()
    except Exception as exc:
        failed = True
        stalled = isinstance(exc, InferenceStalled)
        if stalled and metrics is not None:
            metrics.native_stall()
        logger.exception(
            "worker runtime failed",
            extra={**context, "event": "inference_stalled" if stalled else "worker_failed"},
        )
        raise
    finally:
        if ready:
            lifecycle.start_draining()
            logger.info(
                "worker draining; rejecting new allocations and allowing accepted RPCs %.3f s",
                settings.shutdown_grace_seconds,
                extra={**context, "event": "worker_draining", "state": lifecycle.state.name},
            )
        else:
            lifecycle.mark_failed()
        try:
            try:
                await server.stop(settings.shutdown_grace_seconds if ready else None)
                logger.info("gRPC listener stopped", extra={**context, "event": "grpc_stopped"})
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                if registration is not None:
                    await registration.close()
            logger.info(
                "waiting for owned stream cleanup and any outstanding native work",
                extra={**context, "event": "worker_cleanup_waiting"},
            )
            await wait_for_cleanup()
        except BaseException:
            lifecycle.mark_failed()
            raise
        if ready and not failed:
            lifecycle.mark_stopped()
            logger.info("worker stopped", extra={**context, "event": "worker_stopped"})
        else:
            lifecycle.mark_failed()
