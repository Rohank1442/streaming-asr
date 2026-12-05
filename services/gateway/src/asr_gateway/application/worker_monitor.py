"""Supervise discovery and staggered, finite concurrent GetStatus polls.

The directory supplies local eligibility without network I/O during allocation.
One task owns discovery; a dispatcher starts at most max_status_polls RPCs and
never polls an instance twice concurrently. Shutdown joins those owners before
the caller closes shared HTTP/gRPC clients in its composition.
"""

import asyncio
import logging
from contextlib import aclosing
from functools import partial
from types import TracebackType
from typing import Self

from asr_gateway.application.worker_directory import WorkerDirectory
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.errors import WorkerFailure
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_gateway.metrics import GatewayMetrics
from asr_gateway.ports.discovery import Discovery
from asr_gateway.ports.worker_client import WorkerClient

logger = logging.getLogger(__name__)


class WorkerMonitor:
    # Inject directory/client/discovery so scheduling tests need no etcd or model.
    def __init__(
        self,
        directory: WorkerDirectory,
        discovery: Discovery,
        client: WorkerClient,
        settings: GatewaySettings,
        *,
        metrics: GatewayMetrics | None = None,
    ) -> None:
        self.directory, self.discovery = directory, discovery
        self.client, self.settings = client, settings
        self.metrics = metrics
        self._wake = asyncio.Event()
        self._polls: dict[WorkerEndpoint, asyncio.Task[None]] = {}
        self._due: dict[WorkerEndpoint, float] = {}
        self._task: asyncio.Task[None] | None = None
        self._closing: asyncio.Task[None] | None = None

    # Include polls until their completion callback returns the bounded dispatcher slot.
    @property
    def poll_count(self) -> int:
        return len(self._polls)

    # Start only this dependency monitor, leaving production WebSocket composition for G8.
    async def __aenter__(self) -> Self:
        if self._task is not None or self._closing is not None:
            raise RuntimeError("worker monitor can start only once")
        self._task = asyncio.create_task(self._run(), name="gateway-worker-monitor")
        self._task.add_done_callback(self._observe)
        return self

    # Stop polling before its caller releases the HTTP client and reusable channels.
    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        await self.aclose()

    # Share physical task cleanup even if a shutdown waiter is cancelled.
    async def aclose(self) -> None:
        if self._closing is None:
            self._closing = asyncio.create_task(self._close(), name="worker-monitor-close")
            self._closing.add_done_callback(self._observe)
        await asyncio.shield(self._closing)

    # Own discovery, dispatcher and all outstanding poll tasks until they actually exit.
    async def _run(self) -> None:
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(self._discover(), name="worker-membership-watch")
                group.create_task(self._dispatch(), name="worker-status-dispatch")
        finally:
            self.directory.uncertain("worker_monitor_stopped")
            for task in self._polls.values():
                task.cancel()
            await asyncio.gather(*self._polls.values(), return_exceptions=True)

    # Atomically replace views, retire removed channels and stagger newly scheduled members.
    async def _discover(self) -> None:
        async with aclosing(self.discovery.snapshots()) as views:
            async for view in views:
                self.directory.apply(view)
                members = self.directory.members if self.directory.synchronized else ()
                now = self.directory.clock()
                spacing = self.settings.status_poll_ms / 1000 / max(len(members), 1)
                self._due = {
                    endpoint: self._due.get(endpoint, now + i * spacing)
                    for i, endpoint in enumerate(members)
                }
                for endpoint, task in tuple(self._polls.items()):
                    if endpoint not in members:
                        task.cancel()
                self._wake.set()
        raise RuntimeError("discovery stopped without a continuous membership view")

    # Submit only due, non-running endpoints; wait for a deadline or membership/completion signal.
    async def _dispatch(self) -> None:
        interval = self.settings.status_poll_ms / 1000
        while True:
            self._wake.clear()
            now = self.directory.clock()
            due = sorted(
                self._due, key=lambda endpoint: (self._due[endpoint], endpoint.instance_id)
            )
            for endpoint in due:
                if len(self._polls) >= self.settings.max_status_polls:
                    break
                if endpoint not in self._polls and self._due[endpoint] <= now:
                    self._due[endpoint] = now + interval
                    task = asyncio.create_task(self.poll(endpoint), name="worker-status-poll")
                    self._polls[endpoint] = task
                    task.add_done_callback(partial(self._poll_done, endpoint))
            waits = [
                value - self.directory.clock()
                for endpoint, value in self._due.items()
                if endpoint not in self._polls
            ]
            timeout = (
                max(0.001, min(waits))
                if waits and (len(self._polls) < self.settings.max_status_polls)
                else None
            )
            try:
                await asyncio.wait_for(self._wake.wait(), timeout)
            except TimeoutError:
                pass

    # Bound one status wait and reject obsolete/out-of-order results using its local poll ticket.
    async def poll(self, endpoint: WorkerEndpoint) -> None:
        ticket = self.directory.begin_poll(endpoint)
        if ticket is None:
            return
        try:
            async with asyncio.timeout(self.settings.status_rpc_timeout_ms / 1000):
                snapshot = await self.client.get_status(
                    endpoint, self.settings.status_rpc_timeout_ms / 1000
                )
            applied = self.directory.complete_poll(ticket, snapshot)
            if self.metrics is not None:
                self.metrics.inc("status_polls", "ok" if applied else "obsolete")
            logger.debug(
                "worker status poll completed",
                extra={
                    "event": "worker_status_polled",
                    "worker_instance_id": endpoint.instance_id,
                    "poll_generation": ticket.generation,
                    "poll_serial": ticket.serial,
                    "occupied_slots": snapshot.occupied_slots,
                    "capacity": snapshot.capacity,
                    "status_applied": applied,
                    "status_age_ms": max(0, self.directory.clock() - ticket.started_at) * 1000,
                },
            )
        except (WorkerFailure, TimeoutError):
            if self.metrics is not None:
                self.metrics.inc("status_polls", "error")
            self.directory.complete_poll(ticket, None)
            logger.debug(
                "worker status poll failed",
                extra={
                    "event": "worker_status_poll_failed",
                    "worker_instance_id": endpoint.instance_id,
                },
            )

    # A completion releases a dispatcher slot; unexpected errors disable admission immediately.
    def _poll_done(self, endpoint: WorkerEndpoint, task: asyncio.Task[None]) -> None:
        self._polls.pop(endpoint, None)
        if not task.cancelled() and task.exception() is not None:
            self.directory.uncertain("worker_status_monitor_failed")
            if self._task is not None:
                self._task.cancel()
            self._observe(task)
        self._wake.set()

    # Observe background failures so lifecycle errors are visible rather than silently swallowed.
    @staticmethod
    def _observe(task: asyncio.Task[None]) -> None:
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error(
                "worker monitor failed", exc_info=error, extra={"event": "worker_monitor_failed"}
            )

    # Join the shared owner without mistaking its requested cancellation for shutdown failure.
    async def _close(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        self.directory.uncertain("worker_monitor_stopped")
