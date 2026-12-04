"""Own a finite, event-loop-local set of channels keyed by worker process identity.

Each RPC holds a lease until its actual gRPC completion callback. Retirement
blocks new calls but lets existing calls finish. Closing channels still count
toward the ceiling; explicit process shutdown cancels outstanding calls.
Discovery, rather than an unbounded tombstone set here, owns membership validity.
"""

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass

import grpc

from asr_gateway.domain.errors import WorkerFailure
from asr_gateway.domain.worker_snapshot import WorkerEndpoint

logger = logging.getLogger(__name__)


# Bound individual wire messages just as the existing worker server does.
def create_channel(address: str) -> grpc.aio.Channel:
    return grpc.aio.insecure_channel(
        address,
        options=(
            ("grpc.max_send_message_length", 1024 * 1024),
            ("grpc.max_receive_message_length", 1024 * 1024),
        ),
    )


@dataclass(eq=False)
class _Entry:
    endpoint: WorkerEndpoint
    channel: grpc.aio.Channel
    references: int = 0
    retiring: bool = False
    closing: asyncio.Task[None] | None = None


class ChannelLease:
    # Keep one RPC reference distinct from every other RPC sharing its channel.
    def __init__(self, pool: "WorkerChannelPool", entry: _Entry) -> None:
        self._pool, self._entry = pool, entry
        self.channel = entry.channel
        self._released = False

    # Release exactly once, normally from the actual RPC completion callback.
    def release(self) -> None:
        if not self._released:
            self._released = True
            self._pool._release(self._entry)


class WorkerChannelPool:
    # Inject channel construction for deterministic physical-close tests.
    def __init__(
        self,
        max_channels: int,
        factory: Callable[[str], grpc.aio.Channel] = create_channel,
    ) -> None:
        if type(max_channels) is not int or max_channels < 1:
            raise ValueError("max_channels must be a positive integer")
        self._limit, self._factory = max_channels, factory
        self._entries: dict[WorkerEndpoint, _Entry] = {}
        self._shutdown: asyncio.Task[None] | None = None

    # Include retired and physically closing channels in the finite process ceiling.
    @property
    def channel_count(self) -> int:
        return len(self._entries)

    # Expose local RPC ownership for diagnostics; this is not remote worker occupancy.
    @property
    def active_calls(self) -> int:
        return sum(entry.references for entry in self._entries.values())

    # Reserve without awaiting, so event-loop callers cannot race the channel ceiling.
    def acquire(self, endpoint: WorkerEndpoint) -> ChannelLease:
        if self._shutdown is not None:
            raise WorkerFailure("UNAVAILABLE", "worker channels are shutting down")
        entry = self._entries.get(endpoint)
        if entry is not None and entry.retiring:
            raise WorkerFailure("UNAVAILABLE", "worker channel is retiring", retryable=True)
        if entry is None:
            if len(self._entries) >= self._limit:
                raise WorkerFailure(
                    "RESOURCE_EXHAUSTED", "worker channel limit reached", retryable=True
                )
            entry = _Entry(endpoint, self._factory(endpoint.address))
            self._entries[endpoint] = entry
            self._log("worker_channel_created", entry)
        entry.references += 1
        return ChannelLease(self, entry)

    # Membership removal does not prove that a healthy, already-running RPC is dead.
    def retire(self, endpoint: WorkerEndpoint) -> None:
        entry = self._entries.get(endpoint)
        if entry is not None:
            entry.retiring = True
            self._log("worker_channel_retired", entry)
            if entry.references == 0:
                self._start_close(entry)

    # Cancel all channels at process shutdown; cancelling a waiter cannot interrupt ownership.
    async def aclose(self) -> None:
        if self._shutdown is None:
            self._shutdown = asyncio.create_task(self._close_all(), name="worker-channel-shutdown")
            self._shutdown.add_done_callback(self._observe_shutdown)
        await asyncio.shield(self._shutdown)

    # A completed RPC may trigger the deferred close of its retired channel.
    def _release(self, entry: _Entry) -> None:
        entry.references -= 1
        if entry.references < 0:
            raise RuntimeError("worker channel reference released twice")
        if entry.retiring and entry.references == 0:
            self._start_close(entry)

    # Keep one physical close owner even when retirement, callbacks and shutdown overlap.
    def _start_close(self, entry: _Entry) -> asyncio.Task[None]:
        if entry.closing is None:
            entry.closing = asyncio.create_task(self._close(entry), name="worker-channel-close")
            entry.closing.add_done_callback(self._observe_close)
        return entry.closing

    # Remove a slot only after close returns; a failed close remains counted and fails shutdown.
    async def _close(self, entry: _Entry) -> None:
        await entry.channel.close()
        if self._entries.get(entry.endpoint) is entry:
            del self._entries[entry.endpoint]
        self._log("worker_channel_closed", entry)

    # Explicit shutdown, unlike membership retirement, may interrupt active streams.
    async def _close_all(self) -> None:
        tasks = []
        for entry in tuple(self._entries.values()):
            entry.retiring = True
            tasks.append(self._start_close(entry))
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result

    # Observe background close failures immediately instead of losing task exceptions.
    @staticmethod
    def _observe_close(task: asyncio.Task[None]) -> None:
        if not task.cancelled() and task.exception() is not None:
            logger.error(
                "worker channel close failed",
                exc_info=task.exception(),
                extra={"event": "worker_channel_close_failed"},
            )

    # Close tasks log failures; retrieve the shared owner's exception even if its waiter cancelled.
    @staticmethod
    def _observe_shutdown(task: asyncio.Task[None]) -> None:
        if not task.cancelled():
            task.exception()

    # Log process identity and ownership without request bodies or recognition text.
    def _log(self, event: str, entry: _Entry) -> None:
        logger.debug(
            event.replace("_", " "),
            extra={
                "event": event,
                "worker_instance_id": entry.endpoint.instance_id,
                "worker_address": entry.endpoint.address,
                "channel_count": self.channel_count,
                "channel_references": entry.references,
            },
        )
