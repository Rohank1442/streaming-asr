"""Keep ready native streams in FIFO order without duplicate membership.

The coordinator enqueues streams after a readiness check, removes cancelled
work, and takes the oldest eligible streams for each decode batch. This queue
contains stream handles, not buffered PCM chunks.
"""

from collections import OrderedDict
from collections.abc import Hashable
from typing import Generic, TypeVar

Handle = TypeVar("Handle", bound=Hashable)


class ReadyQueue(Generic[Handle]):
    """Owned by the worker event loop. Keys identify individual reservations."""

    # Create an ordered mapping of stream handles to ready timestamps for the coordinator's FIFO
    # scheduling.
    def __init__(self) -> None:
        self._ready: OrderedDict[Handle, float] = OrderedDict()

    # Expose queue depth for batch fullness decisions, status snapshots, and metrics.
    def __len__(self) -> int:
        return len(self._ready)

    # Expose the oldest stream's enqueue time so the batch policy can bound intentional waiting.
    @property
    def oldest_ready_at(self) -> float | None:
        return next(iter(self._ready.values()), None)

    # Add verified-ready work once while preserving FIFO order, preventing duplicate stream entries
    # in a batch.
    def enqueue(self, handle: Handle, *, ready_at: float) -> bool:
        """Record verified readiness at a monotonic timestamp in seconds."""
        if handle in self._ready:
            return False
        self._ready[handle] = ready_at
        return True

    # Remove a stream if it is still queued when processing ends or cleanup cancels its future work.
    def discard(self, handle: Handle) -> bool:
        """Remove a handle without affecting the order of other entries."""
        return self._ready.pop(handle, None) is not None

    # Remove up to the requested number of oldest handles to form the batch chosen by the scheduling
    # policy.
    def take_oldest(self, limit: int) -> list[Handle]:
        return [self._ready.popitem(last=False)[0] for _ in range(min(limit, len(self._ready)))]
