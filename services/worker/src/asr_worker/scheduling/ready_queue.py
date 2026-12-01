"""FIFO membership for utterances whose native streams are ready to decode."""

from collections import OrderedDict
from collections.abc import Hashable
from typing import Generic, TypeVar

Handle = TypeVar("Handle", bound=Hashable)


class ReadyQueue(Generic[Handle]):
    """Owned by the worker event loop. Keys identify individual reservations."""

    def __init__(self) -> None:
        self._ready: OrderedDict[Handle, float] = OrderedDict()

    def __len__(self) -> int:
        return len(self._ready)

    @property
    def oldest_ready_at(self) -> float | None:
        return next(iter(self._ready.values()), None)

    def enqueue(self, handle: Handle, *, ready_at: float) -> bool:
        """Record verified readiness at a monotonic timestamp in seconds."""
        if handle in self._ready:
            return False
        self._ready[handle] = ready_at
        return True

    def discard(self, handle: Handle) -> bool:
        """Remove a handle without affecting the order of other entries."""
        return self._ready.pop(handle, None) is not None

    def take_oldest(self, limit: int) -> list[Handle]:
        return [self._ready.popitem(last=False)[0] for _ in range(min(limit, len(self._ready)))]
