"""Choose when and how many ready streams to decode together.

The coordinator asks this FIFO policy for the next dispatch time and selects
up to its configured batch size. The policy does not run native inference.
"""

import math
from dataclasses import dataclass

from asr_worker.scheduling.ready_queue import Handle, ReadyQueue


@dataclass(frozen=True, slots=True)
class FifoBatchPolicy:
    max_batch_size: int = 4
    batch_wait_ms: float = 0.0

    # Validate the batch cap and intentional wait before the coordinator starts using this
    # scheduling policy.
    def __post_init__(self) -> None:
        if type(self.max_batch_size) is not int or self.max_batch_size < 1:
            raise ValueError("max_batch_size must be a positive integer")
        if not math.isfinite(self.batch_wait_ms) or self.batch_wait_ms < 0:
            raise ValueError("batch_wait_ms must be finite and nonnegative")

    # Choose the current time for a full batch or the oldest stream's wait deadline for a smaller
    # batch. The dispatcher decides how long to sleep.
    def next_dispatch_at(self, queue: ReadyQueue[Handle], *, now: float) -> float | None:
        """Return now or a future dispatch time in monotonic seconds, if work is queued."""
        oldest = queue.oldest_ready_at
        if oldest is None:
            return None
        if len(queue) >= self.max_batch_size:
            return now
        return max(now, oldest + self.batch_wait_ms / 1_000)

    # Remove the oldest ready streams once dispatch is due, up to the configured cap, for
    # _run_batch() to submit.
    def take_batch(self, queue: ReadyQueue[Handle], *, now: float) -> list[Handle]:
        """Take ready entries in order once the batch is full or its wait has elapsed."""
        dispatch_at = self.next_dispatch_at(queue, now=now)
        if dispatch_at is None or now < dispatch_at:
            return []
        return queue.take_oldest(self.max_batch_size)
