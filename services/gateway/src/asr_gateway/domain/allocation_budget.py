"""One local monotonic budget shared by allocation attempts and their owner."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter


@dataclass(frozen=True, slots=True)
class AllocationBudget:
    deadline: float
    clock: Callable[[], float] = perf_counter

    def __post_init__(self) -> None:
        if not math.isfinite(self.deadline):
            raise ValueError("allocation deadline must be finite")

    # Capture the deadline once at flow creation; retries never restart this budget.
    @classmethod
    def start(
        cls, duration: float, clock: Callable[[], float] = perf_counter
    ) -> "AllocationBudget":
        return cls(clock() + duration, clock)

    # All comparisons stay in the budget's clock domain, including injected test clocks.
    def remaining(self) -> float:
        return self.deadline - self.clock()

    def expired(self) -> bool:
        return self.remaining() <= 0

    # The existing per-attempt allowance cannot exceed the remaining overall budget.
    def attempt_deadline(self, allowance: float) -> float:
        return min(self.deadline, self.clock() + allowance)
