"""Opt-in, allocation-only timestamps shared by gateway and worker.

The context is scoped to a single allocation, not to regular audio processing.
On the local Python 3.11 Windows benchmark, perf_counter_ns uses the same
system performance counter across processes. Do not subtract it across hosts.
"""

import logging
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter_ns


@dataclass
class AllocationTrace:
    """One bounded set of named boundary timestamps, without audio or transcript data."""

    utterance_id: str
    worker_instance_id: str | None = None
    attempt_id: str | None = None
    times: dict[str, int] = field(default_factory=dict)
    details: dict[str, str | int | float | bool | None] = field(default_factory=dict)

    def mark(self, name: str) -> None:
        self.times[name] = perf_counter_ns()

    def emit(self, logger: logging.Logger, event: str, **fields: object) -> None:
        logger.info(
            event.replace("_", " "),
            extra={
                "event": event,
                "utterance_id": self.utterance_id,
                "worker_instance_id": self.worker_instance_id,
                "attempt_id": self.attempt_id,
                "allocation_diagnostic": {
                    "clock": "perf_counter_ns",
                    "times_ns": self.times.copy(),
                    **self.details,
                    **fields,
                },
            },
        )


# Propagate only diagnostic context across existing port calls, not serving policy.
current_allocation: ContextVar[AllocationTrace | None] = ContextVar(
    "current_allocation", default=None
)
