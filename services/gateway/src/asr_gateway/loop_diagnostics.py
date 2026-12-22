"""Bounded, opt-in measurements of synchronous event-loop work (never across await)."""

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from threading import get_native_id
from time import perf_counter_ns, thread_time_ns


class LoopDiagnostics:
    """Aggregate non-overlapping spans on the loop; leave other loop work unattributed."""

    def __init__(
        self,
        *,
        wall_clock: Callable[[], int] = perf_counter_ns,
        cpu_clock: Callable[[], int] = thread_time_ns,
    ) -> None:
        self.enabled = False
        self.thread_id: int | None = None
        self._wall, self._cpu = wall_clock, cpu_clock
        self._start_wall = self._start_cpu = 0
        self._stats: dict[str, list[int]] = {}
        self._disabled: AbstractContextManager[None] = nullcontext()
        self._active = False

    def start(self) -> None:
        """Capture the OS TID from inside the actual running event loop."""
        self.thread_id = get_native_id()
        self._start_wall, self._start_cpu = self._wall(), self._cpu()
        self.enabled = True

    def measure(self, operation: str) -> AbstractContextManager[None]:
        # Nested operations are included only in their outer span, never counted twice.
        return self._span(operation) if self.enabled and not self._active else self._disabled

    @contextmanager
    def _span(self, operation: str) -> Iterator[None]:
        self._active = True
        wall, cpu = self._wall(), self._cpu()
        try:
            yield
        finally:
            elapsed_cpu, elapsed_wall = self._cpu() - cpu, self._wall() - wall
            self._active = False
            stats = self._stats.setdefault(operation, [0, 0, 0, 0, 0])
            stats[0] += 1
            stats[1] += elapsed_wall
            stats[2] = max(stats[2], elapsed_wall)
            stats[3] += elapsed_cpu
            stats[4] = max(stats[4], elapsed_cpu)

    def take(self) -> dict[str, object]:
        """Report actual window length and total loop CPU, not summed coroutine latency."""
        wall, cpu = self._wall(), self._cpu()
        seconds = max((wall - self._start_wall) / 1e9, 1e-9)
        total_cpu = (cpu - self._start_cpu) / 1e6
        operations = {
            name: {
                "calls": count,
                "calls_per_second": count / seconds,
                "wall_total_ms": wall_sum / 1e6,
                "wall_mean_ms": wall_sum / count / 1e6,
                "wall_max_ms": wall_max / 1e6,
                "cpu_total_ms": cpu_sum / 1e6,
                "cpu_mean_ms": cpu_sum / count / 1e6,
                "cpu_max_ms": cpu_max / 1e6,
            }
            for name, (count, wall_sum, wall_max, cpu_sum, cpu_max) in self._stats.items()
        }
        result = {
            "event_loop_thread_id": self.thread_id,
            "window_seconds": seconds,
            "event_loop_cpu_ms": total_cpu,
            "event_loop_cpu_percent": total_cpu / (seconds * 10),
            "unattributed_cpu_ms": total_cpu - sum(s[3] for s in self._stats.values()) / 1e6,
            "operations": operations,
        }
        self._stats.clear()
        self._start_wall, self._start_cpu = wall, cpu
        return result
