"""Collect and render worker inference and lifecycle measurements.

The application, coordinator, and gRPC adapter record latency, batch size,
queue delay, failures, and load here for the optional metrics endpoint.
"""

from bisect import bisect_left
from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from asr_worker.worker import WorkerStatus

_PREFIX = "asr_worker_"
_TIME_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5, 10, 30, 60)
_RPC_CODES = (
    "ok",
    "cancelled",
    "invalid_argument",
    "failed_precondition",
    "resource_exhausted",
    "unavailable",
    "deadline_exceeded",
    "internal",
)


class _Histogram:
    # Prepare fixed buckets and a sum for one metric so observations can later be rendered as a
    # Prometheus histogram.
    def __init__(self, bounds: tuple[float, ...]) -> None:
        self._bounds = bounds
        self._counts = [0] * (len(bounds) + 1)
        self._sum = 0.0

    # Count one sample in its bucket and accumulate its value when worker flow events record timing
    # or batch size.
    def observe(self, value: float) -> None:
        self._counts[bisect_left(self._bounds, value)] += 1
        self._sum += value

    # Render cumulative bucket counts, total count, and sum in the format consumed by Prometheus and
    # the standalone benchmark.
    def lines(self, name: str) -> Iterable[str]:
        yield f"# TYPE {name} histogram"
        cumulative = 0
        for bound, count in zip(self._bounds, self._counts, strict=False):
            cumulative += count
            yield f'{name}_bucket{{le="{bound:g}"}} {cumulative}'
        cumulative += self._counts[-1]
        yield f'{name}_bucket{{le="+Inf"}} {cumulative}'
        yield f"{name}_count {cumulative}"
        yield f"{name}_sum {self._sum}"


class WorkerMetrics:
    """Use fixed buckets and fixed label values, with no request IDs stored."""

    # Create the worker's bounded set of counters and histograms for recognition, batching, queue
    # delay, and latency.
    def __init__(self) -> None:
        self._batch_size = _Histogram((1, 2, 4, 8, 16, 32, 64))
        self._queue_wait = _Histogram(_TIME_BUCKETS)
        self._batch_execution = _Histogram(_TIME_BUCKETS)
        self._first_partial = _Histogram(_TIME_BUCKETS)
        self._finalization = _Histogram(_TIME_BUCKETS)
        self._rpc_counts = dict.fromkeys(_RPC_CODES, 0)
        self._batches = {"ok": 0, "error": 0}
        self._decoded_stream_steps = 0
        self._native_stalls = 0

    # Record the selected batch size and each stream's ready-queue delay when the coordinator
    # dispatches native work.
    def batch_started(self, size: int, queue_waits: Iterable[float]) -> None:
        self._batch_size.observe(size)
        for wait in queue_waits:
            self._queue_wait.observe(wait)

    # Record execution time and outcome, counting successful stream decode steps for inference
    # progress.
    def batch_finished(self, size: int, seconds: float, *, succeeded: bool) -> None:
        self._batch_execution.observe(seconds)
        self._batches["ok" if succeeded else "error"] += 1
        if succeeded:
            self._decoded_stream_steps += size

    # Record worker latency from the first valid audio chunk to the first nonempty partial response.
    def first_partial(self, seconds: float) -> None:
        self._first_partial.observe(seconds)

    # Record worker latency from a valid finish request to emission of the final transcript.
    def finalization(self, seconds: float) -> None:
        self._finalization.observe(seconds)

    # Count the recognition handler's mapped gRPC outcome when the transport finishes one utterance.
    def recognition_finished(self, code: str) -> None:
        self._rpc_counts[code] += 1

    # Count a watchdog-detected native stall before the runtime starts its failure and drain path.
    def native_stall(self) -> None:
        self._native_stalls += 1

    # Combine live worker load with accumulated counters and histograms into the metrics scrape
    # response.
    def render(self, status: "WorkerStatus", *, native_in_flight_seconds: float) -> str:
        gauges = {
            "capacity_slots": status.capacity,
            "occupied_slots": status.occupied_slots,
            "pending_audio_bytes": status.pending_audio_bytes,
            "ready_queue_depth": status.ready_queue_depth,
            "active_batch_size": status.active_batch_size,
            "native_in_flight_seconds": native_in_flight_seconds,
        }
        lines: list[str] = []
        for field, value in gauges.items():
            name = _PREFIX + field
            lines.extend((f"# TYPE {name} gauge", f"{name} {value}"))
        for field, value in (
            ("decoded_stream_steps_total", self._decoded_stream_steps),
            ("native_stalls_total", self._native_stalls),
        ):
            name = _PREFIX + field
            lines.extend((f"# TYPE {name} counter", f"{name} {value}"))
        for field, label, counts in (
            ("recognitions_total", "code", self._rpc_counts),
            ("decode_batches_total", "outcome", self._batches),
        ):
            name = _PREFIX + field
            lines.append(f"# TYPE {name} counter")
            lines.extend(f'{name}{{{label}="{key}"}} {count}' for key, count in counts.items())
        for field, histogram in (
            ("batch_size", self._batch_size),
            ("ready_queue_wait_seconds", self._queue_wait),
            ("batch_execution_seconds", self._batch_execution),
            ("first_partial_seconds", self._first_partial),
            ("finalization_seconds", self._finalization),
        ):
            lines.extend(histogram.lines(_PREFIX + field))
        return "\n".join(lines) + "\n"
