"""Keep bounded process-local Prometheus counters/histograms independent of frameworks.

Only fixed metric names and outcome categories are accepted. Session, utterance
and worker IDs belong in logs, never metric labels. Gauges are sampled from the
actual component owners at scrape time rather than from duplicate reservations.
"""

import math
from bisect import bisect_left
from collections.abc import Mapping

_TIMES = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5, 10, 30, 60)
_CODES = (
    "ok",
    "cancelled",
    "invalid_argument",
    "failed_precondition",
    "resource_exhausted",
    "unavailable",
    "deadline_exceeded",
    "internal",
    "other",
)
_COUNTERS = {
    "profiling_trace_events": ("emitted", "dropped"),
    "sessions": ("started", "ended", "disconnected", "error", "cleanup"),
    "utterances": ("final", "cancelled", "error"),
    "allocation_attempts": ("started", "accepted", "rejected", "timeout", "retired"),
    "status_polls": ("ok", "error", "obsolete"),
    "discovery_updates": ("synchronized", "uncertain"),
    "discovery_reconciliations": ("timeout", "error"),
    "vad_jobs": ("ok", "error"),
    "vad_frames": ("ok", "error"),
    "vad_frame_batches_submitted": ("1", "2", "3", "4"),
    "vad_frame_batches_completed": ("1", "2", "3", "4"),
    "rpc_outcomes": _CODES,
    "output_errors": _CODES,
    "events_queued": (
        "session_started",
        "speech_started",
        "speech_ended",
        "partial",
        "final",
        "error",
        "session_ended",
        "other",
    ),
    "outbound_sends": ("ok", "error"),
    "shutdown": ("graceful", "forced"),
}
_HISTOGRAMS: tuple[str, ...] = (
    "vad_queue_wait_seconds",
    "vad_execution_seconds",
    "allocation_seconds",
    "event_loop_lag_seconds",
    "first_partial_seconds",
    "endpoint_to_final_seconds",
    "worker_write_seconds",
    "outbound_write_seconds",
)

# Finite stage names keep identifiers and audio positions out of metric labels.
PROFILE_STAGES = (
    "frame_assembly",
    "frame_backlog",
    "vad_queue",
    "vad_execution",
    "vad_roundtrip",
    "allocation",
    "selection",
    "allocate_write",
    "acceptance_wait",
    "audio_queue",
    "audio_write",
    "preroll_flush",
    "buffered_flush",
    "partial_relay",
    "output_queue",
    "output_write",
    "onset_to_partial",
    "endpoint_to_final",
    "sealed_to_final",
)
_HISTOGRAMS += tuple(f"profile_{stage}_seconds" for stage in PROFILE_STAGES)


class Histogram:
    # Allocate a fixed bucket array rather than retaining individual latency observations.
    def __init__(self) -> None:
        self.counts = [0] * (len(_TIMES) + 1)
        self.total = 0.0

    # Accept only finite nonnegative durations so one bad observation cannot poison a scrape.
    def observe(self, value: float) -> None:
        if not math.isfinite(value) or value < 0:
            raise ValueError("metric durations must be finite and nonnegative")
        self.counts[bisect_left(_TIMES, value)] += 1
        self.total += value

    # Emit cumulative Prometheus buckets, sum and count for this bounded histogram.
    def lines(self, name: str) -> list[str]:
        result, cumulative = [f"# TYPE {name} histogram"], 0
        for bound, count in zip(_TIMES, self.counts, strict=False):
            cumulative += count
            result.append(f'{name}_bucket{{le="{bound:g}"}} {cumulative}')
        cumulative += self.counts[-1]
        return result + [
            f'{name}_bucket{{le="+Inf"}} {cumulative}',
            f"{name}_count {cumulative}",
            f"{name}_sum {self.total}",
        ]


class GatewayMetrics:
    # Each app owns its own bounded counters; no process-global collector registration is needed.
    def __init__(self) -> None:
        self._counters = {
            name: dict.fromkeys(categories, 0) for name, categories in _COUNTERS.items()
        }
        self._histograms = {name: Histogram() for name in _HISTOGRAMS}
        self.outbound_messages = self.outbound_bytes = 0

    # Map unexpected external outcomes to one fixed category instead of creating a new label.
    def inc(self, name: str, outcome: str) -> None:
        counters = self._counters[name]
        if outcome not in counters:
            if "other" not in counters:
                raise ValueError("unknown metric outcome")
            outcome = "other"
        counters[outcome] += 1

    # Record one explicitly defined duration from its event-loop owner.
    def observe(self, name: str, seconds: float) -> None:
        self._histograms[name].observe(seconds)

    # Include queued and in-flight output until the send actually completes or aborts.
    def output_delta(self, messages: int, size: int) -> None:
        self.outbound_messages += messages
        self.outbound_bytes += size
        if min(self.outbound_messages, self.outbound_bytes) < 0:
            raise RuntimeError("outbound metrics released twice")

    # Render actual resource gauges plus fixed label sets, excluding all high-cardinality IDs.
    def render(self, gauges: Mapping[str, float]) -> str:
        lines: list[str] = []
        for name, value in sorted(gauges.items()):
            if not math.isfinite(value):
                continue
            kind = "counter" if name == "process_cpu_seconds_total" else "gauge"
            lines.extend((f"# TYPE asr_gateway_{name} {kind}", f"asr_gateway_{name} {value}"))
        for name, outcomes in self._counters.items():
            metric = f"asr_gateway_{name}_total"
            lines.append(f"# TYPE {metric} counter")
            lines.extend(
                f'{metric}{{outcome="{outcome}"}} {value}' for outcome, value in outcomes.items()
            )
        for name, histogram in self._histograms.items():
            lines.extend(histogram.lines(f"asr_gateway_{name}"))
        return "\n".join(lines) + "\n"
