"""Record optional process-local timings without owning serving state or audio.

Off mode never reads the profiling clock. Summary mode updates fixed histograms;
trace mode additionally emits a capped structured event stream. Native timestamps
are handed back to the loop before aggregation. No identifiers become labels.
"""

import logging
import os
from collections.abc import Callable, Mapping
from time import perf_counter_ns
from typing import Literal
from uuid import uuid4

from asr_gateway.loop_diagnostics import LoopDiagnostics
from asr_gateway.metrics import PROFILE_STAGES, GatewayMetrics
from asr_gateway.vad_diagnostics import VadDiagnostics

logger = logging.getLogger(__name__)


class LatencyProfiler:
    # Inject a clock for deterministic timing tests; retain no per-session event lists.
    def __init__(
        self,
        mode: Literal["off", "summary", "trace"] = "off",
        metrics: GatewayMetrics | None = None,
        max_events: int = 10_000,
        *,
        clock: Callable[[], int] = perf_counter_ns,
    ) -> None:
        if mode not in ("off", "summary", "trace") or max_events < 1:
            raise ValueError("invalid profiling mode or event limit")
        self.mode, self.metrics, self.max_events = mode, metrics, max_events
        self.enabled = mode != "off"
        self._clock = clock
        self.clock_domain = f"gateway-{os.getpid()}-{uuid4().hex}"
        self.emitted = self.dropped = 0
        self.vad_diagnostics = VadDiagnostics()
        self.loop_diagnostics = LoopDiagnostics()

    # Walkthrough entry events share the bounded trace and do no work in off/summary mode.
    def entry(
        self,
        component: str,
        operation: str,
        **fields: str | int | float | bool | None,
    ) -> None:
        """Trace a component handoff using the same process-wide event ceiling."""
        if self.mode == "trace":
            self.record(
                "component_entered", component=component, operation=operation, context=fields
            )

    # Return no timestamp in off mode, avoiding new clock work on the normal path.
    def now(self) -> int:
        return self._clock() if self.enabled else 0

    # Publish a bounded event with an explicit local clock domain and optional fixed stage duration.
    def record(
        self,
        event: str,
        *,
        at_ns: int | None = None,
        stage: str | None = None,
        started_ns: int | None = None,
        context: Mapping[str, str | int | float | bool | None] | None = None,
        **fields: str | int | float | bool | None,
    ) -> None:
        if not self.enabled:
            return
        now = self.now() if at_ns is None else at_ns
        duration = None
        if stage is not None:
            if stage not in PROFILE_STAGES or started_ns is None or now < started_ns:
                raise ValueError("invalid profiling stage or local duration")
            duration = now - started_ns
            if self.metrics is not None:
                self.metrics.observe(f"profile_{stage}_seconds", duration / 1_000_000_000)
        if self.mode != "trace":
            return
        if self.emitted >= self.max_events:
            self.dropped += 1
            if self.metrics is not None:
                self.metrics.inc("profiling_trace_events", "dropped")
            if self.dropped == 1:
                logger.warning(
                    "profiling trace limit reached",
                    extra={
                        "event": "profiling_trace_truncated",
                        "clock_domain": self.clock_domain,
                        "profile_limit": self.max_events,
                    },
                )
            return
        self.emitted += 1
        if self.metrics is not None:
            self.metrics.inc("profiling_trace_events", "emitted")
        logger.info(
            "gateway latency stage",
            extra={
                **(context or {}),
                **fields,
                "event": "gateway_profile",
                "profile_event": event,
                "profile_time_ns": now,
                "clock_domain": self.clock_domain,
                "duration_ns": duration,
                "profile_stage": stage,
            },
        )
