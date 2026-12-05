"""Sample server metrics and process headroom without retaining unbounded time series.

Counter/histogram deltas exclude warm-up; gauges retain first/last, peak, mean
and a least-squares time slope. Scrape failures and counter resets invalidate
affected evidence rather than masquerading as zero load. CPU is percent of one
core; process handles are read-only and used only on Windows.
"""

import asyncio
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from time import perf_counter as monotonic
from typing import Any

import httpx
from windows_process_stats import WindowsProcess

_SAMPLE = re.compile(r"^(asr_(?:gateway|worker)_\w+)(\{[^}]*\})?\s+([^\s]+)$")


# OS probes retain their handle through physical completion, even when sampling is cancelled.
async def process_sample(process: WindowsProcess) -> tuple[float, int]:
    owner = asyncio.create_task(asyncio.to_thread(process.sample))
    try:
        return await asyncio.shield(owner)
    except asyncio.CancelledError:
        await asyncio.gather(owner, return_exceptions=True)
        raise


@dataclass
class Snapshot:
    values: dict[str, float]
    types: dict[str, str]


# Parse only our exporters' finite samples and preserve labels as part of metric identity.
def parse_metrics(text: str) -> Snapshot:
    values, types = {}, {}
    for line in text.splitlines():
        if line.startswith("# TYPE "):
            _, _, name, kind = line.split()
            types[name] = kind
        elif match := _SAMPLE.fullmatch(line):
            name, labels, raw = match.groups()
            value = float(raw)
            if math.isfinite(value):
                values[name + (labels or "")] = value
    return Snapshot(values, types)


# Never difference gauges as counters or hide a restarted/disappeared metric family.
def counter_delta(before: Snapshot, after: Snapshot) -> tuple[dict[str, float], list[str]]:
    result: dict[str, float] = {}
    invalid: list[str] = []
    for key, value in before.values.items():
        name = key.split("{", 1)[0]
        family = re.sub(r"_(bucket|count|sum)$", "", name)
        kind = before.types.get(name, before.types.get(family))
        if kind not in ("counter", "histogram"):
            continue
        current = after.values.get(key)
        if current is None or current < value:
            invalid.append(key)
        else:
            result[key] = current - value
    return result, invalid


# Histogram quantiles are bucket upper bounds; the +Inf bucket has no finite upper bound.
def histograms(delta: dict[str, float]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name, count in delta.items():
        if not name.endswith("_count") or count <= 0:
            continue
        family = name.removesuffix("_count")
        buckets = sorted(
            (float(key.split('le="')[1].split('"')[0]), value)
            for key, value in delta.items()
            if key.startswith(family + '_bucket{le="')
        )
        if not buckets or family + "_sum" not in delta or buckets[-1][1] < count:
            continue
        result[family] = {"count": count, "mean": delta[family + "_sum"] / count}
        for p in (50, 95, 99):
            upper = next(bound for bound, value in buckets if value >= count * p / 100)
            result[family][f"p{p}_bucket_upper"] = upper if math.isfinite(upper) else None
    return result


class Gauge:
    # Keep constant-memory moments for peak/mean and backlog trend over the sampling window.
    def __init__(self) -> None:
        self.count = 0
        self.first = self.last = self.peak = 0.0
        self.x = self.y = self.xx = self.xy = 0.0

    # Accumulate values on the event loop after a completed observation.
    def observe(self, at: float, value: float) -> None:
        if not self.count:
            self.first = self.peak = value
        self.last, self.peak = value, max(self.peak, value)
        self.count += 1
        self.x += at
        self.y += value
        self.xx += at * at
        self.xy += at * value

    # A short slope is descriptive only, not a sustainable-capacity inference.
    def result(self) -> dict[str, float | int | None]:
        denominator = self.count * self.xx - self.x * self.x
        return {
            "samples": self.count,
            "first": self.first,
            "last": self.last,
            "peak": self.peak,
            "mean": self.y / self.count if self.count else None,
            "slope_per_second": (
                (self.count * self.xy - self.x * self.y) / denominator
                if denominator > 1e-12
                else None
            ),
        }


class ObservationWindow:
    # Bound endpoint/pid counts in the runner; retain only two raw snapshots and online moments.
    def __init__(self, endpoints: dict[str, str], pids: dict[str, int], interval: float) -> None:
        self.endpoints, self.pids, self.interval = endpoints, pids, interval
        self.first: dict[str, Snapshot] = {}
        self.last: dict[str, Snapshot] = {}
        self.gauges: dict[str, Gauge] = {}
        self.errors: dict[str, int] = {}
        self.processes: dict[str, WindowsProcess] = {}
        self.cpu_first: dict[str, float] = {}
        self.cpu_last: dict[str, float] = {}
        self.cpu_at_first: dict[str, float] = {}
        self.cpu_at_last: dict[str, float] = {}
        self.rss: dict[str, int] = {}
        self.limit = asyncio.Semaphore(4)
        self.task: asyncio.Task | None = None
        self.started = monotonic()

    # Capture a pre-workload baseline; missing PID support is explicit evidence metadata.
    async def start(self) -> None:
        self.client = await asyncio.to_thread(
            httpx.AsyncClient, trust_env=False, timeout=1, limits=httpx.Limits(max_connections=4)
        )
        if os.name == "nt":
            for name, pid in self.pids.items():
                try:
                    self.processes[name] = WindowsProcess(pid)
                except OSError:
                    self.errors[f"process_open:{name}"] = 1
        elif self.pids:
            self.errors["process_sampling_unsupported_platform"] = 1
        await self.capture()
        self.task = asyncio.create_task(self._sample(), name="benchmark-observations")

    # Poll with bounded concurrency; scraping an unhealthy endpoint must not block client pacing.
    async def scrape(self, name: str, url: str) -> None:
        try:
            async with self.limit:
                content = bytearray()
                async with self.client.stream("GET", url) as response:
                    response.raise_for_status()
                    async for piece in response.aiter_bytes():
                        if len(content) + len(piece) > 1048576:
                            raise ValueError("metrics response exceeds 1 MiB")
                        content.extend(piece)
                snapshot = parse_metrics(content.decode())
                if not snapshot.values:
                    raise ValueError("metrics response has no ASR samples")
            if name not in self.first:
                self.first[name] = snapshot
            self.last[name] = snapshot
            at = monotonic() - self.started
            for key, value in snapshot.values.items():
                if snapshot.types.get(key) == "gauge":
                    self.gauges.setdefault(name + ":" + key, Gauge()).observe(at, value)
        except (httpx.HTTPError, ValueError):
            key = "scrape:" + name
            self.errors[key] = self.errors.get(key, 0) + 1

    # Query CPU/RSS off-loop and remember independent sample times for each process.
    async def capture(self) -> None:
        await asyncio.gather(*(self.scrape(name, url) for name, url in self.endpoints.items()))
        for name, process in self.processes.items():
            try:
                cpu, rss = await process_sample(process)
                at = monotonic()
                self.cpu_first.setdefault(name, cpu)
                self.cpu_at_first.setdefault(name, at)
                self.cpu_last[name], self.cpu_at_last[name] = cpu, at
                self.rss[name] = max(self.rss.get(name, 0), rss)
            except OSError:
                key = "process_sample:" + name
                self.errors[key] = self.errors.get(key, 0) + 1

    # Measure sampler lateness independently of send lateness; do not enqueue periodic tasks.
    async def _sample(self) -> None:
        while True:
            due = monotonic() + self.interval
            await asyncio.sleep(self.interval)
            self.gauges.setdefault("generator:event_loop_lag_seconds", Gauge()).observe(
                monotonic() - self.started, max(0, monotonic() - due)
            )
            await self.capture()

    # Join in-flight scrapes before the final snapshot and release all read-only process handles.
    async def finish(self) -> dict[str, Any]:
        if self.task is not None:
            self.task.cancel()
            outcomes: Sequence[object] = await asyncio.gather(self.task, return_exceptions=True)
            failure = outcomes[0]
            if isinstance(failure, Exception):
                self.errors["sampler_task_failed:" + type(failure).__name__] = 1
        try:
            await self.capture()
            metrics = {}
            for name in self.endpoints:
                before = self.first.get(name, Snapshot({}, {}))
                after = self.last.get(name, Snapshot({}, {}))
                delta, invalid = counter_delta(before, after)
                metrics[name] = {
                    "before": before.values,
                    "after": after.values,
                    "counter_delta": delta,
                    "invalid_counters": invalid,
                    "histograms": histograms(delta),
                }
            return {
                "metrics": metrics,
                "errors": self.errors,
                "gauges": {key: gauge.result() for key, gauge in self.gauges.items()},
                "processes": {
                    name: {
                        "pid": self.pids[name],
                        "sampled_peak_rss_bytes": self.rss[name],
                        "cpu_seconds": self.cpu_last[name] - cpu,
                        "cpu_percent_one_core": 100
                        * (self.cpu_last[name] - cpu)
                        / max(self.cpu_at_last[name] - self.cpu_at_first[name], 1e-9),
                    }
                    for name, cpu in self.cpu_first.items()
                },
            }
        finally:
            await self.client.aclose()
            for process in self.processes.values():
                process.close()
