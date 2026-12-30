"""Benchmark deployed gateway/worker endpoints with paced speech, silence and churn.

Run from the repository root: python tools/benchmark_gateway.py --help.
The deployment manifest records actual process settings, IDs and artifacts;
this tool never starts, reconfigures or terminates a serving process. Default
and diagnostic deployments must use separate manifests and output reports.
"""

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import platform
import wave
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from time import get_clock_info, perf_counter
from typing import Any
from urllib.parse import urlsplit

import grpc
import httpx
from asr_contracts.v1 import recognition_pb2 as pb
from asr_contracts.v1.rpc import worker_status_rpc
from gateway_benchmark.clients import direct_session, gateway_session
from gateway_benchmark.observations import ObservationWindow
from gateway_benchmark.workload import (
    Program,
    load_clip,
    percentiles,
    positive,
    validate_chunk_samples,
    word_errors,
)

logger = logging.getLogger("gateway_benchmark")


# Query static machine/clock provenance outside the measured workload.
def hardware_snapshot() -> dict[str, Any]:
    data: dict[str, Any] = {"client_clock": vars(get_clock_info("perf_counter"))}
    if os.name == "nt":
        import winreg

        from windows_process_stats import installed_memory_bytes, system_visible_memory_bytes

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        ) as key:
            data["cpu_brand"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        data["installed_ram_bytes"] = installed_memory_bytes()
        data["visible_ram_bytes"] = system_visible_memory_bytes()
    return data


@dataclass(frozen=True)
class Settings:
    wav: Path
    output: Path
    deployment: dict[str, Any]
    transport: str = "compare"
    levels: tuple[int, ...] = (1, 2, 4)
    scenarios: tuple[str, ...] = ("burst", "stagger", "churn", "soak")
    waves: int = 2
    cycles: int = 1
    warmup: int = 1
    leading_seconds: float = 0.25
    silence_seconds: float = 0.75
    stagger_seconds: float = 0.1
    soak_seconds: float = 30
    timeout_seconds: float = 120
    sample_seconds: float = 0.25
    cleanup_seconds: float = 10
    speech_start: float | None = None
    speech_end: float | None = None
    capture_paced: bool = False

    # Read the actual deployment's nominal client size. Older/direct-only manifests use 20 ms.
    @property
    def chunk_samples(self) -> int:
        return validate_chunk_samples(
            (self.deployment.get("gateway", {}).get("settings") or {}).get(
                "client_chunk_samples", 320
            )
        )

    # Reject unbounded work, invalid addresses and mixed evidence labels before connecting.
    def __post_init__(self) -> None:
        if self.transport not in ("gateway", "direct", "compare"):
            raise ValueError("invalid transport")
        if type(self.capture_paced) is not bool:
            raise ValueError("capture_paced must be a boolean")
        if not self.levels or any(type(n) is not int or not 1 <= n <= 10000 for n in self.levels):
            raise ValueError("concurrency levels must be in 1..10000")
        if sorted(set(self.levels)) != list(self.levels):
            raise ValueError("levels must be unique and increasing")
        if not self.scenarios or any(
            s not in ("burst", "stagger", "churn", "soak") for s in self.scenarios
        ):
            raise ValueError("invalid scenario")
        if not 1 <= self.waves <= 100 or not 1 <= self.cycles <= 128 or not 0 <= self.warmup <= 10:
            raise ValueError("invalid wave/cycle/warm-up limit")
        transports = 2 if self.transport == "compare" else 1
        waves = sum(self.waves if scenario == "churn" else 1 for scenario in self.scenarios)
        if transports * (sum(self.levels) * waves + self.warmup) > 10000:
            raise ValueError("one report is limited to 10,000 attempted connections")
        for duration in (
            self.soak_seconds,
            self.timeout_seconds,
            self.cleanup_seconds,
            self.sample_seconds,
        ):
            positive(duration)
        for duration in (self.leading_seconds, self.silence_seconds, self.stagger_seconds):
            positive(duration, zero=True)
        if self.sample_seconds < 0.05:
            raise ValueError("sampling must be at least 50 ms")
        if self.deployment.get("evidence_kind") not in (
            "live_etcd",
            "simulated_registry",
            "deterministic_adapters",
        ):
            raise ValueError("manifest must explicitly identify evidence_kind")
        validate_chunk_samples(self.chunk_samples)
        workers = self.deployment.get("workers", [])
        if not 1 <= len(workers) <= 64:
            raise ValueError("manifest must identify 1..64 actual workers")
        for worker in workers:
            parsed = urlsplit("//" + worker["address"])
            if not parsed.hostname or not parsed.port or parsed.path or parsed.username:
                raise ValueError("worker address must be host:port")
        if self.transport != "direct":
            validate_url(self.deployment["gateway"]["url"], ("ws", "wss"))
        for target in [self.deployment.get("gateway", {}), *workers]:
            if target.get("metrics_url"):
                validate_url(target["metrics_url"], ("http", "https"))
            if "pid" in target and (type(target["pid"]) is not int or target["pid"] <= 0):
                raise ValueError("PID must be a positive integer")


# Exclude credentials from persisted endpoint metadata; authentication is outside this local tool.
def validate_url(value: str, schemes: tuple[str, ...]) -> None:
    parsed = urlsplit(value)
    if parsed.scheme not in schemes or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("invalid endpoint URL or embedded credentials")


# Poll only local serving status; require cleanup baseline before a subsequent workload.
async def worker_statuses(deployment: dict[str, Any]) -> list[dict[str, Any]]:
    # Each probe owns a short-lived diagnostic channel, separate from serving channel pools.
    async def probe(worker: dict[str, Any]) -> dict[str, Any]:
        async with grpc.aio.insecure_channel(worker["address"]) as channel:
            status = await worker_status_rpc(channel)(pb.GetStatusRequest(), timeout=1)
            return {
                "address": worker["address"],
                "state": pb.WorkerLifecycleState.Name(status.state),
                "capacity": status.capacity,
                "occupied_slots": status.occupied_slots,
                "pending_audio_bytes": status.pending_audio_bytes,
                "ready_queue_depth": status.ready_queue_depth,
                "active_batch_size": status.active_batch_size,
            }

    return await asyncio.gather(*(probe(worker) for worker in deployment["workers"]))


# Waiting for physical release is excluded from client latency, but recorded as cohort drain time.
async def wait_idle(settings: Settings, transport: str) -> dict[str, Any]:
    started = perf_counter()
    try:
        http = await asyncio.to_thread(httpx.AsyncClient, trust_env=False, timeout=1)
        async with asyncio.timeout(settings.cleanup_seconds), http as client:
            while True:
                statuses = await worker_statuses(settings.deployment)
                worker_idle = all(
                    not (
                        s["occupied_slots"]
                        or s["pending_audio_bytes"]
                        or s["ready_queue_depth"]
                        or s["active_batch_size"]
                    )
                    for s in statuses
                )
                gateway_idle, snapshot = True, None
                target = settings.deployment.get("gateway", {})
                if transport == "gateway" and target.get("metrics_url"):
                    from gateway_benchmark.observations import parse_metrics

                    response = await client.get(target["metrics_url"])
                    response.raise_for_status()
                    snapshot = parse_metrics(response.text).values
                    required = (
                        "connections",
                        "sessions",
                        "audio_pending_bytes",
                        "vad_sessions",
                        "vad_jobs",
                        "allocation_jobs",
                        "worker_rpc_references",
                        "outbound_pending_bytes",
                        "utterances_owned",
                    )
                    gateway_idle = all(snapshot.get("asr_gateway_" + key) == 0 for key in required)
                    parsed = urlsplit(target["url"])
                    base = ("https" if parsed.scheme == "wss" else "http") + "://" + parsed.netloc
                    readiness = await client.get(base + "/health/ready")
                    gateway_idle = gateway_idle and readiness.status_code == 200
                if worker_idle and gateway_idle:
                    return {
                        "idle": True,
                        "seconds": perf_counter() - started,
                        "workers": statuses,
                        "gateway_gauges": snapshot,
                    }
                await asyncio.sleep(0.05)
    except (TimeoutError, grpc.aio.AioRpcError, httpx.HTTPError) as exc:
        return {
            "idle": False,
            "seconds": perf_counter() - started,
            "error": str(exc)[:512],
        }


# Summarize successes separately from failed requests, preserving the latter in raw rows.
def summarize(rows: list[dict[str, Any]], seconds: float) -> dict[str, Any]:
    successful = [row for row in rows if row["code"] == "ok"]
    summary: dict[str, Any] = {
        "attempted_sessions": len(rows),
        "successful_sessions": len(successful),
        "failures_by_code": dict(Counter(row["code"] for row in rows if row["code"] != "ok")),
        "successful_sessions_per_second": len(successful) / max(seconds, 1e-9),
        "successful_input_seconds_per_wall_second": sum(row["input_seconds"] for row in successful)
        / max(seconds, 1e-9),
        "successful_final_transcripts": sum(len(row["finals"]) for row in successful),
        "max_pacing_lag_seconds": max((row["pacing_lag_max_seconds"] for row in rows), default=0),
        "late_chunks_over_20ms": sum(row["pacing_lag_over_20ms"] for row in rows),
    }
    for key in (
        "initialization_seconds",
        "first_audio_to_partial_seconds",
        "annotated_onset_to_partial_seconds",
        "paced_wall_rtf",
        "finish_to_final_seconds",
    ):
        summary[key] = percentiles([row[key] for row in successful if key in row])
    summary["endpoint_to_final_seconds"] = percentiles(
        [value for row in successful for value in row["endpoint_to_final_seconds"]]
    )
    errors = sum(row.get("word_errors", 0) for row in successful)
    words = sum(row.get("reference_words", 0) for row in successful)
    summary["wer"] = errors / words if words else None
    summary["wer_reference_words"] = words
    summary["wer_successful_sessions_covered"] = sum("word_errors" in row for row in successful)
    utterance_errors: Counter[str] = Counter()
    for row in rows:
        utterance_errors.update(row.get("utterance_errors_by_code", {}))
    summary["utterance_failures_by_code"] = dict(utterance_errors)
    return summary


# Run one finite cohort; concurrency limits scheduled live connections, never remote slot capacity.
async def cohort(
    settings: Settings, program: Program, transport: str, concurrency: int, scenario: str
) -> dict[str, Any]:
    deployment = settings.deployment
    endpoints = {
        f"worker_{index}": worker["metrics_url"]
        for index, worker in enumerate(deployment["workers"])
        if worker.get("metrics_url")
    }
    targets = {f"worker_{index}": worker for index, worker in enumerate(deployment["workers"])}
    if transport == "gateway":
        targets["gateway"] = deployment["gateway"]
        if deployment["gateway"].get("metrics_url"):
            endpoints["gateway"] = deployment["gateway"]["metrics_url"]
    pids = {name: target["pid"] for name, target in targets.items() if target.get("pid")}
    pids["generator"] = os.getpid()
    observations = ObservationWindow(endpoints, pids, settings.sample_seconds)
    await observations.start()
    started = perf_counter()

    # Stagger changes the connection/audio phase; burst/churn/soak start each cohort together.
    async def session(index: int) -> dict[str, Any]:
        delay = settings.stagger_seconds * index if scenario == "stagger" else 0
        await asyncio.sleep(max(0, started + delay - perf_counter()))
        if transport == "gateway":
            row = await gateway_session(
                deployment["gateway"]["url"], program, settings.timeout_seconds
            )
        else:
            address = deployment["workers"][index % len(deployment["workers"])]["address"]
            row = await direct_session(address, program, settings.timeout_seconds)
            row["worker_address"] = address
        row["connection_index"] = index
        return row

    try:
        tasks = [
            asyncio.create_task(session(index), name=f"load-session-{index}")
            for index in range(concurrency)
        ]
        try:
            rows = await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        seconds = perf_counter() - started
        cleanup = await wait_idle(settings, transport)
    finally:
        observed = await observations.finish()
    # Score after client timing and server/process observation have stopped.
    if program.clip.reference:
        reference = " ".join([program.clip.reference] * program.cycles)
        for row in rows:
            if row["code"] == "ok":
                hypothesis = " ".join(row["finals"])
                if len(reference.split()) * len(hypothesis.split()) > 10000000:
                    row["wer_skipped"] = "edit-distance work exceeds 10 million cells"
                    continue
                errors, words = await asyncio.to_thread(word_errors, reference, hypothesis)
                row.update(word_errors=errors, reference_words=words)
    summary = summarize(rows, seconds)
    warnings = []
    if summary["late_chunks_over_20ms"]:
        warnings.append("generator pacing exceeded the 20 ms threshold; offered load was distorted")
    if observed["errors"] or any(m["invalid_counters"] for m in observed["metrics"].values()):
        warnings.append("incomplete/reset telemetry; affected server measurements are not valid")
    if len(set(pids.values())) != len(pids):
        warnings.append(
            "client/server processes share a PID; this is not isolated deployment evidence"
        )
    if not cleanup["idle"]:
        warnings.append("cleanup baseline was not reached; later cohorts are suppressed")
    return {
        "transport": transport,
        "scenario": scenario,
        "concurrency_attempted": concurrency,
        "program_cycles": program.cycles,
        "program_seconds": program.seconds,
        "source_clip_fraction": program.cycles * program.clip.seconds / program.seconds,
        "annotated_span_fraction": (
            program.cycles * (program.clip.speech_end - program.clip.speech_start) / program.seconds
            if program.clip.speech_end is not None and program.clip.speech_start is not None
            else None
        ),
        "workload_wall_seconds": seconds,
        "summary": summary,
        "sessions": rows,
        "observations": observed,
        "cleanup": cleanup,
        "warnings": warnings,
    }


# Check listener/dependency readiness once without silently replacing absent infrastructure.
async def preflight(settings: Settings) -> dict[str, Any]:
    result: dict[str, Any] = {"workers": await worker_statuses(settings.deployment)}
    if any(
        s["state"] != "WORKER_LIFECYCLE_STATE_READY" or s["occupied_slots"]
        for s in result["workers"]
    ):
        raise ValueError("benchmark requires idle READY workers and an exclusive test deployment")
    http = await asyncio.to_thread(httpx.AsyncClient, trust_env=False, timeout=2)
    async with http as client:
        if settings.deployment["evidence_kind"] == "live_etcd":
            endpoint = settings.deployment.get("etcd_endpoint")
            if not endpoint:
                raise ValueError("live_etcd evidence requires etcd_endpoint")
            validate_url(endpoint, ("http", "https"))
            response = await client.get(endpoint.rstrip("/") + "/health")
            response.raise_for_status()
            if str(response.json().get("health")).lower() != "true":
                raise ValueError("etcd is not healthy")
            result["etcd_health"] = response.json()
        if settings.transport != "direct":
            url = urlsplit(settings.deployment["gateway"]["url"])
            base = ("https" if url.scheme == "wss" else "http") + "://" + url.netloc
            response = await client.get(base + "/health/ready")
            response.raise_for_status()
            result["gateway_readiness"] = response.json()
    return result


# Checkpoint a complete JSON document after every cohort, including preflight/measurement failures.
def save(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


# Preserve provenance and warm-up separately; the benchmark never changes serving configuration.
async def run(settings: Settings) -> dict[str, Any]:
    clip = load_clip(settings.wav, settings.speech_start, settings.speech_end)
    Program(
        clip,
        settings.cycles,
        settings.leading_seconds,
        settings.silence_seconds,
        settings.chunk_samples,
        settings.capture_paced,
    )
    report: dict[str, Any] = {
        "schema_version": 2,
        "started_utc": datetime.now(UTC).isoformat(),
        "status": "running",
        "evidence_kind": settings.deployment["evidence_kind"],
        "deployment": settings.deployment,
        "environment": {
            "hardware": await asyncio.to_thread(hardware_snapshot),
            "os": platform.platform(),
            "python": platform.python_version(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "generator_pid": os.getpid(),
            "driver_versions": {
                name: version(name)
                for name in (
                    "asr-gateway",
                    "grpcio",
                    "protobuf",
                    "websockets",
                    "httpx",
                    "numpy",
                    "onnxruntime",
                    "sherpa-onnx",
                )
            },
        },
        "workload": {
            "wav": str(settings.wav),
            "wav_sha256": clip.sha256,
            "wav_seconds": clip.seconds,
            "reference": clip.reference,
            "annotated_speech_start": clip.speech_start,
            "annotated_speech_end": clip.speech_end,
            "leading_seconds": settings.leading_seconds,
            "silence_seconds": settings.silence_seconds,
            "chunk_samples": settings.chunk_samples,
            "packet_pacing": "capture_complete" if settings.capture_paced else "chunk_start",
            "levels": settings.levels,
            "scenarios": settings.scenarios,
            "waves": settings.waves,
            "cycles": settings.cycles,
            "warmup_sessions_per_transport": settings.warmup,
            "soak_requested_seconds": settings.soak_seconds,
            "sample_seconds": settings.sample_seconds,
            "timeout_seconds": settings.timeout_seconds,
            "stagger_seconds": settings.stagger_seconds,
        },
        "artifacts": [],
        "warmup": [],
        "cohorts": [],
        "limitations": [
            "gateway audio-arrival timestamps are absent from the client wire",
            "unannotated first-audio latency is a proxy, not speech-onset latency",
            "paced wall RTF starts at first audio write; it excludes initial capture time and "
            "is not compute RTF",
            "histogram percentiles are bucket upper bounds, not exact per-request stage quantiles",
            "direct RPC retains one stream for the whole program; gateway segments via VAD",
            "short local runs and queue slopes do not establish sustainable or 10k capacity",
            "Windows process CPU/RSS uses sampled peaks, not OS high-water marks",
        ],
    }
    try:
        for raw in settings.deployment.get("artifacts", []):
            path = Path(raw)
            # Stream model fingerprints so a large model never becomes another full RAM copy.
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            report["artifacts"].append(
                {"path": str(path), "bytes": path.stat().st_size, "sha256": digest}
            )
        report["preflight"] = await preflight(settings)
        transports = (
            ("direct", "gateway") if settings.transport == "compare" else (settings.transport,)
        )
        for transport in transports:
            for _ in range(settings.warmup):
                address = settings.deployment["workers"][0]["address"]
                warm_program = Program(
                    clip,
                    1,
                    settings.leading_seconds,
                    settings.silence_seconds,
                    settings.chunk_samples,
                    settings.capture_paced,
                )
                row = (
                    await gateway_session(
                        settings.deployment["gateway"]["url"],
                        warm_program,
                        settings.timeout_seconds,
                    )
                    if transport == "gateway"
                    else await direct_session(address, warm_program, settings.timeout_seconds)
                )
                report["warmup"].append({"transport": transport, "result": row})
            idle = await wait_idle(settings, transport)
            if not idle["idle"]:
                raise RuntimeError("warm-up did not return to cleanup baseline")
            for scenario in settings.scenarios:
                cycles = (
                    settings.cycles
                    if scenario != "soak"
                    else max(
                        1,
                        math.ceil(
                            settings.soak_seconds / (clip.seconds + settings.silence_seconds)
                        ),
                    )
                )
                scenario_program = Program(
                    clip,
                    cycles,
                    settings.leading_seconds,
                    settings.silence_seconds,
                    settings.chunk_samples,
                    settings.capture_paced,
                )
                for level in settings.levels:
                    for wave in range(settings.waves if scenario == "churn" else 1):
                        result = await cohort(
                            settings, scenario_program, transport, level, scenario
                        )
                        result["wave"] = wave
                        report["cohorts"].append(result)
                        logger.info(
                            "cohort completed: %s %s concurrency=%s successes=%s failures=%s",
                            transport,
                            scenario,
                            level,
                            result["summary"]["successful_sessions"],
                            result["summary"]["failures_by_code"],
                        )
                        save(settings.output, report)
                        if not result["cleanup"]["idle"]:
                            raise RuntimeError(
                                "cleanup failed; refusing a contaminated next cohort"
                            )
        report["status"] = "completed"
    except asyncio.CancelledError:
        report["status"] = "cancelled"
        raise
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:1024]}")
        logger.error("benchmark failed: %s", report["error"])
    finally:
        report["finished_utc"] = datetime.now(UTC).isoformat()
        save(settings.output, report)
    return report


# Expose a finite standalone CLI using explicit, reviewable deployment metadata.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav", required=True, type=Path)
    parser.add_argument("--deployment", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--transport", choices=("compare", "gateway", "direct"), default="compare")
    parser.add_argument("--concurrency", default="1,2,4")
    parser.add_argument("--scenarios", default="burst,stagger,churn,soak")
    for name, integer_default in (("waves", 2), ("cycles", 1), ("warmup", 1)):
        parser.add_argument("--" + name, type=int, default=integer_default)
    for name, float_default in (
        ("leading-seconds", 0.25),
        ("silence-seconds", 0.75),
        ("stagger-seconds", 0.1),
        ("soak-seconds", 30),
        ("timeout-seconds", 120),
        ("sample-seconds", 0.25),
        ("cleanup-seconds", 10),
    ):
        parser.add_argument("--" + name, type=float, default=float_default)
    parser.add_argument("--speech-start", type=float)
    parser.add_argument("--speech-end", type=float)
    parser.add_argument(
        "--capture-paced",
        action="store_true",
        help="send each PCM packet only when its final sample would have been captured",
    )
    args = vars(parser.parse_args())
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        args["deployment"] = json.loads(args["deployment"].read_text(encoding="utf-8"))
        args["levels"] = tuple(int(n) for n in args.pop("concurrency").split(","))
        args["scenarios"] = tuple(args["scenarios"].split(","))
        result = asyncio.run(run(Settings(**args)))
    except (OSError, ValueError, KeyError, wave.Error) as exc:
        parser.error(str(exc))
    return int(
        result["status"] != "completed"
        or any(c["summary"]["failures_by_code"] for c in result["cohorts"])
    )


if __name__ == "__main__":
    raise SystemExit(main())
