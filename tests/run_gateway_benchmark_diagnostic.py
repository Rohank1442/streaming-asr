"""Run native gateway benchmarks with a simulated peer or a private real etcd.

This explicit test harness owns its child processes and an HTTP wire peer. It
records the registry kind, releases and separate deadline profiles. Passing
--etcd-bin additionally exercises actual registration, discovery, the public
WAV smoke client and lease expiry. Only owned children are stopped.
"""

import argparse
import asyncio
import json
import os
import socket
import sys
from collections import deque
from contextlib import AsyncExitStack, aclosing
from dataclasses import asdict
from pathlib import Path
from typing import Any, BinaryIO

import httpx
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_gateway.infrastructure.worker.etcd_discovery import EtcdDiscovery
from asr_worker.config import WorkerSettings
from asr_worker.model_profiles import DEFAULT_WORKER_MODEL_PROFILE, MODEL_PROFILES
from gateway_live_etcd import local_etcd
from gateway_network_fixture import RegistryPeer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from windows_process_stats import WindowsProcess  # noqa: E402

ENTRY = (
    "import json,os,runpy,sys; "
    "print(json.dumps({'diagnostic_child_pid':os.getpid()}),flush=True); "
    "target=sys.argv.pop(1);sys.path.insert(0,'tools'); "
    "runpy.run_path(target,run_name='__main__') if target.endswith('.py') "
    "else runpy.run_module(target,run_name='__main__')"
)
LOG_LIMIT_BYTES = 16 * 1024 * 1024


# Select an unused loopback port; bind races fail startup explicitly rather than killing an owner.
def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class Child:
    # Retain bounded logs and the real Python PID, which may differ from a Windows venv launcher.
    def __init__(self, label: str, log_path: Path | None = None) -> None:
        self.label = label
        self.log_path = log_path
        self.log_bytes = self.dropped_log_bytes = 0
        self._log: BinaryIO | None = None
        self.pid: int | None = None
        self.lines: deque[str] = deque(maxlen=100)
        self.configuration: dict[str, Any] | None = None

    # Remove inherited gateway overrides so the named default profile actually uses defaults.
    async def start(self, arguments: list[str]) -> "Child":
        environment = {
            key: value for key, value in os.environ.items() if not key.startswith("ASR_GATEWAY_")
        }
        if self.log_path is not None:
            self._log = self.log_path.open("xb")
        try:
            self.process = await asyncio.create_subprocess_exec(
                sys.executable,
                "-c",
                ENTRY,
                *arguments,
                cwd=ROOT,
                env=environment,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
        except BaseException:
            if self._log is not None:
                self._log.close()
            raise
        self.reader = asyncio.create_task(self.read(), name="diagnostic-child-logs")
        return self

    # Persist bounded stdout/stderr, including JSON exception traces; retain the live tail too.
    async def read(self) -> None:
        try:
            await self._read()
        finally:
            if self._log is not None:
                self._log.close()

    # Keep reading after the disk ceiling so child pipes cannot block; expose dropped byte counts.
    async def _read(self) -> None:
        assert self.process.stdout is not None
        while line := await self.process.stdout.readline():
            if self._log is not None:
                if self.log_bytes + len(line) <= LOG_LIMIT_BYTES and not self.dropped_log_bytes:
                    self._log.write(line)
                    self._log.flush()
                    self.log_bytes += len(line)
                else:
                    self.dropped_log_bytes += len(line)
            text = line.decode(errors="replace").strip()
            self.lines.append(text)
            try:
                event = json.loads(text)
                if "diagnostic_child_pid" in event:
                    self.pid = int(event["diagnostic_child_pid"])
                if event.get("event") == "gateway_configuration":
                    self.configuration = event["configuration"]
            except (ValueError, TypeError):
                pass
            if "cohort completed:" in text:
                print(self.label + ": " + text, flush=True)

    # Release only a PID printed by this launched child; never kill by port or process name.
    async def close(self) -> None:
        if self.process.returncode is None:
            if self.pid is not None and os.name == "nt":
                handle = WindowsProcess(self.pid, can_terminate=True)
                try:
                    handle.terminate()
                finally:
                    handle.close()
            else:
                self.process.terminate()
        await self.process.wait()
        await self.reader


# Probe the actual native worker/HTTP metrics listener before publishing simulated membership.
async def wait_http(child: Child, url: str, *, ready: bool = False) -> None:
    async with asyncio.timeout(30), httpx.AsyncClient(trust_env=False, timeout=1) as client:
        while True:
            if child.process.returncode is not None:
                raise RuntimeError("\n".join(child.lines))
            try:
                response = await client.get(url)
                if response.status_code == 200 and child.pid is not None:
                    if not ready or child.configuration is not None:
                        return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.05)


# Verify the individual registrations through the real range/watch path, including lease expiry.
async def wait_members(url: str, addresses: set[str]) -> list[dict[str, str]]:
    settings = GatewaySettings(etcd_endpoint=url)
    async with asyncio.timeout(20), httpx.AsyncClient(base_url=url, trust_env=False) as client:
        async with aclosing(EtcdDiscovery(client, settings).snapshots()) as views:
            async for view in views:
                if (
                    view.synchronized
                    and len(view.workers) == len(addresses)
                    and {worker.address for worker in view.workers} == addresses
                ):
                    return [asdict(worker) for worker in view.workers]
    raise RuntimeError("registry watch ended before expected membership was observed")


# Keep profiles separate and propagate unsuccessful benchmark or cleanup results to the shell.
async def run(args: argparse.Namespace) -> bool:
    args.output_directory.mkdir(parents=True, exist_ok=True)
    kind = "live_etcd" if args.etcd_bin else "simulated_registry"
    summary: dict[str, Any] = {
        "evidence_kind": kind,
        "reports": [],
        "limitations": ["idle child termination is not graceful drain evidence"],
    }
    for profile in args.profiles.split(","):
        children: list[Child] = []
        logs = args.output_directory / f"{profile}-logs"
        logs.mkdir(exist_ok=False)
        owners = AsyncExitStack()
        registry = None
        live_url = None
        registrations = None
        try:
            if args.etcd_bin:
                live_url, versions = await owners.enter_async_context(local_etcd(args.etcd_bin))
                summary["etcd_version"] = versions
            workers, endpoints = [], []
            for index in range(args.workers):
                port, metrics_port = free_port(), free_port()
                settings = WorkerSettings(
                    args.model_dir,
                    model_profile=args.model_profile,
                    port=port,
                    metrics_port=metrics_port,
                    etcd_endpoint=live_url,
                    capacity=args.worker_capacity,
                    allocation_diagnostics=args.allocation_diagnostics,
                )
                command = [
                    "asr_worker.main",
                    "--model-dir",
                    str(args.model_dir),
                    "--model-profile",
                    settings.model_profile,
                    "--port",
                    str(port),
                    "--metrics-port",
                    str(metrics_port),
                    "--capacity",
                    str(settings.capacity),
                ]
                if live_url:
                    command.extend(["--etcd-endpoint", live_url])
                if settings.allocation_diagnostics:
                    command.append("--allocation-diagnostics")
                child = await Child(f"worker-{index}", logs / f"worker-{index}.log").start(command)
                children.append(child)
                metrics = f"http://127.0.0.1:{metrics_port}/metrics"
                await wait_http(child, metrics)
                address = f"127.0.0.1:{port}"
                endpoints.append(WorkerEndpoint(f"diagnostic-{index}", address))
                workers.append(
                    {
                        "address": address,
                        "pid": child.pid,
                        "metrics_url": metrics,
                        "settings": asdict(settings),
                        "command": command,
                    }
                )
            if live_url:
                registry_url = live_url
                registrations = await wait_members(live_url, {ep.address for ep in endpoints})
            else:
                registry = await RegistryPeer(endpoints).start()
                registry_url = registry.url
            port = free_port()
            config = {
                "host": "127.0.0.1",
                "port": port,
                "etcd_endpoint": registry_url,
                "vad_model_path": str(args.vad_model),
                "log_level": "INFO",
                "vad_diagnostics": args.vad_diagnostics,
                "loop_diagnostics": args.loop_diagnostics,
                "allocation_diagnostics": args.allocation_diagnostics,
            }
            # Opt-in walkthrough tracing reuses bounded instrumentation without changing deadlines.
            if args.trace_flow:
                config["profiling_mode"] = "trace"
            # Explicit experiment overrides are recorded in YAML and startup configuration.
            for field, value in (
                ("max_sessions", args.gateway_max_sessions),
                ("max_vad_jobs", args.gateway_max_vad_jobs),
                ("vad_threads", args.gateway_vad_threads),
                ("vad_batch_size", args.gateway_vad_batch_size),
                ("client_chunk_samples", args.gateway_client_chunk_samples),
                ("worker_packet_max_samples", args.gateway_worker_packet_max_samples),
            ):
                if value is not None:
                    config[field] = value
            if profile == "diagnostic":
                config.update(acceptance_timeout_ms=1000, allocation_timeout_ms=2000)
            config_path = args.output_directory / f"{profile}-gateway.yaml"
            config_path.write_text(json.dumps(config, indent=2))
            gateway = await Child("gateway", logs / "gateway.log").start(
                ["asr_gateway.main", "--config", str(config_path)]
            )
            children.append(gateway)
            await wait_http(gateway, f"http://127.0.0.1:{port}/health/ready", ready=True)
            # Readiness includes the startup configuration log; use actual settings for smoke/load.
            assert gateway.configuration is not None
            deployment = {
                "evidence_kind": kind,
                "profile": profile,
                "etcd_endpoint": registry_url,
                "gateway": {
                    "url": f"ws://127.0.0.1:{port}/v1/asr/stream",
                    "pid": gateway.pid,
                    "metrics_url": f"http://127.0.0.1:{port}/metrics",
                    "settings": gateway.configuration,
                },
                "workers": workers,
                "artifacts": [
                    str(args.vad_model),
                    str(args.model_dir / "tokens.txt"),
                    *(str(p) for p in sorted(args.model_dir.glob("*.onnx"))),
                ],
                "notes": "Separate client, gateway and native worker processes.",
                "log_directory": str(logs),
            }
            if live_url:
                deployment["registered_workers"] = registrations
                deployment["etcd_version"] = versions
                smoke = await Child("smoke", logs / "smoke.log").start(
                    [
                        "asr_gateway.smoke",
                        str(args.model_dir / "test_wavs" / "0.wav"),
                        "--url",
                        deployment["gateway"]["url"],
                        "--chunk-samples",
                        str(gateway.configuration["client_chunk_samples"]),
                        "--expect-contains",
                        "yellow lamps",
                        "--json-out",
                        str(args.output_directory / f"{profile}-smoke.json"),
                    ]
                )
                children.append(smoke)
                async with asyncio.timeout(100):
                    if await smoke.process.wait():
                        await smoke.reader
                        raise RuntimeError("public WAV smoke failed: " + "\n".join(smoke.lines))
            manifest = args.output_directory / f"{profile}-deployment.json"
            manifest.write_text(json.dumps(deployment, default=str, indent=2))
            output = args.output_directory / f"{profile}.json"
            benchmark = await Child("benchmark", logs / "benchmark.log").start(
                [
                    "tools/benchmark_gateway.py",
                    "--wav",
                    str(args.wav or args.model_dir / "test_wavs" / "0.wav"),
                    "--deployment",
                    str(manifest),
                    "--output",
                    str(output),
                    "--concurrency",
                    args.concurrency,
                    "--scenarios",
                    args.scenarios,
                    "--transport",
                    args.transport,
                    "--waves",
                    str(args.waves),
                    "--soak-seconds",
                    str(args.soak_seconds),
                    "--warmup",
                    str(args.warmup),
                    *(["--capture-paced"] if args.capture_paced else []),
                    *(
                        [
                            "--speech-start",
                            str(args.speech_start),
                            "--speech-end",
                            str(args.speech_end),
                        ]
                        if args.speech_start is not None
                        else []
                    ),
                ]
            )
            children.append(benchmark)
            async with asyncio.timeout(1800):
                code = await benchmark.process.wait()
                await benchmark.reader
            summary["reports"].append(
                {"profile": profile, "exit_code": code, "report": str(output)}
            )
            print(f"{profile}: generator exit={code}; {output}", flush=True)
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            results = await asyncio.gather(
                *(child.close() for child in reversed(children)), return_exceptions=True
            )
            errors = [str(result) for result in results if isinstance(result, BaseException)]
            try:
                if registry is not None:
                    await registry.aclose()
                if live_url:
                    await wait_members(live_url, set())
                    summary.setdefault("empty_registry_after_shutdown", []).append(profile)
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
            finally:
                await owners.aclose()
            if errors:
                summary.setdefault("cleanup_errors", []).extend(errors)
            summary.setdefault("logs", {})[profile] = {
                child.label: {
                    "path": str(child.log_path),
                    "bytes_written": child.log_bytes,
                    "bytes_dropped": child.dropped_log_bytes,
                    "limit_bytes": LOG_LIMIT_BYTES,
                }
                for child in children
            }
            (args.output_directory / "diagnostic-summary.json").write_text(
                json.dumps(summary, indent=2)
            )
    return not summary.get("cleanup_errors") and all(
        r["exit_code"] == 0 for r in summary["reports"]
    )


# Provide an explicit opt-in diagnostic harness, separate from the real-deployment benchmark CLI.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument(
        "--model-profile", choices=tuple(MODEL_PROFILES), default=DEFAULT_WORKER_MODEL_PROFILE
    )
    parser.add_argument("--vad-model", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument(
        "--etcd-bin", type=Path, help="start this real etcd on private loopback ports"
    )
    parser.add_argument("--wav", type=Path, help="benchmark WAV (public smoke always uses 0.wav)")
    parser.add_argument(
        "--speech-start", type=float, help="independent WAV-relative onset in seconds"
    )
    parser.add_argument("--speech-end", type=float, help="independent WAV-relative end in seconds")
    parser.add_argument("--transport", choices=("gateway", "direct", "compare"), default="compare")
    parser.add_argument("--waves", type=int, choices=range(1, 101), default=2)
    parser.add_argument("--profiles", default="default,diagnostic")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument(
        "--worker-capacity",
        type=int,
        default=1,
        help="maximum active utterances per worker, recorded in deployment settings (default: 1)",
    )
    parser.add_argument("--concurrency", default="1,2")
    parser.add_argument(
        "--gateway-max-sessions",
        type=int,
        help="override gateway session capacity for this experiment",
    )
    parser.add_argument(
        "--gateway-max-vad-jobs",
        type=int,
        help="override gateway queued-plus-running VAD job capacity for this experiment",
    )
    parser.add_argument("--scenarios", default="burst,stagger,churn,soak")
    parser.add_argument(
        "--gateway-vad-threads",
        type=int,
        help="override gateway VAD executor threads; native intra/inter-op settings stay fixed",
    )
    parser.add_argument(
        "--gateway-vad-batch-size",
        type=int,
        choices=(1, 2, 3, 4),
        help="group up to this many ready VAD frames per executor call (default: 1)",
    )
    parser.add_argument(
        "--gateway-client-chunk-samples",
        type=int,
        choices=(320, 512, 1536),
        help="client PCM chunks (320=20 ms, 512=32 ms, 1536=96 ms); used by smoke and load",
    )
    parser.add_argument(
        "--gateway-worker-packet-max-samples",
        type=int,
        help="override adaptive worker PCM packet cap (1..1600 samples; 1536=96 ms)",
    )
    parser.add_argument("--soak-seconds", type=float, default=15)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--capture-paced",
        action="store_true",
        help="pace timed PCM sends at each packet end",
    )
    parser.add_argument(
        "--vad-diagnostics",
        action="store_true",
        help="log one-second VAD timing windows and per-session processing backlog",
    )
    parser.add_argument(
        "--loop-diagnostics",
        action="store_true",
        help="log synchronous event-loop operation wall/CPU timings and native thread ID",
    )
    parser.add_argument(
        "--trace-flow",
        action="store_true",
        help="enable bounded gateway event tracing for walkthroughs; not baseline timing",
    )
    parser.add_argument(
        "--allocation-diagnostics",
        action="store_true",
        help="capture allocation boundary timestamps in gateway and worker logs",
    )
    args = parser.parse_args()
    if args.worker_capacity < 1:
        parser.error("worker-capacity must be a positive integer")
    for name in ("gateway_max_sessions", "gateway_max_vad_jobs", "gateway_vad_threads"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"{name.replace('_', '-')} must be a positive integer")
    cap = args.gateway_worker_packet_max_samples
    if cap is not None and not 1 <= cap <= 1600:
        parser.error("gateway-worker-packet-max-samples must be between 1 and 1600")
    if (args.speech_start is None) != (args.speech_end is None):
        parser.error("supply both WAV-relative speech boundaries")
    if any(profile not in ("default", "diagnostic") for profile in args.profiles.split(",")):
        parser.error("profiles must be default and/or diagnostic")
    raise SystemExit(0 if asyncio.run(run(args)) else 1)


if __name__ == "__main__":
    main()
