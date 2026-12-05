"""Run isolated native benchmark processes against a SIMULATED registry, never live-etcd evidence.

This explicit test harness owns its child processes and an HTTP wire peer. It
records separate default and diagnostic configurations without changing serving
source. Only confirmed child PIDs are terminated, after idle checks whenever
possible. Forced idle termination does not prove graceful server shutdown.
"""

import argparse
import asyncio
import json
import os
import socket
import sys
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

import httpx
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_worker.config import WorkerSettings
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


# Select an unused loopback port; bind races fail startup explicitly rather than killing an owner.
def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


class Child:
    # Retain bounded logs and the real Python PID, which may differ from a Windows venv launcher.
    def __init__(self, label: str) -> None:
        self.label = label
        self.pid: int | None = None
        self.lines: deque[str] = deque(maxlen=100)
        self.configuration: dict[str, Any] | None = None

    # Remove inherited gateway overrides so the named default profile actually uses defaults.
    async def start(self, arguments: list[str]) -> "Child":
        environment = {
            key: value for key, value in os.environ.items() if not key.startswith("ASR_GATEWAY_")
        }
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
        self.reader = asyncio.create_task(self.read(), name="diagnostic-child-logs")
        return self

    # Consume all child logs without retaining unbounded transcript/model output.
    async def read(self) -> None:
        assert self.process.stdout is not None
        while line := await self.process.stdout.readline():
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


# Keep default and diagnostic datasets separate; preserve nonzero generator outcomes as evidence.
async def run(args: argparse.Namespace) -> None:
    args.output_directory.mkdir(parents=True, exist_ok=True)
    summary = {
        "evidence_kind": "simulated_registry",
        "reports": [],
        "limitations": ["not live etcd", "idle child termination is not graceful drain evidence"],
    }
    for profile in args.profiles.split(","):
        children: list[Child] = []
        registry = None
        try:
            workers, endpoints = [], []
            for index in range(args.workers):
                port, metrics_port = free_port(), free_port()
                settings = WorkerSettings(args.model_dir, port=port, metrics_port=metrics_port)
                command = [
                    "asr_worker.main",
                    "--model-dir",
                    str(args.model_dir),
                    "--port",
                    str(port),
                    "--metrics-port",
                    str(metrics_port),
                ]
                child = await Child(f"worker-{index}").start(command)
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
            registry = await RegistryPeer(endpoints).start()
            port = free_port()
            config = {
                "host": "127.0.0.1",
                "port": port,
                "etcd_endpoint": registry.url,
                "vad_model_path": str(args.vad_model),
                "log_level": "INFO",
            }
            if profile == "diagnostic":
                config.update(acceptance_timeout_ms=1000, allocation_timeout_ms=2000)
            config_path = args.output_directory / f"{profile}-gateway.yaml"
            config_path.write_text(json.dumps(config, indent=2))
            gateway = await Child("gateway").start(
                ["asr_gateway.main", "--config", str(config_path)]
            )
            children.append(gateway)
            await wait_http(gateway, f"http://127.0.0.1:{port}/health/ready", ready=True)
            deployment = {
                "evidence_kind": "simulated_registry",
                "profile": profile,
                "etcd_endpoint": registry.url,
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
                "notes": "Separate client/gateway/worker processes; simulated HTTP registry.",
            }
            manifest = args.output_directory / f"{profile}-deployment.json"
            manifest.write_text(json.dumps(deployment, default=str, indent=2))
            output = args.output_directory / f"{profile}.json"
            benchmark = await Child("benchmark").start(
                [
                    "tools/benchmark_gateway.py",
                    "--wav",
                    str(args.model_dir / "test_wavs" / "0.wav"),
                    "--deployment",
                    str(manifest),
                    "--output",
                    str(output),
                    "--concurrency",
                    args.concurrency,
                    "--scenarios",
                    args.scenarios,
                    "--soak-seconds",
                    str(args.soak_seconds),
                    "--warmup",
                    str(args.warmup),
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
        finally:
            results = await asyncio.gather(
                *(child.close() for child in reversed(children)), return_exceptions=True
            )
            errors = [str(result) for result in results if isinstance(result, BaseException)]
            if errors:
                summary["cleanup_errors"] = errors
            if registry is not None:
                await registry.aclose()
            (args.output_directory / "diagnostic-summary.json").write_text(
                json.dumps(summary, indent=2)
            )


# Provide an explicit opt-in diagnostic harness, separate from the real-deployment benchmark CLI.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--vad-model", required=True, type=Path)
    parser.add_argument("--output-directory", required=True, type=Path)
    parser.add_argument("--profiles", default="default,diagnostic")
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=2)
    parser.add_argument("--concurrency", default="1,2")
    parser.add_argument("--scenarios", default="burst,stagger,churn,soak")
    parser.add_argument("--soak-seconds", type=float, default=15)
    parser.add_argument("--warmup", type=int, default=1)
    args = parser.parse_args()
    if any(profile not in ("default", "diagnostic") for profile in args.profiles.split(",")):
        parser.error("profiles must be default and/or diagnostic")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
