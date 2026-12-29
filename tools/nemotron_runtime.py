"""Isolated Nemotron runtime validation and memory-bounded native supervision."""

from __future__ import annotations

import importlib.metadata as packages
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from tools.windows_process_stats import WindowsProcess, available_system_memory_bytes

PIN = "1.12.29"
CANDIDATE_VERSION = "1.13.5"
NUMPY_VERSION = "1.26.1"
MIN_AVAILABLE_BYTES = 2560 * 2**20
LOW_MEMORY_BYTES = 384 * 2**20
TIMEOUT_SECONDS = 300


def runtime_versions(expected: str) -> dict[str, str | None]:
    """Validate the selected wheel pair; Python ORT is independent and optional."""
    if expected not in (PIN, CANDIDATE_VERSION):
        raise ValueError(f"unapproved Sherpa-ONNX runtime: {expected}")
    required = {"sherpa-onnx": expected, "sherpa-onnx-core": expected, "numpy": NUMPY_VERSION}
    try:
        versions: dict[str, str | None] = {name: packages.version(name) for name in required}
    except packages.PackageNotFoundError as exc:
        raise ValueError(f"missing required runtime package: {exc.name}") from exc
    if versions != required or sys.version_info[:2] != (3, 11):
        raise ValueError(f"expected Python 3.11 and packages {required}; found {versions}")
    try:
        versions["onnxruntime"] = packages.version("onnxruntime")
    except packages.PackageNotFoundError:
        versions["onnxruntime"] = None
    return versions


def write_json(path: Path, report: dict[str, Any]) -> None:
    """Publish complete JSON checkpoints, never a partially written PID/report."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(path)


def await_supervisor(output: Path) -> None:
    """Announce the real Python PID and block before importing/loading native ASR."""
    write_json(output / "pid.json", {"pid": os.getpid()})
    deadline = time.monotonic() + 30
    while not (output / "start").exists():
        if time.monotonic() >= deadline:
            raise TimeoutError("parent did not authorize native loading")
        time.sleep(0.05)


def supervise_native(
    command: list[str],
    output: Path,
    cwd: Path,
    *,
    log_name: str,
    timeout_seconds: int = TIMEOUT_SECONDS,
    minimum_available_bytes: int = MIN_AVAILABLE_BYTES,
) -> dict[str, Any]:
    """Observe the native process, not its Windows virtualenv redirector.

    Diagnostics use this same handshake and emergency memory policy. The
    caller owns a fresh output directory; a child cannot load before it announces
    its PID and the parent acquires a process handle. The admission threshold may
    be relaxed for an explicit evidence-gathering run, never below the emergency floor.
    """
    if minimum_available_bytes < LOW_MEMORY_BYTES:
        raise ValueError("admission threshold cannot be below the emergency memory floor")
    available = available_system_memory_bytes()
    if available < minimum_available_bytes:
        raise ValueError(
            f"only {available / 2**20:.0f} MiB available; "
            f"need {minimum_available_bytes / 2**20:.0f} MiB"
        )
    peak: dict[str, int] = {}
    minimum_available = available
    stopped: str | None = None
    error: str | None = None
    native_pid: int | None = None
    observer: WindowsProcess | None = None
    with (output / log_name).open("w", encoding="utf-8") as log:
        child = subprocess.Popen(command, cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + timeout_seconds
        try:
            while child.poll() is None:
                minimum_available = min(minimum_available, available_system_memory_bytes())
                if time.monotonic() >= deadline or minimum_available < LOW_MEMORY_BYTES:
                    stopped = "timeout" if time.monotonic() >= deadline else "low physical memory"
                    break
                if observer is None and (output / "pid.json").is_file():
                    native_pid = int(json.loads((output / "pid.json").read_text())["pid"])
                    observer = WindowsProcess(native_pid, can_terminate=True)
                    (output / "start").touch()
                if observer is not None:
                    try:
                        snapshot = observer.memory_snapshot()
                    except OSError:
                        # A finished native process may outlive its sampled handle
                        # by a short launcher-exit interval; wait for that launcher.
                        if child.poll() is None:
                            child.wait(timeout=1)
                        break
                    peak = {key: max(value, peak.get(key, 0)) for key, value in snapshot.items()}
                time.sleep(0.25)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                if child.poll() is None:
                    if observer is not None:
                        observer.terminate()
                    if child.poll() is None:
                        child.terminate()
                    child.wait(timeout=10)
            finally:
                if observer is not None:
                    observer.close()
    return {
        "launcher_pid": child.pid,
        "native_pid": native_pid,
        "exit_code": child.returncode,
        "stopped": stopped,
        "observer_error": error,
        "initial_available_physical_bytes": available,
        "admission_minimum_available_bytes": minimum_available_bytes,
        "emergency_minimum_available_bytes": LOW_MEMORY_BYTES,
        "minimum_available_physical_bytes": minimum_available,
        "sampled_native_memory_max": peak,
        "memory_note": "page fault count includes soft faults, not a disk paging measurement",
    }
