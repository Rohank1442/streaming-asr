"""Benchmark a local Windows worker process with paced, concurrent gRPC WAV streams."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import platform
import socket
import sys
import time
import wave
import winreg
from collections import deque
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import grpc
import httpx
from asr_contracts.v1 import recognition_pb2 as pb
from asr_contracts.v1.rpc import recognition_rpc, worker_status_rpc
from asr_worker.config import WorkerSettings
from asr_worker.model_profiles import DEFAULT_WORKER_MODEL_PROFILE, MODEL_PROFILES, NUM_THREADS
from asr_worker.model_profiles import model_files as profile_model_files
from asr_worker.scheduling.batch_policy import FifoBatchPolicy
from run_sherpa_baseline import reference_for, word_error_rate
from windows_process_stats import (
    WindowsProcess,
    installed_memory_bytes,
    system_visible_memory_bytes,
)

_ROOT = Path(__file__).resolve().parents[1]
_RATE = 16_000
_FRAMES = 320
_SAMPLE_PERIOD = 0.2
_SCENARIOS = ((1, 1, 0), (2, 2, 40), (4, 1, 0), (4, 4, 0), (4, 4, 40))
_WORKER_ENTRY = (
    'import json, os, runpy; print(json.dumps({"benchmark_worker_pid": os.getpid()}), '
    'flush=True); runpy.run_module("asr_worker.main", run_name="__main__")'
)


@dataclass(frozen=True, slots=True)
class Clip:
    name: str
    chunks: tuple[bytes, ...]
    reference: str | None

    @property
    def duration(self) -> float:
        return sum(map(len, self.chunks)) / (2 * _RATE)


def load_clip(path: Path) -> Clip:
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, _RATE):
            raise ValueError(f"expected mono 16 kHz PCM16: {path}")
        chunks = tuple(iter(lambda: wav.readframes(_FRAMES), b""))
    if not chunks:
        raise ValueError(f"empty WAV: {path}")
    return Clip(path.name, chunks, reference_for(path))


def percentiles(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {}
    result = {}
    for p in (50, 95, 99):
        position = (len(ordered) - 1) * p / 100
        low, high = math.floor(position), math.ceil(position)
        result[f"p{p}"] = ordered[low] + (ordered[high] - ordered[low]) * (position - low)
    return result


async def stream(channel: grpc.aio.Channel, clip: Clip, start: asyncio.Barrier) -> dict:
    loop = asyncio.get_running_loop()
    uid = uuid4().hex
    rpc = recognition_rpc(channel)(timeout=clip.duration + 10)
    row = {"clip": clip.name, "audio_seconds": clip.duration}
    first_audio = first_partial = finish_at = final_at = None
    final = None
    max_pacing_lag = 0.0
    syncing = True
    try:
        sent_at = loop.time()
        await rpc.write(
            pb.RecognizeRequest(
                allocate=pb.AllocateUtterance(
                    utterance_id=uid,
                    audio_format=pb.AudioFormat(
                        sample_rate_hz=_RATE, channels=1, encoding=pb.AUDIO_ENCODING_PCM_S16LE
                    ),
                )
            )
        )
        accepted = await rpc.read()
        if (
            accepted is grpc.aio.EOF
            or accepted.utterance_id != uid
            or not accepted.HasField("accepted")
        ):
            raise ValueError("expected matching UtteranceAccepted")
        row["allocation_seconds"] = loop.time() - sent_at
        await start.wait()
        syncing = False

        async def send() -> None:
            nonlocal first_audio, finish_at, max_pacing_lag
            started = loop.time()
            frames = 0
            for sequence, pcm in enumerate(clip.chunks):
                frames += len(pcm) // 2
                due = started + frames / _RATE
                await asyncio.sleep(max(0.0, due - loop.time()))
                now = loop.time()
                max_pacing_lag = max(max_pacing_lag, now - due)
                if first_audio is None:
                    first_audio = now
                await rpc.write(
                    pb.RecognizeRequest(audio=pb.AudioChunk(sequence=sequence, pcm=pcm))
                )
            finish_at = loop.time()
            await rpc.write(
                pb.RecognizeRequest(
                    finish=pb.FinishUtterance(expected_chunk_count=len(clip.chunks))
                )
            )
            await rpc.done_writing()

        async def receive() -> None:
            nonlocal first_partial, final, final_at
            while (event := await rpc.read()) is not grpc.aio.EOF:
                if event.utterance_id != uid or final_at is not None:
                    raise ValueError("unexpected transcript ID or event after final")
                if event.HasField("partial"):
                    if not event.partial.text:
                        raise ValueError("empty partial")
                    if first_partial is None:
                        first_partial = loop.time()
                elif event.HasField("final") and finish_at is not None:
                    final, final_at = event.final.text, loop.time()
                else:
                    raise ValueError("unexpected recognition event")

        tasks = [asyncio.create_task(send()), asyncio.create_task(receive())]
        try:
            await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        if final is None or final_at is None or finish_at is None or first_audio is None:
            raise ValueError("recognition completed without a final transcript")
        row.update(
            code="ok",
            transcript=final,
            first_partial_seconds=(
                first_partial - first_audio if first_partial is not None else None
            ),
            finish_to_final_seconds=final_at - finish_at,
            paced_rtf=(final_at - first_audio) / clip.duration,
            max_pacing_lag_seconds=max_pacing_lag,
            wer=word_error_rate(clip.reference, final) if clip.reference else None,
        )
    except grpc.aio.AioRpcError as exc:
        row.update(code=exc.code().name.lower(), error=exc.details())
    except (ValueError, asyncio.BrokenBarrierError) as exc:
        row.update(code="client_error", error=str(exc) or type(exc).__name__)
    finally:
        if syncing:
            await start.abort()
        rpc.cancel()
    return row


async def wave_run(channel: grpc.aio.Channel, clip: Clip, capacity: int) -> list[dict]:
    barrier = asyncio.Barrier(capacity)
    return await asyncio.gather(*(stream(channel, clip, barrier) for _ in range(capacity)))


def free_ports() -> tuple[int, int]:
    with socket.socket() as first, socket.socket() as second:
        for probe in (first, second):
            probe.bind(("127.0.0.1", 0))
        return first.getsockname()[1], second.getsockname()[1]


async def scrape(client: httpx.AsyncClient, port: int) -> dict[str, float]:
    response = await client.get(f"http://127.0.0.1:{port}/metrics")
    response.raise_for_status()
    return {
        key.removeprefix("asr_worker_"): float(value)
        for key, value in (
            line.rsplit(" ", 1)
            for line in response.text.splitlines()
            if line.startswith("asr_worker_")
        )
    }


def metrics_summary(delta: dict[str, float]) -> dict:
    size_sum, size_count = delta["batch_size_sum"], delta["batch_size_count"]
    ones = int(delta['batch_size_bucket{le="1"}'])
    twos = int(delta['batch_size_bucket{le="2"}']) - ones
    large = int(delta['batch_size_bucket{le="4"}']) - ones - twos
    fours = int(size_sum) - ones - 2 * twos - 3 * large
    queue_count = delta["ready_queue_wait_seconds_count"]
    queue_p95_upper = None
    if queue_count:
        for name, count in delta.items():
            if name.startswith("ready_queue_wait_seconds_bucket") and count >= 0.95 * queue_count:
                bound = float(name.split('"')[1])
                queue_p95_upper = bound if math.isfinite(bound) else None
                break
    return {
        "effective_batch_size": size_sum / size_count if size_count else None,
        "batch_size_counts": {1: ones, 2: twos, 3: large - fours, 4: fours},
        "decode_batches": int(size_count),
        "queue_wait_mean_seconds": (
            delta["ready_queue_wait_seconds_sum"] / queue_count if queue_count else None
        ),
        "queue_wait_p95_bucket_upper_seconds": queue_p95_upper,
        "batch_execution_seconds": delta["batch_execution_seconds_sum"],
        "native_stalls": int(delta["native_stalls_total"]),
    }


async def benchmark(
    model: Path,
    clips: list[Clip],
    scenario: tuple[int, int, int],
    repeats: int,
    model_profile: str = DEFAULT_WORKER_MODEL_PROFILE,
) -> dict:
    capacity, maximum, wait = scenario
    port, metrics_port = free_ports()
    settings = WorkerSettings(
        model,
        port=port,
        metrics_port=metrics_port,
        capacity=capacity,
        batch_policy=FifoBatchPolicy(max_batch_size=maximum, batch_wait_ms=wait),
        model_profile=model_profile,
    )
    command = [
        sys.executable,
        "-c",
        _WORKER_ENTRY,
        "--model-dir",
        str(model),
        "--model-profile",
        model_profile,
        "--port",
        str(port),
        "--metrics-port",
        str(metrics_port),
        "--capacity",
        str(capacity),
        "--max-batch-size",
        str(maximum),
        "--batch-wait-ms",
        str(wait),
        "--log-level",
        "INFO",
    ]
    child = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        cwd=_ROOT,
    )
    logs: deque[str] = deque(maxlen=100)
    startup = asyncio.Event()
    worker: WindowsProcess | None = None
    ready = False

    async def read_worker_logs() -> None:
        nonlocal ready, worker
        assert child.stdout is not None
        try:
            while line := await child.stdout.readline():
                decoded = line.decode(errors="replace").strip()
                logs.append(decoded)
                try:
                    event = json.loads(decoded)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if worker is None and "benchmark_worker_pid" in event:
                    # A Windows venv launcher can have a different PID from the worker.
                    worker = WindowsProcess(event["benchmark_worker_pid"], can_terminate=True)
                if event.get("event") == "worker_ready":
                    ready = True
                    startup.set()
        finally:
            startup.set()

    log_reader = asyncio.create_task(read_worker_logs())
    try:
        async with asyncio.timeout(30):
            await startup.wait()
        if not ready:
            raise RuntimeError("worker exited during startup")
        if worker is None:
            raise RuntimeError("worker did not report its process ID")
        async with (
            grpc.aio.insecure_channel(settings.address) as channel,
            httpx.AsyncClient(timeout=2, trust_env=False) as client,
        ):
            status = await worker_status_rpc(channel)(pb.GetStatusRequest(), timeout=2)
            if status.state != pb.WORKER_LIFECYCLE_STATE_READY:
                raise RuntimeError("worker announced readiness without a READY status")
            warm = Clip(clips[0].name, clips[0].chunks[:100], None)
            warmed = await wave_run(channel, warm, capacity)
            if any(row["code"] != "ok" for row in warmed):
                raise RuntimeError(f"warm-up failed: {warmed}")

            before = await scrape(client, metrics_port)
            with closing(WindowsProcess(os.getpid())) as driver:
                worker_cpu, worker_rss = worker.sample()
                driver_cpu, driver_rss = driver.sample()
                peaks = [worker_rss, driver_rss]

                async def sample_memory() -> None:
                    while True:
                        await asyncio.sleep(_SAMPLE_PERIOD)
                        peaks[0] = max(peaks[0], worker.sample()[1])
                        peaks[1] = max(peaks[1], driver.sample()[1])

                sampler = asyncio.create_task(sample_memory())
                started = time.perf_counter()
                rows = []
                try:
                    for _ in range(repeats):
                        for clip in clips:
                            rows.extend(await wave_run(channel, clip, capacity))
                finally:
                    elapsed = time.perf_counter() - started
                    sampler.cancel()
                    (sample_result,) = await asyncio.gather(sampler, return_exceptions=True)
                if isinstance(sample_result, Exception):
                    raise sample_result
                end_worker_cpu, end_worker_rss = worker.sample()
                end_driver_cpu, end_driver_rss = driver.sample()
                peaks = [max(peaks[0], end_worker_rss), max(peaks[1], end_driver_rss)]
                if end_worker_cpu <= worker_cpu:
                    raise RuntimeError("worker process recorded no CPU time during recognition")
            # A successful response stream must finish with all physical worker ownership idle.
            idle = await worker_status_rpc(channel)(pb.GetStatusRequest(), timeout=2)
            if any(
                (
                    idle.occupied_slots,
                    idle.pending_audio_bytes,
                    idle.ready_queue_depth,
                    idle.active_batch_size,
                )
            ):
                raise RuntimeError("worker retained inference ownership after completed wave")
            after = await scrape(client, metrics_port)
    except Exception:
        print("\n".join(logs), file=sys.stderr)
        raise
    finally:
        if worker is not None:
            with closing(worker):
                worker.terminate()
        elif child.returncode is None:
            try:
                child.terminate()
            except ProcessLookupError:
                pass
        await asyncio.wait_for(child.wait(), 10)
        await log_reader

    ok = [row for row in rows if row["code"] == "ok"]
    audio = sum(row["audio_seconds"] for row in ok)
    references = [row for row in ok if row["wer"] is not None]
    word_counts = {clip.name: len(clip.reference.split()) for clip in clips if clip.reference}
    words = sum(word_counts[row["clip"]] for row in references)
    delta = {key: after[key] - value for key, value in before.items()}
    model_label = str(model.relative_to(_ROOT)) if model.is_relative_to(_ROOT) else model.name
    saved_command = command.copy()
    saved_command[0] = "python"
    saved_command[4] = model_label
    saved_settings = asdict(settings)
    saved_settings["model_dir"] = model_label
    return {
        "capacity": capacity,
        "max_batch_size": maximum,
        "batch_wait_ms": wait,
        "worker_settings": saved_settings,
        "worker_command": saved_command,
        "warmup_audio_seconds_per_stream": warm.duration,
        "elapsed_seconds": elapsed,
        "successes": len(ok),
        "failures": len(rows) - len(ok),
        "successful_utterances_per_second": len(ok) / elapsed,
        "successful_audio_seconds_per_wall_second": audio / elapsed,
        "worker_cpu_percent_of_one_core": (end_worker_cpu - worker_cpu) / elapsed * 100,
        "client_cpu_percent_of_one_core": (end_driver_cpu - driver_cpu) / elapsed * 100,
        "worker_sampled_peak_rss_bytes": peaks[0],
        "client_sampled_peak_rss_bytes": peaks[1],
        "wer": (
            sum(row["wer"] * word_counts[row["clip"]] for row in references) / words
            if words
            else None
        ),
        "wer_reference_words": words,
        "latency_and_rtf": {
            key: percentiles([row[key] for row in ok if row[key] is not None])
            for key in ("first_partial_seconds", "finish_to_final_seconds", "paced_rtf")
        },
        "metrics": metrics_summary(delta),
        "cleanup": {
            "occupied_slots": idle.occupied_slots,
            "pending_audio_bytes": idle.pending_audio_bytes,
            "ready_queue_depth": idle.ready_queue_depth,
            "active_batch_size": idle.active_batch_size,
            "shutdown": (
                "terminate owned idle worker, join process/log reader; not graceful-drain evidence"
            ),
        },
        "measurements": rows,
    }


def digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


async def run(args: argparse.Namespace) -> int:
    model = args.model_dir.resolve()
    wav_paths = args.wav or [model / "test_wavs" / name for name in ("0.wav", "1.wav")]
    clips = [load_clip(path) for path in wav_paths]
    if len({clip.name for clip in clips}) != len(clips):
        raise ValueError("benchmark WAV filenames must be distinct for reference accounting")
    with winreg.OpenKey(
        winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    ) as cpu_key:
        cpu_name = str(winreg.QueryValueEx(cpu_key, "ProcessorNameString")[0]).strip()
    report = {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "environment": {
            "cpu": cpu_name,
            "logical_cpus": os.cpu_count(),
            "installed_ram_bytes": installed_memory_bytes(),
            "system_visible_ram_bytes": system_visible_memory_bytes(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "packages": {
                name: version(name)
                for name in ("sherpa-onnx", "numpy", "grpcio", "protobuf", "httpx", "aiohttp")
            },
        },
        "model": {
            "directory": model.name,
            "profile": args.model_profile,
            "provider": "cpu",
            "native_threads": NUM_THREADS,
            "sha256": {
                name: digest(model / name)
                for name in profile_model_files("int8-encoder", args.model_profile).values()
            },
        },
        "workload": {
            "chunk_ms": 20,
            "repeats_per_wav": args.repeats,
            "rss_sample_period_s": _SAMPLE_PERIOD,
            "registry": "none; standalone worker over loopback gRPC",
            "pacing": "20 ms real-time-paced, normal runtime settings, no debugger",
            "leading_silence_ms": 0,
            "clips": [
                {
                    "name": clip.name,
                    "seconds": clip.duration,
                    "path": str(path.resolve()),
                    "sha256": digest(path),
                    "reference": clip.reference,
                }
                for clip, path in zip(clips, wav_paths, strict=True)
            ],
        },
        "scenarios": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scenarios = ((1, 4, 0),) if args.solo else _SCENARIOS
    for scenario in scenarios:
        result = await benchmark(model, clips, scenario, args.repeats, args.model_profile)
        report["scenarios"].append(result)
        args.output.write_text(json.dumps(report, default=str, indent=2) + "\n", encoding="utf-8")
        print(
            f"{scenario}: {result['successes']} OK, {result['failures']} failures, "
            f"mean batch {result['metrics']['effective_batch_size']}",
            flush=True,
        )
    return int(any(result["failures"] for result in report["scenarios"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument(
        "--model-profile", choices=tuple(MODEL_PROFILES), default=DEFAULT_WORKER_MODEL_PROFILE
    )
    parser.add_argument(
        "--wav", type=Path, nargs="+", help="explicit shared mono 16kHz evaluation WAVs"
    )
    parser.add_argument(
        "--solo", action="store_true", help="only capacity 1, batch cap 4, zero wait"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    arguments = parser.parse_args()
    if arguments.repeats < 1:
        parser.error("--repeats must be positive")
    raise SystemExit(asyncio.run(run(arguments)))
