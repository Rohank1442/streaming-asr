"""Step 1 only: verify an official Nemotron archive and isolate a bounded CPU smoke."""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import math
import platform
import re
import statistics
import sys
import tarfile
import time
import wave
from pathlib import Path
from typing import Any

from tools.nemotron_artifacts import (
    COMPONENTS,
    archive_name,
    file_record,
    inspect_onnx,
    stage_archive,
)
from tools.nemotron_runtime import (
    CANDIDATE_VERSION,
    PIN,
    await_supervisor,
    runtime_versions,
    supervise_native,
    write_json,
)
from tools.windows_process_stats import (
    available_system_memory_bytes,
    installed_memory_bytes,
    system_visible_memory_bytes,
)

ROOT = Path(__file__).resolve().parents[1]
WAV = ROOT / "models/sherpa-onnx-streaming-zipformer-en-2023-06-26/test_wavs/0.wav"
SAMPLE_RATE = 16_000


def write_report(path: Path, report: dict[str, Any]) -> None:
    write_json(path, report)


def environment(expected_version: str = PIN) -> dict[str, Any]:
    versions = runtime_versions(expected_version)
    return {
        "python": sys.version,
        "executable": sys.executable,
        "runtime_requested": expected_version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "versions": versions,
        "installed_memory_bytes": installed_memory_bytes(),
        "system_visible_memory_bytes": system_visible_memory_bytes(),
        "available_memory_bytes": available_system_memory_bytes(),
        "provider": "cpu",
        "num_threads": 2,
        "decoding_method": "greedy_search",
        "sample_rate": SAMPLE_RATE,
        "feed_interval_ms": 25,
        "gain": 1.0,
        "leading_padding_ms": 0,
        "tail_padding_ms": 660,
        "enable_endpoint_detection": False,
    }


def validate_encoder(inspection: dict, stride_ms: int) -> int:
    metadata = inspection["metadata"]
    if metadata.get("model_type") != "EncDecHybridRNNTCTCBPEModel":
        raise ValueError(f"unexpected model type: {metadata.get('model_type')}")
    if metadata.get("feat_dim") != "128":
        raise ValueError(f"unexpected Nemotron feature dimension: {metadata.get('feat_dim')}")
    # The official exporter records chunk size in ms and chunk shift in 10 ms features.
    if int(metadata.get("chunk_size_ms", "-1")) != stride_ms:
        raise ValueError(f"archive name and encoder chunk metadata disagree: {metadata}")
    if int(metadata.get("chunk_shift", "-1")) * 10 != stride_ms:
        raise ValueError(f"unexpected encoder chunk shift: {metadata.get('chunk_shift')}")
    return int(metadata["feat_dim"])


def loaded_ort() -> dict[str, str]:
    """Identify the already-loaded native DLL, not the separate Python ORT wheel."""
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.GetModuleHandleW.argtypes = (ct.c_wchar_p,)
    kernel.GetModuleHandleW.restype = ct.c_void_p
    handle = kernel.GetModuleHandleW("onnxruntime.dll")
    if not handle:
        raise ValueError("native ONNX Runtime DLL not found in the smoke process")
    kernel.GetModuleFileNameW.argtypes = (ct.c_void_p, ct.c_wchar_p, ct.c_uint32)
    kernel.GetModuleFileNameW.restype = ct.c_uint32
    path = ct.create_unicode_buffer(32768)
    if not kernel.GetModuleFileNameW(handle, path, len(path)):
        raise ct.WinError(ct.get_last_error())

    class ApiBase(ct.Structure):
        _fields_ = [("get_api", ct.c_void_p), ("get_version", ct.WINFUNCTYPE(ct.c_char_p))]

    # Read the native runtime's public version string without loading a second DLL.
    library = ct.WinDLL(path.value, handle=handle)
    library.OrtGetApiBase.argtypes = ()
    library.OrtGetApiBase.restype = ct.POINTER(ApiBase)
    version = library.OrtGetApiBase().contents.get_version()
    if not version:
        raise ValueError("native ONNX Runtime did not report its version")
    return {"dll": path.value, "version": version.decode("ascii")}


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.casefold()))


def smoke(
    model_dir: Path,
    feature_dim: int,
    *,
    components: tuple[str, ...] = COMPONENTS,
) -> dict[str, Any]:
    # Import native packages only inside the isolated process, after preflight.
    import numpy as np
    import sherpa_onnx

    print("Loading candidate with selected runtime", flush=True)
    started = time.perf_counter()
    recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(model_dir / components[0]),
        encoder=str(model_dir / components[1]),
        decoder=str(model_dir / components[2]),
        joiner=str(model_dir / components[3]),
        sample_rate=SAMPLE_RATE,
        feature_dim=feature_dim,
        num_threads=2,
        decoding_method="greedy_search",
        provider="cpu",
        enable_endpoint_detection=False,
    )
    load_seconds = time.perf_counter() - started
    native_runtime = loaded_ort()
    print(f"Loaded in {load_seconds:.2f}s: ORT {native_runtime['version']}", flush=True)
    stream = recognizer.create_stream()
    decode_count = 0
    decode_ms: list[float] = []
    fed_samples = 0
    first_partial: dict[str, Any] | None = None
    first_ready: dict[str, Any] | None = None
    empty_before_first_text = 0
    stream_started = time.perf_counter()

    def drain(finalizing: bool) -> None:
        nonlocal decode_count, first_partial, first_ready, empty_before_first_text
        while recognizer.is_ready(stream):
            if first_ready is None:
                first_ready = {
                    "source_audio_fed_ms": fed_samples * 1000 / SAMPLE_RATE,
                    "unpaced_elapsed_ms": (time.perf_counter() - stream_started) * 1000,
                    "finalization": finalizing,
                }
            if decode_count >= 300:
                raise ValueError("smoke decode count exceeded safety bound")
            started = time.perf_counter()
            recognizer.decode_stream(stream)
            decode_ms.append((time.perf_counter() - started) * 1000)
            decode_count += 1
            text = str(recognizer.get_result(stream)).strip()
            if not text and first_partial is None:
                empty_before_first_text += 1
            if text and first_partial is None:
                first_partial = {
                    "text": text,
                    "source_samples_fed": fed_samples,
                    "source_audio_fed_ms": fed_samples * 1000 / SAMPLE_RATE,
                    "unpaced_elapsed_ms": (time.perf_counter() - stream_started) * 1000,
                    "decode_count": decode_count,
                    "finalization": finalizing,
                }
                print(f"First nonempty result: {text}", flush=True)

    with wave.open(str(WAV), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            raise ValueError("expected the shared 16 kHz mono PCM16 reference")
        while pcm := audio.readframes(400):  # 25 ms, unpaced compatibility smoke only
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            stream.accept_waveform(SAMPLE_RATE, samples)
            fed_samples += len(samples)
            drain(False)
    stream.accept_waveform(SAMPLE_RATE, np.zeros(SAMPLE_RATE * 66 // 100, dtype=np.float32))
    stream.input_finished()
    drain(True)
    final_text = str(recognizer.get_result(stream)).strip()
    elapsed = time.perf_counter() - stream_started
    sorted_ms = sorted(decode_ms)
    # This is a recognizable-content smoke, not a model accuracy acceptance test.
    reference = next(
        line.partition(" ")[2]
        for line in WAV.with_name("trans.txt").read_text().splitlines()
        if line.startswith("0.wav ")
    )
    passed = bool(first_partial and "yellow lamps" in _normalize(final_text))
    result = {
        "status": "passed" if passed else "failed",
        "execution_completed": True,
        "transcript_gate_passed": passed,
        "model_load_seconds": load_seconds,
        "native_onnxruntime": native_runtime,
        "feature_dim": feature_dim,
        "first_nonempty_result": first_partial,
        "first_ready": first_ready,
        "empty_decodes_before_first_text": empty_before_first_text,
        "decoded_steps": decode_count,
        "final_transcript": final_text,
        "reference_transcript": reference,
        "normalized_full_transcript_match": _normalize(final_text) == _normalize(reference),
        "source_audio_seconds": fed_samples / SAMPLE_RATE,
        "unpaced_seconds": elapsed,
        "unpaced_rtf": elapsed / (fed_samples / SAMPLE_RATE),
        "decode_mean_ms": statistics.mean(decode_ms) if decode_ms else None,
        "decode_p95_nearest_rank_ms": (
            sorted_ms[math.ceil(0.95 * len(sorted_ms)) - 1] if sorted_ms else None
        ),
        "tail_padding_ms": 660,
        "mode": "unpaced cold-stream compatibility smoke; not a latency benchmark",
    }
    print(f"Final: {final_text}", flush=True)
    # Function-scope references and process exit release the isolated native state.
    return result


def run_isolated(args: argparse.Namespace, output: Path) -> dict[str, Any]:
    """Monitor only the child we launch; stop on timeout or low available RAM."""
    command = [
        sys.executable,
        "-X",
        "utf8",
        "-m",
        "tools.check_nemotron_model",
        "--stride-ms",
        str(args.stride_ms),
        "--output-directory",
        str(output),
        "--runtime-version",
        args.runtime_version,
        "--smoke-child",
    ]
    observation = supervise_native(command, output, ROOT, log_name="smoke.log")
    return {
        **observation,
        "sampled_memory_counters_max": observation["sampled_native_memory_max"],
        "result_file": "smoke-result.json",
        "log_file": "smoke.log",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride-ms", type=int, required=True, choices=(80, 160))
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--runtime-version", choices=(PIN, CANDIDATE_VERSION), default=PIN)
    parser.add_argument("--smoke-child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output_directory.resolve()
    archive = ROOT / "models" / archive_name(args.stride_ms)
    if args.smoke_child:
        await_supervisor(output)
        versions = runtime_versions(args.runtime_version)
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if manifest["environment"]["versions"] != versions:
            raise ValueError("native child runtime differs from verified parent environment")
        result = smoke(archive.with_suffix("").with_suffix(""), manifest["feature_dim"])
        result["runtime_version"] = args.runtime_version
        result["versions"] = versions
        write_report(output / "smoke-result.json", result)
        return int(result["status"] != "passed")
    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {"stride_ms": args.stride_ms, "status": "failed"}
    try:
        report["environment"] = environment(args.runtime_version)
        report["wav"] = file_record(WAV)
        model_dir, provenance = stage_archive(archive, args.stride_ms)
        report["artifacts"] = provenance
        report["onnx"] = {}
        for filename in COMPONENTS[1:]:
            print(f"Inspecting {filename}", flush=True)
            inspection = inspect_onnx(model_dir / filename)
            report["onnx"][filename] = inspection
            if not any("Quant" in op or "Integer" in op for op in inspection["operator_counts"]):
                raise ValueError(
                    f"no quantization operators observed in {filename}; review required"
                )
        report["feature_dim"] = validate_encoder(report["onnx"][COMPONENTS[1]], args.stride_ms)
        write_report(output / "manifest.json", report)
        report["smoke_process"] = run_isolated(args, output)
        if (output / "smoke-result.json").is_file():
            report["smoke"] = json.loads((output / "smoke-result.json").read_text(encoding="utf-8"))
        process = report["smoke_process"]
        if process["stopped"] or process["observer_error"]:
            raise ValueError(
                f"native supervision stopped: {process['stopped'] or process['observer_error']}"
            )
        if (
            report.get("smoke", {}).get("execution_completed")
            and not report["smoke"]["transcript_gate_passed"]
        ):
            raise ValueError("native inference completed but transcript verification failed")
        if process["exit_code"] != 0 or report.get("smoke", {}).get("status") != "passed":
            raise ValueError("isolated CPU smoke execution failed; inspect smoke.log")
        report["status"] = "passed"
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        report["error"] = str(exc)
        print(f"Verification stopped: {exc}", file=sys.stderr, flush=True)
    finally:
        write_report(output / "manifest.json", report)
    print(f"Verification {report['status']}; evidence: {output}", flush=True)
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
