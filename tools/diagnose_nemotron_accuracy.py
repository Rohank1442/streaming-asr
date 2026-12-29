"""Compare the existing Nemotron 160 ms artifact across isolated CPU runtimes.

This owner-run diagnostic is intentionally separate from serving and the timed
baseline. Runtime, gain and padding are controlled independently; memory safety
is supervised by the parent using the actual native Python process handle.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
import wave
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tools.check_nemotron_model import (
    ROOT,
    SAMPLE_RATE,
    WAV,
    _normalize,
    loaded_ort,
)
from tools.nemotron_artifacts import COMPONENTS, archive_name, file_record
from tools.nemotron_runtime import (
    CANDIDATE_VERSION,
    PIN,
    await_supervisor,
    runtime_versions,
    supervise_native,
    write_json,
)
from tools.windows_process_stats import WindowsProcess

MODEL_DIR = ROOT / "models" / archive_name(160).removesuffix(".tar.bz2")
CHUNK_SAMPLES = 400  # 25 ms, independent of the model's 160 ms stride.
CORPUS = (WAV, WAV.with_name("1.wav"))


@dataclass(frozen=True)
class Case:
    name: str
    version: str
    gain: float = 1.0
    leading_ms: int = 0
    trailing_ms: int = 660


CASES = (
    Case("A", PIN),
    Case("B", CANDIDATE_VERSION),
    Case("C", PIN, gain=1.8),
    Case("D", CANDIDATE_VERSION, gain=1.8),
    Case("E", CANDIDATE_VERSION, trailing_ms=800),
    Case("F", CANDIDATE_VERSION, leading_ms=160),
)


def cases_for(version: str) -> tuple[Case, ...]:
    return tuple(case for case in CASES if case.version == version)


def word_edits(
    reference: str, hypothesis: str, *, normalizer: Callable[[str], str] = _normalize
) -> tuple[int, int]:
    """Levenshtein distance on case/punctuation-normalized words."""
    expected, predicted = normalizer(reference).split(), normalizer(hypothesis).split()
    previous = list(range(len(predicted) + 1))
    for i, word in enumerate(expected, 1):
        current = [i]
        for j, token in enumerate(predicted, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (word != token)))
        previous = current
    return previous[-1], len(expected)


def corpus_references() -> dict[str, str]:
    entries = dict(
        line.split(maxsplit=1) for line in WAV.with_name("trans.txt").read_text().splitlines()
    )
    return {path.name: entries[path.name] for path in CORPUS}


def verify_inputs() -> dict[str, Any]:
    """Confirm that the previously checked artifacts have not changed."""
    receipt = json.loads((MODEL_DIR / "artifact-receipt.json").read_text(encoding="utf-8"))
    if receipt["requested_stride_ms"] != 160:
        raise ValueError("incorrect candidate receipt")
    files = {name: file_record(MODEL_DIR / name) for name in COMPONENTS}
    if any(record != receipt["files"].get(name) for name, record in files.items()):
        raise ValueError("candidate files no longer match the verified receipt")
    refs = corpus_references()
    return {
        "model_dir": str(MODEL_DIR),
        "model_files": files,
        "corpus": [{**file_record(path), "reference": refs[path.name]} for path in CORPUS],
        "settings": {
            "sample_rate": SAMPLE_RATE,
            "feature_dim": 128,
            "feed_interval_ms": 25,
            "num_threads": 2,
            "provider": "cpu",
            "decoding_method": "greedy_search",
            "enable_endpoint_detection": False,
            "model_type": "auto-detected (same as original smoke)",
            "paced": False,
            "warmup_streams_per_runtime": 1,
        },
        "cases": [asdict(case) for case in CASES],
    }


def gain_checked(samples: Any, gain: float) -> tuple[Any, float]:
    """Reject clipping rather than changing the waveform in an uncontrolled way."""
    import numpy as np

    scaled = samples * gain
    peak = float(np.max(np.abs(scaled))) if len(scaled) else 0.0
    if not math.isfinite(peak) or peak > 1.0:
        raise ValueError(f"gain {gain} would exceed normalized waveform range: peak={peak}")
    return scaled, peak


def read_pcm(path: Path) -> Any:
    import numpy as np

    with wave.open(str(path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"expected 16 kHz mono PCM16: {path}")
        samples = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    if not len(samples):
        raise ValueError(f"empty audio: {path}")
    return samples.astype(np.float32) / 32768.0


def recognize(recognizer: Any, pcm: Any, case: Case, reference: str) -> dict[str, Any]:
    """Decode a fresh stream; track source samples separately from synthetic padding."""
    import numpy as np

    samples, peak = gain_checked(pcm, case.gain)
    stream = recognizer.create_stream()
    decode_ms: list[float] = []
    first: dict[str, Any] | None = None
    fed = 0
    start = time.perf_counter()

    def drain(phase: str) -> None:
        nonlocal first
        while recognizer.is_ready(stream):
            if len(decode_ms) >= 300:
                raise ValueError("decode safety bound exceeded")
            before = time.perf_counter()
            recognizer.decode_stream(stream)
            decode_ms.append((time.perf_counter() - before) * 1000)
            text = str(recognizer.get_result(stream)).strip()
            if text and first is None:
                first = {
                    "text": text,
                    "source_samples_fed": fed,
                    "source_audio_fed_ms": fed * 1000 / SAMPLE_RATE,
                    "unpaced_elapsed_ms": (time.perf_counter() - start) * 1000,
                    "decode_count": len(decode_ms),
                    "phase": phase,
                }

    if case.leading_ms:
        stream.accept_waveform(SAMPLE_RATE, np.zeros(case.leading_ms * 16, dtype=np.float32))
        drain("leading_padding")
    for offset in range(0, len(samples), CHUNK_SAMPLES):
        chunk = samples[offset : offset + CHUNK_SAMPLES]
        stream.accept_waveform(SAMPLE_RATE, chunk)
        fed += len(chunk)
        drain("source_audio")
    stream.accept_waveform(SAMPLE_RATE, np.zeros(case.trailing_ms * 16, dtype=np.float32))
    stream.input_finished()
    drain("finalization")
    final = str(recognizer.get_result(stream)).strip()
    seconds = time.perf_counter() - start
    errors, words = word_edits(reference, final)
    sorted_ms = sorted(decode_ms)
    duration = len(samples) / SAMPLE_RATE
    return {
        "final_transcript": final,
        "reference": reference,
        "normalized_final": _normalize(final),
        "normalized_reference": _normalize(reference),
        "word_edits": errors,
        "reference_words": words,
        "wer": errors / words if words else None,
        "first_nonempty_result": first,
        "decode_count": len(decode_ms),
        "decode_mean_ms": statistics.mean(decode_ms) if decode_ms else None,
        "decode_p95_nearest_rank_ms": sorted_ms[math.ceil(0.95 * len(sorted_ms)) - 1]
        if sorted_ms
        else None,
        "source_audio_seconds": duration,
        "unpaced_seconds": seconds,
        "unpaced_rtf": seconds / duration,
        "peak_scaled_audio": peak,
    }


def run_child(version: str, output: Path) -> None:
    """Announce the real PID and wait for the parent's memory observer before loading."""
    await_supervisor(output)
    versions = runtime_versions(version)
    import sherpa_onnx

    report: dict[str, Any] = {
        "status": "running",
        "pid": os.getpid(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "executable": sys.executable,
        "packages": versions,
        "results": [],
    }
    result_path = output / "results.json"
    observer = WindowsProcess(os.getpid())
    try:
        started = time.perf_counter()
        recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(MODEL_DIR / COMPONENTS[0]),
            encoder=str(MODEL_DIR / COMPONENTS[1]),
            decoder=str(MODEL_DIR / COMPONENTS[2]),
            joiner=str(MODEL_DIR / COMPONENTS[3]),
            sample_rate=SAMPLE_RATE,
            feature_dim=128,
            num_threads=2,
            decoding_method="greedy_search",
            provider="cpu",
            enable_endpoint_detection=False,
        )
        report["model_load_seconds"] = time.perf_counter() - started
        report["native_onnxruntime"] = loaded_ort()
        report["memory_after_model_load"] = observer.memory_snapshot()
        write_json(result_path, report)
        print(f"{version}: loaded in {report['model_load_seconds']:.2f}s, warming up", flush=True)

        references = corpus_references()
        audio = {path.name: read_pcm(path) for path in CORPUS}
        recognize(recognizer, audio[WAV.name], Case("warmup", version), references[WAV.name])
        report["warmup_completed"] = True
        for case in cases_for(version):
            for name, pcm in audio.items():
                result = recognize(recognizer, pcm, case, references[name])
                result.update({"case": case.name, "wav": name, "settings": asdict(case)})
                report["results"].append(result)
                report["memory_last_checkpoint"] = observer.memory_snapshot()
                write_json(result_path, report)
                print(
                    f"{case.name} {name}: WER {result['wer']:.1%} — {result['final_transcript']}",
                    flush=True,
                )
        report["status"] = "completed"
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        observer.close()
        write_json(result_path, report)


def supervise(python: Path, version: str, output: Path) -> dict[str, Any]:
    """Run one native model at a time and stop on the unchanged host memory limits."""
    output.mkdir()
    command = [
        str(python),
        "-X",
        "utf8",
        "-m",
        "tools.diagnose_nemotron_accuracy",
        "--output-directory",
        str(output),
        "--child-version",
        version,
    ]
    process = supervise_native(command, output, ROOT, log_name="runtime.log")
    observation = {
        "version": version,
        **process,
        "result_file": str(output / "results.json"),
        "log_file": str(output / "runtime.log"),
    }
    write_json(output / "process.json", observation)
    return observation


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate edits by reference word count, never average per-WAV WERs."""
    per_case = {}
    for case in CASES:
        rows = [row for row in results if row["case"] == case.name]
        words = sum(row["reference_words"] for row in rows)
        errors = sum(row["word_edits"] for row in rows)
        per_case[case.name] = {
            "settings": asdict(case),
            "completed_recordings": len(rows),
            "expected_recordings": len(CORPUS),
            "reference_words": words,
            "word_edits": errors,
            "corpus_wer": errors / words if words else None,
        }
    return per_case


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--candidate-python", type=Path)
    parser.add_argument("--child-version", choices=(PIN, CANDIDATE_VERSION), help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output_directory.resolve()
    if args.child_version:
        run_child(args.child_version, output)
        return 0
    if args.candidate_python is None or not args.candidate_python.is_file():
        parser.error("--candidate-python must point to the isolated Python executable")
    candidate = args.candidate_python.resolve()
    if candidate == Path(sys.executable).resolve():
        parser.error("candidate must use a separate Python environment")
    output.mkdir(parents=True, exist_ok=False)
    summary: dict[str, Any] = {"status": "running", "runs": [], "results": []}
    try:
        summary["inputs"] = verify_inputs()
        for python, version in ((Path(sys.executable), PIN), (candidate, CANDIDATE_VERSION)):
            print(f"Running {version} (see {output / version / 'runtime.log'})", flush=True)
            observation = supervise(python, version, output / version)
            summary["runs"].append(observation)
            result_path = Path(observation["result_file"])
            result = (
                json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
            )
            summary["results"].extend(result.get("results", []))
            observation["runtime"] = {
                key: value for key, value in result.items() if key != "results"
            }
            if (
                observation["exit_code"] != 0
                or observation["stopped"]
                or observation["observer_error"]
                or result.get("status") != "completed"
            ):
                raise RuntimeError(f"{version} did not complete; see runtime.log and process.json")
            write_json(output / "summary.json", summary)
        summary["status"] = "completed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        print(summary["error"], flush=True)
    finally:
        summary["case_summary"] = aggregate(summary["results"])
        write_json(output / "summary.json", summary)
    for name, case in summary["case_summary"].items():
        wer = case["corpus_wer"]
        print(
            f"{name}: {case['completed_recordings']}/{len(CORPUS)} WAVs; WER {wer:.2%}"
            if wer is not None
            else f"{name}: not measured"
        )
    print(f"Evidence: {output / 'summary.json'}", flush=True)
    return int(summary["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
