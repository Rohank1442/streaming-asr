"""Owner-run single-stream model comparison runner (Nemotron and X-ASR suites).

The parent verifies inputs and supervises one native model process at a time.
Each child loads once, warms once, and measures independent streams. Raw traces
and incremental summaries remain on disk if a later run fails.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
import wave
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tools.baseline_model_profiles import X_ASR_PROFILE, get_profile
from tools.check_nemotron_model import ROOT, WAV, _normalize, loaded_ort
from tools.check_x_asr_model import normalize as normalize_unicode
from tools.diagnose_nemotron_accuracy import word_edits
from tools.nemotron_artifacts import file_record
from tools.nemotron_runtime import (
    CANDIDATE_VERSION,
    LOW_MEMORY_BYTES,
    MIN_AVAILABLE_BYTES,
    PIN,
    await_supervisor,
    runtime_versions,
    supervise_native,
    write_json,
)
from tools.windows_process_stats import WindowsProcess

CHUNK_MS = 25
GROUP_TIMEOUT = 900
ZIPFORMER = "zipformer-en-2023-06-26"
# Optional X-ASR comparison policy: allow more headroom than the exploratory smoke.
X_ASR_REDUCED_PREFLIGHT_BYTES = 1280 * 2**20


@dataclass(frozen=True)
class Group:
    name: str
    version: str
    profile: str
    precision: str


@dataclass(frozen=True)
class Clip:
    name: str
    speech_start_ms: float | None
    speech_end_ms: float | None


GROUPS = (
    Group("A-zipformer-runtime-matched", CANDIDATE_VERSION, ZIPFORMER, "int8-encoder"),
    Group("B-nemotron160", CANDIDATE_VERSION, "nemotron-en-0.6b-160ms", "int8"),
    Group("C-nemotron80", CANDIDATE_VERSION, "nemotron-en-0.6b-80ms", "int8"),
    Group("D-zipformer-pinned", PIN, ZIPFORMER, "int8-encoder"),
)
X_ASR_GROUPS = (
    Group("A-zipformer-pinned", PIN, ZIPFORMER, "int8-encoder"),
    Group("B-x-asr160-pinned", PIN, X_ASR_PROFILE, "int8-encoder-joiner"),
)
CLIPS = (Clip("0.wav", 380.0, 6150.0), Clip("1.wav", None, None))


def percentile(values: list[float], fraction: float) -> float | None:
    """Linearly interpolated empirical quantile, matching the gateway convention."""
    if not values:
        return None
    if not 0 <= fraction <= 1:
        raise ValueError("quantile must be in [0, 1]")
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def distribution(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "mean": sum(values) / len(values) if values else None,
        "p50": percentile(values, 0.5),
        "p95": percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def schedule(repetitions: int) -> list[tuple[int, bool, Clip]]:
    """Alternate mode and clip order; each repetition covers each pair exactly once."""
    return [
        (repeat, paced, clip)
        for repeat in range(1, repetitions + 1)
        for paced in ((True, False) if repeat % 2 else (False, True))
        for clip in (CLIPS if repeat % 2 else CLIPS[::-1])
    ]


def input_manifest(
    repetitions: int, *, x_asr: bool = False, minimum_available_bytes: int = MIN_AVAILABLE_BYTES
) -> dict[str, Any]:
    """Record identical source PCM and model components before any native loads."""
    refs = dict(
        line.split(maxsplit=1) for line in WAV.with_name("trans.txt").read_text().splitlines()
    )
    corpus = []
    for clip in CLIPS:
        path = WAV.with_name(clip.name)
        with wave.open(str(path), "rb") as audio:
            if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
                raise ValueError(f"expected mono 16 kHz PCM16: {path}")
            duration_ms = audio.getnframes() / 16
        if clip.speech_start_ms is not None and not (
            clip.speech_end_ms is not None
            and 0 <= clip.speech_start_ms < clip.speech_end_ms <= duration_ms
        ):
            raise ValueError(f"invalid annotation: {clip.name}")
        corpus.append(
            {
                **asdict(clip),
                **file_record(path),
                "path": str(path),
                "duration_ms": duration_ms,
                "reference": refs[clip.name],
                "annotation_provenance": "owner supplied 2026-12-29"
                if clip.speech_start_ms is not None
                else None,
            }
        )
    models = {}
    groups = X_ASR_GROUPS if x_asr else GROUPS
    for group in groups:
        if group.profile in models:
            continue
        profile = get_profile(group.profile)
        directory = ROOT / "models" / profile.directory
        files = {
            role: file_record(directory / name)
            for role, name in profile.resolve(group.precision).items()
        }
        if profile.architecture == "x-asr":
            # Retain BPE provenance even though the transducer API takes tokens.txt.
            files["bpe"] = file_record(directory / "bpe.model")
        if profile.architecture in ("nemotron", "x-asr"):
            receipt = json.loads((directory / "artifact-receipt.json").read_text(encoding="utf-8"))
            if receipt["requested_stride_ms"] != profile.stride_ms or any(
                record != receipt["files"].get(record["name"]) for record in files.values()
            ):
                raise ValueError(f"model receipt mismatch: {group.profile}")
        models[group.profile] = {
            "directory": str(directory),
            "stride_ms": profile.stride_ms,
            "feature_dim": profile.feature_dim,
            "files": files,
        }
    code_files = [
        "benchmark_nemotron_models.py",
        "run_sherpa_baseline.py",
        "baseline_model_profiles.py",
        "nemotron_runtime.py",
        "diagnose_nemotron_accuracy.py",
        "check_nemotron_model.py",
        "windows_process_stats.py",
    ]
    if x_asr:
        code_files.extend(("benchmark_x_asr_models.py", "check_x_asr_model.py"))
    return {
        "suite": "x-asr" if x_asr else "nemotron",
        "corpus": corpus,
        "models": models,
        "benchmark_code": [file_record(ROOT / "tools" / name) for name in code_files],
        "groups": [asdict(g) for g in groups],
        "settings": {
            "chunk_ms": CHUNK_MS,
            "threads": 2,
            "provider": "cpu",
            "decoding": "greedy_search",
            "endpoint_detection": False,
            "tail_ms": 660,
            "leading_padding_ms": 0,
            "gain": 1.0,
            "repetitions": repetitions,
            "warmup_streams_per_group": 1,
            "concurrency": 1,
            "pacing_clock": "first chunk at time 0; next at preceding sample-duration deadline",
            "normalization": (
                "casefold; preserve Unicode letters/digits/apostrophes; split punctuation"
                if x_asr
                else "casefold; preserve ASCII letters/digits/apostrophes; split punctuation"
            ),
            "admission_minimum_available_bytes": minimum_available_bytes,
            "emergency_minimum_available_bytes": LOW_MEMORY_BYTES,
            "group_timeout_seconds": GROUP_TIMEOUT,
        },
    }


def compact_trial(
    report: dict[str, Any],
    clip: Clip,
    repeat: int,
    cpu_seconds: float,
    *,
    normalizer: Callable[[str], str] = _normalize,
) -> dict[str, Any]:
    """Separate source positions and wall time; final-only text is not a live partial."""
    timing = report["native_timing"]
    first = timing["first_nonempty_decode_result"]
    live = first is not None and first.get("phase") != "finalization"
    first_ms = first["wall_elapsed_ms"] if first else None
    errors, words = word_edits(
        report.get("reference_transcript", ""), report["final_transcript"], normalizer=normalizer
    )
    trace = report["native_trace"]
    slips = [
        event["pacing_slip_ms"] for event in trace["feeds"] if event["pacing_slip_ms"] is not None
    ]
    return {
        "clip": clip.name,
        "repeat": repeat,
        "paced": report["paced"],
        "live_partial": live,
        "first_text": first,
        "first_ready": timing["first_ready"],
        "first_decode": timing["first_decode"],
        "empty_decodes_before_first_text": sum(
            not event["text"] for event in trace["decodes"][: first["decode_index"]]
        )
        if first
        else len(trace["decodes"]),
        "first_text_elapsed_ms": first_ms,
        "speech_onset_to_first_partial_ms": first_ms - clip.speech_start_ms
        if report["paced"] and live and first_ms is not None and clip.speech_start_ms is not None
        else None,
        "source_audio_before_first_text_ms": first["source_audio_fed_ms"] if first else None,
        "duration_seconds": report["audio_duration_seconds"],
        "elapsed_seconds": report["total_seconds"],
        "rtf": report["real_time_factor"],
        "stream_open_seconds": report["stream_open_seconds"],
        "finalization_seconds": report["finalization_seconds"],
        "cpu_seconds": cpu_seconds,
        "decode_ms": [event["decode_elapsed_ms"] for event in trace["decodes"]],
        "pacing_slip_ms": distribution(slips),
        "last_feed_slip_ms": slips[-1] if slips else None,
        "word_edits": errors,
        "reference_words": words,
        "wer": errors / words if words else None,
        "normalized_reference": normalizer(report.get("reference_transcript", "")),
        "normalized_hypothesis": normalizer(report["final_transcript"]),
        "final_transcript": report["final_transcript"],
    }


def aggregate(rows: list[dict[str, Any]], repetitions: int) -> dict[str, Any]:
    """Separate paced/unpaced metrics; weight WER by words, not per-clip averages."""
    modes: dict[str, Any] = {}
    for paced in (True, False):
        subset = [row for row in rows if row["paced"] == paced]
        by_repeat = []
        for repeat in range(1, repetitions + 1):
            selected = [row for row in subset if row["repeat"] == repeat]
            words = sum(row["reference_words"] for row in selected)
            edits = sum(row["word_edits"] for row in selected)
            by_repeat.append(
                {
                    "repeat": repeat,
                    "clips": len(selected),
                    "words": words,
                    "edits": edits,
                    "wer": edits / words if words and len(selected) == len(CLIPS) else None,
                }
            )
        audio_seconds = sum(row["duration_seconds"] for row in subset)
        total = sum(row["elapsed_seconds"] for row in subset)
        live = [row for row in subset if row["live_partial"]]
        modes["paced" if paced else "unpaced"] = {
            "completed": len(subset),
            "expected": repetitions * len(CLIPS),
            "missing_live_partial": len(subset) - len(live),
            "onset_to_first_partial_ms": distribution(
                [
                    row["speech_onset_to_first_partial_ms"]
                    for row in live
                    if row["speech_onset_to_first_partial_ms"] is not None
                ]
            ),
            "first_input_to_first_partial_ms": distribution(
                [row["first_text_elapsed_ms"] for row in live]
            ),
            "source_audio_before_first_text_ms": distribution(
                [row["source_audio_before_first_text_ms"] for row in live]
            ),
            "source_audio_before_first_ready_ms": distribution(
                [
                    row["first_ready"]["source_audio_fed_ms"]
                    for row in subset
                    if row["first_ready"] is not None
                    and row["first_ready"].get("phase") != "finalization"
                ]
            ),
            "empty_decodes_before_first_text": distribution(
                [float(row["empty_decodes_before_first_text"]) for row in live]
            ),
            "decode_ms": distribution([value for row in subset for value in row["decode_ms"]]),
            "rtf": distribution([row["rtf"] for row in subset]),
            "weighted_rtf": total / audio_seconds if audio_seconds else None,
            "cpu_percent_one_core": 100 * sum(row["cpu_seconds"] for row in subset) / total
            if total
            else None,
            "stream_open_ms": distribution([1000 * row["stream_open_seconds"] for row in subset]),
            "max_pacing_slip_ms": max(
                (
                    row["pacing_slip_ms"]["max"]
                    for row in subset
                    if row["pacing_slip_ms"]["max"] is not None
                ),
                default=None,
            ),
            "last_feed_slip_ms": distribution(
                [row["last_feed_slip_ms"] for row in subset if row["last_feed_slip_ms"] is not None]
            ),
            "corpus_wer_first_repetition": by_repeat[0],
            "corpus_wer_by_repetition": by_repeat,
            "by_clip_first_partial_ms": {
                clip.name: distribution(
                    [row["first_text_elapsed_ms"] for row in live if row["clip"] == clip.name]
                )
                for clip in CLIPS
            },
            "by_clip_source_audio_before_first_text_ms": {
                clip.name: distribution(
                    [
                        row["source_audio_before_first_text_ms"]
                        for row in live
                        if row["clip"] == clip.name
                    ]
                )
                for clip in CLIPS
            },
        }
    return modes


def run_child(
    group: Group, output: Path, repetitions: int, *, normalizer: Callable[[str], str] = _normalize
) -> None:
    """Native packages are imported only after the supervisor admits the child."""
    await_supervisor(output)
    versions = runtime_versions(group.version)
    from tools.run_sherpa_baseline import load_recognizer, run_stream

    report: dict[str, Any] = {
        "status": "running",
        "group": asdict(group),
        "versions": versions,
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "results": [],
    }
    target = output / "results.json"
    observer = WindowsProcess(os.getpid())
    try:
        model_dir = ROOT / "models" / get_profile(group.profile).directory
        start = time.perf_counter()
        recognizer = load_recognizer(model_dir, group.precision, group.profile)
        load_seconds = time.perf_counter() - start
        report.update(
            model_load_seconds=load_seconds,
            native_onnxruntime=loaded_ort(),
            memory_after_load=observer.memory_snapshot(),
        )
        write_json(target, report)
        settings: dict[str, Any] = {
            "model_profile": group.profile,
            "model_load_seconds": load_seconds,
            "quiet": True,
        }
        run_stream(recognizer, model_dir, WAV, CHUNK_MS, False, group.precision, **settings)
        report["warmup_completed"] = True
        for repeat, paced, clip in schedule(repetitions):
            cpu_before, _ = observer.sample()
            raw = run_stream(
                recognizer,
                model_dir,
                WAV.with_name(clip.name),
                CHUNK_MS,
                paced,
                group.precision,
                **settings,
            )
            cpu_after, _ = observer.sample()
            trial = compact_trial(raw, clip, repeat, cpu_after - cpu_before, normalizer=normalizer)
            name = f"r{repeat}-{'paced' if paced else 'unpaced'}-{clip.name.removesuffix('.wav')}"
            trial["raw_file"] = name + ".json"
            write_json(output / trial["raw_file"], {"trial": trial, "baseline": raw})
            report["results"].append(trial)
            report["memory_last_checkpoint"] = observer.memory_snapshot()
            write_json(target, report)
            print(
                f"{group.name} {name}: RTF {trial['rtf']:.3f}, WER {trial['wer']:.1%}", flush=True
            )
        report["status"] = "completed"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        observer.close()
        report["metrics"] = aggregate(report["results"], repetitions)
        write_json(target, report)


def completed_groups(summary: dict[str, Any], repetitions: int) -> set[str]:
    """A resume may skip only a complete, successfully supervised model group."""
    return {
        entry["group"]["name"]
        for entry in summary.get("groups", [])
        if entry["runtime"].get("status") == "completed"
        and entry["process"]["exit_code"] == 0
        and not entry["process"]["stopped"]
        and not entry["process"]["observer_error"]
        and all(
            entry["metrics"][mode]["completed"] == repetitions * len(CLIPS)
            for mode in ("paced", "unpaced")
        )
    }


def fresh_group_directory(output: Path, name: str) -> Path:
    """Preserve every existing attempt, including incomplete raw traces."""
    directory = output / name
    attempt = 1
    while directory.exists():
        attempt += 1
        directory = output / f"{name}-attempt-{attempt}"
    directory.mkdir()
    return directory


def main(*, x_asr: bool = False) -> int:
    groups = X_ASR_GROUPS if x_asr else GROUPS
    module = "tools.benchmark_x_asr_models" if x_asr else "tools.benchmark_nemotron_models"
    parser = argparse.ArgumentParser(description=__doc__)
    if x_asr:
        parser.add_argument(
            "--reduced-memory-preflight",
            action="store_true",
            help="use 1280 MiB admission for both models; retain 384 MiB emergency stop",
        )
    else:
        parser.add_argument("--candidate-python", type=Path)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=3 if x_asr else 5, choices=range(1, 6))
    parser.add_argument(
        "--resume", action="store_true", help="reuse a suite directory, skipping successful groups"
    )
    parser.add_argument("--child-group", choices=[g.name for g in groups], help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.output_directory.resolve()
    if args.child_group:
        run_child(
            next(g for g in groups if g.name == args.child_group),
            out,
            args.repetitions,
            normalizer=normalize_unicode if x_asr else _normalize,
        )
        return 0
    candidate: Path | None = None
    if not x_asr:
        if args.candidate_python is None or not args.candidate_python.is_file():
            parser.error("--candidate-python must point to the isolated 1.13.5 interpreter")
        candidate = args.candidate_python.resolve()
        if candidate == Path(sys.executable).resolve():
            parser.error("candidate must be separate from the pinned interpreter")
    admission = (
        X_ASR_REDUCED_PREFLIGHT_BYTES
        if x_asr and args.reduced_memory_preflight
        else MIN_AVAILABLE_BYTES
    )
    if args.resume:
        if not (out / "summary.json").is_file():
            parser.error("resume requires the existing suite summary.json")
        summary: dict[str, Any] = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    else:
        out.mkdir(parents=True, exist_ok=False)
        summary = {"status": "running", "groups": []}
    try:
        runtime_versions(PIN)
        inputs = input_manifest(args.repetitions, x_asr=x_asr, minimum_available_bytes=admission)
        if args.resume and "inputs" in summary and summary["inputs"] != inputs:
            print("Resume input hashes or settings differ; use a new suite directory", flush=True)
            return 1
        summary["inputs"] = inputs
        summary["status"] = "running"
        summary.pop("error", None)
        write_json(out / "summary.json", summary)
        completed = completed_groups(summary, args.repetitions)
        for group in groups:
            if group.name in completed:
                print(f"Skipping completed {group.name}", flush=True)
                continue
            directory = fresh_group_directory(out, group.name)
            executable = candidate if group.version == CANDIDATE_VERSION else Path(sys.executable)
            if executable is None:
                raise ValueError("candidate interpreter is required for this runtime group")
            command = [
                str(executable),
                "-X",
                "utf8",
                "-m",
                module,
                "--child-group",
                group.name,
                "--output-directory",
                str(directory),
                "--repetitions",
                str(args.repetitions),
            ]
            print(f"Running {group.name}; progress: {directory / 'runtime.log'}", flush=True)
            process = supervise_native(
                command,
                directory,
                ROOT,
                log_name="runtime.log",
                timeout_seconds=GROUP_TIMEOUT,
                minimum_available_bytes=admission,
            )
            write_json(directory / "process.json", process)
            result_path = directory / "results.json"
            report = (
                json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
            )
            summary["groups"].append(
                {
                    "group": asdict(group),
                    "attempt_directory": str(directory),
                    "process": process,
                    "results_file": str(result_path),
                    "runtime": {
                        key: value
                        for key, value in report.items()
                        if key not in ("results", "metrics")
                    },
                    "metrics": aggregate(report.get("results", []), args.repetitions),
                }
            )
            write_json(out / "summary.json", summary)
            if (
                process["exit_code"] != 0
                or process["stopped"]
                or process["observer_error"]
                or report.get("status") != "completed"
                or group.name not in completed_groups(summary, args.repetitions)
            ):
                raise RuntimeError(f"{group.name} stopped; see runtime.log and results.json")
            print(f"Completed {group.name}", flush=True)
        summary["status"] = "completed"
    except Exception as exc:
        summary.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        print(summary["error"], flush=True)
    finally:
        write_json(out / "summary.json", summary)
    print(f"Evidence: {out / 'summary.json'}", flush=True)
    return int(summary["status"] != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
