"""Verify the approved X-ASR export and run an isolated pinned-runtime CPU smoke."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tarfile
from pathlib import Path
from typing import Any

from tools.check_nemotron_model import ROOT, WAV, environment, smoke
from tools.nemotron_artifacts import file_record, inspect_onnx, stage_model_archive
from tools.nemotron_runtime import (
    LOW_MEMORY_BYTES,
    MIN_AVAILABLE_BYTES,
    PIN,
    TIMEOUT_SECONDS,
    await_supervisor,
    runtime_versions,
    supervise_native,
    write_json,
)

MODEL_NAME = "sherpa-onnx-x-asr-160ms-streaming-zipformer-transducer-zh-en-int8-2026-06-05"
ARCHIVE = ROOT / "models" / f"{MODEL_NAME}.tar.bz2"
COMPONENTS = ("tokens.txt", "encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx", "bpe.model")
STRIDE_MS = 160
FEATURE_DIM = 80


def validate_encoder(inspection: dict[str, Any]) -> dict[str, int | str]:
    """Validate the exported stride, fbank input and recurrent cache boundaries."""
    metadata = inspection["metadata"]
    if metadata.get("model_type") != "zipformer2":
        raise ValueError("expected a streaming Zipformer2 encoder")
    if int(metadata.get("decode_chunk_len", "-1")) * 10 != STRIDE_MS:
        raise ValueError("encoder stride disagrees with the approved 160 ms export")
    frames = int(metadata.get("T", "-1"))
    inputs = {item["name"]: item for item in inspection["inputs"]}
    outputs = {item["name"]: item for item in inspection["outputs"]}
    audio = inputs.get("x", {})
    shape = audio.get("shape", [])
    if frames < STRIDE_MS // 10 or shape[1:] != [frames, FEATURE_DIM]:
        raise ValueError("encoder feature shape disagrees with metadata or 80-dim fbank")
    if audio.get("element_type") != 1:
        raise ValueError("expected floating-point acoustic features")
    caches = set(inputs) - {"x"}
    if not caches or "processed_lens" not in caches:
        raise ValueError("missing streaming state inputs")
    if any(f"new_{name}" not in outputs for name in caches):
        raise ValueError("streaming state inputs and outputs disagree")
    return {
        "model_type": "zipformer2",
        "feature_dim": FEATURE_DIM,
        "decode_stride_ms": STRIDE_MS,
        "input_feature_frames": frames,
        "state_input_count": len(caches),
    }


def verify_artifacts(report: dict[str, Any]) -> None:
    """Publish component provenance and static graph evidence before native loading."""
    model_dir, provenance = stage_model_archive(ARCHIVE, ARCHIVE.name, STRIDE_MS, COMPONENTS)
    report["artifacts"] = provenance
    report["model_dir"] = str(model_dir.resolve())
    inspections: dict[str, dict[str, Any]] = {}
    report["onnx"] = inspections
    for filename in COMPONENTS[1:4]:
        print(f"Inspecting {filename}", flush=True)
        inspections[filename] = inspect_onnx(model_dir / filename)
    report["encoder"] = validate_encoder(inspections["encoder.int8.onnx"])
    for filename, inspection in inspections.items():
        quantized = any("Quant" in op or "Integer" in op for op in inspection["operator_counts"])
        if quantized != filename.endswith(".int8.onnx"):
            raise ValueError(f"unexpected quantization operator evidence: {filename}")
    decoder = inspections["decoder.onnx"]
    joiner = inspections["joiner.int8.onnx"]
    vocab_size = int(decoder["metadata"]["vocab_size"])
    token_ids = [
        int(line.rsplit(maxsplit=1)[-1])
        for line in (model_dir / "tokens.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if sorted(token_ids) != list(range(vocab_size)):
        raise ValueError("token IDs do not cover the decoder vocabulary exactly")
    logits: dict[str, Any] = next(
        (item for item in joiner["outputs"] if item["name"] == "logit"), {}
    )
    shape = logits.get("shape", [])
    if not shape or shape[-1] != vocab_size:
        raise ValueError("joiner output dimension differs from decoder vocabulary")
    report["vocab_size"] = vocab_size
    report["static_verification"] = "passed"


def normalize(text: str) -> str:
    """Ignore case/punctuation but preserve unexpected non-English words."""
    return " ".join(re.findall(r"[^\W_]+(?:'[^\W_]+)?", text.casefold().replace("’", "'")))


def evaluate_smoke(result: dict[str, Any], wer: float | None) -> None:
    """Require an exact normalized reference and a partial before finalization."""
    first = result["first_nonempty_result"]
    match = normalize(result["reference_transcript"]) == normalize(result["final_transcript"])
    passed = bool(
        result["execution_completed"]
        and wer == 0.0
        and match
        and first
        and not first["finalization"]
    )
    result.update(
        status="passed" if passed else "failed",
        transcript_gate_passed=passed,
        normalized_full_transcript_match=match,
        word_error_rate=wer,
        source_speech_onset_ms=380,
    )


def run_child(output: Path) -> int:
    """Load native libraries only after the parent acquired the monitored PID."""
    await_supervisor(output)
    versions = runtime_versions(PIN)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["environment"]["versions"] != versions:
        raise ValueError("child runtime differs from verified parent environment")
    model_dir = ARCHIVE.parent / MODEL_NAME
    result = smoke(model_dir, FEATURE_DIM, components=COMPONENTS)
    # Reuse the baseline edit-distance implementation after the native smoke.
    from tools.run_sherpa_baseline import word_error_rate

    wer = word_error_rate(
        normalize(result["reference_transcript"]), normalize(result["final_transcript"])
    )
    evaluate_smoke(result, wer)
    result["versions"] = versions
    write_json(output / "smoke-result.json", result)
    return int(result["status"] != "passed")


def run_verification(
    output: Path, *, static_only: bool = False, allow_low_memory: bool = False
) -> int:
    """Keep failure evidence even if memory admission or native inference fails."""
    output.mkdir(parents=True, exist_ok=False)
    admission_bytes = LOW_MEMORY_BYTES if allow_low_memory else MIN_AVAILABLE_BYTES
    report: dict[str, Any] = {
        "model": MODEL_NAME,
        "status": "failed",
        "memory_policy": {
            "allow_low_memory": allow_low_memory,
            "admission_minimum_available_bytes": admission_bytes,
            "emergency_minimum_available_bytes": LOW_MEMORY_BYTES,
            "timeout_seconds": TIMEOUT_SECONDS,
        },
    }
    try:
        report["environment"] = environment(PIN)
        report["wav"] = file_record(WAV)
        verify_artifacts(report)
        write_json(output / "manifest.json", report)
        if static_only:
            report["status"] = "static_only_passed"
        else:
            command = [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "tools.check_x_asr_model",
                "--output-directory",
                str(output),
                "--smoke-child",
            ]
            report["smoke_process"] = process = supervise_native(
                command,
                output,
                ROOT,
                log_name="smoke.log",
                minimum_available_bytes=admission_bytes,
            )
            if (output / "smoke-result.json").is_file():
                report["smoke"] = json.loads((output / "smoke-result.json").read_text("utf-8"))
            if process["stopped"] or process["observer_error"]:
                raise ValueError(
                    f"native supervision stopped: {process['stopped'] or process['observer_error']}"
                )
            if (
                report.get("smoke", {}).get("execution_completed")
                and not report["smoke"]["transcript_gate_passed"]
            ):
                raise ValueError(
                    "native inference completed but transcript or partial verification failed"
                )
            if process["exit_code"] != 0 or report.get("smoke", {}).get("status") != "passed":
                raise ValueError("isolated CPU smoke failed; inspect smoke.log")
            report["status"] = "passed"
    except (OSError, ValueError, KeyError, tarfile.TarError) as exc:
        report["error"] = str(exc)
        print(f"Verification stopped: {exc}", file=sys.stderr, flush=True)
    finally:
        write_json(output / "manifest.json", report)
    print(f"Verification {report['status']}; evidence: {output}", flush=True)
    return int(report["status"] not in ("passed", "static_only_passed"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--static-only", action="store_true")
    mode.add_argument("--smoke-child", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument(
        "--allow-low-memory",
        action="store_true",
        help="bypass the 2560 MiB preflight for this smoke; retain the 384 MiB emergency floor",
    )
    args = parser.parse_args()
    output = args.output_directory.resolve()
    if args.smoke_child:
        return run_child(output)
    return run_verification(
        output, static_only=args.static_only, allow_low_memory=args.allow_low_memory
    )


if __name__ == "__main__":
    raise SystemExit(main())
