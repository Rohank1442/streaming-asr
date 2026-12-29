"""Check X-ASR static validation and failure gates without native model loading."""

import io
import json
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest

from tools import check_x_asr_model as check
from tools import nemotron_runtime as runtime
from tools.nemotron_artifacts import stage_model_archive


def encoder() -> dict:
    return {
        "metadata": {"model_type": "zipformer2", "decode_chunk_len": "16", "T": "29"},
        "inputs": [
            {"name": "x", "shape": ["N", 29, 80], "element_type": 1},
            {"name": "processed_lens"},
            {"name": "cached_key_0"},
        ],
        "outputs": [{"name": "new_processed_lens"}, {"name": "new_cached_key_0"}],
    }


def test_encoder_stride_dimensions_and_state() -> None:
    result = check.validate_encoder(encoder())
    assert result["decode_stride_ms"] == 160
    assert result["input_feature_frames"] == 29
    assert result["feature_dim"] == 80


@pytest.mark.parametrize("field,value", [("decode_chunk_len", "32"), ("T", "45")])
def test_encoder_metadata_mismatch(field: str, value: str) -> None:
    inspection = encoder()
    inspection["metadata"][field] = value
    with pytest.raises(ValueError):
        check.validate_encoder(inspection)


def test_missing_state_output_refused() -> None:
    inspection = encoder()
    inspection["outputs"].pop()
    with pytest.raises(ValueError, match="state inputs and outputs"):
        check.validate_encoder(inspection)


def test_archive_uses_explicit_components_and_does_not_extract_scripts(tmp_path: Path) -> None:
    archive = tmp_path / check.ARCHIVE.name
    with tarfile.open(archive, "w:bz2") as bundle:
        for filename in (*check.COMPONENTS, "test_onnx.py", "../escape.txt"):
            data = filename.encode()
            member = tarfile.TarInfo(f"{check.MODEL_NAME}/{filename}")
            member.size = len(data)
            bundle.addfile(member, io.BytesIO(data))
    directory, receipt = stage_model_archive(archive, archive.name, 160, check.COMPONENTS)
    assert set(receipt["files"]) == set(check.COMPONENTS)
    assert not (directory / "test_onnx.py").exists()
    assert not (tmp_path / "escape.txt").exists()
    (directory / "bpe.model").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="differ"):
        stage_model_archive(archive, archive.name, 160, check.COMPONENTS)


@pytest.mark.parametrize(
    "hypothesis,wer,finalizing,passed",
    [
        ("Yellow lamps.", 0.0, False, True),
        ("Yellow lamps.", 0.0, True, False),
        ("Yellow lamp", 0.5, False, False),
        ("Yellow lamps 中文", 0.0, False, False),
    ],
)
def test_smoke_gate(hypothesis: str, wer: float, finalizing: bool, passed: bool) -> None:
    result = {
        "reference_transcript": "YELLOW LAMPS",
        "final_transcript": hypothesis,
        "first_nonempty_result": {"finalization": finalizing},
        "execution_completed": True,
    }
    check.evaluate_smoke(result, wer)
    assert result["transcript_gate_passed"] is passed


def test_static_only_never_launches_native(tmp_path: Path) -> None:
    output = tmp_path / "report"
    with (
        patch.object(check, "environment", return_value={}),
        patch.object(check, "file_record", return_value={}),
        patch.object(check, "verify_artifacts"),
        patch.object(check, "supervise_native") as native,
    ):
        assert check.run_verification(output, static_only=True) == 0
    native.assert_not_called()
    assert json.loads((output / "manifest.json").read_text())["status"] == "static_only_passed"


def test_memory_admission_failure_is_recorded(tmp_path: Path) -> None:
    output = tmp_path / "report"
    with (
        patch.object(check, "environment", return_value={}),
        patch.object(check, "file_record", return_value={}),
        patch.object(check, "verify_artifacts"),
        patch.object(check, "supervise_native", side_effect=ValueError("insufficient RAM")),
    ):
        assert check.run_verification(output) == 1
    assert json.loads((output / "manifest.json").read_text())["error"] == "insufficient RAM"


@pytest.mark.parametrize("override", [False, True])
def test_memory_override_is_explicit_and_recorded(tmp_path: Path, override: bool) -> None:
    output = tmp_path / "report"
    with (
        patch.object(check, "environment", return_value={}),
        patch.object(check, "file_record", return_value={}),
        patch.object(check, "verify_artifacts"),
        patch.object(check, "supervise_native", side_effect=ValueError("test stop")) as native,
    ):
        assert check.run_verification(output, allow_low_memory=override) == 1
    expected = runtime.LOW_MEMORY_BYTES if override else runtime.MIN_AVAILABLE_BYTES
    assert native.call_args.kwargs["minimum_available_bytes"] == expected
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["memory_policy"]["admission_minimum_available_bytes"] == expected
    assert (
        manifest["memory_policy"]["emergency_minimum_available_bytes"] == runtime.LOW_MEMORY_BYTES
    )


def test_relaxed_admission_allows_818_mib(tmp_path: Path) -> None:
    with (
        patch.object(runtime, "available_system_memory_bytes", return_value=818 * 2**20),
        patch.object(runtime.subprocess, "Popen") as launch,
    ):
        launch.return_value.poll.return_value = 0
        result = runtime.supervise_native(
            ["test"],
            tmp_path,
            tmp_path,
            log_name="test.log",
            minimum_available_bytes=runtime.LOW_MEMORY_BYTES,
        )
    launch.assert_called_once()
    assert result["initial_available_physical_bytes"] == 818 * 2**20


def test_relaxed_admission_still_rejects_below_emergency_floor(tmp_path: Path) -> None:
    with (
        patch.object(runtime, "available_system_memory_bytes", return_value=300 * 2**20),
        patch.object(runtime.subprocess, "Popen") as launch,
        pytest.raises(ValueError, match="384 MiB"),
    ):
        runtime.supervise_native(
            ["test"],
            tmp_path,
            tmp_path,
            log_name="test.log",
            minimum_available_bytes=runtime.LOW_MEMORY_BYTES,
        )
    launch.assert_not_called()
