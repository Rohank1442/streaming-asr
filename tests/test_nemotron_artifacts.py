"""Exercise Step 1 safety gates without downloading or executing a native model."""

import io
import tarfile
from pathlib import Path
from unittest.mock import patch

import pytest

from tools import check_nemotron_model as check
from tools import nemotron_runtime as runtime
from tools.check_nemotron_model import validate_encoder
from tools.nemotron_artifacts import COMPONENTS, archive_name, inspect_onnx, stage_archive


def _archive(path: Path, *, missing: str = "", duplicate: bool = False) -> None:
    root = path.name.removesuffix(".tar.bz2")
    with tarfile.open(path, "w:bz2") as bundle:
        for name in (*COMPONENTS, "../escape.txt"):
            if name == missing:
                continue
            payload = name.encode()
            member = tarfile.TarInfo(f"{root}/{name}")
            member.size = len(payload)
            bundle.addfile(member, io.BytesIO(payload))
            if duplicate and name == COMPONENTS[0]:
                bundle.addfile(member, io.BytesIO(payload))


def test_stage_only_expected_members_and_reverify(tmp_path: Path) -> None:
    archive = tmp_path / archive_name(80)
    _archive(archive)
    directory, report = stage_archive(archive, 80)
    assert set(report["files"]) == set(COMPONENTS)
    assert not (tmp_path / "escape.txt").exists()
    assert stage_archive(archive, 80) == (directory, report)
    (directory / COMPONENTS[0]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="differ"):
        stage_archive(archive, 80)


@pytest.mark.parametrize("missing,duplicate", [("tokens.txt", False), ("", True)])
def test_invalid_archive_not_published(tmp_path: Path, missing: str, duplicate: bool) -> None:
    archive = tmp_path / archive_name(160)
    _archive(archive, missing=missing, duplicate=duplicate)
    with pytest.raises(ValueError):
        stage_archive(archive, 160)
    assert not (tmp_path / archive.name.removesuffix(".tar.bz2")).exists()


def test_profile_mismatch_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exact archive name"):
        stage_archive(tmp_path / archive_name(80), 160)


def _varint(value: int) -> bytes:
    encoded = bytearray()
    while value >= 128:
        encoded.append((value & 127) | 128)
        value >>= 7
    encoded.append(value)
    return bytes(encoded)


def _field(number: int, value: str | bytes | int) -> bytes:
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value)
    payload = value.encode() if isinstance(value, str) else value
    return _varint(number << 3 | 2) + _varint(len(payload)) + payload


def test_read_metadata_and_shapes_without_runtime(tmp_path: Path) -> None:
    shape = _field(1, _field(2, "batch")) + _field(1, _field(1, 128))
    tensor = _field(1, 1) + _field(2, shape)
    value_info = _field(1, "audio") + _field(2, _field(1, tensor))
    graph = _field(1, _field(4, "MatMulInteger")) + _field(11, value_info) + _field(12, value_info)
    properties = {
        "model_type": "EncDecHybridRNNTCTCBPEModel",
        "chunk_size_ms": "80",
        "chunk_shift": "8",
        "feat_dim": "128",
    }
    path = tmp_path / "fixture.onnx"
    path.write_bytes(
        _field(7, graph)
        + b"".join(_field(14, _field(1, k) + _field(2, v)) for k, v in properties.items())
    )
    result = inspect_onnx(path)
    assert result["metadata"] == properties
    assert result["inputs"] == [{"name": "audio", "element_type": 1, "shape": ["batch", 128]}]
    assert result["operator_counts"] == {"MatMulInteger": 1}
    assert validate_encoder(result, 80) == 128
    with pytest.raises(ValueError, match="metadata disagree"):
        validate_encoder(result, 160)


def test_truncated_metadata_refused(tmp_path: Path) -> None:
    path = tmp_path / "fixture.onnx"
    path.write_bytes(b"\x72\xff\xff")
    with pytest.raises(ValueError, match="truncated"):
        inspect_onnx(path)


def test_insufficient_ram_prevents_native_launch(tmp_path: Path) -> None:
    import argparse

    with (
        patch.object(runtime, "available_system_memory_bytes", return_value=512 * 2**20),
        patch.object(runtime.subprocess, "Popen") as launch,
        pytest.raises(ValueError, match="2560 MiB"),
    ):
        check.run_isolated(argparse.Namespace(stride_ms=80, runtime_version=runtime.PIN), tmp_path)
    launch.assert_not_called()


def test_candidate_version_is_forwarded_to_native_child(tmp_path: Path) -> None:
    import argparse
    import sys

    with patch.object(
        check, "supervise_native", return_value={"sampled_native_memory_max": {}}
    ) as supervise:
        check.run_isolated(
            argparse.Namespace(stride_ms=80, runtime_version=runtime.CANDIDATE_VERSION), tmp_path
        )
    command = supervise.call_args.args[0]
    assert command[0] == sys.executable
    assert command[command.index("--runtime-version") + 1] == "1.13.5"
    assert command[command.index("--stride-ms") + 1] == "80"
    assert "--smoke-child" in command


def test_runtime_validation_supports_optional_python_ort() -> None:
    versions = {"sherpa-onnx": "1.13.5", "sherpa-onnx-core": "1.13.5", "numpy": "1.26.1"}

    def version(name: str) -> str:
        if name not in versions:
            raise runtime.packages.PackageNotFoundError(name)
        return versions[name]

    with patch.object(runtime.packages, "version", side_effect=version):
        assert runtime.runtime_versions("1.13.5") == {**versions, "onnxruntime": None}
        with pytest.raises(ValueError, match="expected Python"):
            runtime.runtime_versions("1.12.29")
        versions["sherpa-onnx-core"] = "1.12.29"
        with pytest.raises(ValueError, match="expected Python"):
            runtime.runtime_versions("1.13.5")


def test_unapproved_runtime_rejected_before_package_lookup() -> None:
    with (
        patch.object(runtime.packages, "version") as version,
        pytest.raises(ValueError, match="unapproved"),
    ):
        runtime.runtime_versions("1.99.0")
    version.assert_not_called()


def test_smoke_reports_execution_and_source_audio_separately(tmp_path: Path) -> None:
    import wave
    from unittest.mock import Mock

    wav = tmp_path / "0.wav"
    with wave.open(str(wav), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(bytes(800))
    (tmp_path / "trans.txt").write_text("0.wav YELLOW LAMPS\n")
    sherpa = Mock()
    recognizer = sherpa.OnlineRecognizer.from_transducer.return_value
    recognizer.is_ready.side_effect = [True, False, True, False]
    recognizer.get_result.return_value = "Yellow lamps."
    with (
        patch.dict("sys.modules", {"sherpa_onnx": sherpa}),
        patch.object(check, "WAV", wav),
        patch.object(check, "loaded_ort", return_value={"version": "test"}),
    ):
        result = check.smoke(tmp_path, 128)
    assert result["execution_completed"] and result["transcript_gate_passed"]
    assert result["normalized_full_transcript_match"]
    assert result["decoded_steps"] == 2
    assert result["first_nonempty_result"]["source_audio_fed_ms"] == 25
    assert result["source_audio_seconds"] == 0.025
    assert result["decode_mean_ms"] >= 0
    assert result["unpaced_rtf"] >= 0
