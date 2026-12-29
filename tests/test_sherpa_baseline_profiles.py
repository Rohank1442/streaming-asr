"""Check model selection without loading native inference in configuration tests."""

from pathlib import Path
from unittest.mock import patch

import pytest

from tools import run_sherpa_baseline as baseline


# Match each profile to its own encoder, decoder and joiner, at both precisions.
@pytest.mark.parametrize(
    "profile,suffix",
    [
        ("zipformer-en-20m", "epoch-99-avg-1"),
        ("zipformer-en-2023-06-26", "epoch-99-avg-1-chunk-16-left-128"),
    ],
)
@pytest.mark.parametrize("precision,extension", [("fp32", ".onnx"), ("int8-encoder", ".int8.onnx")])
def test_component_files_match_profile(
    profile: str, suffix: str, precision: str, extension: str
) -> None:
    assert baseline.model_files(precision, profile) == {
        "tokens": "tokens.txt",
        "encoder": f"encoder-{suffix}{extension}",
        "decoder": f"decoder-{suffix}.onnx",
        "joiner": f"joiner-{suffix}.onnx",
    }


# Missing selected files must fail even when the old profile's files exist.
def test_new_profile_never_falls_back_to_old_files(tmp_path: Path) -> None:
    for name in baseline.model_files("int8-encoder").values():
        (tmp_path / name).write_bytes(b"configuration fixture")
    with patch.object(baseline.sherpa_onnx.OnlineRecognizer, "from_transducer") as factory:
        with pytest.raises(FileNotFoundError, match="chunk-16-left-128"):
            baseline.load_recognizer(tmp_path, model_profile="zipformer-en-2023-06-26")
        factory.assert_not_called()


# Reject unsupported model and precision names before attempting to load native files.
@pytest.mark.parametrize(
    "precision,profile", [("int8-encoder", "unknown"), ("unknown", "zipformer-en-20m")]
)
def test_unknown_configuration_rejected(precision: str, profile: str) -> None:
    with pytest.raises(ValueError):
        baseline.model_files(precision, profile)


# Native construction must receive only files from the requested profile and directory.
@pytest.mark.parametrize("profile", tuple(baseline.MODEL_PROFILES))
def test_native_factory_receives_selected_files(tmp_path: Path, profile: str) -> None:
    files = baseline.model_files("int8-encoder", profile)
    for name in files.values():
        (tmp_path / name).write_bytes(b"configuration fixture")
    with patch.object(baseline.sherpa_onnx.OnlineRecognizer, "from_transducer") as factory:
        result = baseline.load_recognizer(tmp_path, model_profile=profile)
    assert result is factory.return_value
    for component, name in files.items():
        assert factory.call_args.kwargs[component] == str(tmp_path / name)
    assert factory.call_args.kwargs["decoding_method"] == "greedy_search"


# CLI profile selection changes the model directory while retaining the evaluation audio.
def test_cli_profile_selects_directory_and_preserves_wav() -> None:
    profile = "zipformer-en-2023-06-26"
    with (
        patch("sys.argv", ["baseline", "--model-profile", profile]),
        patch.object(baseline, "run", return_value={}) as run,
    ):
        assert baseline.main() == 0
    assert run.call_args.args[0] == baseline.MODEL_ROOT / baseline.MODEL_PROFILES[profile].directory
    assert run.call_args.args[1] == baseline.DEFAULT_WAV
    assert run.call_args.kwargs["model_profile"] == profile


# Explicit directory overrides must still use the selected profile's component names.
def test_cli_explicit_directory_override(tmp_path: Path) -> None:
    with (
        patch(
            "sys.argv",
            [
                "baseline",
                "--model-profile",
                "zipformer-en-2023-06-26",
                "--model-dir",
                str(tmp_path),
            ],
        ),
        patch.object(baseline, "run", return_value={}) as run,
    ):
        baseline.main()
    assert run.call_args.args[0] == tmp_path
    assert run.call_args.kwargs["model_profile"] == "zipformer-en-2023-06-26"


@pytest.mark.parametrize("stride", (80, 160))
def test_nemotron_profile_all_int8_and_128_features(tmp_path: Path, stride: int) -> None:
    profile = f"nemotron-en-0.6b-{stride}ms"
    files = baseline.model_files("int8", profile)
    assert files == {
        "tokens": "tokens.txt",
        "encoder": "encoder.int8.onnx",
        "decoder": "decoder.int8.onnx",
        "joiner": "joiner.int8.onnx",
    }
    assert profile not in baseline.MODEL_PROFILES  # not a production profile
    with pytest.raises(ValueError, match="unsupported precision"):
        baseline.model_files("int8-encoder", profile)
    for name in files.values():
        (tmp_path / name).write_bytes(b"fixture")
    with patch.object(baseline.sherpa_onnx.OnlineRecognizer, "from_transducer") as factory:
        baseline.load_recognizer(tmp_path, "int8", profile)
    assert factory.call_args.kwargs["feature_dim"] == 128
    assert factory.call_args.kwargs["num_threads"] == 2


def test_x_asr_uses_verified_mixed_precision_and_80_features(tmp_path: Path) -> None:
    profile = "x-asr-zh-en-160ms"
    precision = "int8-encoder-joiner"
    files = baseline.model_files(precision, profile)
    assert files == {
        "tokens": "tokens.txt",
        "encoder": "encoder.int8.onnx",
        "decoder": "decoder.onnx",
        "joiner": "joiner.int8.onnx",
    }
    assert profile not in baseline.MODEL_PROFILES
    for wrong in ("int8", "int8-encoder", "fp32"):
        with pytest.raises(ValueError, match="unsupported precision"):
            baseline.model_files(wrong, profile)
    for filename in files.values():
        (tmp_path / filename).write_bytes(b"fixture")
    with patch.object(baseline.sherpa_onnx.OnlineRecognizer, "from_transducer") as factory:
        baseline.load_recognizer(tmp_path, precision, profile)
    for role, filename in files.items():
        assert factory.call_args.kwargs[role] == str(tmp_path / filename)
    assert factory.call_args.kwargs["feature_dim"] == 80
    assert factory.call_args.kwargs["num_threads"] == 2
    assert factory.call_args.kwargs["provider"] == "cpu"
