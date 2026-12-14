"""Name matching streaming Zipformer artifacts for serving and direct evaluation."""

from dataclasses import dataclass
from pathlib import Path

DEFAULT_WORKER_MODEL_PROFILE = "zipformer-en-2023-06-26"
NUM_THREADS = 2


@dataclass(frozen=True)
class ModelProfile:
    """Keep a checkpoint's directory and component suffix together."""

    directory: str
    component_suffix: str


MODEL_PROFILES = {
    "zipformer-en-20m": ModelProfile(
        "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17", "epoch-99-avg-1"
    ),
    "zipformer-en-2023-06-26": ModelProfile(
        "sherpa-onnx-streaming-zipformer-en-2023-06-26", "epoch-99-avg-1-chunk-16-left-128"
    ),
}
DEFAULT_WORKER_MODEL_DIR = Path("models") / MODEL_PROFILES[DEFAULT_WORKER_MODEL_PROFILE].directory


# Resolve only explicitly selected checkpoint files; never substitute another checkpoint.
def model_files(precision: str, model_profile: str) -> dict[str, str]:
    if precision not in ("fp32", "int8-encoder"):
        raise ValueError(f"unsupported precision: {precision}")
    if model_profile not in MODEL_PROFILES:
        raise ValueError(f"unsupported model profile: {model_profile}")
    suffix = MODEL_PROFILES[model_profile].component_suffix
    extension = ".int8.onnx" if precision == "int8-encoder" else ".onnx"
    return {
        "tokens": "tokens.txt",
        "encoder": f"encoder-{suffix}{extension}",
        "decoder": f"decoder-{suffix}.onnx",
        "joiner": f"joiner-{suffix}.onnx",
    }
