"""Benchmark-only model profiles; serving configuration remains unchanged."""

from dataclasses import dataclass

# Read the pure configuration from the checkout, not an installed worker.
from services.worker.src.asr_worker.model_profiles import MODEL_PROFILES, NUM_THREADS, model_files


@dataclass(frozen=True)
class PrecisionFiles:
    precision: str
    files: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class BaselineProfile:
    directory: str
    architecture: str
    feature_dim: int
    stride_ms: int | None
    variants: tuple[PrecisionFiles, ...]

    def resolve(self, precision: str) -> dict[str, str]:
        for variant in self.variants:
            if variant.precision == precision:
                return dict(variant.files)
        raise ValueError(f"unsupported precision {precision} for {self.directory}")


BASELINE_PROFILES = {
    name: BaselineProfile(
        profile.directory,
        "zipformer",
        80,
        320 if name == "zipformer-en-2023-06-26" else None,
        tuple(
            PrecisionFiles(precision, tuple(model_files(precision, name).items()))
            for precision in ("fp32", "int8-encoder")
        ),
    )
    for name, profile in MODEL_PROFILES.items()
}

for stride in (80, 160):
    BASELINE_PROFILES[f"nemotron-en-0.6b-{stride}ms"] = BaselineProfile(
        f"sherpa-onnx-nemotron-speech-streaming-en-0.6b-{stride}ms-int8-2026-04-25",
        "nemotron",
        128,
        stride,
        (
            PrecisionFiles(
                "int8",
                (
                    ("tokens", "tokens.txt"),
                    ("encoder", "encoder.int8.onnx"),
                    ("decoder", "decoder.int8.onnx"),
                    ("joiner", "joiner.int8.onnx"),
                ),
            ),
        ),
    )

X_ASR_PROFILE = "x-asr-zh-en-160ms"
BASELINE_PROFILES[X_ASR_PROFILE] = BaselineProfile(
    "sherpa-onnx-x-asr-160ms-streaming-zipformer-transducer-zh-en-int8-2026-06-05",
    "x-asr",
    80,
    160,
    (
        PrecisionFiles(
            "int8-encoder-joiner",
            (
                ("tokens", "tokens.txt"),
                ("encoder", "encoder.int8.onnx"),
                ("decoder", "decoder.onnx"),
                ("joiner", "joiner.int8.onnx"),
            ),
        ),
    ),
)


def get_profile(name: str) -> BaselineProfile:
    try:
        return BASELINE_PROFILES[name]
    except KeyError as exc:
        raise ValueError(f"unsupported model profile: {name}") from exc


__all__ = ["BASELINE_PROFILES", "MODEL_PROFILES", "NUM_THREADS", "X_ASR_PROFILE", "get_profile"]
