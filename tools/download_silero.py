"""Download the pinned public G4 Silero model and MIT license, verifying both hashes."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from asr_gateway.infrastructure.vad.silero import (
    MODEL_BYTES,
    MODEL_REVISION,
    MODEL_SHA256,
    MODEL_URL,
)

LICENSE_SHA256 = "2e63e9a38b6e8fc0c7bc37ce174caca1862870856c6daf5697cfb785e925520b"


# Verify existing assets or download only the two immutable public artifact URLs.
def download(directory: Path) -> Path:
    artifacts = [
        ("silero_vad.onnx", MODEL_URL, MODEL_SHA256, MODEL_BYTES),
        (
            "LICENSE",
            f"https://raw.githubusercontent.com/snakers4/silero-vad/{MODEL_REVISION}/LICENSE",
            LICENSE_SHA256,
            1075,
        ),
    ]
    pending = []
    for name, url, expected, size in artifacts:
        target = directory / name
        if target.exists():
            data = target.read_bytes()
        else:
            with urlopen(url, timeout=30) as response:
                data = response.read(size + 1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(
                f"{name} differs from the pinned artifact; existing files are not overwritten"
            )
        if not target.exists():
            pending.append((target, data))
    directory.mkdir(parents=True, exist_ok=True)
    for target, data in pending:
        target.write_bytes(data)
    return directory / "silero_vad.onnx"


# Keep model fetching explicit; gateway startup never downloads executable model assets.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("models/silero-vad-v5.1.2"))
    args = parser.parse_args()
    try:
        path = download(args.directory)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Silero download failed: {exc}\n")
    print(f"Verified {path} sha256={MODEL_SHA256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
