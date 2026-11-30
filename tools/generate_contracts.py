"""Generate Python bindings from the checked-in v1 schema."""

from pathlib import Path

from grpc_tools import protoc


def main() -> int:
    root = Path(__file__).resolve().parents[1] / "packages" / "asr_contracts" / "src"
    schema = root / "asr_contracts" / "v1" / "recognition.proto"
    return int(
        protoc.main(
            [
                "grpc_tools.protoc",
                f"-I{root}",
                f"--python_out={root}",
                f"--pyi_out={root}",
                str(schema),
            ]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
