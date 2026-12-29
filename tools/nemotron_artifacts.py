"""Inspect and stage official Nemotron archives without loading any native model."""

from __future__ import annotations

import hashlib
import json
import mmap
import shutil
import tarfile
import tempfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

COMPONENTS = ("tokens.txt", "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx")
RELEASE_URL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"


def archive_name(stride_ms: int) -> str:
    if stride_ms not in (80, 160):
        raise ValueError("only the approved English 80/160 ms exports are supported")
    return f"sherpa-onnx-nemotron-speech-streaming-en-0.6b-{stride_ms}ms-int8-2026-04-25.tar.bz2"


def file_record(path: Path) -> dict[str, str | int]:
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"name": path.name, "bytes": path.stat().st_size, "sha256": digest}


def stage_archive(archive: Path, stride_ms: int) -> tuple[Path, dict]:
    """Stage the previously approved Nemotron export."""
    return stage_model_archive(archive, archive_name(stride_ms), stride_ms, COMPONENTS)


def stage_model_archive(
    archive: Path, name: str, stride_ms: int, components: tuple[str, ...]
) -> tuple[Path, dict]:
    """Copy only known model components and license/readme into a fresh directory.

    Never execute archive contents or extract arbitrary paths. A previous successful
    import may be reused only if its receipt and component hashes still match.
    """
    if archive.name != name:
        raise ValueError(f"expected exact archive name: {name}")
    root = name.removesuffix(".tar.bz2")
    model_dir = archive.parent / root
    provenance = {
        "source_url": f"{RELEASE_URL}/{name}",
        "archive": file_record(archive),
        "requested_stride_ms": stride_ms,
        "checksum_scope": "local SHA-256; no independent publisher digest asserted",
    }
    receipt = model_dir / "artifact-receipt.json"
    if model_dir.exists():
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        for key, value in provenance.items():
            if previous.get(key) != value:
                raise ValueError("existing model directory does not match the archive receipt")
        if any(file_record(model_dir / n) != previous["files"][n] for n in components):
            raise ValueError("existing model components differ from verified receipt")
        return model_dir, previous

    with tarfile.open(archive, "r:bz2") as bundle:
        members: dict[str, tarfile.TarInfo] = {}
        for member in bundle.getmembers():
            path = PurePosixPath(member.name)
            # Only exact expected root-level files are copied; other archive entries stay inert.
            if len(path.parts) != 2 or path.parts[0] != root:
                continue
            filename = path.parts[1]
            if filename not in (*components, "README.md", "LICENSE", "LICENSE.txt"):
                continue
            if not member.isfile() or filename in members or member.size <= 0:
                raise ValueError(f"invalid or duplicate archive member: {member.name}")
            members[filename] = member
        if missing := set(components) - members.keys():
            raise ValueError(f"missing expected components: {sorted(missing)}")
        total = sum(member.size for member in members.values())
        if total > 4 * 2**30 or shutil.disk_usage(archive.parent).free < total + 2**30:
            raise ValueError("insufficient disk headroom or unexpected extracted artifact size")
        staging = Path(tempfile.mkdtemp(prefix=f".{root}-", dir=archive.parent))
        print(f"Staging verified member names in {staging}", flush=True)
        for filename, member in members.items():
            source = bundle.extractfile(member)
            if source is None:
                raise ValueError(f"cannot read {member.name}")
            with source, (staging / filename).open("xb") as destination:
                shutil.copyfileobj(source, destination, length=1024 * 1024)
            if (staging / filename).stat().st_size != member.size:
                raise ValueError(f"truncated archive member: {filename}")
        provenance["files"] = {n: file_record(staging / n) for n in sorted(members)}
        (staging / receipt.name).write_text(json.dumps(provenance, indent=2), encoding="utf-8")
        if model_dir.exists():
            raise FileExistsError(model_dir)
        staging.rename(model_dir)
    return model_dir, provenance


# Read protobuf field boundaries directly from an mmap. This narrow ONNX inspector
# skips tensor payload bytes, never executes a graph, and needs no new package.
def _varint(data: mmap.mmap, start: int, end: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 70, 7):
        if start >= end:
            raise ValueError("truncated protobuf varint")
        byte = data[start]
        start += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, start
    raise ValueError("invalid protobuf varint")


def _fields(data: mmap.mmap, start: int, end: int) -> Iterator[tuple[int, int, int, int]]:
    while start < end:
        tag, start = _varint(data, start, end)
        number, wire = tag >> 3, tag & 7
        if number == 0:
            raise ValueError("invalid protobuf field number")
        if wire == 0:
            _, stop = _varint(data, start, end)
        elif wire == 2:
            size, start = _varint(data, start, end)
            stop = start + size
        elif wire in (1, 5):
            stop = start + (8 if wire == 1 else 4)
        else:
            raise ValueError(f"unsupported protobuf wire type: {wire}")
        if stop > end:
            raise ValueError("truncated protobuf field")
        yield number, wire, start, stop
        start = stop


def _value_info(data: mmap.mmap, start: int, end: int) -> dict:
    result: dict = {}
    for number, _, a, b in _fields(data, start, end):
        if number == 1:
            result["name"] = data[a:b].decode("utf-8")
        elif number == 2:  # TypeProto.tensor_type
            for kind, _, c, d in _fields(data, a, b):
                if kind != 1:
                    continue
                for field, _, e, f in _fields(data, c, d):
                    if field == 1:
                        result["element_type"] = _varint(data, e, f)[0]
                    elif field == 2:
                        dims = []
                        for dim, _, g, h in _fields(data, e, f):
                            if dim != 1:
                                continue
                            value: int | str | None = None
                            for key, _, i, j in _fields(data, g, h):
                                if key == 1:
                                    value = _varint(data, i, j)[0]
                                elif key == 2:
                                    value = data[i:j].decode("utf-8")
                            dims.append(value)
                        result["shape"] = dims
    return result


def inspect_onnx(path: Path) -> dict:
    """Return ModelProto custom metadata, graph I/O shapes, and operator counts."""
    metadata: dict[str, str] = {}
    inputs: list[dict] = []
    outputs: list[dict] = []
    operators: Counter[str] = Counter()
    with path.open("rb") as model, mmap.mmap(model.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for number, _, a, b in _fields(data, 0, len(data)):
            if number == 14:  # metadata_props: StringStringEntryProto
                entry = {k: data[c:d].decode("utf-8") for k, _, c, d in _fields(data, a, b)}
                if 1 in entry and 2 in entry:
                    metadata[entry[1]] = entry[2]
            elif number == 7:  # graph: GraphProto
                for kind, _, c, d in _fields(data, a, b):
                    if kind in (11, 12):
                        (inputs if kind == 11 else outputs).append(_value_info(data, c, d))
                    elif kind == 1:  # NodeProto.op_type
                        for key, _, e, f in _fields(data, c, d):
                            if key == 4:
                                operators[data[e:f].decode("utf-8")] += 1
    if not inputs or not outputs:
        raise ValueError(f"no ONNX graph inputs/outputs found: {path.name}")
    return {
        "metadata": metadata,
        "inputs": inputs,
        "outputs": outputs,
        "operator_counts": dict(sorted(operators.items())),
    }
