"""Describe reproducible PCM workloads and compute clearly defined client statistics.

Programs share one immutable WAV and generate silence in small chunks. Speech
annotations are supplied explicitly; the benchmark never infers ground truth
from VAD output or presents first-audio timing as annotated speech latency.
"""

import asyncio
import hashlib
import math
import wave
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

RATE = 16000
CHUNK = 320


# All supported client pacing experiments preserve the same PCM and duration.
def validate_chunk_samples(value: int) -> int:
    if type(value) is not int or value not in (320, 512, 1536):
        raise ValueError("chunk_samples must be 320, 512, or 1536")
    return value


# Validate finite durations before using them for scheduling, allocations or deadlines.
def positive(value: float, *, zero: bool = False) -> float:
    if not math.isfinite(value) or value < 0 or (not zero and value == 0):
        raise ValueError("duration must be finite and positive (or explicitly allow zero)")
    return value


@dataclass(frozen=True)
class Clip:
    path: Path
    pcm: bytes
    sha256: str
    reference: str | None
    speech_start: float | None = None
    speech_end: float | None = None

    # Duration uses real PCM samples, excluding the WAV container.
    @property
    def seconds(self) -> float:
        return len(self.pcm) / (RATE * 2)


# Read bounded mono PCM16 plus an optional existing reference, without loading ASR libraries.
def load_clip(path: Path, start: float | None = None, end: float | None = None) -> Clip:
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("expected mono 16 kHz PCM16 WAV")
        if not 0 < source.getnframes() <= RATE * 600:
            raise ValueError("WAV duration must be greater than zero and at most 600 seconds")
        pcm = source.readframes(source.getnframes())
        if len(pcm) != source.getnframes() * 2:
            raise ValueError("truncated PCM data")
    duration = len(pcm) / (RATE * 2)
    if (start is None) != (end is None):
        raise ValueError("supply both speech-start and speech-end annotations")
    if start is not None and end is not None:
        positive(start, zero=True)
        positive(end)
        if not 0 <= start < end <= duration:
            raise ValueError("annotations must satisfy 0 <= start < end <= WAV duration")
    reference = None
    transcript = path.parent / "trans.txt"
    if transcript.is_file():
        prefix = path.name + " "
        reference = next(
            (
                line[len(prefix) :].strip()
                for line in transcript.read_text().splitlines()
                if line.startswith(prefix)
            ),
            None,
        )
    return Clip(path, pcm, hashlib.sha256(path.read_bytes()).hexdigest(), reference, start, end)


@dataclass(frozen=True)
class Program:
    clip: Clip
    cycles: int = 1
    leading_seconds: float = 0.25
    silence_seconds: float = 0.75
    chunk_samples: int = CHUNK
    # Opt in to simulated live capture: each packet becomes available at its sample end.
    capture_paced: bool = False

    # Bound retained plan metadata; PCM is shared across cycles and connections.
    def __post_init__(self) -> None:
        if type(self.cycles) is not int or not 1 <= self.cycles <= 128:
            raise ValueError("cycles must be in 1..128")
        validate_chunk_samples(self.chunk_samples)
        if type(self.capture_paced) is not bool:
            raise ValueError("capture_paced must be a boolean")
        positive(self.leading_seconds, zero=True)
        positive(self.silence_seconds, zero=True)
        if self.samples > RATE * 3600:
            raise ValueError("one session program is limited to one hour")

    # Quantize configured silence once so declared duration equals transmitted sample count.
    @property
    def samples(self) -> int:
        return round(self.leading_seconds * RATE) + self.cycles * (
            len(self.clip.pcm) // 2 + round(self.silence_seconds * RATE)
        )

    # Paced wall RTF uses the whole input, including intentionally transmitted silence.
    @property
    def seconds(self) -> float:
        return self.samples / RATE

    # Yield the selected PCM size with absolute sample offsets and exact short boundaries.
    def chunks(self) -> Iterator[tuple[int, bytes]]:
        offset = 0
        pieces: list[bytes | int] = [round(self.leading_seconds * RATE)]
        for _ in range(self.cycles):
            pieces.extend((self.clip.pcm, round(self.silence_seconds * RATE)))
        for piece in pieces:
            size = piece if isinstance(piece, int) else len(piece) // 2
            for begin in range(0, size, self.chunk_samples):
                count = min(self.chunk_samples, size - begin)
                pcm = (
                    bytes(count * 2)
                    if isinstance(piece, int)
                    else piece[begin * 2 : (begin + count) * 2]
                )
                yield offset, pcm
                offset += count

    # Only an explicit annotation establishes the first source speech onset.
    @property
    def annotated_onset(self) -> float | None:
        if self.clip.speech_start is None:
            return None
        return round(self.leading_seconds * RATE) / RATE + self.clip.speech_start


# Sleep to absolute sample deadlines; a late send never shifts every subsequent deadline.
async def pace(
    due: float,
    clock: Callable[[], float],
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> float:
    await sleep(max(0, due - clock()))
    return max(0, clock() - due)


# Compute exact interpolated session percentiles; empty/missing observations stay absent.
def percentiles(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    result: dict[str, float | int] = {"count": len(values), "max": ordered[-1]}
    for p in (50, 95, 99):
        index = (len(ordered) - 1) * p / 100
        low, high = math.floor(index), math.ceil(index)
        result[f"p{p}"] = ordered[low] + (ordered[high] - ordered[low]) * (index - low)
    return result


# Preserve error and reference-word counts so corpus WER is weighted correctly.
def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    expected, actual = reference.upper().split(), hypothesis.upper().split()
    previous = list(range(len(actual) + 1))
    for row, word in enumerate(expected, 1):
        current = [row]
        for column, other in enumerate(actual, 1):
            current.append(
                min(current[-1] + 1, previous[column] + 1, previous[column - 1] + (word != other))
            )
        previous = current
    return previous[-1], len(expected)
