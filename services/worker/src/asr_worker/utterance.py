"""Audio and lifecycle rules shared by every recognizer adapter in the worker."""

from dataclasses import dataclass, field
from enum import Enum, auto

SAMPLE_RATE_HZ = 16_000
CHANNELS = 1
SAMPLE_BYTES = 2
BYTES_PER_SECOND = SAMPLE_RATE_HZ * CHANNELS * SAMPLE_BYTES
MAX_CHUNK_BYTES = BYTES_PER_SECOND // 10


class InvalidAudio(ValueError):
    """The audio format or payload is invalid."""


class InvalidSequence(ValueError):
    """The request would violate the stream protocol."""


class AudioLimitExceeded(ValueError):
    """Audio exceeds a configured resource limit."""


class State(Enum):
    ACCEPTED = auto()
    FINALIZING = auto()
    FINISHED = auto()
    ABORTED = auto()


@dataclass(slots=True)
class Utterance:
    max_audio_bytes: int
    state: State = field(init=False, default=State.ACCEPTED)
    chunk_count: int = field(init=False, default=0)
    audio_bytes: int = field(init=False, default=0)

    def add_audio(self, sequence: int | None, pcm: bytes) -> None:
        if self.state is not State.ACCEPTED:
            raise InvalidSequence("audio is only accepted before FinishUtterance")
        if sequence != self.chunk_count:
            raise InvalidSequence(f"expected chunk sequence {self.chunk_count}")
        if not pcm or len(pcm) % SAMPLE_BYTES:
            raise InvalidAudio("audio must contain one or more complete PCM16 samples")
        if len(pcm) > MAX_CHUNK_BYTES:
            raise AudioLimitExceeded(f"audio chunk exceeds {MAX_CHUNK_BYTES} bytes")
        if self.audio_bytes + len(pcm) > self.max_audio_bytes:
            raise AudioLimitExceeded("utterance exceeds the configured audio duration")
        self.chunk_count += 1
        self.audio_bytes += len(pcm)

    def begin_finalization(self, expected_chunk_count: int | None) -> None:
        if self.state is not State.ACCEPTED or not self.chunk_count:
            raise InvalidSequence("finalization requires an accepted utterance with audio")
        if expected_chunk_count != self.chunk_count:
            raise InvalidSequence(f"expected FinishUtterance chunk count {self.chunk_count}")
        self.state = State.FINALIZING

    def complete(self) -> None:
        if self.state is not State.FINALIZING:
            raise InvalidSequence("only a finalizing utterance can complete")
        self.state = State.FINISHED

    def abort(self) -> None:
        if self.state is not State.FINISHED:
            self.state = State.ABORTED
