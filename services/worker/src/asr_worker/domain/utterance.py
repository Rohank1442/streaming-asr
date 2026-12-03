"""Validate and buffer one utterance's audio on the event loop.

Track its lifecycle, chunk sequence and size limits, pending PCM bytes, and
expected count at Finish. The receiver adds chunks and the consumer removes
them in order before inference.
"""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto

from asr_worker.domain.errors import AudioLimitExceeded, InvalidAudio, InvalidSequence

SAMPLE_RATE_HZ = 16_000
CHANNELS = 1
SAMPLE_BYTES = 2
BYTES_PER_SECOND = SAMPLE_RATE_HZ * CHANNELS * SAMPLE_BYTES
MAX_CHUNK_BYTES = BYTES_PER_SECOND // 10


class UtteranceState(Enum):
    ALLOCATING = auto()
    ACTIVE = auto()
    FINALIZING = auto()
    COMPLETED = auto()
    CANCELED = auto()
    FAILED = auto()

    # Identify completed, canceled, and failed utterances so repeated cleanup preserves their final
    # state.
    @property
    def is_terminal(self) -> bool:
        return self in (UtteranceState.COMPLETED, UtteranceState.CANCELED, UtteranceState.FAILED)


@dataclass(frozen=True, slots=True)
class PendingAudio:
    sequence: int
    pcm: bytes


@dataclass(slots=True)
class Utterance:
    max_audio_bytes: int
    max_pending_audio_bytes: int
    _state: UtteranceState = field(init=False, default=UtteranceState.ALLOCATING)
    _pending: deque[PendingAudio] = field(init=False, default_factory=deque)
    _pending_audio_bytes: int = field(init=False, default=0)
    chunk_count: int = field(init=False, default=0)
    audio_bytes: int = field(init=False, default=0)

    # Expose this utterance's protocol state for lifecycle decisions and diagnostic logs.
    @property
    def state(self) -> UtteranceState:
        return self._state

    # Report the PCM still waiting in this utterance's buffer for memory bounds, worker status, and
    # logs.
    @property
    def pending_audio_bytes(self) -> int:
        return self._pending_audio_bytes

    # Move ALLOCATING to ACTIVE after capacity and native stream creation succeed, enabling audio
    # validation.
    def accept(self) -> None:
        if self._state is not UtteranceState.ALLOCATING:
            raise InvalidSequence("only an allocating utterance can be accepted")
        self._state = UtteranceState.ACTIVE

    # Validate state, sequence, PCM shape, duration, and pending capacity before buffering a chunk.
    # The receiver calls this before waking the inference consumer.
    def add_audio(self, sequence: int | None, pcm: bytes) -> None:
        if self._state is not UtteranceState.ACTIVE:
            raise InvalidSequence("audio requires an accepted utterance before FinishUtterance")
        if sequence != self.chunk_count:
            raise InvalidSequence(f"expected chunk sequence {self.chunk_count}")
        if not pcm or len(pcm) % SAMPLE_BYTES:
            raise InvalidAudio("audio must contain one or more complete PCM16 samples")
        if len(pcm) > MAX_CHUNK_BYTES:
            raise AudioLimitExceeded(f"audio chunk exceeds {MAX_CHUNK_BYTES} bytes")
        size = len(pcm)
        if self.audio_bytes + size > self.max_audio_bytes:
            raise AudioLimitExceeded("utterance exceeds the configured audio duration")
        if self._pending_audio_bytes + size > self.max_pending_audio_bytes:
            raise AudioLimitExceeded("utterance exceeds the pending audio buffer limit")
        self._pending.append(PendingAudio(self.chunk_count, pcm))
        self._pending_audio_bytes += size
        self.chunk_count += 1
        self.audio_bytes += size

    # Remove the oldest buffered chunk and subtract its pending bytes as the consumer hands it to
    # inference.
    def pop_audio(self) -> PendingAudio | None:
        if not self._pending:
            return None
        chunk = self._pending.popleft()
        self._pending_audio_bytes -= len(chunk.pcm)
        return chunk

    # Validate the finish count and enter FINALIZING. The receiver then requires a client half-close
    # and starts the finalization deadline.
    def begin_finalization(self, expected_chunk_count: int | None) -> None:
        if self._state is not UtteranceState.ACTIVE or not self.chunk_count:
            raise InvalidSequence("finalization requires an accepted utterance with audio")
        if expected_chunk_count != self.chunk_count:
            raise InvalidSequence(f"expected FinishUtterance chunk count {self.chunk_count}")
        self._state = UtteranceState.FINALIZING

    # Require FINALIZING with an empty PCM buffer before the application marks recognition
    # successful and sends the final transcript.
    def complete(self) -> None:
        if self._state is not UtteranceState.FINALIZING:
            raise InvalidSequence("only a finalizing utterance can complete")
        if self._pending:
            raise InvalidSequence("pending audio must be drained before completion")
        self._state = UtteranceState.COMPLETED

    # Mark a live utterance canceled and discard queued PCM when the transport or caller cancels its
    # work.
    def cancel(self) -> None:
        if not self._state.is_terminal:
            self._state = UtteranceState.CANCELED
            self._discard_pending()

    # Mark a live utterance failed and discard queued PCM during the application's final cleanup
    # path.
    def fail(self) -> None:
        if not self._state.is_terminal:
            self._state = UtteranceState.FAILED
            self._discard_pending()

    # Clear buffered chunks and their byte accounting together when failure or cancellation ends
    # audio processing.
    def _discard_pending(self) -> None:
        self._pending.clear()
        self._pending_audio_bytes = 0
