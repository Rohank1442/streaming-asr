"""Interfaces for native recognition and test fakes."""

from collections.abc import Sequence
from typing import Protocol


class RecognitionStream(Protocol):
    def accept_audio(self, pcm: bytes) -> str: ...

    def finish(self) -> str: ...

    def close(self) -> None: ...


class Recognizer(Protocol):
    def open_stream(self) -> RecognitionStream: ...


class BatchRecognitionStream(RecognitionStream, Protocol):
    """Separate the stream operations needed by a batch coordinator."""

    def feed_audio(self, pcm: bytes) -> None: ...

    def is_ready(self) -> bool: ...

    def get_result(self) -> str: ...

    def finish_input(self) -> None: ...


class BatchRecognizer(Recognizer, Protocol):
    def open_stream(self) -> BatchRecognitionStream: ...

    def decode_batch(self, streams: Sequence[BatchRecognitionStream]) -> None:
        """Decode one step for a nonempty group of distinct, ready streams from this recognizer."""
        ...
