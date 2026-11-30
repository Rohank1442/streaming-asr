"""Interfaces for native recognition and test fakes."""

from typing import Protocol


class RecognitionStream(Protocol):
    def accept_audio(self, pcm: bytes) -> str: ...

    def finish(self) -> str: ...

    def close(self) -> None: ...


class Recognizer(Protocol):
    def open_stream(self) -> RecognitionStream: ...
