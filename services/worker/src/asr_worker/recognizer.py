"""Describe the recognizer and stream operations needed by the worker.

These Protocol interfaces let the coordinator call a real Sherpa adapter or
an in-memory fake without depending on native library types.
"""

from collections.abc import Sequence
from typing import Protocol


class RecognitionStream(Protocol):
    # Define the combined feed-and-decode operation used by the simple stream interface and its test
    # fakes.
    def accept_audio(self, pcm: bytes) -> str: ...

    # Define final input draining and snapshot retrieval for callers using the combined stream
    # interface.
    def finish(self) -> str: ...

    # Define native stream release so worker-owned cleanup can safely relinquish recognition state.
    def close(self) -> None: ...


class Recognizer(Protocol):
    # Define creation of independent per-utterance state behind a shared recognizer dependency.
    def open_stream(self) -> RecognitionStream: ...


class BatchRecognitionStream(RecognitionStream, Protocol):
    """Separate the stream operations needed by a batch coordinator."""

    # Define audio feeding as a separate operation so the coordinator can decide which streams to
    # batch.
    def feed_audio(self, pcm: bytes) -> None: ...

    # Define the native readiness check used to decide whether this stream belongs in the decode
    # queue.
    def is_ready(self) -> bool: ...

    # Define snapshot retrieval after a decode step so the coordinator can route text back to its
    # utterance.
    def get_result(self) -> str: ...

    # Define tail preparation and native input closure before the coordinator schedules remaining
    # finalization work.
    def finish_input(self) -> None: ...


class BatchRecognizer(Recognizer, Protocol):
    # Require a stream with separate feed, readiness, result, and finish operations for coordinated
    # batching.
    def open_stream(self) -> BatchRecognitionStream: ...

    # Define one decode step across distinct ready streams from the shared recognizer, allowing the
    # coordinator to combine utterances.
    def decode_batch(self, streams: Sequence[BatchRecognitionStream]) -> None:
        """Decode one step for a nonempty group of distinct, ready streams from this recognizer."""
        ...
