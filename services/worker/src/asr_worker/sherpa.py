"""Adapt Sherpa-ONNX's streaming Zipformer to worker recognizer interfaces.

Load one shared native recognizer, create one native stream per utterance,
convert PCM bytes into samples, and expose feed, readiness, batch decode,
result retrieval, finalization, and stream cleanup operations.
Use an INT8 encoder with FP32 decoder and joiner on the CPU.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import sherpa_onnx

from asr_worker.domain.utterance import SAMPLE_RATE_HZ
from asr_worker.model_profiles import DEFAULT_WORKER_MODEL_PROFILE, NUM_THREADS, model_files
from asr_worker.recognizer import BatchRecognitionStream

MODEL_FILES = tuple(model_files("int8-encoder", DEFAULT_WORKER_MODEL_PROFILE).values())
TAIL_PADDING_SAMPLES = SAMPLE_RATE_HZ * 66 // 100


class SherpaRecognizer:
    # Validate model files and load one shared CPU transducer. Bootstrap runs this on the executor
    # before starting the listener.
    def __init__(self, model_dir: Path, model_profile: str = DEFAULT_WORKER_MODEL_PROFILE) -> None:
        tokens, encoder, decoder, joiner = (
            model_dir / name for name in model_files("int8-encoder", model_profile).values()
        )
        for path in (tokens, encoder, decoder, joiner):
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"missing or empty model file: {path}")
        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(tokens),
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            num_threads=NUM_THREADS,
            sample_rate=SAMPLE_RATE_HZ,
            feature_dim=80,
            enable_endpoint_detection=False,
            decoding_method="greedy_search",
            provider="cpu",
        )

    # Create separate native recognition state for an admitted utterance while reusing the process's
    # loaded model.
    def open_stream(self) -> SherpaStream:
        return SherpaStream(self._recognizer)

    # Validate stream ownership and uniqueness, then call native decode_streams once for the
    # coordinator's selected ready batch.
    def decode_batch(self, streams: Sequence[BatchRecognitionStream]) -> None:
        """Decode one step for distinct streams that the caller has checked for readiness."""
        if not streams or len({id(stream) for stream in streams}) != len(streams):
            raise ValueError("decode batch must contain at least one stream and no duplicates")

        native_streams: list[sherpa_onnx.OnlineStream] = []
        for stream in streams:
            if not isinstance(stream, SherpaStream) or stream._recognizer is not self._recognizer:
                raise ValueError("decode batch contains a stream from a different recognizer")
            native_streams.append(stream._require_stream())
        self._recognizer.decode_streams(native_streams)


class SherpaStream:
    # Create the native stream that holds one utterance's recognition state under the shared Sherpa
    # recognizer.
    def __init__(self, recognizer: sherpa_onnx.OnlineRecognizer) -> None:
        self._recognizer = recognizer
        self._stream: sherpa_onnx.OnlineStream | None = recognizer.create_stream()

    # Convert little-endian PCM16 to normalized float samples and pass them to native feature
    # processing before readiness is checked.
    def feed_audio(self, pcm: bytes) -> None:
        stream = self._require_stream()
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        stream.accept_waveform(SAMPLE_RATE_HZ, samples)

    # Ask Sherpa whether this stream has enough work for another decode step so the coordinator can
    # schedule it.
    def is_ready(self) -> bool:
        return self._recognizer.is_ready(self._require_stream())

    # Read and trim the current transcript snapshot for partial or final output after native
    # processing.
    def get_result(self) -> str:
        return str(self._recognizer.get_result(self._require_stream())).strip()

    # Feed 660 ms of zero tail padding and mark input finished so finalization can decode the
    # model's remaining work.
    def finish_input(self) -> None:
        stream = self._require_stream()
        stream.accept_waveform(SAMPLE_RATE_HZ, np.zeros(TAIL_PADDING_SAMPLES, dtype=np.float32))
        stream.input_finished()

    # Combine feed and synchronous draining for callers of the simple stream interface. The worker
    # coordinator uses the separate operations for batching.
    def accept_audio(self, pcm: bytes) -> str:
        self.feed_audio(pcm)
        return self._drain_ready()

    # Combine input finishing and synchronous draining for the simple stream interface's final
    # snapshot.
    def finish(self) -> str:
        self.finish_input()
        return self._drain_ready()

    # Drop the native stream reference during executor-owned cleanup so its recognition state can be
    # released.
    def close(self) -> None:
        self._stream = None

    # Reject access after closure before any adapter operation touches native stream state.
    def _require_stream(self) -> sherpa_onnx.OnlineStream:
        if self._stream is None:
            raise RuntimeError("recognition stream is closed")
        return self._stream

    # Decode one stream until Sherpa reports no ready work, then read its snapshot for the combined
    # interface.
    def _drain_ready(self) -> str:
        while self.is_ready():
            self._recognizer.decode_stream(self._require_stream())
        return self.get_result()
