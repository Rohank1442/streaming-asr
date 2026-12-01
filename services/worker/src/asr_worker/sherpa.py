"""CPU adapter for the streaming Zipformer transducer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import sherpa_onnx

from asr_worker.domain.utterance import SAMPLE_RATE_HZ

MODEL_FILES = (
    "tokens.txt",
    "encoder-epoch-99-avg-1.onnx",
    "decoder-epoch-99-avg-1.onnx",
    "joiner-epoch-99-avg-1.onnx",
)
TAIL_PADDING_SAMPLES = SAMPLE_RATE_HZ * 66 // 100


class SherpaRecognizer:
    def __init__(self, model_dir: Path) -> None:
        tokens, encoder, decoder, joiner = (model_dir / name for name in MODEL_FILES)
        for path in (tokens, encoder, decoder, joiner):
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"missing or empty model file: {path}")
        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(tokens),
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            num_threads=1,
            sample_rate=SAMPLE_RATE_HZ,
            feature_dim=80,
            enable_endpoint_detection=False,
            decoding_method="greedy_search",
            provider="cpu",
        )

    def open_stream(self) -> SherpaStream:
        return SherpaStream(self._recognizer)


class SherpaStream:
    def __init__(self, recognizer: sherpa_onnx.OnlineRecognizer) -> None:
        self._recognizer = recognizer
        self._stream: sherpa_onnx.OnlineStream | None = recognizer.create_stream()

    def accept_audio(self, pcm: bytes) -> str:
        stream = self._require_stream()
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        stream.accept_waveform(SAMPLE_RATE_HZ, samples)
        return self._decode_ready(stream)

    def finish(self) -> str:
        stream = self._require_stream()
        stream.accept_waveform(SAMPLE_RATE_HZ, np.zeros(TAIL_PADDING_SAMPLES, dtype=np.float32))
        stream.input_finished()
        return self._decode_ready(stream)

    def close(self) -> None:
        self._stream = None

    def _require_stream(self) -> sherpa_onnx.OnlineStream:
        if self._stream is None:
            raise RuntimeError("recognition stream is closed")
        return self._stream

    def _decode_ready(self, stream: sherpa_onnx.OnlineStream) -> str:
        while self._recognizer.is_ready(stream):
            self._recognizer.decode_stream(stream)
        return str(self._recognizer.get_result(stream)).strip()
