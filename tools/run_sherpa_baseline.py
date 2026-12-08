"""Compare FP32 and mixed INT8 Zipformer recognition directly on a WAV.

Select FP32 or INT8 for the encoder; the decoder and joiner always stay FP32.
INT8 encoder is the default; select --precision fp32 for FP32 comparisons.
Model loading is timed separately from feeding, decoding and finalization.
"""

from __future__ import annotations

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np
import sherpa_onnx

SAMPLE_RATE = 16_000
CHANNELS = 1
SAMPLE_WIDTH_BYTES = 2
DEFAULT_MODEL_DIR = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
)
DEFAULT_WAV = DEFAULT_MODEL_DIR / "test_wavs" / "0.wav"
ENCODER_FILES = {
    "fp32": "encoder-epoch-99-avg-1.onnx",
    "int8-encoder": "encoder-epoch-99-avg-1.int8.onnx",
}
NUM_THREADS = 2


# Resolve the selected component files explicitly; never fall back to another precision.
def model_files(precision: str) -> dict[str, str]:
    if precision not in ENCODER_FILES:
        raise ValueError(f"unsupported precision: {precision}")
    return {
        "tokens": "tokens.txt",
        "encoder": ENCODER_FILES[precision],
        "decoder": "decoder-epoch-99-avg-1.onnx",
        "joiner": "joiner-epoch-99-avg-1.onnx",
    }


# Load the selected weights with identical CPU and decoding settings for comparison.
def load_recognizer(
    model_dir: Path, precision: str = "int8-encoder"
) -> sherpa_onnx.OnlineRecognizer:
    paths = {name: model_dir / filename for name, filename in model_files(precision).items()}
    for name, path in paths.items():
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(f"Missing model file: {path}")
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(paths["tokens"]),
        encoder=str(paths["encoder"]),
        decoder=str(paths["decoder"]),
        joiner=str(paths["joiner"]),
        num_threads=NUM_THREADS,
        sample_rate=SAMPLE_RATE,
        feature_dim=80,
        enable_endpoint_detection=False,
        decoding_method="greedy_search",
        provider="cpu",
    )


def reference_for(wav_path: Path) -> str | None:
    transcript_path = wav_path.parent / "trans.txt"
    if not transcript_path.is_file():
        return None
    prefix = f"{wav_path.name} "
    for line in transcript_path.read_text(encoding="utf-8").splitlines():
        if line.startswith(prefix):
            return line[len(prefix) :].strip()
    return None


def word_error_rate(reference: str, hypothesis: str) -> float | None:
    reference_words = reference.upper().split()
    hypothesis_words = hypothesis.upper().split()
    if not reference_words:
        return None
    previous = list(range(len(hypothesis_words) + 1))
    for row, reference_word in enumerate(reference_words, start=1):
        current = [row]
        for column, hypothesis_word in enumerate(hypothesis_words, start=1):
            current.append(
                min(
                    current[column - 1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (reference_word != hypothesis_word),
                )
            )
        previous = current
    return previous[-1] / len(reference_words)


def run(
    model_dir: Path, wav_path: Path, chunk_ms: int, paced: bool, precision: str = "int8-encoder"
) -> dict[str, object]:
    if chunk_ms <= 0 or 1000 % chunk_ms:
        raise ValueError("chunk-ms must be a positive divisor of 1000")
    chunk_frames = SAMPLE_RATE * chunk_ms // 1000
    load_started = time.perf_counter()
    recognizer = load_recognizer(model_dir, precision)
    model_load_seconds = time.perf_counter() - load_started

    with wave.open(str(wav_path), "rb") as audio:
        audio_format = (audio.getnchannels(), audio.getsampwidth(), audio.getframerate())
        if audio_format != (CHANNELS, SAMPLE_WIDTH_BYTES, SAMPLE_RATE):
            raise ValueError("WAV must be mono 16 kHz PCM16")
        duration_seconds = audio.getnframes() / SAMPLE_RATE
        stream = recognizer.create_stream()
        audio_started = time.perf_counter()
        next_chunk_deadline = audio_started
        last_partial = ""
        partial_events: list[dict[str, object]] = []
        feed_events: list[dict[str, object]] = []
        readiness_checks: list[dict[str, object]] = []
        decode_events: list[dict[str, object]] = []
        fed_samples = 0

        while pcm := audio.readframes(chunk_frames):
            sample_count = len(pcm) // SAMPLE_WIDTH_BYTES
            samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
            feed_started = time.perf_counter()
            stream.accept_waveform(SAMPLE_RATE, samples)
            fed_samples += sample_count
            feed_events.append(
                {
                    "chunk_index": len(feed_events),
                    "source_audio_fed_ms": round(fed_samples * 1000 / SAMPLE_RATE, 3),
                    "feed_elapsed_ms": round((time.perf_counter() - feed_started) * 1000, 3),
                    "wall_elapsed_ms": round((time.perf_counter() - audio_started) * 1000, 3),
                }
            )

            while True:
                readiness_started = time.perf_counter()
                ready = recognizer.is_ready(stream)
                readiness_checks.append(
                    {
                        "source_audio_fed_ms": round(fed_samples * 1000 / SAMPLE_RATE, 3),
                        "wall_elapsed_ms": round((time.perf_counter() - audio_started) * 1000, 3),
                        "check_elapsed_ms": round(
                            (time.perf_counter() - readiness_started) * 1000, 3
                        ),
                        "ready": ready,
                    }
                )
                if not ready:
                    break
                decode_started = time.perf_counter()
                recognizer.decode_stream(stream)
                decode_seconds = time.perf_counter() - decode_started
                result_started = time.perf_counter()
                decoded_text = str(recognizer.get_result(stream)).strip()
                decode_events.append(
                    {
                        "decode_index": len(decode_events),
                        "source_audio_fed_ms": round(fed_samples * 1000 / SAMPLE_RATE, 3),
                        "wall_elapsed_ms": round((time.perf_counter() - audio_started) * 1000, 3),
                        "decode_elapsed_ms": round(decode_seconds * 1000, 3),
                        "result_read_elapsed_ms": round(
                            (time.perf_counter() - result_started) * 1000, 3
                        ),
                        "text": decoded_text,
                        "text_length": len(decoded_text),
                    }
                )
            current_text = str(recognizer.get_result(stream)).strip()
            if current_text and current_text != last_partial:
                elapsed = time.perf_counter() - audio_started
                partial_events.append({"time_seconds": round(elapsed, 4), "text": current_text})
                print(f"[{elapsed:7.3f}s] PARTIAL: {current_text}", flush=True)
                last_partial = current_text

            next_chunk_deadline += sample_count / SAMPLE_RATE
            if paced:
                time.sleep(max(0.0, next_chunk_deadline - time.perf_counter()))

        decode_started = time.perf_counter()
        tail_samples = int(0.66 * SAMPLE_RATE)
        stream.accept_waveform(SAMPLE_RATE, np.zeros(tail_samples, dtype=np.float32))
        stream.input_finished()
        while True:
            readiness_started = time.perf_counter()
            ready = recognizer.is_ready(stream)
            readiness_checks.append(
                {
                    "phase": "finalization",
                    "source_audio_fed_ms": round(fed_samples * 1000 / SAMPLE_RATE, 3),
                    "tail_audio_fed_ms": round(tail_samples * 1000 / SAMPLE_RATE, 3),
                    "wall_elapsed_ms": round((time.perf_counter() - audio_started) * 1000, 3),
                    "check_elapsed_ms": round((time.perf_counter() - readiness_started) * 1000, 3),
                    "ready": ready,
                }
            )
            if not ready:
                break
            decode_started = time.perf_counter()
            recognizer.decode_stream(stream)
            decode_seconds = time.perf_counter() - decode_started
            result_started = time.perf_counter()
            decoded_text = str(recognizer.get_result(stream)).strip()
            decode_events.append(
                {
                    "phase": "finalization",
                    "decode_index": len(decode_events),
                    "source_audio_fed_ms": round(fed_samples * 1000 / SAMPLE_RATE, 3),
                    "tail_audio_fed_ms": round(tail_samples * 1000 / SAMPLE_RATE, 3),
                    "wall_elapsed_ms": round((time.perf_counter() - audio_started) * 1000, 3),
                    "decode_elapsed_ms": round(decode_seconds * 1000, 3),
                    "result_read_elapsed_ms": round(
                        (time.perf_counter() - result_started) * 1000, 3
                    ),
                    "text": decoded_text,
                    "text_length": len(decoded_text),
                }
            )
        final_text = str(recognizer.get_result(stream)).strip()
        final_seconds = time.perf_counter() - audio_started
        finalization_seconds = time.perf_counter() - decode_started

    reference = reference_for(wav_path)
    first_ready = next((event for event in readiness_checks if event["ready"]), None)
    first_decode = decode_events[0] if decode_events else None
    first_text = next((event for event in decode_events if event["text"]), None)
    report: dict[str, object] = {
        "model": "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17",
        "provider": "cpu",
        "num_threads": NUM_THREADS,
        "precision": precision,
        "model_dir": str(model_dir.resolve()),
        "model_files": model_files(precision),
        "wav": str(wav_path.resolve()),
        "chunk_ms": chunk_ms,
        "paced": paced,
        "audio_duration_seconds": round(duration_seconds, 4),
        "model_load_seconds": round(model_load_seconds, 4),
        "first_partial_seconds": partial_events[0]["time_seconds"] if partial_events else None,
        "partial_event_count": len(partial_events),
        "finalization_seconds": round(finalization_seconds, 4),
        "total_seconds": round(final_seconds, 4),
        "real_time_factor": round(final_seconds / duration_seconds, 4),
        "native_timing": {
            "first_ready": first_ready,
            "first_decode": first_decode,
            "first_nonempty_decode_result": first_text,
            "audio_samples_fed_before_finalization": fed_samples,
            "audio_fed_seconds_before_finalization": round(fed_samples / SAMPLE_RATE, 4),
            "decode_count_before_finalization": sum(
                event.get("phase") != "finalization" for event in decode_events
            ),
            "empty_decode_count_before_finalization": sum(
                event.get("phase") != "finalization" and not event["text"]
                for event in decode_events
            ),
        },
        "native_trace": {
            "feeds": feed_events,
            "readiness_checks": readiness_checks,
            "decodes": decode_events,
        },
        "partials": partial_events,
        "final_transcript": final_text,
    }
    if reference is not None:
        report["reference_transcript"] = reference
        report["word_error_rate"] = round(word_error_rate(reference, final_text) or 0.0, 4)

    print(f"FINAL: {final_text}", flush=True)
    console_report = {key: value for key, value in report.items() if key != "native_trace"}
    print("BASELINE: " + json.dumps(console_report, indent=2), flush=True)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--wav", type=Path, default=DEFAULT_WAV)
    parser.add_argument("--chunk-ms", type=int, default=20)
    parser.add_argument(
        "--precision",
        choices=tuple(ENCODER_FILES),
        default="int8-encoder",
        help="encoder precision; decoder and joiner stay FP32 (default: int8-encoder)",
    )
    parser.add_argument(
        "--paced",
        action="store_true",
        help="send audio in real time instead of decoding the full file as fast as possible",
    )
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    report = run(args.model_dir, args.wav, args.chunk_ms, args.paced, args.precision)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved benchmark report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
