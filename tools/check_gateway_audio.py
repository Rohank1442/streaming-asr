"""Check G3 framing/normalization/worker-packet reconstruction on a real WAV.

Run with the project venv from the repository root. No model, network, native
inference or worker admission is involved; this is a deterministic audio check.
"""

import argparse
import hashlib
import json
import logging
import wave
from pathlib import Path

from asr_gateway.application.audio_buffer import AudioBudget
from asr_gateway.application.audio_forwarding import WorkerAudioBuffer
from asr_gateway.application.audio_pipeline import AudioPipeline
from asr_gateway.config import GatewaySettings, load_settings
from asr_gateway.main import JsonFormatter


# Trace one turn from sample zero and prove that VAD-only tail padding never reaches packets.
def check_audio(path: Path, settings: GatewaySettings) -> dict[str, str | int]:
    budget = AudioBudget(settings.max_session_audio_bytes, settings.max_pending_audio_bytes)
    account = budget.open_session("g3-audio-check")
    audio = AudioPipeline(
        account,
        frame_samples=settings.vad_frame_samples,
        pre_roll_samples=settings.pre_roll_ms * settings.sample_rate_hz // 1000,
    )
    turn = WorkerAudioBuffer(account, 0)
    expected, reconstructed = hashlib.sha256(), hashlib.sha256()
    chunks = frames = packets = padded_samples = cursor = peak = 0

    # Release each popped packet after its simulated write and retain no unbounded raw transcript.
    def drain_packets() -> None:
        nonlocal packets, cursor, peak
        while (packet := turn.pop_packet(settings.worker_packet_max_samples)) is not None:
            try:
                peak = max(peak, budget.used_bytes)
                if packet.sequence != packets or packet.raw.sample_range.start != cursor:
                    raise RuntimeError("worker packet sequence/sample continuity failed")
                reconstructed.update(packet.pcm)
                cursor = packet.raw.sample_range.end
                packets += 1
            finally:
                packet.close()

    # Process one independent float32 analysis view at a time; the raw range stays unpadded.
    def drain_frames() -> None:
        nonlocal frames, padded_samples, peak
        while (frame := audio.pop_frame()) is not None:
            try:
                normalized = frame.normalized()
                if len(normalized) != settings.vad_frame_samples:
                    raise RuntimeError("VAD analysis frame length mismatch")
                padded_samples += frame.analysis_samples - frame.raw.sample_range.samples
                frames += 1
                turn.append(frame.raw)
                peak = max(peak, budget.used_bytes)
            finally:
                frame.close()
            drain_packets()

    try:
        with wave.open(str(path), "rb") as source:
            if (
                source.getnchannels(),
                source.getsampwidth(),
                source.getframerate(),
                source.getcomptype(),
            ) != (1, 2, 16000, "NONE"):
                raise ValueError("expected an uncompressed mono 16 kHz PCM16 WAV")
            while pcm := source.readframes(settings.client_chunk_samples):
                expected.update(pcm)
                audio.push(pcm)
                peak = max(peak, budget.used_bytes)
                chunks += 1
                drain_frames()
        audio.finish_input()
        drain_frames()
        turn.seal(audio.next_sample)
        drain_packets()
        if expected.digest() != reconstructed.digest() or cursor != audio.next_sample:
            raise RuntimeError("worker packets do not reconstruct the real WAV audio")
    finally:
        turn.close()
        audio.close()
    if budget.used_bytes or budget.account_count:
        raise RuntimeError("audio ownership leaked after cleanup")
    return {
        "input_chunks": chunks,
        "real_samples": cursor,
        "vad_frames": frames,
        "vad_padding_samples": padded_samples,
        "worker_packets": packets,
        "peak_retained_pcm_bytes": peak,
        "retained_after_cleanup": budget.used_bytes,
        "sha256": reconstructed.hexdigest(),
        "check": "exact PCM reconstruction",
    }


# Expose the G3 check without starting gateway/worker services or changing readiness.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    try:
        settings = load_settings(args.config)
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logging.basicConfig(level=settings.log_level, handlers=[handler], force=True)
        result = check_audio(args.wav, settings)
    except (OSError, ValueError, RuntimeError, wave.Error) as exc:
        parser.exit(1, f"audio check failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
