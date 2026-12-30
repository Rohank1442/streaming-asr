"""Validate the actual G4 CPU VAD with sequential and concurrent WAV/silence sessions.

This runs native VAD inference, not ASR, segmentation or a WebSocket service. It
compares fresh independent streams and verifies zero retained PCM/jobs/sessions.
"""

import argparse
import asyncio
import json
import logging
import platform
import wave
from importlib.metadata import version
from pathlib import Path

import numpy as np
from asr_gateway.application.audio_buffer import AudioBudget
from asr_gateway.application.audio_pipeline import AudioPipeline
from asr_gateway.application.vad_coordinator import VadCoordinator
from asr_gateway.config import GatewaySettings, load_settings
from asr_gateway.infrastructure.vad.silero import MODEL_REVISION, MODEL_SHA256, SileroModel
from asr_gateway.main import JsonFormatter


# Exercise one shared native model through the real bounded coordinator and G3 audio ownership.
async def check_vad(
    wav: Path, model: Path, settings: GatewaySettings
) -> dict[str, str | int | float]:
    owner = await VadCoordinator.create(
        lambda: SileroModel(
            model,
            intra_threads=settings.vad_intra_op_threads,
            inter_threads=settings.vad_inter_op_threads,
        ),
        workers=settings.vad_threads,
        max_jobs=settings.max_vad_jobs,
        max_sessions=settings.max_sessions,
        batch_size=settings.vad_batch_size,
    )
    budget = AudioBudget(settings.max_session_audio_bytes, settings.max_pending_audio_bytes)

    # Each run owns independent native recurrent state and a bounded raw PCM account.
    async def scan(identity: str, silent: bool) -> list[float]:
        session = await owner.open_session(identity)
        audio = AudioPipeline(
            budget.open_session(identity),
            frame_samples=512,
            pre_roll_samples=settings.pre_roll_ms * 16,
        )
        probabilities = []

        # Keep the real frame alive for application results; the coordinator owns its native fork.
        async def frames() -> None:
            while (frame := audio.pop_frame()) is not None:
                try:
                    probabilities.append(await session.probability(frame))
                finally:
                    frame.close()

        try:
            with wave.open(str(wav), "rb") as source:
                if (
                    source.getnchannels(),
                    source.getsampwidth(),
                    source.getframerate(),
                    source.getcomptype(),
                ) != (1, 2, 16000, "NONE"):
                    raise ValueError("expected uncompressed mono 16 kHz PCM16 WAV")
                while pcm := source.readframes(320):
                    audio.push(bytes(len(pcm)) if silent else pcm)
                    await frames()
            audio.finish_input()
            await frames()
            return probabilities
        finally:
            try:
                await session.aclose()
            finally:
                audio.close()

    try:
        speech_reference = await scan("reference-speech", False)
        silence_reference = await scan("reference-silence", True)
        # Exercise four distinct native streams when the experimental scheduler is enabled.
        kinds = (False, True, False, True) if settings.vad_batch_size > 1 else (False, True)
        parallel = await asyncio.gather(
            *(scan(f"parallel-{index}", silent) for index, silent in enumerate(kinds))
        )
        speech, silence = parallel[:2]
        if not speech or not silence:
            raise ValueError("the VAD smoke needs a nonempty known-speech WAV")
        for actual, silent in zip(parallel, kinds, strict=True):
            np.testing.assert_allclose(
                actual, silence_reference if silent else speech_reference, rtol=0, atol=1e-7
            )
        if max(speech) < 0.5 or max(silence) >= 0.35:
            raise RuntimeError("known speech/silence probability sanity check failed")
    finally:
        await owner.aclose()
    if owner.outstanding_jobs or owner.session_count or budget.used_bytes or budget.account_count:
        raise RuntimeError("VAD job/session/audio ownership leaked after cleanup")
    difference = max(
        float(np.max(np.abs(np.array(actual) - np.array(reference))))
        for actual, reference in (
            (actual, silence_reference if silent else speech_reference)
            for actual, silent in zip(parallel, kinds, strict=True)
        )
    )
    return {
        "model_revision": MODEL_REVISION,
        "model_sha256": MODEL_SHA256,
        "onnxruntime": version("onnxruntime"),
        "numpy": version("numpy"),
        "python": platform.python_version(),
        "os": platform.platform(),
        "executor_threads": settings.vad_threads,
        "batch_size": settings.vad_batch_size,
        "parallel_sessions": len(kinds),
        "job_limit": settings.max_vad_jobs,
        "intra_op_threads": settings.vad_intra_op_threads,
        "inter_op_threads": settings.vad_inter_op_threads,
        "speech_frames": len(speech),
        "silence_frames": len(silence),
        "speech_max_probability": max(speech),
        "silence_max_probability": max(silence),
        "parallel_max_difference": difference,
        "retained_pcm_after_cleanup": budget.used_bytes,
        "outstanding_jobs_after_cleanup": owner.outstanding_jobs,
        "sessions_after_cleanup": owner.session_count,
    }


# Expose repeatable local native validation while preserving truthful default gateway readiness.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    try:
        settings = load_settings(args.config)
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logging.basicConfig(level=settings.log_level, handlers=[handler], force=True)
        model = (
            args.model
            or settings.vad_model_path
            or Path("models/silero-vad-v5.1.2/silero_vad.onnx")
        )
        result = asyncio.run(check_vad(args.wav, model, settings))
    except (OSError, ValueError, RuntimeError, AssertionError, wave.Error) as exc:
        parser.exit(1, f"VAD check failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
