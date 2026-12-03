"""Act as a small gRPC client for manually exercising the worker.

Open a WAV file, request an utterance, wait for acceptance, stream paced audio
chunks, and send Finish. Read and print partial and final responses returned
over the same bidirectional RPC.
"""

import argparse
import asyncio
import sys
import wave
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from uuid import uuid4

import grpc

from asr_contracts.v1 import recognition_pb2 as pb
from asr_contracts.v1.rpc import recognition_rpc
from asr_worker.domain.utterance import CHANNELS, SAMPLE_BYTES, SAMPLE_RATE_HZ

CHUNK_FRAMES = SAMPLE_RATE_HZ // 50


# Generate allocation, paced 20 ms PCM chunks after acceptance, and finish. Exhausting this iterator
# half-closes gRPC input while responses remain readable.
async def wav_requests(
    audio: wave.Wave_read, utterance_id: str, accepted: asyncio.Event
) -> AsyncIterator[pb.RecognizeRequest]:
    print(f"[client] sending allocation for utterance {utterance_id}", flush=True)
    yield pb.RecognizeRequest(
        allocate=pb.AllocateUtterance(
            utterance_id=utterance_id,
            audio_format=pb.AudioFormat(
                sample_rate_hz=SAMPLE_RATE_HZ,
                channels=CHANNELS,
                encoding=pb.AUDIO_ENCODING_PCM_S16LE,
            ),
        )
    )
    await accepted.wait()
    print("[client] worker accepted allocation; streaming 20 ms audio chunks", flush=True)
    loop = asyncio.get_running_loop()
    started = loop.time()
    frames = 0
    sequence = 0
    while pcm := audio.readframes(CHUNK_FRAMES):
        frames += len(pcm) // SAMPLE_BYTES
        await asyncio.sleep(max(0.0, started + frames / SAMPLE_RATE_HZ - loop.time()))
        if sequence == 0 or (sequence + 1) % 50 == 0:
            print(f"[client] sending audio chunk {sequence}", flush=True)
        yield pb.RecognizeRequest(audio=pb.AudioChunk(sequence=sequence, pcm=pcm))
        sequence += 1
    print(f"[client] sending finish; total audio chunks={sequence}", flush=True)
    yield pb.RecognizeRequest(finish=pb.FinishUtterance(expected_chunk_count=sequence))
    print("[client] request input exhausted; gRPC half-closes input and keeps reading", flush=True)


# Open one WAV utterance over gRPC, validate response order, print transcripts, and require a
# nonempty partial and final for the smoke check.
async def transcribe(path: Path, target: str, show: Callable[[str], None] = print) -> str:
    utterance_id = uuid4().hex
    accepted = asyncio.Event()
    saw_partial = False
    final_text: str | None = None

    with wave.open(str(path), "rb") as audio:
        audio_format = (audio.getnchannels(), audio.getsampwidth(), audio.getframerate())
        if audio_format != (CHANNELS, SAMPLE_BYTES, SAMPLE_RATE_HZ) or not audio.getnframes():
            raise ValueError("expected a nonempty mono 16 kHz PCM16 WAV file")
        timeout = audio.getnframes() / SAMPLE_RATE_HZ + 10.0
        print(
            f"[client] WAV {path.name}: mono 16 kHz PCM16, "
            f"{audio.getnframes() / SAMPLE_RATE_HZ:.3f} s; utterance={utterance_id}",
            flush=True,
        )
        async with grpc.aio.insecure_channel(target) as channel:
            print(f"[client] opening gRPC stream to {target}", flush=True)
            call = recognition_rpc(channel)(wav_requests(audio, utterance_id, accepted), timeout)
            async for event in call:
                if event.utterance_id != utterance_id or final_text is not None:
                    raise ValueError("worker returned an unexpected event")
                if event.HasField("accepted") and not accepted.is_set():
                    print("[client] received UtteranceAccepted", flush=True)
                    accepted.set()
                elif accepted.is_set() and event.HasField("partial"):
                    saw_partial = saw_partial or bool(event.partial.text.strip())
                    show(f"[client] received partial: {event.partial.text}")
                elif accepted.is_set() and event.HasField("final"):
                    final_text = event.final.text.strip()
                    show(f"[client] received final:   {final_text}")
                else:
                    raise ValueError("worker returned an event out of order")
            print(f"[client] utterance={utterance_id} RPC completed with OK status", flush=True)
    if not saw_partial or not final_text:
        raise ValueError("expected a nonempty partial followed by a nonempty final")
    return final_text


# Parse WAV client arguments, run transcribe(), and optionally check a phrase so a manual pipeline
# run returns a clear success or failure exit code.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--target", default="127.0.0.1:50051")
    parser.add_argument("--expect-contains")
    args = parser.parse_args()
    try:
        text = asyncio.run(transcribe(args.wav, args.target))
        if args.expect_contains and args.expect_contains.casefold() not in text.casefold():
            raise ValueError(f"final transcript did not contain {args.expect_contains!r}")
    except grpc.aio.AioRpcError as exc:
        print(f"smoke failed: {exc.code().name}: {exc.details()}", file=sys.stderr)
        return 1
    except (ValueError, OSError, wave.Error, EOFError) as exc:
        print(f"smoke failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
