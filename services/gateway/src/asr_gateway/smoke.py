"""Send paced real WAV samples through the public gateway WebSocket protocol.

Wait for session_started, write paced binary PCM while reading events, then
end_session and require all terminal transcripts before session_ended. This
diagnostic prints text explicitly; gateway runtime logs omit recognition text.
"""

import argparse
import asyncio
import json
import math
import wave
from pathlib import Path
from typing import Any

from websockets.asyncio.client import connect


# Reject incompatible/empty audio before connecting; the WAV header is never sent on the wire.
def read_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16000, 1, 2):
            raise ValueError("expected mono 16 kHz PCM16 WAV")
        pcm = source.readframes(source.getnframes())
    if not pcm:
        raise ValueError("WAV contains no audio")
    return pcm


# Validate session/turn identity and transcript sequence while sending and receiving concurrently.
async def transcribe(
    pcm: bytes,
    url: str,
    *,
    timeout_seconds: float = 90,
    print_events: bool = True,
    chunk_samples: int = 320,
) -> dict[str, Any]:
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("timeout must be finite and positive")
    if type(chunk_samples) is not int or chunk_samples not in (320, 512, 1536):
        raise ValueError("chunk_samples must be 320, 512, or 1536")
    chunk_bytes = chunk_samples * 2
    summary: dict[str, Any] = {
        "samples": len(pcm) // 2,
        "chunk_samples": chunk_samples,
        "chunks": 0,
        "partials": 0,
        "finals": [],
    }
    turns: dict[str, tuple[int, bool]] = {}
    async with asyncio.timeout(timeout_seconds):
        async with connect(
            url,
            proxy=None,
            compression=None,
            max_queue=4,
            max_size=1024 * 1024,
            open_timeout=5,
            close_timeout=2,
        ) as socket:
            await socket.send(
                json.dumps(
                    {
                        "type": "start_session",
                        "protocol_version": 1,
                        "audio": {"sample_rate": 16000, "channels": 1, "encoding": "pcm_s16le"},
                    }
                )
            )
            started = json.loads(await socket.recv())
            if started.get("type") != "session_started" or not started.get("session_id"):
                raise RuntimeError(f"session did not initialize: {started}")
            session_id = summary["session_id"] = started["session_id"]
            if print_events:
                print(json.dumps(started), flush=True)

            # Pace by each real chunk's sample duration, preserving the short final PCM boundary.
            async def send_audio() -> None:
                for offset in range(0, len(pcm), chunk_bytes):
                    chunk = pcm[offset : offset + chunk_bytes]
                    await socket.send(chunk)
                    summary["chunks"] += 1
                    await asyncio.sleep(len(chunk) / 32000)
                await socket.send(json.dumps({"type": "end_session"}))

            # Require client-visible transcript sequencing and terminal ordering across all turns.
            async def read_events() -> None:
                async for raw in socket:
                    event = json.loads(raw)
                    if print_events:
                        print(json.dumps(event), flush=True)
                    if event.get("session_id") != session_id:
                        raise RuntimeError("gateway returned another session's event")
                    kind, identity = event.get("type"), event.get("utterance_id")
                    if kind == "error":
                        raise RuntimeError(
                            f"gateway error: {event.get('code')}: {event.get('message')}"
                        )
                    if kind == "speech_started":
                        if not identity or identity in turns:
                            raise RuntimeError("invalid repeated utterance start")
                        turns[identity] = (0, False)
                    elif kind in ("partial", "final"):
                        if identity not in turns:
                            raise RuntimeError("transcript for an unknown utterance")
                        sequence, terminal = turns[identity]
                        if terminal or event.get("result_sequence") != sequence:
                            raise RuntimeError("invalid transcript result sequence")
                        turns[identity] = (sequence + 1, kind == "final")
                        if kind == "partial":
                            summary["partials"] += 1
                        else:
                            summary["finals"].append(event["text"])
                    elif kind == "session_ended":
                        if not all(terminal for _, terminal in turns.values()):
                            raise RuntimeError("session ended before every utterance completed")
                        summary["session_ended"] = True
                        return
                raise RuntimeError("WebSocket closed before session_ended")

            async with asyncio.TaskGroup() as group:
                group.create_task(send_audio(), name="gateway-smoke-sender")
                group.create_task(read_events(), name="gateway-smoke-reader")
    return summary


# Expose a direct python -m command and installed entry point for manual end-to-end checks.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--url", default="ws://127.0.0.1:8000/v1/asr/stream")
    parser.add_argument("--timeout-seconds", type=float, default=90)
    parser.add_argument("--chunk-samples", type=int, choices=(320, 512, 1536), default=320)
    parser.add_argument("--expect-contains")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    try:
        result = asyncio.run(
            transcribe(
                read_wav(args.wav),
                args.url,
                timeout_seconds=args.timeout_seconds,
                chunk_samples=args.chunk_samples,
            )
        )
        if (
            args.expect_contains
            and args.expect_contains.casefold() not in " ".join(result["finals"]).casefold()
        ):
            raise ValueError("final transcripts did not contain the expected phrase")
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result), flush=True)
        return 0
    except Exception as exc:
        while isinstance(exc, ExceptionGroup):
            exc = exc.exceptions[0]
        print(f"gateway smoke failed: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
