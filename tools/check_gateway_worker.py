"""Send a paced WAV through the G6 adapter to an already-running real worker.

This diagnostic uses an explicit endpoint, with no production scheduler or
gateway WebSocket startup. It waits for acceptance, reads concurrently, requires
final plus OK, polls eventual cleanup and verifies shared-channel reuse.
"""

import argparse
import asyncio
import json
import logging
import wave
from pathlib import Path
from uuid import uuid4

from asr_gateway.config import load_settings
from asr_gateway.domain.errors import WorkerFailure
from asr_gateway.domain.session import AudioFormat
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_gateway.infrastructure.worker.channels import WorkerChannelPool
from asr_gateway.infrastructure.worker.grpc_client import GrpcWorkerClient
from asr_gateway.main import JsonFormatter


# Validate local source audio before opening any channel or reserving a native stream.
def read_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as source:
        if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16000, 1, 2):
            raise ValueError("expected mono 16 kHz PCM16 WAV")
        pcm = source.readframes(source.getnframes())
    if not pcm:
        raise ValueError("WAV contains no real audio")
    return pcm


# Isolate the gateway-to-worker boundary with real transport and real model inference.
async def check_worker(
    pcm: bytes, endpoint: WorkerEndpoint, timeout: float, max_channels: int
) -> dict[str, str | int]:
    pool = WorkerChannelPool(max_channels)
    client = GrpcWorkerClient(pool)
    call = None
    reader = None
    result_sequence = partials = 0
    final: str | None = None
    try:
        initial = await client.get_status(endpoint, 2)
        if initial.occupied_slots:
            raise ValueError("use an idle diagnostic worker to verify cleanup to zero")
        call = await client.allocate(endpoint, f"g6-{uuid4().hex}", AudioFormat(), timeout)
        events = call.events()
        accepted = await asyncio.wait_for(anext(events), 2)
        if accepted.kind != "accepted":
            raise RuntimeError("worker did not accept the utterance")
        print(json.dumps({"type": "accepted", "utterance_id": accepted.utterance_id}), flush=True)

        # Stream partials immediately, but retain candidate final until successful iterator EOF.
        async def read_results() -> None:
            nonlocal final, partials, result_sequence
            async for event in events:
                if event.kind == "partial":
                    print(
                        json.dumps(
                            {
                                "type": "partial",
                                "result_sequence": result_sequence,
                                "text": event.text,
                            }
                        ),
                        flush=True,
                    )
                    result_sequence += 1
                    partials += 1
                elif event.kind == "final":
                    final = event.text
            if final is None:
                raise RuntimeError("worker did not return final plus OK")
            print(
                json.dumps(
                    {
                        "type": "final",
                        "result_sequence": result_sequence,
                        "text": final,
                        "grpc_status": "OK",
                    }
                ),
                flush=True,
            )

        reader = asyncio.create_task(read_results(), name="gateway-worker-smoke-reader")
        chunks = 0
        for offset in range(0, len(pcm), 640):
            chunk = pcm[offset : offset + 640]
            await call.send_audio(chunks, chunk)
            chunks += 1
            await asyncio.sleep(len(chunk) / 32000)
        await call.finish(chunks)
        await reader
        async with asyncio.timeout(3):
            while (await client.get_status(endpoint, 1)).occupied_slots:
                await asyncio.sleep(0.01)
        if pool.channel_count != 1:
            raise RuntimeError("status and utterance RPC did not reuse one channel")
        return {
            "samples": len(pcm) // 2,
            "chunks": chunks,
            "partials": partials,
            "final": final or "",
            "grpc_status": "OK",
            "occupied_slots_after": 0,
            "reused_channels": pool.channel_count,
        }
    finally:
        if call is not None:
            call.cancel()
        if reader is not None:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
        await pool.aclose()


# Expose an explicit local diagnostic command; production dependency composition remains separate.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--address", default="127.0.0.1:50051")
    parser.add_argument("--instance-id", default="manual-worker")
    parser.add_argument("--timeout-seconds", type=float, default=90)
    parser.add_argument("--expect-contains")
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING"), default="INFO")
    args = parser.parse_args()
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=args.log_level, handlers=[handler], force=True)
    try:
        endpoint = WorkerEndpoint(args.instance_id, args.address)
        pcm = read_wav(args.wav)
        settings = load_settings()
        result = asyncio.run(
            check_worker(pcm, endpoint, args.timeout_seconds, settings.max_worker_channels)
        )
        if (
            args.expect_contains
            and args.expect_contains.casefold() not in str(result["final"]).casefold()
        ):
            raise ValueError("final transcript did not contain the expected text")
        print(json.dumps(result), flush=True)
        return 0
    except (ValueError, OSError, RuntimeError, WorkerFailure, TimeoutError) as exc:
        logging.getLogger(__name__).error("gateway worker check failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
