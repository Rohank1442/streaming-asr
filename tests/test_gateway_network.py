"""Run public WebSocket smoke and real server drain, optionally with native Silero/Sherpa."""

import asyncio
import json
import os
import platform
import unittest
from importlib.metadata import version
from pathlib import Path

import httpx
from asr_gateway.smoke import read_wav, transcribe
from gateway_network_fixture import NetworkGateway
from gateway_utterance_fakes import eventually
from test_gateway_websocket import START
from websockets.asyncio.client import connect


class GatewayNetworkTests(unittest.IsolatedAsyncioTestCase):
    # Defer listener/model acquisition until each test selects fake or real native adapters.
    async def asyncSetUp(self) -> None:
        self.gateway = None

    # Assert physical resource baselines only after the actual Uvicorn lifespan finishes.
    async def asyncTearDown(self) -> None:
        if self.gateway is not None:
            await self.gateway.aclose()
            runtime = self.gateway.app.state.runtime
            self.assertEqual((runtime.channels.channel_count, runtime.budget.used_bytes), (0, 0))
            self.assertEqual(runtime.allocator.pending_jobs, 0)
            self.assertIsNone(runtime.vad)

    # Validate public client ordering, exact PCM, native thread composition and metrics over TCP.
    async def test_websocket_smoke_and_metrics(self) -> None:
        self.gateway = await NetworkGateway().start()
        pcm = b"ab" * 1280
        result = await transcribe(pcm, self.gateway.url, print_events=False)
        self.assertEqual((result["chunks"], result["finals"]), (4, ["hello world"]))
        self.assertTrue(result["session_ended"])
        self.assertEqual(b"".join(self.gateway.worker.fake.audio), pcm)
        await eventually(lambda: self.gateway.app.state.sessions.connection_count == 0)
        async with httpx.AsyncClient(trust_env=False) as client:
            body = (await client.get(f"http://127.0.0.1:{self.gateway.port}/metrics")).text
        self.assertIn("asr_gateway_audio_pending_bytes 0", body)
        self.assertIn("asr_gateway_worker_write_seconds_count 4", body)

    async def test_smoke_32ms_chunks_preserve_exact_tail_over_network(self) -> None:
        self.gateway = await NetworkGateway().start()
        pcm = b"ab" * 1151
        result = await transcribe(pcm, self.gateway.url, print_events=False, chunk_samples=512)
        self.assertEqual(
            (result["chunks"], result["samples"], result["chunk_samples"]), (3, 1151, 512)
        )
        self.assertTrue(result["session_ended"])
        self.assertEqual(b"".join(self.gateway.worker.fake.audio), pcm)

    async def test_smoke_96ms_chunks_preserve_exact_pcm_and_tail_over_network(self) -> None:
        self.gateway = await NetworkGateway().start()
        pcm = b"ab" * 512 + b"cd" * 512 + b"ef" * 512 + b"gh" * 127
        result = await transcribe(pcm, self.gateway.url, print_events=False, chunk_samples=1536)
        self.assertEqual(
            (result["chunks"], result["samples"], result["chunk_samples"]), (2, 1663, 1536)
        )
        self.assertTrue(result["session_ended"])
        self.assertEqual(b"".join(self.gateway.worker.fake.audio), pcm)

    # The server's shutdown hook keeps sockets writable until final/session_ended are delivered.
    async def test_server_shutdown_keeps_socket_for_final(self) -> None:
        self.gateway = await NetworkGateway().start()
        async with connect(self.gateway.url, proxy=None) as socket:
            await socket.send(json.dumps(START))
            self.assertEqual(json.loads(await socket.recv())["type"], "session_started")
            await socket.send(b"ab" * 512)
            await eventually(lambda: bool(self.gateway.worker.fake.audio))
            self.gateway.server.should_exit = True
            events = [json.loads(raw) async for raw in socket]
        await self.gateway.server_task
        self.assertEqual([event["type"] for event in events][-2:], ["final", "session_ended"])

    # Full native ASR/VAD is opt-in and records serving correctness separately from model accuracy.
    @unittest.skipUnless(
        os.getenv("ASR_TEST_SILERO_MODEL") and os.getenv("ASR_TEST_WORKER_MODEL"),
        "set ASR_TEST_SILERO_MODEL and ASR_TEST_WORKER_MODEL",
    )
    async def test_real_native_wav(self) -> None:
        model = Path(os.environ["ASR_TEST_WORKER_MODEL"])
        self.gateway = await NetworkGateway(
            vad_model=Path(os.environ["ASR_TEST_SILERO_MODEL"]), asr_model=model
        ).start()
        result = await transcribe(
            read_wav(model / "test_wavs" / "0.wav"), self.gateway.url, print_events=False
        )
        self.assertIn("yellow lamps", " ".join(result["finals"]).casefold())
        self.assertTrue(result["session_ended"])
        async with asyncio.timeout(3):
            while (
                await self.gateway.app.state.runtime.client.get_status(
                    self.gateway.worker.endpoint, 1
                )
            ).occupied_slots:
                await asyncio.sleep(0.01)
        result["environment"] = {
            "os": platform.platform(),
            "python": platform.python_version(),
            **{
                name: version(name)
                for name in ("sherpa-onnx", "onnxruntime", "grpcio", "protobuf", "numpy")
            },
        }
        result["registry"] = "simulated etcd JSON gateway over real HTTP"
        result["configuration"] = self.gateway.settings.model_dump(mode="json")
        result["occupied_slots_after"] = 0
        result["worker_process_separate"] = True
        result["gateway_url"] = self.gateway.url
        result["worker_address"] = self.gateway.worker.endpoint.address
        await self.gateway.aclose()
        runtime = self.gateway.app.state.runtime
        result["channels_after_shutdown"] = runtime.channels.channel_count
        result["audio_bytes_after_shutdown"] = runtime.budget.used_bytes
        result["allocation_jobs_after_shutdown"] = runtime.allocator.pending_jobs
        if report := os.getenv("ASR_TEST_GATEWAY_REPORT"):
            output = Path(report)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result), flush=True)
