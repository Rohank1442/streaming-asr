"""Integrate G5 turn ownership with G6 and the unchanged real worker server."""

import asyncio
import unittest

from asr_gateway.application.audio_buffer import AudioBudget
from asr_gateway.application.audio_pipeline import AudioPipeline
from asr_gateway.application.utterance_manager import UtteranceManager
from asr_gateway.config import GatewaySettings
from asr_gateway.infrastructure.worker.channels import WorkerChannelPool
from asr_gateway.infrastructure.worker.grpc_client import GrpcWorkerClient
from gateway_utterance_fakes import eventually
from gateway_worker_fixture import InjectedEndpointAllocator, WorkerFixture


class GatewayRealWorkerFlowTests(unittest.IsolatedAsyncioTestCase):
    # Compose application ownership with an injected endpoint, not a fake worker transport.
    async def asyncSetUp(self) -> None:
        self.worker = await WorkerFixture().start()
        self.channels = WorkerChannelPool(1)
        self.client = GrpcWorkerClient(self.channels)
        self.budget = AudioBudget(32000, 1024000)
        self.audio = AudioPipeline(self.budget.open_session("session"))
        self.events, self.fatals = [], []
        self.manager = UtteranceManager(
            self.audio,
            GatewaySettings(allocation_timeout_ms=1000),
            InjectedEndpointAllocator(self.client, self.worker.endpoint),
            self.events.append,
            self.fatals.append,
        )

    # Local ownership and eventual native cleanup must both reach zero after every outcome.
    async def asyncTearDown(self) -> None:
        self.worker.fake.allow_open.set()
        self.worker.fake.unblock.set()
        await self.manager.aclose()
        self.audio.close()
        await self.channels.aclose()
        await self.worker.aclose()
        self.assertEqual((self.budget.used_bytes, self.budget.account_count), (0, 0))
        self.assertEqual(self.fatals, [])

    # Feed one already-classified real PCM frame to isolate the utterance/worker boundary.
    def speech(self, pcm: bytes) -> str:
        self.audio.push(pcm)
        frame = self.audio.pop_frame()
        try:
            self.manager.process(frame, 0.9)
        finally:
            frame.close()
        return self.events[-1]["utterance_id"]

    # Finish while allocation is still awaiting native creation, then verify exact PCM and final.
    async def test_finish_during_allocation_preserves_audio(self) -> None:
        self.worker.fake.allow_open.clear()
        pcm = b"ab" * 512
        self.speech(pcm)
        await eventually(self.worker.fake.opening.is_set)
        drain = asyncio.create_task(self.manager.finish())
        await eventually(lambda: self.manager.receiving is None)
        self.assertEqual(self.worker.fake.audio, [])
        self.worker.fake.allow_open.set()
        await drain
        self.assertEqual(b"".join(self.worker.fake.audio), pcm)
        finals = [event for event in self.events if event["type"] == "final"]
        self.assertEqual([event["text"] for event in finals], ["hello world"])
        self.assertEqual((await self.client.get_status(self.worker.endpoint, 1)).occupied_slots, 0)

    # Midstream cancellation emits one terminal error and waits for remote cleanup independently.
    async def test_cancel_turn(self) -> None:
        identity = self.speech(b"ab" * 512)
        await eventually(lambda: bool(self.worker.fake.audio))
        self.manager.cancel_utterance(identity)
        await self.manager.finish()
        errors = [event for event in self.events if event["type"] == "error"]
        self.assertEqual([event["code"] for event in errors], ["CANCELLED"])
        self.assertNotIn("final", [event["type"] for event in self.events])
        async with asyncio.timeout(2):
            while (await self.client.get_status(self.worker.endpoint, 1)).occupied_slots:
                await asyncio.sleep(0.001)
