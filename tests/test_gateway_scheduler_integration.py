"""Integrate G7 selection with unchanged worker servers and authoritative admission.

Fixtures use deterministic native recognizers and real loopback gRPC. Discovery
views are injected; the HTTP adapter and optional live etcd have separate tests.
"""

import asyncio
import importlib.util
import io
import json
import unittest
from base64 import b64encode
from contextlib import redirect_stdout
from pathlib import Path

from aiohttp import web
from asr_gateway.application.audio_buffer import AudioBudget
from asr_gateway.application.audio_pipeline import AudioPipeline
from asr_gateway.application.utterance_manager import UtteranceManager
from asr_gateway.application.worker_allocator import WorkerAllocator
from asr_gateway.application.worker_directory import WorkerDirectory
from asr_gateway.application.worker_monitor import WorkerMonitor
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.allocation_budget import AllocationBudget
from asr_gateway.domain.errors import WorkerFailure
from asr_gateway.domain.session import AudioFormat
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_gateway.infrastructure.worker.channels import WorkerChannelPool
from asr_gateway.infrastructure.worker.grpc_client import GrpcWorkerClient
from asr_gateway.ports.allocation import AcceptedUtterance
from asr_gateway.ports.discovery import DiscoveryView
from gateway_scheduler_fakes import QueueDiscovery
from gateway_utterance_fakes import eventually
from gateway_worker_fixture import WorkerFixture


class SchedulerIntegrationTests(unittest.IsolatedAsyncioTestCase):
    # Relax local integration timing only; default 100/200 ms policy is unit-tested separately.
    async def asyncSetUp(self) -> None:
        self.settings = GatewaySettings(acceptance_timeout_ms=500, allocation_timeout_ms=2000)
        self.clock = asyncio.get_running_loop().time
        self.workers = [await WorkerFixture(1).start(), await WorkerFixture(1).start()]
        self.endpoints = tuple(
            WorkerEndpoint(name, worker.endpoint.address)
            for name, worker in zip("ab", self.workers, strict=True)
        )
        self.pool = WorkerChannelPool(4)
        self.client = GrpcWorkerClient(self.pool)
        self.directory = WorkerDirectory(self.settings, self.clock, self.pool.retire)
        self.directory.apply(DiscoveryView(self.endpoints, 10, True))
        self.monitor = WorkerMonitor(self.directory, QueueDiscovery(), self.client, self.settings)
        for endpoint in self.endpoints:
            await self.monitor.poll(endpoint)
        self.allocator = WorkerAllocator(self.directory, self.client, self.settings)
        self.accepted = []

    # Cancel active application owners before joining worker native cleanup and executor shutdown.
    async def asyncTearDown(self) -> None:
        for accepted in self.accepted:
            accepted.call.cancel()
        await self.allocator.aclose()
        await self.monitor.aclose()
        await self.pool.aclose()
        for worker in self.workers:
            await worker.aclose()

    # Keep successful assignments for deterministic cleanup if an assertion interrupts the test.
    async def allocate(self, identity="turn"):
        accepted = await self.allocator.allocate(
            identity, AudioFormat(), budget=AllocationBudget.start(2), rpc_timeout_seconds=5
        )
        self.accepted.append(accepted)
        return accepted

    # Finalize a real accepted RPC and require iterator success plus exact final text.
    async def finish(self, accepted):
        await accepted.call.send_audio(0, b"ab" * 320)
        await accepted.call.finish(1)
        output = [event async for event in accepted.events]
        self.assertEqual((output[-1].kind, output[-1].text), ("final", "hello world"))

    # Stable round robin uses two distinct real workers and leaves both native capacities empty.
    async def test_two_worker_round_robin(self) -> None:
        first, second = await self.allocate("one"), await self.allocate("two")
        self.assertEqual((first.endpoint, second.endpoint), self.endpoints)
        await asyncio.gather(self.finish(first), self.finish(second))
        self.assertEqual(
            [(await self.client.get_status(ep, 1)).occupied_slots for ep in self.endpoints], [0, 0]
        )

    # Stale cached capacity may cause rejection; retry occurs only before any audio on that attempt.
    async def test_full_worker_rejects_then_retry_other(self) -> None:
        held = await self.client.allocate(self.endpoints[0], "held", AudioFormat(), 5)
        events = held.events()
        await anext(events)
        try:
            placed = await self.allocate()
            self.assertEqual(placed.endpoint, self.endpoints[1])
            self.assertEqual(self.workers[0].fake.audio, [])
            await self.finish(placed)
        finally:
            held.cancel()

    # Two gateways with stale free status cannot both obtain the worker's last physical slot.
    async def test_competing_gateways_rely_on_worker_admission(self) -> None:
        self.directory.apply(DiscoveryView(self.endpoints[:1], 11, True))
        other_pool = WorkerChannelPool(1)
        other_client = GrpcWorkerClient(other_pool)
        other_directory = WorkerDirectory(self.settings, self.clock, other_pool.retire)
        other_directory.apply(DiscoveryView(self.endpoints[:1], 11, True))
        other_monitor = WorkerMonitor(
            other_directory, QueueDiscovery(), other_client, self.settings
        )
        await other_monitor.poll(self.endpoints[0])
        other = WorkerAllocator(other_directory, other_client, self.settings)
        try:
            results = await asyncio.gather(
                self.allocate("gateway-one"),
                other.allocate(
                    "gateway-two",
                    AudioFormat(),
                    budget=AllocationBudget.start(2),
                    rpc_timeout_seconds=5,
                ),
                return_exceptions=True,
            )
            successes = [result for result in results if isinstance(result, AcceptedUtterance)]
            failures = [result for result in results if isinstance(result, WorkerFailure)]
            self.assertEqual((len(successes), len(failures)), (1, 1))
            self.assertEqual(failures[0].code, "RESOURCE_EXHAUSTED")
            self.assertEqual((await self.client.get_status(self.endpoints[0], 1)).occupied_slots, 1)
            successes[0].call.cancel()
            async with asyncio.timeout(2):
                while (await self.client.get_status(self.endpoints[0], 1)).occupied_slots:
                    await asyncio.sleep(0.001)
        finally:
            await other.aclose()
            await other_monitor.aclose()
            await other_pool.aclose()

    # Discovery uncertainty blocks new allocations while an already-accepted healthy RPC completes.
    async def test_registry_outage_preserves_healthy_rpc(self) -> None:
        placed = await self.allocate()
        self.directory.uncertain("registry_lost")
        with self.assertRaises(WorkerFailure) as error:
            await self.allocate("blocked")
        self.assertEqual(error.exception.code, "UNAVAILABLE")
        await self.finish(placed)

    # Authoritative removal retires its channel without interrupting the accepted utterance.
    async def test_membership_removal_retires_after_active_rpc(self) -> None:
        placed = await self.allocate()
        self.directory.apply(DiscoveryView(self.endpoints[1:], 11, True))
        self.assertEqual(self.pool.channel_count, 2)
        await self.finish(placed)
        await eventually(lambda: self.pool.channel_count == 1)

    # A native failure after handoff produces an utterance error and no alternate allocation.
    async def test_midstream_failure_does_not_retry(self) -> None:
        placed = await self.allocate()
        self.workers[0].fake.fail_decode = True
        await placed.call.send_audio(0, b"ab" * 320)
        with self.assertRaises(WorkerFailure) as error:
            await anext(placed.events)
        self.assertEqual(error.exception.code, "INTERNAL")
        self.assertFalse(self.workers[1].fake.opening.is_set())

    # G5 now obtains its accepted assignment from the real G7 allocator and preserves all PCM.
    async def test_g5_flow_through_real_allocator(self) -> None:
        budget = AudioBudget(32000, 1024000)
        audio = AudioPipeline(budget.open_session("session"))
        events, fatals = [], []
        manager = UtteranceManager(
            audio, self.settings, self.allocator, events.append, fatals.append
        )
        pcm = b"ab" * 512
        try:
            audio.push(pcm)
            frame = audio.pop_frame()
            try:
                manager.process(frame, 0.9)
            finally:
                frame.close()
            await manager.finish()
            self.assertEqual(
                [event["text"] for event in events if event["type"] == "final"], ["hello world"]
            )
            # A permitted pre-audio retry may select B; all PCM must stay on the selected worker.
            received = [b"".join(worker.fake.audio) for worker in self.workers]
            self.assertEqual(sorted(received, key=len), [b"", pcm])
            self.assertEqual(fatals, [])
        finally:
            await manager.aclose()
            audio.close()
        self.assertEqual((budget.used_bytes, budget.account_count), (0, 0))

    # A timed-out native creation retains its worker slot until safe cleanup, while retry uses B.
    async def test_retry_during_abandoned_native_creation(self) -> None:
        self.workers[0].fake.allow_open.clear()
        task = asyncio.create_task(self.allocate())
        await eventually(self.workers[0].fake.opening.is_set)
        placed = await task
        self.assertEqual(placed.endpoint, self.endpoints[1])
        self.assertEqual((await self.client.get_status(self.endpoints[0], 1)).occupied_slots, 1)
        self.assertEqual(self.workers[0].fake.audio, [])
        self.workers[0].fake.allow_open.set()
        async with asyncio.timeout(2):
            while (await self.client.get_status(self.endpoints[0], 1)).occupied_slots:
                await asyncio.sleep(0.001)
        self.assertEqual([name for name, _ in self.workers[0].fake.calls].count("close"), 1)
        await self.finish(placed)

    # Run the diagnostic through real HTTP streaming and gRPC, using a simulated etcd wire peer.
    async def test_scheduler_probe_over_http_and_grpc(self) -> None:
        stop = asyncio.Event()
        header = {"revision": "10", "cluster_id": "123"}
        records = [
            {
                "key": b64encode(f"/streaming-asr/v1/workers/{ep.instance_id}".encode()).decode(),
                "value": b64encode(
                    json.dumps({"instance_id": ep.instance_id, "address": ep.address}).encode()
                ).decode(),
                "mod_revision": "10",
            }
            for ep in self.endpoints
        ]

        # Serve an atomic range which refers to the real loopback worker addresses.
        async def range_request(request):
            return web.json_response({"header": header, "count": "2", "kvs": records})

        # Send a small creation frame immediately and keep watch ownership until client shutdown.
        async def watch_request(request):
            response = web.StreamResponse(headers={"Content-Type": "application/json"})
            await response.prepare(request)
            await response.write(
                json.dumps({"result": {"header": header, "created": True}}).encode() + b"\n"
            )
            await stop.wait()
            return response

        app = web.Application()
        app.router.add_post("/v3/kv/range", range_request)
        app.router.add_post("/v3/watch", watch_request)
        runner = web.AppRunner(app, shutdown_timeout=0.1)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        tool_path = Path(__file__).resolve().parents[1] / "tools" / "check_gateway_scheduler.py"
        spec = importlib.util.spec_from_file_location("g7_probe", tool_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        output = io.StringIO()
        try:
            settings = GatewaySettings(
                etcd_endpoint=f"http://127.0.0.1:{port}",
                status_poll_ms=20,
                acceptance_timeout_ms=500,
                allocation_timeout_ms=2000,
            )
            with redirect_stdout(output):
                await module.check_scheduler(settings, 4, 3)
        finally:
            stop.set()
            await runner.cleanup()
        events = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len([event for event in events if event["type"] == "accepted"]), 4)
        self.assertEqual(len([event for event in events if event["type"] == "cleanup"]), 4)
        self.assertEqual(events[-1], {"type": "closed", "channels": 0, "allocation_jobs": 0})
