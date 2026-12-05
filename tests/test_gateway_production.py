"""Exercise production composition over ASGI, native VAD threads and real worker gRPC.

Only native probability generation and membership are injected. Framing,
orchestration, scheduling, RPCs, transport, metrics and physical cleanup are real.
"""

import asyncio
import threading
import unittest
from contextlib import AsyncExitStack

import httpx
from asr_gateway.bootstrap import create_production_app
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.session import AudioFormat
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_gateway.ports.discovery import DiscoveryView
from gateway_pipeline_fakes import GatedFinalRecognizer, PipelineVadModel
from gateway_scheduler_fakes import QueueDiscovery
from gateway_utterance_fakes import eventually
from gateway_worker_fixture import WorkerFixture
from test_gateway_websocket import START, SocketHarness


class ProductionGatewayTests(unittest.IsolatedAsyncioTestCase):
    # Start actual worker application/server code; deterministic VAD still runs off the event loop.
    async def asyncSetUp(self) -> None:
        self.stack = AsyncExitStack()
        self.model = PipelineVadModel(asyncio.get_running_loop())
        self.discovery = QueueDiscovery()
        self.worker = await WorkerFixture(
            capacity=2, recognizer=GatedFinalRecognizer(), finalization_seconds=5
        ).start()
        self.settings = GatewaySettings(
            status_poll_ms=20, acceptance_timeout_ms=1000, allocation_timeout_ms=2000
        )
        self.app = None
        self.extra_workers = []
        self.addAsyncCleanup(self.cleanup)

    # Unblock test-controlled native calls before joining their actual physical cleanup owners.
    async def cleanup(self) -> None:
        self.model.gate.set()
        self.worker.fake.allow_open.set()
        self.worker.fake.allow_tail.set()
        self.worker.fake.unblock.set()
        await self.stack.aclose()
        if self.app is not None:
            runtime = self.app.state.runtime
            self.assertEqual((runtime.budget.used_bytes, runtime.budget.account_count), (0, 0))
            self.assertEqual(
                (runtime.channels.channel_count, runtime.allocator.pending_jobs), (0, 0)
            )
            self.assertIsNone(runtime.vad)
            self.assertEqual(self.model.close_count, 1)
        await self.worker.aclose()
        for worker in self.extra_workers:
            await worker.aclose()

    # Queue current membership only after the native/resource owners are acquired.
    async def start(self, **overrides):
        settings = self.settings.model_copy(update=overrides) if overrides else self.settings
        self.app = create_production_app(
            settings, native_vad_factory=self.model.load, discovery=self.discovery
        )
        await self.stack.enter_async_context(self.app.router.lifespan_context(self.app))
        self.discovery.queue.put_nowait(DiscoveryView((self.worker.endpoint,), 10, True))
        await eventually(lambda: self.app.state.lifecycle.status().ready)
        self.assertNotEqual(self.model.factory_thread, threading.get_ident())
        return self.app

    # Use the actual ASGI route's receiver/writer state machines and validate the session handshake.
    async def connect(self):
        socket = await self.stack.enter_async_context(SocketHarness(self.app))
        socket.send(START)
        started = await socket.next()
        self.assertEqual(started["type"], "session_started")
        return socket

    # End input and collect all terminal outcomes before the normal WebSocket close.
    async def end(self, socket):
        socket.send({"type": "end_session"})
        events = []
        while (event := await socket.next())["type"] != "websocket.close":
            events.append(event)
        self.assertEqual(event["code"], 1000)
        self.assertEqual(events[-1]["type"], "session_ended")
        await eventually(lambda: self.app.state.sessions.session_count == 0)
        return events

    # Boundary/tail samples survive framing and worker repacketization without VAD padding.
    async def test_full_flow_preserves_real_tail_and_final(self) -> None:
        await self.start()
        socket = await self.connect()
        pcm = b"ab" * 528
        socket.send(pcm[:640])
        socket.send(pcm[640:])
        events = await self.end(socket)
        self.assertEqual(
            [event["type"] for event in events],
            ["speech_started", "speech_ended", "partial", "final", "session_ended"],
        )
        self.assertEqual(b"".join(self.worker.fake.audio), pcm)
        self.assertEqual(
            [event["text"] for event in events if event["type"] == "final"], ["hello world"]
        )
        self.assertEqual(self.app.state.runtime.budget.used_bytes, 0)

    # Continuous silence is valid input and holds no worker native stream or inference capacity.
    async def test_silence_and_idle_release(self) -> None:
        self.model.default = 0.1
        await self.start()
        socket = await self.connect()
        socket.send(b"\0\0" * 320)
        events = await self.end(socket)
        self.assertEqual([event["type"] for event in events], ["session_ended"])
        self.assertFalse(self.worker.fake.opening.is_set())

    # Readiness loss prevents new session admission while an accepted healthy call still completes.
    async def test_registry_loss_preserves_existing_utterance(self) -> None:
        await self.start()
        socket = await self.connect()
        socket.send(b"ab" * 512)
        await eventually(lambda: bool(self.worker.fake.audio))
        self.discovery.queue.put_nowait(DiscoveryView((self.worker.endpoint,), 10, False, "lost"))
        await eventually(lambda: not self.app.state.lifecycle.status().ready)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test", trust_env=False
        ) as client:
            self.assertEqual((await client.get("/health/live")).status_code, 200)
            self.assertEqual((await client.get("/health/ready")).status_code, 503)
        events = await self.end(socket)
        self.assertTrue(any(event["type"] == "final" for event in events))

    # A background VAD failure reaches the socket supervisor even while no more input arrives.
    async def test_native_vad_failure_closes_session(self) -> None:
        await self.start()
        socket = await self.connect()
        self.model.fail = True
        socket.send(b"ab" * 512)
        error = await socket.next()
        self.assertEqual(
            (error["type"], error["scope"], error["code"]), ("error", "session", "INTERNAL")
        )
        self.assertEqual((await socket.next())["code"], 1011)
        await eventually(lambda: self.app.state.sessions.session_count == 0)

    # Cancellation during native inference retains PCM/session ownership until the thread returns.
    async def test_disconnect_retains_running_native_state(self) -> None:
        await self.start()
        socket = await self.connect()
        self.model.gate.clear()
        socket.send(b"ab" * 512)
        await self.model.entered.wait()
        socket.input.put_nowait({"type": "websocket.disconnect", "code": 1000})
        await eventually(lambda: bool(self.app.state.sessions._releases))
        self.assertEqual(self.app.state.sessions.session_count, 1)
        self.assertGreater(self.app.state.runtime.budget.used_bytes, 0)
        self.model.gate.set()
        await eventually(lambda: self.app.state.sessions.session_count == 0)

    # Metrics expose current resources and bounded outcomes without putting identifiers in labels.
    async def test_metrics_and_local_status_freshness(self) -> None:
        await self.start()
        socket = await self.connect()
        socket.send(b"ab" * 512)
        await self.end(socket)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://test", trust_env=False
        ) as client:
            response = await client.get("/metrics")
            self.assertEqual(response.status_code, 200)
            self.assertIn('asr_gateway_utterances_total{outcome="final"} 1', response.text)
            self.assertIn("asr_gateway_audio_pending_bytes 0", response.text)
            self.assertNotIn("session_id=", response.text)
            self.assertNotIn("utterance_id=", response.text)
        directory = self.app.state.runtime.directory
        original = directory.clock
        directory.clock = lambda: original() + 10
        try:
            self.assertFalse(self.app.state.lifecycle.status().ready)
        finally:
            directory.clock = original

    # New initializing clients count toward the same finite ceiling as established sessions.
    async def test_session_ceiling(self) -> None:
        await self.start(max_sessions=1)
        await self.connect()
        other = await self.stack.enter_async_context(SocketHarness(self.app))
        self.assertEqual((await other.next())["code"], "RESOURCE_EXHAUSTED")

    # Process drain seals accepted input and waits for terminal events before cleanup.
    async def test_process_shutdown_drains_open_session(self) -> None:
        await self.start()
        socket = await self.connect()
        socket.send(b"ab" * 512)
        await eventually(lambda: bool(self.worker.fake.audio))
        drain = asyncio.create_task(self.app.state.sessions.shutdown())
        events = []
        while (event := await socket.next())["type"] != "websocket.close":
            events.append(event)
        await drain
        self.assertEqual([event["type"] for event in events][-2:], ["final", "session_ended"])
        self.assertEqual(self.app.state.sessions.connection_count, 0)

    # A grace timeout cancels clients but cannot destroy a running native VAD frame/model.
    async def test_forced_shutdown_retains_native_owner(self) -> None:
        await self.start(shutdown_grace_seconds=0.03)
        socket = await self.connect()
        self.model.gate.clear()
        socket.send(b"ab" * 512)
        await self.model.entered.wait()
        shutdown = asyncio.create_task(self.app.state.sessions.shutdown())
        await eventually(lambda: self.app.state.metrics._counters["shutdown"]["forced"] == 1)
        self.assertFalse(shutdown.done())
        self.assertEqual(self.model.close_count, 0)
        self.assertGreater(self.app.state.runtime.budget.used_bytes, 0)
        self.model.gate.set()
        await shutdown
        self.assertEqual(self.app.state.sessions.connection_count, 0)

    # Gateway/global PCM ceilings fail explicitly while an in-flight frame keeps its own charge.
    async def test_audio_overflow_with_slow_native_vad(self) -> None:
        await self.start()
        socket = await self.connect()
        self.model.gate.clear()
        socket.send(b"ab" * 512)
        await self.model.entered.wait()
        for _ in range(52):
            socket.send(b"cd" * 320)
        error = await socket.next()
        self.assertEqual((error["type"], error["code"]), ("error", "RESOURCE_EXHAUSTED"))
        self.assertEqual((await socket.next())["type"], "websocket.close")
        self.assertGreater(self.app.state.runtime.budget.used_bytes, 0)
        self.assertLessEqual(self.app.state.runtime.budget.used_bytes, 32000)
        self.model.gate.set()
        await eventually(lambda: self.app.state.sessions.connection_count == 0)

    # A disconnect before acceptance never causes audio forwarding or a replay to another worker.
    async def test_disconnect_before_worker_acceptance(self) -> None:
        await self.start()
        self.worker.fake.allow_open.clear()
        socket = await self.connect()
        socket.send(b"ab" * 512)
        await eventually(self.worker.fake.opening.is_set)
        socket.input.put_nowait({"type": "websocket.disconnect", "code": 1000})
        await eventually(lambda: self.app.state.sessions.session_count == 0)
        self.assertEqual(self.worker.fake.audio, [])
        self.worker.fake.allow_open.set()
        async with asyncio.timeout(2):
            while (
                await self.app.state.runtime.client.get_status(self.worker.endpoint, 1)
            ).occupied_slots:
                await asyncio.sleep(0.001)

    # Midstream worker failure stays utterance-scoped; the client can still end normally.
    async def test_worker_failure_isolated_from_session(self) -> None:
        await self.start()
        self.worker.fake.fail_decode = True
        socket = await self.connect()
        socket.send(b"ab" * 512)
        events = await self.end(socket)
        errors = [event for event in events if event["type"] == "error"]
        self.assertEqual(
            [(event["scope"], event["code"]) for event in errors], [("utterance", "INTERNAL")]
        )
        self.assertFalse(any(event["type"] == "final" for event in events))

    # The model and membership remain process-wide while clients own separate native/session state.
    async def test_two_clients_are_isolated(self) -> None:
        await self.start()
        first, second = await self.connect(), await self.connect()
        first.send(b"ab" * 512)
        second.send(b"cd" * 512)
        first.send({"type": "end_session"})
        second.send({"type": "end_session"})

        # Collect independent socket streams without serializing their recognition progress.
        async def collect(socket):
            output = []
            while (event := await socket.next())["type"] != "websocket.close":
                output.append(event)
            return output

        a, b = await asyncio.gather(collect(first), collect(second))
        self.assertEqual(sum(event["type"] == "final" for event in a + b), 2)
        self.assertNotEqual(a[0]["session_id"], b[0]["session_id"])
        self.assertEqual(sum(len(pcm) for pcm in self.worker.fake.audio), 2048)

    # Two finalizers overlap; a third onset is rejected before native stream creation.
    async def test_two_workers_overlap_and_third_onset_overload(self) -> None:
        self.model.probabilities = [0.9, 0.1] * 3
        self.model.default = 0.1
        second = await WorkerFixture(
            1, recognizer=GatedFinalRecognizer(), finalization_seconds=5
        ).start()
        self.extra_workers.append(second)
        await self.start(endpoint_silence_ms=32, finalization_seconds=5)
        endpoint = WorkerEndpoint("second-g8-worker", second.endpoint.address)
        self.discovery.queue.put_nowait(DiscoveryView((self.worker.endpoint, endpoint), 11, True))
        await eventually(lambda: len(self.app.state.runtime.directory.eligible()) == 2)
        self.worker.fake.allow_tail.clear()
        second.fake.allow_tail.clear()
        socket = await self.connect()
        for index in range(6):
            socket.send((b"ab" if index < 2 else b"cd") * 512)
            await eventually(lambda: self.model.frames >= index + 1)
            if index == 1:
                await eventually(self.worker.fake.tail_started.is_set)
            elif index == 3:
                await eventually(second.fake.tail_started.is_set)
        self.assertEqual(
            sum(name == "open" for name, _ in self.worker.fake.calls + second.fake.calls), 2
        )
        self.worker.fake.allow_tail.set()
        second.fake.allow_tail.set()
        events = await self.end(socket)
        self.assertEqual(sum(event["type"] == "final" for event in events), 2, events)
        self.assertEqual(
            [event["code"] for event in events if event["type"] == "error"], ["RESOURCE_EXHAUSTED"]
        )

    # A cached/full pool rejects the turn explicitly while keeping the WebSocket session usable.
    async def test_all_workers_full_is_utterance_scoped(self) -> None:
        await self.start()
        socket = await self.connect()
        held = []
        try:
            for identity in ("held-a", "held-b"):
                call = await self.app.state.runtime.client.allocate(
                    self.worker.endpoint, identity, AudioFormat(), 5
                )
                await anext(call.events())
                held.append(call)
            await eventually(lambda: not self.app.state.lifecycle.status().ready)
            socket.send(b"ab" * 512)
            events = await self.end(socket)
            errors = [event for event in events if event["type"] == "error"]
            self.assertEqual(errors[0]["scope"], "utterance")
            self.assertEqual(errors[0]["code"], "UNAVAILABLE")
            self.assertEqual(self.worker.fake.audio, [])
        finally:
            for call in held:
                call.cancel()

    # Native VAD job exhaustion fails only the affected session; running ownership stays bounded.
    async def test_vad_submission_ceiling_is_process_wide(self) -> None:
        await self.start(max_vad_jobs=1)
        first, second = await self.connect(), await self.connect()
        self.model.gate.clear()
        first.send(b"ab" * 512)
        await self.model.entered.wait()
        second.send(b"cd" * 512)
        error = await second.next()
        self.assertEqual((error["scope"], error["code"]), ("session", "RESOURCE_EXHAUSTED"))
        self.assertEqual(self.app.state.runtime.vad.outstanding_jobs, 1)
        self.model.gate.set()
        events = await self.end(first)
        self.assertTrue(any(event["type"] == "final" for event in events))

    # A blocked output writer times out independently and releases its global serialized backlog.
    async def test_slow_client_does_not_block_another_session(self) -> None:
        await self.start(websocket_write_seconds=0.03)
        slow = await self.stack.enter_async_context(SocketHarness(self.app, block_sends=True))
        slow.send(START)
        self.assertEqual((await slow.next())["type"], "websocket.close")
        await eventually(lambda: self.app.state.sessions.session_count == 0)
        self.assertEqual(self.app.state.metrics.outbound_bytes, 0)
        normal = await self.connect()
        normal.send(b"ab" * 512)
        self.assertTrue(any(event["type"] == "final" for event in await self.end(normal)))
