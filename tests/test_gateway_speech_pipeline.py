"""Compose G2-G5 over actual ASGI transport with explicit fake VAD/worker ports."""

import asyncio
import json
import unittest
from unittest.mock import patch

from asr_gateway.application.audio_buffer import AudioBudget
from asr_gateway.application.lifecycle import DependencyReadiness
from asr_gateway.application.speech_pipeline import SpeechPipelineFactory
from asr_gateway.bootstrap import create_app
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.protocol import SessionError
from asr_gateway.domain.session import Session
from asr_gateway.main import JsonFormatter
from gateway_utterance_fakes import FakeAllocator, ScriptedVadProvider, eventually
from test_gateway_websocket import START, SocketHarness


class GatewaySpeechPipelineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.settings = GatewaySettings()
        self.budget = AudioBudget(32000, 1024000)
        self.vad = ScriptedVadProvider([0.9] * 60)
        self.allocator = FakeAllocator()
        self.events = []
        self.pipelines = []
        self.addAsyncCleanup(self.cleanup)

    def factory(self, settings=None):
        return SpeechPipelineFactory(
            settings or self.settings, self.budget, self.vad, self.allocator
        )

    async def open(self, identity="s", settings=None, emit=None):
        pipeline = await self.factory(settings).open(Session(identity), emit or self.events.append)
        self.pipelines.append(pipeline)
        return pipeline

    async def cleanup(self) -> None:
        self.allocator.gate.set()
        for call in self.allocator.calls.values():
            call.write_gate.set()
        for native in self.vad.sessions.values():
            native.gate.set()
        for pipeline in self.pipelines:
            await pipeline.aclose()
        self.assertEqual((self.budget.used_bytes, self.budget.account_count), (0, 0))

    async def test_overflow_snapshot_preserves_backlog_before_recovery(self) -> None:
        pipeline = await self.open()
        # Do not yield to the consumer: build a deterministic input-side backlog.
        for _ in range(50):
            await pipeline.receive_audio(b"ab" * 320)
        with self.assertLogs("asr_gateway.application.speech_pipeline", level="WARNING") as logs:
            with self.assertRaises(SessionError):
                await pipeline.receive_audio(b"ab" * 320)
        record = next(r for r in logs.records if r.event == "gateway_audio_pressure")
        event = json.loads(JsonFormatter().format(record))
        self.assertEqual(event["retained_audio_bytes"], 32000)
        self.assertEqual(event["requested_audio_bytes"], 640)
        self.assertEqual(event["audio_pressure"]["awaiting_vad_assembly_samples"], 16000)
        self.assertEqual(event["audio_pressure"]["assembled_samples"], 0)
        self.assertEqual(event["audio_pressure"]["utterances"], [])

    async def test_input_and_vad_continue_while_allocation_is_pending(self) -> None:
        pipeline = await self.open()
        self.allocator.gate.clear()
        await pipeline.receive_audio(b"ab" * 512)
        await eventually(lambda: len(self.allocator.calls) == 1)
        for _ in range(3):
            await pipeline.receive_audio(b"cd" * 512)
        await eventually(lambda: self.vad.sessions["s"].frames == 4)
        call = next(iter(self.allocator.calls.values()))
        self.assertEqual(call.writes, [])
        self.allocator.gate.set()
        await pipeline.finish()
        self.assertEqual(b"".join(p for _, p in call.writes), b"ab" * 512 + b"cd" * 1536)
        self.assertEqual(
            [e["type"] for e in self.events], ["speech_started", "speech_ended", "final"]
        )

    async def test_worker_packet_cap_preserves_20ms_ingress_and_real_tail(self) -> None:
        pipeline = await self.open(settings=GatewaySettings(worker_packet_max_samples=512))
        first, second = b"ab" * 320, b"cd" * 320
        await pipeline.receive_audio(first)
        await pipeline.receive_audio(second)
        await eventually(lambda: len(self.allocator.calls) == 1)
        call = next(iter(self.allocator.calls.values()))
        # A complete 32 ms VAD frame is written without waiting for another client message.
        await eventually(lambda: len(call.writes) >= 1)
        pcm = first + second
        self.assertEqual(call.writes, [(0, pcm[:1024])])
        await pipeline.finish()
        self.assertEqual(call.writes, [(0, pcm[:1024]), (1, pcm[1024:])])
        self.assertEqual(call.finish_count, 2)
        self.assertEqual(
            [e["type"] for e in self.events], ["speech_started", "speech_ended", "final"]
        )

    async def test_96ms_ingress_retains_three_ordered_32ms_vad_frames_and_worker_packets(
        self,
    ) -> None:
        pipeline = await self.open(
            settings=GatewaySettings(client_chunk_samples=1536, worker_packet_max_samples=512)
        )
        frames = [bytes([i, i]) * 512 for i in (1, 2, 3)]
        tail = b"xy" * 127
        await pipeline.receive_audio(b"".join(frames))
        await eventually(lambda: self.vad.sessions["s"].frames == 3)
        await pipeline.receive_audio(tail)
        await pipeline.finish()
        call = next(iter(self.allocator.calls.values()))
        self.assertEqual(call.writes, list(enumerate([*frames, tail])))
        self.assertEqual(call.finish_count, 4)
        self.assertEqual(self.vad.sessions["s"].frames, 4)

    async def test_adaptive_cap_coalesces_backlog_and_sends_short_ready_frames(self) -> None:
        pipeline = await self.open(
            settings=GatewaySettings(
                client_chunk_samples=512,
                worker_packet_max_samples=1536,
            )
        )
        self.allocator.gate.clear()
        chunks = [bytes([n, n]) * 512 for n in range(1, 5)]
        for pcm in chunks:
            await pipeline.receive_audio(pcm)
        await eventually(lambda: self.vad.sessions["s"].frames == 4)
        call = next(iter(self.allocator.calls.values()))
        self.assertEqual(call.writes, [])
        self.allocator.gate.set()
        await eventually(lambda: len(call.writes) == 2)
        # Three queued VAD frames coalesce. The remaining single frame sends without waiting.
        self.assertEqual(call.writes, [(0, b"".join(chunks[:3])), (1, chunks[3])])
        tail = b"xy" * 127
        await pipeline.receive_audio(tail)
        await pipeline.finish()
        self.assertEqual(call.writes[-1], (2, tail))
        self.assertEqual(call.finish_count, 3)
        self.assertEqual(b"".join(p for _, p in call.writes), b"".join(chunks) + tail)
        self.assertEqual(
            [e["type"] for e in self.events], ["speech_started", "speech_ended", "final"]
        )

    async def test_adaptive_cap_cancellation_releases_queued_and_inflight_pcm(self) -> None:
        pipeline = await self.open(
            settings=GatewaySettings(
                client_chunk_samples=512,
                worker_packet_max_samples=1536,
            )
        )
        self.allocator.gate.clear()
        self.allocator.configure = lambda call: call.write_gate.clear()
        for _ in range(4):
            await pipeline.receive_audio(b"ab" * 512)
        await eventually(lambda: self.vad.sessions["s"].frames == 4)
        call = next(iter(self.allocator.calls.values()))
        self.allocator.gate.set()
        await asyncio.wait_for(call.write_entered.wait(), 2)
        self.assertEqual(call.writes, [])
        await pipeline.aclose()
        self.assertEqual(call.cancel_count, 1)
        self.assertEqual((self.budget.used_bytes, self.budget.account_count), (0, 0))
        self.assertIsNone(call.finish_count)

    async def test_websocket_real_tail_and_terminal_events_precede_session_ended(self) -> None:
        app = create_app(self.settings, pipeline_factory=self.factory())
        async with app.router.lifespan_context(app), SocketHarness(app) as socket:
            app.state.lifecycle.update_dependencies(DependencyReadiness(True, True, 1))
            socket.send(START)
            identity = (await socket.next())["session_id"]
            socket.send(b"ab" * 320)
            socket.send(b"cd" * 208)
            socket.send({"type": "end_session"})
            events = []
            while (message := await socket.next())["type"] != "websocket.close":
                events.append(message)
            self.assertEqual(message["code"], 1000)
            self.assertEqual(
                [e["type"] for e in events],
                ["speech_started", "speech_ended", "final", "session_ended"],
            )
            call = next(iter(self.allocator.calls.values()))
            self.assertEqual(b"".join(p for _, p in call.writes), b"ab" * 320 + b"cd" * 208)
            self.assertTrue(all(e["session_id"] == identity for e in events))
        self.assertTrue(self.vad.sessions[identity].closed)
        self.assertEqual(app.state.sessions.connection_count, 0)

    async def test_no_speech_end_session_does_not_allocate_a_worker(self) -> None:
        self.vad.values = [0.1] * 4
        pipeline = await self.open()
        await pipeline.receive_audio(b"\0" * 640)
        await pipeline.finish()
        await pipeline.finish()
        self.assertEqual((self.events, self.allocator.calls), ([], {}))

    async def test_two_pipeline_sessions_have_independent_utterances_and_pcm(self) -> None:
        first, second = await self.open("a"), await self.open("b")
        await first.receive_audio(b"ab" * 512)
        await second.receive_audio(b"cd" * 512)
        await asyncio.gather(first.finish(), second.finish())
        by_id = {
            e["utterance_id"]: e["session_id"] for e in self.events if e["type"] == "speech_started"
        }
        self.assertEqual(set(by_id.values()), {"a", "b"})
        for identity, call in self.allocator.calls.items():
            expected = (b"ab" if by_id[identity] == "a" else b"cd") * 512
            self.assertEqual(b"".join(p for _, p in call.writes), expected)

    async def test_native_failure_reaches_socket_without_waiting_for_more_input(self) -> None:
        def fail(native):
            native.error = RuntimeError("VAD failed")

        self.vad.configure = fail
        app = create_app(self.settings, pipeline_factory=self.factory())
        async with app.router.lifespan_context(app), SocketHarness(app) as socket:
            app.state.lifecycle.update_dependencies(DependencyReadiness(True, True, 1))
            socket.send(START)
            identity = (await socket.next())["session_id"]
            socket.send(b"ab" * 512)
            self.assertEqual((await socket.next())["code"], "INTERNAL")
            self.assertEqual((await socket.next())["code"], 1011)
        self.assertTrue(self.vad.sessions[identity].closed)

    async def test_output_failure_is_supervised_and_stops_new_allocations(self) -> None:
        def broken(event):
            raise SessionError("RESOURCE_EXHAUSTED", "writer full")

        pipeline = await self.open(emit=broken)
        await pipeline.receive_audio(b"ab" * 512)
        with self.assertRaises(SessionError) as caught:
            async with asyncio.timeout(2):
                await pipeline.wait_failure()
        self.assertEqual(caught.exception.code, "RESOURCE_EXHAUSTED")
        self.assertEqual(self.allocator.calls, {})

    async def test_pcm_overflow_explicitly_fails_receiving_turn_before_retrying_input(self) -> None:
        pipeline = await self.open(settings=GatewaySettings(allocation_timeout_ms=10000))
        self.allocator.gate.clear()
        for index in range(30):
            await pipeline.receive_audio(b"ab" * 512)
            await eventually(lambda: self.vad.sessions["s"].frames == index + 1)
        self.assertEqual(self.budget.used_bytes, 30720)
        await pipeline.receive_audio(b"cd" * 1600)
        await eventually(lambda: pipeline.manager.owned_turns == 0)
        await pipeline.finish()
        self.assertEqual(
            [e["code"] for e in self.events if e["type"] == "error"], ["RESOURCE_EXHAUSTED"]
        )
        self.assertEqual(len([e for e in self.events if e["type"] == "speech_started"]), 1)
        self.assertEqual(len(self.allocator.calls), 1)

    async def test_unrecoverable_pending_pcm_overflow_is_a_session_error(self) -> None:
        pipeline = await self.open()
        self.vad.sessions["s"].gate.clear()
        await pipeline.receive_audio(b"ab" * 512)
        await self.vad.sessions["s"].entered.wait()
        for _ in range(9):
            await pipeline.receive_audio(b"cd" * 1600)
        with self.assertRaises(SessionError) as caught:
            await pipeline.receive_audio(b"ef" * 1600)
        self.assertEqual(caught.exception.code, "RESOURCE_EXHAUSTED")

    async def test_factory_failure_rolls_back_vad_and_audio_account(self) -> None:
        with patch(
            "asr_gateway.application.speech_pipeline.SpeechPipeline",
            side_effect=RuntimeError("construction failed"),
        ):
            with self.assertRaises(RuntimeError):
                await self.factory().open(Session("failed"), self.events.append)
        self.assertTrue(self.vad.sessions["failed"].closed)
        self.assertEqual(self.budget.account_count, 0)

    async def test_cancelled_cleanup_waiter_does_not_abandon_inflight_write(self) -> None:
        def block(call):
            call.write_gate.clear()
            call.ignore_write_cancel = True

        self.allocator.configure = block
        pipeline = await self.open()
        await pipeline.receive_audio(b"ab" * 512)
        await eventually(lambda: len(self.allocator.calls) == 1)
        call = next(iter(self.allocator.calls.values()))
        await call.write_entered.wait()
        await pipeline.cancel_utterance(call.identity)
        close = asyncio.create_task(pipeline.aclose())
        await asyncio.sleep(0)
        close.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await close
        self.assertGreater(self.budget.used_bytes, 0)
        call.write_gate.set()
        await pipeline.aclose()
        await pipeline.aclose()
        self.assertEqual(self.budget.used_bytes, 0)

    async def test_output_failure_during_cancellation_cannot_skip_io_cleanup(self) -> None:
        def broken(event):
            if event["type"] == "speech_ended":
                raise SessionError("RESOURCE_EXHAUSTED", "output full during cancellation")
            self.events.append(event)

        pipeline = await self.open(emit=broken)
        await pipeline.receive_audio(b"ab" * 512)
        await eventually(lambda: len(self.allocator.calls) == 1)
        identity = next(iter(self.allocator.calls))
        with self.assertRaises(SessionError):
            await pipeline.cancel_utterance(identity)
        await pipeline.aclose()
        self.assertEqual(self.budget.used_bytes, 0)

    async def test_websocket_disconnect_cancels_current_worker_and_native_state(self) -> None:
        app = create_app(self.settings, pipeline_factory=self.factory())
        async with app.router.lifespan_context(app):
            async with SocketHarness(app) as socket:
                app.state.lifecycle.update_dependencies(DependencyReadiness(True, True, 1))
                socket.send(START)
                session_id = (await socket.next())["session_id"]
                socket.send(b"ab" * 512)
                identity = (await socket.next())["utterance_id"]
                await eventually(lambda: identity in self.allocator.calls)
            self.assertEqual(self.allocator.calls[identity].cancel_count, 1)
            self.assertTrue(self.vad.sessions[session_id].closed)
            self.assertEqual(app.state.sessions.connection_count, 0)
