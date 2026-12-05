"""Exercise the real ASGI route with deterministic session pipelines and socket I/O.

No model or worker is involved. Events coordinate blocked drains/sends and cleanup
so failures test ownership and ordering rather than arbitrary sleep durations.
"""

import asyncio
import json
import unittest
from contextlib import AsyncExitStack

from asr_gateway.application.lifecycle import DependencyReadiness
from asr_gateway.bootstrap import create_app
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.protocol import SessionError
from asr_gateway.domain.session import AudioFormat, Session
from asr_gateway.ports.session_pipeline import EventSink
from asr_gateway.transport.messages import parse_control
from asr_gateway.transport.outbound import OutboundWriter

START = {
    "type": "start_session",
    "protocol_version": 1,
    "audio": {"sample_rate": 16000, "channels": 1, "encoding": "pcm_s16le"},
}


class FakePipeline:
    def __init__(self, session: Session, emit: EventSink) -> None:
        self.session, self.emit = session, emit
        self.audio: list[bytes] = []
        self.closed = asyncio.Event()
        self.finish_entered = asyncio.Event()
        self.finish_gate = asyncio.Event()
        self.finish_gate.set()
        self.close_count = 0
        self.cancelled: set[str] = set()

    # This fake has no background producer; expose the same immediate logical-stop boundary.
    def abort(self) -> None:
        pass

    async def receive_audio(self, pcm: bytes) -> None:
        self.audio.append(pcm)

    async def wait_failure(self) -> None:
        await asyncio.Event().wait()

    async def cancel_utterance(self, utterance_id: str) -> bool:
        if utterance_id != "owned":
            return False
        if utterance_id not in self.cancelled:
            self.cancelled.add(utterance_id)
            self.emit(
                {
                    "type": "error",
                    "scope": "utterance",
                    "code": "CANCELLED",
                    "message": "cancelled",
                    "retryable": False,
                    "session_id": self.session.session_id,
                    "utterance_id": utterance_id,
                }
            )
        return True

    async def finish(self) -> None:
        self.finish_entered.set()
        await self.finish_gate.wait()

    async def aclose(self) -> None:
        self.close_count += 1
        self.closed.set()


class FakeFactory:
    def __init__(self) -> None:
        self.pipelines: list[FakePipeline] = []

    async def open(self, session: Session, emit: EventSink) -> FakePipeline:
        pipeline = FakePipeline(session, emit)
        self.pipelines.append(pipeline)
        return pipeline


class SocketHarness:
    def __init__(self, app, *, block_sends: bool = False) -> None:
        self.app = app
        self.block_sends = block_sends
        self.input: asyncio.Queue[dict] = asyncio.Queue()
        self.output: asyncio.Queue[dict] = asyncio.Queue()

    async def __aenter__(self):
        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "scheme": "ws",
            "path": "/v1/asr/stream",
            "raw_path": b"/v1/asr/stream",
            "query_string": b"",
            "headers": [],
            "root_path": "",
            "subprotocols": [],
            "server": ("test", 80),
            "client": ("client", 1234),
        }
        self.input.put_nowait({"type": "websocket.connect"})

        async def send(message):
            if self.block_sends and message["type"] == "websocket.send":
                await asyncio.Event().wait()
            await self.output.put(message)

        self.task = asyncio.create_task(self.app(scope, self.input.get, send))
        self.assert_accept = await self.next()
        assert self.assert_accept["type"] == "websocket.accept"
        return self

    async def __aexit__(self, *args):
        self.input.put_nowait({"type": "websocket.disconnect", "code": 1000})
        try:
            async with asyncio.timeout(2):
                await self.task
        except asyncio.CancelledError:
            if not self.task.cancelled() or asyncio.current_task().cancelling():
                raise
        finally:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

    def send(self, message) -> None:
        self.input.put_nowait(
            {
                "type": "websocket.receive",
                "bytes" if isinstance(message, bytes) else "text": message
                if isinstance(message, bytes)
                else json.dumps(message),
            }
        )

    async def next(self):
        async with asyncio.timeout(2):
            message = await self.output.get()
        return json.loads(message["text"]) if message["type"] == "websocket.send" else message


class GatewayWebSocketTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.stack = AsyncExitStack()
        self.addAsyncCleanup(self.stack.aclose)
        self.factory = FakeFactory()
        self.app = create_app(pipeline_factory=self.factory)
        await self.stack.enter_async_context(self.app.router.lifespan_context(self.app))
        self.app.state.lifecycle.update_dependencies(DependencyReadiness(True, True, 1))

    async def connect(self, app=None):
        return await self.stack.enter_async_context(SocketHarness(app or self.app))

    async def test_two_sessions_route_audio_independently_and_end_without_speech(self) -> None:
        first, second = await self.connect(), await self.connect()
        first.send(START)
        second.send(START)
        one, two = await first.next(), await second.next()
        self.assertNotEqual(one["session_id"], two["session_id"])
        first_pipeline = next(
            p for p in self.factory.pipelines if p.session.session_id == one["session_id"]
        )
        second_pipeline = next(
            p for p in self.factory.pipelines if p.session.session_id == two["session_id"]
        )
        first.send(b"\0" * 640)
        first.send({"type": "end_session"})
        self.assertEqual((await first.next())["type"], "session_ended")
        self.assertEqual((await first.next())["code"], 1000)
        async with asyncio.timeout(1):
            await first_pipeline.closed.wait()
        self.assertEqual(first_pipeline.audio, [b"\0" * 640])
        self.assertEqual(second_pipeline.audio, [])
        self.assertEqual(self.app.state.sessions.session_count, 1)

    async def test_protocol_order_and_pcm_failures(self) -> None:
        for message, initialize, code in [
            (b"\0\0", False, "FAILED_PRECONDITION"),
            ({"type": "end_session"}, False, "FAILED_PRECONDITION"),
            (START, True, "FAILED_PRECONDITION"),
            (b"x", True, "INVALID_ARGUMENT"),
            (b"", True, "INVALID_ARGUMENT"),
            (b"\0" * 3202, True, "RESOURCE_EXHAUSTED"),
            ({"type": "bogus"}, True, "INVALID_ARGUMENT"),
        ]:
            with self.subTest(code=code, message=repr(message)[:40]):
                async with SocketHarness(self.app) as socket:
                    if initialize:
                        socket.send(START)
                        await socket.next()
                    socket.send(message)
                    error = await socket.next()
                    self.assertEqual(
                        (error["type"], error["scope"], error["code"]), ("error", "session", code)
                    )
                    self.assertEqual("session_id" in error, initialize)
                    await socket.next()
        self.assertEqual(self.app.state.sessions.connection_count, 0)

    async def test_invalid_json_strict_format_and_duplicate_fields(self) -> None:
        for text in [
            "[1]",
            "{",
            '{"type":"end_session","type":"start_session"}',
            json.dumps({**START, "protocol_version": True}),
            json.dumps({**START, "audio": {**START["audio"], "channels": True}}),
            json.dumps({**START, "extra": 1}),
            json.dumps({"type": "cancel_utterance", "utterance_id": "\ud800"}),
        ]:
            with self.subTest(text=text), self.assertRaises(SessionError):
                parse_control(text, 4096)
        with self.assertRaises(SessionError):
            parse_control("x" * 4097, 4096)

    async def test_cancel_unknown_is_control_error_and_owned_cancellation_is_idempotent(
        self,
    ) -> None:
        socket = await self.connect()
        socket.send(START)
        await socket.next()
        socket.send({"type": "cancel_utterance", "utterance_id": "someone-elses"})
        self.assertEqual((await socket.next())["scope"], "control")
        socket.send({"type": "cancel_utterance", "utterance_id": "owned"})
        self.assertEqual((await socket.next())["code"], "CANCELLED")
        socket.send({"type": "cancel_utterance", "utterance_id": "owned"})
        socket.send({"type": "end_session"})
        self.assertEqual((await socket.next())["type"], "session_ended")

    async def test_disconnect_during_drain_cancels_and_cleans_up(self) -> None:
        async with SocketHarness(self.app) as socket:
            socket.send(START)
            await socket.next()
            pipeline = self.factory.pipelines[0]
            pipeline.finish_gate.clear()
            socket.send({"type": "end_session"})
            await pipeline.finish_entered.wait()
        self.assertTrue(pipeline.closed.is_set())
        self.assertEqual(pipeline.close_count, 1)
        self.assertEqual(self.app.state.sessions.connection_count, 0)

    async def test_audio_after_end_is_rejected_while_drain_is_pending(self) -> None:
        socket = await self.connect()
        socket.send(START)
        await socket.next()
        pipeline = self.factory.pipelines[0]
        pipeline.finish_gate.clear()
        socket.send({"type": "end_session"})
        await pipeline.finish_entered.wait()
        socket.send(b"\0\0")
        self.assertEqual((await socket.next())["code"], "FAILED_PRECONDITION")
        await socket.next()
        await pipeline.closed.wait()

    async def test_initialization_timeout_and_pending_connections_count_toward_capacity(
        self,
    ) -> None:
        settings = GatewaySettings(max_sessions=1, initialization_seconds=0.03)
        app = create_app(settings)
        async with app.router.lifespan_context(app):
            async with SocketHarness(app) as idle, SocketHarness(app) as rejected:
                self.assertEqual((await rejected.next())["code"], "RESOURCE_EXHAUSTED")
                self.assertEqual((await idle.next())["code"], "DEADLINE_EXCEEDED")
            self.assertEqual(app.state.sessions.connection_count, 0)

    async def test_default_gateway_does_not_accept_and_discard_audio(self) -> None:
        app = create_app()
        async with app.router.lifespan_context(app), SocketHarness(app) as socket:
            socket.send(START)
            error = await socket.next()
            self.assertEqual(error["code"], "UNAVAILABLE")
            self.assertNotIn("session_id", error)

    async def test_drain_timeout_is_error_instead_of_session_ended(self) -> None:
        app = create_app(
            GatewaySettings(shutdown_grace_seconds=0.03), pipeline_factory=self.factory
        )
        async with app.router.lifespan_context(app), SocketHarness(app) as socket:
            app.state.lifecycle.update_dependencies(DependencyReadiness(True, True, 1))
            socket.send(START)
            await socket.next()
            self.factory.pipelines[-1].finish_gate.clear()
            socket.send({"type": "end_session"})
            self.assertEqual((await socket.next())["code"], "DEADLINE_EXCEEDED")

    async def test_slow_socket_writer_aborts_reader_and_cleans_session(self) -> None:
        app = create_app(
            GatewaySettings(websocket_write_seconds=0.02), pipeline_factory=self.factory
        )
        async with app.router.lifespan_context(app), SocketHarness(app, block_sends=True) as socket:
            app.state.lifecycle.update_dependencies(DependencyReadiness(True, True, 1))
            socket.send(START)
            self.assertEqual((await socket.next())["type"], "websocket.close")
        self.assertEqual(self.factory.pipelines[-1].close_count, 1)
        self.assertEqual(app.state.sessions.connection_count, 0)

    async def test_pipeline_terminal_events_precede_session_ended(self) -> None:
        socket = await self.connect()
        socket.send(START)
        started = await socket.next()
        pipeline = self.factory.pipelines[-1]

        async def finish() -> None:
            pipeline.emit(
                {
                    "type": "final",
                    "session_id": started["session_id"],
                    "utterance_id": "u1",
                    "result_sequence": 0,
                    "text": "",
                }
            )

        pipeline.finish = finish
        socket.send({"type": "end_session"})
        final = await socket.next()
        self.assertEqual((final["type"], final["text"]), ("final", ""))
        self.assertEqual((await socket.next())["type"], "session_ended")

    async def test_output_overflow_fails_connection_and_releases_pipeline(self) -> None:
        app = create_app(GatewaySettings(max_outbound_messages=1), pipeline_factory=self.factory)
        async with app.router.lifespan_context(app), SocketHarness(app) as socket:
            app.state.lifecycle.update_dependencies(DependencyReadiness(True, True, 1))
            socket.send(START)
            await socket.next()
            pipeline = self.factory.pipelines[-1]

            async def overflow(pcm: bytes) -> None:
                pipeline.emit({"type": "partial", "text": "one"})
                pipeline.emit({"type": "partial", "text": "two"})

            pipeline.receive_audio = overflow
            socket.send(b"\0\0")
            while True:
                message = await socket.next()
                if message["type"] == "websocket.close":
                    self.assertEqual(message["code"], 1013)
                    break
        self.assertEqual(pipeline.close_count, 1)

    async def test_concurrent_cleanup_is_once_and_keeps_reservation_until_complete(self) -> None:
        manager = self.app.state.sessions
        identity = manager.reserve()
        managed = await manager.start(identity, AudioFormat(), lambda _: None)
        entered, gate = asyncio.Event(), asyncio.Event()
        original = managed.pipeline.aclose

        async def delayed() -> None:
            entered.set()
            await gate.wait()
            await original()

        managed.pipeline.aclose = delayed
        first = asyncio.create_task(manager.release(identity))
        await entered.wait()
        first.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await first
        self.assertEqual(manager.connection_count, 1)
        second = asyncio.create_task(manager.release(identity))
        gate.set()
        await second
        await manager.release(identity)
        self.assertEqual(managed.pipeline.close_count, 1)
        self.assertEqual(manager.connection_count, 0)


class GatewayOutboundTests(unittest.IsolatedAsyncioTestCase):
    async def test_inflight_output_counts_against_both_limits_and_cancellation_frees_it(
        self,
    ) -> None:
        entered, gate = asyncio.Event(), asyncio.Event()

        async def blocked(text: str) -> None:
            entered.set()
            await gate.wait()

        writer = OutboundWriter(blocked, 1, 100, 1)
        writer.publish({"text": "é"})
        task = asyncio.create_task(writer.run())
        await entered.wait()
        self.assertEqual(writer.pending_bytes, len('{"text":"é"}'.encode()))
        with self.assertRaises(SessionError):
            writer.publish({"text": "x"})
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.assertEqual((writer.pending_messages, writer.pending_bytes), (0, 0))
        with self.assertRaises(SessionError):
            writer.publish({"text": "late"})

    async def test_byte_limit_order_and_slow_send_deadline(self) -> None:
        sent: list[str] = []

        async def send(text: str) -> None:
            sent.append(text)

        writer = OutboundWriter(send, 4, 25, 1)
        writer.publish({"n": 1})
        writer.publish({"n": 2})
        with self.assertRaises(SessionError):
            writer.publish({"text": "too large"})
        task = asyncio.create_task(writer.run())
        await writer.flush()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.assertEqual(sent, ['{"n":1}', '{"n":2}'])

        async def stalled(text: str) -> None:
            await asyncio.Event().wait()

        slow = OutboundWriter(stalled, 4, 100, 0.02)
        slow.publish({"n": 1})
        with self.assertRaises(SessionError) as caught:
            await slow.run()
        self.assertEqual(caught.exception.code, "DEADLINE_EXCEEDED")
        self.assertEqual((slow.pending_messages, slow.pending_bytes), (0, 0))
