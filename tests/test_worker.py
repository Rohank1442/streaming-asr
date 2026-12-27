"""Exercise the v1 RPC over a local channel with a deterministic recognizer."""

from __future__ import annotations

import asyncio
import socket
import tempfile
import unittest
import wave
from collections.abc import Sequence
from pathlib import Path
from threading import Event, get_ident

import grpc
import httpx
from asr_contracts.v1 import recognition_pb2 as pb
from asr_contracts.v1.rpc import recognition_rpc, worker_status_rpc
from asr_worker.bootstrap import make_server
from asr_worker.config import WorkerSettings
from asr_worker.domain.errors import WorkerFull
from asr_worker.domain.lifecycle import WorkerLifecycle
from asr_worker.inference_coordinator import InferenceCoordinator
from asr_worker.inference_executor import InferenceExecutor
from asr_worker.metrics import WorkerMetrics
from asr_worker.metrics_endpoint import serve_metrics
from asr_worker.recognition_session import RecognitionApplication
from asr_worker.recognizer import BatchRecognitionStream
from asr_worker.smoke import transcribe
from asr_worker.worker import InferenceWorker

PCM = b"\0\0" * 320


class FakeRecognizer:
    def __init__(self) -> None:
        self.closed = Event()
        self.opening = Event()
        self.allow_open = Event()
        self.allow_open.set()
        self.started = Event()
        self.unblock = Event()
        self.unblock.set()
        self.tail_started = Event()
        self.allow_tail = Event()
        self.allow_tail.set()
        self.fail_open = False
        self.fail_decode = False
        self.fail_close = False
        self.calls: list[tuple[str, int]] = []
        self.audio: list[bytes] = []
        self.partial_text = "hello"
        self.final_text = "hello world"

    def open_stream(self) -> FakeStream:
        self.record("open")
        self.opening.set()
        if not self.allow_open.wait(3):
            raise RuntimeError("test did not unblock stream creation")
        if self.fail_open:
            raise RuntimeError("native stream creation failed")
        return FakeStream(self)

    def record(self, operation: str) -> None:
        self.calls.append((operation, get_ident()))

    def decode_batch(self, streams: Sequence[BatchRecognitionStream]) -> None:
        self.record("decode")
        self.started.set()
        if not self.unblock.wait(3):
            raise RuntimeError("test did not unblock the fake recognizer")
        if self.fail_decode:
            raise TimeoutError("native recognizer failed")
        for stream in streams:
            if not isinstance(stream, FakeStream) or not stream.is_ready():
                raise AssertionError("batch contains an unready stream")
            if stream.input_finished:
                self.tail_started.set()
                if not self.allow_tail.wait(3):
                    raise RuntimeError("test did not unblock tail decoding")
            stream.decode()


class FakeStream:
    def __init__(self, owner: FakeRecognizer) -> None:
        self.owner = owner
        self.ready = False
        self.text = ""
        self.input_finished = False

    def feed_audio(self, pcm: bytes) -> None:
        if self.input_finished or self.ready:
            raise AssertionError("invalid feed to fake stream")
        self.owner.record("audio")
        self.owner.audio.append(pcm)
        self.ready = True

    def is_ready(self) -> bool:
        return self.ready

    def get_result(self) -> str:
        return self.text

    def decode(self) -> None:
        self.ready = False
        self.text = self.owner.final_text if self.input_finished else self.owner.partial_text

    def accept_audio(self, pcm: bytes) -> str:
        self.feed_audio(pcm)
        self.owner.decode_batch([self])
        return self.get_result()

    def finish_input(self) -> None:
        if self.input_finished or self.ready:
            raise AssertionError("invalid finish on fake stream")
        self.owner.record("finish")
        self.input_finished = True
        self.ready = True

    def finish(self) -> str:
        raise AssertionError("worker should schedule final decoding in batches")

    def close(self) -> None:
        self.owner.record("close")
        self.owner.closed.set()
        if self.owner.fail_close:
            raise RuntimeError("stream close failed")


def allocate(sample_rate: int = 16000) -> pb.RecognizeRequest:
    return pb.RecognizeRequest(
        allocate=pb.AllocateUtterance(
            utterance_id="test",
            audio_format=pb.AudioFormat(
                sample_rate_hz=sample_rate,
                channels=1,
                encoding=pb.AUDIO_ENCODING_PCM_S16LE,
            ),
        )
    )


def chunk(sequence: int = 0, pcm: bytes = PCM) -> pb.RecognizeRequest:
    return pb.RecognizeRequest(audio=pb.AudioChunk(sequence=sequence, pcm=pcm))


def finish(count: int = 1) -> pb.RecognizeRequest:
    return pb.RecognizeRequest(finish=pb.FinishUtterance(expected_chunk_count=count))


class WorkerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.fake = FakeRecognizer()
        self.executor = await self.enterAsyncContext(InferenceExecutor())
        self.lifecycle = WorkerLifecycle()
        settings = WorkerSettings(
            Path("."), inactivity_seconds=0.5, finalization_seconds=0.5, max_pending_audio_ms=60
        )
        self.metrics = WorkerMetrics()
        self.coordinator = InferenceCoordinator(
            self.fake, self.executor, settings.batch_policy, self.metrics
        )
        self.worker = InferenceWorker(self.coordinator, settings.capacity, self.lifecycle)
        self.application = RecognitionApplication(self.worker, settings, self.metrics)
        self.server = make_server(self.application, settings, self.metrics)
        port = self.server.add_insecure_port("127.0.0.1:0")
        self.target = f"127.0.0.1:{port}"
        await self.server.start()
        self.lifecycle.mark_ready()
        self.channel = grpc.aio.insecure_channel(self.target)
        self.rpc = recognition_rpc(self.channel)
        self.status_rpc = worker_status_rpc(self.channel)

    async def asyncTearDown(self) -> None:
        self.fake.allow_open.set()
        self.fake.unblock.set()
        self.fake.allow_tail.set()
        await self.channel.close()
        await self.server.stop(0)
        await self.worker.wait_for_cleanup()
        await self.coordinator.wait_for_idle()

    async def open_utterance(self) -> grpc.aio.StreamStreamCall:
        call = self.rpc(timeout=3)
        await call.write(allocate())
        self.assertTrue((await call.read()).HasField("accepted"))
        return call

    async def expect_allocation_error(
        self, code: grpc.StatusCode, request: pb.RecognizeRequest | None = None
    ) -> grpc.aio.AioRpcError:
        call = self.rpc(iter([request if request is not None else allocate()]), timeout=3)
        with self.assertRaises(grpc.aio.AioRpcError) as exc:
            await call.read()
        self.assertEqual(exc.exception.code(), code)
        return exc.exception

    async def status(self) -> pb.GetStatusResponse:
        return await self.status_rpc(pb.GetStatusRequest(), timeout=1)

    async def test_metrics_track_busy_decode_and_completed_recognition(self) -> None:
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            _, metrics_port = probe.getsockname()
        async with (
            serve_metrics(
                metrics_port,
                self.metrics,
                self.application.status,
                lambda: self.executor.active_since,
            ),
            httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{metrics_port}", timeout=1, trust_env=False
            ) as client,
        ):
            self.fake.unblock.clear()
            call = await self.open_utterance()
            await call.write(chunk())
            self.assertTrue(await asyncio.to_thread(self.fake.started.wait, 1))
            response = await client.get("/metrics")
            response.raise_for_status()
            self.assertIn("version=0.0.4", response.headers["content-type"])
            self.assertIn("asr_worker_occupied_slots 1\n", response.text)
            self.assertIn("asr_worker_active_batch_size 1\n", response.text)
            self.assertIn("asr_worker_batch_size_count 1\n", response.text)
            self.assertIn("asr_worker_batch_execution_seconds_count 0\n", response.text)

            self.fake.unblock.set()
            self.assertTrue((await call.read()).HasField("partial"))
            await call.write(finish())
            await call.done_writing()
            self.assertTrue((await call.read()).HasField("final"))
            self.assertIs(await call.read(), grpc.aio.EOF)
            await self.expect_allocation_error(grpc.StatusCode.INVALID_ARGUMENT, allocate(8000))
            response = await client.get("/metrics")
            response.raise_for_status()
            for sample in (
                "asr_worker_occupied_slots 0",
                "asr_worker_active_batch_size 0",
                "asr_worker_native_in_flight_seconds 0.0",
                "asr_worker_ready_queue_wait_seconds_count 2",
                "asr_worker_decoded_stream_steps_total 2",
                'asr_worker_decode_batches_total{outcome="ok"} 2',
                'asr_worker_recognitions_total{code="ok"} 1',
                'asr_worker_recognitions_total{code="invalid_argument"} 1',
                "asr_worker_first_partial_seconds_count 1",
                "asr_worker_finalization_seconds_count 1",
            ):
                self.assertIn(sample + "\n", response.text)
            self.assertNotIn("utterance_id", response.text)

    async def status_with_pending_bytes(self, pending: int) -> pb.GetStatusResponse:
        async with asyncio.timeout(2):
            while True:
                snapshot = await self.status()
                if snapshot.pending_audio_bytes == pending:
                    return snapshot
                await asyncio.sleep(0.01)

    async def test_status_reports_load_and_draining_while_decode_is_blocked(self) -> None:
        self.assertEqual(
            await self.status(),
            pb.GetStatusResponse(state=pb.WORKER_LIFECYCLE_STATE_READY, capacity=1),
        )

        self.fake.unblock.clear()
        call = await self.open_utterance()
        await call.write(chunk())
        self.assertTrue(await asyncio.to_thread(self.fake.started.wait, 1))
        await call.write(chunk(1))
        await call.write(chunk(2))
        self.assertEqual(
            await self.status_with_pending_bytes(2 * len(PCM)),
            pb.GetStatusResponse(
                state=pb.WORKER_LIFECYCLE_STATE_READY,
                capacity=1,
                occupied_slots=1,
                pending_audio_bytes=2 * len(PCM),
                active_batch_size=1,
            ),
        )

        self.lifecycle.start_draining()
        await self.expect_allocation_error(grpc.StatusCode.UNAVAILABLE)
        draining = await self.status()
        self.assertEqual(draining.state, pb.WORKER_LIFECYCLE_STATE_DRAINING)
        self.assertEqual(draining.occupied_slots, 1)
        self.assertEqual(draining.active_batch_size, 1)

        call.cancel()
        canceled = await self.status_with_pending_bytes(0)
        self.assertEqual(canceled.occupied_slots, 1)
        self.assertEqual(canceled.active_batch_size, 1)
        self.fake.unblock.set()
        self.assertTrue(await asyncio.to_thread(self.fake.closed.wait, 1))
        await self.worker.wait_for_cleanup()
        self.assertEqual(
            await self.status(),
            pb.GetStatusResponse(state=pb.WORKER_LIFECYCLE_STATE_DRAINING, capacity=1),
        )

    async def test_acceptance_waits_for_stream_open_and_reserves_capacity(self) -> None:
        self.fake.allow_open.clear()
        call = self.rpc(timeout=3)
        await call.write(allocate())
        acceptance = asyncio.create_task(call.read())
        try:
            self.assertTrue(await asyncio.to_thread(self.fake.opening.wait, 1))
            await self.expect_allocation_error(grpc.StatusCode.RESOURCE_EXHAUSTED)
            self.assertFalse(acceptance.done())
            self.assertEqual([name for name, _ in self.fake.calls], ["open"])
            status = await self.status()
            self.assertEqual(status.occupied_slots, 1)
            self.assertEqual(status.active_batch_size, 0)
        finally:
            self.fake.allow_open.set()

        self.assertTrue((await acceptance).HasField("accepted"))
        await call.write(chunk())
        await call.write(finish())
        await call.done_writing()
        self.assertTrue((await call.read()).HasField("partial"))
        self.assertEqual((await call.read()).final.text, "hello world")
        self.assertEqual(await call.code(), grpc.StatusCode.OK)
        self.assertEqual(
            [name for name, _ in self.fake.calls],
            ["open", "audio", "decode", "finish", "decode", "close"],
        )

    async def test_open_failure_reports_internal_before_acceptance_and_releases_slot(self) -> None:
        self.fake.fail_open = True
        with self.assertLogs("asr_worker.recognition_session", level="ERROR"):
            error = await self.expect_allocation_error(grpc.StatusCode.INTERNAL)
        self.assertEqual(error.details(), "could not open native recognition stream")
        await self.worker.wait_for_cleanup()
        self.assertEqual([name for name, _ in self.fake.calls], ["open"])

        self.fake.fail_open = False
        retry = await self.open_utterance()
        await self.expect_allocation_error(grpc.StatusCode.RESOURCE_EXHAUSTED)
        retry.cancel()

    async def test_canceling_during_open_releases_capacity_after_stream_closes(self) -> None:
        self.fake.allow_open.clear()
        call = self.rpc(timeout=3)
        await call.write(allocate())
        self.assertTrue(await asyncio.to_thread(self.fake.opening.wait, 1))
        call.cancel()
        self.assertEqual(await call.code(), grpc.StatusCode.CANCELLED)
        await self.expect_allocation_error(grpc.StatusCode.RESOURCE_EXHAUSTED)
        self.assertFalse(self.fake.closed.is_set())

        self.fake.allow_open.set()
        self.assertTrue(await asyncio.to_thread(self.fake.closed.wait, 1))
        await self.worker.wait_for_cleanup()
        self.assertEqual([name for name, _ in self.fake.calls], ["open", "close"])
        retry = await self.open_utterance()
        await self.expect_allocation_error(grpc.StatusCode.RESOURCE_EXHAUSTED)
        retry.cancel()

    async def test_smoke_client_receives_partial_then_final(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.wav"
            with wave.open(str(path), "wb") as audio:
                audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                audio.writeframes(PCM * 3)
            output: list[str] = []
            final = await transcribe(path, self.target, show=output.append)
        self.assertEqual(
            output, ["[client] received partial: hello", "[client] received final:   hello world"]
        )
        self.assertEqual(final, "hello world")
        self.assertTrue(self.fake.closed.is_set())

    async def test_protocol_and_audio_errors(self) -> None:
        cases = (
            ((chunk(),), grpc.StatusCode.FAILED_PRECONDITION),
            ((allocate(8000),), grpc.StatusCode.INVALID_ARGUMENT),
            ((allocate(), chunk(pcm=b"x")), grpc.StatusCode.INVALID_ARGUMENT),
            ((allocate(), chunk(pcm=PCM * 6)), grpc.StatusCode.RESOURCE_EXHAUSTED),
            ((allocate(), chunk(1)), grpc.StatusCode.FAILED_PRECONDITION),
            (
                (allocate(), pb.RecognizeRequest(audio=pb.AudioChunk(pcm=PCM))),
                grpc.StatusCode.FAILED_PRECONDITION,
            ),
            ((allocate(), chunk(), chunk()), grpc.StatusCode.FAILED_PRECONDITION),
            ((allocate(), chunk(), finish(2)), grpc.StatusCode.FAILED_PRECONDITION),
            ((allocate(), chunk(), finish(), chunk(1)), grpc.StatusCode.FAILED_PRECONDITION),
            ((allocate(), chunk()), grpc.StatusCode.FAILED_PRECONDITION),
        )
        for requests, code in cases:
            with self.subTest(requests=[request.WhichOneof("payload") for request in requests]):
                call = self.rpc(iter(requests), timeout=3)
                with self.assertRaises(grpc.aio.AioRpcError) as exc:
                    async for event in call:
                        self.assertFalse(event.HasField("final"))
                self.assertEqual(exc.exception.code(), code)
                await self.worker.wait_for_cleanup()

    async def test_capacity_stays_reserved_until_canceled_native_call_closes(self) -> None:
        self.fake.unblock.clear()
        call = await self.open_utterance()
        await call.write(chunk())
        self.assertTrue(await asyncio.to_thread(self.fake.started.wait, 1))
        call.cancel()

        await self.expect_allocation_error(grpc.StatusCode.RESOURCE_EXHAUSTED)
        self.assertFalse(self.fake.closed.is_set())

        self.fake.unblock.set()
        self.assertTrue(await asyncio.to_thread(self.fake.closed.wait, 1))
        await self.worker.wait_for_cleanup()
        retry = await self.open_utterance()
        retry.cancel()

    async def test_pending_audio_drains_in_order_before_final(self) -> None:
        payloads = [bytes([value, 0]) * 320 for value in range(4)]
        self.fake.unblock.clear()
        call = await self.open_utterance()
        await call.write(chunk(0, payloads[0]))
        self.assertTrue(await asyncio.to_thread(self.fake.started.wait, 1))
        for sequence, pcm in enumerate(payloads[1:], start=1):
            await call.write(chunk(sequence, pcm))
        await call.write(finish(len(payloads)))
        await call.done_writing()
        self.fake.unblock.set()

        self.assertTrue((await call.read()).HasField("partial"))
        self.assertEqual((await call.read()).final.text, "hello world")
        self.assertEqual(await call.code(), grpc.StatusCode.OK)
        self.assertEqual(self.fake.audio, payloads)
        self.assertEqual([name for name, _ in self.fake.calls][-3:], ["finish", "decode", "close"])

    async def test_pending_audio_overflow_discards_backlog_and_releases_capacity(self) -> None:
        self.fake.unblock.clear()
        call = await self.open_utterance()
        await call.write(chunk())
        self.assertTrue(await asyncio.to_thread(self.fake.started.wait, 1))
        for sequence in range(1, 5):
            await call.write(chunk(sequence))

        with self.assertRaises(grpc.aio.AioRpcError) as exc:
            await asyncio.wait_for(call.read(), 2)
        self.assertEqual(exc.exception.code(), grpc.StatusCode.RESOURCE_EXHAUSTED)
        self.assertIn("pending audio buffer", exc.exception.details())
        self.assertFalse(self.fake.closed.is_set())
        self.assertEqual(self.fake.audio, [PCM])

        self.fake.unblock.set()
        self.assertTrue(await asyncio.to_thread(self.fake.closed.wait, 1))
        await self.worker.wait_for_cleanup()
        self.assertEqual(self.fake.audio, [PCM])
        retry = await self.open_utterance()
        retry.cancel()

    async def test_two_streams_share_one_native_thread(self) -> None:
        worker = InferenceWorker(self.coordinator, 2, self.lifecycle)
        first, second = await asyncio.gather(worker.allocate("first"), worker.allocate("second"))
        try:
            await asyncio.gather(worker.accept_audio(first, PCM), worker.accept_audio(second, PCM))
            await asyncio.gather(worker.finish(first), worker.finish(second))
        finally:
            await asyncio.gather(
                worker.start_cleanup(first, "first"), worker.start_cleanup(second, "second")
            )

        self.assertEqual(
            [operation for operation, _ in self.fake.calls if operation != "decode"],
            ["open", "open", "audio", "audio", "finish", "finish", "close", "close"],
        )
        native_threads = {thread_id for _, thread_id in self.fake.calls}
        self.assertEqual(len(native_threads), 1)
        self.assertNotIn(get_ident(), native_threads)

    async def test_canceling_cleanup_wait_does_not_cancel_owned_cleanup(self) -> None:
        self.fake.unblock.clear()
        utterance = await self.worker.allocate("test")
        audio = asyncio.create_task(self.worker.accept_audio(utterance, PCM))
        try:
            self.assertTrue(await asyncio.to_thread(self.fake.started.wait, 1))
            audio.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await audio

            cleanup = self.worker.start_cleanup(utterance, "test")
            self.assertIs(self.worker.start_cleanup(utterance, "test"), cleanup)
            drain = asyncio.create_task(self.worker.wait_for_cleanup())
            await asyncio.sleep(0)
            drain.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await drain

            self.assertFalse(cleanup.done())
            self.assertFalse(self.fake.closed.is_set())
            with self.assertRaises(WorkerFull):
                await self.worker.allocate("blocked")
        finally:
            self.fake.unblock.set()
            await self.worker.start_cleanup(utterance, "test")

        self.assertTrue(self.fake.closed.is_set())
        self.assertEqual([operation for operation, _ in self.fake.calls].count("close"), 1)
        replacement = await self.worker.allocate("replacement")
        try:
            with self.assertRaises(WorkerFull):
                await self.worker.allocate("blocked")
        finally:
            await self.worker.start_cleanup(replacement, "replacement")

    async def test_idle_stream_times_out(self) -> None:
        call = await self.open_utterance()
        with self.assertRaises(grpc.aio.AioRpcError) as exc:
            await call.read()
        self.assertEqual(exc.exception.code(), grpc.StatusCode.DEADLINE_EXCEEDED)
        self.assertIn("audio input timed out", exc.exception.details())

    async def test_draining_rejects_new_allocations_and_keeps_accepted_streams(self) -> None:
        call = await self.open_utterance()
        self.lifecycle.start_draining()

        await self.expect_allocation_error(grpc.StatusCode.UNAVAILABLE)

        await call.write(chunk())
        self.assertTrue((await call.read()).HasField("partial"))
        await call.write(finish())
        await call.done_writing()
        self.assertEqual((await call.read()).final.text, "hello world")
        self.assertEqual(await call.code(), grpc.StatusCode.OK)

    async def test_native_failure_reports_internal_and_releases_capacity(self) -> None:
        self.fake.fail_decode = True
        call = await self.open_utterance()

        with self.assertLogs("asr_worker.recognition_session", level="ERROR"):
            await call.write(chunk())
            with self.assertRaises(grpc.aio.AioRpcError) as exc:
                await call.read()
        self.assertEqual(exc.exception.code(), grpc.StatusCode.INTERNAL)
        await self.worker.wait_for_cleanup()
        self.assertTrue(self.fake.closed.is_set())
        retry = await self.open_utterance()
        retry.cancel()

    async def test_finish_requires_half_close(self) -> None:
        call = await self.open_utterance()
        await call.write(chunk())
        self.assertTrue((await call.read()).HasField("partial"))
        await call.write(finish())
        with self.assertRaises(grpc.aio.AioRpcError) as exc:
            await call.read()
        self.assertEqual(exc.exception.code(), grpc.StatusCode.DEADLINE_EXCEEDED)

    async def test_silence_produces_one_empty_final(self) -> None:
        self.fake.partial_text = self.fake.final_text = ""
        call = await self.open_utterance()
        await call.write(chunk())
        await call.write(finish())
        await call.done_writing()

        final = await call.read()
        self.assertTrue(final.HasField("final"))
        self.assertEqual(final.final.text, "")
        self.assertIs(await call.read(), grpc.aio.EOF)
        self.assertEqual(await call.code(), grpc.StatusCode.OK)
        self.assertEqual(
            [name for name, _ in self.fake.calls],
            ["open", "audio", "decode", "finish", "decode", "close"],
        )

    async def begin_blocked_tail(self) -> grpc.aio.StreamStreamCall:
        self.fake.allow_tail.clear()
        call = await self.open_utterance()
        await call.write(chunk())
        self.assertTrue((await call.read()).HasField("partial"))
        await call.write(finish())
        await call.done_writing()
        self.assertTrue(await asyncio.to_thread(self.fake.tail_started.wait, 1))
        return call

    async def test_cancel_during_tail_decode_holds_capacity_until_close(self) -> None:
        call = await self.begin_blocked_tail()
        call.cancel()
        self.assertEqual(await call.code(), grpc.StatusCode.CANCELLED)
        await self.expect_allocation_error(grpc.StatusCode.RESOURCE_EXHAUSTED)
        self.assertFalse(self.fake.closed.is_set())

        self.fake.allow_tail.set()
        self.assertTrue(await asyncio.to_thread(self.fake.closed.wait, 1))
        await self.worker.wait_for_cleanup()
        self.assertEqual([name for name, _ in self.fake.calls].count("close"), 1)
        retry = await self.open_utterance()
        await self.expect_allocation_error(grpc.StatusCode.RESOURCE_EXHAUSTED)
        retry.cancel()

    async def test_tail_decode_timeout_returns_no_final(self) -> None:
        call = await self.begin_blocked_tail()
        with self.assertRaises(grpc.aio.AioRpcError) as exc:
            await asyncio.wait_for(call.read(), 2)
        self.assertEqual(exc.exception.code(), grpc.StatusCode.DEADLINE_EXCEEDED)
        self.assertIn("finalization timed out", exc.exception.details())
        self.assertFalse(self.fake.closed.is_set())

        self.fake.allow_tail.set()
        self.assertTrue(await asyncio.to_thread(self.fake.closed.wait, 1))
        await self.worker.wait_for_cleanup()
        self.assertEqual([name for name, _ in self.fake.calls].count("close"), 1)

    async def test_close_failure_is_logged_and_releases_capacity_once(self) -> None:
        self.fake.fail_close = True
        call = await self.open_utterance()
        await call.write(chunk())
        self.assertTrue((await call.read()).HasField("partial"))
        with self.assertLogs("asr_worker.worker", level="ERROR") as logs:
            await call.write(finish())
            await call.done_writing()
            self.assertEqual((await call.read()).final.text, "hello world")
            self.assertIs(await call.read(), grpc.aio.EOF)
        self.assertEqual(await call.code(), grpc.StatusCode.OK)
        self.assertIn("recognizer cleanup failed", logs.output[0])
        self.assertEqual(getattr(logs.records[0], "utterance_id"), "test")
        self.assertEqual([name for name, _ in self.fake.calls].count("close"), 1)

        self.fake.fail_close = False
        retry = await self.open_utterance()
        await self.expect_allocation_error(grpc.StatusCode.RESOURCE_EXHAUSTED)
        retry.cancel()

    async def test_finalization_deadline_includes_draining_pending_audio(self) -> None:
        self.fake.unblock.clear()
        call = await self.open_utterance()
        await call.write(chunk())
        self.assertTrue(await asyncio.to_thread(self.fake.started.wait, 1))
        await call.write(chunk(1))
        await call.write(finish(2))
        await call.done_writing()

        with self.assertRaises(grpc.aio.AioRpcError) as exc:
            await asyncio.wait_for(call.read(), 2)
        self.assertEqual(exc.exception.code(), grpc.StatusCode.DEADLINE_EXCEEDED)
        self.assertIn("finalization timed out", exc.exception.details())

        self.fake.unblock.set()
        self.assertTrue(await asyncio.to_thread(self.fake.closed.wait, 1))
        await self.worker.wait_for_cleanup()
        self.assertEqual(self.fake.audio, [PCM])


class WorkerSettingsTests(unittest.TestCase):
    def test_pending_audio_limit_must_be_positive(self) -> None:
        for limit in (0, -1):
            with self.subTest(limit=limit):
                with self.assertRaisesRegex(ValueError, "max_pending_audio_ms"):
                    WorkerSettings(Path("."), max_pending_audio_ms=limit)
