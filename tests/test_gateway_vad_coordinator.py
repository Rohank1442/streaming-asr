"""Prove bounded native ownership, session order and cancellation with controlled threads."""

import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np
from asr_gateway.application.audio_buffer import AudioBudget, AudioSpan
from asr_gateway.application.audio_pipeline import VadFrame
from asr_gateway.application.vad_coordinator import VadCoordinator
from asr_gateway.domain.audio import SampleRange
from asr_gateway.domain.errors import GatewayOverloaded, GatewayUnavailable, InvalidTransition
from asr_gateway.metrics import GatewayMetrics


class FakeModel:
    def __init__(self, loop) -> None:
        self.loop = loop
        self.gate, self.open_gate = threading.Event(), threading.Event()
        self.gate.set()
        self.open_gate.set()
        self.entered, self.two_entered, self.open_entered = (
            asyncio.Event(),
            asyncio.Event(),
            asyncio.Event(),
        )
        self.closed = asyncio.Event()
        self.streams = []
        self.lock = threading.Lock()
        self.active = self.peak = self.close_count = 0
        self.fail = False
        self.invalid = False
        self.threads = set()

    def open_stream(self):
        self.loop.call_soon_threadsafe(self.open_entered.set)
        self.open_gate.wait()
        stream = FakeStream(self)
        self.streams.append(stream)
        return stream

    def close(self) -> None:
        assert self.active == 0
        assert all(s.close_count == 1 for s in self.streams)
        self.close_count += 1
        self.loop.call_soon_threadsafe(self.closed.set)


class FakeStream:
    def __init__(self, model) -> None:
        self.model = model
        self.calls = self.close_count = 0
        self.running = False

    def probability(self, samples) -> float:
        assert samples.shape == (512,) and samples.dtype == np.float32
        assert not samples.flags.writeable
        assert not self.running
        self.running = True
        with self.model.lock:
            self.model.active += 1
            self.model.peak = max(self.model.peak, self.model.active)
            self.model.threads.add(threading.current_thread().name)
            self.model.loop.call_soon_threadsafe(self.model.entered.set)
            if self.model.active == 2:
                self.model.loop.call_soon_threadsafe(self.model.two_entered.set)
        try:
            self.model.gate.wait()
            if self.model.fail:
                raise RuntimeError("native failed")
            self.calls += 1
            return float("nan") if self.model.invalid else self.calls / 10
        finally:
            self.running = False
            with self.model.lock:
                self.model.active -= 1

    def close(self) -> None:
        assert not self.running
        self.close_count += 1


class GatewayVadCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.budget = AudioBudget(32000, 1024000)
        self.accounts = {}
        self.model = FakeModel(asyncio.get_running_loop())

    async def owner(self, **kwargs):
        owner = await VadCoordinator.create(lambda: self.model, **kwargs)
        self.addAsyncCleanup(owner.aclose)
        self.addCleanup(self.model.gate.set)
        self.addCleanup(self.model.open_gate.set)
        return owner

    def frame(self, session_id, start=0, samples=512):
        if session_id not in self.accounts:
            self.accounts[session_id] = self.budget.open_session(session_id)
            self.addCleanup(self.accounts[session_id].close)
        account = self.accounts[session_id]
        frame = VadFrame(
            AudioSpan(
                account, [account.own(start, b"ab" * samples)], SampleRange(start, start + samples)
            ),
            512,
        )
        self.addCleanup(frame.close)
        return frame

    async def test_two_native_threads_progress_without_blocking_loop_and_isolate_state(
        self,
    ) -> None:
        owner = await self.owner()
        first, second = await owner.open_session("a"), await owner.open_session("b")
        self.model.gate.clear()
        one = asyncio.create_task(first.probability(self.frame("a")))
        two = asyncio.create_task(second.probability(self.frame("b")))
        async with asyncio.timeout(2):
            await self.model.two_entered.wait()
        heartbeat = asyncio.Event()
        asyncio.get_running_loop().call_soon(heartbeat.set)
        await heartbeat.wait()
        self.assertEqual((owner.outstanding_jobs, self.model.peak), (2, 2))
        self.assertTrue(all(name.startswith("asr-vad") for name in self.model.threads))
        self.model.gate.set()
        self.assertEqual(await asyncio.gather(one, two), [0.1, 0.1])
        self.assertEqual(await first.probability(self.frame("a", 512)), 0.2)
        self.assertEqual(second.next_sample, 512)

    async def test_queued_jobs_are_bounded_before_normalization_and_rejection_is_retryable(
        self,
    ) -> None:
        owner = await self.owner(workers=1, max_jobs=2)
        a, b, c = [await owner.open_session(s) for s in ("a", "b", "c")]
        frames = [self.frame(s) for s in ("a", "b", "c")]
        self.model.gate.clear()
        normalized = []
        original = VadFrame.normalized

        def normalize(frame):
            normalized.append(frame.raw.account.session_id)
            return original(frame)

        with patch.object(VadFrame, "normalized", normalize):
            first = asyncio.create_task(a.probability(frames[0]))
            await self.model.entered.wait()
            second = asyncio.create_task(b.probability(frames[1]))
            await asyncio.sleep(0)
            self.assertEqual(owner.outstanding_jobs, 2)
            with self.assertRaises(GatewayOverloaded):
                await c.probability(frames[2])
            self.assertEqual(normalized, ["a"])
            self.assertEqual(self.budget.used_bytes, 3072)
            self.model.gate.set()
            await asyncio.gather(first, second)
            self.assertEqual(await c.probability(frames[2]), 0.1)

    async def test_duplicate_concurrent_or_noncontiguous_frames_are_rejected(self) -> None:
        owner = await self.owner()
        session = await owner.open_session("a")
        frame = self.frame("a")
        self.model.gate.clear()
        task = asyncio.create_task(session.probability(frame))
        await self.model.entered.wait()
        with self.assertRaises(InvalidTransition):
            await session.probability(frame)
        self.model.gate.set()
        await task
        for wrong in (frame, self.frame("a", 1024), self.frame("b", 512)):
            with self.assertRaises(InvalidTransition):
                await session.probability(wrong)
        self.assertEqual(await session.probability(self.frame("a", 512, 16)), 0.2)
        self.assertEqual(session.next_sample, 528)

    async def test_cancelled_inference_retains_raw_permit_and_session_until_native_returns(
        self,
    ) -> None:
        owner = await self.owner(max_jobs=1)
        session = await owner.open_session("a")
        frame = self.frame("a")
        self.model.gate.clear()
        task = asyncio.create_task(session.probability(frame))
        await self.model.entered.wait()
        frame.close()
        self.accounts["a"].close()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(
            (owner.outstanding_jobs, owner.session_count, self.budget.used_bytes), (1, 1, 1024)
        )
        self.assertEqual(self.model.streams[0].close_count, 0)
        close = asyncio.create_task(session.aclose())
        await asyncio.sleep(0)
        self.assertFalse(close.done())
        close.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await close
        self.model.gate.set()
        await session.aclose()
        self.assertEqual(
            (owner.outstanding_jobs, owner.session_count, self.budget.used_bytes), (0, 0, 0)
        )
        self.assertEqual(self.model.streams[0].close_count, 1)

    async def test_explicit_close_suppresses_late_probability_and_is_idempotent(self) -> None:
        owner = await self.owner()
        session = await owner.open_session("a")
        self.model.gate.clear()
        task = asyncio.create_task(session.probability(self.frame("a")))
        await self.model.entered.wait()
        close = asyncio.create_task(session.aclose())
        await asyncio.sleep(0)
        self.model.gate.set()
        with self.assertRaises(GatewayUnavailable):
            await task
        await close
        await session.aclose()
        self.assertEqual(self.model.streams[0].close_count, 1)

    async def test_cancelled_queued_job_retains_its_permit_and_raw_frame(self) -> None:
        owner = await self.owner(workers=1, max_jobs=2)
        first, second = await owner.open_session("a"), await owner.open_session("b")
        self.model.gate.clear()
        one = asyncio.create_task(first.probability(self.frame("a")))
        await self.model.entered.wait()
        queued_frame = self.frame("b")
        two = asyncio.create_task(second.probability(queued_frame))
        await asyncio.sleep(0)
        queued_frame.close()
        self.accounts["b"].close()
        two.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await two
        self.assertEqual((owner.outstanding_jobs, self.accounts["b"].used_bytes), (2, 1024))
        self.assertEqual(self.model.streams[1].calls, 0)
        self.model.gate.set()
        await one
        await second.aclose()
        self.assertEqual((self.accounts["b"].used_bytes, self.model.streams[1].close_count), (0, 1))

    async def test_native_failure_and_invalid_probability_close_poisoned_streams(self) -> None:
        owner = await self.owner()
        for key, identity in (("fail", "a"), ("invalid", "b")):
            session = await owner.open_session(identity)
            setattr(self.model, key, True)
            with self.assertRaises(RuntimeError):
                await session.probability(self.frame(identity))
            setattr(self.model, key, False)
            await session.aclose()
            with self.assertRaises(GatewayUnavailable):
                await session.probability(self.frame(identity, 512))
        self.assertEqual(owner.session_count, 0)

    async def test_open_cancel_and_session_capacity_reserve_until_native_cleanup(self) -> None:
        owner = await self.owner(max_sessions=1)
        self.model.open_gate.clear()
        task = asyncio.create_task(owner.open_session("a"))
        await self.model.open_entered.wait()
        with self.assertRaises(GatewayOverloaded):
            await owner.open_session("b")
        with self.assertRaises(InvalidTransition):
            await owner.open_session("a")
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(owner.session_count, 1)
        self.model.open_gate.set()
        await owner.aclose()
        self.assertEqual((owner.session_count, self.model.streams[0].close_count), (0, 1))

    async def test_cancelled_shutdown_wait_does_not_destroy_busy_native_state(self) -> None:
        owner = await self.owner()
        session = await owner.open_session("a")
        self.model.gate.clear()
        task = asyncio.create_task(session.probability(self.frame("a")))
        await self.model.entered.wait()
        shutdown = asyncio.create_task(owner.aclose())
        await asyncio.sleep(0)
        shutdown.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await shutdown
        self.assertEqual(self.model.close_count, 0)
        with self.assertRaises(GatewayUnavailable):
            await owner.open_session("b")
        self.model.gate.set()
        await asyncio.gather(task, return_exceptions=True)
        await owner.aclose()
        self.assertEqual((owner.outstanding_jobs, self.model.close_count), (0, 1))

    async def test_startup_cancellation_closes_the_eventually_loaded_model(self) -> None:
        entered = asyncio.Event()
        gate = threading.Event()
        self.addCleanup(gate.set)
        loop = asyncio.get_running_loop()

        def load():
            loop.call_soon_threadsafe(entered.set)
            gate.wait()
            return self.model

        task = asyncio.create_task(VadCoordinator.create(load))
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(self.model.closed.is_set())
        gate.set()
        async with asyncio.timeout(2):
            await self.model.closed.wait()

    async def test_startup_failure_propagates_and_joins_its_executor(self) -> None:
        joined = asyncio.Event()
        loop = asyncio.get_running_loop()
        original = ThreadPoolExecutor.shutdown

        def shutdown(executor, **kwargs):
            original(executor, **kwargs)
            loop.call_soon_threadsafe(joined.set)

        def broken():
            raise ValueError("bad model")

        with patch.object(ThreadPoolExecutor, "shutdown", shutdown):
            with self.assertRaisesRegex(ValueError, "bad model"):
                await VadCoordinator.create(broken)
            async with asyncio.timeout(2):
                await joined.wait()

    async def test_grouped_dispatch_is_fifo_bounded_and_returns_one_notification_per_group(
        self,
    ) -> None:
        metrics = GatewayMetrics()
        owner = await self.owner(workers=1, batch_size=4, max_jobs=6, metrics=metrics)
        sessions = [await owner.open_session(str(i)) for i in range(7)]
        order = []
        original = FakeStream.probability

        def track(stream, samples):
            order.append(self.model.streams.index(stream))
            return original(stream, samples)

        self.model.gate.clear()
        with patch.object(FakeStream, "probability", track):
            tasks = [
                asyncio.create_task(session.probability(self.frame(str(i))))
                for i, session in enumerate(sessions[:6])
            ]
            async with asyncio.timeout(2):
                await self.model.entered.wait()
            self.assertEqual(owner.outstanding_jobs, 6)
            with self.assertRaises(GatewayOverloaded):
                await sessions[6].probability(self.frame("6"))
            self.assertEqual(order, [0])
            # One group is submitted and four of its frames are owned, not four job calls.
            self.assertIn(
                'asr_gateway_vad_frame_batches_submitted_total{outcome="4"} 1', metrics.render({})
            )
            self.model.gate.set()
            async with asyncio.timeout(2):
                self.assertEqual(await asyncio.gather(*tasks), [0.1] * 6)
            self.assertEqual(order, list(range(6)))
        self.assertEqual(owner.outstanding_jobs, 0)
        report = metrics.render({})
        for event in ("submitted", "completed"):
            self.assertIn(f'asr_gateway_vad_frame_batches_{event}_total{{outcome="4"}} 1', report)
            self.assertIn(f'asr_gateway_vad_frame_batches_{event}_total{{outcome="2"}} 1', report)
        self.assertIn('asr_gateway_vad_frames_total{outcome="ok"} 6', report)
        # A lone frame progresses immediately; batch size is a cap, not a threshold.
        async with asyncio.timeout(2):
            self.assertEqual(await sessions[0].probability(self.frame("0", 512)), 0.2)
        self.assertEqual(sessions[1].next_sample, 512)

    async def test_group_completion_waits_for_last_native_frame_and_isolates_failure(self) -> None:
        owner = await self.owner(workers=1, batch_size=4)
        first, second, third = [await owner.open_session(s) for s in ("a", "b", "c")]
        loop = asyncio.get_running_loop()
        second_entered = asyncio.Event()
        second_gate = threading.Event()
        self.addCleanup(second_gate.set)
        original = FakeStream.probability

        def fail_one(stream, samples):
            if stream is self.model.streams[1]:
                loop.call_soon_threadsafe(second_entered.set)
                second_gate.wait()
                raise RuntimeError("one stream failed")
            return original(stream, samples)

        with patch.object(FakeStream, "probability", fail_one):
            tasks = [
                asyncio.create_task(s.probability(self.frame(s.session_id)))
                for s in (first, second, third)
            ]
            try:
                async with asyncio.timeout(2):
                    await second_entered.wait()
                self.assertEqual(self.model.streams[0].calls, 1)
                self.assertFalse(tasks[0].done())
                self.assertEqual(owner.outstanding_jobs, 3)
            finally:
                second_gate.set()
            results = await asyncio.gather(*tasks, return_exceptions=True)
        self.assertEqual(results[0], 0.1)
        self.assertIsInstance(results[1], RuntimeError)
        self.assertEqual(results[2], 0.1)
        await second.aclose()
        self.assertEqual(self.model.streams[1].close_count, 1)
        self.assertEqual(await third.probability(self.frame("c", 512)), 0.2)
        self.assertEqual(owner.outstanding_jobs, 0)

    async def test_grouped_queued_cancellation_retains_frame_until_native_completion(self) -> None:
        owner = await self.owner(workers=1, batch_size=4, max_jobs=3)
        first, second, third = [await owner.open_session(s) for s in ("a", "b", "c")]
        self.model.gate.clear()
        one = asyncio.create_task(first.probability(self.frame("a")))
        async with asyncio.timeout(2):
            await self.model.entered.wait()
        queued = self.frame("b")
        two = asyncio.create_task(second.probability(queued))
        three = asyncio.create_task(third.probability(self.frame("c")))
        await asyncio.sleep(0)
        queued.close()
        self.accounts["b"].close()
        two.cancel()
        try:
            with self.assertRaises(asyncio.CancelledError):
                await two
            self.assertEqual((owner.outstanding_jobs, self.accounts["b"].used_bytes), (3, 1024))
            self.assertEqual(self.model.streams[1].calls, 0)
            self.assertEqual(self.model.streams[1].close_count, 0)
        finally:
            self.model.gate.set()
        self.assertEqual(await asyncio.gather(one, three), [0.1, 0.1])
        await second.aclose()
        self.assertEqual((self.accounts["b"].used_bytes, self.model.streams[1].close_count), (0, 1))
        self.assertEqual(owner.outstanding_jobs, 0)
