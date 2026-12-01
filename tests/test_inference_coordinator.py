"""Exercise batching and cancellation with fake native streams."""

from __future__ import annotations

import asyncio
import unittest
from collections.abc import Sequence
from threading import Event
from unittest.mock import patch

from asr_worker.domain.errors import InferenceFailed
from asr_worker.inference_coordinator import InferenceCoordinator, NativeUtterance
from asr_worker.inference_executor import InferenceExecutor
from asr_worker.recognizer import BatchRecognitionStream
from asr_worker.scheduling.batch_policy import FifoBatchPolicy


class FakeRecognizer:
    def __init__(self) -> None:
        self.next_id = 0
        self.batches: list[list[int]] = []
        self.decode_started = Event()
        self.allow_decode = Event()
        self.allow_decode.set()
        self.fail_batch_for: set[int] = set()
        self.fail_result_for: set[int] = set()
        self.tail_steps: dict[int, int] = {}
        self.empty_results: set[tuple[int, int]] = set()

    def open_stream(self) -> FakeStream:
        stream = FakeStream(self, self.next_id)
        self.next_id += 1
        return stream

    def decode_batch(self, streams: Sequence[BatchRecognitionStream]) -> None:
        batch: list[FakeStream] = []
        for stream in streams:
            if not isinstance(stream, FakeStream) or not stream.is_ready():
                raise AssertionError("batch contains an unready stream")
            batch.append(stream)
        ids = [stream.number for stream in batch]
        self.batches.append(ids)
        self.decode_started.set()
        if not self.allow_decode.wait(3):
            raise RuntimeError("test did not unblock decode")
        if self.fail_batch_for.intersection(ids):
            raise RuntimeError("model batch failed")
        for stream in batch:
            stream.remaining -= 1
            stream.steps += 1


class FakeStream:
    def __init__(self, recognizer: FakeRecognizer, number: int) -> None:
        self.recognizer = recognizer
        self.number = number
        self.remaining = 0
        self.steps = 0
        self.closed = False
        self.input_finished = False

    def feed_audio(self, pcm: bytes) -> None:
        if self.closed or self.remaining or self.input_finished:
            raise AssertionError("invalid feed to fake stream")
        self.remaining = pcm[0]

    def is_ready(self) -> bool:
        return not self.closed and self.remaining > 0

    def get_result(self) -> str:
        if self.number in self.recognizer.fail_result_for:
            raise RuntimeError("result lookup failed")
        if (self.number, self.steps) in self.recognizer.empty_results:
            return ""
        return f"stream {self.number} step {self.steps}" if self.steps else ""

    def accept_audio(self, pcm: bytes) -> str:
        raise AssertionError("coordinator should use the batched interface")

    def finish_input(self) -> None:
        if self.closed or self.remaining or self.input_finished:
            raise AssertionError("invalid finish on fake stream")
        self.input_finished = True
        self.remaining = self.recognizer.tail_steps.get(self.number, 0)

    def finish(self) -> str:
        raise AssertionError("coordinator should schedule final decoding in batches")

    def close(self) -> None:
        self.closed = True


class CoordinatorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.recognizer = FakeRecognizer()
        self.executor = await self.enterAsyncContext(InferenceExecutor())
        self.coordinator = InferenceCoordinator(
            self.recognizer, self.executor, FifoBatchPolicy(max_batch_size=2, batch_wait_ms=1_000)
        )
        self.utterances: list[NativeUtterance] = []

    async def asyncTearDown(self) -> None:
        self.recognizer.allow_decode.set()
        for utterance in self.utterances:
            self.coordinator.discard(utterance)
            await self.coordinator.close(utterance)
        await self.coordinator.wait_for_idle()

    async def open_pair(self) -> tuple[NativeUtterance, NativeUtterance]:
        first, second = NativeUtterance(), NativeUtterance()
        self.utterances.extend((first, second))
        await self.coordinator.open(first)
        await self.coordinator.open(second)
        return first, second

    async def test_ready_streams_share_batches_and_receive_their_own_snapshots(self) -> None:
        first, second = await self.open_pair()
        self.assertEqual(await self.coordinator.accept_audio(first, b"\0\0"), "")
        self.assertEqual(self.recognizer.batches, [])

        texts = await asyncio.wait_for(
            asyncio.gather(
                self.coordinator.accept_audio(first, b"\x02\0"),
                self.coordinator.accept_audio(second, b"\x02\0"),
            ),
            2,
        )
        self.assertEqual(texts, ["stream 0 step 2", "stream 1 step 2"])
        self.assertEqual(self.recognizer.batches, [[0, 1], [0, 1]])

    async def test_tail_drains_in_batches_and_final_can_replace_text_with_empty(self) -> None:
        first, second = await self.open_pair()
        self.recognizer.tail_steps[0] = 2
        self.recognizer.empty_results.add((0, 2))
        final, partial = await asyncio.wait_for(
            asyncio.gather(
                self.coordinator.finish(first),
                self.coordinator.accept_audio(second, b"\x02\0"),
            ),
            2,
        )
        self.assertEqual(final, "")
        self.assertEqual(partial, "stream 1 step 2")
        self.assertEqual(self.recognizer.batches, [[0, 1], [0, 1]])

    async def test_finish_without_ready_tail_reads_latest_snapshot_and_ends_input(self) -> None:
        first, second = await self.open_pair()
        await asyncio.wait_for(
            asyncio.gather(
                self.coordinator.accept_audio(first, b"\x01\0"),
                self.coordinator.accept_audio(second, b"\x01\0"),
            ),
            2,
        )
        self.assertEqual(await self.coordinator.finish(first), "stream 0 step 1")
        self.assertEqual(self.recognizer.batches, [[0, 1]])
        with self.assertRaises(InferenceFailed):
            await self.coordinator.accept_audio(first, b"\x01\0")
        with self.assertRaises(InferenceFailed):
            await self.coordinator.finish(first)

    async def test_canceling_queued_work_removes_it_before_dispatch(self) -> None:
        first, _ = await self.open_pair()
        enqueued = asyncio.Event()
        mark_ready = self.coordinator._mark_ready

        def signal_enqueue(utterance: NativeUtterance, *, now: float) -> None:
            mark_ready(utterance, now=now)
            enqueued.set()

        with patch.object(self.coordinator, "_mark_ready", side_effect=signal_enqueue):
            pending = asyncio.create_task(self.coordinator.accept_audio(first, b"\x01\0"))
            await asyncio.wait_for(enqueued.wait(), 1)
            self.assertEqual(self.coordinator.ready_queue_depth, 1)
            self.assertEqual(self.coordinator.active_batch_size, 0)
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending

        await asyncio.wait_for(self.coordinator.wait_for_idle(), 0.5)
        self.assertEqual(self.coordinator.ready_queue_depth, 0)
        self.assertEqual(self.recognizer.batches, [])

    async def test_canceling_one_batch_member_discards_its_result_and_requeue(self) -> None:
        first, second = await self.open_pair()
        self.recognizer.allow_decode.clear()
        canceled = asyncio.create_task(self.coordinator.accept_audio(first, b"\x02\0"))
        surviving = asyncio.create_task(self.coordinator.accept_audio(second, b"\x01\0"))
        try:
            self.assertTrue(await asyncio.to_thread(self.recognizer.decode_started.wait, 1))
            self.assertEqual(self.coordinator.active_batch_size, 2)
            canceled.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await canceled
        finally:
            self.recognizer.allow_decode.set()

        self.assertEqual(await asyncio.wait_for(surviving, 2), "stream 1 step 1")
        await self.coordinator.wait_for_idle()
        self.assertEqual(self.coordinator.active_batch_size, 0)
        self.assertEqual(self.recognizer.batches, [[0, 1]])

    async def test_failed_batch_does_not_stop_other_utterances(self) -> None:
        first, second = await self.open_pair()
        third, fourth = await self.open_pair()
        self.recognizer.fail_batch_for.add(0)
        errors = await asyncio.wait_for(
            asyncio.gather(
                self.coordinator.accept_audio(first, b"\x01\0"),
                self.coordinator.accept_audio(second, b"\x01\0"),
                return_exceptions=True,
            ),
            2,
        )
        for error in errors:
            self.assertIsInstance(error, InferenceFailed)
            self.assertEqual(str(error), "native batch decode failed")

        self.assertEqual(
            await asyncio.wait_for(
                asyncio.gather(
                    self.coordinator.accept_audio(third, b"\x01\0"),
                    self.coordinator.accept_audio(fourth, b"\x01\0"),
                ),
                2,
            ),
            ["stream 2 step 1", "stream 3 step 1"],
        )
        self.assertEqual(self.recognizer.batches, [[0, 1], [2, 3]])

    async def test_failed_snapshot_lookup_leaves_other_batch_members_running(self) -> None:
        first, second = await self.open_pair()
        self.recognizer.fail_result_for.add(0)
        failed, succeeded = await asyncio.wait_for(
            asyncio.gather(
                self.coordinator.accept_audio(first, b"\x01\0"),
                self.coordinator.accept_audio(second, b"\x01\0"),
                return_exceptions=True,
            ),
            2,
        )
        self.assertIsInstance(failed, InferenceFailed)
        self.assertEqual(succeeded, "stream 1 step 1")
        self.assertEqual(self.recognizer.batches, [[0, 1]])
