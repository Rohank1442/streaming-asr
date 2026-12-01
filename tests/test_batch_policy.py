"""Check FIFO batch size and wait behavior with controlled monotonic times."""

import unittest

from asr_worker.scheduling.batch_policy import FifoBatchPolicy
from asr_worker.scheduling.ready_queue import ReadyQueue


class FifoBatchPolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.queue: ReadyQueue[int] = ReadyQueue()
        self.policy = FifoBatchPolicy()

    def test_empty_queue_has_no_batch_or_deadline(self) -> None:
        self.assertIsNone(self.policy.next_dispatch_at(self.queue, now=10.0))
        self.assertEqual(self.policy.take_batch(self.queue, now=10.0), [])

    def test_default_sends_an_underfilled_batch_immediately(self) -> None:
        self.queue.enqueue(1, ready_at=10.0)
        self.assertEqual(self.policy.next_dispatch_at(self.queue, now=10.0), 10.0)
        self.assertEqual(self.policy.take_batch(self.queue, now=10.0), [1])

    def test_default_selects_at_most_four_in_fifo_order(self) -> None:
        for handle in range(6):
            self.queue.enqueue(handle, ready_at=10.0)

        self.assertEqual(self.policy.take_batch(self.queue, now=10.0), [0, 1, 2, 3])
        self.assertEqual(self.policy.take_batch(self.queue, now=10.0), [4, 5])

    def test_custom_size_dispatches_a_full_batch_before_wait_expires(self) -> None:
        policy = FifoBatchPolicy(max_batch_size=2, batch_wait_ms=125)
        self.queue.enqueue(1, ready_at=10.0)
        self.assertEqual(policy.take_batch(self.queue, now=10.0), [])

        self.queue.enqueue(2, ready_at=10.0625)
        self.assertEqual(policy.next_dispatch_at(self.queue, now=10.0625), 10.0625)
        self.assertEqual(policy.take_batch(self.queue, now=10.0625), [1, 2])

    def test_partial_batch_dispatches_at_oldest_entries_deadline(self) -> None:
        policy = FifoBatchPolicy(batch_wait_ms=125)
        self.queue.enqueue(1, ready_at=10.0)
        self.queue.enqueue(2, ready_at=10.0625)

        self.assertEqual(policy.next_dispatch_at(self.queue, now=10.0625), 10.125)
        self.assertEqual(policy.take_batch(self.queue, now=10.12), [])
        self.assertEqual(policy.take_batch(self.queue, now=10.125), [1, 2])

    def test_discarding_oldest_entry_updates_the_next_deadline(self) -> None:
        policy = FifoBatchPolicy(batch_wait_ms=125)
        self.queue.enqueue(1, ready_at=10.0)
        self.queue.enqueue(2, ready_at=10.0625)
        self.queue.discard(1)

        self.assertEqual(policy.take_batch(self.queue, now=10.125), [])
        self.assertEqual(policy.next_dispatch_at(self.queue, now=10.125), 10.1875)
        self.assertEqual(policy.take_batch(self.queue, now=10.1875), [2])

    def test_invalid_batch_settings_are_rejected(self) -> None:
        for size in (0, -1, True):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "max_batch_size"):
                FifoBatchPolicy(max_batch_size=size)
        for wait in (-1, float("inf"), float("nan")):
            with self.subTest(wait=wait), self.assertRaisesRegex(ValueError, "batch_wait_ms"):
                FifoBatchPolicy(batch_wait_ms=wait)
