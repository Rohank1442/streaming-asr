"""Check ready queue membership and order without loading a model."""

import unittest

from asr_worker.scheduling.ready_queue import ReadyQueue


class ReadyQueueTests(unittest.TestCase):
    def test_duplicate_keeps_original_position_and_timestamp(self) -> None:
        first, second = object(), object()
        queue: ReadyQueue[object] = ReadyQueue()
        self.assertTrue(queue.enqueue(first, ready_at=0.0))
        self.assertTrue(queue.enqueue(second, ready_at=1.0))
        self.assertFalse(queue.enqueue(first, ready_at=2.0))

        self.assertEqual(len(queue), 2)
        self.assertEqual(queue.oldest_ready_at, 0.0)
        self.assertEqual(queue.take_oldest(4), [first, second])
        self.assertIsNone(queue.oldest_ready_at)

    def test_discard_is_idempotent_and_keeps_remaining_order(self) -> None:
        queue: ReadyQueue[str] = ReadyQueue()
        for index, handle in enumerate(("first", "second", "third", "fourth")):
            queue.enqueue(handle, ready_at=float(index))

        self.assertTrue(queue.discard("third"))
        self.assertFalse(queue.discard("third"))
        self.assertTrue(queue.discard("first"))
        self.assertEqual(queue.oldest_ready_at, 1.0)
        self.assertEqual(queue.take_oldest(4), ["second", "fourth"])

    def test_selected_handle_can_rejoin_at_tail(self) -> None:
        queue: ReadyQueue[str] = ReadyQueue()
        queue.enqueue("first", ready_at=0.0)
        queue.enqueue("second", ready_at=1.0)

        self.assertEqual(queue.take_oldest(1), ["first"])
        self.assertTrue(queue.enqueue("first", ready_at=2.0))
        self.assertEqual(queue.take_oldest(4), ["second", "first"])
