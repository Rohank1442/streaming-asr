"""Exercise worker and utterance lifecycle rules without gRPC or a model."""

import unittest

from asr_worker.domain.errors import (
    AudioLimitExceeded,
    InvalidSequence,
    InvalidWorkerTransition,
    WorkerUnavailable,
)
from asr_worker.domain.lifecycle import WorkerLifecycle, WorkerState
from asr_worker.domain.utterance import PendingAudio, Utterance, UtteranceState

PCM = b"\x00\x00" * 320


class WorkerLifecycleTests(unittest.TestCase):
    def test_only_ready_worker_can_admit_work(self) -> None:
        lifecycle = WorkerLifecycle()
        with self.assertRaises(WorkerUnavailable):
            lifecycle.require_ready()
        with self.assertRaises(InvalidWorkerTransition):
            lifecycle.mark_stopped()

        lifecycle.mark_ready()
        lifecycle.require_ready()
        lifecycle.start_draining()
        lifecycle.start_draining()
        with self.assertRaises(WorkerUnavailable):
            lifecycle.require_ready()
        lifecycle.mark_stopped()
        self.assertIs(lifecycle.state, WorkerState.STOPPED)
        with self.assertRaises(InvalidWorkerTransition):
            lifecycle.mark_ready()

    def test_startup_failure_is_terminal(self) -> None:
        lifecycle = WorkerLifecycle()
        lifecycle.mark_failed()
        self.assertIs(lifecycle.state, WorkerState.FAILED)
        with self.assertRaises(WorkerUnavailable):
            lifecycle.require_ready()
        with self.assertRaises(InvalidWorkerTransition):
            lifecycle.mark_ready()


class UtteranceLifecycleTests(unittest.TestCase):
    def test_audio_requires_acceptance_and_stops_at_finalization(self) -> None:
        utterance = Utterance(len(PCM), len(PCM))
        self.assertIs(utterance.state, UtteranceState.ALLOCATING)
        with self.assertRaises(InvalidSequence):
            utterance.add_audio(0, PCM)

        utterance.accept()
        utterance.add_audio(0, PCM)
        with self.assertRaises(InvalidSequence):
            utterance.begin_finalization(2)
        self.assertIs(utterance.state, UtteranceState.ACTIVE)

        utterance.begin_finalization(1)
        with self.assertRaises(InvalidSequence):
            utterance.add_audio(1, PCM)
        with self.assertRaisesRegex(InvalidSequence, "pending audio"):
            utterance.complete()
        self.assertEqual(utterance.pop_audio(), PendingAudio(0, PCM))
        utterance.complete()
        utterance.cancel()
        utterance.fail()
        self.assertIs(utterance.state, UtteranceState.COMPLETED)

    def test_cancellation_and_failure_cannot_overwrite_terminal_state(self) -> None:
        cases = (("cancel", UtteranceState.CANCELED), ("fail", UtteranceState.FAILED))
        for first, expected in cases:
            with self.subTest(first=first):
                utterance = Utterance(len(PCM), len(PCM))
                utterance.accept()
                utterance.add_audio(0, PCM)
                if first == "cancel":
                    utterance.cancel()
                else:
                    utterance.fail()
                utterance.cancel()
                utterance.fail()
                self.assertIs(utterance.state, expected)
                self.assertEqual(utterance.pending_audio_bytes, 0)
                self.assertIsNone(utterance.pop_audio())
                with self.assertRaises(InvalidSequence):
                    utterance.accept()
                with self.assertRaises(InvalidSequence):
                    utterance.complete()

    def test_pending_audio_limit_counts_bytes_and_preserves_order(self) -> None:
        size = len(PCM)
        utterance = Utterance(max_audio_bytes=4 * size, max_pending_audio_bytes=3 * size)
        utterance.accept()
        utterance.add_audio(0, PCM)
        utterance.add_audio(1, PCM * 2)
        self.assertEqual(utterance.pending_audio_bytes, 3 * size)
        with self.assertRaisesRegex(AudioLimitExceeded, "pending audio buffer"):
            utterance.add_audio(2, PCM)
        self.assertEqual(utterance.chunk_count, 2)
        self.assertEqual(utterance.audio_bytes, 3 * size)

        self.assertEqual(utterance.pop_audio(), PendingAudio(0, PCM))
        utterance.add_audio(2, PCM)
        self.assertEqual(utterance.pop_audio(), PendingAudio(1, PCM * 2))
        with self.assertRaisesRegex(AudioLimitExceeded, "audio duration"):
            utterance.add_audio(3, PCM)
        self.assertEqual(utterance.pop_audio(), PendingAudio(2, PCM))
        self.assertIsNone(utterance.pop_audio())
        self.assertEqual(utterance.pending_audio_bytes, 0)
        self.assertEqual(utterance.audio_bytes, 4 * size)
