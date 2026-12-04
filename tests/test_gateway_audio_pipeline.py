"""Test exact framing, normalization, rolling history and real end-of-input tails."""

import random
import unittest

import numpy as np
from asr_gateway.application.audio_buffer import AudioBudget
from asr_gateway.application.audio_pipeline import AudioPipeline
from asr_gateway.domain.audio import SampleRange
from asr_gateway.domain.errors import GatewayOverloaded


class GatewayAudioPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.budget = AudioBudget(32000, 64000)
        self.account = self.budget.open_session("s")
        self.audio = AudioPipeline(self.account)
        self.addCleanup(self.audio.close)

    def test_four_twenty_ms_chunks_make_two_frames_and_a_remainder(self) -> None:
        pcm = np.arange(1280, dtype="<i2").tobytes()
        for offset in range(0, len(pcm), 640):
            self.audio.push(pcm[offset : offset + 640])
        first, second = self.audio.pop_frame(), self.audio.pop_frame()
        self.assertEqual(first.raw.sample_range, SampleRange(0, 512))
        self.assertEqual(second.raw.sample_range, SampleRange(512, 1024))
        self.assertEqual((self.audio.pending_samples, self.audio.pop_frame()), (256, None))
        self.assertEqual(b"".join(first.raw.views()) + b"".join(second.raw.views()), pcm[:2048])
        first.close()
        second.close()

    def test_arbitrary_chunk_boundaries_reconstruct_every_real_sample(self) -> None:
        rng = random.Random(72)
        pcm = np.arange(10137, dtype="<i2").tobytes()
        cursor, result = 0, bytearray()
        previous_end = 0
        while cursor < len(pcm):
            size = min(rng.randint(1, 1600) * 2, len(pcm) - cursor)
            self.audio.push(pcm[cursor : cursor + size])
            cursor += size
            while (frame := self.audio.pop_frame()) is not None:
                self.assertEqual(frame.raw.sample_range.start, previous_end)
                previous_end = frame.raw.sample_range.end
                result.extend(b"".join(frame.raw.views()))
                frame.close()
        self.audio.finish_input()
        tail = self.audio.pop_frame()
        self.assertEqual(tail.raw.sample_range, SampleRange(previous_end, len(pcm) // 2))
        result.extend(b"".join(tail.raw.views()))
        tail.close()
        self.assertEqual(bytes(result), pcm)
        self.assertIsNone(self.audio.pop_frame())

    def test_normalization_is_little_endian_float32_and_padding_is_analysis_only(self) -> None:
        pcm = b"\x00\x80\xff\x7f\x00\x00\x00\x40"
        self.audio.push(pcm)
        self.assertIsNone(self.audio.pop_frame())
        self.audio.finish_input()
        self.audio.finish_input()
        frame = self.audio.pop_frame()
        samples = frame.normalized()
        self.assertEqual(
            (samples.dtype, samples.shape, samples.flags.writeable),
            (np.dtype("float32"), (512,), False),
        )
        np.testing.assert_array_equal(samples[:4], [-1, 32767 / 32768, 0, 0.5])
        np.testing.assert_array_equal(samples[4:], np.zeros(508, dtype=np.float32))
        self.assertEqual(
            (frame.raw.sample_range, b"".join(frame.raw.views())), (SampleRange(0, 4), pcm)
        )
        self.assertEqual(self.account.used_bytes, len(pcm))
        frame.close()
        self.assertIsNone(self.audio.pop_frame())
        with self.assertRaises(RuntimeError):
            self.audio.push(b"xx")

    def test_pre_roll_tracks_processed_audio_and_wraps_without_future_input(self) -> None:
        pcm = np.arange(12000, dtype="<i2").tobytes()
        for start in range(0, 10000, 1024):
            self.audio.push(pcm[start : start + 1024])
            frame = self.audio.pop_frame()
            frame.close()
        processed = self.audio.analyzed_sample
        self.audio.push(pcm[10240:12288])
        self.assertEqual(self.audio.pre_roll_range, SampleRange(processed - 3200, processed))
        snapshot = self.audio.capture_pre_roll()
        self.assertEqual(b"".join(snapshot.views()), pcm[(processed - 3200) * 2 : processed * 2])
        clipped = self.audio.capture_pre_roll(previous_end=processed - 100)
        self.assertEqual(clipped.sample_range, SampleRange(processed - 100, processed))
        self.assertEqual(b"".join(clipped.views()), pcm[(processed - 100) * 2 : processed * 2])
        snapshot.close()
        clipped.close()

    def test_pre_roll_shares_storage_and_survives_session_close_with_held_frame(self) -> None:
        self.audio.push(b"x\0" * 512)
        frame = self.audio.pop_frame()
        snapshot = self.audio.capture_pre_roll()
        self.assertEqual(self.account.used_bytes, 1024)
        self.audio.close()
        self.assertEqual((self.budget.used_bytes, self.budget.account_count), (1024, 1))
        frame.close()
        self.assertEqual(self.budget.used_bytes, 1024)
        snapshot.close()
        self.assertEqual((self.budget.used_bytes, self.budget.account_count), (0, 0))

    def test_overflow_never_advances_offsets_or_discards_pending_audio(self) -> None:
        for _ in range(10):
            self.audio.push(b"ab" * 1600)
        self.assertEqual((self.audio.next_sample, self.budget.used_bytes), (16000, 32000))
        with self.assertRaises(GatewayOverloaded):
            self.audio.push(b"cd")
        self.assertEqual((self.audio.next_sample, self.audio.pending_samples), (16000, 16000))
        frame = self.audio.pop_frame()
        self.assertEqual(b"".join(frame.raw.views()), b"ab" * 512)
        frame.close()

    def test_expiring_idle_history_never_frees_a_pending_turns_samples(self) -> None:
        self.audio.push(b"ab" * 512)
        frame = self.audio.pop_frame()
        pending_turn = self.audio.capture_pre_roll()
        frame.close()
        for _ in range(10):
            self.audio.push(b"cd" * 512)
            current = self.audio.pop_frame()
            current.close()
        self.assertGreater(self.audio.pre_roll_range.start, pending_turn.sample_range.end)
        self.assertEqual(b"".join(pending_turn.views()), b"ab" * 512)
        self.audio.close()
        self.assertEqual(self.budget.used_bytes, 1024)
        pending_turn.close()
        self.assertEqual(self.budget.used_bytes, 0)

    def test_empty_end_invalid_chunks_and_short_pre_roll_keep_onset_frame(self) -> None:
        for pcm in (b"", b"x", b"x" * 3202, bytearray(b"xx")):
            with self.assertRaises(ValueError):
                self.audio.push(pcm)
        self.audio.finish_input()
        self.assertIsNone(self.audio.pop_frame())
        self.assertEqual(self.budget.used_bytes, 0)
        other = AudioPipeline(self.budget.open_session("other"), pre_roll_samples=1)
        other.push(b"ab" * 512)
        frame = other.pop_frame()
        snapshot = other.capture_pre_roll()
        self.assertEqual(snapshot.sample_range, SampleRange(0, 512))
        snapshot.close()
        frame.close()
        other.close()
