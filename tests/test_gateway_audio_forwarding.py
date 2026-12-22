"""Verify pre-roll/turn packet continuity, copy accounting and in-flight ownership."""

import unittest

import numpy as np
from asr_gateway.application.audio_buffer import AudioBudget, AudioSpan
from asr_gateway.application.audio_forwarding import WorkerAudioBuffer
from asr_gateway.application.audio_pipeline import AudioPipeline
from asr_gateway.domain.audio import SampleRange
from asr_gateway.domain.errors import GatewayOverloaded


class GatewayAudioForwardingTests(unittest.TestCase):
    def test_long_active_turn_reclaims_audio_before_finalization(self) -> None:
        """Sixty seconds of input must not accumulate until utterance/session cleanup."""
        budget = AudioBudget(32000, 32000)
        account = budget.open_session("s")
        audio = AudioPipeline(account)
        turn = None
        held_packet = None
        forwarded_samples = 0
        peak = 0
        try:
            for _ in range(3000):  # 3000 x 20 ms = 60 seconds, with no artificial stalls.
                audio.push(b"ab" * 320)
                while (frame := audio.pop_frame()) is not None:
                    if turn is None:
                        initial = audio.capture_pre_roll()
                        turn = WorkerAudioBuffer(account, initial.sample_range.start)
                        turn.append(initial)
                        initial.close()
                    else:
                        turn.append(frame.raw)
                    frame.close()
                    while (packet := turn.pop_packet()) is not None:
                        forwarded_samples += packet.raw.sample_range.samples
                        if held_packet is None:
                            held_packet = packet  # Simulate one write retaining its copied payload.
                        else:
                            packet.close()
                peak = max(peak, account.used_bytes)
                # Bound pre-roll backing blocks, incomplete input and one in-flight copy.
                self.assertLessEqual(account.used_bytes, 6400 + 1280 + 1024)
            self.assertEqual(forwarded_samples, 60 * 16000)
            self.assertGreater(peak, 6400)
            self.assertIsNotNone(held_packet)
            before = account.used_bytes
            held_bytes = len(held_packet.pcm)
            held_packet.close()
            self.assertEqual(account.used_bytes, before - held_bytes)
            # The turn and session are still open: release must not depend on finalization.
            self.assertGreater(account.used_bytes, 0)
        finally:
            if held_packet is not None:
                held_packet.close()
            if turn is not None:
                turn.close()
            audio.close()
        self.assertEqual((budget.used_bytes, budget.account_count), (0, 0))

    def test_onset_pre_roll_and_new_frames_forward_once_through_real_tail(self) -> None:
        budget = AudioBudget(32000, 32000)
        account = budget.open_session("s")
        audio = AudioPipeline(account)
        pcm = np.arange(3001, dtype="<i2").tobytes()
        turn = None
        result = bytearray()
        sequences = []
        cursor = 0
        for offset in range(0, len(pcm), 640):
            audio.push(pcm[offset : offset + 640])
            while (frame := audio.pop_frame()) is not None:
                if turn is None:
                    onset = audio.capture_pre_roll()
                    turn = WorkerAudioBuffer(account, onset.sample_range.start)
                    turn.append(onset)
                    onset.close()
                else:
                    turn.append(frame.raw)
                frame.close()
                while (packet := turn.pop_packet()) is not None:
                    self.assertEqual(packet.raw.sample_range.start, cursor)
                    cursor = packet.raw.sample_range.end
                    sequences.append(packet.sequence)
                    result.extend(packet.pcm)
                    self.assertTrue(2 <= len(packet.pcm) <= 640)
                    packet.close()
        audio.finish_input()
        tail = audio.pop_frame()
        turn.append(tail.raw)
        tail.close()
        turn.seal(audio.next_sample)
        while (packet := turn.pop_packet()) is not None:
            self.assertEqual(packet.raw.sample_range.start, cursor)
            cursor = packet.raw.sample_range.end
            sequences.append(packet.sequence)
            result.extend(packet.pcm)
            packet.close()
        self.assertEqual((bytes(result), cursor), (pcm, 3001))
        self.assertEqual(sequences, list(range(turn.packet_count)))
        turn.close()
        audio.close()
        self.assertEqual((budget.used_bytes, budget.account_count), (0, 0))

    def test_failed_packet_copy_keeps_pending_audio_and_sequence_intact(self) -> None:
        budget = AudioBudget(8, 8)
        account = budget.open_session("s")
        span = AudioSpan(account, [account.own(0, b"abcdefgh")], SampleRange(0, 4))
        turn = WorkerAudioBuffer(account, 0)
        turn.append(span)
        with self.assertRaises(GatewayOverloaded):
            turn.pop_packet()
        self.assertEqual((turn.next_unsent_sample, turn.packet_count, budget.used_bytes), (0, 0, 8))
        self.assertEqual(b"".join(span.views()), b"abcdefgh")
        turn.close()
        span.close()
        account.close()

    def test_late_onset_after_pre_roll_wrap_has_no_duplicate_onset_frame(self) -> None:
        budget = AudioBudget(32000, 32000)
        account = budget.open_session("s")
        audio = AudioPipeline(account)
        pcm = np.arange(6144, dtype="<i2").tobytes()
        turn = None
        result = bytearray()
        for offset in range(0, len(pcm), 1024):
            audio.push(pcm[offset : offset + 1024])
            frame = audio.pop_frame()
            if audio.analyzed_sample == 5120:
                onset = audio.capture_pre_roll()
                self.assertEqual(onset.sample_range, SampleRange(1920, 5120))
                turn = WorkerAudioBuffer(account, 1920)
                turn.append(onset)
                onset.close()
            elif turn is not None:
                turn.append(frame.raw)
            frame.close()
            if turn is not None:
                while (packet := turn.pop_packet()) is not None:
                    result.extend(packet.pcm)
                    packet.close()
        self.assertEqual(bytes(result), pcm[1920 * 2 :])
        turn.close()
        audio.close()
        self.assertEqual(budget.used_bytes, 0)

    def test_inflight_packet_survives_buffer_and_session_close(self) -> None:
        budget = AudioBudget(32, 32)
        account = budget.open_session("s")
        span = AudioSpan(account, [account.own(50, b"abcdef")], SampleRange(50, 53))
        turn = WorkerAudioBuffer(account, 50)
        turn.append(span)
        packet = turn.pop_packet()
        self.assertEqual(budget.used_bytes, 12)
        span.close()
        turn.close()
        account.close()
        self.assertEqual((budget.used_bytes, budget.account_count, packet.pcm), (6, 1, b"abcdef"))
        packet.close()
        packet.close()
        self.assertEqual((budget.used_bytes, budget.account_count), (0, 0))

    def test_previous_endpoint_clips_next_onset_while_prior_turn_finalizes(self) -> None:
        budget = AudioBudget(32000, 32000)
        account = budget.open_session("s")
        audio = AudioPipeline(account)
        audio.push(b"ab" * 512)
        first_frame = audio.pop_frame()
        first = WorkerAudioBuffer(account, 0)
        first.append(first_frame.raw)
        first.seal(512)
        first_frame.close()
        audio.push(b"cd" * 512)
        second_frame = audio.pop_frame()
        onset = audio.capture_pre_roll(previous_end=512)
        second = WorkerAudioBuffer(account, 512)
        second.append(onset)
        self.assertEqual(
            (onset.sample_range, b"".join(onset.views())), (SampleRange(512, 1024), b"cd" * 512)
        )
        self.assertEqual(budget.used_bytes, 2048)
        onset.close()
        second_frame.close()
        audio.close()
        self.assertEqual(budget.used_bytes, 2048)
        first.close()
        second.close()
        self.assertEqual(budget.used_bytes, 0)

    def test_duplicate_gap_foreign_audio_and_wrong_endpoint_are_rejected(self) -> None:
        budget = AudioBudget(32, 64)
        account, foreign = budget.open_session("s"), budget.open_session("foreign")
        span = AudioSpan(account, [account.own(5, b"abcd")], SampleRange(5, 7))
        wrong = AudioSpan(foreign, [foreign.own(7, b"ef")], SampleRange(7, 8))
        turn = WorkerAudioBuffer(account, 5)
        turn.append(span)
        for source in (span, wrong):
            with self.assertRaises(ValueError):
                turn.append(source)
        with self.assertRaises(ValueError):
            turn.seal(6)
        turn.seal(7)
        turn.seal(7)
        with self.assertRaises(RuntimeError):
            turn.append(span)
        for maximum in (0, 1601, True):
            with self.assertRaises(ValueError):
                turn.pop_packet(maximum)
        turn.close()
        turn.close()
        span.close()
        wrong.close()
        account.close()
        foreign.close()

    def test_maximum_worker_packet_and_short_tail_preserve_boundaries(self) -> None:
        budget = AudioBudget(10000, 10000)
        account = budget.open_session("s")
        pcm = b"ab" * 1601
        span = AudioSpan(account, [account.own(9, pcm)], SampleRange(9, 1610))
        turn = WorkerAudioBuffer(account, 9)
        turn.append(span)
        turn.seal(1610)
        one, two = turn.pop_packet(1600), turn.pop_packet(1600)
        self.assertEqual((len(one.pcm), len(two.pcm), one.pcm + two.pcm), (3200, 2, pcm))
        self.assertEqual(
            (one.raw.sample_range, two.raw.sample_range),
            (SampleRange(9, 1609), SampleRange(1609, 1610)),
        )
        self.assertIsNone(turn.pop_packet())
        one.close()
        two.close()
        turn.close()
        span.close()
        account.close()
