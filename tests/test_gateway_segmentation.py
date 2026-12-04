"""Test pure probability hysteresis, confirmation and real-sample endpoint rounding."""

import unittest

from asr_gateway.domain.audio import SampleRange
from asr_gateway.domain.segmentation import SpeechBoundary, SpeechDetector


class GatewaySegmentationTests(unittest.TestCase):
    def test_silence_noise_and_intermediate_values_do_not_start_speech(self) -> None:
        detector = SpeechDetector()
        for index, probability in enumerate([0.1, 0.34, 0.4, 0.49] * 20):
            self.assertEqual(
                detector.observe(probability, SampleRange(index * 512, (index + 1) * 512)),
                SpeechBoundary.NONE,
            )
        self.assertFalse(detector.active)

    def test_hysteresis_retains_classification_and_endpoint_rounds_to_512ms(self) -> None:
        detector = SpeechDetector()
        self.assertEqual(detector.observe(0.5, SampleRange(0, 512)), SpeechBoundary.START)
        detector.observe(0.4, SampleRange(512, 1024))
        self.assertEqual(detector.silent_samples, 0)
        for index in range(15):
            result = detector.observe(
                0.1 if index == 0 else 0.4, SampleRange(1024 + index * 512, 1536 + index * 512)
            )
            self.assertEqual(result, SpeechBoundary.NONE)
        self.assertEqual(detector.silent_samples, 7680)
        self.assertEqual(detector.observe(0.4, SampleRange(8704, 9216)), SpeechBoundary.END)
        self.assertFalse(detector.active)

    def test_short_pause_resets_and_final_analysis_padding_is_not_silence(self) -> None:
        detector = SpeechDetector(silence_samples=1024)
        detector.observe(0.9, SampleRange(0, 512))
        detector.observe(0.1, SampleRange(512, 1024))
        detector.observe(0.8, SampleRange(1024, 1536))
        self.assertEqual(detector.silent_samples, 0)
        detector.observe(0.1, SampleRange(1536, 2048))
        self.assertEqual(detector.observe(0.1, SampleRange(2048, 2064)), SpeechBoundary.NONE)
        self.assertEqual(detector.silent_samples, 528)

    def test_onset_confirmation_and_invalid_input_preserve_order(self) -> None:
        detector = SpeechDetector(onset_frames=2)
        for index, probability in enumerate((0.8, 0.4, 0.8)):
            self.assertEqual(
                detector.observe(probability, SampleRange(index * 512, (index + 1) * 512)),
                SpeechBoundary.NONE,
            )
        self.assertEqual(detector.observe(0.8, SampleRange(1536, 2048)), SpeechBoundary.START)
        for probability, position in [
            (float("nan"), SampleRange(2048, 2560)),
            (2.0, SampleRange(2048, 2560)),
            (0.5, SampleRange(2049, 2560)),
        ]:
            with self.assertRaises(ValueError):
                detector.observe(probability, position)
        self.assertEqual(detector.next_sample, 2048)
