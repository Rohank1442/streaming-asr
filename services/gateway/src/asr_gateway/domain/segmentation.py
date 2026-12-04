"""Detect acoustic regions with hysteresis and exact real sample counts.

This state machine owns no buffers or workers. It continues through suppressed
speech so cancelled/overloaded turns are not immediately allocated again.
"""

import math
from enum import StrEnum

from asr_gateway.domain.audio import SampleRange


class SpeechBoundary(StrEnum):
    NONE = "none"
    START = "start"
    END = "end"


class SpeechDetector:
    # Keep acoustic classification independent of buffering, allocation and network policy.
    def __init__(
        self,
        onset: float = 0.5,
        offset: float = 0.35,
        onset_frames: int = 1,
        silence_samples: int = 8000,
    ) -> None:
        if not 0 <= offset < onset <= 1:
            raise ValueError("speech thresholds must satisfy 0 <= offset < onset <= 1")
        if any(type(n) is not int or n <= 0 for n in (onset_frames, silence_samples)):
            raise ValueError("confirmation and endpoint counts must be positive integers")
        self.onset, self.offset = onset, offset
        self.onset_frames, self.endpoint_samples = onset_frames, silence_samples
        self.active = self.classified_speech = False
        self.silent_samples = self.next_sample = self._confirmation = 0

    # Between thresholds retain the prior classification; count only real samples toward silence.
    def observe(self, probability: float, position: SampleRange) -> SpeechBoundary:
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("speech probability must be finite and between zero and one")
        if not position.samples or position.start != self.next_sample:
            raise ValueError("VAD ranges must be contiguous nonempty real audio")
        self.next_sample = position.end
        if probability >= self.onset:
            self.classified_speech = True
        elif probability < self.offset:
            self.classified_speech = False
        if not self.active:
            self._confirmation = self._confirmation + 1 if probability >= self.onset else 0
            if self._confirmation >= self.onset_frames:
                self.active = True
                self.silent_samples = 0
                return SpeechBoundary.START
        else:
            self.silent_samples = (
                0 if self.classified_speech else self.silent_samples + position.samples
            )
            if self.silent_samples >= self.endpoint_samples:
                self.active = False
                self._confirmation = self.silent_samples = 0
                return SpeechBoundary.END
        return SpeechBoundary.NONE
