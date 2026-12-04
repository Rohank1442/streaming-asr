"""Represent real audio positions as half-open sample ranges.

Offsets count mono 16 kHz samples, never bytes or VAD padding. The same range
travels through framing, pre-roll and worker packets to expose gaps/duplicates.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SampleRange:
    start: int
    end: int

    # Reject ambiguous offsets before they participate in buffer ownership.
    def __post_init__(self) -> None:
        if type(self.start) is not int or type(self.end) is not int:
            raise ValueError("sample offsets must be integers")
        if self.start < 0 or self.end < self.start:
            raise ValueError("sample range must be nonnegative and ordered")

    # Keep sample arithmetic distinct from PCM16 storage accounting.
    @property
    def samples(self) -> int:
        return self.end - self.start

    # One real mono PCM16 sample occupies exactly two bytes.
    @property
    def byte_count(self) -> int:
        return self.samples * 2
