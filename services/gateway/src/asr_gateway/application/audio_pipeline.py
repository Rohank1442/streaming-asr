"""Assemble exact real-audio ranges and retain the processed-audio pre-roll.

The event loop pushes bounded PCM, pops one VAD frame and handles its result
before popping another. Pre-roll advances with analysis, not future input.
G4 supplies native probabilities; G5 decides onset/endpoint and owns turn spans.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from asr_gateway.application.audio_buffer import AudioAccount, AudioSpan, PcmLease
from asr_gateway.domain.audio import SampleRange


@dataclass(frozen=True, slots=True)
class VadFrame:
    raw: AudioSpan
    analysis_samples: int
    assembled_ns: int = 0

    # Allocate an independent read-only float32 analysis array; pad only the analysis tail.
    # G4 must hold a bounded VAD-job permit throughout this array's native lifetime.
    def normalized(self) -> NDArray[np.float32]:
        samples = np.zeros(self.analysis_samples, dtype=np.float32)
        cursor = 0
        for view in self.raw.views():
            source = np.frombuffer(view, dtype="<i2")
            np.copyto(samples[cursor : cursor + len(source)], source, casting="safe")
            cursor += len(source)
        samples /= np.float32(32768.0)
        samples.flags.writeable = False
        return samples

    # Release only the frame's raw handles, leaving independent turn/pre-roll ownership intact.
    def close(self) -> None:
        self.raw.close()


class AudioPipeline:
    # The session owns this pipeline; all related turn buffers share its one byte account.
    def __init__(
        self, account: AudioAccount, *, frame_samples: int = 512, pre_roll_samples: int = 3200
    ) -> None:
        if type(frame_samples) is not int or frame_samples <= 0:
            raise ValueError("frame_samples must be a positive integer")
        if type(pre_roll_samples) is not int or pre_roll_samples < 0:
            raise ValueError("pre_roll_samples must be a nonnegative integer")
        self.account = account
        self.profiler = account.budget.profiler
        self.frame_samples = frame_samples
        self.pre_roll_samples = max(frame_samples, pre_roll_samples)
        self.next_sample = 0
        self.analyzed_sample = 0
        self._pending: deque[PcmLease] = deque()
        self._pre_roll: deque[PcmLease] = deque()
        self._roll_samples = 0
        self._finished = False
        self._closed = False

    # Expose real samples still awaiting VAD assembly, excluding any analysis padding.
    @property
    def pending_samples(self) -> int:
        return self.next_sample - self.analyzed_sample

    # Describe the exact processed range available for a subsequent onset snapshot.
    @property
    def pre_roll_range(self) -> SampleRange:
        return SampleRange(self.analyzed_sample - self._roll_samples, self.analyzed_sample)

    # Reserve storage before changing input offsets; rejection never accepts a partial chunk.
    def push(self, pcm: bytes) -> None:
        self.profiler.entry(
            "AudioPipeline",
            "push",
            session_id=self.account.session_id,
            sample_start=self.next_sample,
        )
        self._require_open()
        if self._finished:
            raise RuntimeError("audio input is already finished")
        if not isinstance(pcm, bytes) or not pcm or len(pcm) % 2 or len(pcm) > 3200:
            raise ValueError("PCM input must contain 2-3200 aligned immutable bytes")
        lease = self.account.own(self.next_sample, pcm)
        self._pending.append(lease)
        self.next_sample = lease.sample_range.end
        if self.profiler.enabled:
            self.profiler.record(
                "audio_buffered",
                at_ns=lease.received_ns,
                session_id=self.account.session_id,
                sample_start=lease.sample_range.start,
                sample_end=lease.sample_range.end,
            )
        self.account.log("audio_buffered", lease.sample_range)

    # Pop one complete frame, or the final real remainder only after finish_input.
    def pop_frame(self) -> VadFrame | None:
        self._require_open()
        size = min(self.frame_samples, self.pending_samples)
        if not size or (size < self.frame_samples and not self._finished):
            return None
        position = SampleRange(self.analyzed_sample, self.analyzed_sample + size)
        parts = []
        remaining = size
        while remaining:
            head = self._pending.popleft()
            count = min(remaining, head.sample_range.samples)
            boundary = head.sample_range.start + count
            if count == head.sample_range.samples:
                parts.append(head)
            else:
                parts.append(head.fork(SampleRange(head.sample_range.start, boundary)))
                self._pending.appendleft(head.fork(SampleRange(boundary, head.sample_range.end)))
                head.close()
            remaining -= count
        for part in parts:
            self._pre_roll.append(part.fork())
        self._roll_samples += size
        self.analyzed_sample = position.end
        self._trim_pre_roll()
        self.account.log("audio_frame_ready", position)
        assembled = self.profiler.now()
        if self.profiler.enabled:
            context: dict[str, str | int] = dict(
                session_id=self.account.session_id,
                sample_start=position.start,
                sample_end=position.end,
                frame_sequence=position.start // self.frame_samples,
            )
            self.profiler.record(
                "frame_assembled",
                at_ns=assembled,
                stage="frame_assembly",
                started_ns=min(part.received_ns for part in parts),
                context=context,
            )
            self.profiler.record(
                "frame_backlog",
                at_ns=assembled,
                stage="frame_backlog",
                started_ns=max(part.received_ns for part in parts),
                context=context,
            )
        return VadFrame(AudioSpan(self.account, parts, position), self.frame_samples, assembled)

    # Pin onset pre-roll once; clip against the previous sealed turn so its audio cannot reappear.
    def capture_pre_roll(self, previous_end: int = 0) -> AudioSpan:
        self._require_open()
        if type(previous_end) is not int or not 0 <= previous_end <= self.analyzed_sample:
            raise ValueError("previous endpoint must be a real analyzed sample boundary")
        position = SampleRange(max(previous_end, self.pre_roll_range.start), self.analyzed_sample)
        parts = []
        for part in self._pre_roll:
            start, end = max(position.start, part.sample_range.start), part.sample_range.end
            if start < end:
                parts.append(part.fork(SampleRange(start, end)))
        self.account.log("audio_pre_roll_captured", position)
        return AudioSpan(self.account, parts, position)

    # Seal new input; pop_frame subsequently exposes one last real tail with analysis-only padding.
    def finish_input(self) -> None:
        self._require_open()
        self._finished = True
        self.account.log("audio_input_finished", SampleRange(self.next_sample, self.next_sample))

    # Drop expired idle history; independently held active-turn samples remain alive.
    def _trim_pre_roll(self) -> None:
        while self._roll_samples > self.pre_roll_samples:
            head = self._pre_roll.popleft()
            remove = min(self._roll_samples - self.pre_roll_samples, head.sample_range.samples)
            if remove < head.sample_range.samples:
                self._pre_roll.appendleft(
                    head.fork(SampleRange(head.sample_range.start + remove, head.sample_range.end))
                )
            head.close()
            self._roll_samples -= remove

    # Session close releases pipeline-owned buffers; external frames/packets retain their charges.
    def close(self) -> None:
        if not self._closed:
            self._closed = True
            for queue in (self._pending, self._pre_roll):
                while queue:
                    queue.popleft().close()
            self._roll_samples = 0
            self.account.close()
            self.account.log("audio_pipeline_closed")

    # Prevent reusing offsets or history after session cleanup.
    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("audio pipeline is closed")
