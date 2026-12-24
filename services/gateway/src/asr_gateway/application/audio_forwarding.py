"""Retain one turn's contiguous real PCM and produce bounded worker packets.

This buffer performs no RPC and does not authorize forwarding. G5/G6 call it
only after acceptance, hold each packet through its write and count successful
writes for Finish. Popping a packet is not an acknowledgment from the worker.
"""

from collections import deque
from dataclasses import dataclass

from asr_gateway.application.audio_buffer import AudioAccount, AudioSpan, PcmLease
from asr_gateway.domain.audio import SampleRange


@dataclass(frozen=True, slots=True)
class WorkerPacket:
    sequence: int
    raw: PcmLease
    enqueued_ns: int = 0

    # Borrow exact real bytes while retaining this packet for the whole transport write.
    @property
    def pcm(self) -> bytes:
        return self.raw.payload()

    # Write completion or cancellation releases the owned payload exactly once.
    def close(self) -> None:
        self.raw.close()


class WorkerAudioBuffer:
    # Create an independent receiving/finalizing turn while sharing the session's byte ceiling.
    def __init__(self, account: AudioAccount, start_sample: int) -> None:
        SampleRange(start_sample, start_sample)
        self.account = account
        self.profiler = account.budget.profiler
        self._timings: deque[tuple[int, int]] = deque()
        self.next_unsent_sample = start_sample
        self.buffered_end = start_sample
        self.packet_count = 0
        self._pending: deque[AudioSpan] = deque()
        self._sealed = False
        self._closed = False

    # Reject duplicates, gaps or cross-session input before acquiring any new handles.
    def append(self, span: AudioSpan) -> None:
        self._require_open()
        if self._sealed:
            raise RuntimeError("worker audio is already sealed")
        if span.account is not self.account or span.sample_range.start != self.buffered_end:
            raise ValueError("worker audio must continue the exact same session sample range")
        if span.sample_range.samples:
            self._pending.append(span.fork())
            if self.profiler.enabled:
                self._timings.append((span.sample_range.end, self.profiler.now()))
        self.buffered_end = span.sample_range.end

    # Seal only after all real endpoint samples have arrived; no synthetic VAD padding is admitted.
    def seal(self, end_sample: int) -> None:
        self._require_open()
        if type(end_sample) is not int or end_sample != self.buffered_end:
            raise ValueError("worker endpoint must equal the buffered real audio end")
        self._sealed = True

    # Adapt to the available contiguous PCM, up to the configured cap; never wait to fill it.
    # A 96 ms cap can combine three ready VAD frames, but a lone frame sends immediately.
    # Reserve the copy before moving the queue/cursor; failed copies leave all pending audio intact.
    def pop_packet(self, max_samples: int = 320) -> WorkerPacket | None:
        self._require_open()
        if type(max_samples) is not int or not 1 <= max_samples <= 1600:
            raise ValueError("worker packet size must be 1-1600 samples")
        count = min(max_samples, self.buffered_end - self.next_unsent_sample)
        if not count:
            return None
        position = SampleRange(self.next_unsent_sample, self.next_unsent_sample + count)
        parts = []
        for span in self._pending:
            start, end = (
                max(position.start, span.sample_range.start),
                min(position.end, span.sample_range.end),
            )
            if start < end:
                parts.extend(span.fork_parts(SampleRange(start, end)))
            if span.sample_range.end >= position.end:
                break
        source = AudioSpan(self.account, parts, position)
        try:
            payload = self.account.copy(source)
        finally:
            source.close()
        while self._pending and self._pending[0].sample_range.start < position.end:
            head = self._pending.popleft()
            if head.sample_range.end > position.end:
                self._pending.appendleft(
                    head.fork(SampleRange(position.end, head.sample_range.end))
                )
            head.close()
        self.next_unsent_sample = position.end
        enqueued_ns = self._timings[0][1] if self._timings else 0
        while self._timings and self._timings[0][0] <= position.end:
            self._timings.popleft()
        packet = WorkerPacket(self.packet_count, payload, enqueued_ns)
        self.packet_count += 1
        self.account.log("worker_audio_packet_ready", position)
        return packet

    # Cancel or finish this turn's queued ownership without releasing in-flight packet handles.
    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._timings.clear()
            while self._pending:
                self._pending.popleft().close()

    # Suppress accidental writes or buffer reuse after turn cleanup.
    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("worker audio buffer is closed")
