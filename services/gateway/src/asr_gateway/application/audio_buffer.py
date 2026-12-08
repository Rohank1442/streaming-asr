"""Own immutable PCM storage under atomic session and process byte ceilings.

Leases share backing blocks without charging twice. A sliced view pins its full
backing block, which remains fully charged until its last lease closes. Copies
reserve additional capacity before allocation; closing a session never frees
storage still held by a frame, pending turn or in-flight worker packet.
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import monotonic

from asr_gateway.domain.audio import SampleRange
from asr_gateway.domain.errors import GatewayOverloaded
from asr_gateway.profiling import LatencyProfiler

logger = logging.getLogger(__name__)


class AudioBudget:
    # Construct one event-loop-owned budget shared by all gateway audio accounts.
    def __init__(
        self,
        session_limit: int,
        global_limit: int,
        *,
        instance_id: str | None = None,
        profiler: LatencyProfiler | None = None,
    ) -> None:
        if any(type(n) is not int or n <= 0 or n % 2 for n in (session_limit, global_limit)):
            raise ValueError("audio ceilings must be positive aligned byte counts")
        if global_limit < session_limit:
            raise ValueError("global ceiling must accommodate one session")
        self.session_limit, self.global_limit = session_limit, global_limit
        self.instance_id = instance_id
        self.profiler = profiler if profiler is not None else LatencyProfiler()
        self.used_bytes = 0
        self._accounts: dict[str, AudioAccount] = {}
        self._retained_at: dict[int, float] = {}

    # Measure real retained backing-block age, including in-flight native and transport forks.
    @property
    def oldest_age_seconds(self) -> float:
        return max(0, monotonic() - min(self._retained_at.values())) if self._retained_at else 0

    # Retain closed accounts with live leases so IDs cannot acquire duplicate budgets.
    @property
    def account_count(self) -> int:
        return len(self._accounts)

    # Give one session one authoritative accounting owner; no asynchronous reservation race.
    def open_session(self, session_id: str) -> "AudioAccount":
        if not session_id or session_id in self._accounts:
            raise ValueError("audio session ID must be nonempty and unique")
        account = AudioAccount(self, session_id)
        self._accounts[session_id] = account
        return account


class AudioAccount:
    # Accounts are created by AudioBudget.open_session, not independently by consumers.
    def __init__(self, budget: AudioBudget, session_id: str) -> None:
        self.budget, self.session_id = budget, session_id
        self.used_bytes = 0
        self._closed = False

    # Adopt immutable incoming PCM without copying transport-owned bytes.
    def own(self, start: int, pcm: bytes) -> "PcmLease":
        if not isinstance(pcm, bytes) or not pcm or len(pcm) % 2:
            raise ValueError("owned PCM must be nonempty immutable aligned bytes")
        position = SampleRange(start, start + len(pcm) // 2)
        return self._create(position, lambda: pcm)

    # Charge a distinct contiguous raw copy while its source leases are still charged.
    def copy(self, span: "AudioSpan") -> "PcmLease":
        if span.account is not self or not span.sample_range.samples:
            raise ValueError("copy must contain this account's real samples")
        return self._create(span.sample_range, lambda: b"".join(span.views()))

    # Check both ceilings before mutating either counter or allocating a raw copy.
    def _create(self, position: SampleRange, build: Callable[[], bytes]) -> "PcmLease":
        size = position.byte_count
        if self._closed:
            raise RuntimeError("audio account is closed")
        if (
            self.used_bytes + size > self.budget.session_limit
            or self.budget.used_bytes + size > self.budget.global_limit
        ):
            logger.warning(
                "retained PCM reservation exceeds its byte ceiling",
                extra={
                    "event": "audio_capacity_exhausted",
                    "session_id": self.session_id,
                    "retained_audio_bytes": self.used_bytes,
                    "aggregate_audio_bytes": self.budget.used_bytes,
                    "requested_audio_bytes": size,
                    "session_audio_limit_bytes": self.budget.session_limit,
                    "aggregate_audio_limit_bytes": self.budget.global_limit,
                },
            )
            self.log("audio_budget_exhausted", position)
            raise GatewayOverloaded("retained PCM exceeds the session or gateway byte ceiling")
        self.used_bytes += size
        self.budget.used_bytes += size
        try:
            pcm = build()
            if len(pcm) != size:
                raise ValueError("PCM copy does not match its sample range")
            block = _Block(self, pcm, position)
            block.received_ns = self.budget.profiler.now()
            lease = PcmLease(block, position)
            self.budget._retained_at[id(block)] = monotonic()
        except BaseException:
            self._release(size)
            raise
        self.log("audio_storage_reserved", position)
        return lease

    # A backing block calls this only when its final lease closes.
    def _release(self, size: int, block_id: int | None = None) -> None:
        if size > self.used_bytes:
            raise RuntimeError("audio accounting underflow")
        self.used_bytes -= size
        self.budget.used_bytes -= size
        if block_id is not None:
            self.budget._retained_at.pop(block_id)
        if self._closed and self.used_bytes == 0:
            self.budget._accounts.pop(self.session_id)
        self.log("audio_storage_released")

    # Forbid new raw storage but retain accounting for externally held native/transport work.
    def close(self) -> None:
        if not self._closed:
            self._closed = True
            if not self.used_bytes:
                self.budget._accounts.pop(self.session_id)

    # Expose physical retained PCM and exact real offsets without logging audio content.
    def log(self, event: str, position: SampleRange | None = None) -> None:
        context: dict[str, str | int | None] = {
            "event": event,
            "session_id": self.session_id,
            "gateway_instance_id": self.budget.instance_id,
            "retained_audio_bytes": self.used_bytes,
            "aggregate_audio_bytes": self.budget.used_bytes,
        }
        if position is not None:
            context.update(sample_start=position.start, sample_end=position.end)
        logger.debug(event, extra=context)


@dataclass(slots=True)
class _Block:
    account: AudioAccount
    pcm: bytes
    position: SampleRange
    references: int = 0
    received_ns: int = 0


class PcmLease:
    # Share one backing block; each returned lease has one explicit close owner.
    def __init__(self, block: _Block, position: SampleRange) -> None:
        if (
            not position.samples
            or position.start < block.position.start
            or position.end > block.position.end
        ):
            raise ValueError("lease must be a nonempty range within its backing block")
        self.account, self.sample_range = block.account, position
        self._block: _Block | None = block
        block.references += 1

    # Borrow a read-only view; callers must keep this lease alive for the entire borrow.
    @property
    def received_ns(self) -> int:
        """Preserve the source storage receipt time across zero-copy forks."""
        return self._require_open().received_ns

    # Borrow a read-only view; callers must keep this lease alive for the entire borrow.
    def view(self) -> memoryview:
        block = self._require_open()
        start = (self.sample_range.start - block.position.start) * 2
        return memoryview(block.pcm)[start : start + self.sample_range.byte_count]

    # Borrow a contiguous bytes payload only when the lease covers its full backing block.
    def payload(self) -> bytes:
        block = self._require_open()
        if self.sample_range != block.position:
            raise ValueError("partial lease requires an explicitly accounted copy")
        return block.pcm

    # Create an independently owned subrange without copying or charging the block again.
    def fork(self, position: SampleRange | None = None) -> "PcmLease":
        block = self._require_open()
        position = self.sample_range if position is None else position
        if position.start < self.sample_range.start or position.end > self.sample_range.end:
            raise ValueError("fork must stay within its source lease")
        return PcmLease(block, position)

    # Closing a handle twice is harmless; the last reference releases physical storage once.
    def close(self) -> None:
        block, self._block = self._block, None
        if block is not None:
            block.references -= 1
            if not block.references:
                block.account._release(len(block.pcm), id(block))

    # Refuse use-after-close rather than serving samples whose accounting was released.
    def _require_open(self) -> _Block:
        if self._block is None:
            raise RuntimeError("PCM lease is closed")
        return self._block


class AudioSpan:
    # Transfer ownership of contiguous leases, or represent an empty range without PCM.
    def __init__(
        self, account: AudioAccount, parts: Sequence[PcmLease], position: SampleRange
    ) -> None:
        cursor = position.start
        for part in parts:
            if part.account is not account or part.sample_range.start != cursor:
                raise ValueError("audio span must use contiguous samples from one session")
            part.view()
            cursor = part.sample_range.end
        if cursor != position.end:
            raise ValueError("audio span does not cover its declared range")
        self.account, self.sample_range = account, position
        self._parts = tuple(parts)
        self._closed = False

    # Borrow read-only source views while retaining this span for their complete lifetime.
    def views(self) -> tuple[memoryview, ...]:
        if self._closed:
            raise RuntimeError("audio span is closed")
        return tuple(part.view() for part in self._parts)

    # Independently pin any contiguous subrange, sharing the existing charged storage.
    def fork(self, position: SampleRange | None = None) -> "AudioSpan":
        position = self.sample_range if position is None else position
        return AudioSpan(self.account, self.fork_parts(position), position)

    # Return new owned handles when a queue needs to split or combine contiguous spans.
    def fork_parts(self, position: SampleRange | None = None) -> list[PcmLease]:
        self.views()
        position = self.sample_range if position is None else position
        if position.start < self.sample_range.start or position.end > self.sample_range.end:
            raise ValueError("span fork must stay within its source")
        parts = []
        for part in self._parts:
            start = max(position.start, part.sample_range.start)
            end = min(position.end, part.sample_range.end)
            if start < end:
                parts.append(part.fork(SampleRange(start, end)))
        return parts

    # Free all owned handles without affecting sibling pre-roll/frame/worker references.
    def close(self) -> None:
        if not self._closed:
            self._closed = True
            for part in self._parts:
                part.close()
            self._parts = ()
