"""Describe accepted placement independently of the G7 scheduler implementation.

The allocator owns attempts and consumes acceptance. Return that same response
iterator, positioned after acceptance; do not create a second response reader.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from asr_gateway.domain.allocation_budget import AllocationBudget
from asr_gateway.domain.session import AudioFormat
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_gateway.ports.worker_client import UtteranceCall, WorkerEvent


@dataclass(frozen=True, slots=True)
class AcceptedUtterance:
    utterance_id: str
    attempt_id: str
    endpoint: WorkerEndpoint
    call: UtteranceCall
    events: AsyncIterator[WorkerEvent]


class UtteranceAllocator(Protocol):
    # Return only after acceptance within the monotonic deadline; clean abandoned attempts.
    # Whole-RPC lifetime is distinct from the short allocation/acceptance budget.
    async def allocate(
        self,
        utterance_id: str,
        audio_format: AudioFormat,
        *,
        budget: AllocationBudget,
        rpc_timeout_seconds: float,
    ) -> AcceptedUtterance: ...
