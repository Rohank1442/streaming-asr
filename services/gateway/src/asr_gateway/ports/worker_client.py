"""Describe an utterance RPC independently of gRPC generated message classes.

The infrastructure worker adapter maps these operations to existing worker messages. An
utterance's session and attempt identity remain local to the gateway.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Literal, Protocol

from asr_gateway.domain.session import AudioFormat
from asr_gateway.domain.worker_snapshot import WorkerEndpoint, WorkerSnapshot


@dataclass(frozen=True, slots=True)
class WorkerEvent:
    utterance_id: str
    kind: Literal["accepted", "partial", "final"]
    text: str = ""


class UtteranceCall(Protocol):
    # Write one allocated stream's explicitly sequenced PCM chunk after acceptance.
    async def send_audio(self, sequence: int, pcm: bytes) -> None: ...

    # Write the expected count, half-close input and leave response reading active.
    async def finish(self, expected_chunk_count: int) -> None: ...

    # Stream accepted/transcript events; exhaust successfully only on final plus OK.
    def events(self) -> AsyncIterator[WorkerEvent]: ...

    # Cancel an attempt/RPC; the worker retains responsibility for physical cleanup.
    def cancel(self) -> None: ...


class WorkerClient(Protocol):
    # Open an RPC and send Allocate; its events subsequently carry acceptance or failure.
    # This deadline covers the whole RPC; the allocator separately bounds acceptance wait.
    async def allocate(
        self,
        endpoint: WorkerEndpoint,
        utterance_id: str,
        audio_format: AudioFormat,
        rpc_timeout_seconds: float,
    ) -> UtteranceCall: ...

    # Poll the existing unary status method using caller-bounded deadlines.
    async def get_status(
        self,
        endpoint: WorkerEndpoint,
        timeout_seconds: float,
    ) -> WorkerSnapshot: ...
