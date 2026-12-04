"""Describe session-isolated VAD without exposing ONNX or executor types.

Adapters own bounded native execution and safe asynchronous closure. Callers
submit ordered normalized samples and receive speech probabilities.
"""

from collections.abc import Sequence
from typing import Protocol


class VadSession(Protocol):
    # Estimate speech for one frame while updating only this session's recurrent state.
    async def probability(self, samples: Sequence[float]) -> float: ...

    # Wait for owned native work before releasing recurrent state.
    async def aclose(self) -> None: ...


class VadProvider(Protocol):
    # Create an independent session handle behind a shared, validated model adapter.
    async def open_session(self, session_id: str) -> VadSession: ...
