"""Describe session-isolated VAD without exposing ONNX or executor types.

Adapters own bounded native execution and safe asynchronous closure. Callers
submit owned real-audio frames; normalization happens inside a reserved job.
"""

from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from asr_gateway.application.audio_pipeline import VadFrame


class VadSession(Protocol):
    # Fork the caller's real frame, then normalize within a bounded native job.
    # The caller still owns its frame; cancellation cannot release the native job's fork.
    async def probability(self, frame: "VadFrame") -> float: ...

    # Wait for owned native work before releasing recurrent state.
    async def aclose(self) -> None: ...


class VadProvider(Protocol):
    # Create an independent session handle behind a shared, validated model adapter.
    async def open_session(self, session_id: str) -> VadSession: ...


class NativeVadStream(Protocol):
    # Execute synchronously on the dedicated executor, with independent recurrent state.
    def probability(self, samples: NDArray[np.float32]) -> float: ...

    # Destroy stream state after its last native call returns.
    def close(self) -> None: ...


class NativeVadModel(Protocol):
    # Share the immutable model/session, never a mutable convenience wrapper's stream state.
    def open_stream(self) -> NativeVadStream: ...

    # Release the shared runtime only after all stream owners finish.
    def close(self) -> None: ...
