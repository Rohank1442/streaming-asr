"""Connect session lifetime to bounded audio/VAD/utterance application services.

G2 injects deterministic fakes in tests. Production has no fallback that accepts
and discards audio; production bootstrap assembles the real speech pipeline.
"""

from collections.abc import Callable
from typing import Protocol

from asr_gateway.domain.protocol import Event
from asr_gateway.domain.session import Session

EventSink = Callable[[Event], None]


class SessionPipeline(Protocol):
    # Stop logical input/output and request cancellation before awaiting physical cleanup.
    def abort(self) -> None: ...

    # Consume ordered PCM under the audio pipeline's bounded ownership rules.
    async def receive_audio(self, pcm: bytes) -> None: ...

    # Return false for an unknown ID; owned terminal IDs are successful no-ops.
    # Implementations emit the single CANCELLED event and suppress a cancelled turn.
    async def cancel_utterance(self, utterance_id: str) -> bool: ...

    # Flush audio and await all terminal utterance events before returning.
    async def finish(self) -> None: ...

    # Let the socket supervisor observe asynchronous consumer/output failures immediately.
    async def wait_failure(self) -> None: ...

    # Cancel surviving work and release ownership; called once, also after finish.
    async def aclose(self) -> None: ...


class PipelineFactory(Protocol):
    # Create isolated resources; publish nothing until receive_audio/finish/cancel.
    # Roll back partially acquired resources if opening fails or is cancelled.
    async def open(self, session: Session, emit: EventSink) -> SessionPipeline: ...
