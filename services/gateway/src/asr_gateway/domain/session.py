"""Describe a client's audio contract and legal session lifecycle.

The Session Manager will own these objects on the event loop. This module
defines transitions only; it does not create sockets, tasks or audio buffers.
"""

from dataclasses import dataclass, field
from enum import StrEnum

from asr_gateway.domain.errors import InvalidTransition


@dataclass(frozen=True, slots=True)
class AudioFormat:
    sample_rate_hz: int = 16000
    channels: int = 1
    encoding: str = "pcm_s16le"

    # Reject unsupported audio before creating session resources.
    def __post_init__(self) -> None:
        if (
            type(self.sample_rate_hz) is not int
            or self.sample_rate_hz != 16000
            or type(self.channels) is not int
            or self.channels != 1
            or self.encoding != "pcm_s16le"
        ):
            raise ValueError("expected mono 16 kHz PCM16 little-endian audio")


class SessionState(StrEnum):
    CONNECTED = "connected"
    LISTENING = "listening"
    CLOSING = "closing"
    CLOSED = "closed"


@dataclass(slots=True)
class Session:
    session_id: str
    audio_format: AudioFormat = field(default_factory=AudioFormat)
    _state: SessionState = field(default=SessionState.CONNECTED, init=False)

    # Require a usable identifier before another component attaches resources.
    def __post_init__(self) -> None:
        if not self.session_id:
            raise ValueError("session_id must be nonempty")

    # Expose lifecycle state without allowing direct state replacement.
    @property
    def state(self) -> SessionState:
        return self._state

    # Successful client initialization permits the later audio receive pipeline.
    def start_listening(self) -> None:
        if self._state is not SessionState.CONNECTED:
            raise InvalidTransition("only a connected session can start listening")
        self._state = SessionState.LISTENING

    # Stop accepting input; repeated disconnect/shutdown requests remain harmless.
    def start_closing(self) -> None:
        if self._state is not SessionState.CLOSED:
            self._state = SessionState.CLOSING

    # Mark closure only after the owner has entered its cleanup path.
    def close(self) -> None:
        if self._state is SessionState.CLOSED:
            return
        if self._state is not SessionState.CLOSING:
            raise InvalidTransition("session must be closing before it closes")
        self._state = SessionState.CLOSED
