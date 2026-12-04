"""Describe gateway failures and outgoing events without WebSocket dependencies.

The session owner and future utterance pipeline publish events through a narrow
sink. Protocol failures carry the scope and close policy used by transport.
"""

from typing import TypeAlias

Event: TypeAlias = dict[str, str | int | bool]


class SessionError(Exception):
    # Keep public, safe failure details separate from internal exception tracebacks.
    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable

    # Include a session ID only after initialization has successfully assigned one.
    def event(self, session_id: str | None = None) -> Event:
        result: Event = dict(
            type="error",
            code=self.code,
            message=str(self),
            retryable=self.retryable,
            scope="session",
        )
        if session_id is not None:
            result["session_id"] = session_id
        return result


class ClientDisconnected(Exception):
    """The peer disappeared; cancel owned work rather than attempting a drain."""
