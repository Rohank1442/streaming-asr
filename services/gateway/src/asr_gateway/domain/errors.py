"""Name application failures independently of WebSocket and gRPC status mapping.

Transport adapters translate these errors later; domain rules can be exercised
without loading a network server or ASR/VAD runtime.
"""


class InvalidTransition(RuntimeError):
    """A lifecycle operation would violate its state machine."""


class GatewayUnavailable(RuntimeError):
    """The gateway cannot accept work in its current dependency/lifecycle state."""


class GatewayOverloaded(RuntimeError):
    """A finite application resource limit would be exceeded."""


class WorkerFailure(RuntimeError):
    # Carry safe allocator/worker details without importing a network framework.
    def __init__(self, code: str, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.code, self.retryable = code, retryable
