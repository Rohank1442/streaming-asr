"""Name worker failures independently of their gRPC status codes.

Application and inference code raise these errors; grpc_service.py turns
them into clear statuses for the client.
"""


class InvalidAudio(ValueError):
    """The audio format or payload is invalid."""


class InvalidSequence(ValueError):
    """The request would violate the utterance state or message order."""


class AudioLimitExceeded(ValueError):
    """Audio exceeds a configured resource limit."""


class InvalidWorkerTransition(RuntimeError):
    """The requested worker lifecycle transition is invalid."""


class WorkerFull(RuntimeError):
    """All recognition slots are currently reserved."""


class WorkerUnavailable(RuntimeError):
    """The worker is outside its ready state and cannot reserve capacity."""


class RecognitionTimeout(TimeoutError):
    """The caller exceeded the input or finalization time limit."""


class InferenceFailed(RuntimeError):
    """A native recognition operation failed unexpectedly."""


class StreamCreationFailed(InferenceFailed):
    """The worker could not create native state for a new utterance."""
