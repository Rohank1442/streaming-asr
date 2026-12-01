"""Legal lifecycle transitions for one worker process."""

from enum import Enum, auto

from asr_worker.domain.errors import InvalidWorkerTransition, WorkerUnavailable


class WorkerState(Enum):
    STARTING = auto()
    READY = auto()
    DRAINING = auto()
    STOPPED = auto()
    FAILED = auto()


class WorkerLifecycle:
    """Own the state on the event loop and admit new work only when ready."""

    def __init__(self) -> None:
        self._state = WorkerState.STARTING

    @property
    def state(self) -> WorkerState:
        return self._state

    def require_ready(self) -> None:
        if self._state is not WorkerState.READY:
            raise WorkerUnavailable(f"worker is {self._state.name.lower()}")

    def mark_ready(self) -> None:
        self._transition(WorkerState.READY, WorkerState.STARTING)

    def start_draining(self) -> None:
        self._transition(WorkerState.DRAINING, WorkerState.READY, WorkerState.DRAINING)

    def mark_stopped(self) -> None:
        self._transition(WorkerState.STOPPED, WorkerState.DRAINING, WorkerState.STOPPED)

    def mark_failed(self) -> None:
        self._transition(
            WorkerState.FAILED,
            WorkerState.STARTING,
            WorkerState.READY,
            WorkerState.DRAINING,
            WorkerState.FAILED,
        )

    def _transition(self, target: WorkerState, *allowed: WorkerState) -> None:
        if self._state not in allowed:
            raise InvalidWorkerTransition(
                f"cannot move worker from {self._state.name} to {target.name}"
            )
        self._state = target
