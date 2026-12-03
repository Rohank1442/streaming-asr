"""Track whether a worker is starting, ready, draining, or stopped.

Admission checks this state before reserving capacity; runtime changes it
during startup, shutdown, and failures.
"""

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

    # Start the process in STARTING so admission stays closed while the model, listener, and
    # optional registration initialize.
    def __init__(self) -> None:
        self._state = WorkerState.STARTING

    # Expose the current worker lifecycle for admission checks, status snapshots, and runtime
    # supervision.
    @property
    def state(self) -> WorkerState:
        return self._state

    # Guard allocation so only a READY worker can reserve capacity for a new utterance.
    def require_ready(self) -> None:
        if self._state is not WorkerState.READY:
            raise WorkerUnavailable(f"worker is {self._state.name.lower()}")

    # Open admission after runtime startup has completed successfully.
    def mark_ready(self) -> None:
        self._transition(WorkerState.READY, WorkerState.STARTING)

    # Close admission while allowing existing utterances to finish during the runtime's shutdown
    # path.
    def start_draining(self) -> None:
        self._transition(WorkerState.DRAINING, WorkerState.READY, WorkerState.DRAINING)

    # Record successful shutdown after the listener and owned utterance work have drained.
    def mark_stopped(self) -> None:
        self._transition(WorkerState.STOPPED, WorkerState.DRAINING, WorkerState.STOPPED)

    # Record startup or runtime failure so the process cannot return to accepting new utterances.
    def mark_failed(self) -> None:
        self._transition(
            WorkerState.FAILED,
            WorkerState.STARTING,
            WorkerState.READY,
            WorkerState.DRAINING,
            WorkerState.FAILED,
        )

    # Check the allowed source states before changing lifecycle. Every public transition uses this
    # guard to enforce the worker state machine.
    def _transition(self, target: WorkerState, *allowed: WorkerState) -> None:
        if self._state not in allowed:
            raise InvalidWorkerTransition(
                f"cannot move worker from {self._state.name} to {target.name}"
            )
        self._state = target
