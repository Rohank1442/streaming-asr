"""Define a speech turn's lifecycle independently of worker stream internals.

An endpoint may occur during allocation, so finish intent survives until
acceptance. Terminal states are irreversible and cleanup calls are idempotent.
"""

from dataclasses import dataclass, field
from enum import StrEnum

from asr_gateway.domain.errors import InvalidTransition


class UtteranceState(StrEnum):
    CREATED = "created"
    ALLOCATING = "allocating"
    ACTIVE = "active"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    # Let orchestration suppress late work without enumerating terminal outcomes itself.
    @property
    def is_terminal(self) -> bool:
        return self in (self.COMPLETED, self.FAILED, self.CANCELLED)


@dataclass(slots=True)
class Utterance:
    session_id: str
    utterance_id: str
    _state: UtteranceState = field(default=UtteranceState.CREATED, init=False)
    _finish_pending: bool = field(default=False, init=False)

    # Both IDs are required to route interleaved turns to the correct client session.
    def __post_init__(self) -> None:
        if not self.session_id or not self.utterance_id:
            raise ValueError("session_id and utterance_id must be nonempty")

    # Expose current state to the event-loop owner.
    @property
    def state(self) -> UtteranceState:
        return self._state

    # Preserve endpoint intent while awaiting the worker acceptance guarantee.
    @property
    def finish_pending(self) -> bool:
        return self._finish_pending

    # Enter allocation once; worker retries belong to that single logical operation.
    def start_allocating(self) -> None:
        self._transition(UtteranceState.ALLOCATING, UtteranceState.CREATED)

    # Acceptance activates forwarding or immediate draining if the endpoint already arrived.
    def accept(self) -> None:
        target = UtteranceState.FINALIZING if self._finish_pending else UtteranceState.ACTIVE
        self._transition(target, UtteranceState.ALLOCATING)

    # Seal the turn, deferring native Finish until acceptance and pending writes have drained.
    def request_finish(self) -> None:
        if self._state is UtteranceState.FINALIZING:
            return
        if self._state is UtteranceState.ALLOCATING:
            self._finish_pending = True
        elif self._state is UtteranceState.ACTIVE:
            self._state = UtteranceState.FINALIZING
            self._finish_pending = True
        else:
            raise InvalidTransition("only an allocating or active utterance can finish")

    # Successful completion requires finalization; transport confirms final plus OK before this.
    def complete(self) -> None:
        self._transition(UtteranceState.COMPLETED, UtteranceState.FINALIZING)

    # Repeated cancellation must not overwrite a previously established terminal outcome.
    def cancel(self) -> None:
        if not self._state.is_terminal:
            self._state = UtteranceState.CANCELLED

    # Preserve completed/cancelled outcomes when a sibling failure reaches cleanup later.
    def fail(self) -> None:
        if not self._state.is_terminal:
            self._state = UtteranceState.FAILED

    # Centralize legal predecessor checks for non-idempotent lifecycle operations.
    def _transition(self, target: UtteranceState, expected: UtteranceState) -> None:
        if self._state is not expected:
            raise InvalidTransition(f"cannot move utterance from {self._state} to {target}")
        self._state = target
