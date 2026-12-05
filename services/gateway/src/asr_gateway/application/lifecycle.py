"""Own gateway process state and report truthful dependency readiness.

Serving the HTTP listener does not imply usable VAD or workers. The event loop
owns dependency snapshots; production also evaluates local status freshness
through a pure provider. Health handlers never perform dependency I/O.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from uuid import uuid4

from asr_gateway.domain.errors import GatewayUnavailable, InvalidTransition

logger = logging.getLogger(__name__)


class GatewayState(StrEnum):
    STARTING = "starting"
    SERVING = "serving"
    DRAINING = "draining"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class DependencyReadiness:
    vad_ready: bool = False
    discovery_synchronized: bool = False
    eligible_workers: int = 0

    # Protect readiness from malformed counts returned by a future dependency monitor.
    def __post_init__(self) -> None:
        if type(self.vad_ready) is not bool or type(self.discovery_synchronized) is not bool:
            raise ValueError("dependency readiness flags must be booleans")
        if type(self.eligible_workers) is not int or self.eligible_workers < 0:
            raise ValueError("eligible_workers must be a nonnegative integer")


@dataclass(frozen=True, slots=True)
class GatewayStatus:
    instance_id: str
    state: GatewayState
    live: bool
    ready: bool
    reasons: tuple[str, ...]


class GatewayLifecycle:
    # Create process-local ownership; default dependencies are explicitly unavailable in G1.
    def __init__(self) -> None:
        self.instance_id = uuid4().hex
        self._state = GatewayState.STARTING
        self._dependencies = DependencyReadiness()
        self._provider: Callable[[], DependencyReadiness] | None = None

    # Bind a pure local provider so status freshness is checked at admission and health reads.
    def set_dependency_provider(self, provider: Callable[[], DependencyReadiness]) -> None:
        if self._state is not GatewayState.STARTING:
            raise InvalidTransition("dependency provider must be bound before startup")
        self._provider = provider

    # Expose state without allowing transport handlers to assign it directly.
    @property
    def state(self) -> GatewayState:
        return self._state

    # Enter HTTP serving only after bootstrap successfully acquires all startup resources.
    def start(self) -> None:
        if self._state is not GatewayState.STARTING:
            raise InvalidTransition("gateway can start only once")
        self._state = GatewayState.SERVING
        self._log("gateway_started")

    # Publish a single event-loop-owned readiness view, rejecting late shutdown updates.
    def update_dependencies(self, readiness: DependencyReadiness) -> None:
        if self._state not in (GatewayState.STARTING, GatewayState.SERVING):
            raise InvalidTransition("cannot update dependencies after gateway shutdown begins")
        previous = self.status()
        self._dependencies = readiness
        if self.status() != previous:
            self._log("gateway_dependencies_changed")

    # Return a pure snapshot without probing VAD, discovery or worker RPCs in health requests.
    def status(self) -> GatewayStatus:
        dependencies = self._provider() if self._provider is not None else self._dependencies
        reasons = []
        if self._state is not GatewayState.SERVING:
            reasons.append(f"gateway_{self._state}")
        if not dependencies.vad_ready:
            reasons.append("vad_not_ready")
        if not dependencies.discovery_synchronized:
            reasons.append("discovery_not_synchronized")
        if not dependencies.eligible_workers:
            reasons.append("no_eligible_workers")
        return GatewayStatus(
            self.instance_id,
            self._state,
            self._state in (GatewayState.SERVING, GatewayState.DRAINING),
            not reasons,
            tuple(reasons),
        )

    # Gate future session/utterance admission on current local readiness.
    def require_ready(self) -> None:
        status = self.status()
        if not status.ready:
            raise GatewayUnavailable(", ".join(status.reasons))

    # Turn readiness off before bootstrap starts releasing resources.
    def begin_draining(self) -> None:
        if self._state in (GatewayState.DRAINING, GatewayState.STOPPED, GatewayState.FAILED):
            return
        if self._state is not GatewayState.SERVING:
            raise InvalidTransition("gateway must be serving before it drains")
        self._state = GatewayState.DRAINING
        self._log("gateway_draining")

    # Mark normal shutdown complete after all owned context managers have closed.
    def stop(self) -> None:
        if self._state is GatewayState.STOPPED:
            return
        if self._state is not GatewayState.DRAINING:
            raise InvalidTransition("gateway must drain before it stops")
        self._state = GatewayState.STOPPED
        self._log("gateway_stopped")

    # Record a startup/runtime/cleanup failure without reviving an already stopped process.
    def fail(self) -> None:
        if self._state not in (GatewayState.FAILED, GatewayState.STOPPED):
            self._state = GatewayState.FAILED
            self._log("gateway_failed", level=logging.ERROR)

    # Keep instance/state context on lifecycle events, with no audio or transcript content.
    def _log(self, event: str, *, level: int = logging.INFO) -> None:
        status = self.status()
        logger.log(
            level,
            event,
            extra={
                "event": event,
                "gateway_instance_id": self.instance_id,
                "state": str(self._state),
                "ready": status.ready,
                "reasons": status.reasons,
            },
        )
