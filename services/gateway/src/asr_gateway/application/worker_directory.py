"""Own synchronized membership, generation-safe status samples and local eligibility.

The event loop atomically replaces membership. Failed/obsolete polls cannot
restore status for a removed or restarted worker. Discovery uncertainty clears
eligibility but preserves healthy RPC channels until authoritative removal.
No local observation reserves or decrements remote inference capacity.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace

from asr_gateway.config import GatewaySettings
from asr_gateway.domain.scheduling import RoundRobin
from asr_gateway.domain.worker_snapshot import WorkerEndpoint, WorkerSnapshot, WorkerState
from asr_gateway.metrics import GatewayMetrics
from asr_gateway.ports.discovery import DiscoveryView

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PollTicket:
    endpoint: WorkerEndpoint
    generation: int
    serial: int
    started_at: float


class WorkerDirectory:
    # Inject physical channel retirement, keeping application code independent of gRPC.
    def __init__(
        self,
        settings: GatewaySettings,
        clock: Callable[[], float],
        retire: Callable[[WorkerEndpoint], None],
        *,
        metrics: GatewayMetrics | None = None,
    ) -> None:
        self.settings, self.clock, self.retire = settings, clock, retire
        self.metrics = metrics
        self.synchronized = False
        self.revision = 0
        self.reason = "discovery_starting"
        self.selector = RoundRobin()
        self._members: dict[WorkerEndpoint, int] = {}
        self._samples: dict[WorkerEndpoint, WorkerSnapshot] = {}
        self._latest: dict[WorkerEndpoint, int] = {}
        self._generation = self._serial = 0

    # Expose an immutable stable membership order for bounded polling and diagnostics.
    @property
    def members(self) -> tuple[WorkerEndpoint, ...]:
        return tuple(sorted(self._members, key=lambda worker: (worker.instance_id, worker.address)))

    # Validate a complete view before replacing it; never silently truncate an oversized pool.
    def apply(self, view: DiscoveryView) -> None:
        if not view.synchronized:
            self.uncertain(view.reason or "discovery_uncertain")
            return
        if len(view.workers) > self.settings.max_worker_entries or len(
            {worker.instance_id for worker in view.workers}
        ) != len(view.workers):
            self.uncertain("invalid_or_oversized_membership")
            return
        workers = set(view.workers)
        for endpoint in set(self._members) - workers:
            self.retire(endpoint)
            self._members.pop(endpoint)
            self._samples.pop(endpoint, None)
            self._latest.pop(endpoint, None)
        for endpoint in workers - set(self._members):
            self._generation += 1
            self._members[endpoint] = self._generation
        self.synchronized, self.revision, self.reason = True, view.revision, ""
        self._log("discovery_synchronized")

    # Lose admission immediately without interpreting registry outage as active-RPC failure.
    def uncertain(self, reason: str) -> None:
        self.synchronized, self.reason = False, reason
        self._samples.clear()
        self._latest.clear()
        for endpoint in self._members:
            self._generation += 1
            self._members[endpoint] = self._generation
        self._log("discovery_uncertain")

    # Capture membership identity across awaits; obsolete accepted attempts must be cancelled.
    def generation(self, endpoint: WorkerEndpoint) -> int | None:
        return self._members.get(endpoint) if self.synchronized else None

    # Recheck membership, without rejecting an accepted call because its own slot made status full.
    def is_current(self, endpoint: WorkerEndpoint, generation: int) -> bool:
        return self.synchronized and self._members.get(endpoint) == generation

    # Tag poll start and order locally because GetStatus publishes neither identity nor sequence.
    def begin_poll(self, endpoint: WorkerEndpoint) -> PollTicket | None:
        generation = self.generation(endpoint)
        if generation is None:
            return None
        self._serial += 1
        self._latest[endpoint] = self._serial
        return PollTicket(endpoint, generation, self._serial, self.clock())

    # Apply the latest poll for this membership generation; failures remove reachability.
    def complete_poll(self, ticket: PollTicket, snapshot: WorkerSnapshot | None) -> bool:
        if (
            not self.is_current(ticket.endpoint, ticket.generation)
            or self._latest.get(ticket.endpoint) != ticket.serial
        ):
            return False
        if snapshot is None or snapshot.endpoint != ticket.endpoint:
            self.invalidate(ticket.endpoint)
        else:
            self._samples[ticket.endpoint] = replace(snapshot, sampled_at=ticket.started_at)
        return True

    # An explicit admission/transport failure requires a fresh successful status before reuse.
    def invalidate(self, endpoint: WorkerEndpoint) -> None:
        self._samples.pop(endpoint, None)
        self._latest.pop(endpoint, None)

    # Filter entirely from local snapshots; no network, remote reservation or invented metadata.
    def eligible(self) -> tuple[WorkerEndpoint, ...]:
        if not self.synchronized:
            return ()
        now, max_age = self.clock(), self.settings.status_max_age_ms / 1000
        return tuple(
            endpoint
            for endpoint in self.members
            if (sample := self._samples.get(endpoint)) is not None
            and 0 <= now - sample.sampled_at <= max_age
            and sample.state is WorkerState.READY
            and sample.occupied_slots < sample.capacity
        )

    # Advance stable round robin among eligible workers, excluding all already-tried instances.
    def select(self, excluded: set[str]) -> WorkerEndpoint | None:
        return self.selector.choose(self.eligible(), excluded)

    # Report freshness locally without exposing worker identities as metric labels.
    def resource_counts(self) -> dict[str, float]:
        return {
            "worker_status_samples": len(self._samples),
            "worker_status_max_age_seconds": max(
                (max(0, self.clock() - sample.sampled_at) for sample in self._samples.values()),
                default=0,
            ),
        }

    # Expose membership readiness and bounded counters; RPC logs carry instance details.
    def _log(self, event: str) -> None:
        if self.metrics is not None:
            self.metrics.inc(
                "discovery_updates", "synchronized" if self.synchronized else "uncertain"
            )
        logger.info(
            event.replace("_", " "),
            extra={
                "event": event,
                "discovery_revision": self.revision,
                "discovery_synchronized": self.synchronized,
                "worker_count": len(self._members),
                "reason": self.reason,
            },
        )
