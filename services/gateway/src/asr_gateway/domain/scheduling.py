"""Choose workers fairly from a stable local ordering without reserving remote capacity.

Filtering belongs to the directory; this cursor only picks the next eligible
instance/address. Keeping the last key makes ordering stable across membership
and eligibility changes instead of depending on hash or discovery arrival order.
"""

from collections.abc import Sequence

from asr_gateway.domain.worker_snapshot import WorkerEndpoint


class RoundRobin:
    # Remember the last placement key, not an index which changes when members disappear.
    def __init__(self) -> None:
        self.cursor: tuple[str, str] | None = None

    # Exclude attempted process identities and advance only when a candidate is selected.
    def choose(
        self, workers: Sequence[WorkerEndpoint], excluded: set[str]
    ) -> WorkerEndpoint | None:
        ordered = sorted(
            (worker for worker in workers if worker.instance_id not in excluded),
            key=lambda worker: (worker.instance_id, worker.address),
        )
        if not ordered:
            return None
        selected = next(
            (
                worker
                for worker in ordered
                if self.cursor is None or (worker.instance_id, worker.address) > self.cursor
            ),
            ordered[0],
        )
        self.cursor = selected.instance_id, selected.address
        return selected
