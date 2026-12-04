"""Describe worker membership updates without depending on etcd APIs.

The real adapter will reconcile revisions and publish complete membership
snapshots; application code can consume the same contract from a fake registry.
"""

from collections.abc import AsyncIterator
from typing import Protocol

from asr_gateway.domain.worker_snapshot import WorkerEndpoint


class Discovery(Protocol):
    # Yield reconciled full membership views; the adapter owns revisions and reconnects.
    def snapshots(self) -> AsyncIterator[tuple[WorkerEndpoint, ...]]: ...
