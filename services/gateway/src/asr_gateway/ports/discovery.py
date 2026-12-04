"""Describe worker membership updates without depending on etcd APIs.

The adapter reconciles revisions and publishes complete membership views plus
explicit uncertainty; application tests use the same contract from a fake registry.
"""

from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Protocol

from asr_gateway.domain.worker_snapshot import WorkerEndpoint


@dataclass(frozen=True, slots=True)
class DiscoveryView:
    workers: tuple[WorkerEndpoint, ...]
    revision: int
    synchronized: bool
    reason: str = ""


class Discovery(Protocol):
    # Yield reconciled full membership views; the adapter owns revisions and reconnects.
    def snapshots(self) -> AsyncGenerator[DiscoveryView, None]: ...
