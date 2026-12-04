"""Keep immutable membership and status data owned by the gateway event loop.

Fields mirror the existing worker contract. Identity and sample timing stay
local because the status RPC does not publish them; scheduling consumes these views.
"""

import math
from dataclasses import dataclass
from enum import StrEnum
from urllib.parse import urlsplit


class WorkerState(StrEnum):
    STARTING = "starting"
    READY = "ready"
    DRAINING = "draining"
    STOPPED = "stopped"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class WorkerEndpoint:
    instance_id: str
    address: str

    # Validate discovery identity and a usable endpoint before a channel is created.
    def __post_init__(self) -> None:
        endpoint = urlsplit(f"//{self.address}")
        try:
            port = endpoint.port
        except ValueError as exc:
            raise ValueError("worker address must contain a valid port") from exc
        if (
            not self.instance_id
            or not endpoint.hostname
            or not port
            or endpoint.hostname in ("0.0.0.0", "::", "*")
            or endpoint.username is not None
            or endpoint.password is not None
            or endpoint.path
            or endpoint.query
            or endpoint.fragment
            or any(char.isspace() for char in self.address)
        ):
            raise ValueError("worker must have an instance ID and reachable host:port")


@dataclass(frozen=True, slots=True)
class WorkerSnapshot:
    endpoint: WorkerEndpoint
    state: WorkerState
    capacity: int
    occupied_slots: int
    sampled_at: float
    pending_audio_bytes: int = 0
    ready_queue_depth: int = 0
    active_batch_size: int = 0

    # Reject malformed snapshots before they influence eligibility or load reporting.
    def __post_init__(self) -> None:
        values = (
            self.capacity,
            self.occupied_slots,
            self.pending_audio_bytes,
            self.ready_queue_depth,
            self.active_batch_size,
        )
        if any(type(value) is not int or value < 0 for value in values):
            raise ValueError("worker status counters must be nonnegative integers")
        if self.capacity < 1 or self.occupied_slots > self.capacity:
            raise ValueError("worker status must report positive capacity and bounded occupancy")
        if not math.isfinite(self.sampled_at) or self.sampled_at < 0:
            raise ValueError("sampled_at must be a finite monotonic timestamp")
