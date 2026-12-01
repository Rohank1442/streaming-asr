"""Typed local worker settings."""

import math
from dataclasses import dataclass
from pathlib import Path

from asr_worker.scheduling.batch_policy import FifoBatchPolicy

DEFAULT_BATCH_POLICY = FifoBatchPolicy()
DEFAULT_MAX_PENDING_AUDIO_MS = 1_000


@dataclass(frozen=True, slots=True)
class WorkerSettings:
    model_dir: Path
    port: int = 50051
    capacity: int = 1
    max_audio_seconds: int = 60
    inactivity_seconds: float = 5.0
    finalization_seconds: float = 2.0
    shutdown_grace_seconds: float = 10.0
    max_pending_audio_ms: int = DEFAULT_MAX_PENDING_AUDIO_MS
    batch_policy: FifoBatchPolicy = DEFAULT_BATCH_POLICY

    def __post_init__(self) -> None:
        if not 1 <= self.port <= 65535:
            raise ValueError("port must be between 1 and 65535")
        if self.capacity < 1 or self.max_audio_seconds < 1:
            raise ValueError("capacity and max_audio_seconds must be positive")
        if type(self.max_pending_audio_ms) is not int or self.max_pending_audio_ms < 1:
            raise ValueError("max_pending_audio_ms must be a positive integer")
        for setting in ("inactivity_seconds", "finalization_seconds", "shutdown_grace_seconds"):
            value = getattr(self, setting)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{setting} must be finite and positive")

    @property
    def address(self) -> str:
        return f"127.0.0.1:{self.port}"
