"""Define and validate the worker's runtime settings.

These settings control addresses, resource limits, batch scheduling, timeouts,
and optional discovery and metrics before bootstrap starts the worker.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from asr_worker.model_profiles import DEFAULT_WORKER_MODEL_PROFILE, MODEL_PROFILES
from asr_worker.scheduling.batch_policy import FifoBatchPolicy

DEFAULT_BATCH_POLICY = FifoBatchPolicy()
DEFAULT_MAX_PENDING_AUDIO_MS = 1_000
DEFAULT_SHUTDOWN_GRACE_SECONDS = 30.0


@dataclass(frozen=True, slots=True)
class WorkerSettings:
    model_dir: Path
    port: int = 50051
    capacity: int = 1
    max_audio_seconds: int = 60
    inactivity_seconds: float = 5.0
    finalization_seconds: float = 2.0
    shutdown_grace_seconds: float = DEFAULT_SHUTDOWN_GRACE_SECONDS
    max_pending_audio_ms: int = DEFAULT_MAX_PENDING_AUDIO_MS
    batch_policy: FifoBatchPolicy = DEFAULT_BATCH_POLICY
    bind_host: str = "127.0.0.1"
    advertise_address: str | None = None
    etcd_endpoint: str | None = None
    etcd_lease_ttl_seconds: int = 5
    etcd_renew_interval_seconds: float = 1.0
    etcd_request_timeout_seconds: float = 1.0
    watchdog_interval_seconds: float = 0.25
    inference_stall_seconds: float = 2.0
    metrics_port: int | None = None
    model_profile: str = DEFAULT_WORKER_MODEL_PROFILE
    allocation_diagnostics: bool = False

    # Validate settings as soon as the configuration is created so startup fails clearly for invalid
    # limits, timeout relationships, or addresses.
    def __post_init__(self) -> None:
        if self.model_profile not in MODEL_PROFILES:
            raise ValueError(f"unsupported model profile: {self.model_profile}")
        if not 1 <= self.port <= 65535:
            raise ValueError("port must be between 1 and 65535")
        if self.metrics_port is not None:
            if not 1 <= self.metrics_port <= 65535:
                raise ValueError("metrics_port must be between 1 and 65535")
            if self.metrics_port == self.port:
                raise ValueError("metrics_port must differ from the gRPC port")
        if self.capacity < 1 or self.max_audio_seconds < 1:
            raise ValueError("capacity and max_audio_seconds must be positive")
        if type(self.max_pending_audio_ms) is not int or self.max_pending_audio_ms < 1:
            raise ValueError("max_pending_audio_ms must be a positive integer")
        if type(self.etcd_lease_ttl_seconds) is not int or self.etcd_lease_ttl_seconds < 1:
            raise ValueError("etcd_lease_ttl_seconds must be a positive integer")
        for setting in (
            "inactivity_seconds",
            "finalization_seconds",
            "shutdown_grace_seconds",
            "etcd_renew_interval_seconds",
            "etcd_request_timeout_seconds",
            "watchdog_interval_seconds",
            "inference_stall_seconds",
        ):
            value = getattr(self, setting)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{setting} must be finite and positive")
        if self.etcd_renew_interval_seconds >= self.etcd_lease_ttl_seconds:
            raise ValueError("etcd_renew_interval_seconds must be shorter than the lease TTL")
        if not self.bind_host or any(char.isspace() for char in self.bind_host):
            raise ValueError("bind_host must be a hostname or IP address")
        if self.etcd_endpoint is not None:
            url = urlsplit(self.etcd_endpoint)
            if (
                url.scheme not in ("http", "https")
                or not url.hostname
                or not url.port
                or url.username is not None
                or url.path not in ("", "/")
                or url.query
                or url.fragment
            ):
                raise ValueError("etcd_endpoint must be an HTTP(S) URL with a host and port")
            self._validate_advertise_address(self.registration_address)
        elif self.advertise_address is not None:
            self._validate_advertise_address(self.advertise_address)

    # Build the gRPC bind address used by the runtime, including brackets around IPv6 hosts.
    @property
    def address(self) -> str:
        host = self.bind_host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"{host}:{self.port}"

    # Choose the address published to discovery so callers can reach this worker independently of
    # its bind address.
    @property
    def registration_address(self) -> str:
        return self.advertise_address if self.advertise_address is not None else self.address

    # Reject unusable discovery addresses before registration publishes the worker to other
    # services.
    @staticmethod
    def _validate_advertise_address(address: str) -> None:
        url = urlsplit(f"//{address}")
        if (
            not url.hostname
            or not url.port
            or url.hostname in ("0.0.0.0", "::", "*")
            or url.username is not None
            or url.path
            or url.query
            or url.fragment
            or any(char.isspace() for char in address)
        ):
            raise ValueError("advertise_address must be a reachable host and port")
