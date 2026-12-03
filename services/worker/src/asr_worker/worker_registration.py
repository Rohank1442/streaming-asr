"""Register the worker in etcd while its service is available.

Acquire and renew a lease for the worker's address, report lease loss to the
runtime, and revoke registration during shutdown. etcd_registrar.py performs
the underlying HTTP operations.
"""

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Protocol

logger = logging.getLogger(__name__)
WORKER_PREFIX = "/streaming-asr/v1/workers/"


class LeaseRegistryError(RuntimeError):
    """The registry could not complete a request."""


class WorkerLeaseLost(RuntimeError):
    """The worker can no longer confirm that its registration lease is live."""


@dataclass(frozen=True, slots=True)
class Lease:
    id: int
    ttl_seconds: int


class LeaseRegistry(Protocol):
    # Define lease creation for the registration service so discovery entries have an expiry.
    async def grant(self, ttl_seconds: int) -> Lease: ...

    # Define publishing a worker key/value attached to a lease through the replaceable registry
    # boundary.
    async def put(self, key: bytes, value: bytes, lease_id: int) -> None: ...

    # Define renewal and return its confirmed TTL so supervision can track when the worker's
    # discovery lease expires.
    async def keep_alive(self, lease_id: int) -> int: ...

    # Define removal of the discovery lease during worker shutdown.
    async def revoke(self, lease_id: int) -> None: ...


class WorkerRegistration:
    """Renew while the lease is confirmed, and let expiry cover a missed revoke."""

    # Prepare this instance's discovery record and lease deadlines using the injected registry and
    # configured renewal policy.
    def __init__(
        self,
        registry: LeaseRegistry,
        *,
        instance_id: str,
        address: str,
        ttl_seconds: int,
        renew_interval_seconds: float,
        request_timeout_seconds: float,
    ) -> None:
        self._registry = registry
        self._instance_id = instance_id
        self._key = f"{WORKER_PREFIX}{instance_id}".encode()
        self._value = json.dumps({"instance_id": instance_id, "address": address}).encode()
        self._ttl_seconds = ttl_seconds
        self._renew_interval_seconds = renew_interval_seconds
        self._request_timeout_seconds = request_timeout_seconds
        self._lease: Lease | None = None
        self._expires_at = 0.0

    # Grant a usable lease and publish the worker entry within its lifetime. The runtime waits for
    # this before marking the worker ready.
    async def register(self) -> None:
        logger.info(
            "requesting etcd lease and writing worker discovery entry",
            extra={"event": "registration_started", "instance_id": self._instance_id},
        )
        loop = asyncio.get_running_loop()
        started_at = loop.time()
        try:
            async with asyncio.timeout(self._request_timeout_seconds):
                lease = await self._registry.grant(self._ttl_seconds)
                self._lease = lease
            if lease.ttl_seconds <= self._renew_interval_seconds or lease.id == 0:
                raise LeaseRegistryError("etcd returned an unusable registration lease")
            self._expires_at = started_at + lease.ttl_seconds
            put_deadline = min(self._expires_at, loop.time() + self._request_timeout_seconds)
            async with asyncio.timeout_at(put_deadline):
                await self._registry.put(self._key, self._value, lease.id)
        except (LeaseRegistryError, TimeoutError) as exc:
            raise LeaseRegistryError("could not register worker in etcd") from exc
        if loop.time() >= self._expires_at:
            raise WorkerLeaseLost("worker lease expired during registration")
        logger.info(
            "worker registered in etcd",
            extra={
                "event": "registration_completed",
                "instance_id": self._instance_id,
                "lease_id": lease.id,
                "ttl_seconds": lease.ttl_seconds,
            },
        )

    # Renew the lease while it remains confirmed, tolerate bounded transient errors, and fail
    # runtime supervision when registration can no longer be trusted.
    async def maintain(self) -> None:
        lease = self._lease
        if lease is None:
            raise RuntimeError("cannot renew before registering the worker")
        loop = asyncio.get_running_loop()
        while True:
            remaining = self._expires_at - loop.time()
            if remaining <= 0:
                raise WorkerLeaseLost("worker lease renewal was not confirmed before expiry")
            await asyncio.sleep(min(self._renew_interval_seconds, remaining))
            started_at = loop.time()
            if started_at >= self._expires_at:
                raise WorkerLeaseLost("worker lease renewal was not confirmed before expiry")
            try:
                deadline = min(self._expires_at, started_at + self._request_timeout_seconds)
                async with asyncio.timeout_at(deadline):
                    ttl = await self._registry.keep_alive(lease.id)
            except (LeaseRegistryError, TimeoutError) as exc:
                if loop.time() >= self._expires_at:
                    raise WorkerLeaseLost(
                        "worker lease renewal was not confirmed before expiry"
                    ) from exc
                logger.warning(
                    "etcd lease renewal failed; retrying",
                    extra={"instance_id": self._instance_id, "event": "lease_renewal_failed"},
                )
                continue
            if ttl <= 0 or loop.time() >= self._expires_at:
                raise WorkerLeaseLost("worker lease expired or was revoked")
            self._expires_at = started_at + ttl
            logger.debug(
                "etcd lease renewed while event loop continues serving audio",
                extra={
                    "event": "lease_renewed",
                    "instance_id": self._instance_id,
                    "lease_id": lease.id,
                    "ttl_seconds": ttl,
                },
            )

    # Revoke the owned lease during shutdown, with expiry covering a failed revoke. Clearing
    # ownership makes repeated close calls safe.
    async def close(self) -> None:
        lease, self._lease = self._lease, None
        if lease is None or lease.id == 0:
            return
        try:
            async with asyncio.timeout(self._request_timeout_seconds):
                await self._registry.revoke(lease.id)
            logger.info(
                "etcd discovery lease revoked",
                extra={"event": "lease_revoked", "instance_id": self._instance_id},
            )
        except (LeaseRegistryError, TimeoutError):
            logger.warning(
                "could not revoke etcd lease; waiting for expiry",
                exc_info=True,
                extra={"instance_id": self._instance_id, "event": "lease_revoke_failed"},
            )
