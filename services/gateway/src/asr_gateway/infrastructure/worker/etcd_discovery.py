"""Reconcile bounded worker membership through etcd's existing v3 JSON gateway.

Read a linearizable prefix range, watch from revision+1, and publish complete
views only after watch creation. Disconnect, compaction, malformed ordering or
uncertain continuity disables admission until a fresh range/watch succeeds.
Global revision jumps are normal for writes outside the watched prefix.
"""

import asyncio
import json
import logging
from base64 import b64decode, b64encode
from collections.abc import AsyncGenerator
from contextlib import aclosing
from typing import Any

import httpx

from asr_gateway.config import GatewaySettings
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_gateway.metrics import GatewayMetrics
from asr_gateway.ports.discovery import DiscoveryView

logger = logging.getLogger(__name__)


class DiscoveryError(ValueError):
    """Membership continuity or bounded wire validation could not be established."""


# Compute etcd's exclusive byte prefix end; the configured prefix ends in ASCII slash.
def prefix_end(prefix: bytes) -> bytes:
    return prefix[:-1] + bytes([prefix[-1] + 1])


# Parse JSON gateway integers without accepting booleans, floats or negative revisions.
def integer(value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise DiscoveryError("invalid etcd integer")
    if isinstance(value, str) and (not value.isascii() or not value.isdigit()):
        raise DiscoveryError("invalid etcd integer")
    result = int(value)
    if result < minimum:
        raise DiscoveryError("invalid etcd integer range")
    return result


# Reject non-object/error envelopes before any field can influence membership.
def object_value(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("error"):
        raise DiscoveryError("invalid etcd response object")
    return value


class EtcdDiscovery:
    # The composition owns the HTTP client; this adapter owns one range/watch stream at a time.
    def __init__(
        self,
        client: httpx.AsyncClient,
        settings: GatewaySettings,
        metrics: GatewayMetrics | None = None,
    ) -> None:
        self.client, self.settings = client, settings
        self.metrics = metrics
        self.prefix = settings.discovery_prefix.encode()
        self.range_body = {
            "key": b64encode(self.prefix).decode(),
            "range_end": b64encode(prefix_end(self.prefix)).decode(),
        }

    # Re-snapshot after every uncertain watch; no late frame can authorize allocations on its own.
    async def snapshots(self) -> AsyncGenerator[DiscoveryView, None]:
        last = DiscoveryView((), 0, False, "discovery_starting")
        yield last
        while True:
            try:
                members, revision, cluster = await self._snapshot()
                async with aclosing(self._verified_views(members, revision, cluster)) as views:
                    async for last in views:
                        yield last
                raise DiscoveryError("etcd watch ended")
            except (httpx.HTTPError, ValueError, KeyError, TypeError, TimeoutError) as exc:
                if self.metrics is not None:
                    self.metrics.inc(
                        "discovery_reconciliations",
                        "timeout" if isinstance(exc, TimeoutError) else "error",
                    )
                logger.warning(
                    "etcd discovery requires reconciliation",
                    extra={
                        "event": "etcd_reconciling",
                        "discovery_revision": last.revision,
                        "reason": type(exc).__name__,
                    },
                )
                yield DiscoveryView(last.workers, last.revision, False, "etcd_reconciling")
                await asyncio.sleep(self.settings.discovery_retry_seconds)

    # A quiet watch is normal. Verify its membership before the last proof expires while
    # keeping one watch read alive. Only an ambiguous or failed check invalidates status.
    async def _verified_views(
        self, members: dict[bytes, WorkerEndpoint], revision: int, cluster: int
    ) -> AsyncGenerator[DiscoveryView, None]:
        clock = asyncio.get_running_loop().time
        lifetime = self.settings.discovery_watch_seconds
        margin = min(self.settings.discovery_request_seconds, lifetime / 2)
        deadline = clock() + lifetime
        pending: asyncio.Task[DiscoveryView] | None = None
        async with aclosing(self._views(members, revision, cluster)) as watch:
            async with asyncio.timeout_at(deadline):
                current = await anext(watch)
            try:
                yield current
                while True:
                    now = clock()
                    if now >= deadline:
                        raise TimeoutError("membership verification expired")
                    if pending is None:
                        pending = asyncio.create_task(anext(watch))
                    if now >= deadline - margin:
                        async with asyncio.timeout_at(deadline):
                            sampled, head, sampled_cluster = await self._snapshot()
                        if clock() >= deadline:
                            raise TimeoutError("membership verification expired")
                        if (
                            sampled_cluster != cluster
                            or head < current.revision
                            or set(sampled.values()) != set(current.workers)
                        ):
                            raise DiscoveryError("membership verification disagrees with watch")
                        # The linearizable range covers any delayed watch replay through head.
                        # The watch parser still consumes and validates every historical frame.
                        current = DiscoveryView(current.workers, head, True)
                        logger.debug(
                            "verified worker membership on the open etcd watch",
                            extra={
                                "event": "etcd_membership_verified",
                                "discovery_revision": head,
                                "worker_count": len(current.workers),
                            },
                        )
                        deadline = now + lifetime
                    else:
                        await asyncio.wait((pending,), timeout=deadline - margin - now)
                        if clock() >= deadline:
                            raise TimeoutError("membership verification expired")
                    if pending.done():
                        observed = pending.result()
                        pending = None
                        if observed.revision == current.revision and set(observed.workers) != set(
                            current.workers
                        ):
                            raise DiscoveryError("watch replay disagrees with verified revision")
                        if observed.revision > current.revision:
                            current = observed
                            yield current
            finally:
                if pending is not None:
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)

    # Parse the continuous revision-ordered watch independently of periodic range verification.
    async def _views(
        self, members: dict[bytes, WorkerEndpoint], revision: int, cluster: int
    ) -> AsyncGenerator[DiscoveryView, None]:
        created = False
        async with aclosing(self._watch(revision + 1)) as watch:
            while True:
                try:
                    reply = await anext(watch)
                except StopAsyncIteration:
                    raise DiscoveryError("etcd watch ended") from None
                header = object_value(reply.get("header"))
                head_revision = integer(header.get("revision"), minimum=1)
                if integer(header.get("cluster_id"), minimum=1) != cluster:
                    raise DiscoveryError("etcd cluster changed during watch")
                if reply.get("canceled") or integer(reply.get("compact_revision", 0)) > 0:
                    raise DiscoveryError("etcd watch cancelled or compacted")
                if reply.get("fragment"):
                    raise DiscoveryError("fragmented membership transaction")
                if reply.get("created"):
                    if created or reply.get("events") or head_revision < revision:
                        raise DiscoveryError("invalid watch creation order")
                    created = True
                    # Creation header may be ahead of the range; history still follows it.
                else:
                    if not created or head_revision < revision:
                        raise DiscoveryError("unordered watch or missing creation")
                    members, revision = self._apply_events(
                        members, revision, head_revision, reply.get("events", [])
                    )
                yield DiscoveryView(tuple(members.values()), revision, True)

    # Limit both returned keys and response bytes; a partial prefix view is never published.
    async def _snapshot(self) -> tuple[dict[bytes, WorkerEndpoint], int, int]:
        body = {**self.range_body, "limit": str(self.settings.max_worker_entries + 1)}
        async with asyncio.timeout(self.settings.discovery_request_seconds):
            async with self.client.stream(
                "POST", "/v3/kv/range", json=body, timeout=self.settings.discovery_request_seconds
            ) as response:
                response.raise_for_status()
                raw = bytearray()
                async for chunk in response.aiter_bytes(4096):
                    raw.extend(chunk)
                    if len(raw) > self.settings.max_discovery_response_bytes:
                        raise DiscoveryError("etcd range response exceeds byte ceiling")
                reply = object_value(json.loads(raw))
        header = object_value(reply.get("header"))
        revision = integer(header.get("revision"), minimum=1)
        cluster = integer(header.get("cluster_id"), minimum=1)
        entries = reply.get("kvs", [])
        if (
            not isinstance(entries, list)
            or reply.get("more")
            or integer(reply.get("count", 0)) != len(entries)
            or len(entries) > self.settings.max_worker_entries
        ):
            raise DiscoveryError("incomplete or oversized worker range")
        members = {}
        for entry in entries:
            value = object_value(entry)
            if integer(value.get("mod_revision"), minimum=1) > revision:
                raise DiscoveryError("range entry is newer than snapshot")
            key, endpoint = self._worker(value)
            if key in members:
                raise DiscoveryError("duplicate discovery key")
            members[key] = endpoint
        return members, revision, cluster

    # Parse bounded newline-delimited streaming JSON; partial/oversized frames trigger resnapshot.
    async def _watch(self, revision: int) -> AsyncGenerator[dict[str, Any], None]:
        body = {
            "create_request": {
                **self.range_body,
                "start_revision": str(revision),
                "progress_notify": True,
            }
        }
        # A healthy etcd cluster may send no prefix events for minutes. The owning
        # iterator bounds membership verification independently of idle socket reads.
        timeout = httpx.Timeout(self.settings.discovery_request_seconds, read=None)
        async with self.client.stream(
            "POST", "/v3/watch", json=body, timeout=timeout, headers={"Accept-Encoding": "identity"}
        ) as response:
            response.raise_for_status()
            pending = bytearray()
            async for chunk in response.aiter_bytes():
                pending.extend(chunk)
                while b"\n" in pending:
                    line, _, remainder = pending.partition(b"\n")
                    pending = bytearray(remainder)
                    if len(line) > self.settings.max_discovery_response_bytes:
                        raise DiscoveryError("etcd watch frame exceeds byte ceiling")
                    if line.strip():
                        yield object_value(object_value(json.loads(line)).get("result"))
                if len(pending) > self.settings.max_discovery_response_bytes:
                    raise DiscoveryError("etcd watch frame exceeds byte ceiling")
            if pending.strip():
                raise DiscoveryError("truncated etcd watch frame")

    # Apply an atomic response in revision order; progress advances only after replayed history.
    def _apply_events(
        self, members: dict[bytes, WorkerEndpoint], revision: int, head_revision: int, events: Any
    ) -> tuple[dict[bytes, WorkerEndpoint], int]:
        if not isinstance(events, list):
            raise DiscoveryError("invalid etcd events")
        updated = dict(members)
        previous = revision
        for raw in events:
            event = object_value(raw)
            kv = object_value(event.get("kv"))
            modified = integer(kv.get("mod_revision"), minimum=1)
            if modified <= revision or modified < previous or modified > head_revision:
                raise DiscoveryError("etcd watch continuity is uncertain")
            previous = modified
            kind = event.get("type", "PUT")
            if kind in ("DELETE", 1):
                key = self._key(kv.get("key"))
                updated.pop(key, None)
            elif kind in ("PUT", 0):
                key, endpoint = self._worker(kv)
                updated[key] = endpoint
            else:
                raise DiscoveryError("unknown etcd event")
        if len(updated) > self.settings.max_worker_entries:
            raise DiscoveryError("worker membership ceiling exceeded")
        # Event responses can carry a header beyond their replayed events; do not skip history.
        return updated, previous if events else head_revision

    # Bind each JSON record to its exact instance-ID key instead of trusting remote identity fields.
    def _worker(self, kv: dict[str, Any]) -> tuple[bytes, WorkerEndpoint]:
        key = self._key(kv.get("key"))
        record = object_value(json.loads(b64decode(kv.get("value", ""), validate=True)))
        if set(record) != {"instance_id", "address"} or not all(
            isinstance(value, str) for value in record.values()
        ):
            raise DiscoveryError("invalid worker registration schema")
        if record["instance_id"] != key[len(self.prefix) :].decode():
            raise DiscoveryError("worker registration key and identity disagree")
        return key, WorkerEndpoint(record["instance_id"], record["address"])

    # Reject out-of-prefix or nested keys even if an upstream watch returned them unexpectedly.
    def _key(self, encoded: Any) -> bytes:
        if not isinstance(encoded, str):
            raise DiscoveryError("invalid discovery key")
        key = b64decode(encoded, validate=True)
        suffix = key[len(self.prefix) :]
        if not key.startswith(self.prefix) or not suffix or b"/" in suffix:
            raise DiscoveryError("unexpected worker discovery key")
        suffix.decode("utf-8")
        return key
