# ADR 0002: Use the existing etcd v3 JSON gateway for gateway discovery

- Date: 2026-12-04
- Status: implemented in G7, corrected after native failure reproduction, validated with real etcd 3.5.21
- Review recorded 2026-12-07, with native measurements from 2026-12-05
- Scope: client adapter and reconciliation; worker wire schema is unchanged

## Context

The adopted design chose etcd and named aetcd as an initial client candidate. The implemented worker already registers lease-backed records through the etcd v3 JSON gateway. Its prefix is `/streaming-asr/v1/workers/`; each value contains exactly instance_id/address, and the key suffix matches the process instance ID. Gateway membership must use that real schema and coexist with the current grpcio/protobuf versions.

## Decision

Use HTTPX 0.28.1 for the gateway's linearizable `/v3/kv/range` and streaming `/v3/watch` calls, matching the existing worker's JSON transport direction. Add HTTPX as a direct gateway dependency without upgrading it. Own one injected asynchronous HTTP client; do not import worker internals or add generated etcd protobuf files. aetcd remains an earlier candidate; this decision makes no claim that it is incompatible.

The adapter requests the configured prefix, at most max_worker_entries+1 keys, and rejects incomplete/oversized ranges. It starts watching from snapshot revision+1 and publishes a usable view after watch creation. It applies each response atomically, preserves event revision order and validates cluster identity. An ahead-of-history creation/event header does not advance the replay checkpoint. A progress response may advance it. Global revision numbers need not be contiguous for a prefix: unrelated writes can legitimately create numeric gaps.

Disconnect, compaction/cancellation, malformed or backwards replay, unsupported fragments, cluster changes and byte/entry overflow publish uncertainty and require a fresh full range/watch. Uncertainty immediately disables new placement and invalidates status; it does not cancel healthy recognition RPCs. Confirmed removal/replacement retires the old channel while preserving active calls.

Provisional finite defaults remain a one-second range request timeout, five-second membership verification lifetime, 250 ms reconnect delay, 262,144-byte response/frame ceiling and 32 members. The existing `discovery_watch_seconds` setting now bounds membership verification.

Keep the revision-ordered watch open. Before the proof expires, verify a linearizable prefix range on the second bounded HTTP connection. Start verification one request-timeout before expiry, capped at half the lifetime. With defaults verification starts after four seconds and must finish before five seconds. Matching cluster and membership preserve cached worker statuses. A range revision covers delayed watch history through that revision. Continue parsing historical frames for validity while suppressing publication of already-covered revisions. A membership disagreement, failed check, expired proof or watch error publishes uncertainty and starts a fresh range/watch. Reconciliation requires fresh worker statuses.

One pending watch-read task belongs to the iterator. Cancellation joins it before closing nested HTTP/generator owners. Verification deadlines apply to awaits inside the iterator and never span a yield into caller work. The HTTP client closes after the monitor joins its tasks.

## Trade-offs and validation

The original forced watch restart cleared all status samples every five seconds. A reproduced staggered pair then selected the first one-slot worker twice before the second status poll finished. Periodic range verification removes that scheduled admission interruption while retaining bounded detection of registry uncertainty.

Tests exercise quiet verification, delayed replay, inconsistent membership, stalled verification, consumer suspension, cancellation and the existing wire limits. Real-etcd lease and range/watch checks pass. The [live review](../GATEWAY_E2E.md) records the native reproduction and subsequent measurements.

Production WebSocket/VAD/scheduler composition remains G8. Readiness and benchmark targets are not declared met by G7.

References: [etcd JSON gateway](https://etcd.io/docs/v3.5/dev-guide/api_grpc_gateway/), [etcd API guarantees](https://etcd.io/docs/v3.5/learning/api_guarantees/), [G7 implementation guide](../GATEWAY_G7.md).
