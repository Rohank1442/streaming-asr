# ADR 0002: Use the existing etcd v3 JSON gateway for gateway discovery

- Date: 2026-12-04
- Status: implemented within the approved G7 slice; live-etcd validation remains pending locally
- Scope: client adapter and reconciliation; worker wire schema is unchanged

## Context

The adopted design chose etcd and named aetcd as an initial client candidate. The implemented worker already registers lease-backed records through the etcd v3 JSON gateway. Its prefix is `/streaming-asr/v1/workers/`; each value contains exactly instance_id/address, and the key suffix matches the process instance ID. Gateway membership must use that real schema and coexist with the current grpcio/protobuf versions.

## Decision

Use HTTPX 0.28.1 for the gateway's linearizable `/v3/kv/range` and streaming `/v3/watch` calls, matching the existing worker's JSON transport direction. Add HTTPX as a direct gateway dependency without upgrading it. Own one injected asynchronous HTTP client; do not import worker internals or add generated etcd protobuf files. aetcd remains an earlier candidate; this decision makes no claim that it is incompatible.

The adapter requests the configured prefix, at most max_worker_entries+1 keys, and rejects incomplete/oversized ranges. It starts watching from snapshot revision+1 and publishes a usable view after watch creation. It applies each response atomically, preserves event revision order and validates cluster identity. An ahead-of-history creation/event header does not advance the replay checkpoint. A progress response may advance it. Global revision numbers need not be contiguous for a prefix: unrelated writes can legitimately create numeric gaps.

Disconnect, compaction/cancellation, malformed or backwards replay, unsupported fragments, cluster changes and byte/entry overflow publish uncertainty and require a fresh full range/watch. Uncertainty immediately disables new placement and invalidates status; it does not cancel healthy recognition RPCs. Confirmed removal/replacement retires the old channel while preserving active calls.

Provisional finite defaults: range request timeout 1 second, watch refresh deadline 5 seconds, reconnect delay 250 ms, response/frame ceiling 262,144 bytes, and membership ceiling 32. The watch deadline closes/resnapshots even a continuously active stream. Refresh conservatively publishes uncertainty until the new watch is established; a lost connection cannot leave admission enabled indefinitely. These limits require later measurement. A fresh status is required after reconciliation.

The deadline scopes each awaited watch read; it never remains active across a generator yield into consumer code. Closing the discovery iterator explicitly closes all nested HTTP/generator owners. The HTTP client is closed after the monitor has joined its watch/poll tasks.

## Trade-offs and validation

The adapter owns JSON framing, byte limits and reconciliation behavior rather than delegating them to a separate etcd client library. Tests cover these responsibilities using streamed HTTP frames, an actual loopback HTTP peer, and unchanged gRPC worker servers. This is not proof against a live etcd installation: the opt-in test remains skipped locally because no reachable etcd service/configured Docker daemon was available. Run the live test before relying on discovery in a deployment.

Production WebSocket/VAD/scheduler composition remains G8. Readiness and benchmark targets are not declared met by G7.

References: [etcd JSON gateway](https://etcd.io/docs/v3.5/dev-guide/api_grpc_gateway/), [etcd API guarantees](https://etcd.io/docs/v3.5/learning/api_guarantees/), [G7 implementation guide](../GATEWAY_G7.md).
