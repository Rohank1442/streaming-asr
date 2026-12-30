# ADR 0003: Measurement-led scaling optimization

- Date: 2026-12-24
- Status: active P0 scaling direction (2026-12-31); Phase 1A-1C, opt-in grouped VAD submissions/completions and 96 ms ingress implemented; capture-complete ingress and adaptive 96 ms egress comparisons recorded, sustained-load acceptance unmet; defaults unchanged; review evidence in the [active scaling sequence](../SCALING_OPTIMIZATION_PLAN.md#active-p0-experiment-sequence-2026-12-31); further slices require separate approval
- Scope: gateway and worker optimization, distributed serving and operations

## Context

The native December 23 32-client experiments show gateway backlog before VAD with two VAD threads and after VAD with four; both configurations fail sustained sessions. A direct-worker soak also shows pending-audio exhaustion. Diagnostics-off runs and relaxed deadlines do not remove the problem. Evidence and limits are recorded in the [scaling optimization plan](../SCALING_OPTIMIZATION_PLAN.md).

## Decision

Retain the existing data-plane technologies and ownership boundaries from ADRs 0001 and 0002. Optimize packetization first, then grouped VAD dispatch, worker throughput, admission/backpressure, distributed serving and production hardening. Separate client transport chunks, fixed Silero analysis frames and worker packets; compare 32 ms ingress/egress independently, then bounded immediate coalescing within the existing worker packet contract. Do not introduce a message broker into the real-time audio path. Scale independent gateway and worker replicas with scoped worker discovery and measured safe capacity; add external supervision for unrecoverable native stalls.

## Consequences

The plan is the forward optimization roadmap; existing architecture, worker schema, runtime defaults, historical benchmarks and G0–G9 evidence describe the baseline until each change is implemented and validated. Numerical packet sizes, scheduling group sizes, thresholds and replica capacity are candidates to measure, not production defaults. No serving implementation, regression run, 300 ms P95 latency claim or 10,000-client capacity claim follows from this decision. The first gate is repeatable sustained 32-client operation. Each code slice remains subject to owner approval.
