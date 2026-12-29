# Problems, Solutions, and Project Stages

## Status legend

- **Agreed design:** explicitly selected in the design conversation.
- **Planned:** included as intended implementation work, not yet built.
- **Provisional:** conservative initial value or choice that requires validation.
- **Future:** deliberately deferred beyond the initial foundation.
- **Untested target:** a measurement objective, not an achieved result.

The standalone worker has recorded [W12 evidence](WORKER_BENCHMARK.md), and gateway G0-G8 has [production composition checks](GATEWAY_G8.md). [G9 tooling and native diagnostic measurements](GATEWAY_BENCHMARK.md) are now implemented: a broad matrix completed 56/60 sessions, a precision burst confirmation 12/12, with all cohorts cleaned up. The subsequent [live local review](GATEWAY_E2E.md) documents the discovery correction, real-etcd checks and two annotated source clips. Pacing slips and the small workload still limit performance conclusions. The owner adopted [GATEWAY_IMPLEMENTATION_SPEC.md](GATEWAY_IMPLEMENTATION_SPEC.md). Historical stages below retain their original problem/exit criteria; current evidence is in [G0-G9](IMPLEMENTATION_PLAN.md#gateway-implementation-sequence). See ADRs [0001](adr/0001-adopt-gateway-spec.md)/[0002](adr/0002-gateway-etcd-json-discovery.md) and the [streaming contract](STREAMING_CONTRACT.md).

## Problem statement

**Active performance milestone:** [P0 - Token emission latency investigation](TOKEN_EMISSION_LATENCY_PLAN.md), based on the [single-client investigation](SINGLE_CLIENT_LATENCY_PLAN.md), [X-ASR comparison](X_ASR_EVALUATION_PLAN.md) and reconstructed gateway-input replay. Investigate the existing Zipformer decoder locally and review evidence before each approved change. [Nemotron evaluation/cloud deployment](NEMOTRON_EVALUATION_PLAN.md) are deferred. Original concurrency milestones remain deferred; 32-client stability and full regression are not established.

Streaming ASR needs to serve long-lived client connections while distributing stateful recognition streams across workers. The system must coordinate speech segmentation, worker capacity, streaming inference and partial results without unbounded queues or confusing session failures with individual utterance failures.

## Design response

Use a Python asynchronous gateway and Python inference workers; native ONNX/Sherpa components perform expensive inference. The gateway discovers workers through etcd, selects eligible capacity through a replaceable policy, and allocates each utterance before sending audio. Workers reserve capacity atomically and use ready queues/batches for streaming inference. gRPC/Protobuf carry internal bidirectional streams; WebSockets serve client sessions. Explicit state machines, bounded buffers, sequence checks, deadlines, structured logs, and metrics make behavior observable and testable.

## Stage 0 — Documentation and contract baseline

**Status: design handoff.**

- Preserve architecture, implementation guidance, and staged scope in versioned docs.
- Before coding, resolve the client-facing message/audio contract sufficiently to write protocol fixtures and contract tests.
- Treat A5.3 topology/config above as provisional implementation baseline pending review through measurement; production deployment remains out of scope.

**Exit:** decisions, defaults, unknowns, and testable acceptance criteria are visible; no claim of working software.

## Stage 1 — Repository foundation and deterministic core

**Problem:** concurrency and state bugs are hard to diagnose when embedded in network/model code.

**Planned solution:** establish the monorepo, Python package layout, `uv` workspace/lock, Ruff/mypy/pytest configuration, shared Protobuf package boundary, typed configuration, and domain state machines. Build fake ports and unit tests for legal transitions, sequence validation, worker eligibility, round-robin selection, and atomic capacity reservation.

**Exit:** formatting/lint/type checks pass; state, scheduling, and capacity invariants are tested without network or model dependencies. This exit is planned, not achieved.

## Stage 2 — Single-worker recognition vertical slice

**Problem:** model integration and stream protocol behavior must be proven before distributed scheduling adds complexity.

**Planned solution:** define/version the Protobuf stream messages; implement worker gRPC service with explicit utterance state and a recognizer adapter; load one selected Sherpa-ONNX streaming Zipformer model; produce partial/final outputs from a known sample. Keep native model API behind a recognizer port.

**Exit:** repeatable CPU integration test processes a short known audio fixture and validates protocol/result shape. Record exact model/runtime versions and measured baseline; do not assert a WER target before corpus selection.

## Stage 3 - Complete standalone worker inference architecture

**Original problem:** the initial slice decoded one stream as chunks arrived and lacked the ready queue, batched inference, and full ownership/lifecycle components in the worker HLD. Those components now have implementation and recorded W12 evidence.

**Planned solution:** create native stream state before acceptance; add bounded per-utterance audio buffers, a no-duplicate ready queue, FIFO batches up to four with zero intentional wait, and an inference coordinator. Run all native operations through one dedicated executor thread, with one batch at a time. Sherpa `decode_streams` support for four ready streaming Zipformer streams has been verified locally.

**Exit:** stream lifecycle, batch membership, cancellation, queue bounds, and exactly-once capacity release are verified; native integration exercises multiple live streams; behavior and resource use are benchmarked and recorded. All batch, buffer, capacity, and timing values remain configurable and provisional until measured.

## Stage 4 - Worker operations and observability

**Problem:** a correct inference core still needs to be discoverable, observable, and safely drained as workers start, stall, or stop.

**Planned solution:** implement worker lifecycle management, readiness/liveness, graceful draining, etcd registration and lease renewal, status/load reporting, inference watchdog, structured logs, and Prometheus metrics.

**Exit:** worker startup, registration, stalled inference, draining, and cleanup paths are observable and verified; benchmark report captures hardware, model, configuration, latency, throughput, CPU, and memory before gateway integration.

## Stage 5 - Gateway and worker allocation

**Problem:** clients need a stable WebSocket endpoint and bounded placement behavior as workers appear, fill, or disappear.

**Planned solution:** implement adopted gateway milestones G0–G3 and G6–G7: FastAPI WebSocket/session handling, exact sample framing/buffers, etcd discovery and real GetStatus snapshots, eligibility/round robin and reusable gRPC channels. Use snake_case client events; preserve the implemented worker protocol. Bound raw PCM to one second/session across buffers and in-flight ownership. Permit up to two allocation retries (three attempts) within one 200 ms budget, only before forwarding.

**Exit:** gateway tests cover success, rejection, timeout/cancel, retry before forwarding, and explicit failure after forwarding begins; local integration proves gateway-to-worker allocation. No transparent post-forward reassignment.

## Stage 6 - VAD and end-to-end utterance lifecycle

**Problem:** speech segmentation and disconnect/cancel paths can leak native state or capacity.

**Planned solution:** implement G4–G5 and G8 with Silero ONNX FP32 behind a VAD port. Use 512-sample frames, two bounded executor threads, one VAD operation/session and independent session state. Initially use onset/offset 0.50/0.35, 200 ms pre-roll and 500 ms endpoint silence rounded to frame boundaries. Permit one receiving utterance while another finalizes, with two outstanding maximum. Enforce end_session flush/drain, cancellation, explicit overflow and native-safe cleanup; the worker retains ownership of its capacity release.

**Exit:** VAD fixtures cover speech/silence/boundaries; cancellation and finalization do not leak resources or emit stale results; WebSocket end-to-end recognition works.

## Stage 7 - System load evaluation and tuning

**Problem:** performance claims need representative workloads, client-side headroom, and repeatable measurements.

**Planned solution:** implement G9: paced speech/silence, ramps/churn/burst/soak and comparison with the same direct worker baseline. Report VAD/placement/worker/transport latency separately, speech-onset first partial, endpoint-to-final, defined RTF, failures, backlog and WER where references exist. Review the baseline before optimization.

**Exit:** document corpus/model/config, concurrency, throughput, p50/p95/p99, first-partial latency, WER, failures, CPU, and memory. Treat the 300 ms first-partial goal as untested until measured.

## Next performance cycle - Scaling optimization

The next performance work follows the six-phase [scaling optimization plan](SCALING_OPTIMIZATION_PLAN.md), informed by the December 23 diagnostics. Treat its 32-client stability milestone as the immediate gate; distributed 10k capacity and recovery remain unvalidated. Historical stage descriptions remain unchanged.

The December 27 allocation diagnosis is complete. As of December 28, the P0 [allocation deadline correctness](ALLOCATION_DEADLINE_IMPLEMENTATION_PLAN.md) fixes are implemented together, with focused correctness tests passed. Complete regression and matched 32-client verification are pending before grouped VAD dispatch or further optimization. No new capacity target or runtime-default change is implied.

## Future work - Advanced reliability

**Problem:** a network/worker failure after audio begins loses in-progress recognition state.

**Future options:** cumulative audio acknowledgments, bounded replay, idempotency, checkpoint/reconstruction strategy, worker crash recovery, and more sophisticated backpressure. Each requires an explicit reliability contract and cost analysis. Per-chunk ACK and transparent failover are not part of the initial release.

## Stage 8 — Production hardening (future)

Evaluate target-specific TLS/authentication, secrets management, resource requests/limits, multi-host networking, autoscaling, deployment orchestration, rollout/draining policy, disaster recovery, and security review. Kubernetes, Redis, Kafka/RabbitMQ, PostgreSQL, Ray Serve, Triton, Celery, and a custom inference engine remain excluded unless measured needs justify a new decision.

## Cross-stage risks

- Native wheel/model/version compatibility may constrain Python version and OS/container base.
- Python application overhead, GIL interaction, thread-pool sizing, and native thread oversubscription may dominate at high concurrency.
- Local 8 GB RAM CPU environment cannot validate large-scale or GPU capacity.
- Worker load snapshots can be stale; lease/watch recovery and draining need tests.
- Transport flow control does not cap application queues by itself.
- A timeout/cancellation can leave native work running temporarily; capacity must not be released while the operation still owns state.
- Adopted audio/VAD/client defaults are now documented; validate native model/runtime and watch compatibility and make deviations explicit before implementation.


