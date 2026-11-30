# Problems, Solutions, and Project Stages

## Status legend

- **Agreed design:** explicitly selected in the design conversation.
- **Planned:** included as intended implementation work, not yet built.
- **Provisional:** conservative initial value or choice that requires validation.
- **Future:** deliberately deferred beyond the initial foundation.
- **Untested target:** a measurement objective, not an achieved result.

The handoff recorded the design. The first implementation now covers the standalone worker and v1 gRPC contract. See the [run instructions](../README.md) and [streaming contract](STREAMING_CONTRACT.md).

## Problem statement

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

## Stage 3 — Gateway and worker allocation

**Problem:** clients need a stable WebSocket endpoint and bounded placement behavior as workers appear, fill, or disappear.

**Planned solution:** implement FastAPI WebSocket session handling, etcd worker registration/discovery adapter, local registry snapshots, eligibility filter, round-robin strategy, gRPC channel/client, bounded acceptance/allocation timeouts, and pre-forward retry. Buffer audio up to a configured limit until `UtteranceAccepted`; then stream ordered audio.

**Exit:** fake-adapter tests cover success, rejection, timeout/cancel, second-candidate retry before forwarding, and explicit failure after forwarding begins; local Compose integration proves gateway-to-worker allocation. No transparent post-forward reassignment.

## Stage 4 — VAD, utterance lifecycle, and safe cleanup

**Problem:** speech segmentation and disconnect/cancel paths can leak native state or capacity.

**Planned solution:** integrate Silero VAD FP32 through ONNX Runtime behind a VAD port; coordinate segmentation and utterance start/finish; enforce audio inactivity/duration limits; implement explicit state transitions, idempotent cleanup, safe executor ownership, and reservation release exactly once.

**Exit:** deterministic VAD adapter tests plus native integration fixtures; cancellation, finalization, overflow, disconnect, and native-operation-in-flight cases release bounded resources and do not emit stale results.

## Stage 5 — Worker batching and capacity behavior

**Problem:** per-stream inference work must be scheduled fairly while preserving each stream's recognition state.

**Planned solution:** implement a no-duplicate ready queue, configurable FIFO batch policy, atomic admission controller, one worker-local native executor initially, bounded audio backlog, effective batch metrics, and graceful worker draining. Verify Sherpa concurrency/state safety before changing executor parallelism.

**Exit:** policy tests prove queue membership, capacity, and fairness invariants; native integration measures throughput and latency over controlled batch/workload settings. FIFO is an initial policy, not presumed optimal.

## Stage 6 — Observability, load evaluation, and tuning

**Problem:** performance claims are meaningless without representative workloads, client-side headroom, and reproducible measurements.

**Planned solution:** instrument gateway and worker with Prometheus metrics and structured JSON logs; provide optional Grafana dashboards; build custom asyncio load generator for paced audio, speech/silence turns, connection ramps/churn, transcript collection, latency percentiles, failures, and WER where references exist. Run generator independently when capacity results matter.

**Exit:** documented test environment, corpus/model/config, throughput/concurrency, p50/p95/p99, first-partial latency, WER, failure rate, CPU and memory; tune provisional limits from evidence. A roughly 300 ms first-useful-partial objective is an untested target only.

## Stage 7 — Advanced reliability (future)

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
- Audio format, model sample-rate constraints, VAD policy, and client message schema need explicit agreement before protocol code is finalized.

