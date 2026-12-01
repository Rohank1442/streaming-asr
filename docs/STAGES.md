# Problems, Solutions, and Project Stages

## Status legend

- **Agreed design:** explicitly selected in the design conversation.
- **Planned:** included as intended implementation work, not yet built.
- **Provisional:** conservative initial value or choice that requires validation.
- **Future:** deliberately deferred beyond the initial foundation.
- **Untested target:** a measurement objective, not an achieved result.

The first implementation slice proves a WAV client can stream through gRPC to Sherpa and receive partial/final transcripts. The agreed implementation boundary is to complete and benchmark the standalone worker before gateway integration. See the [run instructions](../README.md) and [streaming contract](STREAMING_CONTRACT.md).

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

## Stage 3 - Complete standalone worker inference architecture

**Problem:** the current worker decodes one stream as chunks arrive and lacks the ready queue, batched inference, and full ownership/lifecycle components in the worker HLD.

**Planned solution:** create native stream state before acceptance; add bounded per-utterance audio buffers, a no-duplicate ready queue, FIFO batches up to four with zero intentional wait, and an inference coordinator. Run all native operations through one dedicated executor thread, with one batch at a time. Sherpa `decode_streams` support for four ready streaming Zipformer streams has been verified locally.

**Exit:** stream lifecycle, batch membership, cancellation, queue bounds, and exactly-once capacity release are verified; native integration exercises multiple live streams; behavior and resource use are benchmarked and recorded. All batch, buffer, capacity, and timing values remain configurable and provisional until measured.

## Stage 4 - Worker operations and observability

**Problem:** a correct inference core still needs to be discoverable, observable, and safely drained as workers start, stall, or stop.

**Planned solution:** implement worker lifecycle management, readiness/liveness, graceful draining, etcd registration and lease renewal, status/load reporting, inference watchdog, structured logs, and Prometheus metrics.

**Exit:** worker startup, registration, stalled inference, draining, and cleanup paths are observable and verified; benchmark report captures hardware, model, configuration, latency, throughput, CPU, and memory before gateway integration.

## Stage 5 - Gateway and worker allocation

**Problem:** clients need a stable WebSocket endpoint and bounded placement behavior as workers appear, fill, or disappear.

**Planned solution:** implement FastAPI WebSocket session handling, etcd worker discovery snapshots, eligibility filtering, round-robin selection, gRPC client/channel, bounded allocation deadlines, and pre-forward retry. Buffer audio within a configured limit until the worker accepts; then forward ordered audio.

**Exit:** gateway tests cover success, rejection, timeout/cancel, retry before forwarding, and explicit failure after forwarding begins; local integration proves gateway-to-worker allocation. No transparent post-forward reassignment.

## Stage 6 - VAD and end-to-end utterance lifecycle

**Problem:** speech segmentation and disconnect/cancel paths can leak native state or capacity.

**Planned solution:** integrate Silero VAD FP32 through ONNX Runtime behind a VAD port; coordinate segmentation and utterance start/finish; enforce audio inactivity/duration limits; implement explicit state transitions, idempotent cleanup, safe executor ownership, and reservation release exactly once.

**Exit:** VAD fixtures cover speech/silence/boundaries; cancellation and finalization do not leak resources or emit stale results; WebSocket end-to-end recognition works.

## Stage 7 - System load evaluation and tuning

**Problem:** performance claims need representative workloads, client-side headroom, and repeatable measurements.

**Planned solution:** build an asyncio load generator for paced audio, speech/silence turns, connection ramps/churn, transcript collection, latency percentiles, failures, and WER where references exist. Extend measurements from the standalone worker to the integrated gateway and worker system.

**Exit:** document corpus/model/config, concurrency, throughput, p50/p95/p99, first-partial latency, WER, failures, CPU, and memory. Treat the 300 ms first-partial goal as untested until measured.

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


