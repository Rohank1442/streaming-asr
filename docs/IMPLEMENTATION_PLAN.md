# Implementation Plan and Verification Strategy

## Scope

This plan is for a future implementation phase. The current deliverable is documentation; no services, contracts, configuration files, or tests have been implemented. Steps below are recommendations ordered to reduce integration risk. “Verify” lists future checks and does not imply they have run.

## A6 — Incremental implementation plan

### 0. Confirm inputs and baseline

- Review `AGENTS.md` and `docs/ARCHITECTURE.md`.
- Select and document client audio format, sample rate, channel count, PCM encoding, WebSocket request/event schema, and VAD segmentation semantics.
- Choose a small redistributable audio fixture with a reference transcript and record licensing/source.
- Record machine OS, CPU, RAM, Python version, Docker availability, and constraints.
- Carry A5.3 defaults as configurable provisional values; create no production claims.

**Verify:** written contract examples and config table are internally consistent; unknowns are marked. No tests are implied here.

### 1. Establish repository and quality tooling

- Create the monorepo directories only as code is added: `services/gateway`, `services/worker`, `packages/asr_contracts`, `packages/asr_common`, and a later `tools/loadgen`.
- Configure a `uv` workspace and lockfile; target Python 3.11 initially.
- Add Ruff format/lint, mypy, pytest, pytest-asyncio, and CI checks. Keep generated code in a separate package area.
- Add typed Pydantic Settings/YAML configuration and an example local config based on A5.3.

**Verify:** clean environment can resolve the lock; formatting, lint, type-check and empty test suite run in CI; malformed or missing critical config fails at startup.

### 2. Define wire contract and pure domain behavior

- Define versioned Protobuf messages/RPC for allocate/accept, start/audio/finish, partial/final, error, and worker status as needed.
- Define legal session/utterance/worker transitions and typed domain errors.
- Implement sequence and expected chunk-count checks, cancellation semantics, capacity reservation invariants, worker eligibility, and round-robin selection as framework-independent code.
- Keep ports small: worker client, discovery, VAD, recognizer, registration, clock where timing matters.

**Verify:** unit tests cover valid/invalid ordering, missing/duplicate chunks, terminal state behavior, capacity exhaustion, concurrent reservation atomicity, draining exclusion, fairness/cursor behavior, and deterministic deadlines using a fake clock. Protobuf generation is reproducible.

### 3. Build worker recognition vertical slice

- Implement `grpc.aio` service and message mapping.
- Implement admission controller and utterance manager with bounded audio/state memory.
- Implement a `Recognizer` adapter for Sherpa-ONNX streaming Zipformer RNN-T, loading model artifacts from a configured path.
- Use one executor/thread of native work initially; confirm native library state/thread-safety and cancellation behavior before increasing concurrency.
- Implement structured logs, readiness/liveness, registration/lease lifecycle, and graceful draining.

**Verify:** fake recognizer integration tests exercise RPC protocol and cleanup; native CPU smoke test loads exact model/runtime and processes a fixture with partial and final result; failure tests cover invalid model/config, cancellation, timeout, sequence violation, capacity rejection, and shutdown while work is pending. Record exact versions and resource use.

### 4. Build gateway and allocation flow

- Implement FastAPI/Uvicorn routes: WebSocket `/v1/asr/stream`, HTTP `/health/live`, `/health/ready`, `/metrics`.
- Build a gateway composition root; WebSocket adapter delegates to session/application services.
- Implement discovery adapter/cache (`aetcd` is a candidate), lease/watch recovery, worker health/load freshness, and eligibility filtering behind ports.
- Implement gRPC client/channel lifecycle and allocator with total deadline, bounded attempts, cancellation, and acceptance handling.
- Buffer within a strict per-utterance limit until acceptance; forward sequenced audio only after acceptance. Do not retry elsewhere after audio forwarding begins.

**Verify:** unit tests with fakes for discovery changes/stale workers, no eligible worker, rejection, timeout and cancel, pre-audio retry, no post-audio retry, bounded buffer overflow, WebSocket disconnect, and session preservation after utterance failure. Integration test against etcd + worker in Compose.

### 5. Add VAD and end-to-end utterance lifecycle

- Implement Silero VAD FP32/ONNX Runtime adapter and isolate native calls through a measured executor boundary.
- Wire audio normalization/format validation, speech start/end decisions, utterance allocation/finalization, partial/final forwarding, and timeouts.
- Make cleanup idempotent and retain capacity while native work still owns the recognizer state.

**Verify:** VAD fixtures cover speech, silence, boundary, and noisy cases; tests exercise disconnect during allocation/inference, inactivity, max duration, finalization timeout, stale result suppression, and exactly-once release. Measure CPU, event-loop lag, memory, and VAD delay.

### 6. Add batching and worker limits

- Implement ready queue with no duplicate entries and pluggable `BatchPolicy`; begin FIFO.
- Add explicit batch-size and batch-wait limits as configurable values; select conservative defaults only after initial measurements.
- Add audio backlog and recognition-state memory limits; expose queue and batch metrics.
- Preserve exclusive state ownership and benchmark executor settings before raising capacity.

**Verify:** deterministic tests for queue order, no duplicates, readiness changes, cancellation while queued, max batch, wait bounds, capacity and draining; native tests compare latency/throughput at controlled batch sizes.

### 7. Observability and workload evaluation

- Add Prometheus metrics for connected sessions, event-loop lag, VAD latency/queue wait, allocation latency/failures, first-partial latency, worker allocations, ready queue depth, batch execution/effective size, backlog, memory, CPU/GPU, throughput, and errors.
- Add structured JSON logs with session/utterance/worker/instance IDs; never add these IDs as metric labels.
- Create optional Grafana dashboards and a custom asyncio load generator with real-time-paced audio, silence/speech patterns, ramp/churn, response handling, percentiles, failure accounting, and WER where reference transcripts are available.
- Run load generator independently for meaningful cluster-capacity measurements.

**Verify:** dashboards show expected data without high-cardinality labels; benchmark runs are reproducible and record hardware, model, versions, config, corpus, warm-up, duration, and client-side CPU/network headroom. Report p50/p95/p99, first useful partial latency, WER, throughput, failures, memory, CPU/GPU. Treat ~300 ms first useful partial as an untested objective, not a pass/fail claim until methodology is defined.

### 8. Containerize and document operations

- Create separate gateway/worker Dockerfiles and a Compose setup for etcd and services; optional Prometheus/Grafana profiles.
- Mount model artifacts through configured paths; add health checks, non-secret sample config, and graceful shutdown behavior.
- Document local startup, fixture/model acquisition, configuration, logs/metrics, and cleanup.

**Verify:** clean local environment can build and start the Compose topology; health/readiness status reflects dependencies and model loading; worker disappearance/drain is handled; shutdown exits within documented grace in ordinary conditions. This verifies local development only, not production readiness.

## Test pyramid

| Layer | Primary focus | External dependencies |
|---|---|---|
| Unit | Domain transitions, sequence rules, scheduling, capacity, timeout logic | Fakes only |
| Async component | Gateway/worker orchestration and cancellation | Fake ports/in-process gRPC where suitable |
| Contract | Protobuf compatibility, message mapping, error/status behavior | Generated contracts |
| Integration | etcd watches/leases, real gRPC, ONNX/Sherpa adapters | Compose/native packages/model fixture |
| End-to-end | WebSocket → allocation → streaming recognition → final result | Full local stack |
| Load/accuracy | Sustainable capacity, latency distribution, WER, churn | Independent load generator, corpus, target hardware |

## Acceptance discipline

- A passing unit test does not establish native model compatibility or performance.
- A local Compose run does not establish production security, high availability, or multi-host behavior.
- Keep expected values and thresholds in source control, with a note explaining the measurement method and hardware.
- Do not add per-chunk ACKs, post-forward retries, advanced replay, or new infrastructure without an explicit design decision and testable requirement.

