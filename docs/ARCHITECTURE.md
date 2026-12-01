# Streaming ASR Architecture

## Status and evidence labels

This document records decisions visible in the referenced design conversation. **Agreed** means directly settled or explicitly accepted there. **Provisional** means a practical starting point that still needs validation. **Untested target** means an objective to measure, not a promise. **Future** means outside the first implementation stage. The source conversation export truncates some long messages, so details not recoverable from it are not represented as approved decisions.

No implementation or compatibility tests have been performed as part of this document handoff.

The implementation currently has a standalone gRPC-to-Sherpa worker slice and WAV smoke client. The full standalone worker described below is the next implementation target and must be completed and benchmarked before gateway integration. Its wire rules and the proposed WebSocket shape are in [STREAMING_CONTRACT.md](STREAMING_CONTRACT.md).

## 1. System purpose

Build a streaming ASR serving system that accepts client audio, detects speech segments, assigns utterances to independently scalable inference workers, batches ready recognition streams, and returns partial/final transcripts. The engineering focus is distributed inference scheduling and reliable streaming orchestration, not a custom inference engine.

## 2. High-level flow

1. Client opens a WebSocket session with the gateway and supplies audio configuration.
2. Gateway validates configuration and receives audio chunks, validates ordering, applies bounded buffering, and coordinates VAD/utterance lifecycle.
3. Gateway selects an eligible worker from its local discovery snapshot and requests utterance allocation.
4. Worker atomically reserves capacity and responds `UtteranceAccepted` or rejects the request. Gateway buffers during allocation and forwards no audio until acceptance.
5. Gateway forwards sequenced audio over a bidirectional gRPC stream. Worker queues ready streams and batches inference work.
6. Worker emits partial transcripts and then a final transcript after `FinishUtterance`.
7. Gateway maps worker events and errors to client WebSocket messages. Session and utterance lifecycles remain distinct.

Transport flow control does not replace application-level bounds, admission control, or proof that audio was processed.

## 3. Service boundaries and architecture

**Agreed:** A monorepo with independently deployable gateway and worker services plus narrow shared contracts. Use pragmatic Hexagonal Architecture (ports/adapters) with feature-based modules. Core policies must not import FastAPI, gRPC, etcd, or model libraries. A worker-selection strategy receives eligible worker snapshots and placement requirements; the allocator owns attempts, deadlines, and acceptance handling.

### Gateway responsibilities

- WebSocket transport and client message mapping.
- Session and utterance state management.
- Audio buffering and VAD coordination.
- Worker allocation, eligibility filtering, and worker-selection policy.
- Discovery cache/load snapshots and gRPC client/channel lifecycle.
- Health endpoints and metrics.

Suggested module boundaries (create files as behavior is implemented, not all at once):

```text
services/gateway/src/asr_gateway/
  main.py, bootstrap.py, config.py
  domain/ (session, utterance, worker_snapshot, errors)
  application/ (session_manager, utterance_manager, audio_pipeline, worker_allocator)
  scheduling/ (policy, eligibility, round_robin)
  ports/ (vad, discovery, worker_client)
  infrastructure/vad/ (silero, executor)
  infrastructure/discovery/ (etcd, registry, load_monitor)
  infrastructure/grpc/ (client, channel_pool)
  transport/ (websocket, messages, health)
  observability/ (metrics)
```

### Worker responsibilities

- Validate protocol and utterance state transitions.
- Atomically reserve/release capacity and enforce admission limits.
- Create each native recognition stream before returning `UtteranceAccepted`.
- Maintain bounded per-utterance audio buffers and ready-queue membership without duplicates.
- Coordinate FIFO batches of up to four ready streams with zero intentional batching delay.
- Execute one inference batch at a time through one dedicated executor thread; that executor exclusively owns all native recognizer operations and stream state.
- Register/renew its discovery lease and report health/load.
- Watch inference progress, report status, drain gracefully, and expose readiness/metrics.

Suggested boundaries:

```text
services/worker/src/asr_worker/
  main.py, bootstrap.py, config.py
  domain/ (utterance, capacity, lifecycle, errors)
  application/ (utterance_manager, admission_controller, inference_coordinator, lifecycle_manager)
  scheduling/ (batch_policy, ready_queue, fifo_batcher)
  ports/ (recognizer, registration)
  infrastructure/inference/ (sherpa, executor)
  infrastructure/discovery/ (etcd_registrar)
  transport/ (grpc_service, message_mapper)
  observability/ (metrics, watchdog)
```

This is the target organization, not a requirement to create every module at once. Implement the worker in increments, and finish the standalone worker—including discovery, health/status, draining, logs, metrics, and an independent benchmark—before starting gateway integration. Keep one shared Zipformer recognizer per process and separate native stream state per utterance.

Suggested shared packages: `packages/asr_contracts` for versioned `.proto` and generated bindings; `packages/asr_common` only for truly shared audio/identifier/logging/clock primitives. Gateway-specific session logic and worker inference details stay private to their services.

## 4. State, scheduling, and resource ownership

- Use explicit state enums and legal transition methods for sessions, utterances, and worker lifecycle; terminal utterances cannot reactivate.
- Distinguish logical cancellation from physical cleanup. Stop new audio and future scheduling, let in-flight native work finish safely, discard canceled results, free recognition state, and release the reservation exactly once.
- Keep all native recognizer operations and state under the exclusive ownership of one dedicated inference executor thread per worker. The native runtime may use its configured compute threads internally. Permit only one inference batch at a time.
- Feed audio to each stream, check readiness, and enqueue eligible streams exactly once. Select up to four in FIFO order and call Sherpa's multi-stream decode operation. The batch limit is a worker policy; benchmark it before tuning.
- Use composition and narrow Protocol-style ports for replaceable policies/adapters. Start with round-robin worker selection over eligible snapshots and FIFO batch selection as the initial simple policies (initial choice, not benchmark-proven optimal).
- Worker capacity reservations must be atomic. A draining/unhealthy worker cannot accept new allocations.

## 5. Wire protocol and failure semantics

**Agreed:** Internal gateway-worker communication is bidirectional gRPC (`grpc.aio`) using Protocol Buffers. gRPC provides per-RPC ordering, transport flow control, cancellation, deadlines, and standard status codes. Application code still validates sequence, state, limits, and cleanup.

- Require `UtteranceAccepted` before audio forwarding; bounded gateway-side buffering continues during allocation.
- Include monotonically increasing chunk sequence numbers; worker rejects gaps, duplicates, invalid message order, or audio after finalization begins. `FinishUtterance` carries expected chunk count.
- No per-chunk application ACK in the initial design. Use allocation acknowledgment and terminal recognition result/RPC completion.
- Permit bounded alternate-worker allocation retries only before any audio is forwarded. Cancel a timed-out attempt before selecting another worker. After forwarding begins, failure ends the utterance; no transparent replay/state recovery in initial release.
- Error code mapping: invalid audio config → `INVALID_ARGUMENT`; invalid ordering → `FAILED_PRECONDITION`; capacity/buffer limit → `RESOURCE_EXHAUSTED`; unavailable/draining → `UNAVAILABLE`; deadline → `DEADLINE_EXCEEDED`; cancellation → `CANCELLED`; unexpected inference failure → `INTERNAL`. Gateway maps these to client errors with code, retryability, and scope.
- Utterance failures should preserve an otherwise valid session. Invalid session initialization rejects the session; protocol violations may close the connection; disconnect cancels outstanding utterances.
- Silent audio dropping is prohibited. Buffer overflow fails explicitly.

## 6. Technology selections and confidence

| Area | Selected direction | Confidence / validation |
|---|---|---|
| Runtime | Python 3.11 for gateway and worker; native libraries for expensive computation | Agreed; actual package compatibility untested |
| Gateway | FastAPI + Uvicorn + asyncio; WebSocket `/v1/asr/stream`; HTTP `/health/live`, `/health/ready`, `/metrics` | Selected; load/operational behavior untested |
| Worker API | `grpc.aio` | Selected; streaming protocol implementation untested |
| Contract | Protocol Buffers | Selected; schema/version policy not yet exercised |
| VAD | Silero VAD FP32 using ONNX Runtime | Selected direction; model/package versions unverified |
| ASR | Sherpa-ONNX with streaming Zipformer RNN-T | Selected direction; exact model and native compatibility unverified |
| Discovery | etcd v3 HTTP gateway via `httpx` for worker registration; `aetcd` candidate for gateway discovery | Worker registration uses leased keys; gateway watch and reconnect behavior require validation |
| Audio/config | NumPy; Pydantic Settings plus YAML | Selected direction; exact schema/precedence unresolved |
| Dependencies | `uv` | Selected direction; lock/build setup not implemented |
| Observability | Prometheus, Grafana, structured JSON logs | Selected direction; metric names and dashboards to be implemented |
| Tests/load | pytest, pytest-asyncio, custom asyncio real-time audio load generator | Selected direction; workload/data set not yet chosen |
| Runtime packaging | Docker and Docker Compose | Selected for initial local development; production orchestration undecided |

Explicitly excluded from initial scope absent a new decision: Kafka/RabbitMQ, Redis, PostgreSQL, Kubernetes, Ray Serve, Triton, Celery, and a custom inference engine.

## 7. A5.3 — Deployment and configuration (finalized provisional baseline)

The conversation has not recorded a detailed A5.3 approval. The following is the conservative baseline to carry forward for documentation and initial implementation; values are provisional and must be revisited with measurements.

### Deployment topology

- Local development: gateway, worker, and load generator run as Python processes on the Windows development machine; etcd runs as a Docker Compose service. Start CPU-only. Prometheus and Grafana are optional Compose services for observability/benchmarks.
- Containerize gateway and worker separately so they can be built and deployed independently. Compose is the initial integration environment, not a production availability claim.
- Model artifacts are mounted/provided to workers through an explicit configured path; do not bake large model files into the image by default. Pin/checksum artifacts in a future reproducibility pass.
- Bind service ports to the Compose network by default. Expose only gateway client/health endpoints to the host for local use. Use health and readiness checks before routing work.
- Use graceful shutdown: gateway stops new sessions/allocations and cancels or drains owned work within a configured grace period; workers mark themselves draining, stop new reservations, finish/cancel bounded in-flight work, then release their lease. Exact semantics and grace period require implementation validation.
- No production secrets, TLS, multi-host networking, GPU setup, or orchestrator are approved by this baseline. Add these before any production deployment.

### Configuration approach

- Typed Pydantic Settings models, YAML defaults for local development, environment variables for deployment overrides/secrets. Proposed precedence: built-in defaults < YAML < environment. This precedence is a provisional convention, not a recovered explicit decision.
- Validate at startup: required model paths/files, model/runtime compatibility where detectable, positive limits, timeout relationships, valid audio format, and service endpoint values. Fail fast with field-specific errors.
- Keep secrets out of YAML committed to source control and out of logs. Provide an example configuration with safe local values and document every setting's unit, default, and whether reload is supported.
- Configuration is immutable after startup in the initial release; changes require restart unless dynamic reload is explicitly designed later.

| Setting | Conservative provisional default | Notes |
|---|---:|---|
| Gateway listen | `0.0.0.0:8000` in container; host mapping local only | Configure explicitly |
| Worker gRPC listen | `0.0.0.0:50051` in container | Internal network initially |
| etcd endpoint | `http://etcd:2379` in Compose | Local development only; auth/TLS later |
| Discovery prefix | `/streaming-asr/v1/workers/` | Versioned namespace; provisional |
| Worker capacity | 8 concurrent utterances | Low-memory CPU starting point; benchmark and tune |
| Maximum utterance audio | 60 seconds | Matches provisional max duration below |
| Gateway pre-accept buffer | 2 seconds of mono 16 kHz PCM16 audio | Approx. 64 KiB per pending utterance; configurable cap; format-dependent |
| Per-session active utterances | 1 | Conservative until client protocol semantics are implemented |
| Allocation attempts | 2 total | Retry another eligible worker only before forwarding |
| Worker acceptance timeout | 100 ms | Provisional; from conversation |
| Total allocation timeout | 200 ms | Provisional; from conversation |
| Worker status RPC timeout | 300 ms | Provisional; from conversation |
| Worker inference batch policy | FIFO, max batch 4, zero intentional wait | Provisional HLD starting point; benchmark and tune |
| Worker executor threads | 1 application thread | Exclusive owner of native recognizer state |
| Native model compute threads | 2 | Provisional HLD value; validate on target hardware |
| Worker pending audio | 1,000 ms per utterance | Provisional HLD bound; overflow fails explicitly |
| Worker capacity headroom | 20% | Provisional HLD policy; capacity is benchmark-determined |
| etcd worker lease TTL | 5 s | Provisional HLD value; renew every 1 s |
| Worker health watchdog interval | 250 ms | Provisional HLD value |
| Inference stall threshold | 2 s | Provisional HLD value |
| Audio inactivity timeout | 5 s | Provisional; from conversation |
| Finalization timeout | 2 s | Provisional; from conversation |
| Maximum utterance duration | 60 s | Provisional; from conversation |
| Worker drain timeout | 30 s | Provisional HLD value; validate with native call behavior |
| gRPC message size | 1 MiB | Provisional ceiling; chunk design should keep messages much smaller |
| VAD/inference executor workers | 1 per process initially | Avoid hidden oversubscription; tune from profiling |

Memory estimate for PCM16 mono 16 kHz is 32 KiB/sec. The pre-accept buffer cap should be computed from the validated audio format, not assumed for arbitrary input. The worker's 1,000 ms pending-audio bound is likewise computed from the validated format. Capacity remains configurable and must be set from measured memory and inference behavior; 20% headroom is an initial policy, not a capacity result.

The earlier communication proposal also mentioned `max_allocation_attempts: 2`, no chunk ACK, `fail_on_sequence_violation: true`, and preserving the session after utterance failure. Those values/behaviors are carried forward as provisional configuration defaults where appropriate.

## 8. Performance and reliability goals

Targets discussed in the design are **untested targets**, not achieved results: first useful partial transcript latency around 300 ms was used as a design objective; actual latency, WER, sustainable concurrent sessions, throughput, memory, CPU/GPU behavior, and failure rate must be measured. The 100/200 ms allocation defaults consume a substantial portion of that latency budget and may need adjustment.

Use p50/p95/p99 latency, first-partial time, WER, allocation failures, queue delay, batch size, inference throughput, event-loop lag, memory, and CPU/GPU utilization. Avoid unique IDs as metric labels. Separate load-generator resources from the serving cluster when making meaningful capacity claims.

## 9. Unresolved validation items

- Select and pin exact Python, FastAPI, gRPC, Protobuf, ONNX Runtime, Sherpa-ONNX, Silero, Zipformer model, etcd, and `aetcd` versions.
- Validate `aetcd` lease renewal, prefix watch revisions, transactions, reconnect/watch resumption, and compatibility.
- Verify model files, streaming behavior, sample rate/audio format, thread safety, executor choices, CPU memory, and optional GPU compatibility.
- Finalize client WebSocket message schema, audio encoding/sample-rate contract, VAD segmentation behavior, and partial/final semantics.
- Benchmark provisional limits; define test corpus and WER procedure; clarify deployment target beyond local Compose.
- Specify TLS/authentication, network exposure, secrets, worker lease TTL/renew interval, load report freshness, and draining behavior before production use.


