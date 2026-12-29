# Streaming ASR Architecture

## Status and evidence labels

This document records decisions visible in the referenced design conversation. **Agreed** means directly settled or explicitly accepted there. **Provisional** means a practical starting point that still needs validation. **Untested target** means an objective to measure, not a promise. **Future** means outside the first implementation stage. The source conversation export truncates some long messages, so details not recoverable from it are not represented as approved decisions.

The standalone worker has implementation and recorded benchmark evidence in [WORKER_BENCHMARK.md](WORKER_BENCHMARK.md). Verification evidence belongs to the worker report and gateway milestone notes; this architecture document makes no production-capacity claim.

**Current performance direction:** [Nemotron model evaluation and integration](NEMOTRON_EVALUATION_PLAN.md) is the active P0 plan, based on [single-client latency evidence](SINGLE_CLIENT_LATENCY_PLAN.md). Phase 1 is model-only; production integration and default changes require separate approval. The [scaling optimization plan](SCALING_OPTIMIZATION_PLAN.md), [ADR 0003](adr/0003-measurement-led-scaling-optimization.md) and [ADR 0004](adr/0004-allocation-deadline-correctness.md) preserve the deferred concurrent-serving architecture and implemented packetization/deadline changes. Existing configuration, contracts and ownership remain unchanged until individually approved changes are implemented and measured.

The current worker checkpoint is English streaming Zipformer 2023-06-26 (INT8
encoder, FP32 decoder/joiner, two native compute threads). Both this checkpoint
and the earlier 20M model have explicit profiles; the June profile is the worker
default. Shared checkpoint metadata, gRPC measurements and migration commands are
recorded in [the worker model comparison](WORKER_MODEL_COMPARISON.md). Model
selection does not change scheduling ownership or the wire contract.

The gateway has G1-G8 implementation: session/audio/VAD/utterance ownership, real worker RPC adapters, discovery/status/embedded scheduling, production composition, server drain and bounded observability. See [G8 checks](GATEWAY_G8.md) and [G9 benchmark tooling/diagnostic evidence](GATEWAY_BENCHMARK.md). The CLI composes native Silero and real worker gRPC; readiness requires usable VAD, synchronized discovery and a fresh eligible worker. The [live local review](GATEWAY_E2E.md) records real etcd, native two-worker integration, independent speech boundaries and reproducible outcomes. Larger workloads and deployment capacity remain measurement work. The project owner adopted [Gateway Implementation Specification](GATEWAY_IMPLEMENTATION_SPEC.md), superseding older gateway defaults/messages. Use [STREAMING_CONTRACT.md](STREAMING_CONTRACT.md) and the [G0-G9 plan](IMPLEMENTATION_PLAN.md#gateway-implementation-sequence). Worker schema remains authoritative. See ADRs [0001](adr/0001-adopt-gateway-spec.md) and [0002](adr/0002-gateway-etcd-json-discovery.md).

G6 owns one bounded channel pool per composition, keyed by worker instance/address. Independent utterance RPCs and unary status polls reuse channels; one request lock and one response iterator own each recognition call. RPC completion callbacks release channel references. Membership retirement rejects new calls while healthy existing calls finish; retired/closing channels count toward the limit until physical close. Process shutdown explicitly closes channels and cancels remaining calls. Discovery must prevent reacquiring obsolete endpoints after retirement finishes. Channels do not own remote inference capacity.

G7 uses HTTPX and the existing etcd v3 JSON gateway for a bounded linearizable range followed by a revision+1 watch. Reconciliation disables new allocation while healthy calls continue. Local membership generations and poll serials reject obsolete/out-of-order status; eligibility requires synchronized discovery and fresh successful READY/free-slot status from poll start. Stable local round robin and bounded acceptance attempts choose a worker without changing its remote counters. Only the worker reserves capacity. Handed-off audio remains on one call; retries happen only before handoff. A bounded linearizable range verifies the open watch before membership expires. Matching membership preserves fresh worker statuses. Failure or disagreement triggers reconciliation. See [ADR 0002](adr/0002-gateway-etcd-json-discovery.md).

G8's `GatewayRuntime` owns shared dependencies beside the bootstrap composition root. Native VAD uses its dedicated two-thread executor; each ASR worker remains a separate process. Health/scrapes read local state without dependency I/O. `GatewayServer` starts cooperative session drain before Uvicorn closes WebSockets, then cancels survivors and joins physical native/RPC cleanup. Native cleanup can exceed the grace deadline; a stuck native thread requires process supervision. A small off-loop OS sampler reports gateway CPU/RSS separately from worker metrics. No identifiers are metric labels.

## 1. System purpose

Build a streaming ASR serving system that accepts client audio, detects speech segments, assigns utterances to independently scalable inference workers, batches ready recognition streams, and returns partial/final transcripts. The engineering focus is distributed inference scheduling and reliable streaming orchestration, not a custom inference engine.

## 2. High-level flow

1. Client opens a WebSocket session with `start_session` and waits for `session_started`.
2. Gateway validates mono 16 kHz PCM16, receives nominal 20 ms chunks (32 ms experimental), assembles 512-sample VAD frames and retains bounded pre-roll/audio. Silero probabilities drive onset/endpoint decisions on the event loop.
3. Gateway selects an eligible worker from its local discovery snapshot and requests utterance allocation.
4. Worker atomically reserves capacity and responds `UtteranceAccepted` or rejects the request. Gateway buffers during allocation and forwards no audio until acceptance.
5. Gateway forwards sequenced audio over a bidirectional gRPC stream. Worker queues ready streams and batches inference work.
6. Worker emits partial transcripts and then a final transcript after `FinishUtterance`.
7. Gateway maps worker events and errors to snake_case WebSocket messages. A second utterance may start while the first finalizes; initially at most two are outstanding, with one receiving new speech. `end_session` flushes and drains; disconnect cancels outstanding work.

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

The gateway's embedded scheduler consists of discovery membership, a local status cache, eligibility filtering, round-robin selection and the allocator. It is not a separate service and runs no per-chunk placement. etcd stays off the audio data path. The event loop owns session/utterance metadata and buffers; a separate bounded two-thread VAD executor runs Silero with isolated session state and one in-flight VAD operation per session. Shared model execution requires native-runtime validation.

The audio path is WebSocket receive -> sample framing/pre-roll -> VAD coordination -> utterance lifecycle -> allocation/accepted worker RPC -> transcript mapping/WebSocket writer. Raw PCM is preserved for the worker while normalized float samples go to VAD. Actual VAD execution occurs outside the event loop. Discovery and status tasks supply snapshots to allocation alongside this path.

Suggested module boundaries (create files as behavior is implemented, not all at once):

```text
services/gateway/src/asr_gateway/
  main.py, bootstrap.py, config.py
  domain/ (session, utterance, worker_snapshot, errors)
  application/ (session_manager, utterance_manager, audio_pipeline, vad_coordinator, worker_allocator)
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

This is the target organization, not a requirement to refactor the implemented worker or create every module at once. The standalone worker evidence is recorded in WORKER_BENCHMARK.md. Gateway milestones must preserve worker regressions and reuse its one shared Zipformer recognizer per process and separate native stream state per utterance.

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
| Worker API | `grpc.aio` | Implemented; see worker contract and recorded benchmark |
| Contract | Existing versioned Protocol Buffers | Gateway reuses implemented RecognitionWorker service; no schema extension required |
| VAD | Silero VAD FP32 using ONNX Runtime | Selected direction; model/package versions unverified |
| ASR | Sherpa-ONNX with streaming Zipformer RNN-T | Selected direction; exact model and native compatibility unverified |
| Discovery | etcd v3 JSON gateway via HTTPX for worker registration and gateway discovery | Live lease/range/watch checks and native baseline recorded in [the review](GATEWAY_E2E.md) |
| Audio/config | NumPy; Pydantic Settings plus YAML | Selected direction; exact schema/precedence unresolved |
| Dependencies | Existing repository `uv` workspace | Extend existing package/lock conventions for gateway |
| Observability | Prometheus, Grafana, structured JSON logs | Selected direction; metric names and dashboards to be implemented |
| Tests/load | pytest, pytest-asyncio, custom asyncio real-time audio load generator | Selected direction; workload/data set not yet chosen |
| Runtime packaging | Docker and Docker Compose | Selected for initial local development; production orchestration undecided |

Explicitly excluded from initial scope absent a new decision: Kafka/RabbitMQ, Redis, PostgreSQL, Kubernetes, Ray Serve, Triton, Celery, and a custom inference engine.

## 7. A5.3 — Deployment and configuration (finalized provisional baseline)

Gateway defaults below follow the newly adopted spec, replacing older handoff values. They remain provisional and configurable. Additional finite local development ceilings and exact end/overload decisions are in spec section 17. Worker defaults are distinguished from gateway proposals and are not retuned by this documentation update.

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
| Worker capacity | 1 reserved utterance by current default | Configurable; retain recorded W12 baseline until broader measurements justify tuning |
| Maximum utterance audio | 60 seconds | Matches provisional max duration below |
| Gateway retained PCM | 1 second = 32,000 bytes/session | Account across pre-roll, assembly, pending and in-flight real audio; not per buffer |
| Per-session outstanding utterances | 2 | At most one receives new audio; another may finalize |
| Allocation retries | Up to 2, hence at most 3 total attempts | Only before audio forwarding; all share total time budget |
| Worker acceptance timeout | 100 ms | Provisional; from conversation |
| Total allocation timeout | 200 ms | Provisional; from conversation |
| Worker status RPC timeout | 300 ms | Provisional; from conversation |
| Worker status polling / maximum age | 500 ms / 1,500 ms | Bound/stagger polls; measure age locally from poll start |
| Client chunk / VAD frame | 320 / 512 samples | 20 / 32 ms at 16 kHz; frame assembly preserves remainder |
| VAD onset / offset | 0.50 / 0.35 | Hysteresis; one onset frame initially |
| VAD pre-roll / endpoint silence | 200 / 500 ms | Endpoint rounded to VAD frame boundary, normally 512 ms |
| Worker inference batch policy | FIFO, max batch 4, zero intentional wait | Provisional HLD starting point; benchmark and tune |
| Worker executor threads | 1 application thread | Exclusive owner of native recognizer state |
| Native model compute threads | 2 in current Sherpa adapter | Separate from the single application executor; recorded with measurements |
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
| Gateway VAD executor / worker inference executor | 2 / 1 threads | Separate processes; gateway native state serialized per session |

PCM16 mono 16 kHz uses 32,000 bytes/sec (31.25 KiB/sec). Gateway pending PCM accounting combines all retained raw sample ranges in the session; normalized VAD arrays are bounded separately through the submission cap. The worker's separate 1,000 ms pending-audio bound is computed from its validated format. Capacity remains measurement-driven; 20% headroom is an initial policy, not a capacity result.

The older `max_allocation_attempts: 2` proposal is superseded by `max_allocation_retries: 2` (three total attempts at most). Preserve no chunk ACK, strict sequence/count validation and session survival after recoverable utterance failure. Worker integration uses `/streaming-asr/v1/workers/`, JSON `instance_id`/`address`, and actual GetStatus fields rather than the new source spec's conceptual metadata.

## 8. Performance and reliability goals

Targets discussed in the design are **untested targets**, not achieved results: first useful partial transcript latency around 300 ms was used as a design objective; actual latency, WER, sustainable concurrent sessions, throughput, memory, CPU/GPU behavior, and failure rate must be measured. The 100/200 ms allocation defaults consume a substantial portion of that latency budget and may need adjustment.

Use p50/p95/p99 latency, first-partial time, WER, allocation failures, queue delay, batch size, inference throughput, event-loop lag, memory, and CPU/GPU utilization. Avoid unique IDs as metric labels. Separate load-generator resources from the serving cluster when making meaningful capacity claims.

## 9. Unresolved validation items

- Select and pin exact Python, FastAPI, gRPC, Protobuf, ONNX Runtime, Sherpa-ONNX, Silero, Zipformer model, etcd, and `aetcd` versions.
- Validate `aetcd` lease renewal, prefix watch revisions, transactions, reconnect/watch resumption, and compatibility.
- Verify model files, streaming behavior, sample rate/audio format, thread safety, executor choices, CPU memory, and optional GPU compatibility.
- Implement and validate the adopted snake_case client contract and VAD segmentation defaults; do not reuse the older dotted-event proposal.
- Benchmark provisional limits; define test corpus and WER procedure; clarify deployment target beyond local Compose.
- Specify TLS/authentication, network exposure, secrets, worker lease TTL/renew interval, load report freshness, and draining behavior before production use.


