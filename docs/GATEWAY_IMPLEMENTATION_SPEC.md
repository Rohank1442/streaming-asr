# Streaming ASR Gateway — Implementation Specification v1.0

**Current measurement priority (2026-12-28):** [Single-client latency plan](SINGLE_CLIENT_LATENCY_PLAN.md); concurrency optimization is deferred, not removed. No gateway contract or default changes are authorized by this priority.

**Optimization follow-on (2026-12-25):** [Scaling optimization plan](SCALING_OPTIMIZATION_PLAN.md) records packetization, VAD dispatch, worker capacity, backpressure and distributed-serving changes. Phase 1A adds independent `worker_packet_max_samples` (1–1,600 samples, default 320 / 20 ms); Phase 1B supports nominal `client_chunk_samples` 320 or 512, and Phase 1C uses the existing work-conserving packetizer with a 1,536-sample (96 ms) candidate cap. The 32 ms worker cap reduced packet counts, but neither that nor 32 ms ingress/96 ms egress are validated performance defaults. VAD stays at 512, wire contracts and defaults are unchanged; clients still accept/send aligned short boundaries. Later scheduling policies require approval.

**Repository baseline, adopted 2026-12-04.** The project owner selected this gateway specification. This document records the target design; implementation evidence is in [G8](GATEWAY_G8.md) and [G9 benchmark tooling/local diagnostics](GATEWAY_BENCHMARK.md). The [live local review](GATEWAY_E2E.md) records real-etcd validation, the discovery fix and the scope of the measured baseline. These gateway choices supersede older proposals. The existing worker's Protobuf schema and registration format remain the contract. See [STREAMING_CONTRACT.md](STREAMING_CONTRACT.md), [ARCHITECTURE.md](ARCHITECTURE.md), [milestones](IMPLEMENTATION_PLAN.md#gateway-implementation-sequence), and [ADR 0001](adr/0001-adopt-gateway-spec.md).

The repository adaptations in sections 5.6 and 7.2 replace the source handover's conceptual worker fields. They require no worker schema or behavior changes. Section 17 resolves baseline protocol and resource choices; pinned model/runtime compatibility evidence is in [G4](GATEWAY_G4.md), with production composition/native smoke in [G8](GATEWAY_G8.md).

## 1. Purpose and scope

Implement the gateway of a distributed real-time streaming ASR system. The inference worker is already implemented according to the project owner; its actual repository and protocol must be inspected before integration. Deliver a correct, observable, maintainable end-to-end baseline before optimizing. The design targets eventual 10,000 concurrent connected sessions and a candidate P95 first-useful-partial latency of 300 ms; neither target is validated. Connected sessions are not equivalent to simultaneously speaking utterances.

This specification captures the foundation design from Stages 0–2 and simple mechanisms needed from later stages. It is not an instruction to implement advanced scheduling or redesign the worker. All numerical defaults below are provisional, configurable and subject to measurements. The latest audio chunk decision is 20 ms, superseding the earlier 50 ms proposal.

## 2. High-level design

```mermaid
flowchart TD
  C[Clients] <-->|Persistent WebSocket: PCM / JSON| WS
  subgraph G[Gateway process]
    subgraph EL[Main thread: asyncio event loop]
      WS[FastAPI WebSocket transport] <--> SM[Session Manager]
      SM --> AP[Audio Pipeline: frame assembly / pre-roll]
      AP --> VC[VAD Coordinator: ordered bounded submissions]
      VC --> UM[Utterance Manager: onset / endpoint / ownership]
      AP --> UM
      UM <-->|Allocate on onset| WA[Worker Allocator]
      subgraph ES[Embedded Scheduler]
        DW[etcd discovery watcher] --> WR[Local membership registry]
        LM[Load monitor] --> LC[Local status cache]
        WR --> EF[Eligibility filter]
        LC --> EF
        EF --> RR[Round-robin policy]
        RR --> WA
      end
      WA <--> GC[gRPC Client / Channel Pool]
      UM <-->|Audio / transcripts| GC
      UM --> WS
      MG[Lifecycle / health / metrics / logs]
    end
    subgraph VX[Separate bounded VAD executor: initially 2 threads]
      VA[Silero adapter] --> VM[Shared ONNX model / separate recurrent state per session]
    end
    VC <-->|Frame + session state / probability| VA
  end
  E[(etcd)] -->|Membership watch| DW
  GC <-->|One bidirectional RPC per utterance| W[Inference worker pool]
  LM <-->|Unary GetStatus via reusable channels| W
  W -->|Register / renew lease| E
  P[Prometheus] -->|Scrape| MG
  P -->|Scrape| W
```

The gateway owns client connections, acoustic speech segmentation and worker allocation. The worker owns authoritative admission, native recognition state, local ready queue, batch scheduling, synchronous inference execution and transcript generation. Every gateway has its own embedded scheduler, no separate scheduler service. Multiple gateways and workers can run independently. etcd is not on the per-audio-chunk data path. Audio travels directly client → gateway → worker; transcripts return in reverse.

## 3. Technology and deployment

Python 3.11, asyncio, FastAPI + Uvicorn for WebSockets, grpc.aio + existing Protobuf contracts for worker RPC, Silero VAD ONNX FP32, NumPy, etcd async client (candidate aetcd; validate installed version and watch/lease semantics), typed configuration, pytest and pytest-asyncio, structured logs, Prometheus. Use existing repository tooling and package conventions rather than imposing a new build system. Local Windows development may run Python processes natively with etcd in Docker; Docker Compose is the baseline multi-service deployment. Linux containers for repeatable deployment, independently scalable gateway and worker processes. Keep model assets external/configurable and record their version/checksum. Bind and advertised endpoints may differ. No Kafka, Redis, database, Kubernetes, Ray or Triton dependency in this baseline. Production TLS/authentication and network access controls are required before public deployment; local development is not production security.

## 4. Configuration defaults

| Setting | Initial value |
|---|---|
| Audio format | mono PCM signed 16-bit little-endian, 16 kHz |
| Client chunk (nominal) | Default 20 ms = 320 samples = 640 bytes; candidate 32 ms = 512 samples = 1,024 bytes |
| Worker packet cap | Default 320 samples; candidate 512 or 1,536 samples, maximum 1,600; send available PCM immediately |
| VAD frame | 512 samples = 32 ms at 16 kHz |
| VAD model | Silero ONNX FP32; pin exact model/runtime after validation |
| VAD executor | 2 threads; bounded submissions |
| Per-session in-flight VAD operations | 1 |
| Speech onset probability | 0.50 |
| Speech offset probability | 0.35 (hysteresis) |
| Onset confirmation | 1 frame |
| Rolling pre-roll | 200 ms = 3,200 samples = 6,400 bytes |
| Endpoint silence | 500 ms, evaluated at frame boundaries |
| Outstanding utterances/session | 2 (at most one receiving new speech) |
| Pending gateway audio/session | 1 second initial safety ceiling; enforce accounting across buffers |
| Worker status polling | 500 ms, bounded and staggered |
| Status RPC timeout | 300 ms |
| Status freshness | 1,500 ms maximum age |
| Worker acceptance timeout | 100 ms per attempt |
| Total allocation budget | 200 ms |
| Allocation retries | up to 2 retries, only within total budget and before audio forwarding |
| Audio inactivity timeout | 5 seconds (utterance; distinguish silent audio from absent audio) |
| Finalization timeout | 2 seconds |
| Maximum utterance duration | 60 seconds |
| Worker lease defaults (existing worker) | TTL 5 s, renewal 1 s; verify actual config |
| Worker drain default | 30 s; verify actual config |
| Scheduling policy | round-robin over eligible workers |

All counts/bytes/timeouts, including gateway session ceiling, aggregate pending audio ceiling, VAD submission ceiling, outgoing transcript buffer ceiling, gRPC channel limits and drain duration must be configurable. Set conservative explicit finite defaults appropriate for local development; document the selected values before implementation. The listed 1-second buffer is a safety ceiling, not a latency target. Use monotonic clocks for intervals/deadlines. Do not assume worker safe capacity equals CPU usage or an arbitrary constant; worker-reported benchmark-driven safe capacity is authoritative. Earlier design proposed configurable 20% capacity headroom at worker, not a fixed CPU utilization target.

## 5. Component responsibilities and state ownership

### 5.1 WebSocket transport

Accept persistent client connections, validate the initialization message, route binary audio and JSON control messages to application services, serialize outgoing JSON events. Keep protocol mapping separate from scheduling/inference logic. Each session needs a single ordered receive path and a single serialized writer path (bounded outbound queue); do not concurrently write unsynchronized WebSocket messages. Handle malformed inputs, disconnects, slow readers and shutdown. Transport does not own native VAD or worker selection policy.

### 5.2 Session Manager

Own session lifecycle and registry, with session ID, connection reference, audio config, activity timestamps, frame assembly/pre-roll buffers (or references), VAD state handle, current receiving utterance and outstanding finalizing utterances. Create state after successful initialization. Each session is isolated; no shared mutable recurrent state. Coordinate cancellation of all outstanding utterances and cleanup of VAD work/buffers on disconnect. Session remains open between utterances. Session states: CONNECTED (awaiting valid initialization), LISTENING, CLOSING, CLOSED. Cleanup is idempotent. Avoid unbounded task-per-frame creation; session count bounded. Session manager owns session lifetime; utterance manager owns utterance lifetime.

### 5.3 Audio Pipeline

Validate format and frame length/alignment; parse little-endian int16. Incoming 20 ms chunks contain 320 samples; Silero needs 512-sample windows. Accumulate samples per session, extract complete non-overlapping frames, retain remainder. Example four chunks = 1,280 samples → two complete 512-sample frames + 256 samples retained. Preserve PCM bytes for worker transport; use normalized float32 (int16 / 32768.0) for VAD. Use sample offsets or equivalent monotonic sequence ranges so audio is neither lost nor duplicated. Keep a rolling 200 ms raw audio pre-roll, bounded pending-allocation audio, and ordered forward path. These may share storage or ranges; avoid redundant copies where simple, and account for total memory. Pre-roll snapshot at onset must include the onset frame exactly once; continue from its last sample, not from the start of a previously forwarded chunk. Avoid accidentally forwarding audio belonging to a prior utterance as pre-roll for a new one; define boundary clipping and test it. Initial idle silence outside the retained pre-roll is intentionally discarded; never silently discard active utterance audio. Audio conversion and lightweight buffer operations are application work; expensive native VAD is not. Worker chunking follows the implemented contract: the adaptive cap is independent of ingress and defaults to 20 ms, with experimental 32/96 ms caps; shorter aligned packets are sent without intentional fill delay and each payload is 2–3,200 bytes. Reframe actual sample ranges without loss or duplication. VAD-only analysis padding must not become worker audio.

### 5.4 VAD Coordinator and executor

Coordinator runs on event loop. It receives ordered 512-sample frames, admits bounded work, submits to a dedicated ThreadPoolExecutor (initially 2 threads), awaits results asynchronously and delivers speech probability in order per session. Native adapter invokes Silero ONNX, which maintains recurrent/context state; each session has independent state, and only one operation per session may be in flight. Different sessions can run concurrently. Shared model/ONNX session only if runtime supports safe concurrent calls; do not share a mutable convenience wrapper containing recurrent state across users. If sharing is unsupported, document a minimal safe adapter strategy before coding. Use a model-independent VAD port, allowing deterministic fake VAD in tests. Explicitly bound pending submissions; max_workers limits running threads, not the executor's internal queue. Cancellation of awaiting coroutine does not stop native work: retain ownership and permit until native completion, suppress late results for closed session, then clean state safely. Avoid blocking event loop; measure GIL/CPU contention and event-loop lag. No VAD batching, quantization or new runtime optimization in v1.

### 5.5 Utterance Manager

Consumes ordered VAD probabilities with associated sample ranges; decides speech onset/endpoint, owns utterance lifecycle, allocation, audio forwarding and transcript routing. Idle and no speech: no worker reserved. On onset (>= 0.5 initial), create unique utterance ID, capture pre-roll, start asynchronous allocation, keep receiving/processing audio and buffer pending samples in order. While active, use hysteresis: below offset threshold (0.35) accumulates silence, resumed speech resets silence; values between thresholds retain the prior speech/silence classification. At 500 ms continuous classified silence, stop receiving new audio for that utterance and send Finish only after all its pending audio has been sent. Frame-boundary rounding may yield 512 ms, not precisely 500 ms. Short pauses are forwarded, not removed. A new utterance may start while the previous finalizes; initial max two outstanding per session, only one receives new speech. Final transcripts can arrive out of order; identify all results by session/utterance ID. If endpoint occurs before acceptance, preserve pending audio and finish intent; once accepted forward all then finish, or explicitly fail on allocation deadline. Allocation must not block continued input/VAD for that session. On overflow or excess outstanding utterances, use bounded waiting where feasible and explicit utterance failure rather than silent loss. Exact edge policy and output semantics must be documented and tested.

Utterance state machine (conceptual names, align with existing conventions): CREATED → ALLOCATING → ACTIVE → FINALIZING → COMPLETED; FAILED/CANCELLED are terminal from any nonterminal state. Endpoint while allocating is a finish-pending flag until accepted. Track session/utterance ID, allocation attempt identity, assigned worker + instance, RPC, sequence counter, sample offsets, start/last activity, silence duration, deadlines, result sequence, cleanup status. Worker remains fixed once audio is sent. Stop accepting new audio for finalizing utterance; ignore late results from abandoned attempts. Exactly one logical cleanup; cancel RPCs on failure/disconnect, release gateway references and buffer ownership. Worker owns its capacity release, never decrement remote counters as authoritative from gateway. Do not treat failed or cancelled recognition as a successful final transcript.

### 5.6 Embedded Scheduler

Runs on event loop inside each gateway. Consists of membership registry, load monitor/status cache, eligibility filter, replaceable selection policy and allocator. Registry knows who exists; status cache knows how busy/reachable they are; policy chooses candidate; allocator performs the real handshake. No worker selection per chunk. No centralized coordination service or distributed lock in baseline.

- Discovery: initial prefix snapshot from etcd `/streaming-asr/v1/workers/`, then watch starting at the next revision; reconcile on disconnect/compaction/revision gaps and atomically replace cache. Use the unique process instance ID to distinguish restarts; a stable logical worker ID is not currently published. The implemented key suffix is the worker process instance ID and its JSON value contains exactly `instance_id` and `address`. Key reusable channels and cached status by that instance/address pair. Do not require worker_id, node_id, model_id, device, safe_capacity or protocol_version fields that the existing record does not publish; model/protocol compatibility is an operator-configured homogeneous-pool prerequisite for v1. Watch events update membership locally. On removal or instance replacement invalidate status, prevent new allocations, retire channels safely; do not assume membership loss proves running RPC dead. Handle etcd unavailable conservatively, with bounded staleness and resnapshot; no unsafe new allocation from uncertain discovery. Keep existing healthy RPCs where safe. Worker owns registration and lease renewal.
- Load monitor: periodically poll unary GetStatus using grpc.aio, reuse channels; bound concurrent polls, stagger, apply timeout; track status freshness with local monotonic timestamps and reject results from obsolete worker instances/out-of-order polls. The actual GetStatusResponse fields are `state`, `capacity`, `occupied_slots`, `pending_audio_bytes`, `ready_queue_depth`, and `active_batch_size`. Associate each result with the locally known worker instance/address and poll generation. Measure age from local monotonic poll start. Do not require remote identity, sequence, queue-age or model metadata absent from the proto. Poll failures make candidate unreachable/stale until fresh success; optional targeted health probe after failure (500 ms initial timeout) only if supported. Do not query etcd or every worker synchronously during allocation.
- Eligibility: discovered matching instance, configured compatible model/protocol pool, `state == READY`, reachable and fresh status, `occupied_slots < capacity`. Exclude rejected/attempted workers for current allocation. Cache is advisory, not reservation. Stable candidate ordering for round-robin; local policy cursor owned by event loop. If no eligible workers, return explicit temporary overload/unavailable error within budget. No least-loaded/latency-aware policy yet.
- Allocator: pick eligible worker, open a per-utterance bidirectional RPC, send AllocateUtterance, await UtteranceAccepted. Worker must atomically reserve capacity and create native stream before acceptance. Buffer audio at gateway until accepted. On explicit rejection, try alternate eligible candidate within configured attempt/total deadline. On ambiguous timeout cancel old RPC before another attempt, do not assume immediate cleanup; ignore late acceptance/results from old attempt. Retry only before any audio is forwarded; once forwarding begins, no automatic migration/replay. Multiple gateways can select same worker from stale caches; authoritative worker admission prevents oversubscription. No scheduler-side reservation reconciliation or distributed global load balancing in v1.

### 5.7 gRPC Client Manager

Maintain reusable channels keyed by worker instance/endpoint, with one independent bidirectional Recognize RPC per utterance. HTTP/2 multiplexing avoids creating a connection per audio chunk; a logical channel may use multiple underlying connections. Unary status calls may reuse same channel initially. Channel pool manages lifecycle, retirement and in-flight RPC references; do not close channels underneath healthy RPCs solely because membership changes unless cancellation/failure policy requires it. Keep a serialized request-writing path per RPC and a response-reading path so both directions can progress. Respect bounded backpressure, cancellation and deadlines. HTTP/2 concurrent-stream limits and shared-channel failure blast radius are benchmark concerns. On worker errors map status to application errors without exposing internal stack traces. No per-chunk ACK; transport write completion does not guarantee delivery or processing.

## 6. Thread and resource model

One asyncio event-loop thread per gateway process owns session registry, metadata, buffers, utterance states, allocation cursor, caches, network communication, discovery/status tasks and lifecycle. VAD native work is offloaded to a dedicated bounded executor initially with 2 threads; native ONNX may use additional threads. Per-session native state is accessed serially by VAD operations; no event-loop mutation while executor uses it. Pass immutable or exclusively owned audio data to executor; return results through futures. Do not mutate asyncio queues or application state directly from native threads. Reserve submission capacity before submitting, release only when native operation completes, even on cancellation. Use async locks only for actual invariants spanning awaits. Keep event loop free of synchronous network or native computation. Existing inference worker retains its own event loop, single dedicated native inference executor, one shared recognizer, distinct per-utterance state, FIFO max batch 4/zero intentional delay as the agreed target; verify real implementation rather than rewriting it. Gateway and worker have separate processes and resource ownership.

## 7. Communication contracts

### 7.1 Client WebSocket (proposed baseline contract)

Endpoint `WS /v1/asr/stream`. First message is JSON:

```json
{"type":"start_session","protocol_version":1,"audio":{"sample_rate":16000,"channels":1,"encoding":"pcm_s16le"}}
```

After successful initialization send `session_started` with session_id. Binary messages contain raw PCM, no base64 or custom header. Audio samples are ordered by WebSocket; gateway assigns internal offsets and separate per-utterance sequence numbers. JSON control: `end_session`, `cancel_utterance` (utterance_id). Server events: `session_started`, `speech_started`, `speech_ended`, `partial`, `final`, `error`, `session_ended`. The adopted snake_case schema supersedes the older dotted-event proposal; exact required fields are in STREAMING_CONTRACT.md. Example:

```json
{"type":"partial","session_id":"s1","utterance_id":"u1","result_sequence":3,"text":"hello how"}
```

Partial hypothesis replaces earlier hypothesis for same utterance, not text appended blindly. Final is terminal for that utterance. Results can interleave across utterances. Error shape: `type`, `session_id` when assigned, optional `utterance_id`, `code`, `message`, `retryable`, `scope` (session or utterance). Retryable means a new attempt may succeed, not that the same audio can be recovered. end_session stops input, flushes real audio and gracefully drains outstanding work; disconnect cancels immediately. Section 17 defines terminal ordering, drain timeout, cancellation and no-speech handling. No reconnection/session resumption in baseline.

### 7.2 Worker gRPC (implemented contract)

The source of truth is `packages/asr_contracts/src/asr_contracts/v1/recognition.proto`, package `streaming_asr.worker.v1`, service `RecognitionWorker`. Reuse generated contracts; the gateway must not import the private worker package.

- `Recognize(stream RecognizeRequest) returns (stream RecognizeEvent)`: one bidirectional RPC per utterance.
- First request: `allocate = AllocateUtterance(utterance_id, audio_format)`; AudioFormat uses `sample_rate_hz`, `channels`, and encoding `AUDIO_ENCODING_PCM_S16LE`.
- Wait for `RecognizeEvent(utterance_id, accepted=UtteranceAccepted())`. Acceptance carries no worker/session metadata; the gateway tracks it locally.
- Audio: `audio = AudioChunk(sequence, pcm)`. Sequence is explicitly present and starts at zero. Payload is 2–3,200 bytes of aligned PCM. Prefer 640-byte chunks; shorter boundary/tail chunks are supported. Never add VAD padding to worker audio.
- Finish: `finish = FinishUtterance(expected_chunk_count)`, with the count explicitly present; then half-close requests and keep reading.
- Responses: `RecognizeEvent.utterance_id` plus `partial` or `final`, each a `Transcript(text)`. There is no remote result sequence: the gateway assigns its client-facing sequence locally.
- Cancel by cancelling the RPC. There is no CancelUtterance message.
- `GetStatus(GetStatusRequest) returns (GetStatusResponse)`; actual fields are listed in section 5.6.
- A valid success includes exactly one final (possibly empty) followed by OK. Partials replace earlier hypotheses and do not acknowledge chunks.

Do not add conceptual StartUtterance, RecognizeResponse, session/gateway/model IDs, or acknowledgement fields to the worker schema as part of gateway implementation. Read existing server/tests for finish, deadline and cleanup details; report an integration limitation before proposing a worker change.

Expected status mapping: INVALID_ARGUMENT for invalid config, FAILED_PRECONDITION for ordering/state violation, RESOURCE_EXHAUSTED for capacity/buffer, UNAVAILABLE for unready/draining/transport, DEADLINE_EXCEEDED for timeout, CANCELLED for cancellation, INTERNAL for unexpected failure. Reuse actual worker semantics. Preserve healthy WebSocket session for utterance-scoped failure; invalid session initialization or severe protocol violation can close connection explicitly.

## 8. End-to-end flows and invariants

Normal: WebSocket init → session allocated → continuous audio received → frame assembly/normalization/pre-roll → ordered VAD → onset → create utterance → scheduler chooses candidate from caches → AllocateUtterance → worker reserve/create native state → Accepted → send pre-roll and pending audio exactly once in order → continuous audio + partial results → 500 ms endpoint → drain pending writes → Finish → final transcript + successful RPC termination → clean utterance references → continue listening.

Idle: VAD continues on received audio; only rolling pre-roll retained, no inference slot. Short pause: same worker remains allocated, audio continues. Overlap: first utterance finalizing while next receives audio with separate RPC and sequence; final ordering across utterances not guaranteed. Rejection before audio: bounded alternate attempt. Midstream worker failure: report explicit utterance failure, cancel/cleanup, keep session if healthy; no replay. Client disconnect: cancel all active/pending RPCs, prevent new allocations, wait/retire native VAD operation safely, remove state. Draining gateway: stop accepting new sessions, follow documented bounded policy for active sessions/utterances, cancel at deadline, close channels and etcd watcher/executor safely. Worker draining excludes new allocations but existing healthy utterances can continue. Startup validates config, initializes VAD, starts discovery/polling, becomes ready according to documented dependencies; readiness separate from liveness. No synthetic continuous inference probe unless justified.

Key invariants: one session owns independent state; one receiving utterance per session; at most two outstanding initially; no duplicate/lost active audio under successful operation; no audio before worker acceptance; all worker writes ordered; no reassignment once audio forwarding begins; no duplicate terminal result; no stale attempt result routed to client; bounded queues/tasks/buffers/channels; no resource cleanup while native operation uses state; all disconnect/failure cleanup idempotent. If resource limits are exceeded, explicit error rather than silent corruption. No claim of zero audio loss under process/network failures.

## 9. Backpressure and baseline failure handling

Bound connected sessions, per-session and aggregate pending audio (including allocation delay, frame assembly and outgoing gRPC backlog), VAD pending jobs, outstanding utterances, response queues, concurrent status polls and channel lifecycle resources. Account for queued and in-flight bytes, not only queue item counts; include hidden buffering where measurable. Apply transport flow control/bounded waiting; on sustained overload fail affected utterance/session explicitly with cleanup. Avoid holding global locks while awaiting I/O; slow session should not block others. A slow client writer cannot create unbounded transcript backlog; baseline may terminate affected session with explicit error where deliverable. Do not silently drop audio or final results. Handle VAD error, allocation rejection/timeout, worker RPC failure, client disconnect, etcd outage, stale status, worker restart, gateway shutdown. Define finite deadlines for cleanup and native operations; thread cancellation cannot forcibly stop a stuck native call, so supervisor/process restart may be required. Durable recovery, replay, distributed ownership migration and sophisticated overload algorithms are deferred.

## 10. Observability

Structured logs with gateway instance, session_id, utterance_id, worker_id/instance_id, attempt, state transition, latency, failure reason; do not log raw audio or transcript text by default. No unbounded IDs as Prometheus labels. Metrics: connected sessions; active/allocating/finalizing utterances; VAD queue depth/age/in-flight/execution and wait time; event-loop lag; audio pending bytes/age; scheduler eligibility, selection attempts/rejections/timeouts and allocation latency; discovery/poll errors and freshness; RPC status/errors; first partial latency and endpoint-to-final latency; transcripts/utterances processed; cleanup/cancel counts; CPU/RSS; outbound backlog; worker-side ready queue age, effective batch size and inference metrics from existing worker. Expose `/health/live`, `/health/ready`, `/metrics`; record config and versions at startup (no secrets). Log meaningful lifecycle events with adjustable log levels; avoid per-chunk INFO logging at scale. Metric cardinality bounded by categories; detailed IDs in logs only.

## 11. Suggested module layout and coding rules

Adapt to actual monorepo, not a compulsory refactor:

```
services/gateway/src/asr_gateway/
  main.py                      # entrypoint
  bootstrap.py                 # composition root, dependency lifecycle
  config.py
  domain/
    session.py
    utterance.py
    worker_snapshot.py
    errors.py
  application/
    session_manager.py
    audio_pipeline.py
    vad_coordinator.py
    utterance_manager.py
    worker_allocator.py
  scheduling/
    policy.py
    eligibility.py
    round_robin.py
  ports/
    vad.py
    discovery.py
    worker_client.py
  infrastructure/
    vad/silero.py
    vad/executor.py
    discovery/etcd.py
    discovery/registry.py
    discovery/load_monitor.py
    grpc/client.py
    grpc/channel_pool.py
  transport/
    websocket.py
    messages.py
    health.py
  observability/metrics.py
services/gateway/tests/{unit,integration}/
packages/asr_contracts/        # existing shared proto and generated bindings
packages/asr_common/           # minimal common audio/IDs/logging/clock helpers
```

Pragmatic hexagonal architecture: domain/application depend on ports, infrastructure implements ports, transport maps protocol, bootstrap wires dependencies. Use Strategy for replaceable scheduling policy, Adapter for VAD/etcd/gRPC, constructor injection, explicit state machines, typed data models, composition over inheritance. Keep helpers focused, avoid circular dependencies and direct worker package imports; share protocol/common code only. No unnecessary event bus, singleton, generic repository or framework. Add short meaningful function comments/docstrings, especially around ownership, buffering, cancellation and concurrency. Follow existing AGENTS.md, tests, format/lint/type conventions; prefer Ruff, mypy and pytest where compatible. Keep changes small and reversible, no unrelated worker refactor. Use explicit configuration validation and testable clock. No code before user approval of plan; create meaningful separate commits as instructed by user.

## 12. Implementation sequence (gateway only)

| Step | Deliverable | Exit criteria |
|---|---|---|
| G0 | Inspect repository, worker proto/behavior, docs, tests, config and existing gateway code | Report integration contract, discrepancies, proposed files/commits; obtain approval; worker baseline tests pass |
| G1 | Gateway skeleton, configuration, ports/domain, lifecycle, health endpoints | Startup/shutdown deterministic; validated config; unit tests; no model needed for fake adapters |
| G2 | WebSocket protocol and Session Manager | Init validation, binary/control routing, independent sessions, serialized outbound, disconnect cleanup tests |
| G3 | Audio Pipeline | Exact sample reconstruction across arbitrary chunk boundaries, frame assembly/remainder, normalization, bounded pre-roll and offset tests |
| G4 | Silero adapter and bounded VAD Coordinator | Real model smoke test, per-session state isolation, ordered single in-flight frame, bounded queue/cancellation tests |
| G5 | Utterance Manager with fake allocator/worker | Onset, hysteresis, endpoint, pre-roll, overlap, finish-before-accept, failure/cancel and exact audio ordering tests |
| G6 | gRPC client/channel pool and worker integration | Existing worker smoke path via gateway; acceptance before audio, partial/final, sequence, cancellation, channel reuse tests |
| G7 | etcd membership, status polling and embedded scheduler | Snapshot/watch/reconcile, restart identity, fresh status eligibility, RR and bounded retry tests with fake/real etcd |
| G8 | End-to-end wiring, bounds, lifecycle and observability | Multiple sessions/workers, idle resource release, overload/failure scenarios, metrics/logs and clean shutdown |
| G9 | Standalone load generator and baseline measurement | Reproducible workload, measurements and correctness report; no optimization until reviewed |

Order is a proposed implementation decomposition; adapt after repository inspection, avoid premature stubs or duplicate existing work. At each step: explain changes, run relevant tests, provide manual test instructions (Windows PowerShell commands based on actual entrypoints), show exact git add/commit commands or create separate commits if authorized, report blockers and await approval for further code if required. Never claim an unrun test passed. Start with fake adapters for deterministic tests, then real integration.

## 13. Testing and acceptance criteria

Unit tests: session init validation, audio format and sample alignment, exact 320→512 assembly including remainder, normalized float conversion, pre-roll ring wrap, no gaps/duplicate offsets at onset/end, independent VAD state, coordinator order and bounded submission, cancellation retains in-flight permit, hysteresis and silence timing, new onset during prior finalization, finish while allocating, max outstanding limits, round-robin stable ordering, filtering stale/full/draining/incompatible/restarted workers, bounded retries and late response suppression, idempotent cleanup and error mapping. Use fake monotonic clock, fake VAD probabilities and fake worker responses. Avoid nondeterministic sleep-only assertions.

Integration tests: real Silero on reference audio; real existing worker gRPC contract; real etcd initial snapshot/watch/reconnect; WAV paced WebSocket client → gateway → worker → partial/final; two clients concurrently, isolated state; two workers and deterministic RR; all workers full; competing gateways for last worker slot (worker must enforce capacity); worker rejection before audio, disconnect before/after acceptance, worker death midstream, worker restart at the same address with a new instance ID, etcd outage, slow worker/client, status timeout, cancellation during VAD, graceful draining and shutdown. Verify worker capacity returns to baseline after terminal paths (within documented cleanup time), task/channel/buffer counts don't leak. Test multiple utterances on same session; silent sessions should hold no worker allocation; short pauses do not end speech prematurely. Verify transcripts contain expected words for known WAV, compare against direct worker baseline where references exist. Do not require exact model transcript if nondeterministic; separate transport correctness from model quality.

Manual smoke: run etcd if needed, start existing worker with actual configured model, start gateway with configured etcd endpoint, run paced WebSocket WAV client, inspect session/speech/partial/final events and metrics, pause and send another utterance without reconnecting, terminate client and check cleanup. Derive exact run commands from repository rather than inventing modules/ports. Use existing worker smoke and benchmark tests as regression gates.

## 14. Baseline benchmark plan

Compare direct worker vs full gateway path with identical model/hardware/audio. Real-time-paced PCM chunks using monotonic scheduling (avoid accumulated drift). Include single session, concurrent connected sessions with speech/silence, burst simultaneous onsets, continuous speech stress, churn, sustained load/soak; ramp concurrency gradually on local 8 GB machine. Target 10k connected sessions only on appropriately provisioned multi-process/multi-node testbed, not a claim for laptop. Load generator independently instrumented; scale to separate machine when it is bottleneck. Record versions, model/checksum, hardware, OS, Python, package versions, worker/gateway process counts, CPU threads, VAD executor size, chunk size, thresholds, warmup, run duration, speech duty cycle, workload distribution, failures and configuration. Repeat comparable runs.

At 10k continuously sending 20 ms PCM, theoretical raw input is 320 MB/s and 500k audio messages/s excluding overhead; VAD receives about 312,500 32 ms frames/s if every session sends continuously. Active ASR work depends on speech duty cycle and endpoint policy. These are arithmetic workload estimates, not measured throughput.

Measure P50/P95/P99 first useful partial latency from annotated speech onset at client to client result, separately gateway arrival of relevant audio to client result; distinguish detection delay, VAD queue/execution, allocation/acceptance, worker queue/inference and transport. Measure ongoing partial cadence, endpoint-to-final (report silence detection separately), end-to-end throughput, aggregate sustainable concurrency, RTF (define compute/audio duration and clarify wall-clock paced measurements), WER where references exist, CPU/memory, queue/backlog age, effective batch size, rejection/error/cancel rate, event-loop lag and resource leaks. Record warm vs cold conditions; no fabricated latency figures. Candidate P95 300 ms first partial is a hypothesis, not exit requirement for initial correctness. Establish maximum sustainable concurrency under specified workload and SLO with no sustained backlog growth and report bottlenecks; capacity headroom is configurable. Preserve raw benchmark outputs and methodology. Baseline completion requires all protocol/lifecycle invariants passing, standalone worker regression passing, end-to-end multi-session integration working, observability enabled and reproducible baseline recorded. Optimization decisions require reviewed evidence.

## 15. Explicitly deferred work

Stage 3: advanced worker selection (least-loaded, power-of-two, latency-aware, heterogeneous capacity, stale-load coordination, pending reservations). Stage 4: distributed ownership guarantees and migration beyond fixed per-utterance assignment. Stage 5: advanced admission/resource prediction; baseline worker atomic admission already exists or must be verified. Stage 6: sophisticated adaptive backpressure; basic finite bounds and explicit failure required now. Stage 7: durable audio recovery/replay, reconnection/resumption, failover after audio sent, distributed deduplication. Stage 8: large-scale provisioning/autoscaling and optimization after baseline. No VAD quantization/batching, multi-batch worker concurrency, new ASR engine, Kafka or Redis for this iteration. No model training. Revisit only after measurements and user approval.

## 16. Instructions to the implementation chat

Read this entire document and existing repository files (especially AGENTS.md, architecture/stages/implementation docs, actual worker code, proto, tests and runtime configuration). Treat the existing worker as implemented but unverified until inspection. Summarize the actual current worker contract, gateway status, differences with this spec and minimal integration approach. Do not silently override existing decisions; surface material contradictions. Present gateway HLD/module plan and G0–G9 milestones with proposed commit boundaries; wait for user approval before code. Work incrementally; add runtime logs and comments/docstrings, show test commands and results, keep code clean, typed, extensible and simple. Preserve worker behavior and avoid unnecessary refactor. Complete the pipeline, test and benchmark before optimizing. All numerical defaults are provisional and any additional choices (e.g. exact queue ceilings, protocol mapping, shutdown behavior) must be made explicit. This is a design handover, not an audit of the repository or a claim of implemented gateway behavior.

## 17. Resolved baseline decisions and integration gates

These decisions make the adopted spec concrete for G0–G9. All numeric defaults remain configurable, provisional and unmeasured; later tuning requires benchmark evidence.

### 17.1 Client protocol and terminal behavior

Use the snake_case schema from section 7.1, replacing the old dotted event names. See STREAMING_CONTRACT.md for exact required fields. Receive messages in order and serialize writes through one bounded outbound queue. The client waits for session_started, then sends 20 ms binary PCM messages; allow sample-aligned boundary messages up to 100 ms. Continuous silence is valid audio, not inactivity. Unknown/malformed controls, odd-length PCM, binary audio before start, or audio after end_session are session protocol errors.

end_session stops new audio, flushes real remaining samples through VAD (zero-pad only its final analysis window, retaining the real sample range), endpoints any receiving utterance and waits for all outstanding results within the drain deadline. Send session_ended only after all terminal events; then close normally. A disconnect cancels immediately instead. cancel_utterance targets an owned nonterminal utterance; cancellation emits one utterance-scoped error, never a successful final. If the cancelled utterance was receiving speech, suppress new allocation until a VAD endpoint so the same speech is not immediately reallocated. Unknown IDs produce a nonterminal control error; repeated cancellation of an already-terminal owned ID is a no-op.

Emit speech_started when creating the utterance, before allocation completes; emit speech_ended when its real audio endpoint is sealed. partial/final include session_id, utterance_id, monotonically increasing per-utterance result_sequence and text. Hold the single final until successful RPC termination; a non-OK terminal RPC produces an error instead. Interleaved results across utterances are expected. No-speech end_session produces session_ended without allocating a worker.

### 17.2 Audio ownership and overload

The 32 ms VAD analysis frame is separate from the 20 ms transport chunk. Track exact real sample ranges and never forward onset/pre-roll samples twice. At onset, clip pre-roll to the previous utterance's sealed end offset. Endpoint at the first VAD frame boundary meeting 500 ms classified silence (normally 512 ms); include that real trailing silence in the finishing utterance, then stop forwarding to it.

Permit at most two nonterminal utterances per session, at most one receiving. A third detected onset while both slots remain occupied produces one explicit utterance overload error; retain no unbounded pending turn and suppress its remaining speech until endpoint. When any active utterance fails on buffer or allocation overload, report failure and suppress the remainder of that turn; future turns can proceed. Do not silently trim active audio to make room. Keep the existing session open for recoverable utterance failures.

The 32,000-byte session PCM budget counts unique retained raw samples across pre-roll, assembly remainder, pending allocation, outbound and in-flight chunks, including finalizing utterances. Multiple references to the same owned samples count once; distinct copies count separately. Bound normalized VAD arrays separately through the job ceiling (below). Model/native/transport memory is additional and must be measured. A worker's own 32,000-byte per-utterance pending buffer is a separate limit.

### 17.3 Explicit finite local development limits

| Setting | Provisional default | Scope |
|---|---:|---|
| Connected sessions | 32 | Per gateway process, not a scalability claim |
| Raw PCM retained | 32,000 bytes | Per session, combined buffers/in-flight |
| Aggregate retained raw PCM | 1,024,000 bytes | Per gateway, independent check |
| VAD jobs queued + running | 32 | Per gateway; reserve before submission |
| Native VAD threads | 2 | Per gateway; at most one operation per session |
| Outstanding utterances | 2 | Per session; at most one receiving |
| Discovered worker entries / live channels | 32 / 32 | Per gateway; count retired channels until closed |
| Concurrent status polls | 8 | Per gateway, staggered |
| Outbound messages / serialized bytes | 64 / 262,144 | Per session, whichever is reached first |
| Initialization timeout | 5 seconds | Await valid start_session |
| WebSocket write timeout | 2 seconds | One send; fail slow session |
| Gateway / end_session drain | 30 seconds | Stop new work; cancel survivors at deadline |

These are newly explicit conservative development choices, not measurements. G1 must validate units and relationships and report their exact implementation. Global admission fails explicitly on session exhaustion. If discovery exceeds its configured cap, expose not-ready/overload and stop new allocations rather than silently ignoring entries. Bounded backpressure waits must not stop a session's reader forever; exceed its audio/operation deadline and fail explicitly. Do not evict a channel with an active RPC just to create another. A permanently stuck native call still needs a process supervisor; the grace deadline cannot forcibly terminate a thread.

### 17.4 Attempts, discovery and readiness

Two retries means at most three total attempts. All attempts share one 200 ms monotonic allocation deadline; each acceptance wait is at most 100 ms or the remaining budget, whichever is smaller. Do not promise all attempts will fit. Exclude tried instances. Cancel an abandoned attempt before the next; late acceptance cannot authorize forwarding.

**Corrective follow-on (2026-12-28; implemented, matched load verification pending):** [ADR 0004](adr/0004-allocation-deadline-correctness.md) and the [allocation deadline implementation plan](ALLOCATION_DEADLINE_IMPLEMENTATION_PLAN.md) clarify that the limit is on acceptance validation time, not parent coroutine resumption. Recheck actual remaining budget after an early timer wake. Use one local high-resolution monotonic overall budget from utterance creation, including the attempts, outer flow and session watchdog. A response validated before the fixed attempt cutoff may be handed off after that cutoff only if the overall deadline has not expired and the attempt, membership and session are still valid. Equality at either applicable cutoff is expired; abandoned responses must never resurrect. Keep the existing numeric allowances, retry count, ownership and wire contract. Focused correctness tests passed; full regression and the 32-client comparison remain pending as documented in the implementation record.

Discovery starts with a prefix snapshot and resumes watching from the next revision. A bounded linearizable range verifies membership before its proof expires while keeping the watch open. Matching membership preserves worker status. On uncertainty stop new allocations until reconciled; existing healthy RPCs can continue. Poll status every 500 ms, timeout 300 ms, maximum age 1,500 ms measured from poll start. On restart invalidate the old instance's status. Eligibility uses the real capacity/occupied_slots fields; no gateway reservation changes remote counters.

Readiness requires valid configuration, usable VAD, a synchronized discovery view and at least one eligible worker with fresh successful status. Loss of eligibility makes readiness false; it does not cancel healthy utterances or prove liveness failure. Startup failures report clearly. etcd client selection and safe shared ONNX execution remain G4/G7 compatibility gates, not reasons to silently alter the architecture.

### 17.5 Debugging and review gates

Each slice must document its breakpoint or log entry, IDs to follow, key state values and expected transitions. Trace session_id -> utterance_id -> allocation attempt -> worker instance -> RPC. For audio gaps compare sample ranges and chunk sequence/counts; for leaks inspect active/finalizing utterances, retained PCM, VAD permits and worker occupied_slots after cleanup. Debugger pauses can trip real deadlines/watchdogs; use explicit local debug settings and do not treat that run as a benchmark.

Implement only the next approved milestone. Documentation adoption does not authorize gateway code or worker wire changes. G0 reports repository integration readiness; G1 is the first gateway code slice. Keep exact git add/commit guidance in each handoff.

