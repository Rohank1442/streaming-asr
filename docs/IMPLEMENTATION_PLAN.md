# Implementation Plan and Verification Strategy

## Scope and current position

**Active performance milestone:** [P0 - Token emission latency investigation](TOKEN_EMISSION_LATENCY_PLAN.md). The [single-client investigation](SINGLE_CLIENT_LATENCY_PLAN.md) and [X-ASR comparison](X_ASR_EVALUATION_PLAN.md) support studying the existing Zipformer locally before changing models. Start with source/research review, then approved standalone token-level diagnostics and controlled experiments. [Nemotron evaluation and cloud deployment](NEMOTRON_EVALUATION_PLAN.md) are deferred. No serving change, dependency/default change, or scaling work is authorized. Original concurrency milestones remain deferred; 32-client stability and full regression are not established.

The standalone worker is implemented and its benchmark/exit evidence is recorded in WORKER_BENCHMARK.md; W0-W12 below retain the historical sequence. Gateway G0-G8 and G9 benchmark tooling are implemented. GATEWAY_BENCHMARK.md records native diagnostic measurements and explicit limitations: the broad matrix completed 56/60 sessions, the precision confirmation 12/12, and all cohorts returned to cleanup baseline. The subsequent [live local review](GATEWAY_E2E.md) records the discovery correction, passing live-etcd tests and native workloads. Larger performance experiments remain pending. Follow GATEWAY_IMPLEMENTATION_SPEC.md and the actual worker contract; do not tune defaults from a functional smoke or claim 10k capacity.

The worker target uses Python 3.11, `grpc.aio`, Protobuf, Sherpa-ONNX streaming Zipformer, one shared recognizer per process, one dedicated executor thread owning all native state, and separate native state for each utterance. Its initial scheduling policy is FIFO, at most four ready streams per batch, zero intentional batch wait, and one native batch at a time. Numeric settings are provisional and configurable.

## Worker implementation sequence

### W0. Confirm worker contract and baseline

- Read `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/STAGES.md`, and `docs/STREAMING_CONTRACT.md`.
- Record the current worker behavior and files before changing them.
- Keep the current WAV client, model, 20 ms input chunks, partial/final behavior, and baseline report as the comparison point.
- Confirm the worker RPC operations and status surface required by the HLD; update the contract before changing the wire schema.

**Check:** the current direct gRPC worker smoke run is repeatable; known limitations are listed. No architecture code is changed in this step.

**Baseline recorded:** the WAV smoke client streamed `test_wavs/0.wav` to the local CPU worker with Sherpa-ONNX 1.12.29 and the English Zipformer 20M model. The client sent 332 chunks at a nominal 20 ms and received 13 partials and one final containing `yellow lamps`. See the separate [direct Sherpa benchmark](../outputs/baseline/zipformer-0-20ms.json) for model-only timings. The smoke run is a functional check with one utterance.

At this baseline, `bootstrap.py` assembled the worker, `grpc_service.py` handled requests and transcript events, and `utterance.py` validated audio and finish messages. `worker.py` reserved capacity and submitted native calls through one executor thread. Sherpa opened the native stream on the first audio chunk and decoded it before the worker read the next chunk. See the [worker gRPC contract](STREAMING_CONTRACT.md#worker-grpc) for the current recognition behavior and status RPC.

### W1. Model-independent worker domain and lifecycle

- Define explicit worker lifecycle states: starting, ready, draining, stopped, and failed.
- Define utterance states and legal transitions for allocation, active audio, finalizing, completed, canceled, and failed. W6 tracks ready queue membership separately so a stream can be queued while accepting audio or finalizing.
- Define typed errors for invalid state, invalid audio, capacity exhaustion, unavailable worker, timeout, and inference failure.
- Keep domain objects independent of gRPC, etcd, and Sherpa.

**Check:** unit tests exercise legal and illegal transitions, terminal behavior, and idempotent cancellation/cleanup using no model or network.

### W2. Sherpa recognizer port and adapter

- Keep one shared streaming Zipformer recognizer per worker process.
- Create a distinct native stream per utterance.
- Implement adapter operations needed by orchestration: create stream, accept PCM, check readiness, decode a ready group, read result, finish input, drain final decoding, and close stream.
- Keep Sherpa-specific types and calls inside the adapter.
- Confirm configured native compute thread count separately from the single application executor thread.

**Check:** adapter tests with a fake recognizer cover operation order; a real-model check confirms create/feed/read/finalize/close behavior. Record Sherpa and model versions.

### W3. Dedicated inference executor and native ownership

- Add one dedicated executor thread per worker process.
- Route every native recognizer operation—including stream creation, audio feed, readiness, decode, result retrieval, finalization, and close—through that executor.
- Permit one inference batch operation at a time.
- Make cancellation wait for in-flight native work before closing state or releasing capacity.
- Prevent unbounded executor submissions; coordinate work through the worker's bounded queues.

**Check:** deterministic tests prove native calls are serialized on the executor and cancellation does not close a stream during an active call.

### W4. Bounded audio buffers and utterance manager

- Give every utterance its own bounded pending-audio buffer; begin with the HLD's provisional 1,000 ms limit.
- Validate PCM format, chunk size, monotonically increasing sequence numbers, expected count at finish, and duration.
- Preserve audio ordering and fail explicitly on overflow; never silently drop audio.
- Keep buffer and utterance metadata owned by the asyncio event loop.

**Check:** tests cover ordering, malformed data, missing/duplicate chunks, buffer bounds, final count mismatch, and cleanup after rejection.

### W5. Atomic admission and acceptance guarantee

- Reserve worker capacity atomically before creating an utterance.
- Create the native stream through the dedicated executor before sending `UtteranceAccepted`.
- Treat acceptance as a guarantee that capacity and native stream state are ready for audio.
- If stream creation fails, return a clear gRPC error and release the reservation exactly once.
- Keep capacity configurable; choose its working value from memory and inference measurements, with the provisional 20% headroom policy.

**Check:** tests cover concurrent reservations, full capacity, stream-creation failure, and exactly-once release. A client must observe acceptance before it sends audio.

### W6. Ready queue and FIFO batch policy

- Enqueue an utterance only when its native stream is ready to decode.
- Prevent duplicate queue membership and remove canceled/finished streams safely.
- Use FIFO selection, maximum batch size four, and zero intentional batching wait.
- Keep batch size and wait policy configurable; do not assume four is optimal.

**Check:** policy tests cover FIFO order, duplicate prevention, cancellation while queued, fewer than four streams, and the four-stream limit.

### W7. Inference coordinator and partial transcripts

- Coordinate audio feed, readiness checks, queue insertion, batch selection, executor submission, result retrieval, and requeueing.
- Decode only streams Sherpa reports ready; call its multi-stream decode operation for each selected batch.
- Emit changed, nonempty transcript snapshots for each utterance whose result changed.
- Keep one utterance's failure isolated where possible and discard results after cancellation.

**Check:** fake-based async tests cover two or more utterances interleaving, partial updates, readiness changes, and batch execution. A real-model test feeds four independent streams and confirms each receives its own result.

### W8. Finish, cancellation, and cleanup

- On finish, validate the expected chunk count and stop accepting further audio.
- Feed any required tail padding, mark input finished, drain all remaining ready decode work, and obtain the final transcript.
- Emit one final result, close native state, and release capacity only after native work is done.
- On cancellation or failure, stop future scheduling, await in-flight native work, suppress stale output, close state, and release capacity exactly once.

**Check:** tests cover normal finish, empty final transcript, finish during queued/in-flight work, client cancellation, timeout, late messages, and cleanup failures.

### W9. gRPC transport integration

- Adapt the existing versioned gRPC stream to the worker application services without embedding policy in the transport handler.
- Preserve message ordering, sequence/count validation, deadlines, cancellation, status codes, and the no-per-chunk-ACK contract.
- Add a status RPC/message if required by the HLD; define its fields and freshness in the contract first.
- Keep the WAV smoke client as the manual end-to-end entry point.

**Check:** in-process gRPC integration tests cover acceptance, audio, partial/final, rejection, timeout, and cancellation. Manual run against the real model shows the request/response path in terminal logs.

### W10. Lifecycle, health, etcd registration, and status

- Add startup/readiness checks after model load and gRPC bind.
- Add graceful draining: stop new reservations, continue or safely cancel existing work within the configurable HLD timeout, and then stop.
- Add etcd registration with a provisional 5 s lease and 1 s renewal interval; handle renewal loss and shutdown cleanup.
- Add worker status/load reporting for capacity, active utterances, pending audio, ready queue depth, and current batch state.
- Add a watchdog with provisional 250 ms polling and 2 s inference-stall threshold.

**Check:** tests or controlled local integration cover startup failure, lease renewal/loss, status values, stall detection, draining, and clean shutdown. Values remain configurable and provisional.

### W11. Worker observability

- Emit structured logs for worker instance and utterance lifecycle, allocation, acceptance, buffer/queue changes, batch selection/execution, partial/final output, cancellation, and capacity release.
- Add Prometheus metrics for capacity, active streams, pending audio, ready queue depth, batch size/wait/execution, inference progress, errors, and latency.
- Never use utterance/session IDs as Prometheus labels.

**Check:** manual run makes the flow understandable from logs; a metrics scrape returns bounded-cardinality worker metrics.

### W12. Standalone worker benchmark and exit gate

- Benchmark the worker independently of the gateway with real-time-paced audio and controlled concurrent utterances.
- Compare single-stream behavior to batches of two and four; record actual effective batch size, first-partial latency, throughput, RTF, WER where references exist, CPU, memory, failures, and queue delay.
- Record hardware, OS, Python, package/model versions, configuration, warm-up, workload, and run duration.
- Tune capacity and provisional limits only from these measurements.

**Exit gate:** protocol and lifecycle invariants pass; multi-stream native integration works; logs/metrics expose the worker flow; benchmark results are recorded. Only then begin gateway integration.

See the [standalone worker benchmark and exit gate evidence](WORKER_BENCHMARK.md).

## Gateway implementation sequence

Follow [GATEWAY_IMPLEMENTATION_SPEC.md](GATEWAY_IMPLEMENTATION_SPEC.md), [wire contract](STREAMING_CONTRACT.md) and [ADR 0001](adr/0001-adopt-gateway-spec.md). G0-G9 supersedes the earlier G1-G5 outline. G0-G8 and G9 tooling have local evidence below. The [live local review](GATEWAY_E2E.md) supersedes the earlier pending-etcd status. The source handover's conceptual Stage 3-8 topics do not renumber these repository milestones.

### G0. Repository integration audit and baseline

- Inspect worker proto, registration, settings, tests, benchmark limitations and existing gateway files.
- Confirm AllocateUtterance, accepted-before-audio, sequence/count, half-close, RPC cancellation, actual status fields and etcd prefix/schema.
- Report dependency/module/test-fixture choices and proposed commits before code. Use recorded W12 evidence; re-run worker regressions and direct smoke as part of the approved implementation gate, separating unavailable live prerequisites.

**Check:** minimal integration requires no worker schema change; discrepancies and next G1 scope are reviewed. This documentation adoption does not claim the baseline was re-run.
**Debug:** locate grpc_service.recognize, acceptance and cleanup; identify IDs/statuses for gateway correlation.
**Commit boundary:** focused contract/docs only if audit uncovers new discrepancies.

**G0 evidence recorded 2026-12-04:** [integration audit and G1 proposal](GATEWAY_G0_AUDIT.md). Re-run discovered 66 unittest cases: 65 passed, one live-etcd case skipped. Real native WAV smoke produced 13 partials/one final, completed with OK and returned occupied_slots to zero. The audit used documented process-local source/base-site paths and removed proxy settings only from the local test subprocess. The approved G1 subsequently added the isolated dependency setup and gateway foundation described below.

### G1. Gateway foundation, configuration, ports and lifecycle

- Extend existing packaging/tooling for asr_gateway with constructor injection in bootstrap.
- Add session/utterance/snapshot/error domain models and ports for VAD, discovery and worker RPC.
- Validate finite process/session ceilings from spec section 17, units, two VAD threads, one VAD call/session, two outstanding utterances and deadlines.
- Add deterministic startup/shutdown and health endpoints using fake dependencies.

**Check:** invalid configuration, lifecycle/resource ownership and independent fake sessions; no real model required.
**Debug:** break at bootstrap; inspect settings, owned resources and readiness dependencies.
**Commit boundary:** package/config/domain, then lifecycle/health wiring.

**G1 evidence recorded 2026-12-04:** [foundation walkthrough and validation](GATEWAY_G1.md). Added validated immutable YAML/environment settings, session/utterance/worker domain data, typed dependency ports, composition/lifecycle ownership, structured logs, health routes and a locked workspace. Actual results: 20 gateway tests pass; the full suite passes 85 tests with one live-etcd test skipped. Ruff lint/format and mypy (17 gateway modules) pass; uv lock check passes. A real loopback Uvicorn run returned live 200, ready 503 with explicit dependency reasons and stopped after orderly draining. Runtime data-path bounds, WebSocket recognition, native VAD, discovery and worker adapters remain later milestones; G2 requires approval.

### G2. WebSocket protocol and Session Manager

- Implement snake_case initialization, binary/control routing, session registry and one bounded serialized outbound writer.
- Enforce initialization/write timeouts, error scope, disconnect, end_session and cancel behavior with fake application dependencies.
- Establish structured gateway/session IDs and lifecycle logs.

**Check:** independent sessions, invalid init/order, slow reader, bounded output, no-speech end and idempotent cleanup.
**Debug:** inspect incoming type/audio config, mapped request, session state and writer bytes.
**Commit boundary:** message/session domain, then WebSocket transport/writer.

**G2 evidence recorded 2026-12-04:** [session protocol and debugging](GATEWAY_G2.md). Implemented strict snake_case mapping, bounded initializing/active connection admission, isolated session pipelines, activity timestamps, a serialized writer counting queued/in-flight bytes/messages, initialization/write/drain deadlines, concurrent end-session receive/drain, cancellation routing and idempotent cleanup. Fifteen new tests pass; full suite 100 passed/one live-etcd skip, Ruff/mypy pass (23 gateway source modules). Real loopback WebSocket smoke covered two fake-pipeline sessions, normal close/cleanup and the default UNAVAILABLE path. Production VAD/ASR remains unintegrated; G3 requires approval.

### G3. Audio Pipeline and exact buffer ownership

- Assemble 320-sample input into 512-sample VAD frames with remainder; normalize a separate VAD view.
- Maintain sample offsets, 200 ms pre-roll, boundary clipping and exact raw PCM reconstruction.
- Account combined buffers/in-flight samples under 32,000 bytes/session and aggregate ceiling; never trim active speech.
- Reframe worker audio within 2–3,200 aligned bytes. At end pad VAD analysis only, retaining real audio length.

**Check:** arbitrary aligned chunk boundaries, ring wrap, remainder, onset/end without gaps/duplicates, buffer overflow.
**Debug:** inspect frame/pre-roll ranges, next unsent sample offset and retained bytes.
**Commit boundary:** framing/pre-roll, then bounds/ownership.

**G3 evidence recorded 2026-12-04:** [audio ownership, manual check and commit groups](GATEWAY_G3.md). Added shared PCM leases and atomic session/global byte budgets, exact framing/remainder and float32 normalization, rolling/clipped pre-roll, bounded worker payload copies and a real-WAV check. Twenty-two new tests pass; full suite 122 passed/one live-etcd skip. Ruff and mypy pass (27 gateway modules plus diagnostic tool); locked dependency setup succeeds. The real 0.wav check reconstructed 106,000 samples byte-for-byte (SHA-256), with 496 analysis-only padding samples, 208 VAD frames, 415 packets and zero retained PCM after cleanup. No native model or RPC ran. Production composition and native permit ownership remain G4-G8. G3 handoff uses four focused commit groups; G4 requires approval.

### G4. Silero adapter and bounded VAD Coordinator

- Record/pin model/runtime and validate FP32 512-sample input with recurrent/context state.
- Use two executor threads, isolated session state and one in-flight operation/session.
- Bound queued plus active jobs explicitly; cancellation retains permit and native ownership until completion.
- Validate safe shared ONNX session calls; surface a minimal safe alternative if unsupported.

**Check:** deterministic ordering/isolation/bounds/cancellation tests, then real model smoke with documented artifact/version.
**Debug:** inspect session/frame offset, speech probability, thread name and outstanding VAD permits.
**Commit boundary:** adapter/port, then coordinator/executor.

**G4 evidence recorded 2026-12-04:** [VAD ownership, pinned artifact and native checks](GATEWAY_G4.md). Pinned Silero v5.1.2 FP32/ONNX Runtime 1.20.1 CPU with verified model/license hashes, 512 real analysis samples plus 64 context samples, and separate recurrent state. Dedicated two-thread execution bounds queued/running work at 32, one frame/session, retaining raw forks/permits through cancellation and physical completion. Fifteen new tests pass, including real parallel shared-model inference; full suite 137 passed/one live-etcd skip. Ruff/mypy pass. WAV/silence streams each yielded 208 probabilities; concurrent results matched sequential references exactly and all PCM/jobs/sessions returned to zero. Independent validation does not enable production recognition; G5 requires approval. Handoff uses five commit groups.

### G5. Utterance Manager with fake allocator/worker

- Implement onset 0.50, offset 0.35 hysteresis, one onset frame and 500 ms endpoint silence rounded to VAD boundaries.
- Own asynchronous allocation, exact pre-roll/pending PCM, acceptance gating and endpoint-before-accept finish intent.
- Allow one receiving plus one finalizing utterance; explicitly reject/suppress a third turn and stale attempt results.
- Add duration limits, end_session flush/drain and idempotent failure/cancel cleanup.

**Check:** speech/silence/noise, short pauses, overlap, finish-before-accept, continuing input during allocation and one terminal outcome.
**Debug:** inspect receiving ID, outstanding states, silence classification/count, sample ranges and finish-pending flag.
**Commit boundary:** segmentation/state, then forwarding/overlap/cleanup.

**G5 evidence recorded 2026-12-04:** [utterance ownership, pipeline and debugging](GATEWAY_G5.md). Added hysteresis/real-sample endpoints, accepted-allocation contracts, asynchronous turn writers/readers, overlap/suppression, bounded terminal IDs, deadlines and supervised session composition. Thirty-seven new tests pass; full worker/gateway suite 174 passed/one live-etcd skip, including the configured native Silero integration. Ruff/mypy pass (36 gateway modules). A real loopback WebSocket WAV smoke with scripted VAD and fake worker reconstructed 106,000 samples through 415 packets with the original SHA-256 and zero PCM/accounts/connections after cleanup. No real worker RPC or scheduler was exercised. G6 requires approval; handoff uses four focused commit groups.

### G6. Worker gRPC adapter and reusable channels

- Reuse generated RecognitionWorker contracts; no private worker package imports.
- Serialize request writes and read responses concurrently. Allocate, await acceptance, forward sequenced PCM, Finish with expected count and half-close.
- Cancel RPCs; assign gateway-local result_sequence; require final plus OK before client success.
- Retire channels safely. Exercise real worker using an injected endpoint/fake allocator before G7 discovery exists.

**Check:** real worker adapter smoke, accepted/partial/final/empty-final, cancellation/errors, late output and channel reuse.
**Debug:** inspect call/instance, forwarded count and final/OK order; worker occupied_slots eventually returns to baseline.
**Commit boundary:** adapter/channel ownership, then real worker integration fixtures.

**G6 evidence recorded 2026-12-04:** [RPC/channel ownership, real worker checks and debugging](GATEWAY_G6.md). Added finite identity-keyed reusable channels, safe retirement/physical-close accounting, serialized protobuf writes, concurrent response reading, actual-status mapping and final-plus-OK enforcement. G5 integration uses a test-only explicit endpoint allocator. Thirty-three new tests pass; full suite 207 passed/one live-etcd skip, including configured native Silero integration. Ruff/mypy pass (39 gateway modules). A paced real Sherpa WAV produced 13 partials/one final from 106,000 samples/332 chunks, completed OK, reused one channel and returned occupied_slots to zero. The worker schema and implementation are unchanged. G7 discovery/scheduling and G8 production composition remain separate; default gateway readiness stays false. The guide includes five commit groups.

### G7. Discovery, status polling and embedded scheduler

- Snapshot/watch actual prefix /streaming-asr/v1/workers/ and instance_id/address records; reconcile revision gaps/compaction/reconnect and restart identities.
- Poll GetStatus every 500 ms, timeout 300 ms, max age 1,500 ms from poll start; bound/stagger polls.
- Filter discovered/reachable/fresh/READY with occupied_slots < capacity; operator-configure a compatible homogeneous pool.
- Use stable round robin and up to two retries/three total attempts within 200 ms; acceptance wait at most 100 ms or remaining budget.
- Cancel abandoned attempts, ignore late acceptance and forbid retries once audio writes begin. Uncertain discovery blocks new allocation.

**Check:** fake clock/caches for fairness/freshness/retry; real etcd when available; competing gateways rely on worker admission.
**Debug:** inspect snapshot identity/age, cursor, attempt count, remaining budget and audio-forwarded flag.
**Commit boundary:** discovery/polling, then eligibility/selection/allocator.

**G7 evidence recorded 2026-12-04:** [directory, polling, allocation and debugging](GATEWAY_G7.md), [JSON gateway client decision](adr/0002-gateway-etcd-json-discovery.md). Added bounded range/watch reconciliation, generation/serial-safe status, staggered finite polls, stable round robin and cancellation-safe accepted handoff within shared deadlines. Sixty new tests pass; full worker/gateway suite 267 passed/two live-etcd skips, including configured native Silero checks. Ruff/format pass; mypy checks 69 worker/gateway modules. Nine real-gRPC integration cases include competing gateways, pre-audio retry, native-creation cancellation, preserved healthy RPCs and G5 PCM/final flow. One of those cases also runs four diagnostic allocations through a simulated-etcd HTTP stream, ending with zero channels/jobs. No reachable local etcd/configured Docker daemon was available, so live range/watch remains an explicit pending gate. Worker/model/schema and production readiness are unchanged. Six focused commit groups are provided.

### G8. Complete pipeline, bounds, lifecycle and observability

- Wire WebSocket, native VAD, embedded scheduler and real worker without blocking input during allocation/finalization.
- Enforce session/global audio, VAD, channel, poll and output limits; clean up disconnect, slow client and shutdown.
- Readiness requires usable VAD, synchronized discovery and an eligible fresh worker; distinguish liveness.
- Add correlated logs and bounded metrics, module/function summaries and actual Windows smoke commands/client.

**Check:** multi-session/two-worker flow, idle release, overlap, full pool, worker/etcd outage, slow reader, cancellation and drain; no leaked tasks/buffers/permits/channels.
**Debug:** follow session_id -> utterance_id -> attempt -> worker instance -> RPC and compare resource counts before/after.
**Commit boundary:** composition/client/manual flow, then operations/logs/metrics.

**G8 evidence recorded 2026-12-05:** [production pipeline, operations and debugging](GATEWAY_G8.md). Composed native VAD, discovery/status/allocator and real worker RPCs behind the WebSocket CLI; added resource-based readiness, pre-transport session drain, native-safe shutdown, bounded metrics and a paced WAV client. Twenty-nine new cases bring the final suite to 296 passed/two live-etcd skips; gateway Ruff/format and mypy (74 worker/gateway modules) pass. Native Silero plus a separate Sherpa worker process handled 106,000 samples/332 chunks, emitted 16 partials/one final containing `yellow lamps`, and returned occupancy/owned audio/jobs/channels to zero. The registry peer is simulated HTTP, so live etcd remains pending. A default 100 ms acceptance run timed out under host/debug scheduling stalls; the passing native functional fixture explicitly uses 1,000/2,000 ms acceptance/allocation settings, without changing production defaults. G9 measurements must establish realistic timing/capacity before tuning. Seven focused commit groups are provided; no worker/schema changes or automatic commits.

### G9. Integrated benchmark and exit gate

- Compare paced WebSocket -> gateway -> worker with direct worker using identical artifacts/hardware.
- Include speech/silence, simultaneous onset, ramps/churn and soak; document load-generator headroom.
- Record environment, config/versions, warmup, duration, duty cycle, first useful partial from annotated onset, endpoint-to-final, percentiles, throughput, defined RTF, WER where referenced, failures/backlog, CPU/RSS and effective batch size.
- Measure each stage before tuning. Neither 10k connected sessions nor candidate p95 300 ms is a baseline correctness claim.

**Exit:** protocol/lifecycle and worker regressions pass; native multi-session integration and observability work; reproducible baseline/bottlenecks recorded and reviewed before optimization.
**Debug:** find the first growing queue/latency stage. Debugger pauses can trip deadlines/watchdogs; never benchmark paused execution.
**Commit boundary:** load generator/methodology, then measurements/report.

**G9 evidence recorded 2026-12-05:** [benchmark methodology, measurements and remaining gate](GATEWAY_BENCHMARK.md). Added a finite standalone load generator with direct-worker/WebSocket clients, absolute sample pacing, burst/stagger/churn/short repeated-session workloads, outcome/WER/percentile accounting, bounded server metric observations and process CPU/RSS. Native runs use separate generator/gateway/two-worker processes and an explicitly simulated HTTP registry. The broad matrix had 30/30 direct successes and 26/30 gateway successes; four gateway admission/readiness failures remain recorded. The final high-resolution burst check had 12/12 successes across default/diagnostic profiles. Both runs reached physical cleanup baseline, with no scrape errors. Pacing slips, unannotated source timing and small workloads prevent capacity/latency claims. No serving/model/schema changes or tuning. Live-etcd verification and reviewed representative measurements remain an open exit gate; the guide contains exact commit groups and debugger exercises.

## Development and commit rhythm

**Next implementation sequence (2026-12-28):** follow [SCALING_OPTIMIZATION_PLAN.md](SCALING_OPTIMIZATION_PLAN.md). Phase 1A-1C and allocation diagnosis are implemented, with matched 32-client results recorded and unchanged defaults. The 32/32 ms configuration is the provisional experimental baseline. Premature timeout wake-ups and acceptance-time misclassification are corrected in code, with a shared fixed budget, checked waits, child validation timestamp, guarded handoff, consistent outer watchdog and passing focused tests. See [ALLOCATION_DEADLINE_IMPLEMENTATION_PLAN.md](ALLOCATION_DEADLINE_IMPLEMENTATION_PLAN.md) and [ADR 0004](adr/0004-allocation-deadline-correctness.md). Complete regression and two matched verification runs remain pending; review results before progressing to remaining allocation eligibility/retry, VAD dispatch, worker throughput/admission, and later hardening. The immediate scope is 32 clients; each code slice requires separate approval, tests and benchmark evidence. Historical W/G milestones remain unchanged.

Final G9 verification: 309 passed/two live-etcd skips in 117.71 seconds, including native model integration and 13 new benchmark tests. G9 Ruff/format, mypy (79 serving/benchmark modules), and CLI help pass. Test-fixture timing margins and normal runtime loop settings are explicit; production settings and the recorded native failure outcomes remain unchanged. See GATEWAY_BENCHMARK.md for five exact commit groups.

- Implement one approved W- or G-step at a time, keeping each code change focused and reviewable.
- Before each code slice, explain its purpose, files/boundaries, relationship to the current pipeline, and manual check; wait for the user's approval before editing code.
- After each approved slice, summarize behavior, actual verification evidence, remaining gaps and one concrete debugging exercise.
- Provide exact git add/commit commands for logical changes; commit only when explicitly requested.
- Do not claim throughput, latency, accuracy, scalability, or resilience improvements without measurements.

## Test pyramid

| Layer | Primary focus | Dependencies |
|---|---|---|
| Unit | Domain transitions, buffers, queue, admission, batch policy | Fakes only |
| Async component | Coordinator, cancellation, event-loop ownership | Fake ports |
| Contract | Protobuf and gRPC order/status semantics | Generated contracts |
| Native integration | Sherpa adapter and multi-stream decode | Model and native packages |
| End-to-end | WAV client -> gRPC worker -> Sherpa -> final | Worker process and model |
| Load/accuracy | Sustainable capacity, latency distribution, WER | Independent load generator and corpus |

## Acceptance discipline

- A passing unit test does not establish native model compatibility or performance.
- A local run does not establish production security, high availability, GPU support, or multi-host capacity.
- Keep measurements reproducible and record hardware, model, versions, configuration, corpus, warm-up, duration, and load-generator headroom.
- Do not add per-chunk ACKs, post-forward retries, replay, Kafka, Redis, or other infrastructure without an explicit design decision.
