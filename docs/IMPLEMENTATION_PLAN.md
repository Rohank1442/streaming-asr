# Implementation Plan and Verification Strategy

## Scope and current position

Implement and benchmark the complete standalone worker before building the gateway. The existing WAV client -> gRPC worker -> Sherpa path is the working baseline, not the completed worker HLD. Follow the worker HLD in the project docs and implement one focused slice at a time. Do not start a later slice until the current slice's behavior and manual check are understood.

The worker target uses Python 3.11, `grpc.aio`, Protobuf, Sherpa-ONNX streaming Zipformer, one shared recognizer per process, one dedicated executor thread owning all native state, and separate native state for each utterance. Its initial scheduling policy is FIFO, at most four ready streams per batch, zero intentional batch wait, and one native batch at a time. Numeric settings are provisional and configurable.

## Worker implementation sequence

### W0. Confirm worker contract and baseline

- Read `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/STAGES.md`, and `docs/STREAMING_CONTRACT.md`.
- Record the current worker behavior and files before changing them.
- Keep the current WAV client, model, 20 ms input chunks, partial/final behavior, and baseline report as the comparison point.
- Confirm the worker RPC operations and status surface required by the HLD; update the contract before changing the wire schema.

**Check:** the current direct gRPC worker smoke run is repeatable; known limitations are listed. No architecture code is changed in this step.

**Baseline recorded:** the WAV smoke client streamed `test_wavs/0.wav` to the local CPU worker with Sherpa-ONNX 1.12.29 and the English Zipformer 20M model. The client sent 332 chunks at a nominal 20 ms and received 13 partials and one final containing `yellow lamps`. See the separate [direct Sherpa benchmark](../outputs/baseline/zipformer-0-20ms.json) for model-only timings. The smoke run is a functional check with one utterance.

The existing flow is assembled in `bootstrap.py`. `grpc_service.py` handles requests and emits transcript events, `utterance.py` validates audio and finish messages, and `worker.py` reserves capacity and submits native calls through its single-thread executor. `sherpa.py` creates the native stream on the first audio chunk and decodes that stream before the next chunk is read. The current contract covers `Recognize` with allocation, audio, finish, and gRPC cancellation. The [target worker contract](STREAMING_CONTRACT.md#planned-standalone-worker-contract) records the stronger acceptance guarantee and the planned status RPC.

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

## After the worker: gateway and full system

### G1. Gateway domain and WebSocket contract

- Define session and utterance lifecycle, typed client events/errors, and WebSocket request/audio format.
- Keep session policy independent of FastAPI and gRPC.

**Check:** examples cover session start, audio, partial/final, utterance error, input end, and session end.

### G2. Worker discovery and selection

- Implement etcd watch/cache, lease expiry handling, worker eligibility, load snapshot freshness, and round-robin selection.
- Keep the registry and selection policy behind small ports.

**Check:** fake registry tests cover add/remove, stale workers, no eligible capacity, and selection fairness.

### G3. Gateway allocation and worker gRPC client

- Manage gRPC channels and allocate an utterance with an overall deadline.
- Buffer a bounded amount of audio while waiting for acceptance.
- Retry another worker only before any audio has been forwarded; never transparently move an active stream.

**Check:** test accepted/rejected allocation, timeout/cancel, bounded buffer overflow, pre-forward retry, and no post-forward retry.

### G4. VAD and session orchestration

- Integrate Silero VAD FP32 through ONNX Runtime behind a VAD port.
- Coordinate speech start/end, worker allocation, sequenced audio, finish, partial/final forwarding, and session disconnect cleanup.
- Permit new utterance allocation while a prior utterance finalizes, as previously selected.

**Check:** VAD fixtures cover speech, silence, boundaries, and noise; end-to-end tests cover disconnects, errors, and utterance/session isolation.

### G5. Full-system load evaluation and packaging

- Add an asyncio load generator for pacing, speech/silence turns, ramps/churn, transcript capture, percentiles, failures, and WER.
- Add Compose services for gateway, worker, and etcd; Prometheus/Grafana remain optional local services.
- Measure the integrated path independently from the standalone worker benchmark.

**Check:** report p50/p95/p99, first-partial latency, WER, throughput, errors, CPU, and memory with full environment details. The 300 ms first-partial objective remains untested until measured.

## Development and commit rhythm

- Implement one W-step at a time, keeping each code change focused and reviewable.
- Before each code slice, explain its purpose, files/boundaries, relationship to the current pipeline, and manual check; wait for the user's approval before editing code.
- After each approved slice, summarize behavior, verification evidence, and remaining worker gaps.
- Create separate Git commits for logical changes when repository permissions allow.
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
