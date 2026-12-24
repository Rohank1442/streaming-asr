# Streaming ASR — scaling optimization plan

**Status:** agreed direction; Phase 1A implemented with unchanged defaults; matched diagnostic load comparison completed, sustained-load acceptance not met. Recorded 2026-12-24 after review of the December 23 native benchmark suite. Each subsequent code slice requires separate owner approval. No runtime defaults, wire contracts or model files are changed by this document.

## 1. Objective and scope

Build a latency-aware distributed streaming ASR serving system that maximizes sustainable concurrent streams per compute resource. The immediate gate is reliable, sustained 32-client operation; 10,000 connected clients remains an unvalidated deployment target. The candidate P95 speech-onset-to-first-useful-partial target is 300 ms and has not been met in the recorded tests.

Keep Python/asyncio, WebSocket, gRPC, Silero VAD, Sherpa-ONNX English Zipformer June 2023, etcd, independent session/utterance state, bounded resource ownership and exactly-once capacity release. Do not introduce an external message broker into the live audio path, per-chunk ACKs, transparent midstream migration or a model/runtime rewrite. Asynchronous final-transcript events or offline workflows may use a broker in a separately approved design.

## 2. Evidence for the optimization

The [December 23 suite](../outputs/gateway/event-loop-suite-20261223-192607/) used real etcd, 32 clients, 20 ms PCM chunks, two workers configured for 16 slots each, the June Zipformer checkpoint and Silero v5.1.2, on the local Windows CPU laptop. Runs used fresh processes and included burst and soak; some also included stagger. Settings, reports, logs and cleanup summaries are preserved with each experiment.

| Experiment | Observation | Interpretation |
|---|---|---|
| [A1](../outputs/gateway/event-loop-suite-20261223-192607/A1-baseline-off/default.json), [A2](../outputs/gateway/event-loop-suite-20261223-192607/A2-baseline-off/default.json) | 0/32 fully successful sessions in each burst, stagger and soak with diagnostics disabled | Instrumentation is not the sole cause. |
| [B1](../outputs/gateway/event-loop-suite-20261223-192607/B1-diagnostics-on/default.json), [B2](../outputs/gateway/event-loop-suite-20261223-192607/B2-diagnostics-on/default.json) | B1 burst 9/32; B2 burst 0/32; both soak 0/32 | Run-to-run variability; diagnostic timings are not a production baseline. |
| [C: direct vs gateway](../outputs/gateway/event-loop-suite-20261223-192607/C-direct-vs-gateway/default.json) | Direct burst 32/32, direct soak 25/32; gateway burst and soak 0/32 | Gateway bottleneck and an independent worker throughput problem. |
| [D: silence only](../outputs/gateway/event-loop-suite-20261223-192607/D-silence-only/default.json) | Burst and soak 32/32 without ASR allocations | VAD/ingress can keep up under this lower-load condition; not proof of speech-serving capacity. |
| [E: four VAD threads](../outputs/gateway/event-loop-suite-20261223-192607/E-four-vad-threads/default.json) | Pre-VAD backlog reduced, post-VAD backlog increased; burst and soak 0/32 | Pressure shifts downstream instead of disappearing. |
| [F: relaxed deadlines](../outputs/gateway/event-loop-suite-20261223-192607/F-relaxed-deadlines/diagnostic.json) | Burst and soak 0/32 despite relaxed budgets | Deadline relaxation alone is insufficient. |
| [G: clean py-spy](../outputs/gateway/event-loop-suite-20261223-192607/G-clean-pyspy/gateway-profile.json) | Samples cover asyncio, gateway work, gRPC, futures and WebSockets | Coordination and transport hot paths warrant investigation; sampling does not establish exact per-function elapsed or CPU time. |

### 2.1 Gateway bottlenecks

Derived from the B2 and E diagnostic windows and burst audio-pressure snapshots (approximate durations at 16 kHz):

| Measurement | Two VAD threads (B2) | Four VAD threads (E) |
|---|---:|---:|
| Median audio awaiting VAD assembly at pressure | 766 ms | 83 ms |
| Median approved PCM awaiting packetization at pressure, excluding in-flight packets | 20 ms | 836 ms |
| VAD executor queue wait, mean diagnostic window | 15.06 ms | 9.70 ms |
| VAD execution, mean diagnostic window | 1.70 ms | 1.65 ms |
| Event-loop resumption delay, mean diagnostic window | 24.45 ms | 21.38 ms |
| Approximate VAD completions/s | 792 | 869 |
| Mean gRPC audio write duration | 24.9 ms | 25.6 ms |

The offered load is 1,000 VAD frames/s. The stage timing categories and pressure snapshots are distinct observations, not a per-request CPU breakdown. Windows timing, diagnostic overhead and shared-host scheduling influence the results. No exact GIL-versus-asyncio-versus-gRPC attribution is established. See the corresponding `default-logs/gateway.log` files for raw records.

The current `UtteranceFlow._write` uses `client_chunk_samples` as its outgoing packet cap. A 512-sample VAD frame may therefore become a 320-sample and a 192-sample packet when only one frame is available. Each write is awaited before the next. At the observed mean 25.6 ms write duration, hypothetical full 20 ms packets yield 781 ms of audio per wall second; 32 ms packets yield 1,250 ms/s if write duration stays constant. These are illustrative rate calculations, not measured post-change throughput or proof of network delivery.

### 2.2 Additional confirmed risks

- **Worker overload:** C's valid 37.125-second direct soak split 16 sessions per worker; one succeeded 16/16, the other 9/16 with seven pending-audio limit failures at 32,000 bytes. Configured admission is not sustainable capacity. Earlier direct runs that exceeded the 60-second maximum utterance duration are confounded and must not be used as clean capacity evidence.
- **Allocation/retry amplification:** the [64-client diagnosis](GATEWAY_CONCURRENCY_BASELINE.md#retained-log-diagnosis-of-the-sixty-four-client-failures) documents late acceptance, invalidated eligibility and aggregate PCM exhaustion. One example logs worker receipt at 29.61 ms, native-ready acceptance at 30.47 ms and gateway deadline rejection at 102.48 ms. The interval after the worker log is not isolated transport time.
- **Shared limits:** the 1,024,000-byte gateway aggregate PCM ceiling was reached at 64 sessions while individual sessions remained below 32,000 bytes. Increasing connection limits without memory/processing capacity does not solve this. Caps are safety bounds, not optimization targets.
- **Latency:** the [December 18 successful 16-client soak](../outputs/gateway/repro-16-20261218-005427/default.json) recorded approximately 873 ms annotated-onset first-partial P95 and 486 ms gateway-endpoint-to-final P95. These are different timing definitions. The candidate 300 ms objective remains unmet.
- **Recovery:** the watchdog in `runtime.py` watches outstanding native submission age; idle or overloaded workers are not automatically stalled. Cooperative drain can wait indefinitely for stuck native ownership. External process supervision needs its own fault tests; this suite does not establish a native deadlock.

## 3. Diagnosed baseline versus target architecture

| Component | December 23 baseline | Proposed direction |
|---|---|---|
| Client audio chunks | 20 ms / 320 samples | Test 32 ms / 512 samples independently |
| Silero frame | 32 ms / 512 samples | Unchanged |
| VAD dispatch | One executor submission per frame | Bounded shared ready queue and grouped executor dispatch |
| Worker audio packets | Cap tied to client 20 ms chunk | Independent cap; immediate 32 ms candidate, then adaptive coalescing up to 96–100 ms |
| Worker placement | Local round robin over eligible workers | Load-aware selection using fresh status and local outstanding attempts |
| Worker admission | Configured atomic slots | Measured sustainable capacity with headroom; atomic worker admission remains authoritative |
| Backpressure | Hard per-session/global limits | Proactive bounded overload management and session fairness |
| Discovery | All workers in configured prefix | Scoped serving pools with bounded caches/polls |
| Fault recovery | In-process watchdog and drain | External supervision for unrecoverable native stalls |
| Deployment | One gateway with local worker processes tested | Independently scalable gateway and worker replicas |
| Transport | WebSocket + bidirectional gRPC | Unchanged |

```mermaid
flowchart TD
    C[Clients] <-->|WebSocket audio and results| L[Capacity-aware connection load balancer]
    L <-->|Connection affinity| G
    subgraph Pool[One replicated serving pool]
      subgraph Gateway[Gateway replica]
        G[Session admission and ordered PCM buffers] --> V[32 ms VAD frame assembly]
        V --> Q[Bounded ready queue and fair VAD scheduler]
        Q <-->|Grouped jobs and results| E[Native Silero executor lanes]
        Q --> U[Speech segmentation and utterance manager]
        U --> P[Adaptive PCM coalescer and one gRPC writer]
        A[Scoped directory and load-aware allocator] -.->|Acceptance at onset| U
      end
      P <-->|Ordered audio and results| W
      subgraph Worker[ASR worker replica]
        W[gRPC and atomic admission] --> B[Bounded utterance buffers]
        B --> S[Inference coordinator and batch scheduler]
        S <-->|Native feed, decode and result| N[Dedicated Zipformer executor]
      end
      W -.->|Status| A
    end
    D[etcd membership and leases] -.-> A
    M[Metrics, autoscaling and process supervision] -.-> Gateway
    M -.-> Worker
```

Connection-local state stays on its gateway; accepted utterance state stays on its worker. Return partial/final events over the existing RPC and WebSocket. Multiple pools avoid all-to-all status polling. Control plane and optional asynchronous events are not part of the PCM path.

At 10,000 continuously sending mono PCM16/16 kHz clients, raw input is 320 MB/s before protocol overhead; moving 20 ms to 32 ms reduces theoretical ingress message frequency from 500,000 to 312,500/s (37.5%) without changing 312,500 VAD frames/s or audio bytes. ASR work depends on occupied utterances, including trailing silence/finalization. Size replicas from measured safe capacity, workload, headroom and failover requirements, not configured slot maxima. These figures are demand estimates, not capacity predictions.

## 4. Implementation sequence and gates

### Phase 1 — Audio forwarding optimization (P0)

**Phase 1A implementation (2026-12-24):** `GatewaySettings.worker_packet_max_samples` defaults to 320, accepts 1–1,600 samples and overrides only the outgoing packet cap. `UtteranceFlow._write` passes this setting to the existing `WorkerAudioBuffer.pop_packet`, which already coalesces contiguous available PCM up to its cap without waiting for more. Client ingress remains 320 samples and VAD remains 512. Use `--gateway-worker-packet-max-samples 512` in the diagnostic harness to test 32 ms egress. The generated YAML, gateway startup configuration and deployment report record the selected cap. No packet copies, memory ceilings, protocol, worker or ordering semantics are changed. The focused suite passed (75 tests), as did the local-only native gateway/worker and real-etcd integration suite (30 tests, no skips). Ruff and targeted mypy checks passed; gateway-wide mypy still reports a pre-existing error in `loop_diagnostics.py`. The initial full regression suite and standalone benchmark smoke report were not verified. The subsequent matched diagnostic benchmark completed and both deployment smoke checks returned the reference transcript (see evidence below). Phase 1B (client chunk configuration) and Phase 1C (larger caps under load) have not been implemented or approved.

**Phase 1A diagnostic comparison (2026-12-25):** raw evidence: `outputs/gateway/phase1a-packet-cap-20261225-000417/egress-{320,512}/` (`default.json`, `default-logs`, `diagnostic-summary.json`). Windows Ryzen 5 5600H, 12 logical CPUs, 8 GiB installed RAM, Python 3.11.9, real etcd 3.5.21; same audio SHA-256, 20 ms ingress, 32 ms VAD frames, four VAD threads, two 16-slot workers, 32 clients, both diagnostics enabled. No captured log bytes dropped. Both smoke checks completed; both cohorts returned to idle and registry keys were removed at deployment shutdown (not graceful-drain proof).

| Measurement | 20 ms egress | 32 ms egress |
| --- | ---: | ---: |
| Burst fully successful sessions | 19/32 | 19/32 |
| Burst worker Finish chunk counts, summed across 19 final utterances | 6,600 | 3,838 |
| Burst packet mean per final utterance | 347.4 | 202.0 |
| Burst gateway process CPU seconds | 9.53 | 10.50 |
| Burst annotated-onset-to-partial P95, successful sessions only | 1.269 s | 1.359 s |
| Burst endpoint-to-final P95, successful sessions only | 0.365 s | 0.468 s |
| Soak completed final utterances (not successful sessions) | 32 | 130 |
| Soak observed workload wall duration | 11.95 s | 66.68 s |
| Soak fully successful sessions | 0/32 | 0/32 |
| Soak session-level RESOURCE_EXHAUSTED failures | 32 | 18 |
| Soak pre-VAD unassembled backlog at memory failure, median | 785 ms | 781 ms |

Packet counts are worker `finish_received.expected_chunk_count` joined to gateway `final` events by utterance ID; burst has identical final counts and input samples. 32 ms reduced burst packets by 41.8%, but did not demonstrate CPU or latency improvement. The unequal soak durations and surviving client counts prevent causal throughput or CPU comparison. For both burst cohorts all 13 client utterance failures were DEADLINE_EXCEEDED before audio handoff; soak 20 ms produced 32 UNAVAILABLE utterance errors (no eligible worker despite synchronized discovery), and 32 ms produced 32 DEADLINE_EXCEEDED utterance errors. Session outcome categories are distinct from utterance errors. Every reservation-failure snapshot (32 and 18 respectively) had no active utterance, 32,000 retained bytes and approximately 0.78 s unassembled PCM, identifying pre-VAD pressure at those failures rather than worker-write retention. No native stalls were counted; no evidence supports restarting workers solely for these failures. Keep 20 ms default; retain 32 ms as a candidate. The packet-frequency hypothesis passed, sustained stability and performance acceptance did not. Recommend Phase 1B as the next separately approved slice (32 ms ingress candidate with 32 ms egress held constant), then revisit adaptive packetization and grouped VAD scheduling. Allocation/eligibility failures remain independent P0 issues; do not infer their exact root cause from deadline status alone.

**Problem:** too many small worker packets and awaited writes on the same loop as VAD and WebSocket processing.

**Design:** decouple source/client nominal chunk size from outgoing worker packet cap in validated settings. Keep client at 20 ms for the first comparison; test 32 ms egress (512 samples), then 32 ms ingress separately. The existing worker packet contract permits 2–3,200 bytes (up to 100 ms). Coalesce only contiguous eligible PCM already available, with a provisional bounded maximum of 96–100 ms; flush available data promptly and preserve short tails. Do not hold a frame to fill a packet, change VAD frame size, forward before acceptance, include synthetic analysis padding, or add parallel writes for one RPC. Keep sequence and sample offsets, pre-roll, endpoint clipping, in-flight leases, finish count, cancellation and memory accounting intact. Files likely involved: gateway `config.py`, `application/audio_forwarding.py`, `application/utterance_flow.py`, benchmark/config plumbing and tests; audit exact callers before editing.

**Comparison matrix:** (20 ingress / 20 egress), (20 / 32), (32 / 32), (32 / adaptive up to 96–100), all in ms. Hold model, worker counts/slots, VAD threads, input/pacing, memory bounds and deadlines constant within each pair. The four-VAD-thread configuration is useful to isolate observed post-VAD pressure; do not change production defaults solely to match the experiment. Test boundaries/odd lengths, pre-roll exactly once, sequence and Finish counts, cancellation/cleanup, partial/final behavior and unchanged audio/WER. Use diagnostic-off serving runs for the acceptance benchmark and short matched diagnostic-on runs for stage attribution. Record packet sizes/rates, audio seconds forwarded per wall second, backlog age/slope, VAD throughput, gRPC duration, worker pending audio, failures and client-visible latency. Advance based on measured improvement without masking backlog or correctness regressions.

### Phase 2 — VAD scheduling optimization (P0)

**Problem:** per-frame executor submission/completion and session resumption overhead. **Design:** gateway-local bounded ready queue, one ordered ready frame per session in a scheduling turn, fair selection, grouped executor jobs and grouped result completion. Dispatch whatever is ready without intentional batching wait initially; cap group size and queue age, keep independent recurrent/context state, one in-flight native operation/session, and retain PCM/permits until native completion. Grouping executor calls is not model-level ONNX batching. Investigate true batching only after correctness/state-isolation validation and evidence of remaining need. Compare with best Phase 1 packetization. Verify ordered results, fairness, cancellation, no use-after-close, native VAD equivalence, throughput near offered paced demand, stable queue age and cleanup.

### Phase 3 — ASR worker optimization (P0)

**Problem:** valid direct soak shows worker pending audio overload even without gateway. **Design:** profile feed/readiness/decode/result and executor/ready queue time; compare per-worker behavior, batch occupancy and load balance. Assess grouped feed work and batch policy only if evidence supports it. Keep dedicated native ownership, ordered per-utterance input, FIFO fairness, bounded memory and authoritative slot reservations. Measure sustainable slots with headroom on valid-duration direct and gateway workloads (burst, stagger, repeated utterances, varied input); avoid interpreting paced RTF near one or configured capacity as spare compute. Require stable backlog, explicit failures, no cleanup leaks and measured latency/accuracy; tune capacity from evidence, not larger buffer/deadline alone.

### Phase 4 — Admission and backpressure (P0)

**Problem:** late acceptance, invalidated eligibility, retries and shared memory exhaustion amplify overload. **Design:** distinguish capacity rejection, transport/unreachable worker, and local scheduling delay; use fresh occupied slots, pending audio, ready queue and locally outstanding allocation hints; reconcile hints with status and retain atomic admission on the worker. Bound retries before audio starts; no post-forward replay. Introduce high-watermark/queue-age policies and per-session fairness, protect accepted streams, enforce aggregate/session limits and explicitly fail utterances when unable to remain timely. Don't silently discard active speech or restart a merely busy worker. Test burst, retry races, stale status, worker failure, slow client, overload isolation and cleanup. Tune numerical thresholds only from evidence.

### Phase 5 — Distributed serving (P1)

**Problem:** one event loop and all-to-all polling cannot establish large deployment capacity. **Design:** connection-affine load balancing, multiple gateway processes with local VAD/session state, worker pools with utterance affinity, scoped discovery and reusable channels. Maintain bounded/staggered status polls, distinguish readiness/overload from liveness, scale gateway replicas using connection count, frame throughput, loop lag and backlog age; scale workers using occupied slots, inference queues and real-time throughput. Current limits (32 worker entries/channels, 500 ms polls) are local defaults. For example 100 gateways polling 250 workers twice/sec would offer 50,000 status RPC/s without scoping; actual rates are bounded by dispatcher capacity. Preserve etcd as membership authority, no synchronous registry lookup per audio chunk. Measure replica capacity with independent load generators and distributed hosts; progress incrementally from stable local serving to multi-pool load and failover, rather than claiming 10k from extrapolation.

### Phase 6 — Production hardening (P1)

**Problem:** stuck native execution, deployment failures and client-facing latency require explicit operational guarantees. **Design:** external process supervision with bounded recovery, stop admitting work, advertise unhealthy/draining, report failures, fail affected streams safely and restart stuck processes rather than killing native threads or continuing unsafe ownership. Preserve graceful drain for healthy accepted utterances; replacement workers load/validate model before readiness. Investigate model input readiness, pre-roll and first-result latency separately from queue improvements. Add independent load-generation, long-duration/churn/fault tests, TLS/authentication, deployment/resource limits and autoscaling evaluation as appropriate. No transparent midstream recovery or additional infrastructure without separate agreement.

## 5. Acceptance and implementation discipline

- Immediate milestone: stable repeatable 32-client burst and sustained workloads, valid audio, no unexpected session/utterance failures, no growing stage backlog, all resource ownership returned to baseline. Silence-only and direct-path comparisons distinguish stages; use varied/staggered workloads and valid utterance durations.
- Measure throughput/streams per CPU core, audio seconds per wall second, P50/P95/P99 client-observed latency, WER and transcript correctness, stage queue age, CPU/RSS, effective batch sizes, failure/outcome counts and recovery. Keep workload, model/version/hash, hardware, process placement, pacing, diagnostics, registry type, config and cleanup with each result. Measure cost per audio hour if deployment cost data exists.
- Run unit, async cancellation/ownership, native integration and real-etcd regression checks with the prescribed model paths and endpoint. Profile only where useful; do not treat sampling or diagnostic wall times as exact CPU attribution.
- Benchmark in focused comparison suites, preserve raw evidence and report failures. Record each approved design change and result before next phase. Phase 1A diagnostic comparison is recorded; the sustained-load acceptance gate remains unmet; subsequent code slices and thresholds remain pending owner review. Do not automatically commit or modify serving code based on documentation alone.
