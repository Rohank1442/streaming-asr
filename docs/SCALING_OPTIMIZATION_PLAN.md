# Streaming ASR — scaling optimization plan

**Status (2026-12-28):** Deferred concurrency roadmap. Phase 1A-1C and the two P0 allocation-deadline correctness fixes are implemented with unchanged defaults; focused tests passed, the December 28 matched 32-client comparison is recorded, and full regression remains unverified. Sustained 32-client acceptance remains unmet. The owner has prioritized [single-client latency analysis](SINGLE_CLIENT_LATENCY_PLAN.md); select the next optimization from those measurements before returning to this plan. Each subsequent code slice requires separate owner approval.

## 1. Objective and scope

Build a latency-aware distributed streaming ASR serving system that maximizes sustainable concurrent streams per compute resource. Sustained 32-client operation remains a deferred scaling milestone; 10,000 connected clients remains an unvalidated deployment target. The immediate gate is the [single-client latency investigation](SINGLE_CLIENT_LATENCY_PLAN.md), with a candidate P95 annotated-speech-onset-to-first-useful-partial target of 300 ms, not yet validated.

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
| Allocation deadlines | Timer result and parent resumption can misclassify acceptance | Fixed shared budget, checked timeout wake-ups and child validation timestamp (next P0 slice) |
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

**Phase 1A implementation (2026-12-24):** `GatewaySettings.worker_packet_max_samples` defaults to 320, accepts 1–1,600 samples and overrides only the outgoing packet cap. `UtteranceFlow._write` passes this setting to the existing `WorkerAudioBuffer.pop_packet`, which already coalesces contiguous available PCM up to its cap without waiting for more. Client ingress remains 320 samples and VAD remains 512. Use `--gateway-worker-packet-max-samples 512` in the diagnostic harness to test 32 ms egress. The generated YAML, gateway startup configuration and deployment report record the selected cap. No packet copies, memory ceilings, protocol, worker or ordering semantics are changed. The focused suite passed (75 tests), as did the local-only native gateway/worker and real-etcd integration suite (30 tests, no skips). Ruff and targeted mypy checks passed; gateway-wide mypy still reports a pre-existing error in `loop_diagnostics.py`. The initial full regression suite and standalone benchmark smoke report were not verified. The subsequent matched diagnostic benchmark completed and both deployment smoke checks returned the reference transcript (see evidence below). Phase 1B and 1C were subsequently approved and implemented as described below.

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

**Phase 1B/1C implementation (2026-12-25):** The nominal `client_chunk_samples` supports 320 or 512. The public protocol already accepts any aligned 2–3,200-byte binary PCM message; this setting describes client pacing, not a new fixed-length validation or a negotiation. The benchmark uses the actual manifest setting for every warm-up and measured program (including direct in compare mode), records `workload.chunk_samples`, and the diagnostic harness passes it to the public smoke client. Older manifests default to 320. The deterministic audio-check tool now uses the separate egress cap. Preserve the original absolute sample pacing and exact short segment tails; the pacing-lag threshold remains 20 ms for comparison. Phase 1C does not introduce a second scheduler: the existing work-conserving `pop_packet(cap)` chooses `min(cap, available contiguous samples)` on each write, flushes immediately, and keeps the in-flight lease until the write finishes. Use 1,536 samples (96 ms, three VAD frames) as the candidate cap; 1,600 remains the existing protocol maximum. Larger packets can require more copy headroom under the same byte ceiling; no limit or deadline was increased. Functional tests exercise a queued 96 ms packet, immediate lone frame, real tail, ordered Finish count, cancellation/cleanup and 32 ms client traffic. Verification: 47 deterministic tests and two loopback network/benchmark tests passed, targeted mypy (five source files), Ruff and diff checks passed. The broader native/real-etcd regression attempt was interrupted by an incidental telemetry connection; its final result was not verified. The runtime defaults stay 320 ingress/320 egress; the comparative load results follow.

**Phase 1B/1C diagnostic comparison (2026-12-25):** raw evidence `outputs/gateway/phase1bc-20261225-002523/{A-ingress20-egress32,B-ingress32-egress32,C-ingress32-adaptive96}/` (`default.json`, `default-logs`, `diagnostic-summary.json`). Same Windows Ryzen 5 5600H, WAV SHA-256, 32 clients, four VAD threads, two 16-slot workers, real etcd, 100/200 ms acceptance/allocation deadlines, per-session 32,000-byte limit, both diagnostics enabled. All six cohorts received all planned PCM (3,904,000 burst and 34,112,000 soak samples), processed 7,712 and 66,720 VAD frames respectively, returned to idle, and all deployments removed registry keys; no log bytes dropped, all smoke checks returned the reference transcript. Pacing exceeded the fixed 20 ms threshold in every cohort; one run per variant, no randomized order or diagnostic-off acceptance run.

| Measurement | A: 20/32 ms | B: 32/32 ms | C: 32/96 ms |
| --- | ---: | ---: | ---: |
| Burst successful sessions | 25/32 | 32/32 | 32/32 |
| Burst client audio messages | 12,256 | 7,680 | 7,680 |
| Burst worker packets per final (mean) | 202.0 | 202.0 | 196.5 |
| Burst P95 annotated onset to partial (successful only) | 1.122 s | 1.083 s | 1.015 s |
| Burst P95 endpoint to final (successful only) | 0.557 s | 0.719 s | 0.629 s |
| Burst gateway process CPU seconds | 9.61 | 9.95 | 9.92 |
| Soak wall duration | 66.735 s | 66.914 s | 66.713 s |
| Soak client audio messages | 106,976 | 67,072 | 67,072 |
| Soak final utterances / planned 288 | 98 | 189 | 137 |
| Soak utterance DEADLINE_EXCEEDED | 190 | 99 | 151 |
| Soak fully successful sessions | 0/32 | 1/32 | 0/32 |
| Soak worker packets per final (mean) | 203.30 | 203.21 | 197.52 |
| Soak gateway process CPU seconds | 69.05 | 77.56 | 69.45 |
| Soak event-loop CPU utilization (complete windows) | 59.28% | 62.84% | 56.15% |
| Soak gateway audio oldest peak | 0.687 s | 0.687 s | 0.594 s |
| Gateway retained-audio reservation failures (burst/soak) | 0/0 | 0/0 | 0/0 |
| Soak worker successful RPCs (worker 0 / worker 1) | 38/60 | 53/136 | 102/35 |
| Soak worker native stalls (both workers) | 0 | 0 | 0 |

Counts of worker packets join worker `finish_received.expected_chunk_count` to gateway `final` by utterance ID; successful-write histogram counts agree. A to B reduces ingress messages by 37.3% in both cohorts and improves observed burst/soak success, with identical VAD demand. C reduces packets/final by only about 2.7–2.8% versus B; measured soak finals are lower. Different amounts of admitted speech and worker distribution prevent attributing CPU/WER/latency differences solely to packet size (successful-only WER is 0%, not corpus accuracy for failed streams). None of the variants meets sustained 32-session stability. Keep runtime defaults unchanged; use B (32/32) as the provisional investigation baseline, retain 96 ms as a future optional candidate. Prior pre-VAD overflow was not reproduced even in fresh A; do not claim that 32 ms ingress alone eliminated it.

**Allocation is now the dominant observed failure.** B had 87 failed allocation attempts vs 99 final utterance errors; attempt counts differ from terminal failures. Matching unique `(utterance_id, worker_instance_id)` pairs in B soak gives 74 failed attempts with worker receipt and `utterance_accepted` logs, of which 71 logged acceptance before the gateway recorded the failure (56 logged acceptance less than 100 ms after the gateway attempt log). Example `dc35bff3019e442da5d5e75e819f6784`: attempt-to-worker receipt 20.56 ms; receipt-to-native-open/acceptance log 11.56 ms; acceptance-log-to-gateway-failure 201.78 ms. The worker logs acceptance immediately before awaiting emission, not successful delivery, so this local monotonic-time comparison identifies a response/transport/scheduling interval requiring measurement; it does not alone distinguish gRPC transport from either loop. `WorkerAllocator._allocate` invalidates the entire directory status sample on any `WorkerFailure`; `WorkerDirectory.invalidate` removes it until a fresh status sample, potentially amplifying transient timeouts into no eligible workers. B/C each logged transient `no_eligible_workers` although no new discovery uncertainty or native stalls occurred. Worker 0/1 load imbalance and pending audio peaks remain separate concerns. Recommend pulling a narrowly scoped allocation diagnosis/hardening slice (from Phase 4) ahead of further optimization: record actual receive/emission/resumption timing, distinguish timeout/late response from worker-wide health, reconcile bounded in-flight allocation hints with fresh status, preserve hard admission and cancellation/late-response cleanup. Obtain separate approval before changes; grouped VAD scheduling remains P0 given remaining event-loop overhead, and worker capacity must still be measured. Do not raise limits/deadlines or restart workers based solely on these errors.

**Problem:** too many small worker packets and awaited writes on the same loop as VAD and WebSocket processing.

**Design:** decouple source/client nominal chunk size from outgoing worker packet cap in validated settings. Keep client at 20 ms for the first comparison; test 32 ms egress (512 samples), then 32 ms ingress separately. The existing worker packet contract permits 2–3,200 bytes (up to 100 ms). Coalesce only contiguous eligible PCM already available, with a provisional bounded maximum of 96–100 ms; flush available data promptly and preserve short tails. Do not hold a frame to fill a packet, change VAD frame size, forward before acceptance, include synthetic analysis padding, or add parallel writes for one RPC. Keep sequence and sample offsets, pre-roll, endpoint clipping, in-flight leases, finish count, cancellation and memory accounting intact. Files likely involved: gateway `config.py`, `application/audio_forwarding.py`, `application/utterance_flow.py`, benchmark/config plumbing and tests; audit exact callers before editing.

**Comparison matrix:** (20 ingress / 20 egress), (20 / 32), (32 / 32), (32 / adaptive up to 96–100), all in ms. Hold model, worker counts/slots, VAD threads, input/pacing, memory bounds and deadlines constant within each pair. The four-VAD-thread configuration is useful to isolate observed post-VAD pressure; do not change production defaults solely to match the experiment. Test boundaries/odd lengths, pre-roll exactly once, sequence and Finish counts, cancellation/cleanup, partial/final behavior and unchanged audio/WER. Use diagnostic-off serving runs for the acceptance benchmark and short matched diagnostic-on runs for stage attribution. Record packet sizes/rates, audio seconds forwarded per wall second, backlog age/slope, VAD throughput, gRPC duration, worker pending audio, failures and client-visible latency. Advance based on measured improvement without masking backlog or correctness regressions.

### Allocation diagnosis - approved P0 investigation (before further optimization)

Use the diagnostic harness with `--allocation-diagnostics` to enable allocation-only
records in both gateway and workers. The setting defaults to false; there are no new wire
messages, changes to selection, admission, retries, deadlines, audio paths or capacity.
The immediate scope is 32 concurrent clients, 32/32 ms experimental packetization, four
VAD threads, two 16-slot workers, the same real etcd and source WAV, and 100/200 ms
acceptance/overall deadlines. Run burst and 60-second soak. First compare all diagnostics
off against allocation diagnostics alone; also run allocation plus VAD/loop diagnostics
to compare with the previous instrumented Phase 1B workload. All three use the default
deadline profile. Benchmark exit code 1 is expected for unsuccessful cohorts; retain logs.

Each allocation-only JSON record has `allocation_diagnostic.times_ns` with timestamps
captured at the execution boundaries (not at log formatting time):

| Record | Evidence |
| --- | --- |
| `allocation_gateway_flow` | Creation, scheduling, coroutine start, decision/handoff, outcome and session ID; includes turns with no eligible worker. |
| `allocation_gateway_attempt` | Attempt scheduling/start, channel acquisition/RPC creation, request write, response read, validation, task exit, wait resumption, effective allowance, remaining budget and allocation decision. |
| `allocation_gateway_retired` | Abandoned task retirement and any later timestamps; missing milestones are not zero latency. |
| `allocation_worker` | Request receipt after mapping, admission/reservation, executor slot request/acquisition/submission, native open start/return, executor future observation and coroutine resumption, acceptance write start/return and outcome. |
| `allocation_worker_released` | Capacity release and final snapshot of any late native-open completion, including cancelled allocations. |

Join gateway attempts to worker records by unique utterance ID and worker instance ID
(current allocator never retries the same instance within an utterance); gateway attempt
ID identifies the local attempt, and flow records join to measured cohort session IDs.
Use `perf_counter_ns` differences across processes only on the same Windows/Python 3.11
host. Compare stage P50/P95/P99 with sample counts separately for accepted/failed attempts;
count missing stages, late acceptance, retries and no-eligible-worker outcomes. The native
thread captures timestamps without emitting extra synchronous logs there; the worker
acceptance/cleanup records contain the resulting snapshots. Existing logs and metrics
remain available. An awaited gRPC write returning is not proof of peer receipt; worker
write and gateway read may overlap. Request/response path intervals include transport
and scheduling, not pure network latency. If they dominate, use narrower transport/loop
investigation before choosing an optimization. Check log truncation and cleanup in
`diagnostic-summary.json`.

**December 27 results:** [raw comparison](../outputs/gateway/allocation-diagnosis-20261227-231739/) using the workload above, unchanged capacity and deadlines. A session counts as successful only if its full workload succeeds; successful final utterances include those from partially failed sessions.

| Outcome | A: diagnostics off | B: allocation only | C: allocation + VAD/loop |
| --- | ---: | ---: | ---: |
| Burst successful sessions | 32/32 | 32/32 | 20/32 |
| Soak successful sessions | 2/32 | 9/32 | 1/32 |
| Soak final utterances | 137/288 | 239/288 | 175/288 |
| Soak terminal DEADLINE_EXCEEDED utterances | 140 | 49 | 113 |
| Soak premature timeout decisions with positive remaining budget | Not instrumented | 8 | 15 |
| Soak native stalls | 0 | 0 | 0 |

The combined diagnostic burst had one additional premature decision (24 total across the instrumented runs). B soak had 49 first-attempt deadline failures, with worker acceptance writes eventually returning in all 49; 35 had both worker write completion and gateway read armed within 50 ms. Native-open P95 was 1.47 ms for successful versus 1.51 ms for deadline-failed attempts. In C soak, 17 deadline-failed validated attempts had task-exit-to-parent-decision P95 153.42 ms. This identifies genuine deadline-decision and scheduling problems, not proof of pure network latency or a guaranteed recovered-session count. All deployments returned to idle and removed registry keys; no native stalls or captured log drops. One run per variant and different admitted workloads prevent precise causal instrumentation-overhead or throughput claims. Worker pending-audio failures remain independently observed with diagnostics disabled.

### Allocation deadline correctness - implemented, workload comparison recorded (2026-12-28)

Owner agreed to fix premature timed-wait expiry and misclassification of timely acceptance before VAD or other optimization. Keep the original 100/200 ms values; use a single high-resolution monotonic budget, recheck the actual attempt deadline after timed wakes, capture validated acceptance in the child, check overall expiry and ownership at handoff, and align the outer flow/watchdog to that same budget. Do not change retry, invalidation, selection, worker capacity or VAD policy in this slice. See [ADR 0004](adr/0004-allocation-deadline-correctness.md) and the [detailed implementation plan](ALLOCATION_DEADLINE_IMPLEMENTATION_PLAN.md) for the code boundaries, deterministic race tests and two matched 32-client verification runs. Correctness and workload acceptance are distinct gates; compare results before selecting the next P0 optimization.

Implementation completed with 48 final fake-clock allocator/manager tests passing and a passing focused diagnostic rerun. Complete regression was blocked by the execution environment's telemetry security review. The [December 28 comparison](../outputs/gateway/allocation-deadline-fix-20261228-232321/) recorded burst/soak success of 23/32 and 0/32 (diagnostics off), and 4/32 and 0/32 (allocation-only). The latter trace recorded 24 early timer wakes rearmed and no premature decisions among 80 pending-attempt timeout records; 2 timely validated handoffs succeeded despite late parent resumption. These observations support deadline correctness, not sustained workload acceptance or a causal throughput regression claim; offered/admitted workloads differed. See [verification record](ALLOCATION_DEADLINE_IMPLEMENTATION_PLAN.md#9-implementation-and-verification-record). Remaining overload work is deferred pending single-client evidence.

### Phase 2 - VAD scheduling optimization (P0)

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

- Deferred scaling milestone: stable repeatable 32-client burst and sustained workloads, valid audio, no unexpected session/utterance failures, no growing stage backlog, all resource ownership returned to baseline. Silence-only and direct-path comparisons distinguish stages; use varied/staggered workloads and valid utterance durations.
- Measure throughput/streams per CPU core, audio seconds per wall second, P50/P95/P99 client-observed latency, WER and transcript correctness, stage queue age, CPU/RSS, effective batch sizes, failure/outcome counts and recovery. Keep workload, model/version/hash, hardware, process placement, pacing, diagnostics, registry type, config and cleanup with each result. Measure cost per audio hour if deployment cost data exists.
- Run unit, async cancellation/ownership, native integration and real-etcd regression checks with the prescribed model paths and endpoint. Profile only where useful; do not treat sampling or diagnostic wall times as exact CPU attribution.
- Benchmark in focused comparison suites, preserve raw evidence and report failures. Phase 1A-1C, allocation diagnosis and deadline-fix comparisons are recorded; sustained-load acceptance remains unmet. The 32/32 candidate is the experimental baseline. When returning to scaling, revisit worker eligibility/retry, VAD scheduling and worker throughput based on evidence. The active [single-client latency plan](SINGLE_CLIENT_LATENCY_PLAN.md) takes priority. Subsequent code slices and thresholds remain pending owner review; do not automatically commit or modify serving code based on documentation alone.
