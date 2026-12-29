# Streaming ASR - single-client latency investigation

**Decision (2026-12-28):** Prioritize latency for one concurrent client on the local CPU laptop. Do not optimize for 32 or 10,000 concurrent clients in this cycle. Preserve the [scaling roadmap](SCALING_OPTIMIZATION_PLAN.md), previous results, architecture, safety bounds and implemented fixes. This document authorizes measurement, not serving-code changes.

## 1. Objective and current evidence

Measure speech-onset-to-first-nonempty-partial latency (candidate P95 target: 300 ms), finalization latency, transcript correctness and pipeline overhead. A nonempty partial is not necessarily accurate or stable. The target is unvalidated. The local Ryzen 5 5600H / 8 GB laptop has limited capacity; the 32-client results do not prove that hardware alone caused failures or indicate where one-client time is spent.

- Phase 1A-1C packetization is implemented; 32 ms ingress / 32 ms egress is the experimental baseline, not a runtime default.
- Allocation diagnostics and the two deadline correctness fixes are implemented. The [December 28 comparison](ALLOCATION_DEADLINE_IMPLEMENTATION_PLAN.md#9-implementation-and-verification-record) supports the corrected decision semantics but did not achieve sustained 32-client operation. Full regression remains unverified. Do not revert the correctness fixes or relax limits based on this comparison.
- The historical [June model-only report](../outputs/baseline/june-model-check.json) shows first readiness after 480 ms of source audio fed, an empty first decode, and first nonempty text after 1,120 ms of source audio fed (1,121.538 ms elapsed; first text decode 20.714 ms). This is one clip and a different packetization/reference timeline, not a model-wide latency floor. It motivates checking audio context and token emission before changing scheduler policy.

## 2. Revised execution order

| Order | Task | Status |
| --- | --- | --- |
| 1 | Audio forwarding optimization (Phase 1) | Implemented, candidates measured; no further change until latency evidence |
| 2 | Allocation investigation and deadline correctness (Phase 4) | Implemented; focused verification passed, scaling acceptance not met |
| 3 | Single-client baseline and timeline attribution | A/B/C completed on one clip; model-only decode cadence confirmed, exact gateway-worker native timeline still unobserved |
| 4 | Select highest-impact latency bottleneck; design, approve, implement and remeasure one change at a time | **Current P0: [Nemotron standalone evaluation and integration plan](NEMOTRON_EVALUATION_PLAN.md); Step 1 approved; owner-run compatibility evidence pending. Defer other latency optimizations.** |
| 5 | Validate latency, transcript accuracy, cleanup and regressions | Pending; do not increase concurrency without approval |
| 6 | Worker eligibility/retry amplification, grouped VAD dispatch, worker throughput, admission/backpressure, distributed serving and external supervision | Deferred scaling work; retain original P0/P1 priorities within that roadmap |

Possible single-client hypotheses (not findings): model needs more acoustic context before useful tokens; VAD onset confirmation or allocation gates delivery of pre-roll; packet assembly or transport delays readiness; worker queueing/decode/result relay; endpoint silence policy delays finals. Rank them by measured contribution to user-visible latency, not by individual function duration alone.

## 3. One-client benchmark suite (owner-run)

Use the existing June Zipformer and Silero models, real local etcd, one worker with one slot, four VAD executor threads (held from the latest experiment), 32 ms nominal ingress and 32 ms worker cap, default deadlines/resource limits, same annotated `0.wav`. One worker/slot removes competing workload; these are experimental settings, not production tuning. All sessions run sequentially; the harness runs direct and gateway transports sequentially. No 32-client or 60-second soak run. Use 11 measured single-utterance sessions per transport (burst + ten churn waves) for a descriptive latency distribution, not robust P95 validation. The trace run is a separate short burst, with no generator warmup to conserve the bounded trace budget; the harness still runs a public smoke. Model-only run is a separate reference without gateway-generated leading/trailing silence and must not be treated as a matched stage subtraction.

Run once from the project PowerShell terminal:

```powershell
$batch = "outputs/gateway/single-client-latency-$(Get-Date -Format yyyyMMdd-HHmmss)"
$model = "models/sherpa-onnx-streaming-zipformer-en-2023-06-26"
$wav = Join-Path $model "test_wavs/0.wav"
$common = @(
    "--etcd-bin", "C:\workspace\asr-etcd-3.5.21\etcd.exe",
    "--model-dir", $model,
    "--model-profile", "zipformer-en-2023-06-26",
    "--vad-model", "models/silero-vad-v5.1.2/silero_vad.onnx",
    "--wav", $wav,
    "--profiles", "default",
    "--workers", "1", "--worker-capacity", "1",
    "--gateway-vad-threads", "4",
    "--concurrency", "1",
    "--gateway-client-chunk-samples", "512",
    "--gateway-worker-packet-max-samples", "512",
    "--speech-start", "0.38", "--speech-end", "6.15"
)

& .\.venv\Scripts\python.exe tests/run_gateway_benchmark_diagnostic.py @common `
    --output-directory "$batch/A-baseline-off" `
    --transport compare --scenarios burst,churn --waves 10 --warmup 1
Write-Host "A exit: $LASTEXITCODE"

& .\.venv\Scripts\python.exe tests/run_gateway_benchmark_diagnostic.py @common `
    --output-directory "$batch/B-gateway-trace" `
    --transport gateway --scenarios burst --warmup 0 `
    --trace-flow --allocation-diagnostics
Write-Host "B exit: $LASTEXITCODE"

& .\.venv\Scripts\python.exe tools/run_sherpa_baseline.py `
    --model-dir $model --model-profile zipformer-en-2023-06-26 `
    --wav $wav --chunk-ms 25 --paced --precision int8-encoder `
    --json-out "$batch/C-native-25ms.json"
Write-Host "C exit: $LASTEXITCODE"
Write-Host "Results saved to: $batch"
```

Keep the whole output directory (including JSONs, deployment manifests, logs, metrics and cleanup evidence). If any run fails, preserve its report rather than retrying with changed deadlines or limits. No WPA/py-spy or new logging is required for this first investigation.

## 4. What existing reports can establish

| Report | What to extract |
| --- | --- |
| A: diagnostics-off direct gRPC and gateway | Per-session first-audio-to-partial, annotated-onset-to-partial, annotated-last-end-to-session-complete, final text, failures, pacing, CPU/RSS and cleanup. Calculate descriptive median/range and P95 over successful measurements; separately report all failures and sample count. |
| B: gateway flow and allocation trace | Frame assembly/backlog, VAD queue/execution/round-trip, onset, allocation/selection/acceptance, pre-roll and buffered flush, packet waits/writes, partial relay, output queue/write, endpoint/final. Correlate gateway and worker acceptance boundaries and check trace truncation, smoke vs measured session IDs, and cleanup. |
| C: paced model-only | Audio fed at first readiness, first decode start/completion, empty decodes before first text, decode/result durations, first partial, final text, RTF and accuracy where reference exists. |

The existing gateway profiler is off by default. `--trace-flow` enables gateway-only bounded event tracing, and `--allocation-diagnostics` enables acceptance boundary traces on gateway and worker. Gateway stage histograms alone do not provide a complete worker per-utterance execution timeline. Trace timing is diagnostic (not the performance baseline); if measured trace events are missing/truncated or native worker stages cannot be separated, record the missing evidence before proposing additional instrumentation.

## 5. Analysis and acceptance rules

1. Use the client's annotated speech onset and received nonempty first partial as the primary end-to-end measure; do not conflate it with first PCM, VAD onset, or first decode. Keep finalization/endpoint metrics separate. Compare like definitions; generated leading silence, pre-roll, source audio fed and endpoint policy can differ.
2. Build a timeline for a measured trace utterance from local monotonic timestamps and correlated identifiers. Mark source-audio availability, gateway VAD and allocation/flush, worker acceptance, model context/readiness (where observed), and output. Do not subtract timestamps from different clock domains unless alignment is established. Native reference events are not the gateway utterance's events.
3. Explicitly distinguish waiting for additional audio from CPU work and queue wait. Allocation may overlap continued audio capture; VAD execution, gRPC writes and ASR work on different packets may overlap. Parent spans can contain child spans. Do not sum all histograms or subtract independently computed percentiles. Report overlapping intervals, exclusive elapsed segments if identifiable, and unmeasured residuals. A gRPC write returning does not establish remote receipt.
4. Compare A's direct and gateway distributions to guide investigation, not as isolated gateway CPU overhead. Compare B and C qualitatively with A; one diagnostic sample is not an instrumentation-overhead estimate. Do not claim representative P95, model minimum latency, WER generalization, or scaling capacity from one repeated clip.
5. Before choosing any optimization, show measured evidence, a stage timeline with uncertainties, an estimated benefit and tradeoffs (including WER/endpoint behavior). Obtain approval for a narrow change, then repeat the same uninstrumented comparison and applicable correctness tests. Prioritize higher-impact latency contributors, even if that changes the original phase order. Keep bounded buffers, deadlines, exactly-once release, stateful ownership and all protocol safeguards.

**Exit:** reproducible one-client baseline with successful transcripts/cleanup, a defensible prioritized latency hypothesis or explicit instrumentation gap, and owner-approved next design. The 300 ms candidate is an objective to evaluate, not a prerequisite for completing this investigation. No scaling or runtime changes are made by this document.

## 6. December 29 initial measurement results

Evidence: [A baseline](../outputs/gateway/single-client-latency-20261229-000141/A-baseline-off/default.json), [B trace](../outputs/gateway/single-client-latency-20261229-000141/B-gateway-trace/default.json). Both completed successfully and returned to idle; no captured log drops, registry empty after shutdown. The original C attempt at 32 ms was rejected before loading the model because `run_sherpa_baseline.py` requires `1000 % chunk_ms == 0`. The corrected [C native run at 25 ms](../outputs/gateway/single-client-latency-20261229-000141/C-native-25ms.json) completed successfully; it is a model-only reference, not an exact packet-size/input match. A/B need not be repeated. No implementation changed.

| Diagnostics-off measurement (ms) | Direct gRPC (11) | Gateway (11) |
| --- | ---: | ---: |
| Annotated speech onset to first partial, median | 805.77 | 707.19 |
| Same, min–max | 793.66–815.59 | 676.52–722.39 |
| First PCM to partial, median | 1435.73 | 1337.17 |
| Finish to final / endpoint to final, median (different triggers) | 49.31 | 50.01 |
| Last annotated speech end to session complete, median (not final transcript latency) | 1281.09 | 1225.01 |
| Successful sessions / reference word errors | 11/11; 0/198 | 11/11; 0/198 |
| Worker batch execution mean (all measured batches) | 23.95 (275) | 24.76 (231) |
| Worker ready-queue wait mean (reported clock resolution) | 0.00 | 0.07 |

The trace measured 708.38 ms annotated onset to first partial. It contained 4,135 gateway profile events for the measured session (7,850 total, below the 10,000 cap) and no truncation. Its local-clock sequence, relative to first WebSocket audio receive, was:

| Boundary | Elapsed ms |
| --- | ---: |
| VAD onset detected (source-program sample end 11,264 = 704 ms; annotated onset 630 ms) | 706.17 |
| Allocation started | 707.52 |
| Assignment accepted | 712.96 |
| First audio forwarding | 713.40 |
| Buffered flush completed | 718.95 |
| First partial received from worker | 1337.32 |
| First partial WebSocket send completed | 1337.96 |

Allocation took 5.44 ms, including native stream open of 0.65 ms measured locally at the worker. Median VAD queue 0.23 ms, execution 0.59 ms, round-trip 1.59 ms; median audio write 0.53 ms; median partial relay 0.29 ms. Frame assembly median 31.47 ms measures elapsed audio collection starting at the earliest received segment, not CPU. The worker had first-partial elapsed 625 ms and mean batch execution 27.52 ms for 21 batches across the whole utterance, not all before the first partial. Before the first partial was received, 12,928 samples (808 ms of PCM, including pre-roll) had completed gateway writes. A write return does not establish native consumption. The approximately 618 ms from completed buffered flush to first partial receipt includes continuing paced audio acquisition, worker processing and transport; it is not a 618 ms decode call. The VAD endpoint source position is 6,944 ms, 544 ms after annotated speech end, consistent with configured 500 ms endpoint silence and frame/decision timing; gateway endpoint-to-final-forwarded was 45.08 ms.

**Priority based on A/B:** model acoustic context/readiness and first-token emission, including the amount of leading audio/pre-roll, are the main latency hypothesis. The direct path is also slow and bypasses gateway VAD/allocation, and the gateway discards leading silence; direct/gateway distributions cannot isolate CPU overhead. Neither gateway scheduling nor worker allocation/queueing is shown to dominate single-client latency. Endpoint silence policy is a separate latency lever for final results. One clip, 11 samples per path, one trace and unavailable worker per-native-call timing limit conclusions. No 32-client scaling task is authorized.

## 7. Native-model result and decision evidence

The successful C run used the same June Zipformer INT8 encoder, CPU, two native threads, greedy search, 25 ms paced input and the annotated 6.625-second source WAV without generated leading/trailing silence. It returned 16 nonempty partial events and the correct final (0 word errors on 18 reference words), first partial in 1,127.4 ms from test start, approximately 747.4 ms from the 380 ms annotated source onset. The native pacer sends the first 25 ms chunk at time zero; source-audio duration fed and wall elapsed therefore differ. No model-load time (3.8046 s) belongs to the warm-stream latency figure.

| Decode opportunity | Source PCM fed (ms) | Approximate decode start (ms) | Result available (ms) | Decode call elapsed (ms) | Output |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 475 | 450.364 | 489.247 | 38.839 | Empty |
| 2 | 800 | 775.713 | 802.297 | 26.534 | Empty |
| 3 | 1125 | 1100.582 | 1127.395 | 26.768 | AFTER |

All three decode calls elapsed 92.141 ms in total; first-token result reads elapsed 0.139 ms for the three traced reads combined. Before that first nonempty result, 45 waveform feeds totalled 5.843 ms and 47 readiness checks totalled 0.547 ms (trace records only). Time outside the three decode calls was 1,035.254 ms from test start, inclusive of leading silence, real-time pacing, feed/check/read time and other unmeasured work. Much of the first two decodes' compute is hidden by subsequent audio collection; removing or accelerating them does not make future audio arrive sooner. The first nonempty decode began at approximately 1,100.582 ms from test start, after 1,125 ms of source PCM had been fed. With the same readiness event, the final 26.768 ms call is the most direct compute target, not the full 92.141 ms. This is one controlled native trace, not the gateway worker's exact execution path.

Read-only inspection of the actual `encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx` ModelProto metadata confirms `model_type=zipformer2`, `decode_chunk_len=32`, `T=45`, and `left_context_len=128,64,32,16,32,64`. A 32-feature-frame stride corresponds to roughly 320 ms with 10 ms feature spacing, consistent with 325 ms differences between early readiness events under 25 ms input quantization. This is independent of the 25/32 ms transport/audio-feed interval. First readiness occurred only after 475 ms source PCM had been fed; readiness is not a promise of a nonempty transcript, as demonstrated by the two empty decodes. No model file is modified; changing a packet cap cannot change the exported encoder stride.

**Conclusion and proposed discussion (not implementation approval):** model readiness cadence and when the recognizer emits its first token dominate the observed native run, while the end-to-end gateway median is 707.19 ms and direct median 805.77 ms. With the same audio and current readiness/emission behavior, gateway/worker scheduling or raw compute acceleration alone is unlikely to close the roughly 407 ms gap to the candidate median 300 ms target. This is not proof of a universal minimum for Zipformer or of a 300 ms ceiling on other models. Evaluate (1) speech-relative input alignment/pre-roll without clipping initial speech or changing safety constraints, (2) a compatible shorter-stride streaming model/export with paired latency and accuracy evaluation, and (3) further native compute tuning only if a new trace identifies material cost on the critical path. The model is already using greedy search and INT8 encoder; no model runtime substitution or retraining is approved. A controlled comparison should use multiple annotated clips and report nonempty/accurate partials, final WER, first readiness, first token timing, and CPU/RTF. Do not repeat the A/B/C suite or resume scaling until the next specific design is approved.

## 8. Token emission follow-up (December 30)

The [local token emission investigation](TOKEN_EMISSION_LATENCY_PLAN.md) is the active P0. An owner-run model-only, unpaced replay measured two empty decode results with the raw 32 ms-fed WAV and one with a reconstructed gateway input. It is not a new end-to-end measurement; one live empty result remains an inference. The actual trace contained 25 full 512-sample packets and one 128-sample packet (808 ms before first partial), whereas the replay used uniform 32 ms packets. Preserve prior evidence and follow the new plan for exact-boundary replay, versioned source/paper review and approved token-level instrumentation. No production configuration changed.
