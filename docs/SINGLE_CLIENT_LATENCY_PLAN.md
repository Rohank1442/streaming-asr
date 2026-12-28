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
| 3 | Single-client baseline and timeline attribution | **Current step** |
| 4 | Select highest-impact latency bottleneck; design, approve, implement and remeasure one change at a time | Pending results |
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
    --wav $wav --chunk-ms 32 --paced --precision int8-encoder `
    --json-out "$batch/C-native-32ms.json"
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
