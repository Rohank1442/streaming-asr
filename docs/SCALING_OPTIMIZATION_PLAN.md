# Streaming ASR — scaling optimization plan

**Status (2026-12-31):** Active P0 roadmap, reprioritized by the owner. Phase 1A-1C, allocation-deadline correctness fixes, opt-in grouped VAD dispatch/completion and opt-in 96 ms client packetization are implemented with unchanged runtime defaults. Full regression passed 432 tests with native models and private real etcd enabled. The VAD and ingress comparisons verify reduced executor notifications and WebSocket message frequency, and 96 ms ingress improved observed burst audio processing at the cost of extra single-client first-partial latency. Sustained 32-client acceptance remains unmet. The approved adaptive 96 ms worker packet cap comparison is also complete: a small reduction in packets per completed utterance, but no repeatable sustained-load or latency gain. All three experiment slices are recorded; keep defaults unchanged and review the remaining allocation, VAD backlog and worker pending-audio issues before approving another slice. The [token-emission investigation](TOKEN_EMISSION_LATENCY_PLAN.md) is paused, with evidence preserved.

## 1. Objective and scope

Build a latency-aware distributed streaming ASR serving system that maximizes sustainable concurrent streams per compute resource. Sustained 32-client operation is the immediate scaling milestone; 10,000 connected clients remains an unvalidated deployment target. Preserve the candidate P95 annotated-speech-onset-to-first-useful-partial target of 300 ms, not yet validated, and measure latency trade-offs at one and 32 streams.

### Active P0 experiment sequence (2026-12-31)

| Slice | Change | Expected mechanism (not a measured improvement) |
| --- | --- | --- |
| Control | Fresh run: individual VAD dispatch/completion, 32 ms ingress and 32 ms egress cap | Establish a comparable post-allocation-fix baseline. |
| 1 | Submit up to four ready frames from different sessions as one executor job and return the results in one completion | Fewer executor submissions and thread-to-loop notifications. |
| 2 | Allow 1,536-sample (96 ms) paced client packets; keep 32 ms egress cap for an ingress-only comparison | Fewer WebSocket messages; 32 ms native VAD frames remain fixed. |
| 3 | Use the existing 1,536-sample adaptive worker packet cap | Fewer outgoing gRPC writes when contiguous VAD-approved PCM is already available. Never wait for a 96 ms packet to fill. |

For slice 1, use a bounded FIFO ready queue, up to four distinct sessions per executor submission, and no intentional batching delay. Dispatch whichever frames are ready; do not leave an executor idle just to fill a group. Maintain the existing per-frame job/PCM limits, one outstanding frame per session, independent Silero recurrent state, in-order processing, and physical completion before releasing native resources. Run individual Silero calls inside the grouped executor job (not model-level ONNX batching). Publish per-frame outcomes from a single group completion, isolate frame errors, and preserve cancellation and cleanup semantics. Awaiting per-session coroutines may still resume individually, so count submissions, completion notifications and frame completions separately. Keep a batch-size-one control path. Do not change worker placement, deadlines, model, VAD thresholds, inference configuration or memory limits.

At 32 continuously sending clients the offered VAD workload remains 1,000 frames/s. Full four-frame groups would reduce executor submissions and completion notifications to 250/s; 96 ms ingress would reduce nominal WebSocket messages from 1,000/s to about 333/s. These are theoretical upper savings, not measured rates. The 96 ms ingress packet collects three 32 ms frames and may add up to 64 ms of packetization delay relative to 32 ms. The existing adaptive egress cap does not impose an intentional wait. Keep runtime defaults unchanged until comparative evidence supports promotion.

After each approved slice, run ownership/order/failure/cancellation tests, native probability equivalence checks and relevant integration tests. Under identical native model/version, real etcd, PCM/workload, worker count/capacity, executor threads, pacing, and diagnostics settings, repeat the one-client latency and 32-client burst/soak controls and candidates. Record effective group sizes; executor submissions/completions and VAD frames per second; ingress/egress messages; per-frame queue wait, execution and resumption delay; loop lag/CPU; gateway/worker CPU and RSS; pre-/post-VAD backlog; onset-to-partial and endpoint-to-final P50/P95; WER, success/failure counts, pacing lag and final cleanup. Run performance comparisons with diagnostics off and separate matched diagnostic runs where needed. Compare grouped submissions/completions together first, then the two packetization changes incrementally; do not attribute separate causal gains to submission versus completion without an independent comparison. Retain raw artifacts and report failures, slower latency and incomplete runs rather than claiming improvements without evidence.

**Initial control run (2026-12-31; no code changes):** [report](../outputs/gateway/vad-batching-p0-20261231-003722/A-control-32ms/default.json), [diagnostic summary](../outputs/gateway/vad-batching-p0-20261231-003722/A-control-32ms/diagnostic-summary.json), and raw logs in the same directory. Native June Zipformer/Sherpa 1.12.29, Silero v5.1.2/ONNX Runtime 1.20.1, Windows/Python 3.11.9, real etcd 3.5.21, two 16-slot workers, four VAD threads, 32/32 ms, diagnostics off. The smoke and one-client warm-up succeeded (warm-up onset-to-partial 710.2 ms; one observation, not a latency distribution). The 32-client burst and requested 60-second soak both ended with 0/32 successful sessions and 32 session-level RESOURCE_EXHAUSTED errors each. Across the 64 gateway reservation-failure snapshots the median unassembled audio was 762 ms (range 730-792 ms), which demonstrates substantial pre-VAD accumulation at failure, not the precise cause of event-loop delay. Both cohorts returned to idle; registry entries were removed and no captured log bytes were dropped. Pacing exceeded the 20 ms threshold in both cohorts (maximum 27.6/41.4 ms); early failures curtailed the offered work, so successful-only latency/WER are unavailable and the run is not a sustained throughput comparison. Repeat alongside the candidate before drawing causal conclusions. The next code slice is pending separate owner approval.

**Slice 1 implementation (approved, 2026-12-31):** `GatewaySettings.vad_batch_size` accepts 1-4 (default 1). `VadCoordinator._submit` retains the direct path for size 1 and lifecycle calls; otherwise it reserves a per-frame permit and appends a ready job to the bounded FIFO. `_schedule_ready` arranges a next-loop-turn dispatch only when an executor lane is available; `_dispatch_ready` drains at most four frames per group and `_submit_group` runs each stream's unchanged Silero call in sequence. Its single completion callback publishes independent outcomes and releases each frame/permit before dispatching more groups. A frame's awaiting coroutine still resumes individually. A cancelled waiter retains its owned frame/native stream until the group has finished. Metrics `vad_frames`, `vad_frame_batches_submitted` and `vad_frame_batches_completed` distinguish frame outcomes from executor calls; group-size categories are bounded 1-4 and lifecycle operations are excluded from the frame counters. Per-frame VAD timing still includes queue waiting for earlier calls in a group; the resumption interval includes waiting for the rest of that group to return. No model-level batching, packet-size, timeout, admission, memory-ceiling or runtime-default change.

**Correctness verification:** 75 focused tests passed (configuration, VAD, profiling, speech pipeline, benchmark); the full suite passed 427 tests (21 dependency deprecation warnings, no reported skips) with `ASR_TEST_SILERO_MODEL`, `ASR_TEST_WORKER_MODEL` and a private real `ASR_TEST_ETCD_ENDPOINT` enabled. Targeted mypy and Ruff checks passed. [Native VAD check](../outputs/gateway/vad-batching-p0-20261231-003722/grouped-native-vad-check.json) used batch size 4, four executor threads and four speech/silence sessions; 208 frames per session matched sequential reference probabilities with zero maximum difference, and all PCM, jobs and sessions returned to zero. The new fake-thread tests prove FIFO groups, full/partial groups and immediate lone-frame progress, bounded permits, group-completion timing, isolated frame failure, cancellation of a queued frame and independent stream state.

**Diagnostics-off comparison:** [raw benchmark suite](../outputs/gateway/vad-batching-p0-20261231-003722/) with B1/B2 control-first and C1/C2 grouped-first, unchanged workload/dependencies/configuration from A except `vad_batch_size`. All smoke/warm-up sessions succeeded and both cohorts in each deployment returned to idle; registry entries were removed and no captured logs dropped. The comparison below covers four B/C runs (one burst and one soak per run). Successful-only latency and WER exclude failed sessions. The reported frames and group completion counts are gateway counter deltas; the reduction is `1 - groups/frames` relative to one call/notification per same number of completed frames.

| Burst metric | B1 control | B2 grouped | C2 control | C1 grouped |
| --- | ---: | ---: | ---: | ---: |
| Successful sessions / 32 | 0 | 8 | 4 | 8 |
| Completed VAD frames | 2,907 | 7,648 | 7,648 | 7,648 |
| Executor submissions / group completions (counts equal) | 2,907 | 2,017 | 7,648 | 2,240 |
| Effective frames/group | 1.00 | 3.79 | 1.00 | 3.41 |
| Fewer executor calls/notifications for same frame count | 0% | 73.6% | 0% | 70.7% |
| Completed VAD frames/s | 461.4 | 966.3 | 986.8 | 986.0 |
| Mean VAD queue wait (ms, includes lifecycle jobs) | 12.21 | 19.02 | 12.23 | 13.50 |
| Mean event-loop lag (ms, sampled histogram) | 13.00 | 26.03 | 26.21 | 13.58 |
| Gateway CPU seconds | 4.58 | 10.64 | 10.42 | 9.91 |
| Gateway sampled peak RSS (MiB) | 115.4 | 113.7 | 114.4 | 113.5 |
| Annotated onset-to-partial P95 (ms) | n/a | 1,218.4 | 1,486.0 | 1,143.0 |
| Endpoint-to-final P95 (ms) | n/a | 425.6 | 221.8 | 204.6 |
| Maximum generator pacing lag (ms) | 652.6 | 40.3 | 31.7 | 28.5 |

| Soak metric | B1 control | B2 grouped | C2 control | C1 grouped |
| --- | ---: | ---: | ---: | ---: |
| Successful sessions / 32 | 0 | 0 | 0 | 0 |
| Workload wall duration (s; requested 60 s) | 4.20 | 4.26 | 19.20 | 5.93 |
| Completed VAD frames | 1,035 | 955 | 15,914 | 2,556 |
| Group completions | 1,035 | 309 | 15,914 | 706 |
| Fewer notifications for same frame count | 0% | 67.6% | 0% | 72.4% |
| Mean VAD queue wait (ms, includes lifecycle jobs) | 14.82 | 31.53 | 12.35 | 25.45 |
| Session RESOURCE_EXHAUSTED failures | 32 | 32 | 32 | 32 |

**VAD-diagnostics-only comparison:** D1 (batch size 1) and D2 (batch size 4) in the same raw suite enabled only `--vad-diagnostics`, not all diagnostics, and returned to idle with registry cleanup and no log drops. Both bursts completed 7,648 native frames; group notifications fell from 7,648 to 1,966 (74.3% fewer); success was 6/32 and 13/32 respectively. Both soaks had 0/32 successful sessions and 32 RESOURCE_EXHAUSTED session failures, with pre-VAD backlog median 762 ms at reservation failure. All cohorts exceeded the pacing threshold. For the timing comparison, select nonempty diagnostic windows whose listed sessions belong to the measured cohort, exclude each cohort's first/last selected window to reduce boundary mixing, and weight each mean by the window's `completed_frames`. Diagnostics observe resumed waiters, use coarse host timestamps, and may omit frames at the boundaries; the sample counts are not physical execution totals.

| Interior diagnostic windows | D1 control burst | D2 grouped burst | D1 control soak | D2 grouped soak |
| --- | ---: | ---: | ---: | ---: |
| Windows / observed frames | 5 / 5,637 | 6 / 5,718 | 1 / 711 | 3 / 1,929 |
| Mean frame executor/ready queue wait (ms) | 12.29 | 22.19 | 5.01 | 33.70 |
| Mean native execution wall time (ms) | 2.06 | 2.09 | 1.77 | 2.79 |
| Mean native completion-to-coroutine-resumption delay (ms) | 9.27 | 8.81 | 23.53 | 13.76 |

**Interpretation:** C1/C2 processed identical full burst input and completed the same 7,648 VAD frames, with 70.7% fewer executor calls/notifications and nearly identical frame rate under grouping. Successful sessions were 8 versus 4; all other burst utterances failed with DEADLINE_EXCEEDED. The grouped burst used about 4.9% less gateway CPU and had lower mean sampled loop lag in that pair, but B1/B2 had unequal admitted workloads and substantial pacing distortion, and all runs exceeded the pacing threshold. Neither grouping run sustained the soak; in C1/C2 the grouped run failed earlier and queue wait rose. D1/D2 diagnostic burst windows indicate only a small observed reduction in resumption delay and increased queue wait; earlier frames can wait for group completion, and limiting physical submissions changes where waiting occurs. Do not infer a reliable soak stage improvement from one interior control window or isolate GIL versus OS versus loop scheduling from these timings. Reservation-failure snapshots still showed about 762-792 ms median pre-VAD accumulation across the runs. Do not promote the experimental default or infer a general CPU/latency gain from unequal successful/admitted workloads. The notification-reduction mechanism is verified; event-loop/32-client stability is not solved. Keep batch-size-1 control and size-4 candidate for comparing 96 ms ingress independently.

**Reproduction / tracing:** use the existing harness with `--gateway-vad-batch-size 1` or `4`, `--gateway-vad-threads 4`, `--gateway-client-chunk-samples 512`, `--gateway-worker-packet-max-samples 512`, `--concurrency 32 --scenarios burst,soak --soak-seconds 60`, two workers of capacity 16, real etcd and the same model/WAV; see the recorded deployment manifests. With a debugger and two or more simultaneous sessions, break at `_dispatch_ready` and inspect `len(self._ready)`, `self._jobs`, `self._executor_calls` and group length. Break at `_run_group` to see the individual native calls on one executor lane, then in `_submit_group.completed` to see all results published and per-frame permits released before session coroutines resume. Use `vad_job_submitted`/`vad_job_completed` debug logs and the batch-size counter increments for correlation. Do not enable debug/breakpoints in timed performance runs.

**Slice 2 implementation (approved, 2026-12-31):** accept 1,536 samples (96 ms / 3,072 bytes at mono 16 kHz PCM16) as an opt-in nominal `client_chunk_samples` setting. The existing public WebSocket contract already accepts aligned messages up to 3,200 bytes, so the main gateway data path, 512-sample Silero frames and independent worker packet cap do not change. The smoke client and the benchmark program now accept 20/32/96 ms; preserve exact PCM, short segment boundaries, sample-order processing and the existing default 20 ms. The setting describes pacing, not a server-side fixed-length requirement—real clients must select the packet size themselves. The initial comparison holds the worker packet cap at 512 samples, not the existing optional 1,536-sample egress cap.

**Capture-pacing measurement correction:** earlier benchmark programs send a prerecorded packet at the timestamp of its first sample (`chunk_start`); that convention makes a larger packet's later samples available sooner than a live microphone could supply them. The new opt-in `--capture-paced` benchmark mode waits until the final actual sample of each packet would have been collected (`capture_complete`), using the same absolute epoch, source speech annotations and original 20 ms pacing-lag threshold. It applies to measured programs and warm-ups, and `workload.packet_pacing` records the convention. Keep the legacy default for reproducibility of earlier reports; use capture-complete pacing for both sides of the new packet-size comparison. The public smoke client remains a correctness replay, not a capture-latency benchmark. `paced_wall_rtf` starts at first audio write and excludes pre-write acquisition; use annotated onset-to-partial for capture-aware latency.

**Correctness verification:** six focused checks passed, including exact 96 ms PCM and tails, three ordered 32 ms VAD frames with four worker packets including the short tail, configuration/manifest validation, real loopback WebSocket smoke, and simulated-clock send deadlines at start versus end of each actual packet. Full regression passed 432 tests with native model paths and private live etcd enabled (22 dependency deprecation warnings; no reported skips). Ruff and targeted mypy checks passed. No worker protocol, VAD implementation, model, memory ceiling, allocation or default setting changed. Run the capture-complete matched pair as recorded in the evidence below before considering the adaptive worker-packet cap in a separately approved slice.

**Capture-complete comparison (2026-12-31):** [raw ingress suite](../outputs/gateway/ingress96-p0-20261231-012136/), A (32 ms ingress) and B (96 ms ingress), both with batch size 4, four VAD executor threads, 32 ms VAD analysis and egress cap, two 16-slot workers, real etcd 3.5.21, same pinned Silero/Zipformer/ONNX/Sherpa dependencies, Windows/Python 3.11.9, diagnostics off. Both smoke and warm-up checks succeeded; the warm-up is separate from measured cohorts. Requested 60-second soak repeats the same clip nine times; one-client full soak wall duration is ~66.7 s. Source speech annotation, PCM and pauses are identical between packet-size variants. All cohorts returned to idle; private registry entries were removed and no captured logs were dropped. The old chunk-start-paced measurements are not directly comparable to these onset latencies.

| Single-client measured metric | A: 32 ms ingress | B: 96 ms ingress |
| --- | ---: | ---: |
| Burst successful sessions / finals | 1/1 | 1/1 |
| Burst PCM samples | 122,000 | 122,000 |
| Burst WebSocket audio messages | 240 | 81 |
| Burst VAD frames / worker writes | 239 / 202 | 239 / 202 |
| Burst annotated onset-to-partial (one observation, ms) | 750.1 | 812.5 |
| Burst endpoint-to-final (one observation, ms) | 79.0 | 72.5 |
| Soak successful sessions / finals | 1/9 | 1/9 |
| Soak PCM samples | 1,066,000 | 1,066,000 |
| Soak WebSocket audio messages | 2,096 | 705 |
| Soak VAD frames / worker writes | 2,083 / 1,829 | 2,083 / 1,829 |
| Soak first annotated onset-to-partial (one observation, ms) | 761.9 | 820.8 |
| Soak endpoint-to-final P50/P95 (9 finals, ms) | 72.8 / 126.4 | 76.1 / 143.1 |
| Soak gateway CPU seconds | 8.06 | 7.58 |
| Soak sampled gateway peak RSS (MiB) | 116.3 | 113.2 |
| Reference WER on these successful repeated clips | 0% | 0% |

The identical one-client burst and soak inputs prove roughly 66% fewer incoming messages with unchanged Silero frame and worker write counts. First partial was approximately 62.4 ms later in burst and 58.9 ms later in the first soak utterance, consistent with waiting for 96 ms capture rather than 32 ms; this is not a precise causal latency decomposition. The warm-ups separately measured 757.1 ms and 831.8 ms. These are not representative percentile distributions. Both completed all ten measured turns without recognition errors; accuracy is limited to the same reference clip. One-client CPU differences are descriptive, not a general throughput claim.

**32-client matched and reverse-order repeat:** A/B above and C/D fresh grouped deployments in reverse order (96 then 32), same capture-complete convention, group size 4 and worker cap 512. C/D warm-ups succeeded at 810.5/757.8 ms onset-to-partial. All smoke checks, cohort idle cleanup and registry removal succeeded, with no captured log drops. All 32-client cohorts exceeded the 20 ms pacing threshold. The B/C candidate burst cohorts transmitted identical full PCM (3,904,000 samples) with 2,592 messages, versus the nominal full 32 ms program count of 7,680; both 32 ms controls ended early and therefore did not actually send all 7,680 messages.

| 32-client burst metric | A: 32 ms | B: 96 ms | D: 32 ms repeat | C: 96 ms repeat |
| --- | ---: | ---: | ---: | ---: |
| Successful sessions | 0/32 | 2/32 | 0/32 | 8/32 |
| Session RESOURCE_EXHAUSTED failures | 32 | 0 | 32 | 0 |
| Utterance DEADLINE_EXCEEDED failures | 17 | 30 | 14 | 24 |
| Client PCM samples sent | 2,949,632 | 3,904,000 | 1,585,664 | 3,904,000 |
| Actual client audio messages | 5,767 | 2,592 | 3,103 | 2,592 |
| Completed VAD frames | 4,358 | 7,648 | 1,830 | 7,648 |
| VAD group completion notifications | 1,172 | 2,164 | 521 | 2,053 |
| Completed VAD frames/s | 551.6 | 981.8 | 352.5 | 961.9 |
| Worker audio writes | 1,793 | 404 | 707 | 1,616 |
| Mean VAD queue wait (ms; includes lifecycle) | 23.28 | 9.28 | 22.70 | 16.08 |
| Mean sampled event-loop lag (ms) | 20.80 | 14.10 | 18.75 | 8.28 |
| Gateway CPU seconds | 7.53 | 7.69 | 3.45 | 9.50 |
| Gateway sampled peak RSS (MiB) | 115.1 | 114.8 | 114.8 | 113.1 |
| Annotated onset-to-partial P50/P95 (successful only, ms) | n/a | 1,173.2 / 1,173.9 | n/a | 1,151.4 / 1,208.3 |
| Endpoint-to-final P50/P95 (successful only, ms) | n/a | 111.1 / 112.0 | n/a | 346.3 / 518.0 |
| Maximum generator pacing lag (ms) | 28.6 | 30.0 | 37.0 | 69.2 |

| 32-client soak metric | A: 32 ms | B: 96 ms | D: 32 ms repeat | C: 96 ms repeat |
| --- | ---: | ---: | ---: | ---: |
| Successful sessions | 0/32 | 0/32 | 0/32 | 0/32 |
| Session RESOURCE_EXHAUSTED failures | 32 | 32 | 32 | 32 |
| Workload wall duration (s; requested 60 s) | 5.17 | 4.23 | 5.26 | 4.33 |
| Completed VAD frames | 1,733 | 896 | 1,678 | 1,072 |
| Mean VAD queue wait (ms; includes lifecycle) | 28.12 | 28.65 | 28.62 | 19.02 |
| Median pre-VAD unassembled audio at reservation failure (ms) | 762 | 730 | 762 | 698 |

**Decision:** the 96 ms candidate consistently completed the full burst VAD workload and avoided session PCM reservation failures in those bursts, unlike both 32 ms controls. The burst success count improved but remained far below 32; all other 96 ms burst utterances failed with DEADLINE_EXCEEDED. The smaller message count and capture-latency penalty are verified with equal single-client work. However, the unequal admitted work, different worker audio-write counts and pacing distortion prevent attributing the burst CPU/loop/latency differences solely to ingress packet size. The 96 ms soak failed sooner than the corresponding 32 ms control in both pairs; pre-VAD pressure and allocation failures persist. No sustained throughput, general WER, first-partial latency improvement or production-default promotion is justified. The next separately approved experiment holds 96 ms ingress and group size 4 while comparing the existing adaptive 96 ms egress cap against 32 ms; do not intentionally wait for a full worker packet. Preserve 32 ms ingress and size-one VAD control for subsequent selection.

**Reproduce slice 2:** run `tests/run_gateway_benchmark_diagnostic.py` with the same model/VAD/etcd paths and parameters as the slice 1 command, plus `--capture-paced`, `--gateway-vad-batch-size 4`, `--gateway-worker-packet-max-samples 512`, and `--gateway-client-chunk-samples 512` or `1536`. The first pair runs `--concurrency 1,32 --scenarios burst,soak --soak-seconds 60`; repeat with `--concurrency 32` in reverse order. Break at `Measurement.send` to inspect `due_sample` and `len(pcm)` (3,072 bytes for a full 96 ms packet); then `SpeechPipeline.receive_audio`, `AudioPipeline.pop_frame`, and the worker packet pop/write path to verify three ordered 512-sample VAD frames, unchanged 512-sample egress cap and real short-tail handling. For timed tests disable breakpoints and DEBUG/diagnostic logging; correlate the existing gateway frame/write counters and per-session pressure logs with client PCM counts in the JSON report.

**Slice 3 comparison (approved, 2026-12-31):** [raw adaptive-egress suite](../outputs/gateway/egress96-p0-20261231-013301/). No new serving code or configuration-default change was needed: the existing `WorkerAudioBuffer.pop_packet(cap)` uses the smaller of the cap and currently available contiguous VAD-approved audio. The comparison is 512 versus 1,536 samples (32 versus adaptive up to 96 ms), NOT fixed 96 ms packets. With 96 ms ingress, 32 ms VAD frames, one outstanding frame/session, grouped executor size 4, four VAD executor threads, two 16-slot workers, native pinned models, private real etcd 3.5.21, 100/200 ms allocation deadlines and unchanged PCM limits, run A/B at one and 32 clients and repeat C/D at 32 in reverse order (96 then 32). Capture-complete pacing and the same source clip, annotations and pauses are used; diagnostics off. 39 focused forwarding, pipeline and gateway configuration tests passed. The 432-test native/real-etcd regression from slice 2 remains the most recent full regression; no serving code changed since that run. All recorded deployments passed smoke and warm-up, all cohorts returned to idle, registry keys removed, no captured log bytes dropped. Retain generator exit 1 for unsuccessful cohorts as evidence, not a harness crash.

| Single-client metric | A: 32 ms cap | B: adaptive 96 ms cap |
| --- | ---: | ---: |
| Burst successful sessions / finals | 1/1 | 1/1 |
| Burst ingress messages / VAD frames | 81 / 239 | 81 / 239 |
| Burst gRPC audio writes | 202 | 198 |
| Burst annotated onset-to-partial (one observation, ms) | 821.7 | 823.7 |
| Burst endpoint-to-final (one observation, ms) | 69.1 | 51.3 |
| Soak successful sessions / finals | 1/9 | 1/9 |
| Soak ingress messages / VAD frames | 705 / 2,083 | 705 / 2,083 |
| Soak gRPC audio writes | 1,829 | 1,785 |
| Soak worker packets per final (mean) | 203.22 | 198.33 |
| Soak first annotated onset-to-partial (one observation, ms) | 823.6 | 801.8 |
| Soak endpoint-to-final P50/P95 (9 finals, ms) | 66.6 / 79.5 | 72.1 / 90.9 |
| Soak gateway process CPU seconds | 6.02 | 7.91 |
| Soak sampled gateway peak RSS (MiB) | 113.1 | 112.8 |
| Reference WER on successful repeated clip | 0% | 0% |

Both variants received identical PCM (122,000 burst and 1,066,000 soak samples), completed all ten measured turns and the full one-client soak (~66.7 seconds). Worker packet counts are joined from worker `finish_received.expected_chunk_count` to unsuppressed gateway `final` by utterance ID, filtered to measured cohort sessions. They agree with the write histogram for these one-client cohorts. Wait-free coalescing reduces writes by 1.98% in burst and 2.41% in soak, not by two thirds: the writer normally sends each new ready frame promptly, rather than waiting for all three. Warm-up onset values were 830.2/820.4 ms; one latency observation per session is not a representative percentile distribution. CPU and latency varied and some cohorts exceeded 20 ms pacing lag, so no performance gain beyond reduced write count is established.

| 32-client burst metric | A: 32 ms | B: 96 ms | D: 32 ms repeat | C: 96 ms repeat |
| --- | ---: | ---: | ---: | ---: |
| Fully successful sessions | 1/32 | 2/32 | 5/32 | 1/32 |
| Incoming messages | 2,592 | 2,592 | 2,592 | 2,592 |
| Completed VAD frames | 7,648 | 7,648 | 7,648 | 7,648 |
| Completed VAD groups | 2,176 | 2,168 | 2,181 | 2,064 |
| Worker audio write attempts | 202 | 396 | 1,010 | 3,720 |
| Worker packets per completed final (mean) | 202 | 198 | 202 | 192 |
| Utterance DEADLINE_EXCEEDED | 31 | 17 | 27 | 0 |
| Utterance UNAVAILABLE / RESOURCE_EXHAUSTED / INTERNAL | 0/0/0 | 13/0/0 | 0/0/0 | 0/29/2 |
| Mean VAD queue wait (ms) | 7.97 | 9.41 | 10.54 | 14.84 |
| Mean sampled loop lag (ms) | 8.48 | 4.81 | 8.00 | 10.22 |
| Gateway CPU seconds | 6.53 | 7.25 | 8.03 | 9.36 |
| Onset-to-partial P50/P95 (successful only, ms) | 1,185.5 / 1,185.5 | 906.4 / 908.8 | 1,184.8 / 1,201.2 | 956.1 / 956.1 |
| Max generator pacing lag (ms) | 24.6 | 29.9 | 27.4 | 23.3 |

The non-suppressed gateway final counts matched the successful session counts in each burst. All four burst cohorts sent 3,904,000 PCM samples and completed the full VAD workload without session-level retained-PCM reservation failure. Different worker admissions, successful utterance counts and failures make total attempted writes and CPU incomparable as packet-size effects. The write histogram includes failed/cancelled writes. The 96 ms cap's successful finals had fewer packets, but very small and unequal samples; do not generalize their latency. C admitted more work than it successfully finished, so its writes exceed the count for its one completed turn.

| 32-client soak metric | A: 32 ms | B: 96 ms | D: 32 ms repeat | C: 96 ms repeat |
| --- | ---: | ---: | ---: | ---: |
| Fully successful sessions | 0/32 | 0/32 | 0/32 | 0/32 |
| Session RESOURCE_EXHAUSTED | 32 | 32 | 0 | 32 |
| All non-suppressed gateway finals (including failed sessions) / planned 288 | 0 | 3 | 66 | 2 |
| Workload wall seconds (requested 60 s) | 2.11 | 13.32 | 67.51 | 24.10 |
| PCM samples sent | 1,012,736 | 5,722,624 | 34,112,000 | 12,250,112 |
| Completed VAD frames | 881 | 9,699 | 66,656 | 23,077 |
| Worker audio write attempts | 89 | 5,339 | 23,999 | 5,030 |
| Utterance DEADLINE_EXCEEDED | 24 | 1 | 151 | 99 |
| Utterance RESOURCE_EXHAUSTED | 8 | 59 | 59 | 5 |
| Mean VAD queue wait (ms) | 25.56 | 18.95 | 12.95 | 13.57 |
| Mean sampled loop lag (ms) | 68.37 | 29.29 | 13.86 | 19.79 |
| Median pre-VAD unassembled audio at reservation failure (ms) | 730 | 713 | n/a | 679 |
| Max generator pacing lag (ms) | 17.6 | 30.6 | 84.9 | 39.2 |

D ran the planned full nine-cycle input, unlike A/B/C, but all 32 sessions still had utterance errors; D had 59 worker pending-audio buffer limit failure logs across two workers in its deployment. B/C had 28/33 such worker failure logs across their deployments. These are log counts across the deployment, separate from the session/utterance error counts in an individual cohort. Gateway retained-audio reservation failures independently persisted in A/B/C, with substantial unassembled audio already waiting before VAD. The 96 ms cap did not consistently improve 32-client success (2 vs 1 initially, 1 vs 5 on repeat) or sustained throughput; both candidate soaks ended prematurely. Pacing violation and variable admitted work prevent precise causal CPU, P95 or sustainable throughput claims. No successfully completed full 32-client soak, corpus-wide accuracy, 300 ms latency or 10k capacity is demonstrated.

**Decision after all three slices:** retain opt-in VAD grouping, 96 ms ingress and existing adaptive egress capabilities; do not promote them to runtime defaults. Grouping reduces physical executor submissions/completion notifications, 96 ms ingress reduces WebSocket messages while adding capture delay, and adaptive egress modestly reduces worker writes, but they do not independently solve end-to-end scheduling and sustained backlog. Keep 32/32 ms and batch size 1 as the experimental baseline; the grouped/96 ms variants remain available for controlled checks. Review remaining failure evidence with the owner: allocation eligibility/retry amplification, pre-VAD scheduling/backpressure, and independent worker pending-audio accumulation. Select the next narrowly scoped slice only after review and separate approval; do not raise resource ceilings, deadlines or slots to hide failures.

**Reproduce / trace slice 3:** use the slice 2 harness flags with `--capture-paced --gateway-client-chunk-samples 1536 --gateway-vad-batch-size 4 --gateway-worker-packet-max-samples 512` or `1536`. Keep the model/registry/workload/worker flags identical for the pair, then repeat `--concurrency 32` in reverse order. Break at `UtteranceFlow._write` and `WorkerAudioBuffer.pop_packet`, inspect `max_samples`, `buffered_end - next_unsent_sample` and `count` before packet creation, and check that a lone ready 512-sample frame is not held. Inspect `finish_received.expected_chunk_count` for the matching utterance and `asr_gateway_worker_write_seconds_count` for attempted writes. Disable breakpoints/DEBUG logging for timing runs.

**Owner-run commit grouping for the current worktree:** the two implemented slices remain uncommitted and share configuration, harness and test files; slice 3 required no code change. The following stages the combined implementation separately from evidence and documentation (do not execute automatically):

```powershell
git add services/gateway/config.example.yaml `
  services/gateway/src/asr_gateway/application/vad_coordinator.py `
  services/gateway/src/asr_gateway/config.py `
  services/gateway/src/asr_gateway/metrics.py `
  services/gateway/src/asr_gateway/runtime.py `
  services/gateway/src/asr_gateway/smoke.py `
  tests/run_gateway_benchmark_diagnostic.py `
  tests/test_gateway_benchmark.py tests/test_gateway_config.py `
  tests/test_gateway_network.py tests/test_gateway_speech_pipeline.py `
  tests/test_gateway_vad_coordinator.py tools/benchmark_gateway.py `
  tools/check_gateway_vad.py tools/gateway_benchmark/clients.py `
  tools/gateway_benchmark/workload.py
git commit -m "perf(gateway): add grouped VAD dispatch and experimental 96ms ingress"

git add AGENTS.md docs/SCALING_OPTIMIZATION_PLAN.md `
  docs/TOKEN_EMISSION_LATENCY_PLAN.md docs/adr/0003-measurement-led-scaling-optimization.md `
  outputs/gateway/vad-batching-p0-20261231-003722/ `
  outputs/gateway/ingress96-p0-20261231-012136/ `
  outputs/gateway/egress96-p0-20261231-013301/
git commit -m "docs(gateway): record VAD grouping and capture-paced packet comparisons"
```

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

Implementation completed with 48 final fake-clock allocator/manager tests passing and a passing focused diagnostic rerun. Complete regression was blocked by the execution environment's telemetry security review. The [December 28 comparison](../outputs/gateway/allocation-deadline-fix-20261228-232321/) recorded burst/soak success of 23/32 and 0/32 (diagnostics off), and 4/32 and 0/32 (allocation-only). The latter trace recorded 24 early timer wakes rearmed and no premature decisions among 80 pending-attempt timeout records; 2 timely validated handoffs succeeded despite late parent resumption. These observations support deadline correctness, not sustained workload acceptance or a causal throughput regression claim; offered/admitted workloads differed. See [verification record](ALLOCATION_DEADLINE_IMPLEMENTATION_PLAN.md#9-implementation-and-verification-record). For the new P0, hold allocation behavior fixed while testing grouped VAD scheduling and transport packetization.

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

- Active scaling milestone: stable repeatable 32-client burst and sustained workloads, valid audio, no unexpected session/utterance failures, no growing stage backlog, all resource ownership returned to baseline. Silence-only and direct-path comparisons distinguish stages; use varied/staggered workloads and valid utterance durations.
- Measure throughput/streams per CPU core, audio seconds per wall second, P50/P95/P99 client-observed latency, WER and transcript correctness, stage queue age, CPU/RSS, effective batch sizes, failure/outcome counts and recovery. Keep workload, model/version/hash, hardware, process placement, pacing, diagnostics, registry type, config and cleanup with each result. Measure cost per audio hour if deployment cost data exists.
- Run unit, async cancellation/ownership, native integration and real-etcd regression checks with the prescribed model paths and endpoint. Profile only where useful; do not treat sampling or diagnostic wall times as exact CPU attribution.
- Benchmark in focused comparison suites, preserve raw evidence and report failures. Phase 1A-1C, allocation diagnosis and deadline-fix comparisons are recorded; sustained-load acceptance remains unmet. The 32/32 candidate is the experimental baseline. The active P0 comparison sequence above is complete; review the outstanding allocation, gateway backlog and worker pending-audio issues with the owner before selecting the next slice. Model/token-emission changes remain deferred. Subsequent code slices and thresholds remain pending owner review; do not automatically commit or modify serving code based on documentation alone.
