# One-worker concurrency baseline

Measurements recorded 2026-12-07 for the current native gateway and worker architecture. Retain these results as the comparison point for subsequent concurrency experiments and optimizations.

For the later December 18/23 results and reviewed bottleneck findings, see the [scaling optimization plan](SCALING_OPTIMIZATION_PLAN.md). The original observations below are preserved as historical evidence.

## Configuration

Each experiment uses one worker with capacity equal to the tested concurrency, respectively 1, 2 and 4. Direct gRPC and full gateway WebSocket paths run sequentially. Each path has one warm-up session followed by one measured burst. Real etcd, Silero and Sherpa run in separate owned service processes.

Every client streams the same 6.625-second `0.wav` in at most 20 ms chunks, with 250 ms leading and 750 ms trailing silence. Program duration is 7.625 seconds. Independent speech onset/end annotations are 0.38/6.15 seconds. Annotation provenance is in [the live review](GATEWAY_E2E.md).

The worker uses one dedicated native executor, one native compute thread, a maximum decode batch of four and zero intentional batching delay. Capacity is an experimental admission setting. Exact configuration, versions, artifact hashes and hardware are retained in each result directory.

## Recognition and latency

First partial measures scheduled source speech onset to client receipt. All latencies below are milliseconds. Endpoint-to-final begins when the client receives the gateway speech-ended event, after VAD endpoint detection.

| Clients | Path | Successful | First partial P50 | First partial P95 | Endpoint-to-final P50 | WER | Paced wall RTF P50 |
|---|---|---|---:|---:|---:|---:|---:|
| 1 | Direct | 1/1 | 2020.0 | 2020.0 | Unavailable | 22.22% | 1.005 |
| 1 | Gateway | 1/1 | 1264.8 | 1264.8 | 30.1 | 16.67% | 1.002 |
| 2 | Direct | 2/2 | 2009.7 | 2015.7 | Unavailable | 22.22% | 1.007 |
| 2 | Gateway | 2/2 | 1277.1 | 1282.9 | 65.1 | 16.67% | 1.001 |
| 4 | Direct | 4/4 | 2043.1 | 2052.5 | Unavailable | 22.22% | 1.011 |
| 4 | Gateway | 4/4 | 1283.1 | 1293.9 | 92.5 | 16.67% | 1.000 |

The direct path records its own Finish-to-final timing in the raw reports. Paced wall RTF includes waiting for streamed audio and transmitted silence. Stage timers overlap and use different start points. Their averages cannot be added to derive end-to-end latency. VAD segmentation changes recognition context between paths.

## Decode and process resources

CPU values are cohort-average process usage, where 100% equals one logical CPU worth of execution. RAM values are sampled peak working sets in MiB. Individual peaks can occur at different times. etcd, the generator and OS overhead are additional.

| Clients | Path | Effective batch size | Decode mean, ms/call | Worker CPU | Worker RAM | Gateway CPU | Gateway RAM |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Direct | 1.000 | 14.44 | 11.8% | 195.1 | Unobserved | Unobserved |
| 1 | Gateway | 1.000 | 14.14 | 6.1% | 195.1 | 2.8% | 104.3 |
| 2 | Direct | 1.000 | 15.94 | 23.0% | 196.2 | Unobserved | Unobserved |
| 2 | Gateway | 1.024 | 15.17 | 16.4% | 199.6 | 14.4% | 104.7 |
| 4 | Direct | 2.000 | 21.24 | 30.9% | 206.9 | Unobserved | Unobserved |
| 4 | Gateway | 1.500 | 17.59 | 26.3% | 209.5 | 19.6% | 104.9 |

In the four-client gateway experiment both processes contribute to serving the same clients. Their approximate combined average is 45.9% of one logical CPU. Adding their individual RAM peaks gives 314.4 MiB, which is an approximate sum of peaks.

## Outcomes and limits

All measured sessions succeeded and every cohort returned to its idle cleanup baseline. Through the gateway, first-partial P50 rose by 18.3 ms from one to four clients. Endpoint-to-final P50 rose from 30.1 ms to 92.5 ms. Effective batching increased while WER stayed constant on this reference clip.

These are short single-clip cohorts with only 1/2/4 first-partial samples. Their P95 values have limited statistical support. Sustainable capacity, long-duration reliability and a 10k-user deployment remain unmeasured. The candidate 300 ms first-partial target remains unmet. Generator pacing warnings and detailed queue observations are preserved in the raw files.

## Longer four-client run and eight-client burst

These subsequent measurements use the same clip and model settings. The longer run repeats the clip nine times per connection, totaling 66.625 seconds. The eight-client experiment is a short burst with worker capacity eight and maximum decode batch four.

| Run | Path | Successful | First partial P50, ms | First partial P95, ms | Endpoint-to-final P95, ms | WER | Paced wall RTF P50 | Effective batch |
|---|---|---|---:|---:|---:|---:|---:|---:|
| sustained-4clients-1worker | gateway | 4/4 | 1277.1 | 1288.1 | 139.9 | 16.67% | 1.000 | 1.542 |
| baseline-8clients-1worker | direct | 8/8 | 2044.2 | 2058.4 | Unavailable | 22.22% | 1.019 | 2.941 |
| baseline-8clients-1worker | gateway | 8/8 | 1305.4 | 1334.6 | 167.0 | 16.67% | 1.001 | 2.710 |

| Run | Path | Worker CPU | Worker RAM, MiB | Gateway CPU | Gateway RAM, MiB | Chunks over 20 ms late | Maximum lateness, ms |
|---|---|---:|---:|---:|---:|---:|---:|
| sustained-4clients-1worker | gateway | 26.2% | 210.0 | 21.3% | 106.6 | 205 | 29.0 |
| baseline-8clients-1worker | direct | 49.2% | 217.1 | Unobserved | Unobserved | 122 | 211.7 |
| baseline-8clients-1worker | gateway | 50.3% | 216.3 | 42.0% | 106.1 | 50 | 28.0 |

All measured sessions succeeded and cleanup reached idle baseline. The longer gateway run produced 36 finals. Eight-client gateway worker and gateway CPU averaged about 50.3% and 42.0% respectively, totaling approximately 92.3% on the one-logical-CPU scale. Memory values remain separate sampled process peaks.

These experiments expand concurrency coverage using the same recording. Broader input coverage across speakers, recording durations, pauses and acoustic conditions is still needed. First-partial timing remains one measurement per connection. Late sends remain visible because they distort the offered load.

- [sustained-4clients-1worker](../outputs/gateway/sustained-4clients-1worker/default.json). Result JSON SHA-256 is 4a69208362f4a6bd8d496490a5f88c8b4bda3080f0d29c5b62b2088daed80e0a.
- [baseline-8clients-1worker](../outputs/gateway/baseline-8clients-1worker/default.json). Result JSON SHA-256 is e5a383a6d835d9d23a42e10b11e19a1cd040d9dcbead5918543d3cfc0f5a2389.

## Eight-client repeated input and second recording

Recorded 2026-12-07 with one worker, capacity eight, real etcd and the full gateway path. The repeated-input run uses 0.wav for nine cycles per connection. The second-recording burst uses 1.wav with speech boundaries 0.31 and 16.715 seconds. Both have one warm-up and eight measured connections.

| Run | Successful | Audio seconds/client | Finals | First partial P50/P95, ms | Endpoint-to-final P95, ms | WER | Paced wall RTF P50 | Effective batch |
|---|---|---:|---:|---|---:|---:|---:|---:|
| sustained-8clients-1worker | 8/8 | 66.625 | 72 | 1301.2 / 1331.2 | 243.3 | 16.67% | 1.000 | 2.69 |
| baseline-8clients-clip1 | 8/8 | 17.715 | 8 | 988.1 / 1017.3 | 155.0 | 4.17% | 1.000 | 2.59 |

| Run | Worker CPU | Gateway CPU | Combined CPU | Worker RAM, MiB | Gateway RAM, MiB | Chunks over 20 ms late | Maximum lateness, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| sustained-8clients-1worker | 47.3% | 45.1% | 92.4% | 218.1 | 108.3 | 314 | 30.8 |
| baseline-8clients-clip1 | 45.9% | 38.0% | 83.8% | 217.3 | 106.2 | 131 | 28.8 |

CPU uses the one-logical-CPU scale and excludes etcd, generator and OS overhead. Memory values are individual sampled process peaks.

| Run | Sampled queue/buffer metric | Peak | Last |
|---|---|---:|---:|
| sustained-8clients-1worker | worker_0:asr_worker_pending_audio_bytes | 20096 | 0 |
| sustained-8clients-1worker | worker_0:asr_worker_ready_queue_depth | 3 | 0 |
| sustained-8clients-1worker | gateway:asr_gateway_audio_pending_bytes | 64128 | 0 |
| sustained-8clients-1worker | gateway:asr_gateway_vad_queue_jobs | 6 | 0 |
| baseline-8clients-clip1 | worker_0:asr_worker_pending_audio_bytes | 12800 | 0 |
| baseline-8clients-clip1 | worker_0:asr_worker_ready_queue_depth | 3 | 0 |
| baseline-8clients-clip1 | gateway:asr_gateway_audio_pending_bytes | 61440 | 0 |
| baseline-8clients-clip1 | gateway:asr_gateway_vad_queue_jobs | 8 | 0 |

Both experiments completed without session or utterance failures and returned to idle cleanup. The longer run produced 72 finals. First-partial latency remained similar to the short eight-client burst, but endpoint-to-final P95 increased to 243.3 ms, compared with 167.0 ms in the short burst. Investigate finalization and simultaneous endpoints in further measurements.

The second recording produced lower WER and first-partial latency on this run. Different recordings require separate accuracy and latency comparisons. All eight clients replay the same clip within each experiment. This extends coverage to two source recordings while a mixed-speaker/input workload remains untested. First-partial measurements still cover only the first partial per connection. Sampled queues returned to zero; a brief full-window slope does not establish sustainable capacity.

- [sustained-8clients-1worker](../outputs/gateway/sustained-8clients-1worker/default.json). JSON SHA-256 is eecc07d99ff0d1441b480c49e7241743d1d616ee664084829891532f2ef05f7e.
- [baseline-8clients-clip1](../outputs/gateway/baseline-8clients-clip1/default.json). JSON SHA-256 is 6fba201bb37f21e1a1af0c8b911b044e1005497b8d1106bdc775cd893c320ffb.

## Sixteen-client burst

Recorded 2026-12-07 with one worker, capacity sixteen and maximum decode batch four. All sixteen clients replay 0.wav once through the gateway with the same independent speech boundaries and one warm-up session.

| Measurement | Result |
|---|---:|
| Successful sessions | 16/16 |
| First-partial P50 / P95 | 1334.2 / 1396.0 ms |
| Endpoint-to-final P95 | 304.2 ms |
| WER | 16.67% |
| Paced wall RTF P50 | 1.002 |
| Effective batch size | 3.20 |
| Mean decode execution | 27.56 ms/call |
| Mean worker ready-queue wait | 42.30 ms |
| Worker / gateway average CPU, one-logical-CPU scale | 69.3% / 61.4% |
| Combined average CPU, same scale | 130.8% |
| Worker / gateway peak sampled RAM | 226.5 / 107.5 MiB |
| Chunks sent over 20 ms late | 101 |
| Maximum send lateness | 30.1 ms |
| Session and utterance failures | Zero |
| Cleanup baseline | Passed |

Sampled worker ready-queue depth peaked at ten, pending worker PCM at 45,568 bytes, retained gateway PCM at 130,944 bytes and VAD queue depth at sixteen. Each returned to zero. Greater batching and increased queue wait warrant a longer sixteen-client run before inferring sustainable capacity. Combined CPU is about 1.31 logical CPUs worth of average execution. It excludes etcd, the generator and OS overhead.

First-partial observations cover the first partial per connection and latency tails remain based on sixteen samples. Memory values are individual process peaks. Raw outcomes, timings, pacing warnings, settings and queue samples are retained in [the sixteen-client result](../outputs/gateway/baseline-16clients-1worker/default.json).

## Sustained sixteen-client comparison across one and two workers

Recorded 2026-12-07 with sixteen gateway connections, nine repetitions of 0.wav per connection and 66.625 seconds of input. Both deployments have total admission capacity sixteen. The first uses one worker at capacity sixteen. The second uses two workers at capacity eight each. Maximum batch size remains four per worker.

| Measurement | One worker | Two workers |
|---|---:|---:|
| Fully successful sessions | 0/16 | 16/16 |
| Actual final transcripts in session rows | 113/144 attempted utterances | 144/144 attempted utterances |
| Utterance errors | 15 RESOURCE_EXHAUSTED, 16 UNAVAILABLE | Zero |
| First-partial P50 / P95 among fully successful sessions | Unavailable | 1343.5 / 1367.5 ms |
| Endpoint-to-final P95 among fully successful sessions | Unavailable | 333.5 ms |
| WER among fully successful sessions | Unavailable | 16.67% |
| Paced wall RTF P50 among fully successful sessions | Unavailable | 1.000 |
| Combined process CPU, one-logical-CPU scale | 155.2% | 174.2% |
| Sum of process RAM peaks | 340.5 MiB | 544.6 MiB |
| Effective batch size by worker | 3.182 | 2.649 / 2.640 |
| Mean ready-queue wait by worker | 45.86 ms | 14.12 / 14.00 ms |
| Mean decode execution by worker | 33.48 ms | 29.53 / 29.39 ms |
| Generator chunks over 20 ms late | 795 | 798 |
| Maximum generator lateness | 30.6 ms | 30.0 ms |
| Cleanup baseline | Passed | Passed |

The report status completed means the requested workload ran to completion. Its one-worker exit code is one because measured sessions contained errors. Every connection had at least one failed utterance, so zero sessions qualified for the successful-session summary. The session rows nevertheless preserve 113 final transcripts. The summary successful_final_transcripts field is zero because it counts finals only from fully successful sessions. Successful-session WER and latency fields are absent for the same reason.

The gateway counted 144 speech starts in each experiment. In the failing run, 128 allocation attempts were accepted and fifteen accepted RPCs ended RESOURCE_EXHAUSTED. Another sixteen utterances ended UNAVAILABLE without corresponding allocation attempts. This places the resource errors after acceptance. Aggregate evidence supports investigating buffered audio and eligibility during subsequent speech onsets. Error messages and per-attempt runtime traces are needed to establish the exact causes.

Pending worker audio peaked at 458,112 aggregate bytes in the one-worker run. In the two-worker run, the individual peaks were 26,240 and 18,560 bytes. Those two peaks may occur at different times. All sampled buffers and queues returned to zero. The one-worker outcome demonstrates that success in the earlier short burst did not establish successful repeated operation under this workload.

The second worker adds an independent recognizer and inference executor. In this paired setup it completed all utterances with less average per-worker queue waiting, at higher CPU and memory cost. These are sequential experiments on one machine using one repeatedly synchronized source clip. They do not establish a universal per-worker capacity or isolate a causal performance effect from run-to-run variation.

- [Original failed sustained-16clients-1worker run](../outputs/gateway/sustained-16clients-1worker-failed/default.json). JSON SHA-256 is 7c9e5c380a84479e4f0e47b3df83412062618da3651116aa313d1af7332d0387.
- [sustained-16clients-2workers](../outputs/gateway/sustained-16clients-2workers/default.json). JSON SHA-256 is a9f0839699bbea1f672009895b9235888684fd15373d75d7c7f4547a5b111ff8.

## Successful repeat of sustained sixteen-client run

The one-worker experiment was rerun on 2026-12-07 with the same workload settings. It completed 16/16 sessions and all 144 utterances, with cleanup passing. The primary result directory now contains this successful repeat. The previous failed report and its companion files were preserved byte-for-byte from Git in the -failed archive linked above. Embedded paths in those archived reports describe the original run location.

| Measurement | Successful repeat |
|---|---:|
| First partial P50 / P95 | 1312.1 / 1375.6 ms |
| Endpoint-to-final P95 | 625.8 ms |
| WER | 16.67% |
| Paced wall RTF P50 | 1.000 |
| Worker / gateway CPU | 95.1% / 77.7% |
| Worker / gateway sampled peak RAM | 228.0 / 109.7 MiB |
| Mean worker ready-queue wait | 49.22 ms |
| Chunks over 20 ms late | 599 |
| Maximum send lateness | 29.7 ms |

A successful repeat does not erase the earlier failure. The repeat had higher average server CPU usage and longer final latency than the earlier two-worker run. Detailed correlated logs and controlled repetitions are still needed to establish what caused the variation.

[Successful repeat raw result](../outputs/gateway/sustained-16clients-1worker/default.json). SHA-256 is 7f826cd3b1860589a93080a7d89be6f5f57b9c4c15b541c1505da3d2bbcc0851.

## Sixty-four-client burst failure inspection

Both 64-client gateway experiments completed their planned cohort with zero successful sessions and generator exit code one. Each used gateway session and VAD job limits of 64. Total worker capacity was 64 in both deployments. Other gateway defaults remained in force, including 100 ms acceptance, 200 ms allocation, 32,000 retained raw bytes per session and 1,024,000 aggregate raw bytes.

| Evidence | One worker | Two workers |
|---|---:|---:|
| Sessions initialized | 64 | 64 |
| Successful sessions / finals | 0 / 0 | 0 / 0 |
| Successful gateway allocation handoffs | 0 | 1 |
| Allocation attempts | 60 | 65 |
| Recorded allocation attempt timeouts | 43 | 57 |
| Client utterance errors | 60 DEADLINE_EXCEEDED, 4 UNAVAILABLE | 63 DEADLINE_EXCEEDED, 1 RESOURCE_EXHAUSTED |
| Final session error in every row | RESOURCE_EXHAUSTED, speech pipeline capacity exceeded | RESOURCE_EXHAUSTED, speech pipeline capacity exceeded |
| Native decode batches during measured cohort | 0 | 1 |
| Sampled peak gateway retained PCM | 979,840 bytes | 927,360 bytes |
| Aggregate raw PCM ceiling | 1,024,000 bytes | 1,024,000 bytes |
| Cleanup baseline | Passed | Passed |

The measured failure boundary is chiefly gateway allocation and session pipeline overload. All clients initialized, so the 64-session ceiling admitted them. Most allocation handshakes did not meet the current budgets. Worker selection removes a cached status following an allocation failure until a fresh status succeeds, which can explain subsequent UNAVAILABLE outcomes. The exact per-request order requires retained logs.

Worker decode activity was absent or minimal. These runs do not establish the sustained native decode capacity of one or two workers. Buffer peaks near the aggregate ceiling are sampled observations and cannot identify the exact exception site. Session capacity errors originate from GatewayOverloaded, with PCM budget and VAD job-limit checks as possible sources in the pipeline. The safe public message hides the internal exception detail.

Only client error codes and the final session message survive in the current report. The harness consumes child logs into a bounded in-memory tail and does not persist the complete exception traces. Thus the timeout boundary is supported, while the exact fatal VAD-versus-PCM overload and the cause of slow acceptance remain unresolved. Preserve gateway/worker logs and per-attempt timing before rerunning or changing deadlines and budgets. Increasing only worker count did not remove the shared gateway failure in these experiments.

- [baseline-64clients-1worker](../outputs/gateway/baseline-64clients-1worker/default.json). JSON SHA-256 is dfc0ea7460c075abd717f55d842362ea476d4db82879564c81b4ed30b4ac3185.
- [baseline-64clients-2workers](../outputs/gateway/baseline-64clients-2workers/default.json). JSON SHA-256 is 0ed23c44e6cb81f43c4e2a434621eeeb6dd3bd2c7de1b25bc08a05551b43b49c.

## Retained-log diagnosis of the sixty-four-client failures

Both manually repeated trace runs failed all 64 sessions with zero finals. Four log-retention tests passed in the user's terminal. Every child log reports zero dropped bytes. This diagnosis uses the full retained files, beyond the first twelve timeout events printed in the terminal.

### Confirmed failure chain

1. All 64 client sessions initialize and enter a concentrated allocation burst under the existing 100 ms acceptance and 200 ms total allocation budgets.
2. In the one-worker run, only 45 matching utterances reach the worker. Their median worker receive-to-accept log interval is 3.34 ms, while median gateway attempt-to-worker acceptance log interval is 144.36 ms. Request dispatch/delivery/scheduling before worker receipt contributes materially to the failed handshake.
3. In the two-worker run, all 64 matching utterances reach workers and record native-ready acceptance. Median worker receive-to-accept interval is 1.89 ms. Every matching acceptance log occurs within 84.77 ms of its initial gateway attempt. Nevertheless, the gateway rejects many as arriving after its attempt deadline. The acceptance log precedes actual gRPC emit completion, so the remaining interval combines worker response-send scheduling, transport, gateway receive processing and application scheduling. The current instrumentation cannot isolate those contributions.
4. The first failed attempt removes that endpoint's eligibility sample until a new status poll succeeds. Additional attempts and cancellations compete with ongoing client input and VAD.
5. Gateway input buffering reaches its aggregate PCM budget. Every session ultimately fails with RESOURCE_EXHAUSTED. Cleanup returns ownership to baseline.

### Concrete two-worker timing example

For utterance bd680561f5524899b73b35dcef799d1e, relative to its initial gateway attempt, worker receipt was about 29.61 ms and the acceptance log was at 30.47 ms. The gateway logs late-acceptance rejection at 102.48 ms. This demonstrates a large interval beyond native stream preparation, but does not measure the exact moment the acceptance bytes reached the gateway.

### Exact fatal resource

The first one-worker audio-capacity warning records 15,360 retained bytes in that session, 1,024,000 aggregate bytes, a 640-byte reservation request, a 32,000-byte session limit and a 1,024,000-byte aggregate limit. The corresponding two-worker warning records 16,000 session bytes, the same full aggregate budget and a 640-byte request. The traceback originates in AudioAccount._create called by SpeechPipeline.receive_audio. Both the first reservation and its retry fail.

There are zero vad_capacity_exhausted events in either log. VAD work is nevertheless delayed. Mean VAD queue waits are 31.37 ms with one worker and 13.29 ms with two, against mean native VAD execution times of 1.25 ms and 0.72 ms respectively. Gateway event-loop lag has coarse histogram P95 upper bounds of 300 ms and 500 ms. Those are bucket bounds over short diagnostic windows, rather than exact per-request delays.

At 64 sessions, the aggregate budget averages 16,000 bytes per session, equivalent to half a second of PCM at 32,000 bytes/second. This retained budget covers pre-roll, unprocessed audio and relevant in-flight storage. Increasing sessions and VAD job slots alone did not increase the aggregate budget or eliminate event-loop work.

### Interpretation and remaining uncertainty

The demonstrated bottleneck is burst-time handshake progress followed by exhaustion of a shared gateway audio budget. Native stream creation itself was brief for the accepted worker-side requests. No meaningful inference throughput limit can be inferred from near-zero decoding in these failed trace runs.

Complete logs establish the failure boundary and ordering. They do not establish whether worker gRPC sending, gateway callback scheduling, VAD pressure, logging I/O, GIL contention or some combination dominates the acceptance round trip. Diagnostic file logging adds overhead. The single-worker and two-worker native acceptance counts above describe worker-side logs; they are distinct from successful gateway handoff counts.

A useful controlled next comparison is the same 64-client configuration with staggered starts and the same budgets, followed by targeted timing/profiling of the handshake if necessary. A larger buffer or deadline can be a separately recorded diagnostic experiment, but success under such overrides would not by itself establish a serving optimization.

Raw sources are the gateway and worker logs under [one-worker trace output](../outputs/gateway/trace-64clients-1worker/default.json) and [two-worker trace output](../outputs/gateway/trace-64clients-2workers/default.json). Companion diagnostic summaries record log completeness.

## Saved source results

- [One client, capacity one](../outputs/gateway/baseline-1client-1worker/default.json).
- [Two clients, capacity two](../outputs/gateway/baseline-2clients-1worker/default.json).
- [Four clients, capacity four](../outputs/gateway/baseline-4clients-1worker/default.json).

Each directory also contains deployment settings, gateway configuration, smoke output and the shutdown summary. Preserve those alongside `default.json`. Measurement definitions are in [GATEWAY_BENCHMARK.md](GATEWAY_BENCHMARK.md).
