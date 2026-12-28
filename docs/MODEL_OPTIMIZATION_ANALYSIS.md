# Model optimization analysis and serving latency investigation

Session: 7 December 2026 evening through 8 December 2026 after midnight, IST.
Written: 8 December 2026. This report records the discussion, measured results,
decisions and open questions. Historical measurements remain historical; changing
the current code does not change the configuration used for an earlier report.

## Current decision

Use the following as the provisional configuration:

| Setting | Selected value |
|---|---|
| Model family | sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 |
| Encoder | encoder-epoch-99-avg-1.int8.onnx |
| Decoder | decoder-epoch-99-avg-1.onnx, FP32 |
| Joiner | joiner-epoch-99-avg-1.onnx, FP32 |
| Execution provider | CPU |
| Native compute threads | 2 |
| Decoding | greedy_search |
| Input | Mono, 16 kHz, PCM16 |
| Network/input chunk baseline | 20 ms |

Both the standalone baseline script and worker now select the INT8 encoder.
The standalone script accepts `--precision fp32` to compare FP32 again. The
worker currently selects its filenames in `MODEL_FILES`; it has no equivalent
precision CLI switch. Decoder INT8 was evaluated and removed from the current
baseline options after inconsistent results. Historical decoder reports remain.

No 300 ms or 100 ms live first-partial target has been demonstrated. No broad
accuracy claim or production capacity claim follows from these experiments.

## Scope and measurement definitions

The immediate priorities are first partial, WER and RTF. The owner chose to focus
on standalone model processing first and return to gateway/worker optimization
afterward. Benchmarks were run manually by the owner; report inspection and
static code checks were performed by the assistant.

| Metric | Definition and interpretation |
|---|---|
| Unpaced processing time | Elapsed wall time for the baseline feeding/recognition loop and finalization, supplying prerecorded audio as fast as possible |
| Processing RTF | Unpaced elapsed time divided by source audio duration; lower is better |
| Paced wall RTF | End-to-end elapsed time divided by offered audio duration, including deliberate real-time pacing; normally near 1 when keeping up |
| First partial from file start | First non-empty transcript time minus baseline audio timer start |
| Annotated onset to partial | First client-visible non-empty partial minus the annotated speech-onset time on the client's delivery timeline |
| Mean decode execution | Mean duration per worker decode-batch observation; not total processing time or end-to-end latency |
| WER | Word edit distance divided by reference word count; current baseline uppercases and splits on whitespace |

Baseline timing excludes model loading and native stream creation. It includes
WAV reads in the loop, NumPy conversion, feeding, readiness/result calls, decoding,
partial console printing and finalization. It is not isolated model-kernel time
or CPU time. Finalization feeds 660 ms of synthetic zero padding and marks input
finished. The denominator is the original recording duration, excluding padding.

The paced baseline feeds its first chunk immediately, giving it up to a 20 ms
head start relative to waiting for a complete first chunk. Early tests used fresh
processes without an explicit inference warm-up. Three-run samples are small.

## Bare-Sherpa initial measurements

Source `0.wav` is 6.625 seconds. Existing independent speech-onset annotation:
0.38 seconds from WAV start.

| Measurement, FP32 / one native thread | Result |
|---|---:|
| Paced first partial from file start | 2335.6 ms |
| Approximate first partial from annotated onset | 1955.6 ms |
| Initial unpaced first partial | 97.4 ms |
| Initial unpaced full-recording processing time | 329.0 ms |
| Initial unpaced processing RTF | 0.0497 |
| WER | 22.22% |

The 97.4 ms result is not a sub-100 ms live first partial. Prerecorded audio was
supplied faster than real time; substantially more than 100 ms of source audio
could already have been supplied before that output. The exact fed sample count
at first text was not recorded.

The 329 ms figure was one fast run, not a fixed model cost. Repeating produced
409.9, 429.3 and 398.6 ms, averaging 412.6 ms with RTF approximately 0.0623.

Evidence:
[paced](../outputs/baseline/partial-investigation-paced.json),
[unpaced](../outputs/baseline/partial-investigation-unpaced.json),
[repeat 1](../outputs/baseline/verify-unpaced-1.json),
[repeat 2](../outputs/baseline/verify-unpaced-2.json),
[repeat 3](../outputs/baseline/verify-unpaced-3.json).

## Native CPU thread experiment

Same `0.wav`, FP32 weights and unpaced baseline:

| Threads | Individual processing times, ms | Mean, ms | Mean RTF | WER |
|---|---|---:|---:|---:|
| 1 | 409.9, 429.3, 398.6 | 412.6 | 0.0623 | 22.22% |
| 2 | 316.2, 295.3, 323.7 | 311.7 | 0.0471 | 22.22% |
| 4 | 362.1, 387.6, 327.3 | 359.0 | 0.0542 | 22.22% |
| 6, owner-pasted results only | 742.0, 537.0, 542.4 | 607.1 | 0.0917 | 22.22% |

Two threads reduced processing time about 24.5% relative to the original
three-run average. Four threads were slower than two in this experiment.

Evidence caveat: at report creation, `verify-6threads-1/2/3.json` actually record
`num_threads: 2`, with processing times 342.0, 295.0 and 314.5 ms. Those files do
not verify the pasted six-thread table. They may have been overwritten or may
come from another run. Preserve this discrepancy; do not label them verified
six-thread evidence. Earlier reports also lack an explicit precision field;
their FP32 identity follows from the code and experiment sequence at that time.

Two-thread evidence starts at
[verify-2threads-1.json](../outputs/baseline/verify-2threads-1.json);
four-thread evidence starts at
[verify-4threads-1.json](../outputs/baseline/verify-4threads-1.json).

Possible explanations for slowdown with extra threads include synchronization,
small operations, memory/cache contention, multiple native thread pools and
laptop power/temperature/background activity. These were not profiled. Increasing
thread count does not guarantee speedup, and the setting does not describe the
total OS thread count of the process.

The stated Ryzen 5 5600H has six physical cores and twelve logical processors.
The OS can manage more than twelve software threads by time slicing; at most
twelve software threads execute on the logical processors at a given instant.
Logical processors share physical-core resources. A CIM query to independently
verify the installed processor was denied, so hardware identity here comes from
the owner. Two native compute threads do not mean two inference executors:
executor ownership remains single-threaded while native math may parallelize.

### Paced check after changing threads

| FP32 setting | First partial from file start | Approx. from speech onset | Finalization |
|---|---:|---:|---:|
| One thread | 2335.6 ms | 1955.6 ms | 28.4 ms |
| Two threads | 2340.2 ms | 1960.2 ms | 93.5 ms |

Text and WER were unchanged. These single paced runs establish neither a
meaningful first-partial improvement nor a reliable finalization regression.
They suggest faster full-recording computation alone does not resolve the wait
for first text. Evidence:
[two-thread paced report](../outputs/baseline/partial-investigation-paced-2threads.json).

## INT8 encoder experiment

Only encoder precision changed; decoder and joiner stayed FP32 and native threads
stayed at two. Initial INT8 times were 254.1, 316.2 and 264.1 ms: mean 278.1 ms,
RTF about 0.0420, WER 22.22%. Comparing these with an older FP32 group suggested
10.8% improvement, but the subsequent paired comparisons are stronger evidence.

### Same-experiment FP32 versus INT8 encoder

Three runs per mode and clip, alternating mode order on the second repetition:

| Clip | FP32 mean, ms | INT8 encoder mean, ms | Reduction | FP32 / INT8 RTF | WER, both |
|---|---:|---:|---:|---|---:|
| 0.wav | 368.9 | 268.0 | 27.4% | 0.0557 / 0.0404 | 22.22% |
| 1.wav | 822.9 | 628.5 | 23.6% | 0.0492 / 0.0376 | 4.17% |

Evidence: [precision comparison reports](../outputs/baseline/precision-compare-20261207-232340/).

The wildcard also selected `8k.wav`, which is mono PCM16 at 8 kHz and was correctly
rejected by the 16 kHz baseline. The twelve reports for `0.wav` and `1.wav` were
already complete. Future comparisons explicitly select those two files.

Equal final WER does not establish identical partials, preserved stability or
general accuracy across speakers, noise and accents. For example, whitespace
WER counts DISHONORED versus DISHONOURED as a substitution. Do not compare these
scores directly with provider scores using different normalization/datasets.

## INT8 decoder experiment and rejection

Both modes used INT8 encoder, two threads and FP32 joiner:

| Clip | FP32 decoder mean, ms | INT8 decoder mean, ms | Effect | WER, both |
|---|---:|---:|---|---:|
| 0.wav | 283.5 | 267.9 | 5.5% faster | 22.22% |
| 1.wav | 668.6 | 889.0 | 33.0% slower | 4.17% |

Evidence: [decoder comparison reports](../outputs/baseline/decoder-compare-20261207-233253/).

Decision: retain FP32 decoder. Quantization overhead on small operations is a
possible explanation, not a diagnosed cause; execution conditions also vary.

## Current processing RTF verification

One later INT8/two-thread run took 358.5 ms, RTF 0.0541. It was slower than earlier
INT8 runs, illustrating why a single run should not be treated as a fixed cost.

The next three repetitions took 298.4, 248.0 and 230.4 ms:

| Metric | Original FP32 / one-thread average | Latest INT8 / two-thread average |
|---|---:|---:|
| Processing time | 412.6 ms | 258.9 ms |
| Processing RTF | 0.0623 | 0.0391 |
| WER on 0.wav | 22.22% | 22.22% |

This is approximately 37.3% less elapsed processing time, or 1.59x speedup,
across separate run groups. Conditions were not controlled well enough to call
this a universal improvement. The paired precision experiments remain the better
evidence for the encoder-only change. Descending times do not independently prove
warm-up; each command starts a fresh process.

Evidence: [single run](../outputs/baseline/current-processing-rtf.json),
[latest repetitions](../outputs/baseline/rtf-repeat-20261208-000657/).

## Full-architecture check after adoption in the worker

One client, one worker, one warm-up, `0.wav`, real etcd, direct gRPC and gateway
paths measured separately. Old code used FP32/one native thread; current code uses
INT8 encoder/two native threads. These are separate historical runs, not a
randomized same-session A/B experiment.

| Metric | Old direct | New direct | Old gateway path | New gateway path |
|---|---:|---:|---:|---:|
| Successful sessions | 1/1 | 1/1 | 1/1 | 1/1 |
| Onset-to-first-partial, ms | 2020.0 | 2028.3 | 1264.8 | 1257.2 |
| Worker mean decode, ms | 14.44 | 11.80 | 14.14 | 8.24 |
| Endpoint-to-final P50, ms | Not reported | Not reported | 30.1 | 21.7 |
| WER | 22.22% | 22.22% | 16.67% | 16.67% |
| Paced wall RTF | 1.0047 | 1.0040 | 1.0016 | 1.0027 |
| Cleanup | Passed | Passed | Passed | Passed |

Mean worker decode time decreased about 18.3% in direct mode and 41.8% in gateway
mode. This combines precision and thread changes, and may also reflect run
variation. The gateway figure is worker decoding within that path, not time spent
executing gateway code. Small first-partial/final-delay differences need repeated
measurements. No failure or WER regression appeared in this one-session check.

Evidence: [old report](../outputs/gateway/baseline-1client-1worker/default.json),
[new report](../outputs/gateway/int8-2threads-1client-20261207-235644/default.json).

Paced RTF remains near 1 because audio is sent at real-time speed. Faster decoding
does not remove deliberate pacing. The full-architecture report does not directly
expose standalone processing RTF. Summing overlapping stage means or treating mean
decode duration as full processing RTF would be incorrect.

## Unresolved: why gateway first partial is earlier

The 1.9-second bare-Sherpa observation is not a fixed computation cost. It includes
waiting for source audio and for the model to emit non-empty text. It is therefore
not a universal lower bound for every input preparation path.

The direct benchmark and gateway path do not yet have proven identical native
inputs. The benchmark program adds 250 ms leading silence; its annotated-onset
formula includes that lead, so the lead alone is not evidence of a clock bug.
The gateway uses VAD, captures 200 ms pre-roll and can forward accumulated audio
after admission. Different stream start, input windows and feed timing could
change recognition. A measurement/configuration error also remains possible.

Earlier explanations that VAD or chunk alignment caused the entire difference
were hypotheses, not verified findings. The baseline transcript also misses
AFTER EARLY NIGHTFALL. We must not declare that lost words are an acceptable
latency optimization or assume a two-second inherent model limit.

The standalone script now records each input feed, every `is_ready()` result,
and every decode's native execution time and transcript snapshot, including empty
text. It summarizes first readiness, first decode, first non-empty native result,
and the number of empty decodes. Detailed events are included in the JSON output
when `--json-out` is supplied; console output prints the summary without the full
trace. This adds timer calls and trace collection to the diagnostic run, so use
audio-fed duration and event ordering to interpret behavior, and treat fine-grained
timings as instrumented rather than production timings. The assistant has not run
this diagnostic; the owner runs it manually.

Still to investigate:

1. Verify actual ONNX metadata, model filenames and runtime configuration.
2. Capture exact PCM entering Sherpa through the gateway, with source sample
   ranges, packet sequence, fed sample counts and monotonic feed timestamps.
3. Compare first readiness, empty decodes, native text and client-visible text;
   distinguish partial output from final output.
4. Independently recompute latency using the original annotated speech onset.
5. Replay those identical native inputs directly with the same feed schedule,
   controlled warm-up and fresh stream state.

If replay reproduces the earlier text, input preparation/timing explains at least
part of the behavior. Otherwise investigate state/configuration, result delivery
and measurement. Preserve full-input tests to assess any lost speech and WER.

## Chunk size: an open model-latency constraint

**December 29 follow-up:** The [single-client plan and evidence](SINGLE_CLIENT_LATENCY_PLAN.md#7-native-model-result-and-decision-evidence) now verify the installed June checkpoint's actual ONNX metadata (`decode_chunk_len=32`, `T=45`) and paced model-only behavior: first readiness after 475 ms of PCM, then two empty decodes and first text after 1,125 ms of source PCM. The table below is the historical December 8 assessment. See the new plan for the current experimental 32 ms packetization and latency-first priority; no model or serving defaults have changed as a result of this follow-up.

| Boundary | Baseline size | Meaning |
|---|---:|---|
| Network/audio feed | 20 ms | How frequently audio is sent |
| Silero VAD | 512 samples, 32 ms | Analysis frame for speech detection |
| Model | Nominal 32 feature-frame decode stride, about 320 ms | Export configuration; installed metadata/readiness still to verify |

The bundled export script uses `--decode-chunk-len 32`. With standard 10 ms
feature spacing that suggests a nominal 320 ms stride. Initial readiness may need
more context/lookahead, and ready decoding may still emit blank results. The
roughly 320 ms gaps in observed partial updates are consistent with a stride but
do not independently prove exact model requirements.

20 ms feeds do not inherently make decode computation slower. Smaller packets
can add conversion, readiness-check, messaging and executor overhead, which has
not been isolated. Larger live packets must themselves be accumulated and can
delay delivery. Keep 20 ms for now and revisit after measurement.

INT8 and thread tuning accelerate execution; they do not change model context.
A shorter-context compatible model/export may improve early decoding, but could
increase computation and alter accuracy. We cannot simply set this checkpoint
to 80 or 160 ms in Python. A nominal stride is not automatically a strict lower
bound from speech onset because context may include pre-roll.

## CPU, GPU and architecture discussion

Faster hardware may reduce computation and, under load, queueing. It cannot supply
future live audio sooner. The fraction accelerated determines end-to-end benefit;
time saved after first partial cannot improve that already-delivered partial.

GPU support exists through compatible Sherpa CUDA builds and explicit provider
selection. NVIDIA CUDA support does not imply the laptop's Radeon graphics are
supported by that path. No GPU experiment was run. Transfers and launch overhead
can offset benefits for a small single-stream model. Same weights do not inherently
gain accuracy on GPU; numerical changes still require verification. No GPU speedup
estimate for our actual model has been established.

The illustrative discussion assumed 80% of a 412.6 ms workload was accelerated:
2x, 5x and 10x acceleration of that portion would yield about 248, 149 and 116 ms,
before additional GPU overhead. Those numbers were examples, not predictions.

Even without scaling, the gateway provides client protocol handling, VAD/session
management, bounded buffering, explicit failure handling and process separation.
A single-process transcription application could be simpler. Gateway-worker
separation does not inherently improve model accuracy or single-stream latency.
Our engineering contribution is controlled serving and preserving performance as
load grows; model-selection improvements should be attributed separately.

The 64-client failure investigation is deferred by the owner's current scope.
It showed delayed acceptance progress followed by aggregate gateway PCM-budget
exhaustion, not a proven native inference capacity ceiling. See
[the concurrency report](GATEWAY_CONCURRENCY_BASELINE.md) for detailed evidence.

Provider comparisons also need matching definitions. Smallest's published
benchmark page used latency labels whose definitions differ from our onset-to-
first-non-empty-partial metric. Its headline is not evidence we have an equivalent
measurement. Check current methodology before any comparison or resume claim.

## Next work and reporting guardrails

1. Preserve this configuration and the raw evidence; do not extrapolate general
   WER or capacity from two recordings.
2. Resolve native readiness/input-timing questions before optimizing gateway code
   or replacing the model for a first-partial target.
3. If shorter-context models are evaluated, change one factor at a time and
   compare first partial, partial revisions, final WER and processing RTF together.
4. Use controlled power/background conditions, explicit warm-up, more repetitions
   and consistent logging for stronger performance claims. Console printing is
   still included in current timed loops; removing it changes measurement scope.
5. Native integration/load regression coverage remains necessary after worker
   model changes. Lint/format checks passed; they do not replace runtime checks.

No benchmark should be launched by the assistant without the owner's permission.
Provide manual commands, fresh output directories and focused commit groups.

Useful code: [standalone baseline](../tools/run_sherpa_baseline.py),
[worker adapter](../services/worker/src/asr_worker/sherpa.py),
[gateway diagnostic harness](../tests/run_gateway_benchmark_diagnostic.py).

External references consulted during the discussion:

- [Sherpa streaming Zipformer models](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html)
- [Sherpa Python installation and CUDA support](https://k2-fsa.github.io/sherpa/onnx/python/install.html)
- [ONNX Runtime thread management](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
- [ONNX Runtime CUDA execution provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
- [Smallest published STT benchmark and methodology](https://smallest.ai/benchmarks/stt)
