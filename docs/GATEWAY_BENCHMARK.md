# G9: Gateway load generation and baseline evidence

G9 adds a standalone asyncio benchmark against deployed services. It measures the same source program over direct worker gRPC and the gateway WebSocket path, preserving failures and cleanup evidence. The original G9 tooling addition preserved serving behavior and default limits. The subsequent discovery correction is documented in the live review. A completed run means the requested cohorts ran; it does not establish the system exit gate, sustainable capacity or the candidate 300 ms P95 target.

The [live local review](GATEWAY_E2E.md) updates the initial diagnostic results below with real etcd, the discovery fix and annotation provenance.

## Reproduce against real services

Use the G8 Windows startup commands with a real etcd v3 JSON gateway, registered worker processes and the production gateway. Read [G8 setup](GATEWAY_G8.md) first. Run from the repository root without a debugger. Reserve an exclusive deployment: unrelated users make status, counters and CPU measurements ambiguous.

Copy `tools/gateway-benchmark.example.json` to a deployment-specific manifest. Verify every endpoint and setting against the actual process configuration. The example describes one worker with capacity one, so concurrency two/four intentionally exceeds its simultaneous ASR capacity. Add real workers to the manifest and ensure the gateway discovers exactly that pool when evaluating higher speaking concurrency. Connected sessions and active utterances are different loads.

Add `pid` to the gateway object and each worker object to sample their CPU/RSS on Windows. Use the real Python PID, not an assumed Windows venv launcher PID. One way to print that PID while starting a process is:

```powershell
& .\.venv\Scripts\python.exe -c 'import os,runpy; print("worker Python PID:",os.getpid(),flush=True); runpy.run_module("asr_worker.main",run_name="__main__")' --model-dir models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 --etcd-endpoint http://127.0.0.1:2379 --metrics-port 9108
```

The same wrapper can run `asr_gateway.main --config services/gateway/config.example.yaml`. Copy its `gateway_configuration` JSON into the manifest's gateway settings when possible, including any `ASR_GATEWAY_` overrides. Record actual remote versions in the manifest; automatically collected package versions describe the generator environment only. The example intentionally omits unknown PIDs rather than inventing them.

Start with a single controlled baseline:

```powershell
& .\.venv\Scripts\python.exe tools/benchmark_gateway.py --wav models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --deployment tools/gateway-benchmark.example.json --output outputs/gateway/g9-live-single.json --transport compare --concurrency 1 --scenarios burst --warmup 1
```

Then run explicit profiles on suitably provisioned workers:

```powershell
& .\.venv\Scripts\python.exe tools/benchmark_gateway.py --wav models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --deployment outputs/gateway/my-deployment.json --output outputs/gateway/g9-live-profiles.json --concurrency 1,2,4 --scenarios burst,stagger,churn,soak --waves 2 --soak-seconds 30 --warmup 2
```

The tool never starts, reconfigures, drains or terminates these services. It checks that the workers are idle/READY, checks gateway readiness, and checks etcd health when the manifest declares `live_etcd`. Failed preflight is checkpointed as failure; no simulated registry is substituted. Real lease/range/watch validation is still covered by the separate opt-in G7 tests, not established merely by `/health`.

Use a separate manifest/output for diagnostic timeout overrides. Default and diagnostic numbers are not interchangeable. CLI exit is nonzero on incomplete runs or any measured session failures; those failures still remain in the JSON. Warm-up outcomes are recorded separately and can fail; inspect them before calling a run warm.

## Workload semantics and finite bounds

One immutable WAV is shared across clients. The source must be nonempty mono 16 kHz PCM16 and no longer than ten minutes. Programs generate silence in at most 20 ms PCM chunks and preserve short real boundaries. The default program is 250 ms leading silence, one full WAV, then 750 ms silence. The leading and trailing values are explicit workload choices, not changes to VAD configuration.

| Profile | Execution |
|---|---|
| `burst` | Start a finite cohort together, encouraging simultaneous onsets |
| `stagger` | Offset each connection by the configured stagger interval (default 100 ms) |
| `churn` | Repeat cohorts using new connections; join cleanup before the next wave |
| `soak` | Reuse each connection for repeated WAV/silence cycles, rounding duration up to whole cycles |
| Concurrency levels | Run ascending cohorts as a stepped ramp; do not silently change worker capacity |

At each level the configured number is attempted connections. Initializations and utterances can fail, so it is not a claim that all were simultaneously recognized. Direct comparison distributes connections round robin over listed worker addresses. The gateway uses its own actual G7 scheduler. Direct mode uses one RPC over the entire source program; gateway mode uses VAD to create/release utterances. Input source samples match, while ASR stream boundaries and forwarded silence can differ. Compare lifecycle/throughput and accuracy with that distinction visible.

Pacing uses absolute monotonic sample deadlines, including the final chunk duration. Late writes do not shift all future deadlines. Catch-up sends can burst after a delay; maximum lateness and chunks more than 20 ms late expose that distortion. There is one sender and reader per connection; no task per frame.

Limits include 128 cycles/session, one hour/program, 10,000 attempted connections/report, 64 listed workers, at most four simultaneous metrics scrapes and at least 50 ms sampling intervals. A session records at most 4,096 utterances, 100,000 received events, 128 KiB final text and 64 error details. Metric observations retain two raw snapshots plus online moments, not an unbounded time series. Larger experiments must split reports and provision the generator independently. These bounds are tooling safeguards, not evidence that this laptop can serve 10k sessions.

## Measurement definitions

| Measurement | Definition and interpretation |
|---|---|
| Initialization | Client connect/allocate start to `session_started` or worker acceptance; transport paths have different initialization semantics |
| First-audio partial | First audio write to first non-whitespace partial; a proxy when no annotation exists |
| Annotated onset partial | First non-whitespace partial minus the scheduled source speech onset; available only with both explicit `--speech-start` and `--speech-end` annotations relative to the WAV |
| Endpoint-to-final | Client receipt of a gateway `speech_ended` event to receipt of that utterance's final; includes client transport effects |
| Finish-to-final | Direct worker Finish write start to final receipt |
| Paced wall RTF | Session first audio to successful terminal completion divided by the complete input program duration, including transmitted silence; not native compute RTF |
| Throughput | Successful sessions, successful final transcripts and successful input seconds per cohort wall time; failures remain in the denominator's elapsed period |
| WER | Word edits/reference words, aggregated by reference-word counts over successful sessions with `trans.txt` references; case-insensitive whitespace tokens |
| Server stage metrics | Counter/histogram deltas after warm-up; means and P50/P95/P99 bucket upper bounds, not exact correlated per-request stage times |
| Effective batch size | Worker batch-size sum divided by decode-batch count; inspect worker metric histograms rather than configured maximum four |
| Queue/backlog trend | First/last, peak, mean and least-squares slope over sampled gauges; short slopes do not establish sustainable capacity |
| Process CPU/RSS | Read-only Windows counters; CPU 100% means one core, sampled RSS peak is not an OS high-water mark; generator measured separately |
| Generator headroom | Send lateness, write duration, sampler event-loop lag, generator CPU/RSS; a pacing warning invalidates an assumed perfectly paced offered load |

The public protocol has no per-chunk gateway-arrival timestamps. The report says those are unavailable rather than fabricating a second latency clock. Gateway/worker histograms help separate VAD wait/execution, allocation, worker queues/batches and transport, but their percentiles cannot be subtracted or added to derive a per-request critical path.

No speech annotations are inferred from VAD output. Supplying approximate timestamps without annotation provenance does not validate speech-onset latency. No local annotated corpus has been claimed by the diagnostic runs. The 300 ms candidate remains untested on that definition. WER coverage excludes failed sessions and must be read alongside failure counts; small fixtures are not a general accuracy evaluation. Long edit-distance jobs are skipped explicitly rather than blocking concurrent pacing.

Warm-up is excluded from measured counter deltas and latency rows. Programs, settings, versions, artifact hashes, outcomes, timestamps and raw before/after samples are retained. Metrics/process windows also include physical cohort cleanup; client workload wall time excludes that cleanup. Read the recorded drain duration when comparing CPU/utilization and throughput windows. Scrape errors and missing/reset counters are warnings, not zeros. HTTP/model/protocol failures cannot become successful transcripts.

## Native diagnostic harness

`tests/run_gateway_benchmark_diagnostic.py` is explicitly test-only. It launches separate generator, gateway and native worker processes. Its default uses a simulated etcd HTTP peer. Passing `--etcd-bin` starts a private real etcd, verifies registration, runs the public WAV smoke client and checks lease removal after stopping the owned workers. There is no fake-discovery option in the production benchmark CLI or serving startup. The harness distinguishes this evidence with `evidence_kind: simulated_registry`.

```powershell
& .\.venv\Scripts\python.exe tests/run_gateway_benchmark_diagnostic.py --model-dir models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 --vad-model models/silero-vad-v5.1.2/silero_vad.onnx --output-directory outputs/gateway/g9-local --profiles default,diagnostic --workers 2 --concurrency 1,2 --scenarios burst,stagger,churn,soak --soak-seconds 8 --warmup 1
```

The default profile uses production gateway deadlines. The diagnostic profile overrides only acceptance/allocation to 1,000/2,000 ms. Both profiles retain each worker's default capacity one, batch maximum four, zero batch wait, native thread configuration and buffer limits. The same pinned model runs in both workers. The test harness records actual gateway startup configuration and child Python PIDs. After the benchmark it terminates only confirmed owned child PIDs; idle process termination is not graceful-drain evidence. G8 separately tests graceful server shutdown.

The local eight-second request rounds to two full cycles (about fifteen seconds of input per connection), not a long soak. It verifies repeated utterance behavior but cannot prove long-term stability. One warm-up session is recorded per transport, not a promise that every worker/stream has been warmed identically. Default and diagnostic processes are fresh; repeats, profile order and broader workloads must be controlled before drawing causal performance conclusions.

## Validation, recorded results and exit gate

Measurements recorded 2026-12-05 use AMD Ryzen 5 5600H, 12 logical CPUs, about 7.35 GiB visible Windows RAM, Windows build 26300 and Python 3.11.9. The installed-physical-RAM query returned unavailable; the report preserves null. Versions include Sherpa-ONNX 1.12.29, ONNX Runtime 1.20.1, NumPy 1.26.1, grpcio 1.71.0, Protobuf 5.29.6, websockets 16.1.1 and HTTPX 0.28.1. Both workers used the existing FP32 Zipformer adapter with one native compute thread and capacity one; maximum configured batch size was four.

The source was `test_wavs/0.wav` (6.625 seconds, 18 reference words). Programs sent 250 ms leading silence plus 750 ms trailing silence per cycle: 7.625 seconds for one cycle, 15 seconds for the short repeated-session case. The source-file fraction is about 86.9%/88.3%; this is not an annotation of actual voiced duty cycle. No speech-onset/end ground truth was supplied.

The first matrix preserved all four profiles and default/diagnostic configurations in [g9-local/default.json](../outputs/gateway/g9-local/default.json) and [g9-local/diagnostic.json](../outputs/gateway/g9-local/diagnostic.json). It ran direct then gateway cohorts, ascending levels one/two, two churn waves and one warm-up session per transport. This first schema-v1 matrix used the Windows event-loop monotonic clock, whose coarse timing quantized short observations; do not interpret zero-duration initialization values as zero-cost operations. It remains useful outcome/cleanup evidence.

| Matrix profile | Direct sessions | Gateway sessions | Recorded gateway failures | Cleanup |
|---|---:|---:|---|---|
| Default deadlines | 15/15 successful | 14/15 successful | One utterance `RESOURCE_EXHAUSTED` during concurrency-two churn | All cohorts idle |
| Diagnostic 1,000/2,000 ms | 15/15 successful | 12/15 successful | Two utterance `UNAVAILABLE` during stagger; one session `UNAVAILABLE` during churn | All cohorts idle |

Both benchmark child exits were nonzero because failures are retained. There were no scrape errors or recorded child-cleanup errors. Increasing the timeout did not remove these admission/readiness failures; the runs differ in timing/order and are too small for a causal comparison. The codes identify availability/capacity outcomes, not their exact cause. Correlate per-attempt logs and membership/status freshness before changing scheduler policy. No tuning was applied.

The final schema-v2 implementation uses high-resolution monotonic `perf_counter` and records its clock implementation/resolution. A separate burst confirmation, [g9-precision-check/default.json](../outputs/gateway/g9-precision-check/default.json) and [diagnostic.json](../outputs/gateway/g9-precision-check/diagnostic.json), passed all 12 attempted sessions across both transports and profiles. Its QueryPerformanceCounter resolution was reported as 100 ns; actual send/timer scheduling is much coarser. It also fingerprints tokens and records hardware provenance. Preserve both datasets; do not merge their latency distributions.

| Precision burst profile/path | Attempted concurrency | Successful samples | First-audio-to-partial P50 | Paced wall RTF P50 |
|---|---:|---:|---:|---:|
| Default / direct | 1 | 1 | 2.665 s | 1.006 |
| Default / direct | 2 | 2 | 2.648 s | 1.008 |
| Default / gateway | 1 | 1 | 1.885 s | 1.001 |
| Default / gateway | 2 | 2 | 1.909 s | 1.003 |
| Diagnostic / direct | 1 | 1 | 2.645 s | 1.006 |
| Diagnostic / direct | 2 | 2 | 2.670 s | 1.007 |
| Diagnostic / gateway | 1 | 1 | 1.908 s | 1.000 |
| Diagnostic / gateway | 2 | 2 | 1.920 s | 1.000 |

These are tiny first-audio proxy samples, not annotated speech-onset tail latency. Different VAD boundaries, pre-roll and native stream context prevent treating the shorter gateway value as a measured gateway speedup. Precision-run gateway endpoint-to-final observations were roughly 43-62 ms. Single-cycle reference WER was 4/18 for direct and 3/18 for gateway, using the documented simple tokenizer; one clip cannot establish general model accuracy or a quality improvement.

Observed effective batch size was 1.0, consistent with one slot per worker, despite the configured maximum four. In the precision confirmation, sampled worker peaks were about 182-188 MiB, gateway about 105 MiB and generator about 48-51 MiB; CPU samples were process-local and expressed per core. The raw JSON retains exact values. These figures do not choose safe serving capacity or headroom.

Pacing exceeded 20 ms on some chunks: the broad default matrix recorded 47 late chunks in direct cohorts/50 in gateway cohorts, and the diagnostic matrix 19/33. The precision check still recorded occasional lateness. Those warnings invalidate an assumption of perfectly paced offered load. Short one/two-session workloads, partial warm-up coverage and shared-host contention cannot establish sustainable/10k capacity. All observed native cohorts returned worker occupancy, pending work and gateway session/audio/VAD/utterance/RPC-reference state to idle before the next cohort; pooled gateway channels intentionally remain reusable during a running process.

Unit/integration checks cover exact sample reconstruction, annotation validation, absolute pacing without drift, weighted WER, percentile/bucket semantics, counter resets, queue slopes, protocol failure recording, all workload profiles, direct/WebSocket comparison and physical cleanup. Tests use deterministic adapters to exercise serving components, not to establish native performance. The diagnostic harness supplies separate native-process measurements.

At this initial measurement point, local etcd was unavailable and source speech boundaries were absent. The [subsequent live review](GATEWAY_E2E.md) records passing registration/discovery tests and independent forced-alignment boundaries for two clips. Larger workloads and generator headroom remain required for deployment capacity and latency conclusions.

Final verification recorded 2026-12-05:

| Check | Result |
|---|---|
| Full worker/gateway regression, native model checks enabled | 309 passed, two live-etcd skips in 117.71 seconds |
| New benchmark tests | 13 passed, including protocol failure accounting and OS-probe cancellation ownership |
| Static checks | Ruff lint/format pass for G9 code/tests and the adjusted network fixture; mypy passes 79 worker/gateway/benchmark modules |
| CLI | `python tools/benchmark_gateway.py --help` passes |
| Native precision confirmation | 12/12 sessions successful, both profiles; all cohorts reached idle cleanup |
| Broader native matrix | 56/60 sessions successful; four gateway availability/capacity failures preserved |
| Live etcd | Still unavailable locally; its two integration tests remain skipped |

Earlier debug-loop attempts exposed functional-fixture timing sensitivity. The network workload test now uses normal runtime asyncio settings, restoring the previous debug setting afterward. Same-loop fake-server fixtures have explicit polling/freshness/watch/drain/finalization margins; the native benchmark's serving defaults were not changed. G7's deterministic tests retain deadline-policy coverage. The final full run above passes with those fixture adjustments. Validation used the existing process-local telemetry suppression and loopback-only pytest runner. Known WebSocket deprecations and a pyreadline3 destructor warning printed after successful exit zero.

## Debugging the benchmark

For a deterministic debugging exercise, run module `pytest` with `tests/test_gateway_benchmark.py -q -s`. Break at `Program.chunks` to predict sample offsets, at `Measurement.send` to compare due time with actual send, and at the reader's terminal checks to inspect identity/sequence. Then inspect `counter_delta`, `histograms` and `summarize`: missing measurements must remain missing, reset counters must be invalid, and failures must not enter successful-session WER.

For a real runtime failure, follow the recorded session ID through gateway logs to utterance, allocation attempt and worker. A `RESOURCE_EXHAUSTED` result can reflect actual worker admission or no eligible cached candidate; inspect allocation rejection/timeout counters and status freshness before attributing it. For latency, first check generator pacing, then VAD, allocator, worker first-partial/batch metrics and client writes. Idle pooled channels can remain after a cohort; retained PCM, VAD sessions/jobs, utterance owners and worker occupied slots must reach zero before the next one.

Never benchmark while stopped at breakpoints. Run separate processes and keep the generator sufficiently provisioned. When pacing slips, record the distortion before attributing downstream behavior to the service.

## Verification commands

```powershell
$env:ASR_TEST_SILERO_MODEL = 'models/silero-vad-v5.1.2/silero_vad.onnx'
$env:ASR_TEST_WORKER_MODEL = 'models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17'
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\ruff.exe check tools/benchmark_gateway.py tools/gateway_benchmark tests/test_gateway_benchmark.py tests/run_gateway_benchmark_diagnostic.py tests/gateway_network_fixture.py
& .\.venv\Scripts\ruff.exe format --check tools/benchmark_gateway.py tools/gateway_benchmark tests/test_gateway_benchmark.py tests/run_gateway_benchmark_diagnostic.py tests/gateway_network_fixture.py
& .\.venv\Scripts\mypy.exe tools/benchmark_gateway.py tools/gateway_benchmark services/gateway/src services/worker/src
& .\.venv\Scripts\python.exe tools/benchmark_gateway.py --help
```

The same-loop fake-network fixtures use explicit generous polling/freshness/watch margins for functional protocol tests. G7's deterministic tests verify actual deadline policy; the separate native benchmark retains its recorded production defaults. OS/SSL setup in benchmark preflight and observation-client construction runs off-loop. Probe cancellation joins the real OS query before closing its process handle. A final followed by non-OK remains a failed benchmark request.

## Five suggested commits

No staging or commits were performed automatically. Apply these groups in order:

```powershell
git add -- tools/gateway_benchmark/__init__.py tools/gateway_benchmark/workload.py tools/gateway_benchmark/observations.py
git commit -m "feat(benchmark): add paced workloads and bounded metric observations"

git add -- tools/gateway_benchmark/clients.py tools/benchmark_gateway.py tools/gateway-benchmark.example.json
git commit -m "feat(benchmark): compare gateway and direct worker load profiles"

git add -- tests/test_gateway_benchmark.py tests/run_gateway_benchmark_diagnostic.py tests/gateway_network_fixture.py
git commit -m "test(benchmark): cover protocol accounting and isolated native runs"

git add -- outputs/gateway/g9-local outputs/gateway/g9-precision-check
git commit -m "perf(gateway): record native workload outcomes and precision checks"

git add -- AGENTS.md README.md docs/ARCHITECTURE.md docs/STAGES.md docs/IMPLEMENTATION_PLAN.md docs/GATEWAY_IMPLEMENTATION_SPEC.md docs/GATEWAY_G8.md docs/GATEWAY_BENCHMARK.md
git commit -m "docs(gateway): document G9 measurements and pending exit gate"
```

Continue with the [live local review and reproduction commands](GATEWAY_E2E.md). Optimization requires an approved change supported by measurements.

