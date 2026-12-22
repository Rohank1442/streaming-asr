# Gateway discovery fix and live end-to-end review

Reviewed 2026-12-07. Native workloads were recorded on 2026-12-05. The gateway has a runnable local path through WebSocket, native Silero VAD, real etcd discovery, worker gRPC and native Sherpa inference. The scoped integration checks pass. Sustainable capacity and the candidate 300 ms first-partial target still require broader measurements.

## Why etcd is part of this flow

W10 introduced worker registration and G7 introduced gateway discovery. Workers publish their process ID and address under `/streaming-asr/v1/workers/`, attached to a five-second lease renewed every second. The gateway watches membership and separately polls worker `GetStatus` to check readiness and free capacity. Worker admission reserves the actual slot. Audio travels directly from gateway to worker.

The implementation requirements are in [the gateway spec](GATEWAY_IMPLEMENTATION_SPEC.md), [W10 and G7](IMPLEMENTATION_PLAN.md) and [ADR 0002](adr/0002-gateway-etcd-json-discovery.md).

## Failure and correction

The original discovery adapter restarted its watch every five seconds and published uncertainty during each refresh. `WorkerDirectory.uncertain()` cleared cached statuses. The monitor then staggered new polls across its 500 ms interval. During that interval, the gateway could have one eligible worker while another healthy idle worker awaited its poll.

A native reproduction captured this sequence with two workers, each configured for one utterance.

1. The scheduled watch refresh published `discovery_uncertain`.
2. Reconciliation restored membership and the first worker's status.
3. The first utterance selected that worker and was accepted.
4. About 100 ms later, the second utterance selected the same worker from its cached free-slot status.
5. Worker admission returned `RESOURCE_EXHAUSTED`. The other worker had no eligible status sample yet.

The four earlier failures remain in the original G9 reports. Two had zero allocation attempts during discovery timeouts, one failed session readiness, and one received an admission rejection. The reproduced trace establishes the mechanism for a similar rejection. Those earlier reports lack per-attempt logs that would establish an individual cause for every failure.

The correction keeps the watch open and verifies membership with a bounded linearizable range before the previous proof expires. With the existing defaults, verification begins after four seconds and must finish before five seconds. Matching membership preserves cached statuses. A failed range, different membership or cluster, expired verification, malformed watch or lost connection disables new admission and starts reconciliation.

The parser continues validating delayed watch history. Revisions covered by a successful range are suppressed when publishing updates. One pending watch-read task is joined during cancellation and close. [ADR 0002](adr/0002-gateway-etcd-json-discovery.md) records the ownership and timing details.

The serving change is contained in [etcd_discovery.py](../services/gateway/src/asr_gateway/infrastructure/worker/etcd_discovery.py). The configured deadlines, worker admission and public wire contracts retain their existing values.

## Evidence reviewed

| Check | Recorded result |
|---|---|
| Reproduced native stagger/churn/repeated-input workload with simulated registry, original behavior | 11/12 successful sessions, one admission rejection |
| Same workload profile after correction | 12/12 successful sessions, zero discovery reconciliations |
| Real-etcd comparison with two native workers | Direct 15/15 sessions, gateway 15/15 sessions |
| Longer real-etcd gateway run using a second clip | 2/2 sessions, 12 final transcripts |
| Public WAV smoke client in each live run | 106,000 samples, 332 chunks, 16 partials, one final containing `yellow lamps`, then `session_ended` |
| Physical cleanup after each measured cohort | Worker occupancy and pending work zero, gateway session/audio/VAD/allocation/RPC ownership at idle baseline |
| Worker registration after owned children stopped | Registry empty after lease expiry in both live runs |
| Full suite before the final stalled-verification test and DEBUG log | 313 passed, zero skips, 199.46 seconds |
| Final focused suite including stalled verification and live-etcd tests | 41 passed, zero skips, 17.05 seconds |
| Static checks at review | Ruff lint/format pass for four changed Python files, mypy passes 79 serving/benchmark modules |
| Documented quick command rerun during review | Smoke and 1/1 measured session passed, cohort idle, registry empty after shutdown |

The focused suite covers `test_gateway_etcd_discovery.py`, `test_etcd_registrar.py`, `test_gateway_worker_monitor.py` and `test_gateway_scheduler_integration.py`. It includes actual lease renewal/revocation and snapshot/PUT/DELETE watch behavior. The original full suite includes worker, transport, native adapter, lifecycle and shutdown regressions.

Evidence files contain measured outcomes and configurations.

- [Live comparison](../outputs/gateway/g9-live-etcd/default.json), [deployment](../outputs/gateway/g9-live-etcd/default-deployment.json), [smoke](../outputs/gateway/g9-live-etcd/default-smoke.json) and [shutdown summary](../outputs/gateway/g9-live-etcd/diagnostic-summary.json).
- [Longer repeated-input run](../outputs/gateway/g9-live-repeated/default.json) and [shutdown summary](../outputs/gateway/g9-live-repeated/diagnostic-summary.json).
- [Review totals and report checksums](../outputs/gateway/g9-live-review/review.json), [independent annotation provenance](../outputs/gateway/g9-live-review/annotations.json) and [before/after failure trace](../outputs/gateway/g9-live-review/discovery-regression.json).

The before/after runs use the same workload settings and different fresh processes. Their outcomes support the failure diagnosis. They provide a small functional comparison with timing variations between runs.

## Workload and measurement scope

The live comparison runs burst, stagger, two churn waves and repeated-input profiles at one/two connections. One warm-up session per transport is excluded. Each worker has capacity one, one native executor, one native compute thread and a configured batch maximum of four. The gateway uses the default 100 ms acceptance and 200 ms total allocation budgets.

The comparison's source is `0.wav`, with 250 ms leading silence and 750 ms trailing silence per cycle. Its repeated-input profile requests 32 seconds and rounds to five cycles, totaling 37.125 seconds per connection. The second run uses `1.wav` with a 90-second request, rounding to six cycles and 105.04 seconds per connection. Each of its two sessions yields six final transcripts.

Speech boundaries come from independently generated LibriSpeech forced alignments. The original utterances are `1089-134686-0002` and `1221-135766-0001`. Their word spans are 0.38–6.15 seconds and 0.31–16.715 seconds. Local PCM matches the original FLAC STREAMINFO digest, and the alignment words match the local reference transcripts. Automatic alignment can contain boundary errors. Source URLs, archive checksum, retained word intervals and audio fingerprints are in [annotations.json](../outputs/gateway/g9-live-review/annotations.json).

| Path and source | Measured first-partial range from annotated onset | Word edits / reference words | Chunks over 20 ms late |
|---|---:|---:|---:|
| Direct worker, `0.wav`, 15 sessions | 2.004–2.038 seconds | 72 / 486 | 55 |
| Gateway, `0.wav`, 15 sessions | 1.247–1.275 seconds | 81 / 486 | 61 |
| Gateway, `1.wav`, two repeated-input sessions | 0.950–0.955 seconds | 40 / 576 | 82 |

First-partial timing is collected once per connection. Endpoint-to-final timing covers each gateway final, with observed maxima of about 71 ms and 50 ms in the two live runs. VAD changes stream boundaries and forwarded context, so the direct/gateway measurements have different recognition inputs after segmentation. The candidate 300 ms first-partial target remains unmet in these observations.

All measured live sessions completed successfully. Every cohort reached idle baseline, telemetry recorded zero scrape errors, and gateway discovery reconciliation counters stayed at zero. Effective batch size was 1.0 with one slot per worker. Windows send lateness reached about 336 ms in the direct comparison and 30 ms in the gateway runs. Retained pacing warnings must accompany the latency results.

The host was an AMD Ryzen 5 5600H with 12 logical CPUs and about 7.35 GiB visible RAM, Windows build 26300 and Python 3.11.9. Versions included etcd 3.5.21, Sherpa-ONNX 1.12.29, ONNX Runtime 1.20.1, NumPy 1.26.1, grpcio 1.71.0, Protobuf 5.29.6, websockets 16.1.1 and HTTPX 0.28.1. Actual model hashes, process settings, sampled CPU/RSS and queue observations remain in the raw reports.

Two clips and a shared laptop establish a local integration baseline. Capacity selection, headroom, long-duration reliability and a 10k-session deployment require further experiments. The harness terminates owned idle children and observes lease expiry. Graceful server drain is covered by separate G8 tests. Known WebSocket deprecation warnings appeared in the full suite.

## Reproduce on Windows

Run from the repository root with the installed workspace dependencies and both pinned model directories present. The reviewed official Windows etcd binary is available on this host at `C:\workspace\asr-etcd-3.5.21\etcd.exe`. Set `$etcdExe` to its location. Its release ZIP SHA-256 is `36fbf1ba0bff59a06ea994cac266fa855b2d06bc07ff0a2daf9a4b112b0afa24`. Installation instructions and archives are available from [etcd](https://etcd.io/docs/v3.5/install/) and the [3.5.21 release](https://github.com/etcd-io/etcd/releases/tag/v3.5.21).

This command starts a private etcd, two native workers, the production gateway, the public smoke client and one measured gateway session. It uses ephemeral loopback ports and a fresh registry data directory. The harness joins its children and checks registry cleanup before exiting. Check `default-smoke.json`, `default.json` and `diagnostic-summary.json` in the chosen output directory.

```powershell
$etcdExe = 'C:\workspace\asr-etcd-3.5.21\etcd.exe'
& $etcdExe --version
& .\.venv\Scripts\python.exe tests/run_gateway_benchmark_diagnostic.py --etcd-bin $etcdExe --model-profile zipformer-en-20m --model-dir models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 --vad-model models/silero-vad-v5.1.2/silero_vad.onnx --output-directory outputs/gateway/manual-e2e --profiles default --workers 2 --transport gateway --concurrency 1 --scenarios burst --warmup 0
```

Reproduce the recorded comparison with independent boundaries supplied explicitly.

```powershell
& .\.venv\Scripts\python.exe tests/run_gateway_benchmark_diagnostic.py --etcd-bin $etcdExe --model-profile zipformer-en-20m --model-dir models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 --vad-model models/silero-vad-v5.1.2/silero_vad.onnx --output-directory outputs/gateway/recheck-live --profiles default --workers 2 --concurrency 1,2 --scenarios burst,stagger,churn,soak --soak-seconds 32 --speech-start 0.38 --speech-end 6.15 --warmup 1
```

For regression tests, start a dedicated etcd in one terminal with the command below, then run the second block in another terminal. The unique data directory isolates this test server. Stop it with Ctrl+C when finished.

```powershell
$etcdExe = 'C:\workspace\asr-etcd-3.5.21\etcd.exe'
$etcdData = Join-Path $env:TEMP ('asr-review-' + [guid]::NewGuid().ToString('N'))
& $etcdExe --name asr-review --data-dir $etcdData --listen-client-urls http://127.0.0.1:2379 --advertise-client-urls http://127.0.0.1:2379 --listen-peer-urls http://127.0.0.1:2380 --initial-advertise-peer-urls http://127.0.0.1:2380 --initial-cluster asr-review=http://127.0.0.1:2380
```

```powershell
$env:ASR_TEST_ETCD_ENDPOINT = 'http://127.0.0.1:2379'
$env:ASR_TEST_SILERO_MODEL = 'models/silero-vad-v5.1.2/silero_vad.onnx'
$env:ASR_TEST_WORKER_MODEL = 'models/sherpa-onnx-streaming-zipformer-en-2023-06-26'
& .\.venv\Scripts\python.exe -m pytest -q tests/test_gateway_etcd_discovery.py tests/test_etcd_registrar.py tests/test_gateway_worker_monitor.py tests/test_gateway_scheduler_integration.py
```

Recorded tests used the existing local runner that disables third-party plugin autoload, telemetry and external network connections. Their service traffic stays on loopback. Timed native runs use separate normal-runtime processes.

## Incremental concurrency experiment

The harness accepts `--worker-capacity` as a positive integer, defaulting to one. It passes the value to each worker's existing `--capacity` option and records it under `workers[].settings.capacity` in the deployment manifest. The recorded worker command includes the same value. This is an explicit experiment setting whose sustainable limit must be measured.

For the next step use one worker with capacity two and two simultaneous clients. The comparison runs the direct path and gateway path sequentially, each with one warm-up session and one measured two-client burst. The harness also runs the public smoke check before the comparison.

```powershell
$etcdExe = 'C:\workspace\asr-etcd-3.5.21\etcd.exe'
& .\.venv\Scripts\python.exe tests/run_gateway_benchmark_diagnostic.py --etcd-bin $etcdExe --model-profile zipformer-en-20m --model-dir models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 --vad-model models/silero-vad-v5.1.2/silero_vad.onnx --output-directory outputs/gateway/baseline-2clients-1worker --profiles default --workers 1 --worker-capacity 2 --transport compare --concurrency 2 --scenarios burst --speech-start 0.38 --speech-end 6.15 --warmup 1
$LASTEXITCODE
```

Compare first-partial and final timing, WER, paced wall RTF, resource use, queue wait, failures and cleanup with the one-client baseline. The raw metric histograms contain gateway VAD/allocation and worker decode timings. Worker batch-size mean reports actual batching. Capacity two allows batches of two, while the immediate scheduler can still select a single ready stream.

The capacity option was added after the live results above. Its runtime verification is pending a manually launched test.

For a 64-client experiment, pass `--gateway-max-sessions 64 --gateway-max-vad-jobs 64`. These optional positive integers override the respective gateway limits only for that experiment. Omitting them uses the gateway defaults. The generated YAML and deployment startup settings record the overrides. Compare one worker at capacity 64 with two workers at capacity 32 each. Other resource ceilings can still reject work and their failures must remain in the report. Run into fresh output directories to preserve each attempt. These options have static checks only until manually exercised.

## Retained runtime diagnostics

The harness now saves each child process's combined stdout/stderr under `default-logs` (or `diagnostic-logs`) inside the selected output directory. Files are `gateway.log`, `worker-0.log`, additional worker logs when applicable, `smoke.log` and `benchmark.log`. JSON service records retain their full exception traces. The smoke log intentionally contains transcript output.

Each log has a 16 MiB ceiling. The harness continues draining child output after the ceiling and records `bytes_written`, `bytes_dropped`, file paths and the ceiling in `diagnostic-summary.json`. A nonzero dropped count means the log is incomplete. Logging files and directories use exclusive creation, so each diagnostic rerun needs a fresh output directory. Startup failure closes any opened log file.

Gateway and worker JSON logs include process IDs and high-resolution monotonic timestamps. Gateway allocation logs include `attempt_elapsed_ms`, remaining budget, attempt/utterance/worker IDs and failure reason. `worker_allocation_no_handoff` reports total elapsed allocation time, current eligible count and owned allocation jobs when a failure or caller cancellation ends allocation. These are observation timers. Policy still uses its existing deadline clock and values.

`audio_capacity_exhausted` records session and aggregate retained bytes, requested bytes and both ceilings. `vad_capacity_exhausted` records queued/running job usage and its ceiling. `speech_pipeline_failed` retains the internal traceback. These events let a diagnostic rerun distinguish the public generic capacity error's source.

For the 64-client comparison use the previous commands with fresh output directories such as `outputs/gateway/trace-64clients-1worker` and `outputs/gateway/trace-64clients-2workers`. Keep the default profile, existing 100/200 ms budgets, 64 session/job experiment limits and total worker capacity 64. File logging adds diagnostic I/O overhead, which should accompany interpretation of the results.

After a run, inspect the relevant events with PowerShell.

```powershell
Select-String -Path outputs/gateway/trace-64clients-1worker/default-logs/gateway.log -Pattern 'audio_capacity_exhausted|vad_capacity_exhausted|speech_pipeline_failed|worker_allocation_failed|worker_allocation_no_handoff'
Select-String -Path outputs/gateway/trace-64clients-1worker/default-logs/worker-0.log -Pattern 'utterance_failed|rpc_completed|native_stream_opened'
Get-Content outputs/gateway/trace-64clients-1worker/diagnostic-summary.json
```

`tests/test_gateway_benchmark_logs.py` covers byte-preserving output, log truncation with continued pipe draining, existing-file preservation and spawn-failure cleanup using simulated process output. Runtime and focused-test verification of this diagnostics addition awaits manually launched checks.

## Review and debugger checkpoints

### Event-loop hotspot diagnostics

For a repeat of the 32-client gateway benchmark, add `--loop-diagnostics` alongside
`--vad-diagnostics`. The former is off by default and does not change serving limits.
The `gateway_resources_started` event includes `event_loop_thread_id` (Windows native
thread ID, not Python's internal identifier). Match it with the process ID for WPA.

`gateway_loop_diagnostics` reports approximately one-second windows of synchronous
operation call counts/rates, high-resolution elapsed wall time, thread CPU time, and
the total event-loop thread CPU time. Nested measured regions are included only in
the outer region. The counters include failed calls and empty frame/packet pops.
Uninstrumented work (including asyncio internals, transport execution, logging and
diagnostic overhead) remains in `unattributed_cpu_ms`. No span crosses an await.
Windows thread CPU accounting can be coarse even with nanosecond APIs; use the
wall-time aggregates and window-level CPU measurements together rather than treating
an individual CPU sample as precise or interpreting wall minus CPU as GIL wait.
Correlate these windows with `gateway_vad_diagnostics` and the first audio-capacity
failure in the same run. A hotspot is a candidate, not causal proof; compare the
reproduced failure against the uninstrumented workload before optimizing anything.

Follow `_verified_views()` at the range comparison. Matching membership should retain `WorkerDirectory` samples and generations. Inspect `pending`, `current.revision`, the range revision and the proof deadline. At DEBUG level, `etcd_membership_verified` marks successful verification. `etcd_reconciling` and `discovery_uncertain` identify loss of authority.

For an admission rejection, correlate `worker_allocation_attempt`, `worker_allocation_accepted` and `worker_allocation_failed` by utterance and worker. Check which worker statuses were eligible at selection time. Worker occupancy remains authoritative. Use `test_stalled_verification_expires_and_closes_watch` to step through a registry stall without pausing a live benchmark.

Review found no additional serving-code change needed for this correction. The final focused suite verifies the last test and diagnostic log additions after the recorded full-suite run. The next activity can be a manual walkthrough of the working pipeline. Larger load tests can then establish the next performance problem to implement.

## Suggested commit groups

```powershell
git add -- services/gateway/src/asr_gateway/infrastructure/worker/etcd_discovery.py tests/test_gateway_etcd_discovery.py
git commit -m "fix(gateway): preserve worker status during verified discovery refresh"

git add -- tests/gateway_live_etcd.py tests/run_gateway_benchmark_diagnostic.py
git commit -m "test(gateway): exercise native pipeline with isolated real etcd"

git add -- outputs/gateway/g9-live-etcd outputs/gateway/g9-live-repeated outputs/gateway/g9-live-review
git commit -m "perf(gateway): record live etcd baseline and discovery regression evidence"

git add -- AGENTS.md README.md docs/ARCHITECTURE.md docs/STAGES.md docs/IMPLEMENTATION_PLAN.md docs/GATEWAY_IMPLEMENTATION_SPEC.md docs/GATEWAY_G7.md docs/GATEWAY_G8.md docs/GATEWAY_BENCHMARK.md docs/adr/0002-gateway-etcd-json-discovery.md docs/GATEWAY_E2E.md
git commit -m "docs(gateway): review discovery fix and document live end-to-end checks"
```
