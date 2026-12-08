# Streaming ASR

The WebSocket gateway detects speech with Silero, discovers workers through etcd and forwards utterances to Sherpa over gRPC. Start with the [single-command native end-to-end test](docs/GATEWAY_E2E.md). The [wire contract](docs/STREAMING_CONTRACT.md) gives the message order and the [G8 walkthrough](docs/GATEWAY_G8.md) maps it to code.

## Run the worker on Windows

The gateway G2 session protocol is implemented: see [run the complete gateway](#run-the-complete-gateway-on-windows) and [session protocol/debugging](docs/GATEWAY_G2.md). Read the adopted [gateway spec](docs/GATEWAY_IMPLEMENTATION_SPEC.md), [client/worker contract](docs/STREAMING_CONTRACT.md), and [G0-G9 plan](docs/IMPLEMENTATION_PLAN.md#gateway-implementation-sequence) for milestones and remaining verification.

G3 adds independently testable audio framing, pre-roll, byte budgets and exact worker-packet reconstruction. See the [audio ownership walkthrough](docs/GATEWAY_G3.md). G5 composes these components into the session pipeline.

G4 adds a pinned Silero ONNX adapter and bounded two-thread VAD coordinator, with real shared-model/session-isolation checks. See [VAD setup and debugging](docs/GATEWAY_G4.md). G5 adds speech segmentation; G8 supplies production dependency composition.

G5 adds speech boundary/utterance management and supervised audio/VAD/worker-flow composition, tested with explicit fake allocator/worker dependencies. See [utterance flow and debugging](docs/GATEWAY_G5.md).

G6 adds the real worker gRPC adapter and bounded reusable channels, verified against the unchanged worker server and a real Sherpa WAV run. See [worker integration and debugging](docs/GATEWAY_G6.md).

G7 adds discovery, status polling and admission. G8 connects the complete pipeline and graceful drain. G9 compares direct gRPC with the full gateway. See the [live baseline and discovery failure diagnosis](docs/GATEWAY_E2E.md) and [benchmark methodology](docs/GATEWAY_BENCHMARK.md).

With Python 3.11 and `uv` installed, run from the repository root.

```powershell
uv sync --all-packages
uv run python tools/generate_contracts.py
```

Download the English CPU model and fixture from the pinned upstream model revision.

```powershell
$source = 'https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/resolve/d42f2d9f7ca24806fb667456a18a9f1b60f70d16'
$model = 'models/zipformer-en-20m'
New-Item -ItemType Directory -Force $model | Out-Null
$files = @(
    'tokens.txt',
    'encoder-epoch-99-avg-1.onnx',
    'decoder-epoch-99-avg-1.onnx',
    'joiner-epoch-99-avg-1.onnx'
)
foreach ($file in $files) {
    Invoke-WebRequest "$source/$file" -OutFile "$model/$file" -ErrorAction Stop
}
Invoke-WebRequest "$source/test_wavs/0.wav" -OutFile "$model/0.wav" -ErrorAction Stop
uv run --package asr-worker asr-worker --model-dir $model
```

Use `--max-pending-audio-ms` to change how much PCM can wait for inference per utterance. The default is 1,000 ms. If a chunk would exceed the limit, the worker fails the utterance with `RESOURCE_EXHAUSTED`.

The worker decodes ready streams in FIFO batches. Configure the limit with `--max-batch-size` (default 4) and the intentional wait with `--batch-wait-ms` (default 0). Use `--capacity` to admit more than one stream at a time.

In a second PowerShell terminal at the repository root, run:

```powershell
uv run --package asr-worker asr-smoke models/zipformer-en-20m/0.wav --expect-contains "yellow lamps"
```

The sample is LibriSpeech `test-clean` clip `1089-134686-0001`, distributed under [CC BY 4.0 by OpenSLR](https://www.openslr.org/12). The [upstream model revision](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/commit/d42f2d9f7ca24806fb667456a18a9f1b60f70d16) includes the fixture and reference transcript. The smoke check verifies that the stream emits nonempty partial and final transcripts and looks for a known phrase. It is a functional check on one utterance.

## Run the complete gateway on Windows

G8's production CLI requires the pinned Silero model, a local etcd v3 JSON gateway and a registered worker. See [the complete Windows walkthrough](docs/GATEWAY_G8.md#run-manually-on-windows), including prerequisite models and separate terminal commands. Missing model configuration fails clearly; unavailable discovery/workers make readiness false while the running HTTP process remains live.

If `uv` is not on PATH, bootstrap it into the existing venv, then synchronize all locked project dependencies. `--inexact` preserves the bootstrapped uv tool itself in that venv.

```powershell
& .\.venv\Scripts\python.exe -m pip install uv
& .\.venv\Scripts\uv.exe sync --all-packages --locked --inexact
& .\.venv\Scripts\python.exe tools/generate_contracts.py
```

Start etcd, then the worker in its own terminal:

```powershell
& .\.venv\Scripts\python.exe -m asr_worker.main --model-dir models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 --etcd-endpoint http://127.0.0.1:2379 --metrics-port 9108 --log-level DEBUG
```

Start the gateway in another terminal:

```powershell
& .\.venv\Scripts\python.exe -m asr_gateway.main --config services/gateway/config.example.yaml
```

In a client terminal:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health/live
Invoke-RestMethod http://127.0.0.1:8000/health/ready
& .\.venv\Scripts\python.exe -m asr_gateway.smoke models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --expect-contains 'yellow lamps'
Invoke-RestMethod http://127.0.0.1:8000/metrics
```

Expect ready 200 once VAD, synchronized discovery and a fresh eligible worker are available; otherwise readiness returns 503 with reasons. PowerShell 7 supports `Invoke-WebRequest ... -SkipHttpErrorCheck`; Windows PowerShell 5.1 reports 503 as an exception. Override settings using environment variables, for example `$env:ASR_GATEWAY_PORT = '8001'`. Ctrl+C begins application drain before WebSocket teardown and retains physical native cleanup until safe completion.

## Check gateway audio framing without inference

After syncing the updated lockfile, run this G3 check from the repository root:

```powershell
& .\.venv\Scripts\python.exe tools/check_gateway_audio.py models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --config services/gateway/config.example.yaml
```

It compares the real WAV samples with reconstructed worker packets by SHA-256, exercises VAD-only tail padding and verifies zero retained PCM after cleanup. It runs no VAD model or ASR inference and makes no network calls. Set ASR_GATEWAY_LOG_LEVEL to DEBUG to trace sample ranges and retained byte counts. See [G3](docs/GATEWAY_G3.md) for debugger steps and accounting limits.

## Check native gateway VAD

```powershell
& .\.venv\Scripts\uv.exe sync --all-packages --locked --inexact
& .\.venv\Scripts\python.exe tools/download_silero.py
& .\.venv\Scripts\python.exe tools/check_gateway_vad.py models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --config services/gateway/config.example.yaml
```

The downloader verifies the pinned model and license hashes. The check compares sequential/concurrent speech and silence probabilities and verifies zero remaining VAD jobs, sessions and PCM. It runs actual VAD inference; ASR and WebSocket speech segmentation remain later integrations. See [G4](docs/GATEWAY_G4.md) for cancellation ownership, logs, tests and debugger steps.

## Check gateway utterance flow with fakes

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_gateway_segmentation.py tests/test_gateway_utterances.py tests/test_gateway_speech_pipeline.py
```

These deterministic tests cover onset/endpoint timing, continued input during allocation, acceptance gating, overlap, final-plus-success ordering, failures/cancellation, deadlines and exact raw PCM cleanup. Add --log-cli-level=INFO to see lifecycle events. The [G5 guide](docs/GATEWAY_G5.md) maps the code, breakpoint exercises and commit groups. No worker RPC runs in these tests.

## Check the gateway adapter with a real worker

First terminal, from the repository root:

```powershell
& .\.venv\Scripts\python.exe -m asr_worker.main --model-dir models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 --log-level DEBUG
```

Second terminal:

```powershell
& .\.venv\Scripts\python.exe tools/check_gateway_worker.py models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --expect-contains 'yellow lamps' --log-level DEBUG
```

Use an idle worker. This diagnostic connects directly through the new gateway adapter: acceptance, paced PCM, concurrent partials, Finish/half-close, final plus OK, then status confirming zero occupied slots. Status and recognition reuse one channel, closed on exit. It does not run a WebSocket, VAD or discovery. Adjust both model paths if your downloaded folder differs. See [G6](docs/GATEWAY_G6.md) for tests, cancellation and VS Code breakpoints.

## Register with etcd

Once a local etcd server is running and the worker is registered as below, inspect G7 discovery/placement without starting a WebSocket pipeline:

```powershell
& .\.venv\Scripts\python.exe tools/check_gateway_scheduler.py --allocations 4 --log-level DEBUG
```

This diagnostic accepts/cancels four streams without audio, checks eventual worker occupancy zero and closes its channels/jobs. Use idle diagnostic workers. See [G7](docs/GATEWAY_G7.md) for live-etcd tests, defaults and breakpoint exercises.


To enable discovery, point the worker at a local etcd v3 server with its HTTP gateway enabled:

```powershell
uv run --package asr-worker asr-worker --model-dir $model --etcd-endpoint http://127.0.0.1:2379
```

The worker reports `STARTING` until the listener and registration are ready. It registers under `/streaming-asr/v1/workers/<instance_id>`. The value contains the process instance ID and the gRPC address used by callers. The listener defaults to loopback. When using a wildcard `--bind-host`, supply a reachable `--advertise-address` such as `worker.local:50051`.

The provisional defaults are a 5 second lease, renewal every 1 second, a 1 second etcd request timeout, and 30 seconds for gRPC drain. The watchdog checks for an outstanding native call every 0.25 seconds and triggers drain if it has run for 2 seconds. These settings have corresponding CLI flags. The drain deadline bounds RPC grace. A native call still owns its stream until it returns, and a permanently stuck call requires a process supervisor restart.

## Inspect worker metrics and logs

The [worker flow walkthrough](docs/WORKER_FLOW.md) maps the HLD to functions, explains the runtime events, and provides commands for following a WAV request through the worker.

Enable loopback metrics and detailed queue logs for a local run:

```powershell
uv run --package asr-worker asr-worker --model-dir $model --metrics-port 9108 --log-level DEBUG
```

Scrape the endpoint from a second terminal while streaming the WAV:

```powershell
Invoke-RestMethod http://127.0.0.1:9108/metrics
```

All metric names start with `asr_worker_`. Gauges use the same worker state as `GetStatus` for capacity, occupied slots, pending PCM bytes, ready queue depth, and active batch size. `native_in_flight_seconds` shows the age of the current native call and is zero when idle.

| Metric suffix | What one observation measures |
|---|---|
| `batch_size` | Number of streams selected for one submitted decode batch. |
| `ready_queue_wait_seconds` | Time from a stream entering the ready queue to dispatch, for each selected stream. |
| `batch_execution_seconds` | Time from dispatch to the executor result, including transcript and readiness reads. |
| `first_partial_seconds` | Time from receipt of the first valid audio chunk to writing the first nonempty partial. |
| `finalization_seconds` | Time from a valid finish message to writing the final snapshot. |

Counters track recognized RPC outcomes, decode batch outcomes, completed decode steps across streams, and native stalls. The latency histograms describe the worker side of the RPC. The benchmark client measures its own end to end latency. JSON logs carry instance and utterance IDs for correlation. Metric labels only use fixed values for outcomes, status codes, and histogram buckets.

## Benchmark the gateway and worker paths

The [G9 benchmark guide](docs/GATEWAY_BENCHMARK.md) defines deployment manifests, absolute audio pacing, concurrency profiles, metric semantics, raw measurements and remaining gates. Run the single-session comparison after the G8 services are ready and the manifest matches their actual settings:

```powershell
& .\.venv\Scripts\python.exe tools/benchmark_gateway.py --wav models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --deployment tools/gateway-benchmark.example.json --output outputs/gateway/g9-live-single.json --concurrency 1 --scenarios burst
```

The tool never substitutes fake discovery or changes running services. The separate test-only native diagnostic harness uses an explicitly simulated registry; those reports do not prove live-etcd behavior.

## Benchmark the standalone worker

See the [W12 benchmark](docs/WORKER_BENCHMARK.md) for the Windows runner, metric definitions, and measured results.

## Benchmark results and verification

The measurements below were collected on a local Windows laptop (AMD Ryzen 5 5600H, 12 logical CPUs, about 7.35 GiB visible RAM). They are engineering baselines for this machine and workload, not production capacity claims. First-partial latency is measured from annotated speech onset when stated. Paced wall RTF includes real-time audio delivery; it is not model-compute RTF.

### Model execution

The current worker uses the INT8 encoder, FP32 decoder and joiner, and two native compute threads. In a paired three-run comparison with the same settings except encoder precision:

| Clip | FP32 processing mean | INT8 encoder mean | Processing time reduction | WER, both modes |
|---|---:|---:|---:|---:|
| `0.wav` (6.625 s) | 368.9 ms | 268.0 ms | 27.4% | 22.22% |
| `1.wav` (16.715 s) | 822.9 ms | 628.5 ms | 23.6% | 4.17% |

The paired comparison found no WER change on these two clips. These are small samples, not a corpus-level accuracy claim. See the [model investigation and raw reports](docs/MODEL_OPTIMIZATION_ANALYSIS.md).

### Standalone worker

The W12 gRPC benchmark tested one, two, and four simultaneous streams, batch caps of one and four, and zero or 40 ms batching wait. All 30 utterances succeeded, with 9.09% WER across the two fixture recordings. With four synchronized streams, a 40 ms wait filled batches of four and reduced worker CPU from 43.8% to 34.5% of one logical CPU (21.2% lower) versus decoding each stream individually; throughput was 0.339 versus 0.338 utterances/second. This result applies to that synchronized workload and wait policy.

The benchmark also verified actual batch distributions, queue wait, first partial, finish-to-final latency, throughput, CPU, memory, and cleanup. The detailed [W12 results](docs/WORKER_BENCHMARK.md) link the [machine-readable report](outputs/benchmark/zipformer-worker-w12.json). Separately, 64 worker protocol and lifecycle tests passed; the W12 document lists the covered invariants and integration checks.

### Live gateway and worker

The live G9 path used WebSocket, real etcd discovery, Silero VAD, worker gRPC, and Sherpa inference. Across 15 sessions per path, direct gRPC first-partial latency ranged from 2.004 to 2.038 s; the gateway path ranged from 1.247 to 1.275 s. All measured sessions completed and cleaned up. The gateway and direct paths receive differently segmented audio, so this is not evidence that the gateway makes identical model input faster. The candidate 300 ms first-partial target was not met. See the [G9 live review](docs/GATEWAY_E2E.md) and its linked raw reports.

The later five-trial GO0-A profile measured mean speech-onset-to-first-partial of 2,019.8 ms for direct worker gRPC and 1,251.1 ms for the gateway path, with 5/5 successful trials on each. Because VAD changes the worker's input boundaries, treat these as path measurements, not a controlled gateway-speedup comparison. Profiling found small mean queue and RPC stages in this single-client run; it did not justify an optimization by itself. The [GO0-A report](docs/GATEWAY_GO0_A.md) records stage timings, warnings, the exact workload, and the [raw summary](outputs/gateway/go0-a-20261208-185632/summary.json). GO0-A instrumentation is complete, but the broader GO0 audio-capture, corpus, and instrumentation-overhead gates remain open.

### Concurrency results

These runs reused one or two LibriSpeech recordings and local hardware. Short bursts and repeated-input soak tests answer different questions; neither predicts 10,000-user capacity.

| Workload | Outcome | Selected measurements |
|---|---|---|
| 1, 2, and 4 clients; one worker | All sessions succeeded on direct and gateway paths | Gateway first-partial P50: 1,264.8 / 1,277.1 / 1,283.1 ms; WER 16.67% on `0.wav` |
| 8-client burst; one worker | 8/8 succeeded on both paths | Gateway first-partial P50/P95 1,305.4/1,334.6 ms; effective batch 2.71 |
| 8-client repeated-input soak; one worker | 8/8 sessions and 72 finals | First-partial P50/P95 1,301.2/1,331.2 ms; WER 16.67% |
| 8-client burst on `1.wav`; one worker | 8/8 sessions and 8 finals | First-partial P50/P95 988.1/1,017.3 ms; WER 4.17% |
| 16-client burst; one worker | 16/16 succeeded | First-partial P50/P95 1,334.2/1,396.0 ms; WER 16.67% |
| 16-client, 60-second soak; one worker | First attempt failed; a repeat completed 16/16 sessions and 144 utterances | Successful repeat first-partial P50/P95 1,312.1/1,375.6 ms; pacing warnings and late chunks were recorded |
| 16-client, 60-second soak; two workers | 16/16 sessions and 144/144 utterances completed | First-partial P50/P95 1,343.5/1,367.5 ms; higher CPU and memory than one worker |
| 64-client burst; one or two workers | Both runs failed 0/64 sessions | Traces implicated gateway allocation/session capacity and deadlines; these runs did not establish worker inference capacity |

The [concurrency report](docs/GATEWAY_CONCURRENCY_BASELINE.md) links the raw results, including initial failures and successful repeats, CPU/memory, queue samples, pacing lateness, WER, and cleanup. At 16-client load, one-worker repeated runs varied; the earlier failure is retained rather than hidden. The 64-client results are failures, not a scaling claim.

### Test and evidence status

- Worker protocol/lifecycle: 64 tests passed for the W12 exit gate; the real model also completed its standalone multi-stream gRPC workload.
- Gateway integration: the G9 review records a 313-test full-suite run before its final verification addition, followed by 41 focused tests; GO0-A later passed 44 focused profiling and gateway tests, plus Ruff and mypy checks.
- Live checks: real etcd registration/discovery, worker gRPC, gateway WebSocket smoke tests, transcript output, idle cleanup, and registry expiry were exercised as recorded in the linked reports.
- Performance work is not a full optimization result: no representative corpus WER, instrumentation-on/off overhead comparison, production capacity test, or 10k-stream test has been completed. The full GO0 evidence gate and the 300 ms first-partial target remain open.

Use the linked reports as the source of truth for exact settings, raw distributions, failure details, and reproduction commands. Do not compare paced wall RTF with unpaced model-compute RTF.

## Run the worker tests

```powershell
uv run pytest -q
```

The tests use a deterministic recognizer behind the same local gRPC API. Model files are required only for the separate WAV smoke check.

With an etcd test server running, exercise the real lease API:

```powershell
$env:ASR_TEST_ETCD_ENDPOINT = 'http://127.0.0.1:2379'
uv run pytest -q tests/test_etcd_registrar.py
```
