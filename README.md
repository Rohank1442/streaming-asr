# Streaming ASR

The project includes a standalone inference worker and a WebSocket gateway composing native Silero VAD, etcd discovery, embedded scheduling and worker gRPC. See the [v1 contract](docs/STREAMING_CONTRACT.md) for audio/message order and [G8 walkthrough](docs/GATEWAY_G8.md) for end-to-end setup/debugging. [G9 benchmarking](docs/GATEWAY_BENCHMARK.md) adds direct-worker/gateway workload comparisons and native diagnostic reports, including observed admission failures and pacing limits. Live-etcd validation and the reviewed exit gate remain pending; no 10k-session or latency target is claimed.

## Run the worker on Windows

The gateway G2 session protocol is implemented: see [run the complete gateway](#run-the-complete-gateway-on-windows) and [session protocol/debugging](docs/GATEWAY_G2.md). Read the adopted [gateway spec](docs/GATEWAY_IMPLEMENTATION_SPEC.md), [client/worker contract](docs/STREAMING_CONTRACT.md), and [G0-G9 plan](docs/IMPLEMENTATION_PLAN.md#gateway-implementation-sequence) for milestones and remaining verification.

G3 adds independently testable audio framing, pre-roll, byte budgets and exact worker-packet reconstruction. See the [audio ownership walkthrough](docs/GATEWAY_G3.md). G5 composes these components into the session pipeline.

G4 adds a pinned Silero ONNX adapter and bounded two-thread VAD coordinator, with real shared-model/session-isolation checks. See [VAD setup and debugging](docs/GATEWAY_G4.md). G5 adds speech segmentation; G8 supplies production dependency composition.

G5 adds speech boundary/utterance management and supervised audio/VAD/worker-flow composition, tested with explicit fake allocator/worker dependencies. See [utterance flow and debugging](docs/GATEWAY_G5.md).

G6 adds the real worker gRPC adapter and bounded reusable channels, verified against the unchanged worker server and a real Sherpa WAV run. See [worker integration and debugging](docs/GATEWAY_G6.md).

G7 adds etcd prefix reconciliation, bounded/staggered status polling, fresh-worker eligibility, stable round robin and accepted allocation with bounded pre-audio retries. See [scheduler verification and debugging](docs/GATEWAY_G7.md). G8 connects the complete pipeline, metrics and server draining. G9 records native runs with both default and explicit diagnostic deadlines; short default bursts passed, while the broader matrix exposed admission/readiness failures. Live etcd remains pending locally.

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
