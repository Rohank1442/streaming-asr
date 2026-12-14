# Worker checkpoint replacement: English Zipformer June 2023

The serving worker now defaults to `zipformer-en-2023-06-26`. The checkpoint uses
an INT8 encoder with FP32 decoder/joiner, CPU execution and two native compute
threads. One dedicated application executor owns inference. Profile definitions
live in `asr_worker/model_profiles.py` and are also used by the direct baseline.
The old checkpoint remains selectable as `zipformer-en-20m`. Model directories
and component names are validated explicitly; missing files fail startup before
readiness. Startup logs identify the selected profile, directory and files.

This changes model selection, not worker admission, wire contracts, buffering,
batch policy, deadlines or synthetic leading audio. A homogeneous worker pool
must use compatible deployments; model identity has not been added to discovery
or the proto. The standard 660 ms finalization padding remains unchanged.

## Measured gRPC results

Recorded 2026-12-14 on an AMD Ryzen 5 5600H, 12 logical CPUs, 7.35 GiB visible RAM,
Windows build 26300 and Python 3.11.9. Versions: Sherpa-ONNX 1.12.29, NumPy 1.26.1,
grpcio 1.71.0, Protobuf 5.29.6, HTTPX 0.28.1 and aiohttp 3.14.1. Installed physical
RAM could not be queried by the sampler; raw reports retain null for that field.

Each checkpoint ran in a fresh worker process with normal settings: capacity one,
batch cap four, zero intentional batch wait, 1,000 ms pending PCM, 5 s inactivity,
2 s finalization and 2 s inference-stall threshold. The two-second opening of
`0.wav` warmed the worker before metrics were sampled. Three source clips were
each repeated three times, in sequential utterances, with 20 ms real-time pacing.
No leading silence was added. No gateway or registry participates in this direct
loopback gRPC benchmark. `8k.wav` was resampled once to mono 16 kHz PCM16 for both
checkpoints. The source clips total 28.165 seconds, repeated for 84.495 audio seconds.

| Metric | Old 20M checkpoint | June English checkpoint |
|---|---:|---:|
| Successful / failed utterances | 9 / 0 | 9 / 0 |
| First partial p50 / p95 | 2.328 / 2.969 s | 1.110 / 1.134 s |
| Finish to final p50 / p95 | 31 / 31 ms | 46 / 47 ms |
| Paced RTF p50 / p95 | 1.0000 / 1.0005 | 1.0012 / 1.0057 |
| Decode-batch elapsed time / audio seconds | 0.0367 | 0.0666 |
| Corpus WER | 15.58% | 1.30% |
| Process CPU (% of one logical core) | 32.2% | 38.3% |
| Sampled peak worker RSS | 145.1 MiB | 202.7 MiB |
| Maximum client pacing lag | 29 ms | 31 ms |
| Measured cohort duration | 84.758 s | 84.926 s |

First partial starts at the first PCM write, not annotated speech onset. Paced
RTF is `(final response time - first PCM write time) / source audio duration`.
Near-one RTF includes deliberate waiting for audio and does not establish spare
capacity. Decode-batch RTF divides the measured batch-execution histogram delta
by audio seconds. That timer includes the executor's decode/result operation and
event-loop return overhead, excludes audio feeding, and is not a complete
unpaced inference-pipeline RTF. CPU counts process CPU time divided by cohort
wall time; it is not whole-machine utilization. RSS is sampled every 200 ms and
at endpoints. Model loading, warm-up and shutdown are outside timed cohorts.

| Clip | Old WER | June WER | June first-partial median |
|---|---:|---:|---:|
| `0.wav` | 22.22% | 0% | 1.125 s |
| `1.wav` | 4.17% | 2.08% | 1.093 s |
| `8k.wav`, resampled | 54.55% | 0% | 1.109 s |

The new checkpoint recovers the opening words in all three clips. The only
remaining word error is DISHONORED versus DISHONOURED in `1.wav`. Corpus WER is
word-weighted: 36/231 edits for the old model and 3/231 for June, including all
three repeats. These are three distinct recordings, not nine independent samples.
Single-host measurements do not establish broader accuracy, a latency SLO or
sustainable concurrency. The June model uses more CPU and memory and has higher
decode-batch time; capacity remains one pending broader measurement.

A separate four-concurrent-stream check on `0.wav` succeeded 4/4 with 0% WER,
zero native stalls, and observed decode batches of sizes one through four. Mean
effective batch size was 1.872; immediate scheduling does not promise full batches.
All measured cohorts returned to zero occupied slots, pending audio, ready queue
and active batch size. The harness then terminated only its owned idle worker and
joined it. This cleanup is not evidence of graceful server drain.

Raw evidence is in `outputs/benchmark/worker-model-switch-20261214/`:
`20m.json`, `june.json`, `comparison-summary.json`, `june-four-streams.json` and
driver logs. Reports include model/input SHA-256 values, versions, settings,
commands, references, transcripts, pacing lag, CPU/RSS and cleanup. The resampled
8 kHz input is retained under `fixtures/` with its reference text. Raw reports
name the original equivalent resampling artifact used at measurement time.

The regression suite passed 343 tests with zero skips in 143.51 seconds. Both
native model paths were set (Silero VAD and June ASR), and `ASR_TEST_ETCD_ENDPOINT`
pointed to an owned private etcd 3.5.21 instance. Its process was joined after
pytest. `regression.xml`, `regression.log`, `regression-status.json` and the
native gateway report retain the results and registry context. Twenty existing
WebSocket/Uvicorn deprecation warnings were recorded. The timed worker runs
completed before tests began, avoiding concurrent regression load.

Ruff lint/format passed for all changed Python modules. Mypy passed 27 worker
and baseline modules. A broader lint probe also found existing import-order
warnings in the unchanged `grpc_service.py`, `inference_coordinator.py` and
`smoke.py`; those files were not edited for this model change.

## Reproduce the worker comparison

Run from the repository root with both model directories installed:

```powershell
$oldModel = 'models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17'
$juneModel = 'models/sherpa-onnx-streaming-zipformer-en-2023-06-26'
$clips = @("$oldModel/test_wavs/0.wav", "$oldModel/test_wavs/1.wav", 'outputs/benchmark/worker-model-switch-20261214/fixtures/8k.wav')
& .\.venv\Scripts\python.exe tools/benchmark_worker.py --model-dir $oldModel --model-profile zipformer-en-20m --solo --repeats 3 --wav $clips --output outputs/benchmark/worker-recheck-20m.json
& .\.venv\Scripts\python.exe tools/benchmark_worker.py --model-dir $juneModel --model-profile zipformer-en-2023-06-26 --solo --repeats 3 --wav $clips --output outputs/benchmark/worker-recheck-june.json
```

`--solo` uses the worker's capacity-one, max-batch-four, zero-wait policy. Omitting
it retains the historical five-scenario W12 matrix. `--wav` selects common
evaluation inputs independently of the model directory; omit it to use that
directory's `test_wavs/0.wav` and `1.wav`. Reference lookup uses each WAV's adjacent
`trans.txt`. To reconstruct the resampled clip use FFmpeg `-ar 16000 -ac 1 -c:a
pcm_s16le` once, retaining the reference text beside the result.

## Manual debugging and logs

Start the new default worker:

```powershell
& .\.venv\Scripts\python.exe -m asr_worker.main --metrics-port 9108 --log-level DEBUG
& .\.venv\Scripts\python.exe -m asr_worker.smoke models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --expect-contains 'after early nightfall'
```

Use separate terminals for server and client. In VS Code pause in `SherpaRecognizer.__init__`
after resolving `tokens, encoder, decoder, joiner`: expect `chunk-16-left-128` in
the three graph filenames. `model_loading` logs must report the June profile.
Place a logpoint at `get_result` rather than pausing a live RPC while measuring.
Use `utterance_id` to follow acceptance, first partial, final, native closure and
`capacity_released`. For the previous model, supply both its profile and directory.

## Toolkit, model and runtime

Zipformer is a neural-network architecture used here in an RNN-T speech
recognizer. The dated checkpoint is a particular trained set of encoder, decoder
and joiner weights. `.onnx` is their deployment format. Sherpa-ONNX manages
features, native stream state, decoding/search and transcript APIs. ONNX Runtime
executes the neural-network graphs. The worker manages network requests,
admission, bounded queues, batching and cleanup around those components.

See [Sherpa-ONNX](https://k2-fsa.github.io/sherpa/onnx/index.html) and
[ONNX Runtime](https://onnxruntime.ai/docs/). This replacement changes trained
weights while retaining the toolkit/runtime versions and serving architecture.

## Suggested commit groups

No commits were created. The baseline model-profile work from the previous step
was still uncommitted; group it with the new shared worker definitions so each
commit remains usable. Leave the unrelated `.vscode/` directory out of these groups.
