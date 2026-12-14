# Streaming ASR

A streaming speech recognition system that carries client audio through speech detection and worker scheduling into an ASR model, then returns partial and final transcripts.

The gateway accepts WebSocket audio, detects speech with Silero VAD, and finds available workers through etcd. Workers receive utterances over gRPC and run English streaming Zipformer 2023-06-26 through Sherpa-ONNX. The project focuses on serving behavior: bounded audio, per-utterance state, admission control, inference batching, health monitoring, and measurable latency.

The gateway exposes liveness and readiness endpoints. Workers report readiness and capacity through `GetStatus`, renew etcd leases, and use an inference-stall watchdog to trigger draining. Graceful shutdown drains active work before native resources are cleaned up.

## Current worker model and measurements

The worker defaults to `zipformer-en-2023-06-26`, with an INT8 encoder, FP32 decoder/joiner and two native compute threads. `--model-profile zipformer-en-20m` plus its matching `--model-dir` selects the historical checkpoint. Profiles validate matching component files; there is no automatic fallback. The direct baseline retains its historical 20M default for reproducibility.

On 2026-12-14, each model completed nine gRPC utterances: three distinct clips repeated three times, real-time-paced in 20 ms chunks, one stream at a time, with no added leading silence. Capacity was one, batch cap four and intentional batch wait zero. A two-second excerpt warmed the worker before measurement. These are direct worker results, without gateway VAD or etcd.

| Metric | Previous 20M worker | June English worker |
|---|---:|---:|
| First partial p50 / p95, from first audio write | 2.328 / 2.969 s | 1.110 / 1.134 s |
| Corpus WER | 15.58% | 1.30% |
| Paced end-to-end RTF p50 / p95 | 1.0000 / 1.0005 | 1.0012 / 1.0057 |
| Decode-batch elapsed time / audio duration | 0.0367 | 0.0666 |
| Worker CPU, percent of one logical core | 32.2% | 38.3% |
| Sampled worker peak RSS | 145.1 MiB | 202.7 MiB |
| Successful / failed utterances | 9 / 0 | 9 / 0 |

Paced RTF includes waiting for source audio, so values near one do not measure spare inference capacity. Decode-batch RTF excludes input feeding, pacing and transport. The June model recognized the opening words in all three source clips; its remaining error was `DISHONORED` versus reference `DISHONOURED`. The 8 kHz clip was resampled once to 16 kHz for both models. These small local measurements do not establish broad accuracy or sustainable concurrency. See [worker model comparison](docs/WORKER_MODEL_COMPARISON.md) for raw evidence, timing definitions and reproduction commands.

The replacement passed 343 regression tests with zero skips, including native Silero/Sherpa and real-etcd checks. A separate four-stream native worker check completed 4/4 utterances with 0% WER and returned all inference ownership to idle. These checks establish local integration behavior, not a production capacity target.

Start the worker from the repository root:

```powershell
& .\.venv\Scripts\python.exe -m asr_worker.main --model-profile zipformer-en-2023-06-26 --metrics-port 9108 --log-level INFO
```

Zipformer is the model architecture; the dated checkpoint supplies its trained weights. ONNX is the export format. Sherpa-ONNX provides speech feature extraction, streaming state, decoding and result APIs; ONNX Runtime executes the exported neural-network graphs. Changing the checkpoint does not replace the runtime. See the [Sherpa-ONNX overview](https://k2-fsa.github.io/sherpa/onnx/index.html) and [ONNX Runtime documentation](https://onnxruntime.ai/docs/).

## How the system was built and tested

1. **Start with a WAV and the model.** `tools/run_sherpa_baseline.py` fed 20 ms audio chunks directly into Sherpa-ONNX. This established the reference for model compute time, real-time factor (RTF), first partial, and word error rate (WER). The original FP32, one-thread setup averaged 412.6 ms of unpaced processing (RTF 0.0623) across three runs, with 22.22% WER. Its paced first partial arrived about 1.96 seconds after annotated speech onset.

2. **Put the model behind a worker.** A bidirectional gRPC service, explicit utterance lifecycles, atomic capacity admission, bounded audio buffers, and a dedicated inference executor formed the worker. `asr_worker.smoke` verified partial and final transcripts; 64 lifecycle and protocol tests covered acceptance, ordering, cancellation, cleanup, and draining. `tools/benchmark_worker.py` exercised five one-, two-, and four-stream batching configurations: all 30 utterances completed, with 9.09% WER on the benchmark references.

3. **Add the gateway and discovery.** The gateway was built in testable pieces: WebSocket sessions and audio framing, VAD, utterance segmentation, worker gRPC, then etcd discovery and full runtime composition. Component tests use controlled fakes where useful; native checks use the real Silero and Sherpa models. A 313-test full project run and later focused 41- and 44-test runs verified successive integration and profiling changes. Live end-to-end runs verified the WebSocket-to-transcript path with etcd and workers running as separate processes. A 16-client, 60-second run across two workers completed 144 of 144 utterances.

4. **Measure and tune the model and scheduler.** Paired tests compared FP32 with an INT8 encoder at the same two-thread setting. Unpaced processing RTF improved by 24-27%, with no measured WER change. `tools/benchmark_gateway.py` and the W12 worker benchmark measured client latency, WER, CPU/memory, queue time, and batch behavior.

## Measured improvements

The figures below retain the earlier 20M model experiments. They describe a different checkpoint from the current worker comparison above.

![Model RTF before and after INT8 encoder quantization](docs/assets/model-rtf-before-after.svg)

![Worker CPU use before and after four-stream batching](docs/assets/worker-batching-cpu-before-after.svg)

INT8 encoder quantization reduced unpaced model processing time by 24-27%, with measured WER unchanged. In the synchronized four-stream worker workload, batching reduced average CPU use by 21.2% while throughput stayed about the same (0.338 to 0.339 utterances per second). The benchmark guides include configurations and raw reports.

## Run and explore

- [Setup and local run instructions](docs/SETUP.md)
- [Worker flow and standalone benchmark](docs/WORKER_FLOW.md) | [W12 results](docs/WORKER_BENCHMARK.md)
- [Current worker model comparison](docs/WORKER_MODEL_COMPARISON.md) | [Configurable direct-model baseline](docs/MODEL_COMPARISON.md)
- [Gateway implementation walkthrough](docs/GATEWAY_G8.md) | [live end-to-end results](docs/GATEWAY_E2E.md)
- [Concurrency measurements](docs/GATEWAY_CONCURRENCY_BASELINE.md) | [model optimization analysis](docs/MODEL_OPTIMIZATION_ANALYSIS.md)
- [Architecture](docs/ARCHITECTURE.md) | [client/worker streaming contract](docs/STREAMING_CONTRACT.md)

Benchmarks use local CPU hardware and LibriSpeech reference audio. RTF in the chart is model-compute RTF; paced end-to-end RTF is reported separately in the benchmark documents.
