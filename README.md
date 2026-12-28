# Streaming ASR

A streaming speech recognition system that carries client audio through speech detection and worker scheduling into an ASR model, then returns partial and final transcripts.

The gateway accepts WebSocket audio, detects speech with Silero VAD, and finds available workers through etcd. Workers receive utterances over gRPC and run English streaming Zipformer 2023-06-26 through Sherpa-ONNX. The project focuses on serving behavior: bounded audio, per-utterance state, admission control, inference batching, health monitoring, and measurable latency.

The gateway exposes liveness and readiness endpoints. Workers report readiness and capacity through `GetStatus`, renew etcd leases, and use an inference-stall watchdog to trigger draining. Graceful shutdown drains active work before native resources are cleaned up.

## Current worker model and measurements

The worker defaults to `zipformer-en-2023-06-26`, with an INT8 encoder, FP32 decoder/joiner and two native compute threads. `--model-profile zipformer-en-20m` plus its matching `--model-dir` selects the historical checkpoint. Profiles validate matching component files; there is no automatic fallback. The direct baseline retains its historical 20M default for reproducibility.

On 2026-12-29, the full gateway-to-worker path completed 11 sequential sessions with one concurrent client, 32 ms ingress/egress packetization, real etcd and diagnostics disabled. The test repeated one annotated reference recording on an AMD Ryzen 5 5600H CPU laptop with 8 GB RAM; all sessions succeeded. The 32 ms setting is experimental, not the runtime default.

| Metric | Current end-to-end result |
|---|---:|
| First-partial latency from speech onset (P50 / P95) | 707.2 / 720.6 ms |
| Endpoint-to-final latency (P50 / P95) | 50.0 / 53.0 ms |
| WER on reference audio | 0% |
| Paced RTF (P50 / P95) | 1.0000 / 1.0009 |
| Mean inference batch execution time | 24.76 ms |

Paced RTF includes waiting for source audio, so values near one do not measure spare inference capacity. Endpoint-to-final latency starts at the gateway's speech-ended event, after VAD endpoint detection. The percentiles are descriptive of this small repeated-clip test; they do not establish broad accuracy, sustainable concurrency or the 300 ms first-partial target. See [single-client latency measurements](docs/SINGLE_CLIENT_LATENCY_PLAN.md#6-december-29-initial-measurement-results) and [raw benchmark evidence](outputs/gateway/single-client-latency-20261229-000141/A-baseline-off/default.json). The historical 2026-12-14 direct-worker benchmark (three distinct clips repeated three times) recorded 1.30% corpus WER; see [worker model comparison](docs/WORKER_MODEL_COMPARISON.md) for its complete measurements and reproduction commands.

The current model integration passed 343 regression tests with zero skips, including native Silero/Sherpa and real-etcd checks. A separate four-stream native worker check completed 4/4 utterances with 0% WER and returned all inference ownership to idle. These checks establish local integration behavior, not a production capacity target.

Start the worker from the repository root:

```powershell
& .\.venv\Scripts\python.exe -m asr_worker.main --model-profile zipformer-en-2023-06-26 --metrics-port 9108 --log-level INFO
```

Zipformer is the model architecture; the dated checkpoint supplies its trained weights. ONNX is the export format. Sherpa-ONNX provides speech feature extraction, streaming state, decoding and result APIs; ONNX Runtime executes the exported neural-network graphs. Changing the checkpoint does not replace the runtime. See the [Sherpa-ONNX overview](https://k2-fsa.github.io/sherpa/onnx/index.html) and [ONNX Runtime documentation](https://onnxruntime.ai/docs/).

## How the system was built and tested

1. **Model baseline.** `tools/run_sherpa_baseline.py` feeds 20 ms audio chunks directly into Sherpa-ONNX to measure model processing time, real-time factor (RTF), first partial, and word error rate (WER).

2. **Inference worker.** A bidirectional gRPC service manages utterance lifecycles, atomic capacity admission, bounded audio buffers, and a dedicated inference executor. `asr_worker.smoke` verifies partial and final transcripts.

3. **Gateway and discovery.** WebSocket sessions, speech detection, utterance segmentation, worker gRPC, and etcd discovery form the gateway. Integration checks exercise the live WebSocket-to-transcript path with separate gateway and worker processes.

4. **Performance measurement.** `tools/benchmark_worker.py` and `tools/benchmark_gateway.py` measure latency, WER, RTF, CPU, memory, queue time, and batch behavior.

## Run and explore

- [Setup and local run instructions](docs/SETUP.md)
- [Worker flow and standalone benchmark](docs/WORKER_FLOW.md) | [W12 results](docs/WORKER_BENCHMARK.md)
- [Current worker model comparison](docs/WORKER_MODEL_COMPARISON.md) | [Configurable direct-model baseline](docs/MODEL_COMPARISON.md)
- [Gateway implementation walkthrough](docs/GATEWAY_G8.md) | [live end-to-end results](docs/GATEWAY_E2E.md)
- [Concurrency measurements](docs/GATEWAY_CONCURRENCY_BASELINE.md) | [model optimization analysis](docs/MODEL_OPTIMIZATION_ANALYSIS.md)
- [Scaling optimization plan and December 23 bottleneck evidence](docs/SCALING_OPTIMIZATION_PLAN.md) — Phase 1A–1C packetization candidates implemented; matched diagnostic results recorded; 32/32 ms experimental baseline, sustained-load acceptance unmet.
- [P0 allocation deadline correctness](docs/ALLOCATION_DEADLINE_IMPLEMENTATION_PLAN.md) - two fixes implemented, focused tests passed; matched 32-client comparison recorded, workload gate unmet and full regression unverified.
- [Current priority: single-client latency measurement](docs/SINGLE_CLIENT_LATENCY_PLAN.md) - baseline, stage attribution and evidence-led optimization; scaling roadmap deferred.
- [Architecture](docs/ARCHITECTURE.md) | [client/worker streaming contract](docs/STREAMING_CONTRACT.md)

Benchmarks use local CPU hardware and LibriSpeech reference audio. Decode-batch RTF and paced end-to-end RTF are reported separately.
