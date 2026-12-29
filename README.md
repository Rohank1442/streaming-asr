# Streaming ASR

A real-time streaming speech recognition system that returns partial and final transcripts from live audio, with a focus on low-latency inference, worker scheduling and concurrent stream serving.

## Quick start

### NVIDIA Nemotron (model-only evaluation)

Evaluate **NVIDIA Nemotron Speech Streaming 0.6B INT8** with the 80 ms or 160 ms export using the [Nemotron setup guide](docs/NEMOTRON_SETUP.md). The isolated Sherpa-ONNX 1.13.5 runtime is required for the verified accuracy results; the production worker still uses Zipformer and the pinned runtime.

### Full pipeline (current Zipformer worker)

**Requirements:** Python 3.11, PowerShell, etcd 3.5, Zipformer and Silero VAD model files. See [initial setup](docs/SETUP.md) to install dependencies and download the models.

Run from the repository root (adjust the etcd executable path if needed):

```powershell
& .\.venv\Scripts\python.exe tests/run_gateway_benchmark_diagnostic.py `
    --etcd-bin C:\workspace\asr-etcd-3.5.21\etcd.exe `
    --model-dir models/sherpa-onnx-streaming-zipformer-en-2023-06-26 `
    --vad-model models/silero-vad-v5.1.2/silero_vad.onnx `
    --output-directory "outputs/gateway/quickstart-$(Get-Date -Format yyyyMMdd-HHmmss)" `
    --profiles default --workers 1 --transport gateway --concurrency 1 --scenarios burst --warmup 0
```

This starts etcd, the inference worker and the gateway, runs a WAV smoke test and single-client benchmark, saves results and logs, then stops the processes it started. For a persistent local server, see [manual startup](docs/SETUP.md#start-the-full-pipeline).

## Architecture

```text
Client <-- WebSocket --> Gateway <-- gRPC --> Inference Worker
                            |                         |
                        Discovery                Registration
                            |                         |
                            +---------- etcd ---------+
```

- **Gateway:** Silero VAD, utterance segmentation, bounded audio buffers and worker allocation.
- **Worker:** atomic admission control, FIFO inference batching, independent utterance state and streaming Zipformer via Sherpa-ONNX.
- **Discovery:** etcd leases, worker health and capacity monitoring.
- **Observability:** Prometheus metrics and structured logs.

See [architecture](docs/ARCHITECTURE.md) and [streaming contract](docs/STREAMING_CONTRACT.md).

## Performance

### NVIDIA Nemotron (candidate)

| Metric | Candidate figures |
|---|---:|
| First-partial latency from speech onset (P50 / P95) | 340.2 / 370.4 ms |

### Verified Zipformer end-to-end baseline

| Metric | Measured end-to-end result |
|---|---:|
| First-partial latency from speech onset (P50 / P95) | 707.2 / 720.6 ms |
| Endpoint-to-final latency (P50 / P95) | 50.0 / 53.0 ms |
| WER on reference audio | 0% |
| Paced RTF (P50 / P95) | 1.0000 / 1.0009 |
| Mean inference batch execution time | 24.76 ms |

**Benchmark:** December 29, 2026; AMD Ryzen 5 5600H CPU, 8 GB RAM, June 2023 Zipformer (INT8 encoder, FP32 decoder/joiner), real etcd, diagnostics disabled. All 11 sequential single-client sessions succeeded on one repeated reference clip. Experimental 32 ms ingress/egress packetization is not the runtime default.

Paced RTF includes audio arrival time. Endpoint-to-final starts after VAD endpoint detection. These results do not establish general accuracy or sustainable concurrency, and the 300 ms first-partial target remains unmet.

[Benchmark evidence](outputs/gateway/single-client-latency-20261229-000141/A-baseline-off/default.json) · [Latency analysis and reproduction](docs/SINGLE_CLIENT_LATENCY_PLAN.md) · [Historical worker model comparison](docs/WORKER_MODEL_COMPARISON.md)

## Documentation

- [Live end-to-end integration](docs/GATEWAY_E2E.md) and [gateway benchmark guide](docs/GATEWAY_BENCHMARK.md)
- [Worker flow](docs/WORKER_FLOW.md), [worker benchmarks](docs/WORKER_BENCHMARK.md) and [model baseline](docs/MODEL_COMPARISON.md)
- [NVIDIA Nemotron setup guide](docs/NEMOTRON_SETUP.md)
- [Model optimization analysis](docs/MODEL_OPTIMIZATION_ANALYSIS.md) and [allocation deadline fixes](docs/ALLOCATION_DEADLINE_IMPLEMENTATION_PLAN.md)
- [Concurrency measurements](docs/GATEWAY_CONCURRENCY_BASELINE.md) and [deferred scaling roadmap](docs/SCALING_OPTIMIZATION_PLAN.md)

**Current priority:** [P0 - Token emission latency investigation](docs/TOKEN_EMISSION_LATENCY_PLAN.md). Investigate empty decode results in the existing Zipformer locally, starting with decoder source/research and standalone diagnostics. [X-ASR evaluation](docs/X_ASR_EVALUATION_PLAN.md) did not establish a latency advantage; [Nemotron evaluation](docs/NEMOTRON_EVALUATION_PLAN.md) and cloud deployment are deferred. The replay is not a new end-to-end measurement. No production model/defaults changed. The earlier model integration passed 343 regression tests; full regression after subsequent allocation fixes is unverified. Sustained 32-client operation and the 10,000-stream target remain unvalidated.
