# W12 standalone worker benchmark

## Reproduce the run

Run from the repository root on Windows. Follow the [README](../README.md) to install dependencies, generate the Protobuf bindings, and download the model weights. Use the same `$source` and `$model` values from the download block to fetch the benchmark fixtures and their references.

```powershell
$fixtures = Join-Path $model 'test_wavs'
New-Item -ItemType Directory -Force $fixtures | Out-Null
foreach ($file in @('0.wav', '1.wav', 'trans.txt')) {
    Invoke-WebRequest "$source/test_wavs/$file" -OutFile (Join-Path $fixtures $file) -ErrorAction Stop
}
uv run --package asr-worker python tools/benchmark_worker.py --model-dir $model --output outputs/benchmark/zipformer-worker-w12.json
```

Use `--repeats N` to play both clips N times per configuration. Each configuration starts a fresh worker process with the same model and OS environment as the client. The client uses loopback gRPC. The first two seconds of `0.wav` warm all slots before timing begins. The measured workload plays the full `0.wav` and `1.wav` in separate synchronized waves using 20 ms chunks. Each stream in a wave receives the same clip so streams can become ready together.

The benchmark compares a solo worker, two streams with a batch limit of two, and four streams with batch limits of one and four. The four-stream cases with a batch limit of four compare zero intentional wait with a 40 ms wait. The timed workload uses just the standalone worker and the benchmark client.

| Metric | Measurement |
|---|---|
| First partial | Client time from the first audio write to the first nonempty partial response. |
| Finish to final | Client time from writing the finish request to receiving the final. |
| Paced RTF | Client elapsed time from the first audio write to the final response divided by source audio duration. It includes source pacing. |
| Throughput | Successfully recognized utterances per second and audio seconds per measured wall second. |
| Actual batch size | Worker histogram deltas after warm-up. The integer size sum and bucket counts recover the exact distribution for sizes up to four. |
| Queue wait | Ready queue histogram deltas after warm-up. The mean uses the histogram sum and count. The p95 is the upper bound of the bucket that contains it. |
| CPU and RSS | Worker and client measured separately. CPU is process CPU time divided by wall time, as a percent of one logical core. Peak resident memory is the maximum observed at 200 ms intervals and the measurement endpoints. |
| WER | Corpus word errors divided by reference words, using case-insensitive whitespace tokenization against the supplied `trans.txt`. |

The [raw JSON](../outputs/benchmark/zipformer-worker-w12.json) records fixture and model hashes, environment and library versions, worker settings, warm-up, timings, transcripts, and per-utterance outcomes.

## Run environment

The December 2, 2026 run used an AMD Ryzen 5 5600H with 12 logical CPUs and 7.35 GiB of RAM visible to Windows build 26300. Python was 3.11.9. The runtime used `sherpa-onnx` 1.12.29, NumPy 1.26.1, `grpcio` 1.71.0, Protobuf 5.29.6, `aiohttp` 3.14.1, and `httpx` 0.28.1.

The model was `sherpa-onnx-streaming-zipformer-en-20M-2023-02-17` with the FP32 transducer files, CPU provider, and one native inference thread. Each configuration used one timed wave of `0.wav` (6.625 s) and one of `1.wav` (16.715 s) after warm-up. The worker ran with INFO logging, a 1,000 ms per-utterance pending audio cap, a 5 s inactivity deadline, and a 2 s finalization deadline.

## Results

The five configurations ran for 117.90 measured seconds in total, excluding startup and warm-up. All 30 utterances produced at least one partial and exactly one final. The worker recorded zero native stalls. WER was 9.09% in every configuration, with six word errors across 66 reference words per playback of the two clips.

| Streams / batch cap / wait (ms) | Successful / failed | Runtime (s) | Mean batch size | Batch counts for sizes 1/2/3/4 | Audio s/wall s | Utterances/s |
|---|---:|---:|---:|---|---:|---:|
| 1 / 1 / 0 | 2 / 0 | 23.46 | 1.00 | 76/0/0/0 | 0.995 | 0.085 |
| 2 / 2 / 40 | 4 / 0 | 23.57 | 2.00 | 0/76/0/0 | 1.980 | 0.170 |
| 4 / 1 / 0 | 8 / 0 | 23.67 | 1.00 | 304/0/0/0 | 3.944 | 0.338 |
| 4 / 4 / 0 | 8 / 0 | 23.63 | 1.88 | 86/13/60/3 | 3.951 | 0.339 |
| 4 / 4 / 40 | 8 / 0 | 23.57 | 4.00 | 0/0/0/76 | 3.961 | 0.339 |

| Streams / batch cap / wait (ms) | First partial p50 / p95 (s) | Finish to final p50 / p95 (ms) | Paced RTF p50 / p95 | Queue mean / p95 upper (ms) | Worker CPU (% of one core) | Worker peak RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| 1 / 1 / 0 | 1.875 / 2.312 | 54 / 76 | 1.0027 / 1.0030 | 0.0 / 1 | 12.1 | 187.6 |
| 2 / 2 / 40 | 1.851 / 2.328 | 110 / 141 | 1.0077 / 1.0095 | 0.0 / 1 | 20.3 | 194.5 |
| 4 / 1 / 0 | 1.883 / 2.443 | 133 / 166 | 1.0103 / 1.0181 | 34.1 / 100 | 43.8 | 191.4 |
| 4 / 4 / 0 | 1.875 / 2.354 | 117 / 145 | 1.0093 / 1.0149 | 10.6 / 50 | 38.9 | 207.0 |
| 4 / 4 / 40 | 1.875 / 2.360 | 101 / 125 | 1.0053 / 1.0058 | 0.5 / 1 | 34.5 | 208.0 |

At four streams, the 40 ms wait filled all 76 batches. Compared with four streams decoded individually, it reduced worker CPU from 43.8% to 34.5% of a core, lowered mean ready queue time from 34.1 ms to 0.5 ms, and increased sampled peak RSS by 16.6 MiB. The zero-wait batch case also reduced CPU and queue time. Throughput closely followed the paced input rate in all three four-stream scenarios.

The latency percentiles summarize two to eight utterances per configuration, all drawn from two distinct clips. Client pacing lag peaked at 32 ms across the run. Synchronized copies of the same clip favor full batches, so the 40 ms result applies to this workload. First-partial latency starts at the first PCM write. Evaluating the 300 ms design objective after speech onset requires speech-onset timestamps and the gateway path.

Retain the provisional defaults of capacity 1, a batch cap of 4, and zero intentional wait. The run established that the worker handled four simultaneous utterances on this workload. Applying the provisional 20% headroom policy requires the sustainable capacity and memory usage under longer runs with varied and staggered utterances.

## Standalone worker exit gate

| Check | Evidence |
|---|---|
| Protocol and lifecycle | 64 tests passed, covering acceptance, sequence and chunk-count validation, bounded audio, failure and cancellation cleanup, release, and drain. The optional live-etcd test was skipped because this run had no etcd endpoint configured. |
| Multi-stream native integration | The real Sherpa model completed every gRPC utterance. Worker metrics counted 76 batches of two and 76 batches of four in the corresponding timed scenarios. |
| Logs and metrics | A separate DEBUG run with `0.wav` logged startup, acceptance, queue and batch events, 13 partials, one final, and cleanup. Its scrape reported 22 decode steps, one successful recognition, and zero occupied slots after completion. |
| Recorded benchmark | The results above and the [raw JSON](../outputs/benchmark/zipformer-worker-w12.json) contain the configuration, workload, and measurements for all five scenarios. |
