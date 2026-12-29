# Setup and local run

These steps run the full local path on Windows: etcd -> worker -> gateway -> WAV smoke client. Run commands from the repository root.

For **NVIDIA Nemotron Speech Streaming 0.6B** model-only evaluation, see the separate [Nemotron setup guide](NEMOTRON_SETUP.md). The deployed pipeline below still uses Zipformer; no Nemotron worker integration is implied.

## Requirements

- Python 3.11
- The project model files: Sherpa-ONNX streaming Zipformer and Silero VAD v5.1.2
- etcd 3.5 with its HTTP/JSON gateway enabled
- PowerShell

## Install dependencies

If `uv` is already installed:

```powershell
uv sync --all-packages --locked
uv run python tools/generate_contracts.py
```

If you are using the repository's `.venv` on Windows and `uv` is not on PATH:

```powershell
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install uv
& .\.venv\Scripts\uv.exe sync --all-packages --locked --inexact
& .\.venv\Scripts\python.exe tools/generate_contracts.py
```

## Get the model files

The worker now defaults to [English Zipformer 2023-06-26](https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26), using its INT8 encoder and FP32 decoder and joiner. The download below resolves a commit once and uses that revision for every file. Local model hashes are retained in benchmark evidence. Keep the files together in:

```text
models/sherpa-onnx-streaming-zipformer-en-2023-06-26/
```

Download the model and the two test clips from that revision:

```powershell
$modelId = 'csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26'
$revision = (Invoke-RestMethod "https://huggingface.co/api/models/$modelId" -ErrorAction Stop).sha
$source = "https://huggingface.co/$modelId/resolve/$revision"
$model = 'models/sherpa-onnx-streaming-zipformer-en-2023-06-26'
$files = @(
  'tokens.txt',
  'encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx',
  'decoder-epoch-99-avg-1-chunk-16-left-128.onnx',
  'joiner-epoch-99-avg-1-chunk-16-left-128.onnx',
  'test_wavs/0.wav',
  'test_wavs/1.wav',
  'test_wavs/trans.txt'
)
foreach ($file in $files) {
  $destination = Join-Path $model $file
  New-Item -ItemType Directory -Force -Path (Split-Path $destination) | Out-Null
  Invoke-WebRequest "$source/$file" -OutFile $destination -ErrorAction Stop
}
$revision | Set-Content (Join-Path $model 'download-revision.txt')
```

Model assets are local runtime files; the setup script does not add them to Git.

Download the pinned Silero asset and verify its hash:

```powershell
& .\.venv\Scripts\python.exe tools/download_silero.py
```

The gateway config expects it at `models/silero-vad-v5.1.2/silero_vad.onnx`.

## Verify the model by itself

Before starting services, run the WAV directly through Sherpa:

```powershell
& .\.venv\Scripts\python.exe tools/run_sherpa_baseline.py `
  --model-profile zipformer-en-2023-06-26 `
  --wav models/sherpa-onnx-streaming-zipformer-en-2023-06-26/test_wavs/0.wav `
  --chunk-ms 20 --paced
```

## Start the full pipeline

Start etcd in its own terminal. Set `$etcdExe` to your local etcd executable:

```powershell
$etcdExe = 'C:\path\to\etcd.exe'
$etcdData = Join-Path $env:TEMP ('asr-etcd-' + [guid]::NewGuid().ToString('N'))
& $etcdExe --name asr-local --data-dir $etcdData `
  --listen-client-urls http://127.0.0.1:2379 `
  --advertise-client-urls http://127.0.0.1:2379 `
  --listen-peer-urls http://127.0.0.1:2380 `
  --initial-advertise-peer-urls http://127.0.0.1:2380 `
  --initial-cluster asr-local=http://127.0.0.1:2380
```

Start the worker in a second terminal:

```powershell
& .\.venv\Scripts\python.exe -m asr_worker.main `
  --model-profile zipformer-en-2023-06-26 `
  --etcd-endpoint http://127.0.0.1:2379 `
  --metrics-port 9108 --log-level INFO
```

Start the gateway in a third terminal:

```powershell
& .\.venv\Scripts\python.exe -m asr_gateway.main `
  --config services/gateway/config.example.yaml
```

In a fourth terminal, check readiness and send a WAV:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health/ready
& .\.venv\Scripts\python.exe -m asr_gateway.smoke `
  models/sherpa-onnx-streaming-zipformer-en-2023-06-26/test_wavs/0.wav `
  --expect-contains 'yellow lamps'
Invoke-RestMethod http://127.0.0.1:8000/metrics
Invoke-RestMethod http://127.0.0.1:9108/metrics
```

The smoke client should receive partial and final transcript events followed by `session_ended`. For the direct worker gRPC smoke, run the worker without etcd and use:

```powershell
& .\.venv\Scripts\python.exe -m asr_worker.smoke `
  models/sherpa-onnx-streaming-zipformer-en-2023-06-26/test_wavs/0.wav `
  --expect-contains 'yellow lamps'
```

## Run tests and benchmarks

To reproduce an older 20M serving run, supply both
`--model-profile zipformer-en-20m` and its matching `--model-dir`.
The baseline keeps its historical 20M default, so select the June profile explicitly
for direct-model comparisons. See [worker model comparison](WORKER_MODEL_COMPARISON.md).

```powershell
& .\.venv\Scripts\python.exe -m pytest -q
```

For reproducible test fixtures, local etcd runs, and benchmark commands, see the linked [worker benchmark](WORKER_BENCHMARK.md), [gateway benchmark guide](GATEWAY_BENCHMARK.md), and [live end-to-end review](GATEWAY_E2E.md).
