# NVIDIA Nemotron Speech Streaming setup (standalone evaluation)

Run these commands from the Windows project root. NVIDIA Nemotron Speech Streaming English 0.6B is a cache-aware streaming ASR model available as 80 ms and 160 ms Sherpa-ONNX INT8 exports. This guide sets up the **model-only** evaluation, not the full gateway/worker deployment. The current serving model remains Zipformer until selection and integration are approved.

## 1. Prerequisites

- Python 3.11 and PowerShell; complete the [project dependency setup](SETUP.md#install-dependencies) and download the June Zipformer reference WAVs using [model setup](SETUP.md#get-the-model-files).
- Keep the existing `.venv` and pinned dependencies unchanged. The prior accuracy diagnostics succeeded using isolated Sherpa-ONNX 1.13.5, but the pinned 1.12.29 runtime produced inaccurate Nemotron transcripts.
- Free at least 2560 MiB of physical RAM before native model admission (prefer 3 GiB or more before verification), with several GiB of free disk for the archive and extracted files. The verifier retains the 384 MiB emergency stop. Do not treat the compressed archive size as runtime RAM usage or bypass the guard.
- Review the [official Sherpa-ONNX model guide](https://k2-fsa.github.io/sherpa/onnx/nemo/nemotron-streaming.html) and [NVIDIA model card and license](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b).

## 2. Create the isolated runtime

```powershell
$python = '.\.venv-nemotron-diagnostic\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python)) {
    & .\.venv\Scripts\python.exe -m venv .venv-nemotron-diagnostic
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed' }
}

& $python -m pip install --only-binary=:all: `
    'numpy==1.26.1' 'sherpa-onnx==1.13.5'
if ($LASTEXITCODE -ne 0) { throw 'Nemotron runtime installation failed' }
```

This environment is ignored by Git. The pinned project `.venv` and lockfile do not change.

## 3. Download and verify one export

Start with 160 ms to limit the evaluation to a single model. Change `$stride` to 80 to verify the other export separately. The verifier stages components and records their local hashes; keep existing archives and extracted model receipts intact.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $python = '.\.venv-nemotron-diagnostic\Scripts\python.exe'
    $stride = 160
    $name = "sherpa-onnx-nemotron-speech-streaming-en-0.6b-${stride}ms-int8-2026-04-25.tar.bz2"
    $base = 'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models'
    New-Item -ItemType Directory -Force -Path models | Out-Null
    $archive = Join-Path models $name
    if (!(Test-Path -LiteralPath $archive)) {
        $partial = "$archive.partial"
        $resume = @()
        if (Test-Path -LiteralPath $partial) { $resume = @('--continue-at', '-') }
        & curl.exe --fail --location --retry 2 @resume --output $partial "$base/$name"
        if ($LASTEXITCODE -ne 0) { throw 'Download failed; partial preserved' }
        Move-Item -LiteralPath $partial -Destination $archive -ErrorAction Stop
    }

    $available = & $python -c 'from tools.windows_process_stats import available_system_memory_bytes as a; print(a() // 1048576)'
    if ($LASTEXITCODE -ne 0 -or [int]$available -lt 2560) {
        throw "Available RAM: $available MiB; need 2560 MiB. Archive preserved."
    }
    $batch = "outputs/baseline/nemotron-verify-${stride}ms-$(Get-Date -Format yyyyMMdd-HHmmss)"
    & $python -m tools.check_nemotron_model `
        --stride-ms $stride --runtime-version 1.13.5 --output-directory $batch
    if ($LASTEXITCODE -ne 0) { throw "Verification failed; inspect $batch/manifest.json" }
    Write-Host "Verification passed. Evidence: $batch/manifest.json"
}
```

The smoke uses the original `0.wav` and the isolated runtime, with native CPU inference monitored in a separate process. Verify the final transcript, memory observation and status in the manifest. A smoke pass establishes compatibility for that test, not measured end-to-end latency or sustained serving capacity.

## 4. Benchmark both verified candidates when approved

Once both exports are verified and the host has sufficient memory, run the existing supervised comparison using the pinned Zipformer and the isolated Nemotron runtime. It measures paced/unpaced streams, decode timing, WER and resource observations. The current local token emission investigation takes precedence; the full suite remains deferred until approved.

```powershell
$batch = "outputs/baseline/nemotron-comparison-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\.venv\Scripts\python.exe -m tools.benchmark_nemotron_models `
    --candidate-python .\.venv-nemotron-diagnostic\Scripts\python.exe `
    --output-directory $batch --repetitions 5
```

Inspect `$batch/summary.json` and the native process reports. A run blocked by RAM is incomplete evidence, not a failed transcription or a reason to reduce the memory threshold. Use the [evaluation plan](NEMOTRON_EVALUATION_PLAN.md) for the benchmark protocol and [token emission plan](TOKEN_EMISSION_LATENCY_PLAN.md) for the active investigation. For the working end-to-end server, use the existing [Zipformer full-pipeline setup](SETUP.md#start-the-full-pipeline); substituting a Nemotron directory in the worker command is not supported yet.
