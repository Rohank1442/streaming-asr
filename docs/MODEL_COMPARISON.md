# Configurable direct-model comparisons

**Next evaluation:** [P0 Nemotron model plan](NEMOTRON_EVALUATION_PLAN.md). The profiles and commands below describe the implemented Zipformer baseline. No Nemotron profiles or new runtime dependencies are implemented yet.

The standalone baseline accepts `--model-profile`. This selects matching component
filenames and a default directory. An explicit `--model-dir` overrides only the
directory. The default remains `zipformer-en-20m`; selecting another profile never
falls back to those weights. The worker now defaults to the June profile, using
the same profile definitions; see [worker measurements](WORKER_MODEL_COMPARISON.md).

| Profile | Directory under `models/` | Component suffix |
|---|---|---|
| `zipformer-en-20m` | `sherpa-onnx-streaming-zipformer-en-20M-2023-02-17` | `epoch-99-avg-1` |
| `zipformer-en-2023-06-26` | `sherpa-onnx-streaming-zipformer-en-2023-06-26` | `epoch-99-avg-1-chunk-16-left-128` |

`--precision int8-encoder` selects an INT8 encoder with FP32 decoder and joiner;
`--precision fp32` selects all FP32 files. The evaluation WAV stays fixed when
changing profiles. Report fields identify the profile, directory and actual files.

## Download the June English model

Source: [Sherpa's official model guide](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html).
Run from the repository root in a network-enabled PowerShell terminal. The API
lookup pins the download to its returned commit, and the manifest records local
SHA-256 values. Those hashes record provenance; they are not independent vendor
checksum verification. Existing files are preserved and require an explicit choice
before replacement.

```powershell
$modelId = 'csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26'
$revision = (Invoke-RestMethod "https://huggingface.co/api/models/$modelId" -ErrorAction Stop).sha
$modelDir = 'models/sherpa-onnx-streaming-zipformer-en-2023-06-26'
$files = @('tokens.txt', 'encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx', 'decoder-epoch-99-avg-1-chunk-16-left-128.onnx', 'joiner-epoch-99-avg-1-chunk-16-left-128.onnx')
New-Item -ItemType Directory -Path $modelDir -Force | Out-Null
foreach ($file in $files) {
    $destination = Join-Path $modelDir $file
    if (Test-Path -LiteralPath $destination) { throw "File already exists: $destination" }
    Invoke-WebRequest "https://huggingface.co/$modelId/resolve/$revision/$file" -OutFile "$destination.partial" -ErrorAction Stop
    Move-Item -LiteralPath "$destination.partial" -Destination $destination -ErrorAction Stop
}
@{ model_id = $modelId; revision = $revision; files = @($files | ForEach-Object { Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $modelDir $_) }) } | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $modelDir 'download-manifest.json')
```

## Run the same WAV on either model

```powershell
& .\.venv\Scripts\python.exe tools/run_sherpa_baseline.py --model-profile zipformer-en-20m --chunk-ms 20 --paced --json-out outputs/baseline/20m-model-check.json
& .\.venv\Scripts\python.exe tools/run_sherpa_baseline.py --model-profile zipformer-en-2023-06-26 --chunk-ms 20 --paced --json-out outputs/baseline/june-model-check.json
```

Use `--wav` to select `1.wav` from the original model's `test_wavs` directory.
The original `8k.wav` needs a single shared 16 kHz resampling before both runs;
the baseline deliberately validates mono 16 kHz PCM16 input. Keep reference text
beside the selected WAV as `trans.txt`, with entries keyed by WAV filename.

Compare opening-word omissions, WER, first partial from audio input start, native
decode timings and total processing. Use normal runtime without breakpoints.
These direct-model runs use no registry, no gateway and no worker. One fresh
recognizer/stream is created per invocation; no warm-up is excluded. Native local
references are released at function completion and the process exits afterward.
Record hardware, versions and model hashes with any retained comparisons.

## Verification status, 2026-12-14

The profile configuration has focused tests for both precisions, CLI directory
selection, fixed evaluation audio, invalid profiles and missing-file rejection.
Verification: 11 focused tests passed, Ruff lint/format checks passed, and mypy
passed for the baseline module. A paced native run of the default profile returned
the original transcript and 22.22% WER. Evidence is in
`outputs/baseline/model-profile-check-20261214/`, including installed versions,
hardware information, model/input hashes and the failed June startup log.
The initial June-model check was blocked because its weights were absent and
shell requests to Hugging Face failed DNS resolution (`No such host is known`).
The owner resolved this by downloading the files; completed results follow.

### Completed native follow-up

The owner subsequently downloaded the June weights and ran `0.wav`, producing
`outputs/baseline/june-model-check.json`. The same input without synthetic leading
silence now matches its reference, with the first partial at 1.1216 seconds from
audio input start. Two empty decode results precede the first word; empty early
results do not themselves demonstrate lost opening words.

The other two local clips were then compared using both profiles: greedy search,
INT8 encoder/FP32 decoder and joiner, two native threads, 20 ms paced input,
fresh recognizers and no artificial leading silence. `8k.wav` was resampled once
with FFmpeg and the same resulting PCM was used for both profiles.

| Clip | 20M WER | June WER | June opening |
|---|---:|---:|---|
| `0.wav` (owner's run; earlier 20M baseline) | 22.22% | 0% | AFTER EARLY NIGHTFALL |
| `1.wav` | 4.17% | 2.08% | GOD AS A DIRECT CONSEQUENCE |
| `8k.wav` resampled | 54.55% | 0% | YET THESE THOUGHTS |

The June `1.wav` transcript differs only by DISHONORED versus DISHONOURED.
Evidence, input/model hashes, environment and the reproducible runner are in
`outputs/baseline/zipformer-model-comparison-20261214/`. This small set supports
the June checkpoint as a candidate for addressing opening-word deletions; it
does not establish broad accuracy or sustainable serving capacity.

First partials from file-input start were 1.3716 versus 1.3585 seconds for `1.wav`,
and 3.0662 versus 1.2911 seconds for resampled `8k.wav` (20M versus June).
Summed native decode time was 1.172 versus 14.728 seconds for `1.wav`, and 1.493
versus 3.382 seconds for resampled `8k.wav`. These are single observations on a
shared host, without controlled resource-isolation or memory sampling. Retain
the raw pacing trace when interpreting timing; this is a recognition comparison,
not a capacity benchmark. Subsequent worker adoption is recorded in
[worker measurements](WORKER_MODEL_COMPARISON.md).

For debugging configuration, pause inside `load_recognizer` after `paths` is
built. Inspect `model_profile` and each path; the June profile must contain
`chunk-16-left-128` in all three component names. Do not interpret paused run
timings as performance measurements.

The profile definitions now live in the worker's `model_profiles.py` and are
consumed by both tools. Commit the worker profile module together with the
baseline wrapper; the baseline no longer duplicates those definitions.
