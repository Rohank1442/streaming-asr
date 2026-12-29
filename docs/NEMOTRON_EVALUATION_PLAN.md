# P0 — Nemotron model evaluation and integration

**Priority update (2026-12-30):** Paused in favor of the [local Zipformer token emission investigation](TOKEN_EMISSION_LATENCY_PLAN.md), following the completed [X-ASR comparison](X_ASR_EVALUATION_PLAN.md). The Nemotron matched suite was blocked by insufficient available RAM; one earlier isolated-runtime Zipformer control group completed, but no matched Nemotron candidate measurements or model selection resulted. Preserve all prior results and implementation. Cloud/GPU deployment and resuming the matched suite require owner approval after the local investigation.

**Status:** Step 1 complete: both official English exports passed static and native transcript verification under isolated Sherpa-ONNX 1.13.5. The pinned runtime's 160 ms accuracy failure was resolved by the isolated newer runtime on two clips (0/66 word errors). Preliminary 80 ms smoke is slower than real time on this CPU (RTF 1.443) and needs the same 750 ms of source input as 160 ms on `0.wav`. Step 2 standalone benchmark extension implemented and offline checks passed; owner-run matched suite is pending. Production dependencies and model defaults remain unchanged. No candidate has been selected or integrated.

## Objective and scope

Reduce single-client, speech-onset-to-first-nonempty-partial latency from the measured gateway P50 of **707.2 ms** toward the candidate **300 ms P95** target. The [December 29 single-client investigation](SINGLE_CLIENT_LATENCY_PLAN.md#7-native-model-result-and-decision-evidence) found a nominal 320 ms Zipformer decode stride, two empty native decodes before first text, 747.4 ms native onset-to-partial latency and approximately 92 ms of native decode execution over those three calls. Gateway allocation, VAD execution and worker ready-queue delay were small in that workload. A shorter model stride is a hypothesis, not a guarantee of earlier accurate text.

Focus exclusively on the ASR model. Freeze packetization, Silero VAD, pre-roll/endpoint policy, admission, allocation, deadlines, resource limits, scheduler, protocol and deployment settings. Defer concurrency scaling and other gateway optimizations. Preserve the existing Zipformer artifacts, profiles, defaults, historical reports and [deferred scaling roadmap](SCALING_OPTIMIZATION_PLAN.md). No dependency upgrade or model retraining without explicit approval.

## Phase 1 — Standalone evaluation

### Step 1 — Acquire and verify candidates

| Model | Nominal decode stride / chunk | Role |
| --- | ---: | --- |
| Zipformer English 2023-06-26, INT8 encoder + FP32 decoder/joiner | 320 ms | Control |
| NVIDIA Nemotron Speech Streaming English 0.6B, Sherpa INT8 export | 80 ms | Candidate A |
| NVIDIA Nemotron Speech Streaming English 0.6B, Sherpa INT8 export | 160 ms | Candidate B |

Official sources:

- [Sherpa-ONNX Nemotron model guide](https://k2-fsa.github.io/sherpa/onnx/nemo/nemotron-streaming.html): lists the English 80/160 ms archives below, separately from the newer multilingual Nemotron 3.5 family. Do not substitute that family or later re-exports without approval.
- [NVIDIA original model](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b): cache-aware FastConformer RNN-T model family with multiple context/chunk configurations. Record the source checkpoint/revision corresponding to the Sherpa export where verifiable; the current model card may describe a newer revision.
- [Sherpa-ONNX changelog, 1.12.22](https://github.com/k2-fsa/sherpa-onnx/blob/master/CHANGELOG.md): documents support added for this model family in 1.12.22 (PR #3044). `uv.lock` pins 1.12.29. Family-level support does **not** establish compatibility of these April exports with the older Windows wheel.

Use the exact official English archives in separate directories under the ignored `models/` root:

- `sherpa-onnx-nemotron-speech-streaming-en-0.6b-80ms-int8-2026-04-25.tar.bz2`
- `sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25.tar.bz2`

Verification before benchmark implementation:

- Confirm installed Python, Sherpa-ONNX and runtime versions (including the native runtime actually in use), CPU provider and Windows architecture. Keep the lockfile untouched.
- Check official release links, usage/license terms, download size, disk space and SHA-256 of archives and each extracted model/token artifact. Record source URLs, revision or release identifier, file names, sizes and metadata in a small tracked manifest; never commit model weights or archives. Download/extract safely without overwriting the Zipformer files.
- Verify tokens, encoder, decoder, joiner, precision per component, ONNX model type, feature dimensions, context/cache shapes, decode stride and applicable metadata. The Sherpa guide's 560 ms example uses all three `.int8.onnx` components; verify the actual 80/160 ms artifacts instead of guessing filenames or precision. Do not mix components or relabel all-INT8 as the current `int8-encoder` variant.
- Isolated, sequential CPU smoke for each candidate with the pinned API and a known reference: create stream, feed PCM, check readiness, decode, retrieve text, finish, release; verify expected transcript and absence of crashes. Inspect peak memory and paging, especially on the 8 GB laptop. Use one model resident at a time. Archive failure details and stop at incompatibility/resource exhaustion. Do not silently upgrade, download another model or fall back to Zipformer.

**Exit:** owner receives verified artifact manifest and smoke results for both candidates (or a documented blocker). If a candidate cannot run safely under the pinned environment, obtain approval for a changed plan before continuing. The approved owner-run command and preflight evidence appear below; production/benchmark code changes remain outside Step 1.

#### Step 1 preflight and owner-run verification

Local inspection confirmed Python 3.11.9, Sherpa-ONNX 1.12.29, Python ONNX Runtime 1.20.1, NumPy 1.26.1, AMD64 Windows, approximately 34.7 GiB free disk and 7.35 GiB OS-visible RAM. The loaded Sherpa native `onnxruntime.dll` independently reported **1.23.2** (different from the Python ORT package); no packages or model weights changed. At inspection, only about 0.9 GiB physical RAM was available. The provisional **2.5 GiB available-memory precondition** and 384 MiB emergency stop protect interactive use during the isolated smoke; they are diagnostic safeguards, not production capacity limits. Close unnecessary applications before running. Page-fault counts include soft faults; no hard disk paging claim can be made from them.

The [upstream ONNX exporter](https://github.com/k2-fsa/sherpa-onnx/blob/master/scripts/nemo/nemotron-speech-streaming-en-0.6b/export_onnx.py) describes 128-dimensional features, explicit chunk metadata and dynamic quantization of the three transducer components. This differs from Zipformer's 80 input features. The checker reads the actual encoder metadata and graph I/O rather than assuming the old feature dimension. Model card lists `nvidia-open-model-license`; review the model card and any archive license/readme terms before redistribution/use beyond this local evaluation. Original checkpoint revision and independent publisher checksum/size remain unverified unless supplied by the release; manifests record exact documented archive name/URL, observed sizes and **local** hashes, not proof of publisher-supplied checksums.

`tools/nemotron_artifacts.py` stages only named components and optional license/readme from the exact approved archive, without arbitrary path extraction or overwriting existing model files; validates receipt hashes on reuse and inspects ONNX metadata, graph I/O shapes and quantization operator counts without native execution or extra dependencies. `tools/check_nemotron_model.py` checks the pinned runtime, verifies per-export model type/feature dimension/chunk metadata and runs one bounded, unpaced 25 ms, 2-thread CPU compatibility smoke on the existing annotated `0.wav`, with native endpoint detection disabled. The existing 660 ms finalization tail is retained for the initial smoke; recognizable `yellow lamps` in the final plus nonempty text is only a functional smoke gate, not an accuracy threshold. Child process timeout, memory admission/monitoring, separate exit status and logs preserve failures without modifying serving or benchmark code. A model that emits only at finalization needs further investigation even if the smoke passes.

Run this single block in the normal project PowerShell terminal (downloads need GitHub network access; the agent execution environment cannot fetch release assets). The 160 ms export runs first as a conservative compatibility starting point; neither candidate is preferred until comparative results. Existing archive downloads are reused and never replaced; a `.partial` download resumes if supported by the server. Each model is staged and smoke-tested before the next begins. A failure stops the batch for review; keep the evidence and do not change model/version/limits to bypass it.

```powershell
$batch = "outputs/baseline/nemotron-verify-$(Get-Date -Format yyyyMMdd-HHmmss)"
$base = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
$available = & .\.venv\Scripts\python.exe -c "from tools.windows_process_stats import available_system_memory_bytes as a; print(a() // 1048576)"
if ($LASTEXITCODE -ne 0 -or [int]$available -lt 2560) {
    throw "Available RAM: $available MiB. Close unnecessary applications; need at least 2560 MiB."
}

foreach ($stride in @(160, 80)) {
    $name = "sherpa-onnx-nemotron-speech-streaming-en-0.6b-${stride}ms-int8-2026-04-25.tar.bz2"
    $archive = Join-Path "models" $name
    if (!(Test-Path -LiteralPath $archive)) {
        $partial = "$archive.partial"
        $resume = @()
        if (Test-Path -LiteralPath $partial) { $resume = @("--continue-at", "-") }
        & curl.exe --fail --location --retry 2 @resume --output $partial "$base/$name"
        if ($LASTEXITCODE -ne 0) { throw "Download failed: $name; partial preserved." }
        Move-Item -LiteralPath $partial -Destination $archive -ErrorAction Stop
    }
    Write-Host "Verifying Nemotron ${stride}ms" -ForegroundColor Cyan
    & .\.venv\Scripts\python.exe -m tools.check_nemotron_model `
        --stride-ms $stride --output-directory "$batch/nemotron-${stride}ms"
    if ($LASTEXITCODE -ne 0) { throw "Verification stopped. Review $batch/nemotron-${stride}ms" }
}
Write-Host "Results saved to: $batch"
```

Per candidate retain `manifest.json` (artifact sizes/hashes, environment, metadata, native runtime, smoke/memory/exit status), `smoke-result.json` and `smoke.log` when present. The archive and staging receipt remain under ignored `models/`. On failure, existing staged components/archives are not overwritten; reuse valid archive on a new timestamped verification run only after reviewing the error. Neither the smoke code nor its elapsed timings replace Step 2's controlled benchmark. Step 1 is incomplete until both candidate results are reviewed.

Offline verification: seven focused artifact/metadata/resource-gate tests passed, Ruff format/lint and mypy (`--explicit-package-bases`) passed for the diagnostic modules. The inspector read the actual existing June Zipformer metadata/graph shapes; a lightweight Sherpa import reported native runtime 1.23.2. No Nemotron file or inference run was available during this offline verification. Pytest emitted an unrelated pyreadline console-destructor warning after successful tests; it did not change the exit status.

**Owner-run evidence (2026-12-29):** [160 ms manifest](../outputs/baseline/nemotron-verify-20261229-180817/nemotron-160ms/manifest.json). The official archive (463,945,198 bytes; 442.4 MiB) downloaded and staged successfully. All three model components contain quantization operators, with a 652,916,849-byte encoder, 7,257,753-byte decoder and 1,735,862-byte joiner. Encoder metadata confirms `EncDecHybridRNNTCTCBPEModel`, `chunk_size_ms=160`, `chunk_shift=16`, `window_size=25`, `feat_dim=128`, 24 encoder cache layers and subsampling factor 8. Local SHA-256 hashes and ONNX shapes are preserved in the manifest. The native load was **not attempted**: available physical RAM was 943 MiB at the 2,560 MiB pre-launch guard. This is a host-memory admission failure, not a model/runtime incompatibility or measured model peak RSS. The loop stopped before downloading 80 ms. Preserve existing archive/receipt, free physical RAM (prefer restarting and running from a standalone terminal before opening heavyweight applications), and rerun the same block with a fresh output directory. Do not lower the guard based on this result; if the host cannot meet it, discuss an alternative test host before changing the plan.

#### Step 1A - Diagnose 160 ms transcription accuracy (approved)

Second owner run: [manifest](../outputs/baseline/nemotron-verify-20261229-182841/nemotron-160ms/manifest.json), [smoke result](../outputs/baseline/nemotron-verify-20261229-182841/nemotron-160ms/smoke-result.json). Native CPU load succeeded in 3.19 s; 44 decodes completed, first text `After` after 12,000 source samples (750 ms of supplied audio, **not** live latency). The final text missed or truncated words: 9 word edits / 18 reference words = 50% WER (case/punctuation normalized). The recognizable-content predicate failed, not inference execution. No watchdog stop; sampled minimum available physical RAM was 1.74 GiB. The sampled child working set (~4 MiB) is implausible for a loaded 631 MiB model and likely measured the Windows venv redirector rather than the actual native Python process. Do not use it as a model RSS measurement.

Evidence and hypotheses:

- [Upstream issue #3782](https://github.com/k2-fsa/sherpa-onnx/issues/3782) reports accuracy loss on the same English model family (1120 ms export, different corpus). [PR #3785](https://github.com/k2-fsa/sherpa-onnx/pull/3785), merged July 23, corrects persistence/reuse of NeMo greedy decoder output and recurrent state. [Release 1.13.5](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v1.13.5) includes it; the pinned 1.12.29 predates it. This is a strong candidate cause, not proof of the exact local regression. A version comparison also changes other implementation details and potentially native ORT.
- The maintainer also identifies amplitude and left/right padding as relevant. Original mono PCM16 16 kHz `0.wav` has peak 0.5349 and RMS -26.54 dBFS; `1.wav` has peak 0.4235 and RMS -30.29 dBFS. Gain 1.8 is non-clipping for these two inputs. Keep raw PCM and original files unchanged; verify range before feeding. Do not add global gain to serving based on this tiny corpus.
- Preserve 128 features, 16 kHz, 25 ms feed, two native threads, greedy search, CPU, no endpoint detection, and the same INT8 weights. Feed interval and model decode stride are distinct. Do not presume quantization failure, change stride, or tune blank penalties without evidence.

Run one diagnostic suite on the two existing 16 kHz reference WAVs (`0.wav`, `1.wav`), a fresh stream per case, unpaced, one model loaded per runtime, one excluded warmup stream per runtime. Keep the 2,560 MiB pre-launch and 384 MiB emergency stop. Use a dedicated `.venv-nemotron-diagnostic` (ignored, install Sherpa-ONNX 1.13.5 and matching NumPy 1.26.1 only); do not modify `.venv`, `uv.lock`, `pyproject.toml`, serving adapters or defaults. Verify actual Python/runtime/DLL versions, SHA-256 of the existing artifacts and reference WAVs, and record environment. Parent obtains actual native Python PID before permitting model load (not just venv launcher PID); sample actual worker memory and record child high-water counters. Run the environments sequentially, not concurrently.

| Case | Sherpa | Gain | Leading zero padding | Trailing zero padding | Purpose |
| --- | --- | ---: | ---: | ---: | --- |
| A | 1.12.29 | 1.0 | 0 ms | 660 ms | Reproduce control |
| B | 1.13.5 | 1.0 | 0 ms | 660 ms | Runtime comparison |
| C | 1.12.29 | 1.8 | 0 ms | 660 ms | Gain only (old runtime) |
| D | 1.13.5 | 1.8 | 0 ms | 660 ms | Gain only (new runtime) |
| E | 1.13.5 | 1.0 | 0 ms | 800 ms | Tail padding only relative to B |
| F | 1.13.5 | 1.0 | 160 ms | 660 ms | Leading padding only relative to B |

F is an inexpensive additional one-variable check of the maintainer's left-padding suggestion; it reuses the same resident model. Record each hypothesis/reference, normalized edits/word counts and corpus WER, first text and source samples needed (exclude synthetic padding), decode count, mean/P95 decode execution duration, unpaced elapsed/RTF including finalization, load time, memory and status. Padding and unpaced time are diagnostic, not live speech-onset latency claims. Report missing text as an accuracy outcome, not a process crash. If the host cannot meet memory guards or a runtime crashes, preserve partial evidence and stop. Do not silently select a model, change production dependencies or download 80 ms yet. If the newer runtime improves accuracy, review evidence and separately approve any lockfile change or candidate selection; tests on two clips are not a corpus quality guarantee.

Owner-run command (from the project root, one PowerShell block; use the dedicated venv only). The isolated runtime has a separate bundled native ORT; the diagnostic reports the actual loaded DLL/version. The suite has a 300-second timeout **per runtime** and writes `summary.json`, `runtime.log`, `process.json`, and checkpointed `results.json` for each runtime. A high WER does not stop the remaining comparisons; a failed load, resource stop or execution error does. Rerunning creates a fresh report and reuses the experimental venv, not the old reports.

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $batch = "outputs/baseline/nemotron-accuracy-$(Get-Date -Format yyyyMMdd-HHmmss)"
    $python = ".\.venv\Scripts\python.exe"
    $candidate = ".\.venv-nemotron-diagnostic\Scripts\python.exe"
    if (!(Test-Path $candidate)) {
        & $python -m venv .venv-nemotron-diagnostic
        if ($LASTEXITCODE -ne 0) { throw "Experimental venv creation failed" }
    }
    & $candidate -m pip install --disable-pip-version-check --only-binary=:all: `
        "numpy==1.26.1" "sherpa-onnx==1.13.5"
    if ($LASTEXITCODE -ne 0) { throw "Experimental runtime install failed" }
    & $python -m tools.diagnose_nemotron_accuracy `
        --candidate-python $candidate --output-directory $batch
    if ($LASTEXITCODE -ne 0) { throw "Diagnostic stopped; review $batch/summary.json" }
    Write-Host "Results saved to: $batch/summary.json" -ForegroundColor Green
}
```

Offline verification: 14 focused tests (7 new diagnostic tests plus 7 existing artifact tests), Ruff format/lint and mypy passed. Actual on-disk component hashes matched the verified receipt; both corpus references were found. Unrelated pyreadline console-destructor warning appeared after pytest passed. Native comparison and installation of the isolated runtime remain owner-run tasks; the current available physical memory was below the 2.5 GiB guard. No accuracy improvement has been measured yet.

**Completed owner-run evidence (2026-12-29):** [suite summary](../outputs/baseline/nemotron-accuracy-20261229-184933/summary.json). Both runtimes and all 12 measured utterances completed with no resource stop; the independent WAVs contain 18 + 48 = 66 reference words per case. WER is edit-count weighted, not the mean of per-recording WERs.

| Case | Word edits / reference words | Corpus WER | Decode-count-weighted mean decode (ms) | Audio-duration-weighted unpaced RTF |
| --- | ---: | ---: | ---: | ---: |
| A | 27/66 | 40.91% | 111.10 | 0.73 |
| B | 0/66 | 0.00% | 121.09 | 0.79 |
| C | 23/66 | 34.85% | 116.07 | 0.76 |
| D | 1/66 | 1.52% | 120.84 | 0.79 |
| E | 0/66 | 0.00% | 121.03 | 0.80 |
| F | 1/66 | 1.52% | 120.10 | 0.79 |

Case B is the simplest successful control configuration: unchanged raw audio, no leading padding and 660 ms tail. The newer **runtime stack** resolves the observed failures for both recordings (9/18 and 18/48 errors on old raw-input control versus 0/18 and 0/48 on new). The upstream decoder fix is a strong explanation, but the comparison also changes native ORT from 1.23.2 to 1.27.1 and other runtime code; it does not isolate PR #3785 alone. Gain and padding offer no measured improvement over B. Do not introduce those transformations into serving. This is a two-recording diagnostic, not a general WER claim.

| Case B | 0.wav | 1.wav |
| --- | ---: | ---: |
| First nonempty result | After | God |
| Source audio fed before first text (ms) | 750 | 1075 |
| Decode index (one-based count) | 4 | 6 |
| Unpaced elapsed to first text (ms) | 488.01 | 705.13 |
| Mean decode execution (ms) | 122.26 | 120.62 |
| P95 decode execution (ms) | 125.89 | 126.29 |
| Unpaced RTF | 0.8146 | 0.7817 |

The native Python process, rather than its venv launcher, was sampled in each runtime. Peak process working set was 780.8/783.8 MiB for old/new, peak commit 1136.1/1138.8 MiB, sampled minimum available system RAM 2164.2/2229.7 MiB and model load time 2.38/2.66 s. No memory termination occurred. These are process-level measurements including native state and runtime overhead, not model weight size or serving capacity.

**Latency interpretation:** compared with the prior 25 ms paced Zipformer control on `0.wav` (1125 ms of source input required for first nonempty text), the Nemotron 160 ms candidate required 750 ms of source input, a 375 ms reduction. The annotated 380 ms speech onset leaves 370 ms of source audio accumulation before first text in this diagnostic; neither that quantity nor the 488 ms unpaced compute-relative elapsed time is measured live onset-to-partial latency. The 121 ms average decode is relatively close to the 160 ms model stride on this CPU; RTF below 1 on two unpaced clips is encouraging but leaves limited headroom. An 80 ms stride may have a larger compute-to-stride ratio and must be measured, not assumed to lower latency. No production latency target is demonstrated.

**Decision checkpoint:** recommend continuing standalone verification of the 80 ms export with isolated 1.13.5, retaining the original gain and padding for the initial smoke. Then compare both verified Nemotron candidates and Zipformer using matched paced/unpaced runs, with a runtime-matched Zipformer control to avoid attributing runtime changes to model choice. Obtain approval before adjusting the verification tool for an explicit candidate runtime or changing any production dependency. Do not integrate the 160 ms candidate yet.

#### Step 1B - Verify the 80 ms export with the isolated runtime (approved)

- Acquire only the exact April 25 English 80 ms INT8 archive, reuse a completed download or resume a partial file, and stage/verify the same components, metadata and local SHA-256 checks as for 160 ms. Do not modify the 160 ms or Zipformer artifacts.
- Extend the verification CLI with an explicit `--runtime-version` choice (default remains the pinned 1.12.29). Run the owner command with `.venv-nemotron-diagnostic` and `--runtime-version 1.13.5`. Both the parent and native child must validate Python 3.11, matching Sherpa/core versions and NumPy 1.26.1. Record the Python ORT package if installed; it is optional because Sherpa bundles its own native ORT. Record the actual loaded native DLL and version.
- Reuse the native PID handshake and process supervision proven in Step 1A instead of sampling the Windows venv launcher. Preserve the 2,560 MiB admission guard, 384 MiB low-memory stop, 300 s timeout and existing recognizable-content smoke gate. Distinguish resource/observer/child failures from transcript failure. Do not load both candidate models at once.
- Keep the original `0.wav`, raw 16 kHz mono PCM16, 25 ms input, 128 features, greedy search, two CPU threads, no leading padding and 660 ms tail. Record normalized full-text match, first nonempty text and source samples, mean/P95 decode time, elapsed unpaced RTF and memory. These are cold-stream smoke measurements, not a warmed comparative benchmark or a measured live-latency claim. A finite but slow result does not itself establish real-time viability.
- No changes to production recognizer, lockfile, gateway, workers or benchmark CLI. Review the report and approve Step 2 separately; compare both model candidates under matched paced/unpaced conditions only after verifier success.

Owner-run PowerShell (reuse the already installed isolated runtime; no pip upgrade):

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $batch = "outputs/baseline/nemotron-verify-80ms-$(Get-Date -Format yyyyMMdd-HHmmss)"
    $python = ".\.venv-nemotron-diagnostic\Scripts\python.exe"
    if (!(Test-Path -LiteralPath $python)) { throw "Isolated Nemotron environment missing" }
    $name = "sherpa-onnx-nemotron-speech-streaming-en-0.6b-80ms-int8-2026-04-25.tar.bz2"
    $base = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
    $archive = Join-Path "models" $name
    if (!(Test-Path -LiteralPath $archive)) {
        $partial = "$archive.partial"
        $resume = @()
        if (Test-Path -LiteralPath $partial) { $resume = @("--continue-at", "-") }
        & curl.exe --fail --location --retry 2 @resume --output $partial "$base/$name"
        if ($LASTEXITCODE -ne 0) { throw "Download failed; partial preserved" }
        Move-Item -LiteralPath $partial -Destination $archive -ErrorAction Stop
    }
    $available = & $python -c "from tools.windows_process_stats import available_system_memory_bytes as a; print(a() // 1048576)"
    if ($LASTEXITCODE -ne 0 -or [int]$available -lt 2560) {
        throw "Available RAM: $available MiB; need 2560 MiB. Archive preserved."
    }
    & $python -m tools.check_nemotron_model `
        --stride-ms 80 --runtime-version 1.13.5 --output-directory $batch
    if ($LASTEXITCODE -ne 0) { throw "Verification stopped; review $batch/manifest.json" }
    Write-Host "Verification passed: $batch/manifest.json" -ForegroundColor Green
}
```

Offline implementation checks: 19 focused tests passed (artifact inspection, exact version admission, optional Python ORT, CLI child version forwarding, native PID handshake, emergency termination and synthetic smoke timing). Ruff formatting/lint and mypy passed for all three diagnostic implementation modules. Runtime metadata checks executed successfully in both actual local environments (1.12.29 and 1.13.5); the isolated environment has no independent Python ORT, as expected. Pytest emitted the existing unrelated console-destructor warning after passing. `tools/nemotron_runtime.py` shares the process observer and package/version validation with the previous accuracy diagnostic; no existing results were overwritten. At the time of these checks the 80 ms archive was absent and available RAM was 2165 MiB; native 80 ms inference is not yet verified.

**Owner-run evidence (2026-12-29):** [80 ms manifest](../outputs/baseline/nemotron-verify-80ms-20261229-191417/manifest.json). The 463,945,379-byte official archive downloaded and staged successfully. All components passed static inspection, and the encoder metadata confirms `EncDecHybridRNNTCTCBPEModel`, 128 features, 80 ms chunk size and 8-frame shift. The requested isolated 1.13.5/core 1.13.5 packages were verified. Local hashes show identical decoder, joiner and tokens files to the 160 ms export; the encoder hash differs. The available RAM fell from 3,207,233,536 bytes at parent preflight to 2409 MiB at native admission (151 MiB below the unchanged 2560 MiB guard). No native smoke was launched. This is not an inference or accuracy failure. Preserve the archive and staged receipt; retry only the verifier from a fresh output directory after freeing RAM, preferably with at least 3 GiB available before static checks. No download, reinstall, or changed memory threshold is necessary.

**Successful retry (2026-12-29):** [80 ms manifest](../outputs/baseline/nemotron-verify-80ms-20261229-192844/manifest.json), [smoke result](../outputs/baseline/nemotron-verify-80ms-20261229-192844/smoke-result.json). Static verification and native execution passed with isolated Sherpa/core 1.13.5 and native ORT 1.27.1; the normalized final transcript matched all 18 reference words. No resource stop/observer error. Peak process working set 767.2 MiB; peak commit 1107.4 MiB; minimum available RAM 2041.5 MiB; model loaded in 2.60 s.

| Preliminary `0.wav` result | 160 ms, warmed diagnostic B | 80 ms, cold-stream smoke |
| --- | ---: | ---: |
| Word errors / reference words | 0/18 | 0/18 |
| First nonempty result | After | After |
| Source audio fed before first text (ms) | 750 | 750 |
| Decodes through first text | 4 | 8 |
| Unpaced wall time to first text (ms) | 488.01 | 829.67 |
| Mean decode (ms) | 122.26 | 107.11 |
| P95 decode (ms) | 125.89 | 118.56 |
| Total decodes | 44 | 89 |
| Total unpaced elapsed (s) | 5.40 | 9.56 |
| Unpaced RTF, including tail | 0.8146 | 1.4427 |

Both variants use the same native runtime, PCM, raw input, 25 ms feed, two threads and 660 ms tail; however, the 80 ms smoke was cold-stream, and the 160 ms diagnostic included an excluded warmup. The 80 ms mean decode consumed about 134% of its nominal stride compared with about 76% for 160 ms on this clip. The shorter stride did not reduce the source samples needed before first text and required twice the number of decodes through that point. Unpaced RTF > 1 is a preliminary CPU throughput warning; neither unpaced first-text time nor source sample position is measured live first-partial latency. The 160 ms variant is the stronger preliminary candidate on this laptop, but do not select it until a matched warmed comparison. No evidence of a generalized accuracy or throughput guarantee on either export.

**Next approval:** Step 2 standalone benchmark only; preserve all production profiles, compare all three models under isolated 1.13.5 (plus pinned Zipformer control), warm each model once, use independent streams and matched PCM/reference and pacing conditions. Prioritize the single-client latency and sustained real-time feasibility decision; no scaling work. Do not change serving/default model until separately approved.

### Step 2 - Extend standalone benchmark only

Current `tools/run_sherpa_baseline.py` uses `services/worker/src/asr_worker/model_profiles.py`, where the component suffix and `fp32`/`int8-encoder` rules assume Zipformer names. The benchmark currently loads inside `run()` and supports one WAV with optional pacing. Preserve its existing CLI, legacy defaults, file resolution, output fields and tests for Zipformer.

Proposed clean design (confirm exact interfaces after Step 1):

- **Immutable model profile/value object:** explicit directory, artifact names keyed by role, architecture, supported precision variants and model-specific validated recognizer settings. Use profile-driven selection rather than filename guessing or scattered model-name conditionals. Preserve existing profile IDs and precision semantics; add separate proposed IDs for Nemotron 80 and 160 ms with a verified INT8 variant. Fail fast on missing, incompatible or unsupported variants.
- **Factory/composition boundary:** isolate native recognizer construction from benchmark orchestration. Reuse `OnlineRecognizer.from_transducer` if verified for both families; use a small strategy/adapter only when real runtime behavior differs. Do not duplicate native I/O logic or introduce an abstract factory hierarchy without need. A shared data-only profile type is fine if existing serving resolution stays unchanged; alternatively keep candidate profiles benchmark-local until Step 7. Candidate profiles must not become accepted serving profiles in Phase 1.
- **Separation of concerns:** recognizer loading, independent fresh stream lifecycle, PCM feed/pacing, monotonic tracing, WER normalization, process RSS sampling and reporting. Load once per controlled run, warm using a separate fresh stream, then measure fresh streams serially. Keep load time distinct from stream-open time and first partial; validate finalization/tail behavior rather than assuming the existing 660 ms tail is suitable for each model. Keep tail policy held fixed where possible and record any model-specific requirement as a comparison limitation.
- Add shared, explicit corpus manifest for WAV paths, transcript, audio SHA-256, independently annotated speech onset/end, sample format; record interval, thread count, profile, precision, decoding method, pacing, versions, warmup and repetition order. Keep exact raw transcripts along with normalized WER. Maintain small focused functions and typed interfaces, meaningful invariant tests and comments explaining file/function responsibilities.
- Unit tests for profile resolution, unsupported variants, old CLI/report compatibility, time origins, warmup exclusion, corpus annotations, percentile aggregation, normalization and failure accounting; optional native smoke only with actual artifacts. Production gateway/worker behavior, accepted profile configuration, defaults and wire contracts must remain unchanged. No serving adapter implementation until approval in Step 6 and Step 7.

**Exit:** focused regression passes, existing Zipformer standalone command remains compatible and benchmark accepts separately selectable verified candidates. Review the diff and exact manual commands before running the matrix.

Approved implementation slice: keep legacy Zipformer CLI/profile defaults and JSON fields, extend only benchmark-local profile configuration (`int8` for all-three-component Nemotron), and separate loaded recognizer from per-stream measurement. Use the existing native transducer factory for both families. Add a dedicated suite runner using the isolated PID/memory supervisor; no additional installation. Run four model/runtime groups sequentially (1.13.5 Zipformer, 160 ms, 80 ms; 1.12.29 Zipformer control), one model load and one excluded warmup per group, both modes interleaved across five repetitions and two native 16 kHz recordings. The longer suite has a 900 s timeout per model group; smoke timeout remains 300 s, memory guards unchanged. Report raw traces, per-utterance native timings and first nonempty result phase, actual pacing slip, capture load/stream-open, process memory/CPU counters and normalized edit counts. Preserve legacy punctuation-sensitive WER as a separately labeled field. Correct finalization timing to cover the entire tail-processing interval rather than the last decode only.

Corpus limitation: only `0.wav` and `1.wav` in the June model directory are native 16 kHz mono PCM16 with references; `8k.wav` is 8 kHz and excluded rather than introduce resampling. Only `0.wav` has existing independently supplied speech boundaries (0.38–6.15 s). Use first-input-to-first-text for both WAVs, speech-onset-relative paced latency only for `0.wav`; leave `1.wav` onset/end null. Report the limited P95 sample count and two-clip WER coverage. No fabricated annotations, no change to the source recordings. The 80 utterances (4 groups × 2 clips × 2 modes × 5 repeats) are sequential single-stream tests, not a concurrency benchmark.

Implemented: `tools/baseline_model_profiles.py` defines frozen benchmark-local settings and imports only the pure existing Zipformer profile data from the checkout. `tools/run_sherpa_baseline.py` preserves legacy direct/script and module invocations, and exposes `run_stream` for warm-model measurement. `tools/benchmark_nemotron_models.py` supervises the four groups and uses `tools/nemotron_runtime.py` for the unchanged RAM safeguards. 37 focused tests passed, Ruff lint/format and mypy passed on the four implementation modules. Actual three model component inventories/hashes, including Nemotron receipt comparisons, and both reference WAVs verified. Both interpreter CLIs opened successfully. Pytest's existing unrelated pyreadline destructor warning occurred after passing. No native comparison was launched during implementation: available RAM was 1669 MiB, below the guard. The full native suite and latency conclusions remain pending; the whole production regression suite is outside this standalone slice.

Owner-run command (PowerShell from project root, ideally AC power and at least 3 GiB available RAM before beginning; no downloads or dependency changes):

```powershell
$batch = "outputs/baseline/nemotron-comparison-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\.venv\Scripts\python.exe -m tools.benchmark_nemotron_models `
    --candidate-python .\.venv-nemotron-diagnostic\Scripts\python.exe `
    --output-directory $batch --repetitions 5
```

After a stopped run has fully exited, reuse the **same** `$batch` with `--resume` to skip successful groups and preserve incomplete attempts in separate directories. Resume verifies model/reference and benchmark source hashes plus settings; it rejects mismatches. Do not run two suites concurrently. Each group writes raw trace files, checkpointed results and process metrics, and the top-level `summary.json` records all attempts. Group order is fixed; mode and clip order alternate per repetition rather than randomizing model order. Treat cross-group thermal effects and small corpus size as limitations.

### Step 3 — Controlled model-only measurements

| Parameter | Control for all three models |
| --- | --- |
| Host | AMD Ryzen 5 5600H, Windows, 8 GB RAM; CPU provider |
| PCM | Same 16 kHz mono PCM16 source WAVs, references and independent annotations |
| Feed interval | 25 ms, identical chunk/range schedule including short final packet |
| Threads / decoding | 2 native threads / greedy search |
| Concurrency | 1; sequential fresh streams, one loaded model per process |
| Conditions | Both paced and unpaced; identical warmup and measurement repetitions |

Proposed starting matrix (owner confirms corpus and counts before executing): reuse annotated `0.wav`, choose additional independently annotated reference recordings from the repository's available corpus, and run at least three distinct clips with five measured repetitions per clip per mode. Repeated runs measure timing variability, not additional independent accuracy examples. Prefer a single reproducible batch, balanced model/run order, same power/thermal conditions and no other concurrent loads. Document actual annotation provenance and sample count; never invent boundaries or use VAD onset as ground truth. Capture warmup and cold load separately. Record actual pacing slip/CPU/RSS and completion status, including any memory pressure, failures or missing partials. No load tests above one client.

Paced real-time schedule: define speech-relative latency from the annotated source onset on the same planned input clock to the first nonempty result wall timestamp. Record the actual arrival/availability of PCM; if the existing pacer feeds the first chunk at t=0, make that convention explicit and preserve it for all models. Unpaced input is not a live user: report compute-relative time from first feed and source PCM needed at emission, never subtract real-time speech onset from unpaced wall time or label it live latency. Report unpaced RTF and paced RTF separately, alongside batch/decode elapsed over source audio duration.

#### Owner-run partial suite evidence (2026-12-29)

Four attempts did not complete a matched Nemotron comparison. The [224204 summary](../outputs/baseline/nemotron-comparison-20261229-224204/summary.json) failed before inference at 2461 MiB available; the [224703 summary](../outputs/baseline/nemotron-comparison-20261229-224703/summary.json) at 2556 MiB and the [224903 summary](../outputs/baseline/nemotron-comparison-20261229-224903/summary.json) at 1073 MiB, all below 2560 MiB. The [224253 partial suite](../outputs/baseline/nemotron-comparison-20261229-224253/summary.json) completed the runtime-matched Zipformer control (20 measured streams, 10 paced and 10 unpaced) under isolated 1.13.5, then stopped at 2427 MiB before the next group's native launch. Retain the [control trial results](../outputs/baseline/nemotron-comparison-20261229-224253/A-zipformer-runtime-matched/results.json), per-stream traces and process evidence. These are useful historical control observations but not a completed matched comparison or a basis for selecting Nemotron. Future resumption is deferred and must satisfy the suite's input/code-hash and memory checks; start a fresh suite if they differ.

### Steps 4–5 — Compare metrics and attribute latency

Collect raw per-feed/readiness/decode/result timestamps plus an utterance summary; include phase (main audio vs finalization), source sample position, text/empty/unchanged result and elapsed native operations. Treat a nonempty partial as an availability metric, not a correctness guarantee. Show first partial text, stable/accurate prefix behavior where reference permits, revisions, full final text and WER. No summation of overlapping durations or interpretation of first readiness as first text.

| Metric | Zipformer | Nemotron 80 ms | Nemotron 160 ms |
| --- | --- | --- | --- |
| Paced speech-onset-to-first-partial P50/P95 (ms) | Pending matched run | Pending | Pending |
| Audio fed before first ready/decode and first text (ms) | Measure | Measure | Measure |
| Empty decodes before first nonempty text | Measure | Measure | Measure |
| Mean/P95 decode execution (ms; paced/unpaced separately) | Measure | Measure | Measure |
| Corpus WER and covered clips/words | Measure | Measure | Measure |
| Unpaced RTF / paced RTF (separate) | Measure | Measure | Measure |
| Peak process RSS (MiB), CPU and observed paging | Measure | Measure | Measure |
| Model loading and stream-open time (ms, separate) | Measure | Measure | Measure |
| Successful/failed utterances; missing partials | Measure | Measure | Measure |

Use the existing linearly interpolated empirical session percentile convention (`tools/gateway_benchmark/workload.py`); identify sample counts and limited P95 confidence. Apply one explicit normalization to reference and hypothesis (case folding, punctuation treatment, whitespace; document apostrophe/number handling). Aggregate word edit counts/reference word counts across unique recordings, and separately describe repetition variability; do not compare punctuation-sensitive legacy WER directly against normalized WER without labeling. Keep raw results and failure counts in `outputs/` and a concise report. Report first-partial latency, accuracy and resource costs jointly rather than cherry-picking.

For each model reconstruct the same local-clock timeline:

`Annotated speech onset → PCM accumulation → first readiness → decode → empty or nonempty result → first nonempty partial`

Distinguish initial context, recurring internal stride, empty decodes, model execution, feeding/alignment and pacing. Check whether compute returns before the next scheduled feed and whether audio backlog grows; shortening stride may increase decode frequency and CPU overhead. Compare stage timing on identical samples, not independent percentile subtraction. Preserve evidence if a candidate never emits a partial or only emits at finalization.

### Step 6 — Model selection (explicit approval gate)

Present the paired results, accuracy/resource trade-offs and uncertainty. Prefer low first-partial latency subject to acceptable WER, reliable real-time CPU processing (unpaced RTF with headroom, bounded paced lag), memory fit, correct partial/final semantics and no failures. Agree the accuracy tolerance and headroom criteria with the owner before declaring a winner; 300 ms remains a candidate P95 target, not an achieved threshold. 160 ms can outperform 80 ms on this CPU. Retain Zipformer if neither candidate meets the agreed constraints. **No production integration or default switch without owner selection and separate implementation approval.**

## Phase 2 — Integrate only the approved winner

### Step 7 — Worker recognizer integration

Extend the existing `SherpaRecognizer`/`SherpaStream` adapter and profile resolution with the selected Nemotron variant; keep both Zipformer profiles and the current default. Reuse the existing recognizer port, single owner thread/native executor, shared recognizer per worker, per-utterance native stream state, ready queue, scheduler, admission and lifecycle. Validate model-specific initialization, feed, readiness, distinct-stream batch decode, result delivery, input-finished/draining/tail policy and resource release. If native API or batching/finalization semantics differ, isolate that difference behind the adapter, review it and obtain approval; do not silently disable batching, change scheduling or create a second serving architecture. Existing WebSocket/gRPC/etcd contracts and safety invariants remain unchanged. Add an ADR recording the approved model selection and any material architectural changes, not before the decision is made.

### Step 8 — Correctness and regression

- Standalone worker smoke and real native tests for selected and existing control profiles.
- Verify multiple distinct streams/native batch correctness and isolation, despite a single-client latency benchmark scope; this is functional testing, not capacity tuning.
- Lifecycle, acceptance, cancellation, errors, finalization and exactly-once cleanup, model mismatch/startup failure, readiness/watchdog and protocol invariants; verify baseline Zipformer CLI/config/behavior remains intact.
- Full regression including real model paths and live etcd integration (`ASR_TEST_ETCD_ENDPOINT`) under authorized execution. Record any skips, failures or security restrictions; don't bypass the previous telemetry restriction or claim a suite passed if it didn't complete.

### Steps 9–10 — End-to-end benchmarks and review

Compare native only, direct gRPC and full WebSocket gateway paths for the selected model and Zipformer under matched annotated recordings, repetitions and configuration. Native standalone stays at 25 ms feed interval; serving experiment retains **32 ms client / 32 ms worker cap**, Silero 32 ms, one worker/slot, four VAD executor threads and existing deadline/limit settings. Only the worker model changes between matched serving comparisons. Use diagnostics off for latency; retain short opt-in traces for attribution if necessary. No scaling work.

Historical reference from the [December 29 gateway report](../outputs/gateway/single-client-latency-20261229-000141/A-baseline-off/default.json) (11 sequential repetitions of one clip; interpolated P95, as used in README; matched corpus rerun needed for model comparison):

| Metric | Current Zipformer | Selected model |
| --- | ---: | --- |
| Speech-onset-to-first-partial P50 | 707.2 ms | Pending |
| Speech-onset-to-first-partial P95 | 720.6 ms | Pending |
| Endpoint-to-final P50 | 50.0 ms | Pending |
| Endpoint-to-final P95 | 53.0 ms | Pending |
| WER on repeated reference clip | 0% | Pending |
| Mean inference batch execution | 24.76 ms | Pending |

Report speech-end-to-final separately from endpoint-to-final (which excludes VAD silence wait). Record model-specific CPU/RSS, pacing, failure/cleanup, effective batch sizes and final accuracy. Quantify paired latency improvements and resource/accuracy costs; state whether candidate 300 ms P95 was achieved on the tested corpus and what cannot be generalized. Retain raw and summarized evidence, update README and latency roadmap with consistent definitions, keep the current default until explicitly approved. Provide narrow Git add/commit commands after each stage; commit only when requested.

## Execution roadmap and approval checkpoints

| Step | Task | Priority/status |
| --- | --- | --- |
| 1 | Download and verify models | Completed in isolated 1.13.5; pinned accuracy failure recorded |
| 2 | Extend standalone benchmark | Completed, focused offline verification recorded |
| 3 | Controlled benchmarks | Deferred; partial control only, suite blocked by RAM |
| 4 | Compare metrics | Deferred - matched evidence pending |
| 5 | Investigate decoding behavior | Deferred for Nemotron; local Zipformer investigation active |
| 6 | Select model | P0 — approval gate |
| 7 | Integrate selected model | P0 — separate approval |
| 8 | Correctness and regression | P0 — approval for any additional code slice |
| 9 | End-to-end benchmarks | P0 — owner-run matched comparison |
| 10 | Review and document results | P0 — explicit approval before default switch |

Follow `AGENTS.md`: pragmatic design patterns only at real boundaries, lean modular typed code, no code until owner approval, exact PowerShell commands for manual experiments, focused tests and commits. A passed Step 1 compatibility smoke is not the Step 6 selection gate. The 32-client stability gate, scaling roadmap and other optimizations stay deferred.
