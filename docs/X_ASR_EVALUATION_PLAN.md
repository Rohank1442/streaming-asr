# P0 - Streaming X-ASR Zipformer evaluation

**Status (2026-12-30):** Steps 1-3 complete: official 160 ms no-punctuation INT8 artifact verified statically and passed pinned Sherpa-ONNX 1.12.29 CPU smoke. Both groups completed the 24-utterance matched benchmark. X-ASR starts decoding at 325 ms of source audio versus 475 ms, but emits first text at the same or later source position and uses more CPU/working-set memory than the June control. Recommendation: retain current Zipformer; no X-ASR integration is active. The owner has prioritized the [local Zipformer token emission investigation](TOKEN_EMISSION_LATENCY_PLAN.md); selection/integration of another model requires explicit approval. Nemotron is deferred, not rejected; preserve its [plan and evidence](NEMOTRON_EVALUATION_PLAN.md). No production code, dependency, model default or serving behavior changes are authorized.

## Objective and scope

Evaluate whether a smaller streaming model with a nominal 160 ms decoding stride can improve single-client first-partial latency on the existing AMD Ryzen 5 5600H, 8 GB Windows laptop. The [single-client baseline](SINGLE_CLIENT_LATENCY_PLAN.md#7-native-model-result-and-decision-evidence) measured gateway speech-onset-to-first-partial P50/P95 of 707.2/720.6 ms. The candidate target is 300 ms P95, not a guaranteed outcome. Stride is independent of transport packet size and does not establish first readiness or first-token latency.

| Model | Nominal stride | Role |
| --- | ---: | --- |
| June 2023 English Zipformer, INT8 encoder | 320 ms | Control |
| X-ASR streaming Chinese/English Zipformer transducer, no-punctuation INT8 export | 160 ms | Evaluated candidate (not selected) |
| Nemotron English 0.6B INT8 80/160 ms | 80/160 ms | Deferred candidates |

Keep the current 32 ms ingress/egress experiment, Silero VAD, pre-roll/endpoint policy, worker scheduler, allocation, deadlines and capacity settings unchanged. No scaling, GPU or cloud migration in this evaluation.

## Step 1 - Artifact and compatibility verification

Official [model downloads](https://k2-fsa.github.io/sherpa/onnx/x-asr/index.html) and [Python API guide](https://k2-fsa.github.io/sherpa/onnx/x-asr/python-api.html). The guide lists the no-punctuation 160 ms INT8 archive as 134 MB and demonstrates the streaming transducer API for the same model family.

| Observed artifact field | Value |
| --- | --- |
| Archive | `sherpa-onnx-x-asr-160ms-streaming-zipformer-transducer-zh-en-int8-2026-06-05.tar.bz2` |
| Bytes | 134370008 |
| Local SHA-256 | `BDF2C0F2474D34BF479871B0F298C74A6F6BF15F24A492DC5401AA3041811915` |
| Archive entries | `encoder.int8.onnx`, `decoder.onnx`, `joiner.int8.onnx`, `tokens.txt`, `bpe.model`, `README.md`, `test_onnx.py`, four `test_wavs/*.wav` |

Source: [official release archive](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-x-asr-160ms-streaming-zipformer-transducer-zh-en-int8-2026-06-05.tar.bz2). Local hash identifies the downloaded file; it is not a verified publisher checksum. Archive size does not predict runtime RAM. Component filenames suggest an INT8 encoder/joiner and FP32 decoder; verify actual graph contents, metadata and precision, not just file names. Review distribution/license terms. Do not execute downloaded example scripts blindly.

After approval of the verification slice:

- Extract safely into a dedicated ignored model directory; validate the archive member paths/types, component sizes/hashes, graph I/O, feature dimension, cache geometry, model type and decoding stride metadata. Preserve existing model files.
- Use pinned Sherpa-ONNX 1.12.29 first; record actual Python, package/native ORT versions and CPU provider. Run one isolated child process, one resident recognizer and one stream with two native threads and greedy search. Monitor available RAM, peak working set and commit, with bounded timeout and emergency stop. Retain the existing provisional memory safeguards until a measured model-specific preflight justifies revising them; never infer safe RAM limits from compressed size alone.
- Smoke on the same June Zipformer reference WAV and compare normalized expected English text. Record first readiness, first nonempty result, empty decodes, execution durations, final text, WER, RTF and failures. If pinned compatibility or accuracy fails, report the evidence before trying the already isolated 1.13.5 runtime; no production upgrades.

**Exit:** verified artifact manifest and successful CPU smoke with correct transcript, or documented blocker. Obtain approval before changing benchmark code.

### Step 1 implementation and static evidence

`tools/check_x_asr_model.py` reuses the existing safe archive staging, mmap ONNX inspection, isolated CPU smoke and Windows memory supervisor; only diagnostic helpers are extended. Static verification passed ([manifest](../outputs/baseline/x-asr-static-20261229-230748/manifest.json)): `model_type=zipformer2`, `decode_chunk_len=16` (160 ms at 10 ms feature spacing), `T=29`, acoustic input `[N,29,80]`, 116 state input/output pairs, vocabulary 5000. Quantization operators are observed in the encoder and joiner and absent from the decoder; this is not a complete tensor precision audit. All extracted components have local hashes. The small bundled README links the original X-ASR project; no license file was present in the downloaded archive listing. Do not infer redistribution rights from that README.

The smoke remains cold-stream and unpaced so first-text wall time is compute time, not live latency; report source audio fed, first readiness, empty decodes, first nonempty result, normalized full transcript/ WER, decode costs, unpaced RTF, native ORT version and monitored peak working set/commit. Require a nonempty partial before finalization and zero normalized word errors on the reference clip. No model-specific memory threshold has been established: retain 2560 MiB preflight, 384 MiB emergency stop and 300-second timeout. Static-only verification intentionally does not start a native process.

Owner-run command (from the repository root):

```powershell
$batch = "outputs/baseline/x-asr-verify-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\.venv\Scripts\python.exe -m tools.check_x_asr_model --output-directory $batch
Write-Host "Exit: $LASTEXITCODE; evidence: $batch/manifest.json"
```

If memory admission rejects startup, preserve that manifest and retry with a new output directory. Focused offline tests cover the artifact mapping/state/stride checks, exact transcript gate, static-only and memory failure paths, and the existing Nemotron/baseline diagnostics. No real inference has been run in this slice.

### Owner-approved low-memory smoke experiment

The first owner-run smoke ([manifest](../outputs/baseline/x-asr-verify-20261229-231034/manifest.json)) passed static verification but did not start inference: 818 MiB available versus the inherited 2560 MiB preflight. The owner explicitly approved relaxing that preflight for one X-ASR memory-measurement experiment. Use `--allow-low-memory` to bypass the 2560 MiB admission policy while retaining the 384 MiB emergency floor (before launch and during the run), native PID supervision and 300-second timeout. The default and all other diagnostics remain unchanged. The manifest records the override, initial/minimum available RAM and observed child peak memory. The watchdog is sampled, so it cannot guarantee prevention of paging or OOM; a stopped run's peak is only a partial observation, not a model capacity measurement. No runtime switch or production configuration change is authorized.

```powershell
$batch = "outputs/baseline/x-asr-low-memory-$(Get-Date -Format yyyyMMdd-HHmmss)"
& .\.venv\Scripts\python.exe -m tools.check_x_asr_model --output-directory $batch --allow-low-memory
Write-Host "Exit: $LASTEXITCODE; evidence: $batch/manifest.json"
```

### Step 1 owner-run result and decision evidence

The [low-memory smoke manifest](../outputs/baseline/x-asr-low-memory-20261229-231458/manifest.json) passed, with no child supervision error or emergency stop. Both Sherpa packages are 1.12.29, NumPy 1.26.1, actual loaded native ORT 1.23.2, Python 3.11.9. Python ORT package 1.20.1 is separate. One cold model and one stream, two threads, 25 ms unpaced raw audio, 660 ms tail. The full normalized final transcript matched the 18-word reference. No production dependency upgrade is needed for this smoke.

| Metric | X-ASR measured |
| --- | ---: |
| Available physical RAM before launch | 821.25 MiB |
| Minimum observed available physical RAM | 389.14 MiB |
| Observed native child peak working set | 432.84 MiB |
| Observed native child peak commit | 769.39 MiB |
| Cold model load | 5.018 s |
| Unpaced first nonempty result wall time | 195.50 ms |
| Unpaced audio processing including finalization | 1.441 s for 6.625 s source |
| Unpaced RTF | 0.2175 |
| Decode mean / P95 (44 total calls, including finalization) | 32.13 / 46.46 ms |
| Final WER | 0/18 (0%) |

The minimum observed available RAM was only about 5 MiB above the 384 MiB emergency floor. Passing this run does not establish that starting with 821 MiB is safe or repeatable, and low available memory/page faults may affect timing. Peak commit is not physical RAM; the measured peak working set is the appropriate resident-memory observation. Do not relax the watchdog nor treat this override as a default benchmark policy. For a matched comparison, prefer more RAM headroom and use the same explicit resource policy for both models; record minimum physical availability and memory counters. Set any new provisional preflight only after approval.

Compare with the [previous native Zipformer run](../outputs/gateway/single-client-latency-20261229-000141/C-native-25ms.json), which used the same source clip and feed interval but paced rather than unpaced audio:

| Source-audio milestone | June Zipformer | X-ASR |
| --- | ---: | ---: |
| Verified nominal stride | 320 ms | 160 ms |
| Audio fed at first readiness | 475 ms | 325 ms |
| Empty decodes before first text | 2 | 5 |
| Audio fed at first text (`AFTER`) | 1125 ms | 1125 ms |
| First-text source-audio position relative to annotated onset (380 ms) | 745 ms | 745 ms |

Earlier readiness (150 ms less source PCM) has not translated into earlier token emission on this clip. The 195.50 ms unpaced wall time is not live first-partial latency; it cannot be compared to the historical 707.2 ms gateway P50. Do not infer a latency percentile or model selection from this one smoke, or infer actual paced X-ASR time by adding separately averaged decode costs. The matched comparison is the next evidence gate, then consider whether input alignment or a different model offers a more useful latency lever. No integration approved.

## Steps 2-3 - Standalone profile and controlled comparison

Extend `tools/baseline_model_profiles.py` with a benchmark-only X-ASR profile and explicit component mapping after verification. Reuse the existing transducer loader and warm-stream tracing in `tools/run_sherpa_baseline.py`; do not alter the worker adapter or default profile. Add focused tests for file resolution and benchmark behavior. Avoid duplicate recognizer pipelines.

Compare the June Zipformer control and X-ASR on the same runtime where possible, same CPU, two threads, greedy search, one stream, 25 ms feed interval, shared annotated reference recordings, warm-model repetitions, paced and unpaced runs. Start with a short smoke rather than the full 80-utterance Nemotron suite. Specify corpus and repetition count before full testing. Run sequentially and retain raw JSON, timing and resource evidence. Use consistent transcript normalization; separately record unsupported/failed runs and actual runtime versions. Record audio-fed position as well as wall clock; unpaced wall time is compute/performance evidence, not live speech-onset latency.

### Approved matched benchmark (owner-run)

`tools/benchmark_x_asr_models.py` uses the existing single-stream comparison runner rather than another inference loop. The explicit benchmark profile `x-asr-zh-en-160ms` resolves the verified INT8 encoder/joiner and FP32 decoder with `int8-encoder-joiner` precision. The production profile registry is unchanged. The runner revalidates X-ASR component and BPE hashes against the artifact receipt, records source/audio and code hashes, and uses the pinned interpreter for both groups. Static input-manifest validation succeeded without loading models.

| Setting | Value |
| --- | --- |
| Groups | A: June Zipformer `int8-encoder`; B: X-ASR `int8-encoder-joiner` |
| Runtime | Sherpa-ONNX 1.12.29 for both; record loaded native ORT version |
| Shared sources | June model `0.wav` (6.625 s) and `1.wav` (16.715 s) |
| Speech annotations | `0.wav` 380-6150 ms; `1.wav` unannotated (no inferred onset) |
| Feed | 25 ms, same PCM, no extra leading padding, 660 ms finalization tail |
| CPU | Two threads; greedy search; endpoint detection off |
| Warmup | One unpaced stream per model, excluded from measurements |
| Repetitions | Three per clip per mode; 12 measured streams/model, 24 total |
| Modes | Paced and unpaced; separate metrics |
| Input order | Same alternating mode/clip order for both models |
| Isolation | One model process at a time; one fresh stream per trial |

Use Unicode-aware case/punctuation-normalized word edits in **both** groups, so unexpected Chinese tokens are not silently discarded. Canonical WER is in `trial.wer` and the mode's corpus WER; `baseline.word_error_rate` is the legacy case-insensitive, whitespace-tokenized baseline field, not the normalized comparison metric. Aggregate latencies exclude finalization-only transcripts, count missing live partials separately, and report onset latency for annotated paced `0.wav` only. Per-clip first-input latency/source-audio position, first readiness, empty decodes, native decode timing, RTF, load time, CPU, observed peak memory, WER and pacing slip are recorded. P95 from three annotated repetitions is descriptive. Results are diagnostic, not production capacity estimates.

Default memory admission remains 2560 MiB. For this local comparison, the owner may explicitly opt in to `--reduced-memory-preflight` (1280 MiB for **both** groups, 384 MiB emergency floor and 900 s per-group timeout unchanged). This is a provisional headroom choice after the 433 MiB observed X-ASR working set and the previous near-floor run, not a measured minimum or guarantee against paging. Do not bypass the floor. Save and close unnecessary apps before starting. The same memory policy is recorded in the input manifest and checked on resume.

```powershell
$batch = "outputs/baseline/x-asr-comparison-$(Get-Date -Format yyyyMMdd-HHmmss)"
$python = ".\.venv\Scripts\python.exe"
& $python -m tools.benchmark_x_asr_models `
    --output-directory $batch `
    --repetitions 3 `
    --reduced-memory-preflight
Write-Host "Exit: $LASTEXITCODE; evidence: $batch/summary.json"
```

If a group is blocked by memory or interrupted, keep the same `$batch`, free memory and rerun the same command with `--resume`. Only successfully supervised groups with all expected measurements are skipped; hashes/settings must match. Incomplete attempts remain intact. The parent stops before starting another group on failure rather than masking a partial comparison. No production workload or full regression suite is run here.

## Steps 4-5 - Review and selection gate

Compare first partial P50/P95 from annotated speech onset (paced), first readiness and source audio required before first text, missed/empty decodes, mean/P95 native decode, final WER, model load time, paced/unpaced RTF, peak RSS/commit, and failures. Investigate which intervals overlap paced audio arrival. Do not generalize from a single clip or infer a 160 ms first partial from the nominal stride. Choose a model only after reviewing accuracy, latency, resource requirements and real-time feasibility with the owner.

### Completed matched comparison (2026-12-29)

Evidence: [suite summary](../outputs/baseline/x-asr-comparison-20261229-233103/summary.json), [Zipformer trials](../outputs/baseline/x-asr-comparison-20261229-233103/A-zipformer-pinned/results.json), [X-ASR trials](../outputs/baseline/x-asr-comparison-20261229-233103/B-x-asr160-pinned-attempt-2/results.json). First X-ASR launch was blocked at 1239 MiB available (preflight 1280 MiB), before model loading; resume skipped the successfully completed control and ran the candidate. Both groups completed 12/12 measured streams and one excluded warmup, no missing live partials, emergency stop or observer error. Both used Sherpa-ONNX/core 1.12.29, loaded native ORT 1.23.2, NumPy 1.26.1 and identical source clips/settings. Runs were sequential and resumed at different times, not randomized across groups; available memory, other host load and observed pacing slips differ. P95 onset is based on only three repeated measurements of one annotated source.

| Metric | June Zipformer 320 ms | X-ASR 160 ms |
| --- | ---: | ---: |
| Paced onset-to-first-partial p50 / p95, `0.wav` | 757.42 / 759.90 ms | 761.01 / 769.50 ms |
| Paced first-input-to-first-partial p50, `0.wav` | 1137.42 ms | 1141.01 ms |
| Same, `1.wav` (unannotated) | 1136.39 ms | 1300.07 ms |
| Source audio at first readiness (both clips, all trials) | 475 ms | 325 ms |
| Source audio to first text, `0.wav` | 1125 ms | 1125 ms |
| Source audio to first text, `1.wav` | 1125 ms | 1275 ms |
| Empty decodes before first text, `0.wav` / `1.wav` | 2 / 2 | 5 / 6 |
| Paced decode mean / p95 | 35.18 / 43.36 ms | 47.01 / 57.08 ms |
| Paced total decode calls (6 streams, including finalization) | 225 | 453 |
| Paced sum of native decode elapsed / source audio duration | 0.1130 | 0.3041 |
| Paced weighted RTF | 1.0062 | 1.0166 |
| Unpaced weighted RTF | 0.08815 | 0.22378 |
| Paced CPU percent of one logical core | 46.42% | 102.20% |
| Observed peak working set / commit | 243.32 / 578.60 MiB | 434.04 / 770.27 MiB |
| Model load (one observation/group) | 3.232 s | 6.370 s |
| Strict normalized corpus WER (per repetition, both modes) | 1/66 (1.52%) | 3/66 (4.55%) |

The strict normalized WER is entirely attributable to `dishonoured` vs `dishonored` (both models) and `for ever` vs `forever` (candidate, two edit operations) on `1.wav`; neither differs semantically from the reference. Both correctly transcribed `0.wav`. Keep the reported strict WER and note the orthographic/tokenization difference rather than claiming worse semantic recognition or broader accuracy from two clips.

Example paced trace `r1-paced-0.json`: the control decoded after 475, 800 and 1125 ms of source audio, with the first two results empty; X-ASR decoded after 325, 475, 650, 800, 950 and 1125 ms, with the first five empty. Both emitted `AFTER` at the same source position. First-text decode wall time was 26.73 ms vs 34.38 ms in that repeat, and result elapsed 1127.55 vs 1135.16 ms. Earlier empty calls overlap the subsequent real-time audio acquisition; they are not additive to the live critical path. The 150 ms earlier readiness never translated into earlier first text on either recorded source, and X-ASR required 150 ms more source audio on `1.wav` in every paced/unpaced trial. X-ASR made about twice as many native calls and required 2.54x the unpaced wall time per audio duration; peak working set was 1.78x. These are measurements for the selected local artifacts/runtime, not model-family or scaling guarantees.

**Recommendation pending owner review:** retain the existing June Zipformer for latency and CPU efficiency; do not integrate X-ASR just because its nominal stride is shorter. The model-only comparison does not establish the hypothetical gateway X-ASR latency (no serving run was performed). The small 3.6 ms median regression on `0.wav` is not a robust estimate, but the unchanged or increased source-audio requirement, repeat-stable first-text decode positions, higher execution cost and absence of demonstrated gain do not justify the integration for the current objective. The 300 ms target remains unmet. Preserve the candidate artifacts and diagnostic profile. The next active task is the [retained-control token emission investigation](TOKEN_EMISSION_LATENCY_PLAN.md), including research, source inspection and separately approved model-only alignment/decoder experiments. No candidate selection is implied; no production pre-roll, VAD, scheduler or default-model changes authorized.

## Steps 6-7 - Integration and end-to-end validation (not authorized yet)

If selected, extend the existing worker recognizer/profile boundary; reuse the inference coordinator, native executor, batching, admission and cleanup invariants. Preserve the baseline and keep default selection unchanged until explicit approval. Run native/worker smoke, lifecycle, batching and full regression with live etcd; then matched native/direct/gateway one-client comparisons. Report historical and matched results separately, including endpoint-to-final and speech-end-to-final, WER and measured inference timings. Provide focused commit commands after each approved slice. See [Nemotron plan](NEMOTRON_EVALUATION_PLAN.md) for shared integration and benchmark invariants.
