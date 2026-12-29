# P0 — Nemotron model evaluation and integration

**Status:** proposed implementation plan for owner review; documentation only. No candidate has been downloaded, validated, selected or integrated. Each implementation slice requires separate approval.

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

**Exit:** owner receives verified artifact manifest and smoke results for both candidates (or a documented blocker). If a candidate cannot run safely under the pinned environment, obtain approval for a changed plan before continuing. Supply exact PowerShell commands after Step 1 approval; no downloads are authorized by this document.

### Step 2 — Extend standalone benchmark only

Current `tools/run_sherpa_baseline.py` uses `services/worker/src/asr_worker/model_profiles.py`, where the component suffix and `fp32`/`int8-encoder` rules assume Zipformer names. The benchmark currently loads inside `run()` and supports one WAV with optional pacing. Preserve its existing CLI, legacy defaults, file resolution, output fields and tests for Zipformer.

Proposed clean design (confirm exact interfaces after Step 1):

- **Immutable model profile/value object:** explicit directory, artifact names keyed by role, architecture, supported precision variants and model-specific validated recognizer settings. Use profile-driven selection rather than filename guessing or scattered model-name conditionals. Preserve existing profile IDs and precision semantics; add separate proposed IDs for Nemotron 80 and 160 ms with a verified INT8 variant. Fail fast on missing, incompatible or unsupported variants.
- **Factory/composition boundary:** isolate native recognizer construction from benchmark orchestration. Reuse `OnlineRecognizer.from_transducer` if verified for both families; use a small strategy/adapter only when real runtime behavior differs. Do not duplicate native I/O logic or introduce an abstract factory hierarchy without need. A shared data-only profile type is fine if existing serving resolution stays unchanged; alternatively keep candidate profiles benchmark-local until Step 7. Candidate profiles must not become accepted serving profiles in Phase 1.
- **Separation of concerns:** recognizer loading, independent fresh stream lifecycle, PCM feed/pacing, monotonic tracing, WER normalization, process RSS sampling and reporting. Load once per controlled run, warm using a separate fresh stream, then measure fresh streams serially. Keep load time distinct from stream-open time and first partial; validate finalization/tail behavior rather than assuming the existing 660 ms tail is suitable for each model. Keep tail policy held fixed where possible and record any model-specific requirement as a comparison limitation.
- Add shared, explicit corpus manifest for WAV paths, transcript, audio SHA-256, independently annotated speech onset/end, sample format; record interval, thread count, profile, precision, decoding method, pacing, versions, warmup and repetition order. Keep exact raw transcripts along with normalized WER. Maintain small focused functions and typed interfaces, meaningful invariant tests and comments explaining file/function responsibilities.
- Unit tests for profile resolution, unsupported variants, old CLI/report compatibility, time origins, warmup exclusion, corpus annotations, percentile aggregation, normalization and failure accounting; optional native smoke only with actual artifacts. Production gateway/worker behavior, accepted profile configuration, defaults and wire contracts must remain unchanged. No serving adapter implementation until approval in Step 6 and Step 7.

**Exit:** focused regression passes, existing Zipformer standalone command remains compatible and benchmark accepts separately selectable verified candidates. Review the diff and exact manual commands before running the matrix.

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
| 1 | Download and verify models | P0 — next, awaiting approval |
| 2 | Extend standalone benchmark | P0 — after verification and approval |
| 3 | Controlled benchmarks | P0 — owner-run batch |
| 4 | Compare metrics | P0 — pending evidence |
| 5 | Investigate decoding behavior | P0 — pending evidence |
| 6 | Select model | P0 — approval gate |
| 7 | Integrate selected model | P0 — separate approval |
| 8 | Correctness and regression | P0 — approval for any additional code slice |
| 9 | End-to-end benchmarks | P0 — owner-run matched comparison |
| 10 | Review and document results | P0 — explicit approval before default switch |

Follow `AGENTS.md`: pragmatic design patterns only at real boundaries, lean modular typed code, no code until owner approval, exact PowerShell commands for manual experiments, focused tests and commits. A passed Step 1 compatibility smoke is not the Step 6 selection gate. The 32-client stability gate, scaling roadmap and other optimizations stay deferred.
