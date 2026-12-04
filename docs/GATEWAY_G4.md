# G4: Pinned Silero adapter and bounded VAD Coordinator

G4 implements actual native VAD inference with isolated session state, bounded submission and cancellation ownership. It consumes G3 frames and returns probabilities. G5 still supplies speech segmentation/utterance policy, and G6-G8 supply worker/discovery/production composition. The default gateway remains live but not ready; this slice does not falsely enable its WebSocket speech pipeline.

## Model/runtime compatibility gate

The selected reproducible baseline is Silero v5.1.2 ONNX FP32, repository commit 6478567951ae5c9979ad7b234185b5515f4be7a1, running on onnxruntime==1.20.1 with CPUExecutionProvider and NumPy 1.26.1. This is a validated baseline choice, not a claim about the newest or best model. Exact metadata, immutable URLs, byte size and model/license hashes are in [the manifest](models/silero-vad-v5.1.2.json).

The upstream [pinned wrapper](https://github.com/snakers4/silero-vad/blob/6478567951ae5c9979ad7b234185b5515f4be7a1/src/silero_vad/utils_vad.py) requires 512 analysis samples plus the stream's previous 64 context samples: effective input [1,576]. Recurrent state is float32 [2,1,128], sample rate is an int64 scalar 16000, and output is a float32 [1,1] probability plus the next state. Context begins as zeros and is updated from the current frame's last 64 samples. Omitting context can produce incorrect probabilities despite a shape accepted by the dynamic graph. The pinned source was read and the local graph contract/warm-up tested.

One immutable CPU InferenceSession is shared; every SileroStream owns its recurrent/context arrays. Upstream [ONNX Runtime architecture](https://onnxruntime.ai/docs/reference/high-level-design.html#key-design-decisions) documents concurrent Run on a shared session. The native regression test synchronizes two threads and compares separate stream sequences against isolated references; the WAV smoke additionally checks concurrent speech/silence against sequential results. These support the selected CPU setup; GPU/provider/runtime changes need revalidation. No shared mutable OnnxWrapper, Torch dependency, quantization or VAD batching is introduced.

## Files and boundaries

| File under services/gateway/src/asr_gateway | Responsibility |
|---|---|
| ports/vad.py | Async owned-frame session/provider ports and synchronous native model/stream interfaces |
| infrastructure/vad/silero.py | Bounded artifact read/hash, native model construction, input/output validation, warm-up and private stream context/state |
| application/vad_coordinator.py | Process-local executor, session registry, ordering, job capacity, native-frame forks and shutdown ownership |
| config.py, main.py | Validated ORT thread settings and correlated probability/job/thread log fields |
| tools/download_silero.py (repository root) | Explicit pinned model/license download and verification; startup never downloads assets |
| tools/check_gateway_vad.py (repository root) | Native model/coordinator/G3 WAV and silence smoke with sequential/concurrent comparison |
| tests/test_gateway_vad_coordinator.py | Controlled threaded fakes for concurrency, bounds, cancellation, ordering and cleanup |
| tests/test_gateway_silero.py | Context/state validation and optional real shared-model concurrency |

## Ownership and execution flow

1. VadCoordinator.create constructs a dedicated executor and loads the model through a tracked startup task. Hash verification, ONNX load/validation/warm-up and model/stream cleanup execute off-loop.
2. open_session synchronously reserves a unique registry slot before awaiting native stream creation. Opening and closing sessions still occupy capacity. Max sessions defaults to 32, supplied from max_sessions.
3. probability accepts one G3 VadFrame in real sample order for that session. It verifies 512 analysis samples, 1-512 real samples, matching session ID and the next real sample offset. Concurrent or duplicate/gapped frames fail explicitly.
4. The coordinator forks the caller's raw span, reserves a queued/running job and submits work. The original frame remains the caller's responsibility, allowing G5 to inspect its real range or capture pre-roll after the probability returns. Rejected jobs close only the temporary fork; they do not consume input or advance offsets.
5. The executor normalizes the held frame after job admission, then invokes the native stream. Queued inference does not allocate normalized arrays ahead of execution. Native state is never accessed concurrently for one stream; different streams can run on two executor threads.
6. Native completion triggers an event-loop callback that closes the private raw fork and returns the job permit. A successful active session advances its real next_sample and returns the probability. Invalid/native errors poison and close that stream rather than reusing uncertain state.
7. Closing a session waits for pending open/inference, then runs stream.close through bounded executor admission. The registry entry is removed after cleanup. Repeated callers share the same cleanup task.
8. Coordinator shutdown first refuses new work, awaits all session ownership, closes the shared model, then joins executor threads off-loop. Repeated shutdown waits share one owner task.

The async VAD port now accepts the owned frame instead of the unused G1 normalized-sequence placeholder; this makes raw ownership and permit-before-normalization visible. It changes no client/worker wire schema.

## Bounds and cancellation

| Setting / resource | Baseline and enforcement |
|---|---|
| vad_threads | 2 dedicated executor threads, configurable |
| max_vad_jobs | 32 queued plus running native operations, including open/close/startup |
| Per-session inference | One operation at a time; concurrent invocation fails rather than building an unbounded coroutine queue |
| Native session registry | max_sessions, including opening/closing ownership |
| vad_intra_op_threads / vad_inter_op_threads | New positive settings, default 1 / 1; ORT sequential graph execution |
| Normalized analysis | 512 float32 samples; allocated inside an admitted executor job |
| Recurrent/context state | Separate per session; CPU model/session is shared |
| Raw PCM | G3 frame forks retain their existing account charges until physical completion |

Inference admission fails fast with GatewayOverloaded when queued/running jobs are full; input offsets and the caller's frame stay intact for the application to handle. Lifecycle operations may wait for a permit, but their callers are bounded by the session registry. ThreadPoolExecutor.max_workers alone is not the queue bound.

Cancelling a probability await does not cancel its native future. The stream is logically closed, late output is suppressed, its raw fork and permit remain held, and one cleanup owner waits for native completion before destroying state. The same rule applies to a job still queued. Cancellation of a session/coordinator close waiter does not cancel the shared cleanup task. Abandoned startup/open waits retain ownership of any model/stream they eventually create.

An outer drain deadline may stop waiting, but cannot terminate a stuck native call. Keep the event loop alive for owned cleanup; a permanently stuck call requires process supervision. Coordinator shutdown intentionally waits for native ownership instead of force-releasing permits/state. G8 will compose this with gateway draining/readiness; G4 has no startup-readiness shortcut or production fake.

## Windows setup and native smoke

From the repository root:

```powershell
& .\.venv\Scripts\uv.exe sync --all-packages --locked --inexact
& .\.venv\Scripts\python.exe tools/download_silero.py
& .\.venv\Scripts\python.exe tools/check_gateway_vad.py models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --config services/gateway/config.example.yaml
```

Model and MIT license are verified before writing; an existing mismatched file fails rather than being overwritten. Assets stay external under the ignored models directory. The model adapter itself verifies the fixed size/hash before native loading. Use --directory for a different download directory; use --model or configured vad_model_path for the smoke path. No network call occurs during inference.

Enable correlated runtime traces with ASR_GATEWAY_LOG_LEVEL=DEBUG. Look for vad_model_ready, vad_session_opened/closed, vad_job_submitted/completed, vad_probability and vad_coordinator_closed. Probability logs carry session_id, real sample_start/sample_end, speech_probability and thread_name; admission logs show vad_jobs. Supply instance_id when composing the coordinator for gateway process correlation. No raw audio is logged.

Run tests including the actual CPU graph:

```powershell
$env:ASR_TEST_SILERO_MODEL = 'models/silero-vad-v5.1.2/silero_vad.onnx'
& .\.venv\Scripts\python.exe -m pytest -q tests/test_gateway_vad_coordinator.py tests/test_gateway_silero.py
& .\.venv\Scripts\python.exe -m pytest -q
```

Without ASR_TEST_SILERO_MODEL the native adapter integration case skips explicitly; fake tests still require no model. Fifteen new cases cover two-thread responsiveness/isolation, bounded queue/normalization, ordering, running/queued cancellation, close-wait cancellation, late result suppression, native errors, startup/open cancellation, startup failure cleanup, strict input/context/state and real shared-model calls.

## Debugging exercise

In VS Code choose .venv/Scripts/python.exe and run tools/check_gateway_vad.py with the WAV path and optional --config argument, cwd at repository root.

1. Break in VadCoordinator.create/load. Confirm the constructor factory runs on asr-vad executor threads, not the asyncio event-loop thread. Inspect configured jobs/threads.
2. Break in open_session and _open. Follow the session ID from registry reservation to independent SileroStream state/context. Fresh streams have zero state/context.
3. Break in probability and _submit. Inspect the real sample range, next_sample, _requesting/_busy and outstanding_jobs. One caller frame plus its native fork still charge the same G3 backing blocks once.
4. Break in infer and SileroStream.probability. Inspect normalized shape (512,), effective input (1,576), state (2,1,128), sr scalar and the probability. Select the actual executor thread in VS Code's call stack.
5. Trace completed -> held frame close/permit return -> stream cleanup. Final outstanding_jobs, session_count and budget.used_bytes must be zero.

For cancellation, debug test_cancelled_inference_retains_raw_permit_and_session_until_native_returns. Stop after task.cancel and inspect one outstanding job, 1,024 retained PCM bytes and an unclosed native stream; after releasing the fake gate those return to zero and native close runs once. The threaded fake test uses finite diagnostic guards, so lengthen only local test guards for long debugger pauses and revert afterward. The synchronous model checks are not benchmark runs; do not interpret paused timing as performance.

## Recorded validation: 2026-12-04

| Check | Observed result |
|---|---|
| Model | Silero v5.1.2 FP32, 2,327,524 bytes; pinned hash matches manifest |
| Runtime | ONNX Runtime 1.20.1 CPU; NumPy 1.26.1; Python 3.11.9; Windows 10 build 26300 |
| Setup | Locked uv sync passed; 59 packages; existing worker runtime/schema unchanged |
| New tests | 15 passed including actual shared-model integration |
| Full suite | 137 passed, one live-etcd case skipped |
| Ruff/mypy | Lint/format pass; mypy checks 31 gateway modules plus two tools (33 files) |
| WAV and equal-length silence | 208 probabilities each, in independent streams |
| Sequential versus concurrent | Maximum absolute probability difference 0.0 |
| Fixture sanity | Speech max 0.9999606609344482; silence max 0.01201203465461731 |
| Cleanup | Retained PCM 0; outstanding jobs 0; sessions 0 |

The fixture sanity check is not a VAD accuracy/latency benchmark or a validation of G5 endpoint thresholds. No capacity/headroom tuning or production scale claim follows. Model/package/CPU/provider changes require rerunning compatibility, parallel isolation and cancellation checks.

As in earlier slices, the managed checks used process-local telemetry suppression and an isolated test subprocess with plugin autoload disabled, inherited proxies removed and external socket connections denied. Some redirected focused runs printed a pyreadline3 console teardown warning after passing; the full suite and native CLI completed without that warning. Native results were not inferred from a skipped/blocked run. No machine-wide settings changed.

## Five suggested commits

No commits were created automatically. Run from the repository root:

```powershell
git add -- pyproject.toml services/gateway/pyproject.toml uv.lock services/gateway/src/asr_gateway/ports/vad.py services/gateway/src/asr_gateway/infrastructure docs/models/silero-vad-v5.1.2.json tests/test_gateway_silero.py
git commit -m "feat(gateway): add pinned Silero ONNX adapter"

git add -- services/gateway/src/asr_gateway/application/vad_coordinator.py tests/test_gateway_vad_coordinator.py
git commit -m "feat(gateway): bound VAD execution and cancellation ownership"

git add -- services/gateway/src/asr_gateway/config.py services/gateway/src/asr_gateway/main.py services/gateway/config.example.yaml tests/test_gateway_config.py
git commit -m "feat(gateway): configure VAD execution and flow logging"

git add -- tools/download_silero.py tools/check_gateway_vad.py
git commit -m "test(gateway): add reproducible native VAD smoke tools"

git add -- README.md AGENTS.md docs/ARCHITECTURE.md docs/IMPLEMENTATION_PLAN.md docs/GATEWAY_G4.md
git commit -m "docs(gateway): record G4 validation and debugging flow"
```

Next: G5 Utterance Manager with fake allocator/worker, after approval.
