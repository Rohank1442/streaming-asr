# G0: Gateway integration audit

Date: 2026-12-04. Scope: inspect the repository and rerun the worker baseline before the first gateway code slice. Gateway implementation has not started. This audit changes documentation only.

## Result

The implemented worker supports the adopted gateway baseline without a worker wire change. There is no services/gateway directory or asr_gateway package yet. The root uv workspace currently includes only asr_contracts and asr-worker. G1 scope is prepared below and awaits approval under AGENTS.md's per-slice rule.

## Actual integration contract

| Concern | Inspected implementation | Gateway action |
|---|---|---|
| Service | streaming_asr.worker.v1.RecognitionWorker | Reuse generated shared contracts |
| Recognition | RecognizeRequest stream -> RecognizeEvent stream | One independent RPC per utterance |
| Allocation | allocate: AllocateUtterance(utterance_id, audio_format) | Wait for accepted before audio |
| Acceptance | Native stream opened and capacity reserved before accepted event | Keep bounded gateway audio until accepted |
| Audio | sequence explicitly present, zero-based; pcm aligned, 2–3,200 bytes | Prefer 640-byte / 20 ms chunks, preserve shorter boundary samples |
| Finish | expected_chunk_count explicitly present, then client half-close | Drain queued writes, send count, close requests, continue reading |
| Results | utterance_id plus accepted, partial or final; final text may be empty | Add session identity and result_sequence locally; require final plus OK |
| Cancellation | Cancel RPC; no CancelUtterance payload | Cancel abandoned attempts and disconnected utterances |
| Status | state, capacity, occupied_slots, pending_audio_bytes, ready_queue_depth, active_batch_size | Poll/cache actual fields; attach local identity, generation and freshness |
| Discovery | /streaming-asr/v1/workers/<instance_id>, JSON instance_id/address | Snapshot/watch that prefix and invalidate restarted instances |
| Native ownership | One inference executor thread, one outstanding native operation at a time | Gateway does not access worker native objects |
| Cleanup | Worker owns stream closure and exactly-once capacity release | Never decrement worker counters from gateway |

Sources: recognition.proto and rpc.py under packages/asr_contracts/src/asr_contracts/v1; worker bootstrap.py, grpc_service.py, recognition_session.py, worker.py, inference_executor.py, config.py and worker_registration.py under services/worker/src/asr_worker; existing tests and WORKER_BENCHMARK.md.

The handover's conceptual extra RPC/metadata fields were reconciled in the adopted spec and STREAMING_CONTRACT.md. No further wire discrepancy was found in this audit. Worker registration does not advertise model/protocol capabilities: v1 must use the configured compatible homogeneous pool rather than inventing metadata. No live discovery watch client exists yet; G7 validates its revision and reconnect behavior.

## Baseline evidence from this audit

| Check | Observed result |
|---|---|
| Existing worker regression suite | unittest discovered 66 tests: 65 passed, one skipped; exit code 0 on environment-adjusted run |
| Live-etcd integration | Skipped: ASR_TEST_ETCD_ENDPOINT was not configured; no live-etcd claim |
| Real native model smoke | Existing make_server/application/coordinator/executor composition over an ephemeral loopback gRPC listener; existing smoke.transcribe with real 0.wav |
| Fixture | 6.625 seconds, mono 16 kHz PCM16, 332 paced chunks |
| Responses | Acceptance before audio, 13 partials, one final containing yellow lamps, successful RPC completion |
| Resource release | GetStatus occupied_slots was zero before and after; server/native cleanup completed |

The native smoke ran client and gRPC listener in the audit process with the real Sherpa model on its dedicated executor; it was not a new multi-process benchmark or a new watchdog/discovery integration run. Existing runtime tests separately exercised lifecycle, watchdog and lease behavior with fakes. Previously recorded W12 multi-stream benchmark evidence remains in WORKER_BENCHMARK.md; it was not repeated or retuned here.

Observed Python: 3.11.9. Imported packages: grpcio 1.71.0, protobuf 5.29.6, numpy 1.26.1, sherpa-onnx 1.12.29. Model directory: models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17, existing full-precision model filenames used by SherpaRecognizer.

## Environment findings

- uv is unavailable on PATH and in this venv; no uv.lock exists. pytest, pytest-asyncio, Ruff and mypy are also absent from the venv.
- The venv contains native ASR/NumPy dependencies. grpc/httpx/aiohttp are available in the base interpreter's site-packages. Audit commands added source directories and that base site directory to process-local PYTHONPATH; this mixed environment is a workaround for baseline verification, not a reproducible package installation.
- All existing tests use unittest.TestCase or IsolatedAsyncioTestCase, so Python's standard unittest runner exercised the current suite without adding a runner dependency.
- The first run had one metrics-test error caused by an inherited SOCKS proxy and missing socksio. The rerun removed HTTP_PROXY/HTTPS_PROXY/ALL_PROXY only from the test subprocess environment; local HTTP metrics then passed. No machine proxy settings or source files were changed. Expected error logs from injected failure tests are not test failures.
- FastAPI/Uvicorn exist in the base interpreter but are not declared in a gateway package. pydantic-settings is unavailable. G1 must declare/install gateway dependencies and establish an isolated reproducible setup rather than rely on base site-packages. Dependency/version selection and lock resolution are implementation work, not claimed complete here.

## Proposed G1 implementation scope

| Files / area | Concrete responsibility |
|---|---|
| services/gateway/pyproject.toml; root pyproject.toml; uv.lock | Declare asr-gateway, shared contracts and web/config dependencies; extend existing workspace and lock the environment |
| src/asr_gateway/__init__.py, main.py, bootstrap.py | Explain module roles, expose process entry point, assemble dependencies and own lifespan |
| src/asr_gateway/config.py | Typed immutable configuration; built-in/YAML/environment precedence; finite limits and timeout relationships |
| src/asr_gateway/domain/session.py, utterance.py, worker_snapshot.py, errors.py | Explicit typed states/data/errors independent of FastAPI/gRPC/native packages |
| src/asr_gateway/ports/vad.py, discovery.py, worker_client.py | Narrow typed dependency contracts needed for startup and later adapters; no duplicate worker implementation |
| src/asr_gateway/application/lifecycle.py | Starting/ready/draining/stopped ownership; readiness from dependency state; safe async shutdown |
| src/asr_gateway/transport/health.py | /health/live and /health/ready; test with fake readiness providers |
| tests/test_gateway_config.py, test_gateway_domain.py, test_gateway_lifecycle.py, test_gateway_health.py | Follow existing root tests convention; deterministic fakes for limits, state isolation and lifecycle/health |
| README.md and implementation notes | Actual PowerShell startup/check commands, logs and one debugger exercise |

Keep files proportional to implemented behavior; do not create empty scheduling/native/transport adapters merely to fill the suggested directory tree. G1 does not implement the WebSocket recognition protocol, Silero, discovery watches or worker streaming adapters; those follow G2–G7. Health endpoints can be tested with fakes, while a default unintegrated gateway must report not ready rather than falsely claim usable VAD/workers.

G1 takes the adopted section 17 settings: two VAD threads, one operation per session, two outstanding utterances, 32 sessions, 32,000 PCM bytes/session, global PCM 1,024,000 bytes, 32 queued/running VAD jobs, bounded output and polling/channels. These are development limits, not capacity results. Full enforcement of data-path bounds belongs to the milestones that implement those paths; G1 validates configuration and ownership contracts.

One integration detail for later overlap checks: the worker's current default capacity is one. Gateway support for two outstanding utterances does not guarantee both will be admitted by that worker; exercise overlap with appropriately configured capacity or multiple workers while retaining authoritative worker admission.

Proposed G1 commit boundaries:

1. feat(gateway): add package configuration and domain contracts
2. feat(gateway): add lifecycle ownership and health endpoints

Run relevant unit/component checks, lint/type checks when installed, and existing worker regressions after the approved G1 changes. Report prerequisites that cannot be installed or verified. Do not change the worker proto, native executor or model to make gateway tests pass.

## Reproduce baseline checks and debug one utterance

Run from the repository root. This audit workaround extends only the launched command's environment; prefer the isolated project setup once G1 provides it.

```powershell
$asrAuditBaseSite = & .\.venv\Scripts\python.exe -c "from pathlib import Path; import sys; print(Path(sys.base_prefix) / 'Lib' / 'site-packages')"
$env:PYTHONPATH = ((Join-Path $PWD.Path 'services/worker/src'), (Join-Path $PWD.Path 'packages/asr_contracts/src'), $asrAuditBaseSite) -join ';'
& .\.venv\Scripts\python.exe -c "import os,runpy,sys; [os.environ.pop(k,None) for k in list(os.environ) if k.lower() in ('http_proxy','https_proxy','all_proxy')]; sys.argv=['unittest','discover','-s','tests','-q']; runpy.run_module('unittest',run_name='__main__')"
```

For a manual two-terminal smoke, run the PYTHONPATH setup above in each terminal, start the existing worker in the first, and run the existing smoke client in the second:

```powershell
# Terminal 1
& .\.venv\Scripts\python.exe -m asr_worker.main --model-dir models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 --metrics-port 9108 --log-level DEBUG

# Terminal 2
& .\.venv\Scripts\python.exe -m asr_worker.smoke models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --expect-contains 'yellow lamps'
```

Debug trace: break in RecognitionService.recognize, then InferenceWorker.allocate and the application's acceptance emit. Inspect utterance_id, occupied_slots and the mapped audio sequence. Step to start_cleanup/_close_and_release only after finalization or failure; partials must not release the slot. Pausing a real-time client/server may trigger deadlines or the inference watchdog, so use explicit local debug settings and never treat paused runs as benchmark evidence. G1's first new breakpoint will be gateway bootstrap, where dependency readiness and resource ownership should be visible.

## Approval boundary

G0 inspection and baseline are complete with the environment/live-etcd limitations above. AGENTS.md and the adopted milestone plan require a separate review/approval before G1 code. This report is the concrete G1 proposal for that approval.
