# G1: Gateway foundation and debugging walkthrough

G1 implements the first approved gateway code slice. The HTTP process starts and owns a lifecycle; VAD, discovery and recognition are not integrated yet. The normal initial result is /health/live = 200 and /health/ready = 503. The not-ready reasons are explicit, not a successful synthetic readiness check. See [spec](GATEWAY_IMPLEMENTATION_SPEC.md) and [implementation plan](IMPLEMENTATION_PLAN.md#gateway-implementation-sequence).

## Files and execution flow

| Module under services/gateway/src/asr_gateway | Responsibility |
|---|---|
| main.py | Parse --config, load settings, configure JSON logs and start Uvicorn |
| config.py | Validate immutable settings: built-in defaults < explicit YAML < ASR_GATEWAY_ environment |
| bootstrap.py | Create one app, acquire injected async resources, start lifecycle, attach health, close resources in reverse order |
| application/lifecycle.py | Event-loop-owned process state and immutable dependency readiness snapshots |
| domain/session.py | Validated audio format and connected/listening/closing/closed transitions |
| domain/utterance.py | Created/allocating/active/finalizing/terminal transitions, including endpoint before acceptance |
| domain/worker_snapshot.py | Immutable membership and actual worker status data, with local sample timestamp |
| domain/errors.py | Application failures independent of transport mapping |
| ports/vad.py | Independent VAD session handles, normalized sample probabilities and asynchronous closure |
| ports/discovery.py | Reconciled full membership snapshots from the future discovery adapter |
| ports/worker_client.py | Allocation/audio/finish/cancel/status operations behind the existing worker contract |
| transport/health.py | Pure HTTP snapshot mapping; no synchronous worker/etcd/native probes |

The app lifecycle runs STARTING -> SERVING -> DRAINING -> STOPPED, or FAILED on startup/runtime/cleanup failure. SERVING means the HTTP app is up. Readiness additionally requires usable VAD, synchronized discovery and at least one fresh eligible worker. Dependency loss makes readiness false while liveness stays true. Draining rejects readiness and ignores late dependency publication; cleanup must finish before STOPPED.

Each create_app call creates independent ownership with a gateway instance ID. The composition root accepts async context managers for future dependency resources. Startup failure closes resources already acquired; normal exit closes them in reverse order after disabling readiness. A finite cleanup timeout propagates failure to the server. G1 resources are asynchronous contexts only; native ownership/cancellation permits will be implemented and validated in G4.

Domain objects do not yet buffer audio or call native code. Utterance.request_finish while ALLOCATING records finish_pending, and later acceptance moves directly to FINALIZING; forwarding/draining rules are implemented in G5. No selection strategy, etcd client or native fake is installed as a production fallback.

## Run and inspect

Use the [README setup](../README.md#run-the-gateway-foundation-on-windows), then run:

```powershell
& .\.venv\Scripts\python.exe -m asr_gateway.main --config services/gateway/config.example.yaml
```

Expected liveness body: state serving, live true, ready false. The readiness endpoint returns 503 with vad_not_ready, discovery_not_synchronized and no_eligible_workers. /v1/asr/stream is not registered in G1. Missing/invalid explicit YAML, unknown keys, invalid format, limits or deadline relationships fail startup. With no --config, use built-in defaults and environment overrides. No implicit .env or secrets-file source is loaded. Configuration is frozen after startup and requires restart to change.

## Configuration inventory

All values below are provisional and configurable via the uppercase field name prefixed ASR_GATEWAY_. Recognizer format/frame sizes remain restricted to the adopted baseline. Resource ceilings are validated now; runtime enforcement arrives with the component that owns each resource. A supplied vad_model_path must exist, but model loading/compatibility is deferred to G4. Relative paths are interpreted from the process working directory; use the repository root or an absolute path.

| Settings | Defaults / units |
|---|---|
| host, port, log_level | 127.0.0.1, 8000, INFO |
| sample_rate_hz, channels, encoding | 16000, 1, pcm_s16le |
| client_chunk_samples, vad_frame_samples | 320, 512 samples |
| vad_threads, max_vad_jobs, max_vad_operations_per_session | 2, 32 queued+running, 1 |
| vad_model_path | null until adapter integration |
| onset_probability, offset_probability, onset_frames | 0.50, 0.35, 1 frame |
| pre_roll_ms, endpoint_silence_ms | 200, 500 ms |
| max_sessions, max_outstanding_utterances_per_session | 32, 2 |
| max_session_audio_bytes, max_pending_audio_bytes | 32,000 per session, 1,024,000 process-wide |
| max_worker_entries, max_worker_channels, max_status_polls | 32, 32, 8 |
| status_poll_ms, status_rpc_timeout_ms, status_max_age_ms | 500, 300, 1500 ms |
| acceptance_timeout_ms, allocation_timeout_ms, max_allocation_retries | 100 ms, 200 ms total, 2 retries (at most 3 attempts) |
| max_outbound_messages, max_outbound_bytes | 64, 262,144 per session |
| initialization_seconds, websocket_write_seconds | 5, 2 seconds |
| shutdown_grace_seconds, inactivity_seconds, finalization_seconds | 30, 5, 2 seconds |
| max_utterance_seconds | 60 seconds |
| etcd_endpoint, discovery_prefix | http://127.0.0.1:2379, /streaming-asr/v1/workers/ |

Validation rejects nonpositive/nonfinite limits, boolean numeric values, unsupported audio/window sizes, unaligned PCM ceilings, buffers too small for pre-roll/a VAD frame, global PCM below a session ceiling, offset >= onset, acceptance wait above total budget, freshness below a poll interval or status timeout, malformed endpoints and unknown YAML fields. The Uvicorn connection-drain allowance rounds fractional grace seconds upward; async resource cleanup uses the configured seconds directly.

## First debugger exercise

1. Select .venv/Scripts/python.exe in VS Code and launch module asr_gateway.main with the --config argument above and cwd set to the repository root.
2. Break in bootstrap.create_app. Inspect settings.port, settings.vad_threads and runtime.state: STARTING. No native model is loaded.
3. Break at runtime.start() inside lifespan. Inspect resources; in G1 it is empty. Step over and inspect runtime.status(): SERVING, live true, ready false with the three missing-dependency reasons.
4. Continue, then request /health/ready from a second terminal. Break in transport.health.respond and inspect the returned snapshot and chosen HTTP code (503). This handler performs no network/model operation.
5. Stop at begin_draining during Ctrl+C. Readiness must be false before resource cleanup; STOPPED is reached after cleanup. A deliberately paused process should not be used for timing measurements.

Look for structured gateway_started, gateway_dependencies_changed, gateway_draining, gateway_stopped and gateway_failed events with gateway_instance_id/state/ready. Instance IDs live in logs and health responses, not metric labels. HTTP access logging is disabled by the gateway entry point to keep this trace focused.

## Verification

Run configuration/domain/lifecycle/HTTP tests with fake resources; test startup rollback, state isolation, dependency loss, cancellation, cleanup deadlines, YAML/environment precedence and actual ASGI response mapping. Worker regression tests remain part of the gate. Inspect exact results recorded with this milestone; never infer end-to-end ASR functionality from these health checks.

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_gateway_config.py tests/test_gateway_domain.py tests/test_gateway_lifecycle.py tests/test_gateway_health.py
& .\.venv\Scripts\python.exe -m ruff check services/gateway tests/test_gateway_*.py
& .\.venv\Scripts\python.exe -m mypy services/gateway/src/asr_gateway
```

Use uv.lock for runtime/dev versions. This environment needed process-local writable uv cache/temp/LOCALAPPDATA paths for editable builds because its sandbox default paths contain braces; those overrides do not change project source or machine settings. The G0 inherited SOCKS-proxy issue can also affect worker metrics tests; remove proxy variables only in the local test subprocess if necessary, as documented in GATEWAY_G0_AUDIT.md. Do not change network configuration globally.

### Recorded results: 2026-12-04

| Check | Observed result |
|---|---|
| Gateway configuration/domain/lifecycle/health tests | 20 passed, including integer baseline values supplied as environment strings |
| Complete worker and gateway suite | 85 passed, 1 skipped; the skipped case requires ASR_TEST_ETCD_ENDPOINT |
| Ruff lint and format check | Passed for gateway sources and all four gateway test files |
| mypy | Passed for 17 gateway source modules |
| uv lock --check | Passed; 51 packages resolved and the committed lock matches project declarations |
| Actual loopback HTTP through Uvicorn | live 200, ready 503 with three explicit missing dependencies, absent recognition route 404 |
| Graceful HTTP server shutdown | gateway_started -> gateway_draining -> gateway_stopped; final state STOPPED |
| Entry point | python -m asr_gateway.main --help works through the editable package |

The HTTP smoke used an ephemeral loopback socket with the example YAML, the same app factory and Uvicorn server, and no real VAD/etcd/worker adapters. The full suite used the project venv; inherited HTTP/HTTPS/ALL proxy variables were removed only inside that test subprocess. The G0 native worker smoke was not repeated for G1 because worker code/contracts did not change. These results establish the foundation and regressions, not integrated recognition or measured capacity.

Observed Python was 3.11.9 on Windows. Installed locked versions included FastAPI 0.165.1, Uvicorn 0.55.0, Pydantic 2.14.4, pydantic-settings 2.16.4, PyYAML 6.0.4, pytest 8.4.2, Ruff 0.17.6 and mypy 1.20.2. The setup tool was uv 0.13.12. Exact transitive versions and artifact hashes are in uv.lock.

## Suggested commits

Run from the repository root. These commands stage only G1 changes; no commits were created automatically.

```powershell
git add -- pyproject.toml uv.lock services/gateway/pyproject.toml services/gateway/config.example.yaml services/gateway/src/asr_gateway/__init__.py services/gateway/src/asr_gateway/config.py services/gateway/src/asr_gateway/domain services/gateway/src/asr_gateway/ports tests/test_gateway_config.py tests/test_gateway_domain.py
git commit -m "feat(gateway): add package configuration and domain contracts"

git add -- services/gateway/src/asr_gateway/application services/gateway/src/asr_gateway/transport services/gateway/src/asr_gateway/bootstrap.py services/gateway/src/asr_gateway/main.py tests/test_gateway_lifecycle.py tests/test_gateway_health.py README.md AGENTS.md docs/GATEWAY_G1.md docs/IMPLEMENTATION_PLAN.md
git commit -m "feat(gateway): add lifecycle ownership and health endpoints"
```
