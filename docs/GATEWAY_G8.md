# G8: Complete gateway pipeline and operations

Later evidence: [G9](GATEWAY_BENCHMARK.md) now records successful native default-deadline bursts at one/two sessions, plus broader workload failures. The historical G8 diagnostic/default timing limitation below describes its original test run; G9 does not establish a general deadline or capacity guarantee.

G8 connects the public WebSocket endpoint to native Silero VAD, G7 discovery/status/round-robin allocation, and the unchanged worker gRPC service. It adds production resource ownership, dependency-based readiness, server draining, bounded metrics and a paced WAV client. G9 load generation and optimization remain separate work. Live-etcd validation remains pending; the network fixture simulates its HTTP wire protocol explicitly.

## Code and ownership

| Owner | Responsibility |
|---|---|
| `main.py` / `server.py` | Validate settings, log configuration/versions/model identity, run Uvicorn, begin session drain before closing WebSockets |
| `bootstrap.create_production_app` | Compose real adapters; acquire dependencies in lifespan and retain cleanup through cancellation |
| `runtime.GatewayRuntime` | Own one shared PCM budget, VAD coordinator, directory, monitor, allocator, channel pool, HTTP client and sampler |
| `SessionManager` / `WebSocketSession` | Reserve initializing/active/cleaning connections, supervise one reader/writer per connection, seal input and release after cleanup |
| `SpeechPipeline` / `UtteranceManager` | Ordered framing/VAD, onset/endpoint, bounded overlapping utterances, accepted audio forwarding and terminal results |
| `ObservedPipeline` / `GatewayMetrics` | Observe terminal outcomes/timings and expose bounded counters/histograms without identifiers as metric labels |
| `process_stats.py` | Sample current-process RSS off the event loop, using Windows process counters or Linux procfs |
| `smoke.py` | Read a compatible WAV, wait for initialization, send paced binary PCM while reading events, validate final/session ordering |

The gateway event loop owns application state and network I/O. The dedicated VAD executor has two native threads, with one operation per session and an explicit queued-plus-running job limit. ONNX owns its internal compute threads. RSS sampling uses the general executor for an OS query; it never touches VAD state. Each inference worker is a separate process with its existing event loop, one native inference executor and recognizer. Gateway code imports contracts, not worker implementation modules.

`create_app` remains the earlier constructor-injected foundation used by component tests. The CLI uses `create_production_app`; there is no production fake VAD, fake worker or static endpoint fallback. Creating the app acquires no native/network resources. A configured model is mandatory for production; loading validates the pinned model through the existing Silero adapter.

## Startup, readiness and drain

Startup loads/validates native VAD off-loop, starts etcd reconciliation and bounded status polling, then serves. Readiness evaluates local state on every health/admission read: VAD is usable, discovery is synchronized and at least one fresh READY worker advertises a free slot. A full pool, expired status or discovery uncertainty makes `/health/ready` return 503; `/health/live` remains 200 while serving/draining. Existing healthy utterances continue during discovery uncertainty. Health and metrics requests do not query etcd or workers.

`GatewayServer.shutdown` begins draining before Uvicorn closes client transports. New sessions are rejected; existing receivers seal input and finish retained audio, then send terminal events and `session_ended` while sockets remain writable. The existing configurable grace period bounds cooperative socket drain. Survivors are cancelled at the deadline. Logical `abort()` mutes producers before closing their output writer; asynchronous cleanup joins RPC/native owners before releasing references, PCM or session reservations.

The grace period cannot terminate a native thread. Cleanup can exceed it while a native operation finishes; a permanently stuck native call requires process supervision. Cancellation of a lifespan/close waiter cannot discard the physical cleanup owner. Shutdown closes session pipelines, allocator jobs, discovery/status tasks, channels, HTTP and native VAD, attempting the remaining resource closes even if one fails.

## Bounds and observations

Existing provisional limits remain unchanged: 32 connections, 32,000 raw bytes/session, 1,024,000 aggregate raw bytes, 32 VAD jobs, two outstanding utterances/session, 32 worker entries/channels, eight concurrent polls, 64 allocation jobs, and 64 messages/262,144 serialized outbound bytes/session. Raw accounting includes shared retained blocks and in-flight writes; the outbound bound includes the send currently in flight. Channels continue counting while retiring/closing. Native models, normalized arrays and transport buffers are additional memory, not included in raw PCM gauges. Overflow fails explicitly.

The new positive `observability_interval_seconds` defaults to 0.25 seconds. It controls local event-loop lag, CPU/RSS sampling and readiness-transition logs; it changes no scheduling or inference limits.

All metric names start with `asr_gateway_`. Outcomes use fixed categories; detailed session, utterance, attempt and worker IDs belong in logs only.

| Metric suffix/family | Meaning |
|---|---|
| `connections`, `sessions`, `utterances_owned/allocating/active/finalizing` | Current local resource/state owners; cleaning connections retain admission capacity |
| `audio_pending_bytes`, `audio_accounts`, `audio_oldest_seconds` | Unique raw-block ownership; age is oldest retained block, including pre-roll, not pure scheduler wait |
| `vad_jobs`, `vad_queue_jobs`, `vad_in_flight_jobs`, `vad_queue_oldest_seconds` | Queued/running native ownership and oldest queued operation |
| `vad_queue_wait_seconds`, `vad_execution_seconds` | Submit-to-native-start and native execution; includes model/session control operations as well as frame inference |
| `discovery_synchronized`, `discovered_workers`, `eligible_workers`, status gauges | Current membership and local status freshness; cache remains advisory |
| `worker_channels`, `worker_rpc_references`, `allocation_jobs`, `status_polls` | Actual retained local transport/allocation/poll owners |
| `allocation_seconds`, `allocation_attempts_total` | Allocation call duration and fixed attempt outcomes; no remote capacity reservation counter |
| `first_partial_seconds` | Gateway `speech_started` to first partial accepted into the outbound queue; excludes prior VAD onset delay and client delivery |
| `endpoint_to_final_seconds` | Gateway `speech_ended` to final accepted into the outbound queue, after successful worker RPC termination |
| `worker_write_seconds`, `outbound_write_seconds` | Awaited transport write duration; write completion is not proof of audio processing/client application consumption |
| `outbound_pending_messages/bytes`, `events_queued_total`, `output_errors_total` | Queued plus in-flight backlog, accepted events and explicit output errors |
| `rpc_outcomes_total` | Gateway-observed reader/cancellation outcome, not independent proof of remote native cleanup |
| `sessions_total`, `utterances_total`, `shutdown_total` | Lifecycle/outcome observations and graceful/forced socket drain |
| `event_loop_lag_seconds` | Sampling timer delay on the gateway event loop |
| `process_cpu_seconds_total`, `process_cpu_percent`, `process_rss_bytes/available` | Gateway process only; CPU 100% means one core and can exceed 100%; unavailable RSS is flagged |

Gateway timings do not establish the client-observed 300 ms candidate target. Scrape the worker separately for native ready queues, batches and inference timing. Runtime logs omit raw PCM and transcript text; the diagnostic client intentionally prints received transcripts.

## Run manually on Windows

Run from the repository root with the Python 3.11 venv and locked workspace dependencies installed. Use the existing pinned ASR model and Silero asset. If Silero is absent, follow [G4 model setup](GATEWAY_G4.md). Start a local etcd v3 server exposing its JSON gateway on port 2379 first. No production startup path silently substitutes a simulated registry.

First terminal: worker with registration enabled.

```powershell
& .\.venv\Scripts\python.exe -m asr_worker.main --model-dir models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 --etcd-endpoint http://127.0.0.1:2379 --metrics-port 9108 --log-level DEBUG
```

Second terminal: production gateway.

```powershell
$env:ASR_GATEWAY_LOG_LEVEL = 'DEBUG'
& .\.venv\Scripts\python.exe -m asr_gateway.main --config services/gateway/config.example.yaml
```

Third terminal: verify readiness, then send the WAV.

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health/live
Invoke-RestMethod http://127.0.0.1:8000/health/ready
& .\.venv\Scripts\python.exe -m asr_gateway.smoke models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --expect-contains 'yellow lamps' --json-out outputs/gateway/manual-smoke.json
Invoke-RestMethod http://127.0.0.1:8000/metrics
Invoke-RestMethod http://127.0.0.1:9108/metrics
```

Expect `session_started`, speech boundary events, partials, a final and `session_ended`, followed by normal close. The final may differ from the direct worker's transcript because VAD segments the input. The client sends the short final chunk using its actual sample duration. This simple sleep-per-chunk smoke is a functional diagnostic, not G9's drift-controlled load generator.

With dependencies unavailable, inspect the explicit 503 readiness reasons. PowerShell 7 can show the response using `Invoke-WebRequest ... -SkipHttpErrorCheck`; Windows PowerShell 5.1 reports 503 as an exception. Set breakpoints using deterministic component tests when stepping slowly: real acceptance, freshness and watchdog deadlines continue running while a debugger pauses Python.

For a local debugger run that exceeds acceptance deadlines, explicitly set diagnostic overrides before starting the gateway. These are not benchmark-derived defaults:

```powershell
$env:ASR_GATEWAY_ACCEPTANCE_TIMEOUT_MS = '1000'
$env:ASR_GATEWAY_ALLOCATION_TIMEOUT_MS = '2000'
```

Use a fresh terminal or remove these variables before evaluating the default configuration. Long debugger pauses can still expire status freshness and worker watchdogs; deterministic tests are better for slow stepping.

## Verification and remaining gate

The new tests exercise complete production composition with deterministic native VAD running off-loop and unchanged worker servers over real gRPC. Cases cover exact PCM/tail, silence and idle release, two isolated clients, two workers/overlapping finalizers, excess onset, full pool, worker errors, discovery uncertainty with a healthy call, raw/VAD/output/session ceilings, disconnect before acceptance, cancellation during native work, and graceful/forced drain. Runtime tests cover startup failure, cancellation during model load, and transport cleanup after native close failure. Metrics tests cover fixed labels, buckets, raw-block age and queued/in-flight accounting.

Network tests use real WebSocket/Uvicorn, HTTP and gRPC listeners. The optional native case uses pinned Silero and Sherpa with the ASR worker in its own process. Its HTTP registry peer is explicitly simulated; it does not prove live-etcd lease/watch behavior. Native smoke evidence is in `outputs/gateway/g8-native-smoke.json`.

The initial full run with native default acceptance/allocation budgets failed acceptance at 100 ms, while asyncio debug logs showed event-loop callbacks/tasks taking roughly 0.1-0.4 seconds. An unchanged worker test also exceeded its one-second test inactivity timeout. That run had 294 passed, two failed and two live-etcd skips. Both affected tests passed in a focused rerun after the native functional fixture returned to explicit diagnostic settings: acceptance 1,000 ms, total allocation 2,000 ms, status polling 50 ms and drain two seconds. Production defaults remain 100/200/500 ms and 30 seconds. Deadline policy has deterministic G7 coverage; native success within the default wall-clock budget is not established on this host. These functional overrides are recorded in the JSON and do not justify tuning production settings.

Results recorded 2026-12-05:

| Check | Result |
|---|---|
| Final full worker/gateway suite | 296 passed, two live-etcd skips in 115.89 seconds |
| New G8 cases | 29, including the opt-in native network case |
| Native end-to-end smoke | 106,000 samples, 332 chunks, 16 partials, one final containing `yellow lamps`, then `session_ended` |
| Physical cleanup evidence | Worker occupancy zero; gateway raw bytes, channels and allocation jobs zero after shutdown |
| Gateway lint/format | Pass for all gateway source and gateway tests/fixtures |
| Type checking | Mypy passes 74 worker/gateway source modules |
| Packaging/entrypoints | Offline locked sync and module/installed smoke `--help` pass; script addition needs no lockfile change |
| Live etcd | Still pending; current 127.0.0.1:2379 health probe timed out |

Validation used process-local telemetry suppression and a loopback-only pytest runner, as in earlier slices. The known pyreadline3 console destructor warning printed after successful exit zero; Uvicorn's selected WebSocket implementation emits deprecation warnings. A broader lint/format check also found pre-existing issues in unchanged worker tests (`test_etcd_registrar.py`, `test_sherpa_adapter.py`, `test_worker.py`); G8 leaves those unrelated files unchanged.

To run the checks with local models:

```powershell
$env:ASR_TEST_SILERO_MODEL = 'models/silero-vad-v5.1.2/silero_vad.onnx'
$env:ASR_TEST_WORKER_MODEL = 'models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17'
$env:ASR_TEST_GATEWAY_REPORT = 'outputs/gateway/g8-native-smoke.json'
& .\.venv\Scripts\python.exe -m pytest -q
$gatewayTestFiles = (Get-ChildItem tests/gateway_*.py,tests/test_gateway_*.py).FullName
& .\.venv\Scripts\ruff.exe check services/gateway/src $gatewayTestFiles
& .\.venv\Scripts\ruff.exe format --check services/gateway/src $gatewayTestFiles
& .\.venv\Scripts\mypy.exe services/gateway/src services/worker/src
```

The live-etcd tests remain opt-in; follow [G7's live checks](GATEWAY_G7.md) once a server is available. No performance/capacity tuning or 10k-session claim is made by G8.

## Debug one complete turn

Select `.venv` as the VS Code interpreter. Start the worker separately and debug module `asr_gateway.main` with arguments `--config services/gateway/config.example.yaml`; run the client in another terminal. Follow one `session_id`, then its `utterance_id` and accepted worker/attempt. Use conditional breakpoints or logpoints rather than stopping on all 332 chunks.

| Breakpoint | What to inspect |
|---|---|
| `WebSocketSession.initialize` / `receive_initialized` | Valid format, session admission, first raw PCM message |
| `SpeechPipeline.receive_audio` / `_consume` | Retained raw bytes, frame's real sample range and ordered consumer |
| `VadCoordinator._submit` / native Silero stream call | Queued/running permit, session-specific recurrent state, native thread name |
| `UtteranceManager` onset / `WorkerAllocator._allocate` | Pre-roll clipping, pending samples, current eligible status and allocation budget |
| `GrpcUtteranceCall.wait_accepted` / `UtteranceFlow._write` | Acceptance occurs before first audio; sequence/count stay ordered on one call |
| `ObservedPipeline.emit` / `OutboundWriter.run` | Worker final held until OK, client event identity, queued/in-flight output |
| `SessionManager._close` / `GatewayRuntime._close` | Native/RPC work joined before PCM, permit, connection and channel owners disappear |

For a fast failure investigation, locate the first failed boundary: readiness, VAD, allocation, audio write, RPC terminal status or outbound delivery. Compare counters before and after one turn. A healthy idle gateway may retain pooled channels and rolling pre-roll in an open session; after session/process cleanup its owned audio/jobs/channels must reach the documented baseline. Worker occupancy is checked through worker status, never decremented locally by the gateway.

## Seven suggested commits

No staging or commits were performed automatically. Apply these groups in order:

```powershell
git add -- services/gateway/src/asr_gateway/metrics.py services/gateway/src/asr_gateway/infrastructure/process_stats.py services/gateway/src/asr_gateway/application/audio_buffer.py services/gateway/src/asr_gateway/transport/outbound.py tests/test_gateway_metrics.py
git commit -m "feat(gateway): add bounded metrics and resource observations"

git add -- services/gateway/src/asr_gateway/application/vad_coordinator.py services/gateway/src/asr_gateway/application/worker_allocator.py services/gateway/src/asr_gateway/application/worker_directory.py services/gateway/src/asr_gateway/application/worker_monitor.py services/gateway/src/asr_gateway/infrastructure/worker/etcd_discovery.py services/gateway/src/asr_gateway/infrastructure/worker/grpc_client.py
git commit -m "feat(gateway): observe native VAD and worker allocation flow"

git add -- services/gateway/src/asr_gateway/application/lifecycle.py services/gateway/src/asr_gateway/application/session_manager.py services/gateway/src/asr_gateway/application/speech_pipeline.py services/gateway/src/asr_gateway/application/utterance_manager.py services/gateway/src/asr_gateway/ports/session_pipeline.py services/gateway/src/asr_gateway/transport/websocket.py tests/test_gateway_websocket.py
git commit -m "feat(gateway): drain sessions and retain native cleanup ownership"

git add -- services/gateway/src/asr_gateway/runtime.py services/gateway/src/asr_gateway/bootstrap.py services/gateway/src/asr_gateway/server.py services/gateway/src/asr_gateway/main.py services/gateway/src/asr_gateway/config.py services/gateway/config.example.yaml tests/test_gateway_config.py tests/gateway_pipeline_fakes.py tests/test_gateway_runtime.py
git commit -m "feat(gateway): compose production dependencies and server lifecycle"

git add -- services/gateway/src/asr_gateway/smoke.py services/gateway/pyproject.toml tests/gateway_worker_fixture.py tests/test_gateway_production.py
git commit -m "feat(gateway): add WAV smoke client and production flow checks"

git add -- tests/gateway_network_fixture.py tests/test_gateway_network.py outputs/gateway/g8-native-smoke.json
git commit -m "test(gateway): verify network flow with native Silero and Sherpa"

git add -- AGENTS.md README.md docs/ARCHITECTURE.md docs/STAGES.md docs/IMPLEMENTATION_PLAN.md docs/STREAMING_CONTRACT.md docs/GATEWAY_IMPLEMENTATION_SPEC.md docs/GATEWAY_G8.md
git commit -m "docs(gateway): record G8 evidence and end-to-end debugging"
```

Next: G9 load generation and baseline measurement, after approval. Complete live-etcd validation when the server is available; default native timing remains unverified on this host.

