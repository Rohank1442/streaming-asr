# G2: WebSocket protocol and Session Manager

G2 implements the client session boundary at WS /v1/asr/stream. It does not yet segment speech, run VAD or contact a worker. Tests inject isolated application pipelines; the default process stays not ready and rejects a valid start_session with a session-scoped UNAVAILABLE error and close 1013. There is no production fake that accepts and discards audio.

## File ownership and flow

| Module under services/gateway/src/asr_gateway | Responsibility |
|---|---|
| domain/protocol.py | Framework-independent outgoing event shape and safe session failure details |
| ports/session_pipeline.py | Per-session ordered audio/cancel/finish/cleanup seam for later application services |
| application/session_manager.py | Atomic connection admission, initialized session registry, independent pipeline handles, monotonic activity times and one cleanup owner |
| transport/messages.py | Exact snake_case JSON fields, strict numeric/audio types, duplicate-key rejection and PCM alignment/size checks |
| transport/outbound.py | One output queue/writer with queued plus in-flight message and UTF-8 byte accounting |
| transport/websocket.py | Handshake, initialization, ordered receive/control routing, concurrent drain/receive, sibling task supervision and protocol close policy |
| bootstrap.py | Inject the pipeline factory and wire one process-local session owner into the route |
| main.py, config.py | Correlated JSON logs, validated settings and finite Uvicorn receive framing/queue limits |

Socket acceptance reserves a connection before waiting for start_session; at most max_sessions connections may initialize, listen or clean up. Validation precedes creation of the Session/application resources. SessionManager.start checks dependency readiness and requires an injected pipeline, then registers an independent session. The writer delivers session_started before the reader processes further input.

One receiver validates each PCM message and awaits ordered pipeline.receive_audio. Continuous zero-valued PCM updates last_audio_at just like speech; controls only update last_activity_at. Audio framing, retained raw PCM ownership and nonblocking allocation are G3-G5 responsibilities. G2 adds no audio acknowledgments.

The per-session pipeline owns utterances and emits events into its bound event sink. The sink serializes JSON, reserves output capacity synchronously and queues it for the sole data writer. It never blocks awaiting queue space. The writer retains the reservation until send completes or fails. Overflow fails explicitly; a full or broken output path may only permit a log and close. Future background pipeline tasks must propagate fatal sink failures to their session owner rather than leave unobserved task exceptions.

end_session seals input and starts a bounded finish task, while the receiver remains active. New binary audio or duplicate end controls fail; cancel controls can still reach the pipeline. A disconnect cancels the drain immediately. A successful finish must have emitted all terminal utterance events before returning; session_ended is queued afterward and flushed before normal close. A timeout produces an error instead of successful session_ended. Disconnect, failure and normal closure converge on pipeline.aclose, registry removal and reservation release. Concurrent release callers share one cleanup task; cancellation of a waiter does not free capacity while cleanup is still running.

The pipeline factory must roll back partially acquired resources if open fails or is cancelled. Its aclose must obey later native ownership rules; cancellation cannot physically stop a native VAD call. G4/G8 establish those invariants when native resources exist. Uvicorn owns network shutdown and waits/cancels handlers; full application drain orchestration remains G8.

## Protocol and finite limits

Use [STREAMING_CONTRACT.md](STREAMING_CONTRACT.md) for the exact JSON schema. G2 rejects unknown fields, duplicate keys, non-object JSON, boolean protocol/audio integers, repeated start, audio before initialization, audio after end, empty/odd PCM and PCM above 3,200 bytes. Unknown cancellation IDs are recoverable control-scoped FAILED_PRECONDITION errors. A pipeline handles owned cancellation, terminal-ID retention and the single utterance CANCELLED event; G2 tests that routing with fakes rather than implementing G5 early.

| Setting / policy | G2 behavior |
|---|---|
| max_sessions | 32 including connections awaiting initialization and cleanup |
| initialization_seconds | 5 seconds for initialization and application open/initial response |
| max_outbound_messages / max_outbound_bytes | 64 / 262,144 per session including in-flight send |
| websocket_write_seconds | 2 seconds per send and bounded error delivery/close |
| shutdown_grace_seconds | 30 seconds for end_session drain; separately bounds asynchronous pipeline cleanup |
| max_control_bytes | New configurable default: 4,096 UTF-8 bytes |
| max_inbound_messages | New configurable default: 4 transport messages in Uvicorn's separate receive queue |
| cancellation identity | Nonempty string, at most 128 characters |
| transport message ceiling | max(3,200, max_control_bytes); compression disabled |
| normal / protocol or deadline close | 1000 / 1008 |
| unavailable or overload / unexpected failure close | 1013 / 1011 |

These are provisional bounds, not throughput measurements. Uvicorn receive/framing memory is separate from the G3 unique retained PCM budget. The entry point selects Uvicorn's legacy websockets implementation because its max queue is enforced there; Uvicorn 0.55.0 emits a deprecation warning for this implementation. The pinned combination works in the recorded smoke; moving to another implementation must preserve queue bounds and be rechecked. Alternate ASGI launches must preserve entry-point framing/queue settings.

## Run and trace

Synchronize the updated lockfile from the repository root, then start the gateway:

```powershell
& .\.venv\Scripts\uv.exe sync --all-packages --locked --inexact
$env:ASR_GATEWAY_LOG_LEVEL = 'DEBUG'
& .\.venv\Scripts\python.exe -m asr_gateway.main --config services/gateway/config.example.yaml
```

In a second terminal use the installed WebSocket library's interactive client:

```powershell
& .\.venv\Scripts\python.exe -m websockets ws://127.0.0.1:8000/v1/asr/stream
```

At its prompt, send this single line:

```json
{"type":"start_session","protocol_version":1,"audio":{"sample_rate":16000,"channels":1,"encoding":"pcm_s16le"}}
```

Expected with the production default: error with code UNAVAILABLE, scope session, retryable true, then close 1013. No session_started, PCM discard or fabricated transcript occurs. Health remains live 200 / ready 503. For a successful no-speech session protocol exercise, run the fake-pipeline integration test:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_gateway_websocket.py
```

Debug in VS Code using .venv/Scripts/python.exe and module pytest, with args -q -s tests/test_gateway_websocket.py::GatewayWebSocketTests::test_two_sessions_route_audio_independently_and_end_without_speech. Break in transport.websocket.recognize, SessionManager.reserve/start, parse_control, receive_initialized and OutboundWriter.publish/run. Inspect session_id, state, last_audio_at, pending_messages/pending_bytes and SessionManager.connection_count. On finish, follow finish -> session_ended -> writer flush -> release -> _close. Registry occupancy must return to zero after cleanup. Trace by IDs; concurrent session creation order is not an identity guarantee.

Debugger pauses count toward real deadlines, including the test harness's receive guards. Temporarily increase only local debug-test timeouts for long pauses and revert them afterward. Logs are often faster for async ordering: follow session_connected, session_started, DEBUG session_audio_received, utterance_cancel_requested, session_ending/session_ended and session_closed. Failure logs use session_protocol_failed/session_error_undeliverable or session_cleanup_failed. No raw audio or controls are logged.

## Verification recorded 2026-12-04

- Fifteen new tests cover strict initialization/order, PCM bounds, independent sessions, no-speech end, unknown/owned/repeated cancel routing, disconnect during drain, forbidden post-end audio, initialization/capacity/drain limits, concurrent cleanup, terminal ordering, output overflow and slow writes.
- Full worker/gateway regression suite: 100 passed, one live-etcd test skipped because ASR_TEST_ETCD_ENDPOINT was not supplied.
- Ruff lint/format and mypy pass for gateway sources; mypy checks 23 modules. Lockfile resolves 52 packages, adding websockets 16.1.1.
- Real loopback Uvicorn/WebSocket smoke: two fake-pipeline clients received distinct IDs; PCM reached only its intended pipeline; both received session_ended and close 1000; pipelines closed once and connection count returned to zero. A separate production-default connection received UNAVAILABLE and close 1013. Both apps reached STOPPED.
- Worker source, schema, recognizer and native executor were unchanged. This evidence establishes protocol plumbing, not speech segmentation, inference or capacity.

The managed test environment initially blocked external Application Insights telemetry. Python plugin isolation alone did not solve it. The installed PowerShell host exposes an Application Insights client; checks were completed with telemetry disabled on that process-local SDK client and its buffered channel confined to loopback, plus telemetry opt-out for child processes. The Python test subprocess disabled plugin autoload, explicitly loaded pytest-asyncio, removed inherited proxy variables and denied external socket connections. These diagnostic settings changed no repository runtime behavior or machine-wide configuration. No blocked run is counted as a pass.

## Suggested commits

No commits were made automatically. From the repository root:

```powershell
git add -- services/gateway/src/asr_gateway/domain/protocol.py services/gateway/src/asr_gateway/ports/session_pipeline.py services/gateway/src/asr_gateway/application/session_manager.py
git commit -m "feat(gateway): add bounded session ownership and pipeline contracts"

git add -- services/gateway/src/asr_gateway/transport/messages.py services/gateway/src/asr_gateway/transport/outbound.py services/gateway/src/asr_gateway/transport/websocket.py services/gateway/src/asr_gateway/bootstrap.py services/gateway/src/asr_gateway/config.py services/gateway/src/asr_gateway/main.py services/gateway/src/asr_gateway/__init__.py services/gateway/config.example.yaml services/gateway/pyproject.toml uv.lock tests/test_gateway_websocket.py README.md AGENTS.md docs/GATEWAY_G2.md docs/STREAMING_CONTRACT.md docs/IMPLEMENTATION_PLAN.md
git commit -m "feat(gateway): add validated WebSocket sessions and bounded output"
```

Next: G3 audio assembly/pre-roll and exact PCM ownership, after approval.
