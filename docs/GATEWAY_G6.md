# G6: Worker RPC adapter and reusable channels

Implemented and verified 2026-12-04. This slice connects gateway ports to the existing worker contract. Worker source and protobuf schema are unchanged. No discovery watcher, status polling loop, selection, retries or production allocator is added. Default gateway startup still reports not ready; G7 supplies discovery/scheduling and G8 assembles production dependencies.

## Code and ownership

| File | Responsibility |
|---|---|
| services/gateway/src/asr_gateway/infrastructure/worker/channels.py | Finite reusable channels keyed by WorkerEndpoint(instance_id, address); per-RPC leases; retirement and physical shutdown |
| services/gateway/src/asr_gateway/infrastructure/worker/grpc_client.py | Recognize/GetStatus serialization, status/error mapping and per-utterance request/response ownership |
| services/gateway/src/asr_gateway/ports/worker_client.py | Framework-independent WorkerClient, UtteranceCall and WorkerEvent interfaces |
| services/gateway/src/asr_gateway/application/utterance_flow.py | Existing G5 allocation/writer/reader ownership, local result_sequence and client final gating |
| tests/gateway_worker_fixture.py | Actual worker server plus a test-only allocator using one explicitly injected endpoint |
| tools/check_gateway_worker.py | Real WAV diagnostic using the gateway adapter against an already-running native worker |

All gateway state and gRPC operations run on its event loop. The unchanged worker has its own process/event loop and dedicated native executor. Gateway source imports shared asr_contracts, never private asr_worker modules. Integration fixtures may import worker code to start a test server.

The gateway declares grpcio 1.71.0 directly, matching the contract package. The shared package now ships its py.typed marker so type checking follows its annotated RPC helpers and generated protobuf stubs. The lock change adds the gateway dependency edge without upgrading runtime packages.

## One utterance

1. GrpcWorkerClient.allocate leases the selected endpoint's channel, opens one bidirectional Recognize RPC with a whole-call deadline, registers a completion callback, and writes AllocateUtterance. Returning the call does not mean acceptance.
2. The allocator consumes the first accepted event from call.events(). That same iterator goes to UtteranceFlow. G6's allocator exists only in tests; G7 must supply the real policy.
3. Acceptance enables audio writes. One asyncio.Lock serializes writes and checks explicit sequence 0, 1, 2..., aligned PCM length 2..3,200 bytes and the successful write count. The existing G5 writer sends one packet at a time under its separate write deadline, keeping PCM charged until that coroutine exits.
4. A concurrent reader yields changed partials. No per-chunk acknowledgement is added; successful write means transport completion, not confirmed model processing.
5. Finish validates the positive successful chunk count, writes FinishUtterance and calls done_writing(). Half-close ends requests while response reading continues.
6. The adapter yields a candidate final, including an empty final, and continues reading. Missing/duplicate final, wrong utterance ID, invalid event order, malformed output or failed trailers cause WorkerFailure. Successful iterator exhaustion requires final plus OK/EOF.
7. G5 publishes client final only after writer and response iterator both succeed. It assigns result_sequence locally. A final followed by INTERNAL produces an utterance error, with no client final.
8. RPC completion releases its channel lease, independently of whether the application kept reading. Remote native cleanup and capacity release remain the worker's responsibility.

Task cancellation propagates as asyncio.CancelledError and cancels its RPC. Explicit call.cancel() is idempotent; an actively reading caller observes CANCELLED. Buffered late events cannot revive a cancelled attempt. Closing a live response iterator also cancels its RPC. gRPC statuses become safe WorkerFailure codes without copying server details/stack traces. The retryable flag never authorizes replay after audio forwarding; that remains G5/G7 policy.

GetStatus uses the same pool. It maps exactly state, capacity, occupied_slots, pending_audio_bytes, ready_queue_depth and active_batch_size, with local endpoint identity and monotonic poll-start time. Unknown lifecycle values, zero capacity or impossible occupancy fail explicitly. It does not implement a cache or polling schedule.

## Channel retirement and limits

The constructor takes the configured max_worker_channels ceiling (default 32). Channels are shared between independent RPCs; there is no channel per chunk. A new process identity at the same address receives a separate pool entry.

Retire immediately rejects new work for an existing entry. Its live RPC references keep the channel open; after the last completion, a single task physically closes it. Retiring and closing entries stay counted until close finishes. Full pools reject new channels rather than evicting healthy calls. Close failure stays counted and is reported by shutdown.

Explicit pool shutdown disallows acquisition and closes all channels, cancelling remaining RPCs. Its shared close task is shielded from waiter cancellation. Normal graceful process composition must drain/cancel application owners before closing the pool. Membership retirement has different behavior: it preserves healthy calls.

There is no unbounded retired-ID history. Once a retired channel physically closes, its entry is removed; G7 membership validity must prevent a stale endpoint being allocated again. Local pool active_calls counts transport references, not remote native capacity. Cancelling a call can reduce local references before native cleanup returns its worker slot.

## Run the native check

First terminal, from the repository root:

```powershell
& .\.venv\Scripts\python.exe -m asr_worker.main --model-dir models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 --log-level DEBUG
```

Second terminal:

```powershell
& .\.venv\Scripts\python.exe tools/check_gateway_worker.py models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --expect-contains 'yellow lamps' --log-level DEBUG
```

Use an idle local worker. Override --address for a different port and --instance-id for a diagnostic correlation label; this label is manually supplied, not discovered or verified by GetStatus. The checker waits up to two seconds for diagnostic acceptance, uses a 90-second whole RPC deadline and paces 640-byte chunks by their audio duration. These diagnostic limits do not tune the gateway's 100/200 ms acceptance/allocation policy.

This check bypasses WebSocket, VAD and discovery. Its final output is printed only after OK. The summary reports reused_channels before pool shutdown; a subsequent/preceding shutdown log shows channel_count zero. Transcript text appears in this explicit diagnostic's output; runtime adapter logs contain IDs/control/sequence information, not PCM or text.

## Verification evidence

Native run: Windows-10-10.0.26300-SP0 as reported by platform.platform(), Python 3.11.9, grpcio 1.71.0, protobuf 5.29.6, sherpa-onnx 1.12.29, ONNX Runtime 1.20.1, NumPy 1.26.1. Existing streaming Zipformer EN 20M 2023-02-17 model folder, test_wavs/0.wav. An isolated worker used port 50062, capacity 1 and otherwise existing defaults, including one inference executor/native compute thread. Model loading completed before the smoke. No capacity or latency tuning was performed.

| Observation | Result |
|---|---|
| Real source audio | 106,000 samples, 6.625 seconds, 16 kHz mono PCM16 |
| Audio writes | 332 sequential chunks; shorter real tail preserved |
| Output | 13 partials, exactly one final containing "THE YELLOW LAMPS" |
| Terminal outcome | Final plus gRPC OK |
| Reuse | One channel shared by recognition and status calls |
| Cleanup | occupied_slots returned to zero; pool close logged zero channels/references |
| Source changes to worker/schema | None |
| G6 tests added | 33 passing cases |
| Full worker/gateway suite | 207 passed, 1 skipped (live etcd not configured) |
| Static checks | Ruff lint/format pass; mypy passes 64 worker/gateway modules, including all 39 gateway modules |

The final transcript was `THE YELLOW LAMPS WOULD LIGHT UP HERE AND THERE THE SQUALID QUARTER OF THE BRAFFLELS`. This verifies serving/wire integration, not transcript accuracy or a latency/capacity target. Real native VAD plus WebSocket plus scheduler production end-to-end validation remains G8/G9.

Tests cover actual worker acceptance/partial/final/empty-final, sequence/count checks, concurrent writes, two successful multiplexed streams, full capacity, draining, native creation/decode errors, cancellation during creation/decoding, task cancellation, unread deadline cleanup, iterator closure, unary deadlines/cancellation, timestamp mapping, retirement/restarts/finite limits, shielded close and close failure. A scripted real gRPC server verifies malformed responses, wrong IDs, missing/duplicate final and non-OK trailers after final. G5 tests prove pending Finish before acceptance, exact PCM reconstruction, cancellation and final withholding until OK.

Run from the repository root:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_gateway_worker_channels.py tests/test_gateway_worker_client.py tests/test_gateway_worker_protocol.py tests/test_gateway_worker_flow.py
& .\.venv\Scripts\python.exe -m ruff check services/gateway/src/asr_gateway tests/test_gateway_worker*.py tests/gateway_worker_fixture.py tools/check_gateway_worker.py
& .\.venv\Scripts\python.exe -m mypy services/gateway/src/asr_gateway
$env:ASR_TEST_SILERO_MODEL = 'models/silero-vad-v5.1.2/silero_vad.onnx'
& .\.venv\Scripts\python.exe -m pytest -q
```

Live etcd is skipped without ASR_TEST_ETCD_ENDPOINT. Verification used process-local telemetry suppression and an isolated loopback-only pytest runner, as in prior slices. The known pyreadline3 console destructor warning appeared after passing tests/exit zero; it is separate from assertions. A too-tight test initially required acceptance within 100 ms and failed under local load; the deadline test now checks the eventual DEADLINE_EXCEEDED outcome without assuming which event preceded it.

## Trace in VS Code

Use the .venv Python interpreter. Start the worker in a terminal, then debug tools/check_gateway_worker.py using Python Debugger: Current File, with the WAV and --log-level DEBUG as args. For a long manual pause, restart the diagnostic worker with --inactivity-seconds 300 --finalization-seconds 300, and pass --timeout-seconds 300 to the checker. These are debugging overrides only. Avoid pausing while the checker's two-second acceptance/status timeout is running.

| Breakpoint | Inspect |
|---|---|
| GrpcWorkerClient.allocate after recognition_rpc(...) | endpoint.instance_id/address, lease.channel, whole-call timeout |
| GrpcUtteranceCall._events at accepted | _accepted becomes true before caller receives the event |
| send_audio before call.write | sequence, written, len(pcm); use conditional breakpoint sequence == 0 or sequence == 331 |
| finish before done_writing | expected_chunk_count == written; _finishing is true |
| _events on final and then EOF | candidate final arrives before worker_rpc_completed with grpc_status OK |
| WorkerChannelPool._release / _close | RPC lease release versus physical channel close; compare remote occupied_slots |

Filter DEBUG events by utterance_id and worker_instance_id: worker_allocate_sent, worker_utterance_accepted, worker_audio_written, worker_input_half_closed, worker_final_received, worker_rpc_completed, worker_channel_closed. Failures add worker_rpc_failed/error_code and cancellation adds worker_rpc_cancelled. In production orchestration, G5's utterance_accepted also supplies session_id/attempt_id.

Debugging practice: first predict the invariant at each breakpoint, then inspect it. Use a conditional breakpoint on the first/tail chunk instead of stopping on all 332 writes. If a turn fails, find the first failed invariant/status and distinguish local transport completion from the worker's eventual native cleanup. To inspect that distinction deterministically, debug test_cancel_during_native_work_has_no_late_output and observe occupied_slots before releasing the native test gate.

## Five suggested commits

No commits or staging were performed automatically. Apply these groups in order:

```powershell
git add -- packages/asr_contracts/pyproject.toml packages/asr_contracts/src/asr_contracts/py.typed services/gateway/pyproject.toml uv.lock
git commit -m "build(gateway): declare gRPC dependency and typed shared contracts"

git add -- services/gateway/src/asr_gateway/infrastructure/worker/__init__.py services/gateway/src/asr_gateway/infrastructure/worker/channels.py tests/test_gateway_worker_channels.py
git commit -m "feat(gateway): bound reusable worker channels and safe retirement"

git add -- services/gateway/src/asr_gateway/infrastructure/worker/grpc_client.py services/gateway/src/asr_gateway/ports/worker_client.py services/gateway/src/asr_gateway/main.py
git commit -m "feat(gateway): stream utterances through the worker gRPC adapter"

git add -- tests/gateway_worker_fixture.py tests/test_gateway_worker_client.py tests/test_gateway_worker_protocol.py tests/test_gateway_worker_flow.py tools/check_gateway_worker.py
git commit -m "test(gateway): verify real worker transport and utterance cleanup"

git add -- AGENTS.md README.md docs/ARCHITECTURE.md docs/STREAMING_CONTRACT.md docs/IMPLEMENTATION_PLAN.md docs/GATEWAY_G6.md
git commit -m "docs(gateway): record G6 verification and debugging workflow"
```

Next slice: G7 discovery, periodic status polling and embedded scheduling, after approval.
