# G5: Utterance management and supervised speech pipeline

G5 implements acoustic segmentation and the lifetime of each utterance, using explicit fake allocator/worker dependencies for verification. It composes G2 session transport with G3 audio ownership and the G4 VAD port. Real worker gRPC/reusable channels remain G6, discovery/retries remain G7, and production composition/readiness/draining remain G8. Default startup still returns UNAVAILABLE; no fake is registered as a production fallback.

## Files and ownership

| Module under services/gateway/src/asr_gateway | Responsibility |
|---|---|
| domain/segmentation.py | Pure probability hysteresis, consecutive onset confirmation and real-sample endpoint detection |
| domain/utterance.py | Existing allocating/active/finalizing/terminal state and finish-before-accept intent |
| domain/errors.py | Safe WorkerFailure details without importing gRPC |
| ports/allocation.py | Contract for an already-accepted assignment and its single response iterator |
| application/utterance_flow.py | One logical utterance's allocation, buffered worker writer, concurrent result reader and physical I/O cleanup |
| application/utterance_manager.py | Current receiving turn, outstanding owner limit, acoustic suppression, pre-roll boundaries, terminal-ID cache and deadlines |
| application/speech_pipeline.py | Responsive PCM receiver, one ordered VAD consumer, factory rollback and shared cleanup/failure supervision |
| ports/session_pipeline.py | Session lifecycle operations plus wait_failure for asynchronous failures |
| transport/websocket.py | Watch background failures alongside socket input/output; INTERNAL closes with 1011 |
| config.py, main.py | Finite write/cache settings and structured turn/attempt/worker/sample logs |

The executable fake implementations live only in tests/gateway_utterance_fakes.py. UtteranceAllocator is a protocol, not an implementation: FakeAllocator supplies its behavior in G5; G7 will supply the real scheduler/handshake logic over the G6 worker client. No private worker package or schema is imported or changed.

## Session and utterance flow

1. SpeechPipelineFactory.open receives one initialized Session and its outbound event sink, opens an independent VAD handle and creates a G3 AudioPipeline using the shared process AudioBudget. Construction failure rolls back VAD/account ownership.
2. receive_audio only records activity, reserves/pushes PCM and wakes a consumer. It does not await VAD, allocation or a worker write. One consumer handles frames/probabilities in sample order; there is no task per audio frame.
3. SpeechDetector starts speech at onset_probability (default 0.50), requiring onset_frames consecutive probabilities at or above onset (default one). While active, probabilities below offset_probability (0.35) classify silence; values between thresholds retain the previous classification. Resumed speech resets accumulated silence.
4. On onset, UtteranceManager creates an ID and emits speech_started before allocation. It captures pre-roll once, clipped to previous_end, and starts one independent UtteranceFlow. The onset frame is already in that snapshot, so it is not appended a second time. Later frames extend the exact range.
5. The allocator must return only after authoritative worker acceptance. The flow forwards no audio while awaiting it. AcceptedUtterance supplies worker instance, local attempt identity, call handle and the same response iterator already advanced past acceptance. G5 does not implement selection or retries. The flow rejects unrelated/late assignments and cancels abandoned calls.
6. After acceptance, one writer sends bounded packets and one reader handles results concurrently. Each packet remains charged through its complete write. Writes use a successful-write count for audio sequence/Finish. The flow stays fixed to its assignment; no failure replays or reallocates forwarded audio.
7. At 500 ms of continuously classified silence, the detector endpoints on the first real frame boundary meeting that count: normally 16 full frames/8,192 samples/512 ms. Short pauses and that trailing silence are included in worker audio. The manager seals the turn and emits speech_ended immediately, while its pending writes/finalization continue asynchronously.
8. If the endpoint arrives during allocation, domain.finish_pending remains true. Later acceptance goes directly to FINALIZING, drains all buffered real audio, sends Finish with the written count and leaves response reading active.
9. Partials get gateway-local result_sequence values starting at zero. Final text is held until Finish began, all writes/Finish completed and the response iterator ended successfully. A final before Finish, wrong ID, repeated acceptance, missing final or an event after final fails explicitly. A non-OK worker termination produces an error instead of releasing a held final; empty final text is valid.
10. end_session flushes the real final VAD tail (padding is analysis-only), seals any receiving turn and awaits all terminal outcomes before transport sends session_ended. No speech means no allocation. Disconnect closes/cancels owned work and suppresses output to a dead session.

## Overlap, failure and suppression

At most max_outstanding_utterances_per_session owners exist (default two), with at most one receiving. Two turns may both be finalizing; results can arrive in either order and retain their own IDs/counters. The owner count conservatively includes terminal flows still cleaning up allocator/reader/writer tasks, preventing unbounded abandoned tasks under repeated cancellation.

A third detected onset gets speech_started, speech_ended and one utterance-scoped RESOURCE_EXHAUSTED error, without another allocation/task/audio queue. Suppress the rest of that acoustic region until its true endpoint, even if an old slot becomes free meanwhile. Failed or cancelled receiving turns also seal retained audio immediately and suppress their remaining speech. At the suppressed region's endpoint, advance previous_end so subsequent pre-roll cannot reuse that rejected/cancelled speech.

Known terminal IDs make repeated cancel controls no-ops. Keep the most recent max_terminal_utterances IDs (new configurable default 64); evicted IDs become unknown controls. Unknown/foreign IDs return false to transport, which emits a nonterminal control error. Each nonterminal flow establishes one final or terminal error; late results cannot revive it.

WorkerFailure preserves a safe code/message/retryable flag, without exposing implementation tracebacks. Worker/allocation/write/duration failures are normally utterance scoped and keep the session available for later acoustic turns. retryable concerns a future new attempt, not recovery/replay of lost audio.

On raw PCM overflow, explicitly fail a receiving turn to release its pending ownership and retry the incoming chunk atomically. If retained VAD/finalizing/in-flight ownership still prevents safe progress, fail the session with RESOURCE_EXHAUSTED. No accepted active samples are silently trimmed. G4 VAD admission/native failures which prevent ordered acoustic analysis are session failures; this baseline does not skip a VAD frame or reuse uncertain recurrent state.

## Deadlines and cleanup

| Guard | Default / behavior |
|---|---|
| Allocation | One monotonic 200 ms total budget; accepted result checked again for lateness |
| Per-attempt acceptance/retries | Allocator contract; real 100 ms/attempt and retry policy arrive in G7 |
| worker_write_seconds | New positive default 2 seconds for a worker audio write or Finish operation |
| inactivity_seconds | 5 seconds without arriving PCM while receiving; continuous silence counts as activity |
| max_utterance_seconds | 60 seconds of real forwarded audio including pre-roll; also bounds receiving wall lifetime |
| finalization_seconds | 2 seconds from sealed endpoint, independently of the receiving lifetime cap |
| shutdown_grace_seconds | 30 seconds for session drain; surviving turns fail explicitly |
| max_terminal_utterances | New positive default 64 remembered terminal IDs |

One event-driven session watchdog sleeps until the nearest deadline or a state/activity change; it is not polled once per frame. Tests inject a clock and call check_deadlines to prove transitions without sleep-based timing assertions. Actual I/O waits also use asyncio timeouts. Receiving near the lifetime cap does not shorten a turn's separate finalization allowance.

Logical failure happens before I/O cancellation. Queued turn ownership is released, but an in-flight WorkerPacket remains charged until its write coroutine actually exits. Actor cleanup waits for reader/writer/allocator termination, and registry retirement occurs once, including cancellation before the actor's first event-loop turn. Output failure during a cancellation cannot skip this cleanup. Repeated close waiters share shielded owner tasks; cancellation of a waiter does not free native/transport ownership early.

SpeechPipeline cancels its consumer, closes turn owners, awaits VAD cleanup and closes the raw pipeline/account. G4 retains native frame forks/permits until actual native completion. No gateway code decrements a remote worker capacity counter. Full G8 shutdown composition must retain event-loop/supervisor ownership for a permanently stuck native call; a drain timeout cannot terminate a thread.

Asynchronous VAD/output/consumer failures reach the socket through wait_failure, even while its reader awaits further input. Fatal output disables new acoustic work and further event emission. Errors remain deliverable only while the bounded writer works; otherwise close/logging is the terminal session signal.

## Run and debug without real workers

From the repository root:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_gateway_segmentation.py tests/test_gateway_utterances.py tests/test_gateway_speech_pipeline.py
```

For a small observable flow:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q -s --log-cli-level=INFO tests/test_gateway_speech_pipeline.py::GatewaySpeechPipelineTests::test_websocket_real_tail_and_terminal_events_precede_session_ended
```

This is the actual ASGI WebSocket route with scripted VAD and fake worker calls. It sends 528 real samples, checks the ordered utterance/final/session events and verifies that the VAD tail's zeros never become worker audio. The tests do not perform a real Recognize RPC. Main gateway startup remains live 200 / ready 503 and rejects recognition until later real dependencies are composed.

Start debugging with the pure SpeechDetector test: its synchronous observe method has no asyncio deadlines. Inspect active, classified_speech, silent_samples and the real range. For orchestration, select .venv/Scripts/python.exe in VS Code, launch module pytest and target test_finish_before_acceptance_buffers_audio_and_preserves_exact_tail in tests/test_gateway_utterances.py.

Useful breakpoints:

1. UtteranceManager._begin: inspect pre-roll range, previous_end, receiving ID and owned_turns. speech_started precedes allocator completion.
2. UtteranceFlow._run at the allocation await: input/consumer tasks can still advance. Inspect model.state/finish_pending and buffered_end while acceptance is gated.
3. UtteranceFlow._write: inspect accepted assignment/attempt, successful written count, packet sequence/sample range and raw byte account. No packet leaves before acceptance.
4. UtteranceFlow._read: inspect held final versus emitted partial sequence. Final must wait for successful iterator termination and writer completion.
5. _on_terminal/_on_retired and SpeechPipeline._close: logical error can precede physical I/O cleanup. Verify owned turns and PCM/accounts reach zero afterward.

Long pauses count toward real asyncio timeouts and fake-harness condition guards, even when the policy clock is fake. Temporarily increase only local debug test allocation/write/finalization guards and eventually/SocketHarness receive guards for slow stepping, then revert. Log traces often make async ordering easier to see than stepping every frame.

Runtime JSON includes session_id/utterance_id, accepted attempt_id/worker_instance_id, finish_pending, sample ranges, sequence, silence_samples, suppressed and owned_utterances. Watch speech_started/speech_ended, utterance_accepted, DEBUG utterance_audio_written and terminal partial/final/error events. Native/unexpected session failures log speech_pipeline_failed with a traceback; client errors contain safe details. Pytest console logging prints event messages; extra structured fields are available on the LogRecord or through the normal JSON formatter when composed.

## Verification recorded 2026-12-04

| Check | Actual result |
|---|---|
| New tests | 37 passed: 4 detector, 21 utterance-flow/manager, 12 composed-pipeline cases |
| Full worker/gateway suite | 174 passed, one live-etcd test skipped; native Silero integration enabled |
| Ruff/mypy | Lint/format pass; mypy checks 36 gateway modules |
| Ownership checks | Acceptance gating, exact continuation/EOF bytes, overlap/reverse finals, stale acceptance/output suppression, bounded terminal cache, deadlines, running write cleanup and factory rollback |
| Session protocol checks | Actual ASGI success/error/disconnect paths, no-speech end, background failure supervision, output failure during cancellation and input overflow recovery |
| Real network smoke | Ephemeral loopback Uvicorn/WebSocket with scripted VAD and test-only fake allocator/worker |
| WAV reconstruction | 332 input chunks, 106,000 real samples, 415 worker packets; original SHA-256 matches |
| Normal event order | session_started, speech_started, speech_ended, final, session_ended, close 1000 |
| Cleanup | Retained PCM 0, audio accounts 0, connections 0; app STOPPED |

The reconstructed SHA-256 was 2aa0a48c7e229970380a3b20853b34373fbd3067f1135a12fbbfadeddb003b9e. The network smoke used explicit test readiness/dependency injection; no production fake option was added. It tested serving/orchestration and exact audio, not real ASR transcripts, VAD accuracy, scheduler fairness, latency or capacity. G6/G7 must implement the real call/status/allocator contracts before G8 production composition and G9 benchmarking.

Verification used the same process-local telemetry suppression and isolated test runner as earlier slices. Some focused redirected tests printed the known pyreadline3 console teardown warning after passing; the full suite completed cleanly. The network smoke printed the previously recorded Uvicorn legacy-WebSocket deprecation warning. No dependency, model, worker implementation or worker schema changed.

## Four suggested commits

No commits were created automatically. These boundaries put configuration/contracts first so subsequent commits have their required interfaces.

```powershell
git add -- services/gateway/src/asr_gateway/domain/segmentation.py services/gateway/src/asr_gateway/domain/errors.py services/gateway/src/asr_gateway/ports/allocation.py services/gateway/src/asr_gateway/config.py services/gateway/config.example.yaml tests/test_gateway_segmentation.py tests/test_gateway_config.py
git commit -m "feat(gateway): define speech boundaries and allocation contracts"

git add -- services/gateway/src/asr_gateway/application/utterance_flow.py services/gateway/src/asr_gateway/application/utterance_manager.py tests/gateway_utterance_fakes.py tests/test_gateway_utterances.py
git commit -m "feat(gateway): manage accepted utterance flows and overlap"

git add -- services/gateway/src/asr_gateway/application/speech_pipeline.py services/gateway/src/asr_gateway/ports/session_pipeline.py services/gateway/src/asr_gateway/transport/websocket.py tests/test_gateway_speech_pipeline.py tests/test_gateway_websocket.py
git commit -m "feat(gateway): compose supervised speech pipelines"

git add -- services/gateway/src/asr_gateway/main.py README.md AGENTS.md docs/GATEWAY_G5.md docs/ARCHITECTURE.md docs/STREAMING_CONTRACT.md docs/IMPLEMENTATION_PLAN.md
git commit -m "feat(gateway): expose utterance tracing and G5 verification"
```

Next: G6 worker gRPC adapter and reusable channels, after approval.
