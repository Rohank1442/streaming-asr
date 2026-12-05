# Streaming ASR v1 contract

Both sides use raw mono 16 kHz signed 16-bit little-endian PCM. The payload carries samples only. The smoke client reads an ordinary WAV file and removes the container header before sending samples.

## Worker gRPC

One bidirectional `Recognize` call handles one utterance.

| Order | Direction | Message | Rule |
|---|---|---|---|
| 1 | Caller → worker | `AllocateUtterance` | Sends the utterance ID and audio format. IDs contain 1 to 64 ASCII letters, digits, underscores, or hyphens. |
| 2 | Worker → caller | `UtteranceAccepted` | The worker has reserved capacity and opened the native recognition stream. The caller waits for this event before sending audio. |
| 3 | Caller → worker | `AudioChunk` | Supply a zero-based sequence number on every chunk. Each payload contains 2 to 3,200 bytes in complete samples. The smoke client sends 20 ms chunks. |
| 4 | Worker → caller | Partial `Transcript` | A changed, nonempty snapshot of the transcript so far. It can replace all previous text. |
| 5 | Caller → worker | `FinishUtterance` | Supply the total number of chunks sent, then half-close the request stream. Keep reading responses. |
| 6 | Worker → caller | Final `Transcript` | Exactly one result on success, followed by OK status. A valid audio stream can have an empty final transcript. |

Partials can arrive between chunks. A partial does not acknowledge any chunk. Gaps, duplicates, omitted sequence or count fields, an empty utterance, extra messages after finish, or an early half-close fail with `FAILED_PRECONDITION`. Invalid format or malformed PCM returns `INVALID_ARGUMENT`. Chunk size, duration, pending audio, and capacity limits return `RESOURCE_EXHAUSTED`. Inactivity and finalization timeouts return `DEADLINE_EXCEEDED`. A draining worker returns `UNAVAILABLE`. Inference errors return `INTERNAL`. Canceling the call stops the utterance. Its capacity becomes available after native work and cleanup complete.

A reservation counts against capacity while the stream is opening. If the open fails, the worker returns `INTERNAL` before sending acceptance. If the caller cancels during opening, the worker waits for any active native call and closes any stream it created before releasing the slot.

The worker reads and validates incoming audio while inference drains a FIFO queue for each utterance. The queue defaults to 1,000 ms (32,000 bytes) of pending PCM. The chunk already handed to inference is separate from that limit. Overflow fails the utterance and discards its queued audio.

Sherpa readiness determines which utterances share a decode batch. If processing a chunk takes several decode steps, the worker can combine those updates into one partial snapshot after the chunk's ready work drains.

After the client half-closes and accepted audio drains, the worker adds the model's tail padding and marks input finished. Remaining decode steps use the same FIFO batch queue. The worker sends a single final snapshot, which can be empty, then closes the native stream and releases its reservation.

The local worker defaults to one active utterance, 60 seconds of input audio, and a 5 second inactivity timeout while waiting for a request. From receipt of a valid finish request, the worker has 2 seconds to observe the half-close, drain pending audio, and finish inference. The test client applies a deadline to the entire RPC.

### Worker status

`RecognitionWorker.GetStatus` is a unary RPC with an empty `GetStatusRequest`. It returns one `GetStatusResponse` snapshot for the worker process.

| Field | Unit | Meaning |
|---|---|---|
| `state` | lifecycle enum | Starting, ready, draining, stopped, or failed. Only ready workers admit new utterances. |
| `capacity` | slots | Configured limit on reserved utterances. |
| `occupied_slots` | slots | Reservations held during native stream opening, recognition, finalization, or cleanup. |
| `pending_audio_bytes` | bytes | PCM waiting in the utterance buffers. Excludes audio already handed to inference and model tail padding. |
| `ready_queue_depth` | utterances | Streams waiting to be selected for a decode batch. |
| `active_batch_size` | utterances | Streams in the submitted decode batch. Zero when no decode batch is outstanding. |

Each call samples current event loop state without acquiring the inference executor. A full or draining worker can still return status while its gRPC server is accepting calls. The snapshot is advisory. Allocation still checks capacity and lifecycle atomically. The caller applies its own RPC deadline and measures snapshot age using its local monotonic clock from poll start. The provisional RPC timeout is 300 ms.

With discovery enabled, a worker becomes ready after it binds its gRPC listener and registers its leased entry. Shutdown, confirmed lease loss, or an inference stall puts the worker into draining and stops new allocations. On orderly shutdown the worker renews its lease through RPC drain, then revokes it before waiting for remaining native cleanup.

## Gateway integration with the implemented worker

Reuse service `streaming_asr.worker.v1.RecognitionWorker` and [recognition.proto](../packages/asr_contracts/src/asr_contracts/v1/recognition.proto). Keep gateway session IDs, allocation attempt identity and client result counters locally.

- Map conceptual StartUtterance to `RecognizeRequest.allocate` (`AllocateUtterance`). Send `audio.sequence`/`audio.pcm`, then `finish.expected_chunk_count` and half-close.
- Cancel via RPC cancellation; there is no CancelUtterance message.
- Responses are RecognizeEvent with utterance_id and accepted/partial/final payload. There is no remote result_sequence; gateway assigns it locally.
- Discovery uses `/streaming-asr/v1/workers/<instance_id>` with JSON `{"instance_id":"...","address":"host:port"}`. Cache status under the known instance/address and local poll generation.
- No remote queue-age, stable worker ID, model/protocol or status-sequence metadata is currently published. Configure a compatible homogeneous pool; do not require invented fields.
- A successful utterance includes one final and OK RPC termination. Hold the final for client emission until success is known; never synthesize success for failure/cancellation.

## Client WebSocket baseline (G2-G8 implemented)

The [adopted gateway spec](GATEWAY_IMPLEMENTATION_SPEC.md) replaces the previous dotted-event proposal with snake_case names. Endpoint: `WS /v1/asr/stream`. G2 implements transport/session ownership; G3-G5 add framing, native VAD components and utterance/session orchestration. G6 adds real Recognize/GetStatus RPCs with final-plus-OK iterator success; G5 owns client result_sequence and final gating. G7 adds registry/status/allocator adapters. G8 composes these in the production CLI with native Silero, bounded observability and process/session drain. Only accepted attempts hand off audio, with no retry after forwarding. Readiness requires usable VAD, synchronized discovery and a fresh eligible worker; unavailable dependencies reject new initialization explicitly. Native network checks use a simulated etcd wire peer; live-etcd checks remain pending locally. See [G5](GATEWAY_G5.md), [G6](GATEWAY_G6.md), [G7](GATEWAY_G7.md) and [G8 evidence/limitations](GATEWAY_G8.md).

On process shutdown, G8 disables readiness and seals active session input before Uvicorn tears down sockets. Drain terminal outcomes and `session_ended` while output remains writable; cancel survivors at the configured grace deadline. Native/RPC cleanup retains physical ownership even if it exceeds that grace. No successful final is synthesized on cancellation. See [G8 lifecycle](GATEWAY_G8.md#startup-readiness-and-drain).

Initialization:

```json
{"type":"start_session","protocol_version":1,"audio":{"sample_rate":16000,"channels":1,"encoding":"pcm_s16le"}}
```

| Direction | Message | Required fields / behavior |
|---|---|---|
| Client -> gateway | `start_session` | protocol_version and audio as above; exactly once before audio |
| Gateway -> client | `session_started` | session_id; client waits before binary audio |
| Client -> gateway | Binary audio | Raw aligned PCM, normally 640 bytes / 20 ms; allow 2–3,200 bytes / up to 100 ms at boundaries; no WAV header |
| Gateway -> client | `speech_started` | session_id, utterance_id; logical onset before allocation completes |
| Gateway -> client | `speech_ended` | session_id, utterance_id; real audio endpoint sealed |
| Gateway -> client | `partial`, `final` | session_id, utterance_id, result_sequence, text; final can be empty |
| Client -> gateway | `cancel_utterance` | utterance_id owned by this session |
| Client -> gateway | `end_session` | Stop input and drain outstanding utterances |
| Gateway -> client | `error` | code, message, retryable, scope; session_id when assigned, utterance_id when applicable |
| Gateway -> client | `session_ended` | session_id; follows terminal utterance outcomes, then normal close |

Example responses:

```json
{"type":"session_started","session_id":"s1"}
{"type":"partial","session_id":"s1","utterance_id":"u1","result_sequence":0,"text":"hello"}
{"type":"final","session_id":"s1","utterance_id":"u1","result_sequence":1,"text":"hello there"}
{"type":"error","session_id":"s1","utterance_id":"u2","scope":"utterance","code":"RESOURCE_EXHAUSTED","message":"No worker accepted the utterance","retryable":true}
{"type":"session_ended","session_id":"s1"}
```

result_sequence starts at zero for each utterance's first transcript and increases per emitted partial/final. It is a gateway counter, not an audio ACK. A partial replaces the previous hypothesis. Results from separate utterances may interleave; identify by ID. A final or terminal utterance error is the single terminal outcome.

### Segmentation, finish and cancellation

- Continue sending silence for endpoint detection. Silence is valid input, not inactivity. VAD uses 512-sample windows, onset 0.50 / offset 0.35 with hysteresis, one confirming onset frame, 200 ms pre-roll and 500 ms endpoint silence evaluated at frame boundaries (normally 512 ms). These are provisional defaults.
- Preserve real audio/sample offsets; clip pre-roll at the prior utterance end, include short pauses/trailing endpoint silence and never forward samples twice. Raw PCM goes to the worker; normalized samples go to VAD. Initial idle silence outside retained pre-roll allocates no worker.
- Allow two outstanding utterances/session, at most one receiving. Endpoint before acceptance records finish intent; after acceptance send retained audio before Finish. A third onset fails explicitly and is suppressed until endpoint.
- end_session stops further audio, flushes real analysis remainder (zero padding only for VAD), seals a receiving utterance and drains outstanding RPCs within an initial 30 seconds. Send session_ended after their terminal events and close normally. No-speech end_session allocates no worker.
- Disconnect cancels immediately. cancel_utterance cancels its attempt/RPC, suppresses late output and emits one utterance-scoped CANCELLED error. Suppress the rest of a cancelled receiving turn until endpoint. Unknown IDs produce a nonterminal control error; repeated cancellation of a terminal owned ID is a no-op. Keep terminal-ID bookkeeping bounded.

G5 retains the most recent 64 terminal utterance IDs by default (max_terminal_utterances); older evicted IDs become unknown controls. Outstanding capacity also conservatively counts cleanup owners until their allocator/writer/reader actually stops. Third-onset rejection produces a logical speech_started/speech_ended and one RESOURCE_EXHAUSTED error, then suppresses that region until its acoustic endpoint. Failed/cancelled receiving turns seal their retained audio immediately; the clipping floor advances through the suppressed acoustic endpoint so later pre-roll cannot reuse rejected speech. Writes have a separate configurable worker_write_seconds deadline (default 2 seconds); input inactivity, receiving lifetime and finalization have separate clocks. Fatal background errors wake the WebSocket supervisor even while its input reader is idle. Full G5 policy/evidence is in the [walkthrough](GATEWAY_G5.md).

### Bounds and failures

Retain at most 32,000 bytes of raw PCM/session across buffers and in-flight ownership. Bound normalized VAD jobs separately. Serialize WebSocket output through a bounded queue. See spec section 17 for finite process/session ceilings and overload behavior; never silently trim active speech or final results.

G3 supplies the independent audio components: one shared AudioBudget with one account/session, immutable PCM leases, 512-sample framing and processed-audio pre-roll, clipped onset snapshots and ordered worker packets. Repeated references to a backing block count once; a partial view conservatively pins and charges the entire backing block. A separate contiguous packet copy is charged while its sources remain retained. Overflow leaves source samples and cursors unchanged and raises GatewayOverloaded; G5 maps that to utterance-scoped failure/suppression. Session close cannot free externally held frames/packets prematurely. Native VAD job limits and production session composition remain later gates. See [G3 ownership and verification](GATEWAY_G3.md).

Map worker failures using their gRPC code names. For gateway failures use INVALID_ARGUMENT for malformed messages/format, FAILED_PRECONDITION for invalid order or unknown utterance controls, RESOURCE_EXHAUSTED for limits, DEADLINE_EXCEEDED for elapsed deadlines and CANCELLED for cancellation. Invalid initialization and session protocol violations are session-scoped; recoverable utterance failures preserve the session. Send errors where deliverable; slow/disconnected clients may only allow a terminal failure log. retryable describes whether a future new attempt might work, never promises lost-audio recovery.

G2 bounds JSON controls to a configurable 4,096 UTF-8 bytes, requires exact message/audio fields and rejects duplicate JSON keys. Cancellation IDs are nonempty strings of at most 128 characters. Unknown IDs use scope control and do not end the session. All output uses one writer; the 64-message/262,144-byte ceilings include the in-flight send. Close normally with 1000 after session_ended, use 1008 for protocol/deadline failures, 1013 for unavailable/overload and 1011 for unexpected internal failure. On disconnect there may be no deliverable close/error. The default Uvicorn entry point bounds its separate incoming message queue to 4 and message size to max(3,200 PCM bytes, max_control_bytes); transport memory is additional to the G3 raw PCM budget.

Up to two retries means at most three total allocation attempts sharing 200 ms. Each acceptance wait is capped at 100 ms or the remaining total budget. Cancel the abandoned attempt before another. Forward no audio before acceptance. After the first audio write starts, do not automatically replay or reassign the utterance.
