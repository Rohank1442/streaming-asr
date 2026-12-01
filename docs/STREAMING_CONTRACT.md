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

## Client WebSocket proposal

The gateway slice will implement this proposal after its VAD framing and endpoint behavior are confirmed. The first worker slice uses the gRPC contract above.

| Direction | Message | Fields or payload |
|---|---|---|
| Client → gateway | `session.start` JSON | `sample_rate_hz: 16000`, `channels: 1`, `encoding: "pcm_s16le"` |
| Gateway → client | `session.ready` JSON | `session_id`. Client waits for this before sending binary audio. |
| Client → gateway | Binary audio | PCM samples in order. Proposed 20 ms frames, up to 100 ms per message. Continue sending silence so the gateway can detect speech boundaries. |
| Gateway → client | `transcript.partial` or `transcript.final` JSON | `utterance_id`, `text`. A partial replaces the previous partial for that utterance. |
| Gateway → client | `error` JSON | `scope` (`session` or `utterance`), `code`, `retryable`, and `utterance_id` when applicable. |
| Client → gateway | `input.end` JSON | Marks the end of audio and requests a flush of speech already received. |
| Gateway → client | `session.ended` JSON | Marks completion after any remaining transcripts or errors. |

The gateway will start allocation when it detects speech, assign sequence numbers to forwarded chunks, and send `FinishUtterance` when VAD detects the end of speech or input ends. Silence before speech opens no worker stream. VAD thresholds and padding belong to the gateway integration work.
