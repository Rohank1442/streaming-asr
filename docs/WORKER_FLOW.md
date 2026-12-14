# Follow the worker through its code and runtime logs

The runnable pipeline is a paced WAV client, a bidirectional gRPC call, the worker, and Sherpa's streaming Zipformer model. One RPC represents one utterance. The client receives acceptance, sends sequenced PCM, and reads partial snapshots while audio continues. It sends finish, half-closes input, and reads the final result and terminal RPC status.

## HLD and ownership

```mermaid
flowchart TB
    C[WAV client]
    G[gRPC transport]
    subgraph E[Worker event loop]
        A[Admission and utterance lifecycle]
        B[Bounded PCM buffers]
        Q[FIFO ready queue and batch selection]
    end
    subgraph T[One native executor thread]
        N[Feed audio, check readiness, decode, read result]
        S[Shared Sherpa recognizer and per-utterance streams]
    end
    C -->|Allocate, audio, finish| G
    G --> A
    A --> B
    B -->|Feed each dequeued chunk| N
    N -->|Ready streams| Q
    Q -->|One decode step for a selected batch| N
    N --> S
    N -->|Transcript snapshot and readiness| A
    A -->|Accepted, partial, final| G
    G --> C
```

The event loop owns capacity counters, utterance state, buffers, and the ready queue. It coordinates many asynchronous RPCs. The executor owns model loading, stream creation, audio feeding, readiness checks, decoding, result retrieval, and stream closure. Every native operation passes through the same executor slot.

With `--max-batch-size 4`, one native decode call can advance four ready streams together. The worker has one application inference thread. Sherpa is currently configured with two native compute threads via `model_profiles.py`. The June English checkpoint is the serving default; historical measurements retain their recorded settings. The ready queue contains stream handles with model work available, and each utterance has its own separate FIFO of incoming PCM chunks.

## Read these files in flow order

All module paths below are relative to `services/worker/src/asr_worker`.

| File and entry point | Role in the running worker |
|---|---|
| [`main.py`](../services/worker/src/asr_worker/main.py), `main` and `JsonFormatter` | Parse CLI settings, configure JSON logs, start the process. |
| [`config.py`](../services/worker/src/asr_worker/config.py), `WorkerSettings` | Validate limits, deadlines, listener addresses, batching and discovery settings. |
| [`bootstrap.py`](../services/worker/src/asr_worker/bootstrap.py), `serve` and `make_server` | Assemble executor, recognizer, coordinator, worker, application, transport, metrics, and optional etcd registration. |
| [`runtime.py`](../services/worker/src/asr_worker/runtime.py), `run_worker` | Bind, register, mark ready, watch for stalls, and drain on shutdown or failure. |
| [`smoke.py`](../services/worker/src/asr_worker/smoke.py), `transcribe` and `wav_requests` | Read WAV samples, wait for acceptance, pace chunks, send finish, and print transcripts. |
| [`grpc_service.py`](../services/worker/src/asr_worker/grpc_service.py), `recognize`, `_map_requests`, `_map_event` | Map Protobuf requests into application values and responses into wire messages. Translate failures into gRPC statuses. |
| [`recognition_session.py`](../services/worker/src/asr_worker/recognition_session.py), `RecognitionApplication.recognize` | Own one utterance's allocation, audio tasks, result emission, and cleanup. |
| [`worker.py`](../services/worker/src/asr_worker/worker.py), `allocate`, `start_cleanup`, `_close_and_release` | Reserve capacity, create native state, and close it before releasing the reservation. |
| [`domain/utterance.py`](../services/worker/src/asr_worker/domain/utterance.py), `Utterance` | Enforce legal state changes, sequence numbers, chunk size, total audio, pending PCM, and finish count. |
| [`inference_coordinator.py`](../services/worker/src/asr_worker/inference_coordinator.py), `_process`, `_dispatch`, `_run_batch` | Feed streams, queue verified readiness, select batches, and return results to the waiting utterance. |
| [`scheduling/ready_queue.py`](../services/worker/src/asr_worker/scheduling/ready_queue.py) and [`batch_policy.py`](../services/worker/src/asr_worker/scheduling/batch_policy.py) | Keep unique FIFO membership, enforce the batch cap, and decide when a batch may dispatch. |
| [`inference_executor.py`](../services/worker/src/asr_worker/inference_executor.py), `run`, `run_prepared`, `_submit` | Serialize native submissions. Shield active native work when its caller is canceled. |
| [`sherpa.py`](../services/worker/src/asr_worker/sherpa.py), `SherpaRecognizer` and `SherpaStream` | Convert PCM16 to float samples and call `create_stream`, `accept_waveform`, `is_ready`, `decode_streams`, and `get_result`. |
| [`metrics.py`](../services/worker/src/asr_worker/metrics.py) and [`metrics_endpoint.py`](../services/worker/src/asr_worker/metrics_endpoint.py) | Record events and expose the current worker load plus histograms at `/metrics`. |
| [`worker_registration.py`](../services/worker/src/asr_worker/worker_registration.py) and [`etcd_registrar.py`](../services/worker/src/asr_worker/etcd_registrar.py) | Manage the optional discovery lease and its etcd HTTP requests. |
| [`domain/lifecycle.py`](../services/worker/src/asr_worker/domain/lifecycle.py) and [`domain/errors.py`](../services/worker/src/asr_worker/domain/errors.py) | Define worker transitions and the errors used by the application and transport. |

The wire schema and handwritten RPC bindings live in `packages/asr_contracts`. Use [STREAMING_CONTRACT.md](STREAMING_CONTRACT.md) for field and message-order rules.

## Trace one utterance

1. **Startup.** `bootstrap.serve` creates the executor and loads one shared recognizer through it. `run_worker` starts the listener and, when configured, registers its lease before marking the worker ready. Look for `worker_starting`, `executor_started`, `model_loading`, `model_loaded`, `grpc_listening`, and `worker_ready`.

2. **Allocation.** `RecognitionService.recognize` maps the allocation request. `RecognitionApplication.recognize` validates the ID and audio format, then calls `InferenceWorker.allocate`. The readiness check, capacity check, and counter increment happen before the first await, so another RPC sees the reservation immediately. Follow `allocation_received`, `allocation_reserved`, `native_stream_open_requested`, and `native_stream_opened`. After native creation returns, `utterance_accepted` marks the send of acceptance. The client then starts forwarding audio.

3. **Input and consumption run concurrently.** `_receive_audio` validates each chunk with `Utterance.add_audio`, appends PCM to the bounded buffer, and signals `audio_ready`. `_consume_audio` removes chunks in sequence and awaits `worker.accept_audio`. Follow matching `chunk_sequence` values in `audio_buffered` and `audio_dequeued`. A slow native call allows the receiver to keep filling the bounded buffer.

4. **Native feed and readiness.** `InferenceCoordinator._feed_audio` runs on the executor. Sherpa converts PCM16 into float samples and feeds the native stream. `native_audio_fed` includes byte count and `ready`. If readiness is false, this chunk requires no decode yet. When readiness is true, the event loop enqueues the stream and logs `utterance_ready`.

5. **Batch selection.** `_dispatch` asks the FIFO policy when to dispatch. A configured wait can produce `batch_waiting`. `_run_batch` waits for the executor slot, selects the oldest ready streams, and logs `batch_dispatched` with their IDs. With zero intentional wait, a batch can contain any available number up to the cap. Native readiness and timing determine its actual size.

6. **Decode and read.** `_decode_batch` invokes `SherpaRecognizer.decode_batch`, which calls native `decode_streams` once for the selected streams. It then reads each transcript and readiness flag. Follow `native_result_read` on `asr-native_0`, then `batch_finished` on `MainThread`. A still-ready stream goes back into the ready queue. Once the chunk's ready work drains, its waiting consumer resumes and emits `partial_sent` when the nonempty snapshot has changed.

7. **Finish and tail.** The client sends the expected chunk count and half-closes request input. `_receive_audio` validates both, starts the finalization deadline, and logs `finish_received` followed by `input_half_closed`. The consumer drains accepted PCM, then calls `worker.finish`. `native_finalization_started` and `native_input_finished` show that Sherpa receives 660 ms of zero tail padding and `input_finished`. Remaining ready work uses the same batch queue. A final snapshot can include additional text.

8. **Final and release.** The application marks the utterance completed, sends exactly one final, and starts owned cleanup. Follow `final_sent`, `cleanup_started`, `native_stream_closed`, `capacity_released`, and `rpc_finished`. Successful handler completion waits for cleanup. The client prints transcripts and confirms terminal OK status after reading the response stream.

The receiver and consumer are separate asyncio tasks, so incoming chunks, batch work for other utterances, and response events can interleave. Follow `utterance_id` for one request and `utterance_ids` for a whole batch.

## Read the logs while running

Each JSON record has `event`, `message`, `logger`, `source`, and `thread`. The `source` field names the module, function, and line. `instance_id` identifies this worker process. Utterance and batch events add `utterance_id` or `utterance_ids`. Buffer entries include sequence and pending byte count. Native entries include operation, readiness, execution duration, or text length where applicable.

INFO shows startup, admission, the first partial, finish, cleanup, RPC outcome, and shutdown. DEBUG adds every PCM buffer movement, native feed/readiness, executor call, batch decision, and subsequent partial. Worker logs record transcript length. The smoke client prints transcript text. Run benchmarks using their recorded logging configuration because detailed logging adds work.

With dependencies installed as in the [README](../README.md), open two PowerShell terminals at the repository root. Start the worker in the first terminal and wait for `worker_ready`.

```powershell
$model = 'models/sherpa-onnx-streaming-zipformer-en-2023-06-26'
uv run --package asr-worker asr-worker --model-dir $model --metrics-port 9108 --log-level DEBUG
```

In the second terminal, stream the existing local fixture.

```powershell
$model = 'models/sherpa-onnx-streaming-zipformer-en-2023-06-26'
uv run --package asr-worker asr-smoke "$model/test_wavs/0.wav" --expect-contains 'yellow lamps'
```

If using the README's downloaded layout, set `$model` to `models/zipformer-en-20m` and pass `$model/0.wav` to the smoke client.

For the existing local `.venv` setup, run this initialization in each terminal to expose the source packages and installed base-interpreter dependencies, then use the Python module entry points.

```powershell
$asrBaseSite = & .\.venv\Scripts\python.exe -c "from pathlib import Path; import sys; print(Path(sys.base_prefix) / 'Lib' / 'site-packages')"
$env:PYTHONPATH = ((Join-Path $PWD.Path 'services/worker/src'), (Join-Path $PWD.Path 'packages/asr_contracts/src'), $asrBaseSite) -join ';'
```

```powershell
# First terminal
& .\.venv\Scripts\python.exe -m asr_worker.main --model-profile zipformer-en-2023-06-26 --metrics-port 9108 --log-level DEBUG
```

```powershell
# Second terminal
& .\.venv\Scripts\python.exe -m asr_worker.smoke models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/test_wavs/0.wav --expect-contains 'yellow lamps'
Invoke-RestMethod http://127.0.0.1:9108/metrics
```

To save a trace for searching, append `2> worker-debug.jsonl` to the worker command. The worker writes its JSON logs to stderr. Use the following in another terminal to follow selected events from that file.

```powershell
Get-Content worker-debug.jsonl -Wait | ForEach-Object {
    $entry = $_ | ConvertFrom-Json
    if ($entry.event -in @('allocation_reserved', 'native_audio_fed', 'batch_dispatched', 'native_result_read', 'partial_sent', 'final_sent', 'capacity_released')) {
        $entry | Select-Object timestamp,event,thread,utterance_id,utterance_ids,ready,source
    }
}
```

To see batching, start the worker with `--capacity 4 --max-batch-size 4`. Launch clients in separate terminals. Compare `batch_dispatched.batch_size` and IDs. Add `--batch-wait-ms 40` to observe how intentional waiting changes selection. The [W12 benchmark](WORKER_BENCHMARK.md) provides a synchronized multi-stream runner.

## Follow failures and shutdown

| Situation | What to follow |
|---|---|
| Full capacity or draining | `allocation_rejected` explains the reason. `rpc_finished.status_code` is `RESOURCE_EXHAUSTED` or `UNAVAILABLE`. |
| Invalid PCM, sequence/count, buffer overflow, or timeout | `utterance_failed` includes the reason and pending bytes at failure. Cleanup discards buffered audio and releases owned capacity after native closure. |
| Stream creation or native failure | `native_call_failed` includes the operation and traceback. `native_stream_open_failed` or `inference_failed` identifies the utterance. |
| Client cancellation | `utterance_cancelled`, optional `ready_queue_discarded` or `decode_result_discarded`, then stream closure and capacity release. A running native call retains the executor slot until it returns. |
| Native stall | The watchdog reports `inference_stalled` and starts drain. Cleanup waits for outstanding native ownership to end. |
| etcd enabled | `registration_started`, `registration_completed`, DEBUG `lease_renewed`, and `lease_revoked`. Renewal failures log `lease_renewal_failed`. |
| Ctrl+C shutdown | `worker_draining`, `grpc_stopped`, `worker_cleanup_waiting`, `worker_stopped`, and `executor_stopped`. The optional lease is renewed through RPC drain and revoked before remaining native cleanup. |

An RPC rejected before acceptance can have an empty ID on `rpc_finished`. The earlier application or admission event carries the validated utterance ID. `rpc_finished` records the handler's mapped status. On failures, cleanup can continue after that handler exits.

## Validation of this trace

The real model check ran four concurrent paced copies of `0.wav` with capacity 4, a batch cap of 4, and a 40 ms wait. The trace contained 1,328 native audio feeds, 22 batches of four streams, 52 partial emissions, four finals, and four capacity releases. All native records carried the same worker instance ID and used `asr-native_0`. Batch dispatch records used `MainThread`. The final status had zero occupied slots, and shutdown emitted `worker_stopped` and `executor_stopped`.

The automated suite passed 65 tests. Its optional live-etcd test was skipped. The added regression check verifies that worker instance context survives native executor submission and appears in JSON logs with the native thread name. Ruff and mypy were unavailable in this environment.
