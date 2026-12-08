# GO0-A — Optional gateway latency instrumentation

## Scope and status

Implemented 2026-12-08. This slice adds observation points to the existing gateway.
It does not tune ASR, VAD, pre-roll, endpointing, scheduling or executor settings.
Worker protobufs and public WebSocket messages carry no new fields.

GO0-A does not complete GO0: WAV capture/integrity reporting, corpus comparisons,
native compute measurements, instrumented performance results and instrumentation
overhead measurements remain GO0-B through GO0-E. No performance benchmark was
launched for this slice and no latency improvement is claimed.

## Configuration

| Setting | Default | Meaning |
|---|---|---|
| `profiling_mode` | `off` | `off`, `summary`, or `trace` |
| `profiling_max_events` | `10000` | Maximum detailed records per process lifetime |

Off mode avoids the new profiling clock reads. Summary mode records finite stage
histograms. Trace mode also submits INFO structured records to the normal logger;
use INFO logging for these runs. No audio or transcript text is recorded by the
profiler. Source offsets and identifiers appear in logs, never metric labels.

Trace storage is the existing logger, not an in-memory per-session event list.
At the event ceiling, detailed records stop, a single warning is logged, and
`asr_gateway_profiling_trace_events_total{outcome="dropped"}` counts omissions.
Histograms continue to aggregate. A truncated trace is incomplete evidence.
Restart the process to reset its trace budget. Timestamp metadata remains only
with existing bounded PCM owners, output queue items and utterance/job objects.

YAML must quote `"off"`: unquoted `off` is parsed as a boolean by YAML.

```yaml
profiling_mode: "summary"
profiling_max_events: 10000
```

For an already configured local deployment, restart the gateway with:

```powershell
$env:ASR_GATEWAY_PROFILING_MODE = 'trace'
$env:ASR_GATEWAY_PROFILING_MAX_EVENTS = '10000'
$env:ASR_GATEWAY_LOG_LEVEL = 'INFO'
& .\.venv\Scripts\python.exe -m asr_gateway.main --config services/gateway/config.example.yaml
```

This assumes etcd and the worker are already running, as in the normal gateway
setup. Select `summary` for aggregate measurements or `off` for the control run.
The G9 diagnostic harness strips inherited `ASR_GATEWAY_` variables; these shell
overrides apply to the directly launched gateway. Adding harness profiling
configuration and paired runs belongs to GO0-C/E, not this slice.

## Clock and correlation rules

New timestamps use `perf_counter_ns`, a monotonic process-local measurement clock.
Every detailed record includes `clock_domain`, `profile_time_ns`, `profile_event`
and any available session/utterance/attempt, result sequence, frame sequence and
source sample offsets. Sample ranges are half-open and measured at 16 kHz.

Use timestamps only inside the same clock domain. Do not subtract gateway time
from worker/client time. Native VAD timestamps are captured in the same gateway
process on its existing executor; aggregation/logging runs after completion on the
event loop, including after waiter cancellation. Sort such records by
`profile_time_ns`, not their later log-emission time. `duration_ns` is calculated
before the logging call. Logging itself can perturb later events; GO0-E must
measure that overhead.

The socket receipt event means application `WebSocket.receive()` completed; it
does not claim NIC/kernel arrival time. The accepted-assignment event maps
utterance IDs to attempts and worker instances. Early VAD/audio events use session
and sample ranges before an utterance exists. The actual worker start message is
`AllocateUtterance`.

## Observable stages

All new histogram names have prefix `asr_gateway_profile_` and suffix `_seconds`.
They aggregate observations; detailed logs establish individual causal paths.

| Trace events / histogram stage | Measurement boundary |
|---|---|
| `websocket_audio_received` | Application socket read, with session source offsets |
| `audio_buffered` | Original PCM adopted into the session buffer |
| `frame_assembled` / `frame_assembly` | First contributing PCM storage receipt to completed frame assembly |
| `frame_backlog` | Last contributing PCM receipt to frame assembly; includes extraction work |
| `vad_frame_requested`, `vad_submitted` | Consumer requests VAD, then coordinator submits bounded native work |
| `vad_execution_started` / `vad_queue` | Executor submission to native operation entry |
| `vad_execution_completed` / `vad_execution` | Native operation entry to exit, including adapter conversion |
| `vad_result_returned`, `vad_frame_completed` / `vad_roundtrip` | Completion callback and consumer resume; roundtrip starts at VAD request |
| `speech_onset_detected`, `utterance_created` | Acoustic onset decision and logical flow creation |
| `allocation_started`, `assignment_accepted` / `allocation` | Flow begins allocation to accepted assignment handoff |
| `worker_selection_started/completed` / `selection` | Per-attempt selection from the local directory |
| `allocate_write_started/completed` / `allocate_write` | Allocate transmission start to successful gRPC write exit |
| `acceptance_received` / `acceptance_wait` | Allocate write completion to accepted response consumed by adapter |
| `first_audio_forwarding` | First packet begins the accepted worker write path |
| `audio_write_started` / `audio_queue` | Oldest contributing span appended to forwarding buffer to packet write start |
| `audio_write_completed` / `audio_write` | Successful application worker-write duration |
| `preroll_flush_completed` / `preroll_flush` | Acceptance to successful write crossing the initial pre-roll end |
| `buffered_flush_completed` / `buffered_flush` | Acceptance to successful write crossing the backlog end snapshotted at acceptance |
| `worker_partial_received`, `partial_received` | Adapter receives response and flow consumes validated partial |
| `partial_forwarded` / `partial_relay` | Flow receives partial to successful publication into output queue |
| `first_partial_forwarded` / `onset_to_partial` | Detected onset to publication of the first partial |
| `endpoint_detected`, `utterance_input_sealed` | Acoustic endpoint versus explicit input/session sealing, with boundary reason |
| `worker_final_received`, `final_forwarded` | Worker final response versus publication after successful RPC completion |
| `endpoint_to_final`, `sealed_to_final` | Acoustic endpoint or explicit seal to final publication, recorded separately |
| `output_queued`, `output_send_started` / `output_queue` | Serialized event enqueued to its sole writer beginning send |
| `output_send_completed` / `output_write` | Socket send start to exit, with success/error outcome and result identity |
| `utterance_failed` | Existing failure/cancellation path with its public error code |

Frame assembly includes collection time; it is not a CPU execution measurement.
Forwarding queue timing includes allocation wait when applicable, packet assembly
and scheduling before write. Its per-packet age follows the oldest contributing
queued span; `queue_samples` includes that packet plus remaining queued audio at
write start. Full queue-depth/age reporting is still GO0-B.

Flush completion means crossing a known source-sample frontier, not waiting for
future incoming audio. These write completions are not worker-processing ACKs.
An incomplete/failed write cannot produce a successful flush record. Failed
allocations/writes have failure events and existing operational counters; their
missing success durations must not be treated as zeros in GO0-C reports.

Output completion with `write_outcome="ok"` means the application socket send
returned successfully, not that the client consumed the transcript. Client first
partial remains separately measured by G9. Output timing includes all event kinds;
trace `event_kind`/`result_sequence` identifies transcript sends. Neither aggregate
means nor independent percentile bounds can be summed to reconstruct the critical
path. Pre-roll and allocation may overlap other stages.

## Checks and limitations

- Twelve new tests cover disabled clocks, configuration, exact duration math,
  bounded traces, JSON field retention, sample-based frame timings, output wait
  versus send time, failed/cancelled writes, acoustic versus explicit endpoints,
  off/summary/trace PCM and protocol equivalence, native VAD ownership after
  cancellation, and real loopback gRPC acceptance/partial/final observations.
- Initial targeted existing suite: 87 passed. Latest focused combined suite:
  44 passed, including all 12 profiling cases. These counts overlap; do not add.
- Ruff and gateway mypy checks pass. Passing deterministic/loopback tests establish
  behavior and timing boundaries, not native performance or instrumentation cost.
- The full suite with native Silero/Sherpa and a private etcd was attempted but
  automatic approval review blocked execution after unexpected HTTPS access to
  `dc.services.visualstudio.com` with an unknown payload. No complete full-suite
  result was obtained. This gate remains pending; the blocked path was not retried.
- Windows `pyreadline3` printed a destructor warning after successful pytest exits;
  the completed targeted suites returned exit code zero.

Focused reproduction:

```powershell
& .\.venv\Scripts\python.exe -m pytest tests/test_gateway_profiling.py tests/test_gateway_utterances.py tests/test_gateway_metrics.py tests/test_gateway_config.py -q
```

## Debugging exercise

Set breakpoints in `LatencyProfiler.record`, `SpeechPipeline._consume`,
`UtteranceFlow._write`, `GrpcUtteranceCall._events`, and `OutboundWriter.run`.
Follow one session/sample range into its utterance ID and result sequence.
Compare `queued_ns`, `send_ns`, and `duration_ns`; confirm no client message gets
profiling fields. Do not use debugger-paused runs as latency evidence.

## First manual aggregate baseline

The owner ran `outputs/gateway/go0-a-20261208-185632/summary.json`: live etcd,
one worker with capacity one, one client at a time, five churn waves per
transport, and one warm-up session per transport. Gateway profiling mode was
`summary`. Source `0.wav` is 6.625 seconds, with source-relative annotated speech
onset/end 0.38/6.15 seconds; the workload adds 0.25 seconds leading silence and
0.75 seconds trailing silence. This is a one-clip preliminary baseline.

| Path | Successful | Mean onset-to-first-partial | Observed range | Reference-word-weighted WER |
|---|---|---|---|---|
| Direct worker gRPC | 5/5 | 2019.8 ms | 2013.1–2026.0 ms | 22.22% |
| Gateway + worker | 5/5 | 1251.1 ms | 1238.3–1258.7 ms | 16.67% |

All cohorts reached idle cleanup. Direct/gateway ASR stream boundaries differ
because the gateway applies VAD segmentation; these rows do not establish that
gateway processing accelerates recognition on identical native inputs.

Gateway stage means below are weighted by each histogram's observation count:

| Stage | Mean | Observations |
|---|---:|---:|
| Frame collection/assembly | 32.153 ms | 1195 |
| Last contributing receipt to frame assembly | 0.306 ms | 1195 |
| VAD executor wait | 0.222 ms | 1195 |
| VAD operation execution | 0.738 ms | 1195 |
| VAD roundtrip | 1.199 ms | 1195 |
| Worker allocation | 4.020 ms | 5 |
| Audio queue residence | 0.453 ms | 2000 |
| Worker audio write | 0.332 ms | 2000 |
| Pre-roll flush after acceptance | 3.620 ms | 5 |
| Backlog flush after acceptance | 3.620 ms | 5 |
| Partial relay to output publication | 0.354 ms | 80 |
| Output queue wait, all event types | 0.100 ms | 105 |
| Output socket send, all event types | 0.145 ms | 105 |
| Detected onset to first partial publication | 1194.897 ms | 5 |
| Acoustic endpoint to final publication | 31.548 ms | 5 |

Frame assembly measures time from the first contributing PCM storage receipt,
including waiting for later packets; it is not 32 ms of CPU work per frame.
The small backlog/VAD/forwarding means provide no evidence of a large persistent
gateway queue in this single-stream run. They do not reconstruct the critical
path or bound rare delays. Pre-roll flush time is measured after acceptance;
the 200 ms retained-history setting is not a 200 ms sleep.

All five gateway cohorts carry pacing warnings, as does one direct cohort.
Gateway: 23 chunks more than 20 ms late, maximum lag 28.814 ms. Direct worker:
two such chunks, maximum lag 22.741 ms. Retain these with comparisons. Paced wall
RTF is approximately one and does not provide native compute RTF. Five trials
are insufficient for robust tail estimates, and one clip is not a general WER
evaluation. Instrumentation-off comparison, correlated trace/audio audit, native
compute measurements and full regression approval remain pending. GO0 as a whole
is not complete and no pre-roll optimization is justified by these means alone.

## Suggested commits

Run from the repository root. Nothing has been committed automatically.

```powershell
git add -- services/gateway/src/asr_gateway/profiling.py services/gateway/src/asr_gateway/metrics.py services/gateway/src/asr_gateway/config.py services/gateway/config.example.yaml
git commit -m "feat(gateway): add configurable bounded latency profiling"

git add -- services/gateway/src/asr_gateway/application/audio_buffer.py services/gateway/src/asr_gateway/application/audio_pipeline.py services/gateway/src/asr_gateway/application/audio_forwarding.py services/gateway/src/asr_gateway/application/speech_pipeline.py services/gateway/src/asr_gateway/application/vad_coordinator.py
git commit -m "feat(gateway): measure audio residence and native VAD stages"

git add -- services/gateway/src/asr_gateway/application/utterance_manager.py services/gateway/src/asr_gateway/application/utterance_flow.py services/gateway/src/asr_gateway/application/worker_allocator.py services/gateway/src/asr_gateway/infrastructure/worker/grpc_client.py
git commit -m "feat(gateway): trace utterance allocation and transcript handoff"

git add -- services/gateway/src/asr_gateway/application/session_manager.py services/gateway/src/asr_gateway/bootstrap.py services/gateway/src/asr_gateway/runtime.py services/gateway/src/asr_gateway/main.py services/gateway/src/asr_gateway/transport/websocket.py services/gateway/src/asr_gateway/transport/outbound.py
git commit -m "feat(gateway): wire profiling and separate output queue wait"

git add -- tests/test_gateway_profiling.py
git commit -m "test(gateway): verify profiling boundaries and serving equivalence"

git add -- docs/GATEWAY_GO0_A.md
git commit -m "docs: record GO0-A profiling scope and validation limits"
```
