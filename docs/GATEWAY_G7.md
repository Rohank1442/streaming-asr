# G7: Discovery, status polling and embedded scheduling

Implemented 2026-12-04 within the approved G7 scope. The gateway now has etcd membership reconciliation, bounded status polling and a real allocator. Worker source and protobuf schema are unchanged. G8 still owns production WebSocket/native-VAD/scheduler composition, readiness wiring and integrated operations; default gateway startup remains not ready.

## Code map

| File under services/gateway/src/asr_gateway | Responsibility |
|---|---|
| ports/discovery.py | Complete DiscoveryView plus explicit synchronized/uncertain state and closable snapshot stream |
| infrastructure/worker/etcd_discovery.py | Real prefix range/watch HTTP adapter, framing/limits, revision replay and reconnect |
| application/worker_directory.py | Event-loop membership/status ownership, generation-safe samples and eligibility |
| application/worker_monitor.py | Discovery supervision, staggered poll dispatcher and bounded poll cleanup |
| domain/scheduling.py | Stable round robin cursor over eligible process/endpoint keys |
| application/worker_allocator.py | Shared allocation budget, distinct attempts, acceptance and cancellation-safe handoff |
| infrastructure/worker/grpc_client.py | Existing G6 Allocate/audio/Finish/status RPC adapter and channel leases |
| application/utterance_flow.py | Existing G5 turn writer/reader, local result sequence, final-plus-OK and no midstream retry |

All new application ownership runs on the gateway event loop. There is no new executor, external scheduler service, gateway reservation counter or per-chunk acknowledgement. ASR native state remains owned by the worker executor. Discovery/status clients are injected; selection never calls etcd or synchronously polls every worker.

## Problem and solution

Membership alone cannot tell us whether a worker is ready, reachable or has capacity. A cached status can become stale while another gateway takes the last slot. A restarted worker can reuse an address while replies from the old instance are still in flight. Allocation can time out while the remote worker is still creating its stream.

The solution is a local membership/status directory with identity generations and freshness checks, followed by authoritative worker admission. Round robin selects a candidate; the allocator requests a stream and waits for acceptance. Explicit rejection or an ambiguous timeout may try another distinct instance before any audio is forwarded. Worker admission remains the only reservation authority.

## Membership and status flow

1. EtcdDiscovery reads the real prefix `/streaming-asr/v1/workers/`. Values contain exactly instance_id/address and must match their key suffix. The operator must configure a compatible homogeneous worker pool; v1 does not publish model/protocol metadata.
2. A linearizable range at revision R is followed by a watch starting at R+1. The range is published after the watch is created. PUT/DELETE responses update a full view atomically.
3. Watch creation/header revisions can be ahead of replayed events. Apply event mod_revision values in order; do not jump the replay checkpoint to that header. An empty progress response can advance the checkpoint. Revision 10 followed by 20 is legitimate when other keys were written; numeric gaps alone do not prove lost prefix events.
4. Compaction, disconnect/EOF, backwards replay, cluster changes, unsupported fragments or malformed/oversized data disable new admission. Rebuild from a fresh range/watch. Existing healthy utterance RPCs continue. Authoritative removal retires the old identity/address channel after its active calls finish.
5. WorkerMonitor spreads initial poll due times across a 500 ms interval. It starts at most eight GetStatus calls concurrently and at most one per endpoint. Busy dispatchers wait for completion instead of creating an unbounded queue of waiting tasks.
6. Each poll captures local membership generation, poll serial and monotonic start. Only the latest response for that generation is applied. Failure removes reachability. Late replies from removed/restarted workers, earlier polls or the period before reconciliation cannot restore eligibility.
7. Eligible means synchronized membership, successful reachable status no older than 1,500 ms from poll start, READY state and occupied_slots < capacity. No network or remote counter mutation occurs during filtering.

See [ADR 0002](adr/0002-gateway-etcd-json-discovery.md) for the HTTPX client decision and bounded watch refresh. HTTPX 0.28.1 is added directly; the lock does not upgrade existing packages.

## Selection, acceptance and retries

Stable round robin sorts eligible instance/address keys and remembers the last selected key. It excludes all tried process identities within one allocation. Membership arrival order does not determine fairness; stale/full/draining workers are skipped. This is local gateway fairness, not a global distributed reservation algorithm.

The allocator uses the earlier of the caller's deadline and now+200 ms. It permits two retries, hence at most three total attempts, each with acceptance wait at most 100 ms or remaining total time. RPC opening is inside that wait. A whole-utterance gRPC deadline is passed separately; the 100 ms acceptance limit must not terminate an accepted 60-second utterance.

Before the next attempt, mark the old attempt abandoned, cancel its known RPC and cancel its owner task. Remote cleanup may take longer; do not assume immediate capacity release. A late-returned call is cancelled once and cannot hand off acceptance. The allocator rechecks both its individual/total deadline and membership generation before returning an accepted assignment, including the race with shutdown. Nonretryable failures stop immediately. Admission/transport rejection invalidates the cached status until a fresh poll.

The successful AcceptedUtterance holds the same iterator already used to consume acceptance. G5 takes over audio and result reading on this fixed call. The allocator never writes audio and has no code path that retries after handoff. Midstream failure remains an explicit utterance error.

Active and cancellation-resistant abandoned attempt tasks count toward max_allocation_jobs, initially 64. The slot is released only when the task actually exits. Shutdown rejects new work, cancels outstanding attempts and joins their bounded owners; cancellation of a close waiter does not abandon that cleanup. Handed-off RPCs belong to G5 and must be drained/cancelled before the channel pool closes in G8.

## Configuration

All limits are configurable provisional defaults, not measured capacity recommendations:

| Setting | Default |
|---|---:|
| max_worker_entries / max_worker_channels | 32 / 32 |
| max_status_polls | 8 |
| status_poll_ms / status_rpc_timeout_ms / status_max_age_ms | 500 / 300 / 1500 ms |
| acceptance_timeout_ms / allocation_timeout_ms | 100 / 200 ms |
| max_allocation_retries / max_allocation_jobs | 2 / 64 |
| discovery_request_seconds / discovery_watch_seconds | 1 / 5 seconds |
| discovery_retry_seconds | 0.25 seconds |
| max_discovery_response_bytes | 262,144 bytes per range or watch frame |

The discovery fix now verifies the open watch with a bounded linearizable prefix range before the five-second membership proof expires. Matching membership preserves worker status samples. Failed or inconsistent checks, watch errors and expired proof disable new admission until reconciliation. See the [live review](GATEWAY_E2E.md) for the failure trace, current tests and measurements. The original G7 results below predate this correction.

## Run and inspect

Deterministic policy, adapter and real-worker tests require no running etcd server:

```powershell
& .\.venv\Scripts\python.exe -m pytest -q tests/test_gateway_worker_directory.py tests/test_gateway_worker_allocator.py tests/test_gateway_worker_monitor.py tests/test_gateway_etcd_discovery.py tests/test_gateway_scheduler_integration.py
```

For real discovery, first have a local etcd v3 server with the JSON gateway available at 127.0.0.1:2379. Docker Desktop must be running if that is how you host etcd. Start an existing worker registered with it:

```powershell
& .\.venv\Scripts\python.exe -m asr_worker.main --model-dir models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17 --etcd-endpoint http://127.0.0.1:2379 --log-level DEBUG
```

In another terminal, inspect the actual scheduler dependencies:

```powershell
& .\.venv\Scripts\python.exe tools/check_gateway_scheduler.py --allocations 4 --log-level DEBUG
```

The diagnostic waits for eligibility, allocates/accepts a stream, prints the chosen instance/attempt, cancels without audio, polls eventual worker occupancy zero and closes channels/jobs. Use idle diagnostic workers. Early placements may see only a subset with fresh status while initial polls are staggered. To test model transcripts use the G6 WAV check; this G7 command validates placement and cleanup, not ASR accuracy or a full WebSocket pipeline.

With a reachable etcd instance, run the optional live tests:

```powershell
$env:ASR_TEST_ETCD_ENDPOINT = 'http://127.0.0.1:2379'
& .\.venv\Scripts\python.exe -m pytest -q tests/test_gateway_etcd_discovery.py tests/test_etcd_registrar.py
Remove-Item Env:ASR_TEST_ETCD_ENDPOINT
```

The new live test uses a unique test prefix, observes real range/watch PUT/DELETE and removes its key on exit. It must pass before treating live-etcd integration as verified.

## Evidence and limits

| Check | Recorded result |
|---|---|
| New G7 cases | 60 passed; one additional live-etcd case skipped |
| Full worker/gateway regression | 267 passed, 2 skipped in 45.08 seconds |
| Native VAD regression | Included with ASR_TEST_SILERO_MODEL pointing to the pinned local asset |
| Real worker integration | Nine cases using unchanged server/application code over gRPC |
| Dependency diagnostic | Four accepts/cancellations through simulated-etcd HTTP plus real gRPC; zero channels/jobs |
| Static/tooling | Ruff lint/format pass; mypy 69 worker/gateway modules; offline locked sync pass; diagnostic --help pass |
| Live etcd | Pending; local endpoint/configured Docker daemon unavailable |

The local HTTPX wire tests cover range/watch boundaries, split frames, replay/legitimate global gaps, progress, atomic restart, compaction/resnapshot, reconnect, cluster mismatch, backwards/missing/fragmented responses, truncation, entry/byte ceilings and safe generator closure/deadline scope. Fake-clock tests cover status start age, stale/full/draining/unreachable filtering, obsolete/out-of-order polls, fairness, bounded retries and both deadline checks.

Nine integration cases use unchanged worker application/server code with deterministic recognizers over real gRPC: two workers, stale-capacity rejection/alternate placement, two independent gateway allocators competing for one slot, registry outage and membership retirement during a healthy call, no retry after native failure, G5 PCM/final handling through the real allocator, and cancellation during native creation. Another case among those nine runs the diagnostic across an actual HTTP streaming server simulating etcd's wire protocol plus real worker gRPC. Four allocations/cleanup observations complete with zero diagnostic channels/jobs. This peer is not a live etcd installation.

Live etcd was unavailable locally: the configured Docker daemon could not be reached and a 127.0.0.1:2379 health probe timed out. Both live-etcd cases remain opt-in/skipped. No worker/model/schema changes, capacity tuning, ASR quality measurements or production readiness claims are made. Production native VAD + WebSocket + scheduler end-to-end work remains G8/G9.

Verification uses the same process-local telemetry suppression and loopback-only pytest runner as earlier slices. The known pyreadline3 console destructor warning can print after a passing run/exit zero. Windows timing exposed two overly specific test expectations: a valid pre-audio retry can select worker B, and timer granularity can leave time for another very short attempt. Final assertions check one-worker PCM ownership and injected shared deadlines rather than assuming a particular wall-clock schedule.

## Debug in VS Code

Select .venv Python, set module pytest with `-q -s --log-cli-level=DEBUG tests/test_gateway_scheduler_integration.py::SchedulerIntegrationTests::test_full_worker_rejects_then_retry_other`, and use breakpoints below. Debugger pauses can expire real deadlines; policy tests with FakeClock are better for slow single-stepping. Integration timing overrides isolate behavior from the provisional production deadlines.

| Breakpoint | Inspect and predict |
|---|---|
| EtcdDiscovery._snapshot / _views | range revision, watch start R+1, created/header versus event checkpoint |
| WorkerDirectory.apply / uncertain | synchronized flag, member identity, generation changes; healthy RPCs are not cancelled |
| begin_poll / complete_poll | started_at, serial/generation and whether status_applied is true |
| eligible / RoundRobin.choose | age, READY/free-slot filter, cursor and excluded process IDs |
| WorkerAllocator.allocate before asyncio.wait | attempt_id, remaining total budget and attempt_deadline |
| _Attempt.abandon / _done | cancellation requested versus actual task exit and pending_jobs |
| Successful handoff then UtteranceFlow._write | acceptance already consumed; first sequence zero; all audio remains on one call |

Follow DEBUG/INFO events: etcd_reconciling, discovery_uncertain/synchronized, worker_status_polled or worker_status_poll_failed, worker_allocation_attempt/failed/accepted, worker_allocation_retired, then existing G5/G6 audio/result events. Logs include revision, worker/attempt IDs, poll generation/serial, status age/application, remaining budget and audio_forwarded=false during placement. G5's accepted log supplies session_id after handoff. These IDs are log context, not metric labels.

For faster debugging, first classify a failure: discovery authority, status freshness, eligibility, acceptance, or post-handoff I/O. At each await, predict whether its reply may belong to an older generation. Inspect the first rejected invariant rather than tracing every audio chunk.

## Six suggested commits

No staging or commits were performed automatically. Apply these groups in order:

```powershell
git add -- services/gateway/pyproject.toml uv.lock services/gateway/config.example.yaml services/gateway/src/asr_gateway/config.py services/gateway/src/asr_gateway/ports/discovery.py services/gateway/src/asr_gateway/ports/allocation.py services/gateway/src/asr_gateway/domain/worker_snapshot.py tests/test_gateway_config.py
git commit -m "feat(gateway): define bounded discovery and allocation settings"

git add -- services/gateway/src/asr_gateway/domain/scheduling.py services/gateway/src/asr_gateway/application/worker_directory.py tests/test_gateway_worker_directory.py
git commit -m "feat(gateway): filter fresh worker status and select with round robin"

git add -- services/gateway/src/asr_gateway/infrastructure/worker/etcd_discovery.py tests/test_gateway_etcd_discovery.py docs/adr/0002-gateway-etcd-json-discovery.md
git commit -m "feat(gateway): reconcile etcd membership through the v3 gateway"

git add -- services/gateway/src/asr_gateway/application/worker_monitor.py services/gateway/src/asr_gateway/main.py tests/gateway_scheduler_fakes.py tests/test_gateway_worker_monitor.py
git commit -m "feat(gateway): supervise discovery and bounded status polling"

git add -- services/gateway/src/asr_gateway/application/worker_allocator.py tests/test_gateway_worker_allocator.py tests/test_gateway_scheduler_integration.py tools/check_gateway_scheduler.py
git commit -m "feat(gateway): allocate accepted worker streams with bounded retries"

git add -- AGENTS.md README.md docs/ARCHITECTURE.md docs/STAGES.md docs/IMPLEMENTATION_PLAN.md docs/STREAMING_CONTRACT.md docs/GATEWAY_G7.md
git commit -m "docs(gateway): record G7 validation and scheduler debugging"
```

Current follow-up is documented in the [live local review](GATEWAY_E2E.md), including native composition and real-etcd checks.
