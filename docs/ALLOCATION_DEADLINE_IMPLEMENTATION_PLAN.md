# P0 - Correct worker allocation deadline handling

**Decision date:** 2026-12-28. **Status:** approved and implemented; focused correctness tests passed, matched 32-client comparison recorded, complete native regression unverified and sustained workload acceptance unmet. See [implementation evidence](#9-implementation-and-verification-record), [ADR 0004](adr/0004-allocation-deadline-correctness.md) and the [deferred scaling roadmap](SCALING_OPTIMIZATION_PLAN.md). The current priority is [single-client latency](SINGLE_CLIENT_LATENCY_PLAN.md).

## 1. Problem statement and measured evidence

The gateway has a 100 ms per-attempt acceptance allowance inside a single 200 ms
overall allocation budget. Under load, two distinct correctness issues occur:

1. **Premature timeout:** `WorkerAllocator._allocate` treats an empty result from
   `asyncio.wait(..., timeout=allowance)` as expiration without checking whether
   the actual deadline has passed.
2. **Misclassified acceptance:** it judges acceptance at parent coroutine resumption,
   not at the instant the child validated the worker response. Event-loop scheduling
   delay can make an originally timely acceptance appear late.

Evidence: [December 27 allocation diagnosis](../outputs/gateway/allocation-diagnosis-20261227-231739/),
real etcd, 32 clients, 32/32 ms experimental ingress/egress, 4 VAD threads, 2 workers
with 16 slots each, native Silero/Zipformer, unchanged 100/200 ms deadlines.

| Observation | Measured result |
| --- | --- |
| Premature timeout decisions with positive remaining time on the allocator's own clock | B soak: 8; C burst: 1; C soak: 15; total **24** |
| Example B soak, utterance `286d9608fb1a4db6813dfe7b572d19e6` | Timeout at 82.78 ms high-resolution elapsed; allocator clock still reported 6 ms remaining |
| B soak: initial deadline-failed attempts | 49; all 49 workers eventually completed acceptance writes; for 35 both the worker write had returned and the gateway read had begun within 50 ms |
| B soak: native open P95, successful / deadline-failed attempts | 1.47 / 1.51 ms |
| C soak: 17 deadline-failed attempts with completed gateway acceptance validation | Task exit to parent decision P50 84.57 ms, P95 153.42 ms, max 172.70 ms |
| Example C soak, utterance `bc43055f024046d8957f0aa4d61fd0eb` | Worker write return 22.6 ms; gateway validation 98.2 ms; parent rejects at 227.0 ms, relative to that attempt's wait start |

Five C burst/soak failed attempts had validation within the nominal 100 ms elapsed
interval; these measurements use `perf_counter_ns`, not the original allocation
decision clock. The exact old-clock cutoff cannot be reconstructed from them.
Do not promise that these attempts would succeed with the fix: the 227 ms example
must still fail the overall budget. A worker write completion is not proof of peer
receipt. Gateway coroutine scheduling delay is proven for the completed-task subset,
but the internal response-path delay is not fully separated from gRPC/OS scheduling.
The 24 premature decisions are a correctness defect, not a predicted recovery count.

## 2. Agreed deadline semantics

All allocation timestamps are local to one gateway, in seconds on a single injected
high-resolution monotonic clock (`time.perf_counter` in production). The existing
`perf_counter_ns` diagnostic records are for observation, not policy; the correctness
timestamps must exist even when diagnostics are disabled. Do not compare absolute
values from different clocks or hosts.

| Concept | Definition |
| --- | --- |
| Overall start, T0 | Capture once at creation of the utterance flow after VAD onset, before scheduling its allocation coroutine; retain the current budget start boundary rather than resetting on task resumption |
| Overall deadline, D_total | T0 + configured allocation timeout (default 200 ms); never extends with retries or timer wake-ups |
| Attempt start, T_try | Capture immediately before scheduling each attempt task; includes task queueing, channel acquisition, request write/read and validation |
| Attempt deadline, D_try | min(D_total, T_try + configured acceptance timeout), default at most 100 ms |
| Accepted-at, T_accept | Capture in the child immediately after successful acceptance identity/protocol validation, while the attempt is active; not a remote timestamp, gRPC write time or parent resumption |
| Handoff | Transfer the accepted RPC and its existing response iterator to the current utterance before D_total; recheck at the actual flow state transition before forwarding |
| Expiration boundary | now >= deadline is expired; equality is not timely |

Only an active attempt with T_accept < D_try can be accepted, and only while the
overall budget remains, current worker membership/generation is still valid, and
the caller/utterance/allocator is not cancelled or closing. A timely response from
an already abandoned attempt can never revive it. The parent is allowed to
resume after D_try if the child validated acceptance before D_try and all other
handoff conditions still hold. This explicitly revises the previous parent-resume
interpretation of the 100 ms allowance; it does not extend D_total.

Deadlines are logical validity boundaries, not hard real-time guarantees that a
Python callback will execute at that exact instant.

## 3. Implementation design

Keep the existing gateway/worker topology, two-coroutine allocation pattern,
atomic worker reservation, stateful stream ownership, and asynchronous cleanup.
Implement both correctness changes together in one narrow slice.

### 3.1 One allocation budget

- Add a small pure, typed `AllocationBudget` value in the gateway domain
  (suggested file `domain/allocation_budget.py`): fixed overall deadline, injected
  clock, remaining-time/expiry checks and derivation of an attempt cutoff. No
  asyncio, gRPC, registry or worker dependencies in this value.
- Construct the budget once in `UtteranceFlow` at its existing creation/start-time
  boundary. Thread an injectable allocation clock through
  `SpeechPipelineFactory -> SpeechPipeline -> UtteranceManager -> UtteranceFlow`.
  Production uses `perf_counter`; deterministic tests use a controlled clock.
- Prefer passing the budget through the in-process `UtteranceAllocator` port
  instead of an untyped absolute deadline float (update every implementation,
  caller and fake together). Keep `AcceptedUtterance` and the worker transport
  port/wire schema unchanged. The allocator may cap an externally supplied budget
  at the configured overall maximum, but never extend it.
- Keep the existing `monotonic` clock for discovery/status freshness, audio
  inactivity, finalization, lifetime and unrelated timers. Do not globally patch
  `loop.time()`, change OS timer settings, or subtract an allocation deadline
  from a timestamp using a different clock.

### 3.2 Fix issue 1 - timer is a wake-up, not the deadline

In `WorkerAllocator._allocate`, derive the fixed attempt deadline before creating
the attempt task. While its result is pending:

1. Recompute remaining time from the authoritative allocation clock.
2. Await the same task with a relative wait duration derived from that remainder.
3. On wake, inspect completed-task state and the stored result timestamp. If
   incomplete and remaining time is positive, wait again for the same attempt
   against the unchanged absolute cutoff. Do not cancel, invalidate or retry
   solely because the timer woke early.
4. If the task is still incomplete and its deadline has expired, synchronously
   mark the attempt abandoned, then cancel its RPC/task. If an acceptance was
   already completed, apply the separate validation and handoff rules below.

Avoid a tight loop for sub-resolution positive remainders: make the wait
completion-driven and rearm/yield with a bounded scheduler-compatible delay,
including the ability to wake immediately when the task completes. This may
delay observing an expiry slightly but must never extend the acceptance cutoff
or overall budget. Convert remaining durations to the event loop's relative
timer API; do not pass a `perf_counter` absolute value to `loop.call_at` or
`asyncio.timeout_at`.

Preserve the current pre-audio retry cap, distinct-worker selection and existing
error/status policy for true failures. Recheck the overall budget before each
retry; there is no new 100/200 ms allowance. A task that starts only after its
cutoff must not open a new allocation RPC.

### 3.3 Fix issue 2 - capture acceptance in the child

- Add a policy timestamp (e.g. `accepted_at`) to the existing attempt owner;
  it is unset until the correct `UtteranceAccepted` is validated by
  `WorkerAllocator._attempt`. Store it immediately at validation before the
  successful task return, independent of optional tracing and done callbacks.
- Parent evaluates the timestamp against the fixed attempt deadline, then checks
  the current overall budget and existing ownership/shutdown/membership guards.
  Do not use parent wake time as the per-attempt acceptance timestamp.
- Accept only once; transfer the same RPC and positioned response iterator.
  Do not start a second reader, forward before handoff, or use a late accepted
  result after the owner has been abandoned.
- If a response and timeout race, a completed timely validation can win only
  when the attempt is still live and the overall budget is unexpired. Once the
  incomplete owner is marked abandoned or the flow is terminal, cancellation
  wins irreversibly. Retire jobs only at actual task exit; preserve idempotent
  RPC cancellation and exactly-once worker reservation release.

### 3.4 Fix every existing allocation-expiry path

Both the allocator and the outer flow/manager currently enforce allocation age.
The following are part of the same slice, not separate performance work:

| Component | Required change |
| --- | --- |
| `UtteranceFlow._run` | Pass the one budget to the allocator. Final handoff checks the same budget before `model.accept()`/audio writer creation. Replace the independent unchecked `asyncio.timeout(remaining)` allocation wrapper only after preserving bounded behavior. |
| `UtteranceManager._deadlines`, `check_deadlines`, `_watch` | Read allocation expiry from the flow's budget, not `flow.started_at + allocation_timeout_ms` on the old clock. Compare *remaining durations*, not absolute timestamps from separate clocks. Keep nonallocation deadlines on their existing clock. Recheck on wake and fail/cancel once when genuinely expired. |
| `WorkerAllocator` | Enforce bounded waits and expiry with the budget at every attempt/retry/return boundary; stop on external cancellation or shutdown. |

Preferred ownership: the existing session watchdog is the outer overall-expiry
guard, including a stalled alternate allocator, and the real allocator owns its
attempt waits. Remove the redundant unchecked flow timeout only once the manager
guard and final handoff are covered by tests, including a never-returning fake
and a cancellation-resistant fake. If an independent outer flow guard is needed
for a verified caller, it must use a checked timer with the same budget and
preserve external cancellation, not introduce another unchecked timeout. The
watchdog should sleep until a state change or the smallest remaining duration
and must not busy-poll. Logical failure can be reported before physical cleanup;
noncooperative native/transport work remains owned until actual retirement.

### 3.5 Intended request flow

```mermaid
flowchart TD
    U[Utterance created: fixed overall budget] --> A[Allocator selects worker]
    A --> T[Create attempt with fixed cutoff]
    T --> C[Child sends request and validates acceptance]
    C --> R[Capture accepted_at on allocation clock]
    T --> W[Parent waits for completion or timer]
    R --> W
    W --> D{Task completed?}
    D -->|No| E{Deadline expired?}
    E -->|No| W
    E -->|Yes| X[Abandon and cancel]
    D -->|Yes| V{Timely validation and live owner?}
    V -->|No| X
    V -->|Yes| O{Overall budget and membership valid?}
    O -->|No| X
    O -->|Yes| H[Transfer existing RPC and response iterator]
    H --> F[Flow rechecks overall budget and session state]
    F -->|Valid| P[Start ordered audio forwarding]
    F -->|Expired or terminal| X
    M[Session watchdog: same overall budget] -.->|True expiry or cancellation| X
```

## 4. Explicit non-goals

- No deadline value increases; 100 ms and 200 ms remain configurable defaults.
- No changes to round robin, status invalidation policy, local in-flight placement
  hints, retry thresholds/count, backpressure, worker count or slot capacity.
  These remain subsequent separately reviewed work.
- No changes to chunking, VAD frame/state/scheduling, native ASR execution, buffer
  limits, models, worker code, protobuf messages or gRPC streaming lifetime.
- A 100 ms whole-RPC gRPC deadline would terminate healthy recognition streams;
  the application-level acceptance phase stays separate from the stream lifetime.
- No new native threads, priority scheduler, broker, per-chunk ACKs, post-audio
  retries, or new infrastructure. Do not hide gateway or worker scheduling stalls
  by making a deadline permissive.

## 5. Files and implementation order

| Step | Expected code boundary |
| --- | --- |
| 1 | New pure `domain/allocation_budget.py`; `ports/allocation.py`; audit all port callers and fakes |
| 2 | `application/worker_allocator.py` (fixed cutoff, checked wait, validation timestamp, cleanup) |
| 3 | `application/utterance_flow.py`, `application/utterance_manager.py`, `application/speech_pipeline.py` and composition in `runtime.py` as needed (one budget, outer guard and flow handoff) |
| 4 | Existing allocation diagnostic records and formatter only as needed to expose the new policy fields; no per-frame records |
| 5 | Focused deterministic tests, existing gateway/worker regressions, real native/etcd workload verification, then record results |

Paths above are relative to `services/gateway/src/asr_gateway/` except test
files. Naming and minimal internal wiring may be adjusted during implementation;
the observable deadline/ownership rules are the contract.

## 6. Test matrix and exit criteria

Use an injected fake allocation clock and controlled wait/completion gates to
prove exact ordering; do not rely on real sleep durations or Windows timing
granularity for boundary assertions. Where waits are simulated, explicitly
advance the fake clock (a frozen fake clock with a real timer cannot prove
expiry). Supplement with actual async and loopback gRPC cancellation tests.

| Deterministic case (ms relative to first attempt unless stated) | Expected result |
| --- | --- |
| Timer wakes at 85, no response; acceptance validated at 95 | No cancellation or retry on early wake; accept |
| Repeated early wakes, no response until 100 | No busy-poll or reset; expire at actual cutoff when observed |
| Validation at 80, parent at 90 | Accept |
| Validation at 80, parent at 145, total deadline 200 | Accept if live/current |
| Validation at 105 or exactly 100 | Reject, even if parent resumes before 200 |
| Validation at 80, parent at 200 or 227 | Reject; overall deadline expired |
| Second attempt scheduled at 130 with overall cutoff 200 | Only 70 ms remains; no fresh budget |
| Attempt coroutine starts after its deadline | No RPC opened |
| Timeout and completion become ready together | Apply recorded validation timestamp and live-owner rule, not callback ordering alone |
| Abandon/cancel then late acceptance (including timely timestamp from stale owner) | Cancel/ignore; no audio forwarded and no resurrection |
| Worker removed/replaced or allocator closes after child completion | No handoff |
| Client disconnect or session cancellation during wait | Cancellation propagates; no retry or duplicate terminal outcome |
| Manager timer wakes early; allocation clock still has budget | No premature outer cancellation |
| Manager overall cutoff with never-completing/cancellation-resistant allocator | One logical deadline failure; cancellation and eventual owned cleanup; no forwarding |
| Old general clock and allocation clock have unrelated epochs | Correct allocation versus inactivity/finalization/lifetime behavior |
| Diagnostics disabled | Same deadline decisions and acceptance timestamp capture |
| Accepted then audio/Finish; abandoned native work returns late | Existing order, exactly-once release, no leaked channels/jobs/PCM or worker slots |

Extend `tests/test_gateway_worker_allocator.py`, `tests/test_gateway_utterances.py`,
`tests/test_gateway_worker_flow.py`, `tests/test_allocation_diagnostics.py` and
`tests/test_gateway_scheduler_integration.py`. Update `gateway_utterance_fakes.py`
and `gateway_worker_fixture.py` for the budget port; audit other call sites.
Run Ruff, mypy, focused unit/loopback regressions and the existing native/real-etcd
regressions with the prescribed model paths and `ASR_TEST_ETCD_ENDPOINT`.
Record actual pass/fail/skip evidence; do not claim a native test run when only
fakes have been exercised.

**Correctness exit:** zero premature timeout decisions with positive policy
budget, no rejected timely validation solely due to parent scheduling if handoff
is still valid, no acceptance at/after its cutoff, no handoff at/after the overall
deadline, no late-owner resurrection, no resource leaks or protocol regression.
These conditions apply with diagnostics off and on. End-to-end success can still
be below 32/32 because actual delays and worker overload are independent issues.

## 7. Verification against the original 32-client workload

After deterministic and regression checks pass, run one controlled PowerShell
batch (manual by owner) with baseline diagnostics off and allocation-only on,
matching December 27 A/B. Add combined VAD/loop diagnostics only if specifically
needed to explain a remaining bottleneck; don't repeat the broad diagnostic
suite by default.

```powershell
$batch = "outputs/gateway/allocation-deadline-fix-$(Get-Date -Format yyyyMMdd-HHmmss)"
$experiments = @(
    @{ Name = "A-deadline-fix-off"; Flags = @() },
    @{ Name = "B-deadline-fix-allocation"; Flags = @("--allocation-diagnostics") }
)
foreach ($experiment in $experiments) {
    $run = Join-Path $batch $experiment.Name
    $flags = $experiment.Flags
    & .\.venv\Scripts\python.exe tests/run_gateway_benchmark_diagnostic.py `
        --etcd-bin C:\workspace\asr-etcd-3.5.21\etcd.exe `
        --model-dir models/sherpa-onnx-streaming-zipformer-en-2023-06-26 `
        --model-profile zipformer-en-2023-06-26 `
        --vad-model models/silero-vad-v5.1.2/silero_vad.onnx `
        --output-directory $run `
        --profiles default `
        --gateway-vad-threads 4 `
        --workers 2 `
        --worker-capacity 16 `
        --transport gateway `
        --concurrency 32 `
        --scenarios burst,soak `
        --soak-seconds 60 `
        --warmup 1 `
        --speech-start 0.38 `
        --speech-end 6.15 `
        --gateway-client-chunk-samples 512 `
        --gateway-worker-packet-max-samples 512 `
        @flags
    Write-Host "$($experiment.Name) exit: $LASTEXITCODE"
}
Write-Host "Results saved to: $batch"
```

Use the normal project terminal from the repo root. Nonzero benchmark exit can
mean failed utterances; preserve all reports/logs and inspect cleanup even on
failure. Compare against the prior A/B only with matching workload/settings.

Record:

- Original attempt allowance, policy clock identifier, attempt/overall cutoffs,
  accepted-at if validated, remaining time at each final decision, early-wake
  count, and structured decision reason with existing utterance/attempt/worker
  IDs. Use allocation-specific fields when diagnostics are enabled; no
  high-cardinality metric labels or per-audio logging.
- Separate actual late/missing acceptance, overall expiry, abandonment and
  membership/cancellation outcomes. Missing milestones are censored, not zero.
- Successful/failed attempts, retries, full sessions and all final utterances
  (not just finals from fully successful sessions), stage latency percentiles
  with counts, VAD throughput, CPU/RSS, worker pending audio, and cleanup.
- Verify no truncation, compare representative timelines against the decision
  rules, and report instrumentation overhead and variability. One run per
  configuration cannot establish causal throughput improvement.

**Debugging exercise:** follow one `allocation_gateway_attempt` by utterance ID,
attempt ID and worker instance across gateway/worker logs. Compare the child
validation timestamp to the fixed attempt cutoff, then parent decision/handoff
to the overall cutoff. A timed-out incomplete attempt must have no positive
remaining budget at expiration; a completed timely child with a live owner and
remaining overall time must not be rejected solely because its parent woke late.
Verify `allocation_worker_released` and retired/idle counters for failures.
Use a fake-clock test for breakpoints, because pausing a live debugger changes
real deadline timings.

## 8. References and next gate

- [Python asyncio event loop: scheduling delayed callbacks](https://docs.python.org/3/library/asyncio-eventloop.html#scheduling-delayed-callbacks)
  and [Python 3.11 asyncio tasks and waiting primitives](https://docs.python.org/3.11/library/asyncio-task.html):
  timer callbacks can run early; waits and cancellation have distinct semantics.
- [gRPC deadlines](https://grpc.io/docs/guides/deadlines/) and
  [cancellation](https://grpc.io/docs/guides/cancellation/): propagate remaining
  budgets, cancel obsolete work; a whole-stream deadline is not the same as our
  acceptance phase.
- [Envoy timeout architecture](https://www.envoyproxy.io/docs/envoy/latest/faq/configuration/timeouts.html)
  and [gRPC Java Deadline](https://grpc.github.io/grpc-java/javadoc/io/grpc/Deadline.html):
  per-attempt versus enclosing budgets, consistent clocks and explicit expiry.
  These are design precedents, not claims that those projects implement our
  particular ASR stateful handshake or child/parent acceptance semantics.

The correctness fix and matched comparison are recorded below. Remaining worker
eligibility/retry amplification, gateway VAD/response-path scheduling and worker
pending-audio throughput remain P0 in the deferred scaling roadmap, with separate
designs and approvals. The broader 32-client stability gate remains unmet.

## 9. Implementation and verification record

- Implemented the pure immutable `AllocationBudget`, with production
  `perf_counter` and injected test clocks. The flow constructs the budget before
  scheduling; the real allocator uses it for attempt cutoffs and checks the
  validation timestamp recorded by the child. The manager uses the same budget
  for allocation expiry and compares remaining durations with other deadlines.
  The flow's independent unchecked allocation timeout was removed; the manager
  owns overall cancellation, including stalled alternate allocators. The flow
  independently checks ownership and expiry before activating audio forwarding.
- A rearmed relative timer is padded by one monotonic clock resolution after an
  early wake, without changing the hard validation or handoff cutoffs. This
  bounds timer spinning at the cost of potentially later timeout observation;
  completed tasks can wake immediately. Unrelated clocks and timeout settings
  are unchanged. The internal allocator port and scheduler probe/fakes use the
  budget; no protobuf, worker, VAD or configuration-default changes.
- The allocation-only trace adds `overall_deadline`, `attempt_deadline`,
  `policy_accepted_at`, `policy_decision_at`, `attempt_remaining_ms`,
  `overall_remaining_ms`, and `early_wakes`. These policy times are local
  monotonic seconds, distinct from the existing observational `times_ns`.
  The flow trace records its overall cutoff and decision timestamp. For a
  pending-attempt timeout (`worker acceptance timed out`), expect
  `attempt_remaining_ms <= 0`; a failed first attempt may legitimately leave
  positive overall remaining time. Do not classify every DEADLINE_EXCEEDED
  status (including an independently returned worker error) as an early timer.

| Verification | Result |
| --- | --- |
| Final fake-clock allocator and utterance-manager tests | 48 passed in 6.46 s; early timer wake, exact boundaries, delayed parent, retry/ownership, watchdog, cancellation-resistant allocator, late handoff and cleanup |
| Initial focused allocator/flow/diagnostic/scheduler suite | 59 passed, 2 diagnostic loopback tests timed out (100 ms fixture under unittest debug scheduling) |
| Focused allocator/manager/diagnostic re-run | 50 passed in 8.58 s after aligning diagnostic loopback **test-only** margins to 500/2,000 ms, as in the existing scheduler integration fixture; the exact 100/200 ms policy remains covered by fake-clock tests and production settings are unchanged |
| Additional deterministic watchdog early-timer injection | 1 passed in 0.91 s (included in the final 48) |
| Ruff format/lint and changed-module mypy | Passed (7 typed serving/probe modules); full gateway mypy reports an existing unrelated return-type error in `loop_diagnostics.py:80` |
| Full suite with local isolated real etcd and both native model paths | Interrupted by execution security review: unapproved outbound telemetry to `dc.services.visualstudio.com`; no verified final result |
| Broader loopback gateway regression | Also interrupted by the same security review; no verified final result |
| Post-fix 32-client diagnostics-off/allocation-only comparison | [Owner-run December 28 comparison](../outputs/gateway/allocation-deadline-fix-20261228-232321/): off 23/32 burst, 0/32 soak; allocation-only 4/32 burst, 0/32 soak. 24 early wakes rearmed, zero premature decisions among 80 pending-attempt timeout records, 2 timely validated handoffs succeeded despite late parent resumption. Workload gate unmet; no isolated causal performance claim. |

The test-only timing adjustment is not a performance result or a runtime
deadline relaxation. The controlled comparison is recorded, but complete regression and 32-client acceptance are
not yet established. Scaling work remains deferred while single-client latency is investigated. Do not bypass the telemetry restriction; investigate and
obtain authorization before any test run requiring that connection. No further
optimization has been implemented.
