# ADR 0004: Allocation deadline correctness before scheduling optimization

- Date: 2026-12-28
- Status: implemented; focused correctness verified; matched 32-client comparison recorded, sustained-load acceptance unmet; full regression unverified; scaling follow-on deferred to the single-client latency priority
- Scope: gateway allocation deadline decisions and ownership handoff
- Refines the implementation order in [ADR 0003](0003-measurement-led-scaling-optimization.md).

## Context

The December 27 32-client diagnostic suite identified 24 premature timeout decisions with positive time remaining on the allocator's clock, and delayed parent resumption after validated acceptance. Native stream creation was comparatively short in the observed allocation-only run. The [implementation plan](../ALLOCATION_DEADLINE_IMPLEMENTATION_PLAN.md) records the measurements and their limitations. The current flow and session watchdog also enforce allocation expiry independently. Real scheduling delay, worker overload and status invalidation remain separate problems.

## Decision

Fix deadline correctness before changing VAD dispatch or placement. Use one fixed, high-resolution monotonic allocation budget per utterance, started at flow creation. Keep the 100 ms acceptance and 200 ms overall timeout defaults and existing retry limit. Treat a timed wait as a wake-up: check actual remaining time before abandoning a pending attempt. Capture successful validation time in the child, independently of diagnostics and parent resumption. A validated response can cross its attempt deadline only if validation was timely, the attempt is still owned, the overall deadline has not expired, and the existing membership and cancellation guards pass. At or after the overall deadline, reject handoff. Never revive an abandoned attempt. Align the flow and watchdog with the same overall budget, preserving existing nonallocation clocks and idempotent cleanup.

## Consequences

No wire, worker, capacity, VAD, packetization, selection or retry-policy change is required. This changes the correctness interpretation of the acceptance allowance, not its configured value. It cannot guarantee scheduling or transport progress; genuinely late responses must still fail. Deterministic boundary/ownership tests and a matched 32-client diagnostics-off/allocation-only comparison must precede additional optimization. See the [implementation and verification plan](../ALLOCATION_DEADLINE_IMPLEMENTATION_PLAN.md) for the exact next slice. Neither sustained 32-client stability nor any higher capacity is claimed. Documentation does not authorize serving-code edits or automatic commits.
