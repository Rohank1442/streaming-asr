"""Place a turn using local eligibility, bounded attempts and acceptance deadlines.

All retries occur before this allocator returns; it never writes audio. A
successful handoff transfers the same accepted response iterator to G5, which
keeps that worker fixed. Abandoned attempts are cancelled and their late output
cannot authorize forwarding. Cleanup tasks remain bounded until they exit.
"""

import asyncio
import logging
import math
from asyncio import wait
from dataclasses import dataclass, field
from functools import partial
from time import get_clock_info, monotonic, perf_counter
from uuid import uuid4

from asr_contracts.allocation_diagnostics import AllocationTrace, current_allocation

from asr_gateway.application.worker_directory import WorkerDirectory
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.allocation_budget import AllocationBudget
from asr_gateway.domain.errors import WorkerFailure
from asr_gateway.domain.session import AudioFormat
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_gateway.metrics import GatewayMetrics
from asr_gateway.ports.allocation import AcceptedUtterance
from asr_gateway.ports.worker_client import UtteranceCall, WorkerClient
from asr_gateway.profiling import LatencyProfiler

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class _Attempt:
    endpoint: WorkerEndpoint
    identity: str
    budget: AllocationBudget
    deadline: float
    started_at: float = field(default_factory=perf_counter, init=False)
    accepted_at: float | None = None
    early_wakes: int = 0
    call: UtteranceCall | None = None
    task: asyncio.Task[AcceptedUtterance] | None = None
    abandoned: bool = False
    cancelled: bool = False
    trace: AllocationTrace | None = None

    # Cancel the known RPC exactly once; a late-returned call is cancelled by its owner too.
    def cancel_call(self) -> None:
        if self.call is not None and not self.cancelled:
            self.cancelled = True
            self.call.cancel()

    # Mark stale before cancellation, so a cancellation-resistant coroutine cannot hand off output.
    def abandon(self) -> None:
        self.abandoned = True
        self.cancel_call()
        if self.task is not None and not self.task.done():
            self.task.cancel()


class WorkerAllocator:
    # One allocator/process shares round robin and a finite budget for active/abandoned jobs.
    def __init__(
        self,
        directory: WorkerDirectory,
        client: WorkerClient,
        settings: GatewaySettings,
        *,
        metrics: GatewayMetrics | None = None,
        profiler: LatencyProfiler | None = None,
    ) -> None:
        self.directory, self.client, self.settings = directory, client, settings
        self.metrics = metrics
        self.profiler = profiler if profiler is not None else LatencyProfiler()
        self._jobs: set[_Attempt] = set()
        self._closing: asyncio.Task[None] | None = None

    # Report cleanup ownership separately from remotely accepted utterances owned by G5.
    @property
    def pending_jobs(self) -> int:
        return len(self._jobs)

    # Use at most three distinct instances under one deadline, returning only after acceptance.
    async def allocate(
        self,
        utterance_id: str,
        audio_format: AudioFormat,
        *,
        budget: AllocationBudget,
        rpc_timeout_seconds: float,
    ) -> AcceptedUtterance:
        started = monotonic()
        self.profiler.entry("WorkerAllocator", "allocate", utterance_id=utterance_id)
        observed_start = perf_counter()
        try:
            return await self._allocate(
                utterance_id,
                audio_format,
                budget=budget,
                rpc_timeout_seconds=rpc_timeout_seconds,
            )
        except (WorkerFailure, asyncio.CancelledError) as exc:
            logger.info(
                "worker allocation ended without handoff",
                extra={
                    "event": "worker_allocation_no_handoff",
                    "utterance_id": utterance_id,
                    "error_code": exc.code if isinstance(exc, WorkerFailure) else "CANCELLED",
                    "reason": str(exc),
                    "allocation_elapsed_ms": (perf_counter() - observed_start) * 1000,
                    "allocation_jobs": self.pending_jobs,
                    "eligible_workers": len(self.directory.eligible()),
                },
            )
            raise
        finally:
            if self.metrics is not None:
                self.metrics.observe("allocation_seconds", monotonic() - started)

    # Keep placement policy independent of its latency recording and never write audio here.
    async def _allocate(
        self,
        utterance_id: str,
        audio_format: AudioFormat,
        *,
        budget: AllocationBudget,
        rpc_timeout_seconds: float,
    ) -> AcceptedUtterance:
        if not math.isfinite(rpc_timeout_seconds) or rpc_timeout_seconds <= 0:
            raise ValueError("whole RPC timeout must be finite and positive")
        # Retain the configured maximum for direct callers without extending a flow budget.
        cutoff = budget.attempt_deadline(self.settings.allocation_timeout_ms / 1000)
        if cutoff < budget.deadline:
            budget = AllocationBudget(cutoff, budget.clock)
        tried: set[str] = set()
        last_error: WorkerFailure | None = None
        for index in range(self.settings.max_allocation_retries + 1):
            if self._closing is not None:
                raise WorkerFailure("UNAVAILABLE", "worker allocator is shutting down")
            remaining = budget.remaining()
            if remaining <= 0:
                raise WorkerFailure(
                    "DEADLINE_EXCEEDED", "worker allocation budget expired", retryable=True
                )
            selected_ns = self.profiler.now()
            if self.profiler.enabled:
                self.profiler.record(
                    "worker_selection_started",
                    at_ns=selected_ns,
                    utterance_id=utterance_id,
                    attempt_number=index,
                )
            endpoint = self.directory.select(tried)
            if self.profiler.enabled:
                self.profiler.record(
                    "worker_selection_completed",
                    stage="selection",
                    started_ns=selected_ns,
                    utterance_id=utterance_id,
                    attempt_number=index,
                    worker_instance_id=endpoint.instance_id if endpoint is not None else None,
                )
            if endpoint is None:
                if last_error is not None:
                    raise last_error
                raise WorkerFailure(
                    "UNAVAILABLE", "no eligible worker in synchronized discovery", retryable=True
                )
            generation = self.directory.generation(endpoint)
            assert generation is not None
            tried.add(endpoint.instance_id)
            if len(self._jobs) >= self.settings.max_allocation_jobs:
                raise WorkerFailure(
                    "RESOURCE_EXHAUSTED", "worker allocation job limit reached", retryable=True
                )
            attempt = _Attempt(
                endpoint,
                uuid4().hex,
                budget,
                budget.attempt_deadline(self.settings.acceptance_timeout_ms / 1000),
            )
            trace = attempt.trace
            if self.settings.allocation_diagnostics:
                trace = attempt.trace = AllocationTrace(
                    utterance_id, endpoint.instance_id, attempt.identity
                )
                trace.details.update(
                    attempt_number=index + 1,
                    allocation_remaining_ms=remaining * 1000,
                    allocation_jobs=len(self._jobs),
                    policy_clock="allocation_monotonic_seconds",
                    overall_deadline=budget.deadline,
                    attempt_deadline=attempt.deadline,
                )
                trace.mark("task_scheduled")
            self._jobs.add(attempt)
            attempt.task = asyncio.create_task(
                self._attempt(attempt, utterance_id, audio_format, rpc_timeout_seconds),
                name="gateway-worker-allocation",
            )
            attempt.task.add_done_callback(partial(self._done, attempt))
            self._log("worker_allocation_attempt", attempt, utterance_id, index, remaining)
            handoff = False
            outcome = "cancelled"
            reason = ""
            try:
                allowance = max(0, attempt.deadline - budget.clock())
                if trace is not None:
                    trace.mark("wait_started")
                    trace.details["wait_allowance_ms"] = allowance * 1000
                await self._wait_for_attempt(attempt)
                if trace is not None:
                    trace.mark("wait_resumed")
                    trace.details["task_done_at_wait_resume"] = attempt.task.done()
                    trace.details["remaining_at_wait_resume_ms"] = (
                        attempt.deadline - budget.clock()
                    ) * 1000
                if self._closing is not None or attempt.abandoned:
                    raise WorkerFailure("UNAVAILABLE", "worker allocator is shutting down")
                if not attempt.task.done():
                    raise WorkerFailure(
                        "DEADLINE_EXCEEDED", "worker acceptance timed out", retryable=True
                    )
                accepted = attempt.task.result()
                if attempt.accepted_at is None or attempt.accepted_at >= attempt.deadline:
                    raise WorkerFailure(
                        "DEADLINE_EXCEEDED",
                        "worker acceptance validated after attempt deadline",
                        retryable=True,
                    )
                if not self.directory.is_current(endpoint, generation):
                    raise WorkerFailure(
                        "UNAVAILABLE", "worker membership changed during allocation", retryable=True
                    )
                decision_at = budget.clock()
                if decision_at >= budget.deadline:
                    raise WorkerFailure(
                        "DEADLINE_EXCEEDED", "worker allocation budget expired", retryable=True
                    )
                handoff = True
                outcome = "accepted"
                if trace is not None:
                    self._mark_decision(attempt, trace, at=decision_at)
                self._log(
                    "worker_allocation_accepted",
                    attempt,
                    utterance_id,
                    index,
                    budget.remaining(),
                )
                return accepted
            except WorkerFailure as exc:
                outcome, reason = exc.code, str(exc)
                if trace is not None:
                    self._mark_decision(attempt, trace)
                last_error = exc
                self._log(
                    "worker_allocation_failed",
                    attempt,
                    utterance_id,
                    index,
                    budget.remaining(),
                    error_code=exc.code,
                    reason=str(exc),
                )
                self.directory.invalidate(endpoint)
                if not exc.retryable:
                    raise
            except asyncio.CancelledError:
                if trace is not None:
                    self._mark_decision(attempt, trace)
                raise
            except BaseException as exc:
                outcome, reason = type(exc).__name__, str(exc)
                if trace is not None:
                    self._mark_decision(attempt, trace)
                raise
            finally:
                if not handoff:
                    attempt.abandon()
                if trace is not None:
                    if "decision" not in trace.times:
                        self._mark_decision(attempt, trace)
                    trace.mark("handoff" if handoff else "abandon_returned")
                    trace.emit(logger, "allocation_gateway_attempt", outcome=outcome, reason=reason)
        assert last_error is not None
        raise last_error

    # An asyncio timer is only a wake-up. Re-arm the same task if the policy clock
    # still has time. On an early wake, pad the relative timer by one loop-clock
    # resolution to avoid spinning; task completion can still wake it immediately.
    async def _wait_for_attempt(self, owner: _Attempt) -> None:
        task = owner.task
        assert task is not None
        while not task.done():
            remaining = owner.deadline - owner.budget.clock()
            if remaining <= 0:
                return
            delay = remaining
            if owner.early_wakes:
                delay += get_clock_info("monotonic").resolution
            await wait((task,), timeout=delay)
            if not task.done() and owner.budget.clock() < owner.deadline:
                owner.early_wakes += 1

    # Record the decision boundary itself, before logging, invalidation or cleanup.
    @staticmethod
    def _mark_decision(owner: _Attempt, trace: AllocationTrace, *, at: float | None = None) -> None:
        now = owner.budget.clock() if at is None else at
        trace.details.update(
            policy_accepted_at=owner.accepted_at,
            early_wakes=owner.early_wakes,
            policy_decision_at=now,
            overall_remaining_ms=(owner.budget.deadline - now) * 1000,
            attempt_remaining_ms=(owner.deadline - now) * 1000,
        )
        trace.mark("decision")

    # Stop new placements and join cancelled attempt owners before clients/channels close.
    async def aclose(self) -> None:
        if self._closing is None:
            self._closing = asyncio.create_task(self._close(), name="worker-allocator-close")
            self._closing.add_done_callback(self._observe_close)
        await asyncio.shield(self._closing)

    # Consume acceptance once and preserve the iterator; never forward audio in an attempt.
    async def _attempt(
        self,
        owner: _Attempt,
        utterance_id: str,
        audio_format: AudioFormat,
        rpc_timeout_seconds: float,
    ) -> AcceptedUtterance:
        trace = owner.trace
        token = current_allocation.set(trace) if trace is not None else None
        if trace is not None:
            trace.mark("task_started")
        try:
            if owner.abandoned or self._closing is not None:
                raise WorkerFailure("UNAVAILABLE", "worker allocation owner no longer active")
            if owner.budget.clock() >= owner.deadline:
                raise WorkerFailure(
                    "DEADLINE_EXCEEDED", "worker attempt expired before RPC open", retryable=True
                )
            owner.call = await self.client.allocate(
                owner.endpoint, utterance_id, audio_format, rpc_timeout_seconds
            )
            if owner.abandoned:
                raise WorkerFailure("CANCELLED", "abandoned allocation returned late")
            events = owner.call.events()
            try:
                event = await anext(events)
            except StopAsyncIteration:
                raise WorkerFailure("INTERNAL", "worker ended before acceptance") from None
            if owner.abandoned or event.utterance_id != utterance_id or event.kind != "accepted":
                raise WorkerFailure("INTERNAL", "worker returned invalid acceptance")
            # This policy timestamp is independent of both diagnostics and parent wake time.
            owner.accepted_at = owner.budget.clock()
            if trace is not None:
                trace.mark("acceptance_validated")
            return AcceptedUtterance(
                utterance_id, owner.identity, owner.endpoint, owner.call, events
            )
        except BaseException:
            owner.cancel_call()
            raise
        finally:
            if trace is not None:
                trace.mark("task_exited")
            if token is not None:
                current_allocation.reset(token)

    # Reclaim a job only at real task exit and observe any abandoned coroutine's error.
    def _done(self, owner: _Attempt, task: asyncio.Task[AcceptedUtterance]) -> None:
        self._jobs.discard(owner)
        if not task.cancelled():
            task.exception()
        if owner.abandoned:
            owner.cancel_call()
            if owner.trace is not None:
                owner.trace.mark("retired")
                owner.trace.emit(logger, "allocation_gateway_retired")
            if self.metrics is not None:
                self.metrics.inc("allocation_attempts", "retired")
            logger.debug(
                "abandoned allocation owner retired",
                extra={
                    "event": "worker_allocation_retired",
                    "attempt_id": owner.identity,
                    "worker_instance_id": owner.endpoint.instance_id,
                },
            )

    # Shutdown waits for bounded late-cleanup owners; it cannot terminate noncooperative code.
    async def _close(self) -> None:
        owners = tuple(self._jobs)
        for owner in owners:
            owner.abandon()
        await asyncio.gather(
            *(owner.task for owner in owners if owner.task is not None), return_exceptions=True
        )

    # Retrieve shared shutdown errors even when the original close waiter was cancelled.
    @staticmethod
    def _observe_close(task: asyncio.Task[None]) -> None:
        if not task.cancelled():
            task.exception()

    # Trace placement without logging PCM, transcript text or high-cardinality metric labels.
    def _log(
        self,
        event: str,
        owner: _Attempt,
        utterance_id: str,
        index: int,
        remaining: float,
        **fields: str,
    ) -> None:
        if self.metrics is not None:
            if event == "worker_allocation_failed":
                outcome = (
                    "timeout" if fields.get("error_code") == "DEADLINE_EXCEEDED" else "rejected"
                )
            else:
                outcome = "started" if event == "worker_allocation_attempt" else "accepted"
            self.metrics.inc("allocation_attempts", outcome)
        logger.info(
            event.replace("_", " "),
            extra={
                "event": event,
                "utterance_id": utterance_id,
                "attempt_id": owner.identity,
                "worker_instance_id": owner.endpoint.instance_id,
                "attempt_number": index + 1,
                "allocation_remaining_ms": max(0, remaining * 1000),
                "attempt_elapsed_ms": (perf_counter() - owner.started_at) * 1000,
                "audio_forwarded": False,
                **fields,
            },
        )
