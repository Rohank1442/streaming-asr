"""Check bounded placement retries, acceptance handoff and abandoned-owner cleanup."""

import asyncio
import unittest
from unittest.mock import patch

from asr_gateway.application.worker_allocator import WorkerAllocator
from asr_gateway.application.worker_directory import WorkerDirectory
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.allocation_budget import AllocationBudget
from asr_gateway.domain.errors import WorkerFailure
from asr_gateway.domain.session import AudioFormat
from asr_gateway.domain.worker_snapshot import WorkerEndpoint, WorkerSnapshot, WorkerState
from asr_gateway.ports.discovery import DiscoveryView
from gateway_scheduler_fakes import SchedulerClient
from gateway_utterance_fakes import FakeClock, eventually


class WorkerAllocatorTests(unittest.IsolatedAsyncioTestCase):
    # Share one fake-clock directory and transport fake across independent allocation requests.
    async def asyncSetUp(self) -> None:
        self.clock = FakeClock()
        self.settings = GatewaySettings()
        self.directory = WorkerDirectory(self.settings, self.clock, lambda endpoint: None)
        self.workers = [WorkerEndpoint(name, "localhost:50051") for name in "abcd"]
        self.directory.apply(DiscoveryView(tuple(self.workers), 10, True))
        self.refresh()
        self.client = SchedulerClient()
        self.allocator = WorkerAllocator(self.directory, self.client, self.settings)

    # Replenish reachable status after a controlled failure, without mutating remote counters.
    def refresh(self) -> None:
        for endpoint in self.directory.members:
            ticket = self.directory.begin_poll(endpoint)
            self.directory.complete_poll(
                ticket, WorkerSnapshot(endpoint, WorkerState.READY, 1, 0, 0)
            )

    # Prevent cancelled test gates from leaving background attempt owners alive.
    async def asyncTearDown(self) -> None:
        for gate in self.client.open_gates.values():
            gate.set()
        await self.allocator.aclose()
        for _, call, _ in self.client.calls:
            call.cancel()
        self.assertEqual(self.allocator.pending_jobs, 0)

    # Give acceptance a separate small budget from the whole utterance's RPC lifetime.
    async def allocate(self, deadline=1):
        return await self.allocator.allocate(
            "turn",
            AudioFormat(),
            budget=AllocationBudget(deadline, self.clock),
            rpc_timeout_seconds=62,
        )

    # Return only after acceptance, preserving its consumed iterator and local attempt identity.
    async def test_handoff_reuses_iterator_and_never_sends_audio(self) -> None:
        accepted = await self.allocate()
        self.assertEqual(accepted.endpoint, self.workers[0])
        self.assertTrue(accepted.attempt_id)
        self.assertEqual((accepted.call.writes, accepted.call.cancel_count), ([], 0))
        await accepted.call.send_audio(0, b"ab")
        await accepted.call.finish(1)
        self.assertEqual([event.kind async for event in accepted.events], ["final"])
        self.assertEqual(self.client.calls[0][2], 62)

    # Explicit pre-audio rejection tries another eligible process, never the same instance twice.
    async def test_reject_then_alternate_worker(self) -> None:
        self.client.failures[self.workers[0]].append(
            WorkerFailure("RESOURCE_EXHAUSTED", "full", retryable=True)
        )
        accepted = await self.allocate()
        self.assertEqual(accepted.endpoint, self.workers[1])
        self.assertEqual([entry[0] for entry in self.client.calls], self.workers[:2])
        self.assertEqual([entry[1].writes for entry in self.client.calls], [[], []])

    # Two retries means three total attempts even when a fourth worker is eligible.
    async def test_three_total_attempts(self) -> None:
        for endpoint in self.workers:
            self.client.failures[endpoint].append(
                WorkerFailure("UNAVAILABLE", "down", retryable=True)
            )
        with self.assertRaises(WorkerFailure):
            await self.allocate()
        self.assertEqual([entry[0] for entry in self.client.calls], self.workers[:3])

    # Invalid requests/native failures do not become blind allocation retries.
    async def test_nonretryable_failure(self) -> None:
        self.client.failures[self.workers[0]].append(WorkerFailure("INTERNAL", "failed"))
        with self.assertRaises(WorkerFailure) as error:
            await self.allocate()
        self.assertEqual((error.exception.code, len(self.client.calls)), ("INTERNAL", 1))

    # Caller deadlines cap the configured total budget, including late acceptance checks.
    async def test_total_budget_checked_after_acceptance(self) -> None:
        self.client.after_open = lambda endpoint: setattr(self.clock, "now", 0.201)
        with self.assertRaises(WorkerFailure) as error:
            await self.allocate()
        self.assertEqual((error.exception.code, len(self.client.calls)), ("DEADLINE_EXCEEDED", 1))
        self.assertEqual(self.client.calls[0][1].cancel_count, 1)

    # Exhausting the remaining budget before an attempt never opens an RPC.
    async def test_expired_budget(self) -> None:
        with self.assertRaises(WorkerFailure) as error:
            await self.allocate(deadline=0)
        self.assertEqual(error.exception.code, "DEADLINE_EXCEEDED")
        self.assertEqual(self.client.calls, [])

    # Registry uncertainty blocks new work and invalidates an in-progress acceptance.
    async def test_discovery_loss_during_acceptance(self) -> None:
        self.client.after_open = lambda endpoint: self.directory.uncertain("lost")
        with self.assertRaises(WorkerFailure):
            await self.allocate()
        self.assertEqual(self.client.calls[0][1].cancel_count, 1)
        self.assertEqual(len(self.client.calls), 1)

    # A timed-out opener may return late, but its call is cancelled once and cannot receive PCM.
    async def test_late_acceptance_is_owned_and_ignored(self) -> None:
        first = self.workers[0]
        gate = self.client.open_gates[first] = asyncio.Event()
        self.client.ignore_open_cancel.add(first)
        task = asyncio.create_task(self.allocate())
        await eventually(lambda: bool(self.client.calls))
        self.clock.now = 0.1
        accepted = await task
        self.assertEqual(accepted.endpoint, self.workers[1])
        self.assertEqual(self.allocator.pending_jobs, 1)
        abandoned = self.client.calls[0][1]
        gate.set()
        await eventually(lambda: self.allocator.pending_jobs == 0)
        self.assertEqual((abandoned.cancel_count, abandoned.writes), (1, []))

    # External task cancellation abandons allocation without turning it into an automatic retry.
    async def test_caller_cancellation(self) -> None:
        gate = self.client.open_gates[self.workers[0]] = asyncio.Event()
        task = asyncio.create_task(self.allocate())
        await eventually(lambda: bool(self.client.calls))
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        gate.set()
        await eventually(lambda: self.allocator.pending_jobs == 0)
        self.assertEqual(len(self.client.calls), 1)

    # A finite job cap includes cancellation-resistant abandoned attempts until they really exit.
    async def test_abandoned_jobs_count_toward_cap(self) -> None:
        await self.allocator.aclose()
        self.allocator = WorkerAllocator(
            self.directory, self.client, GatewaySettings(max_allocation_jobs=1)
        )
        gate = self.client.open_gates[self.workers[0]] = asyncio.Event()
        self.client.ignore_open_cancel.add(self.workers[0])
        task = asyncio.create_task(self.allocate())
        await eventually(lambda: bool(self.client.calls))
        self.clock.now = 0.1
        with self.assertRaises(WorkerFailure) as error:
            await task
        self.assertEqual(error.exception.code, "RESOURCE_EXHAUSTED")
        self.assertEqual(self.allocator.pending_jobs, 1)
        gate.set()
        await eventually(lambda: self.allocator.pending_jobs == 0)

    # After handoff, application write failure never re-enters the placement loop or replays audio.
    async def test_no_retry_after_audio_forwarding(self) -> None:
        accepted = await self.allocate()
        accepted.call.write_error = WorkerFailure("UNAVAILABLE", "lost", retryable=True)
        with self.assertRaises(WorkerFailure):
            await accepted.call.send_audio(0, b"ab")
        self.assertEqual(len(self.client.calls), 1)

    # Local RR advances across separate calls, not just retries within one call.
    async def test_round_robin_across_utterances(self) -> None:
        results = [await self.allocate() for _ in range(5)]
        self.assertEqual([result.endpoint for result in results], self.workers + self.workers[:1])

    # A response after 100 ms is stale even when the total 200 ms budget still has time.
    async def test_attempt_deadline_checked_after_acceptance(self) -> None:
        self.client.after_open = lambda endpoint: setattr(
            self.clock, "now", 0.101 if endpoint == self.workers[0] else self.clock.now
        )
        accepted = await self.allocate()
        self.assertEqual(accepted.endpoint, self.workers[1])
        self.assertEqual(self.client.calls[0][1].cancel_count, 1)

    # A timer can wake early; it must not cancel, invalidate or create another attempt.
    async def test_early_timer_wake_waits_for_same_attempt(self) -> None:
        first = self.workers[0]
        gate = self.client.open_gates[first] = asyncio.Event()
        seen = []

        async def wake(tasks, *, timeout):
            seen.append((tasks, timeout))
            if len(seen) == 1:
                await asyncio.sleep(0)
                self.clock.now = 0.085
                return set(), set(tasks)
            self.assertEqual(tasks, seen[0][0])
            self.assertEqual(len(self.client.calls), 1)
            self.assertEqual(self.client.calls[0][1].cancel_count, 0)
            self.clock.now = 0.095
            gate.set()
            return await asyncio.wait(tasks)

        with patch("asr_gateway.application.worker_allocator.wait", side_effect=wake):
            accepted = await self.allocate()
        self.assertEqual(accepted.endpoint, first)
        self.assertEqual(len(seen), 2)
        self.assertAlmostEqual(seen[0][1], 0.1)
        self.assertGreaterEqual(seen[1][1], 0.015 - 1e-9)

    # Simulate multiple premature timer wakes, with no acceptance before the cutoff.
    async def test_repeated_early_wakes_do_not_reset_deadline(self) -> None:
        self.directory.apply(DiscoveryView(self.workers[:1], 11, True))
        self.client.suppress_acceptance.add(self.workers[0])
        times = iter((0.085, 0.099, 0.1))
        seen = []

        async def wake(tasks, *, timeout):
            seen.append(tasks)
            await asyncio.sleep(0)
            self.clock.now = next(times)
            return set(), set(tasks)

        with patch("asr_gateway.application.worker_allocator.wait", side_effect=wake):
            with self.assertRaises(WorkerFailure) as error:
                await self.allocate()
        self.assertEqual(error.exception.code, "DEADLINE_EXCEEDED")
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(tasks == seen[0] for tasks in seen))
        self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(self.client.calls[0][1].cancel_count, 1)

    # Validation is timestamped by the child even without optional diagnostics.
    async def test_timely_validation_survives_parent_resumption_after_attempt_cutoff(self):
        self.client.after_open = lambda endpoint: setattr(self.clock, "now", 0.08)

        async def wake(tasks, *, timeout):
            await asyncio.wait(tasks)
            self.clock.now = 0.145
            # A timer/completion race can give an empty result despite a completed task.
            return set(), set(tasks)

        with patch("asr_gateway.application.worker_allocator.wait", side_effect=wake):
            accepted = await self.allocate()
        self.assertEqual(accepted.endpoint, self.workers[0])
        self.assertEqual(len(self.client.calls), 1)
        self.assertEqual(accepted.call.cancel_count, 0)

    # Timely validation never overrides the hard overall boundary.
    async def test_timely_validation_rejected_at_or_after_overall_cutoff(self):
        for parent_time in (0.2, 0.227):
            with self.subTest(parent_time=parent_time):
                self.clock.now = 0
                self.refresh()
                self.client.after_open = lambda endpoint: setattr(self.clock, "now", 0.08)

                async def wake(tasks, *, timeout):
                    result = await asyncio.wait(tasks)
                    self.clock.now = parent_time
                    return result

                with patch("asr_gateway.application.worker_allocator.wait", side_effect=wake):
                    with self.assertRaises(WorkerFailure) as error:
                        await self.allocate()
                self.assertEqual(error.exception.code, "DEADLINE_EXCEEDED")
                self.assertEqual(self.client.calls[-1][1].cancel_count, 1)

    async def test_validation_exactly_at_attempt_cutoff_is_late(self) -> None:
        self.directory.apply(DiscoveryView(self.workers[:1], 11, True))
        self.client.after_open = lambda endpoint: setattr(self.clock, "now", 0.1)
        with self.assertRaises(WorkerFailure) as error:
            await self.allocate()
        self.assertEqual(error.exception.code, "DEADLINE_EXCEEDED")
        self.assertEqual(self.client.calls[0][1].cancel_count, 1)

    async def test_attempt_queued_past_cutoff_never_opens_rpc(self) -> None:
        self.directory.apply(DiscoveryView(self.workers[:1], 11, True))

        async def wake(tasks, *, timeout):
            self.clock.now = 0.1
            return await asyncio.wait(tasks)

        with patch("asr_gateway.application.worker_allocator.wait", side_effect=wake):
            with self.assertRaises(WorkerFailure) as error:
                await self.allocate()
        self.assertEqual(error.exception.code, "DEADLINE_EXCEEDED")
        self.assertEqual(self.client.calls, [])

    # Closing between task completion and handoff must not return a newly accepted RPC.
    async def test_shutdown_race_before_handoff(self) -> None:
        self.client.after_open = lambda endpoint: asyncio.create_task(self.allocator.aclose())
        with self.assertRaises(WorkerFailure):
            await self.allocate()
        self.assertEqual(self.client.calls[0][1].cancel_count, 1)

    # A known RPC must be cancelled before the alternate attempt is opened.
    async def test_cancel_before_retry_after_acceptance_timeout(self) -> None:
        self.client.suppress_acceptance.add(self.workers[0])

        # Inspect cancellation at the next open boundary rather than after allocation returns.
        def check_previous(endpoint):
            if endpoint == self.workers[1]:
                self.assertEqual(self.client.calls[0][1].cancel_count, 1)
            else:
                self.clock.now = 0.1

        self.client.after_open = check_previous
        accepted = await self.allocate()
        self.assertEqual(accepted.endpoint, self.workers[1])

    # One injected clock budget covers both waits; each retry cannot reset the total deadline.
    async def test_total_deadline_limits_waiting_attempts(self) -> None:
        self.client.suppress_acceptance.update(self.workers)
        self.client.after_open = lambda endpoint: setattr(
            self.clock, "now", 0.11 if len(self.client.calls) == 1 else 0.151
        )
        with self.assertRaises(WorkerFailure) as error:
            await self.allocate(deadline=0.15)
        self.assertEqual(error.exception.code, "DEADLINE_EXCEEDED")
        self.assertEqual(len(self.client.calls), 2)
        self.assertTrue(all(call.cancelled for _, call, _ in self.client.calls))

    # A cancelled shutdown waiter cannot discard a cancellation-resistant cleanup owner.
    async def test_shutdown_waiter_cancellation_keeps_cleanup_owner(self) -> None:
        gate = self.client.open_gates[self.workers[0]] = asyncio.Event()
        self.client.ignore_open_cancel.add(self.workers[0])
        self.directory.apply(DiscoveryView(self.workers[:1], 11, True))
        task = asyncio.create_task(self.allocate())
        await eventually(lambda: bool(self.client.calls))
        self.clock.now = 0.1
        with self.assertRaises(WorkerFailure):
            await task
        waiter = asyncio.create_task(self.allocator.aclose())
        await eventually(lambda: self.allocator._closing is not None)
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter
        gate.set()
        await self.allocator.aclose()
        self.assertEqual(self.allocator.pending_jobs, 0)
