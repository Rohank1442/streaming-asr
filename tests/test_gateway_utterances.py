"""Exercise G5 turn ownership with fake acceptance, writes, transcripts and clocks."""

import asyncio
import unittest
from contextlib import asynccontextmanager
from unittest.mock import patch

from asr_gateway.application.audio_buffer import AudioBudget
from asr_gateway.application.audio_pipeline import AudioPipeline
from asr_gateway.application.utterance_manager import UtteranceManager
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.errors import WorkerFailure
from asr_gateway.ports.worker_client import WorkerEvent
from gateway_utterance_fakes import FakeAllocator, FakeClock, eventually


class GatewayUtteranceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.clock = FakeClock()
        self.events, self.fatals = [], []
        self.allocator = FakeAllocator()
        self.budget = AudioBudget(32000, 1024000)
        self.audio = AudioPipeline(self.budget.open_session("s"))
        self.manager = None
        self.addAsyncCleanup(self.cleanup)

    def create(self, *, allocation_clock=None, **settings):
        self.manager = UtteranceManager(
            self.audio,
            GatewaySettings(**settings),
            self.allocator,
            self.events.append,
            self.fatals.append,
            clock=self.clock,
            **({"allocation_clock": allocation_clock} if allocation_clock is not None else {}),
        )
        return self.manager

    def feed(self, probability, pcm=None):
        self.manager.note_audio()
        self.audio.push(pcm or b"ab" * 512)
        frame = self.audio.pop_frame()
        try:
            self.manager.process(frame, probability)
        finally:
            frame.close()

    def starts(self):
        return [event["utterance_id"] for event in self.events if event["type"] == "speech_started"]

    async def cleanup(self) -> None:
        self.allocator.gate.set()
        for call in self.allocator.calls.values():
            call.write_gate.set()
        if self.manager is not None:
            await self.manager.aclose()
        self.audio.close()
        self.assertEqual((self.budget.used_bytes, self.budget.account_count), (0, 0))
        self.assertEqual(self.fatals, [])

    async def test_no_speech_allocates_nothing(self) -> None:
        manager = self.create()
        for _ in range(60):
            self.feed(0.2)
        await manager.finish()
        self.assertEqual((self.events, self.allocator.calls), ([], {}))

    async def test_finish_before_acceptance_buffers_audio_and_preserves_exact_tail(self) -> None:
        manager = self.create()
        self.allocator.gate.clear()
        self.feed(0.8, b"ab" * 512)
        identity = self.starts()[0]
        await eventually(lambda: identity in self.allocator.calls)
        self.feed(0.8, b"cd" * 512)
        drain = asyncio.create_task(manager.finish())
        await eventually(lambda: manager.receiving is None)
        flow = manager._flows[identity]
        self.assertTrue(flow.model.finish_pending)
        call = self.allocator.calls[identity]
        self.assertEqual(call.writes, [])
        self.allocator.gate.set()
        await drain
        self.assertEqual(b"".join(pcm for _, pcm in call.writes), b"ab" * 512 + b"cd" * 512)
        self.assertEqual(call.finish_count, len(call.writes))
        self.assertEqual(
            [event["type"] for event in self.events], ["speech_started", "speech_ended", "final"]
        )

    async def test_normal_endpoint_includes_512ms_trailing_silence_and_short_pause(self) -> None:
        manager = self.create()
        self.feed(0.9)
        identity = self.starts()[0]
        await eventually(lambda: identity in self.allocator.calls)
        for _ in range(5):
            self.feed(0.1)
        self.feed(0.8)
        for _ in range(15):
            self.feed(0.1)
        self.assertIsNotNone(manager.receiving)
        self.feed(0.1)
        self.assertIsNone(manager.receiving)
        await manager.finish()
        call = self.allocator.calls[identity]
        self.assertEqual(len(b"".join(pcm for _, pcm in call.writes)), 23 * 1024)

    async def test_two_finalizing_turns_reject_third_and_suppress_until_endpoint(self) -> None:
        manager = self.create(endpoint_silence_ms=32)
        self.allocator.auto_complete = False
        for _ in range(2):
            self.feed(0.9)
            identity = self.starts()[-1]
            await eventually(lambda: identity in self.allocator.calls)
            self.feed(0.1)
            await self.allocator.calls[identity].finished.wait()
        self.feed(0.9)
        rejected = self.starts()[-1]
        self.assertTrue(manager.suppressed)
        self.assertEqual(
            [
                e["code"]
                for e in self.events
                if e.get("utterance_id") == rejected and e["type"] == "error"
            ],
            ["RESOURCE_EXHAUSTED"],
        )
        first = self.starts()[0]
        self.allocator.calls[first].complete("first")
        await eventually(lambda: manager.owned_turns == 1)
        self.feed(0.9)
        self.assertEqual(len(self.allocator.calls), 2)
        self.feed(0.1)
        self.feed(0.9)
        identity = self.starts()[-1]
        await eventually(lambda: identity in self.allocator.calls)
        self.assertEqual(len(self.allocator.calls), 3)

    async def test_cancel_is_once_late_results_ignored_and_future_onset_clips_cancelled_audio(
        self,
    ) -> None:
        manager = self.create(endpoint_silence_ms=32)
        self.allocator.auto_complete = False
        self.feed(0.9, b"ab" * 512)
        identity = self.starts()[0]
        await eventually(lambda: identity in self.allocator.calls)
        self.assertTrue(manager.cancel_utterance(identity))
        self.assertTrue(manager.cancel_utterance(identity))
        self.assertFalse(manager.cancel_utterance("foreign"))
        self.allocator.calls[identity].complete("late")
        await eventually(lambda: manager.owned_turns == 0)
        self.feed(0.9, b"cd" * 512)
        self.assertEqual(len(self.starts()), 1)
        self.feed(0.1, b"ef" * 512)
        self.feed(0.9, b"gh" * 512)
        next_id = self.starts()[-1]
        await eventually(lambda: next_id in self.allocator.calls)
        await eventually(lambda: len(self.allocator.calls[next_id].writes) > 0)
        self.assertTrue(
            b"".join(p for _, p in self.allocator.calls[next_id].writes).startswith(b"gh")
        )
        self.assertEqual(
            [
                e["code"]
                for e in self.events
                if e.get("utterance_id") == identity and e["type"] == "error"
            ],
            ["CANCELLED"],
        )
        self.assertFalse(
            any(e["type"] == "final" and e.get("utterance_id") == identity for e in self.events)
        )

    async def test_cancel_before_flow_starts_does_not_leak_a_registry_slot(self) -> None:
        manager = self.create()
        self.feed(0.9)
        identity = self.starts()[0]
        manager.cancel_utterance(identity)
        await eventually(lambda: manager.owned_turns == 0)
        self.assertEqual(self.allocator.calls, {})

    async def test_partial_sequence_and_final_wait_for_successful_worker_termination(self) -> None:
        manager = self.create()
        self.allocator.auto_complete = False
        self.feed(0.9)
        identity = self.starts()[0]
        await eventually(lambda: identity in self.allocator.calls)
        call = self.allocator.calls[identity]
        call.queue.put_nowait(WorkerEvent(identity, "partial", "hypothesis"))
        await eventually(lambda: any(e["type"] == "partial" for e in self.events))
        drain = asyncio.create_task(manager.finish())
        await call.finished.wait()
        call.queue.put_nowait(WorkerEvent(identity, "final", ""))
        await asyncio.sleep(0)
        self.assertFalse(any(e["type"] == "final" for e in self.events))
        call.queue.put_nowait(None)
        await drain
        transcripts = [e for e in self.events if e["type"] in ("partial", "final")]
        self.assertEqual(
            [(e["result_sequence"], e["text"]) for e in transcripts], [(0, "hypothesis"), (1, "")]
        )

    async def test_non_ok_after_final_emits_error_instead_of_success(self) -> None:
        manager = self.create()
        self.allocator.auto_complete = False
        self.feed(0.9)
        identity = self.starts()[0]
        await eventually(lambda: identity in self.allocator.calls)
        call = self.allocator.calls[identity]
        drain = asyncio.create_task(manager.finish())
        await call.finished.wait()
        call.queue.put_nowait(WorkerEvent(identity, "final", "must not escape"))
        call.queue.put_nowait(WorkerFailure("UNAVAILABLE", "worker lost", retryable=True))
        await drain
        self.assertFalse(any(e["type"] == "final" for e in self.events))
        self.assertEqual([e["code"] for e in self.events if e["type"] == "error"], ["UNAVAILABLE"])

    async def test_inactivity_and_finalization_deadlines_use_injected_clock(self) -> None:
        manager = self.create()
        self.allocator.auto_complete = False
        self.feed(0.9)
        identity = self.starts()[0]
        await eventually(
            lambda: self.allocator.calls.get(identity) and self.allocator.calls[identity].accepted
        )
        await asyncio.sleep(0)
        self.clock.now = 6
        manager.check_deadlines()
        self.assertEqual(
            [e["code"] for e in self.events if e["type"] == "error"], ["DEADLINE_EXCEEDED"]
        )
        await eventually(lambda: manager.owned_turns == 0)

    async def test_duration_limit_fails_without_reallocating_the_same_speech(self) -> None:
        manager = self.create(max_utterance_seconds=0.1)
        for _ in range(6):
            self.feed(0.9)
        await eventually(lambda: manager.owned_turns == 0)
        self.assertEqual(len(self.starts()), 1)
        self.assertTrue(manager.suppressed)
        self.assertEqual(
            [e["code"] for e in self.events if e["type"] == "error"], ["RESOURCE_EXHAUSTED"]
        )

    async def test_terminal_cache_is_bounded_and_repeated_cancel_is_noop(self) -> None:
        manager = self.create(endpoint_silence_ms=32, max_terminal_utterances=2)
        for _ in range(3):
            self.feed(0.9)
            self.feed(0.1)
            await eventually(lambda: manager.owned_turns == 0)
        count = len(self.events)
        self.assertFalse(manager.cancel_utterance(self.starts()[0]))
        self.assertTrue(manager.cancel_utterance(self.starts()[-1]))
        self.assertEqual(len(self.events), count)

    async def test_allocation_failure_preserves_session_and_suppresses_failed_speech(self) -> None:
        manager = self.create(endpoint_silence_ms=32)
        self.allocator.error = WorkerFailure("RESOURCE_EXHAUSTED", "pool full", retryable=True)
        self.feed(0.9)
        await eventually(lambda: manager.owned_turns == 0)
        self.feed(0.9)
        self.assertEqual(len(self.allocator.calls), 1)
        self.feed(0.1)
        self.allocator.error = None
        self.feed(0.9)
        await manager.finish()
        self.assertEqual(len(self.allocator.calls), 2)
        self.assertEqual(
            [e["code"] for e in self.events if e["type"] == "error"], ["RESOURCE_EXHAUSTED"]
        )
        self.assertEqual(len([e for e in self.events if e["type"] == "final"]), 1)

    async def test_allocation_timeout_cancels_attempt_without_forwarding(self) -> None:
        manager = self.create(acceptance_timeout_ms=20, allocation_timeout_ms=30)
        self.allocator.gate.clear()
        self.feed(0.9)
        await eventually(lambda: manager.owned_turns == 0)
        call = next(iter(self.allocator.calls.values()))
        self.assertEqual((call.writes, call.cancel_count), ([], 1))
        self.assertEqual(
            [e["code"] for e in self.events if e["type"] == "error"], ["DEADLINE_EXCEEDED"]
        )

    # Independently injected clocks may have unrelated epochs. An early watchdog
    # wake must not end an allocation with positive budget on the policy clock.
    async def test_watchdog_uses_allocation_budget_not_general_clock(self) -> None:
        allocation_clock = FakeClock()
        self.clock.now = 10000
        manager = self.create(allocation_clock=allocation_clock)
        self.allocator.gate.clear()
        self.feed(0.9)
        identity = self.starts()[0]
        await eventually(lambda: identity in self.allocator.calls)
        flow = manager._flows[identity]
        self.assertIs(self.allocator.options[0][0], flow.allocation_budget)
        allocation_clock.now = 0.199
        self.clock.now += 0.5
        manager.check_deadlines()
        self.assertFalse(flow.model.state.is_terminal)
        manager._changed.set()
        await asyncio.sleep(0)
        self.assertFalse(flow.model.state.is_terminal)
        allocation_clock.now = 0.2
        manager._changed.set()
        await eventually(lambda: manager.owned_turns == 0)
        call = self.allocator.calls[identity]
        self.assertEqual((call.writes, call.cancel_count), ([], 1))
        self.assertEqual(
            [e["code"] for e in self.events if e["type"] == "error"], ["DEADLINE_EXCEEDED"]
        )

    # Logical failure occurs at expiry, but a cancellation-resistant owner remains
    # charged until it really returns and its late RPC is cancelled.
    async def test_watchdog_expires_cancellation_resistant_allocator(self) -> None:
        allocation_clock = FakeClock()
        manager = self.create(allocation_clock=allocation_clock)
        self.allocator.gate.clear()
        self.allocator.ignore_cancel = True
        self.feed(0.9)
        identity = self.starts()[0]
        await eventually(lambda: identity in self.allocator.calls)
        allocation_clock.now = 0.2
        manager._changed.set()
        await eventually(lambda: any(e["type"] == "error" for e in self.events))
        self.assertEqual(manager.owned_turns, 1)
        manager.check_deadlines()
        self.allocator.gate.set()
        await eventually(lambda: manager.owned_turns == 0)
        call = self.allocator.calls[identity]
        self.assertEqual((call.writes, call.cancel_count), ([], 1))
        self.assertEqual(
            [e["code"] for e in self.events if e["type"] == "error"], ["DEADLINE_EXCEEDED"]
        )

    # Inject the actual watchdog timer wake itself rather than sleeping for wall time.
    async def test_watchdog_rearms_an_early_timer_until_actual_expiry(self) -> None:
        allocation_clock = FakeClock()
        manager = self.create(allocation_clock=allocation_clock)
        self.allocator.gate.clear()
        wakes = []

        @asynccontextmanager
        async def timer(delay):
            if len(wakes) < 2:
                wakes.append(delay)
                self.assertFalse(any(e["type"] == "error" for e in self.events))
                allocation_clock.now = 0.185 if len(wakes) == 1 else 0.2
                raise TimeoutError
            async with asyncio.timeout(delay):
                yield

        with patch("asr_gateway.application.utterance_manager.timeout", side_effect=timer):
            self.feed(0.9)
            await eventually(lambda: manager.owned_turns == 0)
        self.assertEqual(len(wakes), 2)
        self.assertAlmostEqual(wakes[0], 0.2)
        self.assertGreaterEqual(wakes[1], 0.015 - 1e-9)
        call = next(iter(self.allocator.calls.values()))
        self.assertEqual((call.writes, call.cancel_count), ([], 1))
        self.assertEqual(
            [e["code"] for e in self.events if e["type"] == "error"], ["DEADLINE_EXCEEDED"]
        )

    # Even if the watchdog has not resumed yet, flow handoff checks the hard cutoff.
    async def test_flow_rejects_accepted_assignment_at_overall_deadline(self) -> None:
        allocation_clock = FakeClock()
        manager = self.create(allocation_clock=allocation_clock)
        self.allocator.gate.clear()
        self.feed(0.9)
        identity = self.starts()[0]
        await eventually(lambda: identity in self.allocator.calls)
        allocation_clock.now = 0.2
        self.allocator.gate.set()
        await eventually(lambda: manager.owned_turns == 0)
        call = self.allocator.calls[identity]
        self.assertEqual((call.writes, call.cancel_count), ([], 1))
        self.assertEqual(
            [e["code"] for e in self.events if e["type"] == "error"], ["DEADLINE_EXCEEDED"]
        )

    async def test_late_acceptance_cannot_revive_a_cancelled_turn(self) -> None:
        manager = self.create()
        self.allocator.gate.clear()
        self.allocator.ignore_cancel = True
        self.feed(0.9)
        identity = self.starts()[0]
        await eventually(lambda: identity in self.allocator.calls)
        manager.cancel_utterance(identity)
        self.assertEqual(manager.owned_turns, 1)
        await asyncio.sleep(0)
        self.allocator.gate.set()
        await eventually(lambda: manager.owned_turns == 0)
        call = self.allocator.calls[identity]
        self.assertEqual((call.writes, call.cancel_count), ([], 1))
        self.assertEqual([e["code"] for e in self.events if e["type"] == "error"], ["CANCELLED"])

    async def test_finalization_deadline_cancels_hung_results(self) -> None:
        manager = self.create()
        self.allocator.auto_complete = False
        self.feed(0.9)
        identity = self.starts()[0]
        await eventually(lambda: identity in self.allocator.calls)
        call = self.allocator.calls[identity]
        drain = asyncio.create_task(manager.finish())
        await call.finished.wait()
        self.clock.now = 3
        manager.check_deadlines()
        await drain
        self.assertEqual(
            [e["code"] for e in self.events if e["type"] == "error"], ["DEADLINE_EXCEEDED"]
        )
        self.assertFalse(any(e["type"] == "final" for e in self.events))

    async def test_wrong_worker_event_identity_fails_only_its_utterance(self) -> None:
        manager = self.create()
        self.allocator.auto_complete = False
        self.feed(0.9)
        identity = self.starts()[0]
        await eventually(lambda: identity in self.allocator.calls)
        call = self.allocator.calls[identity]
        call.queue.put_nowait(WorkerEvent("foreign", "partial", "stale"))
        await eventually(lambda: manager.owned_turns == 0)
        self.assertFalse(any(e["type"] == "partial" for e in self.events))
        self.assertEqual(
            [e["code"] for e in self.events if e["type"] == "error"], ["FAILED_PRECONDITION"]
        )

    async def test_overlapping_final_results_can_arrive_in_reverse_order(self) -> None:
        manager = self.create(endpoint_silence_ms=32)
        self.allocator.auto_complete = False
        identities = []
        for _ in range(2):
            self.feed(0.9)
            identity = self.starts()[-1]
            identities.append(identity)
            await eventually(lambda: identity in self.allocator.calls)
            self.feed(0.1)
            await self.allocator.calls[identity].finished.wait()
        self.allocator.calls[identities[1]].complete("second")
        await eventually(lambda: any(e["type"] == "final" for e in self.events))
        self.allocator.calls[identities[0]].complete("first")
        await manager.finish()
        finals = [e for e in self.events if e["type"] == "final"]
        self.assertEqual([e["utterance_id"] for e in finals], list(reversed(identities)))
        self.assertEqual([e["result_sequence"] for e in finals], [0, 0])

    async def test_cancel_then_immediate_end_drains_a_never_started_flow(self) -> None:
        manager = self.create()
        self.feed(0.9)
        manager.cancel_utterance(self.starts()[0])
        await manager.finish()
        self.assertEqual(manager.owned_turns, 0)
        self.assertEqual([e["code"] for e in self.events if e["type"] == "error"], ["CANCELLED"])

    async def test_premature_worker_final_cannot_become_a_successful_transcript(self) -> None:
        manager = self.create()
        self.allocator.auto_complete = False
        self.feed(0.9)
        identity = self.starts()[0]
        await eventually(lambda: identity in self.allocator.calls)
        call = self.allocator.calls[identity]
        call.queue.put_nowait(WorkerEvent(identity, "final", "too early"))
        await eventually(lambda: manager.owned_turns == 0)
        self.assertFalse(any(e["type"] == "final" for e in self.events))
        self.assertEqual(
            [e["code"] for e in self.events if e["type"] == "error"], ["FAILED_PRECONDITION"]
        )

    async def test_worker_write_deadline_fails_explicitly_without_replay(self) -> None:
        manager = self.create(worker_write_seconds=0.02)
        self.allocator.configure = lambda call: call.write_gate.clear()
        self.feed(0.9)
        await eventually(lambda: manager.owned_turns == 0)
        self.assertEqual(len(self.allocator.calls), 1)
        self.assertEqual(
            [e["code"] for e in self.events if e["type"] == "error"], ["DEADLINE_EXCEEDED"]
        )

    async def test_wall_duration_does_not_shorten_the_finalization_budget(self) -> None:
        manager = self.create(max_utterance_seconds=1, inactivity_seconds=2)
        self.allocator.auto_complete = False
        self.feed(0.9)
        identity = self.starts()[0]
        await eventually(lambda: identity in self.allocator.calls)
        self.clock.now = 0.9
        drain = asyncio.create_task(manager.finish())
        call = self.allocator.calls[identity]
        await call.finished.wait()
        self.clock.now = 1.5
        manager.check_deadlines()
        call.complete("valid finalization")
        await drain
        self.assertEqual(
            [e["text"] for e in self.events if e["type"] == "final"], ["valid finalization"]
        )
