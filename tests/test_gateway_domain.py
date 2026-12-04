"""Exercise session/utterance transitions and immutable worker data without network I/O."""

import unittest
from dataclasses import FrozenInstanceError

from asr_gateway.domain.errors import InvalidTransition
from asr_gateway.domain.session import AudioFormat, Session, SessionState
from asr_gateway.domain.utterance import Utterance, UtteranceState
from asr_gateway.domain.worker_snapshot import WorkerEndpoint, WorkerSnapshot, WorkerState


class GatewayDomainTests(unittest.TestCase):
    def test_sessions_are_independent_and_cannot_reopen(self) -> None:
        first, second = Session("first"), Session("second")
        first.start_listening()
        self.assertIs(second.state, SessionState.CONNECTED)
        with self.assertRaises(InvalidTransition):
            first.close()
        first.start_closing()
        first.start_closing()
        first.close()
        first.close()
        first.start_closing()
        self.assertIs(first.state, SessionState.CLOSED)
        with self.assertRaises(InvalidTransition):
            first.start_listening()

    def test_audio_format_requires_the_worker_supported_pcm(self) -> None:
        self.assertEqual(AudioFormat().sample_rate_hz, 16000)
        for values in ({"sample_rate_hz": 8000}, {"channels": True}, {"encoding": "float32"}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                AudioFormat(**values)

    def test_finish_intent_survives_allocation_and_preserves_terminal_state(self) -> None:
        turn = Utterance("s1", "u1")
        with self.assertRaises(InvalidTransition):
            turn.accept()
        turn.start_allocating()
        turn.request_finish()
        turn.request_finish()
        self.assertIs(turn.state, UtteranceState.ALLOCATING)
        self.assertTrue(turn.finish_pending)
        turn.accept()
        self.assertIs(turn.state, UtteranceState.FINALIZING)
        turn.request_finish()
        turn.complete()
        turn.cancel()
        turn.fail()
        self.assertIs(turn.state, UtteranceState.COMPLETED)
        with self.assertRaises(InvalidTransition):
            turn.start_allocating()

    def test_active_turn_and_failed_or_cancelled_turns(self) -> None:
        turn = Utterance("s1", "u1")
        turn.start_allocating()
        turn.accept()
        self.assertIs(turn.state, UtteranceState.ACTIVE)
        with self.assertRaises(InvalidTransition):
            turn.complete()
        turn.request_finish()
        turn.complete()
        for terminal in ("fail", "cancel"):
            other = Utterance("s1", "u2")
            getattr(other, terminal)()
            previous = other.state
            other.fail()
            other.cancel()
            self.assertIs(other.state, previous)
            for action in (other.accept, other.request_finish, other.complete):
                with self.assertRaises(InvalidTransition):
                    action()

    def test_membership_and_status_reject_malformed_data(self) -> None:
        endpoint = WorkerEndpoint("i1", "localhost:50051")
        status = WorkerSnapshot(endpoint, WorkerState.READY, 2, 1, 10.0)
        self.assertEqual(status.endpoint.instance_id, "i1")
        with self.assertRaises(FrozenInstanceError):
            status.occupied_slots = 0
        for address in ("localhost", "0.0.0.0:50051", "host:99999", "u:p@host:50051"):
            with self.subTest(address=address), self.assertRaises(ValueError):
                WorkerEndpoint("i1", address)
        for values in ({"occupied_slots": 3}, {"sampled_at": float("nan")}, {"capacity": True}):
            parameters = dict(
                endpoint=endpoint,
                state=WorkerState.READY,
                capacity=2,
                occupied_slots=1,
                sampled_at=10.0,
            )
            parameters.update(values)
            with self.subTest(values=values), self.assertRaises(ValueError):
                WorkerSnapshot(**parameters)
