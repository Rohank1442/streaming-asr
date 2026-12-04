"""Prove eligibility, stable fairness and status identity with an injected clock."""

import unittest

from asr_gateway.application.worker_directory import WorkerDirectory
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.worker_snapshot import WorkerEndpoint, WorkerSnapshot, WorkerState
from asr_gateway.ports.discovery import DiscoveryView
from gateway_utterance_fakes import FakeClock


class WorkerDirectoryTests(unittest.TestCase):
    # Keep all timing deterministic; only remote application tests require sockets.
    def setUp(self) -> None:
        self.clock, self.retired = FakeClock(), []
        self.settings = GatewaySettings()
        self.directory = WorkerDirectory(self.settings, self.clock, self.retired.append)
        self.a, self.b, self.c = [WorkerEndpoint(name, "localhost:50051") for name in "abc"]

    # Publish an atomic member set in deliberately unstable arrival order.
    def members(self, *workers) -> None:
        self.directory.apply(DiscoveryView(tuple(workers), 10, True))

    # Apply one locally tagged successful status, optionally changing lifecycle or occupancy.
    def sample(self, endpoint, state=WorkerState.READY, occupied=0, capacity=1):
        ticket = self.directory.begin_poll(endpoint)
        self.assertIsNotNone(ticket)
        self.directory.complete_poll(
            ticket, WorkerSnapshot(endpoint, state, capacity, occupied, 99)
        )
        return ticket

    # Membership alone cannot authorize a placement before a successful status poll.
    def test_no_network_or_status_means_no_eligibility(self) -> None:
        self.assertEqual(self.directory.eligible(), ())
        self.members(self.a)
        self.assertEqual(self.directory.eligible(), ())
        self.assertIsNone(self.directory.begin_poll(self.b))
        self.sample(self.a)
        self.assertEqual(self.directory.eligible(), (self.a,))

    # Staleness is measured from local poll start, not reply or a remote timestamp.
    def test_poll_start_age_and_future_clock(self) -> None:
        self.members(self.a)
        ticket = self.directory.begin_poll(self.a)
        self.clock.now = 1.4
        self.directory.complete_poll(ticket, WorkerSnapshot(self.a, WorkerState.READY, 1, 0, 99))
        self.assertEqual(self.directory.eligible(), (self.a,))
        self.clock.now = 1.501
        self.assertEqual(self.directory.eligible(), ())
        self.clock.now = -1
        self.assertEqual(self.directory.eligible(), ())

    # Startup/draining/full workers are discovered but ineligible for new utterances.
    def test_state_and_capacity_filter(self) -> None:
        self.members(self.a)
        for state in WorkerState:
            self.sample(self.a, state)
            self.assertEqual(bool(self.directory.eligible()), state is WorkerState.READY)
        self.sample(self.a, occupied=1)
        self.assertEqual(self.directory.eligible(), ())

    # An older successful response cannot revive a newer failed status observation.
    def test_latest_poll_wins(self) -> None:
        self.members(self.a)
        old = self.directory.begin_poll(self.a)
        new = self.directory.begin_poll(self.a)
        self.assertTrue(self.directory.complete_poll(new, None))
        self.assertFalse(
            self.directory.complete_poll(old, WorkerSnapshot(self.a, WorkerState.READY, 1, 0, 0))
        )
        self.assertEqual(self.directory.eligible(), ())

    # Replacing a process at the same address retires the old channel and rejects its late status.
    def test_restart_identity_and_late_poll(self) -> None:
        self.members(self.a)
        old = self.sample(self.a)
        self.members(self.b)
        self.assertEqual(self.retired, [self.a])
        self.assertFalse(
            self.directory.complete_poll(old, WorkerSnapshot(self.a, WorkerState.READY, 1, 0, 0))
        )
        self.sample(self.b)
        self.assertEqual(self.directory.eligible(), (self.b,))

    # Registry loss invalidates new admission without closing healthy in-flight RPC channels.
    def test_uncertainty_requires_new_status_after_reconcile(self) -> None:
        self.members(self.a)
        old = self.sample(self.a)
        self.directory.uncertain("disconnected")
        self.assertEqual((self.directory.eligible(), self.retired), ((), []))
        self.members(self.a)
        self.assertFalse(
            self.directory.complete_poll(old, WorkerSnapshot(self.a, WorkerState.READY, 1, 0, 0))
        )
        self.assertEqual(self.directory.eligible(), ())
        self.sample(self.a)
        self.assertEqual(self.directory.eligible(), (self.a,))

    # A full authoritative view can remove all entries; uncertainty is a different operation.
    def test_empty_authoritative_membership_retires_entries(self) -> None:
        self.members(self.a, self.b)
        self.members()
        self.assertEqual(set(self.retired), {self.a, self.b})
        self.assertTrue(self.directory.synchronized)
        self.assertEqual(self.directory.members, ())

    # Caps and duplicated identities fail closed instead of silently selecting a subset.
    def test_invalid_or_oversized_membership(self) -> None:
        directory = WorkerDirectory(
            GatewaySettings(max_worker_entries=1), self.clock, self.retired.append
        )
        directory.apply(DiscoveryView((self.a, self.b), 1, True))
        self.assertFalse(directory.synchronized)
        directory.apply(DiscoveryView((self.a, self.a), 1, True))
        self.assertFalse(directory.synchronized)
        self.assertEqual(directory.members, ())

    # Round robin is stable across discovery ordering and skips each attempt's tried instances.
    def test_stable_round_robin_and_exclusions(self) -> None:
        self.members(self.c, self.a, self.b)
        for endpoint in self.directory.members:
            self.sample(endpoint)
        self.assertEqual(
            [self.directory.select(set()) for _ in range(6)], [self.a, self.b, self.c] * 2
        )
        self.assertEqual(self.directory.select({"a"}), self.b)
        self.assertIsNone(self.directory.select({"a", "b", "c"}))

    # Removing the cursor member must not make another eligible member starve.
    def test_round_robin_membership_changes(self) -> None:
        self.members(self.a, self.b, self.c)
        for endpoint in self.directory.members:
            self.sample(endpoint)
        self.assertEqual(self.directory.select(set()), self.a)
        self.members(self.b, self.c)
        self.assertEqual([self.directory.select(set()) for _ in range(3)], [self.b, self.c, self.b])
