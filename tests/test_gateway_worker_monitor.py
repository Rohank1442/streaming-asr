"""Verify bounded polling, membership supervision and cancellation ownership."""

import asyncio
import unittest

from asr_gateway.application.worker_directory import WorkerDirectory
from asr_gateway.application.worker_monitor import WorkerMonitor
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.errors import WorkerFailure
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_gateway.ports.discovery import DiscoveryView
from gateway_scheduler_fakes import QueueDiscovery, SchedulerClient
from gateway_utterance_fakes import FakeClock, eventually


class WorkerMonitorTests(unittest.IsolatedAsyncioTestCase):
    # Use a fake clock for scheduling and explicit gates for outstanding poll ownership.
    async def asyncSetUp(self) -> None:
        self.clock, self.client, self.discovery = FakeClock(), SchedulerClient(), QueueDiscovery()
        self.settings = GatewaySettings(max_status_polls=2)
        self.directory = WorkerDirectory(self.settings, self.clock, lambda endpoint: None)
        self.workers = tuple(WorkerEndpoint(str(i), "localhost:50051") for i in range(4))
        self.monitor = WorkerMonitor(self.directory, self.discovery, self.client, self.settings)

    # All network-like poll owners must stop before the test's loop disappears.
    async def asyncTearDown(self) -> None:
        for gate in self.client.status_gates.values():
            gate.set()
        await self.monitor.aclose()
        self.assertEqual(self.client.status_active, 0)

    # A failed poll removes reachability until a fresh successful status arrives.
    async def test_status_failure_invalidates_eligibility(self) -> None:
        self.directory.apply(DiscoveryView(self.workers[:1], 10, True))
        await self.monitor.poll(self.workers[0])
        self.assertEqual(self.directory.eligible(), self.workers[:1])
        self.client.status_errors[self.workers[0]] = WorkerFailure("UNAVAILABLE", "down")
        await self.monitor.poll(self.workers[0])
        self.assertEqual(self.directory.eligible(), ())
        self.client.status_errors.clear()
        await self.monitor.poll(self.workers[0])
        self.assertEqual(self.directory.eligible(), self.workers[:1])

    # Invalidate membership while its RPC is awaiting a response.
    async def test_late_status_after_restart_is_ignored(self) -> None:
        old, new = self.workers[:2]
        self.directory.apply(DiscoveryView((old,), 10, True))
        gate = self.client.status_gates[old] = asyncio.Event()
        task = asyncio.create_task(self.monitor.poll(old))
        await eventually(lambda: bool(self.client.status_calls))
        self.directory.apply(DiscoveryView((new,), 11, True))
        gate.set()
        await task
        self.assertEqual(self.directory.eligible(), ())

    # The configured timeout bounds a nonresponding status operation.
    async def test_status_timeout_releases_poll(self) -> None:
        self.directory.apply(DiscoveryView(self.workers[:1], 10, True))
        self.client.status_gates[self.workers[0]] = asyncio.Event()
        await self.monitor.poll(self.workers[0])
        self.assertEqual((self.directory.eligible(), self.client.status_active), ((), 0))

    # Initial due times spread work across the interval instead of a worker-wide burst.
    async def test_initial_polls_are_staggered(self) -> None:
        await self.monitor.__aenter__()
        self.discovery.queue.put_nowait(DiscoveryView(self.workers, 10, True))
        await eventually(lambda: len(self.client.status_calls) == 1)
        self.assertEqual(self.client.status_calls, [self.workers[0]])
        self.assertGreater(self.monitor._due[self.workers[1]], self.clock())
        self.clock.now = 0.13
        self.monitor._wake.set()
        await eventually(lambda: len(self.client.status_calls) == 2)
        self.assertEqual(self.client.status_calls[1], self.workers[1])

    # Even overdue entries cannot bypass the ceiling or poll an endpoint twice concurrently.
    async def test_concurrency_ceiling_and_no_duplicate_endpoint(self) -> None:
        for endpoint in self.workers:
            self.client.status_gates[endpoint] = asyncio.Event()
        await self.monitor.__aenter__()
        self.discovery.queue.put_nowait(DiscoveryView(self.workers, 10, True))
        await eventually(lambda: self.directory.synchronized)
        self.clock.now = 1
        self.monitor._wake.set()
        await eventually(lambda: self.client.status_active == 2)
        self.assertEqual((self.client.status_peak, len(self.monitor._polls)), (2, 2))
        self.client.status_gates[self.workers[0]].set()
        await eventually(lambda: len(self.client.status_calls) >= 3)
        self.assertEqual(self.client.status_peak, 2)
        self.assertEqual(len(set(self.client.status_calls[:3])), 3)

    # Registry outage stops polling and new admission without interpreting it as RPC death.
    async def test_uncertain_discovery_disables_monitor_candidates(self) -> None:
        await self.monitor.__aenter__()
        self.discovery.queue.put_nowait(DiscoveryView(self.workers[:1], 10, True))
        await eventually(lambda: bool(self.directory.eligible()))
        self.discovery.queue.put_nowait(DiscoveryView(self.workers[:1], 10, False, "lost"))
        await eventually(lambda: not self.directory.synchronized)
        self.assertEqual((self.directory.eligible(), self.monitor._due), ((), {}))

    # Unexpected watch failure disables admission and produces a visible supervised error.
    async def test_discovery_failure_is_fail_closed(self) -> None:
        await self.monitor.__aenter__()
        with self.assertLogs("asr_gateway.application.worker_monitor", level="ERROR"):
            self.discovery.queue.put_nowait(RuntimeError("test watch failure"))
            await eventually(lambda: self.monitor._task.done())
            await asyncio.sleep(0)
        self.assertFalse(self.directory.synchronized)
        self.assertTrue(self.discovery.closed)

    # Repeated close joins one owner and cannot restart a stopped monitor.
    async def test_close_is_idempotent_and_stops_watch(self) -> None:
        await self.monitor.__aenter__()
        await asyncio.sleep(0)
        await asyncio.gather(self.monitor.aclose(), self.monitor.aclose())
        self.assertTrue(self.discovery.closed)
        self.assertFalse(self.directory.synchronized)
        with self.assertRaises(RuntimeError):
            await self.monitor.__aenter__()

    # A cancelled close waiter leaves physical poll cleanup owned until the fake RPC exits.
    async def test_shutdown_waiter_does_not_release_live_poll(self) -> None:
        self.settings = GatewaySettings(status_rpc_timeout_ms=2000, status_max_age_ms=2500)
        self.monitor = WorkerMonitor(self.directory, self.discovery, self.client, self.settings)
        endpoint = self.workers[0]
        gate = self.client.status_gates[endpoint] = asyncio.Event()
        self.client.ignore_status_cancel.add(endpoint)
        await self.monitor.__aenter__()
        self.discovery.queue.put_nowait(DiscoveryView((endpoint,), 10, True))
        await eventually(lambda: self.client.status_active == 1)
        waiter = asyncio.create_task(self.monitor.aclose())
        await eventually(lambda: not self.directory.synchronized)
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter
        self.assertEqual(self.client.status_active, 1)
        self.assertFalse(self.monitor._closing.done())
        gate.set()
        await self.monitor.aclose()
        self.assertEqual(self.client.status_active, 0)
