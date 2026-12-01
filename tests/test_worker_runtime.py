"""Check startup, discovery, stall detection, and drain ordering without a model."""

import asyncio
import json
import unittest
from pathlib import Path

from asr_worker.config import WorkerSettings
from asr_worker.domain.errors import WorkerUnavailable
from asr_worker.domain.lifecycle import WorkerLifecycle, WorkerState
from asr_worker.metrics import WorkerMetrics
from asr_worker.runtime import InferenceStalled, run_worker
from asr_worker.worker import WorkerStatus
from asr_worker.worker_registration import (
    WORKER_PREFIX,
    Lease,
    LeaseRegistryError,
    WorkerLeaseLost,
    WorkerRegistration,
)


class FakeServer:
    def __init__(self, settings: WorkerSettings) -> None:
        self.port = settings.port
        self.bound_address: str | None = None
        self.started = asyncio.Event()
        self.stopping = asyncio.Event()
        self.stopped = asyncio.Event()
        self.allow_stop = asyncio.Event()
        self.allow_stop.set()
        self.graces: list[float | None] = []

    def add_insecure_port(self, address: str) -> int:
        self.bound_address = address
        return self.port

    async def start(self) -> None:
        self.started.set()

    async def wait_for_termination(self) -> bool:
        await self.stopped.wait()
        return False

    async def stop(self, grace: float | None) -> None:
        self.graces.append(grace)
        self.stopping.set()
        await self.allow_stop.wait()
        self.stopped.set()


class FakeRegistry:
    def __init__(self, ttl_seconds: int = 5) -> None:
        self.lease = Lease(42, ttl_seconds)
        self.grants: list[int] = []
        self.entries: list[tuple[bytes, bytes, int]] = []
        self.renewals: list[int] = []
        self.revocations: list[int] = []
        self.allow_put = asyncio.Event()
        self.allow_put.set()
        self.allow_renewal = asyncio.Event()
        self.allow_renewal.set()
        self.put_started = asyncio.Event()
        self.renewed = asyncio.Event()
        self.renewal_replies: list[int | LeaseRegistryError] = []
        self.fail_put = False

    async def grant(self, ttl_seconds: int) -> Lease:
        self.grants.append(ttl_seconds)
        return self.lease

    async def put(self, key: bytes, value: bytes, lease_id: int) -> None:
        self.put_started.set()
        await self.allow_put.wait()
        if self.fail_put:
            raise LeaseRegistryError("registry put failed")
        self.entries.append((key, value, lease_id))

    async def keep_alive(self, lease_id: int) -> int:
        self.renewals.append(lease_id)
        await self.allow_renewal.wait()
        result = self.renewal_replies.pop(0) if self.renewal_replies else self.lease.ttl_seconds
        if isinstance(result, LeaseRegistryError):
            raise result
        self.renewed.set()
        return result

    async def revoke(self, lease_id: int) -> None:
        self.revocations.append(lease_id)


def registration_for(
    registry: FakeRegistry, *, request_timeout_seconds: float = 0.5
) -> WorkerRegistration:
    return WorkerRegistration(
        registry,
        instance_id="test-instance",
        address="worker.local:50051",
        ttl_seconds=5,
        renew_interval_seconds=0.02,
        request_timeout_seconds=request_timeout_seconds,
    )


class WorkerRuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.lifecycle = WorkerLifecycle()
        self.settings = WorkerSettings(Path("."), watchdog_interval_seconds=0.01)
        self.metrics = WorkerMetrics()
        self.server = FakeServer(self.settings)
        self.registry = FakeRegistry()
        self.registration = registration_for(self.registry)
        self.active_since: float | None = None
        self.cleanup_started = asyncio.Event()
        self.allow_cleanup = asyncio.Event()
        self.allow_cleanup.set()

    async def cleanup(self) -> None:
        self.cleanup_started.set()
        await self.allow_cleanup.wait()

    async def run_runtime(self) -> None:
        await run_worker(
            self.server,
            self.lifecycle,
            self.settings,
            instance_id="test-instance",
            active_since=lambda: self.active_since,
            wait_for_cleanup=self.cleanup,
            registration=self.registration,
            metrics=self.metrics,
        )

    async def test_register_before_ready_and_keep_renewing_until_drain_finishes(self) -> None:
        self.registry.allow_put.clear()
        self.server.allow_stop.clear()
        self.allow_cleanup.clear()
        task = asyncio.create_task(self.run_runtime())
        try:
            await asyncio.wait_for(self.registry.put_started.wait(), 1)
            self.assertTrue(self.server.started.is_set())
            self.assertEqual(self.lifecycle.state, WorkerState.STARTING)
            with self.assertRaises(WorkerUnavailable):
                self.lifecycle.require_ready()

            self.registry.allow_put.set()
            await asyncio.wait_for(self.registry.renewed.wait(), 1)
            self.assertEqual(self.lifecycle.state, WorkerState.READY)
            key, value, lease_id = self.registry.entries[0]
            self.assertEqual(key, f"{WORKER_PREFIX}test-instance".encode())
            self.assertEqual(lease_id, 42)
            self.assertEqual(
                json.loads(value), {"instance_id": "test-instance", "address": "worker.local:50051"}
            )

            task.cancel()
            await asyncio.wait_for(self.server.stopping.wait(), 1)
            self.assertEqual(self.lifecycle.state, WorkerState.DRAINING)
            with self.assertRaises(WorkerUnavailable):
                self.lifecycle.require_ready()
            self.assertEqual(self.server.graces, [30.0])
            self.registry.renewed.clear()
            await asyncio.wait_for(self.registry.renewed.wait(), 1)
            self.assertEqual(self.registry.revocations, [])

            self.server.allow_stop.set()
            await asyncio.wait_for(self.cleanup_started.wait(), 1)
            self.assertEqual(self.registry.revocations, [42])
            self.assertFalse(task.done())
            self.assertEqual(self.lifecycle.state, WorkerState.DRAINING)
            self.allow_cleanup.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual(self.lifecycle.state, WorkerState.STOPPED)
        finally:
            self.registry.allow_put.set()
            self.server.allow_stop.set()
            self.allow_cleanup.set()
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_bind_failure_never_registers_or_becomes_ready(self) -> None:
        self.server.port = 0
        with self.assertLogs("asr_worker.runtime", level="ERROR"):
            with self.assertRaisesRegex(RuntimeError, "could not bind"):
                await self.run_runtime()
        self.assertFalse(self.server.started.is_set())
        self.assertEqual(self.registry.grants, [])
        self.assertEqual(self.server.graces, [None])
        self.assertEqual(self.lifecycle.state, WorkerState.FAILED)

    async def test_failed_registration_revokes_the_partially_created_lease(self) -> None:
        self.registry.fail_put = True
        with self.assertLogs("asr_worker.runtime", level="ERROR"):
            with self.assertRaisesRegex(LeaseRegistryError, "could not register"):
                await self.run_runtime()
        self.assertTrue(self.server.started.is_set())
        self.assertEqual(self.server.graces, [None])
        self.assertEqual(self.registry.revocations, [42])
        self.assertEqual(self.lifecycle.state, WorkerState.FAILED)

    async def test_lease_loss_drains_and_fails_worker(self) -> None:
        self.registry.renewal_replies.append(0)
        self.server.allow_stop.clear()
        with self.assertLogs("asr_worker.runtime", level="ERROR"):
            task = asyncio.create_task(self.run_runtime())
            try:
                await asyncio.wait_for(self.server.stopping.wait(), 1)
                self.assertEqual(self.lifecycle.state, WorkerState.DRAINING)
                self.assertEqual(self.server.graces, [30.0])
            finally:
                self.server.allow_stop.set()
            with self.assertRaises(WorkerLeaseLost):
                await asyncio.wait_for(task, 1)
        self.assertEqual(self.registry.revocations, [42])
        self.assertEqual(self.lifecycle.state, WorkerState.FAILED)

    async def test_stalled_inference_uses_the_same_drain_path(self) -> None:
        self.active_since = asyncio.get_running_loop().time() - 2.0
        with self.assertLogs("asr_worker.runtime", level="ERROR"):
            with self.assertRaisesRegex(InferenceStalled, "exceeded 2 seconds"):
                await asyncio.wait_for(self.run_runtime(), 1)
        self.assertEqual(self.server.graces, [30.0])
        self.assertEqual(self.registry.revocations, [42])
        self.assertTrue(self.cleanup_started.is_set())
        self.assertEqual(self.lifecycle.state, WorkerState.FAILED)
        metrics = self.metrics.render(
            WorkerStatus(WorkerState.FAILED, 1, 0, 0, 0, 0), native_in_flight_seconds=0.0
        )
        self.assertIn("asr_worker_native_stalls_total 1\n", metrics)


class WorkerRegistrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_transient_renewal_error_can_recover_within_ttl(self) -> None:
        registry = FakeRegistry()
        registry.renewal_replies = [LeaseRegistryError("temporary connection failure"), 5]
        registration = registration_for(registry)
        await registration.register()
        task = asyncio.create_task(registration.maintain())
        try:
            with self.assertLogs("asr_worker.worker_registration", level="WARNING"):
                await asyncio.wait_for(registry.renewed.wait(), 1)
            self.assertGreaterEqual(len(registry.renewals), 2)
            self.assertFalse(task.done())
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await registration.close()
            await registration.close()
        self.assertEqual(registry.revocations, [42])

    async def test_unconfirmed_renewal_is_bounded_by_last_known_expiry(self) -> None:
        registry = FakeRegistry(ttl_seconds=1)
        registry.allow_renewal.clear()
        registration = registration_for(registry, request_timeout_seconds=2)
        await registration.register()
        try:
            with self.assertRaisesRegex(WorkerLeaseLost, "before expiry"):
                await asyncio.wait_for(registration.maintain(), 1.5)
        finally:
            await registration.close()


class RuntimeSettingsTests(unittest.TestCase):
    def test_registry_and_watchdog_settings_are_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "shorter than"):
            WorkerSettings(Path("."), etcd_lease_ttl_seconds=5, etcd_renew_interval_seconds=5)
        with self.assertRaisesRegex(ValueError, "inference_stall_seconds"):
            WorkerSettings(Path("."), inference_stall_seconds=0)
        with self.assertRaisesRegex(ValueError, "etcd_endpoint"):
            WorkerSettings(Path("."), etcd_endpoint="127.0.0.1:2379")
        with self.assertRaisesRegex(ValueError, "advertise_address"):
            WorkerSettings(Path("."), bind_host="0.0.0.0", etcd_endpoint="http://127.0.0.1:2379")
        settings = WorkerSettings(
            Path("."),
            bind_host="0.0.0.0",
            advertise_address="worker.local:50051",
            etcd_endpoint="http://127.0.0.1:2379",
        )
        self.assertEqual(settings.address, "0.0.0.0:50051")
        self.assertEqual(settings.registration_address, "worker.local:50051")
