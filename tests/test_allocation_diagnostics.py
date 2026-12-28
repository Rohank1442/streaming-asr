"""Verify opt-in allocation timing over loopback gRPC with a fake recognizer."""

import asyncio
import unittest

from asr_contracts.allocation_diagnostics import current_allocation
from asr_gateway.application.worker_allocator import WorkerAllocator
from asr_gateway.application.worker_directory import WorkerDirectory
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.allocation_budget import AllocationBudget
from asr_gateway.domain.errors import WorkerFailure
from asr_gateway.domain.session import AudioFormat
from asr_gateway.infrastructure.worker.channels import WorkerChannelPool
from asr_gateway.infrastructure.worker.grpc_client import GrpcWorkerClient
from asr_gateway.ports.discovery import DiscoveryView
from gateway_utterance_fakes import eventually
from gateway_worker_fixture import WorkerFixture


class AllocationDiagnosticsTests(unittest.IsolatedAsyncioTestCase):
    async def setup_pipeline(self, enabled: bool) -> None:
        self.server = await WorkerFixture(allocation_diagnostics=enabled).start()
        self.addAsyncCleanup(self.server.aclose)
        pool = WorkerChannelPool(2)
        self.addAsyncCleanup(pool.aclose)
        self.client = GrpcWorkerClient(pool)
        self.clock = asyncio.get_running_loop().time
        # Real loopback under unittest debug scheduling is not a timing-boundary test.
        # Exact 100/200 ms boundaries are covered by injected-clock allocator tests.
        settings = GatewaySettings(
            allocation_diagnostics=enabled, acceptance_timeout_ms=500, allocation_timeout_ms=2000
        )
        directory = WorkerDirectory(settings, self.clock, pool.retire)
        endpoint = self.server.endpoint
        directory.apply(DiscoveryView((endpoint,), 1, True))
        ticket = directory.begin_poll(endpoint)
        directory.complete_poll(ticket, await self.client.get_status(endpoint, 1))
        self.allocator = WorkerAllocator(directory, self.client, settings)
        self.addAsyncCleanup(self.allocator.aclose)

    async def allocate(self):
        return await self.allocator.allocate(
            "trace-test", AudioFormat(), budget=AllocationBudget.start(2), rpc_timeout_seconds=3
        )

    async def test_acceptance_records_real_boundaries_and_keeps_protocol(self) -> None:
        await self.setup_pipeline(True)
        with self.assertLogs(level="INFO") as logs:
            assignment = await self.allocate()
            await assignment.call.send_audio(0, b"\0\0" * 320)
            await assignment.call.finish(1)
            self.assertEqual(
                [event.kind async for event in assignment.events], ["partial", "final"]
            )
            await self.server.worker.wait_for_cleanup()
        records = {
            record.event: record.allocation_diagnostic
            for record in logs.records
            if hasattr(record, "allocation_diagnostic")
        }
        gateway = records["allocation_gateway_attempt"]["times_ns"]
        worker = records["allocation_worker"]["times_ns"]
        self.assertEqual(records["allocation_gateway_attempt"]["outcome"], "accepted")
        policy = records["allocation_gateway_attempt"]
        self.assertLess(policy["policy_accepted_at"], policy["attempt_deadline"])
        self.assertLess(policy["policy_decision_at"], policy["overall_deadline"])
        self.assertEqual(records["allocation_worker"]["outcome"], "accepted")
        ordered = [
            gateway["task_scheduled"],
            gateway["task_started"],
            gateway["request_write_started"],
            worker["request_received"],
            worker["capacity_reserved"],
            worker["executor_slot_requested"],
            worker["executor_slot_acquired"],
            worker["executor_submitted"],
            worker["native_open_started"],
            worker["native_open_returned"],
            worker["executor_future_observed"],
            worker["native_open_resumed"],
            worker["response_write_started"],
            gateway["response_read_returned"],
            gateway["acceptance_validated"],
            gateway["task_exited"],
            gateway["wait_resumed"],
            gateway["decision"],
            gateway["handoff"],
        ]
        self.assertEqual(ordered, sorted(ordered))
        self.assertIn("response_write_returned", worker)
        self.assertIn("capacity_released", records["allocation_worker_released"]["times_ns"])
        self.assertIsNone(current_allocation.get())

    async def test_timeout_preserves_late_native_completion_and_cleanup(self) -> None:
        await self.setup_pipeline(True)
        self.server.fake.allow_open.clear()
        try:
            with self.assertLogs(level="INFO") as logs:
                with self.assertRaises(WorkerFailure) as failure:
                    await self.allocate()
                self.assertEqual(failure.exception.code, "DEADLINE_EXCEEDED")
                self.assertTrue(self.server.fake.opening.is_set())
                await eventually(lambda: self.allocator.pending_jobs == 0)
                self.server.fake.allow_open.set()
                await self.server.worker.wait_for_cleanup()
                await eventually(lambda: self.server.fake.closed.is_set())
                await eventually(
                    lambda: self.server.worker.status(pending_audio_bytes=0).occupied_slots == 0
                )
        finally:
            self.server.fake.allow_open.set()
        records = {
            record.event: record.allocation_diagnostic
            for record in logs.records
            if hasattr(record, "allocation_diagnostic")
        }
        attempt = records["allocation_gateway_attempt"]
        self.assertEqual(attempt["outcome"], "DEADLINE_EXCEEDED")
        self.assertLessEqual(attempt["attempt_remaining_ms"], 0)
        self.assertIsNone(attempt["policy_accepted_at"])
        self.assertNotIn("response_read_returned", attempt["times_ns"])
        self.assertIn("native_open_returned", records["allocation_worker_released"]["times_ns"])
        self.assertIn("capacity_released", records["allocation_worker_released"]["times_ns"])

    async def test_disabled_does_not_emit_diagnostic_records(self) -> None:
        await self.setup_pipeline(False)
        with self.assertLogs(level="INFO") as logs:
            assignment = await self.allocate()
            assignment.call.cancel()
            await self.server.worker.wait_for_cleanup()
        self.assertFalse(any(hasattr(r, "allocation_diagnostic") for r in logs.records))
