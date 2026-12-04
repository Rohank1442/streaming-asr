"""Check startup rollback, readiness loss, cancellation and reverse resource cleanup."""

import asyncio
import unittest
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from asr_gateway.application.lifecycle import (
    DependencyReadiness,
    GatewayLifecycle,
    GatewayState,
)
from asr_gateway.bootstrap import create_app
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.errors import GatewayUnavailable, InvalidTransition


class GatewayLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_readiness_is_dynamic_and_does_not_define_liveness(self) -> None:
        runtime = GatewayLifecycle()
        self.assertFalse(runtime.status().live)
        runtime.start()
        self.assertTrue(runtime.status().live)
        self.assertFalse(runtime.status().ready)
        with self.assertRaises(GatewayUnavailable):
            runtime.require_ready()
        runtime.update_dependencies(DependencyReadiness(True, True, 1))
        runtime.require_ready()
        runtime.update_dependencies(DependencyReadiness(True, True, 0))
        self.assertFalse(runtime.status().ready)
        self.assertTrue(runtime.status().live)
        runtime.begin_draining()
        self.assertTrue(runtime.status().live)
        with self.assertRaises(InvalidTransition):
            runtime.update_dependencies(DependencyReadiness(True, True, 1))
        runtime.stop()
        runtime.stop()
        self.assertFalse(runtime.status().live)

    async def test_resources_close_in_reverse_order_after_readiness_is_disabled(self) -> None:
        runtime = GatewayLifecycle()
        calls = []

        @asynccontextmanager
        async def resource(name: str) -> AsyncIterator[None]:
            calls.append(f"open:{name}")
            try:
                yield
            finally:
                self.assertFalse(runtime.status().ready)
                calls.append(f"close:{name}")

        app = create_app(lifecycle=runtime, resources=[resource("one"), resource("two")])
        with self.assertLogs("asr_gateway.application.lifecycle", level="INFO") as captured:
            async with app.router.lifespan_context(app):
                runtime.update_dependencies(DependencyReadiness(True, True, 1))
                self.assertTrue(runtime.status().ready)
        self.assertEqual(calls, ["open:one", "open:two", "close:two", "close:one"])
        self.assertIs(runtime.state, GatewayState.STOPPED)
        self.assertTrue(
            all(record.gateway_instance_id == runtime.instance_id for record in captured.records)
        )

    async def test_failed_startup_closes_already_acquired_resources(self) -> None:
        runtime = GatewayLifecycle()
        closed = asyncio.Event()

        @asynccontextmanager
        async def first() -> AsyncIterator[None]:
            try:
                yield
            finally:
                closed.set()

        @asynccontextmanager
        async def broken() -> AsyncIterator[None]:
            raise RuntimeError("startup failed")
            yield

        app = create_app(lifecycle=runtime, resources=[first(), broken()])
        with self.assertRaisesRegex(RuntimeError, "startup failed"):
            async with app.router.lifespan_context(app):
                self.fail("failed startup must not serve")
        self.assertTrue(closed.is_set())
        self.assertIs(runtime.state, GatewayState.FAILED)

    async def test_cancelled_owner_still_closes_resources(self) -> None:
        runtime = GatewayLifecycle()
        entered, closed = asyncio.Event(), asyncio.Event()

        @asynccontextmanager
        async def resource() -> AsyncIterator[None]:
            try:
                yield
            finally:
                await asyncio.sleep(0)
                closed.set()

        app = create_app(lifecycle=runtime, resources=[resource()])

        async def owner() -> None:
            async with app.router.lifespan_context(app):
                entered.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(owner())
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(closed.is_set())
        self.assertFalse(runtime.status().ready)

    async def test_cleanup_timeout_marks_failed_and_cancels_async_cleanup(self) -> None:
        runtime = GatewayLifecycle()
        cancelled = asyncio.Event()

        @asynccontextmanager
        async def resource() -> AsyncIterator[None]:
            try:
                yield
            finally:
                try:
                    await asyncio.Event().wait()
                finally:
                    cancelled.set()

        settings = GatewaySettings(shutdown_grace_seconds=0.02)
        app = create_app(settings, lifecycle=runtime, resources=[resource()])
        with self.assertRaises(TimeoutError):
            async with app.router.lifespan_context(app):
                pass
        self.assertTrue(cancelled.is_set())
        self.assertIs(runtime.state, GatewayState.FAILED)
