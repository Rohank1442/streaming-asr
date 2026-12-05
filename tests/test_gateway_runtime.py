"""Prove production startup/rollback and physical cleanup without external services."""

import asyncio
import threading
import unittest

from asr_gateway.application.lifecycle import GatewayState
from asr_gateway.bootstrap import create_production_app
from asr_gateway.config import GatewaySettings
from gateway_pipeline_fakes import PipelineVadModel
from gateway_scheduler_fakes import QueueDiscovery


class GatewayRuntimeTests(unittest.IsolatedAsyncioTestCase):
    # Required native assets fail at composition instead of serving a silently fake pipeline.
    async def test_production_requires_model_configuration(self) -> None:
        with self.assertRaisesRegex(ValueError, "vad_model_path"):
            create_production_app(GatewaySettings())

    # A failed native factory rolls back its executor before startup failure escapes.
    async def test_failed_native_startup_rolls_back(self) -> None:
        # This fails from the coordinator executor, where real model validation would run.
        def broken():
            raise ValueError("bad native asset")

        app = create_production_app(
            GatewaySettings(), native_vad_factory=broken, discovery=QueueDiscovery()
        )
        with self.assertRaisesRegex(ValueError, "bad native asset"):
            async with app.router.lifespan_context(app):
                self.fail("failed model must not serve")
        self.assertIs(app.state.lifecycle.state, GatewayState.FAILED)
        self.assertEqual(app.state.runtime.channels.channel_count, 0)
        self.assertIsNone(app.state.runtime.vad)

    # Lifespan cancellation retains a model-loading owner until native construction returns safely.
    async def test_cancelled_startup_keeps_native_owner(self) -> None:
        loop = asyncio.get_running_loop()
        model, entered, release = PipelineVadModel(loop), asyncio.Event(), threading.Event()

        # Hold synchronous construction on its native thread without blocking event-loop control.
        def load():
            loop.call_soon_threadsafe(entered.set)
            release.wait()
            return model.load()

        app = create_production_app(
            GatewaySettings(), native_vad_factory=load, discovery=QueueDiscovery()
        )

        # This owner is cancelled while awaiting the shielded native startup operation.
        async def owner():
            async with app.router.lifespan_context(app):
                self.fail("cancelled startup must not serve")

        task = asyncio.create_task(owner())
        await entered.wait()
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        self.assertEqual(model.close_count, 0)
        release.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(model.close_count, 1)
        self.assertIsNone(app.state.runtime.vad)

    # Cleanup failure remains visible while independent transport owners are still closed.
    async def test_cleanup_failure_still_closes_transports(self) -> None:
        model = PipelineVadModel(asyncio.get_running_loop())

        # Fail after the native close operation returns, never while it still accesses shared state.
        def failed_close():
            model.close_count += 1
            raise RuntimeError("test native close failure")

        model.close = failed_close
        app = create_production_app(
            GatewaySettings(), native_vad_factory=model.load, discovery=QueueDiscovery()
        )
        with self.assertRaises(ExceptionGroup):
            async with app.router.lifespan_context(app):
                pass
        self.assertIs(app.state.lifecycle.state, GatewayState.FAILED)
        self.assertTrue(app.state.runtime.http.is_closed)
        self.assertEqual(app.state.runtime.channels.channel_count, 0)
        self.assertEqual(model.close_count, 1)
