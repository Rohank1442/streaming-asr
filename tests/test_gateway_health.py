"""Check HTTP health semantics through the actual ASGI app with fake readiness."""

import unittest

import httpx
from asr_gateway.application.lifecycle import DependencyReadiness
from asr_gateway.bootstrap import create_app
from asr_gateway.main import JsonFormatter


class GatewayHealthTests(unittest.IsolatedAsyncioTestCase):
    async def test_unintegrated_app_is_live_but_explicitly_not_ready(self) -> None:
        app = create_app()
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
            ) as client:
                live, ready = await client.get("/health/live"), await client.get("/health/ready")
                self.assertEqual((live.status_code, ready.status_code), (200, 503))
                self.assertEqual(
                    ready.json()["reasons"],
                    [
                        "vad_not_ready",
                        "discovery_not_synchronized",
                        "no_eligible_workers",
                    ],
                )
                self.assertEqual((await client.get("/v1/asr/stream")).status_code, 404)

    async def test_health_follows_dependency_and_shutdown_transitions(self) -> None:
        app = create_app()
        runtime = app.state.lifecycle
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test", trust_env=False
            ) as client:
                runtime.update_dependencies(DependencyReadiness(True, True, 1))
                self.assertEqual((await client.get("/health/ready")).status_code, 200)
                runtime.update_dependencies(DependencyReadiness(True, False, 1))
                self.assertEqual((await client.get("/health/ready")).status_code, 503)
                runtime.begin_draining()
                self.assertEqual((await client.get("/health/live")).status_code, 200)
                self.assertEqual((await client.get("/health/ready")).status_code, 503)
        self.assertFalse(runtime.status().live)

    async def test_application_instances_have_separate_ownership(self) -> None:
        first, second = create_app(), create_app()
        async with first.router.lifespan_context(first), second.router.lifespan_context(second):
            first.state.lifecycle.update_dependencies(DependencyReadiness(True, True, 1))
            self.assertTrue(first.state.lifecycle.status().ready)
            self.assertFalse(second.state.lifecycle.status().ready)
            self.assertNotEqual(
                first.state.lifecycle.instance_id, second.state.lifecycle.instance_id
            )

    async def test_json_formatter_preserves_lifecycle_context(self) -> None:
        import json
        import logging

        record = logging.makeLogRecord(
            {
                "msg": "gateway_started",
                "levelname": "INFO",
                "event": "gateway_started",
                "gateway_instance_id": "g1",
                "state": "serving",
                "ready": False,
            }
        )
        payload = json.loads(JsonFormatter().format(record))
        self.assertEqual(payload["gateway_instance_id"], "g1")
        self.assertFalse(payload["ready"])
