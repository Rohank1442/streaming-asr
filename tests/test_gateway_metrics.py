"""Check fixed metric cardinality, real resource accounting and safe process sampling."""

import asyncio
import unittest
from unittest.mock import patch

from asr_gateway.application.audio_buffer import AudioBudget
from asr_gateway.domain.protocol import SessionError
from asr_gateway.infrastructure.process_stats import resident_bytes
from asr_gateway.metrics import GatewayMetrics
from asr_gateway.transport.outbound import OutboundWriter


class GatewayMetricsTests(unittest.IsolatedAsyncioTestCase):
    # Unknown status values map to a single fixed label instead of retaining external strings.
    async def test_fixed_labels_and_histogram_buckets(self) -> None:
        metrics = GatewayMetrics()
        for index in range(100):
            metrics.inc("rpc_outcomes", f"unknown-{index}")
        metrics.observe("allocation_seconds", 0.1)
        body = metrics.render({"ready": 1})
        self.assertIn('asr_gateway_rpc_outcomes_total{outcome="other"} 100', body)
        self.assertNotIn("unknown-", body)
        self.assertIn("asr_gateway_allocation_seconds_count 1", body)
        for invalid in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                metrics.observe("allocation_seconds", invalid)

    # Queued and in-flight outbound bytes remain charged until send cancellation actually exits.
    async def test_outbound_metrics_include_in_flight(self) -> None:
        metrics, entered, gate = GatewayMetrics(), asyncio.Event(), asyncio.Event()

        # Explicitly hold a network-like send without blocking the event loop.
        async def send(text):
            entered.set()
            await gate.wait()

        writer = OutboundWriter(send, 2, 4096, 1, metrics=metrics)
        writer.publish({"type": "partial", "text": "one"})
        writer.publish({"type": "final", "text": "two"})
        task = asyncio.create_task(writer.run())
        await entered.wait()
        self.assertEqual(metrics.outbound_messages, 2)
        writer.close()
        self.assertEqual(metrics.outbound_messages, 1)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.assertEqual((metrics.outbound_messages, metrics.outbound_bytes), (0, 0))

    # Queue exhaustion records one bounded error and does not change existing ownership.
    async def test_output_overflow_is_observable(self) -> None:
        metrics = GatewayMetrics()
        writer = OutboundWriter(lambda text: asyncio.sleep(0), 1, 1024, 1, metrics=metrics)
        writer.publish({"type": "partial", "text": "one"})
        with self.assertRaises(SessionError):
            writer.publish({"type": "final", "text": "two"})
        self.assertIn('outcome="resource_exhausted"} 1', metrics.render({}))
        writer.close()
        self.assertEqual(metrics.outbound_messages, 0)

    # Audio age follows retained backing blocks, not an ever-growing session age.
    async def test_audio_age_retires_with_last_shared_lease(self) -> None:
        budget = AudioBudget(32000, 32000)
        account = budget.open_session("session")
        with patch("asr_gateway.application.audio_buffer.monotonic", return_value=10):
            first = account.own(0, b"ab")
        held = first.fork()
        first.close()
        with patch("asr_gateway.application.audio_buffer.monotonic", return_value=12):
            second = account.own(1, b"cd")
            self.assertEqual(budget.oldest_age_seconds, 2)
            held.close()
            self.assertEqual(budget.oldest_age_seconds, 0)
        second.close()
        account.close()
        self.assertEqual((budget.oldest_age_seconds, budget._retained_at), (0, {}))

    # Failed/unsupported RSS queries are explicit absence; a supported query returns current bytes.
    async def test_process_rss_query(self) -> None:
        value = await asyncio.to_thread(resident_bytes)
        self.assertTrue(value is None or value > 0)
