"""Check histogram exposition and log correlation."""

import json
import logging
import unittest

from asr_worker.domain.lifecycle import WorkerState
from asr_worker.log_context import worker_instance_id
from asr_worker.main import JsonFormatter
from asr_worker.metrics import WorkerMetrics
from asr_worker.worker import WorkerStatus


class WorkerMetricsTests(unittest.TestCase):
    def test_histogram_buckets_are_cumulative_and_include_overflow(self) -> None:
        metrics = WorkerMetrics()
        for sample in (0.001, 0.002, 61.0):
            metrics.first_partial(sample)
        metrics.batch_started(2, (0.0, 0.01))
        metrics.batch_finished(2, 0.02, succeeded=False)
        metrics.native_stall()
        text = metrics.render(
            WorkerStatus(WorkerState.READY, 4, 2, 640, 1, 2),
            native_in_flight_seconds=0.1,
        )
        for sample in (
            'asr_worker_first_partial_seconds_bucket{le="0.001"} 1',
            'asr_worker_first_partial_seconds_bucket{le="0.005"} 2',
            'asr_worker_first_partial_seconds_bucket{le="60"} 2',
            'asr_worker_first_partial_seconds_bucket{le="+Inf"} 3',
            "asr_worker_first_partial_seconds_count 3",
            "asr_worker_pending_audio_bytes 640",
            "asr_worker_native_stalls_total 1",
            "asr_worker_decoded_stream_steps_total 0",
            'asr_worker_decode_batches_total{outcome="error"} 1',
        ):
            self.assertIn(sample + "\n", text)

    def test_json_logs_inherit_instance_and_keep_utterance_context(self) -> None:
        token = worker_instance_id.set("worker-test")
        try:
            record = logging.LogRecord("test", logging.DEBUG, __file__, 1, "buffered", (), None)
            record.__dict__.update(
                event="audio_buffered", utterance_id="stream-7", pending_audio_bytes=640
            )
            message = json.loads(JsonFormatter().format(record))
        finally:
            worker_instance_id.reset(token)
        self.assertEqual(message["instance_id"], "worker-test")
        self.assertEqual(message["utterance_id"], "stream-7")
        self.assertEqual(message["event"], "audio_buffered")
        self.assertEqual(message["pending_audio_bytes"], 640)
        self.assertEqual(message["thread"], record.threadName)
        self.assertEqual(message["source"], f"{record.module}.{record.funcName}:1")
