"""Verify persisted child diagnostics with in-memory process output and no services."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import run_gateway_benchmark_diagnostic as harness


class BenchmarkLogTests(unittest.IsolatedAsyncioTestCase):
    # Preserve JSON error details and plain traceback lines while extracting child identity.
    async def test_log_preserves_output_and_configuration(self) -> None:
        raw = (
            b'{"diagnostic_child_pid":123}\n'
            b'{"event":"gateway_configuration","configuration":{"max_sessions":64}}\n'
            b'{"event":"speech_pipeline_failed","exception":"VAD capacity exceeded"}\n'
            b"Traceback from native child\n"
        )
        stream = asyncio.StreamReader()
        stream.feed_data(raw)
        stream.feed_eof()
        process = SimpleNamespace(stdout=stream, returncode=0, wait=AsyncMock(return_value=0))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gateway.log"
            child = harness.Child("gateway", path)
            with patch.object(harness.asyncio, "create_subprocess_exec", return_value=process):
                await child.start(["asr_gateway.main"])
                await child.close()
            self.assertEqual(path.read_bytes(), raw)
            self.assertEqual(child.pid, 123)
            self.assertEqual(child.configuration, {"max_sessions": 64})
            self.assertEqual(child.log_bytes, len(raw))
            self.assertEqual(child.dropped_log_bytes, 0)
            self.assertTrue(child._log.closed)

    # Continue consuming after truncation so a full diagnostics file cannot block a child pipe.
    async def test_byte_ceiling_reports_dropped_output(self) -> None:
        first = json.dumps({"diagnostic_child_pid": 123}).encode() + b"\n"
        rest = b"x" * 200 + b"\nlast line\n"
        stream = asyncio.StreamReader()
        stream.feed_data(first + rest)
        stream.feed_eof()
        process = SimpleNamespace(stdout=stream, returncode=0, wait=AsyncMock(return_value=0))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "worker.log"
            child = harness.Child("worker", path)
            with (
                patch.object(harness, "LOG_LIMIT_BYTES", 128),
                patch.object(harness.asyncio, "create_subprocess_exec", return_value=process),
            ):
                await child.start(["asr_worker.main"])
                await child.close()
            self.assertEqual(path.read_bytes(), first)
            self.assertEqual(child.dropped_log_bytes, len(rest))
            self.assertEqual(child.lines[-1], "last line")

    # Existing evidence must fail before launching a process or replacing the diagnostics file.
    async def test_existing_log_prevents_child_launch(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gateway.log"
            path.write_bytes(b"earlier evidence")
            with patch.object(harness.asyncio, "create_subprocess_exec") as spawn:
                with self.assertRaises(FileExistsError):
                    await harness.Child("gateway", path).start(["asr_gateway.main"])
                spawn.assert_not_awaited()
            self.assertEqual(path.read_bytes(), b"earlier evidence")

    # A failed spawn closes the already-open output file before returning the startup failure.
    async def test_spawn_failure_closes_log(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            child = harness.Child("worker", Path(folder) / "worker.log")
            with patch.object(harness.asyncio, "create_subprocess_exec", side_effect=OSError):
                with self.assertRaises(OSError):
                    await child.start(["asr_worker.main"])
            self.assertTrue(child._log.closed)
