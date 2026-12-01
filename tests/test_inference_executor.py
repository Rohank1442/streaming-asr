"""Verify the submission gate without a model or network."""

import asyncio
import unittest
from threading import Event, get_ident
from unittest.mock import Mock, patch

from asr_worker.inference_executor import InferenceExecutor


class InferenceExecutorTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancellation_keeps_slot_until_native_call_returns(self) -> None:
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        unblock = Event()
        calls: list[tuple[str, int]] = []
        canceled_call = Mock()

        def first_call() -> None:
            calls.append(("start", get_ident()))
            loop.call_soon_threadsafe(started.set)
            if not unblock.wait(5):
                raise TimeoutError("test did not unblock the executor")
            calls.append(("return", get_ident()))

        def next_call() -> str:
            calls.append(("next", get_ident()))
            return "done"

        async with InferenceExecutor() as executor:
            with patch.object(loop, "run_in_executor", wraps=loop.run_in_executor) as submit:
                running = asyncio.create_task(executor.run(first_call))
                try:
                    await asyncio.wait_for(started.wait(), 2)
                    started_at = executor.active_since
                    self.assertIsNotNone(started_at)
                    running.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await running
                    self.assertEqual(executor.active_since, started_at)

                    waiting = asyncio.create_task(executor.run(canceled_call))
                    following = asyncio.create_task(executor.run(next_call))
                    # Give both tasks a turn to reach the submission gate.
                    await asyncio.sleep(0)
                    submit.assert_called_once()
                    waiting.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await waiting
                finally:
                    unblock.set()

                self.assertEqual(await asyncio.wait_for(following, 2), "done")
                self.assertIsNone(executor.active_since)
                self.assertEqual(submit.call_count, 2)

        canceled_call.assert_not_called()
        self.assertEqual([name for name, _ in calls], ["start", "return", "next"])
        self.assertEqual(len({thread_id for _, thread_id in calls}), 1)
        self.assertNotEqual(calls[0][1], get_ident())

    async def test_native_failure_releases_submission_slot(self) -> None:
        def fail() -> None:
            raise ValueError("native error")

        async with InferenceExecutor() as executor:
            with self.assertRaisesRegex(ValueError, "native error"):
                await executor.run(fail)
            self.assertEqual(await asyncio.wait_for(executor.run(lambda: "next"), 2), "next")

    async def test_preparation_waits_for_slot_and_can_skip_native_submission(self) -> None:
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        unblock = Event()
        prepare = Mock(return_value=None)

        def running_call() -> None:
            loop.call_soon_threadsafe(started.set)
            if not unblock.wait(5):
                raise TimeoutError("test did not unblock the executor")

        async with InferenceExecutor() as executor:
            with patch.object(loop, "run_in_executor", wraps=loop.run_in_executor) as submit:
                active = asyncio.create_task(executor.run(running_call))
                try:
                    await asyncio.wait_for(started.wait(), 2)
                    waiting = asyncio.create_task(executor.run_prepared(prepare))
                    await asyncio.sleep(0)
                    prepare.assert_not_called()
                finally:
                    unblock.set()
                await active
                self.assertIsNone(await asyncio.wait_for(waiting, 2))
                prepare.assert_called_once_with()
                submit.assert_called_once()
            self.assertEqual(await asyncio.wait_for(executor.run(lambda: "next"), 2), "next")
