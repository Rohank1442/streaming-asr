"""Worker capacity and ownership of native recognition state."""

import asyncio
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from asr_worker.domain.errors import InferenceFailed, WorkerFull
from asr_worker.domain.lifecycle import WorkerLifecycle
from asr_worker.recognizer import Recognizer, RecognitionStream

logger = logging.getLogger(__name__)


class NativeUtterance:
    """Keep native stream state on the executor and cleanup ownership on the event loop."""

    def __init__(self) -> None:
        self._stream: RecognitionStream | None = None
        self.cleanup_task: asyncio.Task[None] | None = None

    def accept_audio(self, recognizer: Recognizer, pcm: bytes) -> str:
        if self._stream is None:
            self._stream = recognizer.open_stream()
        return self._stream.accept_audio(pcm)

    def finish(self) -> str:
        if self._stream is None:
            raise RuntimeError("native stream was not opened")
        return self._stream.finish()

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()


class InferenceWorker:
    """Called from one event loop. Native work runs on one dedicated thread."""

    def __init__(
        self,
        recognizer: Recognizer,
        executor: ThreadPoolExecutor,
        capacity: int,
        lifecycle: WorkerLifecycle,
    ) -> None:
        self._recognizer = recognizer
        self._executor = executor
        self._capacity = capacity
        self._lifecycle = lifecycle
        self._active = 0
        self._cleanup: set[asyncio.Task[None]] = set()

    def reserve(self) -> NativeUtterance:
        self._lifecycle.require_ready()
        if self._active >= self._capacity:
            raise WorkerFull("worker has no available recognition slots")
        self._active += 1
        return NativeUtterance()

    async def accept_audio(self, utterance: NativeUtterance, pcm: bytes) -> str:
        return await self._run_inference(partial(utterance.accept_audio, self._recognizer, pcm))

    async def finish(self, utterance: NativeUtterance) -> str:
        return await self._run_inference(utterance.finish)

    async def _run_inference(self, operation: Callable[[], str]) -> str:
        try:
            return await asyncio.get_running_loop().run_in_executor(self._executor, operation)
        except Exception as exc:
            raise InferenceFailed("native recognition failed") from exc

    def start_cleanup(self, utterance: NativeUtterance, utterance_id: str) -> asyncio.Task[None]:
        if utterance.cleanup_task is not None:
            return utterance.cleanup_task
        task = asyncio.create_task(self._close_and_release(utterance, utterance_id))
        utterance.cleanup_task = task
        self._cleanup.add(task)
        task.add_done_callback(self._cleanup.discard)
        return task

    async def _close_and_release(self, utterance: NativeUtterance, utterance_id: str) -> None:
        try:
            # The executor runs this after any in-flight native work for the utterance.
            await asyncio.get_running_loop().run_in_executor(self._executor, utterance.close)
        except Exception:
            logger.exception("recognizer cleanup failed", extra={"utterance_id": utterance_id})
        finally:
            self._active -= 1

    async def wait_for_cleanup(self) -> None:
        while self._cleanup:
            await asyncio.gather(*self._cleanup)
