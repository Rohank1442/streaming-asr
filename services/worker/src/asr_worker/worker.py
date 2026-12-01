"""Worker capacity and ownership of native recognition state."""

import asyncio
import logging
from collections.abc import Callable
from functools import partial

from asr_worker.domain.errors import InferenceFailed, StreamCreationFailed, WorkerFull
from asr_worker.domain.lifecycle import WorkerLifecycle
from asr_worker.inference_executor import InferenceExecutor
from asr_worker.recognizer import Recognizer, RecognitionStream

logger = logging.getLogger(__name__)


class NativeUtterance:
    """Keep native stream state on the executor and cleanup ownership on the event loop."""

    def __init__(self) -> None:
        self._stream: RecognitionStream | None = None
        self.cleanup_task: asyncio.Task[None] | None = None

    def open(self, recognizer: Recognizer) -> None:
        if self._stream is not None:
            raise RuntimeError("native stream is already open")
        self._stream = recognizer.open_stream()

    def accept_audio(self, pcm: bytes) -> str:
        return self._require_stream().accept_audio(pcm)

    def finish(self) -> str:
        return self._require_stream().finish()

    def _require_stream(self) -> RecognitionStream:
        if self._stream is None:
            raise RuntimeError("native stream was not opened")
        return self._stream

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()


class InferenceWorker:
    """Called from one event loop. Native work runs on one dedicated thread."""

    def __init__(
        self,
        recognizer: Recognizer,
        executor: InferenceExecutor,
        capacity: int,
        lifecycle: WorkerLifecycle,
    ) -> None:
        self._recognizer = recognizer
        self._executor = executor
        self._capacity = capacity
        self._lifecycle = lifecycle
        self._active = 0
        self._cleanup: set[asyncio.Task[None]] = set()

    async def allocate(self, utterance_id: str) -> NativeUtterance:
        """Reserve capacity and open native state before handing ownership to the caller."""
        self._lifecycle.require_ready()
        if self._active >= self._capacity:
            raise WorkerFull("worker has no available recognition slots")
        utterance = NativeUtterance()
        self._active += 1
        try:
            await self._executor.run(partial(utterance.open, self._recognizer))
        except asyncio.CancelledError:
            self.start_cleanup(utterance, utterance_id)
            raise
        except Exception as exc:
            self.start_cleanup(utterance, utterance_id)
            raise StreamCreationFailed("could not open native recognition stream") from exc
        return utterance

    async def accept_audio(self, utterance: NativeUtterance, pcm: bytes) -> str:
        return await self._run_inference(partial(utterance.accept_audio, pcm))

    async def finish(self, utterance: NativeUtterance) -> str:
        return await self._run_inference(utterance.finish)

    async def _run_inference(self, operation: Callable[[], str]) -> str:
        try:
            return await self._executor.run(operation)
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
            await self._executor.run(utterance.close)
        except Exception:
            logger.exception("recognizer cleanup failed", extra={"utterance_id": utterance_id})
        finally:
            self._active -= 1

    async def wait_for_cleanup(self) -> None:
        while self._cleanup:
            await asyncio.gather(*(asyncio.shield(task) for task in self._cleanup))
