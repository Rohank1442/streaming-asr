"""Schedule audio decoding across utterances on one native executor."""

import asyncio
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

from asr_worker.domain.errors import InferenceFailed
from asr_worker.inference_executor import InferenceExecutor
from asr_worker.metrics import WorkerMetrics
from asr_worker.recognizer import BatchRecognizer, BatchRecognitionStream
from asr_worker.scheduling.batch_policy import FifoBatchPolicy
from asr_worker.scheduling.ready_queue import ReadyQueue

logger = logging.getLogger(__name__)


class NativeUtterance:
    """A reservation handle with native state accessed only on the executor."""

    def __init__(self, utterance_id: str = "") -> None:
        self.utterance_id = utterance_id
        self._stream: BatchRecognitionStream | None = None
        self.finalizing = False
        self.cleanup_task: asyncio.Task[None] | None = None

    def open(self, recognizer: BatchRecognizer) -> None:
        if self._stream is not None:
            raise RuntimeError("native stream is already open")
        self._stream = recognizer.open_stream()

    def require_stream(self) -> BatchRecognitionStream:
        if self._stream is None:
            raise RuntimeError("native stream was not opened")
        return self._stream

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()


@dataclass(slots=True)
class _DecodeWork:
    result: asyncio.Future[str]
    latest: str = ""
    ready_at: float = 0.0


@dataclass(frozen=True, slots=True)
class _DecodeResult:
    text: str = ""
    ready: bool = False
    error: Exception | None = None


class InferenceCoordinator:
    """Own the ready queue and one outstanding operation per utterance on the event loop."""

    def __init__(
        self,
        recognizer: BatchRecognizer,
        executor: InferenceExecutor,
        policy: FifoBatchPolicy,
        metrics: WorkerMetrics | None = None,
    ) -> None:
        self._recognizer = recognizer
        self._executor = executor
        self._policy = policy
        self._metrics = metrics
        self._ready: ReadyQueue[NativeUtterance] = ReadyQueue()
        self._pending: dict[NativeUtterance, _DecodeWork] = {}
        self._changed = asyncio.Event()
        self._dispatcher: asyncio.Task[None] | None = None
        self._active_batch_size = 0

    @property
    def ready_queue_depth(self) -> int:
        return len(self._ready)

    @property
    def active_batch_size(self) -> int:
        return self._active_batch_size

    async def open(self, utterance: NativeUtterance) -> None:
        await self._executor.run(partial(utterance.open, self._recognizer))

    async def accept_audio(self, utterance: NativeUtterance, pcm: bytes) -> str:
        return await self._process(
            utterance, partial(self._feed_audio, utterance, pcm), finalizing=False
        )

    async def finish(self, utterance: NativeUtterance) -> str:
        return await self._process(
            utterance, partial(self._finish_input, utterance), finalizing=True
        )

    async def _process(
        self,
        utterance: NativeUtterance,
        prepare: Callable[[], _DecodeResult],
        *,
        finalizing: bool,
    ) -> str:
        if utterance.cleanup_task is not None or utterance.finalizing or utterance in self._pending:
            raise InferenceFailed("utterance cannot start another inference operation")
        if finalizing:
            utterance.finalizing = True
        loop = asyncio.get_running_loop()
        work = _DecodeWork(loop.create_future())
        self._pending[utterance] = work
        try:
            try:
                result = await self._executor.run(prepare)
            except Exception as exc:
                message = (
                    "native recognition finalization failed"
                    if finalizing
                    else "native audio feed or readiness check failed"
                )
                raise InferenceFailed(message) from exc

            if not work.result.done():
                if result.ready:
                    self._mark_ready(utterance, now=loop.time())
                else:
                    work.result.set_result(result.text)
            return await work.result
        finally:
            if self._pending.get(utterance) is work:
                self.discard(utterance)

    def discard(self, utterance: NativeUtterance) -> None:
        if self._ready.discard(utterance):
            self._changed.set()
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "utterance removed from ready queue",
                    extra={
                        "event": "ready_queue_discarded",
                        "utterance_id": utterance.utterance_id,
                        "ready_queue_depth": len(self._ready),
                    },
                )
        work = self._pending.pop(utterance, None)
        if work is not None:
            work.result.cancel()

    async def close(self, utterance: NativeUtterance) -> None:
        await self._executor.run(utterance.close)

    async def wait_for_idle(self) -> None:
        if self._dispatcher is not None:
            await asyncio.shield(self._dispatcher)

    @staticmethod
    def _feed_audio(utterance: NativeUtterance, pcm: bytes) -> _DecodeResult:
        stream = utterance.require_stream()
        stream.feed_audio(pcm)
        return _DecodeResult(ready=stream.is_ready())

    @staticmethod
    def _finish_input(utterance: NativeUtterance) -> _DecodeResult:
        stream = utterance.require_stream()
        stream.finish_input()
        if stream.is_ready():
            return _DecodeResult(ready=True)
        return _DecodeResult(text=stream.get_result())

    def _mark_ready(self, utterance: NativeUtterance, *, now: float) -> None:
        if not self._ready.enqueue(utterance, ready_at=now):
            return
        self._pending[utterance].ready_at = now
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "utterance ready for decode",
                extra={
                    "event": "utterance_ready",
                    "utterance_id": utterance.utterance_id,
                    "ready_queue_depth": len(self._ready),
                },
            )
        self._changed.set()
        if self._dispatcher is None:
            self._dispatcher = asyncio.create_task(self._dispatch())

    async def _dispatch(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            while self._ready:
                now = loop.time()
                dispatch_at = self._policy.next_dispatch_at(self._ready, now=now)
                if dispatch_at is not None and dispatch_at > now:
                    self._changed.clear()
                    try:
                        async with asyncio.timeout_at(dispatch_at):
                            await self._changed.wait()
                    except TimeoutError:
                        pass
                else:
                    await self._run_batch()
        finally:
            self._dispatcher = None

    async def _run_batch(self) -> None:
        loop = asyncio.get_running_loop()
        selected: list[tuple[NativeUtterance, _DecodeWork]] = []
        dispatched_at: float | None = None
        succeeded = False

        def prepare() -> Callable[[], list[_DecodeResult]] | None:
            nonlocal dispatched_at
            now = loop.time()
            for handle in self._policy.take_batch(self._ready, now=now):
                work = self._pending[handle]
                if not work.result.done():
                    selected.append((handle, work))
            if not selected:
                return None
            self._active_batch_size = len(selected)
            if self._metrics is not None:
                self._metrics.batch_started(
                    len(selected), (now - work.ready_at for _, work in selected)
                )
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "decode batch dispatched",
                    extra={
                        "event": "batch_dispatched",
                        "batch_size": len(selected),
                        "utterance_ids": [handle.utterance_id for handle, _ in selected],
                        "ready_queue_depth": len(self._ready),
                    },
                )
            dispatched_at = loop.time()
            return partial(self._decode_batch, [handle for handle, _ in selected])

        try:
            results = await self._executor.run_prepared(prepare)
            succeeded = results is not None
        except Exception as exc:
            for _, work in selected:
                self._fail(work, "native batch decode failed", exc)
            return
        finally:
            if dispatched_at is not None:
                elapsed = loop.time() - dispatched_at
                if self._metrics is not None:
                    self._metrics.batch_finished(len(selected), elapsed, succeeded=succeeded)
                if logger.isEnabledFor(logging.DEBUG):
                    logger.debug(
                        "decode batch returned",
                        extra={
                            "event": "batch_finished",
                            "batch_size": len(selected),
                            "execution_seconds": elapsed,
                            "outcome": "ok" if succeeded else "error",
                        },
                    )
            self._active_batch_size = 0
        if results is None:
            return

        ready_at = loop.time()
        for (handle, work), result in zip(selected, results, strict=True):
            if work.result.done():
                continue
            if result.error is not None:
                self._fail(work, "native transcript or readiness check failed", result.error)
                continue
            if handle.finalizing or result.text:
                work.latest = result.text
            if result.ready:
                self._mark_ready(handle, now=ready_at)
            else:
                work.result.set_result(work.latest)

    def _decode_batch(self, handles: Sequence[NativeUtterance]) -> list[_DecodeResult]:
        streams = [handle.require_stream() for handle in handles]
        self._recognizer.decode_batch(streams)
        results: list[_DecodeResult] = []
        for stream in streams:
            try:
                results.append(_DecodeResult(text=stream.get_result(), ready=stream.is_ready()))
            except Exception as exc:
                results.append(_DecodeResult(error=exc))
        return results

    @staticmethod
    def _fail(work: _DecodeWork, message: str, cause: Exception) -> None:
        if not work.result.done():
            failure = InferenceFailed(message)
            failure.__cause__ = cause
            work.result.set_exception(failure)
