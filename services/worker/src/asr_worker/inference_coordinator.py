"""Coordinate native inference for multiple admitted utterances.

Keep one pending operation per utterance and a FIFO queue of streams ready for
decoding on the event loop. Submit native feed, readiness, and batched decode
operations to the executor, then return each transcript to its waiting caller.
"""

import asyncio
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial

from asr_contracts.allocation_diagnostics import AllocationTrace

from asr_worker.domain.errors import InferenceFailed
from asr_worker.inference_executor import InferenceExecutor
from asr_worker.metrics import WorkerMetrics
from asr_worker.recognizer import BatchRecognitionStream, BatchRecognizer
from asr_worker.scheduling.batch_policy import FifoBatchPolicy
from asr_worker.scheduling.ready_queue import ReadyQueue

logger = logging.getLogger(__name__)


class NativeUtterance:
    """A reservation handle with native state accessed only on the executor."""

    # Create a reservation handle that connects an utterance ID to its native stream, finalization
    # flag, and owned cleanup task.
    def __init__(self, utterance_id: str = "") -> None:
        self.utterance_id = utterance_id
        self._stream: BatchRecognitionStream | None = None
        self.finalizing = False
        self.cleanup_task: asyncio.Task[None] | None = None
        self.allocation_trace: AllocationTrace | None = None

    # Create this utterance's native stream on the executor. Admission waits for this operation
    # before allowing acceptance.
    def open(self, recognizer: BatchRecognizer) -> None:
        if self._stream is not None:
            raise RuntimeError("native stream is already open")
        trace = self.allocation_trace
        if trace is not None:
            trace.mark("native_open_started")
        outcome = "ok"
        try:
            self._stream = recognizer.open_stream()
        except BaseException as exc:
            outcome = type(exc).__name__
            raise
        finally:
            if trace is not None:
                trace.mark("native_open_returned")
                # The acceptance or cleanup owner emits this snapshot on the event loop.
                # Avoid synchronous diagnostic logging on the native thread itself.
                trace.details["native_outcome"] = outcome
        logger.debug(
            "native stream created for this utterance",
            extra={"event": "native_stream_opened", "utterance_id": self.utterance_id},
        )

    # Require an open native stream before feed, decode, or result operations access its state on
    # the executor.
    def require_stream(self) -> BatchRecognitionStream:
        if self._stream is None:
            raise RuntimeError("native stream was not opened")
        return self._stream

    # Detach and close native state on the executor. Clearing the handle makes repeated close calls
    # safe.
    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()
            logger.debug(
                "native stream closed; capacity can now be released",
                extra={"event": "native_stream_closed", "utterance_id": self.utterance_id},
            )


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

    # Connect the recognizer, executor, and batch policy, and initialize the event loop's ready
    # queue and waiting operations.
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

    # Expose how many native streams await a decode batch for worker status and metrics.
    @property
    def ready_queue_depth(self) -> int:
        return len(self._ready)

    # Expose the number of streams in the currently submitted decode batch for load reporting.
    @property
    def active_batch_size(self) -> int:
        return self._active_batch_size

    # Submit native stream creation through the exclusive executor as part of
    # InferenceWorker.allocate().
    async def open(self, utterance: NativeUtterance) -> None:
        logger.debug(
            "waiting for executor to create a native stream before acceptance",
            extra={"event": "native_stream_open_requested", "utterance_id": utterance.utterance_id},
        )
        await self._executor.run(
            partial(utterance.open, self._recognizer), allocation_trace=utterance.allocation_trace
        )
        if utterance.allocation_trace is not None:
            utterance.allocation_trace.mark("native_open_resumed")

    # Process one dequeued PCM chunk and wait until its ready decode work drains, returning the
    # snapshot used for partial emission.
    async def accept_audio(self, utterance: NativeUtterance, pcm: bytes) -> str:
        return await self._process(
            utterance, partial(self._feed_audio, utterance, pcm), finalizing=False
        )

    # Finish native input and drain remaining tail work through the same scheduling path before
    # returning the final snapshot.
    async def finish(self, utterance: NativeUtterance) -> str:
        logger.info(
            "pending audio drained; finishing native input and decoding remaining tail",
            extra={"event": "native_finalization_started", "utterance_id": utterance.utterance_id},
        )
        return await self._process(
            utterance, partial(self._finish_input, utterance), finalizing=True
        )

    # Track one pending operation per utterance, perform native preparation, and queue ready work.
    # Wait for its future while the dispatcher advances shared batches.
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

    # Remove queued membership and cancel the waiting operation when processing ends or cleanup
    # begins. Already submitted native work retains executor ownership.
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

    # Serialize native stream closure behind any active executor call so cleanup cannot free state
    # still used by inference.
    async def close(self, utterance: NativeUtterance) -> None:
        await self._executor.run(utterance.close)

    # Wait for the current dispatcher to exit before bootstrap completes worker shutdown.
    async def wait_for_idle(self) -> None:
        if self._dispatcher is not None:
            await asyncio.shield(self._dispatcher)

    # Feed one PCM chunk and check native readiness on the executor. The result tells _process()
    # whether to enqueue decoding.
    @staticmethod
    def _feed_audio(utterance: NativeUtterance, pcm: bytes) -> _DecodeResult:
        stream = utterance.require_stream()
        stream.feed_audio(pcm)
        ready = stream.is_ready()
        logger.debug(
            "PCM fed to native stream; readiness determines whether decode work is queued",
            extra={
                "event": "native_audio_fed",
                "utterance_id": utterance.utterance_id,
                "audio_bytes": len(pcm),
                "ready": ready,
            },
        )
        return _DecodeResult(ready=ready)

    # Add adapter tail padding, mark native input finished, and report readiness or the final
    # snapshot to the finalization path.
    @staticmethod
    def _finish_input(utterance: NativeUtterance) -> _DecodeResult:
        stream = utterance.require_stream()
        stream.finish_input()
        ready = stream.is_ready()
        logger.debug(
            "native tail padding added and input marked finished",
            extra={
                "event": "native_input_finished",
                "utterance_id": utterance.utterance_id,
                "ready": ready,
            },
        )
        if ready:
            return _DecodeResult(ready=True)
        return _DecodeResult(text=stream.get_result())

    # Enqueue the stream once, record queue-entry time, and wake or start the dispatcher when native
    # work becomes available.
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

    # Drive the ready queue until empty, respecting the batch wait policy and submitting one decode
    # batch at a time.
    async def _dispatch(self) -> None:
        loop = asyncio.get_running_loop()
        try:
            while self._ready:
                now = loop.time()
                dispatch_at = self._policy.next_dispatch_at(self._ready, now=now)
                if dispatch_at is not None and dispatch_at > now:
                    logger.debug(
                        "waiting up to %.3f ms for more ready streams",
                        (dispatch_at - now) * 1_000,
                        extra={"event": "batch_waiting", "ready_queue_depth": len(self._ready)},
                    )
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

    # Select and execute a batch, record timing, then requeue still-ready streams or complete each
    # utterance's waiting future.
    async def _run_batch(self) -> None:
        loop = asyncio.get_running_loop()
        selected: list[tuple[NativeUtterance, _DecodeWork]] = []
        dispatched_at: float | None = None
        succeeded = False

        # Choose valid queued work on the event loop only after the executor slot is acquired.
        # Return the native decode callable for that exact selection.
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
                            "utterance_ids": [handle.utterance_id for handle, _ in selected],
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
                logger.debug(
                    "discarding batch result because its caller has finished or cancelled",
                    extra={"event": "decode_result_discarded", "utterance_id": handle.utterance_id},
                )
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

    # Run one shared decode step on the native thread and read each stream's text and readiness for
    # the event loop to route.
    def _decode_batch(self, handles: Sequence[NativeUtterance]) -> list[_DecodeResult]:
        streams = [handle.require_stream() for handle in handles]
        self._recognizer.decode_batch(streams)
        results: list[_DecodeResult] = []
        for handle, stream in zip(handles, streams, strict=True):
            try:
                result = _DecodeResult(text=stream.get_result(), ready=stream.is_ready())
                results.append(result)
                logger.debug(
                    "decode step result read; ready streams return to the FIFO queue",
                    extra={
                        "event": "native_result_read",
                        "utterance_id": handle.utterance_id,
                        "ready": result.ready,
                        "text_length": len(result.text),
                    },
                )
            except Exception as exc:
                results.append(_DecodeResult(error=exc))
        return results

    # Deliver a native error through the pending future so its utterance fails through the normal
    # application and transport cleanup path.
    @staticmethod
    def _fail(work: _DecodeWork, message: str, cause: Exception) -> None:
        if not work.result.done():
            failure = InferenceFailed(message)
            failure.__cause__ = cause
            work.result.set_exception(failure)
