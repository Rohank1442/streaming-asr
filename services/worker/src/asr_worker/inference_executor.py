"""Submit native recognition work from one event loop to one dedicated thread."""

import asyncio
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from types import TracebackType
from typing import Self, TypeVar

Result = TypeVar("Result")
logger = logging.getLogger(__name__)


class InferenceExecutor:
    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-native")
        self._slot = asyncio.Lock()
        self._active_since: float | None = None

    @property
    def active_since(self) -> float | None:
        """Monotonic time of an outstanding native submission, or None when idle."""
        return self._active_since

    async def __aenter__(self) -> Self:
        logger.info(
            "one dedicated thread owns model loading and all native stream operations",
            extra={"event": "executor_started"},
        )
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        # Reject further submissions and wait on the event loop for any active call.
        self._pool.shutdown(wait=False)
        async with self._slot:
            pass
        logger.info("native executor drained", extra={"event": "executor_stopped"})

    async def run(self, operation: Callable[[], Result]) -> Result:
        logger.debug(
            "requesting exclusive executor slot", extra={"event": "executor_slot_requested"}
        )
        await self._slot.acquire()
        return await self._submit(operation)

    async def run_prepared(
        self, prepare: Callable[[], Callable[[], Result] | None]
    ) -> Result | None:
        """Choose work on the event loop once the native slot is available."""
        logger.debug(
            "requesting executor slot before selecting the next batch",
            extra={"event": "executor_slot_requested"},
        )
        await self._slot.acquire()
        try:
            operation = prepare()
        except BaseException:
            self._slot.release()
            raise
        if operation is None:
            self._slot.release()
            return None
        return await self._submit(operation)

    async def _submit(self, operation: Callable[[], Result]) -> Result:
        loop = asyncio.get_running_loop()
        try:
            # Preserve the worker instance context in logs emitted by the native thread.
            pending = loop.run_in_executor(
                self._pool, copy_context().run, self._run_native, operation
            )
        except BaseException:
            self._slot.release()
            raise
        self._active_since = loop.time()

        # A canceled caller can exit while the native call still owns the slot.
        pending.add_done_callback(self._release_slot)
        return await asyncio.shield(pending)

    @staticmethod
    def _run_native(operation: Callable[[], Result]) -> Result:
        target = getattr(operation, "func", operation)
        name = getattr(target, "__qualname__", type(target).__name__)
        context = {"operation": name}
        logger.debug("native call started", extra={**context, "event": "native_call_started"})
        started = time.perf_counter()
        try:
            result = operation()
        except BaseException:
            logger.exception("native call failed", extra={**context, "event": "native_call_failed"})
            raise
        logger.debug(
            "native call returned; releasing the executor slot on the event loop",
            extra={
                **context,
                "event": "native_call_finished",
                "execution_seconds": time.perf_counter() - started,
            },
        )
        return result

    def _release_slot(self, pending: asyncio.Future[Result]) -> None:
        self._active_since = None
        self._slot.release()
        if not pending.cancelled():
            # Retrieve failures even if the caller canceled before seeing the result.
            pending.exception()
