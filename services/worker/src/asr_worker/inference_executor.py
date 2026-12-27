"""Run all native recognizer operations on one dedicated thread.

The event loop submits model and stream work here instead of running Sherpa
calls itself. An exclusive slot keeps operations ordered and stays occupied
until a native call finishes, even if its waiting coroutine is cancelled.
"""

import asyncio
import logging
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from functools import partial
from types import TracebackType
from typing import Self, TypeVar

from asr_contracts.allocation_diagnostics import AllocationTrace

Result = TypeVar("Result")
logger = logging.getLogger(__name__)


class InferenceExecutor:
    # Create one native thread and an asyncio submission lock. This executor serializes model
    # loading and every native stream operation.
    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-native")
        self._slot = asyncio.Lock()
        self._active_since: float | None = None

    # Expose the outstanding native submission's start time so the watchdog and metrics can measure
    # progress without entering the executor.
    @property
    def active_since(self) -> float | None:
        """Monotonic time of an outstanding native submission, or None when idle."""
        return self._active_since

    # Enter bootstrap's managed executor lifetime and log its ownership of native operations.
    async def __aenter__(self) -> Self:
        logger.info(
            "one dedicated thread owns model loading and all native stream operations",
            extra={"event": "executor_started"},
        )
        return self

    # Reject new submissions and wait for the active slot to drain when bootstrap closes the
    # executor.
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

    # Wait for the exclusive native slot, then submit a prepared operation such as stream opening,
    # audio feeding, or closure.
    async def run(
        self, operation: Callable[[], Result], *, allocation_trace: AllocationTrace | None = None
    ) -> Result:
        logger.debug(
            "requesting exclusive executor slot", extra={"event": "executor_slot_requested"}
        )
        if allocation_trace is not None:
            allocation_trace.mark("executor_slot_requested")
            allocation_trace.details["executor_busy"] = self._slot.locked()
        await self._slot.acquire()
        if allocation_trace is not None:
            allocation_trace.mark("executor_slot_acquired")
        return await self._submit(operation, allocation_trace=allocation_trace)

    # Acquire the slot before selecting work on the event loop. The coordinator uses this to avoid
    # selecting a batch while another native call owns the executor.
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

    # Submit native work with copied log context and shield it from caller cancellation. Its
    # completion callback retains the slot until native execution returns.
    async def _submit(
        self, operation: Callable[[], Result], *, allocation_trace: AllocationTrace | None = None
    ) -> Result:
        loop = asyncio.get_running_loop()
        try:
            # Preserve the worker instance context in logs emitted by the native thread.
            if allocation_trace is not None:
                allocation_trace.mark("executor_submitted")
            pending = loop.run_in_executor(
                self._pool, copy_context().run, self._run_native, operation
            )
        except BaseException:
            self._slot.release()
            raise
        self._active_since = loop.time()

        # A canceled caller can exit while the native call still owns the slot.
        if allocation_trace is None:
            pending.add_done_callback(self._release_slot)
        else:
            pending.add_done_callback(
                partial(self._release_slot, allocation_trace=allocation_trace)
            )
        return await asyncio.shield(pending)

    # Execute the supplied callable on the native thread while logging its operation, duration, and
    # failures for the runtime trace.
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

    # Clear watchdog timing and release the submission lock only when the native future completes,
    # including after its caller has canceled.
    def _release_slot(
        self, pending: asyncio.Future[Result], *, allocation_trace: AllocationTrace | None = None
    ) -> None:
        if allocation_trace is not None:
            allocation_trace.mark("executor_future_observed")
        self._active_since = None
        self._slot.release()
        if not pending.cancelled():
            # Retrieve failures even if the caller canceled before seeing the result.
            pending.exception()
