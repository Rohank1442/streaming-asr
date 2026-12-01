"""Submit native recognition work from one event loop to one dedicated thread."""

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from types import TracebackType
from typing import Self, TypeVar

Result = TypeVar("Result")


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

    async def run(self, operation: Callable[[], Result]) -> Result:
        await self._slot.acquire()
        return await self._submit(operation)

    async def run_prepared(
        self, prepare: Callable[[], Callable[[], Result] | None]
    ) -> Result | None:
        """Choose work on the event loop once the native slot is available."""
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
            pending = loop.run_in_executor(self._pool, operation)
        except BaseException:
            self._slot.release()
            raise
        self._active_since = loop.time()

        # A canceled caller can exit while the native call still owns the slot.
        pending.add_done_callback(self._release_slot)
        return await asyncio.shield(pending)

    def _release_slot(self, pending: asyncio.Future[Result]) -> None:
        self._active_since = None
        self._slot.release()
        if not pending.cancelled():
            # Retrieve failures even if the caller canceled before seeing the result.
            pending.exception()
