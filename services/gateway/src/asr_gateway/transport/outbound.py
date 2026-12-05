"""Serialize one session's output through a bounded queue and one writer task.

Count serialized UTF-8 bytes and messages until send completes, including the
in-flight event. Overflow or a slow writer fails explicitly, never drops finals.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable
from time import monotonic

from asr_gateway.domain.protocol import Event, SessionError
from asr_gateway.metrics import GatewayMetrics


class OutboundWriter:
    # Inject the actual send operation so timeout/backpressure tests need no real socket.
    def __init__(
        self,
        send: Callable[[str], Awaitable[None]],
        max_messages: int,
        max_bytes: int,
        timeout: float,
        *,
        metrics: GatewayMetrics | None = None,
    ) -> None:
        self._send, self._max_messages, self._max_bytes = send, max_messages, max_bytes
        self._timeout = timeout
        self.metrics = metrics
        self._queue: asyncio.Queue[tuple[str, int]] = asyncio.Queue(maxsize=max_messages)
        self.pending_messages = 0
        self.pending_bytes = 0
        self._closed = False

    # Reserve both ceilings without awaiting; event-loop publishers cannot race the counters.
    def publish(self, event: Event) -> None:
        if self._closed:
            raise SessionError("CANCELLED", "session output is closed")
        text = json.dumps(event, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        size = len(text.encode("utf-8"))
        if (
            self.pending_messages >= self._max_messages
            or self.pending_bytes + size > self._max_bytes
        ):
            if self.metrics is not None:
                self.metrics.inc("output_errors", "resource_exhausted")
            raise SessionError("RESOURCE_EXHAUSTED", "session output capacity exceeded")
        self._queue.put_nowait((text, size))
        self.pending_messages += 1
        self.pending_bytes += size
        if self.metrics is not None:
            self.metrics.output_delta(1, size)
            self.metrics.inc("events_queued", str(event.get("type", "other")))

    # This is the sole data writer; a successful flush means queued sends actually completed.
    async def run(self) -> None:
        try:
            while True:
                text, size = await self._queue.get()
                started = monotonic()
                try:
                    async with asyncio.timeout(self._timeout):
                        await self._send(text)
                    if self.metrics is not None:
                        self.metrics.inc("outbound_sends", "ok")
                except TimeoutError as exc:
                    if self.metrics is not None:
                        self.metrics.inc("outbound_sends", "error")
                        self.metrics.inc("output_errors", "deadline_exceeded")
                    raise SessionError(
                        "DEADLINE_EXCEEDED", "WebSocket write deadline exceeded"
                    ) from exc
                except BaseException:
                    if self.metrics is not None:
                        self.metrics.inc("outbound_sends", "error")
                    raise
                finally:
                    if self.metrics is not None:
                        self.metrics.output_delta(-1, -size)
                        self.metrics.observe("outbound_write_seconds", monotonic() - started)
                    self.pending_messages -= 1
                    self.pending_bytes -= size
                    self._queue.task_done()
        finally:
            self.close()

    # Await delivery before normal close or a deliverable terminal protocol error.
    async def flush(self) -> None:
        await self._queue.join()

    # Disable late publishers and release queued serialized events after aborting the writer.
    def close(self) -> None:
        self._closed = True
        while not self._queue.empty():
            _, size = self._queue.get_nowait()
            self.pending_messages -= 1
            self.pending_bytes -= size
            if self.metrics is not None:
                self.metrics.output_delta(-1, -size)
            self._queue.task_done()
