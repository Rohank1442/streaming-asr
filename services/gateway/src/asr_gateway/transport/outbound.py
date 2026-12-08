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
from asr_gateway.profiling import LatencyProfiler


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
        profiler: LatencyProfiler | None = None,
    ) -> None:
        self._send, self._max_messages, self._max_bytes = send, max_messages, max_bytes
        self._timeout = timeout
        self.metrics = metrics
        self.profiler = profiler if profiler is not None else LatencyProfiler()
        self._queue: asyncio.Queue[tuple[str, int, int, dict[str, str | int] | None]] = (
            asyncio.Queue(maxsize=max_messages)
        )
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
        queued_ns = self.profiler.now()
        context: dict[str, str | int] | None = None
        if self.profiler.enabled:
            context = {key: str(event.get(key, "")) for key in ("session_id", "utterance_id")}
            context["event_kind"] = str(event.get("type", "other"))
            if isinstance(event.get("result_sequence"), int):
                context["result_sequence"] = int(event["result_sequence"])
            self.profiler.record("output_queued", at_ns=queued_ns, context=context)
        self._queue.put_nowait((text, size, queued_ns, context))
        self.pending_messages += 1
        self.pending_bytes += size
        if self.metrics is not None:
            self.metrics.output_delta(1, size)
            self.metrics.inc("events_queued", str(event.get("type", "other")))

    # This is the sole data writer; a successful flush means queued sends actually completed.
    async def run(self) -> None:
        try:
            while True:
                text, size, queued_ns, context = await self._queue.get()
                started = monotonic()
                send_ns = self.profiler.now()
                if context is not None:
                    self.profiler.record(
                        "output_send_started",
                        at_ns=send_ns,
                        stage="output_queue",
                        started_ns=queued_ns,
                        context=context,
                    )
                outcome = "error"
                try:
                    async with asyncio.timeout(self._timeout):
                        await self._send(text)
                    outcome = "ok"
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
                    if context is not None:
                        self.profiler.record(
                            "output_send_completed",
                            stage="output_write",
                            started_ns=send_ns,
                            write_outcome=outcome,
                            context=context,
                        )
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
            _, size, _, _ = self._queue.get_nowait()
            self.pending_messages -= 1
            self.pending_bytes -= size
            if self.metrics is not None:
                self.metrics.output_delta(-1, -size)
            self._queue.task_done()
