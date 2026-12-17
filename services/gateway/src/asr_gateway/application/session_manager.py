"""Own bounded gateway connections and initialized sessions on the event loop.

Reserve before waiting for initialization so idle sockets consume capacity too.
Release the reservation only after pipeline cleanup; each session gets an
independent pipeline and event sink. Network code owns socket reader/writer tasks.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from time import monotonic
from uuid import uuid4

from asr_gateway.application.lifecycle import GatewayLifecycle
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.errors import GatewayUnavailable
from asr_gateway.domain.protocol import SessionError
from asr_gateway.domain.session import AudioFormat, Session
from asr_gateway.metrics import GatewayMetrics
from asr_gateway.ports.session_pipeline import EventSink, PipelineFactory, SessionPipeline
from asr_gateway.profiling import LatencyProfiler

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ManagedSession:
    session: Session
    pipeline: SessionPipeline
    last_activity_at: float = field(default_factory=monotonic)
    last_audio_at: float | None = None


class SessionManager:
    # Keep registry and admission local to one gateway app, never a module global.
    def __init__(
        self,
        settings: GatewaySettings,
        lifecycle: GatewayLifecycle,
        factory: PipelineFactory | None,
        metrics: GatewayMetrics | None = None,
        *,
        profiler: LatencyProfiler | None = None,
    ) -> None:
        self.settings, self.lifecycle, self.factory = settings, lifecycle, factory
        self.metrics = metrics
        self.profiler = (
            profiler
            if profiler is not None
            else LatencyProfiler(settings.profiling_mode, metrics, settings.profiling_max_events)
        )
        self._connections: set[str] = set()
        self._sessions: dict[str, ManagedSession] = {}
        self._releases: dict[str, asyncio.Task[None]] = {}
        self._signals: dict[str, asyncio.Event] = {}
        self._handlers: dict[str, asyncio.Task] = {}
        self._closing = False
        self._shutdown: asyncio.Task[None] | None = None

    # Include initializing and cleaning connections in authoritative local capacity.
    @property
    def connection_count(self) -> int:
        return len(self._connections)

    # Expose initialized registry occupancy for debugging and leak checks.
    @property
    def session_count(self) -> int:
        return len(self._sessions)

    # Reserve synchronously before the first await; competing handlers cannot oversubscribe.
    def reserve(self, handler: asyncio.Task | None = None) -> str:
        if self._closing:
            raise SessionError("UNAVAILABLE", "gateway is draining", retryable=True)
        if self.connection_count >= self.settings.max_sessions:
            raise SessionError(
                "RESOURCE_EXHAUSTED", "gateway session capacity is full", retryable=True
            )
        identity = uuid4().hex
        self._connections.add(identity)
        self._signals[identity] = asyncio.Event()
        if handler is not None:
            self._handlers[identity] = handler
        return identity

    # A connection's single reader waits on this signal alongside input and end_session work.
    async def wait_shutdown(self, identity: str) -> None:
        await self._signals[identity].wait()

    # Start draining synchronously, then share one physical cleanup owner across close waiters.
    async def shutdown(self) -> None:
        if self._shutdown is None:
            self._closing = True
            for signal in self._signals.values():
                signal.set()
            self._shutdown = asyncio.create_task(self._drain(), name="gateway-session-shutdown")
            self._shutdown.add_done_callback(self._observe_cleanup)
        await asyncio.shield(self._shutdown)

    # Bound socket drain, cancel survivors, then retain native cleanup until safe completion.
    async def _drain(self) -> None:
        handlers = tuple(self._handlers.values())
        pending: set[asyncio.Task] = set()
        if handlers:
            _, pending = await asyncio.wait(handlers, timeout=self.settings.shutdown_grace_seconds)
        if self.metrics is not None:
            self.metrics.inc("shutdown", "forced" if pending else "graceful")
        for task in pending:
            task.cancel()
        await asyncio.gather(*handlers, return_exceptions=True)
        results = await asyncio.gather(
            *(self.release(identity) for identity in tuple(self._connections)),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    # Only valid initialization may create a session and its isolated application resources.
    async def start(self, identity: str, audio: AudioFormat, emit: EventSink) -> ManagedSession:
        self.profiler.entry("SessionManager", "start", session_id=identity)
        if identity not in self._connections or identity in self._sessions:
            raise SessionError("FAILED_PRECONDITION", "connection cannot initialize again")
        try:
            self.lifecycle.require_ready()
        except GatewayUnavailable as exc:
            raise SessionError(
                "UNAVAILABLE", "gateway dependencies are not ready", retryable=True
            ) from exc
        if self.factory is None:
            raise SessionError(
                "UNAVAILABLE", "gateway audio pipeline is not integrated", retryable=True
            )
        session = Session(identity, audio)
        pipeline = await self.factory.open(session, emit)
        managed = ManagedSession(session, pipeline)
        self._sessions[identity] = managed
        session.start_listening()
        self.log("session_started", identity)
        return managed

    # Finish/disconnect/timeout converge here, preserving reservations until cleanup completes.
    async def release(self, identity: str) -> None:
        self.profiler.entry("SessionManager", "release", session_id=identity)
        if identity not in self._connections:
            return
        task = self._releases.get(identity)
        if task is None:
            task = asyncio.create_task(self._close(identity), name="gateway-session-cleanup")
            self._releases[identity] = task
            task.add_done_callback(self._observe_cleanup)
        await asyncio.shield(task)

    # Distinguish audio arrival, including silence, from control activity for later timeouts.
    def touch(self, managed: ManagedSession, *, audio: bool = False) -> None:
        managed.last_activity_at = monotonic()
        if audio:
            managed.last_audio_at = managed.last_activity_at

    # Retain ownership even if a waiting caller is cancelled; concurrent release shares one task.
    async def _close(self, identity: str) -> None:
        managed = self._sessions.get(identity)
        try:
            if managed is not None:
                managed.session.start_closing()
                await managed.pipeline.aclose()
                managed.session.close()
        except BaseException:
            self.lifecycle.fail()
            raise
        finally:
            self._sessions.pop(identity, None)
            self._connections.discard(identity)
            self._releases.pop(identity, None)
            self._signals.pop(identity, None)
            self._handlers.pop(identity, None)
            self.log("session_closed", identity)

    # Observe shared cleanup exceptions even if the socket/caller stopped waiting for them.
    @staticmethod
    def _observe_cleanup(task: asyncio.Task[None]) -> None:
        if not task.cancelled() and task.exception() is not None:
            logger.error(
                "gateway session cleanup owner failed",
                exc_info=task.exception(),
                extra={"event": "session_cleanup_failed"},
            )

    # Correlate protocol/lifetime events without logging audio or raw controls.
    def log(
        self, event: str, identity: str | None, *, level: int = logging.INFO, **context: str | int
    ) -> None:
        if self.metrics is not None:
            outcome = {
                "session_started": "started",
                "session_ended": "ended",
                "session_disconnected": "disconnected",
                "session_protocol_failed": "error",
                "session_closed": "cleanup",
            }.get(event)
            if outcome is not None:
                self.metrics.inc("sessions", outcome)
        logger.log(
            level,
            event,
            extra={
                "event": event,
                "gateway_instance_id": self.lifecycle.instance_id,
                "session_id": identity,
                "active_sessions": self.session_count,
                **context,
            },
        )
