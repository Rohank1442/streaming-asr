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
from asr_gateway.ports.session_pipeline import EventSink, PipelineFactory, SessionPipeline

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
    ) -> None:
        self.settings, self.lifecycle, self.factory = settings, lifecycle, factory
        self._connections: set[str] = set()
        self._sessions: dict[str, ManagedSession] = {}
        self._releases: dict[str, asyncio.Task[None]] = {}

    # Include initializing and cleaning connections in authoritative local capacity.
    @property
    def connection_count(self) -> int:
        return len(self._connections)

    # Expose initialized registry occupancy for debugging and leak checks.
    @property
    def session_count(self) -> int:
        return len(self._sessions)

    # Reserve synchronously before the first await; competing handlers cannot oversubscribe.
    def reserve(self) -> str:
        if self.connection_count >= self.settings.max_sessions:
            raise SessionError(
                "RESOURCE_EXHAUSTED", "gateway session capacity is full", retryable=True
            )
        identity = uuid4().hex
        self._connections.add(identity)
        return identity

    # Only valid initialization may create a session and its isolated application resources.
    async def start(self, identity: str, audio: AudioFormat, emit: EventSink) -> ManagedSession:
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
        if identity not in self._connections:
            return
        task = self._releases.get(identity)
        if task is None:
            task = asyncio.create_task(self._close(identity), name="gateway-session-cleanup")
            self._releases[identity] = task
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
                async with asyncio.timeout(self.settings.shutdown_grace_seconds):
                    await managed.pipeline.aclose()
                managed.session.close()
        finally:
            self._sessions.pop(identity, None)
            self._connections.discard(identity)
            self._releases.pop(identity, None)
            self.log("session_closed", identity)

    # Correlate protocol/lifetime events without logging audio or raw controls.
    def log(
        self, event: str, identity: str | None, *, level: int = logging.INFO, **context: str | int
    ) -> None:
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
