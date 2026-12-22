"""Serve the client protocol with one receiver and one bounded output writer.

Transport validates messages and ordering; the injected application pipeline
owns audio/utterances. Keep receiving during end_session drain to detect a
disconnect or forbidden audio and cancel outstanding application work promptly.
"""

import asyncio
import logging
from contextlib import suppress

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.types import Message

from asr_gateway.application.session_manager import ManagedSession, SessionManager
from asr_gateway.domain.protocol import ClientDisconnected, SessionError
from asr_gateway.transport.messages import parse_control, validate_pcm
from asr_gateway.transport.outbound import OutboundWriter

logger = logging.getLogger(__name__)


class WebSocketSession:
    # Bind exactly one socket, application owner and serialized writer to this handler.
    def __init__(self, socket: WebSocket, manager: SessionManager) -> None:
        self.socket, self.manager, self.settings = socket, manager, manager.settings
        self.identity: str | None = None
        self.managed: ManagedSession | None = None
        self._ended = False
        self._received_samples = 0
        self.writer = OutboundWriter(
            socket.send_text,
            self.settings.max_outbound_messages,
            self.settings.max_outbound_bytes,
            self.settings.websocket_write_seconds,
            metrics=manager.metrics,
            profiler=manager.profiler,
        )

    # Supervise reader/writer together; any failure cancels the sibling before releasing resources.
    async def run(self) -> None:
        async with asyncio.timeout(self.settings.websocket_write_seconds):
            await self.socket.accept()
        writer = asyncio.create_task(self.writer.run(), name="gateway-ws-writer")
        reader: asyncio.Task[None] | None = None
        close_code: int | None = 1000
        try:
            self.identity = self.manager.reserve(asyncio.current_task())
            self.manager.log("session_connected", self.identity)
            reader = asyncio.create_task(self.receive(), name="gateway-ws-reader")
            done, _ = await asyncio.wait((reader, writer), return_when=asyncio.FIRST_COMPLETED)
            if writer in done:
                await writer
            await reader
        except (ClientDisconnected, WebSocketDisconnect, OSError):
            close_code = None
            self.manager.log("session_disconnected", self.identity)
        except SessionError as exc:
            close_code = 1013 if exc.retryable or exc.code == "RESOURCE_EXHAUSTED" else 1008
            if exc.code == "INTERNAL":
                close_code = 1011
            self.manager.log("session_protocol_failed", self.identity, error_code=exc.code)
            await self.report_error(exc, writer)
        except Exception:
            close_code = 1011
            logger.exception(
                "session failed",
                extra={
                    "event": "session_failed",
                    "gateway_instance_id": self.manager.lifecycle.instance_id,
                    "session_id": self.identity,
                },
            )
            await self.report_error(SessionError("INTERNAL", "session processing failed"), writer)
        finally:
            if self.managed is not None:
                self.managed.pipeline.abort()
            self.writer.close()
            tasks = [task for task in (reader, writer) if task is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if close_code is not None:
                with suppress(WebSocketDisconnect, OSError, RuntimeError, TimeoutError):
                    async with asyncio.timeout(self.settings.websocket_write_seconds):
                        await self.socket.close(code=close_code)
            if self.identity is not None:
                try:
                    await self.manager.release(self.identity)
                except Exception:
                    logger.exception(
                        "session cleanup failed",
                        extra={
                            "event": "session_cleanup_failed",
                            "gateway_instance_id": self.manager.lifecycle.instance_id,
                            "session_id": self.identity,
                        },
                    )

    # Errors share the same writer; a full/broken output path can only log and close.
    async def report_error(self, error: SessionError, writer: asyncio.Task[None]) -> None:
        if writer.done():
            return
        try:
            self.writer.publish(
                error.event(self.managed.session.session_id if self.managed else None)
            )
            async with asyncio.timeout(self.settings.websocket_write_seconds):
                await self.writer.flush()
        except (SessionError, TimeoutError):
            self.manager.log("session_error_undeliverable", self.identity, error_code=error.code)

    # Establish format once, then consume controls and audio in their received order.
    async def receive(self) -> None:
        assert self.identity is not None
        stopping = asyncio.create_task(
            self.manager.wait_shutdown(self.identity), name="gateway-connection-stop"
        )
        initialize = asyncio.create_task(self.initialize(), name="gateway-session-initialize")
        try:
            done, _ = await asyncio.wait(
                (initialize, stopping), return_when=asyncio.FIRST_COMPLETED
            )
            if stopping in done:
                raise SessionError("UNAVAILABLE", "gateway is draining", retryable=True)
            await initialize
            await self.receive_supervised(stopping)
        finally:
            initialize.cancel()
            stopping.cancel()
            await asyncio.gather(initialize, stopping, return_exceptions=True)

    # Initialization owns its deadline and is cancellable before a shutdown can admit a late client.
    async def initialize(self) -> None:
        self.manager.profiler.entry("WebSocketSession", "initialize", session_id=self.identity)
        try:
            async with asyncio.timeout(self.settings.initialization_seconds):
                message = await self.next_message()
                if message.get("bytes") is not None:
                    raise SessionError(
                        "FAILED_PRECONDITION", "start_session is required before audio"
                    )
                control = parse_control(message.get("text", ""), self.settings.max_control_bytes)
                self.manager.profiler.entry(
                    "WebSocketSession",
                    "control_validated",
                    session_id=self.identity,
                    event_kind=control.kind,
                )
                if control.kind != "start_session" or control.audio is None:
                    raise SessionError("FAILED_PRECONDITION", "start_session must be first")
                assert self.identity is not None
                self.managed = await self.manager.start(
                    self.identity, control.audio, self.writer.publish
                )
                self.writer.publish({"type": "session_started", "session_id": self.identity})
                await self.writer.flush()
        except TimeoutError as exc:
            raise SessionError(
                "DEADLINE_EXCEEDED", "session initialization deadline exceeded"
            ) from exc

    # Observe asynchronous pipeline errors while the sole receiver handles input or process drain.
    async def receive_supervised(self, stopping: asyncio.Task[None]) -> None:
        assert self.managed is not None
        reader = asyncio.create_task(
            self.receive_initialized(stopping), name="gateway-session-input"
        )
        failed = asyncio.create_task(
            self.managed.pipeline.wait_failure(), name="gateway-session-failure"
        )
        try:
            done, _ = await asyncio.wait((reader, failed), return_when=asyncio.FIRST_COMPLETED)
            if failed in done:
                await failed
                raise RuntimeError("session failure watcher ended unexpectedly")
            await reader
        finally:
            reader.cancel()
            failed.cancel()
            await asyncio.gather(reader, failed, return_exceptions=True)

    # Own at most one outstanding receive plus one end_session task, never a task per audio frame.
    async def receive_initialized(self, stopping: asyncio.Task[None]) -> None:
        assert self.managed is not None
        diagnostics = self.manager.profiler.loop_diagnostics
        ending: asyncio.Task[None] | None = None
        incoming: asyncio.Task[Message] | None = None
        server_draining = False
        try:
            while True:
                if incoming is None:
                    with diagnostics.measure("WebSocketSession.schedule_receive"):
                        incoming = asyncio.create_task(self.next_message())
                done, _ = await asyncio.wait(
                    (incoming, ending if ending is not None else stopping),
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if stopping in done and ending is None:
                    server_draining = True
                    self.managed.session.start_closing()
                    self.manager.log("session_draining", self.identity)
                    ending = asyncio.create_task(
                        self.finish(), name="gateway-process-session-drain"
                    )
                    if incoming not in done:
                        continue
                if incoming not in done:
                    assert ending is not None
                    await ending
                    return
                message = await incoming
                incoming = None
                if message.get("bytes") is not None:
                    if ending is not None:
                        if server_draining:
                            raise SessionError(
                                "UNAVAILABLE", "gateway input is draining", retryable=True
                            )
                        raise SessionError(
                            "FAILED_PRECONDITION", "audio is forbidden after end_session"
                        )
                    with diagnostics.measure("WebSocketSession.audio_prepare"):
                        pcm = message["bytes"]
                        validate_pcm(pcm)
                        self.manager.profiler.entry(
                            "WebSocketSession",
                            "receive_audio",
                            session_id=self.identity,
                            sample_end=self._received_samples,
                        )
                        self.manager.touch(self.managed, audio=True)
                        self.manager.log(
                            "session_audio_received",
                            self.identity,
                            level=logging.DEBUG,
                            audio_bytes=len(pcm),
                        )
                    await self.managed.pipeline.receive_audio(pcm)
                else:
                    control = parse_control(
                        message.get("text", ""), self.settings.max_control_bytes
                    )
                    self.manager.touch(self.managed)
                    if control.kind == "start_session":
                        raise SessionError("FAILED_PRECONDITION", "session already initialized")
                    if control.kind == "end_session":
                        if ending is not None:
                            if server_draining:
                                continue
                            raise SessionError("FAILED_PRECONDITION", "session already ending")
                        self.managed.session.start_closing()
                        self.manager.log("session_ending", self.identity)
                        ending = asyncio.create_task(self.finish(), name="gateway-session-drain")
                    else:
                        assert control.utterance_id is not None
                        self.manager.log(
                            "utterance_cancel_requested",
                            self.identity,
                            utterance_id=control.utterance_id,
                        )
                        known = await self.managed.pipeline.cancel_utterance(control.utterance_id)
                        if not known:
                            self.writer.publish(
                                {
                                    "type": "error",
                                    "scope": "control",
                                    "code": "FAILED_PRECONDITION",
                                    "message": "unknown utterance_id",
                                    "retryable": False,
                                    "session_id": self.managed.session.session_id,
                                    "utterance_id": control.utterance_id,
                                }
                            )
                if ending is not None and ending.done():
                    await ending
                    return
        finally:
            tasks = [task for task in (incoming, ending) if task is not None]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    # Drain terminal outcomes before session_ended; never synthesize successful final transcripts.
    async def finish(self) -> None:
        assert self.managed is not None
        try:
            async with asyncio.timeout(self.settings.shutdown_grace_seconds):
                await self.managed.pipeline.finish()
                if not self._ended:
                    self.writer.publish(
                        {"type": "session_ended", "session_id": self.managed.session.session_id}
                    )
                    self._ended = True
                await self.writer.flush()
                self.manager.log("session_ended", self.identity)
        except TimeoutError as exc:
            raise SessionError("DEADLINE_EXCEEDED", "session drain deadline exceeded") from exc

    # Use the receive state machine; disconnect immediately cancels application work.
    async def next_message(self) -> Message:
        message = await self.socket.receive()
        if self.manager.profiler.enabled and message.get("bytes") is not None:
            start = self._received_samples
            self._received_samples += len(message["bytes"]) // 2
            self.manager.profiler.record(
                "websocket_audio_received",
                session_id=self.identity,
                sample_start=start,
                sample_end=self._received_samples,
            )
        if message["type"] == "websocket.disconnect":
            raise ClientDisconnected()
        return message


# Register the single client endpoint against one process-local session owner.
def websocket_router(manager: SessionManager) -> APIRouter:
    router = APIRouter()

    # Keep application construction and socket lifetime visible at the public route boundary.
    @router.websocket("/v1/asr/stream")
    async def recognize(socket: WebSocket) -> None:
        manager.profiler.entry("WebSocketRoute", "recognize")
        await WebSocketSession(socket, manager).run()

    return router
