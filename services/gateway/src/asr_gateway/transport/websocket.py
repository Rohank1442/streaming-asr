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
        self.writer = OutboundWriter(
            socket.send_text,
            self.settings.max_outbound_messages,
            self.settings.max_outbound_bytes,
            self.settings.websocket_write_seconds,
        )

    # Supervise reader/writer together; any failure cancels the sibling before releasing resources.
    async def run(self) -> None:
        async with asyncio.timeout(self.settings.websocket_write_seconds):
            await self.socket.accept()
        writer = asyncio.create_task(self.writer.run(), name="gateway-ws-writer")
        reader: asyncio.Task[None] | None = None
        close_code: int | None = 1000
        try:
            self.identity = self.manager.reserve()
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
        try:
            async with asyncio.timeout(self.settings.initialization_seconds):
                message = await self.next_message()
                if message.get("bytes") is not None:
                    raise SessionError(
                        "FAILED_PRECONDITION", "start_session is required before audio"
                    )
                control = parse_control(message.get("text", ""), self.settings.max_control_bytes)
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
        reader = asyncio.create_task(self.receive_initialized(), name="gateway-session-input")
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
    async def receive_initialized(self) -> None:
        assert self.managed is not None
        ending: asyncio.Task[None] | None = None
        incoming: asyncio.Task[Message] | None = None
        try:
            while True:
                incoming = asyncio.create_task(self.next_message())
                if ending is not None:
                    done, _ = await asyncio.wait(
                        (incoming, ending), return_when=asyncio.FIRST_COMPLETED
                    )
                    if incoming not in done:
                        await ending
                        return
                message = await incoming
                if message.get("bytes") is not None:
                    if ending is not None:
                        raise SessionError(
                            "FAILED_PRECONDITION", "audio is forbidden after end_session"
                        )
                    pcm = message["bytes"]
                    validate_pcm(pcm)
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
                self.writer.publish(
                    {"type": "session_ended", "session_id": self.managed.session.session_id}
                )
                await self.writer.flush()
                self.manager.log("session_ended", self.identity)
        except TimeoutError as exc:
            raise SessionError("DEADLINE_EXCEEDED", "session drain deadline exceeded") from exc

    # Use the receive state machine; disconnect immediately cancels application work.
    async def next_message(self) -> Message:
        message = await self.socket.receive()
        if message["type"] == "websocket.disconnect":
            raise ClientDisconnected()
        return message


# Register the single client endpoint against one process-local session owner.
def websocket_router(manager: SessionManager) -> APIRouter:
    router = APIRouter()

    # Keep application construction and socket lifetime visible at the public route boundary.
    @router.websocket("/v1/asr/stream")
    async def recognize(socket: WebSocket) -> None:
        await WebSocketSession(socket, manager).run()

    return router
