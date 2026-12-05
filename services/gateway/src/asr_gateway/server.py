"""Drain application sessions before Uvicorn closes their WebSocket transports.

ASGI lifespan shutdown runs after Uvicorn's connection shutdown. This small
server hook starts the application's bounded grace phase first so accepted
audio can reach terminal outcomes while its socket is still writable.
"""

import socket

import uvicorn
from fastapi import FastAPI

from asr_gateway.application.lifecycle import GatewayState


class GatewayServer(uvicorn.Server):
    # Keep the explicit composed app rather than reaching through Uvicorn's middleware internals.
    def __init__(self, config: uvicorn.Config, app: FastAPI) -> None:
        super().__init__(config)
        self.gateway_app = app

    # Seal/drain/cancel application owners before the base server tears down WebSocket connections.
    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        lifecycle, sessions = self.gateway_app.state.lifecycle, self.gateway_app.state.sessions
        if lifecycle.state is GatewayState.SERVING:
            lifecycle.begin_draining()
        try:
            if lifecycle.state is GatewayState.DRAINING:
                await sessions.shutdown()
        finally:
            await super().shutdown(sockets)
