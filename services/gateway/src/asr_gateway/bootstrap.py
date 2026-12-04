"""Assemble a gateway app and own asynchronous resources through its lifespan.

Startup acquires injected resources in order; shutdown first disables readiness
and then closes them in reverse order. No native model or network connection is
created at import time, so lifecycle tests can use deterministic fake resources.
"""

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager

from fastapi import FastAPI

from asr_gateway.application.lifecycle import GatewayLifecycle, GatewayState
from asr_gateway.application.session_manager import SessionManager
from asr_gateway.config import GatewaySettings
from asr_gateway.ports.session_pipeline import PipelineFactory
from asr_gateway.transport.health import health_router
from asr_gateway.transport.websocket import websocket_router


# Connect validated settings, application ownership and transport at the composition root.
def create_app(
    settings: GatewaySettings | None = None,
    *,
    lifecycle: GatewayLifecycle | None = None,
    resources: Sequence[AbstractAsyncContextManager[object]] = (),
    pipeline_factory: PipelineFactory | None = None,
) -> FastAPI:
    settings = settings if settings is not None else GatewaySettings()
    runtime = lifecycle if lifecycle is not None else GatewayLifecycle()
    sessions = SessionManager(settings, runtime, pipeline_factory)

    # Close even partially acquired startup resources and propagate failures to the ASGI server.
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        stack = AsyncExitStack()
        try:
            for resource in resources:
                await stack.enter_async_context(resource)
            runtime.start()
            yield
        except BaseException:
            runtime.fail()
            raise
        finally:
            if runtime.state is GatewayState.SERVING:
                runtime.begin_draining()
            try:
                async with asyncio.timeout(settings.shutdown_grace_seconds):
                    await stack.aclose()
            except BaseException:
                runtime.fail()
                raise
            if runtime.state is GatewayState.DRAINING:
                runtime.stop()

    app = FastAPI(title="Streaming ASR Gateway", lifespan=lifespan)
    app.state.lifecycle = runtime
    app.state.settings = settings
    app.state.sessions = sessions
    app.include_router(health_router(runtime.status))
    app.include_router(websocket_router(sessions))
    return app
