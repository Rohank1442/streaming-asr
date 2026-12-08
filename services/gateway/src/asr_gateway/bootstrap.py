"""Assemble a gateway app and own asynchronous resources through its lifespan.

Startup acquires injected resources in order; shutdown first disables readiness
and then closes them in reverse order. No native model or network connection is
created at import time, so lifecycle tests can use deterministic fake resources.
"""

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse

from asr_gateway.application.lifecycle import GatewayLifecycle, GatewayState
from asr_gateway.application.session_manager import SessionManager
from asr_gateway.config import GatewaySettings
from asr_gateway.metrics import GatewayMetrics
from asr_gateway.ports.discovery import Discovery
from asr_gateway.ports.session_pipeline import PipelineFactory
from asr_gateway.ports.vad import NativeVadModel
from asr_gateway.runtime import GatewayRuntime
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


# Compose real adapters for the process entrypoint; test injections never become CLI fallbacks.
def create_production_app(
    settings: GatewaySettings,
    *,
    native_vad_factory: Callable[[], NativeVadModel] | None = None,
    discovery: Discovery | None = None,
) -> FastAPI:
    lifecycle, metrics = GatewayLifecycle(), GatewayMetrics()
    resources = GatewayRuntime(
        settings, lifecycle, metrics, native_vad_factory=native_vad_factory, discovery=discovery
    )
    sessions = SessionManager(settings, lifecycle, resources, metrics, profiler=resources.profiler)
    lifecycle.set_dependency_provider(resources.readiness)

    # Keep physical cleanup shielded; a grace deadline never destroys running native state.
    async def close_resources() -> None:
        try:
            await sessions.shutdown()
        finally:
            await resources.aclose()

    # Disable readiness before shutdown and retain owners when a lifespan waiter cancels.
    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            await resources.start()
            lifecycle.start()
            yield
        except BaseException:
            lifecycle.fail()
            raise
        finally:
            if lifecycle.state is GatewayState.SERVING:
                lifecycle.begin_draining()
            owner = asyncio.create_task(close_resources(), name="gateway-process-cleanup")
            owner.add_done_callback(resources.observe)
            cancelled = False
            while not owner.done():
                try:
                    await asyncio.shield(owner)
                except asyncio.CancelledError:
                    cancelled = True
                except BaseException:
                    lifecycle.fail()
                    raise
            owner.result()
            if lifecycle.state is GatewayState.DRAINING:
                lifecycle.stop()
            if cancelled:
                raise asyncio.CancelledError

    app = FastAPI(title="Streaming ASR Gateway", lifespan=lifespan)
    app.state.lifecycle, app.state.settings, app.state.sessions = lifecycle, settings, sessions
    app.state.runtime, app.state.metrics = resources, metrics
    app.include_router(health_router(lifecycle.status))
    app.include_router(websocket_router(sessions))

    # Collect finite resource snapshots locally; scrapes never query etcd or a worker.
    @app.get("/metrics", response_class=PlainTextResponse)
    async def scrape_metrics() -> PlainTextResponse:
        gauges = {
            **resources.gauges(),
            "connections": sessions.connection_count,
            "sessions": sessions.session_count,
        }
        return PlainTextResponse(
            metrics.render(gauges), media_type="text/plain; version=0.0.4; charset=utf-8"
        )

    return app
