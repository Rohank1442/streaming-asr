"""Expose worker metrics over an opt-in loopback HTTP listener."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from aiohttp import web

from asr_worker.metrics import WorkerMetrics
from asr_worker.worker import WorkerStatus


@asynccontextmanager
async def serve_metrics(
    port: int,
    metrics: WorkerMetrics,
    status: Callable[[], WorkerStatus],
    active_since: Callable[[], float | None],
) -> AsyncIterator[None]:
    async def scrape(_request: web.Request) -> web.Response:
        started = active_since()
        elapsed = asyncio.get_running_loop().time() - started if started is not None else 0.0
        return web.Response(
            text=metrics.render(status(), native_in_flight_seconds=elapsed),
            headers={"Content-Type": "text/plain; version=0.0.4; charset=utf-8"},
        )

    app = web.Application()
    app.router.add_get("/metrics", scrape, allow_head=False)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", port).start()
        yield
    finally:
        await runner.cleanup()
