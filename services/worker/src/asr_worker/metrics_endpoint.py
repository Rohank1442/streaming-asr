"""Serve an optional HTTP endpoint for inspecting worker metrics.

Render counters, timings, and a live worker status snapshot collected on the
event loop, separately from the recognition gRPC listener.
"""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from aiohttp import web

from asr_worker.metrics import WorkerMetrics
from asr_worker.worker import WorkerStatus


# Manage the optional loopback metrics listener within bootstrap's resource lifetime so it closes
# with the worker.
@asynccontextmanager
async def serve_metrics(
    port: int,
    metrics: WorkerMetrics,
    status: Callable[[], WorkerStatus],
    active_since: Callable[[], float | None],
) -> AsyncIterator[None]:
    # Sample worker load and native call age, then return Prometheus text when a monitor or
    # benchmark requests /metrics.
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
