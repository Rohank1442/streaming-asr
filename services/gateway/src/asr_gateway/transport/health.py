"""Expose liveness and readiness from an injected local lifecycle snapshot.

The handlers never query etcd or workers. In the unintegrated G1 process,
liveness succeeds while readiness names the unavailable dependencies.
"""

from collections.abc import Callable
from typing import Literal

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from asr_gateway.application.lifecycle import GatewayStatus


# Bind handlers to one application's snapshot provider, avoiding global mutable gateway state.
def health_router(snapshot: Callable[[], GatewayStatus]) -> APIRouter:
    router = APIRouter()

    # Use the same response shape for live/ready probes while keeping their status distinct.
    def respond(probe: Literal["live", "ready"]) -> JSONResponse:
        status = snapshot()
        healthy = status.live if probe == "live" else status.ready
        return JSONResponse(
            status_code=200 if healthy else 503,
            content={
                "instance_id": status.instance_id,
                "state": str(status.state),
                "live": status.live,
                "ready": status.ready,
                "reasons": list(status.reasons),
            },
        )

    # An active HTTP process stays live while draining, even after readiness has gone false.
    @router.get("/health/live")
    async def live() -> JSONResponse:
        return respond("live")

    # Return 503 until usable VAD, synchronized discovery and eligible workers are connected.
    @router.get("/health/ready")
    async def ready() -> JSONResponse:
        return respond("ready")

    return router
