"""Own real loopback HTTP/WebSocket/gRPC servers for G8 integration checks.

The registry peer simulates etcd's JSON wire schema; it is explicitly not a live
etcd implementation. Optional native workers use the actual pinned ASR adapter.
"""

import asyncio
import json
import socket
import sys
import tempfile
from base64 import b64encode
from pathlib import Path

import uvicorn
from aiohttp import web
from asr_gateway.bootstrap import create_production_app
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.errors import WorkerFailure
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_gateway.infrastructure.worker.channels import WorkerChannelPool
from asr_gateway.infrastructure.worker.grpc_client import GrpcWorkerClient
from asr_gateway.server import GatewayServer
from gateway_pipeline_fakes import PipelineVadModel
from gateway_worker_fixture import WorkerFixture


class RegistryPeer:
    # Keep records/availability explicit so tests cannot mistake this peer for real etcd.
    def __init__(self, endpoints) -> None:
        self.endpoints = endpoints
        self.stop = asyncio.Event()
        self.header = {"revision": "10", "cluster_id": "123"}
        self.available = True

    # Serve the exact versioned worker-record shape over a real loopback HTTP connection.
    async def start(self):
        app = web.Application()
        app.router.add_post("/v3/kv/range", self.range)
        app.router.add_post("/v3/watch", self.watch)
        self.runner = web.AppRunner(app, shutdown_timeout=0.1)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        return self

    # A bounded, complete range refers to the fixture's actual worker addresses.
    async def range(self, request):
        if not self.available:
            return web.json_response({"error": "test registry unavailable"}, status=503)
        records = [
            {
                "key": b64encode(f"/streaming-asr/v1/workers/{ep.instance_id}".encode()).decode(),
                "value": b64encode(
                    json.dumps({"instance_id": ep.instance_id, "address": ep.address}).encode()
                ).decode(),
                "mod_revision": "10",
            }
            for ep in self.endpoints
        ]
        return web.json_response(
            {"header": self.header, "count": str(len(records)), "kvs": records}
        )

    # Send creation immediately and keep streaming ownership until outage/cleanup is requested.
    async def watch(self, request):
        response = web.StreamResponse(headers={"Content-Type": "application/json"})
        await response.prepare(request)
        await response.write(
            json.dumps({"result": {"header": self.header, "created": True}}).encode() + b"\n"
        )
        await self.stop.wait()
        return response

    # Release test HTTP handlers after the gateway has closed its watch.
    async def aclose(self) -> None:
        self.stop.set()
        await self.runner.cleanup()


class NativeWorkerFixture:
    # Use the actual worker process boundary so Sherpa cannot contend for the gateway's Python GIL.
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.pool = WorkerChannelPool(1)
        self.client = GrpcWorkerClient(self.pool)
        self.output = tempfile.TemporaryFile()

    # Launch only the existing worker entrypoint, with its existing capacity/buffer defaults.
    async def start(self):
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        self.endpoint = WorkerEndpoint("native-g8-worker", f"127.0.0.1:{port}")
        self.process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "asr_worker.main",
            "--model-dir",
            str(self.model_dir),
            "--port",
            str(port),
            "--log-level",
            "INFO",
            stdout=self.output,
            stderr=self.output,
        )
        async with asyncio.timeout(20):
            while True:
                if self.process.returncode is not None:
                    self.output.seek(0)
                    raise RuntimeError(self.output.read().decode(errors="replace"))
                try:
                    status = await self.client.get_status(self.endpoint, 0.5)
                    if status.state.value == "ready":
                        break
                except WorkerFailure:
                    pass
                await asyncio.sleep(0.05)
        return self

    # After transport cleanup, terminate only this fixture's idle worker process.
    async def aclose(self) -> None:
        try:
            await self.pool.aclose()
        finally:
            if self.process.returncode is None:
                self.process.terminate()
            await self.process.wait()
            self.output.close()


class NetworkGateway:
    # Support deterministic native VAD or actual pinned models with the same production composition.
    def __init__(self, *, vad_model: Path | None = None, asr_model: Path | None = None) -> None:
        self.vad_model, self.asr_model = vad_model, asr_model
        self.server_task = None
        self.peer = self.worker = None
        self.closed = False

    # Bind an ephemeral WebSocket listener and let the production lifespan acquire all dependencies.
    async def start(self):
        self.worker = await (
            NativeWorkerFixture(self.asr_model)
            if self.asr_model is not None
            else WorkerFixture(2, finalization_seconds=5)
        ).start()
        self.peer = await RegistryPeer((self.worker.endpoint,)).start()
        self.model = (
            PipelineVadModel(asyncio.get_running_loop()) if self.vad_model is None else None
        )
        # Functional integration must tolerate debugger/host scheduling; policy deadlines have
        # deterministic G7 coverage. These explicit diagnostic overrides never change defaults.
        overrides = {
            "status_poll_ms": 50,
            "acceptance_timeout_ms": 1000,
            "allocation_timeout_ms": 2000,
            "shutdown_grace_seconds": 2,
        }
        if self.asr_model is None:
            # Functional shared-loop tests can pause in debugger/SSL setup. They verify
            # protocol/ownership, while G7 fake clocks verify the real deadline policies.
            overrides.update(
                status_rpc_timeout_ms=2000,
                status_max_age_ms=5000,
                discovery_watch_seconds=60,
                shutdown_grace_seconds=5,
            )
        self.settings = GatewaySettings(
            etcd_endpoint=self.peer.url,
            vad_model_path=self.vad_model,
            **overrides,
        )
        self.app = create_production_app(
            self.settings, native_vad_factory=self.model.load if self.model else None
        )
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen(128)
        self.listener.setblocking(False)
        self.port = self.listener.getsockname()[1]
        config = uvicorn.Config(
            self.app,
            host="127.0.0.1",
            port=self.port,
            log_level="warning",
            ws="websockets",
            ws_max_queue=4,
            ws_max_size=4096,
            ws_per_message_deflate=False,
            timeout_graceful_shutdown=2,
        )
        self.server = GatewayServer(config, self.app)
        self.server_task = asyncio.create_task(self.server.serve(sockets=[self.listener]))
        async with asyncio.timeout(10):
            while not self.server.started or not self.app.state.lifecycle.status().ready:
                if self.server_task.done():
                    await self.server_task
                    raise RuntimeError("gateway server stopped during startup")
                await asyncio.sleep(0.01)
        self.url = f"ws://127.0.0.1:{self.port}/v1/asr/stream"
        return self

    # Use the actual server drain hook, then stop registry/worker fixtures after gateway cleanup.
    async def aclose(self) -> None:
        if self.closed:
            return
        if self.model is not None:
            self.model.gate.set()
        if self.server_task is not None:
            self.server.should_exit = True
            await asyncio.wait_for(asyncio.shield(self.server_task), 10)
            self.listener.close()
        if self.peer is not None:
            await self.peer.aclose()
        if self.worker is not None:
            await self.worker.aclose()
        self.closed = True
