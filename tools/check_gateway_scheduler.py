"""Inspect real etcd discovery, status polling and scheduler placement before G8 wiring.

Run against idle registered workers. Each allocation waits for native acceptance,
prints its instance/attempt, cancels without audio, and observes eventual worker
cleanup. This is a dependency diagnostic, not a WebSocket or ASR benchmark.
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path

import httpx
from asr_gateway.application.worker_allocator import WorkerAllocator
from asr_gateway.application.worker_directory import WorkerDirectory
from asr_gateway.application.worker_monitor import WorkerMonitor
from asr_gateway.config import GatewaySettings, load_settings
from asr_gateway.domain.allocation_budget import AllocationBudget
from asr_gateway.domain.session import AudioFormat
from asr_gateway.infrastructure.worker.channels import WorkerChannelPool
from asr_gateway.infrastructure.worker.etcd_discovery import EtcdDiscovery
from asr_gateway.infrastructure.worker.grpc_client import GrpcWorkerClient
from asr_gateway.main import JsonFormatter


# Reuse actual dependency adapters and report placement without inventing production fallbacks.
async def check_scheduler(settings: GatewaySettings, count: int, wait_seconds: float) -> None:
    pool = WorkerChannelPool(settings.max_worker_channels)
    client = GrpcWorkerClient(pool)
    clock = asyncio.get_running_loop().time
    directory = WorkerDirectory(settings, clock, pool.retire)
    allocator = WorkerAllocator(directory, client, settings)
    try:
        async with httpx.AsyncClient(
            base_url=settings.etcd_endpoint, trust_env=False, limits=httpx.Limits(max_connections=2)
        ) as http:
            discovery = EtcdDiscovery(http, settings)
            async with WorkerMonitor(directory, discovery, client, settings):
                try:
                    for index in range(count):
                        async with asyncio.timeout(wait_seconds):
                            while not directory.eligible():
                                await asyncio.sleep(0.02)
                        placed = await allocator.allocate(
                            f"g7-check-{index}",
                            AudioFormat(),
                            budget=AllocationBudget.start(settings.allocation_timeout_ms / 1000),
                            rpc_timeout_seconds=wait_seconds,
                        )
                        try:
                            print(
                                json.dumps(
                                    {
                                        "type": "accepted",
                                        "attempt_id": placed.attempt_id,
                                        "worker_instance_id": placed.endpoint.instance_id,
                                        "worker_address": placed.endpoint.address,
                                        "discovery_revision": directory.revision,
                                    }
                                ),
                                flush=True,
                            )
                        finally:
                            placed.call.cancel()
                        async with asyncio.timeout(wait_seconds):
                            while (await client.get_status(placed.endpoint, 1)).occupied_slots:
                                await asyncio.sleep(0.02)
                        print(json.dumps({"type": "cleanup", "occupied_slots": 0}), flush=True)
                finally:
                    await allocator.aclose()
    finally:
        await allocator.aclose()
        await pool.aclose()
    print(
        json.dumps(
            {
                "type": "closed",
                "channels": pool.channel_count,
                "allocation_jobs": allocator.pending_jobs,
            }
        ),
        flush=True,
    )


# Load the same typed settings as production while keeping this diagnostic an explicit tool.
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--allocations", type=int, default=4)
    parser.add_argument("--wait-seconds", type=float, default=10)
    parser.add_argument("--log-level", choices=("DEBUG", "INFO", "WARNING"), default="INFO")
    args = parser.parse_args()
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=args.log_level, handlers=[handler], force=True)
    try:
        if args.allocations <= 0 or not 0 < args.wait_seconds < float("inf"):
            raise ValueError("allocations and finite wait-seconds must be positive")
        asyncio.run(
            check_scheduler(load_settings(args.config), args.allocations, args.wait_seconds)
        )
        return 0
    except (ValueError, OSError, RuntimeError, TimeoutError) as exc:
        logging.getLogger(__name__).error("scheduler check failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
