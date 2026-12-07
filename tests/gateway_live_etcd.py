"""Own a private single-node etcd for native gateway integration runs.

Only the supplied executable is used. Client and peer traffic stay on loopback,
and the fresh data directory is removed after the child has exited.
"""

import asyncio
import os
import socket
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx


# Reserve two distinct loopback ports together; an external bind race fails startup explicitly.
def _urls() -> tuple[str, str]:
    with socket.socket() as client, socket.socket() as peer:
        client.bind(("127.0.0.1", 0))
        peer.bind(("127.0.0.1", 0))
        return (
            f"http://127.0.0.1:{client.getsockname()[1]}",
            f"http://127.0.0.1:{peer.getsockname()[1]}",
        )


# Yield a healthy JSON gateway and its actual version. Join the owned process on every exit.
@asynccontextmanager
async def local_etcd(executable: Path) -> AsyncIterator[tuple[str, dict[str, str]]]:
    binary = executable.resolve(strict=True)
    url, peer = _urls()
    with tempfile.TemporaryDirectory(prefix="asr-etcd-") as folder, tempfile.TemporaryFile() as log:
        process = await asyncio.create_subprocess_exec(
            str(binary),
            "--name",
            "asr-test",
            "--data-dir",
            folder,
            "--listen-client-urls",
            url,
            "--advertise-client-urls",
            url,
            "--listen-peer-urls",
            peer,
            "--initial-advertise-peer-urls",
            peer,
            "--initial-cluster",
            f"asr-test={peer}",
            "--log-level",
            "warn",
            stdout=log,
            stderr=log,
            env={key: value for key, value in os.environ.items() if not key.startswith("ETCD_")},
        )
        try:
            async with httpx.AsyncClient(base_url=url, timeout=2, trust_env=False) as client:
                async with asyncio.timeout(20):
                    while True:
                        if process.returncode is not None:
                            log.seek(max(0, log.tell() - 2048))
                            raise RuntimeError(
                                f"etcd exited: {log.read().decode(errors='replace')}"
                            )
                        try:
                            health = await client.get("/health")
                            if (
                                health.is_success
                                and str(health.json().get("health")).lower() == "true"
                            ):
                                break
                        except httpx.TransportError:
                            pass
                        await asyncio.sleep(0.05)
                    version = await client.get("/version")
                    version.raise_for_status()
                    versions = version.json()
            yield url, versions
        finally:
            if process.returncode is None:
                process.terminate()
            await process.wait()
