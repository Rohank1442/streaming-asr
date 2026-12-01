"""Check the etcd gateway wire format and optionally exercise a real local registry."""

import json
import os
import unittest
from base64 import b64encode
from uuid import uuid4

import httpx

from asr_worker.etcd_registrar import EtcdLeaseRegistry
from asr_worker.worker_registration import (
    WORKER_PREFIX,
    Lease,
    LeaseRegistryError,
    WorkerRegistration,
)


class EtcdLeaseRegistryTests(unittest.IsolatedAsyncioTestCase):
    async def test_etcd_json_lease_requests(self) -> None:
        calls: list[tuple[str, dict[str, str]]] = []

        def receive(request: httpx.Request) -> httpx.Response:
            self.assertEqual(request.method, "POST")
            calls.append((request.url.path, json.loads(request.content)))
            if request.url.path == "/v3/lease/grant":
                return httpx.Response(200, json={"ID": "42", "TTL": "5"})
            if request.url.path == "/v3/lease/keepalive":
                return httpx.Response(200, content='\n{"result":{"ID":"42","TTL":"5"}}\n')
            return httpx.Response(200, json={})

        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:2379", transport=httpx.MockTransport(receive)
        ) as client:
            registry = EtcdLeaseRegistry(client)
            self.assertEqual(await registry.grant(5), Lease(42, 5))
            await registry.put(b"key", b"value", 42)
            self.assertEqual(await registry.keep_alive(42), 5)
            await registry.revoke(42)
        self.assertEqual(
            calls,
            [
                ("/v3/lease/grant", {"TTL": "5"}),
                ("/v3/kv/put", {"key": "a2V5", "value": "dmFsdWU=", "lease": "42"}),
                ("/v3/lease/keepalive", {"ID": "42"}),
                ("/v3/lease/revoke", {"ID": "42"}),
            ],
        )

    async def test_expired_lease_and_invalid_acknowledgement(self) -> None:
        def receive(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content='{"result":{"ID":"42"}}\n')

        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:2379", transport=httpx.MockTransport(receive)
        ) as client:
            registry = EtcdLeaseRegistry(client)
            self.assertEqual(await registry.keep_alive(42), 0)
            with self.assertRaisesRegex(LeaseRegistryError, "different lease"):
                await registry.keep_alive(43)

    async def test_gateway_failure_becomes_registry_error(self) -> None:
        def receive(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"error": "unavailable"})

        async with httpx.AsyncClient(
            base_url="http://127.0.0.1:2379", transport=httpx.MockTransport(receive)
        ) as client:
            with self.assertRaisesRegex(LeaseRegistryError, "etcd request failed"):
                await EtcdLeaseRegistry(client).grant(5)

    @unittest.skipUnless(os.getenv("ASR_TEST_ETCD_ENDPOINT"), "set ASR_TEST_ETCD_ENDPOINT")
    async def test_live_etcd_entry_can_be_renewed_and_revoked(self) -> None:
        endpoint = os.environ["ASR_TEST_ETCD_ENDPOINT"]
        instance_id = uuid4().hex
        worker_address = "localhost:50051"
        key = b64encode(f"{WORKER_PREFIX}{instance_id}".encode()).decode()
        async with httpx.AsyncClient(base_url=endpoint, timeout=2, trust_env=False) as client:
            registry = EtcdLeaseRegistry(client)
            registration = WorkerRegistration(
                registry,
                instance_id=instance_id,
                address=worker_address,
                ttl_seconds=5,
                renew_interval_seconds=1,
                request_timeout_seconds=2,
            )
            try:
                await registration.register()
                snapshot = await client.post("/v3/kv/range", json={"key": key})
                snapshot.raise_for_status()
                entry, = snapshot.json()["kvs"]
                self.assertGreater(await registry.keep_alive(int(entry["lease"])), 0)
            finally:
                await registration.close()

            snapshot = await client.post("/v3/kv/range", json={"key": key})
            snapshot.raise_for_status()
            self.assertEqual(snapshot.json().get("kvs", []), [])
