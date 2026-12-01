"""etcd v3 JSON gateway adapter for worker leases."""

import json
from base64 import b64encode

import httpx

from asr_worker.worker_registration import Lease, LeaseRegistryError


class EtcdLeaseRegistry:
    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    async def grant(self, ttl_seconds: int) -> Lease:
        reply = await self._post("/v3/lease/grant", {"TTL": str(ttl_seconds)})
        return Lease(_integer(reply.get("ID"), "ID"), _integer(reply.get("TTL"), "TTL"))

    async def put(self, key: bytes, value: bytes, lease_id: int) -> None:
        await self._post(
            "/v3/kv/put",
            {
                "key": b64encode(key).decode(),
                "value": b64encode(value).decode(),
                "lease": str(lease_id),
            },
        )

    async def keep_alive(self, lease_id: int) -> int:
        try:
            async with self._client.stream(
                "POST", "/v3/lease/keepalive", json={"ID": str(lease_id)}
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    envelope = _reply(json.loads(line))
                    reply = _reply(envelope.get("result"))
                    if _integer(reply.get("ID"), "ID") != lease_id:
                        raise LeaseRegistryError("etcd renewed a different lease")
                    return _integer(reply.get("TTL", 0), "TTL")
        except (httpx.HTTPError, ValueError) as exc:
            raise LeaseRegistryError("etcd keepalive request failed") from exc
        raise LeaseRegistryError("etcd returned no keepalive acknowledgement")

    async def revoke(self, lease_id: int) -> None:
        await self._post("/v3/lease/revoke", {"ID": str(lease_id)})

    async def _post(self, path: str, body: dict[str, str]) -> dict[str, object]:
        try:
            response = await self._client.post(path, json=body)
            response.raise_for_status()
            return _reply(response.json())
        except (httpx.HTTPError, ValueError) as exc:
            raise LeaseRegistryError(f"etcd request failed: {path}") from exc


def _reply(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or value.get("error"):
        raise LeaseRegistryError("invalid or failed response from etcd")
    return value


def _integer(value: object, field: str) -> int:
    if isinstance(value, (int, str)) and not isinstance(value, bool):
        try:
            return int(value)
        except ValueError as exc:
            raise LeaseRegistryError(f"invalid etcd lease field: {field}") from exc
    raise LeaseRegistryError(f"missing or invalid etcd lease field: {field}")
