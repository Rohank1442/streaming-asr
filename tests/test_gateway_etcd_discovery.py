"""Check the etcd JSON gateway boundary with streamed HTTP bytes and an optional live server."""

import asyncio
import json
import os
import unittest
from base64 import b64encode
from collections import deque
from unittest.mock import patch
from uuid import uuid4

import httpx
from asr_gateway.config import GatewaySettings
from asr_gateway.infrastructure.worker.etcd_discovery import EtcdDiscovery

PREFIX = "/streaming-asr/v1/workers/"


# Encode the exact record schema published by the unchanged worker registrar.
def kv(identity="a", address="localhost:50051", revision=10):
    return {
        "key": b64encode(f"{PREFIX}{identity}".encode()).decode(),
        "value": b64encode(
            json.dumps({"instance_id": identity, "address": address}).encode()
        ).decode(),
        "mod_revision": str(revision),
    }


# Separate header revision from individual event revisions during replay.
def reply(revision=10, **fields):
    return {"result": {"header": {"revision": str(revision), "cluster_id": "123"}, **fields}}


# Produce an authoritative prefix range with a count and revision.
def snapshot(entries=None, revision=10, **fields):
    entries = [kv()] if entries is None else entries
    return {
        "header": {"revision": str(revision), "cluster_id": "123"},
        "kvs": entries,
        "count": str(len(entries)),
        **fields,
    }


class QueueStream(httpx.AsyncByteStream):
    # Control creation, replay, disconnect and partial frames explicitly.
    def __init__(self, *messages) -> None:
        self.queue = asyncio.Queue()
        self.closed = False
        for message in messages:
            self.put(message)

    # Accept a JSON frame, raw bytes, a transport error or explicit EOF.
    def put(self, message) -> None:
        if isinstance(message, dict):
            message = json.dumps(message).encode() + b"\n"
        self.queue.put_nowait(message)

    # Yield raw transport chunks without accumulating a minimum response size.
    async def __aiter__(self):
        while True:
            value = await self.queue.get()
            if value is None:
                return
            if isinstance(value, Exception):
                raise value
            yield value

    # Make immediate response cleanup observable when the watch is abandoned.
    async def aclose(self) -> None:
        self.closed = True


class EtcdDiscoveryTests(unittest.IsolatedAsyncioTestCase):
    # Use HTTPX's actual streaming reader with deterministic JSON gateway responses.
    async def asyncSetUp(self) -> None:
        self.requests, self.ranges, self.streams = [], deque(), deque()
        self.stream = QueueStream(reply(created=True))
        self.streams.append(self.stream)
        self.settings = GatewaySettings(discovery_retry_seconds=0.001)
        self.client = httpx.AsyncClient(
            base_url="http://localhost:2379",
            transport=httpx.MockTransport(self.receive),
            trust_env=False,
        )
        self.views = EtcdDiscovery(self.client, self.settings).snapshots()
        self.assertFalse((await anext(self.views)).synchronized)

    # Record the exact prefix and start revision supplied to each request.
    async def receive(self, request):
        self.requests.append((request.url.path, json.loads(request.content)))
        if request.url.path == "/v3/kv/range":
            return httpx.Response(200, json=self.ranges.popleft() if self.ranges else snapshot())
        return httpx.Response(200, stream=self.streams.popleft())

    # Closing a membership iterator must promptly close its underlying HTTP response.
    async def asyncTearDown(self) -> None:
        await self.views.aclose()
        await self.client.aclose()

    # A range becomes usable only after its revision+1 watch is established.
    async def test_range_watch_boundary_and_close(self) -> None:
        view = await anext(self.views)
        self.assertTrue(view.synchronized)
        self.assertEqual((view.revision, view.workers[0].instance_id), (10, "a"))
        body = self.requests[1][1]["create_request"]
        self.assertEqual(body["start_revision"], "11")
        self.assertTrue(body["progress_notify"])
        self.assertEqual(self.requests[0][1]["limit"], "33")
        await self.views.aclose()
        self.assertTrue(self.stream.closed)

    # Creation/header revisions must not skip catch-up history; global gaps are legitimate.
    async def test_replay_and_legitimate_global_revision_gaps(self) -> None:
        self.stream.queue.get_nowait()
        self.stream.put(reply(100, created=True))
        self.assertEqual((await anext(self.views)).revision, 10)
        self.stream.put(reply(100, events=[{"kv": kv("b", revision=20)}]))
        self.assertEqual((await anext(self.views)).revision, 20)
        self.stream.put(reply(100, events=[{"kv": kv("c", revision=21)}]))
        view = await anext(self.views)
        self.assertTrue(view.synchronized)
        self.assertEqual({worker.instance_id for worker in view.workers}, {"a", "b", "c"})

    # An entire delete/put transaction replaces a restarted process in one published view.
    async def test_atomic_delete_and_restart(self) -> None:
        await anext(self.views)
        self.stream.put(
            reply(
                11,
                events=[{"type": "DELETE", "kv": kv(revision=11)}, {"kv": kv("new", revision=11)}],
            )
        )
        self.assertEqual(
            [worker.instance_id for worker in (await anext(self.views)).workers], ["new"]
        )

    # Compaction disables admission before rebuilding a full range and a new watch.
    async def test_compaction_resnapshot(self) -> None:
        await anext(self.views)
        self.stream.put(reply(12, canceled=True, compact_revision="12"))
        uncertain = await anext(self.views)
        self.assertFalse(uncertain.synchronized)
        self.assertEqual(uncertain.workers[0].instance_id, "a")
        self.ranges.append(snapshot([kv("new", revision=14)], revision=14))
        self.streams.append(QueueStream(reply(14, created=True)))
        self.assertEqual(
            [worker.instance_id for worker in (await anext(self.views)).workers], ["new"]
        )
        self.assertEqual(self.requests[-1][1]["create_request"]["start_revision"], "15")
        self.assertTrue(self.stream.closed)

    # Transport failure retains last-known display data but removes admission authority.
    async def test_disconnect_and_reconcile(self) -> None:
        await anext(self.views)
        self.stream.put(httpx.ReadError("test disconnect"))
        self.assertFalse((await anext(self.views)).synchronized)
        self.streams.append(QueueStream(reply(created=True)))
        self.assertTrue((await anext(self.views)).synchronized)

    # Repeated/backwards event revisions require reconciliation rather than partial mutation.
    async def test_backwards_event_is_uncertain(self) -> None:
        await anext(self.views)
        self.stream.put(reply(11, events=[{"kv": kv("b", revision=10)}]))
        self.assertFalse((await anext(self.views)).synchronized)

    # Small frames split across reads are emitted immediately after the newline arrives.
    async def test_split_json_frame(self) -> None:
        self.stream.queue.get_nowait()
        raw = json.dumps(reply(created=True)).encode() + b"\n"
        self.stream.put(raw[:20])
        self.stream.put(raw[20:])
        self.assertTrue((await anext(self.views)).synchronized)

    # Bad identity, incomplete ranges and excessive keys never produce a usable subset.
    async def test_invalid_snapshot_is_fail_closed(self) -> None:
        wrong = kv()
        wrong["key"] = b64encode(f"{PREFIX}different".encode()).decode()
        for body in (
            snapshot(more=True),
            snapshot([wrong]),
            snapshot([kv("a"), kv("b")], count="1"),
            snapshot([kv(str(i)) for i in range(33)]),
            snapshot([{"key": "!"}]),
        ):
            with self.subTest(body=body):
                self.ranges.append(body)
                self.assertFalse((await anext(self.views)).synchronized)

    # A finite parser ceiling bounds memory even when a peer never terminates its frame.
    async def test_watch_response_byte_ceiling(self) -> None:
        await self.views.aclose()
        self.views = EtcdDiscovery(
            self.client, GatewaySettings(max_discovery_response_bytes=512)
        ).snapshots()
        await anext(self.views)
        await anext(self.views)
        self.stream.put(b"x" * 513)
        self.assertFalse((await anext(self.views)).synchronized)

    # Timeout scope must not cancel consumer work while the generator is suspended at yield.
    async def test_watch_deadline_does_not_cancel_consumer(self) -> None:
        await self.views.aclose()
        self.views = EtcdDiscovery(
            self.client, GatewaySettings(discovery_watch_seconds=0.02)
        ).snapshots()
        await anext(self.views)
        self.assertTrue((await anext(self.views)).synchronized)
        await asyncio.sleep(0.04)
        self.assertFalse((await anext(self.views)).synchronized)

    # A healthy quiet registry keeps its watch, admission authority and status samples.
    # A later replay already covered by the verification range must not resurrect a worker.
    async def test_quiet_watch_verifies_without_replaying_stale_membership(self) -> None:
        await self.views.aclose()
        settings = GatewaySettings(discovery_watch_seconds=0.4, discovery_request_seconds=0.2)
        self.views = EtcdDiscovery(self.client, settings).snapshots()
        await anext(self.views)
        await anext(self.views)
        self.ranges.extend([snapshot(revision=20), snapshot(revision=20)])
        waiting = asyncio.create_task(anext(self.views))
        try:
            async with asyncio.timeout(2):
                while sum(path == "/v3/kv/range" for path, _ in self.requests) < 3:
                    await asyncio.sleep(0.01)
            self.stream.put(reply(12, events=[{"kv": kv("gone", revision=12)}]))
            self.stream.put(reply(16, events=[{"type": "DELETE", "kv": kv("gone", revision=16)}]))
            self.stream.put(reply(21, events=[{"kv": kv("new", revision=21)}]))
            view = await asyncio.wait_for(waiting, 1)
            self.assertTrue(view.synchronized)
            self.assertEqual(view.revision, 21)
            self.assertEqual({item.instance_id for item in view.workers}, {"a", "new"})
            self.assertEqual(sum(path == "/v3/watch" for path, _ in self.requests), 1)
        finally:
            waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)

    # If the watch misses a membership change, revoke admission and rebuild at the new revision.
    async def test_verification_mismatch_requires_new_range_and_watch(self) -> None:
        await self.views.aclose()
        self.views = EtcdDiscovery(
            self.client, GatewaySettings(discovery_watch_seconds=0.2, discovery_retry_seconds=0.001)
        ).snapshots()
        await anext(self.views)
        await anext(self.views)
        changed = snapshot([kv("replacement", revision=11)], revision=11)
        self.ranges.extend([changed, changed])
        self.streams.append(QueueStream(reply(11, created=True)))
        self.assertFalse((await asyncio.wait_for(anext(self.views), 1)).synchronized)
        self.assertTrue(self.stream.closed)
        restored = await anext(self.views)
        self.assertTrue(restored.synchronized)
        self.assertEqual([item.instance_id for item in restored.workers], ["replacement"])
        self.assertEqual(self.requests[-1][1]["create_request"]["start_revision"], "12")

    # An open but silent socket cannot keep the gateway ready when the etcd range stalls.
    async def test_stalled_verification_expires_and_closes_watch(self) -> None:
        await self.views.aclose()
        adapter = EtcdDiscovery(self.client, GatewaySettings(discovery_watch_seconds=0.25))
        self.views = adapter.snapshots()
        await anext(self.views)
        await anext(self.views)
        with patch.object(adapter, "_snapshot", side_effect=asyncio.Event().wait) as verification:
            view = await asyncio.wait_for(anext(self.views), 2)
        verification.assert_awaited_once()
        self.assertFalse(view.synchronized)
        self.assertTrue(self.stream.closed)

    # Progress marks a completely delivered prefix, unlike the potentially-ahead creation header.
    async def test_progress_checkpoint_then_next_event(self) -> None:
        await anext(self.views)
        self.stream.put(reply(20))
        self.assertEqual((await anext(self.views)).revision, 20)
        self.stream.put(reply(21, events=[{"kv": kv("b", revision=21)}]))
        self.assertEqual((await anext(self.views)).revision, 21)

    # A stream from another cluster cannot silently replace the range's membership authority.
    async def test_cluster_change_is_uncertain(self) -> None:
        await anext(self.views)
        changed = reply(11)
        changed["result"]["header"]["cluster_id"] = "456"
        self.stream.put(changed)
        self.assertFalse((await anext(self.views)).synchronized)

    # No update can be applied before creation or from a fragmented transaction response.
    async def test_missing_creation_or_fragment_requires_reconcile(self) -> None:
        self.stream.queue.get_nowait()
        self.stream.put(reply(11, events=[{"kv": kv("b", revision=11)}]))
        self.assertFalse((await anext(self.views)).synchronized)
        self.streams.append(QueueStream(reply(created=True), reply(11, fragment=True)))
        self.assertTrue((await anext(self.views)).synchronized)
        self.assertFalse((await anext(self.views)).synchronized)

    # A finite range-response bound applies before parsing or caching arbitrary registration bytes.
    async def test_range_response_byte_ceiling(self) -> None:
        await self.views.aclose()
        settings = GatewaySettings(max_discovery_response_bytes=128)
        self.views = EtcdDiscovery(self.client, settings).snapshots()
        await anext(self.views)
        self.assertFalse((await anext(self.views)).synchronized)

    # EOF with an incomplete frame is uncertainty, even if that frame might contain a valid update.
    async def test_truncated_watch_frame(self) -> None:
        await anext(self.views)
        self.stream.put(b'{"result":')
        self.stream.put(None)
        self.assertFalse((await anext(self.views)).synchronized)

    # Exercise an actual etcd server under an isolated prefix when supplied explicitly.
    @unittest.skipUnless(os.getenv("ASR_TEST_ETCD_ENDPOINT"), "set ASR_TEST_ETCD_ENDPOINT")
    async def test_live_etcd_snapshot_put_delete(self) -> None:
        prefix = f"/streaming-asr/g7-tests/{uuid4().hex}/"
        settings = GatewaySettings(
            etcd_endpoint=os.environ["ASR_TEST_ETCD_ENDPOINT"], discovery_prefix=prefix
        )
        key = b64encode(f"{prefix}live".encode()).decode()
        value = b64encode(
            json.dumps({"instance_id": "live", "address": "localhost:50051"}).encode()
        ).decode()
        async with httpx.AsyncClient(
            base_url=settings.etcd_endpoint, trust_env=False, timeout=2
        ) as client:
            views = EtcdDiscovery(client, settings).snapshots()
            try:
                await anext(views)
                self.assertTrue((await asyncio.wait_for(anext(views), 2)).synchronized)
                (
                    await client.post("/v3/kv/put", json={"key": key, "value": value})
                ).raise_for_status()
                self.assertEqual(
                    [
                        worker.instance_id
                        for worker in (await asyncio.wait_for(anext(views), 2)).workers
                    ],
                    ["live"],
                )
                (await client.post("/v3/kv/deleterange", json={"key": key})).raise_for_status()
                self.assertEqual((await asyncio.wait_for(anext(views), 2)).workers, ())
            finally:
                await views.aclose()
                await client.post("/v3/kv/deleterange", json={"key": key})
