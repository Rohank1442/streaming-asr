"""Exercise G6 protobuf I/O against the real, unchanged worker gRPC server."""

import asyncio
import unittest

from asr_gateway.domain.errors import InvalidTransition, WorkerFailure
from asr_gateway.domain.session import AudioFormat
from asr_gateway.domain.worker_snapshot import WorkerState
from asr_gateway.infrastructure.worker.channels import WorkerChannelPool
from asr_gateway.infrastructure.worker.grpc_client import GrpcWorkerClient
from gateway_utterance_fakes import eventually
from gateway_worker_fixture import WorkerFixture

PCM = b"\0\0" * 320


class GatewayWorkerClientTests(unittest.IsolatedAsyncioTestCase):
    # Create independent RPCs sharing one real channel to a deterministic worker.
    async def asyncSetUp(self) -> None:
        self.server = await WorkerFixture().start()
        self.pool = WorkerChannelPool(2)
        self.client = GrpcWorkerClient(self.pool)
        self.endpoint = self.server.endpoint

    # Cancel transport first, then await remote cleanup and native executor ownership.
    async def asyncTearDown(self) -> None:
        await self.pool.aclose()
        await self.server.aclose()

    # Allocation returns before acceptance; consuming that event enables PCM writes.
    async def accepted(self, identity="turn"):
        call = await self.client.allocate(self.endpoint, identity, AudioFormat(), 4)
        events = call.events()
        self.assertEqual((await anext(events)).kind, "accepted")
        return call, events

    # Poll actual remote occupancy, since local cancel does not synchronously free native state.
    async def empty(self) -> None:
        async with asyncio.timeout(2):
            while (await self.client.get_status(self.endpoint, 1)).occupied_slots:
                await asyncio.sleep(0.001)
        await eventually(lambda: self.pool.active_calls == 0)

    # Confirm partial delivery while input is open, correct final and full stream cleanup.
    async def test_accepted_partial_final_and_status_reuse(self) -> None:
        status = await self.client.get_status(self.endpoint, 1)
        self.assertEqual(status.state, WorkerState.READY)
        call, events = await self.accepted()
        await call.send_audio(0, PCM)
        partial = await anext(events)
        self.assertEqual((partial.kind, partial.text), ("partial", "hello"))
        self.assertEqual((await self.client.get_status(self.endpoint, 1)).occupied_slots, 1)
        await call.finish(1)
        remaining = [event async for event in events]
        self.assertEqual([(e.kind, e.text) for e in remaining], [("final", "hello world")])
        await self.empty()
        self.assertEqual(self.pool.channel_count, 1)
        self.assertEqual(self.server.fake.audio, [PCM])

    # An empty final remains a valid terminal transcript when the RPC finishes OK.
    async def test_empty_final(self) -> None:
        self.server.fake.partial_text = self.server.fake.final_text = ""
        call, events = await self.accepted()
        await call.send_audio(0, PCM[:2])
        await call.finish(1)
        output = [event async for event in events]
        self.assertEqual([(event.kind, event.text) for event in output], [("final", "")])
        await self.empty()

    # Guard acceptance, explicit sequence, PCM alignment and exact Finish count locally.
    async def test_write_guards_and_single_reader(self) -> None:
        call = await self.client.allocate(self.endpoint, "turn", AudioFormat(), 4)
        with self.assertRaises(InvalidTransition):
            await call.send_audio(0, PCM)
        events = call.events()
        await anext(events)
        with self.assertRaises(InvalidTransition):
            call.events()
        for sequence, pcm in ((1, PCM), (True, PCM), (0, b"x"), (0, b"x" * 3202)):
            with self.assertRaises(ValueError):
                await call.send_audio(sequence, pcm)
        await call.send_audio(0, PCM)
        with self.assertRaises(ValueError):
            await call.finish(2)
        await call.finish(1)
        with self.assertRaises(InvalidTransition):
            await call.send_audio(1, PCM)
        self.assertEqual([e.kind async for e in events][-1], "final")
        await self.empty()

    # Concurrent writes are serialized and the remote worker receives the original sample order.
    async def test_serialized_writes(self) -> None:
        call, events = await self.accepted()
        chunks = [bytes([i, 0]) * 320 for i in range(3)]
        await asyncio.gather(*(call.send_audio(i, pcm) for i, pcm in enumerate(chunks)))
        await call.finish(3)
        self.assertEqual([e.kind async for e in events][-1], "final")
        self.assertEqual(self.server.fake.audio, chunks)

    # Actual worker admission is authoritative even when two calls share one transport channel.
    async def test_full_capacity_status_mapping(self) -> None:
        a, _ = await self.accepted("a")
        b, _ = await self.accepted("b")
        with self.assertRaises(WorkerFailure) as error:
            await self.accepted("rejected")
        self.assertEqual(error.exception.code, "RESOURCE_EXHAUSTED")
        self.assertTrue(error.exception.retryable)
        self.assertEqual(self.pool.channel_count, 1)
        a.cancel()
        b.cancel()
        await self.empty()

    # A stream creation failure maps safely and returns its native reservation exactly once.
    async def test_native_creation_failure(self) -> None:
        self.server.fake.fail_open = True
        with self.assertRaises(WorkerFailure) as error:
            await self.accepted()
        self.assertEqual(error.exception.code, "INTERNAL")
        self.assertNotIn("native", str(error.exception))
        await self.empty()

    # Cancellation while native decoding runs retains remote capacity until decode safely exits.
    async def test_cancel_during_native_work_has_no_late_output(self) -> None:
        call, events = await self.accepted()
        self.server.fake.unblock.clear()
        await call.send_audio(0, PCM)
        await eventually(self.server.fake.started.is_set)
        call.cancel()
        call.cancel()
        with self.assertRaises(WorkerFailure) as error:
            await anext(events)
        self.assertEqual(error.exception.code, "CANCELLED")
        self.assertEqual((await self.client.get_status(self.endpoint, 1)).occupied_slots, 1)
        self.server.fake.unblock.set()
        await self.empty()

    # Cancelling a caller awaiting a response remains task cancellation, not a worker exception.
    async def test_reader_task_cancellation_cancels_rpc(self) -> None:
        call, events = await self.accepted()
        read = asyncio.create_task(anext(events))
        await asyncio.sleep(0)
        read.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await read
        await self.empty()

    # Abandoning the response iterator still frees the channel when the RPC deadline expires.
    async def test_deadline_status_and_release(self) -> None:
        call = await self.client.allocate(self.endpoint, "timeout", AudioFormat(), 0.5)
        events = call.events()
        with self.assertRaises(WorkerFailure) as error:
            async for _ in events:
                pass
        self.assertEqual(error.exception.code, "DEADLINE_EXCEEDED")
        await self.empty()

    # Retiring a channel keeps its healthy stream alive while preventing new allocations.
    async def test_retirement_preserves_existing_rpc(self) -> None:
        call, events = await self.accepted()
        self.pool.retire(self.endpoint)
        with self.assertRaises(WorkerFailure):
            await self.client.allocate(self.endpoint, "new", AudioFormat(), 1)
        await call.send_audio(0, PCM)
        await call.finish(1)
        self.assertEqual([e.kind async for e in events][-1], "final")
        await eventually(lambda: self.pool.channel_count == 0)

    # Reject invalid IDs and deadlines before consuming a channel or reserving worker capacity.
    async def test_invalid_allocate_arguments(self) -> None:
        for timeout in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                await self.client.allocate(self.endpoint, "turn", AudioFormat(), timeout)
        for identity in ("", "a/b", "é", "a" * 65):
            with self.assertRaises(ValueError):
                await self.client.allocate(self.endpoint, identity, AudioFormat(), 1)
        self.assertEqual(self.pool.channel_count, 0)

    # Timestamp staleness from poll start, using only locally known worker identity.
    async def test_status_uses_poll_start(self) -> None:
        client = GrpcWorkerClient(self.pool, clock=lambda: 123.0)
        snapshot = await client.get_status(self.endpoint, 1)
        self.assertEqual(snapshot.sampled_at, 123)
        self.assertEqual(snapshot.endpoint, self.endpoint)

    # Two healthy utterances finish independently on the same channel, with no state crossover.
    async def test_multiplexed_successful_streams(self) -> None:
        a, ae = await self.accepted("a")
        b, be = await self.accepted("b")
        await asyncio.gather(a.send_audio(0, PCM), b.send_audio(0, PCM))
        await asyncio.gather(a.finish(1), b.finish(1))

        # Drain one response path per utterance while both RPCs remain independent.
        async def drain(events):
            return [event async for event in events]

        first, second = await asyncio.gather(drain(ae), drain(be))
        self.assertEqual((first[-1].utterance_id, second[-1].utterance_id), ("a", "b"))
        self.assertEqual((first[-1].kind, second[-1].kind), ("final", "final"))
        self.assertEqual(self.pool.channel_count, 1)
        await self.empty()

    # A deadline releases the channel even when no response iterator was ever opened.
    async def test_completely_unread_rpc_releases_lease(self) -> None:
        call = await self.client.allocate(self.endpoint, "unread", AudioFormat(), 0.5)
        await eventually(lambda: self.pool.active_calls == 0)
        await self.empty()
        call.cancel()

    # Cancellation during native creation cannot release capacity before that operation returns.
    async def test_cancel_while_awaiting_acceptance(self) -> None:
        self.server.fake.allow_open.clear()
        call = await self.client.allocate(self.endpoint, "opening", AudioFormat(), 4)
        events = call.events()
        reader = asyncio.create_task(anext(events))
        await eventually(self.server.fake.opening.is_set)
        reader.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await reader
        self.assertEqual((await self.client.get_status(self.endpoint, 1)).occupied_slots, 1)
        self.server.fake.allow_open.set()
        await self.empty()
        self.assertEqual([operation for operation, _ in self.server.fake.calls].count("close"), 1)

    # Draining is unavailable rather than a capacity snapshot which can still be allocated.
    async def test_draining_worker_rejects_allocation(self) -> None:
        self.server.lifecycle.start_draining()
        with self.assertRaises(WorkerFailure) as error:
            await self.accepted()
        self.assertEqual(error.exception.code, "UNAVAILABLE")
        self.assertTrue(error.exception.retryable)
        await self.empty()

    # Native decode failures remain utterance errors and never leak a capacity reservation.
    async def test_decode_failure_maps_status(self) -> None:
        call, events = await self.accepted()
        self.server.fake.fail_decode = True
        await call.send_audio(0, PCM)
        with self.assertRaises(WorkerFailure) as error:
            await anext(events)
        self.assertEqual(error.exception.code, "INTERNAL")
        await self.empty()

    # Explicitly closing a response reader cancels its still-open bidirectional RPC.
    async def test_close_events_cancels_open_rpc(self) -> None:
        _, events = await self.accepted()
        await events.aclose()
        await self.empty()
