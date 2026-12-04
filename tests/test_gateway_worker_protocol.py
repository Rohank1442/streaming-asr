"""Reject malformed remote output and preserve final-plus-OK through the G5 flow.

A scripted real gRPC peer deliberately violates the contract. These tests do
not replace worker integration: they cover outputs the compliant worker avoids.
"""

import asyncio
import unittest

import grpc
from asr_contracts.v1 import recognition_pb2 as pb
from asr_contracts.v1.rpc import register_worker_handlers
from asr_gateway.application.audio_buffer import AudioBudget
from asr_gateway.application.audio_pipeline import AudioPipeline
from asr_gateway.application.utterance_manager import UtteranceManager
from asr_gateway.config import GatewaySettings
from asr_gateway.domain.errors import WorkerFailure
from asr_gateway.domain.session import AudioFormat
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_gateway.infrastructure.worker.channels import WorkerChannelPool
from asr_gateway.infrastructure.worker.grpc_client import GrpcWorkerClient
from gateway_utterance_fakes import eventually
from gateway_worker_fixture import InjectedEndpointAllocator


class ScriptedWorkerTests(unittest.IsolatedAsyncioTestCase):
    # Own one real grpc server with a configurable response script and status payload.
    async def asyncSetUp(self) -> None:
        self.mode = "normal"
        self.status_response = pb.GetStatusResponse(
            state=pb.WORKER_LIFECYCLE_STATE_READY, capacity=1
        )
        self.status_entered = asyncio.Event()
        self.status_gate = asyncio.Event()
        self.status_gate.set()
        self.final_sent = asyncio.Event()
        self.trailer_gate = asyncio.Event()
        self.trailer_gate.set()
        self.server = grpc.aio.server()
        register_worker_handlers(self.server, self.recognize, self.status)
        port = self.server.add_insecure_port("127.0.0.1:0")
        await self.server.start()
        self.endpoint = WorkerEndpoint("scripted", f"127.0.0.1:{port}")
        self.pool = WorkerChannelPool(1)
        self.client = GrpcWorkerClient(self.pool)

    # Close client calls before the server so cancellation and lease callbacks can run.
    async def asyncTearDown(self) -> None:
        self.trailer_gate.set()
        self.status_gate.set()
        await self.pool.aclose()
        await self.server.stop(0)

    # Emit the chosen contract violation, with post-Finish output kept separate from acceptance.
    async def recognize(self, requests, context):
        first = await anext(requests)
        identity = first.allocate.utterance_id
        accepted = pb.RecognizeEvent(utterance_id=identity, accepted=pb.UtteranceAccepted())
        if self.mode == "partial_first":
            yield pb.RecognizeEvent(utterance_id=identity, partial=pb.Transcript(text="early"))
            return
        if self.mode == "wrong_id":
            accepted.utterance_id = "different"
        yield accepted
        if self.mode == "duplicate_accept":
            yield accepted
        elif self.mode == "final_first":
            yield pb.RecognizeEvent(utterance_id=identity, final=pb.Transcript(text="early"))
        elif self.mode == "empty_partial":
            yield pb.RecognizeEvent(utterance_id=identity, partial=pb.Transcript(text=""))
        elif self.mode == "unknown":
            yield pb.RecognizeEvent(utterance_id=identity)
        async for request in requests:
            if request.HasField("finish"):
                break
        if self.mode == "missing_final":
            return
        final = pb.RecognizeEvent(utterance_id=identity, final=pb.Transcript(text="done"))
        yield final
        self.final_sent.set()
        await self.trailer_gate.wait()
        if self.mode == "duplicate_final":
            yield final
        if self.mode == "bad_trailer":
            await context.abort(
                grpc.StatusCode.INTERNAL, "private native details must stay private"
            )

    # Gate unary calls so cancellation and timeout ownership can be verified deterministically.
    async def status(self, request, context):
        self.status_entered.set()
        await self.status_gate.wait()
        return self.status_response

    # Require malformed streams to surface typed failures rather than silently producing success.
    async def test_invalid_event_order_and_identity(self) -> None:
        for mode in (
            "partial_first",
            "wrong_id",
            "duplicate_accept",
            "final_first",
            "empty_partial",
            "unknown",
        ):
            with self.subTest(mode=mode):
                self.mode = mode
                call = await self.client.allocate(self.endpoint, "turn", AudioFormat(), 2)
                events = call.events()
                with self.assertRaises(WorkerFailure) as error:
                    async for _ in events:
                        pass
                self.assertEqual(error.exception.code, "INTERNAL")
                await eventually(lambda: self.pool.active_calls == 0)

    # A premature EOF, duplicate final or failed trailers cannot complete the iterator successfully.
    async def test_terminal_protocol_failures(self) -> None:
        for mode in ("missing_final", "duplicate_final", "bad_trailer"):
            with self.subTest(mode=mode):
                self.mode = mode
                call = await self.client.allocate(self.endpoint, "turn", AudioFormat(), 2)
                events = call.events()
                await anext(events)
                await call.send_audio(0, b"\0\0")
                await call.finish(1)
                with self.assertRaises(WorkerFailure) as error:
                    _ = [event async for event in events]
                self.assertEqual(error.exception.code, "INTERNAL")
                self.assertNotIn("private", str(error.exception))

    # Missing/unknown enum values and impossible occupancy must not influence future scheduling.
    async def test_malformed_status(self) -> None:
        for response in (
            pb.GetStatusResponse(),
            pb.GetStatusResponse(state=99, capacity=1),
            pb.GetStatusResponse(state=2, capacity=1, occupied_slots=2),
        ):
            self.status_response = response
            with self.assertRaises(WorkerFailure) as error:
                await self.client.get_status(self.endpoint, 1)
            self.assertEqual(error.exception.code, "INTERNAL")

    # Cancelling a poll releases its RPC reference without turning task cancellation into retry.
    async def test_cancel_unary_poll(self) -> None:
        self.status_gate.clear()
        task = asyncio.create_task(self.client.get_status(self.endpoint, 1))
        await self.status_entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await eventually(lambda: self.pool.active_calls == 0)

    # Deadline errors remain typed and no unary lease is left holding a retired channel open.
    async def test_status_deadline(self) -> None:
        self.status_gate.clear()
        with self.assertRaises(WorkerFailure) as error:
            await self.client.get_status(self.endpoint, 0.05)
        self.assertEqual(error.exception.code, "DEADLINE_EXCEEDED")
        await eventually(lambda: self.pool.active_calls == 0)

    # G5 must withhold a received final until the response iterator proves successful trailers.
    async def test_flow_waits_for_ok_and_rejects_post_final_error(self) -> None:
        for mode in ("normal", "bad_trailer"):
            with self.subTest(mode=mode):
                self.mode = mode
                self.trailer_gate.clear()
                self.final_sent.clear()
                budget = AudioBudget(32000, 1024000)
                audio = AudioPipeline(budget.open_session("session"))
                events, fatals = [], []
                manager = UtteranceManager(
                    audio,
                    GatewaySettings(allocation_timeout_ms=1000),
                    InjectedEndpointAllocator(self.client, self.endpoint),
                    events.append,
                    fatals.append,
                )
                try:
                    audio.push(b"ab" * 512)
                    frame = audio.pop_frame()
                    try:
                        manager.process(frame, 0.9)
                    finally:
                        frame.close()
                    drain = asyncio.create_task(manager.finish())
                    await asyncio.wait_for(self.final_sent.wait(), 2)
                    self.assertNotIn("final", [event["type"] for event in events])
                    self.trailer_gate.set()
                    await drain
                    finals = [event for event in events if event["type"] == "final"]
                    errors = [event for event in events if event["type"] == "error"]
                    if mode == "normal":
                        self.assertEqual(len(finals), 1)
                        self.assertEqual(finals[0]["result_sequence"], 0)
                        self.assertEqual(errors, [])
                    else:
                        self.assertEqual(finals, [])
                        self.assertEqual([e["code"] for e in errors], ["INTERNAL"])
                    self.assertEqual(fatals, [])
                finally:
                    self.trailer_gate.set()
                    await manager.aclose()
                    audio.close()
                self.assertEqual((budget.used_bytes, budget.account_count), (0, 0))
