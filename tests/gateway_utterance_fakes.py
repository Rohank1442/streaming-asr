"""Controlled application-port fakes shared by G5 orchestration/transport tests.

These are test-only dependencies. Gates control acceptance, writes and result
termination explicitly; no sleeps stand in for worker acceptance or RPC OK.
"""

import asyncio
from collections import deque

from asr_gateway.domain.errors import WorkerFailure
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_gateway.ports.allocation import AcceptedUtterance
from asr_gateway.ports.worker_client import WorkerEvent


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


async def eventually(predicate) -> None:
    async with asyncio.timeout(2):
        while not predicate():
            await asyncio.sleep(0.001)


class FakeCall:
    def __init__(self, identity: str, *, auto_complete: bool = True) -> None:
        self.identity = identity
        self.accepted = self.cancelled = False
        self.cancel_count = 0
        self.writes: list[tuple[int, bytes]] = []
        self.finish_count: int | None = None
        self.finished = asyncio.Event()
        self.write_entered = asyncio.Event()
        self.write_gate = asyncio.Event()
        self.write_gate.set()
        self.ignore_write_cancel = False
        self.auto_complete = auto_complete
        self.write_error: Exception | None = None
        self.queue: asyncio.Queue[WorkerEvent | Exception | None] = asyncio.Queue()

    async def send_audio(self, sequence: int, pcm: bytes) -> None:
        assert self.accepted
        self.write_entered.set()
        try:
            await self.write_gate.wait()
        except asyncio.CancelledError:
            if not self.ignore_write_cancel:
                raise
            await self.write_gate.wait()
        if self.write_error:
            raise self.write_error
        if not self.cancelled:
            assert sequence == len(self.writes)
            self.writes.append((sequence, bytes(pcm)))

    async def finish(self, expected_chunk_count: int) -> None:
        assert self.accepted and expected_chunk_count == len(self.writes)
        self.finish_count = expected_chunk_count
        self.finished.set()
        if self.auto_complete:
            self.complete("recognized")

    def complete(self, text: str = "") -> None:
        self.queue.put_nowait(WorkerEvent(self.identity, "final", text))
        self.queue.put_nowait(None)

    async def events(self):
        while True:
            value = await self.queue.get()
            if isinstance(value, Exception):
                raise value
            if value is None:
                return
            yield value

    def cancel(self) -> None:
        if not self.cancelled:
            self.cancelled = True
            self.cancel_count += 1


class FakeAllocator:
    def __init__(self, *, auto_complete: bool = True) -> None:
        self.gate = asyncio.Event()
        self.gate.set()
        self.auto_complete = auto_complete
        self.ignore_cancel = False
        self.error: WorkerFailure | None = None
        self.calls: dict[str, FakeCall] = {}
        self.options = []
        self.configure = lambda call: None

    async def allocate(self, utterance_id, audio_format, *, deadline, rpc_timeout_seconds):
        call = FakeCall(utterance_id, auto_complete=self.auto_complete)
        self.configure(call)
        self.calls[utterance_id] = call
        self.options.append((deadline, rpc_timeout_seconds))
        try:
            try:
                await self.gate.wait()
            except asyncio.CancelledError:
                if not self.ignore_cancel:
                    raise
                await self.gate.wait()
            if self.error:
                raise self.error
            call.accepted = True
            return AcceptedUtterance(
                utterance_id,
                f"attempt-{utterance_id}",
                WorkerEndpoint("fake-instance", "127.0.0.1:50051"),
                call,
                call.events(),
            )
        except BaseException:
            call.cancel()
            raise


class ScriptedVad:
    def __init__(self, values) -> None:
        self.values = deque(values)
        self.closed = False
        self.entered = asyncio.Event()
        self.gate = asyncio.Event()
        self.gate.set()
        self.error: Exception | None = None
        self.frames = 0

    async def probability(self, frame) -> float:
        self.entered.set()
        await self.gate.wait()
        if self.error:
            raise self.error
        self.frames += 1
        return self.values.popleft() if self.values else 0.1

    async def aclose(self) -> None:
        self.closed = True


class ScriptedVadProvider:
    def __init__(self, values) -> None:
        self.values = values
        self.sessions: dict[str, ScriptedVad] = {}
        self.configure = lambda session: None

    async def open_session(self, session_id):
        session = ScriptedVad(self.values)
        self.configure(session)
        self.sessions[session_id] = session
        return session
