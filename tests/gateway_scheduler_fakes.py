"""Control membership, status and delayed acceptance without wall-clock guessing."""

import asyncio
from collections import defaultdict, deque

from asr_gateway.domain.worker_snapshot import WorkerSnapshot, WorkerState
from asr_gateway.ports.worker_client import WorkerEvent
from gateway_utterance_fakes import FakeCall


class QueueDiscovery:
    # Feed complete views explicitly, including uncertainty and eventual reconciliation.
    def __init__(self) -> None:
        self.queue = asyncio.Queue()
        self.closed = False

    # Make cancellation observable so monitor shutdown cannot abandon a watch owner.
    async def snapshots(self):
        try:
            while True:
                value = await self.queue.get()
                if isinstance(value, Exception):
                    raise value
                yield value
        finally:
            self.closed = True


class SchedulerClient:
    # Record both actual call owners and control gates for late/cancelled allocations.
    def __init__(self) -> None:
        self.calls = []
        self.failures = defaultdict(deque)
        self.open_gates = {}
        self.ignore_open_cancel = set()
        self.suppress_acceptance = set()
        self.after_open = lambda endpoint: None
        self.status_gates = {}
        self.status_errors = {}
        self.ignore_status_cancel = set()
        self.status_calls = []
        self.status_active = self.status_peak = 0

    # Never write audio here: successful acceptance must be handed to the application first.
    async def allocate(self, endpoint, utterance_id, audio_format, rpc_timeout_seconds):
        call = FakeCall(utterance_id)
        self.calls.append((endpoint, call, rpc_timeout_seconds))
        if self.failures[endpoint]:
            raise self.failures[endpoint].popleft()
        if endpoint in self.open_gates:
            try:
                await self.open_gates[endpoint].wait()
            except asyncio.CancelledError:
                if endpoint not in self.ignore_open_cancel:
                    call.cancel()
                    raise
                await self.open_gates[endpoint].wait()
        self.after_open(endpoint)
        if endpoint not in self.suppress_acceptance:
            call.accepted = True
            call.queue.put_nowait(WorkerEvent(utterance_id, "accepted"))
        return call

    # Gate status operations and count live owners, including cancellation cleanup.
    async def get_status(self, endpoint, timeout_seconds):
        self.status_calls.append(endpoint)
        self.status_active += 1
        self.status_peak = max(self.status_peak, self.status_active)
        try:
            if endpoint in self.status_gates:
                try:
                    await self.status_gates[endpoint].wait()
                except asyncio.CancelledError:
                    if endpoint not in self.ignore_status_cancel:
                        raise
                    await self.status_gates[endpoint].wait()
            if endpoint in self.status_errors:
                raise self.status_errors[endpoint]
            return WorkerSnapshot(endpoint, WorkerState.READY, 1, 0, 0)
        finally:
            self.status_active -= 1
