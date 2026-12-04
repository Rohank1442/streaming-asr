"""Prove the channel ceiling and retirement ownership independently of networking."""

import asyncio
import unittest

from asr_gateway.domain.errors import WorkerFailure
from asr_gateway.domain.worker_snapshot import WorkerEndpoint
from asr_gateway.infrastructure.worker.channels import WorkerChannelPool
from gateway_utterance_fakes import eventually


class ControlledChannel:
    # Block physical close so tests distinguish logical retirement from resource release.
    def __init__(self, address: str) -> None:
        self.address = address
        self.entered = asyncio.Event()
        self.allow_close = asyncio.Event()
        self.closed = 0
        self.fail_close = False

    # Count actual close owners, optionally simulating a transport cleanup failure.
    async def close(self) -> None:
        self.entered.set()
        await self.allow_close.wait()
        self.closed += 1
        if self.fail_close:
            raise RuntimeError("test close failed")


class WorkerChannelTests(unittest.IsolatedAsyncioTestCase):
    # Construct two process identities which deliberately reuse one network address.
    async def asyncSetUp(self) -> None:
        self.created = []
        self.old = WorkerEndpoint("old", "127.0.0.1:50051")
        self.new = WorkerEndpoint("new", self.old.address)
        self.pool = WorkerChannelPool(2, self.factory)

    # Collect physical channels without involving grpc internals or external sockets.
    def factory(self, address):
        channel = ControlledChannel(address)
        self.created.append(channel)
        return channel

    # Always unblock cleanup, including tests which intentionally interrupt close waiters.
    async def asyncTearDown(self) -> None:
        for channel in self.created:
            channel.allow_close.set()
            channel.fail_close = False
        try:
            await self.pool.aclose()
        except RuntimeError:
            pass

    # Independent RPCs share a channel; duplicate release cannot corrupt reference accounting.
    async def test_reuse_and_idempotent_release(self) -> None:
        a, b = self.pool.acquire(self.old), self.pool.acquire(self.old)
        self.assertIs(a.channel, b.channel)
        self.assertEqual(self.pool.active_calls, 2)
        a.release()
        a.release()
        b.release()
        self.assertEqual((self.pool.active_calls, self.pool.channel_count), (0, 1))

    # A membership change blocks new RPCs without closing the live old process channel.
    async def test_retire_preserves_calls_and_distinguishes_restart(self) -> None:
        old = self.pool.acquire(self.old)
        self.pool.retire(self.old)
        with self.assertRaises(WorkerFailure) as error:
            self.pool.acquire(self.old)
        self.assertEqual(error.exception.code, "UNAVAILABLE")
        new = self.pool.acquire(self.new)
        self.assertIsNot(old.channel, new.channel)
        self.assertFalse(old.channel.entered.is_set())
        old.release()
        await old.channel.entered.wait()
        self.assertEqual(self.pool.channel_count, 2)
        old.channel.allow_close.set()
        await eventually(lambda: self.pool.channel_count == 1)
        new.release()

    # Neither a live nor a physically closing channel may be evicted to bypass the limit.
    async def test_ceiling_includes_retiring_and_closing(self) -> None:
        self.pool = WorkerChannelPool(1, self.factory)
        lease = self.pool.acquire(self.old)
        self.pool.retire(self.old)
        for release in (False, True):
            if release:
                lease.release()
                await lease.channel.entered.wait()
            with self.assertRaises(WorkerFailure) as error:
                self.pool.acquire(self.new)
            self.assertEqual(error.exception.code, "RESOURCE_EXHAUSTED")
        lease.channel.allow_close.set()
        await eventually(lambda: self.pool.channel_count == 0)
        self.pool.acquire(self.new).release()

    # Repeated retire is harmless, and retiring an unknown identity allocates no memory.
    async def test_retire_idle_and_unknown(self) -> None:
        self.pool.retire(self.new)
        self.assertEqual(self.pool.channel_count, 0)
        lease = self.pool.acquire(self.old)
        lease.release()
        self.pool.retire(self.old)
        self.pool.retire(self.old)
        await lease.channel.entered.wait()
        lease.channel.allow_close.set()
        await eventually(lambda: self.pool.channel_count == 0)
        self.assertEqual(lease.channel.closed, 1)

    # Cancellation of shutdown's caller must not release a still-closing channel slot.
    async def test_shutdown_is_shared_and_shielded(self) -> None:
        lease = self.pool.acquire(self.old)
        waiter = asyncio.create_task(self.pool.aclose())
        await lease.channel.entered.wait()
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter
        with self.assertRaises(WorkerFailure):
            self.pool.acquire(self.new)
        self.assertEqual(self.pool.channel_count, 1)
        lease.channel.allow_close.set()
        await self.pool.aclose()
        lease.release()
        self.assertEqual((lease.channel.closed, self.pool.channel_count), (1, 0))

    # An uncertain close stays counted; shutdown reports failure instead of claiming cleanup.
    async def test_close_failure_is_observed_and_fail_closed(self) -> None:
        lease = self.pool.acquire(self.old)
        lease.channel.fail_close = True
        lease.channel.allow_close.set()
        lease.release()
        with self.assertLogs("asr_gateway.infrastructure.worker.channels", level="ERROR"):
            with self.assertRaisesRegex(RuntimeError, "test close failed"):
                await self.pool.aclose()
        self.assertEqual(self.pool.channel_count, 1)

    # Reject nonfinite ownership limits at construction, before any channel exists.
    async def test_invalid_limits(self) -> None:
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                WorkerChannelPool(value)
