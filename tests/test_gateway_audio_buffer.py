"""Verify exact shared-storage ownership, atomic ceilings and close/in-flight behavior."""

import asyncio
import unittest

from asr_gateway.application.audio_buffer import AudioBudget, AudioSpan
from asr_gateway.domain.audio import SampleRange
from asr_gateway.domain.errors import GatewayOverloaded


class GatewayAudioBufferTests(unittest.TestCase):
    def test_slices_share_one_charge_until_last_handle_closes(self) -> None:
        budget = AudioBudget(16, 32)
        account = budget.open_session("s")
        lease = account.own(10, b"abcdef")
        sibling = lease.fork(SampleRange(11, 12))
        self.assertEqual(bytes(sibling.view()), b"cd")
        self.assertEqual(account.used_bytes, 6)
        lease.close()
        account.close()
        account.close()
        self.assertEqual((budget.used_bytes, budget.account_count), (6, 1))
        with self.assertRaises(ValueError):
            budget.open_session("s")
        sibling.close()
        sibling.close()
        self.assertEqual((budget.used_bytes, budget.account_count), (0, 0))
        with self.assertRaises(RuntimeError):
            sibling.view()
        with self.assertRaises(RuntimeError):
            account.own(0, b"xx")

    def test_session_and_global_rejection_leave_both_counters_unchanged(self) -> None:
        budget = AudioBudget(8, 12)
        one, two = budget.open_session("one"), budget.open_session("two")
        first, second = one.own(0, b"abcdef"), two.own(0, b"ghij")
        for owner in (one, two):
            with self.assertRaises(GatewayOverloaded):
                owner.own(10, b"klmn")
            self.assertEqual((one.used_bytes, two.used_bytes, budget.used_bytes), (6, 4, 10))
        first.close()
        replacement = two.own(2, b"klmn")
        self.assertEqual(budget.used_bytes, 8)
        second.close()
        replacement.close()
        one.close()
        two.close()
        self.assertEqual(budget.account_count, 0)

    def test_contiguous_copy_is_separately_charged_and_preserves_raw_bytes(self) -> None:
        budget = AudioBudget(32, 32)
        account = budget.open_session("s")
        span = AudioSpan(
            account, [account.own(5, b"ab"), account.own(6, b"cdef")], SampleRange(5, 8)
        )
        copy = account.copy(span)
        self.assertEqual((copy.payload(), account.used_bytes), (b"abcdef", 12))
        span.close()
        self.assertEqual(account.used_bytes, 6)
        copy.close()
        account.close()
        self.assertEqual(budget.used_bytes, 0)

    def test_failed_copy_releases_no_source_and_uses_no_capacity(self) -> None:
        budget = AudioBudget(8, 8)
        account = budget.open_session("s")
        span = AudioSpan(account, [account.own(0, b"abcdef")], SampleRange(0, 3))
        with self.assertRaises(GatewayOverloaded):
            account.copy(span)
        self.assertEqual((budget.used_bytes, b"".join(span.views())), (6, b"abcdef"))
        span.close()
        account.close()

    def test_ranges_and_ownership_reject_gaps_cross_sessions_and_bad_pcm(self) -> None:
        for start, end in ((-1, 0), (3, 2), (True, 2), (0, 1.0)):
            with self.assertRaises(ValueError):
                SampleRange(start, end)
        budget = AudioBudget(16, 32)
        account, foreign = budget.open_session("one"), budget.open_session("two")
        for pcm in (b"", b"x", bytearray(b"xx")):
            with self.assertRaises(ValueError):
                account.own(0, pcm)
        one, two = account.own(0, b"ab"), foreign.own(2, b"cd")
        with self.assertRaises(ValueError):
            AudioSpan(account, [one, two], SampleRange(0, 3))
        with self.assertRaises(ValueError):
            AudioSpan(account, [one], SampleRange(0, 2))
        with self.assertRaises(ValueError):
            one.fork(SampleRange(0, 2))
        one.close()
        two.close()
        account.close()
        foreign.close()

    def test_overlapping_forks_and_empty_clip_preserve_unique_storage_charge(self) -> None:
        budget = AudioBudget(16, 16)
        account = budget.open_session("s")
        span = AudioSpan(account, [account.own(0, b"abcdefgh")], SampleRange(0, 4))
        left, right = span.fork(SampleRange(0, 3)), span.fork(SampleRange(2, 4))
        empty = span.fork(SampleRange(4, 4))
        self.assertEqual((budget.used_bytes, empty.views()), (8, ()))
        span.close()
        left.close()
        self.assertEqual(budget.used_bytes, 8)
        right.close()
        empty.close()
        account.close()
        self.assertEqual(budget.used_bytes, 0)


class GatewayAudioReservationTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_sessions_cannot_oversubscribe_global_ceiling(self) -> None:
        budget = AudioBudget(4, 8)
        accounts = [budget.open_session(str(i)) for i in range(3)]

        async def reserve(account):
            try:
                return account.own(0, b"abcd")
            except GatewayOverloaded:
                return None

        leases = await asyncio.gather(*(reserve(account) for account in accounts))
        self.assertEqual((sum(lease is not None for lease in leases), budget.used_bytes), (2, 8))
        for lease in leases:
            if lease is not None:
                lease.close()
        for account in accounts:
            account.close()
        self.assertEqual((budget.used_bytes, budget.account_count), (0, 0))
