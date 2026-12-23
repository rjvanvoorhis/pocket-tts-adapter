"""The cluster queue (`Hub`), with a fake clock. No models are loaded.

    uv run python -m unittest discover -s tests -v
"""

from __future__ import annotations

import asyncio
import unittest

from pocket_tts_adapter.cluster import (
    LEASE_GRACE_S,
    LEASE_MAX_S,
    LOCAL,
    MAX_LOSSES,
    MEMBER_TIMEOUT_S,
    Clip,
    Hub,
    Task,
    VoiceRef,
)

VOICE = VoiceRef("alba", "model", None)
CLIP = Clip(b"wav", 1)
TIERS = {"fast", "quality"}


class HubTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.now = 0.0
        self.hub = Hub(clock=lambda: self.now)

    def submit(self, text: str, tier: str = "fast") -> Task:
        return self.hub.submit(tier, text, VOICE)

    async def take(self, holder: str, tiers: set[str] = TIERS) -> Task | None:
        async with asyncio.timeout(1):
            return await self.hub.take(tiers, holder)

    async def assert_nothing_to_take(self, holder: str) -> None:
        with self.assertRaises(TimeoutError):
            async with asyncio.timeout(0.05):
                await self.hub.take(TIERS, holder)

    def assert_complete(self, task: Task, holder: str) -> None:
        self.assertTrue(self.hub.complete(task.id, holder, CLIP))
        self.assertIs(task.future.result(), CLIP)

    async def test_fifo_and_tier_filtering(self) -> None:
        first = self.submit("1", "quality")
        second = self.submit("2", "fast")
        third = self.submit("3", "quality")
        self.assertIs(await self.take(LOCAL, {"fast"}), second)
        self.assertIs(await self.take(LOCAL), first)
        self.assertIs(await self.take(LOCAL), third)

    async def test_waiting_take_gets_a_later_submit(self) -> None:
        waiting = asyncio.create_task(self.hub.take(TIERS, LOCAL))
        await asyncio.sleep(0.01)
        task = self.submit("1")
        async with asyncio.timeout(1):
            self.assertIs(await waiting, task)

    async def test_timed_out_take_loses_nothing(self) -> None:
        await self.assert_nothing_to_take(LOCAL)
        task = self.submit("1")
        self.assertEqual(self.hub.queued("fast"), 1)
        self.assertIs(await self.take(LOCAL), task)

    async def test_take_cancelled_as_work_arrives_loses_nothing(self) -> None:
        waiting = asyncio.create_task(self.hub.take(TIERS, LOCAL))
        await asyncio.sleep(0.01)
        task = self.submit("1")
        waiting.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiting
        self.assertIs(await self.take(LOCAL), task)

    async def test_silent_members_task_is_requeued_first_and_late_result_refused(self) -> None:
        member = self.hub.join("m", 1)
        held = self.submit("1")
        later = self.submit("2")
        self.assertIs(await self.take(member.id), held)
        self.now = MEMBER_TIMEOUT_S
        self.hub.reap()
        self.assertFalse(self.hub.heartbeat(member.id, {held.id}))
        self.assertEqual(self.hub.members(), [])
        self.assertFalse(self.hub.complete(held.id, member.id, CLIP))
        self.assertIsNone(await self.take(member.id))
        self.assertIs(await self.take(LOCAL), held)
        self.assertIs(await self.take(LOCAL), later)
        self.assertEqual(held.losses, 1)

    async def test_several_requeued_tasks_keep_their_order(self) -> None:
        member = self.hub.join("m", 2)
        tasks = [self.submit(str(i)) for i in range(3)]
        await self.take(member.id)
        await self.take(member.id)
        self.hub.leave(member.id, abandon=True)
        self.assertEqual([await self.take(LOCAL) for _ in tasks], tasks)

    async def test_lease_missing_from_heartbeats_is_requeued_after_the_grace(self) -> None:
        member = self.hub.join("m", 2)
        listed = self.submit("1")
        missing = self.submit("2")
        await self.take(member.id)
        await self.take(member.id)
        self.now = LEASE_GRACE_S
        self.hub.heartbeat(member.id, {listed.id})
        self.hub.reap()
        self.assertEqual(self.hub.queued("fast"), 0)
        self.now = LEASE_GRACE_S + 1
        self.hub.reap()
        self.assertEqual(self.hub.queued("fast"), 1)
        self.assertIs(await self.take(LOCAL), missing)
        self.assert_complete(listed, member.id)

    async def test_stuck_render_is_requeued_even_if_listed(self) -> None:
        member = self.hub.join("m", 1)
        task = self.submit("1")
        await self.take(member.id)
        self.now = LEASE_MAX_S + 1
        self.hub.heartbeat(member.id, {task.id})
        self.hub.reap()
        self.assertIs(await self.take(LOCAL), task)

    async def test_member_error_makes_the_task_local_only(self) -> None:
        member = self.hub.join("m", 1)
        task = self.submit("1")
        await self.take(member.id)
        self.assertTrue(self.hub.member_error(task.id, member.id, "boom"))
        self.assertFalse(self.hub.member_error(task.id, member.id, "boom"))
        self.assertTrue(task.local_only)
        self.assertFalse(task.future.done())
        await self.assert_nothing_to_take(member.id)
        other = self.submit("2")
        self.assertIs(await self.take(member.id), other)
        self.assertIs(await self.take(LOCAL), task)

    async def test_release_requeues_without_penalty(self) -> None:
        member = self.hub.join("m", 1)
        task = self.submit("1")
        await self.take(member.id)
        self.hub.release(task.id, member.id)
        self.assertEqual((task.losses, task.local_only), (0, False))
        self.assertIs(await self.take(member.id), task)

    async def test_repeated_losses_make_the_task_local_only(self) -> None:
        task = self.submit("1")
        for loss in range(1, MAX_LOSSES + 1):
            member = self.hub.join("m", 1)
            self.assertIs(await self.take(member.id), task)
            self.now += MEMBER_TIMEOUT_S
            self.hub.reap()
            self.assertEqual(task.losses, loss)
            self.assertEqual(task.local_only, loss == MAX_LOSSES)
        await self.assert_nothing_to_take(self.hub.join("m", 1).id)
        self.assertIs(await self.take(LOCAL), task)

    async def test_draining_ends_waiting_polls_and_lets_held_work_finish(self) -> None:
        member = self.hub.join("m", 2)
        task = self.submit("1")
        await self.take(member.id)
        polling = asyncio.create_task(self.hub.take(TIERS, member.id))
        await asyncio.sleep(0.01)
        self.hub.leave(member.id, abandon=False)
        async with asyncio.timeout(1):
            self.assertIsNone(await polling)
        self.submit("2")
        self.assertIsNone(await self.take(member.id))
        self.assertTrue(self.hub.members()[0]["draining"])
        self.assert_complete(task, member.id)
        self.assertEqual(self.hub.members(), [])

    async def test_abandon_requeues_at_once(self) -> None:
        member = self.hub.join("m", 1)
        task = self.submit("1")
        await self.take(member.id)
        self.hub.leave(member.id, abandon=True)
        self.assertEqual(self.hub.members(), [])
        self.assertEqual((self.hub.queued("fast"), task.losses), (1, 0))

    async def test_cancel_queued_and_held(self) -> None:
        held = self.submit("1")
        queued = self.submit("2")
        member = self.hub.join("m", 1)
        await self.take(member.id)
        self.hub.cancel(queued)
        self.hub.cancel(held)
        self.hub.cancel(held)
        self.assertEqual((self.hub.queued("fast"), self.hub.running("fast")), (0, 0))
        self.assertFalse(self.hub.complete(held.id, member.id, CLIP))
        self.hub.fail_local(held, RuntimeError("late"))
        self.assertFalse(held.future.done())

    async def test_completing_a_cancelled_future_is_accepted(self) -> None:
        task = self.submit("1")
        await self.take(LOCAL)
        task.future.cancel()
        self.assertTrue(self.hub.complete(task.id, LOCAL, CLIP))
        self.assertEqual(self.hub.running("fast"), 0)

    async def test_fail_local_reaches_the_caller(self) -> None:
        task = self.submit("1")
        await self.take(LOCAL)
        self.hub.fail_local(task, ValueError("bad"))
        with self.assertRaises(ValueError):
            task.future.result()

    async def test_local_is_never_reaped(self) -> None:
        task = self.submit("1")
        await self.take(LOCAL)
        self.now = 10 * LEASE_MAX_S
        self.hub.reap()
        self.assertEqual((self.hub.queued("fast"), self.hub.running("fast")), (0, 1))
        self.assert_complete(task, LOCAL)


if __name__ == "__main__":
    unittest.main()
