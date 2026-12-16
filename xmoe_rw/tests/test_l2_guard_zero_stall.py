"""Offline checks for the L2 protection lines and the zero-stall rule.

Everything here runs on CPU with byte accounting only: no CUDA, no model weights.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from xmoe_rw.scheduler import (
    GIB,
    CoprocessorMode,
    J2CoProcessorScheduler,
    JobKind,
    JobRequest,
    PinConflictError,
    SchedulerConfig,
    SchedulerError,
    ZeroStallViolationError,
)


def gib(value: float) -> int:
    """Whole-byte GiB without float truncation."""
    return int(round(value * GIB))


def card(**overrides: object) -> J2CoProcessorScheduler:
    """One 12 GiB co-processor with a 9.5 GiB anchor pin (the 5070 shape)."""
    kwargs: dict[str, object] = {
        "vram_bytes": 12 * GIB,
        "anchor_pinned_bytes": int(9.5 * GIB),
    }
    kwargs.update(overrides)
    return J2CoProcessorScheduler(SchedulerConfig(**kwargs))  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# resident workspace cap
# --------------------------------------------------------------------------- #
class ResidentWorkspaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sched = card()

    def test_cap_is_enforced_fail_closed(self) -> None:
        used = self.sched.reserve_workspace(gib(0.9), guest_id="oss_e3")
        self.assertEqual(used, gib(0.9))
        self.assertEqual(self.sched.workspace_headroom(), gib(0.6))
        with self.assertRaises(PinConflictError) as ctx:
            self.sched.reserve_workspace(gib(0.7), guest_id="oss_e4")
        self.assertIn("resident workspace full", str(ctx.exception))
        self.assertEqual(self.sched.workspace_used_bytes(), gib(0.9))

    def test_release_returns_the_room(self) -> None:
        self.sched.reserve_workspace(gib(1.0), guest_id="oss_e3")
        self.sched.reserve_workspace(gib(0.5), guest_id="dense_ffn9")
        self.assertEqual(self.sched.workspace_used_bytes(), gib(1.5))
        self.sched.release_workspace(guest_id="oss_e3")
        self.assertEqual(self.sched.workspace_used_bytes(), gib(0.5))
        self.sched.release_workspace(guest_id="dense_ffn9")
        self.assertEqual(self.sched.workspace_headroom(), gib(1.5))

    def test_free_bytes_deduct_workspace(self) -> None:
        self.assertEqual(self.sched.free_bytes(), gib(2.5))
        self.sched.reserve_workspace(gib(1.0), guest_id="oss_e3")
        self.assertEqual(self.sched.free_bytes(), gib(1.5))

    def test_negative_request_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.sched.reserve_workspace(-1)


# --------------------------------------------------------------------------- #
# the anchor's own decode room
# --------------------------------------------------------------------------- #
class DecodePriorityTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sched = card()

    def test_cross_moe_headroom_is_clamped_by_workspace(self) -> None:
        self.assertEqual(self.sched.headroom_for(JobKind.CROSS_MOE), gib(1.5))
        self.sched.reserve_workspace(gib(1.0), guest_id="oss_e3")
        self.assertEqual(self.sched.headroom_for("cross_moe"), gib(0.5))

    def test_resident_fragment_over_cap_is_refused_at_intake(self) -> None:
        self.sched.reserve_workspace(gib(1.0), guest_id="oss_e3")
        record = self.sched.submit(
            JobRequest("frag", "cross_moe", payload_bytes=gib(0.6))
        )
        self.assertFalse(record.accepted)
        self.assertTrue(record.blocked_reason)
        self.assertIn("headroom", record.blocked_reason)
        self.assertEqual(self.sched.stats()["rejected_pin"], 1)

    def test_evolve_defers_while_a_token_is_decoding(self) -> None:
        with self.sched.decode_window():
            self.assertTrue(self.sched.decode_active())
            decision = self.sched.step()
            stats = self.sched.stats()
        self.assertFalse(decision.accepted)
        self.assertIsNone(decision.job_id)
        self.assertEqual(decision.mode, CoprocessorMode.CO_EVOLVE_IDLE)
        self.assertIn("decode_priority_guard", decision.notes)
        self.assertEqual(stats["evolve_defers"], 1)
        self.assertEqual(stats["decode_depth"], 1)
        self.assertEqual(self.sched.stats()["decode_depth"], 0)

    def test_between_turns_the_idle_slice_is_usable(self) -> None:
        decision = self.sched.step()
        self.assertTrue(decision.accepted)
        self.assertTrue(any(n.startswith("idle_slice_bytes:") for n in decision.notes))
        self.assertEqual(self.sched.stats()["idle_slices"], 1)

    def test_evolve_jobs_never_run_inside_a_decode_window(self) -> None:
        self.sched.submit(JobRequest("evolve1", "evolve", payload_bytes=0, write_bytes=4096))
        with self.sched.decode_window():
            decision = self.sched.step()
        self.assertFalse(decision.accepted)
        self.assertIn("decode_priority_guard", decision.notes)
        self.assertEqual(len(self.sched.queued), 1)


# --------------------------------------------------------------------------- #
# microstep budget
# --------------------------------------------------------------------------- #
class MicrostepBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sched = card()

    def test_sub_budget_microstep_is_allowed(self) -> None:
        with self.sched.decode_window():
            result = self.sched.evolve_microstep(1.5, write_bytes=8192)
        self.assertTrue(result["allowed"])
        self.assertGreater(result["charge_bytes"], 0)
        self.assertEqual(result["duration_ms"], 1.5)
        self.assertEqual(self.sched.stats()["idle_slices"], 1)
        self.assertEqual(self.sched.stats()["evolve_defers"], 0)

    def test_over_budget_microstep_is_deferred(self) -> None:
        with self.sched.decode_window():
            result = self.sched.evolve_microstep(10.0)
        self.assertFalse(result["allowed"])
        self.assertEqual(result["charge_bytes"], 0)
        self.assertTrue(result["note"].startswith("microstep_over_budget"))
        self.assertEqual(self.sched.stats()["evolve_defers"], 1)

    def test_microstep_yields_to_a_running_job(self) -> None:
        self.sched.submit(JobRequest("gen_big", "gen", payload_bytes=gib(2.0)))
        self.sched.step()
        result = self.sched.evolve_microstep(1.0)
        self.assertFalse(result["allowed"])
        self.assertTrue(result["note"].startswith("microstep_gpu_busy"))

    def test_negative_duration_is_a_programming_error(self) -> None:
        with self.assertRaises(ValueError):
            self.sched.evolve_microstep(-0.5)

    def test_budget_is_configurable(self) -> None:
        sched = card(microstep_budget_ms=0.5)
        self.assertFalse(sched.evolve_microstep(1.2)["allowed"])
        self.assertTrue(sched.evolve_microstep(0.4)["allowed"])


# --------------------------------------------------------------------------- #
# exclusive multimodal swap
# --------------------------------------------------------------------------- #
class ExclusiveMultimodalSwapTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sched = card()
        self.resident = gib(1.0)
        self.sched.reserve_workspace(self.resident, guest_id="oss_e3")

    def test_big_core_borrows_the_workspace_then_gives_it_back(self) -> None:
        record = self.sched.submit(
            JobRequest("render1", "gen", payload_bytes=gib(2.0))
        )
        self.assertTrue(record.accepted)
        self.assertTrue(record.exclusive)

        decision = self.sched.step()
        self.assertEqual(decision.mode, CoprocessorMode.DIRECT_MULTIMODAL_GEN)
        self.assertTrue(any(n.startswith("workspace_swapped_out:") for n in decision.notes))
        self.assertEqual(self.sched.workspace_used_bytes(), 0)
        self.assertEqual(self.sched.workspace_swapped_bytes, self.resident)

        with self.assertRaises(PinConflictError):
            self.sched.reserve_workspace(1, guest_id="late")

        done = self.sched.complete("render1")
        self.assertIn("hand_back_to_idle", done.notes)
        self.assertTrue(any(n.startswith("workspace_restored:") for n in done.notes))
        self.assertEqual(self.sched.workspace_used_bytes(), self.resident)
        self.assertEqual(self.sched.mode, CoprocessorMode.CO_EVOLVE_IDLE)
        self.assertEqual(self.sched.stats()["exclusive_swaps"], 1)

    def test_small_core_never_touches_the_workspace(self) -> None:
        record = self.sched.submit(
            JobRequest("render_small", "gen", payload_bytes=gib(0.4))
        )
        self.assertTrue(record.accepted)
        self.assertFalse(record.exclusive)
        decision = self.sched.step()
        self.assertEqual(decision.mode, CoprocessorMode.DIRECT_MULTIMODAL_GEN)
        self.assertFalse(any(n.startswith("workspace_swapped_out:") for n in decision.notes))
        self.assertEqual(self.sched.workspace_used_bytes(), self.resident)
        self.assertEqual(self.sched.stats()["exclusive_swaps"], 0)

    def test_core_too_big_even_with_swap_is_refused(self) -> None:
        record = self.sched.submit(
            JobRequest("render_huge", "gen", payload_bytes=gib(6.0))
        )
        self.assertFalse(record.accepted)
        self.assertFalse(record.exclusive)
        self.assertEqual(self.sched.stats()["rejected_pin"], 1)

    def test_exclusive_can_be_declined_explicitly(self) -> None:
        record = self.sched.submit(
            JobRequest("render_polite", "gen", payload_bytes=gib(2.0), exclusive=False)
        )
        self.assertFalse(record.accepted)


# --------------------------------------------------------------------------- #
# zero-stall asynchronous promotion
# --------------------------------------------------------------------------- #
class ZeroStallPromotionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sched = card()

    def test_blocking_await_on_the_token_path_is_refused(self) -> None:
        promo = self.sched.request_async_promotion(
            "oss_e7", gib(0.5), request_id="p1"
        )
        self.assertFalse(promo.resident)
        with self.sched.decode_window():
            with self.assertRaises(ZeroStallViolationError) as ctx:
                self.sched.await_promotion("p1", blocking=True)
        self.assertIn("refusing to block a decoding token", str(ctx.exception))
        self.assertEqual(self.sched.stats()["zero_stall_refusals"], 1)
        self.assertFalse(self.sched.await_promotion("p1"))
        self.assertEqual(self.sched.promotion_queue(), [promo])

    def test_off_the_token_path_blocking_drains(self) -> None:
        self.sched.request_async_promotion("oss_e7", gib(0.5), request_id="p1")
        self.assertTrue(self.sched.await_promotion("p1", blocking=True))
        self.assertTrue(self.sched.promotion("p1").resident)
        self.assertEqual(self.sched.workspace_used_bytes(), gib(0.5))

    def test_unknown_or_duplicate_request_ids(self) -> None:
        self.sched.request_async_promotion("a", 1024, request_id="p1")
        with self.assertRaises(SchedulerError):
            self.sched.request_async_promotion("b", 1024, request_id="p1")
        with self.assertRaises(SchedulerError):
            self.sched.await_promotion("nope")

    def test_drain_respects_the_workspace_cap(self) -> None:
        self.sched.request_async_promotion("guest_a", gib(1.2), request_id="pa")
        self.sched.request_async_promotion("guest_b", gib(0.6), request_id="pb")
        drained = self.sched.drain_promotions()
        self.assertEqual([p.guest_id for p in drained], ["guest_a"])
        stats = self.sched.stats()
        self.assertEqual(stats["promotion_drains"], 1)
        self.assertEqual(stats["promotion_defers"], 1)
        self.assertEqual(stats["promotion_backlog"], 1)
        self.assertIn("needs", self.sched.promotion("pb").meta["defer"])

        self.sched.release_workspace(guest_id="guest_a")
        drained = self.sched.drain_promotions()
        self.assertEqual([p.guest_id for p in drained], ["guest_b"])
        self.assertEqual(self.sched.stats()["promotion_backlog"], 0)

    def test_drain_honours_byte_and_item_budgets(self) -> None:
        self.sched.request_async_promotion("guest_a", gib(1.0), request_id="pa")
        self.assertEqual(self.sched.drain_promotions(max_bytes=gib(0.5)), [])
        self.assertEqual(len(self.sched.drain_promotions(max_items=0)), 0)
        self.assertEqual(len(self.sched.drain_promotions(max_items=1)), 1)

    def test_drain_is_deferred_during_an_exclusive_render(self) -> None:
        self.sched.reserve_workspace(gib(1.0), guest_id="oss")
        self.sched.submit(JobRequest("render1", "gen", payload_bytes=gib(2.0)))
        self.sched.step()
        self.sched.request_async_promotion("guest_new", gib(0.2), request_id="pn")
        self.assertEqual(self.sched.drain_promotions(), [])
        self.assertEqual(self.sched.promotion("pn").meta["defer"], "workspace_swapped")
        self.sched.complete("render1")
        self.assertEqual(len(self.sched.drain_promotions()), 1)


class CriticalReadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sched = card()

    def test_sync_jfl_read_on_the_critical_path_is_refused(self) -> None:
        with self.assertRaises(ZeroStallViolationError):
            self.sched.note_critical_read(4096)
        stats = self.sched.stats()
        self.assertEqual(stats["critical_reads"], 1)
        self.assertEqual(stats["zero_stall_refusals"], 1)
        self.assertEqual(stats["critical_read_bytes"], 0)

    def test_resident_j2_reads_are_free_to_block(self) -> None:
        total = self.sched.note_critical_read(4096, source="J2")
        self.assertEqual(total, 4096)
        total = self.sched.note_critical_read(2048, blocking=False, source="JFL")
        self.assertEqual(total, 6144)
        self.assertEqual(self.sched.stats()["zero_stall_refusals"], 0)

    def test_zero_stall_can_be_turned_off_for_benchmarks(self) -> None:
        sched = card(zero_stall=False)
        self.assertEqual(sched.note_critical_read(1024), 1024)
        sched.request_async_promotion("g", 1024, request_id="p")
        self.assertTrue(sched.await_promotion("p", blocking=True, on_critical_path=True))

    def test_stats_expose_every_guard_line(self) -> None:
        stats = self.sched.stats()
        for key in (
            "workspace_cap_bytes",
            "workspace_headroom_bytes",
            "workspace_used_bytes",
            "workspace_swapped_bytes",
            "promotion_backlog",
            "promotion_write_bytes",
            "critical_read_bytes",
            "zero_stall_refusals",
            "evolve_defers",
            "exclusive_swaps",
            "decode_depth",
        ):
            self.assertIn(key, stats)
        snapshot = self.sched.snapshot()
        for key in ("workspace_cap_bytes", "zero_stall", "microstep_budget_ms"):
            self.assertIn(key, snapshot)


if __name__ == "__main__":
    unittest.main()
