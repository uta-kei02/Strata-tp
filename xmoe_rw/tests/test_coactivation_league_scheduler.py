"""Offline checks for firing-coupling, the four-tier league and the J2 arbiter."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from xmoe_rw.coactivation import AnchorFireEvent, CoactivationIndex
from xmoe_rw.league import (
    FireLeagueController,
    LeagueCommand,
    LeagueConfig,
    LicenseError,
    Tier,
)
from xmoe_rw.scheduler import (
    CoprocessorMode,
    GIB,
    J2CoProcessorScheduler,
    JobKind,
    JobRequest,
    PinConflictError,
    SchedulerConfig,
    SchedulerError,
)


# --------------------------------------------------------------------------- #
# coactivation
# --------------------------------------------------------------------------- #
class CoactivationIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.index = CoactivationIndex()
        for gid in ("popular", "special", "solo"):
            self.index.register_guest(gid, "gpt_oss", "moe_expert")

    def test_shared_anchor_idf_is_damped(self) -> None:
        for gid in ("popular", "special", "solo"):
            self.index.link(gid, "L0E0")
        self.index.link("special", "L7E3")
        self.assertGreater(self.index.idf("L7E3"), self.index.idf("L0E0"))

    def test_hit_scores_rank_the_specific_guest_first(self) -> None:
        for gid in ("popular", "special", "solo"):
            self.index.link(gid, "L0E0", weight=0.5)
        self.index.link("special", "L7E3", weight=0.5)
        hits = self.index.hit_scores([AnchorFireEvent(0, 0), AnchorFireEvent(7, 3)])
        self.assertEqual(hits[0].guest_id, "special")
        self.assertGreater(hits[0].score, hits[1].score)
        keys = {key for key, _ in hits[0].evidence}
        self.assertEqual(keys, {"L0E0", "L7E3"})

    def test_limit_and_min_score(self) -> None:
        for gid in ("popular", "special", "solo"):
            self.index.link(gid, "L0E0", weight=0.4)
        self.index.link("solo", "L1E1", weight=0.9)
        self.assertEqual(len(self.index.hit_scores([(0, 0, 1.0)], limit=1)), 1)
        strong = self.index.hit_scores([(1, 1, 1.0)], min_score=0.5)
        self.assertEqual([hit.guest_id for hit in strong], ["solo"])

    def test_reinforce_grows_links(self) -> None:
        self.index.link("solo", "L2E5", weight=0.20)
        fired = [AnchorFireEvent(2, 5)]
        before = self.index.weights_for("solo")["L2E5"]
        delta = self.index.reinforce(fired, "solo", 1.0)
        after = self.index.weights_for("solo")["L2E5"]
        self.assertGreater(after, before)
        self.assertGreater(delta, 0.0)
        self.assertGreater(self.index.guest_strength("solo"), 0.0)

    def test_miss_decay_lowers_towards_floor(self) -> None:
        self.index.link("solo", "L2E5", weight=1.0)
        fired = [AnchorFireEvent(2, 5)]
        self.index.reinforce(fired, "solo", -1.0)
        once = self.index.weights_for("solo")["L2E5"]
        self.assertLess(once, 1.0)
        for _ in range(24):
            self.index.reinforce(fired, "solo", -1.0)
        floored = self.index.weights_for("solo")["L2E5"]
        self.assertAlmostEqual(floored, self.index.weight_floor, places=9)
        self.assertGreaterEqual(floored, self.index.weight_floor)

    def test_reinforce_caps_weights(self) -> None:
        self.index.link("solo", "L3E1", weight=7.9)
        for _ in range(20):
            self.index.reinforce([AnchorFireEvent(3, 1)], "solo", 4.0)
        self.assertLessEqual(self.index.weights_for("solo")["L3E1"], self.index.weight_cap)

    def test_tensor_round_trip_keeps_scores(self) -> None:
        self.index.link("special", "L7E3", weight=0.7)
        self.index.link("popular", "L7E3", weight=0.3)
        self.index.reinforce([AnchorFireEvent(7, 3)], "special", 1.0)
        records = {rec.name: rec.values for rec in self.index.to_tensor_dict()}
        clone = CoactivationIndex.from_tensor_dict(records, self.index.export_meta())
        fired = [AnchorFireEvent(7, 3)]
        self.assertEqual(
            [(h.guest_id, round(h.score, 9)) for h in clone.hit_scores(fired)],
            [(h.guest_id, round(h.score, 9)) for h in self.index.hit_scores(fired)],
        )
        self.assertEqual(
            round(clone.guest_strength("special"), 9),
            round(self.index.guest_strength("special"), 9),
        )

    def test_unknown_guest_rejected(self) -> None:
        with self.assertRaises(KeyError):
            self.index.link("nobody", "L0E0")
        with self.assertRaises(KeyError):
            self.index.reinforce([AnchorFireEvent(0, 0)], "nobody", 1.0)
        self.assertNotIn("nobody", self.index)


# --------------------------------------------------------------------------- #
# league
# --------------------------------------------------------------------------- #
class LeagueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = LeagueConfig()
        self.league = FireLeagueController(self.cfg, anchor_family="qwen")
        self.league.register_anchor("qwen_main")
        self.league.register("guest_a", "gpt_oss", "moe_expert")

    def test_anchor_is_j1_and_guest_starts_at_jfl(self) -> None:
        self.assertIs(self.league.tier_of("qwen_main"), Tier.J1)
        self.assertIs(self.league.tier_of("guest_a"), Tier.JFL)
        self.assertIs(self.league.entry("guest_a").ceiling, Tier.J2)

    def test_natural_decay_is_one_eighth_per_tick(self) -> None:
        self.league.observe("guest_a", assoc_score=1.0)
        score = self.league.score_of("guest_a")
        self.league.tick(1)
        self.assertAlmostEqual(self.league.score_of("guest_a"), score * self.cfg.decay, places=9)

    def test_jfl_to_j3_normal_promotion(self) -> None:
        moves = self.league.observe("guest_a", assoc_score=self.cfg.t_j3 + 0.2)
        self.assertEqual([m.command for m in moves], [LeagueCommand.PROMOTE_JFL_TO_J3])
        self.assertIs(self.league.tier_of("guest_a"), Tier.J3)
        self.assertEqual(moves[0].as_dict()["from"], "JFL")
        self.assertEqual(moves[0].as_dict()["to"], "J3")

    def test_jfl_to_j2_one_shot_jump(self) -> None:
        moves = self.league.observe("guest_a", assoc_score=self.cfg.jump_bar + 0.5)
        self.assertEqual([m.command for m in moves], [LeagueCommand.PROMOTE_JFL_TO_J2])
        self.assertIs(self.league.tier_of("guest_a"), Tier.J2)

    def test_j3_to_j2_second_step(self) -> None:
        self.league.observe("guest_a", assoc_score=self.cfg.t_j3 + 0.1)
        moves = self.league.observe("guest_a", assoc_score=self.cfg.t_j2 - self.cfg.t_j3 + 0.4)
        self.assertIn(LeagueCommand.PROMOTE_J3_TO_J2, [m.command for m in moves])
        self.assertIs(self.league.tier_of("guest_a"), Tier.J2)

    def test_foreign_guest_cannot_enter_j1(self) -> None:
        self.league.promote("guest_a", Tier.J3)
        self.league.promote("guest_a", Tier.J2)
        with self.assertRaises(LicenseError):
            self.league.promote("guest_a", Tier.J1)
        self.assertIs(self.league.tier_of("guest_a"), Tier.J2)

    def test_anchor_family_guest_may_reach_j1(self) -> None:
        self.league.register("qwen_extra", "qwen", "dense_ffn")
        self.league.promote("qwen_extra", Tier.J3)
        self.league.promote("qwen_extra", Tier.J2)
        self.assertIs(self.league.promote("qwen_extra", Tier.J1).to_tier, Tier.J1)

    def test_promote_needs_a_hotter_target(self) -> None:
        with self.assertRaises(ValueError):
            self.league.promote("guest_a", Tier.JFL)
        with self.assertRaises(ValueError):
            self.league.demote("guest_a")

    def test_ping_pong_is_blocked_by_afterglow(self) -> None:
        self.league.observe("guest_a", assoc_score=self.cfg.jump_bar + 0.5)
        self.assertIs(self.league.tier_of("guest_a"), Tier.J2)
        self.league.demote("guest_a", reason="bench")
        self.assertIs(self.league.tier_of("guest_a"), Tier.J3)
        self.assertLessEqual(self.league.score_of("guest_a"), self.cfg.t_j2 + self.cfg.reheat_margin)
        # still inside the cooldown window: the old bar alone is not enough
        self.league.observe("guest_a", assoc_score=self.cfg.t_j2 - self.league.score_of("guest_a") + 0.2)
        self.assertIs(self.league.tier_of("guest_a"), Tier.J3)
        # out of cooldown, the same bar is enough again
        self.league.tick(self.cfg.cooldown_ticks + 1, decay=False)
        self.league.observe("guest_a", assoc_score=self.cfg.t_j2 - self.league.score_of("guest_a") + 0.2)
        self.assertIs(self.league.tier_of("guest_a"), Tier.J2)

    def test_sustained_support_demotes_without_help(self) -> None:
        self.league.observe("guest_a", assoc_score=self.cfg.jump_bar + 0.5)
        self.assertIs(self.league.tier_of("guest_a"), Tier.J2)
        moves = self.league.tick(40)
        self.assertIs(self.league.tier_of("guest_a"), Tier.JFL)
        self.assertIn(LeagueCommand.DEMOTE_TO_J3, [m.command for m in moves])
        self.assertIn(LeagueCommand.EVICT_TO_JFL, [m.command for m in moves])

    def test_capacity_pressure_demotes_the_weakest(self) -> None:
        cfg = LeagueConfig(capacity_j2=1)
        league = FireLeagueController(cfg, anchor_family="qwen")
        for name, score in (("strong", 9.0), ("weak", 5.0)):
            league.register(name, "gpt_oss", "moe_expert")
            league.observe(name, assoc_score=score)
            self.assertIs(league.tier_of(name), Tier.J2)
        moves = league.tick(cfg.protect_ticks)
        self.assertIn("capacity pressure", [m.reason for m in moves])
        # capacity pressure moves the weakest victim exactly one tier colder
        self.assertIs(league.tier_of("weak"), Tier.J3)
        self.assertIs(league.tier_of("strong"), Tier.J2)

    def test_stats_and_log(self) -> None:
        self.league.observe("guest_a", assoc_score=self.cfg.t_j3 + 0.2)
        stats = self.league.stats()
        self.assertEqual(stats["by_tier"]["J3"], 1)
        self.assertEqual(stats["transitions"], 1)
        self.assertEqual(len(self.league.promotion_log([LeagueCommand.PROMOTE_JFL_TO_J3])), 1)
        self.assertEqual(len(self.league.promotion_log()), 1)


# --------------------------------------------------------------------------- #
# scheduler
# --------------------------------------------------------------------------- #
class SchedulerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sched = J2CoProcessorScheduler()

    def test_anchor_pin_shrinks_the_playground(self) -> None:
        self.assertEqual(self.sched.pinned_bytes, self.sched.config.anchor_pinned_bytes)
        self.assertEqual(self.sched.free_bytes(), 12 * GIB - self.sched.pinned_bytes)
        self.sched.pin_anchor_bytes(11 * GIB, reason="qwen_experts")
        self.assertEqual(self.sched.pinned_bytes, 11 * GIB)
        self.assertEqual(self.sched.free_bytes(), GIB)
        # pinning never releases bytes on its own
        self.sched.pin_anchor_bytes(10 * GIB)
        self.assertEqual(self.sched.pinned_bytes, 11 * GIB)

    def test_pin_conflict_when_bigger_than_the_card(self) -> None:
        with self.assertRaises(PinConflictError):
            self.sched.pin_anchor_bytes(13 * GIB)

    def test_oversized_guest_stays_blocked(self) -> None:
        rec = self.sched.submit(JobRequest("too_big", "cross_moe", payload_bytes=4 * GIB))
        self.assertFalse(rec.accepted)
        self.assertIn("headroom", rec.blocked_reason)
        self.assertEqual(self.sched.stats()["rejected_pin"], 1)
        self.assertIs(self.sched.step().mode, CoprocessorMode.CO_EVOLVE_IDLE)

    def test_gen_beats_cross_moe_and_hands_the_gpu_back(self) -> None:
        self.sched.submit(JobRequest("moe1", "cross_moe", payload_bytes=GIB))
        self.sched.submit(JobRequest("gen1", "gen", payload_bytes=GIB))
        first = self.sched.step()
        self.assertIs(first.mode, CoprocessorMode.DIRECT_MULTIMODAL_GEN)
        self.assertEqual(first.job_id, "gen1")
        done = self.sched.complete("gen1")
        self.assertIs(done.mode, CoprocessorMode.CO_EVOLVE_IDLE)
        self.assertIn("hand_back_to_idle", done.notes)
        second = self.sched.step()
        self.assertIs(second.mode, CoprocessorMode.CROSS_MOE_EXEC)
        self.assertEqual(second.job_id, "moe1")
        self.sched.complete("moe1")
        third = self.sched.step()
        self.assertIs(third.mode, CoprocessorMode.CO_EVOLVE_IDLE)
        self.assertIsNone(third.job_id)
        hist = self.sched.mode_histogram()
        self.assertGreaterEqual(hist["DIRECT_MULTIMODAL_GEN"], 1)
        self.assertGreaterEqual(hist["CROSS_MOE_EXEC"], 1)
        self.assertGreaterEqual(hist["CO_EVOLVE_IDLE"], 1)

    def test_high_priority_job_preempts_on_a_step_boundary(self) -> None:
        self.sched.submit(JobRequest("moe1", "cross_moe", payload_bytes=GIB))
        self.assertIs(self.sched.step().mode, CoprocessorMode.CROSS_MOE_EXEC)
        self.sched.submit(JobRequest("gen1", "gen", payload_bytes=GIB))
        decision = self.sched.step()
        self.assertIs(decision.mode, CoprocessorMode.DIRECT_MULTIMODAL_GEN)
        self.assertIn("preempted:moe1", decision.notes)
        self.assertEqual(self.sched.stats()["preemptions"], 1)
        self.assertEqual(self.sched.current_job.request.job_id, "gen1")

    def test_no_preemption_when_disabled(self) -> None:
        sched = J2CoProcessorScheduler(SchedulerConfig(allow_preemption=False))
        sched.submit(JobRequest("moe1", "cross_moe", payload_bytes=GIB))
        sched.step()
        sched.submit(JobRequest("gen1", "gen", payload_bytes=GIB))
        decision = sched.step()
        self.assertIs(decision.mode, CoprocessorMode.CROSS_MOE_EXEC)
        self.assertIn("occupied:moe1", decision.notes)
        with self.assertRaises(SchedulerError):
            sched.complete("gen1")

    def test_evolve_is_capped_by_the_idle_slice(self) -> None:
        cfg = self.sched.config
        self.assertLessEqual(self.sched.headroom_for(JobKind.EVOLVE), cfg.max_evolve_bytes)
        self.assertLessEqual(self.sched.headroom_for(JobKind.EVOLVE), cfg.idle_share * cfg.vram_bytes)
        self.assertLessEqual(self.sched.headroom_for("cross_moe"), cfg.max_cross_moe_bytes)

    def test_idle_slice_stops_when_write_budget_is_dry(self) -> None:
        sched = J2CoProcessorScheduler(
            SchedulerConfig(vram_bytes=GIB, anchor_pinned_bytes=GIB, max_evolve_bytes=GIB)
        )
        self.assertEqual(sched.free_bytes(), 0)
        decision = sched.step()
        self.assertFalse(decision.accepted)
        self.assertIn("write_budget_exhausted", decision.notes)
        self.assertIs(decision.mode, CoprocessorMode.CO_EVOLVE_IDLE)
        self.assertEqual(sched.stats()["budget_defers"], 1)

    def test_mode_priority_order_is_gen_cross_evolve(self) -> None:
        gen = JobRequest("g", "gen", payload_bytes=GIB)
        moe = JobRequest("m", "cross_moe", payload_bytes=GIB)
        evolve = JobRequest("e", "evolve", payload_bytes=GIB)
        self.assertGreater(gen.rank, moe.rank)
        self.assertGreater(moe.rank, evolve.rank)
        # an explicit priority overrides the mode default
        forced = JobRequest("f", "evolve", priority=gen.rank + 10)
        self.assertGreater(forced.rank, gen.rank)


if __name__ == "__main__":
    unittest.main()
