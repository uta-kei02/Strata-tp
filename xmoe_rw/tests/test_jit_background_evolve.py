"""Teach afterwards, ship now: the ``background_after_clip`` maturation curve.

A user looks at the first picture and then asks for the same scene from another
angle.  Making that first answer wait for a half-grown clone -- or answering it
with a blurry approximation -- is the failure this strategy exists to prevent:

* **draw one** ships on the real CLIP teacher (``teacher_blend`` exactly
  ``1.0``), so the first picture is bit for bit what the unmodified pipeline
  would have drawn, and the teacher's conditioning for the whole scene family is
  parked on the host while the encoders are still up;
* the fork that owns that teaching is booked in :mod:`xmoe_rw.l2_fork_pool` as
  ``maturing``, and a chunked learner keeps distilling it *after* the PNG has
  been handed back, inside a memory band that does not fight the UNet;
* an arriving request takes the learner back at a step boundary, so there is
  never a race on the weights or a lock held across a join;
* once both cosines clear the bar the fork becomes ``gated_active``, and the
  next same-family turn draws from it with no CLIP loaded at all -- zero encoder
  calls, ``teacher_blend`` exactly ``0.0``.

Everything below is CPU-only and uses the tiny synthetic teacher and hand-built
UNet from the session tests, so no card and no download is involved.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from test_jit_synthesis_session import PNG_MAGIC, config, tap, tiny_unet_loader
from xmoe_rw.jit_replay import MODE_DIRECT, REPLAY_STATE_FILENAME
from xmoe_rw.jit_synthesis import (
    DEFAULT_BG_EVOLVE_BUDGET_S,
    DEFAULT_BG_EVOLVE_MAX_STEPS,
    DEFAULT_BG_EVOLVE_TARGET_COS,
    DEFAULT_BG_EVOLVE_TARGET_POOLED,
    DEFAULT_STAGE_A2_TARGET_COS,
    JitSynthesisConfig,
    JitSynthesisError,
    JitSynthesisSession,
    R_STATE_FILENAME,
    STRATEGY_BACKGROUND,
    STRATEGY_INLINE,
    STRATEGY_SILENT_MATURATION,
)
from xmoe_rw.l2_fork_pool import (
    POOL_MANIFEST_FILENAME,
    STATE_GATED_ACTIVE,
    STATE_MATURING,
    TRACK_MODALITY_GEN,
)

#: cosines the tiny fixture actually reaches.  An untrained clone scores exactly
#: zero (the residual path is scaled by an alpha that starts at 0).  Under the
#: capped learner rate a probe run put the pair at 0.5171 / 0.3089 after 48 steps
#: and at 0.8497 / 0.9005 after 184, every chunk better than the last and never
#: negative.  The bar therefore sits under the measured floor at the budget this
#: fixture now spends rather than inside the noise band: a fixed high bar made
#: graduation depend on the order the global RNG was consumed in, which is not
#: what a test is for.  The graduation test also pins the improvement over the
#: untrained floor, so a learner that did nothing maths still fails.
REACHABLE_COS = 0.55
REACHABLE_POOLED = 0.90

UNGRADUATED = {"bg_evolve_target_cos": 1.0, "bg_evolve_target_pooled": 1.0}


def bg_config(state_dir: Path, **kw: Any) -> Dict[str, Any]:
    """A background-maturation turn, sized down to the laptop fixture."""
    base: Dict[str, Any] = {
        "evolve_strategy": STRATEGY_BACKGROUND,
        # the capped host rate needs about 184 steps to clear both bars on this
        # fixture, so the budget is a walk with headroom, not a lucky chunk
        "bg_evolve_max_steps": 256,
        "bg_evolve_budget_s": 120.0,
        "bg_evolve_target_cos": REACHABLE_COS,
        "bg_evolve_target_pooled": REACHABLE_POOLED,
    }
    base.update(kw)
    return config(state_dir, **base)


class BackgroundTestCase(unittest.TestCase):
    """One RW state dir per test, plus the shared temp-dir cleanup."""

    def state_dir(self) -> Path:
        root = Path(tempfile.mkdtemp(prefix="xmoe-jit-bg-"))
        self.addCleanup(shutil.rmtree, root, True)
        return root

    def draw_one(
        self, session: JitSynthesisSession, *, prompt: str = "a red fox at dusk"
    ) -> Dict[str, Any]:
        """Run the first turn up to and including the render, return its report."""
        session.start_pre_evolve(
            tap(16),
            prompt,
            bootstrap_prompts=["snow on a tin roof", "a lighthouse in the rain"],
        )
        session.finish_evolve(tap(1, seed=9), prompt, "blurry, low detail")
        return session.render(out_png=str(self.png_for(session)))

    def png_for(self, session: JitSynthesisSession) -> Path:
        assert session.state_dir is not None
        return session.state_dir / f"draw-{id(session)}.png"

    def graduate(self, session: JitSynthesisSession, *, rounds: int = 5) -> Dict[str, Any]:
        """Pump the learner until the fork graduates, or fail with the last row."""
        status: Dict[str, Any] = {}
        for _ in range(int(rounds)):
            status = session.start_background_evolve(threaded=False)
            if status.get("gated"):
                return status
        self.fail(f"the fork never graduated: {status}")


class DrawOneOnTheTeacherTest(BackgroundTestCase):
    def test_draw_one_is_pure_teacher_and_books_a_maturing_fork(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(bg_config(tmp), unet_loader=tiny_unet_loader)

        pre = session.start_pre_evolve(
            tap(16),
            "a red fox at dusk",
            bootstrap_prompts=["snow on a tin roof", "a lighthouse in the rain"],
        )
        self.assertEqual(str(pre["evolve_strategy"]), STRATEGY_BACKGROUND)
        self.assertTrue(bool(pre["clip_loaded"]), "draw one has to see the teacher")
        self.assertEqual(
            int(pre["stage_a1_steps"]),
            0,
            "nothing may be trained before the first picture ships",
        )
        self.assertTrue(str(pre["fork_id"]), "the turn should own a learning fork")

        fin = session.finish_evolve(tap(1, seed=9), "a red fox at dusk", "blurry")
        self.assertEqual(int(fin["stage_a2_steps"]), 0)
        self.assertEqual(
            float(fin["teacher_blend"]),
            1.0,
            "draw one is the teacher itself, not an approximation of it",
        )
        gate = fin["blend_gate"]
        self.assertIs(gate.get("forced_by_strategy"), True)
        self.assertEqual(str(gate.get("strategy")), STRATEGY_BACKGROUND)
        self.assertEqual(float(gate.get("blend", -1.0)), 1.0)
        self.assertFalse(bool(fin["teacher_open"]), "CLIP must be off the card")

        row = session.render(out_png=str(tmp / "one.png"))
        self.assertEqual(str(row["state"]), "rendered")
        self.assertEqual((tmp / "one.png").read_bytes()[:8], PNG_MAGIC)

        record = session.pool.get(session.fork_id)
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual(record.state, STATE_MATURING)
        self.assertEqual(record.track, TRACK_MODALITY_GEN)
        self.assertTrue(record.l1_promoted, "the parent rejoins the L1/L2 cycle")

    def test_the_teacher_conditioning_is_cached_for_the_learner(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(bg_config(tmp), unet_loader=tiny_unet_loader)
        self.draw_one(session)
        # a learner with no cached teaching has nothing to distill, so it must say
        # so instead of inventing a target once the teacher is gone
        self.assertTrue(session._bg_pairs, "the scene family should be parked on the host")
        status = session.start_background_evolve(threaded=False)
        self.assertTrue(bool(status.get("started")))
        self.assertGreater(int(status["steps"]), 0)
        self.assertIsNotNone(status["eval_cos"])
        self.assertIsNotNone(status["eval_cos_pooled"])


class GraduationTest(BackgroundTestCase):
    def test_the_background_learner_graduates_and_persists_it(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(bg_config(tmp), unet_loader=tiny_unet_loader)
        self.draw_one(session)
        fork_id = str(session.fork_id)

        floor = session._bg_probe()
        self.assertIsNotNone(floor["cos_cond"])
        self.assertIsNotNone(floor["cos_pooled"])

        status = self.graduate(session)
        self.assertIs(status.get("gated"), True)
        self.assertGreaterEqual(float(status["eval_cos"]), REACHABLE_COS)
        self.assertGreaterEqual(float(status["eval_cos_pooled"]), REACHABLE_POOLED)
        # the graduation was earned, not inherited from the teacher cache
        self.assertGreater(float(status["eval_cos"]), float(floor["cos_cond"]) + 0.10)
        self.assertGreater(
            float(status["eval_cos_pooled"]), float(floor["cos_pooled"]) + 0.10
        )

        record = session.pool.get(fork_id)
        assert record is not None
        self.assertEqual(record.state, STATE_GATED_ACTIVE)
        self.assertGreaterEqual(float(record.score), REACHABLE_COS)
        self.assertGreaterEqual(float(record.score_pooled), REACHABLE_POOLED)
        self.assertGreater(int(record.steps), 0)
        self.assertTrue(record.has_weights, "graduation must be backed by weights")

        manifest = json.loads((tmp / POOL_MANIFEST_FILENAME).read_text("utf-8"))
        states = {row["fork_id"]: row["state"] for row in manifest["forks"]}
        self.assertEqual(states.get(fork_id), STATE_GATED_ACTIVE)
        self.assertTrue((tmp / R_STATE_FILENAME).exists())
        self.assertTrue(session.pool.get_weights(fork_id))

    def test_an_unmet_bar_leaves_the_fork_maturing(self) -> None:
        tmp = self.state_dir()
        cfg = bg_config(tmp, **UNGRADUATED, bg_evolve_max_steps=8)
        session = JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)
        self.draw_one(session)
        status = session.start_background_evolve(threaded=False)
        self.assertNotEqual(status.get("gated"), True)
        self.assertEqual(str(status["state"]), "max_steps")
        self.assertIn("bg_evolve_max_steps", str(status["reason"]))
        record = session.pool.get(session.fork_id)
        assert record is not None
        self.assertEqual(record.state, STATE_MATURING)

    def test_inline_never_matures_anything(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(config(tmp), unet_loader=tiny_unet_loader)
        pre = session.start_pre_evolve(
            tap(16),
            "a red fox at dusk",
            bootstrap_prompts=["snow on a tin roof"],
            threaded=False,
        )
        self.assertEqual(str(pre["evolve_strategy"]), STRATEGY_INLINE)
        self.assertEqual(str(pre["fork_id"]), "", "the default books no fork")
        self.assertGreater(int(pre["stage_a1_steps"]), 0, "the default still trains inline")

        fin = session.finish_evolve(tap(1, seed=9), "a red fox at dusk", "")
        self.assertNotIn("forced_by_strategy", fin["blend_gate"])
        # A-2 either walks under the quality gate, or hands off at step zero
        # because the closed form already clears the bar.  A silent skip is the
        # failure this pins, so the zero-step case has to be paid for by the
        # cosine the renderer is about to consume, not by a step count.
        if int(fin["stage_a2_steps"]) == 0:
            self.assertIsNotNone(session.eval_cos)
            self.assertGreaterEqual(
                float(session.eval_cos or 0.0), float(DEFAULT_STAGE_A2_TARGET_COS)
            )

        status = session.start_background_evolve(threaded=False)
        self.assertIn("inline", str(status["reason"]))
        self.assertFalse(bool(status.get("started")))
        self.assertEqual(int(status["steps"]), 0)


class ClipFreeSecondDrawTest(BackgroundTestCase):
    def test_the_next_same_family_turn_loads_no_clip_at_all(self) -> None:
        tmp = self.state_dir()
        first = JitSynthesisSession(bg_config(tmp), unet_loader=tiny_unet_loader)
        self.draw_one(first)
        fork_id = str(first.fork_id)
        self.graduate(first)

        # Forget the replay ledger but keep the pool: the scene must look brand
        # new to the replay buffer and *known* to the pool, so any CLIP-free
        # result can only have come from the gated fork.
        assert first.replay_path is not None
        Path(first.replay_path).unlink()

        calls: List[int] = []

        def counting_factory() -> Any:
            calls.append(1)
            raise AssertionError("a gated fork must not wake the teacher")

        second = JitSynthesisSession(
            bg_config(tmp),
            teacher_factory=counting_factory,
            unet_loader=tiny_unet_loader,
        )
        pre = second.start_pre_evolve(tap(16), "a red fox at dusk")
        self.assertEqual(str(pre["mode"]), MODE_DIRECT)
        self.assertFalse(bool(pre["clip_loaded"]))
        self.assertTrue(bool(pre["clip_skipped"]))
        self.assertEqual(str(pre["decision_source"]), "pool")
        self.assertEqual(str(pre["fork_id"]), fork_id)
        self.assertEqual(calls, [], "a gated fork must never wake the teacher")
        self.assertGreaterEqual(float(pre["fork_sim"]), 0.9)

        fin = second.finish_evolve(tap(1, seed=9), "a red fox at dusk", "blurry")
        self.assertEqual(float(fin["teacher_blend"]), 0.0)
        self.assertEqual(int(fin["clip_tensors_read"]), 0)
        self.assertFalse(bool(fin["teacher_open"]))

        row = second.render(out_png=str(tmp / "two.png"))
        self.assertEqual(str(row["state"]), "rendered")
        self.assertEqual((tmp / "two.png").read_bytes()[:8], PNG_MAGIC)
        self.assertEqual(calls, [], "stage B draws with the clone alone")
        self.assertEqual(float(row["teacher_blend"]), 0.0)
        self.assertEqual(int(row["clip_tensors_read"]), 0)

    def test_a_still_maturing_fork_keeps_the_clip_guardrail(self) -> None:
        tmp = self.state_dir()
        cfg = bg_config(tmp, **UNGRADUATED, bg_evolve_max_steps=8)
        first = JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)
        self.draw_one(first)
        first.start_background_evolve(threaded=False)
        fork_id = str(first.fork_id)
        assert first.replay_path is not None
        Path(first.replay_path).unlink()

        second = JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)
        pre = second.start_pre_evolve(tap(16), "a red fox at dusk")
        self.assertNotEqual(str(pre["mode"]), MODE_DIRECT)
        self.assertTrue(bool(pre["clip_loaded"]), "an unripe fork keeps the teacher")
        fin = second.finish_evolve(tap(1, seed=9), "a red fox at dusk", "")
        self.assertEqual(float(fin["teacher_blend"]), 1.0)
        self.assertNotEqual(str(second.fork_id), fork_id)


class WarmForkTest(BackgroundTestCase):
    def test_a_new_theme_starts_from_its_closest_remembered_fork(self) -> None:
        tmp = self.state_dir()
        cfg = bg_config(tmp, **UNGRADUATED, bg_evolve_max_steps=8)
        first = JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)
        self.draw_one(first)
        first.start_background_evolve(threaded=False)
        parent = str(first.fork_id)
        self.assertTrue(first.pool.get(parent).has_weights)

        assert first.replay_path is not None
        Path(first.replay_path).unlink()

        second = JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)
        pre = second.start_pre_evolve(tap(16), "the same fox, drawn closer up")
        self.assertEqual(str(pre["warm_from"]), parent)
        self.assertGreater(float(pre["fork_sim"]), 0.35)
        child = str(pre["fork_id"])
        self.assertTrue(child)
        self.assertNotEqual(child, parent)
        record = second.pool.get(child)
        assert record is not None
        self.assertEqual(record.nearest_fork_id, parent)
        self.assertEqual(record.track, TRACK_MODALITY_GEN)


class BackgroundYieldTest(BackgroundTestCase):
    def test_an_arriving_request_takes_the_learner_back(self) -> None:
        tmp = self.state_dir()
        cfg = bg_config(
            tmp,
            **UNGRADUATED,
            bg_evolve_max_steps=10000,
            bg_evolve_budget_s=30.0,
        )
        session = JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)
        self.draw_one(session)

        seen: List[int] = []
        original = session._bg_probe

        def probe() -> Dict[str, Any]:
            out = original()
            seen.append(1)
            return out

        session._bg_probe = probe  # type: ignore[method-assign]

        started = session.start_background_evolve()
        self.assertTrue(bool(started["running"]), "the learner should be on its own thread")
        deadline = time.time() + 60.0
        while not seen and time.time() < deadline:
            time.sleep(0.02)
        self.assertTrue(seen, "the learner never got as far as its first probe")

        status = session.yield_background(timeout=60.0)
        self.assertEqual(str(status["state"]), "yielded")
        self.assertGreater(int(status["steps"]), 0)
        self.assertFalse(bool(status["running"]))
        self.assertIsNone(session._bg_thread)
        self.assertTrue((tmp / R_STATE_FILENAME).exists(), "the chunk must be on SSD")
        self.assertEqual(session.pool.get(session.fork_id).state, STATE_MATURING)

        # the weights survived the handover and the learner can be picked up again;
        # the budget is trimmed first so this second pass is a single chunk
        session.config.bg_evolve_max_steps = 8
        again = session.start_background_evolve(threaded=False)
        self.assertTrue(bool(again.get("started")))
        self.assertEqual(int(again["steps"]), 8)
        self.assertGreaterEqual(session.pool.get(session.fork_id).steps, 16)

    def test_a_second_learner_is_refused_while_one_runs(self) -> None:
        tmp = self.state_dir()
        cfg = bg_config(
            tmp,
            **UNGRADUATED,
            bg_evolve_max_steps=10000,
            bg_evolve_budget_s=30.0,
        )
        session = JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)
        self.draw_one(session)
        session.start_background_evolve()
        try:
            refused = session.start_background_evolve()
            self.assertNotEqual(bool(refused.get("started")), True)
            self.assertIn("already running", str(refused["reason"]))
        finally:
            session.yield_background(timeout=60.0)

    def test_silent_maturation_keeps_going_past_the_bar(self) -> None:
        tmp = self.state_dir()
        cfg = bg_config(
            tmp,
            evolve_strategy=STRATEGY_SILENT_MATURATION,
            bg_evolve_max_steps=256,
            bg_evolve_budget_s=120.0,
            bg_evolve_target_cos=REACHABLE_COS,
            bg_evolve_target_pooled=0.90,
        )
        session = JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)
        self.draw_one(session)
        status = session.start_background_evolve(threaded=False)
        self.assertGreaterEqual(
            int(status["steps"]), 96, "the bulk pass runs to its budget, past the bar"
        )
        self.assertIs(status.get("gated"), True, "clearing the bar mid-pass still gates")
        self.assertEqual(session.pool.get(session.fork_id).state, STATE_GATED_ACTIVE)


class StrategyConfigTest(BackgroundTestCase):
    def test_the_defaults_are_the_old_behaviour(self) -> None:
        cfg = JitSynthesisConfig()
        self.assertEqual(cfg.evolve_strategy, STRATEGY_INLINE)
        self.assertEqual(cfg.bg_evolve_max_steps, DEFAULT_BG_EVOLVE_MAX_STEPS)
        self.assertEqual(cfg.bg_evolve_budget_s, DEFAULT_BG_EVOLVE_BUDGET_S)
        self.assertEqual(cfg.bg_evolve_target_cos, DEFAULT_BG_EVOLVE_TARGET_COS)
        self.assertEqual(cfg.bg_evolve_target_pooled, DEFAULT_BG_EVOLVE_TARGET_POOLED)

    def test_a_bogus_strategy_or_bar_is_refused_at_construction(self) -> None:
        for kwargs in (
            {"evolve_strategy": "nope"},
            {"bg_evolve_max_steps": -5},
            {"bg_evolve_budget_s": -1.0},
            {"bg_evolve_target_cos": 1.5},
            {"bg_evolve_target_pooled": -2.0},
        ):
            with self.assertRaises(JitSynthesisError, msg=str(kwargs)):
                JitSynthesisConfig(**kwargs)

    def test_a_turn_without_a_state_dir_cannot_mature(self) -> None:
        tmp = self.state_dir()
        cfg = config(tmp, rw_state_dir="", evolve_strategy=STRATEGY_BACKGROUND)
        session = JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)
        pre = session.start_pre_evolve(tap(16), "a red fox at dusk", threaded=False)
        self.assertEqual(str(pre["fork_id"]), "", "no state dir means nowhere to mature")
        self.assertGreater(int(pre["stage_a1_steps"]), 0, "so it trains inline instead")


if __name__ == "__main__":
    unittest.main()
