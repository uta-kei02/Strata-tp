"""A price set on a dead position is a bomb, and seeds that die with their turn are not seeds.

Four separate failures, all measured on the 8002 rerun, none of them a model's
fault:

* the classifier-free branch went back to the encoder's own ``""`` row, and every
  picture of the turn burned with it: ``final_rms`` 1.18 -> 2.02 and clipped low
  pixels 295k -> 1.28M on a draw that used the teacher itself (blend 1.0).  The
  empty-condition baseline measures -- the loss, the difference, the gate -- and a
  text-tower constant is not a negative prompt;
* the lesson the box wrote for itself broke twice over.  Its
  ``init_bridge_from_pair`` ran ``p.mul_(0.02)`` across *every* parameter, LayerNorm
  and the rows the vessel had already learned included, so the "init" was a reset
  wearing an init's name; and its loss priced each token position by that
  position's own difference RMS, which is exactly zero wherever a sentence and
  nothing mean the same thing (the anchor row, a padding row).  Divided by
  ``target_r + 1e-6`` there, one position out of seventy-seven bought a million
  times its weight, the gradient flipped, and ``cos_pooled`` walked from +0.948 to
  -0.893;
* the walk was closed ``stalled`` at step 88 while its loss ran 11.0 -> 8.625 and
  its ``delta_cos_cond`` ran 0.418 -> 0.463, on four chunks in which the *raw*
  cosine dipped on the way up and eighteen seconds were still on the clock; and in
  the chunks that did run, ``delta_cos_cond`` sat on one frozen number while the
  raw cosine next to it moved from -0.239 to 0.476, because the difference was
  taken in the plane's own half precision;
* the first window asked nine questions and chapter two remembered two.  Only the
  sentence the turn drew was ever written out, so every later chapter starved at
  ``2 prompts, need 4`` and the gate it was meant to pass became unreachable.

What follows is all general: the empty row is a measuring stick, never a negative
by default; the grading child trains a fixture carrying a dead position and an
init that shrinks every weight, and refuses both; a chunk that gains on *any*
honest measure is not a stalled chunk; and the questions of the one teacher window
go into the replay ledger beside the scene that was drawn.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_commit47_delta_distill_and_uncond_baseline import (
    CHAPTER,
    FixedTextTower,
    TowerShelf,
    no_teacher,
)
from test_jit_background_evolve import BackgroundTestCase, UNGRADUATED, bg_config
from test_jit_synthesis_session import (
    PROMPT_DIM,
    JitSessionTestCase,
    config as session_config,
    tap,
    tiny_unet_loader,
)
from test_warm_fork_and_distill_synth import (
    GOOD_RECIPE,
    INIT_HOOK,
    LOSS_HOOK,
    PLAN_HOOK,
    RECIPE_HEAD,
    snapshot_page,
)
from xmoe_rw import distill_synth as DS
from xmoe_rw import jit_synthesis as J
from xmoe_rw.jit_replay import REPLAY_STATE_FILENAME
from xmoe_rw.jit_synthesis import (
    BG_CHUNK_STEPS,
    DEFAULT_BG_STALL_CHUNKS,
    DEFAULT_BG_STALL_EPS,
    EMPTY_BASELINE_FILENAME,
    JitSynthesisSession,
    MODE_DIRECT,
    _delta_frames,
    clip_distill_loss,
    walk_improving,
)

# --------------------------------------------------------------------------- #
# 1. the encoder's own ``""`` measures; it is not what a draw pushes away from
# --------------------------------------------------------------------------- #
class NegativeReadingTower(FixedTextTower):
    """The same tower, asked one more question: what a picture must *not* be.

    A real CLIP teacher answers ``encode_negative``, and that answer is the only
    thing a remembered negative can be graded against.  The stand-in has to answer
    it too, or the branch never sees the negative and the test below would measure
    nothing but its own fallback.
    """

    def encode_negative(self, text: str) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encode(str(text))


class NegativeShelf(TowerShelf):
    """A shelf that hands out towers able to say what "not this" means."""

    def factory(self) -> FixedTextTower:
        self.opened += 1
        tower = NegativeReadingTower()
        self.towers.append(tower)
        return tower


class TheEncodersRowMeasuresOnlyTest(JitSessionTestCase):
    """A cached empty row changes what is scored, never what is guided."""

    def teacher_turn(self, where: Path, shelf: TowerShelf) -> Dict[str, Any]:
        session = JitSynthesisSession(
            session_config(where),
            teacher_factory=shelf.factory,
            unet_loader=tiny_unet_loader,
        )
        session.start_pre_evolve(tap(16), CHAPTER, threaded=False)
        return session.finish_evolve(tap(1, seed=9), CHAPTER, "grainy")

    def blind_turn(
        self, where: Path, **config_kw: Any
    ) -> Tuple[JitSynthesisSession, Dict[str, Any]]:
        """A chapter that opens no encoder at all, on top of a cached baseline."""
        session = JitSynthesisSession(
            session_config(where, **config_kw),
            teacher_factory=no_teacher,
            unet_loader=tiny_unet_loader,
        )
        pre = session.start_pre_evolve(
            tap(16), CHAPTER, threaded=False, force_mode="direct_clip_free"
        )
        self.assertEqual(MODE_DIRECT, str(pre["mode"]))
        self.assertFalse(bool(pre["clip_loaded"]))
        self.assertEqual(
            "finished", str(session.finish_evolve(tap(1, seed=9), CHAPTER, "")["state"])
        )
        return session, session.render(out_png=str(where / "blind.png"))

    def test_a_blank_negative_still_draws_against_nothing(self) -> None:
        tmp = self.state_dir()
        shelf = TowerShelf()
        taught = self.teacher_turn(tmp, shelf)
        self.assertTrue(
            (tmp / EMPTY_BASELINE_FILENAME).is_file(),
            "the measuring stick has to outlive the turn that measured with it",
        )
        # ... and it did the measuring while the teacher was up
        self.assertIsNotNone(taught["eval_delta_cos"])
        self.assertIsNotNone(taught["eval_delta_rel_mse_cond"])

        session, drawn = self.blind_turn(tmp)
        self.assertIs(bool(drawn["render"]["empty_baseline_available"]), True)
        self.assertEqual("zeros", str(drawn["render"]["uncond_source"]))
        self.assertEqual("zeros", str(drawn["uncond_source"]))

        from safetensors.torch import load_file

        payload = load_file(str(tmp / EMPTY_BASELINE_FILENAME))
        zeros_cond = torch.zeros(1, 77, PROMPT_DIM)
        zeros_pool = torch.zeros(1, 1280)
        uncond_cond, uncond_pool = session._uncond_branch(zeros_cond, zeros_pool)
        self.assertTrue(
            torch.equal(uncond_cond, zeros_cond),
            msg="the classifier-free branch is the plain zero the renderer trained against",
        )
        self.assertTrue(torch.equal(uncond_pool, zeros_pool))
        self.assertFalse(
            torch.equal(payload["cond"], zeros_cond),
            msg="the cached row really is not zeros, so the guard above is doing something",
        )
        # the same turn asked to use it does, and says so
        opted, opted_draw = self.blind_turn(tmp, uncond_empty_baseline=True)
        self.assertEqual("empty_baseline", str(opted_draw["render"]["uncond_source"]))
        chosen_cond, _chosen_pool = opted._uncond_branch(zeros_cond, zeros_pool)
        self.assertTrue(torch.allclose(chosen_cond, payload["cond"], atol=1e-6))

    def test_a_named_negative_outranks_the_cached_row(self) -> None:
        """Order of who knows best: a real negative, then nothing, never a constant."""
        tmp = self.state_dir()
        shelf = NegativeShelf()
        session = JitSynthesisSession(
            session_config(tmp),
            teacher_factory=shelf.factory,
            unet_loader=tiny_unet_loader,
        )
        session.start_pre_evolve(tap(16), CHAPTER, threaded=False)
        session.finish_evolve(tap(1, seed=9), CHAPTER, "wet plaster, empty sky")
        drawn = session.render(out_png=str(tmp / "named.png"))
        self.assertEqual("negative", str(drawn["render"]["uncond_source"]))


# --------------------------------------------------------------------------- #
# 2. the grading child trains the two shapes that broke the real box
# --------------------------------------------------------------------------- #
#: an "init" that divides every weight by fifty, LayerNorm included
BROKEN_INIT = '''

def init_bridge_from_pair(bank, train_slots, tap, target_cond, target_pooled, snapshot):
    with torch.no_grad():
        for weight in bank.trainable_parameters():
            weight.mul_(0.02)
    return {"scaled": len(list(train_slots))}
'''
BROKEN_INIT_RECIPE = "import torch\n" + RECIPE_HEAD + PLAN_HOOK + BROKEN_INIT + LOSS_HOOK

DEAD_LOSS_HEAD = '''

def _cos(a, b):
    a = a.reshape(a.shape[0], -1)
    b = b.reshape(b.shape[0], -1)
    num = (a * b).sum(dim=-1)
    den = a.norm(dim=-1) * b.norm(dim=-1) + 1.0e-6
    return num / den


def _price_the_difference(left, right, floor_ref):
    err = (left - right).pow(2).mean(dim=-1)
    own = right.pow(2).mean(dim=-1).sqrt()
'''
#: the box's own divisor: each position by its own difference RMS, plus an epsilon
DEAD_LOSS_BUGGY = (
    DEAD_LOSS_HEAD
    + """    return (err / (own + 1.0e-6)).mean()


def compute_distill_loss(pred_cond, target_cond, pred_pooled, target_pooled, extra):
    base_cond = extra.get("baseline_cond")
    base_pooled = extra.get("baseline_pooled")
    if base_cond is None:
        base_cond = target_cond * 0.0
    if base_pooled is None:
        base_pooled = target_pooled * 0.0
    pc = pred_cond - base_cond
    tc = target_cond - base_cond
    pp = pred_pooled - base_pooled
    tp = target_pooled - base_pooled
    cc = float(_cos(pc, tc).mean().item())
    cp = float(_cos(pp, tp).mean().item())
    loss = _price_the_difference(pc, tc, tc) + _price_the_difference(pp, tp, tp)
    loss = loss + (1.0 - cc) + (1.0 - cp)
    return {"loss": loss, "cos_cond": cc, "cos_pooled": cp}


def diagnose_progress(history, snapshot):
    return {"status": "ok", "reason": "descent"}
"""
)
#: the one-line contract fix: floor every such divisor on the GLOBAL difference
DEAD_LOSS_SAFE = (
    DEAD_LOSS_HEAD
    + """    floor = own.mean().detach() * 0.25 + 1.0e-6
    return (err / (own + floor)).mean()


def compute_distill_loss(pred_cond, target_cond, pred_pooled, target_pooled, extra):
    base_cond = extra.get("baseline_cond")
    base_pooled = extra.get("baseline_pooled")
    if base_cond is None:
        base_cond = target_cond * 0.0
    if base_pooled is None:
        base_pooled = target_pooled * 0.0
    pc = pred_cond - base_cond
    tc = target_cond - base_cond
    pp = pred_pooled - base_pooled
    tp = target_pooled - base_pooled
    cc = float(_cos(pc, tc).mean().item())
    cp = float(_cos(pp, tp).mean().item())
    loss = _price_the_difference(pc, tc, tc) + _price_the_difference(pp, tp, tp)
    loss = loss + (1.0 - cc) + (1.0 - cp)
    return {"loss": loss, "cos_cond": cc, "cos_pooled": cp}


def diagnose_progress(history, snapshot):
    return {"status": "ok", "reason": "descent"}
"""
)


def verdict(code: str) -> Dict[str, Any]:
    return DS.run_recipe_isolated_checks(code, snapshot_page(), probe_steps=4, slots=1)


def named(report: Dict[str, Any], name: str) -> Dict[str, Any]:
    for entry in list(report.get("checks") or []):
        if str(entry.get("name")) == name:
            return dict(entry)
    return {}


class TheGraderTrainsTheDeadPositionTest(unittest.TestCase):
    """A lesson is graded where the real card actually hurts."""

    def test_an_init_that_scales_every_weight_down_is_refused(self) -> None:
        report = verdict(BROKEN_INIT_RECIPE)
        blob = json.dumps(report)[:900]
        self.assertFalse(bool(report["ok"]), msg=blob)
        self.assertEqual(0, int(report.get("returncode") or 0), msg=blob)
        gate = named(report, "init_bridge_scale")
        self.assertTrue(gate, msg="the init-scale guard was never asked: " + blob)
        self.assertFalse(bool(gate["ok"]), msg=blob)
        self.assertIn("parameter", str(gate["detail"]), msg=blob)
        self.assertIsNotNone(DS.MIN_INIT_RMS_RATIO)

    def test_a_loss_that_divides_a_dead_position_by_epsilon_is_refused(self) -> None:
        report = verdict(RECIPE_HEAD + PLAN_HOOK + INIT_HOOK + DEAD_LOSS_BUGGY)
        blob = json.dumps(report)[:900]
        self.assertFalse(bool(report["ok"]), msg=blob)
        self.assertEqual(0, int(report.get("returncode") or 0), msg=blob)
        gate = named(report, "probe_delta_loop")
        self.assertTrue(gate, msg="the dead-position probe was never run: " + blob)
        self.assertFalse(bool(gate["ok"]), msg=blob)
        self.assertIn("GLOBAL", str(gate["detail"]), msg=blob)

    def test_the_same_lesson_with_a_global_floor_is_accepted(self) -> None:
        """The guard must be reachable, not a wall around every self-written lesson."""
        report = verdict(RECIPE_HEAD + PLAN_HOOK + INIT_HOOK + DEAD_LOSS_SAFE)
        blob = json.dumps(report)[:900]
        self.assertTrue(bool(report["ok"]), msg=blob)
        self.assertTrue(bool(named(report, "probe_delta_loop").get("ok")), msg=blob)
        self.assertTrue(bool(named(report, "init_bridge_scale").get("ok")), msg=blob)

    def test_the_handwritten_lesson_still_clears_both_new_gates(self) -> None:
        report = verdict(GOOD_RECIPE)
        blob = json.dumps(report)[:900]
        self.assertTrue(bool(report["ok"]), msg=blob)
        self.assertTrue(bool(named(report, "init_bridge_scale").get("ok")), msg=blob)
        self.assertTrue(bool(named(report, "probe_delta_loop").get("ok")), msg=blob)

    def test_the_lesson_spec_says_both_rules_and_its_version_moved(self) -> None:
        self.assertEqual(3, int(DS.LESSON_SPEC_VERSION), msg="a cached lesson must regenerate")
        contract = DS.RECIPE_CONTRACT
        self.assertIn("Never scale or zero the whole parameter list", contract)
        self.assertIn("GLOBAL RMS of target - baseline", contract)
        self.assertGreater(int(DS.DEFAULT_DELTA_PROBE_STEPS), 1)
        self.assertGreater(float(DS.DELTA_PROBE_COS_REGRESS), 0.0)
        self.assertGreater(float(DS.DELTA_PROBE_SCALE_CEIL), 1.0)

    def test_the_builtin_loss_prices_a_dead_position_without_exploding(self) -> None:
        """The fallback maths meets the same fixture and stays on scale."""
        gen = torch.Generator().manual_seed(5)
        target = torch.randn(1, 11, 48, generator=gen) * 3.0
        pooled = torch.randn(1, 32, generator=gen) * 2.0
        baseline = target.clone()
        pooled_baseline = pooled.clone()
        pred = torch.zeros_like(target).requires_grad_(True)
        pred_pooled = torch.zeros_like(pooled).requires_grad_(True)
        row = clip_distill_loss(
            pred,
            target,
            pred_pooled,
            pooled,
            baseline_cond=baseline,
            baseline_pooled=pooled_baseline,
        )
        self.assertTrue(bool(torch.isfinite(row["loss"])), msg=str(row["loss"]))
        self.assertLess(float(row["loss"].detach()), 1.0e3)
        self.assertIsNotNone(row["delta_cos_cond"])
        self.assertEqual(0.0, float(row["delta_cos_cond"]))
        row["loss"].backward()
        self.assertTrue(bool(torch.isfinite(pred).all()))


# --------------------------------------------------------------------------- #
# 3. a walk that is still climbing is not a stalled walk
# --------------------------------------------------------------------------- #
def probe_row(cos: float, loss: float, delta: float) -> Dict[str, Any]:
    """One chunk's report, as the box's own learner wrote them."""
    return {
        "loss": loss,
        "cos_cond": cos,
        "cos_pooled": cos,
        "quality": cos,
        "delta_cos_cond": delta,
        "delta_cos_pooled": delta,
        "delta_rel_mse_cond": 1.0 - delta,
    }


#: the eight chunks of the real pre-draw walk: the raw cosine dips on the way up
#: while the loss falls and the empty-condition difference climbs
CLIMB = (
    (0.500, 11.000, 0.4180),
    (0.490, 10.640, 0.4245),
    (0.470, 10.210, 0.4320),
    (0.460, 9.750, 0.4405),
    (0.440, 8.625, 0.4630),
    (0.437, 8.410, 0.4715),
    (0.435, 8.120, 0.4800),
    (0.434, 7.940, 0.4885),
)


class ThePatienceOfAWalkTest(BackgroundTestCase):
    """Three honest measures, and a walk cut short by none of them."""

    def learner(self, tmp: Path, chunks: int, **kw: Any) -> JitSynthesisSession:
        room: Dict[str, Any] = {
            "bg_evolve_max_steps": chunks * BG_CHUNK_STEPS,
            "bg_evolve_budget_s": 600.0,
        }
        room.update(kw)
        return JitSynthesisSession(
            bg_config(tmp, **room, **UNGRADUATED), unet_loader=tiny_unet_loader
        )

    @staticmethod
    def chunk_rows(sink: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [
            row
            for row in sink
            if str(row.get("phase")) == "bg_evolve" and str(row.get("kind")) == "chunk"
        ]

    def test_a_walk_that_gains_on_the_difference_outruns_its_own_wall(self) -> None:
        tmp = self.state_dir()
        session = self.learner(tmp, len(CLIMB))
        self.draw_one(session)
        seen: List[Dict[str, Any]] = []
        rows: List[Dict[str, Any]] = []
        session._progress_sink = rows.append

        served = 0

        def next_probe() -> Dict[str, Any]:
            """Hand out the walk's own chunks, one per chunk, then hold the last."""
            nonlocal served
            row = probe_row(*CLIMB[min(served, len(CLIMB) - 1)])
            served += 1
            return row

        with mock.patch.object(session, "_bg_probe", side_effect=next_probe):
            status = session.start_background_evolve(threaded=False)

        self.assertEqual(
            "max_steps",
            str(status.get("state")),
            msg="a walk whose loss and difference were still moving was closed stalled",
        )
        self.assertEqual(len(CLIMB) * BG_CHUNK_STEPS, int(status["steps"]), msg=str(status))
        chunks = self.chunk_rows(rows)
        self.assertEqual(len(CLIMB), len(chunks), msg="not every chunk reported itself")
        reported = [float(row["delta_cos_cond"]) for row in chunks]
        self.assertEqual(
            len(set(reported)),
            len(reported),
            msg=f"delta_cos_cond was frozen across chunks: {reported}",
        )
        self.assertEqual(
            [round(value[2], 4) for value in CLIMB],
            [round(value, 4) for value in reported],
            msg="the chunk line reported a cached number, not this chunk's own",
        )
        for row in chunks:
            self.assertIsNotNone(row.get("delta_cos_pooled"))
            self.assertIsNotNone(row.get("delta_rel_mse_cond"))

    def test_a_walk_that_gains_nothing_anywhere_still_reports_itself(self) -> None:
        tmp = self.state_dir()
        session = self.learner(tmp, DEFAULT_BG_STALL_CHUNKS + 4)
        self.draw_one(session)
        frozen = [probe_row(*CLIMB[-1])] * 32

        with mock.patch.object(session, "_bg_probe", side_effect=list(frozen)):
            status = session.start_background_evolve(threaded=False)

        self.assertEqual("stalled", str(status.get("state")), msg=str(status))
        reason = str(status.get("reason") or "")
        for needle in ("delta_cos_cond", "loss", "cos_cond"):
            self.assertIn(needle, reason, msg=reason)
        self.assertLess(
            int(status["steps"]),
            int(session.config.bg_evolve_max_steps),
            msg="the wall, not the budget, was supposed to stop this one",
        )

    def test_the_improvement_test_reads_all_three_measures(self) -> None:
        banked = {"quality": 0.50, "delta_cos_cond": 0.42}
        # the raw cosine dips: only the difference and the loss know it is climbing
        self.assertTrue(
            walk_improving(
                {"quality": 0.49, "delta_cos_cond": 0.4375, "loss": 8.62},
                banked,
                loss_held=9.75,
            )
        )
        # nothing moved anywhere, so the wall is allowed to close
        self.assertFalse(
            walk_improving(
                {"quality": 0.50, "delta_cos_cond": 0.42, "loss": 9.75},
                banked,
                loss_held=9.75,
            )
        )
        # a difference one rounding short of the held one is not a gain either
        self.assertFalse(
            walk_improving(
                {
                    "quality": 0.50,
                    "delta_cos_cond": 0.42 + DEFAULT_BG_STALL_EPS * 0.5,
                    "loss": 9.75,
                },
                banked,
                loss_held=9.75,
            )
        )
        # and a first chunk, measured against nothing, always counts
        self.assertTrue(walk_improving({"quality": 0.0}, {}, loss_held=None))

    def test_a_half_precision_difference_is_not_rounded_into_one_number(self) -> None:
        gen = torch.Generator().manual_seed(3)
        shared = torch.randn(1, 77, 2048, generator=gen) * 25.0
        scene = torch.randn(1, 77, 2048, generator=gen)
        pooled_shared = torch.randn(1, 1280, generator=gen) * 3.0
        pooled_scene = torch.randn(1, 1280, generator=gen) * 0.4

        def score(gain: float) -> float:
            plane = torch.bfloat16
            out = (shared + scene * gain).to(plane)
            target = (shared + scene).to(plane)
            pooled = (pooled_shared + pooled_scene).to(plane)
            pooled_out = (pooled_shared + pooled_scene * gain).to(plane)
            row = clip_distill_loss(
                out,
                target,
                pooled_out,
                pooled,
                baseline_cond=shared.to(plane),
                baseline_pooled=pooled_shared.to(plane),
            )
            return float(row["delta_cos_cond"])

        frames = _delta_frames(
            torch.ones(1, 4, 16, dtype=torch.bfloat16),
            torch.zeros(1, 4, 16, dtype=torch.bfloat16),
            torch.zeros(1, 1, 16, dtype=torch.bfloat16),
        )
        self.assertIs(torch.float32, frames[0].dtype)
        self.assertIs(torch.float32, frames[1].dtype)

        first, second = score(0.15), score(0.90)
        self.assertNotEqual(first, second, msg="the difference froze, as it did on the card")
        for value in (first, second):
            self.assertFalse(
                torch.tensor(value, dtype=torch.bfloat16).float().item() == value,
                msg=f"the reported difference is a half-precision grid point: {value!r}",
            )


# --------------------------------------------------------------------------- #
# 4. the questions of the one teacher window outlive the turn that asked them
# --------------------------------------------------------------------------- #
class TheFirstQuestionsOutliveTheirTurnTest(JitSessionTestCase):
    """Nine questions in chapter one is nine lessons, wherever chapter two looks."""

    def bootstrap_turn(
        self, where: Path, shelf: TowerShelf, *, expect_window: bool = True
    ) -> Dict[str, Any]:
        """One chapter, start to finish.  The first such chapter opens a window.

        Only a turn that finds no ledger behind it invents questions; a state that
        already holds them teaches from the ledger instead, which is the whole
        point of parking them there.
        """
        session = JitSynthesisSession(
            session_config(where),
            teacher_factory=shelf.factory,
            unet_loader=tiny_unet_loader,
        )
        pre = session.start_pre_evolve(tap(16), CHAPTER, threaded=False)
        if expect_window:
            self.assertGreaterEqual(
                int(pre["seed_pairs"]), 6, msg="this brief was supposed to seed a window"
            )
        return session.finish_evolve(tap(1, seed=9), CHAPTER, "grainy")

    def test_the_ledger_carries_every_question_the_first_window_asked(self) -> None:
        tmp = self.state_dir()
        shelf = TowerShelf()
        landed = self.bootstrap_turn(tmp, shelf)
        asked = {
            row for row in shelf.towers[0].seen if row not in ("", CHAPTER)
        }
        self.assertTrue((tmp / REPLAY_STATE_FILENAME).is_file())
        self.assertGreaterEqual(int(landed["distinct_teacher_prompts"]), len(asked))

        after = JitSynthesisSession(
            session_config(tmp), teacher_factory=no_teacher, unet_loader=tiny_unet_loader
        )
        remembered = after.replay.all()
        seeded = [
            item
            for item in remembered
            if str((getattr(item, "meta", None) or {}).get("seed") or "") == "bootstrap"
        ]
        self.assertGreaterEqual(
            len(seeded),
            min(len(asked), 1),
            msg="the seed rows never reached the replay file",
        )
        for item in seeded:
            self.assertTrue(str(getattr(item, "prompt", "")).strip())
            self.assertTrue(
                str((getattr(item, "meta", None) or {}).get("prompt_hash") or "")
            )

    def test_a_second_chapter_that_asks_one_question_is_still_taught(self) -> None:
        """The field failure: chapter two saw two prompts and starved at the gate."""
        tmp = self.state_dir()
        shelf = TowerShelf()
        self.bootstrap_turn(tmp, shelf)

        second = JitSynthesisSession(session_config(tmp), unet_loader=tiny_unet_loader)
        pre = second.start_pre_evolve(
            tap(16, seed=4), "A lighthouse in a storm. Gulls circle the lamp.",
            threaded=False,
        )
        self.assertGreaterEqual(
            int(pre["seed_pairs"]),
            4,
            msg="the questions of the first window never reached this chapter's lessons",
        )
        self.assertLessEqual(
            int(pre["seed_pairs"]),
            1 + int(second.config.replay_batch),
            msg="a chapter still ships one scene plus at most a batch of the ledger",
        )
        landed = second.finish_evolve(
            tap(1, seed=11), "A lighthouse in a storm.", "soft light"
        )
        counted = int(landed["distinct_teacher_prompts"])
        self.assertGreaterEqual(
            counted, 4, msg=f"chapter two counted {counted} and failed the sample gate"
        )
        ledger = {
            str(getattr(item, "prompt", "")).strip().lower()
            for item in second.replay.all() if str(getattr(item, "prompt", "")).strip()
        }
        self.assertGreaterEqual(
            len(ledger), 4, msg="the ledger this chapter counts from stayed two rows deep"
        )
        self.assertLessEqual(
            len(ledger), counted, msg="the ledger is not part of what this turn counted"
        )
        self.assertLessEqual(
            counted,
            len(ledger) + 1,
            msg="the count may be the ledger plus this chapter's own question, never more",
        )

    def test_repeating_a_turn_never_grows_the_ledger_of_questions(self) -> None:
        tmp = self.state_dir()
        shelf = TowerShelf()
        self.bootstrap_turn(tmp, shelf)
        first = JitSynthesisSession(
            session_config(tmp), teacher_factory=no_teacher, unet_loader=tiny_unet_loader
        )
        seeded = [
            item
            for item in first.replay.all()
            if str((getattr(item, "meta", None) or {}).get("seed") or "") == "bootstrap"
        ]
        rows = len(first.replay.all())

        self.bootstrap_turn(tmp, shelf, expect_window=False)
        again = JitSynthesisSession(
            session_config(tmp), teacher_factory=no_teacher, unet_loader=tiny_unet_loader
        )
        grew = [
            item
            for item in again.replay.all()
            if str((getattr(item, "meta", None) or {}).get("seed") or "") == "bootstrap"
        ]
        self.assertEqual(
            len(seeded),
            len(grew),
            msg="a repeated turn wrote the same questions into the ledger twice",
        )
        self.assertLessEqual(
            len(again.replay.all()), rows + 4, msg="one turn must not inflate the file"
        )


if __name__ == "__main__":
    unittest.main()
