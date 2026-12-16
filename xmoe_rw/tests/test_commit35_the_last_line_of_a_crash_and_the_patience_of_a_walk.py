"""Keep the last line of a crash, let a wide bridge breathe, end a walk that stopped.

Four things the real 8002 box caught after Commit 34, none of them visible from a
laptop-sized fixture:

* the isolated grader died instead of grading.  A lesson whose loss raised left
  ``value`` unbound, so the grader itself hit ``NameError`` on its own
  ``if optim is not None and value is not None:`` line and exited rc=1 with no
  verdict: the repair loop was handed a ``harness.py`` complaint about a name the
  vessel never wrote, while the fault the page actually raised had been swallowed
  two lines earlier.  And whenever a verdict *did* come back, every traceback
  inside it had been cut from the front, leaving nothing but
  ``Traceback (most recent call last):``.  The ``ErrorType: message`` pair that
  signs a fault is the *last* thing a traceback writes, so now the tail and the
  lesson's own line survive and the frames do not;
* ``eval_cos`` froze at 0.440 and refused to move for 88 more steps.  The walk was
  not too hot, it was strangled: a global-norm clip hands *one* number to every
  trainable element at once, so a flat ceiling tuned on a small probe crushes a
  full cross-attention bridge -- the box clipped 111 of its 120 steps.  The guard
  ceiling now grows with the root of the trainable element count
  (:meth:`xmoe_rw.jit_synthesis.JitSynthesisSession._bg_grad_clip`), which is the
  size-independent reading of "clip the update".  Measured on the geometry the box
  measured -- a 16,286,983-element bridge answering a CLIP-shaped
  ``[1, 77, 2048]`` target whose rows span a wide 40-direction spectrum -- the
  flat ceiling clips all 120 of its steps and stops at 0.882 without graduating,
  while the sized ceiling clips a single step and walks to 0.911 in 104 (0.904 in
  96 on another draw) with pooled above 0.99 and no sign flip anywhere;
* a walk into a wall kept walking.  From step 32 to step 120 the box pasted the
  same 0.440 into the progress row and spent the rest of its 120 s budget holding
  a resident worker.  Four chunks in a row with no gain in either cosine now
  reports ``stalled`` -- after a self-written lesson's one revision has been
  spent first, because a stuck walk may be the lesson's walk, not the problem's.
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_commit31_clock_after_the_lesson_and_a_key_by_shape import NO_HOLD, cheap_lesson
from test_jit_background_evolve import BackgroundTestCase, UNGRADUATED, bg_config
from test_jit_synthesis_session import config as session_config
from test_jit_synthesis_session import tiny_unet_loader
from test_warm_fork_and_distill_synth import (
    DISTILL_MODE_ENV,
    GOOD_RECIPE,
    neutral_env,
    snapshot_page,
)
from xmoe_rw import distill_synth as DS
from xmoe_rw import jit_synthesis as J
from xmoe_rw import reading_guide as G
from xmoe_rw.jit_synthesis import BG_CHUNK_STEPS, JitSynthesisSession, ScenePair

#: the answers a guide may never hand over, copied from Commit 33
ANSWERS = (
    "0.00085", "0.012", "0.99915", "0.00466", "0.13025", "scaled_linear",
    "SDXL", "sdxl", "Illustrious", "illustrious", "2048", "1280", "768",
)

# --------------------------------------------------------------------------- #
# the scene the learner was measured against: a host tap, and CLIP-shaped
# targets whose 77 rows are not interchangeable
# --------------------------------------------------------------------------- #

PROMPT = "a red fox at dusk"
#: rows of pre-fill hidden state a routed turn puts in front of the bridge
TAP_ROWS = 110
#: the two bars the box was aiming at, unchanged
TARGET_COS = 0.90
TARGET_POOLED = 0.90
#: trainable elements of that bridge, as the box counted them
BRIDGE_ELEMENTS = 16_286_983
#: one draw of that bridge, so a race between two ceilings compares two ceilings
#: and not two starting lines
BRIDGE_SEED = 11


def host_tap(rows: int = TAP_ROWS, *, dim: int = 2560, seed: int = 3) -> torch.Tensor:
    """A pre-fill hidden state: unit band, with the sparse spikes one carries."""
    gen = torch.Generator().manual_seed(seed)
    base = torch.randn(rows, dim, generator=gen) * 1.1
    spikes = torch.randn(rows, dim, generator=gen)
    base[spikes.abs() > 2.55] *= 6.0
    return base.clamp(-13.0, 10.0)


def clip_target(
    seed: int = 7,
    *,
    content: int = 34,
    rank: int = 20,
    gain: float = 1.0,
    split: float = 1.0,
    row0: float = 1.0,
    mean: float = 0.0,
    noise: float = 0.02,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """A ``[1, 77, 2048]`` cond written the way a text encoder writes one.

    Real content rows then padding rows, an offset several positions share, the
    second half of the feature axis at another scale, and an anchor row standing
    apart.  A target whose rows were all interchangeable could be answered by one
    learned vector -- that easy case is not where the 0.440 plateau lived.
    """
    gen = torch.Generator().manual_seed(seed)
    basis = torch.randn(rank, 2048, generator=gen)
    codes = torch.randn(content, rank, generator=gen)
    body = codes @ basis
    if mean:
        body = body + torch.randn(1, 2048, generator=gen) * mean * body.std()
    rows = torch.cat([body, torch.randn(77 - content, 2048, generator=gen)], dim=0)
    cond = rows[None].clone()
    cond = cond * (gain / cond.std())
    if split != 1.0:
        cond[0, :, 768:] *= split
    if row0 != 1.0:
        cond[0, 0] *= row0
    cond = cond + torch.randn(1, 77, 2048, generator=gen) * noise * cond.std()
    pooled = torch.randn(1, 1280, generator=gen)
    pooled = pooled * (12.1 / pooled.norm())
    return cond, pooled


def wide_spectrum() -> Tuple[torch.Tensor, torch.Tensor]:
    """The hard shape: 40 independent directions, so no rank-two shortcut fits."""
    return clip_target(rank=40)


def mean_heavy() -> Tuple[torch.Tensor, torch.Tensor]:
    """A second shape: an offset most rows carry over a low-rank body."""
    return clip_target(rank=20, mean=2.4)


def real_bridge(tmp: Path, **kw: Any) -> JitSynthesisSession:
    """The learner at the geometry the real card runs, on CPU float32."""
    cfg = session_config(
        tmp,
        anchor_dim=2560,
        prompt_dim=2048,
        pooled_dim=1280,
        n_latents=64,
        latent_dim=256,
        heads=4,
        cold_experts=((12, 88),),
        lr=1.0e-2,
        evolve_strategy=J.STRATEGY_BACKGROUND,
        bg_evolve_max_steps=120,
        bg_evolve_budget_s=0.0,
        bg_evolve_target_cos=TARGET_COS,
        bg_evolve_target_pooled=TARGET_POOLED,
        **kw,
    )
    # a bridge is drawn from the global torch RNG, and a 16 M element bridge drawn
    # twice walks two different races: one lands 0.911, the next 0.868.  Without
    # this the flat-ceiling regression below would be a coin toss, not a test.
    torch.manual_seed(BRIDGE_SEED)
    return JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)


def plant(session: JitSynthesisSession) -> JitSynthesisSession:
    """The turn that ships a picture, so the learner owns a fork and a scene."""
    session.start_pre_evolve(host_tap(), PROMPT)
    session.finish_evolve(host_tap(1, seed=9), PROMPT, "blurry, low detail")
    return session


def learn(
    session: JitSynthesisSession,
    target: Tuple[torch.Tensor, torch.Tensor],
) -> Tuple[Dict[str, Any], List[Tuple[int, float, float]], Dict[str, int]]:
    """One maturation pass: both cosines per chunk, and how often the clip bit."""
    cond, pooled = target
    trace: List[Tuple[int, float, float]] = []
    bites: Dict[str, int] = {"clipped": 0, "steps": 0}
    original = session._bg_probe

    def traced() -> Dict[str, Any]:
        row = original()
        trace.append(
            (
                int(session._bg_row["steps"]),
                float(row["cos_cond"] or 0.0),
                float(row["cos_pooled"] or 0.0),
            )
        )
        return row

    session._bg_probe = traced  # type: ignore[method-assign]
    stepped = session._train

    def counted(*args: Any, **kwargs: Any) -> Any:
        rows = stepped(*args, **kwargs)
        for entry in list(rows):
            bites["steps"] += 1
            if bool(entry.get("clipped")):
                bites["clipped"] += 1
        return rows

    session._train = counted  # type: ignore[method-assign]
    pair = ScenePair(tap=host_tap(), cond=cond, pooled=pooled, source="fixture")
    status = session.start_background_evolve(pairs=[pair], threaded=False)
    return status, trace, bites


# --------------------------------------------------------------------------- #
# 1. a grader that answers, whatever the page did
# --------------------------------------------------------------------------- #
class GraderSurvivesTest(unittest.TestCase):
    """A broken lesson costs a failed grade, never a crashed grader."""

    @staticmethod
    def verdict(code: str) -> Dict[str, Any]:
        return DS.run_recipe_isolated_checks(code, snapshot_page(), probe_steps=4, slots=1)

    def test_a_page_that_raises_is_graded_and_not_a_crash(self) -> None:
        """The box's own shape: the lesson raised, the grader blamed itself."""
        raising = GOOD_RECIPE + '''


def compute_distill_loss(pred_cond, target_cond, pred_pooled, target_pooled, extra):
    raise ValueError("the page fell over")
'''
        report = self.verdict(raising)
        blob = json.dumps(report)
        self.assertFalse(bool(report["ok"]), msg=blob[:900])
        self.assertEqual(0, report["returncode"], msg=blob[:900])
        self.assertNotIn("NameError", blob, msg="the grader reported its own locals")
        self.assertIn("ValueError: the page fell over", blob,
                      msg="the fault the page raised never reached the verdict")

    def test_a_page_that_returns_a_bare_number_is_graded_and_not_a_crash(self) -> None:
        """A loss that is not a dict used to leave the run half-initialised."""
        bare = GOOD_RECIPE + '''


def compute_distill_loss(pred_cond, target_cond, pred_pooled, target_pooled, extra):
    return 3
'''
        report = self.verdict(bare)
        blob = json.dumps(report)
        self.assertFalse(bool(report["ok"]), msg=blob[:900])
        self.assertEqual(0, report["returncode"], msg=blob[:900])
        self.assertNotIn("NameError", blob, msg=blob[:900])
        self.assertTrue(any("loss_type" in str(row.get("name"))
                            for row in list(report.get("checks") or [])),
                        msg="the wrong return type was never named")


class TheTailOfACrashTest(unittest.TestCase):
    """The line that signs a traceback is the last one, so keep that one."""

    @staticmethod
    def crash(final: str = "KeyError: 'self_expert'") -> str:
        """A child writes vessel frames first and the fault last."""
        vessel = "\n".join(
            f'  File "harness.py", line {40 + index}, in grade_a_lesson'
            for index in range(20)
        )
        page = "\n".join(
            f'  File "distill_recipe.py", line {30 + index}, in plan_partial_opt'
            for index in range(6)
        )
        return ("Traceback (most recent call last):\n" + vessel + "\n" + page
                + f"\n{final}\n")

    def test_the_tail_survives_and_the_frames_do_not(self) -> None:
        kept = DS._failure_tail(self.crash())
        self.assertIn("KeyError: 'self_expert'", kept)
        self.assertIn("distill_recipe.py", kept,
                      msg="the line the lesson could be fixed at was dropped")
        self.assertNotIn("harness.py", kept, msg="the vessel frames were kept")
        self.assertFalse(kept.startswith("Traceback"),
                         msg="the header survived where the fault should have been")
        self.assertLessEqual(len(kept), 600)

    def test_an_ordinary_line_is_left_alone(self) -> None:
        self.assertEqual("the lesson is empty", DS._failure_tail("the lesson is empty"))

    def test_the_repair_prompt_is_handed_the_fault_not_the_header(self) -> None:
        messages = DS.build_recipe_messages(
            snapshot_page(), prior_errors=[self.crash()], round_index=1,
        )
        page = "\n".join(str(row.get("content") or "") for row in messages)
        self.assertIn("round 1", page)
        self.assertIn("KeyError: 'self_expert'", page,
                      msg="a repair round was asked to fix a header")

    def test_the_guide_hands_the_lesson_a_no_op_answer(self) -> None:
        page = "\n".join(
            str(row.get("content") or "")
            for row in DS.build_recipe_messages(snapshot_page())
        )
        self.assertIn(G.DISTILL_READING_GUIDE, page)
        self.assertIn("named_parameters", G.DISTILL_READING_GUIDE,
                      msg="the guide still assumes the bank must be walked")
        self.assertLessEqual(len(G.DISTILL_READING_GUIDE), 1000,
                             msg="the guide grew past a small vessel's window")
        for answer in ANSWERS:
            self.assertNotIn(answer, G.DISTILL_READING_GUIDE)


# --------------------------------------------------------------------------- #
# 2. a ceiling that reads the size of the bridge it is guarding
# --------------------------------------------------------------------------- #
class SizedCeilingTest(unittest.TestCase):
    """One budget for every element means the bite scales with the bridge."""

    @staticmethod
    def params(count: int) -> List[torch.Tensor]:
        return [torch.zeros(1, count)]

    def session(self, tmp: Path) -> JitSynthesisSession:
        return JitSynthesisSession(session_config(tmp), unet_loader=tiny_unet_loader)

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="xmoe-c35-ceiling-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.session_guard = self.session(self.tmp)

    def test_the_ceiling_grows_with_the_root_of_the_element_count(self) -> None:
        small = self.session_guard._bg_grad_clip(self.params(10_000))
        big = self.session_guard._bg_grad_clip(self.params(40_000))
        self.assertAlmostEqual(J.DEFAULT_BG_GRAD_CLIP_ROOT * math.sqrt(10_000),
                               small, places=9)
        self.assertAlmostEqual(2.0, big / small, places=6,
                               msg="a four times bigger bridge got a doubled budget")

    def test_a_number_an_operator_named_is_a_floor_never_a_straitjacket(self) -> None:
        self.assertAlmostEqual(3.0, self.session_guard._bg_grad_clip(self.params(10_000), 3.0),
                               places=9, msg="a named ceiling was silently relaxed")
        # one million elements ask for a hundred times the bite of a probe, so a
        # number written for a probe cannot strangle a bridge
        sized = self.session_guard._bg_grad_clip(self.params(1_000_000), 1.0)
        self.assertAlmostEqual(J.DEFAULT_BG_GRAD_CLIP_ROOT * 1000.0, sized, places=9)
        self.assertGreater(sized, 1.0,
                           msg="a ceiling tuned for a probe still fits a bridge")
        self.assertAlmostEqual(1.0, self.session_guard._bg_grad_clip([]), places=9,
                               msg="nothing trainable still honours the request")

    def test_the_bridge_the_card_measured_is_guarded_at_its_own_scale(self) -> None:
        ceiling = self.session_guard._bg_grad_clip(self.params(BRIDGE_ELEMENTS))
        self.assertGreaterEqual(ceiling, 40.0,
                                msg="the full bridge is still clipped like a probe")
        self.assertLessEqual(ceiling, 100.0, msg="a ceiling is not a free pass")


class RealShapedLearningTest(BackgroundTestCase):
    """Both bars, on the geometry that measured 0.440 and then stopped there."""

    def test_a_wide_spectrum_graduates_where_the_flat_ceiling_froze(self) -> None:
        tmp = self.state_dir()
        session = plant(real_bridge(tmp))
        ceiling = session._bg_grad_clip(session.bank.trainable_parameters(session.train_keys))
        self.assertGreater(ceiling, float(session.config.max_grad_norm),
                           msg="this is the bridge that needed the sizing")

        status, trace, bites = learn(session, wide_spectrum())
        self.assertNotEqual("error", str(status.get("state")), msg=str(status))
        self.assertTrue(bool(status["gated"]), msg=str(status))
        self.assertGreaterEqual(float(status["eval_cos"]), TARGET_COS, msg=str(trace))
        self.assertGreaterEqual(float(status["eval_cos_pooled"]), TARGET_POOLED, msg=str(trace))
        self.assertLessEqual(int(status["steps"]), 128,
                             msg=f"not a usable pass: {trace}")
        # a ceiling sized for the bridge is felt at most once in ten steps; the
        # same guard on a flat number bites every single one (see the test below)
        self.assertLess(bites["clipped"] / max(1, bites["steps"]), 0.10,
                        msg=f"the sized ceiling was still strangling: {bites}")

    def test_the_flat_ceiling_still_freezes_that_same_target(self) -> None:
        """The regression the sizing exists for: same scene, flat 1.0, no graduation."""
        tmp = self.state_dir()
        with mock.patch.object(J, "DEFAULT_BG_GRAD_CLIP_ROOT", 0.0):
            session = plant(real_bridge(tmp))
            status, trace, bites = learn(session, wide_spectrum())

        self.assertNotEqual("error", str(status.get("state")), msg=str(status))
        self.assertFalse(bool(status["gated"]), msg=str(status))
        best = max(row[1] for row in trace)
        self.assertLess(best, TARGET_COS,
                        msg=f"a flat ceiling reached {best:.4f}, so this scene no longer "
                            f"measures what the card measured: {trace}")
        # the signature the box wrote into its own log: 111 of 120 steps clipped.
        # One global budget shared across 16 M elements leaves every step short of
        # the update it asked for, and that -- not a hot rate -- is what froze 0.440
        self.assertEqual(int(status["steps"]), bites["steps"], msg=str(bites))
        self.assertGreaterEqual(bites["clipped"] / max(1, bites["steps"]), 0.90,
                                msg=f"a flat ceiling no longer bites: {bites}")

    def test_a_shared_offset_target_graduates_in_a_few_chunks(self) -> None:
        """A second token shape, so the fix is not tuned to one target."""
        tmp = self.state_dir()
        session = plant(real_bridge(tmp))
        status, trace, _bites = learn(session, mean_heavy())

        self.assertNotEqual("error", str(status.get("state")), msg=str(status))
        self.assertTrue(bool(status["gated"]), msg=str(status))
        self.assertGreaterEqual(float(status["eval_cos"]), TARGET_COS, msg=str(trace))
        self.assertLessEqual(int(status["steps"]), 64, msg=str(trace))

    def test_a_written_lesson_reaches_the_same_bars(self) -> None:
        """The self-written maths must not be the one that plateaus at 0.44."""
        tmp = self.state_dir()
        session = plant(real_bridge(tmp, distill_mode="auto"))
        handle = self.hand_in(session, GOOD_RECIPE)
        self.assertIsNotNone(handle)

        status, trace, _bites = learn(session, mean_heavy())
        self.assertNotEqual("error", str(status.get("state")), msg=str(status))
        self.assertTrue(bool(status["gated"]), msg=str(status))
        self.assertGreaterEqual(float(status["eval_cos"]), TARGET_COS, msg=str(trace))
        self.assertGreaterEqual(float(status["eval_cos_pooled"]), TARGET_POOLED, msg=str(trace))
        self.assertGreater(int(status["recipe_loss_steps"]), 0,
                           msg="the pass ran, but not on the written lesson")

    @staticmethod
    def hand_in(session: JitSynthesisSession, code: str) -> Any:
        """A graded-looking lesson put in front of the learner by hand."""
        target = Path(str(session.state_dir)) / DS.RECIPE_FILE
        target.write_text(code, encoding="utf-8")
        handle = DS.RecipeHandle(DS.load_recipe_module(target), {"source": "handed in"})
        session._recipe_row = {"source": "handed in", "used": True}
        session.resolve_recipe_pair = lambda **kw: (handle, {})  # type: ignore[method-assign]
        return handle


# --------------------------------------------------------------------------- #
# 3. a walk that stops improving says so
# --------------------------------------------------------------------------- #
class StallWatchTest(BackgroundTestCase):
    """A wall is a wall, however much budget is left."""

    def learner(self, tmp: Path, **kw: Any) -> JitSynthesisSession:
        # a walk with room to spare: only a wall, never a clock, may stop it
        room: Dict[str, Any] = {"bg_evolve_max_steps": 4096, "bg_evolve_budget_s": 600.0}
        room.update(kw)
        cfg = bg_config(tmp, **room, **UNGRADUATED)
        return JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)

    @staticmethod
    def frozen_probe() -> Dict[str, Any]:
        """The box's own progress line, repeated forever."""
        return {"cos_cond": 0.44, "cos_pooled": 0.44}

    def test_a_walk_that_stops_improving_reports_itself(self) -> None:
        tmp = self.state_dir()
        session = self.learner(tmp)
        self.draw_one(session)

        with mock.patch.object(session, "_bg_probe", side_effect=self.frozen_probe):
            status = session.start_background_evolve(threaded=False)

        self.assertEqual("stalled", str(status.get("state")), msg=str(status))
        # the first chunk is measured against nothing, so it counts as the gain;
        # the watch closes on the chunk after the fourth that moved neither cosine
        expected = (J.DEFAULT_BG_STALL_CHUNKS + 1) * BG_CHUNK_STEPS
        self.assertEqual(expected, int(status["steps"]), msg=str(status))
        self.assertLess(int(status["steps"]), int(session.config.bg_evolve_max_steps),
                        msg="the budget, not the wall, was what stopped it")
        reason = str(status.get("reason") or "")
        self.assertIn("chunks", reason, msg=str(status))
        self.assertIn("0.4400", reason, msg=reason)

    def test_a_walk_that_keeps_gaining_is_not_cut_short(self) -> None:
        tmp = self.state_dir()
        session = self.learner(tmp, bg_evolve_max_steps=4 * BG_CHUNK_STEPS)
        self.draw_one(session)
        seen = {"n": 0}

        def improving() -> Dict[str, Any]:
            seen["n"] += 1
            value = 0.20 + 0.01 * seen["n"]
            return {"cos_cond": value, "cos_pooled": value}

        with mock.patch.object(session, "_bg_probe", side_effect=improving):
            status = session.start_background_evolve(threaded=False)

        self.assertEqual("max_steps", str(status.get("state")), msg=str(status))
        self.assertEqual(4 * BG_CHUNK_STEPS, int(status["steps"]), msg=str(status))

    def test_a_stuck_lesson_is_rewritten_before_the_walk_stops(self) -> None:
        """A lesson with its one revision unspent gets it before the walk ends."""
        tmp = self.state_dir()
        session = self.learner(tmp, distill_mode="auto")
        self.draw_one(session)
        solves: List[bool] = []

        def lesson(*, ignore_cache: bool = False, telemetry: Any = None) -> Any:
            solves.append(bool(ignore_cache))
            session._recipe_row = {"source": "cache", "used": True}
            return cheap_lesson("ok"), {}

        with neutral_env(**{DISTILL_MODE_ENV: "auto"}), \
                mock.patch.object(session, "_wait_for_l2_active",
                                  return_value=dict(NO_HOLD)), \
                mock.patch.object(session, "resolve_recipe_pair", side_effect=lesson), \
                mock.patch.object(session, "_bg_probe", side_effect=self.frozen_probe):
            status = session.start_background_evolve(threaded=False)

        self.assertEqual([False, True], solves,
                         msg="a stuck walk with a lesson unspent must ask for a rewrite")
        self.assertEqual("stalled", str(status.get("state")), msg=str(status))
        # the first walk measures its first chunk against nothing, so that chunk
        # counts as the gain and the wall closes one chunk later; after the
        # rewrite the watch starts over but the bar does not move, so a lesson
        # that cannot beat the best it replaced is out after one patience window
        first = (J.DEFAULT_BG_STALL_CHUNKS + 1) * BG_CHUNK_STEPS
        expected = first + J.DEFAULT_BG_STALL_CHUNKS * BG_CHUNK_STEPS
        self.assertEqual(expected, int(status["steps"]),
                         msg="the rewrite was spent, and spent only once")

        row = dict(session.report()["distill_recipe"])
        revision = dict(row.get("revision") or {})
        self.assertEqual("stalled", str(revision.get("trigger")), msg=str(row))
        self.assertTrue(bool(revision.get("rewritten")), msg=str(row))
        notes = [str(item) for item in session.report()["notes"]]
        self.assertEqual(1, len([item for item in notes if "rewrote its lesson" in item]),
                         msg=str(notes))


if __name__ == "__main__":
    unittest.main(verbosity=2)
