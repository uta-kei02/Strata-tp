"""A lesson that cannot teach step zero is not a lesson, so grade step zero.

The 8002 box wrote its own distillation maths and the isolated grader signed it
off.  Then the real pass refused every single step:

* the page scored its cond error as ``pred_cond.pow(2).mean().sqrt()`` -- the
  ``+ eps`` left **outside** the root, exactly as a hand would write one.  At a
  trained prediction that is a fine number and a fine slope.  The bridge a
  background pass actually starts from is zero-initialized, and there
  ``d/dx sqrt(x)`` is infinite: the forward loss stayed perfectly finite while
  the backward pass filled all 264 trainable tensors with NaN;
* :class:`xmoe_rw.jit_synthesis.JitGuard` did its job and refused all 40 steps
  (``accepted = 0``, ``refused_non_finite_grads = 40``), rolled the weights and
  the Adam moments straight back each time, and the walk ended ``stalled`` with
  ``eval_cos`` pinned at exactly 0.0 -- the whole budget spent, nothing taught;
* the grader never saw it because its probe was built from *live* bridge
  weights: it walked 8 to 16 steps on a prediction that had already moved, so
  the one point where the page was broken was the one point it never visited.

Three things follow, and none of them names a model or quotes a constant:

* the isolated harness, and the re-grade of an already cached lesson, now hand
  the page an all-zero pair of predictions and require the gradients that come
  back off it to be finite *and* to move;
* the reading guide states the general rule -- ``+ eps`` belongs inside every
  root and norm argument, because a fresh bridge answers step zero with zeros;
* and the live learner no longer burns 40 steps on a page it can already prove
  is dead: one whole chunk of poisoned refusals retires the lesson exactly as a
  raising lesson is retired, and the rest of the walk learns on built-in maths.
  ``require`` is still held to its bargain and refuses to be carried.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_jit_background_evolve import BackgroundTestCase, UNGRADUATED, bg_config
from test_jit_synthesis_session import config as session_config
from test_jit_synthesis_session import tap, tiny_unet_loader
from test_warm_fork_and_distill_synth import (
    CHECKPOINT_NAME,
    GOOD_RECIPE,
    StateDirCase,
    neutral_env,
    snapshot_page,
)
from xmoe_rw import distill_synth as DS
from xmoe_rw import jit_synthesis as J
from xmoe_rw import reading_guide as G
from xmoe_rw.jit_synthesis import RECIPE_GRAD_FAULT_STEPS, JitSynthesisSession

#: every number or name that would hand the model an answer it was supposed to
#: read out of the page itself (the Commit 33 list)
ANSWERS = (
    "0.00085", "0.012", "0.99915", "0.00466", "0.13025", "scaled_linear",
    "SDXL", "sdxl", "Illustrious", "illustrious", "2048", "1280", "768",
    "conv_out",
)

#: the term the real box added, written the natural way -- and wrong at zero
ROOT_OUTSIDE = "    loss = loss + pred_cond.pow(2).mean().sqrt()\n"
#: the same term with its guard inside the root, which is the whole fix
ROOT_INSIDE = "    loss = loss + (pred_cond.pow(2).mean() + 1.0e-6).sqrt()\n"

_RETURN = '    return {"loss": loss, "cos_cond": cc, "cos_pooled": cp}'


def _with_root_term(code: str, term: str) -> str:
    """Add one squared-error root to the lesson, guarded or not."""
    assert _RETURN in code, "the lesson fixture moved"
    return code.replace(_RETURN, term + _RETURN, 1)


#: the lesson the box actually wrote: finite everywhere, NaN at step zero
ZERO_NAN_RECIPE = _with_root_term(GOOD_RECIPE, ROOT_OUTSIDE)
#: the one-line repair, which is what a repair round has to be able to reach
ZERO_SAFE_RECIPE = _with_root_term(GOOD_RECIPE, ROOT_INSIDE)


def _verdict(code: str) -> Dict[str, Any]:
    return DS.run_recipe_isolated_checks(code, snapshot_page(), probe_steps=4, slots=1)


def _named(report: Dict[str, Any], name: str) -> Dict[str, Any]:
    for entry in list(report.get("checks") or []):
        if str(entry.get("name")) == name:
            return dict(entry)
    return {}


# --------------------------------------------------------------------------- #
# 1. the grader asks about the point a fresh bridge actually starts from
# --------------------------------------------------------------------------- #
class ZeroPredictionGateTest(unittest.TestCase):
    """A root with its eps outside cannot survive an all-zero prediction."""

    def test_a_root_guarded_outside_is_refused_at_zero_predictions(self) -> None:
        report = _verdict(ZERO_NAN_RECIPE)
        blob = json.dumps(report)
        self.assertFalse(bool(report["ok"]), msg=blob[:900])
        self.assertEqual(0, int(report.get("returncode") or 0),
                         msg="the grader itself fell over: " + blob[:900])
        gate = _named(report, "zero_pred_backward")
        self.assertTrue(gate, msg="the zero-prediction gate was never asked: " + blob[:900])
        self.assertFalse(bool(gate["ok"]), msg=blob[:900])
        self.assertTrue(
            str(gate["detail"]).startswith(DS.ZERO_PRED_GRAD_NOTE),
            msg=f"the repair prompt was handed something other than the fault: {gate}",
        )

    def test_the_same_lesson_with_the_guard_inside_the_root_passes(self) -> None:
        report = _verdict(ZERO_SAFE_RECIPE)
        blob = json.dumps(report)
        self.assertTrue(bool(report["ok"]), msg=blob[:900])
        gate = _named(report, "zero_pred_backward")
        self.assertTrue(gate, msg="the gate should still be reported: " + blob[:900])
        self.assertTrue(bool(gate["ok"]), msg=blob[:900])

    def test_a_silent_zero_prediction_is_named_as_its_own_fault(self) -> None:
        """A loss that never reaches the predictions cannot start a bridge either."""
        silent = GOOD_RECIPE.replace(
            _RETURN,
            '    loss = loss * 0.0 + (target_cond.pow(2).mean() + 1.0e-6).sqrt()\n'
            + _RETURN,
            1,
        )
        problems = self._problems(silent)
        self.assertTrue(problems, msg="a loss off the prediction path still graded ok")
        self.assertTrue(
            any(DS.ZERO_PRED_SILENT_NOTE in str(item) for item in problems),
            msg=str(problems),
        )

    @staticmethod
    def _problems(code: str) -> List[str]:
        hooks = DS.load_recipe_module(
            _write_temp(code, "silent-check.py"), name_hint="silent"
        )
        page = snapshot_page()
        _tap, cond, pooled, _dims = DS.probe_inputs(page)
        return DS.zero_prediction_gradient_problems(
            hooks["compute_distill_loss"], cond, pooled
        )

    def test_the_direct_probe_agrees_with_the_child_on_both_pages(self) -> None:
        page = snapshot_page()
        _tap, cond, pooled, _dims = DS.probe_inputs(page)
        for code, expect_clean in ((ZERO_SAFE_RECIPE, True), (ZERO_NAN_RECIPE, False)):
            hooks = DS.load_recipe_module(
                _write_temp(code, "probe.py"), name_hint="probe"
            )
            problems = DS.zero_prediction_gradient_problems(
                hooks["compute_distill_loss"], cond, pooled
            )
            self.assertEqual(bool(expect_clean), not problems, msg=str(problems))
            if not expect_clean:
                self.assertIn(DS.ZERO_PRED_GRAD_NOTE, problems[0])

    def test_the_words_it_hands_back_name_no_model_and_no_constant(self) -> None:
        """A repair prompt may describe the maths, never recite the answer."""
        blob = " ".join(
            [
                str(_named(_verdict(ZERO_NAN_RECIPE), "zero_pred_backward").get("detail")),
                DS.ZERO_PRED_GRAD_NOTE,
                DS.ZERO_PRED_SILENT_NOTE,
            ]
        )
        self.assertTrue(blob.strip(), msg="the gate said nothing at all")
        for answer in ANSWERS:
            self.assertNotIn(answer, blob, msg=f"{answer!r} leaked into the repair words")


def _write_temp(code: str, name: str) -> Path:
    root = Path(tempfile.mkdtemp(prefix="xmoe-c36-page-"))
    target = root / name
    target.write_text(code, encoding="utf-8")
    return target


# --------------------------------------------------------------------------- #
# 2. a cached lesson that cannot teach step zero loses its cache
# --------------------------------------------------------------------------- #
class CachedLessonReGradeTest(StateDirCase):
    """The old box's lesson is still on SSD; it must not come back."""

    def setUp(self) -> None:
        self.page = snapshot_page()

    def _plant(self, tmp: Path, code: str) -> Path:
        paths = DS.commit_recipe(
            tmp,
            DS.recipe_fingerprint(self.page),
            code,
            checkpoint_name=CHECKPOINT_NAME,
        )
        return Path(str(paths["code"]))

    def test_a_cached_root_guarded_outside_is_quarantined(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c36-cache-")
        with neutral_env():
            code = self._plant(tmp, ZERO_NAN_RECIPE)
            self.assertTrue(DS.cached_backward_complaint(code, self.page))

            calls = {"n": 0}

            def llm(messages: Any) -> str:
                calls["n"] += 1
                return ZERO_SAFE_RECIPE

            answer = DS.solve_recipe(self.page, tmp, mode=DS.MODE_AUTO, llm_fn=llm)
            row = answer["row"]
            self.assertEqual(DS.SOURCE_SYNTHESIZED, str(row["source"]),
                             msg="a dead cache was handed straight back")
            self.assertTrue(bool(row["used"]))
            self.assertEqual(1, int(calls["n"]),
                             msg="the repair should cost exactly one round")
            cache_row = row["attempts"][0]
            self.assertEqual("cache", str(cache_row["stage"]))
            self.assertIn("zero-prediction backward gate", str(cache_row["errors"]))
            self.assertNotEqual(str(DS.recipe_fingerprint(self.page)), "", msg="no key")

            second = DS.solve_recipe(self.page, tmp, mode=DS.MODE_AUTO, llm_fn=llm)
            self.assertEqual(DS.SOURCE_CACHE, str(second["row"]["source"]))
            self.assertEqual(
                1, int(calls["n"]), "the repaired lesson must be free on the next turn"
            )

    def test_a_lesson_that_teaches_zero_keeps_its_cache_for_free(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c36-keep-")
        with neutral_env():
            code = self._plant(tmp, ZERO_SAFE_RECIPE)
            self.assertEqual("", DS.cached_backward_complaint(code, self.page))

            def loud(messages: Any) -> str:
                raise AssertionError("a healthy cache must not reach the vessel")

            answer = DS.solve_recipe(self.page, tmp, mode=DS.MODE_AUTO, llm_fn=loud)
            self.assertEqual(DS.SOURCE_CACHE, str(answer["row"]["source"]))
            self.assertEqual(0, int(answer["row"]["llm_calls"]))

    def test_a_probe_that_cannot_run_does_not_lose_a_working_cache(self) -> None:
        """Losing a good lesson to a hiccup is worse than keeping it."""
        tmp = self.state_dir(prefix="xmoe-c36-blip-")
        code = self._plant(tmp, ZERO_SAFE_RECIPE)
        self.assertEqual("", DS.cached_backward_complaint(code, {"self_expert": {}}))


# --------------------------------------------------------------------------- #
# 3. the guide states the rule, compactly, and names nothing
# --------------------------------------------------------------------------- #
class GuideNumericalHygieneTest(unittest.TestCase):
    """One line of general arithmetic, inside a small vessel's window."""

    def test_the_guide_puts_the_guard_inside_the_root(self) -> None:
        guide = G.DISTILL_READING_GUIDE
        self.assertIn("eps", guide)
        self.assertIn("inside", guide)
        self.assertIn("NaN", guide)
        self.assertIn("step zero", guide)

    def test_the_guide_stays_short_ascii_and_free_of_answers(self) -> None:
        guide = G.DISTILL_READING_GUIDE
        self.assertLessEqual(len(guide), 1000,
                             msg=f"the lesson guide grew to {len(guide)} characters")
        self.assertGreaterEqual(len(guide), 500, msg="the guide went thin")
        self.assertEqual([], sorted({ch for ch in guide if ord(ch) > 127}))
        for answer in ANSWERS:
            self.assertNotIn(answer, guide)

    def test_the_lesson_page_still_carries_the_guide_and_fits_the_window(self) -> None:
        messages = DS.build_recipe_messages(snapshot_page())
        page = "\n".join(str(row.get("content") or "") for row in messages)
        self.assertIn(G.DISTILL_READING_GUIDE, page)
        self.assertLessEqual(len(page), 8000,
                             msg=f"the lesson prompt grew to {len(page)} characters")


# --------------------------------------------------------------------------- #
# 4. the live learner stops paying for a page it can already prove is dead
# --------------------------------------------------------------------------- #
class BuiltinAfterAPoisonedBackwardTest(BackgroundTestCase):
    """One chunk of refused steps, then the built-in maths carries the walk."""

    @staticmethod
    def hand_in(session: JitSynthesisSession, code: str) -> Any:
        """A graded-looking lesson put in front of the learner by hand."""
        target = Path(str(session.state_dir)) / DS.RECIPE_FILE
        target.write_text(code, encoding="utf-8")
        handle = DS.RecipeHandle(DS.load_recipe_module(target), {"source": "handed in"})
        session._recipe_row = {"source": "handed in", "used": True}
        session.resolve_recipe_pair = lambda **kw: (handle, {})  # type: ignore[method-assign]
        return handle

    def learner(self, **kw: Any) -> JitSynthesisSession:
        tmp = self.state_dir()
        room: Dict[str, Any] = {"bg_evolve_max_steps": 512, "bg_evolve_budget_s": 600.0}
        room.update(kw)
        cfg = bg_config(tmp, **room)
        return JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)

    def test_auto_drops_the_page_after_one_chunk_and_graduates_anyway(self) -> None:
        session = self.learner(distill_mode="auto")
        self.hand_in(session, ZERO_NAN_RECIPE)
        #: which steps still read the page at all -- a retired lesson is skipped
        #: before its loss is ever called, so this list stops at the chunk that
        #: poisoned it
        consulted: List[int] = []
        original = session._lesson_clip_loss

        def traced(recipe: Any, *rest: Any, **kw: Any) -> Any:
            awake = session._lesson_dropped is not recipe
            answer = original(recipe, *rest, **kw)
            if awake:
                consulted.append(int(kw.get("step") or 0))
            return answer

        session._lesson_clip_loss = traced  # type: ignore[method-assign]
        self.draw_one(session)

        status = session.start_background_evolve(threaded=False)
        self.assertNotEqual("error", str(status.get("state")), msg=str(status))

        curve = list(session.loss_curve)
        poisoned = [entry for entry in curve
                    if str(entry.get("refused") or "") == "non_finite_grads"]
        self.assertTrue(poisoned, msg="the poisoned page never reached the guard")
        # the refusals come first, and they stop at one chunk: that is the whole
        # point -- the box wasted all 40 of its steps on this page
        self.assertEqual(RECIPE_GRAD_FAULT_STEPS, len(poisoned), msg=str(curve[:12]))
        self.assertTrue(
            all(str(entry.get("refused") or "") == "non_finite_grads"
                for entry in curve[:RECIPE_GRAD_FAULT_STEPS]),
            msg=f"the refusals were not the opening chunk: {curve[:12]}",
        )
        self.assertGreater(int(poisoned[0]["n_non_finite_grad_params"]), 0)
        self.assertLess(
            sum(1 for entry in curve[RECIPE_GRAD_FAULT_STEPS:]
                if str(entry.get("refused") or "") == "non_finite_grads"),
            RECIPE_GRAD_FAULT_STEPS,
            msg="the built-in loss still did not carry the walk",
        )

        self.assertTrue(bool(status["gated"]), msg=str(status))
        self.assertGreater(int(status["steps"]), RECIPE_GRAD_FAULT_STEPS)
        self.assertGreaterEqual(float(status["eval_cos"]), 0.55, msg=str(status))
        self.assertGreaterEqual(float(status["eval_cos_pooled"]), 0.90, msg=str(status))

        ledger = dict(session._recipe_row)
        fallback = dict(ledger.get("backward_fallback") or {})
        self.assertTrue(fallback, msg=f"no backward fallback was written: {ledger}")
        self.assertIn("non-finite gradients", str(fallback.get("reason")))
        self.assertEqual(RECIPE_GRAD_FAULT_STEPS, int(fallback.get("refusal_streak") or 0))
        self.assertEqual(0, int(fallback.get("accepted_before_fallback", -1)))
        self.assertEqual("recipe_then_builtin", str(ledger.get("loss_source")))
        # A lesson step counts one call per scored surface, so the honest claim is
        # not a number but a boundary: the page was read on exactly the opening
        # chunk the referee refused, and never again after it was set aside.
        self.assertEqual(list(range(RECIPE_GRAD_FAULT_STEPS)), sorted(set(consulted)),
                         msg=f"the page outlived its own chunk: {consulted}")
        self.assertEqual(len(consulted), int(status.get("recipe_loss_steps") or 0),
                         msg=f"the ledger and the page disagree: {consulted}")
        self.assertGreaterEqual(int(ledger.get("loss_steps") or 0), len(consulted))
        self.assertTrue(list(ledger.get("loss_faults") or []))
        notes = " ".join(str(item) for item in session.report()["notes"])
        self.assertIn("set the self-written lesson aside", notes)
        for answer in ANSWERS:
            self.assertNotIn(answer, json.dumps(fallback))

    def test_require_keeps_its_page_and_refuses_loudly(self) -> None:
        session = self.learner(distill_mode="require", **UNGRADUATED,
                               bg_evolve_max_steps=24)
        self.hand_in(session, ZERO_NAN_RECIPE)
        self.draw_one(session)

        status = session.start_background_evolve(threaded=False)
        curve = list(session.loss_curve)
        self.assertGreater(len(curve), RECIPE_GRAD_FAULT_STEPS)
        self.assertTrue(
            all(str(entry.get("refused") or "") == "non_finite_grads" for entry in curve),
            msg=f"a require run was carried by something: {curve[:12]}",
        )
        self.assertIsNone(session._lesson_dropped,
                          msg="require quietly dropped a lesson it asked for")
        self.assertNotIn("backward_fallback", dict(session._recipe_row))
        self.assertFalse(bool(status["gated"]))
        notes = " ".join(str(item) for item in session.report()["notes"])
        self.assertNotIn("set the self-written lesson aside", notes)

    def test_a_lesson_that_teaches_zero_is_never_dropped(self) -> None:
        session = self.learner(distill_mode="auto")
        self.hand_in(session, ZERO_SAFE_RECIPE)
        self.draw_one(session)

        status = session.start_background_evolve(threaded=False)
        self.assertNotEqual("error", str(status.get("state")), msg=str(status))
        self.assertNotIn("backward_fallback", dict(session._recipe_row))
        self.assertIsNone(session._lesson_dropped)
        self.assertGreater(int(status["recipe_loss_steps"]), 0,
                           msg="the page was never used at all")


if __name__ == "__main__":
    unittest.main()
