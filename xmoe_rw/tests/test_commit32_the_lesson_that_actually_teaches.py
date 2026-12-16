"""Wire the lesson into the steps, and put a net under it when it lies.

Commit 27 built the whole self-written lesson loop -- snapshot, fingerprint, AST
gate, isolated grading, self-repair, cache -- and Commit 31 gave that work a clock
of its own.  Neither of them ever handed the lesson to the loop that steps the
weights: ``_background_loop`` built its optimizer out of ``plan_partial_opt`` and
asked ``diagnose_progress`` how the run was going, but it called ``_train()``
without ``recipe=``, so the loss actually being descended was still the built-in
one.  The real box said so in plain numbers -- a 145-line lesson marked
``used=true``, eight steps, ``cos_pooled`` 0.638, and every one of those steps
scored by maths the lesson never wrote.

The net matters as much as the wire.  ``compute_distill_loss`` was graded in a
child against a shrunken scene; the tensors it meets between two pictures are the
real ones, so it can still raise, go non-finite, or hand back a loss that sits off
the gradient path.  Nobody joins the learner thread, so a raise there is not an
error a caller sees -- it is maturation ending in silence.  Under ``auto`` the bad
page is therefore retired once and the step continues on ``clip_distill_loss``;
under ``require`` the run stops and says why.

What a progress row means did change, and only by adding keys.  ``cos_cond`` /
``cos_pooled`` inside a step row have always been the loss's own claim, so they
are now the lesson's claim too; ``recipe_loss_steps`` / ``recipe_loss_faults`` say
how much of this pass the lesson taught and how often it had to step aside.  The
referee did not move: :meth:`JitSynthesisSession._bg_probe` still scores
graduation with the built-in cosine, so a lesson can never mark its own homework.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from test_jit_background_evolve import (
    REACHABLE_COS,
    REACHABLE_POOLED,
    UNGRADUATED,
    BackgroundTestCase,
    bg_config,
)
from test_jit_synthesis_session import tiny_unet_loader
from test_warm_fork_and_distill_synth import DETACHED_RECIPE, GOOD_RECIPE
from xmoe_rw import distill_synth as DS
from xmoe_rw.jit_synthesis import JitSynthesisSession
from xmoe_rw.l2_fork_pool import STATE_GATED_ACTIVE

#: the good lesson, but it loses its nerve the moment the real tensors arrive
RAISING_RECIPE = GOOD_RECIPE.replace(
    "def compute_distill_loss(pred_cond, target_cond, pred_pooled, target_pooled, extra):",
    "def compute_distill_loss(pred_cond, target_cond, pred_pooled, target_pooled, extra):\n"
    "    raise RuntimeError('the lesson lost its nerve once the real tensors arrived')",
)
#: the good lesson, scoring itself with a number that is not a number
NAN_RECIPE = GOOD_RECIPE.replace(
    'return {"loss": loss, "cos_cond": cc, "cos_pooled": cp}',
    'return {"loss": loss * float("nan"), "cos_cond": cc, "cos_pooled": cp}',
)

#: What a lesson is handed to grade one CLIP term.  Commit 47 added the encoder's
#: own answer for ``""``: a self-written objective that wants to score the part of
#: a row only the prompt explains has to be able to subtract the constant every
#: prompt shares, so the baseline rides in the same bag as the snapshot.
LESSON_KEYS = ("baseline_cond", "baseline_pooled", "plan", "snapshot", "stage", "step")


class LessonCase(BackgroundTestCase):
    """One drawn turn per test, plus the two ways a lesson gets into it."""

    def ship(
        self,
        cfg: Any,
        llm: Optional[Callable[[Sequence[Any]], str]] = None,
    ) -> JitSynthesisSession:
        """Draw the first picture, so the learner has a fork and a scene to teach."""
        session = JitSynthesisSession(
            cfg, unet_loader=tiny_unet_loader, distill_llm_fn=llm
        )
        self.draw_one(session)
        return session

    def hand_in(
        self, session: JitSynthesisSession, code: str
    ) -> DS.RecipeHandle:
        """Put a lesson in front of the learner without grading it in a child.

        :meth:`JitSynthesisSession.resolve_recipe_pair` is replaced wholesale: the
        point of these runs is a lesson that breaks at *step* time, and the
        isolated child would have caught a broken file before the learner ever saw
        it.  A file that passes the lint but fails on real tensors is exactly the
        case no gate can promise against, so it is handed in by hand.
        """
        target = Path(session.state_dir or ".") / DS.RECIPE_FILE
        target.write_text(code, encoding="utf-8")
        handle = DS.RecipeHandle(DS.load_recipe_module(target), {"source": "handed in"})
        session._recipe_row = {"source": "handed in", "used": True}
        session.resolve_recipe_pair = lambda **kw: (handle, {})  # type: ignore[method-assign]
        return handle

    def broken_run(
        self,
        code: str,
        *,
        distill_mode: str = DS.MODE_AUTO,
        **kw: Any,
    ) -> Tuple[JitSynthesisSession, DS.RecipeHandle, Dict[str, Any]]:
        """One short maturation pass taught by ``code``, nothing graduated on purpose."""
        cfg = bg_config(
            self.state_dir(),
            distill_mode=distill_mode,
            bg_evolve_max_steps=12,
            bg_evolve_budget_s=60.0,
            **UNGRADUATED,
            **kw,
        )
        session = self.ship(cfg)
        handle = self.hand_in(session, code)
        return session, handle, session.start_background_evolve(threaded=False)


class LessonTeachesTheStepsTest(LessonCase):
    def test_the_written_lesson_scores_every_background_step(self) -> None:
        """The lesson is asked once per CLIP term, and the ledger says so."""
        tmp = self.state_dir()
        calls = {"n": 0}

        def llm(messages: Any) -> str:
            calls["n"] += 1
            return GOOD_RECIPE

        session = self.ship(
            bg_config(
                tmp,
                distill_mode="auto",
                bg_evolve_max_steps=12,
                bg_evolve_budget_s=60.0,
                **UNGRADUATED,
            ),
            llm,
        )

        handle, page = session.resolve_recipe_pair()
        self.assertEqual(1, int(calls["n"]), "the vessel is asked exactly once")
        self.assertIsNotNone(handle, session.report()["distill_recipe"].get("error"))
        assert handle is not None
        self.assertTrue(page, "the lesson is handed the page it was written for")

        graded = handle._hooks["compute_distill_loss"]
        seen: List[Dict[str, Any]] = []

        def spy(pred_cond: Any, target_cond: Any, pred_pooled: Any,
                target_pooled: Any, extra: Any) -> Dict[str, Any]:
            seen.append(
                {
                    "stage": str(extra.get("stage") or ""),
                    "step": extra.get("step"),
                    "keys": tuple(sorted(str(name) for name in extra)),
                    "grad": bool(extra["plan"]),
                }
            )
            return graded(pred_cond, target_cond, pred_pooled, target_pooled, extra)

        handle._hooks["compute_distill_loss"] = spy

        status = session.start_background_evolve(threaded=False)
        steps = int(status["steps"])
        self.assertGreater(steps, 0, status)
        self.assertNotEqual("error", str(status.get("state")), status)

        # every clone of every step asked the lesson, never the built-in maths
        self.assertGreaterEqual(
            len(seen),
            steps * len(session.train_slots),
            f"{len(seen)} lesson calls cannot cover {steps} steps x "
            f"{len(session.train_slots)} clones",
        )
        self.assertEqual({"background"}, {row["stage"] for row in seen})
        self.assertEqual({LESSON_KEYS}, {row["keys"] for row in seen})
        self.assertTrue(all(bool(row["grad"]) for row in seen))

        self.assertEqual(len(seen), int(status["recipe_loss_steps"]), status)
        self.assertEqual(0, int(status["recipe_loss_faults"]), status)

        row = session.report()["distill_recipe"]
        self.assertTrue(bool(row["used"]), row.get("error"))
        self.assertEqual(len(seen), int(row["loss_steps"]))
        self.assertEqual("recipe", str(row["loss_source"]))
        self.assertEqual([], list(row["loss_faults"]))
        self.assertEqual(
            [],
            [note for note in session.report()["notes"] if "lesson aside" in note],
            "a healthy lesson is never retired",
        )

    def test_the_written_lesson_carries_the_fork_past_both_bars(self) -> None:
        """Graduation is reached by the lesson's own descent.

        The bars here are the ones the tiny fixture is measured to reach -- see
        :data:`test_jit_background_evolve.REACHABLE_COS` -- so this test asks only
        the new question: did the *written* lesson do the teaching.  The numbers
        that clear the bar are still read by ``_bg_probe`` with the built-in
        cosine, which is the whole point of keeping a separate referee.
        """
        tmp = self.state_dir()

        def llm(messages: Any) -> str:
            return GOOD_RECIPE

        session = self.ship(bg_config(tmp, distill_mode="auto"), llm)
        status: Dict[str, Any] = {}
        for _ in range(4):
            status = session.start_background_evolve(threaded=False)
            if status.get("gated"):
                break
        self.assertTrue(bool(status.get("gated")), f"the lesson never taught: {status}")
        self.assertGreaterEqual(float(status["eval_cos"]), REACHABLE_COS)
        self.assertGreaterEqual(float(status["eval_cos_pooled"]), REACHABLE_POOLED)
        self.assertNotEqual("error", str(status.get("state")), status)
        self.assertGreater(int(status["recipe_loss_steps"]), 0, status)
        self.assertEqual(0, int(status["recipe_loss_faults"]), status)

        row = session.report()["distill_recipe"]
        self.assertEqual("recipe", str(row["loss_source"]))
        self.assertGreater(int(row["loss_steps"]), 0)

        record = session.pool.get(session.fork_id)
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual(STATE_GATED_ACTIVE, record.state)


class LessonThatBreaksTest(LessonCase):
    def test_a_lesson_that_raises_finishes_the_step_on_the_builtin_loss(self) -> None:
        """A raise behind a picture is maturation dying silently; it may not."""
        session, handle, status = self.broken_run(RAISING_RECIPE)

        self.assertGreater(int(status["steps"]), 0, status)
        self.assertNotEqual("error", str(status.get("state")), status)
        self.assertEqual(0, int(status["recipe_loss_steps"]), status)
        self.assertEqual(1, int(status["recipe_loss_faults"]), status)

        row = session.report()["distill_recipe"]
        self.assertEqual("builtin_after_fault", str(row["loss_source"]))
        self.assertEqual(0, int(row["loss_steps"]))
        faults = [str(item) for item in row["loss_faults"]]
        self.assertEqual(1, len(faults), faults)
        self.assertIn("RuntimeError", faults[0])
        self.assertIn("built-in loss", faults[0])
        self.assertTrue(
            any("set the self-written lesson aside" in note for note in
                session.report()["notes"]),
            "the reason has to be readable from the turn, not only the ledger",
        )
        self.assertIs(handle, session._lesson_dropped)

    def test_a_lesson_off_the_gradient_path_is_retired_before_it_wastes_a_step(self) -> None:
        """``loss.detach()`` passes the handle's shape check but not the learner's."""
        session, _handle, status = self.broken_run(DETACHED_RECIPE)

        self.assertNotEqual("error", str(status.get("state")), status)
        self.assertGreater(int(status["steps"]), 0, status)
        faults = [str(item) for item in session.report()["distill_recipe"]["loss_faults"]]
        self.assertEqual(1, len(faults), faults)
        self.assertIn("no grad path", faults[0])

    def test_a_lesson_that_goes_non_finite_is_retired_mid_run(self) -> None:
        session, _handle, status = self.broken_run(NAN_RECIPE)

        self.assertNotEqual("error", str(status.get("state")), status)
        self.assertGreater(int(status["steps"]), 0, status)
        self.assertEqual(0, int(status["recipe_loss_steps"]), status)
        faults = [str(item) for item in session.report()["distill_recipe"]["loss_faults"]]
        self.assertEqual(1, len(faults), faults)
        self.assertIn("non-finite", faults[0])

    def test_require_names_the_broken_lesson_instead_of_hiding_it(self) -> None:
        """A run that insisted on a self-written loss says out loud that it broke."""
        session, _handle, status = self.broken_run(
            RAISING_RECIPE, distill_mode=DS.MODE_REQUIRE
        )

        self.assertEqual("error", str(status.get("state")), status)
        self.assertEqual(0, int(status["steps"]), status)
        self.assertEqual(1, int(status["recipe_loss_faults"]), status)
        self.assertIn("DistillSynthError", str(status.get("reason")), status)
        faults = [str(item) for item in session.report()["distill_recipe"]["loss_faults"]]
        self.assertEqual(1, len(faults), faults)
        self.assertIn("held to require", faults[0])
        self.assertIsNone(session._lesson_dropped, "require never falls back")

    def test_a_retired_lesson_is_not_read_twice_but_a_new_page_is(self) -> None:
        """Retiring is per page, not a death sentence for the whole turn."""
        session, broken, first = self.broken_run(RAISING_RECIPE)
        self.assertIs(broken, session._lesson_dropped)
        self.assertEqual(1, int(first["recipe_loss_faults"]), first)
        self.assertEqual(0, int(first["recipe_loss_steps"]), first)

        fresh = self.hand_in(session, GOOD_RECIPE)
        self.assertIsNot(broken, fresh)
        second = session.start_background_evolve(threaded=False)

        self.assertNotEqual("error", str(second.get("state")), second)
        self.assertGreater(int(second["recipe_loss_steps"]), 0, second)
        self.assertEqual(0, int(second["recipe_loss_faults"]), second)
        self.assertEqual(1, len(session._recipe_loss_faults))

        row = session.report()["distill_recipe"]
        self.assertEqual("recipe_then_builtin", str(row["loss_source"]))
        self.assertGreater(int(row["loss_steps"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
