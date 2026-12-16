"""The 22:13 box: a think that learned nothing, and a lesson that priced itself out.

Four separate failures were read out of one run (`verify_c46_20261215_221312`),
and every one of them passed every gate this side had:

* :meth:`JitSynthesisSession.start_pre_evolve` zeroed stage A-1 whenever the
  strategy was ``background_after_clip``, even when the caller had asked for the
  first picture to ship from the expert.  Every chapter therefore logged
  ``stage_a1_sec=0.0`` / ``overlapped_with_think=false``, the L2 demote had
  already emptied the card of the writer, and the 40-50 s of the think were
  thrown away: 30 s of serial stage A-2 afterwards refused on
  ``delta_cos_cond=0.7007`` against a 0.75 gate, chapter after chapter;
* the lesson key mixed structure with runtime.  One checkpoint, one trainable
  shape, five turns: a tap that arrived flat instead of as a sequence (a turn
  that reused its whole conversation cache has no new rows to hand over), a post
  tap present on some turns and absent on others, and the walk starved to
  ``step=0`` because each shape paid 355-535 s of regeneration first;
* a synthesised lesson multiplied every trainable tensor by up to 4x in its
  ``init_bridge_from_pair`` and arrived on the card at ``loss=15816392704.0``
  with ``cos_pooled=-0.94`` and ``delta_rel_mse_cond=4.12e9``
  (``server_8002.log:1147``).  The number was finite, so the guard walked all
  96 steps of it, and both pages had also read their cosine out as a python
  float -- the term was telemetry, not a teacher.

What follows pins the four answers: stage A-1 distils beside a think that is
going to draw from it, the key only asks about the maths, an init that
re-amplifies the bridge is refused on the bridge's own answer, and a page that
prices the scene out of the room is written off on its first step instead of its
ninety-sixth.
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

import torch

from test_commit31_clock_after_the_lesson_and_a_key_by_shape import HEADER
from test_jit_background_evolve import BackgroundTestCase, UNGRADUATED, bg_config
from test_jit_synthesis_session import tap, tiny_unet_loader
from test_warm_fork_and_distill_synth import (
    CHECKPOINT_NAME,
    GOOD_RECIPE,
    HOT_RECIPE,
    LOSS_HOOK,
    PLAN_HOOK,
    RECIPE_HEAD,
    StateDirCase,
    snapshot_page,
)
from xmoe_rw import distill_synth as DS
from xmoe_rw import jit_synthesis as J
from xmoe_rw.jit_synthesis import (
    RECIPE_LOSS_EXPLOSION_ABS,
    RECIPE_LOSS_EXPLOSION_RATIO,
    JitSynthesisSession,
    STRATEGY_BACKGROUND,
)

#: an answer recited instead of measured: none of it may appear in a diagnosis
ANSWERS = (
    "SDXL", "sdxl", "Illustrious", "illustrious", "waiIllustrious",
    "2048", "1280", "768", "0.00085", "0.012", "conv_out",
)

#: the 22:13 page, in miniature: a tame shape answer that walks into the scene
#: four times louder than the vessel left it
LOUD_INIT = '''

def init_bridge_from_pair(bank, train_slots, tap, target_cond, target_pooled, snapshot):
    with torch.no_grad():
        for weight in bank.trainable_parameters():
            weight.mul_(4.0)
    return {"ratio": 4.0}
'''
LOUD_INIT_RECIPE = "import torch\n" + RECIPE_HEAD + PLAN_HOOK + LOUD_INIT + LOSS_HOOK

#: a cosine read out as a python float and then used as a loss term: the value
#: arrives, the gradient does not
FLOAT_COSINE_RECIPE = GOOD_RECIPE.replace(
    "    cc = _cos(pred_cond, target_cond).mean()\n"
    "    cp = _cos(pred_pooled, target_pooled).mean()\n",
    "    cc = float(_cos(pred_cond, target_cond).mean().item())\n"
    "    cp = _cos(pred_pooled, target_pooled).mean()\n",
)

#: an "alignment" that rewrote its weights in place with no shelter around it,
#: which is the other half of the page the box cached
UNGUARDED_INPLACE = (
    "import torch\n"
    + RECIPE_HEAD
    + PLAN_HOOK
    + '''

def init_bridge_from_pair(bank, train_slots, tap, target_cond, target_pooled, snapshot):
    for weight in bank.trainable_parameters():
        weight.mul_(2.0)
    return {"ratio": 2.0}
'''
    + LOSS_HOOK
)

#: the box's own explosion, priced rather than guessed: the built-in terms of
#: this pipeline are floored relative errors around O(1), so a page that reports
#: six orders of magnitude more has left the scene it was asked to describe
LOUD_LOSS_RECIPE = GOOD_RECIPE.replace(
    '    return {"loss": loss, "cos_cond": cc, "cos_pooled": cp}',
    '    return {"loss": loss + 250000.0, "cos_cond": cc, "cos_pooled": cp}',
)

PROMPT = "a red fox at dusk"
BOOTSTRAP = ["snow on a tin roof", "a lighthouse in the rain"]


def verdict_of(checks: List[Dict[str, Any]], name: str) -> Dict[str, Any]:
    """One named gate out of a child's verdict, or an empty row."""
    for row in checks:
        if str(row.get("name") or "") == name:
            return dict(row)
    return {}


class StageA1BesideTheThinkTest(BackgroundTestCase):
    """The window in front of a think is not empty when the draw uses it."""

    def wait_until(self, predicate: Any, *, what: str, timeout: float = 90.0) -> None:
        stop = time.time() + float(timeout)
        while time.time() < stop:
            if predicate():
                return
            time.sleep(0.02)
        self.fail(f"timed out waiting for {what}")

    def test_an_early_expert_draw_distils_while_the_vessel_is_writing(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(
            bg_config(tmp, apply_from_first=True), unet_loader=tiny_unet_loader
        )
        pre = session.start_pre_evolve(tap(16), PROMPT, bootstrap_prompts=BOOTSTRAP)
        self.assertEqual(str(pre["evolve_strategy"]), STRATEGY_BACKGROUND)
        self.assertTrue(bool(pre["clip_loaded"]), "the teacher still teaches the walk")
        self.assertTrue(
            any("ships from the expert" in str(note) for note in pre["notes"]),
            msg=str(pre["notes"]),
        )
        self.assertNotEqual(
            "stage A-1 asked for zero steps",
            " ".join(str(note) for note in pre["notes"]),
        )
        self.assertTrue(session.pre_running(), "A-1 must run off the calling thread")

        self.wait_until(
            lambda: int(session.report()["stage_a1_steps"]) >= 2,
            what="stage A-1 to take steps while the think is in flight",
        )
        fin = session.finish_evolve(tap(1, seed=9), PROMPT, "blurry")
        self.assertEqual("finished", fin["state"])
        # the two numbers the chapter loop reads back as "the distill really ran
        # beside the writing": neither of them was ever nonzero in the 22:13 run
        self.assertGreaterEqual(int(fin["stage_a1_steps"]), 2, msg=str(fin["notes"]))
        self.assertGreater(float(fin["stage_a1_sec"]), 0.0)
        self.assertGreater(float(fin["think_window_sec"]), 0.0)
        self.assertIs(bool(fin["overlapped_with_think"]), True)
        self.assertEqual(
            int(fin["stage_a1_steps"]), int(fin["guard_stage_a1"]["accepted"])
        )
        self.assertEqual("", fin["stage_a1_error"], msg=str(fin["notes"]))

    def test_a_teacher_draw_keeps_the_window_empty_exactly_as_before(self) -> None:
        """Backward compatibility: draw one on the teacher still trains nothing."""
        tmp = self.state_dir()
        session = JitSynthesisSession(bg_config(tmp), unet_loader=tiny_unet_loader)
        pre = session.start_pre_evolve(tap(16), PROMPT, bootstrap_prompts=BOOTSTRAP)
        self.assertEqual(0, int(pre["stage_a1_steps"]))
        self.assertEqual("pre_done", pre["state"])
        self.assertFalse(bool(pre["overlapped_with_think"]))
        self.assertTrue(
            any("stage A-1 asked for zero steps" in str(note) for note in pre["notes"]),
            msg=str(pre["notes"]),
        )
        self.assertTrue(
            any("ships on the teacher" in str(note) for note in pre["notes"]),
            msg=str(pre["notes"]),
        )


class StructuralKeyTest(StateDirCase):
    """One checkpoint, one maths: five turns must not ask five questions."""

    def page(self, h_pre: Any, h_post: Any) -> Dict[str, Any]:
        gen = torch.Generator().manual_seed(5)
        return DS.build_distill_snapshot(
            bank=None,
            warm_experts=[],
            h_pre=h_pre,
            h_post=h_post,
            target_cond=torch.randn(1, 77, 2048, generator=gen) * 25.0,
            target_pooled=torch.randn(1, 1280, generator=gen) * 3.0,
            checkpoint=CHECKPOINT_NAME,
            header_summary=dict(HEADER),
        )

    def test_a_cache_hit_row_and_a_sequence_ask_the_same_lesson(self) -> None:
        sequence = self.page(
            torch.randn(1, 102, 2560, generator=torch.Generator().manual_seed(1)) * 1.1,
            torch.randn(1, 102, 2560, generator=torch.Generator().manual_seed(2)) * 20.0,
        )
        # what a turn that reused its whole conversation cache hands over: one
        # flat row, and no post tap at all
        flat = self.page(
            torch.randn(2560, generator=torch.Generator().manual_seed(3)) * 1.1,
            None,
        )
        self.assertEqual(
            DS.recipe_fingerprint(sequence),
            DS.recipe_fingerprint(flat),
            msg="a tap shape is not a different piece of maths",
        )
        structure = DS._structure_of(sequence)
        for runtime_only in ("h_pre_frame", "h_post_frame", "training_telemetry"):
            self.assertNotIn(runtime_only, structure)

    def test_the_amplitude_of_one_tap_is_still_not_a_question(self) -> None:
        quiet = self.page(torch.randn(1, 90, 2560, generator=torch.Generator().manual_seed(4)),
                          torch.randn(1, 90, 2560, generator=torch.Generator().manual_seed(4)))
        loud = self.page(torch.randn(1, 90, 2560, generator=torch.Generator().manual_seed(4)) * 9.0,
                         None)
        self.assertEqual(DS.recipe_fingerprint(quiet), DS.recipe_fingerprint(loud))

    def test_the_key_still_moves_for_the_maths_it_has_to_answer_for(self) -> None:
        base = self.page(
            torch.randn(1, 102, 2560, generator=torch.Generator().manual_seed(6)) * 1.1, None
        )
        other_width = self.page(
            torch.randn(1, 102, 1024, generator=torch.Generator().manual_seed(6)) * 1.1, None
        )
        self.assertNotEqual(
            DS.recipe_fingerprint(base), DS.recipe_fingerprint(other_width),
            msg="a different hidden width is a different lesson",
        )
        gen = torch.Generator().manual_seed(6)
        wider_target = DS.build_distill_snapshot(
            bank=None, warm_experts=[],
            h_pre=torch.randn(1, 102, 2560, generator=gen) * 1.1,
            h_post=None,
            target_cond=torch.randn(1, 77, 1536, generator=gen) * 25.0,
            target_pooled=torch.randn(1, 1280, generator=gen) * 3.0,
            checkpoint=CHECKPOINT_NAME, header_summary=dict(HEADER),
        )
        self.assertNotEqual(
            DS.recipe_fingerprint(base), DS.recipe_fingerprint(wider_target)
        )


class LessonWallBudgetTest(StateDirCase):
    """A lesson that will not verify may cost repairs, never the walk."""

    def test_the_wall_ceiling_cuts_the_repairs_and_not_the_first_draft(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c61-budget-")
        page = snapshot_page()
        calls = {"n": 0}

        def slow_but_wrong(messages: Any) -> str:
            calls["n"] += 1
            time.sleep(0.3)
            return HOT_RECIPE  # a rate the sandbox will not accept

        started = time.perf_counter()
        answer = DS.solve_recipe(
            page,
            tmp,
            mode=DS.MODE_AUTO,
            llm_fn=slow_but_wrong,
            max_repair_rounds=6,
            wall_budget_s=0.5,
        )
        row = answer["row"]
        self.assertIsNone(answer["handle"])
        self.assertEqual(DS.SOURCE_BUILTIN, str(row["source"]))
        self.assertLess(int(calls["n"]), 7, msg=f"the ceiling never fired: {calls}")
        self.assertEqual("budget", str(row["attempts"][-1]["stage"]), msg=str(row["attempts"]))
        self.assertTrue(list(row["notes"]), msg="the ceiling left no trace")
        # round one always starts: it is the only attempt that can produce a
        # lesson at all, which is what turned 535 s back into a draft plus a walk
        self.assertEqual(1, int(calls["n"]))
        self.assertLess(time.perf_counter() - started, 30.0)

    def test_no_ceiling_means_the_old_unbounded_wait(self) -> None:
        """``wall_budget_s = 0`` keeps every round, exactly as before this gate."""
        tmp = self.state_dir(prefix="xmoe-c61-nowait-")
        page = snapshot_page()
        calls = {"n": 0}

        def slow_but_wrong(messages: Any) -> str:
            calls["n"] += 1
            time.sleep(0.3)
            return HOT_RECIPE  # a rate the sandbox will not accept

        answer = DS.solve_recipe(
            page,
            tmp,
            mode=DS.MODE_AUTO,
            llm_fn=slow_but_wrong,
            max_repair_rounds=1,
            wall_budget_s=0.0,
        )
        row = answer["row"]
        self.assertEqual(DS.SOURCE_BUILTIN, str(row["source"]))
        # draft plus its one repair: the ceiling asked for neither, so both ran
        self.assertEqual(2, int(calls["n"]), msg=str(row["attempts"]))
        self.assertEqual([], [a for a in row["attempts"] if a["stage"] == "budget"],
                         msg=str(row["attempts"]))


class LessonQuarantineTest(StateDirCase):
    """A page a walk wrote off must not come back on the next turn."""

    def test_a_sealed_page_is_skipped_without_paying_the_model(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c61-seal-")
        page = snapshot_page()
        fingerprint = DS.recipe_fingerprint(page)
        DS.commit_recipe(tmp, fingerprint, GOOD_RECIPE, checkpoint_name=CHECKPOINT_NAME)
        DS.quarantine_recipe(tmp, fingerprint, "measured on the card, priced nowhere")

        def loud(messages: Any) -> str:
            raise AssertionError("a sealed page must not be re-synthesised")

        # the cache is lint-clean and passes its probe: only the marker knows
        answer = DS.solve_recipe(page, tmp, mode=DS.MODE_AUTO, llm_fn=loud)
        row = answer["row"]
        self.assertIsNone(answer["handle"])
        self.assertEqual(DS.SOURCE_BUILTIN, str(row["source"]))
        self.assertEqual(0, int(row["llm_calls"]))
        self.assertEqual(fingerprint, str(dict(row.get("quarantined") or {}).get("fingerprint")))

        # a re-diagnosis is the only thing that lifts it
        second = DS.solve_recipe(
            page, tmp, mode=DS.MODE_AUTO, llm_fn=lambda m: GOOD_RECIPE, ignore_cache=True
        )
        self.assertEqual(DS.SOURCE_SYNTHESIZED, str(second["row"]["source"]))
        self.assertEqual(
            {},
            DS.read_quarantine(tmp, fingerprint),
            msg="a re-diagnosis left the write-off in place",
        )

    def test_a_sealed_page_under_require_still_asks(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c61-sealreq-")
        page = snapshot_page()
        fingerprint = DS.recipe_fingerprint(page)
        DS.commit_recipe(tmp, fingerprint, GOOD_RECIPE, checkpoint_name=CHECKPOINT_NAME)
        DS.quarantine_recipe(tmp, fingerprint, "measured on the card, priced nowhere")

        answer = DS.solve_recipe(
            page, tmp, mode=DS.MODE_REQUIRE, llm_fn=lambda m: GOOD_RECIPE
        )
        self.assertEqual(DS.SOURCE_SYNTHESIZED, str(answer["row"]["source"]))
        self.assertEqual(1, int(answer["row"]["llm_calls"]))


class InitAmplificationGateTest(StateDirCase):
    """Weights are the wrong thing to grade an init on; the answer is right."""

    def gate(self, code: str) -> Dict[str, Any]:
        return verdict_of(DS.run_recipe_isolated_checks(code, snapshot_page(), timeout=180)[
            "checks"
        ], "init_bridge_scale")

    def test_an_init_that_re_amplifies_the_bridge_is_refused(self) -> None:
        row = self.gate(LOUD_INIT_RECIPE)
        self.assertTrue(row, msg="the gate never ran")
        self.assertFalse(bool(row["ok"]), msg=str(row))
        detail = str(row.get("detail") or "")
        self.assertIn("output RMS", detail)
        self.assertIn(format(float(DS.MAX_INIT_RMS_GAIN), ".6g"), detail)
        for answer in ANSWERS:
            self.assertNotIn(answer, detail, msg=f"{answer!r} leaked into the diagnosis")

    def test_an_alignment_that_leaves_the_answer_alone_passes(self) -> None:
        row = self.gate(GOOD_RECIPE)
        self.assertTrue(row, msg="the gate never ran")
        self.assertTrue(bool(row["ok"]), msg=str(row))


class GradientCutLintTest(StateDirCase):
    """A loss term that arrived as a python float taught nothing."""

    def test_a_cosine_read_out_as_a_float_is_refused(self) -> None:
        verdict = DS.lint_recipe(FLOAT_COSINE_RECIPE)
        self.assertFalse(bool(verdict["ok"]), msg="the detached cosine passed")
        self.assertTrue(
            any("no gradient" in str(item) for item in verdict["errors"]),
            msg=str(verdict["errors"]),
        )

    def test_the_same_lesson_with_the_similarity_left_a_tensor_passes(self) -> None:
        verdict = DS.lint_recipe(GOOD_RECIPE)
        self.assertTrue(bool(verdict["ok"]), msg=str(verdict["errors"]))

    def test_telemetry_may_still_be_read_out_as_a_number(self) -> None:
        """Only a term the loss adds is a teacher; a reported cosine is a reading."""
        telemetry_only = GOOD_RECIPE.replace(
            '    return {"loss": loss, "cos_cond": cc, "cos_pooled": cp}',
            '    return {\n'
            '        "loss": loss,\n'
            '        "cos_cond": float(cc.detach().item()),\n'
            '        "cos_pooled": float(cp.detach().item()),\n'
            '    }',
        )
        verdict = DS.lint_recipe(telemetry_only)
        self.assertTrue(bool(verdict["ok"]), msg=str(verdict["errors"]))

    def test_an_in_place_init_with_no_shelter_is_refused(self) -> None:
        verdict = DS.lint_recipe(UNGUARDED_INPLACE)
        self.assertFalse(bool(verdict["ok"]), msg="an unguarded mul_ passed")
        self.assertTrue(
            any("torch.no_grad()" in str(item) for item in verdict["errors"]),
            msg=str(verdict["errors"]),
        )


class LossExplosionTripwireTest(BackgroundTestCase):
    """A page that prices the scene out retires on its first step, not its 96th."""

    @staticmethod
    def hand_in(session: JitSynthesisSession, code: str, fingerprint: str) -> Any:
        """A graded-looking lesson put in front of the learner by hand."""
        target = Path(str(session.state_dir)) / DS.RECIPE_FILE
        target.write_text(code, encoding="utf-8")
        handle = DS.RecipeHandle(DS.load_recipe_module(target), {"source": "handed in"})
        session._recipe_row = {
            "source": "handed in",
            "used": True,
            "fingerprint": fingerprint,
        }
        session.resolve_recipe_pair = lambda **kw: (handle, {})  # type: ignore[method-assign]
        return handle

    def learner(self, **kw: Any) -> JitSynthesisSession:
        tmp = self.state_dir()
        room: Dict[str, Any] = {"bg_evolve_max_steps": 64, "bg_evolve_budget_s": 120.0}
        room.update(kw)
        return JitSynthesisSession(bg_config(tmp, **room), unet_loader=tiny_unet_loader)

    def test_a_page_priced_out_is_dropped_quarantined_and_replaced(self) -> None:
        session = self.learner(distill_mode="auto")
        fingerprint = DS.recipe_fingerprint(snapshot_page())
        handle = self.hand_in(session, LOUD_LOSS_RECIPE, fingerprint)
        self.draw_one(session)

        status = session.start_background_evolve(threaded=False)
        self.assertNotEqual("error", str(status.get("state")), msg=str(status))

        curve = list(session.loss_curve)
        exploded = [
            entry for entry in curve if str(entry.get("refused") or "") == "loss_explosion"
        ]
        self.assertTrue(exploded, msg=f"the tripwire never fired: {curve[:8]}")
        self.assertEqual(
            1,
            len(exploded),
            msg="the page kept being priced after it was written off: "
                + str([entry.get("step") for entry in exploded]),
        )
        first = exploded[0]
        self.assertAlmostEqual(RECIPE_LOSS_EXPLOSION_ABS, float(first["refuse_above"]), places=6)
        self.assertGreater(float(first["loss"]), float(first["refuse_above"]))
        self.assertIs(handle, session._lesson_dropped)
        # the built-in maths carries the rest of the walk, which is the whole
        # point: the 22:13 chapter spent 96 steps on the page and logged step=0
        later = [entry for entry in curve if int(entry.get("step") or 0) > int(first["step"])]
        self.assertTrue(
            any(str(entry.get("refused") or "") == "" for entry in later),
            msg=f"nothing carried the walk: {curve[:12]}",
        )
        self.assertLess(int(first["step"]), 8)

        ledger = dict(session._recipe_row)
        fallback = dict(ledger.get("loss_explosion_fallback") or {})
        self.assertTrue(fallback, msg=f"no fallback was written: {ledger}")
        self.assertIn("self-written loss", str(fallback.get("reason")))
        self.assertEqual(RECIPE_LOSS_EXPLOSION_ABS, float(fallback.get("abs_ceiling") or 0.0))
        self.assertEqual(
            RECIPE_LOSS_EXPLOSION_RATIO, float(fallback.get("ratio_ceiling") or 0.0)
        )
        self.assertEqual(0, int(fallback.get("accepted_before_fallback", -1)))
        # the lesson was consulted on the step the guard priced out and on no
        # step after it, so the ledger says what happened in order: the page was
        # read, the built-in maths taught everything that moved the weights.
        # ``loss_steps`` counts consultations (one per clone in the window), so
        # it is pinned to the one step it can come from rather than a magic few.
        self.assertEqual("recipe_then_builtin", str(ledger.get("loss_source")))
        self.assertGreaterEqual(int(ledger.get("loss_steps") or 0), 1)
        self.assertEqual(int(first["step"]), int(fallback.get("refused_above_step")))
        self.assertTrue(list(ledger.get("loss_faults") or []))

        sealed = DS.read_quarantine(Path(str(session.state_dir)), fingerprint)
        self.assertIn("self-written loss", str(sealed.get("reason")))
        self.assertEqual(fingerprint, str(sealed.get("fingerprint")))
        self.assertEqual(fingerprint, str(dict(ledger.get("quarantined") or {}).get("fingerprint")))

        notes = " ".join(str(note) for note in session.report()["notes"])
        self.assertIn("set the self-written lesson aside", notes)
        for answer in ANSWERS:
            self.assertNotIn(answer, json.dumps(fallback))

    def test_require_holds_its_page_and_writes_nothing_off(self) -> None:
        tmp_holder: Dict[str, Any] = {}
        session = self.learner(distill_mode="require", **UNGRADUATED,
                               bg_evolve_max_steps=24)
        tmp_holder["dir"] = Path(str(session.state_dir))
        fingerprint = DS.recipe_fingerprint(snapshot_page())
        self.hand_in(session, LOUD_LOSS_RECIPE, fingerprint)
        self.draw_one(session)

        status = session.start_background_evolve(threaded=False)
        curve = list(session.loss_curve)
        self.assertTrue(curve, msg=str(status))
        self.assertTrue(
            all(str(entry.get("refused") or "") == "loss_explosion" for entry in curve),
            msg=f"a require walk was carried by something: {curve[:8]}",
        )
        self.assertIsNone(session._lesson_dropped, msg="require quietly dropped its page")
        self.assertNotIn("loss_explosion_fallback", dict(session._recipe_row))
        self.assertEqual({}, DS.read_quarantine(tmp_holder["dir"], fingerprint))
        notes = " ".join(str(note) for note in session.report()["notes"])
        self.assertIn("priced a require step out", notes)
        self.assertNotIn("set the self-written lesson aside", notes)

    def test_a_lesson_inside_its_own_scale_is_never_touched(self) -> None:
        session = self.learner(distill_mode="auto")
        self.hand_in(session, GOOD_RECIPE, DS.recipe_fingerprint(snapshot_page()))
        self.draw_one(session)

        status = session.start_background_evolve(threaded=False)
        self.assertNotEqual("error", str(status.get("state")), msg=str(status))
        self.assertIsNone(session._lesson_dropped)
        self.assertNotIn("loss_explosion_fallback", dict(session._recipe_row))
        self.assertGreater(int(status.get("recipe_loss_steps") or 0), 0,
                           msg="the page was never used at all")
        self.assertTrue(
            all(str(entry.get("refused") or "") != "loss_explosion"
                for entry in session.loss_curve)
        )


if __name__ == "__main__":
    unittest.main()
