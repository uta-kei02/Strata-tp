"""Let the decoder be handed bigger latents, and let the key forget the prompt.

Three things the real 8002 box caught after Commit 33, none of which any gate on
this side could see coming:

* :func:`xmoe_rw.adapter_synth.run_isolated_checks` graded a normaliser for shape
  and finiteness but never for *direction*.  The 125B wrote
  ``latents * scaling_factor``, every check stayed green, the UNet drew a perfect
  picture and the decoder turned it into a flat grey field -- a factor below one
  walks latents *out* of scaled space, so the answer has to come back larger.  The
  child now measures the size of the answer, at the factor the file declared and
  again at a factor no model has ever been told;
* a self-written lesson plans from its snapshot, and
  :meth:`xmoe_rw.distill_synth.RecipeHandle.plan` used to be asked from inside the
  optimiser setup with no page in hand.  A lesson that reached for
  ``snapshot["self_expert"]["trainable"]["groups"]`` -- exactly what the contract
  invites -- raised ``KeyError('self_expert')`` and a whole maturation pass died
  at step zero in 1.2 ms.  A handle now keeps the page its lesson was graded
  against, and outside ``require`` a plan that cannot plan costs only the rate it
  was arguing for;
* the lesson key carried the token length of ``h_pre``.  Turn 1 routed 102 tokens,
  turn 2 routed 92, the model and the bridge were identical, and the box paid for
  another regeneration of the same maths.  A shape answer is now keyed by the axis
  it writes maths against -- width and rank -- never by how much prompt arrived.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_adapter_synth import GOOD, ScriptedLlm, tiny_checkpoint
from test_commit29_llm_patience_and_compact_lessons import real_shaped_bank
from test_commit31_clock_after_the_lesson_and_a_key_by_shape import HEADER
from test_jit_background_evolve import BackgroundTestCase, UNGRADUATED, bg_config
from test_jit_synthesis_session import config as session_config
from test_jit_synthesis_session import tiny_unet_loader
from test_warm_fork_and_distill_synth import (
    CHECKPOINT_NAME,
    INIT_HOOK,
    LOSS_HOOK,
    RECIPE_HEAD,
    StateDirCase,
)
from xmoe_rw import adapter_synth as A
from xmoe_rw import distill_synth as DS
from xmoe_rw import jit_synthesis as J
from xmoe_rw import reading_guide as G

#: copied from Commit 33: anything that would hand the model an answer it was
#: meant to read out of the portrait itself
ANSWERS = (
    "0.00085", "0.012", "0.99915", "0.00466", "0.13025", "scaled_linear",
    "SDXL", "sdxl", "Illustrious", "illustrious", "2048", "1280", "768",
    "conv_out",
)

#: the answer the real box wrote: right shape, right finiteness, wrong direction
SHRUNK = GOOD.replace("return latents / scaling_factor", "return latents * scaling_factor")

#: the clause the operator asked for, verbatim
UNS_SCALE = (
    "normalize_latent_for_vae must unscale (divide by scaling_factor when "
    "0 < scaling_factor < 1), not multiply"
)

NO_HOLD: Dict[str, Any] = {
    "outcome": "no_llm_endpoint", "waited_ms": 0.0, "states": [], "max_s": 0.0, "reason": "",
}

#: a lesson that plans from its page the way the contract invites it to
GROUPS_PLAN = '''

def plan_partial_opt(snapshot):
    groups = snapshot["self_expert"]["trainable"]["groups"]
    surface = sorted(groups)[0]
    return {
        "learning_rate": 3.0e-4,
        "max_grad_norm": 1.0,
        "weight_decay": 0.0,
        "lr_scale": {surface: 1.0},
    }
'''
GROUPS_RECIPE = RECIPE_HEAD + GROUPS_PLAN + INIT_HOOK + LOSS_HOOK


def page_for(tokens: int) -> Dict[str, Any]:
    """The two-sided page with one free variable: how long the prompt was."""
    gen = torch.Generator().manual_seed(5)
    return DS.build_distill_snapshot(
        bank=real_shaped_bank(),
        warm_experts=[],
        h_pre=torch.randn(1, tokens, 2560, generator=gen) * 1.1,
        h_post=torch.randn(1, tokens, 2560, generator=gen) * 20.0,
        target_cond=torch.randn(1, 77, 2048, generator=gen) * 25.0,
        target_pooled=torch.randn(1, 1280, generator=gen) * 3.0,
        checkpoint=CHECKPOINT_NAME,
        header_summary=dict(HEADER),
    )


def blind_handle(page: Dict[str, Any]) -> Any:
    """A verified-looking lesson whose plan raises the fault the box reported."""

    def plan_partial_opt(snapshot: Any) -> Dict[str, Any]:
        raise KeyError("self_expert")

    return DS.RecipeHandle(
        {
            "plan_partial_opt": plan_partial_opt,
            "init_bridge_from_pair": lambda bank, slots, tap, cond, pooled, snapshot: {},
            "diagnose_progress": lambda history, snapshot: {"status": "ok", "reason": "scripted"},
        },
        {"used": True, "source": "synthesized", "fingerprint": "scripted"},
        page,
    )


class UnscaleDirectionTest(StateDirCase):
    """A normaliser is graded for the size of its answer, not only its shape."""

    def file(self, name: str, code: str) -> Path:
        tmp = self.state_dir(prefix="xmoe-c34-file-")
        path = tmp / name
        path.write_text(code, encoding="utf-8")
        return path

    def portrait(self, name: str = "unscale.safetensors") -> Dict[str, Any]:
        tmp = self.state_dir(prefix="xmoe-c34-portrait-")
        return dict(A.inspect_checkpoint_summary(tiny_checkpoint(tmp, name=name)))

    @staticmethod
    def complaints(*args: Any, **kwargs: Any) -> str:
        return " | ".join(str(item) for item in A.normalize_latent_direction_problems(*args, **kwargs))

    def test_the_grader_reads_the_direction_of_the_walk(self) -> None:
        self.assertIn(UNS_SCALE, A.NORMALIZE_DIRECTION_NOTE)
        # multiplied down: the decoder is handed a smaller picture than it got
        self.assertIn(UNS_SCALE, self.complaints(0.13, 1.0, 0.13))
        # divided up: the answer is larger, which is what the decoder waits for
        self.assertEqual([], A.normalize_latent_direction_problems(0.13, 1.0, 7.69))
        # an untouched copy ignores a factor the file itself declared
        self.assertIn(UNS_SCALE, self.complaints(0.13, 1.0, 1.0))
        self.assertEqual([], A.normalize_latent_direction_problems(
            0.13, 1.0, 1.0, strict=False))
        # a factor of one, a flat input and a non-number are nobody's business
        self.assertEqual([], A.normalize_latent_direction_problems(1.0, 1.0, 1.0))
        self.assertEqual([], A.normalize_latent_direction_problems(0.13, 0.0, 1.0))
        self.assertEqual([], A.normalize_latent_direction_problems("x", 1.0, 0.0))
        self.assertEqual([], A.normalize_latent_direction_problems(0.13, 1.0, float("nan")))

    def test_the_child_refuses_a_multiplied_latent(self) -> None:
        summary = self.portrait()
        verdict = A.run_isolated_checks(SHRUNK, header_summary=summary)
        self.assertFalse(bool(verdict["ok"]), msg=str(verdict.get("checks")))
        rows = {str(item.get("name")): item for item in list(verdict.get("checks") or [])}
        self.assertIn("normalize_direction", rows, msg=str(sorted(rows)))
        self.assertFalse(bool(rows["normalize_direction"]["ok"]),
                         msg=str(rows["normalize_direction"]))
        detail = str(rows["normalize_direction"].get("detail") or "")
        self.assertIn(UNS_SCALE, detail, msg=str(rows["normalize_direction"]))
        for answer in ANSWERS:
            self.assertNotIn(answer, detail, msg="the repair may not name the answer")
        # the shapes themselves all stayed honest: this is a direction-only catch
        self.assertTrue(bool(rows["normalize_latents"]["ok"]),
                        msg="shape and finiteness never saw the grey field")

        clean = A.run_isolated_checks(GOOD, header_summary=summary)
        self.assertTrue(bool(clean["ok"]), msg=str(clean.get("checks")))

    def test_a_cached_multiplier_loses_its_cache(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c34-cache-")
        ckpt = tiny_checkpoint(tmp, name="unscale-cache.safetensors")
        state = tmp / "state"
        summary = dict(A.inspect_checkpoint_summary(ckpt))
        fingerprint = str(summary["fingerprint"])

        A.commit_adapter(state, fingerprint, SHRUNK, checkpoint_name="unscale-cache")
        cached = A.read_cached_adapter(state, fingerprint)
        self.assertTrue(bool(cached["ok"]), "the file still lints and matches the portrait")
        complaint = A.cached_normalize_complaint(cached["path"], summary)
        self.assertIn(UNS_SCALE, complaint, msg=complaint)
        self.assertEqual("", A.cached_normalize_complaint(self.file("good.py", GOOD), summary),
                         msg="an honest walk keeps its cache")

        answer = A.solve_adapter(ckpt, state, mode=A.MODE_AUTO, llm_fn=ScriptedLlm([GOOD]))
        row = answer["row"]
        self.assertTrue(bool(row["used"]), msg=str(row))
        self.assertEqual(A.SOURCE_SYNTHESIZED, str(row["source"]), msg=str(row))
        joined = " ".join(str(item) for item in row["attempts"][0]["errors"])
        self.assertIn("unscale gate", joined, msg=str(row["attempts"]))
        for answer_token in ANSWERS:
            self.assertNotIn(answer_token, joined, msg="the repair must name no answer")
        # and the rewritten file is free from here on: no LLM on the next turn
        again = A.solve_adapter(ckpt, state, mode=A.MODE_AUTO, llm_fn=ScriptedLlm([]))
        self.assertEqual(A.SOURCE_CACHE, str(again["row"]["source"]), msg=str(again["row"]))


class PlanCarriesItsPageTest(BackgroundTestCase):
    """The lesson is asked for its plan from the page it was written against."""

    def test_a_lesson_that_reads_its_groups_reaches_the_steps(self) -> None:
        tmp = self.state_dir()
        calls = {"n": 0}

        def llm(messages: Any) -> str:
            calls["n"] += 1
            return GROUPS_RECIPE

        cfg = session_config(
            tmp,
            evolve_strategy="background_after_clip",
            bg_evolve_max_steps=8,
            bg_evolve_budget_s=120.0,
            distill_mode="auto",
            **UNGRADUATED,
        )
        session = J.JitSynthesisSession(cfg, unet_loader=tiny_unet_loader, distill_llm_fn=llm)
        self.draw_one(session)

        status = session.start_background_evolve(threaded=False)
        self.assertNotEqual("error", str(status.get("state")), msg=str(status))
        self.assertGreater(int(status["steps"]), 0,
                           msg="a lesson that reads its page must reach the maths")
        self.assertEqual(1, int(calls["n"]))
        self.assertNotIn("plan_fallback", dict(session._recipe_row or {}),
                         msg="the plan was readable, so nothing was stepped aside")
        row = session.report()["distill_recipe"]
        self.assertTrue(bool(row["used"]), msg=str(row))
        self.assertEqual(1, int(row["llm_calls"]))

    def learner(self, tmp: Path, mode: str) -> J.JitSynthesisSession:
        cfg = bg_config(tmp, bg_evolve_max_steps=16, distill_mode=mode, **UNGRADUATED)
        return J.JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)

    def drive(self, session: J.JitSynthesisSession, handle: Any) -> Dict[str, Any]:
        page = session._distill_snapshot()

        def lesson(*, ignore_cache: bool = False, telemetry: Any = None) -> Any:
            session._recipe_row = {"source": "cache", "used": True}
            return handle, page

        with mock.patch.object(session, "_wait_for_l2_active", return_value=dict(NO_HOLD)), \
                mock.patch.object(session, "resolve_recipe_pair", side_effect=lesson):
            return session.start_background_evolve(threaded=False)

    def test_auto_keeps_learning_when_the_plan_cannot_plan(self) -> None:
        tmp = self.state_dir()
        session = self.learner(tmp, "auto")
        self.draw_one(session)
        status = self.drive(session, blind_handle(session._distill_snapshot()))

        self.assertNotEqual("error", str(status.get("state")), msg=str(status))
        self.assertGreater(int(status["steps"]), 0, msg=str(status))
        row = session.report()["distill_recipe"]
        fallback = dict(row.get("plan_fallback") or {})
        self.assertIn("KeyError", str(fallback.get("reason") or ""), msg=str(row))
        self.assertAlmostEqual(float(session._bg_learn_rate()),
                               float(fallback.get("rate") or 0.0), places=9,
                               msg="the built-in ceiling carried the pass")
        clip = float(fallback.get("max_grad_norm") or 0.0)
        self.assertAlmostEqual(
            float(session._bg_grad_clip(session.bank.trainable_parameters(session.train_keys))),
            clip, places=9,
            msg="the ceiling that carried the pass is the bridge's own budget")
        self.assertGreaterEqual(clip, float(session.config.max_grad_norm),
                                msg="a full bridge is never clipped tighter than it asked")
        notes = [str(item) for item in session.report()["notes"]]
        self.assertTrue(any("built-in rate" in item for item in notes), msg=str(notes))

    def test_require_still_refuses_a_plan_that_cannot_plan(self) -> None:
        tmp = self.state_dir()
        session = self.learner(tmp, "require")
        self.draw_one(session)
        status = self.drive(session, blind_handle(session._distill_snapshot()))
        self.assertEqual("error", str(status.get("state")), msg=str(status))
        self.assertIn("KeyError", str(status.get("reason") or ""), msg=str(status))
        self.assertEqual(0, int(status["steps"]))

    def test_a_handle_remembers_the_page_its_lesson_was_written_for(self) -> None:
        page = page_for(102)

        def reads_groups(snapshot: Any) -> Dict[str, Any]:
            names = sorted(snapshot["self_expert"]["trainable"]["groups"])
            return {"learning_rate": 2.0e-3, "lr_scale": {names[0]: 1.0}}

        handle = DS.RecipeHandle({"plan_partial_opt": reads_groups}, {"used": True}, page)
        plan = handle.plan()
        self.assertAlmostEqual(2.0e-3, float(plan["learning_rate"]), places=9,
                               msg="the graded page is the only page an answer fits")
        self.assertEqual(1, len(dict(plan.get("lr_scale") or {})))
        legacy = DS.RecipeHandle({"plan_partial_opt": lambda snapshot: {"learning_rate": 1.0e-3}},
                                 {"used": True})
        self.assertAlmostEqual(1.0e-3, float(legacy.plan()["learning_rate"]), places=9,
                               msg="a two-argument handle still works exactly as before")


class LengthBlindKeyTest(StateDirCase):
    """A shape answer does not care how many tokens turned up."""

    def test_the_key_holds_the_width_and_not_the_token_count(self) -> None:
        structure = DS._structure_of(page_for(102))
        self.assertEqual(2560, structure["h_pre_width"])
        self.assertNotIn("h_pre_frame", structure)
        self.assertNotIn("h_post_frame", structure)
        self.assertNotIn("h_pre_shape", structure)
        self.assertEqual(DS.recipe_fingerprint(page_for(102)),
                         DS.recipe_fingerprint(page_for(92)),
                         msg="102 tokens then 92 is the same maths on a new turn")

    def test_the_key_still_moves_for_a_different_model_or_bridge(self) -> None:
        first = DS.recipe_fingerprint(page_for(102))
        gen = torch.Generator().manual_seed(5)
        wider_cond = DS.build_distill_snapshot(
            bank=real_shaped_bank(), warm_experts=[],
            h_pre=torch.randn(1, 92, 2560, generator=gen) * 1.1,
            h_post=torch.randn(1, 92, 2560, generator=gen) * 20.0,
            target_cond=torch.randn(1, 77, 1536, generator=gen) * 25.0,
            target_pooled=torch.randn(1, 1280, generator=gen) * 3.0,
            checkpoint=CHECKPOINT_NAME, header_summary=dict(HEADER),
        )
        self.assertNotEqual(first, DS.recipe_fingerprint(wider_cond),
                            msg="a different target width is a different lesson")
        narrower_hidden = DS.build_distill_snapshot(
            bank=real_shaped_bank(), warm_experts=[],
            h_pre=torch.randn(1, 102, 1024, generator=gen) * 1.1,
            h_post=torch.randn(1, 102, 1024, generator=gen) * 20.0,
            target_cond=torch.randn(1, 77, 2048, generator=gen) * 25.0,
            target_pooled=torch.randn(1, 1280, generator=gen) * 3.0,
            checkpoint=CHECKPOINT_NAME, header_summary=dict(HEADER),
        )
        self.assertNotEqual(first, DS.recipe_fingerprint(narrower_hidden),
                            msg="and so is a different hidden width")

    def test_the_second_turn_reads_the_lesson_without_a_single_chat_call(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c34-key-")
        calls = {"n": 0}

        def llm(messages: Any) -> str:
            calls["n"] += 1
            return GROUPS_RECIPE

        first = DS.solve_recipe(page_for(102), tmp, mode=DS.MODE_AUTO, llm_fn=llm)
        self.assertTrue(bool(first["row"]["used"]), msg=str(first["row"]))
        self.assertEqual(DS.SOURCE_SYNTHESIZED, str(first["row"]["source"]))
        self.assertEqual(1, int(first["row"]["llm_calls"]))

        second = DS.solve_recipe(page_for(92), tmp, mode=DS.MODE_AUTO, llm_fn=llm)
        self.assertEqual(1, int(calls["n"]), msg="turn two must not pay for the vessel again")
        self.assertEqual(0, int(second["row"]["llm_calls"]), msg=str(second["row"]))
        self.assertEqual(DS.SOURCE_CACHE, str(second["row"]["source"]))
        self.assertEqual(first["row"]["fingerprint"], second["row"]["fingerprint"])
        handle = second["handle"]
        assert handle is not None
        plan = handle.plan()
        self.assertAlmostEqual(3.0e-4, float(plan["learning_rate"]), places=9,
                               msg="the cached lesson still plans from this turn's page")


class GuideMentionsTheUnscaleTest(StateDirCase):
    """The new line teaches the walk without naming a single answer."""

    def test_the_guide_tells_the_decoder_which_way_to_walk(self) -> None:
        guide = str(G.ADAPTER_READING_GUIDE)
        self.assertIn("unscaled latents", guide)
        self.assertIn("divide by a factor between zero and one", guide)
        self.assertLessEqual(len(guide), 1400,
                             msg="a guide must stay out of a small vessel's way")
        for answer in ANSWERS:
            self.assertNotIn(answer, guide, msg=f"{answer!r} leaked into the guide")
        self.assertEqual(guide, guide.encode("ascii").decode("ascii"))

    def test_the_guide_reaches_the_model_on_every_round(self) -> None:
        first = A.build_messages({"fingerprint": "abc", "n_tensors": 1})
        page = "\n".join(str(item.get("content") or "") for item in first)
        self.assertIn("unscaled latents", page)
        repair = A.build_messages({"fingerprint": "abc"}, prior_errors=["x"], round_index=1)
        self.assertIn(
            "unscaled latents",
            "\n".join(str(item.get("content") or "") for item in repair),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
