"""Bill the lesson before the learning clock starts, and key it by shape alone.

Both cases come off the real box after Commit 30, and both cost a turn the thing
it was actually there for:

* :meth:`xmoe_rw.jit_synthesis.JitSynthesisSession._background_loop` opened its
  budget clock before it asked the vessel for a lesson.  The first draft plus
  three self-repair rounds took 117 s of a 120 s ``bg_evolve_budget_s``, so the
  maturation pass stopped as ``budget`` after a single chunk -- 8 steps, about 3 s
  of maths -- and never reached ``gated_active``.  Solving is now banked on its
  own clock: the hold for the L2 banks, the chat call, the isolated grading and
  the one-shot re-diagnosis all land in ``recipe_sec``, while ``elapsed_sec``
  reports only the steps;
* the recipe cache key carried the *ids* of the fired host experts.  The router
  re-picks its top K every turn, so turn 2 missing one host by name -- ``L12/E88``
  becoming ``L0/E311`` -- threw a verified 145-line lesson out of the cache and
  paid for a whole regeneration of the identical maths.  The key now keeps how
  many hosts a lesson was written beside, never which ones.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_commit29_llm_patience_and_compact_lessons import pinned_env, real_shaped_bank
from test_jit_background_evolve import BackgroundTestCase, UNGRADUATED, bg_config
from test_jit_synthesis_session import tiny_unet_loader
from test_warm_fork_and_distill_synth import (
    ADAPTER_MODE_ENV,
    CHECKPOINT_NAME,
    DISTILL_MODE_ENV,
    FORK_POLICY_ENV,
    GOOD_RECIPE,
    StateDirCase,
)
from xmoe_rw import distill_synth as DS
from xmoe_rw import jit_synthesis as J
from xmoe_rw.cold_clone_rw import ColdExpertCloneBank
from xmoe_rw.jit_synthesis import BG_CHUNK_STEPS, JitSynthesisSession
from xmoe_rw.l2_fork_pool import warm_experts_from_rows

#: the first draft plus three repair rounds, as measured on 8002
MEASURED_LESSON_S = 117.0
#: one chunk of real maths on this fixture, as the hand-driven clock sees it
CHUNK_S = 10.0
#: the budget the turn was handed -- comfortably smaller than the lesson above
BUDGET_S = 25.0
#: the hold for the banks is mocked away: this test is about the two clocks
NO_HOLD: Dict[str, Any] = {
    "outcome": "no_llm_endpoint", "waited_ms": 0.0, "states": [], "max_s": 0.0, "reason": "",
}

#: what turn 1 routed to, and what turn 2 routed to: one host, and only one, moved
TURN_A = ("L12/E88", "L7/E21", "L3/E5", "L0/E18", "L9/E40", "L11/E7", "L5/E63", "L2/E9")
TURN_B = ("L12/E88", "L7/E21", "L3/E5", "L0/E311", "L9/E40", "L11/E7", "L5/E63", "L2/E9")

HEADER: Dict[str, Any] = {
    "architecture": "sdxl",
    "fingerprint": "6f76e84a9578d8d1",
    "unet_prefix": "model.diffusion_model.",
}


class LessonClock:
    """A wall clock the test drives by hand, so a budget claim is arithmetic."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return float(self.now)

    def spend(self, seconds: float) -> None:
        self.now += float(seconds)


def cheap_lesson(status: str) -> DS.RecipeHandle:
    """A verified-looking lesson with only the hooks the learner actually calls."""
    return DS.RecipeHandle(
        {
            "plan_partial_opt": lambda snapshot: {"learning_rate": 2.0e-3},
            "init_bridge_from_pair": lambda bank, slots, tap, cond, pooled, snapshot: {},
            "diagnose_progress": lambda history, snapshot: {
                "status": status, "action": "", "reason": "scripted",
            },
        },
        {"used": True, "source": "synthesized", "fingerprint": "scripted"},
    )


class BudgetClockTest(BackgroundTestCase):
    """The maturation budget counts maths, not the price of writing the lesson."""

    def learner(self, tmp: Path, **kw: Any) -> JitSynthesisSession:
        budget = float(kw.pop("budget_s", BUDGET_S))
        cfg = bg_config(
            tmp,
            bg_evolve_max_steps=100000,
            bg_evolve_budget_s=budget,
            **UNGRADUATED,
            **kw,
        )
        return JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)

    def test_a_lesson_slower_than_the_budget_earns_every_step_it_was_given(self) -> None:
        tmp = self.state_dir()
        session = self.learner(tmp)
        self.draw_one(session)

        clock = LessonClock()
        solves: List[bool] = []

        def lesson(*, ignore_cache: bool = False, telemetry: Any = None) -> Any:
            solves.append(bool(ignore_cache))
            clock.spend(MEASURED_LESSON_S)
            session._recipe_row = {"source": "cache"}
            return None, {}

        def probe() -> Dict[str, Any]:
            clock.spend(CHUNK_S)
            return {"cos_cond": 0.10, "cos_pooled": 0.10}

        with mock.patch.object(J.time, "perf_counter", clock), \
                mock.patch.object(session, "_wait_for_l2_active",
                                  return_value=dict(NO_HOLD)), \
                mock.patch.object(session, "resolve_recipe_pair", side_effect=lesson), \
                mock.patch.object(session, "_bg_probe", side_effect=probe):
            status = session.start_background_evolve(threaded=False)

        self.assertEqual([False], solves, msg="the lesson is solved once per pass")
        self.assertEqual("budget", str(status["state"]), msg=str(status))
        self.assertEqual(
            3 * BG_CHUNK_STEPS,
            int(status["steps"]),
            f"a {MEASURED_LESSON_S:g}s lesson ate the whole {BUDGET_S:g}s budget "
            f"before the old clock started: {status!r}",
        )
        self.assertAlmostEqual(3 * CHUNK_S, float(status["elapsed_sec"]), places=4,
                               msg="elapsed_sec is the time spent learning")
        self.assertAlmostEqual(MEASURED_LESSON_S, float(status["recipe_sec"]), places=4,
                               msg="the lesson's own time is banked apart")
        self.assertAlmostEqual(MEASURED_LESSON_S,
                               float(session._recipe_row["recipe_sec"]), places=4)

    def test_a_lesson_rewritten_mid_pass_is_banked_on_the_same_separate_clock(self) -> None:
        tmp = self.state_dir()
        # Commit 38 puts a patience floor under a rewrite -- a vessel call costs
        # about 200 s, so nothing is rewritten before the walk has really run at
        # its named rate.  This pass therefore needs the budget for one more
        # chunk than the plain budget-stop case: the rewrite lands at step 32.
        session = self.learner(tmp, distill_mode="auto", budget_s=35.0)
        self.draw_one(session)

        clock = LessonClock()
        solves: List[bool] = []
        stalled, repaired = cheap_lesson("stalled"), cheap_lesson("ok")

        def lesson(*, ignore_cache: bool = False, telemetry: Any = None) -> Any:
            solves.append(bool(ignore_cache))
            clock.spend(40.0 if ignore_cache else MEASURED_LESSON_S)
            row = dict(session._recipe_row or {})
            row.setdefault("source", "cache")
            if ignore_cache:
                row["revision"] = {"source": "synthesized"}
            session._recipe_row = row
            return (repaired if ignore_cache else stalled), {}

        def probe() -> Dict[str, Any]:
            clock.spend(CHUNK_S)
            return {"cos_cond": 0.10, "cos_pooled": 0.10}

        with pinned_env(**{DISTILL_MODE_ENV: "auto", ADAPTER_MODE_ENV: "off",
                           FORK_POLICY_ENV: None}), \
                mock.patch.object(J.time, "perf_counter", clock), \
                mock.patch.object(session, "_wait_for_l2_active",
                                  return_value=dict(NO_HOLD)), \
                mock.patch.object(session, "resolve_recipe_pair", side_effect=lesson), \
                mock.patch.object(session, "_bg_probe", side_effect=probe):
            status = session.start_background_evolve(threaded=False)

        self.assertEqual([False, True], solves, "a stalled doctor is asked once, again")
        self.assertEqual(4 * BG_CHUNK_STEPS, int(status["steps"]), msg=str(status))
        self.assertAlmostEqual(4 * CHUNK_S, float(status["elapsed_sec"]), places=4)
        self.assertAlmostEqual(MEASURED_LESSON_S + 40.0, float(status["recipe_sec"]),
                               places=4, msg="both solves are banked, never spent twice")

    def test_a_cold_pass_reports_both_clocks_as_zero(self) -> None:
        session = self.learner(self.state_dir())
        self.assertEqual(0.0, float(J._blank_bg_row()["recipe_sec"]))
        status = session.bg_evolve_status()
        self.assertEqual(0.0, float(status["recipe_sec"]))
        self.assertEqual(0.0, float(status["elapsed_sec"]))


class StructureKeyTest(StateDirCase):
    """The lesson is keyed by the maths, so a router reshuffle cannot unmake it."""

    @staticmethod
    def fired(keys: Sequence[str]) -> List[Any]:
        return warm_experts_from_rows(
            [
                {
                    "slot": key,
                    "tier": "L2-L1" if index % 2 else "L2",
                    "fire_count": 3 * (index + 1),
                    "router_weight": 0.5 + 0.01 * index,
                    "score": 0.4 + 0.01 * index,
                }
                for index, key in enumerate(keys)
            ]
        )

    @staticmethod
    def page(keys: Sequence[str], *, bank: Any = None, cond_width: int = 2048,
             pooled_dim: int = 1280) -> Dict[str, Any]:
        gen = torch.Generator().manual_seed(11)
        return DS.build_distill_snapshot(
            bank=bank if bank is not None else real_shaped_bank(),
            warm_experts=StructureKeyTest.fired(keys),
            h_pre=torch.randn(1, 110, 2560, generator=gen) * 1.1,
            h_post=torch.randn(1, 1, 2560, generator=gen) * 20.0,
            target_cond=torch.randn(1, 77, cond_width, generator=gen) * 25.0,
            target_pooled=torch.randn(1, pooled_dim, generator=gen) * 3.0,
            checkpoint=CHECKPOINT_NAME,
            header_summary=dict(HEADER),
        )

    def test_one_swapped_host_leaves_the_key_alone(self) -> None:
        first, second = DS.recipe_fingerprint(self.page(TURN_A)), \
            DS.recipe_fingerprint(self.page(TURN_B))
        self.assertEqual(first, second,
                         "the router re-picks its top K every turn; the maths did not change")

        structure = DS._structure_of(self.page(TURN_B))
        self.assertEqual(8, int(structure["expert_count"]))
        blob = json.dumps(structure, sort_keys=True)
        self.assertNotIn("E311", blob, msg="a host id must not ride on the key")
        self.assertNotIn("E88", blob, msg="nor may any other host id")

    def test_the_key_still_moves_when_the_number_of_hosts_moves(self) -> None:
        full = DS.recipe_fingerprint(self.page(TURN_A))
        self.assertNotEqual(full, DS.recipe_fingerprint(self.page(TURN_A[:7])),
                            msg="a lesson written for eight surfaces is not one for seven")

    def test_the_key_still_moves_for_a_different_bridge(self) -> None:
        first = DS.recipe_fingerprint(self.page(TURN_A))
        narrower = ColdExpertCloneBank(
            tuple((index, index * 3) for index in range(8)),
            anchor_dim=32, rank=4, prompt_dim=24, n_prompt_tokens=77, pooled_dim=1280,
            n_latents=4, latent_dim=16, heads=2, seed=11,
        )
        self.assertNotEqual(first, DS.recipe_fingerprint(self.page(TURN_A, bank=narrower)),
                            msg="a wider rank is a different plan")
        halved = DS.recipe_fingerprint(self.page(TURN_A, pooled_dim=640))
        self.assertNotEqual(first, halved, msg="and a different target width is too")

    def test_the_next_turn_reads_the_cached_lesson_without_a_single_chat_call(self) -> None:
        tmp = self.state_dir()
        calls = {"n": 0}

        def llm(messages: Any) -> str:
            calls["n"] += 1
            return GOOD_RECIPE

        first = DS.solve_recipe(self.page(TURN_A), tmp, mode=DS.MODE_AUTO, llm_fn=llm)
        self.assertEqual(1, int(first["row"]["llm_calls"]), msg=str(first["row"]))
        self.assertTrue(bool(first["row"]["used"]), msg=str(first["row"]))
        self.assertEqual(DS.SOURCE_SYNTHESIZED, str(first["row"]["source"]))

        second = DS.solve_recipe(self.page(TURN_B), tmp, mode=DS.MODE_AUTO, llm_fn=llm)
        self.assertEqual(1, calls["n"], msg="turn two must not pay for the vessel again")
        self.assertEqual(0, int(second["row"]["llm_calls"]), msg=str(second["row"]))
        self.assertEqual(DS.SOURCE_CACHE, str(second["row"]["source"]))
        self.assertTrue(bool(second["row"]["used"]), msg=str(second["row"]))
        self.assertEqual(first["row"]["fingerprint"], second["row"]["fingerprint"])
