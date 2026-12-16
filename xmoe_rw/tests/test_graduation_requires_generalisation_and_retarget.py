"""The 07:20 box: eight steps of a blow-up, and three chapters of fog.

Every number that shipped those pictures was legal under the gate this side had.

* the background walk paid ``loss 0.797917 -> 48.195941`` (+5,940%) over eight
  steps and its own referee answered
  ``{"status": "diverged", "action": "rollback", "reason": "loss rising"}``, yet
  ``rolled_back`` stayed 0 and ``F00002`` was promoted to ``gated_active`` on the
  ``cos_cond`` 0.999357 it left on its own training rows; one chapter later the
  same scene, scored against a real teacher, was at ``delta_cos_cond`` 0.085305;
* the lesson asked for ``max_grad_norm`` 1.0, ``guard_background`` reported
  73.0879 and walked at 850.399, because the walk took the *larger* of the
  lesson's ceiling and its own budget floor -- and a defaulted read cannot tell
  "the lesson said 1.0" from "the lesson said nothing";
* the held-out row read ``delta_cos_cond`` 0.79707 (a pass), ``delta_cos_pooled``
  0.80283, ``delta_rel_mse_cond`` 0.29240 and ``loo_relative_error`` 7475.53, and
  only the first of those four was ever asked;
* chapters 2, 3 and 4 then drew with ``teacher_blend`` 0.0 on a bank whose cold
  hosts had moved -- seven of eight slots retargeted, an unrelated English prompt
  measuring ``nearest_sim`` 0.9265 because LLM hidden states always sit that close
  -- while ``encoder_skipped`` reported False the whole way, and the same eight
  hosts bred 37 pool records and evicted 21 of their own siblings.

Pinned here:

* a chunk that blew up is rolled back to its best edge and may never graduate,
  however flattering its in-sample cosine looks, on a real walk;
* a ceiling the lesson named is the ceiling the guard uses, and the reason a
  defaulted ceiling cannot be honoured is visible from the handle;
* every graduation bar is asked of every number that was measured -- cond,
  pooled, relative error, leave-one-out ratio -- and of the *stricter* of the
  refit and the shipped weights, never the looser;
* a closed-form solve that answers a stranger worse than silence is dropped in
  favour of the answer every scene shares, coefficients zeroed, basis kept;
* a turn whose cold slots moved keeps its teacher, survives ``force_mode``, and
  a stage A-1 that walked past its best chunk ships the best chunk;
* and re-asking for a fork that has earned nothing renews it instead of breeding
  a twin that holds a pool slot.

CPU only throughout: synthetic teachers, hand-built UNets, scripted lessons, one
torch thread and fixed seeds.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_commit31_clock_after_the_lesson_and_a_key_by_shape import NO_HOLD
from test_direct_clip_free_preserves_trained_weights import SLOTS_RENAMED, notes_of
from test_fork_swiglu_production_integration import (
    BOOTSTRAP_PROMPTS,
    PROMPT,
    SEED,
    BiasTeacher,
    DeterministicTestCase,
    turn_config,
)
from test_jit_background_evolve import BackgroundTestCase, bg_config
from test_jit_synthesis_session import config, tap, tiny_unet_loader
from test_warm_fork_and_distill_synth import neutral_env
from xmoe_rw import distill_synth as DS
from xmoe_rw import jit_synthesis as J
from xmoe_rw.fork_swiglu_bridge import (
    DEFAULT_RIDGE_LAMBDA_GRID,
    ForkSwigluCondBridge,
    loo_over_reference,
)
from xmoe_rw.jit_replay import MODE_DIRECT, MODE_EVOLVE
from xmoe_rw.jit_synthesis import (
    DEFAULT_BG_DIVERGENCE_GRAD_RATIO,
    DEFAULT_BG_DIVERGENCE_LOSS_RATIO,
    DEFAULT_CLOSED_FORM_LOO_CEILING,
    DEFAULT_DELTA_GATE_COS,
    DEFAULT_GRADUATION_POOLED_GATE,
    DEFAULT_GRADUATION_REL_MSE_GATE,
    JitSynthesisSession,
    chunk_divergence_verdict,
    graduation_quality_verdict,
    probe_supersedes,
)
from xmoe_rw.l2_fork_pool import (
    STATE_GATED_ACTIVE,
    STATE_MATURING,
    TRACK_MODALITY_GEN,
    L2ForkPool,
)
from xmoe_rw.workers.jit_image_worker import run_fork_l2

#: the 07:20 graduation row, transcribed from the log rather than invented: it
#: passes a cond-only gate and fails every other bar on the same line
SHIPPED_ROW: Dict[str, Any] = {
    "delta_cos_cond": 0.79707,
    "delta_cos_pooled": 0.80283,
    "delta_rel_mse_cond": 0.29240,
    "loo_relative_ratio": 0.107204,
}

#: what that fork was worth against a real teacher one chapter later
SHIPPED_MODEL_ROW: Dict[str, Any] = {
    "model_delta_cos_cond": 0.085305,
    "model_delta_cos_pooled": -0.165,
    "model_delta_rel_mse_cond": 61.396473,
}

#: the 07:20 chunk, exactly as ``guard_background`` reported it
SHIPPED_CHUNK: Dict[str, Any] = {
    "loss_before": 0.797917,
    "loss_now": 48.195941,
    "grad_norm_max": 850.399,
    "max_grad_norm": 73.0879,
    "diagnosis_status": "diverged",
    "diagnosis_action": "rollback",
}


def progress_rows(state_dir: Path, phase: str, event: str) -> List[Dict[str, Any]]:
    """Every progress row this state wrote for one ``phase``/``event`` pair."""
    trail = state_dir / "eval_trace.jsonl"
    rows: List[Dict[str, Any]] = []
    if not trail.exists():
        return rows
    for line in trail.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if str(row.get("phase")) == phase and str(row.get("event")) == event:
            rows.append(row)
    return rows


def state_count(report: Dict[str, Any], state: str) -> int:
    """How many forks this report holds in one lifecycle state."""
    tracks = dict((report.get("pool") or {}).get("tracks") or {})
    per_state = dict(tracks.get(TRACK_MODALITY_GEN) or {})
    return int(per_state.get(state) or 0)


def weight_fingerprint(weights: Dict[str, Any]) -> Dict[str, Tuple[int, float, float]]:
    """A comparable digest of a host-side weight snapshot.

    A trained bridge holds empty parameters too (an unused branch), and ``max()``
    has nothing to reduce over those, so the digest states the count instead.
    """
    digest: Dict[str, Tuple[int, float, float]] = {}
    for name, value in dict(weights or {}).items():
        flat = value.detach().reshape(-1)
        filled = int(flat.numel()) > 0
        digest[name] = (
            int(flat.numel()),
            float(flat.double().sum()) if filled else 0.0,
            float(flat.double().abs().max()) if filled else 0.0,
        )
    return digest


def scripted_lesson(
    plan: Dict[str, Any],
    status: str,
    action: str = "",
    reason: str = "scripted",
) -> Any:
    """A lesson with a known plan and a known referee verdict, no LLM involved.

    :meth:`xmoe_rw.distill_synth.RecipeHandle` is the same handle a synthesised
    page becomes, so the walk cannot tell this one from a cached recipe: only the
    answers are known in advance, which is what makes "the referee said diverged
    and nothing read it" a testable claim instead of a log-reading exercise.
    """
    return DS.RecipeHandle(
        {
            "plan_partial_opt": lambda snapshot: dict(plan),
            "init_bridge_from_pair": (
                lambda bank, slots, tap_, cond, pooled, snapshot: {}
            ),
            "diagnose_progress": (
                lambda history, snapshot: {
                    "status": status,
                    "action": action,
                    "reason": reason,
                }
            ),
        },
        {"used": True, "source": "handed in", "fingerprint": "c64-scripted"},
    )


class WalkCase(BackgroundTestCase):
    """One draw, one scripted lesson, one synchronous background pass."""

    def walk(
        self, lesson: Any, **cfg_kw: Any
    ) -> Tuple[Dict[str, Any], Any, Path]:
        tmp = self.state_dir()
        session = JitSynthesisSession(bg_config(tmp, **cfg_kw), unet_loader=tiny_unet_loader)
        with mock.patch.object(session, "_start_recipe_presynth", lambda: None):
            self.draw_one(session)
        with (
            neutral_env(
                **{
                    J.DISTILL_MODE_ENV: "auto",
                    J.ADAPTER_MODE_ENV: "off",
                    J.FORK_POLICY_ENV: "warm_l2_l1",
                }
            ),
            mock.patch.object(
                session, "_wait_for_l2_active", return_value=dict(NO_HOLD)
            ),
            mock.patch.object(
                session, "resolve_recipe_pair", side_effect=lambda **kw: (lesson, {})
            ),
        ):
            status = session.start_background_evolve(threaded=False)
        return status, session, tmp


class ChunkDivergenceVerdictTest(unittest.TestCase):
    """What counts as a chunk that blew up, and what does not."""

    def test_the_box_row_is_diverged_on_every_reading(self) -> None:
        verdict = chunk_divergence_verdict(**SHIPPED_CHUNK)
        self.assertTrue(bool(verdict["diverged"]))
        reason = str(verdict["reason"])
        # the referee's own word, the loss curve, and the gradient: all three were
        # on the table for this chunk and none of them was read
        self.assertIn("diagnosed", reason)
        self.assertIn("loss ran", reason)
        # the guard reported its own ceiling of 73.0879, so 850.399 is 11.6x of it
        # and stays under the 200x bar; ask the same chunk the ceiling its lesson
        # named and the third reading fires too -- which is the whole point of
        # honouring a named ceiling instead of out-voting it with a budget
        self.assertNotIn("gradient norm", reason)
        honoured = chunk_divergence_verdict(
            **dict(SHIPPED_CHUNK, max_grad_norm=1.0)
        )
        self.assertIn("gradient norm", str(honoured["reason"]))

    def test_each_reading_alone_is_enough(self) -> None:
        referee = chunk_divergence_verdict(
            loss_before=0.5,
            loss_now=0.6,
            diagnosis_status="diverged",
            diagnosis_action="",
        )
        self.assertTrue(bool(referee["diverged"]))
        self.assertIn("diagnosed", str(referee["reason"]))

        curve = chunk_divergence_verdict(loss_before=0.797917, loss_now=48.195941)
        self.assertTrue(bool(curve["diverged"]))
        self.assertIn("loss ran", str(curve["reason"]))

        # the ceiling the lesson asked for, not the one the walk invented
        gradient = chunk_divergence_verdict(
            loss_before=0.5, loss_now=0.6, grad_norm_max=850.399, max_grad_norm=1.0
        )
        self.assertTrue(bool(gradient["diverged"]))
        self.assertIn("gradient norm", str(gradient["reason"]))

    def test_a_walk_that_cost_a_little_more_is_not_diverged(self) -> None:
        # the 07:20 stage A-1 numbers: +1,170% is a bad walk, not a blow-up, and
        # the best-edge rule below is what handles it
        gentle = chunk_divergence_verdict(loss_before=0.148, loss_now=0.152)
        self.assertFalse(bool(gentle["diverged"]))
        self.assertEqual("", str(gentle["reason"]))

    def test_climbing_out_of_a_noise_floor_is_not_diverged(self) -> None:
        leaving = chunk_divergence_verdict(loss_before=1e-6, loss_now=3e-6, loss_ratio=2.0)
        self.assertFalse(bool(leaving["diverged"]))

    def test_nothing_measured_objects_to_nothing(self) -> None:
        blind = chunk_divergence_verdict()
        self.assertFalse(bool(blind["diverged"]))
        self.assertEqual("", str(blind["reason"]))

    def test_the_bars_are_the_ones_the_run_needed(self) -> None:
        self.assertEqual(float(DEFAULT_BG_DIVERGENCE_LOSS_RATIO), 4.0)
        self.assertEqual(float(DEFAULT_BG_DIVERGENCE_GRAD_RATIO), 200.0)
        # the box's gradient was 11.6x its own reported ceiling, and 850x the 1.0
        # its lesson named: both readings matter, neither was honoured
        self.assertFalse(
            bool(
                chunk_divergence_verdict(
                    grad_norm_max=850.399, max_grad_norm=73.0879, loss_before=0.5, loss_now=0.6
                )["diverged"]
            )
        )


class GraduationQualityVerdictTest(unittest.TestCase):
    """Every bar, asked of every measured number, at the stricter reading."""

    def test_the_box_row_fails_on_the_weights_that_actually_shipped(self) -> None:
        row = dict(SHIPPED_ROW)
        row.update(SHIPPED_MODEL_ROW)
        verdict = graduation_quality_verdict(row)
        self.assertFalse(bool(verdict["passed"]))
        self.assertIn("0.0853", str(verdict["reason"]))
        self.assertIn("delta_cos_cond", str(verdict["reason"]))

    def test_the_same_row_without_the_shipped_weights_passed(self) -> None:
        """The refit reading alone was a pass: that is precisely the hole."""
        self.assertTrue(bool(graduation_quality_verdict(dict(SHIPPED_ROW))["passed"]))

    def test_each_other_bar_refuses_on_its_own(self) -> None:
        pooled = dict(SHIPPED_ROW)
        pooled["delta_cos_pooled"] = 0.79
        verdict = graduation_quality_verdict(pooled)
        self.assertFalse(bool(verdict["passed"]))
        self.assertIn("delta_cos_pooled", str(verdict["reason"]))

        scattered = dict(SHIPPED_ROW)
        scattered["delta_rel_mse_cond"] = 0.5
        verdict = graduation_quality_verdict(scattered)
        self.assertFalse(bool(verdict["passed"]))
        self.assertIn("delta_rel_mse_cond", str(verdict["reason"]))

        memorised = dict(SHIPPED_ROW)
        memorised["loo_relative_ratio"] = 2.5
        verdict = graduation_quality_verdict(memorised)
        self.assertFalse(bool(verdict["passed"]))
        self.assertIn("loo_relative_ratio", str(verdict["reason"]))

    def test_a_row_that_clears_every_bar_graduates(self) -> None:
        row = dict(SHIPPED_ROW)
        row.update(
            {
                "model_delta_cos_cond": 0.86,
                "model_delta_cos_pooled": 0.83,
                "model_delta_rel_mse_cond": 0.21,
            }
        )
        verdict = graduation_quality_verdict(row)
        self.assertTrue(bool(verdict["passed"]), msg=str(verdict))
        self.assertEqual("", str(verdict["reason"]))
        self.assertEqual(len(verdict["checks"]), 4)
        self.assertTrue(all(bool(row.get("measured")) for row in verdict["checks"]))

    def test_an_unmeasured_number_is_no_objection_and_says_so(self) -> None:
        verdict = graduation_quality_verdict({})
        self.assertTrue(bool(verdict["passed"]))
        self.assertEqual(len(verdict["checks"]), 4)
        self.assertFalse(any(bool(row.get("measured")) for row in verdict["checks"]))

    def test_the_stricter_reading_wins(self) -> None:
        row = dict(SHIPPED_ROW)
        row["delta_cos_cond"] = 0.9
        row["model_delta_cos_cond"] = float(DEFAULT_DELTA_GATE_COS) - 0.01
        verdict = graduation_quality_verdict(row)
        self.assertFalse(bool(verdict["passed"]))
        values = {
            str(row.get("check")): row.get("value") for row in verdict["checks"]
        }
        self.assertAlmostEqual(
            float(values["delta_cos_cond"]),
            float(DEFAULT_DELTA_GATE_COS) - 0.01,
            places=6,
        )

    def test_the_bars_are_the_ones_the_run_needed(self) -> None:
        verdict = graduation_quality_verdict(dict(SHIPPED_ROW))
        bars = {
            str(row.get("check")): float(row.get("bar"))
            for row in verdict["checks"]
        }
        self.assertAlmostEqual(bars["delta_cos_cond"], float(DEFAULT_DELTA_GATE_COS))
        self.assertAlmostEqual(bars["delta_cos_pooled"], 0.80)
        self.assertAlmostEqual(bars["delta_rel_mse_cond"], 0.45)
        self.assertAlmostEqual(bars["loo_relative_ratio"], 2.0)
        self.assertEqual(float(DEFAULT_GRADUATION_POOLED_GATE), 0.80)
        self.assertEqual(float(DEFAULT_GRADUATION_REL_MSE_GATE), 0.45)
        self.assertEqual(float(DEFAULT_CLOSED_FORM_LOO_CEILING), 2.0)


class SolveThatOnlyRememberedIsNotInstalledTest(DeterministicTestCase):
    """A ridge that answers its own rows worse than silence is not installed."""

    @staticmethod
    def bridge() -> ForkSwigluCondBridge:
        return ForkSwigluCondBridge(
            256,
            n_prompt_tokens=8,
            prompt_dim=32,
            pooled_dim=16,
            n_latents=2,
            latent_dim=16,
            output_rank=8,
            residual_hidden=32,
        )

    @staticmethod
    def rows(
        eps: float,
        *,
        scenes: int = 12,
        feature_count: int = 2560,
        flat: int = 272,
        seed: int = 7,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Taps that differ by ``eps`` around one shared row, random answers.

        ``eps`` is the only variable: at 1e-2 the scenes really do differ, at 1e-6
        they are the same tap recorded twelve times, which is what a dual ridge
        cannot tell the difference between and what the 07:52/07:20 replays were.
        """
        gen = torch.Generator().manual_seed(int(seed))
        base = torch.randn(1, feature_count, generator=gen)
        features = base.repeat(int(scenes), 1) + eps * torch.randn(
            int(scenes), feature_count, generator=gen
        )
        targets = torch.randn(int(scenes), flat, generator=gen)
        return features, targets

    def test_an_honest_solve_survives_the_default_ceiling(self) -> None:
        features, targets = self.rows(1e-2)
        bridge = self.bridge()
        report = bridge.fit_closed_form(features, targets)
        self.assertTrue(bool(report["solved"]))
        self.assertFalse(bool(report["overfit_skipped"]))
        self.assertLess(float(report["loo_relative_ratio"]), 1.0)
        self.assertGreater(float(bridge.ridge_coef.abs().max()), 0.0)

    def test_a_solve_that_only_remembered_its_own_rows_is_zeroed(self) -> None:
        features, targets = self.rows(1e-6)
        bridge = self.bridge()
        report = bridge.fit_closed_form(features, targets, loo_ceiling=0.1)
        self.assertTrue(bool(report["solved"]))
        self.assertTrue(bool(report["overfit_skipped"]))
        self.assertEqual(float(bridge.ridge_coef.abs().max()), 0.0)
        # the coefficients go; the answer space and the shared answer they were
        # built around stay, so the tap still gets what every scene has in common
        self.assertGreater(float(bridge.ridge_answer_mean.abs().max()), 0.0)
        self.assertGreater(float(bridge.out_basis.abs().max()), 0.0)
        self.assertAlmostEqual(
            float(report["flat_cos_cond"]), 0.116709, places=4
        )
        self.assertLess(
            float(report["flat_cos_cond"]),
            0.5,
            msg="a zeroed solve should answer at the shared constant, not at the scene",
        )

    def test_no_ceiling_or_a_loose_one_changes_no_choice(self) -> None:
        features, targets = self.rows(1e-6)
        for ceiling in (None, float(DEFAULT_CLOSED_FORM_LOO_CEILING)):
            bridge = self.bridge()
            report = bridge.fit_closed_form(features, targets, loo_ceiling=ceiling)
            self.assertFalse(
                bool(report["overfit_skipped"]),
                msg=f"ceiling {ceiling} should not bite at ratio {report['loo_relative_ratio']}",
            )
            self.assertGreater(float(bridge.ridge_coef.abs().max()), 0.0)
        # the ceiling does not move the lambda grid point that was already cheapest
        tight = self.bridge()
        loose = self.bridge()
        tight_report = tight.fit_closed_form(features, targets, loo_ceiling=0.1)
        loose_report = loose.fit_closed_form(features, targets, loo_ceiling=None)
        self.assertEqual(tight_report["lambda"], loose_report["lambda"])

    def test_a_leave_one_out_number_can_only_be_read_as_a_ratio(self) -> None:
        """Why the gate is relative: the same maths reads wildly at different scales."""
        # the 07:20 solve: an absolute error of 699.397888 on an answer row worth
        # 6524.0 of mean square, i.e. a tenth of silence -- an honest solve
        self.assertAlmostEqual(
            float(loo_over_reference(699.397888, 6524.0)), 0.107204, places=6
        )
        # the 07:52 solve: 213.891, which as an absolute number looks far tamer
        # than 7475.53 while being the same pathology
        self.assertIsNone(loo_over_reference(7475.53, 0.0))
        self.assertIsNone(loo_over_reference(None, 1.0))
        self.assertLess(len(DEFAULT_RIDGE_LAMBDA_GRID), 20)
        self.assertGreaterEqual(float(DEFAULT_RIDGE_LAMBDA_GRID[0]), 1e-3)


class DivergedWalkNeverGraduatesTest(WalkCase):
    """A chunk the referee called diverged goes back and stays ungraduated."""

    def test_a_diverged_chunk_is_rolled_back_and_refused_graduation(self) -> None:
        tmp = self.state_dir()
        lesson = scripted_lesson({"learning_rate": 2.0e-3}, "diverged", "rollback")
        session = JitSynthesisSession(bg_config(tmp), unet_loader=tiny_unet_loader)
        with mock.patch.object(session, "_start_recipe_presynth", lambda: None):
            self.draw_one(session)
        with (
            neutral_env(
                **{
                    J.DISTILL_MODE_ENV: "auto",
                    J.ADAPTER_MODE_ENV: "off",
                    J.FORK_POLICY_ENV: "warm_l2_l1",
                }
            ),
            mock.patch.object(
                session, "_wait_for_l2_active", return_value=dict(NO_HOLD)
            ),
            mock.patch.object(
                session, "resolve_recipe_pair", side_effect=lambda **kw: (lesson, {})
            ),
        ):
            status = session.start_background_evolve(threaded=False)

        self.assertFalse(
            bool(status.get("gated")),
            msg=f"a diverged walk graduated anyway: {status}",
        )
        self.assertNotEqual("gated", str(status.get("state")))
        self.assertGreaterEqual(int(status.get("steps") or 0), 1)

        rows = progress_rows(tmp, "bg_evolve", "diverged")
        self.assertTrue(rows, msg="the walk never said it blew up")
        row = rows[0]
        self.assertEqual("diverged", str(row.get("diagnosis_status")))
        self.assertTrue(bool(row.get("restored")))
        self.assertIsNotNone(row.get("grad_norm_max"))
        self.assertIsNotNone(row.get("max_grad_norm"))

        report = session.report()
        self.assertEqual(
            0,
            state_count(report, STATE_GATED_ACTIVE),
            msg=f"pool: {report.get('pool')}",
        )
        self.assertGreaterEqual(state_count(report, STATE_MATURING), 1)

    def test_a_walk_the_referee_left_alone_still_graduates(self) -> None:
        """The control: nothing here was fixed by disabling graduation entirely."""
        tmp = self.state_dir()
        lesson = scripted_lesson({"learning_rate": 2.0e-3}, "ok", "")
        session = JitSynthesisSession(bg_config(tmp), unet_loader=tiny_unet_loader)
        with mock.patch.object(session, "_start_recipe_presynth", lambda: None):
            self.draw_one(session)
        with (
            neutral_env(
                **{
                    J.DISTILL_MODE_ENV: "auto",
                    J.ADAPTER_MODE_ENV: "off",
                    J.FORK_POLICY_ENV: "warm_l2_l1",
                }
            ),
            mock.patch.object(
                session, "_wait_for_l2_active", return_value=dict(NO_HOLD)
            ),
            mock.patch.object(
                session, "resolve_recipe_pair", side_effect=lambda **kw: (lesson, {})
            ),
        ):
            status = session.start_background_evolve(threaded=False)
        self.assertTrue(bool(status.get("gated")), msg=str(status))
        self.assertFalse(progress_rows(tmp, "bg_evolve", "diverged"))
        self.assertGreaterEqual(state_count(session.report(), STATE_GATED_ACTIVE), 1)


class MaxGradNormHonoursTheLessonTest(WalkCase):
    """A ceiling the lesson named is the ceiling the guard clips at."""

    def test_a_named_ceiling_reaches_the_guard(self) -> None:
        status, session, _tmp = self.walk(
            scripted_lesson(
                {"learning_rate": 2.0e-3, "max_grad_norm": 1.0}, "ok", ""
            )
        )
        self.assertTrue(bool(status.get("gated")), msg=str(status))
        guard = dict(session.report().get("guard_background") or {})
        self.assertAlmostEqual(float(guard["max_grad_norm"]), 1.0, places=6)

    def test_an_unnamed_ceiling_keeps_the_walks_own_room(self) -> None:
        status, session, _tmp = self.walk(
            scripted_lesson({"learning_rate": 2.0e-3}, "ok", "")
        )
        self.assertTrue(bool(status.get("gated")), msg=str(status))
        guard = dict(session.report().get("guard_background") or {})
        # nothing was named, so the bridge's own budget floor is in charge -- and
        # that floor, not the lesson, is what the 07:20 walk mistook for its ceiling
        self.assertGreater(float(guard["max_grad_norm"]), 1.0)

    def test_the_handle_can_tell_silence_from_a_ceiling(self) -> None:
        silent = scripted_lesson({"learning_rate": 2.0e-3}, "ok", "")
        self.assertIsNone(silent.max_grad_norm_requested())
        named = scripted_lesson({"learning_rate": 2.0e-3, "max_grad_norm": 1.0}, "ok", "")
        self.assertAlmostEqual(float(named.max_grad_norm_requested()), 1.0)
        # the defaulted reading now agrees with the requested one: a ceiling the
        # lesson named wins over the bridge's own budget, and a lesson that asks
        # for nothing still keeps the budget it always got
        self.assertAlmostEqual(float(named.max_grad_norm(1.25)), 1.0, places=6)
        self.assertAlmostEqual(float(silent.max_grad_norm(1.25)), 1.25)
        # an unreadable ceiling, and a negative one, never reach the handle as a
        # number at all: the plan gate is the same one a synthesised page passes
        # through, and it refuses the page rather than handing the walk a ceiling
        # of nothing -- a lesson that says 0.0 or stays silent is the only way to
        # ask for the bridge's own budget
        for bad in ("", "loud", None, -3.0, float("nan"), float("inf")):
            unreadable = scripted_lesson(
                {"learning_rate": 2.0e-3, "max_grad_norm": bad}, "ok", ""
            )
            with self.assertRaises(DS.DistillSynthError, msg=repr(bad)):
                unreadable.max_grad_norm_requested()
        silent_zero = scripted_lesson(
            {"learning_rate": 2.0e-3, "max_grad_norm": 0.0}, "ok", ""
        )
        self.assertAlmostEqual(float(silent_zero.max_grad_norm_requested()), 0.0)
        # a named 0.0 means "clip nothing", and the walk reads exactly that: the
        # guard only takes a named ceiling when it is above zero, so 0.0 sends the
        # background pass back to the bridge's own budget instead of a strangle
        self.assertEqual(float(silent_zero.max_grad_norm(1.25)), 0.0)


class RetargetedTurnKeepsItsTeacherTest(DeterministicTestCase):
    """Seven of eight hosts moved: the shortcut to CLIP-free is refused."""

    def teach_turn_zero(self, tmp: Path) -> Any:
        torch.manual_seed(SEED)
        first = JitSynthesisSession(
            turn_config(tmp), teacher_factory=BiasTeacher, unet_loader=tiny_unet_loader
        )
        from test_bg_evolve_delta_persist import draw_a_turn

        draw_a_turn(first)
        return first

    def test_a_turn_on_moved_experts_is_not_allowed_to_drop_the_teacher(self) -> None:
        tmp = self.state_dir()
        self.teach_turn_zero(tmp)

        opened: List[Any] = []

        def build() -> Any:
            teacher = BiasTeacher()
            opened.append(teacher)
            return teacher

        torch.manual_seed(SEED)
        second = JitSynthesisSession(
            config(tmp, teacher="synthetic", cold_experts=SLOTS_RENAMED),
            teacher_factory=build,
            unet_loader=tiny_unet_loader,
        )
        pre = second.start_pre_evolve(tap(16), PROMPT, threaded=False)

        self.assertNotEqual(str(pre["mode"]), MODE_DIRECT)
        self.assertFalse(bool(pre["clip_skipped"]))
        self.assertNotEqual(str(pre["mode"]), "")
        verdict = dict((pre.get("blend_gate") or {}).get("delta_gate") or {})
        self.assertTrue(bool(verdict.get("slots_retargeted")), msg=f"verdict: {verdict}")
        self.assertFalse(bool(verdict.get("passed")))
        self.assertIn("trust", verdict, msg=f"verdict: {verdict}")
        self.assertAlmostEqual(float(verdict["trust"]), 0.0, places=6)
        self.assertIn("different experts", str(verdict.get("reason") or ""))
        notes = notes_of(pre)
        self.assertIn("direct_clip_free refused", notes)
        self.assertIn("moved onto other experts", notes)

        fin = second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        self.assertGreaterEqual(
            len(opened), 1, msg="a refused turn never put the encoder back"
        )
        self.assertGreater(
            float(fin["teacher_blend"]), 0.0, msg="the refused turn drew at blend 0.0"
        )

    def test_forcing_the_mode_does_not_force_the_evidence(self) -> None:
        tmp = self.state_dir()
        self.teach_turn_zero(tmp)
        torch.manual_seed(SEED)
        session = JitSynthesisSession(
            config(tmp, teacher="synthetic", cold_experts=SLOTS_RENAMED),
            teacher_factory=lambda: BiasTeacher(),
            unet_loader=tiny_unet_loader,
        )
        pre = session.start_pre_evolve(
            tap(16), PROMPT, threaded=False, force_mode=MODE_DIRECT
        )
        self.assertEqual(str(pre["mode"]), MODE_EVOLVE)
        self.assertFalse(bool(pre["clip_skipped"]))
        self.assertTrue(
            bool(((pre.get("blend_gate") or {}).get("delta_gate") or {}).get("slots_retargeted"))
        )

    def test_an_operator_who_turns_the_guard_off_still_takes_the_shortcut(self) -> None:
        """The knob is a knob: off means the old answer, and the skip is reported."""
        tmp = self.state_dir()
        self.teach_turn_zero(tmp)
        torch.manual_seed(SEED)
        session = JitSynthesisSession(
            config(
                tmp,
                teacher="synthetic",
                cold_experts=SLOTS_RENAMED,
                direct_clip_free_requires_slot_match=False,
            ),
            teacher_factory=lambda: BiasTeacher(),
            unet_loader=tiny_unet_loader,
        )
        pre = session.start_pre_evolve(tap(16), PROMPT, threaded=False)
        self.assertEqual(str(pre["mode"]), MODE_DIRECT)
        self.assertTrue(bool(pre["clip_skipped"]))
        self.assertEqual(float(pre["teacher_blend"]), 0.0)
        # 3a: a turn that skipped phase A outright still has to say so, and this is
        # the row a chapter loop reads as "the encoder really was skipped"
        self.assertIs(bool(pre["encoder_skipped"]), True)


class StageA1KeepsItsBestChunkTest(DeterministicTestCase):
    """The think-parallel distill ships the chunk it scored best, not its tail."""

    def probe(self, quality: float, delta: float) -> Dict[str, Any]:
        return {"quality": float(quality), "delta_cos_cond": float(delta), "cos_cond": float(quality)}

    def test_a_dead_heat_needs_the_delta_to_have_run_up(self) -> None:
        banked = self.probe(0.80, 0.60)
        self.assertFalse(probe_supersedes({}, banked))
        self.assertTrue(probe_supersedes(self.probe(0.81, 0.61), {}))
        self.assertTrue(probe_supersedes(self.probe(0.82, 0.65), banked))
        self.assertFalse(probe_supersedes(self.probe(0.78, 0.90), banked))
        self.assertTrue(probe_supersedes(self.probe(0.80, 0.62), banked))
        self.assertFalse(probe_supersedes(self.probe(0.80, 0.60), banked))
        # a clear gain on the floor needs no delta argument at all; the delta is
        # only asked for when the two probes sit on the same number
        self.assertTrue(probe_supersedes({"quality": 0.9}, banked))
        self.assertFalse(probe_supersedes({"quality": 0.80}, banked))
        self.assertFalse(
            probe_supersedes(
                {"quality": 0.80, "delta_cos_cond": None},
                {"quality": 0.80, "delta_cos_cond": 0.6},
            )
        )

    def test_a_chunk_that_ran_away_from_its_loss_is_never_a_best(self) -> None:
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        session = JitSynthesisSession(
            bg_config(tmp, apply_from_first=True), unet_loader=tiny_unet_loader
        )
        session.start_pre_evolve(
            tap(16), PROMPT, bootstrap_prompts=list(BOOTSTRAP_PROMPTS)
        )
        deadline = time.time() + 90.0
        while session.pre_running() and time.time() < deadline:
            time.sleep(0.02)
        self.assertFalse(session.pre_running(), "stage A-1 never finished")
        self.assertGreaterEqual(
            int(session.stage_a1_steps), 2, msg="this fixture stopped distilling"
        )
        natural = dict(session._a1_best or {})
        self.assertTrue(natural, "stage A-1 banked no chunk edge at all")
        banked_quality = float((natural.get("probe") or {}).get("quality") or 0.0)
        steps = int(session.stage_a1_steps)

        # a better edge is banked, weights and all: it stands one step behind the
        # tail, exactly the shape the rollback is meant to catch
        best_step = max(1, steps - 1)
        session._a1_note_best(
            self.probe(banked_quality + 1.0, 0.99),
            steps=best_step,
            loss=None,
            floor_loss=None,
        )
        best = dict(session._a1_best or {})
        self.assertEqual(int(best["steps"]), best_step)
        saved = {name: value.clone() for name, value in dict(best["weights"]).items()}

        # then the walk goes backwards: the edge is refused, whatever the cosine says
        session._a1_note_best(
            self.probe(banked_quality + 2.0, 0.99),
            steps=steps,
            loss=0.797917 * 10.0,
            floor_loss=0.797917,
        )
        self.assertTrue(bool(session._a1_diverged))
        self.assertEqual(int((session._a1_best or {}).get("steps") or 0), best_step)
        self.assertEqual(
            weight_fingerprint(saved),
            weight_fingerprint((session._a1_best or {}).get("weights")),
            msg="a refused chunk still owns the banked edge",
        )

        # the tail is dirty now; shipping the best edge has to wash it off
        with session._lock:
            for param in session.bank.trainable_parameters(session.train_keys):
                param.data.mul_(1.25)
        session._a1_ship_best()

        self.assertTrue(bool(session.stage_a1_rolled_back))
        after = session._host_weights()
        self.assertEqual(sorted(after), sorted(saved))
        for name, value in saved.items():
            self.assertTrue(
                torch.equal(after[name], value),
                msg=f"{name} is still the step the walk regretted",
            )

        report = session.report()
        self.assertTrue(bool(report["stage_a1_rolled_back"]))
        self.assertTrue(bool(report["stage_a1_diverged"]))
        self.assertEqual(int(report["stage_a1_best_step"]), best_step)
        self.assertLess(
            int(report["stage_a1_best_step"]), int(report["stage_a1_steps"])
        )
        rows = progress_rows(tmp, "stage_a1", "best_chunk")
        self.assertTrue(rows, msg="the rollback wrote nothing to the trace")
        self.assertTrue(bool(rows[-1].get("rolled_back")))
        self.assertEqual(int(rows[-1].get("best_step")), best_step)


class UnstartedForkIsReusedNotMultiplyBookedTest(unittest.TestCase):
    """The chapter cycle re-asks for the same hosts; that is not eight new forks."""

    def pool_dir(self) -> Path:
        root = Path(tempfile.mkdtemp(prefix="xmoe-fork-reuse-"))
        self.addCleanup(shutil.rmtree, root, True)
        return root

    def pool(self, **kw: Any) -> L2ForkPool:
        return L2ForkPool(self.pool_dir(), max_slots=3, key_dim=8, **kw)

    def test_the_same_ask_while_nothing_is_earned_renews_the_child(self) -> None:
        pool = self.pool()
        first = pool.fork_from_l2("L12/E88", reuse_unstarted=True)
        again = pool.fork_from_l2(
            "L12/E88", prefill_weight=0.5, fire_count=7, reuse_unstarted=True
        )
        self.assertEqual(again.fork_id, first.fork_id)
        stats = pool.stats()
        self.assertEqual(int(stats["reuses"]), 1)
        self.assertEqual(int(stats["evictions"]), 0)
        self.assertEqual(len(pool), 1)
        self.assertEqual(int(pool.get(first.fork_id).fire_count), 7)

    def test_the_default_still_books_one_child_per_ask(self) -> None:
        pool = self.pool()
        ids = [pool.fork_from_l2("L12/E88").fork_id for _ in range(3)]
        self.assertEqual(len(set(ids)), 3)
        self.assertEqual(int(pool.stats()["reuses"]), 0)

    def test_a_fork_that_has_earned_anything_is_its_own_fork_again(self) -> None:
        pool = self.pool()
        standing = pool.fork_from_l2("L12/E88")
        pool.mark(standing.fork_id, STATE_MATURING, steps=8)
        grown = pool.fork_from_l2("L12/E88", reuse_unstarted=True)
        self.assertNotEqual(grown.fork_id, standing.fork_id)

    def test_a_different_host_is_never_answered_with_someones_child(self) -> None:
        pool = self.pool()
        one = pool.fork_from_l2("L12/E88", reuse_unstarted=True)
        two = pool.fork_from_l2("L7/E21", reuse_unstarted=True)
        self.assertNotEqual(one.fork_id, two.fork_id)
        self.assertEqual(int(pool.stats()["reuses"]), 0)

    def test_the_worker_command_reports_the_renewal(self) -> None:
        pool = self.pool()
        row = {"origin_key": "L12/E88", "l1_promoted": True}
        first = run_fork_l2(dict(row), pool)
        self.assertFalse(bool(first["reused"]))
        again = run_fork_l2(dict(row), pool)
        self.assertTrue(bool(again["reused"]))
        self.assertEqual(
            first["fork"]["fork_id"], again["fork"]["fork_id"], msg=str(again["pool"])
        )
        self.assertEqual(int(again["pool"]["evictions"]), 0)
        self.assertEqual(len(pool), 1)


if __name__ == "__main__":
    unittest.main()
