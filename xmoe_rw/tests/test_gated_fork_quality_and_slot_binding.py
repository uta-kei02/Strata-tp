"""The 11:41 box: a graduation word that outlived the evidence behind it.

Four chapters of fog came out of one state directory, and every signal that
should have stopped it was either read by the wrong subject or read and then
overruled.

* Turn 1 graduated ``F00002`` at ``delta_cos_cond`` 0.9942, Turn 2 moved eight
  cold slots onto eight different experts and measured ``eval_cos`` 0.03521,
  ``delta_cos_cond`` -0.121185, ``delta_rel_mse_cond`` 172.508 -- then wrote
  those broken weights into ``cold_clone.safetensors`` (``rw_version=3``), so by
  Turn 3 the slot names matched again and the retarget guard, which only ever
  compares the *file* it last saved, had nothing left to say;
* Turn 3's own ``decision`` honoured the ledger --
  ``"nearest_sim 0.9981 >= 0.9200 but distill quality not ok"`` -- and the very
  next line, ``"fork F00002 is gated_active at cosine 0.9279, so phase A and
  CLIP are both skipped"``, overruled it and drew with ``teacher_blend`` 0.0;
* stage A-1 banked the closed form's ``loss=0.1476``, threw it away at step 8 to
  ``loss=26.68`` (180.7x, ``grad_norm`` 4395) and then walked 112 more refused
  steps, reporting ``stage_a1_best_step=0`` beside ``rolled_back=false``;
* the self-written lesson divided by ``pc_rms ** 2`` -- its own prediction RMS --
  so inflation itself lowered the loss, the sandbox passed all twenty of its
  checks, and the walk spent the turn running the norm instead of the answer.

Pinned here:

* a failed teacher-backed measurement outranks ``gated_active``: the turn keeps
  its teacher and ``teacher_blend`` 1.0, and the control (a measurement inside
  the bar) still ships CLIP-free exactly as it always did;
* a graduation is bound to the experts it was graduated on, not to whatever the
  bank's file last happened to be named -- so a retarget that already landed and
  was saved is still refused two turns later;
* stage A-1 treats step zero as a real best: a scripted runaway rolls back to it
  (weights verified by fingerprint) and stops after the configured streak, while
  a walk that is not diverging still spends its whole budget;
* the sandbox prices volume: a lesson that scores better by shouting is
  rejected at ``loss_norm_inflation``, a many-layer ``init_bridge_from_pair`` is
  rejected at the tightened ``init_bridge_scale``, and neither the scale-free
  lesson nor a mild many-layer nudge is;
* a fork that reality contradicted goes back to ``maturing`` and stays on disk,
  so the chapter behind it teaches instead of queueing.

CPU only throughout: synthetic teachers, hand-built UNets, scripted walks, one
torch thread and fixed seeds.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_bg_evolve_delta_persist import draw_a_turn, forks_on_ssd
from test_direct_clip_free_preserves_trained_weights import (
    SLOTS_RENAMED,
    notes_of,
    slot_keys,
)
from test_fork_swiglu_production_integration import (
    BOOTSTRAP_PROMPTS,
    PROMPT,
    SEED,
    BiasTeacher,
    DeterministicTestCase,
)
from test_jit_synthesis_session import config, tap, tiny_unet_loader
from test_warm_fork_and_distill_synth import GOOD_RECIPE, LOSS_HOOK, snapshot_page
from xmoe_rw import distill_synth as DS
from xmoe_rw.jit_synthesis import JitSynthesisSession
from xmoe_rw.jit_replay import MODE_DIRECT, MODE_EVOLVE
from xmoe_rw.l2_fork_pool import STATE_GATED_ACTIVE, STATE_MATURING

#: the chapter shape of the 11:41 box: a bootstrap short enough to graduate on a
#: synthetic teacher, and a maturation walk that keeps going after the PNG
BG_TURN = dict(
    bootstrap_steps=24,
    evolve_steps=4,
    finish_steps=3,
    bg_evolve_max_steps=48,
    bg_evolve_budget_s=60.0,
    bg_evolve_target_cos=0.90,
    bg_evolve_target_pooled=0.90,
    generalisation_gate=False,
    evolve_strategy="background_after_clip",
)


def bg_turn(state_dir: Path, **kw: Any) -> Any:
    """One chapter of that shape, with the caller's overrides on top."""
    base = dict(BG_TURN)
    base.update(kw)
    return config(state_dir, teacher="synthetic", **base)


def open_session(state_dir: Path, **kw: Any) -> JitSynthesisSession:
    """A fresh session on this state directory, seeded like every other turn."""
    torch.manual_seed(SEED)
    return JitSynthesisSession(
        bg_turn(state_dir, **kw),
        teacher_factory=BiasTeacher,
        unet_loader=tiny_unet_loader,
    )


def delta_gate(pre: Dict[str, Any]) -> Dict[str, Any]:
    """The blend gate the vessel reported for one ``start_pre_evolve``."""
    return dict((pre.get("blend_gate") or {}).get("delta_gate") or {})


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


def disk_states(state_dir: Path) -> Dict[str, str]:
    """The lifecycle state of every fork this state directory holds."""
    return {
        str(row.get("fork_id")): str(row.get("state"))
        for row in forks_on_ssd(state_dir)
    }


def graduated_forks(state_dir: Path) -> List[Dict[str, Any]]:
    """The on-disk records still wearing ``gated_active``."""
    return [row for row in forks_on_ssd(state_dir)
            if str(row.get("state")) == STATE_GATED_ACTIVE]


def recorded_slot_keys(record: "Mapping[str, Any] | None") -> List[str]:
    """The experts a disk record says its graduation was measured on."""
    meta = dict((record or {}).get("meta") or {})
    rows = meta.get("trained_slot_keys")
    if not isinstance(rows, (list, tuple)):
        return []
    return sorted(str(value) for value in rows)


def weight_fingerprint(weights: "Dict[str, torch.Tensor]") -> Tuple[float, ...]:
    """A stable summary of a weight snapshot, so a rollback can be *proved*."""
    rows = []
    for name, value in sorted(dict(weights or {}).items(), key=lambda item: str(item[0])):
        flat = value.detach().double()
        rows.append(
            (str(name), round(float(flat.abs().sum().item()), 9),
             round(float(flat.sum().item()), 9))
        )
    return tuple(rows)


def verdict_of(checks: Sequence[Dict[str, Any]], name: str) -> Dict[str, Any]:
    """The one check named ``name`` out of an isolated verdict."""
    for row in checks:
        if str(row.get("name") or "") == name:
            return dict(row)
    return {}


class QualityFailureOutranksGraduationTest(DeterministicTestCase):
    """A ``gated_active`` word may not overrule the last real measurement."""

    def _mature_a_fork(self, state_dir: Path) -> Dict[str, Any]:
        first = open_session(state_dir)
        draw_a_turn(first)
        status = first.start_background_evolve(threaded=False)
        self.assertTrue(bool(status.get("gated")), "the fixture must graduate")
        self.assertIsNotNone(first.eval_cos)
        # the refusal below is a threshold of exactly 1.0, so the measured cosine
        # has to sit under it or the fixture would say nothing at all
        self.assertLess(float(first.eval_cos), 1.0)
        self.assertEqual(len(graduated_forks(state_dir)), 1)
        return dict(graduated_forks(state_dir)[0])

    def test_a_measured_pass_still_ships_clip_free(self) -> None:
        """The control: with the bar where the box had it, nothing changed."""
        state_dir = self.state_dir()
        self._mature_a_fork(state_dir)
        second = open_session(state_dir, quality_threshold=0.88)
        pre = second.start_pre_evolve(tap(16), PROMPT, threaded=False)
        gate = delta_gate(pre)
        self.assertEqual(str(pre.get("mode")), str(MODE_DIRECT))
        self.assertTrue(bool(pre.get("clip_skipped")))
        self.assertFalse(bool(gate.get("measured_quality_failed")))
        self.assertTrue(bool(gate.get("passed")))
        finished = second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        self.assertEqual(float(finished["teacher_blend"]), 0.0)

    def test_a_measured_failure_keeps_the_teacher(self) -> None:
        """The ledger says this state failed; the pool word may not outvote it."""
        state_dir = self.state_dir()
        graduated = self._mature_a_fork(state_dir)
        gated_id = str(graduated.get("fork_id"))
        second = open_session(state_dir, quality_threshold=1.0)
        pre = second.start_pre_evolve(tap(16), PROMPT, threaded=False)
        gate = delta_gate(pre)
        self.assertEqual(str(pre.get("mode")), str(MODE_EVOLVE))
        self.assertFalse(bool(pre.get("clip_skipped")))
        self.assertTrue(bool(gate.get("measured_quality_failed")))
        self.assertFalse(bool(gate.get("passed")))
        self.assertIsNotNone(gate.get("last_eval_cos"))
        self.assertIn("quality", str(gate.get("reason")).lower())
        self.assertIn("quality bar", notes_of(pre))
        finished = second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        self.assertEqual(float(finished["teacher_blend"]), 1.0)
        # the numbers were never broken, only judged: the graduation stands
        self.assertEqual(disk_states(state_dir).get(gated_id), STATE_GATED_ACTIVE)


class GraduationIsBoundToItsOwnExpertsTest(DeterministicTestCase):
    """Slot names are the subject a graduation is evidence about."""

    def test_a_saved_retarget_is_still_refused_two_turns_later(self) -> None:
        state_dir = self.state_dir()
        first = open_session(state_dir)
        draw_a_turn(first)
        trained_on = sorted(str(key) for key in first.train_keys)
        self.assertTrue(trained_on)
        first.start_background_evolve(threaded=False)
        graduated = graduated_forks(state_dir)
        self.assertEqual(len(graduated), 1)
        gated_id = str(graduated[0].get("fork_id"))
        self.assertEqual(recorded_slot_keys(graduated[0]), sorted(trained_on))

        # Turn 2: the experts moved, so the old guard caught it by the file
        second = open_session(state_dir, cold_experts=SLOTS_RENAMED)
        pre2 = second.start_pre_evolve(tap(16), PROMPT, threaded=False)
        self.assertEqual(str(pre2.get("mode")), str(MODE_EVOLVE))
        self.assertTrue(bool(delta_gate(pre2).get("slots_retargeted")))
        second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")

        # Turn 3: the *same* moved experts are now what the saved bank names, so
        # the file-level retarget check has nothing left to say -- and this is the
        # hole the 11:41 box fell through.  The fork's own graduation still says
        # no, so the teacher stays on.
        third = open_session(state_dir, cold_experts=SLOTS_RENAMED)
        pre3 = third.start_pre_evolve(tap(16), PROMPT, threaded=False)
        self.assertFalse(
            bool(third._bank_retargeted),
            "the old file-level guard is the hole being closed here",
        )
        # the bank this turn inherited names exactly the slots this turn routes
        # to, which is why a retarget check aimed at that file is now blind
        self.assertEqual(list(pre3.get("cold_slot_keys")), slot_keys(SLOTS_RENAMED))
        self.assertNotEqual(sorted(str(key) for key in third.train_keys), trained_on)
        gate3 = delta_gate(pre3)
        self.assertTrue(bool(gate3.get("graduation_slots_moved")))
        self.assertEqual(str(pre3.get("mode")), str(MODE_EVOLVE))
        self.assertFalse(bool(pre3.get("clip_skipped")))
        self.assertIn("graduated on other experts", notes_of(pre3))
        finished = third.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        self.assertEqual(float(finished["teacher_blend"]), 1.0)
        # and the broken turn did not rewrite what the graduation was about
        after = {str(row.get("fork_id")): row for row in forks_on_ssd(state_dir)}
        self.assertEqual(recorded_slot_keys(after.get(gated_id)), sorted(trained_on))


class StageA1KeepsStepZeroTest(DeterministicTestCase):
    """Step zero is a best candidate, and a runaway stops rather than strolls."""

    bootstrap_steps = 40

    def _session(self, state_dir: Path) -> JitSynthesisSession:
        torch.manual_seed(SEED)
        return JitSynthesisSession(
            config(
                state_dir,
                teacher="synthetic",
                apply_from_first=True,
                bootstrap_steps=self.bootstrap_steps,
                evolve_steps=4,
                finish_steps=3,
            ),
            unet_loader=tiny_unet_loader,
        )

    def test_a_runaway_rolls_back_to_the_solve_and_stops(self) -> None:
        state_dir = self.state_dir()
        session = self._session(state_dir)
        seen: Dict[str, Any] = {"calls": 0, "fingerprint": None}

        def scripted(steps: int, pairs: Sequence[Any], **kw: Any) -> List[Dict[str, Any]]:
            base = int(getattr(session, "_a1_step_base", 0))
            seen["calls"] += 1
            if seen["fingerprint"] is None:
                seen["fingerprint"] = weight_fingerprint(session._host_weights())
            loss = 0.5 if seen["calls"] == 1 else 50.0
            with torch.no_grad():
                for param in session.bank.trainable_parameters(session.train_keys):
                    param.zero_()
            return [
                {"step": base + index, "loss_clip": loss, "refused": ""}
                for index in range(int(steps))
            ]

        with mock.patch.object(session, "_train", side_effect=scripted):
            pre = session.start_pre_evolve(
                tap(16),
                PROMPT,
                bootstrap_prompts=list(BOOTSTRAP_PROMPTS),
                threaded=False,
            )
        report = session.report()
        self.assertTrue(bool(report.get("stage_a1_diverged")))
        self.assertIn("stage_a1_best_step", report)
        self.assertEqual(int(report.get("stage_a1_best_step")), 0)
        self.assertTrue(bool(report.get("stage_a1_rolled_back")))
        self.assertLess(int(report.get("stage_a1_steps") or 0), self.bootstrap_steps)
        self.assertEqual(int(session._a1_best.get("steps")), 0)
        rows = progress_rows(state_dir, "stage_a1", "best_chunk")
        self.assertEqual(len(rows), 1)
        self.assertTrue(bool(rows[0].get("rolled_back")))
        self.assertIn("best_step", rows[0])
        self.assertEqual(int(rows[0].get("best_step")), 0)
        self.assertIn("stopped after", notes_of(pre))
        self.assertIn("chunks in a row", notes_of(pre))
        # the bytes that came back really are the bytes of step zero
        self.assertEqual(
            weight_fingerprint(session._host_weights()),
            seen["fingerprint"],
        )

    def test_a_walk_that_is_not_diverging_spends_its_budget(self) -> None:
        """The early cut never touches a walk that is not running away."""
        state_dir = self.state_dir()
        session = self._session(state_dir)
        seen: Dict[str, Any] = {"calls": 0}

        def scripted(steps: int, pairs: Sequence[Any], **kw: Any) -> List[Dict[str, Any]]:
            base = int(getattr(session, "_a1_step_base", 0))
            seen["calls"] += 1
            start = 0.9 - 0.1 * (seen["calls"] - 1)
            return [
                {"step": base + index, "loss_clip": max(0.01, start), "refused": ""}
                for index in range(int(steps))
            ]

        with mock.patch.object(session, "_train", side_effect=scripted):
            session.start_pre_evolve(
                tap(16),
                PROMPT,
                bootstrap_prompts=list(BOOTSTRAP_PROMPTS),
                threaded=False,
            )
        report = session.report()
        self.assertFalse(bool(report.get("stage_a1_diverged")))
        self.assertEqual(int(report.get("stage_a1_steps") or 0), self.bootstrap_steps)


class LessonMustNotBuyALossByShoutingTest(unittest.TestCase):
    """The sandbox prices volume, in the child, before a lesson is cached."""

    def grade(self, code: str) -> Dict[str, Dict[str, Any]]:
        result = DS.run_recipe_isolated_checks(code, snapshot_page(), timeout=180)
        return {
            str(row.get("name")): dict(row)
            for row in list(result.get("checks") or [])
        }

    def test_a_target_side_divisor_passes(self) -> None:
        checks = self.grade(GOOD_RECIPE)
        self.assertTrue(bool(verdict_of(list(checks.values()), "loss_norm_inflation").get("ok")))
        self.assertTrue(bool(verdict_of(list(checks.values()), "init_bridge_scale").get("ok")))

    def test_a_prediction_side_divisor_is_refused(self) -> None:
        hacked = LOSS_HOOK.replace(
            "    scale = b.reshape(b.shape[0], -1).pow(2).mean(dim=-1) + 1.0e-6",
            "    scale = a.reshape(a.shape[0], -1).pow(2).mean(dim=-1) + 1.0e-6",
        )
        self.assertNotEqual(hacked, LOSS_HOOK)
        recipe = GOOD_RECIPE.replace(LOSS_HOOK, hacked)
        self.assertNotEqual(recipe, GOOD_RECIPE)
        checks = self.grade(recipe)
        row = verdict_of(list(checks.values()), "loss_norm_inflation")
        self.assertFalse(bool(row.get("ok")))
        detail = str(row.get("detail"))
        self.assertIn("pc_rms", detail)
        self.assertIn("fell at every gain", detail)
        for gain in DS.INFLATION_GAINS:
            self.assertIn("x" + repr(round(float(gain), 1)), detail)

    def test_a_many_layer_init_is_refused_and_a_mild_one_is_not(self) -> None:
        blank = (
            "def init_bridge_from_pair(bank, train_slots, tap, target_cond,"
            " target_pooled, snapshot):\n"
            '    return {"touched": len(list(train_slots))}'
        )
        self.assertIn(blank, GOOD_RECIPE)

        def multiplied(gain: float) -> str:
            return ("import torch\n" + GOOD_RECIPE).replace(
                blank,
                "def init_bridge_from_pair(bank, train_slots, tap, target_cond,"
                " target_pooled, snapshot):\n"
                "    with torch.no_grad():\n"
                "        for p in bank.trainable_parameters():\n"
                f"            p.mul_({gain})\n"
                f'    return {{"ratio": {gain}}}',
            )

        loud = self.grade(multiplied(1.5))
        row = verdict_of(list(loud.values()), "init_bridge_scale")
        self.assertFalse(bool(row.get("ok")))
        detail = str(row.get("detail"))
        self.assertIn("over the limit of 1.25", detail)
        self.assertIn("output RMS", detail)
        self.assertEqual(
            [name for name, check in loud.items() if not bool(check.get("ok"))],
            ["init_bridge_scale"],
        )
        mild = self.grade(multiplied(1.2))
        self.assertTrue(bool(verdict_of(list(mild.values()), "init_bridge_scale").get("ok")))


class BrokenGraduationIsDemotedTest(DeterministicTestCase):
    """Reality gets its word back off a fork that promised too much."""

    def _graduated_dir(self) -> Path:
        state_dir = self.state_dir()
        first = open_session(state_dir)
        draw_a_turn(first)
        first.start_background_evolve(threaded=False)
        graduated = graduated_forks(state_dir)
        self.assertEqual(len(graduated), 1)
        return state_dir

    def test_a_turn_that_measured_well_demotes_nothing(self) -> None:
        state_dir = self._graduated_dir()
        gated_id = str(graduated_forks(state_dir)[0].get("fork_id"))
        second = open_session(state_dir, use_default_encoder=True)
        pre = second.start_pre_evolve(tap(16), PROMPT, threaded=False)
        self.assertEqual(list(second._gated_adopted_forks), [gated_id])
        self.assertFalse(bool(pre.get("clip_skipped")))
        second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        self.assertEqual(progress_rows(state_dir, "finalize", "fork_demoted"), [])
        self.assertEqual(disk_states(state_dir).get(gated_id), STATE_GATED_ACTIVE)

    def test_a_measured_collapse_goes_back_to_maturing_on_disk(self) -> None:
        state_dir = self._graduated_dir()
        gated_id = str(graduated_forks(state_dir)[0].get("fork_id"))
        second = open_session(state_dir)
        second.start_pre_evolve(tap(16), PROMPT, threaded=False)
        self.assertEqual(list(second._gated_adopted_forks), [gated_id])
        # what the 11:41 box measured against a real teacher on that fork
        second.eval_cos = 0.03521
        second.eval_delta_cos = -0.121185
        second.eval_delta_rel_mse_cond = 172.508
        verdict = second._demote_broken_graduations()
        self.assertEqual(list(verdict.get("demoted") or []), [gated_id])
        self.assertIn("delta_cos_cond -0.121185 is under 0.5", str(verdict.get("reason")))
        self.assertIn("delta_rel_mse_cond 172.508 is over 2.0", str(verdict.get("reason")))
        self.assertEqual(second.pool.get(gated_id).state, STATE_MATURING)
        self.assertEqual(disk_states(state_dir).get(gated_id), STATE_MATURING)
        second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        rows = progress_rows(state_dir, "finalize", "fork_demoted")
        self.assertEqual(len(rows), 1)
        self.assertEqual(list(rows[0].get("fork_ids") or []), [gated_id])
        self.assertEqual(str(rows[0].get("to")), STATE_MATURING)

    def test_a_healthy_measured_state_is_not_demoted_by_a_tuned_floor(self) -> None:
        state_dir = self._graduated_dir()
        gated_id = str(graduated_forks(state_dir)[0].get("fork_id"))
        second = open_session(state_dir)
        second.start_pre_evolve(tap(16), PROMPT, threaded=False)
        second.eval_cos = 0.907
        second.eval_delta_cos = 0.994
        second.eval_delta_rel_mse_cond = 0.021
        self.assertEqual(list(second._demote_broken_graduations().get("demoted") or []), [])
        self.assertEqual(second.pool.get(gated_id).state, STATE_GATED_ACTIVE)


if __name__ == "__main__":
    unittest.main()
