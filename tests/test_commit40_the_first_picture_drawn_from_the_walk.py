"""Ship the first picture from a walk that never saw zero point nine.

A bar is a promise about quality, not a licence to throw away the work.  Under
``threshold`` graduation -- the behaviour every turn before this one had -- a
walk that ran out of clock at ``0.5`` drew nothing at all: the picture went back
through the checkpoint's own encoder and the paper has no number for the expert,
because the expert never got to draw.

Three switches change that, and none of them moves by itself:

* ``graduation_mode = "anytime"`` (``XMOE_RW_GRADUATION_MODE``) makes the
  deadline itself the decision.  The best snapshot banked at any chunk edge goes
  back on the bridge, and the row says ``cutoff_reason`` so a reader can tell a
  graduation from a cutoff.  The default stays ``threshold``.
* ``apply_from_first = True`` (``XMOE_RW_APPLY_FROM_FIRST``) moves that same
  cutoff in front of picture one: the seed conditioning is taken, the default
  encoder is released, and the writing window the turn was going to spend anyway
  becomes the walk.  Whatever is best when the clock stops conditions the first
  draw at ``teacher_blend = 0.0``.
* ``use_default_encoder = True`` (``XMOE_RW_USE_DEFAULT_ENCODER``) is the honest
  control leg.  It is deliberately inverted: ON means "ignore the expert, read
  the encoder", which is what makes an A/B of the very same seed possible.

Everything a reviewer needs leaves the turn twice: once as one flat
``[xmoe] jit:`` line per transition, and once as ``eval_trace.jsonl`` carrying
``elapsed_s`` plus the two identification numbers -- ``baseline_unrelated_cos``
(what strangers score in this conditioning space, so a cosine of 0.8 means
something) and ``top1_retrieval_acc`` (whether the expert's own output picks its
own teacher out of the crowd).  The trail is scrubbed before it is written: a
path, a prompt, or a foreign alphabet costs a field, never a picture.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from test_jit_background_evolve import BackgroundTestCase, bg_config
from test_jit_synthesis_session import PNG_MAGIC, tap, tiny_unet_loader
from xmoe_rw import eval_trace as T
from xmoe_rw.jit_replay import MODE_DIRECT
from xmoe_rw.jit_synthesis import (
    APPLY_FROM_FIRST_ENV,
    CUTOFF_TIME_BUDGET,
    GRADUATION_MODE_ANYTIME,
    GRADUATION_MODE_ENV,
    GRADUATION_MODE_THRESHOLD,
    TIME_BUDGET_S_ENV,
    USE_DEFAULT_ENCODER_ENV,
    JitSynthesisSession,
)
from xmoe_rw.l2_fork_pool import STATE_GATED_ACTIVE, STATE_MATURING

#: a bar nobody on this fixture can clear, so any ship is a cutoff
UNGRADUATED = {"bg_evolve_target_cos": 1.0, "bg_evolve_target_pooled": 1.0}
#: a walk long enough to leave the exact-zero floor and short enough to stay
#: far below both bars on a machine twice as fast as this one
WALK_STEPS = 48
APPLY_WINDOW_S = 0.5
#: the tiny fixture's ramp begins at exact zero (the residual is scaled by an
#: alpha that starts at zero), so the floor has to sit under the first steps
#: without sitting under nothing at all
LOW_FLOOR = 0.02
#: anything at or above this is the "graduated" claim, not an anytime ship
BAR = 0.90

KNOBS = (
    GRADUATION_MODE_ENV,
    APPLY_FROM_FIRST_ENV,
    TIME_BUDGET_S_ENV,
    USE_DEFAULT_ENCODER_ENV,
)


def knob_free(case: unittest.TestCase) -> None:
    """Run every leg with the operator's environment out of the way."""
    patcher = mock.patch.dict(os.environ, {}, clear=False)
    patcher.start()
    case.addCleanup(patcher.stop)
    for name in KNOBS:
        os.environ.pop(name, None)


def quality_of(row: Dict[str, Any]) -> float:
    """The worse of the two cosines, which is the one a picture is judged on."""
    cos = float(row["best_cos_at_cutoff"])
    pooled = float(row["best_pooled_at_cutoff"])
    return min(cos, pooled)


class ThresholdGraduationStillRefusesTest(BackgroundTestCase):
    """An opt-in must not move anyone who never opted in."""

    def setUp(self) -> None:
        knob_free(self)

    def test_a_threshold_walk_still_hands_the_card_back_to_the_teacher(self) -> None:
        tmp = self.state_dir()
        cfg = bg_config(
            tmp,
            **UNGRADUATED,
            bg_evolve_max_steps=WALK_STEPS,
            blend_low=LOW_FLOOR,
        )
        session = JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)
        self.draw_one(session)
        status = session.start_background_evolve(threaded=False)

        self.assertEqual(str(status["graduation_mode"]), GRADUATION_MODE_THRESHOLD)
        self.assertNotEqual(status.get("gated"), True)
        self.assertNotEqual(status.get("gated_anytime"), True)
        self.assertEqual(str(status["cutoff_reason"]), CUTOFF_TIME_BUDGET)
        self.assertIn("train_elapsed_s", status)
        self.assertGreaterEqual(float(status["train_elapsed_s"]), 0.0)
        # it still measured itself, so the refusal is a number and not a shrug
        self.assertIsNotNone(status["best_cos_at_cutoff"])
        self.assertLess(float(status["best_cos_at_cutoff"]), BAR)

        record = session.pool.get(session.fork_id)
        assert record is not None
        self.assertEqual(record.state, STATE_MATURING, "threshold graduation earned nothing")


class AnytimeCutoffTest(BackgroundTestCase):
    def setUp(self) -> None:
        knob_free(self)

    def anytime_config(self, tmp: Path, **kw: Any) -> Dict[str, Any]:
        base: Dict[str, Any] = {
            **UNGRADUATED,
            "graduation_mode": GRADUATION_MODE_ANYTIME,
            "bg_evolve_max_steps": WALK_STEPS,
            "blend_low": LOW_FLOOR,
        }
        #: one test wants its own blend floor, so the knobs are merged rather
        #: than written twice in one call
        base.update(kw)
        return bg_config(tmp, **base)

    def test_an_anytime_cutoff_ships_the_best_walk_it_scored(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(
            self.anytime_config(tmp), unet_loader=tiny_unet_loader
        )
        self.draw_one(session)
        status = session.start_background_evolve(threaded=False)

        self.assertEqual(str(status["graduation_mode"]), GRADUATION_MODE_ANYTIME)
        self.assertIs(status.get("gated_anytime"), True)
        self.assertIs(status.get("gated"), True)
        self.assertEqual(str(status["cutoff_reason"]), CUTOFF_TIME_BUDGET)
        self.assertIsNotNone(status["best_cos_at_cutoff"])
        self.assertIsNotNone(status["best_pooled_at_cutoff"])
        # the ship is a cutoff, not a graduation: it is well under the bar
        self.assertLess(quality_of(status), BAR)
        self.assertGreaterEqual(quality_of(status), LOW_FLOOR)
        self.assertEqual(float(status["eval_cos"]), float(status["best_cos_at_cutoff"]))
        self.assertGreater(float(status["train_elapsed_s"]), 0.0)

        record = session.pool.get(session.fork_id)
        assert record is not None
        self.assertEqual(record.state, STATE_GATED_ACTIVE)
        self.assertTrue(record.has_weights, "a cutoff still has to be backed by weights")

    def test_an_anytime_walk_under_the_blend_floor_lets_the_teacher_draw(self) -> None:
        tmp = self.state_dir()
        cfg = self.anytime_config(tmp, blend_low=0.87)
        session = JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)
        self.draw_one(session)
        status = session.start_background_evolve(threaded=False)

        self.assertNotEqual(status.get("gated_anytime"), True)
        self.assertNotEqual(status.get("gated"), True)
        self.assertIn("blend floor", str(status["reason"]))
        record = session.pool.get(session.fork_id)
        assert record is not None
        self.assertEqual(record.state, STATE_MATURING)

    def test_the_inverted_encoder_flag_declines_an_anytime_ship(self) -> None:
        tmp = self.state_dir()
        cfg = self.anytime_config(tmp, use_default_encoder=True)
        session = JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)
        self.draw_one(session)
        status = session.start_background_evolve(threaded=False)

        self.assertEqual(str(status["graduation_mode"]), GRADUATION_MODE_ANYTIME)
        self.assertNotEqual(status.get("gated_anytime"), True)
        self.assertNotEqual(status.get("gated"), True)
        record = session.pool.get(session.fork_id)
        assert record is not None
        self.assertEqual(record.state, STATE_MATURING)

    def test_an_anytime_cutoff_answers_the_next_turn_with_no_encoder(self) -> None:
        tmp = self.state_dir()
        first = JitSynthesisSession(self.anytime_config(tmp), unet_loader=tiny_unet_loader)
        self.draw_one(first)
        fork_id = str(first.fork_id)
        self.assertIs(
            first.start_background_evolve(threaded=False).get("gated_anytime"), True
        )

        assert first.replay_path is not None
        Path(first.replay_path).unlink()

        calls: List[int] = []

        def counting_factory() -> Any:
            calls.append(1)
            raise AssertionError("a cutoff that shipped must not wake the teacher")

        second = JitSynthesisSession(
            self.anytime_config(tmp),
            teacher_factory=counting_factory,
            unet_loader=tiny_unet_loader,
        )
        pre = second.start_pre_evolve(tap(16), "a red fox at dusk")
        self.assertEqual(str(pre["mode"]), MODE_DIRECT)
        self.assertEqual(str(pre["fork_id"]), fork_id)
        self.assertFalse(bool(pre["clip_loaded"]))
        self.assertTrue(bool(pre["clip_skipped"]))

        fin = second.finish_evolve(tap(1, seed=9), "a red fox at dusk", "blurry")
        self.assertEqual(float(fin["teacher_blend"]), 0.0)
        self.assertEqual(int(fin["clip_tensors_read"]), 0)
        row = second.render(out_png=str(tmp / "two.png"))
        self.assertEqual((tmp / "two.png").read_bytes()[:8], PNG_MAGIC)
        self.assertEqual(float(row["teacher_blend"]), 0.0)
        self.assertEqual(calls, [], "the cutoff fork carries the whole next turn")


class ApplyFromFirstTest(BackgroundTestCase):
    def setUp(self) -> None:
        knob_free(self)

    def first_draw_config(self, tmp: Path, **kw: Any) -> Dict[str, Any]:
        base: Dict[str, Any] = {
            **UNGRADUATED,
            "graduation_mode": GRADUATION_MODE_ANYTIME,
            "apply_from_first": True,
            "time_budget_s": APPLY_WINDOW_S,
            "blend_low": LOW_FLOOR,
        }
        base.update(kw)
        return bg_config(tmp, **base)

    def draw_first(self, tmp: Path, **kw: Any) -> JitSynthesisSession:
        session = JitSynthesisSession(
            self.first_draw_config(tmp, **kw), unet_loader=tiny_unet_loader
        )
        session.start_pre_evolve(
            tap(16),
            "a red fox at dusk",
            bootstrap_prompts=["snow on a tin roof", "a lighthouse in the rain"],
        )
        session.finish_evolve(tap(1, seed=9), "a red fox at dusk", "blurry, low detail")
        return session

    def test_picture_one_draws_on_a_walk_that_never_saw_zero_point_nine(self) -> None:
        tmp = self.state_dir()
        session = self.draw_first(tmp)
        fin = session.report()

        self.assertTrue(bool(fin["applied_from_first"]))
        self.assertEqual(float(fin["teacher_blend"]), 0.0)
        self.assertEqual(float(fin["teacher_blend_from_first"]), 0.0)
        self.assertEqual(str(fin["cutoff_reason"]), CUTOFF_TIME_BUDGET)
        self.assertGreater(int(fin["apply_steps"]), 0)
        self.assertTrue(bool(fin["encoder_skipped"]))
        self.assertFalse(bool(fin["default_encoder_forced"]))
        # the teacher really did teach the seed first, then left the card
        self.assertTrue(bool(fin["clip_loaded"]))
        row = {
            "best_cos_at_cutoff": fin["best_cos_at_cutoff"],
            "best_pooled_at_cutoff": fin["best_pooled_at_cutoff"],
        }
        self.assertIsNotNone(row["best_cos_at_cutoff"])
        self.assertIsNotNone(row["best_pooled_at_cutoff"])
        self.assertLess(quality_of(row), BAR, "an anytime ship must not claim a graduation")
        self.assertGreaterEqual(quality_of(row), LOW_FLOOR)
        self.assertEqual(float(fin["eval_cos"]), float(fin["best_cos_at_cutoff"]))

        png = tmp / "one.png"
        drawn = session.render(out_png=str(png))
        self.assertEqual(png.read_bytes()[:8], PNG_MAGIC)
        self.assertEqual(float(drawn["teacher_blend"]), 0.0)
        self.assertTrue(bool(drawn["applied_from_first"]))
        self.assertTrue(bool(drawn["policy"]["apply_from_first"]))
        self.assertEqual(str(drawn["policy"]["graduation_mode"]), GRADUATION_MODE_ANYTIME)
        self.assertFalse(bool(drawn["policy"]["use_default_encoder"]))

    def test_the_control_leg_draws_the_same_seed_through_the_encoder(self) -> None:
        expert = self.state_dir()
        control = self.state_dir()

        leg_expert = self.draw_first(expert).report()
        leg_encoder = self.draw_first(control, use_default_encoder=True).report()

        # the ambitious leg drew with the expert, the control leg with the encoder
        self.assertEqual(float(leg_expert["teacher_blend"]), 0.0)
        self.assertEqual(float(leg_encoder["teacher_blend"]), 1.0)
        self.assertTrue(bool(leg_expert["applied_from_first"]))
        self.assertFalse(bool(leg_encoder["applied_from_first"]))
        self.assertTrue(bool(leg_encoder["blend_gate"].get("forced_by_default_encoder")))
        self.assertIn("default encoder", str(leg_encoder["blend_gate"].get("apply_refused")))
        self.assertTrue(bool(leg_encoder["default_encoder_forced"]))
        self.assertTrue(bool(leg_encoder["clip_loaded"]), "the control leg reads the encoder")

        # what makes the pair comparable: same seed, same teachers, same baseline
        self.assertEqual(
            float(leg_expert["eval"]["baseline_unrelated_cos"]),
            float(leg_encoder["eval"]["baseline_unrelated_cos"]),
        )
        self.assertGreater(
            int(leg_expert["eval"]["n_teacher_prompts"]), 1,
            "the baseline needs unrelated prompts to mean anything",
        )
        self.assertEqual(int(leg_encoder["eval"]["n_teacher_prompts"]),
                         int(leg_expert["eval"]["n_teacher_prompts"]))

    def test_the_environment_knobs_open_the_same_door_as_the_fields(self) -> None:
        tmp = self.state_dir()
        quiet = bg_config(tmp)
        self.assertIs(quiet.apply_from_first_choice(), False)
        self.assertEqual(quiet.graduation_mode_choice(), GRADUATION_MODE_THRESHOLD)

        with mock.patch.dict(
            os.environ,
            {APPLY_FROM_FIRST_ENV: "1", GRADUATION_MODE_ENV: GRADUATION_MODE_ANYTIME},
        ):
            loud = bg_config(tmp)
            self.assertIs(loud.apply_from_first_choice(), True)
            self.assertEqual(loud.graduation_mode_choice(), GRADUATION_MODE_ANYTIME)

        # a field still outranks the environment, in both directions
        with mock.patch.dict(os.environ, {APPLY_FROM_FIRST_ENV: "1"}):
            refused = bg_config(tmp, apply_from_first=False)
            self.assertIs(refused.apply_from_first_choice(), False)

    def test_a_window_of_zero_seconds_ships_the_teacher_and_says_so(self) -> None:
        tmp = self.state_dir()
        with mock.patch.dict(os.environ, {TIME_BUDGET_S_ENV: "0"}):
            #: a field of zero means "ask the environment", and the environment
            #: here says zero -- a window with no window in it
            session = self.draw_first(tmp, time_budget_s=0.0)
        fin = session.report()
        self.assertFalse(bool(fin["applied_from_first"]))
        self.assertEqual(float(fin["teacher_blend"]), 1.0)
        self.assertIn("zero seconds", str(fin["blend_gate"].get("apply_refused")))


class EvalTrailTest(BackgroundTestCase):
    """``eval_trace.jsonl``: one row per transition, publishable, append-only."""

    def setUp(self) -> None:
        knob_free(self)

    def walked_turn(self) -> Dict[str, Any]:
        tmp = self.state_dir()
        session = JitSynthesisSession(
            bg_config(
                tmp,
                **UNGRADUATED,
                graduation_mode=GRADUATION_MODE_ANYTIME,
                apply_from_first=True,
                time_budget_s=APPLY_WINDOW_S,
                blend_low=LOW_FLOOR,
            ),
            unet_loader=tiny_unet_loader,
        )
        session.start_pre_evolve(
            tap(16),
            "a red fox at dusk",
            bootstrap_prompts=["snow on a tin roof", "a lighthouse in the rain"],
        )
        fin = session.finish_evolve(tap(1, seed=9), "a red fox at dusk", "blurry")
        return {"dir": tmp, "fin": fin}

    def test_the_trail_writes_one_json_row_per_transition_with_a_clock(self) -> None:
        run = self.walked_turn()
        rows = T.events_from_file(run["dir"] / T.TRACE_FILE_NAME)
        self.assertGreater(len(rows), 0, "the turn left no paper trail")

        kinds = {str(row.get("kind") or "") for row in rows}
        self.assertIn("collected", kinds, "the seed taking is on the trail")
        self.assertIn("chunk", kinds, "the walk reports its own chunk edges")
        self.assertIn("applied_from_first", kinds, "the switch is on the trail")
        self.assertIn("retrieval", kinds, "the identification numbers are on the trail")

        previous = -1.0
        for row in rows:
            self.assertIsInstance(row.get("elapsed_s"), (int, float))
            elapsed = float(row["elapsed_s"])
            self.assertGreaterEqual(elapsed, 0.0)
            self.assertGreaterEqual(elapsed, previous, "the clock never runs backwards")
            previous = elapsed
            self.assertEqual(int(row.get("v") or 0), T.TRACE_API_VERSION)
            self.assertTrue(str(row.get("event") or ""))

    def test_the_trail_carries_the_baseline_and_the_identification_numbers(self) -> None:
        run = self.walked_turn()
        rows = [
            row
            for row in T.events_from_file(run["dir"] / T.TRACE_FILE_NAME)
            if "baseline_unrelated_cos" in row
        ]
        self.assertGreater(len(rows), 0)
        last = rows[-1]
        baseline = float(last["baseline_unrelated_cos"])
        self.assertGreaterEqual(baseline, -1.0)
        self.assertLessEqual(baseline, 1.0)
        self.assertIn("top1_retrieval_acc", last)
        self.assertGreaterEqual(int(last["n_teacher_prompts"]), 2)
        # the same numbers the caller was handed in the turn report
        self.assertEqual(
            float(run["fin"]["eval"]["baseline_unrelated_cos"]), baseline
        )

    def test_the_trail_holds_no_path_no_prompt_and_no_foreign_alphabet(self) -> None:
        run = self.walked_turn()
        text = (run["dir"] / T.TRACE_FILE_NAME).read_text("utf-8")
        self.assertTrue(text.isascii(), "a published trail is ASCII")
        self.assertNotIn("/", text, "a location never belongs in the trail")
        for word in ("fox", "roof", "lighthouse", "blurry"):
            self.assertNotIn(word, text, "a prompt is not telemetry")
        self.assertNotIn(str(run["dir"]), text, "the state dir is not telemetry either")

    def test_the_trail_appends_and_never_overwrites_what_came_before(self) -> None:
        tmp = self.state_dir()
        first = T.EvalTracer(tmp)
        first.event("one", {"step": 1})
        after_first = (tmp / T.TRACE_FILE_NAME).read_text("utf-8").splitlines()
        second = T.EvalTracer(tmp)
        second.event("two", {"step": 2})
        after_second = (tmp / T.TRACE_FILE_NAME).read_text("utf-8").splitlines()
        self.assertEqual(len(after_first) + 1, len(after_second))
        self.assertEqual(after_second[: len(after_first)], after_first)
        self.assertEqual(json.loads(after_second[-1])["event"], "two")
        self.assertEqual(first.n_events, 1)
        self.assertEqual(second.n_events, 1)

    def test_the_unrelated_baseline_needs_two_prompts(self) -> None:
        import math

        north = [1.0, 0.0, 0.0]
        east = [0.0, 1.0, 0.0]
        self.assertIsNone(T.baseline_unrelated_cos({"only": north}))
        self.assertIsNone(T.baseline_unrelated_cos([north]))
        self.assertAlmostEqual(T.baseline_unrelated_cos([north, north]), 1.0, places=6)
        self.assertAlmostEqual(
            T.baseline_unrelated_cos({"a": north, "b": east}), 0.0, places=6
        )
        # one prompt illustrated nine times must not outvote four prompts once
        mixed = {"a": [north] * 9, "b": east, "c": [0.0, 0.0, 1.0]}
        score = T.baseline_unrelated_cos(mixed)
        self.assertIsNotNone(score)
        self.assertTrue(math.isfinite(float(score or 0.0)))

    def test_a_tie_for_first_is_credited_fractionally(self) -> None:
        north = [1.0, 0.0, 0.0]
        east = [0.0, 1.0, 0.0]
        identical = {"a": north, "b": north, "c": north}
        self.assertAlmostEqual(
            float(T.top1_retrieval_acc(identical, identical) or 0.0), 1.0 / 3.0, places=6
        )
        sharp = {"a": north, "b": east}
        self.assertAlmostEqual(float(T.top1_retrieval_acc(sharp, sharp) or 0.0), 1.0, places=6)
        self.assertIsNone(T.top1_retrieval_acc({"a": north}, {"a": north}))

    def test_a_path_a_prompt_or_a_lie_is_dropped_rather_than_printed(self) -> None:
        clean, dropped = T.sanitize_row(
            {
                "step": 7,
                "cos_cond": 0.8123456789,
                "checkpoint": "models/deep/one.safetensors",
                "prompt": "a red fox at dusk wearing a long grey coat and boots",
                "name": "\u91ce\u826f\u72d0",
                "nan": float("nan"),
                "9b": [0.0, 1.0, 0.0],
                "Nested": {"Deep": {"Deeper": {"Deepest": 1}}},
            }
        )
        self.assertEqual(int(clean["step"]), 7)
        self.assertAlmostEqual(float(clean["cos_cond"]), 0.812346, places=6)
        self.assertNotIn("checkpoint", clean, "a local path never prints")
        self.assertNotIn("name", clean, "a foreign alphabet never prints")
        self.assertNotIn(
            "prompt", clean, "a whole prompt is longer than a telemetry label"
        )
        self.assertIsNone(clean["nan"], "a non-finite number is a null, never a token")
        self.assertEqual(clean["n_9b"], [0.0, 1.0, 0.0], "a numeric key gets a readable prefix")
        self.assertEqual(clean["nested"]["deep"]["deeper"]["deepest"], 1)
        self.assertGreaterEqual(dropped, 3)
        self.assertTrue(T.looks_like_path("./relative/too"))
        self.assertFalse(T.looks_like_path("one.safetensors"))
if __name__ == "__main__":
    unittest.main()
