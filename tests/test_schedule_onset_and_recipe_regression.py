"""A schedule has to start at the picture, and a lesson has to leave the model better.

Two faults from the 11:39 box, one drawn and one trained, and neither was refused
by anything that already existed.

* All six pictures came back deep-fried -- ``final_rms`` 1.648, 34% of the pixels
  clipped -- and the fault sat in the self-written schedule: the adapter multiplied
  its *whole* cumulative table by 0.617 to land the tail on a target, so
  ``alphas_cumprod[0]`` fell from 0.999 to 0.6165 and the first step of the walk was
  already standing at a noise standard deviation of 0.79.  Every gate that existed
  graded the tail -- monotone, inside (0, 1], 1,000 distinct levels, an ordinary
  terminus -- and every one of them waved it through.
  :func:`xmoe_rw.adapter_synth.schedule_onset_problems` grades the head with the
  same arithmetic, and both places a table is now read (the isolated child that
  accepts a candidate and the cache re-check that keeps an old leniency from living
  forever) run it.
* The maturation walk after a PNG retreated on its own lesson for 96 steps: in the
  real trace ``cos_cond`` 0.7689 -> 0.7096 and ``delta_cos_cond`` 0.6977 -> 0.6126,
  chunk by chunk, with a 95 s lesson rewrite in the middle of it and every degraded
  chunk written to SSD on the way.  The stall watch never fired, because it asks
  whether *anything* moved and the lesson's own loss kept moving.  Once
  :data:`xmoe_rw.jit_synthesis.DEFAULT_BG_REGRESSION_CHUNKS` chunks in a row have
  lost both the quality floor and the empty-condition difference while the lesson
  was doing the teaching, :meth:`xmoe_rw.jit_synthesis.JitSynthesisSession._bg_rollback_to_best`
  puts the walk back on the weights it scored best and hands the rest of the budget
  to the built-in loss.

Requiring *both* halves to fall is what keeps a healthy walk alone: one climbing
toward its answer dips the raw cosine on the way up all the time, and the second
test class pins exactly that case.  The referee never moved -- ``_bg_probe`` still
grades the walk with built-in maths -- so what is stubbed below is the referee's
*report*, not its arithmetic, and the fingerprint check is what proves a rollback
really put the bytes back.

CPU only: no card, no server, no real checkpoint.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_adapter_schedule_and_ctx_guards import scaled_linear_betas
from test_adapter_synth import GOOD, tiny_checkpoint
from test_fork_swiglu_production_integration import (
    BOOTSTRAP_PROMPTS,
    BiasTeacher,
    DeterministicTestCase,
    PROMPT,
    SEED,
    bg_config,
    chunk_rows,
)
from test_jit_synthesis_session import tap, tiny_unet_loader
from test_warm_fork_and_distill_synth import GOOD_RECIPE
from xmoe_rw import adapter_synth as A
from xmoe_rw import distill_synth as DS
from xmoe_rw.jit_replay import REPLAY_STATE_FILENAME, JitReplayBuffer
from xmoe_rw.jit_synthesis import DEFAULT_BG_REGRESSION_CHUNKS, JitSynthesisSession

#: nothing a model can be blamed for, so a refusal stays a refusal on any checkpoint
ANSWER_WORDS = ("SDXL", "sdxl", "Illustrious", "illustrious", "scaled_linear")
ANSWER_NUMBERS = ("0.00085", "0.012", "0.99915", "0.00466", "0.0045")

_HEAD, _REST = GOOD.split("def make_schedule", 1)
_TAIL = _REST.split("def build_extra_cond", 1)
assert _HEAD and len(_TAIL) == 2, "the good fixture lost the two hooks this joins around"

#: the 11:39 answer, restated around the good file so nothing else can excuse it: an
#: ordinary scaled-linear ramp, then one constant multiplied over every entry
_SCALING_BODY = '''def make_schedule(num_steps, total_timesteps=1000):
    table = []
    prod = 1.0
    last = int(total_timesteps) - 1
    low = math.sqrt(0.00085)
    high = math.sqrt(0.012)
    for index in range(int(total_timesteps)):
        point = float(index) / float(last) if last > 0 else 0.0
        beta = (low + (high - low) * point) ** 2
        prod *= (1.0 - beta)
        table.append(prod)
    scale = 0.617
    return [value * scale for value in table]


'''
FRIED_SCALE = _HEAD + _SCALING_BODY + "def build_extra_cond" + _TAIL[1]


#: ``GOOD_RECIPE`` is another file's fixture, and on a bridge this close to its own
#: answer its float32 cosine lands one bit past 1.0 -- the contract then retires the
#: lesson at step one of the walk and there is no lesson left to blame.  Clamping the
#: two numbers it reports, and nothing else about it, is what lets this file ask the
#: question it is really asking: what happens to a walk a healthy lesson is teaching
#: in the wrong direction.
TEACHING_RECIPE = GOOD_RECIPE.replace(
    'return {"loss": loss, "cos_cond": cc, "cos_pooled": cp}',
    'return {\n'
    '        "loss": loss,\n'
    '        "cos_cond": min(1.0, max(-1.0, cc)),\n'
    '        "cos_pooled": min(1.0, max(-1.0, cp)),\n'
    '    }',
)


def fried_table(steps: int = 1000, factor: float = 0.617) -> List[float]:
    """The real multiplier, applied to the healthy table the gates already pass."""
    return [float(value) * float(factor) for value in scaled_linear_betas(0.00085, 0.012, steps)]


class ScheduleOnsetTest(unittest.TestCase):
    """The head of a cumulative table is a noise level, and it can be read."""

    def test_the_multiplier_that_fried_the_box_is_refused_by_the_head(self) -> None:
        table = fried_table()
        self.assertAlmostEqual(0.61647555, table[0], places=9)
        # every gate that existed before this one is shown to have passed it
        self.assertEqual([], A.schedule_problems(table, 1000))
        self.assertEqual([], A.schedule_noise_problems(table, 1000))
        problems = A.schedule_onset_problems(table, 1000)
        self.assertEqual(1, len(problems), msg=str(problems))
        joined = " ".join(problems)
        self.assertIn("alphas_cumprod[0] = 0.6165", joined)
        self.assertIn(f"under {A.ALPHA_BAR_START_FLOOR:.2f}", joined)
        self.assertIn(f"{A.sigma_from_alpha_bar(table[0]):.3g}", joined)
        self.assertIn("Never rescale", joined)

    def test_the_floor_is_a_floor_and_not_a_style_preference(self) -> None:
        """Healthy heads pass, the floor itself passes, a hair under it does not."""
        for table in (
            scaled_linear_betas(0.00085, 0.012),
            scaled_linear_betas(1e-4, 2e-2),
            [1.0] * 1000,
        ):
            self.assertEqual([], A.schedule_onset_problems(table, 1000),
                             msg=f"head {table[0]:.6f}")
        for head in (A.ALPHA_BAR_START_FLOOR, 0.999, 1.0):
            table = scaled_linear_betas(0.00085, 0.012)
            table[0] = float(head)
            self.assertEqual([], A.schedule_onset_problems(table, 1000), msg=str(head))
        for head in (0.9499, 0.6165, 0.2144):
            table = scaled_linear_betas(0.00085, 0.012)
            table[0] = float(head)
            self.assertTrue(A.schedule_onset_problems(table, 1000), msg=str(head))

    def test_a_probe_that_cannot_be_graded_stays_quiet(self) -> None:
        """A short, ragged or unreadable table is another gate's problem."""
        self.assertEqual([], A.schedule_onset_problems([], 1000))
        self.assertEqual([], A.schedule_onset_problems(["warm"] * 1000, 1000))
        self.assertEqual([], A.schedule_onset_problems([float("nan")] * 1000, 1000))
        self.assertEqual([], A.schedule_onset_problems([0.1] * 50, 1000),
                         "a table the wrong length is the length gate's complaint")
        for head in (0.0, -1.0, 1.5, float("inf")):
            self.assertEqual([], A.schedule_onset_problems([head] * 1000, 1000),
                             msg=str(head))

    def test_the_refusal_carries_the_measured_numbers_and_no_models_answer(self) -> None:
        joined = " ".join(A.schedule_onset_problems(fried_table(), 1000))
        self.assertIn(f"{fried_table()[0]:.4f}", joined)
        for word in ANSWER_WORDS + ANSWER_NUMBERS:
            self.assertNotIn(word, joined, msg=f"{word!r} in {joined!r}")

    def test_the_isolated_child_grades_the_head_too(self) -> None:
        tmp = self.workspace()
        summary = A.inspect_checkpoint_summary(tiny_checkpoint(tmp, name="onset-good.safetensors"))
        summary["cross_attention_widths"] = [2048]
        verdict = A.run_isolated_checks(GOOD, header_summary=summary)
        self.assertTrue(bool(verdict["ok"]), msg=str(verdict["errors"]))
        named = {str(row.get("name")): row for row in verdict["checks"]}
        self.assertIn("schedule_onset", named)
        self.assertTrue(bool(named["schedule_onset"]["ok"]), msg=str(named["schedule_onset"]))

        tmp2 = self.workspace()
        verdict = A.run_isolated_checks(
            FRIED_SCALE,
            header_summary=A.inspect_checkpoint_summary(
                tiny_checkpoint(tmp2, name="onset-fried.safetensors")),
        )
        self.assertFalse(bool(verdict["ok"]), msg=str(verdict["checks"]))
        joined = " ".join(str(item) for item in verdict["errors"])
        self.assertIn("schedule_onset", joined)
        self.assertIn("alphas_cumprod[0] = 0.6165", joined)

    def test_a_cached_scaled_table_loses_its_cache_to_the_head(self) -> None:
        tmp = self.workspace()
        fried = tmp / "fried-adapter.py"
        fried.write_text(FRIED_SCALE, encoding="utf-8")
        complaint = A.cached_schedule_complaint(fried)
        self.assertTrue(complaint, msg="a cached 0.6165 head must cost a repair round")
        self.assertIn("alphas_cumprod[0]", complaint)
        good = tmp / "good-adapter.py"
        good.write_text(GOOD, encoding="utf-8")
        self.assertEqual("", A.cached_schedule_complaint(good))

    def workspace(self) -> Path:
        """A throwaway directory that is gone before the next test starts."""
        made = Path(tempfile.mkdtemp(prefix="xmoe-onset-"))
        self.addCleanup(shutil.rmtree, made, True)
        return made


def progress_rows(state_dir: Path, event: str) -> List[Dict[str, Any]]:
    """Every ``phase=bg_evolve event=<event>`` row this state wrote."""
    trail = state_dir / "eval_trace.jsonl"
    rows: List[Dict[str, Any]] = []
    if not trail.exists():
        return rows
    for line in trail.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("phase") == "bg_evolve" and row.get("event") == event:
            rows.append(row)
    return rows


def weight_fingerprint(bank: Any) -> str:
    """A hash of the live bridge, so "restored" can be proven and not asserted."""
    payload = bank.tensor_payload()
    blob = b"".join(
        value.detach().to("cpu", torch.float32).contiguous().numpy().tobytes()
        for _name, value in sorted(payload.items())
    )
    return hashlib.sha256(blob).hexdigest()


def scored(cos_cond: float, cos_pooled: float, delta_cos_cond: float,
           delta_cos_pooled: float, delta_rel_mse_cond: float,
           loss: float) -> Dict[str, Any]:
    """A referee report in the shape :meth:`_bg_probe` hands back."""
    return {
        "loss": float(loss),
        "cos_cond": float(cos_cond),
        "cos_pooled": float(cos_pooled),
        "delta_cos_cond": float(delta_cos_cond),
        "delta_cos_pooled": float(delta_cos_pooled),
        "delta_rel_mse_cond": float(delta_rel_mse_cond),
        "quality": min(float(cos_cond), float(cos_pooled)),
    }


#: the 11:39 retreat: one row per chunk of eight steps, the quality floor AND the
#: empty-condition difference falling together, which is the shape the historic
#: stall watch is blind to.  The fixture's reported loss falls on purpose: the
#: stall watch counts a falling loss as progress, so a fixture that copied the
#: real rise (3.1006 -> 3.7229 over twelve chunks) would be stopped by the old
#: patience path and the guard below would never be reached on its own.  The
#: guard reads the two cosines, so the direction of that loss is none of its
#: business either way.
RETREAT: Tuple[Dict[str, Any], ...] = (
    scored(0.768916, 0.781250, 0.697745, 0.714844, 0.281250, 3.300000),
    scored(0.764000, 0.776000, 0.690000, 0.707031, 0.289062, 3.280000),
    scored(0.759800, 0.771000, 0.685800, 0.703125, 0.296875, 3.260000),
    scored(0.755356, 0.766602, 0.680988, 0.699219, 0.304688, 3.240000),
    scored(0.743200, 0.755005, 0.671200, 0.691406, 0.312500, 3.220000),
    scored(0.730472, 0.742188, 0.644437, 0.664062, 0.320312, 3.200000),
    scored(0.722000, 0.734000, 0.638000, 0.656250, 0.328125, 3.180000),
    scored(0.715000, 0.728000, 0.632000, 0.650000, 0.335938, 3.160000),
)

#: what a guarded walk sees: the same retreating chunks up to the cut, then the two
#: chunks it gets to keep after it has been put back on step 8 and handed the
#: built-in loss.  The referee answers a fingerprint it has already scored with the
#: number it scored it at, so the rollback itself re-reads ``RETREAT[0]`` rather
#: than a next value -- the cut itself lands on the sixth chunk, because a chunk
#: below the rate the lesson named is patience, not evidence.
HANDED_BACK: Tuple[Dict[str, Any], ...] = RETREAT[:6] + (
    scored(0.780000, 0.792000, 0.720000, 0.740000, 0.270000, 3.140000),
    scored(0.790000, 0.800000, 0.750000, 0.760000, 0.260000, 3.080000),
)

#: a walk that is working: the raw cosine dips on the way up while the
#: empty-condition difference runs up behind it, which is the one shape the guard
#: must never touch
CLIMB: Tuple[Dict[str, Any], ...] = (
    scored(0.760000, 0.790000, 0.430000, 0.470000, 0.390000, 3.400000),
    scored(0.755000, 0.788000, 0.520000, 0.560000, 0.360000, 3.320000),
    scored(0.750000, 0.786000, 0.610000, 0.650000, 0.330000, 3.240000),
    scored(0.746000, 0.784000, 0.690000, 0.730000, 0.300000, 3.160000),
)

#: ``BG_CHUNK_STEPS`` of a walk, so the step a chunk lands on is written once here
CHUNK_STEPS = 8


class BackgroundRetreatCase(DeterministicTestCase):
    """One drawn turn, a lesson handed in by hand, and a referee on a script."""

    def draw(self, cfg: Any) -> JitSynthesisSession:
        session = JitSynthesisSession(
            cfg, teacher_factory=BiasTeacher, unet_loader=tiny_unet_loader
        )
        session.start_pre_evolve(
            tap(16),
            PROMPT,
            bootstrap_prompts=list(BOOTSTRAP_PROMPTS),
            threaded=False,
        )
        session.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        return session

    def hand_in_lesson(self, session: JitSynthesisSession) -> None:
        """Put :data:`TEACHING_RECIPE` in front of the walk without grading it in a child.

        The lint and the isolated run are another file's subject; what matters here
        is that the steps really are taught by a lesson, so the retreat has a
        teacher to blame and the guard has a chunk it is allowed to speak about.
        """
        target = Path(session.state_dir or ".") / DS.RECIPE_FILE
        target.write_text(TEACHING_RECIPE, encoding="utf-8")
        handle = DS.RecipeHandle(DS.load_recipe_module(target), {"source": "handed in"})
        session._recipe_row = {"source": "handed in", "used": True}
        session.resolve_recipe_pair = lambda **kw: (handle, {})  # type: ignore[method-assign]

    def script_referee(
        self, session: JitSynthesisSession, curve: Sequence[Dict[str, Any]]
    ) -> List[Tuple[str, Dict[str, Any]]]:
        """Replace only the *report* of :meth:`_bg_probe`, keyed on the live bridge.

        Each chunk walks the weights somewhere new, so a fresh fingerprint reads the
        next line of the curve; a fingerprint the referee has already scored answers
        with the number it was scored at.  A rollback that really restored the bytes
        therefore reports the best chunk's number again, and that is the assertion
        the whole class rests on -- not a stub that says "restored" because it was
        counting calls.
        """
        plays: List[Tuple[str, Dict[str, Any]]] = []
        scored_rows: Dict[str, Dict[str, Any]] = {}

        def probe() -> Dict[str, Any]:
            key = weight_fingerprint(session.bank)
            row = scored_rows.get(key)
            if row is None:
                row = dict(curve[min(len(scored_rows), len(curve) - 1)])
                scored_rows[key] = row
            session.eval_cos = row["cos_cond"]
            session.eval_cos_pooled = row["cos_pooled"]
            plays.append((key, row))
            return dict(row)

        session._bg_probe = probe  # type: ignore[method-assign]
        return plays

    def watch_ledger(
        self, session: JitSynthesisSession, event: str
    ) -> List[Dict[str, float]]:
        """Read the ledger the moment ``event`` is announced, from inside the walk.

        The guard's promise is not only that the bridge moves back; it is that the
        number the next chapter quotes moves back with it, in this process and on
        SSD.  Sampling both at the announce is the only way to see the order.
        """
        seen: List[Dict[str, float]] = []
        real = session._progress

        def spy(phase: str, name: str, **kw: Any) -> Any:
            if str(name) == event:
                ledger = JitReplayBuffer.load(
                    Path(session.state_dir or ".") / REPLAY_STATE_FILENAME
                )
                seen.append(
                    {
                        "session": float(session.eval_delta_cos or 0.0),
                        "ledger": float(ledger.last_delta_cos or 0.0),
                    }
                )
            return real(phase, name, **kw)

        session._progress = spy  # type: ignore[method-assign]
        return seen

    def taught_by(self, session: JitSynthesisSession) -> List[bool]:
        """Per chunk: was that chunk carried by the built-in maths?"""
        marks: List[bool] = []
        real = session._train

        def spy(*args: Any, **kw: Any) -> Any:
            marks.append(kw.get("recipe") is None)
            return real(*args, **kw)

        session._train = spy  # type: ignore[method-assign]
        return marks

    def retreat_config(self, state_dir: Path, **kw: Any) -> Any:
        base: Dict[str, Any] = {
            "distill_mode": DS.MODE_AUTO,
            "bootstrap_steps": 24,
            "evolve_steps": 4,
            "finish_steps": 3,
            "bg_evolve_max_steps": 48,
            "bg_evolve_budget_s": 60.0,
            # a bar this scripted walk never clears, so nothing graduates and the
            # only thing that can speak is the regression guard
            "bg_evolve_target_cos": 1.0,
            "bg_evolve_target_pooled": 1.0,
            # the held-out question is the next file's subject; this one is about
            # where a retreating walk is put back, so the referee stays scripted
            "generalisation_gate": False,
            # The divergence watch was written after this file, and it grades the
            # same chunk for a loss that ran away from the loss it started on.  This
            # fixture's lesson does exactly that inside every chunk -- 2e-06 -> 3.3
            # on the first, then 0.169232 -> 3.28 out of the restored weights -- so
            # it retires the lesson at step 8 and the regression guard under test
            # here never gets to speak at all.  A ratio of zero turns that one
            # reading off (chunk_divergence_verdict only trusts a positive ratio);
            # the divergence watch itself stays pinned, on the real 07:20 numbers,
            # in test_graduation_requires_generalisation_and_retarget.py:235-263.
            "bg_divergence_loss_ratio": 0.0,
        }
        base.update(kw)
        return bg_config(state_dir, **base)


class RetreatGuardTest(BackgroundRetreatCase):
    def test_a_retreating_walk_is_put_back_on_the_best_it_ever_scored(self) -> None:
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        session = self.draw(self.retreat_config(tmp, bg_evolve_max_steps=64))
        self.hand_in_lesson(session)
        plays = self.script_referee(session, HANDED_BACK)
        ledger = self.watch_ledger(session, "regressed")

        status = session.start_background_evolve(threaded=False)
        self.assertTrue(bool(status.get("started")), msg=f"no walk ran: {status}")

        walked = chunk_rows(tmp)
        self.assertEqual(
            64 // CHUNK_STEPS,
            len(walked),
            msg=f"the walk was cut somewhere other than the guard: {[r['step'] for r in walked]}",
        )
        # the retreat really was retreating right up to the cut, on both scores
        slipping = [row for row in walked if int(row["step"]) <= 48]
        self.assertEqual(6, len(slipping))
        deltas = [float(row["delta_cos_cond"]) for row in slipping]
        cosines = [float(row["cos_cond"]) for row in slipping]
        for older, newer in zip(deltas, deltas[1:]):
            self.assertLess(newer, older, msg=str(deltas))
        for older, newer in zip(cosines, cosines[1:]):
            self.assertLess(newer, older, msg=str(cosines))

        cut = progress_rows(tmp, "regressed")
        self.assertEqual(1, len(cut), msg=str(cut))
        row = cut[0]
        # three retreating chunks in a row, and not one chunk before the walk has
        # reached the rate its lesson named: 8 / 16 / 24 are patience, so the first
        # counted slip is step 32 and the third -- the cut -- is step 48
        self.assertEqual(48, int(row["step"]))
        self.assertEqual(8, int(row["rolled_back_to_step"]))
        self.assertIs(True, row["restored"])
        self.assertEqual("builtin", str(row["loss_source"]))
        self.assertAlmostEqual(RETREAT[0]["cos_cond"], float(row["cos_cond"]), places=6)
        self.assertAlmostEqual(
            RETREAT[0]["delta_cos_cond"], float(row["delta_cos_cond"]), places=6
        )

        # The bridge is standing on the bytes it scored at step 8 again, which is
        # the difference between a rollback and a note saying sorry: the referee was
        # asked about the cut chunk and answered with step 8's fingerprint.
        self.assertGreaterEqual(len(plays), 7, msg=str(len(plays)))
        self.assertEqual(plays[0][0], plays[6][0])
        self.assertAlmostEqual(
            RETREAT[0]["delta_cos_cond"], float(plays[6][1]["delta_cos_cond"]), places=6
        )

        # ... and the number the next chapter quotes is the restored one, in this
        # process and in the file, at the moment the guard announced the cut.
        self.assertEqual(1, len(ledger), msg=str(ledger))
        self.assertAlmostEqual(
            RETREAT[0]["delta_cos_cond"], ledger[0]["session"], places=6
        )
        self.assertAlmostEqual(
            RETREAT[0]["delta_cos_cond"], ledger[0]["ledger"], places=6
        )
        # the walk went on from there and finished better than the chunk it cut
        self.assertAlmostEqual(
            HANDED_BACK[-1]["delta_cos_cond"], float(session.eval_delta_cos or 0.0), places=6
        )

    def test_a_cut_walk_hands_the_rest_of_its_budget_to_the_builtin_loss(self) -> None:
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        session = self.draw(self.retreat_config(tmp, bg_evolve_max_steps=72))
        self.hand_in_lesson(session)
        self.script_referee(session, HANDED_BACK)
        taught = self.taught_by(session)

        session.start_background_evolve(threaded=False)

        # nine chunks: the six the retreating lesson taught, then the three carried
        # by the built-in maths the guard fell back to, and no second cut
        self.assertEqual([False] * 6 + [True] * 3, taught)
        self.assertEqual(1, len(progress_rows(tmp, "regressed")))

    def test_a_walk_the_guard_is_switched_off_is_left_alone(self) -> None:
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        session = self.draw(self.retreat_config(tmp, bg_regression_guard=False))
        self.hand_in_lesson(session)
        self.script_referee(session, RETREAT)
        taught = self.taught_by(session)
        session.start_background_evolve(threaded=False)

        self.assertEqual([], progress_rows(tmp, "regressed"))
        walked = chunk_rows(tmp)
        self.assertEqual(48 // CHUNK_STEPS, len(walked))
        # the same lesson, the same retreat, and no hand-back: the degraded chunk is
        # what gets kept, which is the harm the guard exists to stop
        self.assertEqual([False] * len(walked), taught)
        self.assertAlmostEqual(
            RETREAT[len(walked) - 1]["delta_cos_cond"],
            float(session.eval_delta_cos or 0.0),
            places=6,
        )

    def test_a_walk_climbing_to_its_answer_is_never_touched(self) -> None:
        """Only a chunk that lost *both* scores counts, and this one never does."""
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        session = self.draw(self.retreat_config(tmp, bg_evolve_max_steps=32))
        self.hand_in_lesson(session)
        self.script_referee(session, CLIMB)
        taught = self.taught_by(session)

        session.start_background_evolve(threaded=False)

        walked = chunk_rows(tmp)
        self.assertEqual(len(CLIMB), len(walked), msg=str(walked))
        self.assertEqual([], progress_rows(tmp, "regressed"))
        # the lesson kept teaching every chunk, so the guard had every chance to
        # speak on a walk it is not allowed to interrupt
        self.assertEqual([False] * len(CLIMB), taught)
        # the raw cosine really was going the wrong way while the walk improved, so
        # a guard that watched one score alone would have cut this one too
        cosines = [float(row["cos_cond"]) for row in walked]
        self.assertLess(cosines[-1], cosines[0])
        deltas = [float(row["delta_cos_cond"]) for row in walked]
        self.assertGreater(deltas[-1], deltas[0])

    def test_the_guard_needs_a_lesson_that_was_doing_the_teaching(self) -> None:
        """A walk already running on built-in maths keeps its historic patience."""
        self.assertEqual(3, DEFAULT_BG_REGRESSION_CHUNKS)
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        session = self.draw(self.retreat_config(tmp, distill_mode=DS.MODE_OFF))
        self.script_referee(session, RETREAT)
        taught = self.taught_by(session)
        session.start_background_evolve(threaded=False)

        self.assertEqual([], progress_rows(tmp, "regressed"))
        walked = chunk_rows(tmp)
        self.assertEqual([True] * len(walked), taught)


if __name__ == "__main__":
    unittest.main()
