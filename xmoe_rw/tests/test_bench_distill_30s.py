"""Ten seconds on a host, four ideas, and a score no constant can buy.

The 8002 rerun settled *what* a distilled conditioning bridge owes a picture and
left *how fast* it can be taught open.  Two chapter prompts drew the same fixed
sepia line art while the scorecard read ``cos_cond 0.777``, and it was right to:
a teacher row pays most of its cosine for the parts every prompt shares -- the
anchor slot, the padding rows, the high-norm half of the feature axis -- so an
answer that only returns the mean of the buffer looks healthy and paints
nothing.  ``experiments/bench_distill_30s.py`` races four answers against one
wall-clock and grades all four on the production scorecard; what follows fixes
that race, so the table cannot later be read as a method that learned to write
its own numbers.

Three things are pinned here, and none of them is a model dimension:

* the fixture measures the three measured pathologies -- one slot worth seven
  times the rest, a padding tail identical for every prompt (so exactly zero
  against ``T_empty`` there), two halves of the feature axis 1.5x apart -- and
  a constant answer that reads ``cos_cond`` 0.986 on it is refused by the
  production gate at ``delta_cos_cond`` ~0;
* the three arms proposed against it (closed-form residual ridge, ridge plus a
  zero-initialised residual MLP, ridge plus a fork-shaped SwiGLU) each clear the
  gate on the difference alone and retrieve their own scene for every question,
  while the bridge this repository ships today, trained on the same pairs for
  the same seconds, does not;
* a fit answers inside the budget it was handed, the command line reports
  numbers rather than prompts or paths, and mode 2 stays shut until asked;
* which weights an arm ships is graded on both halves of the answer at once,
  so a peak on ``cond`` bought with a hole in ``pooled`` cannot be shipped;
* the walk's output basis is swept from what a prompt *adds* on both halves, so
  a direction the ``T_empty`` anchor already ships never eats the pooled share
  of its rank, and how large that shared row is changes no answer at all.
"""

from __future__ import annotations

import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "experiments", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

import bench_distill_30s as CLI
from xmoe_rw import distill_bench_methods as bench

#: one method's wall-clock in these tests: enough for the closed form to solve
#: and for a residual block to take real steps, short enough that the whole file
#: answers on a host with no card in the slot
BUDGET_S = 1.0

#: the three arms this bench exists to judge; the fourth is the thing they replace
PROPOSED: Tuple[str, ...] = (
    "residual_ridge",
    "ridge_plus_residual_mlp",
    "ridge_plus_fork_swiglu",
)

#: what an arm has to clear on the difference alone -- above the production
#: gate's own 0.75, so a pass here is a pass the live turn would also grant
DELTA_FLOOR = 0.9

#: how far a fit may overrun the clock it was handed: one step's worth of slack,
#: because a method that only checks the clock between steps is honest, and one
#: that overruns by 5x is not
OVERRUN_FACTOR = 2.0


def fixture(pairs: int = bench.DEFAULT_FIXTURE_PAIRS) -> Tuple[List[Any], Any]:
    """The bias-heavy host fixture: pairs and their ``T_empty``."""
    return bench.synthetic_bias_pairs(n_pairs=pairs)


def rows_of(pairs: List[Any]) -> List[Dict[str, Any]]:
    return bench.teacher_rows(pairs)[1]


def mean_answer(pairs: List[Any]) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """The collapse the box shipped: every question answered with the mean."""
    rows = rows_of(pairs)
    cond = torch.stack([row["cond"] for row in rows], dim=0).mean(dim=0)
    pooled = torch.stack([row["pooled"] for row in rows], dim=0).mean(dim=0)
    return [(cond.unsqueeze(0), pooled.reshape(1, -1)) for _ in rows]


def fit_and_score(name: str, pairs: List[Any], baseline: Any, budget_s: float = BUDGET_S) -> Dict[str, Any]:
    method = bench.build_method(name)
    report = method.fit(pairs, baseline, budget_s=float(budget_s), device="cpu")
    score = bench.evaluate(method, pairs, baseline=baseline)
    return {"report": report, "score": score, "method": method}


_FITTED: Dict[str, Dict[str, Any]] = {}


def _walk(node: Any) -> List[Any]:
    """Every leaf of a report, so a leak anywhere in it is caught by name."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield str(key)
            yield from _walk(value)
    elif isinstance(node, (list, tuple)):
        for value in node:
            yield from _walk(value)
    else:
        yield node


def fitted(name: str, budget_s: float = BUDGET_S) -> Dict[str, Any]:
    """One fit per arm, shared by every test that asks the same question.

    The fixture is seeded, so the arm every test reads is the arm the bench
    printed; refitting it four times would only make the file slower and the
    comparison harder to read.
    """
    if name not in _FITTED:
        pairs, baseline = fixture()
        _FITTED[name] = fit_and_score(name, pairs, baseline, budget_s=budget_s)
    return _FITTED[name]


class FixtureMeasuresThePathology(unittest.TestCase):
    """The fixture has to fail the way the measured teacher row failed."""

    def test_one_slot_and_one_band_carry_the_row(self) -> None:
        pairs, baseline = fixture()
        diagnostics = bench.summarise_pairs(pairs, baseline)
        self.assertEqual(diagnostics["n_pairs"], bench.DEFAULT_FIXTURE_PAIRS)
        self.assertEqual(diagnostics["distinct_prompts"], bench.DEFAULT_FIXTURE_PAIRS)
        self.assertTrue(
            diagnostics["baseline_present"], msg="a fixture without T_empty measures nothing"
        )
        self.assertGreaterEqual(
            diagnostics["first_position_energy_ratio_raw"],
            3.0,
            msg="no slot dominates the raw row, so a constant cannot look healthy here",
        )
        self.assertLess(
            diagnostics["first_position_energy_ratio_delta"],
            diagnostics["first_position_energy_ratio_raw"] / 2.0,
            msg="the shared anchor slot did not cancel out of the difference",
        )
        band = diagnostics["cond_band_rms_ratio"]
        self.assertIsNotNone(band)
        self.assertGreaterEqual(band, 1.2, msg="the two halves of the feature axis are not 1.5x apart")
        self.assertLessEqual(band, 1.9, msg="the band drifted past what a real row was measured at")

    def test_the_padding_tail_is_identical_and_exactly_zero_against_the_empty_row(self) -> None:
        pairs, baseline = fixture()
        geometry = bench.read_geometry(pairs)
        rows = rows_of(pairs)
        base_cond, _ = bench.baseline_matrices(baseline, geometry)
        self.assertIsNotNone(base_cond)
        padding = bench.DEFAULT_FIXTURE_PAD_TOKENS
        stacked = torch.stack([row["cond"] for row in rows], dim=0)
        first_tail = stacked[0, -padding:, :]
        self.assertTrue(
            torch.allclose(stacked[:, -padding:, :], first_tail.unsqueeze(0).expand_as(stacked[:, -padding:, :])),
            msg="a padding row changed between prompts, so it is not a shared constant",
        )
        delta = stacked - base_cond.unsqueeze(0)
        self.assertTrue(
            torch.allclose(delta[:, -padding:, :], torch.zeros_like(delta[:, -padding:, :])),
            msg="a prompt was credited with changing what nothing means",
        )
        self.assertGreater(
            float(delta[:, :-padding].pow(2).mean().sqrt().item()),
            0.0,
            msg="no prompt carries any difference at all on this fixture",
        )

    def test_the_fixture_answers_any_shape_it_is_asked_for(self) -> None:
        pairs, baseline = bench.synthetic_bias_pairs(
            n_pairs=3, d_in=9, n_tokens=5, cond_dim=7, pooled_dim=3, seed=5
        )
        geometry = bench.read_geometry(pairs)
        self.assertEqual(geometry["d_in"], 9, msg="a tap width was hardcoded somewhere")
        self.assertEqual(geometry["n_tokens"], 5)
        self.assertEqual(geometry["cond_dim"], 7)
        self.assertEqual(geometry["pooled_dim"], 3, msg="a pooled width was hardcoded somewhere")
        fitted = fit_and_score("residual_ridge", pairs, baseline, budget_s=0.2)
        self.assertGreaterEqual(float(fitted["score"]["delta_cos_cond"]), DELTA_FLOOR)


class ConstantAnswerIsRefused(unittest.TestCase):
    """A mean vector reads healthy and must not be allowed through the gate."""

    def test_a_shared_constant_scores_high_raw_and_zero_difference(self) -> None:
        pairs, baseline = fixture()
        score = bench.evaluate(mean_answer(pairs), pairs, baseline=baseline)
        self.assertIsNotNone(score["cos_cond"])
        self.assertGreaterEqual(
            float(score["cos_cond"]), 0.9, msg="the raw cosine stopped being the flattering measure"
        )
        self.assertLessEqual(
            float(score["delta_cos_cond"]),
            0.1,
            msg="a constant answer is being paid for the part only a prompt explains",
        )
        self.assertGreaterEqual(
            float(score["cos_cond"]) - float(score["delta_cos_cond"]),
            0.5,
            msg="the two measures moved together, so one of them is not measuring",
        )
        self.assertLess(float(score["top1_retrieval_acc"]), 1.0)

    def test_the_production_gate_refuses_that_answer(self) -> None:
        pairs, baseline = fixture()
        score = bench.evaluate(mean_answer(pairs), pairs, baseline=baseline)
        verdict = bench.gate_for(score, bench.distinct_prompts(pairs))
        self.assertFalse(verdict["passed"], msg="blend 0.0 would have been granted to a constant")
        self.assertIn("delta", str(verdict["reason"]))


class ProposedArmsTeachThePrompt(unittest.TestCase):
    """The three ideas have to earn the gate on the difference, not on the norm."""

    def test_each_arm_clears_the_gate_and_retrieves_its_own_scene(self) -> None:
        pairs = fixture()[0]
        for name in PROPOSED:
            with self.subTest(method=name):
                score = fitted(name)["score"]
                self.assertGreaterEqual(
                    float(score["delta_cos_cond"]), DELTA_FLOOR, msg=f"{name} never learned the prompt part"
                )
                self.assertGreaterEqual(float(score["delta_cos_pooled"]), DELTA_FLOOR)
                self.assertEqual(
                    float(score["top1_retrieval_acc"]),
                    1.0,
                    msg=f"{name} answers two questions with the same picture",
                )
                verdict = bench.gate_for(score, bench.distinct_prompts(pairs))
                self.assertTrue(verdict["passed"], msg=f"{name} failed the gate it was built to pass")

    def test_the_answers_for_two_prompts_are_two_different_pictures(self) -> None:
        pairs, baseline = fixture()
        geometry = bench.read_geometry(pairs)
        base_cond, base_pooled = bench.baseline_matrices(baseline, geometry)
        self.assertIsNotNone(base_pooled)
        for name in PROPOSED:
            with self.subTest(method=name):
                answers = bench.predictions_of(fitted(name)["method"], pairs, baseline)
                left = answers[0][0].reshape(-1) - base_cond.reshape(-1)
                right = answers[1][0].reshape(-1) - base_cond.reshape(-1)
                apart = float(
                    torch.nn.functional.cosine_similarity(left, right, dim=-1).item()
                )
                self.assertLess(
                    apart,
                    0.95,
                    msg=f"{name} collapsed two prompts onto one difference vector",
                )
                self.assertLess(
                    float(
                        (answers[0][0].reshape(-1) - answers[1][0].reshape(-1)).norm()
                        / answers[0][0].norm()
                    ),
                    2.0,
                    msg="one answer diverged from the teacher it was taught",
                )

    def test_the_shipped_bridge_does_not_pass_on_the_same_pairs_and_seconds(self) -> None:
        pairs, baseline = fixture()
        shipped = fit_and_score("current_bridge_baseline", pairs, baseline)
        score = shipped["score"]
        self.assertLess(
            float(score["delta_cos_cond"]),
            bench.DEFAULT_DELTA_GATE_COS,
            msg="the comparison line stopped being a comparison",
        )
        self.assertFalse(bench.gate_for(score, bench.distinct_prompts(pairs))["passed"])
        for name in PROPOSED:
            self.assertGreater(
                float(fitted(name)["score"]["delta_cos_cond"]),
                float(score["delta_cos_cond"]),
                msg=f"{name} is not better than the bridge it would replace",
            )


class BudgetHolds(unittest.TestCase):
    """A turn has a clock; every arm answers inside it or says what it reached."""

    def test_every_arm_answers_inside_the_clock_it_is_given(self) -> None:
        pairs, baseline = fixture()
        for budget in (0.5, BUDGET_S):
            for name in bench.METHOD_NAMES:
                with self.subTest(method=name, budget=budget):
                    method = bench.build_method(name)
                    report = method.fit(pairs, baseline, budget_s=budget, device="cpu")
                    self.assertEqual(report["method"], name)
                    spent = float(report["fit_s"])
                    self.assertGreater(spent, 0.0)
                    self.assertLessEqual(
                        spent,
                        float(budget) * OVERRUN_FACTOR,
                        msg=f"{name} overran a {budget}s turn by {spent}s",
                    )
                    self.assertGreaterEqual(
                        float(bench.evaluate(method, pairs, baseline=baseline)["delta_cos_cond"]),
                        0.0,
                        msg=f"{name} returned an answer worse than the empty row",
                    )


class CommandLineReportsNumbers(unittest.TestCase):
    """Mode 1 runs on a host and hands back measurements, never prompts or paths."""

    def test_mode_one_writes_a_clean_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "bench.json"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = CLI.main(
                    [
                        "--synthetic",
                        "--pairs",
                        "6",
                        "--budget-s",
                        "1",
                        "--val-split",
                        "0.25",
                        "--out-json",
                        str(target),
                    ]
                )
            table = stdout.getvalue()
            report = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(report["source"], "synthetic")
        self.assertEqual(report["baseline_present"], True)
        self.assertEqual(
            sorted(row["method"] for row in report["methods"]),
            sorted(bench.METHOD_NAMES),
            msg="one arm of the bench was silently dropped from the table",
        )
        for row in report["methods"]:
            for key in (
                "fit_s",
                "train_delta_cos_cond",
                "val_delta_cos_cond",
                "train_delta_cos_pooled",
                "val_delta_cos_pooled",
                "val_delta_rel_mse_cond",
                "top1_retrieval_acc",
                "gate_passed",
                "gate_reason",
            ):
                self.assertIn(key, row, msg=f"{row.get('method')} reported no {key}")
        blob = json.dumps(report, sort_keys=True) + table
        self.assertTrue(blob.isascii(), msg="the bench printed a non-ASCII character")
        for needle in (str(ROOT), str(target), "\n\t"):
            self.assertNotIn(needle, blob, msg=f"the report leaked {needle!r}")
        for value in _walk(report):
            self.assertFalse(
                isinstance(value, str) and value.startswith("/"),
                msg=f"the report printed an absolute path: {value!r}",
            )
        diagnostics = json.dumps(report["diagnostics"], sort_keys=True)
        for pair in fixture(6)[0]:
            self.assertNotIn(
                pair.prompt, blob, msg="the bench printed a question instead of measuring it"
            )
        for phrase in ("harbor", "corridor", "lantern"):
            self.assertNotIn(
                phrase, diagnostics, msg=f"the diagnostics leaked the words {phrase!r}"
            )
        self.assertIn("train_delta_cos_cond", table)

    def test_mode_two_stays_shut_until_a_draw_is_asked_for(self) -> None:
        with self.assertRaises(SystemExit) as raised:
            CLI.main(["--synthetic", "--render", "--method", "residual_ridge"])
        self.assertIn("--replay", str(raised.exception))


class RenderPlumbingTest(unittest.TestCase):
    """The parts of mode 2 that decide whether a draw means anything.

    Mode 2 answers exactly one question -- does a bridge fitted on some scenes
    still paint a scene it was never shown -- and three pieces of plumbing decide
    the answer.  A negative branch that keeps the size row (an all-zero ``time_ids``
    asks the UNet about a picture of size zero), a fit that is allowed to see the
    very scene it is being scored on, and a score read off the raw row instead of
    the difference from ``T_empty`` each turn a real holdout into a memorised one.
    """

    def setUp(self) -> None:
        self.pairs, self.baseline = fixture(4)

    def test_the_negative_branch_blanks_the_cond_but_keeps_the_size_row(self) -> None:
        calls: List[Tuple[Any, ...]] = []

        class RecordingUnet:
            def __call__(self, sample: Any, timestep: Any, cond: Any, extra: Any) -> Any:
                calls.append((sample, timestep, cond, extra))
                return sample

        cond = torch.randn(1, 77, 24).mul(3.0)
        extra = {
            "time_ids": torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]]),
            "cross_attention_adamn": torch.randn(1, 8).add(7.0),
            "sampler_note": "fixed adapter",
        }
        kept = {key: value.clone() for key, value in extra.items() if isinstance(value, torch.Tensor)}

        cond_fn, uncond_fn = CLI._eps_fn(RecordingUnet(), cond, torch.randn(1, 16), extra, guidance_scale=5.0)
        self.assertIsNotNone(uncond_fn, msg="a guidance scale above 1 needs a negative branch")
        cond_fn(torch.zeros(1, 4, 8, 8), torch.tensor(500), 0)
        self.assertIs(calls[0][2], cond, msg="the positive branch answers with the row it was handed")

        uncond_fn(torch.zeros(1, 4, 8, 8), torch.tensor(500), 1)
        _, _, neg_cond, neg_extra = calls[1]
        self.assertEqual(tuple(neg_cond.shape), tuple(cond.shape))
        self.assertEqual(float(neg_cond.abs().max()), 0.0, msg="CFG pushed away from something non-zero")
        self.assertEqual(float(neg_extra["time_ids"].abs().max()), 6.0, msg="the size row got blanked too")
        self.assertTrue(
            torch.equal(neg_extra["time_ids"], extra["time_ids"]),
            msg="the negative branch must ask about the same picture size",
        )
        self.assertFalse(bool(neg_extra["time_ids"].requires_grad))
        self.assertEqual(float(neg_extra["cross_attention_adamn"].abs().max()), 0.0)
        self.assertEqual(str(neg_extra["sampler_note"]), "fixed adapter")
        for key, value in kept.items():
            self.assertTrue(
                torch.equal(extra[key], value),
                msg=f"_eps_fn rewrote the caller's {key!r} while building a copy",
            )

        _, single = CLI._eps_fn(RecordingUnet(), cond, torch.randn(1, 16), extra, guidance_scale=1.0)
        self.assertIsNone(single, msg="guidance 1 has no negative branch to build")

    def test_a_held_out_target_is_asked_and_never_taught(self) -> None:
        pairs = self.pairs
        self.assertEqual(len(CLI._fit_pairs(pairs, 1, holdout_target=True)), 3)
        self.assertNotIn(
            id(pairs[1]),
            [id(row) for row in CLI._fit_pairs(pairs, 1, holdout_target=True)],
            msg="the scored scene was left in the fit",
        )
        self.assertEqual(
            len(CLI._fit_pairs(pairs[:1], 0, holdout_target=True)),
            1,
            msg="holding out the only pair leaves nothing to fit on",
        )
        whole = CLI._fit_pairs(pairs, 0, holdout_target=False)
        self.assertEqual(len(whole), len(pairs))
        self.assertIsNot(whole, pairs, msg="the default handed back the caller's own list")

    def test_one_answer_is_scored_on_the_difference_from_the_empty_row(self) -> None:
        pairs, baseline = self.pairs, self.baseline
        pair, other = pairs[2], pairs[3]

        # Scoring one scene is mode 2's whole point, so it is pinned on the three
        # answers that matter: the empty row itself, the right teacher row, and a
        # neighbour's teacher row.  ``T_empty`` reads 0.98 raw and exactly zero on
        # the difference, which is the bug the scorecard exists to close.
        empty = (
            baseline.cond.reshape(pair.cond.shape),
            baseline.pooled.reshape(pair.pooled.shape),
        )
        delta = CLI._eval_single_delta(empty[0], empty[1], pair, baseline)
        self.assertEqual(
            float(delta["delta_cos_cond"]),
            0.0,
            msg="an answer that only returns T_empty was paid for the prompt part",
        )
        self.assertEqual(float(delta["delta_cos_pooled"]), 0.0)
        raw = CLI._eval_single_delta(empty[0], empty[1], pair, None)
        self.assertGreater(
            float(raw["delta_cos_cond"]),
            0.98,
            msg="with no baseline the same answer still looks healthy raw, which is the bug",
        )
        no_rows = CLI._eval_single_delta(empty[0], empty[1], pair, {"cond": None, "pooled": None})
        self.assertEqual(
            float(no_rows["delta_cos_cond"]),
            float(raw["delta_cos_cond"]),
            msg="a baseline with no rows in it did not fall back to the raw row",
        )

        right = CLI._eval_single_delta(pair.cond, pair.pooled, pair, baseline)
        self.assertAlmostEqual(float(right["delta_cos_cond"]), 1.0, places=6)
        self.assertAlmostEqual(float(right["delta_cos_pooled"]), 1.0, places=6)

        wrong = CLI._eval_single_delta(other.cond, other.pooled, pair, baseline)
        self.assertLess(
            float(wrong["delta_cos_cond"]),
            float(right["delta_cos_cond"]) - 0.05,
            msg="another prompt's row was scored as a fit for this one",
        )
        self.assertLess(float(wrong["delta_cos_pooled"]), float(right["delta_cos_pooled"]) - 0.05)

        spellings = [
            baseline,
            (baseline.cond, baseline.pooled),
            {"cond": baseline.cond, "pooled": baseline.pooled},
            {"prompt_embeds": baseline.cond, "pooled_embeds": baseline.pooled},
        ]
        scores = [CLI._eval_single_delta(pair.cond, pair.pooled, pair, form) for form in spellings]
        for row in scores[1:]:
            self.assertAlmostEqual(
                float(row["delta_cos_cond"]),
                float(scores[0]["delta_cos_cond"]),
                places=6,
                msg="the same ``T_empty`` scored differently depending on how it was handed over",
            )
            self.assertAlmostEqual(float(row["delta_cos_pooled"]), float(scores[0]["delta_cos_pooled"]), places=6)
        self.assertAlmostEqual(float(scores[0]["delta_cos_cond"]), 1.0, places=6)

    def test_only_the_arms_that_can_be_shown_a_holdout_are_shown_one(self) -> None:
        val = self.pairs[2:]
        for name in bench.METHOD_NAMES:
            kwargs = CLI._fit_kwargs(bench.build_method(name), val, budget_s=1.0, device="cpu")
            self.assertEqual(float(kwargs["budget_s"]), 1.0)
            self.assertEqual(str(kwargs["device"]), "cpu")
            if name in ("residual_ridge", "current_bridge_baseline"):
                self.assertNotIn(
                    "holdout",
                    kwargs,
                    msg=f"{name} was handed a knob its own fit never asked for",
                )
            else:
                self.assertEqual(kwargs.get("holdout"), list(val), msg=f"{name} got no holdout")
        for name in bench.METHOD_NAMES:
            kwargs = CLI._fit_kwargs(bench.build_method(name), [], budget_s=1.0, device="cpu")
            self.assertNotIn("holdout", kwargs, msg=f"{name} was handed an empty holdout")


class HoldoutContractTest(unittest.TestCase):
    """A table row keeps the held-out half out of the fit, and says so."""

    def setUp(self) -> None:
        pairs, baseline = fixture(8)
        self.train, self.val, self.baseline = pairs[:6], pairs[6:], baseline

    def test_the_table_reports_what_each_arm_was_allowed_to_see(self) -> None:
        rows = {
            name: CLI.fit_and_score(name, self.train, self.val, self.baseline, budget_s=1.0)
            for name in bench.METHOD_NAMES
        }
        for name in ("ridge_plus_residual_mlp", "ridge_plus_fork_swiglu"):
            detail = rows[name]["fit_detail"]
            self.assertIs(bool(detail.get("holdout_used")), True, msg=f"{name} fitted blind")
            self.assertEqual(int(detail.get("n_holdout") or 0), len(self.val))

        ridge = rows["residual_ridge"]
        self.assertIsNone(ridge["fit_detail"].get("holdout_used"))
        self.assertIsNone(ridge["fit_detail"].get("n_holdout"))

        # Early-best may only ever keep weights that were better on the held-out
        # half than the closed form they started from, so an anchored arm can be
        # no worse there than the arm that has nothing to learn.
        for name in ("ridge_plus_residual_mlp", "ridge_plus_fork_swiglu"):
            self.assertGreaterEqual(
                float(rows[name]["val_delta_cos_cond"]),
                float(ridge["val_delta_cos_cond"]) - 0.05,
                msg=f"{name} shipped weights worse on the holdout than its own closed form",
            )

        shipped = rows["current_bridge_baseline"]
        self.assertLess(float(shipped["val_delta_cos_cond"]), 0.2)
        self.assertFalse(bool(shipped["gate_passed"]))

    def test_a_table_row_survives_a_half_with_nothing_in_it(self) -> None:
        row = CLI.fit_and_score("residual_ridge", self.train, [], self.baseline, budget_s=1.0)
        self.assertIsNone(row["val_delta_cos_cond"])
        self.assertGreaterEqual(float(row["train_delta_cos_cond"]), DELTA_FLOOR)


class BalancedCheckpointTest(unittest.TestCase):
    """The weights an arm ships are graded on both halves of the answer.

    A run taught a bridge that read ``val delta_cos_cond 0.807`` while handing
    ``val delta_cos_pooled`` back at 0.609, down from the 0.773 a plainer ruler
    had already reached: the early-best pick read the loss, and the loss prices
    ``cond`` and ``pooled`` into one number, so a walk could pay for a peak on
    one half with a hole on the other.  A picture is drawn from both halves at
    once, so the pick is now the weighted mean of the two empty-condition
    cosines, charged for whichever half sits under the floor -- a mean no arm
    can win by trading one half away.  No difference to average, and the
    report says so rather than inventing a grade.
    """

    @staticmethod
    def _marks(cond: Any, pooled: Any, loss: float) -> Dict[str, Any]:
        return {"loss": loss, "delta_cos_cond": cond, "delta_cos_pooled": pooled}

    def test_a_peak_on_one_half_loses_to_a_run_that_carries_both(self) -> None:
        arm = bench.build_method("ridge_plus_fork_swiglu")
        peak = arm._selection_score(self._marks(0.99, 0.50, 1.0))
        steady = arm._selection_score(self._marks(0.80, 0.75, 1.3))
        # the loss alone would ship the peak, because it is the cheaper number
        self.assertLess(1.0, 1.3)
        # both halves together, plus the 0.2 a pooled miss at 0.50 has earned,
        # is what the shipped picture actually wants: the steady walk
        self.assertAlmostEqual(peak, -0.545, places=6)
        self.assertAlmostEqual(steady, -0.775, places=6)
        self.assertLess(steady, peak)

    def test_only_a_ruler_blind_to_pooled_still_picks_the_peak(self) -> None:
        blind = bench.build_method("ridge_plus_fork_swiglu", select_pooled_weight=0.0)
        self.assertAlmostEqual(
            blind._selection_score(self._marks(0.99, 0.50, 1.0)), -0.99, places=6
        )
        self.assertAlmostEqual(
            blind._selection_score(self._marks(0.80, 0.75, 1.3)), -0.80, places=6
        )
        # the two verdicts differ only because one ruler dropped the pooled half,
        # which is the hole that let the regression through: the loop ships the
        # smaller grade, so a pooled-blind ruler still ships the peak
        self.assertLess(
            blind._selection_score(self._marks(0.99, 0.50, 1.0)),
            blind._selection_score(self._marks(0.80, 0.75, 1.3)),
        )

    def test_a_row_with_nothing_to_balance_leaves_the_choice_to_the_loss(self) -> None:
        arm = bench.build_method("ridge_plus_fork_swiglu")
        self.assertIsNone(arm._selection_score({"loss": 2.0}))
        self.assertIsNone(arm._selection_score(self._marks(None, None, 2.0)))
        self.assertIsNone(
            arm._selection_score(self._marks(float("nan"), float("nan"), 2.0))
        )
        # one honest half is still a grade, floor charge included
        self.assertAlmostEqual(
            arm._selection_score(self._marks(0.90, None, 2.0)), -0.90, places=6
        )

    def test_the_shipped_weights_report_the_grade_that_picked_them(self) -> None:
        detail = fitted("ridge_plus_fork_swiglu")["report"]
        for key in (
            "loss_best",
            "select_best",
            "delta_cos_cond_best",
            "delta_cos_pooled_best",
        ):
            value = detail.get(key)
            self.assertIsInstance(value, float, msg=f"{key} is not a number")
            self.assertTrue(math.isfinite(value), msg=f"{key} is not finite")
        self.assertEqual(float(detail["select_pooled_weight"]), bench.DEFAULT_SELECT_POOLED_WEIGHT)
        halves = (
            float(detail["delta_cos_cond_best"]),
            float(detail["delta_cos_pooled_best"]),
        )
        # neither half of the shipped answer may sit under the floor it asked for
        self.assertGreaterEqual(min(halves), bench.DEFAULT_SELECT_FLOOR)
        # the number shipped is the balanced mean of those two halves, not the loss
        charge = bench.DEFAULT_SELECT_FLOOR_PENALTY * max(
            0.0, bench.DEFAULT_SELECT_FLOOR - min(halves)
        )
        self.assertAlmostEqual(float(detail["select_best"]), -(sum(halves) / 2.0 - charge), places=6)

    def test_the_closed_form_is_never_handed_a_ruler_it_cannot_use(self) -> None:
        accepted = bench.inspect_signature(bench.ResidualRidge)
        for key in ("select_cond_weight", "select_pooled_weight", "select_floor"):
            self.assertNotIn(key, accepted, msg=f"a solve has no {key}")
        arm = bench.build_method("residual_ridge", select_pooled_weight=0.0)
        self.assertEqual(arm.name, "residual_ridge")

class PooledHalfIsTaughtWhatAPromptAdds(unittest.TestCase):
    """No direction the walk may step in is the offset the anchor already ships.

    ``T_empty`` carries the pooled row every scene shares, so an output basis
    swept from the *raw* pooled row finds that offset first and spends the
    pooled share of the rank ceiling moving a constant that was already there.
    Sweeping the same half from the difference against ``T_empty`` -- the units
    the closed form solved in and the units ``fork_swiglu_bridge`` answers in --
    is the whole fix, and it measured itself on the 08:09 replay: nine training
    scenes took ``delta_cos_pooled`` 0.80 before and 0.99 after, and the
    three-scene hold-out went 0.609 -> 0.766 with ``delta_cos_cond`` held over
    the 0.75 gate.  A synthetic hold-out cannot see the difference, because
    there the closed form already answers the held scenes, so what is pinned
    here is the invariant that caused it, measured at a scale no model names.
    """

    #: how much bigger the shared pooled row is made, to ask whether the walk
    #: notices: an offset the anchor ships costs nothing either way
    OFFSET_GAIN = 20.0

    #: a pooled direction may lean on the shared row, but one that is *almost*
    #: it is that offset wearing a different name
    OFFSET_OVERLAP_MAX = 0.9

    def amplified(self, gain: float, pairs: int = 12) -> Tuple[List[Any], Any]:
        """The bias-heavy fixture with only its shared pooled row scaled."""
        built, anchor = bench.synthetic_bias_pairs(n_pairs=pairs)
        rows = [replace(pair, pooled=pair.pooled * float(gain)) for pair in built]
        base = bench.ConditionBaseline(cond=anchor.cond, pooled=anchor.pooled * float(gain))
        return rows, base

    def walked_overlap(self, rows: List[Any], anchor: Any) -> float:
        """How close any shipped pooled direction sits to the shared pooled row."""
        method = bench.build_method("ridge_plus_fork_swiglu")
        method.fit(rows, anchor, budget_s=BUDGET_S, device="cpu")
        self.assertIsNotNone(method.out_basis, msg="a fit with a basis answers nothing")
        geometry = bench.read_geometry(rows)
        edge = int(geometry["n_tokens"]) * int(geometry["cond_dim"])
        shared = bench.baseline_matrices(anchor, geometry)[1]
        self.assertIsNotNone(shared, msg="an offset to measure needs a T_empty")
        columns = torch.nn.functional.normalize(method.out_basis[edge:, :], dim=0)
        shared = torch.nn.functional.normalize(shared.reshape(1, -1), dim=1)
        return float((shared @ columns).abs().max().item())

    def test_no_pooled_direction_is_the_offset_the_anchor_already_ships(self) -> None:
        rows, anchor = self.amplified(self.OFFSET_GAIN)
        overlap = self.walked_overlap(rows, anchor)
        self.assertLess(
            overlap,
            self.OFFSET_OVERLAP_MAX,
            msg=f"the walk spent a pooled direction on the shared row ({overlap:.4f})",
        )

    def test_how_big_the_shared_offset_is_changes_no_answer(self) -> None:
        answers: Dict[float, Dict[str, Any]] = {}
        for gain in (1.0, self.OFFSET_GAIN):
            rows, anchor = self.amplified(gain)
            method = bench.build_method("ridge_plus_fork_swiglu")
            method.fit(rows, anchor, budget_s=BUDGET_S, device="cpu")
            answers[gain] = bench.evaluate(method, rows, baseline=anchor)
        self.assertGreaterEqual(
            float(answers[self.OFFSET_GAIN]["delta_cos_pooled"]),
            DELTA_FLOOR,
            msg="a wide shared pooled row stopped the arm learning what a prompt adds",
        )
        for key in ("delta_cos_cond", "delta_cos_pooled"):
            with self.subTest(metric=key):
                self.assertAlmostEqual(
                    float(answers[1.0][key]),
                    float(answers[self.OFFSET_GAIN][key]),
                    places=3,
                    msg=f"{key} moved with the size of an offset the anchor carries",
                )


if __name__ == "__main__":
    unittest.main()
