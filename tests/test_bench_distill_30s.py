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
  numbers rather than prompts or paths, and mode 2 stays shut until asked.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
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


if __name__ == "__main__":
    unittest.main()
