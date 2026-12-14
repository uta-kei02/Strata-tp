"""A centred solve answers only what a prompt adds -- the rest needs an intercept.

The pre-draw walk of the 20:59 box spent 293 steps and its whole 30 s window
climbing out of a hole the closed form had dug for itself: it moved
``delta_cos_cond`` from 0.4709 to 0.6949 and was refused on time, while the
background walk on the very same replay reached 0.994 in 48 steps.  The two
walks were not different algorithms -- the pre-draw turn installed a solve and
started from a far *lower* number than the same solve could reach.

The reason is arithmetic, not tuning.  The design the ridge solves is centred,
so its coefficients can only ever describe how the remembered scenes *differ*.
A teacher row is mostly what every prompt shares -- the anchor slot, the padding
rows, the loud half of the feature axis -- and a centred solve throws that mean
away.  Measured on the 20:59 replay, the installed solve answered its own twelve
scenes at ``delta_cos_cond`` 0.379 where replying with the mean of those same
scenes reached 0.664: the solve was not fitting the scenes, it was subtracting
their common half.

What is pinned here:

* the solve installs that shared half beside its coefficients as
  ``ridge_answer_mean``, and it is scored -- ``flat_cos_cond`` /
  ``flat_cos_pooled`` are what the installed closed form answers on the rows it
  was fitted on, half by half, exactly where the gate starts;
* the shared half rides on the **delta**, so the gate may scale it down, and the
  empty answer the encoder already pays for every prompt stays in the anchor
  where it belongs;
* a solve that answers its own rows worse than "reply with what the scenes
  share" is dropped in favour of it, and that fallback now *answers something*
  instead of going silently to zero;
* the intercept is part of the saved file: it round-trips through
  ``cold_clone.safetensors`` and through a pool weight copy, and a file written
  before it existed is refused by name rather than half-loaded.

CPU only: a hand-built bank, a synthetic bias-heavy teacher, one torch thread.
"""

from __future__ import annotations

import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from test_fork_swiglu_production_integration import DeterministicTestCase
from test_jit_synthesis_session import DIM, PROMPT_DIM, make_tiny_bank
from xmoe_rw.cold_clone_rw import R_STATE_FILENAME, ColdCloneError, ColdExpertCloneBank
from xmoe_rw.fork_swiglu_bridge import (
    BRIDGE_KIND,
    feature_rows,
    half_cosines,
)

#: how loud the shared row is against a scene, and how lopsided the feature
#: bands are -- both are the shape the 20:59 teacher was measured with, not a
#: measurement of any particular model
BIAS_ROWS = 7.0
LOUD_BAND = 1.5
SCENES = 8
TAP_ROWS = 12

#: a scene's own contribution, as a share of the answer every prompt shares
SCENE_SHARE = 0.3

#: the margin between an answer that carries the shared half and one that
#: throws it away, on this fixture: measured 1.000 against 0.014
CARRIED_MIN = 0.9
THROWN_MAX = 0.4


def taps(*, seed: int = 11) -> torch.Tensor:
    """Taps that all carry the same loud row and the same quiet tail."""
    gen = torch.Generator().manual_seed(int(seed))
    base = torch.zeros(TAP_ROWS, DIM)
    base[0] = float(BIAS_ROWS)
    base[-2:] = 0.3
    rows = [base + 0.35 * torch.randn(TAP_ROWS, DIM, generator=gen) for _ in range(SCENES)]
    return torch.stack(rows)


def shared_parts(bridge: Any) -> Tuple[torch.Tensor, torch.Tensor]:
    """The half of a teacher row no prompt explains, bands and all."""
    cond = torch.ones(int(bridge.n_prompt_tokens), int(bridge.prompt_dim))
    cond[:, int(bridge.prompt_dim) // 2 :] *= float(LOUD_BAND)
    pooled = torch.ones(int(bridge.pooled_dim))
    pooled[: int(bridge.pooled_dim) // 2] *= float(LOUD_BAND)
    return cond, pooled


def answers(bridge: Any, hidden: torch.Tensor, *, share: float = SCENE_SHARE) -> Tuple[torch.Tensor, torch.Tensor]:
    """``[features, delta targets]`` for these taps.

    The scene part is exactly linear in the centred features, so a solve is
    never asked to guess what it could have read: the only thing it can get
    wrong is where to put the part the scenes share.
    """
    feats = feature_rows(hidden, int(bridge.n_prompt_tokens))
    cond, pooled = shared_parts(bridge)
    flat_shared = torch.cat((cond.reshape(-1), pooled), dim=0)
    width = int(flat_shared.numel())
    gen = torch.Generator().manual_seed(19)
    mix = torch.randn(int(feats.shape[1]), 4, generator=gen) / math.sqrt(float(feats.shape[1]))
    basis = torch.randn(4, width, generator=gen) / math.sqrt(float(width))
    centred = feats - feats.mean(dim=0, keepdim=True)
    scene = centred @ mix @ basis
    gain = float(share) * float(flat_shared.norm()) / float(
        scene.norm().clamp_min(1e-9)
    )
    delta = scene * gain
    return feats, flat_shared.unsqueeze(0) + delta


def flat_delta(bridge: Any, hidden: torch.Tensor) -> torch.Tensor:
    """What the bridge adds to ``T_empty``, in the flat layout the gate scores."""
    with torch.no_grad():
        cond, pooled = bridge.delta_parts(hidden)
    return torch.cat(
        (cond.reshape(int(cond.shape[0]), -1), pooled.reshape(int(pooled.shape[0]), -1)),
        dim=1,
    )


def graded(bridge: Any, hidden: torch.Tensor, targets: torch.Tensor) -> Tuple[float, float]:
    return half_cosines(flat_delta(bridge, hidden), targets, int(bridge.cond_width))


class ClosedFormInterceptTest(DeterministicTestCase):
    def setUp(self) -> None:
        super().setUp()
        torch.manual_seed(20261214)

    def bridge(self) -> Any:
        bank = make_tiny_bank(cond_bridge=BRIDGE_KIND)
        return bank, bank.interfaces[0].bridge

    def test_the_solve_keeps_the_half_the_design_cannot_answer(self) -> None:
        bank, bridge = self.bridge()
        hidden = taps()
        feats, targets = answers(bridge, hidden)
        empty_cond, empty_pooled = shared_parts(bridge)
        empty_cond = torch.zeros_like(empty_cond)
        empty_pooled = torch.zeros_like(empty_pooled)

        report = bridge.fit_closed_form(feats, targets, baseline=(empty_cond, empty_pooled))

        self.assertTrue(bool(report["solved"]), msg=str(report))
        self.assertEqual(int(report["rows"]), SCENES, msg=str(report))
        self.assertIsNotNone(report["lambda"], msg=str(report))
        self.assertIsNotNone(report["loo_relative_error"], msg=str(report))
        #: the two numbers the pre-draw walk starts from are reported, not hidden
        for key in ("flat_cos_cond", "flat_cos_pooled"):
            value = report[key]
            self.assertIsInstance(value, float, msg=str(report))
            self.assertTrue(math.isfinite(value), msg=str(report))
        #: and they are the same arithmetic the gate uses
        scored = graded(bridge, hidden, targets)
        self.assertAlmostEqual(float(report["flat_cos_cond"]), scored[0], places=5)
        self.assertAlmostEqual(float(report["flat_cos_pooled"]), scored[1], places=5)
        self.assertGreaterEqual(scored[0], CARRIED_MIN, msg=str(report))
        self.assertGreaterEqual(scored[1], CARRIED_MIN, msg=str(report))

        #: take the shared half back out and the very same coefficients answer
        #: almost nothing: this is the hole the 20:59 walk started at the bottom of
        with torch.no_grad():
            saved = bridge.ridge_answer_mean.clone()
            bridge.ridge_answer_mean.zero_()
        thrown = graded(bridge, hidden, targets)
        self.assertLess(thrown[0], THROWN_MAX, msg=str(thrown))
        self.assertLess(thrown[1], THROWN_MAX, msg=str(thrown))
        self.assertGreater(scored[0] - thrown[0], 0.4, msg=f"{scored} vs {thrown}")
        with torch.no_grad():
            bridge.ridge_answer_mean.copy_(saved)
        self.assertGreaterEqual(graded(bridge, hidden, targets)[0], CARRIED_MIN)

    def test_the_shared_half_is_bought_by_the_gate_not_smuggled_into_the_anchor(
        self,
    ) -> None:
        bank, bridge = self.bridge()
        hidden = taps()
        feats, targets = answers(bridge, hidden)
        empty_cond, empty_pooled = shared_parts(bridge)
        empty_cond = torch.zeros_like(empty_cond)
        empty_pooled = torch.zeros_like(empty_pooled)
        #: a price for an empty prompt that is not the one this fit is handed, so
        #: a solve that folded the shared half onto the anchor instead of beside
        #: it would leave a residue the check below can see
        with torch.no_grad():
            bridge.anchor_cond.fill_(0.25)
            bridge.anchor_pooled.fill_(-0.5)

        report = bridge.fit_closed_form(feats, targets, baseline=(empty_cond, empty_pooled))
        self.assertTrue(bool(report["solved"]), msg=str(report))

        #: the anchor is what the encoder pays for an empty prompt; a fit that
        #: quietly folded the shared half into it would let the gate scale the
        #: anchor and leave the empty answer wrong as well
        self.assertEqual(float((bridge.anchor_cond - empty_cond).abs().max()), 0.0)
        self.assertEqual(float((bridge.anchor_pooled - empty_pooled).abs().max()), 0.0)

        #: price the same empty condition non-zero and the solve hands the price
        #: to the anchor alone: the table the gate scales down is untouched
        priced_cond, priced_pooled = shared_parts(bridge)
        priced = flat_delta(bridge, hidden)
        report = bridge.fit_closed_form(feats, targets, baseline=(priced_cond, priced_pooled))
        self.assertTrue(bool(report["solved"]), msg=str(report))
        self.assertEqual(float((bridge.anchor_cond - priced_cond).abs().max()), 0.0)
        self.assertEqual(float((bridge.anchor_pooled - priced_pooled).abs().max()), 0.0)
        self.assertEqual(float((flat_delta(bridge, hidden) - priced).abs().max()), 0.0)

        #: and the shared half really is on the delta side, where the gate buys it
        moved = flat_delta(bridge, hidden)
        with torch.no_grad():
            saved = bridge.ridge_answer_mean.clone()
            bridge.ridge_answer_mean.zero_()
            bare = flat_delta(bridge, hidden)
        self.assertGreater(float((moved - bare).abs().max()), 0.0)
        self.assertGreater(
            float(moved.norm()) - float(bare.norm()),
            0.0,
            msg="the intercept is part of the answer the gate scales down",
        )
        with torch.no_grad():
            bridge.ridge_answer_mean.copy_(saved)

    def test_a_solve_that_scatters_is_dropped_for_an_answer_that_still_answers(
        self,
    ) -> None:
        bank, bridge = self.bridge()
        hidden = taps()
        feats, targets = answers(bridge, hidden)
        empty = shared_parts(bridge)
        empty = (torch.zeros_like(empty[0]), torch.zeros_like(empty[1]))

        #: whatever lambda the grid picks, the installed closed form must not
        #: answer its own rows worse than the constant it fell back to -- that
        #: comparison is the floor, and it is checked at every grid point
        for value in (0.01, 1.0, 10.0, 1000.0, 10000.0):
            report = bridge.fit_closed_form(
                feats, targets, baseline=empty, lambdas=(value,)
            )
            self.assertTrue(bool(report["solved"]), msg=str(report))
            carried = graded(bridge, hidden, targets)
            with torch.no_grad():
                saved = bridge.ridge_coef.clone()
                bridge.ridge_coef.zero_()
                floor = graded(bridge, hidden, targets)
            self.assertGreaterEqual(
                carried[0] + carried[1],
                floor[0] + floor[1] - 1e-5,
                msg=f"lambda={value}: {carried} fell below its own floor {floor}",
            )
            if bool(report["mean_floor"]):
                self.assertEqual(float(bridge.ridge_coef.abs().max()), 0.0, msg=str(report))
                self.assertGreater(
                    float(bridge.ridge_answer_mean.norm()),
                    0.0,
                    msg="a floored solve used to answer nothing at all",
                )
            with torch.no_grad():
                bridge.ridge_coef.copy_(saved)

        #: the control: on a design that genuinely differs the floor stays shut
        report = bridge.fit_closed_form(feats, targets, baseline=empty)
        self.assertFalse(bool(report["mean_floor"]), msg=str(report))
        self.assertGreater(float(bridge.ridge_coef.abs().max()), 0.0, msg=str(report))

        #: what the floor replaced, measured -- the old fallback was a silent zero
        with torch.no_grad():
            bridge.ridge_coef.zero_()
            bridge.ridge_answer_mean.zero_()
            silent = graded(bridge, hidden, targets)
        self.assertLess(abs(silent[0]), 1e-4, msg=str(silent))

    def test_the_intercept_survives_the_saved_bank(self) -> None:
        bank, bridge = self.bridge()
        hidden = taps()
        feats, targets = answers(bridge, hidden)
        empty = shared_parts(bridge)
        empty = (torch.zeros_like(empty[0]), torch.zeros_like(empty[1]))
        report = bridge.fit_closed_form(feats, targets, baseline=empty)
        self.assertTrue(bool(report["solved"]), msg=str(report))
        solved_answer = flat_delta(bridge, hidden)

        where = self.state_dir()
        saved = bank.save(where / R_STATE_FILENAME)
        opened = ColdExpertCloneBank.load(saved)
        self.assertEqual(str(opened.cond_bridge), BRIDGE_KIND)
        again = opened.interfaces[0].bridge
        self.assertEqual(
            float((again.ridge_answer_mean - bridge.ridge_answer_mean).abs().max()), 0.0
        )
        self.assertEqual(float((flat_delta(again, hidden) - solved_answer).abs().max()), 0.0)
        self.assertGreaterEqual(graded(again, hidden, targets)[0], CARRIED_MIN)

    def test_a_file_without_the_intercept_is_refused_by_name(self) -> None:
        bank, bridge = self.bridge()
        hidden = taps()
        feats, targets = answers(bridge, hidden)
        empty = shared_parts(bridge)
        empty = (torch.zeros_like(empty[0]), torch.zeros_like(empty[1]))
        bridge.fit_closed_form(feats, targets, baseline=empty)
        carried = graded(bridge, hidden, targets)

        where = self.state_dir()
        saved = bank.save(where / R_STATE_FILENAME)
        tensors: Dict[str, Any] = dict(load_file(str(saved)))
        stripped = {
            name: value
            for name, value in tensors.items()
            if not name.endswith("bridge.ridge_answer_mean")
        }
        self.assertLess(len(stripped), len(tensors))
        older = where / "older.safetensors"
        with safe_open(str(saved), framework="pt") as handle:
            header = dict(handle.metadata() or {})
        save_file(stripped, str(older), metadata=header)

        #: half-loading this file is how a solved bank answers at zero: refuse it,
        #: by name, so the turn rebuilds instead of drawing on a silent bridge
        with self.assertRaises(ColdCloneError) as caught:
            ColdExpertCloneBank.load(older)
        self.assertIn("ridge_answer_mean", str(caught.exception))

        #: and the same file read the loose way shows what was lost
        loose = ColdExpertCloneBank.load(older, strict=False)
        lost = graded(loose.interfaces[0].bridge, hidden, targets)
        self.assertLess(lost[0], carried[0])

    def test_a_fork_inherits_the_intercept_through_a_weight_copy(self) -> None:
        bank, bridge = self.bridge()
        hidden = taps()
        feats, targets = answers(bridge, hidden)
        empty = shared_parts(bridge)
        empty = (torch.zeros_like(empty[0]), torch.zeros_like(empty[1]))
        report = bridge.fit_closed_form(feats, targets, baseline=empty)
        self.assertTrue(bool(report["solved"]), msg=str(report))
        solved = flat_delta(bridge, hidden)

        #: ``L2ForkPool.warm_from`` moves exactly this table between slots
        fresh = make_tiny_bank(cond_bridge=BRIDGE_KIND)
        counts = fresh.apply_tensor_payload(bank.tensor_payload())
        self.assertGreater(int(counts.get("iface") or 0), 0, msg=str(counts))
        self.assertEqual(int(counts.get("ignored") or 0), 0, msg=str(counts))
        inherited = fresh.interfaces[0].bridge
        self.assertEqual(
            float((inherited.ridge_answer_mean - bridge.ridge_answer_mean).abs().max()), 0.0
        )
        self.assertEqual(float((flat_delta(inherited, hidden) - solved).abs().max()), 0.0)
        self.assertGreaterEqual(graded(inherited, hidden, targets)[0], CARRIED_MIN)


class ClosedFormShapeTest(DeterministicTestCase):
    """The same fixture with the other clone, so the geometry is not an accident."""

    def test_a_bank_that_never_solved_answers_nothing_and_reports_nothing(self) -> None:
        torch.manual_seed(3)
        bank = make_tiny_bank(cond_bridge=BRIDGE_KIND)
        bridge = bank.interfaces[1].bridge
        hidden = taps(seed=23)
        feats = feature_rows(hidden, int(bridge.n_prompt_tokens))
        report = bridge.fit_closed_form(feats[:1], torch.zeros(1, int(bridge.flat_width)))
        self.assertFalse(bool(report["solved"]), msg=str(report))
        self.assertIn("reason", report, msg=str(report))
        self.assertIsNone(report["flat_cos_cond"], msg=str(report))
        self.assertIsNone(report["flat_cos_pooled"], msg=str(report))
        self.assertFalse(bool(report["mean_floor"]), msg=str(report))
        self.assertEqual(float(bridge.ridge_answer_mean.abs().max()), 0.0)
        self.assertEqual(float(flat_delta(bridge, hidden).abs().max()), 0.0)


if __name__ == "__main__":
    unittest.main()
