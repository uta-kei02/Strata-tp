"""Solve the prompt first, then walk: the fork bridge as the production backend.

The box measured why the shipped bridge stalls.  A real teacher row spends most
of its ``cos_cond`` on what *every* prompt shares -- the anchor slot, the
padding rows, the high-norm half of the feature axis -- so a Perceiver parked at
``delta_cos_cond`` 0.002 after a whole turn still reports ``cos_cond`` 0.777 and
still gets promoted to ``teacher_blend`` 0.0, where two different chapters draw
the same fixed sepia line art.  The bridge in :mod:`xmoe_rw.fork_swiglu_bridge`
answers ``T_empty + delta_T`` instead, and it *solves* ``delta_T`` in closed
form the moment a teacher row exists, so step zero of the walk already follows
the prompt.  What is pinned here is the part the live turn depends on:

* one bootstrap turn, on a teacher whose BOS row carries seven times the rest,
  clears the empty-condition gate in seconds -- no per-step descent required;
* the turn after it never wakes the teacher: zero factory calls, ``clip_skipped``
  set, ``teacher_blend`` exactly ``0.0``, and the verdict rests on the delta this
  state measured while a baseline existed, not on a raw cosine;
* the solved bridge survives both a save/reload and a warmed fork, byte for byte,
  at the clone index that earned it -- which is what ``L2ForkPool.warm_from``
  inherits on a borrowed bank;
* a background chunk reports the delta of the model it now has, not the number
  the turn started with;
* and the backend stays a switch: the fork is the default, ``perceiver`` asks
  for the old answer by name, and a typo costs a note rather than a picture.

CPU-only throughout: a synthetic teacher, a hand-built UNet, one torch thread and
a fixed seed, so the numbers below are the numbers the next run prints.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_jit_synthesis_session import config, make_tiny_bank, tap, tiny_unet_loader
from xmoe_rw.fork_swiglu_bridge import BRIDGE_KIND
from xmoe_rw.jit_replay import MODE_DIRECT
from xmoe_rw.jit_synthesis import (
    COND_BRIDGE_ENV,
    COND_BRIDGE_FORK,
    COND_BRIDGE_PERCEIVER,
    DEFAULT_DELTA_GATE_COS,
    DEFAULT_STAGE_A2_TARGET_COS,
    JitSynthesisConfig,
    JitSynthesisSession,
    clip_distill_loss,
)
from xmoe_rw.interface_lora import SDXL_COND_BRIDGE

PROMPT = "a red fox at dusk"
BOOTSTRAP_PROMPTS = (
    "snow on a tin roof",
    "a lighthouse in the rain",
    "a brass key on oak",
    "owl over a frozen lake",
)

#: every session in this file is built under this seed; the closed form and the
#: walk both draw from the global generator, so a session without a seed is a
#: session whose graduation a later run cannot reproduce
SEED = 20261214

#: a bootstrap turn on this fixture is measured at well under two seconds; the
#: bound only has to catch a regression back to per-step descent
TURN_BUDGET_S = 30.0


class BiasTeacher:
    """A text tower with the pathology the box shipped: one loud shared row.

    Every answer carries ``bias_row`` (and a BOS row seven times the rest), so a
    whole-feature cosine is dominated by the constant; only the ``scale`` term
    says which scene was asked about, and it lives in the difference from ``""``.
    """

    backend = "bias_fixture"

    def __init__(
        self,
        *,
        anchor_dim: int = 32,
        n_prompt_tokens: int = 77,
        prompt_dim: int = 24,
        pooled_dim: int = 1280,
        latent_dim: int = 16,
        seed: int = 17,
        scale: float = 0.25,
        bias: float = 0.75,
        bos: float = 7.0,
    ) -> None:
        gen = torch.Generator().manual_seed(int(seed))
        gain = 1.0 / math.sqrt(float(latent_dim))
        self.W_down = torch.randn(anchor_dim, latent_dim, generator=gen) / math.sqrt(float(anchor_dim))
        self.W_pe = torch.randn(latent_dim, prompt_dim, generator=gen) * gain
        self.W_pool = torch.randn(latent_dim, pooled_dim, generator=gen) * gain
        self.bias_row = torch.randn(1, 1, prompt_dim, generator=gen) * float(bias)
        self.bias_bos = torch.randn(1, 1, prompt_dim, generator=gen) * float(bias) * (float(bos) - 1.0)
        self.bias_pooled = torch.randn(1, pooled_dim, generator=gen) * float(bias)
        self.scale = float(scale)
        self.n_prompt_tokens = int(n_prompt_tokens)
        self.tensors_read = 0
        self.n_clip_tensors = 0
        self.loaded = True
        self.encode_calls = 0

    def encode(self, text: str, hidden: torch.Tensor) -> tuple:
        self.encode_calls += 1
        rows = hidden.reshape(-1, self.W_down.shape[0])
        key = rows.mean(dim=0, keepdim=True)
        z = key @ self.W_down
        z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        bias = self.bias_row.expand(1, self.n_prompt_tokens, -1).clone()
        bias[0, 0] = bias[0, 0] + self.bias_bos[0, 0]
        if not str(text):
            return bias, self.bias_pooled.clone()
        cond = (z @ self.W_pe).unsqueeze(1) * self.scale
        pooled = (z @ self.W_pool) * self.scale
        return bias + cond, self.bias_pooled + pooled

    def close(self) -> None:
        self.loaded = False


def measured(
    bank: Any,
    index: int,
    hidden: torch.Tensor,
    teacher: Any,
    *,
    text: str = PROMPT,
) -> Dict[str, float]:
    """Score what one clone answers, against that teacher and its own empty row.

    Deliberately the same arithmetic the turn uses (:func:`clip_distill_loss`
    handed the empty baseline), so a number here and a number in
    ``eval_trace.jsonl`` mean the same thing.
    """
    target = teacher.encode(text, hidden)
    empty = teacher.encode("", hidden)
    with torch.no_grad():
        out = bank.condition(int(index), hidden)
        scores = clip_distill_loss(
            out["prompt_embeds"],
            target[0],
            out["pooled"],
            target[1],
            baseline_cond=empty[0],
            baseline_pooled=empty[1],
        )
    return {key: _number(scores[key]) for key in ("cos_cond", "delta_cos_cond", "delta_cos_pooled")}


def answer(bank: Any, index: int, hidden: torch.Tensor) -> torch.Tensor:
    """What one clone hands the renderer: detached, so a comparison is a comparison."""
    with torch.no_grad():
        return bank.condition(int(index), hidden)["prompt_embeds"].detach()


def drift(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left - right).abs().max())


def _number(value: Any) -> float:
    """A loss dict hands back tensors for some keys and plain floats for others."""
    return float(value.detach().item()) if torch.is_tensor(value) else float(value)


def boom_factory() -> Any:
    """A teacher factory that fails the test the moment the turn opens it."""

    def build() -> Any:
        raise AssertionError("this turn was meant to need no teacher at all")

    return build


def turn_config(state_dir: Path, **kw: Any) -> JitSynthesisConfig:
    """A bootstrap turn long enough for the closed form and a few real steps."""
    base: Dict[str, Any] = {"bootstrap_steps": 48, "evolve_steps": 6, "finish_steps": 4}
    base.update(kw)
    return config(state_dir, teacher="synthetic", **base)


def bg_config(state_dir: Path, **kw: Any) -> JitSynthesisConfig:
    """A maturation curve that keeps walking after the PNG, on this fixture."""
    base: Dict[str, Any] = {
        "evolve_strategy": "background_after_clip",
        "bg_evolve_max_steps": 48,
        "bg_evolve_budget_s": 60.0,
        "bg_evolve_target_cos": 0.999,
        "bg_evolve_target_pooled": 0.999,
    }
    base.update(kw)
    return config(state_dir, teacher="synthetic", **base)


def chunk_rows(state_dir: Path) -> List[Dict[str, Any]]:
    """Every ``phase=bg_evolve event=chunk`` progress row this state wrote."""
    trail = state_dir / "eval_trace.jsonl"
    rows: List[Dict[str, Any]] = []
    if not trail.exists():
        return rows
    for line in trail.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if row.get("phase") == "bg_evolve" and row.get("event") == "chunk":
            rows.append(row)
    return rows


class DeterministicTestCase(unittest.TestCase):
    """One torch thread, one seed, one throwaway RW state dir per test.

    The closed form solves on a host and the walk draws from the global
    generator; with the default thread count the reduction order and the RNG
    together move a measured delta by more than the gate's own margin, which is
    a fine thing for a live turn and a terrible thing for a test.
    """

    def setUp(self) -> None:
        self._threads = int(torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, self._threads)

    def state_dir(self) -> Path:
        root = Path(tempfile.mkdtemp(prefix="xmoe-fork-swiglu-"))
        self.addCleanup(shutil.rmtree, root, True)
        return root


class BootstrapGraduationTest(DeterministicTestCase):
    def test_the_delta_gate_opens_without_waiting_for_a_descent(self) -> None:
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        session = JitSynthesisSession(
            turn_config(tmp),
            teacher_factory=BiasTeacher,
            unet_loader=tiny_unet_loader,
        )
        started = time.time()
        row = session.start_pre_evolve(
            tap(16),
            PROMPT,
            bootstrap_prompts=list(BOOTSTRAP_PROMPTS),
            threaded=False,
        )
        spent = time.time() - started

        self.assertEqual(str(row["mode"]), "bootstrap")
        self.assertEqual(
            str(row["cond_bridge"]["backend"]),
            BRIDGE_KIND,
            msg="the production default is the fork bridge, not the Perceiver",
        )
        self.assertGreater(
            int(row["cond_bridge"]["solve"].get("rows") or 0),
            0,
            msg="the closed form solved nothing, so step zero was still silence",
        )

        fin = session.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        self.assertLess(spent, TURN_BUDGET_S, msg="graduation went back to per-step descent")
        self.assertEqual(int(fin["stage_a1_steps"]), 48)
        self.assertEqual(
            int(fin["stage_a2_steps"]),
            0,
            msg="the scene already clears the bar, so A-2 must not spend a step",
        )
        self.assertGreaterEqual(
            float(session.eval_cos or 0.0), float(DEFAULT_STAGE_A2_TARGET_COS)
        )

        gate = dict(session.blend_gate.get("delta_gate") or {})
        self.assertTrue(bool(gate.get("passed")), msg=f"gate refused: {gate.get('reason')}")
        self.assertGreaterEqual(
            float(gate.get("delta_cos_cond") or 0.0),
            float(DEFAULT_DELTA_GATE_COS),
            msg="a delta under the bar is exactly the constant the box promoted",
        )
        self.assertGreaterEqual(int(gate.get("distinct_prompts") or 0), 4)
        self.assertEqual(float(gate.get("trust") or 0.0), 1.0)
        self.assertGreaterEqual(float(session.eval_delta_cos or 0.0), float(DEFAULT_DELTA_GATE_COS))
        # A passed gate still keeps the teacher on the *first* draw: the curve
        # steps it down turn by turn, and only a turn that needs no encoder at
        # all drops it (the next test).
        self.assertGreater(float(fin["teacher_blend"]), 0.0)
        self.assertLess(float(fin["teacher_blend"]), 1.0)


class ClipFreeSecondTurnTest(DeterministicTestCase):
    def test_the_next_turn_drops_the_teacher_on_a_measured_delta(self) -> None:
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        first = JitSynthesisSession(
            turn_config(tmp),
            teacher_factory=BiasTeacher,
            unet_loader=tiny_unet_loader,
        )
        first.start_pre_evolve(
            tap(16), PROMPT, bootstrap_prompts=list(BOOTSTRAP_PROMPTS), threaded=False
        )
        first.finish_evolve(tap(6, seed=9), PROMPT, "blurry")

        calls: List[int] = []

        def boom() -> Any:
            calls.append(1)
            raise AssertionError("a graduated scene must not wake the teacher")

        torch.manual_seed(SEED)
        second = JitSynthesisSession(
            config(tmp, teacher="synthetic"),
            teacher_factory=boom,
            unet_loader=tiny_unet_loader,
        )
        pre = second.start_pre_evolve(tap(16), PROMPT, threaded=False)
        self.assertEqual(str(pre["mode"]), MODE_DIRECT)
        self.assertTrue(bool(pre["clip_skipped"]))
        self.assertFalse(bool(pre["clip_loaded"]))
        self.assertEqual(float(pre["teacher_blend"]), 0.0)

        # The verdict that dropped the encoder is the delta the first turn
        # measured while a baseline existed -- a raw cosine of 0.777 is exactly
        # what let a half-learned bridge skip CLIP and paint the wrong picture.
        gate = dict(second.blend_gate.get("delta_gate") or {})
        self.assertTrue(
            bool(gate.get("passed")),
            msg=f"a turn skipped the teacher without measured evidence: {gate.get('reason')}",
        )
        self.assertGreaterEqual(
            float(gate.get("delta_cos_cond") or 0.0), float(DEFAULT_DELTA_GATE_COS)
        )
        self.assertTrue(bool(second.blend_gate.get("skipped_by_direct_mode")))

        fin = second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        self.assertEqual(float(fin["teacher_blend"]), 0.0)
        self.assertEqual(int(fin["clip_tensors_read"]), 0)
        self.assertFalse(bool(fin["teacher_open"]))
        self.assertEqual(calls, [], "a CLIP-free turn opened the encoder anyway")


class PersistenceTest(DeterministicTestCase):
    def test_a_solved_bridge_survives_the_file_and_a_warmed_fork(self) -> None:
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        first = JitSynthesisSession(
            turn_config(tmp),
            teacher_factory=BiasTeacher,
            unet_loader=tiny_unet_loader,
        )
        first.start_pre_evolve(
            tap(16), PROMPT, bootstrap_prompts=list(BOOTSTRAP_PROMPTS), threaded=False
        )
        first.finish_evolve(tap(6, seed=9), PROMPT, "blurry")

        hidden = tap(16)
        index = int(first.primary)
        trained = measured(first.bank, index, hidden, BiasTeacher())
        self.assertGreaterEqual(trained["delta_cos_cond"], float(DEFAULT_DELTA_GATE_COS))
        payload = first.bank.tensor_payload()

        # The same weights through the pool's inheritance path: a borrowed bank
        # that was built for this geometry takes the rows as-is, which is what
        # ``L2ForkPool.warm_from`` hands a fresh fork.
        warmed = make_tiny_bank(cond_bridge=BRIDGE_KIND)
        before = measured(warmed, index, hidden, BiasTeacher())
        counts = warmed.apply_tensor_payload(payload)
        after = measured(warmed, index, hidden, BiasTeacher())
        self.assertEqual(int(counts.get("ignored") or 0), 0)
        self.assertGreater(
            after["delta_cos_cond"],
            before["delta_cos_cond"],
            msg="an unwarmed fork answers the anchor, so warming has to change the answer",
        )
        self.assertEqual(
            drift(answer(warmed, index, hidden), answer(first.bank, index, hidden)),
            0.0,
            msg="a warmed fork drifted from the clone it was warmed from",
        )
        self.assertAlmostEqual(after["delta_cos_cond"], trained["delta_cos_cond"], places=5)

        torch.manual_seed(SEED)
        reload = JitSynthesisSession(
            config(tmp, teacher="synthetic"),
            teacher_factory=boom_factory(),
            unet_loader=tiny_unet_loader,
        )
        self.assertEqual(
            drift(answer(reload.bank, index, hidden), answer(first.bank, index, hidden)),
            0.0,
            msg="the save lost rows, so the next turn would have to re-learn them",
        )


class BackgroundChunkFreshnessTest(DeterministicTestCase):
    def test_every_chunk_scores_the_model_it_now_has(self) -> None:
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        session = JitSynthesisSession(
            bg_config(tmp, bootstrap_steps=24, evolve_steps=4, finish_steps=3),
            teacher_factory=BiasTeacher,
            unet_loader=tiny_unet_loader,
        )
        session.start_pre_evolve(
            tap(16), PROMPT, bootstrap_prompts=list(BOOTSTRAP_PROMPTS), threaded=False
        )
        session.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        status = session.start_background_evolve(threaded=False)
        self.assertTrue(bool(status.get("started")))

        rows = chunk_rows(tmp)
        self.assertGreaterEqual(len(rows), 1, msg="no background chunk reported at all")
        for row in rows:
            for key in ("delta_cos_cond", "delta_cos_pooled", "loss"):
                self.assertIsNotNone(row.get(key), msg=f"chunk row lost {key}: {row}")

        # The last row is the model as it stands now: recompute the probe the same
        # way and it must agree.  A row frozen at the turn's opening measurement
        # -- the bug this pins -- cannot, because the walk moved the delta.
        pair = session._bg_pairs[0]
        remembered = session._empty_baseline_pair()
        with torch.no_grad():
            out = session.bank.condition(int(session.primary), pair.tap)
            fresh = clip_distill_loss(
                out["prompt_embeds"],
                pair.cond,
                out["pooled"],
                pair.pooled,
                baseline_cond=None if remembered is None else remembered[0],
                baseline_pooled=None if remembered is None else remembered[1],
            )
        self.assertAlmostEqual(
            float(rows[-1]["delta_cos_cond"]),
            _number(fresh["delta_cos_cond"]),
            places=6,
            msg="the chunk row reported a stale delta, not the model it just taught",
        )
        if len(rows) > 1:
            spread = {round(float(row["delta_cos_cond"]), 6) for row in rows}
            self.assertGreater(
                len(spread),
                1,
                msg="every chunk pasted the same delta: the walk stopped reporting",
            )


class BackendSwitchTest(DeterministicTestCase):
    def test_the_bridge_is_a_switch_and_a_typo_costs_a_note_not_a_picture(self) -> None:
        tmp = self.state_dir()
        for requested, expected, label in (
            ("", BRIDGE_KIND, "the production default is the fork"),
            ("fork_swiglu", BRIDGE_KIND, "the knob name resolves"),
            (BRIDGE_KIND, BRIDGE_KIND, "so does the kind a saved header carries"),
            ("perceiver", SDXL_COND_BRIDGE, "the old answer, asked by name"),
            ("sdxl", SDXL_COND_BRIDGE, "and by the name a bank already uses"),
            ("nonsense-bridge", BRIDGE_KIND, "a typo falls back instead of losing the turn"),
        ):
            self.assertEqual(
                config(tmp, cond_bridge_backend=requested).cond_bridge_backend_choice(),
                expected,
                msg=label,
            )
        with mock.patch.dict(os.environ, {COND_BRIDGE_ENV: COND_BRIDGE_PERCEIVER}):
            self.assertEqual(
                config(tmp).cond_bridge_backend_choice(),
                SDXL_COND_BRIDGE,
                msg="the environment cannot reach the backend",
            )
        self.assertEqual(config(tmp).cond_bridge_backend_choice(), BRIDGE_KIND)


if __name__ == "__main__":
    unittest.main()
