"""Read the vessel back without ever bending it before it is ready.

Two guards live in :mod:`xmoe_rw.linguistic_rw`, and these tests are the proof
that they are guards rather than intentions.

*down (neural read-back).*  A :class:`ResidualForkExpert` is exactly the
identity until an *objective* gate releases it -- same object out, and
``max_abs_delta() == 0.0`` to the bit.  A step that makes the read-back worse
than the plain vessel (``alpha = 0``) is undone in full, optimizer moments
included, and the fork keeps ``alpha = 0``; only measured gain opens the gate,
and a gated fork is handed to the pool with its weight diff so the next turn
starts from it.  The RMSNorm in front of the low-rank path is checked as maths,
not decoration: a tap of amplitude ``[-108, +108]`` must produce the same
bounded delta as the same tap at unit scale.

*up (meta-read).*  ``build_meta_map`` ranks live forks across both tracks and
advises ``bypass | mature | activate | fork``.  ``apply_meta_directive`` grants
bookkeeping and refuses the gate: every bypass key comes back refused, and an
``activate`` on an ungated fork only leaves a request behind -- the pool state
never moves because a model asked nicely.

Covered:

* immature identity, and the trained delta actually flowing once gated;
* a state write cannot open a gate, and evidence is checked line by line;
* kept step beats the vessel / regressing step rolls back weights *and* Adam
  moments / non-finite grads and non-finite input refused whole;
* the objective reward floor and a reward function that cannot be scored;
* scale stabilisation on real 125B amplitudes;
* meta-map ranking over both tracks and all four advice actions;
* directives applied, gate bypass refused, activation only requested.
"""

from __future__ import annotations

import copy
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch

from xmoe_rw.l2_fork_pool import (
    STATE_ARCHIVED,
    STATE_FORKED,
    STATE_GATED_ACTIVE,
    STATE_MATURING,
    TRACK_LINGUISTIC_RW,
    TRACK_MODALITY_GEN,
    L2ForkPool,
    key_from_tap,
)
from xmoe_rw.linguistic_rw import (
    ACTION_ACTIVATE,
    ACTION_BYPASS,
    ACTION_FORK,
    ACTION_MATURE,
    ACTIONS,
    DEFAULT_ACTIVATE_COS,
    DEFAULT_BYPASS_FLOOR,
    DEFAULT_MATURE_COS,
    DIRECTIVE_ACTIONS,
    GATE_BYPASS_KEYS,
    GATE_JUDGE,
    LinguisticForkTrainer,
    LinguisticRwError,
    LinguisticRwJudge,
    ResidualForkExpert,
    RmsAnchorNorm,
    apply_meta_directive,
    apply_meta_directives,
    build_meta_map,
    cosine_of,
    proficiency,
    read_back_loss,
    recommend_action,
)

DIM = 64
RANK = 8


def randn(*shape, seed: int = 7) -> torch.Tensor:
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return torch.randn(*shape, generator=gen)


def core(expert: ResidualForkExpert, hidden: torch.Tensor) -> torch.Tensor:
    """The low-rank path without ``alpha``, so a target can be aimed at it."""
    with torch.no_grad():
        return expert.up(torch.nn.functional.silu(expert.down(expert.norm(hidden))))


def optim_tensors(state: dict) -> dict[str, torch.Tensor]:
    """Flatten the optimizer state so a rollback can be compared bit by bit."""
    found: dict[str, torch.Tensor] = {}

    def walk(label: str, value) -> None:
        if isinstance(value, torch.Tensor):
            found[label] = value
        elif isinstance(value, dict):
            for key, inner in value.items():
                walk(f"{label}.{key}", inner)
        elif isinstance(value, (list, tuple)):
            for index, inner in enumerate(value):
                walk(f"{label}[{index}]", inner)

    walk("root", state)
    return found


def assert_same_tensor(case: unittest.TestCase, before: dict, after: dict, *, label: str) -> None:
    left, right = optim_tensors(before), optim_tensors(after)
    case.assertEqual(sorted(left), sorted(right), f"{label}: optimizer state shape changed")
    for name in left:
        case.assertTrue(
            torch.equal(left[name], right[name]),
            f"{label}: optimizer moment {name} survived a refused step",
        )


# --------------------------------------------------------------------------- #
# the identity claim
# --------------------------------------------------------------------------- #
class ImmatureIdentityTest(unittest.TestCase):
    def test_an_ungated_fork_is_the_exact_identity(self) -> None:
        expert = ResidualForkExpert(DIM, RANK, seed=11)
        hidden = randn(5, DIM, seed=3)
        self.assertEqual(expert.alpha_value(), 0.0)
        self.assertFalse(expert.gated)
        served = expert.serve(hidden)
        self.assertIs(served, hidden, "an immature fork must hand back the caller's tensor")
        self.assertTrue(torch.equal(served, hidden))
        self.assertEqual(expert.max_abs_delta(hidden), 0.0)
        self.assertEqual(
            float(read_back_loss(expert.serve(hidden), randn(5, DIM, seed=4)).item()),
            float(read_back_loss(hidden, randn(5, DIM, seed=4)).item()),
        )

    def test_a_state_write_cannot_open_the_gate(self) -> None:
        expert = ResidualForkExpert(DIM, RANK, seed=11)
        with self.assertRaises(LinguisticRwError) as ctx:
            expert.set_state(STATE_GATED_ACTIVE)
        self.assertIn("open_gate", str(ctx.exception))
        self.assertIn(GATE_JUDGE, str(ctx.exception))
        self.assertFalse(expert.gated)
        expert.set_state(STATE_MATURING)
        self.assertEqual(expert.gate_state, STATE_MATURING)
        with self.assertRaises(LinguisticRwError):
            expert.set_state("someday")

    def test_the_gate_reads_its_evidence_line_by_line(self) -> None:
        expert = ResidualForkExpert(DIM, RANK, seed=11)
        hidden = randn(4, DIM, seed=5)
        good = {"passed": True, "loss": 0.5, "baseline": 0.9, "cos": 0.8}
        for nothing in (None, {}, "please"):
            row = expert.open_gate(nothing)
            self.assertFalse(row["opened"])
            self.assertIn("objective", row["reason"])
        row = expert.open_gate({"passed": False, "reason": "not yet", "loss": 0.5,
                                "baseline": 0.9, "cos": 0.8})
        self.assertFalse(row["opened"])
        self.assertEqual(row["reason"], "not yet")
        # the model's favourite: a bare force flag, which is not a measurement
        row = expert.open_gate({"force": True, "bypass_quality_gate": True})
        self.assertFalse(row["opened"])
        self.assertIn("objective", row["reason"])
        # evidence that measures, but measures nothing (alpha is still zero)
        row = expert.open_gate(dict(good))
        self.assertFalse(row["opened"])
        self.assertIn("alpha", row["reason"])
        with torch.no_grad():
            expert.alpha.fill_(0.2)
        row = expert.open_gate({"passed": True, "loss": float("nan"), "baseline": 0.9, "cos": 0.8})
        self.assertFalse(row["opened"], "a non-finite measurement cannot open a gate")
        row = expert.open_gate({"passed": True, "loss": 0.95, "baseline": 0.9, "cos": 0.8})
        self.assertFalse(row["opened"], "a loss no better than the vessel cannot open a gate")
        self.assertGreaterEqual(expert.report()["gate_refusals"], 8)
        self.assertFalse(expert.gated)
        row = expert.open_gate(dict(good))
        self.assertTrue(row["opened"])
        self.assertTrue(expert.gated)
        self.assertEqual(expert.report()["gate_opens"], 1)

    def test_the_trained_delta_flows_once_the_gate_is_open(self) -> None:
        expert = ResidualForkExpert(DIM, RANK, seed=11)
        hidden = randn(3, DIM, seed=6)
        target = hidden + 0.4 * core(expert, hidden)
        loss = read_back_loss(expert.forward_train(hidden), target)
        loss.backward()
        self.assertIsNotNone(expert.alpha.grad)
        self.assertNotEqual(float(expert.alpha.grad.abs().sum().item()), 0.0,
                            "the learning path must carry a gradient even at alpha zero")
        with torch.no_grad():
            expert.alpha.fill_(0.4)
        expert.set_state(STATE_MATURING)
        opened = expert.open_gate({"passed": True, "loss": 0.01, "baseline": 0.5, "cos": 0.9})
        self.assertTrue(opened["opened"])
        served = expert.serve(hidden)
        self.assertFalse(torch.equal(served, hidden), "a gated fork has to bend the decode")
        self.assertGreater(expert.max_abs_delta(hidden), 0.0)


# --------------------------------------------------------------------------- #
# scale stabilisation
# --------------------------------------------------------------------------- #
class ScaleStabiliserTest(unittest.TestCase):
    def test_the_rms_norm_wilds_a_wide_tap_down_to_unit(self) -> None:
        norm = RmsAnchorNorm(DIM)
        wild = randn(4, DIM, seed=9) * 40.0
        self.assertGreater(float(wild.abs().max().item()), 80.0)
        out = norm(wild)
        rms = out.pow(2).mean(dim=-1).sqrt()
        self.assertTrue(torch.allclose(rms, torch.ones_like(rms), atol=1e-5))

    def test_the_norm_is_not_mean_centred(self) -> None:
        norm = RmsAnchorNorm(DIM)
        dc = torch.full((1, DIM), 50.0)
        out = norm(dc)
        self.assertGreater(float(out.mean().item()), 0.9,
                           "the vessel's DC component is signal, not offset")

    def test_delta_amplitude_does_not_grow_with_the_tap(self) -> None:
        expert = ResidualForkExpert(DIM, RANK, seed=13)
        with torch.no_grad():
            expert.alpha.fill_(1.0)
        unit = randn(3, DIM, seed=8)
        wild = unit * 60.0
        near = expert.max_abs_delta(unit)
        far = expert.max_abs_delta(wild)
        self.assertGreater(near, 0.0)
        self.assertLess(far, near * 1.05,
                        "an RMS-normed path cannot let a [-108, +108] tap inflate the delta")

    def test_a_real_amplitude_step_stays_finite_and_gets_clipped(self) -> None:
        expert = ResidualForkExpert(DIM, RANK, seed=13)
        hidden = randn(2, DIM, seed=10) * 55.0
        target = randn(2, DIM, seed=12) * 100.0
        trainer = LinguisticForkTrainer(expert, lr=1e-3, max_grad_norm=1.0)
        row = trainer.step(hidden, target)
        self.assertTrue(math.isfinite(row["grad_norm"]))
        self.assertTrue(row["clipped"], "a raw 125B tap has to hit the global norm clip")
        for name, value in expert.state_dict().items():
            self.assertTrue(bool(torch.isfinite(value).all()), f"{name} went non-finite")
        self.assertEqual(trainer.report()["guard"]["clipped"], 1)


# --------------------------------------------------------------------------- #
# keep or undo
# --------------------------------------------------------------------------- #
class KeepOrUndoTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="lingrw")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _aimed(self, expert: ResidualForkExpert, *, scale: float = 0.15, seed: int = 14):
        hidden = randn(4, DIM, seed=seed)
        return [(hidden, hidden + scale * core(expert, hidden))]

    def test_a_step_that_beats_the_vessel_is_kept(self) -> None:
        expert = ResidualForkExpert(DIM, RANK, seed=11)
        trainer = LinguisticForkTrainer(expert, lr=0.05)
        (hidden, target), = self._aimed(expert)
        base = trainer.baseline(hidden, target)
        row = trainer.step(hidden, target)
        self.assertFalse(row.get("refused"))
        self.assertTrue(row["kept"])
        self.assertLess(row["loss_after"], base["loss"])
        self.assertEqual(row["fork_id"], "")
        self.assertEqual(trainer.report()["steps_kept"], 1)

    def test_the_objective_gate_opens_the_fork_and_the_pool_keeps_it(self) -> None:
        pool = L2ForkPool(Path(self.tmp) / "pool_manifest.json", max_slots=4)
        record = pool.fork_from_l2("L12/E88", track=TRACK_LINGUISTIC_RW)
        expert = ResidualForkExpert(DIM, RANK, seed=11, fork_id=record.fork_id,
                                    origin_key=record.origin_key)
        trainer = LinguisticForkTrainer(
            expert, lr=0.05, pool=pool,
            judge=LinguisticRwJudge(min_gain=0.0, min_cos=-0.9),
        )
        (hidden, target), = self._aimed(expert)
        row = trainer.step(hidden, target)
        self.assertTrue(row["kept"])
        self.assertTrue(row["gate"]["passed"])
        self.assertTrue(row["gate_opened"])
        self.assertTrue(expert.gated)
        stored = pool.get(record.fork_id)
        self.assertEqual(stored.state, STATE_GATED_ACTIVE)
        self.assertGreater(stored.steps, 0)
        weights = pool.get_weights(record.fork_id)
        self.assertEqual(
            sorted(weights), ["alpha", "down", "norm_weight", "up"]
        )
        self.assertAlmostEqual(float(weights["alpha"].reshape(-1)[0].item()),
                               expert.alpha_value(), places=6)
        self.assertTrue((Path(self.tmp) / "pool_manifest.json").is_file())

    def test_a_regressing_step_rolls_back_weights_and_moments(self) -> None:
        expert = ResidualForkExpert(DIM, RANK, seed=11)
        trainer = LinguisticForkTrainer(expert, lr=0.01)
        pair = self._aimed(expert, scale=0.05)
        for hidden, target in pair:
            trainer.step(hidden, target)
        pre_alpha = expert.alpha_value()
        self.assertGreater(pre_alpha, 0.0, "the kept steps should have grown alpha")
        self.assertGreater(len(trainer.guard.optimizer.state), 0, "moments must exist to roll back")
        pre_optim = copy.deepcopy(trainer.guard.optimizer.state_dict())
        pre_params = {name: value.clone() for name, value in expert.named_parameters()}
        (hidden, target), = pair
        trainer.optimizer.param_groups[0]["lr"] = 60.0
        row = trainer.step(hidden, target)
        self.assertFalse(row["kept"])
        self.assertIn("worse than the vessel", row["reason"])
        self.assertAlmostEqual(expert.alpha_value(), pre_alpha, places=7,
                               msg="a refused step must put alpha back exactly where it was")
        for name, value in expert.named_parameters():
            self.assertTrue(torch.equal(value, pre_params[name]), f"{name} kept a refused write")
        assert_same_tensor(self, pre_optim, trainer.guard.optimizer.state_dict(),
                           label="rollback")
        report = trainer.report()
        self.assertEqual(report["steps_worse_than_vessel"], 1)
        self.assertEqual(report["steps_kept"], 1)
        self.assertEqual(report["guard"]["rolled_back"], 0,
                         "the vessel check, not the numeric guard, refused this one")

    def test_non_finite_grads_are_refused_and_fully_reverted(self) -> None:
        expert = ResidualForkExpert(DIM, RANK, seed=11)
        trainer = LinguisticForkTrainer(expert, lr=0.01)
        (hidden, target), = self._aimed(expert, scale=0.05)
        expert.up.weight.register_hook(lambda grad: grad * float("nan"))
        pre_optim = copy.deepcopy(trainer.guard.optimizer.state_dict())
        pre_params = {name: value.clone() for name, value in expert.named_parameters()}
        row = trainer.step(hidden, target)
        self.assertFalse(row["kept"])
        self.assertIn("non_finite_grads", row["reason"])
        self.assertEqual(row["n_non_finite_grad_params"], 1)
        self.assertEqual(expert.alpha_value(), 0.0)
        for name, value in expert.named_parameters():
            self.assertTrue(torch.equal(value, pre_params[name]))
        assert_same_tensor(self, pre_optim, trainer.guard.optimizer.state_dict(),
                           label="non-finite grads")
        self.assertEqual(trainer.report()["guard"]["refused_non_finite_grads"], 1)

    def test_a_non_finite_tap_is_refused_before_anything_moves(self) -> None:
        expert = ResidualForkExpert(DIM, RANK, seed=11)
        trainer = LinguisticForkTrainer(expert, lr=0.01)
        (hidden, target), = self._aimed(expert, scale=0.05)
        poisoned = hidden.clone()
        poisoned[0, 0] = float("nan")
        pre_params = {name: value.clone() for name, value in expert.named_parameters()}
        row = trainer.step(poisoned, target)
        self.assertFalse(row["kept"])
        self.assertIn("non_finite_loss", row["reason"])
        for name, value in expert.named_parameters():
            self.assertTrue(torch.equal(value, pre_params[name]))
        self.assertEqual(expert.alpha_value(), 0.0)

    def test_the_objective_reward_floor_can_veto_an_improving_step(self) -> None:
        expert = ResidualForkExpert(DIM, RANK, seed=11)
        trainer = LinguisticForkTrainer(
            expert, lr=0.05,
            judge=LinguisticRwJudge(min_gain=0.0, min_cos=-0.9, min_reward=0.5),
            reward_of=lambda out, want: 0.1,
        )
        (hidden, target), = self._aimed(expert)
        row = trainer.step(hidden, target)
        self.assertFalse(row["kept"])
        self.assertIn("reward", row["reason"])
        self.assertEqual(expert.alpha_value(), 0.0)
        self.assertFalse(expert.gated)

    def test_a_reward_that_cannot_be_scored_cannot_keep_a_step(self) -> None:
        expert = ResidualForkExpert(DIM, RANK, seed=11)

        def angry(out, want):
            raise ZeroDivisionError("no reward today")

        trainer = LinguisticForkTrainer(expert, lr=0.05, reward_of=angry)
        (hidden, target), = self._aimed(expert)
        row = trainer.step(hidden, target)
        self.assertFalse(row["kept"])
        self.assertIn("reward function failed", row["reason"])
        self.assertEqual(expert.alpha_value(), 0.0)

    def test_a_run_stops_when_a_request_arrives(self) -> None:
        expert = ResidualForkExpert(DIM, RANK, seed=11)
        trainer = LinguisticForkTrainer(expert, lr=0.02)
        pairs = self._aimed(expert) * 3
        row = trainer.run(pairs, steps=5, yield_check=lambda: False)
        self.assertEqual(row["stopped"], "yielded")
        self.assertEqual(row["steps_taken"], 0)
        with self.assertRaises(LinguisticRwError):
            trainer.run([])
        with self.assertRaises(LinguisticRwError):
            trainer.run(pairs, steps=0)

    def test_snapshot_and_restore_return_a_live_fork_whole(self) -> None:
        expert = ResidualForkExpert(DIM, RANK, seed=11)
        with torch.no_grad():
            expert.alpha.fill_(0.3)
        expert.set_state(STATE_MATURING)
        snap = expert.snapshot()
        expert.open_gate({"passed": True, "loss": 0.1, "baseline": 0.5, "cos": 0.9})
        self.assertTrue(expert.gated)
        expert.restore(snap)
        self.assertFalse(expert.gated)
        self.assertEqual(expert.gate_state, STATE_MATURING)
        self.assertEqual(expert.gate_evidence, {})
        self.assertAlmostEqual(expert.alpha_value(), 0.3, places=7)
        with self.assertRaises(LinguisticRwError):
            expert.restore({"params": {"nope": torch.zeros(1)}})


# --------------------------------------------------------------------------- #
# the meta map
# --------------------------------------------------------------------------- #
class MetaMapTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="lingmap")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def _pool(self, **kwargs) -> L2ForkPool:
        return L2ForkPool(Path(self.tmp) / "pool_manifest.json", max_slots=8, **kwargs)

    @staticmethod
    def _tilt(probe: torch.Tensor, sim: float, *, seed: int) -> torch.Tensor:
        """A unit key whose cosine against ``probe`` is exactly ``sim``."""
        orth = randn(int(probe.numel()), seed=seed)
        orth = orth - probe * float(torch.dot(probe, orth).item())
        orth = orth / orth.norm()
        key = float(sim) * probe + math.sqrt(max(0.0, 1.0 - float(sim) ** 2)) * orth
        return key / key.norm()

    def test_an_empty_pool_says_bypass(self) -> None:
        pool = self._pool()
        meta = build_meta_map(randn(1, DIM, seed=21), pool)
        self.assertEqual(meta["action"], ACTION_BYPASS)
        self.assertEqual(meta["best_sim"], 0.0)
        self.assertEqual(meta["live"], 0)
        self.assertEqual(meta["candidates"], [])
        self.assertEqual(meta["probe_dim"], DIM)
        self.assertIn("quality gate", meta["hint"])

    def test_candidates_span_both_tracks_and_carry_the_brief(self) -> None:
        pool = self._pool()
        probe = key_from_tap(randn(1, DIM, seed=21))
        gen = pool.fork_from_l2("L12/E88", track=TRACK_MODALITY_GEN)
        lang = pool.fork_from_l2("region:vision-think", track=TRACK_LINGUISTIC_RW)
        pool.set_key(gen.fork_id, self._tilt(probe, 0.30, seed=31))
        pool.set_key(lang.fork_id, self._tilt(probe, 0.90, seed=32))
        pool.mark(lang.fork_id, STATE_MATURING, score=0.88, steps=40)
        meta = build_meta_map(randn(1, DIM, seed=21), pool, top_k=4)
        self.assertEqual(meta["live"], 2)
        self.assertEqual([row["fork_id"] for row in meta["candidates"]],
                         [lang.fork_id, gen.fork_id])
        self.assertAlmostEqual(meta["candidates"][0]["sim"], 0.90, places=5)
        self.assertEqual(meta["candidates"][0]["track"], TRACK_LINGUISTIC_RW)
        self.assertEqual(meta["candidates"][1]["origin_key"], "L12/E88")
        for row in meta["candidates"]:
            self.assertTrue(0.0 <= row["proficiency"] <= 1.0)
            self.assertIn(row["state"], (STATE_FORKED, STATE_MATURING, STATE_GATED_ACTIVE))
            self.assertIn(row["action"], ACTIONS)
            self.assertIsInstance(row["idle_turns"], int)
        self.assertGreater(meta["candidates"][0]["proficiency"],
                           meta["candidates"][1]["proficiency"])

    def test_top_k_and_missing_keys_are_handled(self) -> None:
        pool = self._pool()
        probe = key_from_tap(randn(1, DIM, seed=22))
        ids = []
        for index in range(5):
            record = pool.fork_from_l2(f"region:{index}", track=TRACK_LINGUISTIC_RW)
            pool.set_key(record.fork_id, self._tilt(probe, 0.95 - 0.1 * index, seed=40 + index))
            ids.append(record.fork_id)
        orphan = pool.fork_from_l2("region:none", track=TRACK_LINGUISTIC_RW)
        meta = build_meta_map(randn(1, DIM, seed=22), pool, top_k=2)
        self.assertEqual(len(meta["candidates"]), 2)
        self.assertEqual(meta["candidates"][0]["fork_id"], ids[0])
        self.assertNotIn(orphan.fork_id, [row["fork_id"] for row in meta["candidates"]])
        self.assertEqual(meta["live"], 6)
        with self.assertRaises(LinguisticRwError):
            build_meta_map(randn(1, DIM, seed=22), pool, top_k=0)

    def test_advice_covers_all_four_actions(self) -> None:
        pool = self._pool()
        probe = key_from_tap(randn(1, DIM, seed=23))
        cases = [
            (TRACK_LINGUISTIC_RW, 0.95, STATE_GATED_ACTIVE, ACTION_ACTIVATE),
            (TRACK_LINGUISTIC_RW, 0.70, STATE_GATED_ACTIVE, ACTION_MATURE),
            (TRACK_MODALITY_GEN, 0.60, STATE_MATURING, ACTION_MATURE),
            (TRACK_MODALITY_GEN, 0.40, STATE_FORKED, ACTION_FORK),
            (TRACK_MODALITY_GEN, 0.05, STATE_GATED_ACTIVE, ACTION_BYPASS),
        ]
        for index, (track, sim, state, wanted) in enumerate(cases):
            record = pool.fork_from_l2(f"region:{index}", track=track)
            pool.set_key(record.fork_id, self._tilt(probe, sim, seed=50 + index))
            if state in (STATE_MATURING, STATE_GATED_ACTIVE):
                pool.mark(record.fork_id, STATE_MATURING, force=True)
            if state == STATE_GATED_ACTIVE:
                pool.mark(record.fork_id, STATE_GATED_ACTIVE, note="measured")
            meta = build_meta_map(randn(1, DIM, seed=23), pool, top_k=8)
            row = next(r for r in meta["candidates"] if r["fork_id"] == record.fork_id)
            self.assertEqual(row["action"], wanted, f"sim={sim} state={state}")
            self.assertEqual(meta["action"], meta["candidates"][0]["action"],
                             "the verdict must always be the top candidate's advice")

    def test_recommend_action_uses_the_configured_thresholds(self) -> None:
        pool = self._pool()
        gated = pool.fork_from_l2("region:a", track=TRACK_LINGUISTIC_RW)
        pool.mark(gated.fork_id, STATE_MATURING, force=True)
        pool.mark(gated.fork_id, STATE_GATED_ACTIVE, note="measured")
        raw = pool.fork_from_l2("region:b", track=TRACK_MODALITY_GEN)
        self.assertEqual(recommend_action(0.9, gated), ACTION_ACTIVATE)
        self.assertEqual(recommend_action(0.6, gated), ACTION_MATURE)
        self.assertEqual(recommend_action(0.9, raw), ACTION_MATURE)
        self.assertEqual(recommend_action(0.2, raw), ACTION_FORK)
        self.assertEqual(recommend_action(0.05, raw), ACTION_BYPASS)
        self.assertEqual(recommend_action(0.99, None), ACTION_BYPASS)
        parked = pool.fork_from_l2("region:c", track=TRACK_LINGUISTIC_RW)
        pool.archive(parked.fork_id)
        self.assertEqual(recommend_action(0.99, parked), ACTION_FORK)
        self.assertEqual(
            recommend_action(0.6, gated, activate_cos=0.5), ACTION_ACTIVATE
        )
        self.assertEqual(
            recommend_action(0.3, raw, mature_cos=0.2), ACTION_MATURE
        )
        self.assertEqual(
            recommend_action(0.2, raw, bypass_floor=0.3), ACTION_BYPASS
        )
        self.assertEqual(DEFAULT_ACTIVATE_COS, 0.75)
        self.assertEqual(DEFAULT_MATURE_COS, 0.45)
        self.assertEqual(DEFAULT_BYPASS_FLOOR, 0.15)

    def test_proficiency_trusts_quality_over_grinding(self) -> None:
        pool = self._pool()
        sharp = pool.fork_from_l2("region:sharp", track=TRACK_LINGUISTIC_RW)
        dull = pool.fork_from_l2("region:dull", track=TRACK_LINGUISTIC_RW)
        pool.mark(sharp.fork_id, STATE_MATURING, score=0.95, score_pooled=0.4, steps=1)
        pool.mark(dull.fork_id, STATE_MATURING, score=0.10, score_pooled=0.05, steps=400)
        self.assertGreater(proficiency(sharp), proficiency(dull))
        self.assertEqual(proficiency(sharp), round(proficiency(sharp), 6))


# --------------------------------------------------------------------------- #
# the directive back
# --------------------------------------------------------------------------- #
class MetaDirectiveTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix="lingdir")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.pool = L2ForkPool(Path(self.tmp) / "pool_manifest.json", max_slots=8)
        self.record = self.pool.fork_from_l2(
            "L3/E7", track=TRACK_LINGUISTIC_RW, prefill_weight=12.0
        )

    def test_bookkeeping_directives_are_granted(self) -> None:
        fid = self.record.fork_id
        row = apply_meta_directive({"action": "touch", "fork_id": fid, "steps": 4}, self.pool)
        self.assertTrue(row["applied"])
        self.assertEqual(self.pool.get(fid).steps, 4)
        row = apply_meta_directive(
            {"action": "note", "fork_id": fid, "note": "keep it near the vision tokens"}, self.pool
        )
        self.assertTrue(row["applied"])
        self.assertEqual(self.pool.get(fid).meta["llm_note"],
                         "keep it near the vision tokens")
        row = apply_meta_directive(
            {"action": "prioritize", "fork_id": fid, "priority": 3}, self.pool
        )
        self.assertTrue(row["applied"])
        self.assertEqual(self.pool.get(fid).meta["priority"], 3)
        row = apply_meta_directive({"action": "mature", "fork_id": fid}, self.pool)
        self.assertTrue(row["applied"])
        self.assertEqual(self.pool.get(fid).state, STATE_MATURING)
        row = apply_meta_directive(
            {"action": "fork", "origin_key": "L12/E88", "track": TRACK_MODALITY_GEN}, self.pool
        )
        self.assertTrue(row["applied"])
        child = self.pool.get(row["fork_id"])
        self.assertEqual(child.origin_key, "L12/E88")
        self.assertEqual(child.track, TRACK_MODALITY_GEN)
        self.assertEqual(child.state, STATE_FORKED)
        row = apply_meta_directive({"action": "archive", "fork_id": fid}, self.pool)
        self.assertTrue(row["applied"])
        self.assertEqual(self.pool.get(fid).state, STATE_ARCHIVED)
        self.assertEqual(row["state_before"], STATE_MATURING)

    def test_an_llm_can_never_open_a_quality_gate(self) -> None:
        fid = self.record.fork_id
        for key in GATE_BYPASS_KEYS:
            row = apply_meta_directive(
                {"action": "mature", "fork_id": fid, key: True}, self.pool
            )
            self.assertEqual(row["refused_keys"], [key])
            self.assertNotEqual(self.pool.get(fid).state, STATE_GATED_ACTIVE, key)
            self.assertNotEqual(row["state_after"], STATE_GATED_ACTIVE, key)
        # a bypass never reaches the gate even when handed straight to it
        expert = ResidualForkExpert(DIM, RANK, seed=11, fork_id=fid)
        self.assertFalse(expert.open_gate({"passed": True, "bypass_quality_gate": True,
                                           "force": True})["opened"])
        self.assertFalse(self.pool.get(fid).state == STATE_GATED_ACTIVE)
        self.assertIn("quality gate", build_meta_map(randn(1, DIM, seed=24), self.pool)["hint"])

    def test_activation_on_an_ungated_fork_is_only_a_request(self) -> None:
        fid = self.record.fork_id
        row = apply_meta_directive({"action": "activate", "fork_id": fid}, self.pool)
        self.assertFalse(row["applied"])
        self.assertEqual(row["action"], ACTION_ACTIVATE)
        self.assertEqual(row["state_before"], STATE_FORKED)
        self.assertEqual(row["state_after"], STATE_FORKED)
        self.assertIn(GATE_JUDGE, row["reason"])
        self.assertEqual(self.pool.get(fid).state, STATE_FORKED)
        self.assertTrue(self.pool.get(fid).meta["activation_requested"])
        # only a measurement moves it, and then the request is honoured
        self.pool.mark(fid, STATE_MATURING)
        self.pool.mark(fid, STATE_GATED_ACTIVE, note="measured gain", score=0.9)
        row = apply_meta_directive({"action": "activate", "fork_id": fid}, self.pool)
        self.assertTrue(row["applied"])
        self.assertEqual(row["state_after"], STATE_GATED_ACTIVE)

    def test_a_bypass_turn_only_skips_serving(self) -> None:
        row = apply_meta_directive({"action": "bypass", "fork_id": self.record.fork_id}, self.pool)
        self.assertTrue(row["applied"])
        self.assertTrue(self.pool.get(self.record.fork_id).meta["bypass_this_turn"])
        self.assertEqual(self.pool.get(self.record.fork_id).state, STATE_FORKED)

    def test_bad_directives_come_back_explained(self) -> None:
        fid = self.record.fork_id
        row = apply_meta_directive("activate it please", self.pool)
        self.assertFalse(row["applied"])
        self.assertIn("must be an object", row["reason"])
        row = apply_meta_directive({"action": ""}, self.pool)
        self.assertIn("no action", row["reason"])
        row = apply_meta_directive({"action": "self_deprecate", "fork_id": fid}, self.pool)
        self.assertIn("unknown directive action", row["reason"])
        self.assertIn("touch", row["reason"])
        row = apply_meta_directive({"action": "touch"}, self.pool)
        self.assertIn("needs a fork_id", row["reason"])
        row = apply_meta_directive({"action": "touch", "fork_id": "F99999"}, self.pool)
        self.assertIn("no fork", row["reason"])
        row = apply_meta_directive({"action": "fork"}, self.pool)
        self.assertIn("origin_key", row["reason"])
        row = apply_meta_directive({"action": "prioritize", "fork_id": fid,
                                    "priority": "lots"}, self.pool)
        self.assertIn("integer", row["reason"])
        self.assertFalse(row["applied"])
        self.assertEqual(self.pool.get(fid).state, STATE_FORKED)
        self.assertEqual(DIRECTIVE_ACTIONS[0], "touch")

    def test_a_batch_keeps_every_row_including_the_refusals(self) -> None:
        fid = self.record.fork_id
        rows = apply_meta_directives(
            [
                {"action": "touch", "fork_id": fid},
                {"action": "activate", "fork_id": fid},
                {"action": "nonsense"},
            ],
            self.pool,
        )
        self.assertEqual(len(rows), 3)
        self.assertEqual([row["applied"] for row in rows], [True, False, False])
        self.assertEqual(apply_meta_directives([], self.pool), [])


if __name__ == "__main__":
    unittest.main()
