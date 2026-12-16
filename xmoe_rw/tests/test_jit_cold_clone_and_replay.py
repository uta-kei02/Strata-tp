"""Cold clone RW slots and the JIT replay ring, on CPU with synthetic taps.

The base vessel's IQ3_S body is never written to: what a clone owns is a
*difference*, so an untrained bank must be the exact identity, and everything
it learns must fit one ``.safetensors`` beside the replay ring.  A sequence tap
is the normal input -- the prefill booster hands over the whole token column --
and a single ``[1, N]`` row is just ``T == 1``, which has to keep working.

Covered:

* an untrained clone changes nothing, proven against a literal ``0.0``;
* save / load round trip through exactly one file, bit for bit, with no temp
  residue and one rename;
* the router gate stays shut for an unrelated tap, and fires once the clone has
  actually served the scene;
* ``[N]`` / ``[1, N]`` / ``[T, N]`` / ``[B, T, N]`` reach the same
  ``[1, 77, prompt_dim]`` conditioning plus pooled plane, and the row path is
  bit-identical to the ``[N]`` path it replaced;
* a long tap trains: the CLIP distill loss falls for ``T`` of 1, 16, 77, 128;
* the replay ring decides ``bootstrap`` -> ``evolve`` -> ``direct_clip_free``,
  caps itself, pools ``[T, N]`` into one key, and persists atomically.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch

from xmoe_rw.cold_clone_rw import (
    ColdCloneError,
    ColdExpertCloneBank,
    ColdSlot,
    MAX_PRE_TAP_TOKENS,
    normalize_hidden,
    sequence_embedding,
    sequence_shapes,
)
from xmoe_rw.jit_replay import (
    JIT_REPLAY_FORMAT,
    MODE_BOOTSTRAP,
    MODE_DIRECT,
    MODE_EVOLVE,
    REPLAY_STATE_FILENAME,
    JitExperience,
    JitReplayBuffer,
    JitReplayError,
    prompt_hash,
)
from xmoe_rw.jit_synthesis import JitGuard, clip_distill_loss

DIM = 32
PROMPT_DIM = 24
SLOTS = ((0, 0), (1, 3), (2, 5))


def make_bank(slots: Any = SLOTS, **kw: Any) -> ColdExpertCloneBank:
    """A bank small enough to train on a laptop, geometry otherwise unchanged."""
    geo = {
        "anchor_dim": DIM,
        "rank": 2,
        "prompt_dim": PROMPT_DIM,
        "n_prompt_tokens": 77,
        "pooled_dim": 1280,
        "n_latents": 4,
        "latent_dim": 16,
        "heads": 2,
        "seed": 11,
    }
    geo.update(kw)
    return ColdExpertCloneBank(slots, **geo)


def tap(rows: int, *, seed: int = 5, dim: int = DIM) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(rows, dim, generator=gen)


def perturb(bank: ColdExpertCloneBank) -> ColdExpertCloneBank:
    """Give the clones something real to remember, then the round trip matters."""
    gen = torch.Generator().manual_seed(4)
    with torch.no_grad():
        for clone in range(bank.n_clones):
            bank.anchor_rw[clone].alpha.fill_(0.25 + 0.05 * clone)
            bank.anchor_rw[clone].up.weight.add_(
                torch.randn(bank.anchor_rw[clone].up.weight.shape, generator=gen) * 0.05
            )
            bank.router.keys[clone].add_(torch.randn(DIM, generator=gen) * 0.1)
            bank.interfaces[clone].bridge.latent_queries.add_(
                torch.randn(
                    bank.interfaces[clone].bridge.latent_queries.shape, generator=gen
                ) * 0.02
            )
    bank.bump_version(step=3)
    return bank


def wake(bank: ColdExpertCloneBank, clone: int = 0) -> ColdExpertCloneBank:
    """Open one bridge gate.

    An untrained bridge emits exactly zero conditioning by design, which would
    make any output comparison pass for the wrong reason.  Raising ``alpha``
    means "compare real conditioning", nothing more.
    """
    with torch.no_grad():
        bank.interfaces[clone].bridge.alpha.data.fill_(1.0)
    return bank


class ColdCloneIdentityTest(unittest.TestCase):
    def test_untrained_clone_is_an_exact_identity(self) -> None:
        bank = make_bank()
        row = bank.initial_identity(tap(16))
        self.assertTrue(row["exact_identity"], msg=str(row["clones"]))
        self.assertEqual(row["max_abs_delta"], 0.0)
        self.assertEqual(row["cond_max_abs"], 0.0)
        self.assertEqual(row["pooled_max_abs"], 0.0)
        self.assertEqual(len(row["clones"]), len(SLOTS))
        for one in row["clones"]:
            self.assertEqual(one["max_abs_delta"], 0.0)
            self.assertEqual(one["cond_shape"], [1, 77, PROMPT_DIM])
            self.assertEqual(one["pooled_shape"], [1, 1280])

    def test_a_trained_clone_is_no_longer_the_identity(self) -> None:
        bank = perturb(make_bank())
        out = bank.condition(0, tap(16))
        self.assertGreater(out["rw_delta_max_abs"], 0.0)
        self.assertFalse(bank.initial_identity(tap(16))["exact_identity"])

    def test_alpha_zero_gate_is_the_identity_even_with_weights(self) -> None:
        bank = make_bank()
        with torch.no_grad():
            bank.anchor_rw[0].up.weight.normal_()
        self.assertEqual(bank.condition(0, tap(8))["rw_delta_max_abs"], 0.0)
        bank.anchor_rw[0].alpha.data.fill_(1.0)
        self.assertGreater(bank.condition(0, tap(8))["rw_delta_max_abs"], 0.0)
        bank.anchor_rw[0].off()
        self.assertEqual(bank.condition(0, tap(8))["rw_delta_max_abs"], 0.0)


class ColdClonePersistenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="xmoe-jit-clone-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_one_file_round_trip_is_bit_identical(self) -> None:
        bank = perturb(make_bank())
        target = self.tmp / "cold_clone.safetensors"
        written = bank.save(target)
        self.assertEqual(written, target)
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["cold_clone.safetensors"])

        header = ColdExpertCloneBank.header(target)
        self.assertEqual(header["meta"]["format"], "xmoe.cold_clone.1")
        self.assertEqual(header["meta"]["rw_version"], bank.rw_version)
        self.assertEqual(header["compat_hash"], bank.compat_hash())
        self.assertEqual(bank.verify_against(header["meta"]), [])

        back = ColdExpertCloneBank.load(target)
        self.assertEqual(back.n_clones, bank.n_clones)
        self.assertEqual([s.key for s in back.slots], [s.key for s in bank.slots])
        self.assertEqual(back.rw_version, bank.rw_version)
        left, right = bank._tensor_payload(), back._tensor_payload()
        self.assertEqual(sorted(left), sorted(right))
        for name in sorted(left):
            self.assertTrue(
                torch.equal(left[name], right[name]),
                msg=f"{name} changed across the round trip",
            )
        self.assertTrue(
            torch.equal(
                bank.condition(0, tap(16))["prompt_embeds"],
                back.condition(0, tap(16))["prompt_embeds"],
            )
        )

    def test_save_refuses_any_other_suffix_and_leaves_no_temp(self) -> None:
        bank = make_bank()
        with self.assertRaises(ColdCloneError):
            bank.save(self.tmp / "bank.pt")
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_header_refuses_a_file_that_is_not_a_clone_bank(self) -> None:
        other = self.tmp / "other.safetensors"
        from safetensors.torch import save_file

        save_file({"strange": torch.zeros(3)}, str(other))
        with self.assertRaises(ColdCloneError):
            ColdExpertCloneBank.header(other)


class RouterGateTest(unittest.TestCase):
    def test_an_unrelated_tap_fires_nothing(self) -> None:
        bank = make_bank()
        row = bank.route(tap(32, seed=99))
        self.assertLess(row["max_gate"], 0.5)
        self.assertEqual(row["n_active"], 0)
        self.assertEqual(row["active"], [])

    def test_observe_walks_the_key_so_the_scene_fires_its_clone(self) -> None:
        bank = make_bank()
        scene = tap(24, seed=13)
        self.assertNotIn(bank.slots[1].key, bank.route(scene)["active"])
        bank.observe(1, scene, rate=0.6)
        row = bank.route(scene)
        self.assertIn(bank.slots[1].key, row["active"])
        self.assertEqual(row["primary"], 1)
        self.assertGreater(row["max_gate"], 0.5)
        other = bank.route(tap(24, seed=77))
        self.assertLess(other["max_gate"], 0.9)

    def test_the_gate_scales_with_similarity(self) -> None:
        bank = make_bank()
        base = tap(16, seed=21)
        bank.observe(2, base, rate=0.9)
        near = bank.route(base)["gates"][2]
        far = bank.route(tap(16, seed=22))["gates"][2]
        self.assertGreater(near, far)


class SequenceTapTest(unittest.TestCase):
    def test_every_accepted_layout_reaches_sdxl_conditioning(self) -> None:
        bank = make_bank()
        for rows in (1, 16, 77, 128):
            for given, layout in (
                (tap(rows), "sequence" if rows != 1 else "row"),
                (tap(rows).unsqueeze(0), "sequence" if rows != 1 else "row"),
            ):
                out = bank.condition(0, given)
                self.assertEqual(out["cond_shape"], [1, 77, PROMPT_DIM])
                self.assertEqual(out["pooled_shape"], [1, 1280])
                self.assertEqual(out["sequence"]["n_tokens"], rows)
                self.assertEqual(out["sequence"]["dim"], DIM)
                self.assertEqual(out["hidden_tilde_batched"].shape, (1, rows, DIM))
            shapes = sequence_shapes(tap(rows), dim=DIM)
            self.assertEqual(shapes["n_tokens"], rows)
            self.assertEqual(shapes["layout"], layout if rows != 1 else "row")

    def test_a_bare_vector_is_the_same_tap_as_its_row(self) -> None:
        bank = wake(make_bank(), 1)
        vector = tap(1)[0]
        as_row = vector.unsqueeze(0)
        left = bank.condition(1, vector)
        right = bank.condition(1, as_row)
        self.assertEqual(left["sequence"]["layout"], "vector")
        self.assertEqual(right["sequence"]["layout"], "row")
        self.assertTrue(torch.equal(left["prompt_embeds"], right["prompt_embeds"]))
        self.assertTrue(torch.equal(left["pooled"], right["pooled"]))
        self.assertEqual(left["hidden_tilde"].shape, (DIM,))
        self.assertEqual(tuple(right["hidden_tilde"].shape), (1, DIM))
        self.assertTrue(torch.equal(left["hidden_tilde"], right["hidden_tilde"][0]))

    def test_batched_taps_keep_their_batch(self) -> None:
        bank = make_bank()
        batched = torch.stack([tap(16, seed=3), tap(16, seed=4)], dim=0)
        out = bank.condition(0, batched)
        self.assertEqual(out["sequence"]["batch"], 2)
        self.assertEqual(out["sequence"]["n_tokens"], 16)

    def test_the_whole_sequence_survives_into_the_bridge(self) -> None:
        bank = wake(make_bank())
        rows = tap(128)
        head_only = bank.condition(0, rows[:1])
        full = bank.condition(0, rows)
        self.assertFalse(torch.equal(head_only["prompt_embeds"], full["prompt_embeds"]))
        self.assertEqual(head_only["sequence"]["n_tokens"], 1)
        self.assertEqual(full["sequence"]["n_tokens"], 128)

    def test_wrong_width_and_a_scalar_are_refused(self) -> None:
        bank = make_bank()
        with self.assertRaises(ColdCloneError):
            bank.condition(0, torch.randn(8, DIM + 7))
        with self.assertRaises(ColdCloneError):
            normalize_hidden(torch.tensor(1.0))
        with self.assertRaises(ColdCloneError):
            normalize_hidden(torch.zeros(1, 1, 1, 1))
        with self.assertRaises(ColdCloneError):
            normalize_hidden(torch.zeros(0, DIM))
        with self.assertRaises(ColdCloneError):
            normalize_hidden(torch.zeros(4, 0, DIM))
        with self.assertRaises(ColdCloneError):
            normalize_hidden(tap(400), max_tokens=MAX_PRE_TAP_TOKENS)
        self.assertEqual(
            normalize_hidden(tap(MAX_PRE_TAP_TOKENS), max_tokens=MAX_PRE_TAP_TOKENS)[1][
                "n_tokens"
            ],
            MAX_PRE_TAP_TOKENS,
        )

    def test_a_rejected_clone_index_is_reported(self) -> None:
        bank = make_bank()
        with self.assertRaises(ColdCloneError):
            bank.condition(99, tap(4))


def train_clone(
    bank: ColdExpertCloneBank, hidden: torch.Tensor, steps: int = 6
) -> tuple[List[float], Dict[str, Any]]:
    """Six guarded Adam steps against one synthetic CLIP, per sequence length."""
    from xmoe_rw.jit_synthesis import SyntheticCondTeacher

    teacher = SyntheticCondTeacher(
        anchor_dim=DIM, n_prompt_tokens=77, prompt_dim=PROMPT_DIM, pooled_dim=1280,
        latent_dim=16, seed=17,
    )
    target_cond, target_pooled = teacher.encode("a red fox in the snow", hidden)
    keys = [bank.slots[i].key for i in bank.slots_for(None)]
    params = bank.trainable_parameters(keys)
    optimizer = torch.optim.Adam(params, lr=3e-2)
    guard = JitGuard(bank, optimizer, max_grad_norm=1.0)
    losses: List[float] = []
    for _ in range(steps):
        out = bank.condition(0, hidden)
        loss = clip_distill_loss(
            out["prompt_embeds"], target_cond, out["pooled"], target_pooled
        )["loss"]
        losses.append(float(loss.detach().item()))
        guard.step(loss, params=params)
    return losses, guard.report()


class SequenceLearningTest(unittest.TestCase):
    def test_the_distill_loss_falls_for_every_sequence_length(self) -> None:
        for rows in (1, 16, 77, 128):
            bank = make_bank()
            losses, guard = train_clone(bank, tap(rows, seed=31 + rows), steps=6)
            self.assertGreaterEqual(guard["accepted"], 1, msg=f"T={rows}: {guard}")
            self.assertEqual(guard["refused_non_finite_grads"], 0, msg=f"T={rows}")
            self.assertLess(
                losses[-1],
                losses[0],
                msg=f"T={rows} did not learn: {losses[0]} -> {losses[-1]}",
            )

    def test_a_trained_bridge_beats_an_untrained_one(self) -> None:
        from xmoe_rw.jit_synthesis import SyntheticCondTeacher

        hidden = tap(64, seed=41)
        teacher = SyntheticCondTeacher(
            anchor_dim=DIM, n_prompt_tokens=77, prompt_dim=PROMPT_DIM, pooled_dim=1280,
            latent_dim=16, seed=17,
        )
        want_cond, want_pooled = teacher.encode("a grey heron", hidden)

        def score(bank: ColdExpertCloneBank) -> float:
            out = bank.condition(0, hidden)
            row = clip_distill_loss(out["prompt_embeds"], want_cond, out["pooled"], want_pooled)
            return float(row["loss"].detach().item()), float(row["cos_cond"])

        cold = make_bank()
        before_loss, before_cos = score(cold)
        _, guard = train_clone(cold, hidden, steps=8)
        self.assertGreaterEqual(guard["accepted"], 1)
        after_loss, after_cos = score(cold)
        self.assertLess(after_loss, before_loss)
        self.assertGreater(after_cos, before_cos)


class ReplayDecisionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="xmoe-jit-replay-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    @staticmethod
    def experience(rows: int, seed: int, prompt: str) -> JitExperience:
        return JitExperience(
            hidden_pre=tap(rows, seed=seed),
            target_prompt_embeds=torch.randn(1, 77, PROMPT_DIM),
            target_pooled=torch.randn(1, 1280),
            hidden_post=tap(rows, seed=seed + 1),
            prompt=prompt,
            cold_ids=[[0, 0], "1/3"],
            meta={"prompt_hash": prompt_hash(prompt)},
        )

    def test_bootstrap_then_evolve_then_the_shortcut(self) -> None:
        ring = JitReplayBuffer(capacity=8, seed=3, path=self.tmp / REPLAY_STATE_FILENAME)
        first = self.experience(16, 3, "a red fox")
        self.assertEqual(len(ring), 0)
        row = ring.decide(first.hidden_pre)
        self.assertEqual(row.mode, MODE_BOOTSTRAP)
        self.assertEqual(row.replay_batch, 0)
        self.assertEqual(row.nearest_index, None)

        ring.add(first)
        other = self.experience(16, 9, "a blue whale")
        row = ring.decide(other.hidden_pre)
        self.assertEqual(row.mode, MODE_EVOLVE)
        self.assertLess(row.nearest_sim, row.threshold)
        self.assertGreaterEqual(row.replay_batch, 1)

        ring.add(other)
        again = ring.decide(first.hidden_pre)
        self.assertEqual(again.mode, MODE_EVOLVE)
        self.assertGreaterEqual(again.nearest_sim, again.threshold)
        self.assertFalse(again.quality_ok)

        ring.record_quality(0.95)
        shortcut = ring.decide(first.hidden_pre)
        self.assertEqual(shortcut.mode, MODE_DIRECT)
        self.assertEqual(shortcut.replay_batch, 0)
        self.assertTrue(shortcut.quality_ok)

        ring.record_quality(0.10)
        self.assertEqual(ring.decide(first.hidden_pre).mode, MODE_EVOLVE)

    def test_a_bad_quality_streak_clears_the_shortcut(self) -> None:
        ring = JitReplayBuffer(capacity=4, seed=1)
        ring.add(self.experience(8, 2, "one"))
        self.assertEqual(ring.record_quality(0.95)["streak_ok"], 1)
        self.assertTrue(ring.record_quality(0.95)["quality_ok"])
        self.assertEqual(ring.record_quality(0.4)["streak_ok"], 0)
        self.assertFalse(ring.record_quality(None)["quality_ok"])

    def test_forcing_a_mode_is_reported_and_a_bad_name_refused(self) -> None:
        ring = JitReplayBuffer(capacity=4, seed=1)
        row = ring.decide(tap(8), force=MODE_DIRECT, quality_ok=False)
        self.assertEqual(row.mode, MODE_DIRECT)
        self.assertEqual(row.replay_batch, 0)
        self.assertTrue(any("forced" in text for text in row.reasons))
        with self.assertRaises(JitReplayError):
            ring.decide(tap(8), force="nope")

    def test_capacity_evicts_rather_than_growing(self) -> None:
        ring = JitReplayBuffer(capacity=2, seed=1)
        for step in range(4):
            ring.add(self.experience(8, 100 + step, f"prompt {step}"))
        self.assertEqual(len(ring), 2)
        self.assertEqual(ring.evictions, 2)
        self.assertEqual(len(ring.replay_batch()), 2)
        self.assertEqual(ring.stats()["capacity"], 2)

    def test_the_key_is_a_pooled_sequence_embedding(self) -> None:
        ring = JitReplayBuffer(capacity=4, seed=1, pool_mode="mean")
        rows = tap(64, seed=8)
        key = ring.key_for(rows)
        self.assertEqual(key.shape, (DIM,))
        self.assertAlmostEqual(float(key.norm()), 1.0, places=5)
        self.assertTrue(torch.allclose(key, ring.key_for(rows), atol=1e-7))
        ring.add(JitExperience(hidden_pre=rows))
        self.assertAlmostEqual(ring.nearest(rows)[0], 1.0, places=5)
        other = ring.key_for(tap(64, seed=9))
        self.assertNotEqual(key[:3].tolist(), other[:3].tolist())
        attention = JitReplayBuffer(capacity=4, seed=1, pool_mode="attention")
        self.assertEqual(attention.key_for(rows).shape, (DIM,))
        self.assertAlmostEqual(float(attention.key_for(rows).norm()), 1.0, places=5)

    def test_an_unseen_width_is_refused(self) -> None:
        ring = JitReplayBuffer(capacity=4, seed=1)
        ring.add(JitExperience(hidden_pre=tap(8)))
        with self.assertRaises(ColdCloneError):
            ring.add(JitExperience(hidden_pre=torch.randn(8, DIM + 4)))

    def test_persistence_is_one_file_and_one_rename(self) -> None:
        target = self.tmp / REPLAY_STATE_FILENAME
        ring = JitReplayBuffer(capacity=6, seed=5, path=target)
        for step in range(3):
            ring.add(self.experience(16, 200 + step, f"scene {step}"))
        with mock.patch("os.replace", wraps=os.replace) as renames:
            ring.save(target)
        self.assertEqual(renames.call_count, 1)
        self.assertEqual([p.name for p in self.tmp.iterdir()], [REPLAY_STATE_FILENAME])

        header = JitReplayBuffer.header(target)
        self.assertEqual(header["meta"]["format"], JIT_REPLAY_FORMAT)
        self.assertEqual(len(header["meta"]["rows"]), 3)
        self.assertEqual(header["meta"]["capacity"], 6)
        self.assertEqual(header["meta"]["key_dim"], DIM)

        back = JitReplayBuffer.load(target)
        self.assertEqual(len(back), 3)
        self.assertEqual(back.capacity, 6)
        self.assertEqual(back.pool_mode, ring.pool_mode)
        sim, index = back.nearest(tap(16, seed=200))
        self.assertGreaterEqual(sim, 0.999)
        self.assertIsNotNone(index)
        stored = back.all()[index or 0]
        self.assertEqual(stored.prompt, "scene 0")
        self.assertTrue(torch.allclose(stored.hidden_pre, tap(16, seed=200), atol=1e-6))
        self.assertEqual(stored.cold_ids, ["L0/E0", "L1/E3"])
        self.assertEqual(back.verify_against(header["meta"]), [])

    def test_reload_then_append_keeps_the_ring_consistent(self) -> None:
        target = self.tmp / REPLAY_STATE_FILENAME
        ring = JitReplayBuffer(capacity=3, seed=2, path=target)
        ring.add(self.experience(8, 300, "first"))
        ring.save(target)
        back = JitReplayBuffer.load(target, capacity=3)
        back.add(self.experience(8, 301, "second"))
        self.assertEqual(len(back), 2)
        self.assertEqual([item.prompt for item in back.all()], ["first", "second"])
        self.assertEqual(back.decide(tap(8, seed=300)).mode, MODE_EVOLVE)


class SlotParsingTest(unittest.TestCase):
    def test_slot_forms_from_json_all_resolve_to_one_key(self) -> None:
        want = ColdSlot.from_any((1, 3)).key
        for form in ((1, 3), ["1", "3"], "L1/E3", "1/3", (1.0, 3.0), {"layer": 1, "expert_id": 3}):
            self.assertEqual(ColdSlot.from_any(form).key, want, msg=str(form))
        rows = ColdSlot.normalize_list([[0, 0], (1, 3), "L1/E3"])
        self.assertEqual([slot.key for slot in rows], ["L0/E0", "L1/E3"])
        bank = make_bank(rows)
        self.assertEqual(bank.slot_index("L1E3"), 1)
        self.assertEqual(bank.slots_for(None), [0, 1])
        self.assertEqual(bank.slots_for(["L1E3"]), [1])
        self.assertFalse(bank.has_slot((7, 7)))
        with self.assertRaises(ColdCloneError):
            ColdSlot.from_any((True, 1))
        with self.assertRaises(ColdCloneError):
            ColdSlot.from_any(("x", 1))
        with self.assertRaises(ColdCloneError):
            ColdSlot.from_any("17")
        self.assertEqual(ColdSlot.normalize_list([]), [])
        with self.assertRaises(ColdCloneError):
            make_bank([])


if __name__ == "__main__":
    unittest.main()
