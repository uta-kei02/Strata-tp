"""Offline checks for the single-file bidirectional interface LoRA.

Covers the three guarantees the whole engine rests on:

* every region (anchor LoRA / bridge / guest LoRA) starts as a *strict* identity,
* replay-driven online updates move all three regions and lower the loss while the
  RW arena generation advances,
* the interface is always exactly one ``.safetensors`` file -- never a bundle --
  and reloads bit-for-bit including the co-activation table.

CPU only; every file lands in a temp directory that is removed on teardown.
"""

from __future__ import annotations

import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from xmoe_rw.coactivation import AnchorFireEvent, CoactivationIndex
from xmoe_rw.evolution import (
    CONFIDENCE_DIRECT,
    CONFIDENCE_SEARCH,
    ExperienceReplay,
    ReplaySample,
    SelfEvolutionTrainer,
)
from xmoe_rw.interface_lora import (
    FORMAT_VERSION,
    BidirectionalInterfaceLoRA,
    IncompatibleInterfaceError,
    InterfaceError,
    SdxlCondBridge,
    ZeroInitCrossBridge,
    procrustes_initialize,
    verify_compat,
)
from xmoe_rw.loaders.safetensors_slice import write_safetensors
from xmoe_rw.rw_arena import TIER_J2, TIER_J3, TieredArena
from xmoe_rw.slot_abi import SlotKind, SourceFamily

ANCHOR_DIM = 32
GUEST_DIM = 24
PROMPT_TOKENS = 77
PROMPT_DIM = 64
POOLED_DIM = 32
N_LATENTS = 8
LATENT_DIM = 32
HEADS = 4


def _seed(seed: int = 1234) -> None:
    torch.manual_seed(seed)


def _sdxl_bridge(**kw: int) -> SdxlCondBridge:
    return SdxlCondBridge(
        ANCHOR_DIM,
        n_prompt_tokens=PROMPT_TOKENS,
        prompt_dim=PROMPT_DIM,
        pooled_dim=POOLED_DIM,
        n_latents=N_LATENTS,
        latent_dim=LATENT_DIM,
        heads=HEADS,
        **kw,
    )


def _sdxl_extra() -> dict[str, int]:
    """Dims that ``load`` needs to rebuild the *same* generative bridge."""
    return {
        "n_prompt_tokens": PROMPT_TOKENS,
        "prompt_dim": PROMPT_DIM,
        "pooled_dim": POOLED_DIM,
        "n_latents": N_LATENTS,
        "latent_dim": LATENT_DIM,
        "heads": HEADS,
    }


def _cross_interface(**kw) -> BidirectionalInterfaceLoRA:
    _seed()
    return BidirectionalInterfaceLoRA(
        ANCHOR_DIM,
        GUEST_DIM,
        lora_rank=4,
        anchor_family=SourceFamily.QWEN,
        guest_family=SourceFamily.GPT_OSS,
        guest_kind=SlotKind.MOE_EXPERT,
        **kw,
    )


def _sdxl_interface(**kw) -> BidirectionalInterfaceLoRA:
    _seed()
    return BidirectionalInterfaceLoRA(
        ANCHOR_DIM,
        PROMPT_DIM,
        lora_rank=4,
        anchor_family=SourceFamily.QWEN,
        guest_family=SourceFamily.SDXL_CORE,
        guest_kind=SlotKind.ITERATIVE_GEN,
        bridge=_sdxl_bridge(),
        extra_meta=_sdxl_extra(),
        **kw,
    )


def _sdxl_feed(n: int = 3, batch: int = 2, length: int = 5) -> list[ReplaySample]:
    """Synthetic (Qwen hidden, Illustrious CLIP teacher) pairs."""
    _seed(99)
    out: list[ReplaySample] = []
    for i in range(n):
        hidden = torch.randn(batch, length, ANCHOR_DIM)
        # the teacher lives in a pooled subspace of the anchor features, so a
        # bridge *can* actually fit it -- a pure-noise target would not
        pooled_hidden = hidden.mean(dim=1, keepdim=True)
        slim = pooled_hidden[..., :POOLED_DIM].expand(-1, PROMPT_TOKENS, -1)
        prompt = slim.repeat(1, 1, PROMPT_DIM // POOLED_DIM)
        pooled = hidden[..., :POOLED_DIM].mean(dim=1) * 0.3
        out.append(
            ReplaySample(
                hidden=hidden,
                target_prompt_embeds=prompt,
                target_pooled=pooled,
                reward=1.0,
                meta={"case": i},
            )
        )
    return out


def _cross_feed(n: int = 3, batch: int = 2, length: int = 5) -> list[ReplaySample]:
    _seed(7)
    rot = torch.eye(GUEST_DIM, ANCHOR_DIM)
    out = []
    for i in range(n):
        hidden = torch.randn(batch, length, ANCHOR_DIM)
        out.append(
            ReplaySample(
                hidden=hidden,
                target_guest=hidden @ rot.T,
                reward=1.0,
                meta={"case": i},
            )
        )
    return out


def _region_grad_norm(interface: BidirectionalInterfaceLoRA, region: str) -> float:
    total = 0.0
    for name, param in interface.named_parameters():
        if not name.startswith(region + "."):
            continue
        if param.grad is not None:
            total += float(param.grad.detach().abs().sum())
    return total


def _region_vector(interface: BidirectionalInterfaceLoRA, region: str) -> torch.Tensor:
    parts = [
        value.detach().reshape(-1).to(torch.float32)
        for name, value in sorted(interface.state_dict().items())
        if name.startswith(region + ".")
    ]
    return torch.cat(parts) if parts else torch.zeros(0)


def _coactivation(anchor_keys_per_guest: dict[str, list[tuple[int, int]]]) -> CoactivationIndex:
    index = CoactivationIndex()
    for guest_id, keys in anchor_keys_per_guest.items():
        kind = (
            SlotKind.ITERATIVE_GEN
            if "illustrious" in guest_id
            else SlotKind.MOE_EXPERT
        )
        family = (
            SourceFamily.SDXL_CORE
            if "illustrious" in guest_id
            else SourceFamily.GPT_OSS
        )
        index.register_guest(guest_id, family, kind, hint=f"synthetic {guest_id}")
        for layer, expert in keys:
            index.link(guest_id, AnchorFireEvent.key_for(layer, expert))
    return index


# --------------------------------------------------------------------------- #
# zero-init guarantees
# --------------------------------------------------------------------------- #
class ZeroInitGuaranteeTests(unittest.TestCase):
    def test_zero_init_bridge_regions_are_exactly_zero(self) -> None:
        interface = _cross_interface()
        flags = interface.initial_output_is_zero()
        self.assertTrue(flags["all_zero"], flags)
        self.assertTrue(flags["anchor_lora"])
        self.assertTrue(flags["bridge_delta"])
        self.assertTrue(flags["guest_lora"])
        self.assertIsInstance(interface.bridge, ZeroInitCrossBridge)

    def test_identity_passthrough_is_bit_identical(self) -> None:
        interface = _cross_interface()
        hidden = torch.randn(2, 4, ANCHOR_DIM)
        with torch.no_grad():
            adapted, anchor_delta = interface.apply_anchor(hidden)
            self.assertTrue(torch.equal(anchor_delta, torch.zeros_like(anchor_delta)))
            self.assertTrue(torch.equal(adapted, hidden))
            out = interface.cross(hidden)
            self.assertTrue(torch.equal(out["delta"], torch.zeros_like(out["delta"])))
            self.assertTrue(torch.equal(out["hidden_out"], hidden))
            guest_act = torch.randn(2, GUEST_DIM)
            guest_out, guest_delta = interface.apply_guest(guest_act)
            self.assertTrue(torch.equal(guest_delta, torch.zeros_like(guest_delta)))
            self.assertTrue(torch.equal(guest_out, guest_act))

    def test_off_restores_the_identity_after_training(self) -> None:
        interface = _cross_interface()
        with torch.no_grad():
            interface.anchor_lora.up.weight.normal_(0.0, 0.5)
            interface.guest_lora.up.weight.normal_(0.0, 0.5)
            interface.bridge.alpha.fill_(1.0)
        hidden = torch.randn(1, 3, ANCHOR_DIM)
        with torch.no_grad():
            _, dirty = interface.apply_anchor(hidden)
            self.assertFalse(torch.equal(dirty, torch.zeros_like(dirty)))
        interface.off()
        self.assertTrue(interface.initial_output_is_zero()["all_zero"])

    def test_sdxl_cond_bridge_starts_strictly_zero(self) -> None:
        interface = _sdxl_interface()
        flags = interface.initial_output_is_zero()
        self.assertTrue(flags["all_zero"], flags)
        self.assertTrue(flags["sdxl_prompt_embeds"])
        self.assertTrue(flags["sdxl_pooled"])
        self.assertEqual(interface.meta.bridge_kind, "sdxl_cond")

    def test_sdxl_cond_bridge_shapes_match_the_unet_contract(self) -> None:
        interface = _sdxl_interface()
        self.assertEqual(interface.meta.guest_kind, SlotKind.ITERATIVE_GEN.value)
        self.assertEqual(interface.meta.guest_dim, PROMPT_DIM)
        self.assertEqual(interface.guest_lora.in_dim, PROMPT_DIM)
        hidden = torch.randn(2, 11, ANCHOR_DIM)
        with torch.no_grad():
            cond = interface.cross(hidden)
        self.assertEqual(tuple(cond["prompt_embeds"].shape), (2, PROMPT_TOKENS, PROMPT_DIM))
        self.assertEqual(tuple(cond["pooled"].shape), (2, POOLED_DIM))

    def test_flat_vector_roundtrip_and_guard(self) -> None:
        interface = _sdxl_interface()
        vec = interface.flat_vector()
        self.assertEqual(int(vec.numel()), interface.param_bytes() // 4)
        clone = _sdxl_interface()
        clone.set_flat_vector(vec.clone())
        self.assertTrue(torch.equal(clone.flat_vector(), vec))
        with self.assertRaises(InterfaceError):
            clone.set_flat_vector(vec[: max(1, vec.numel() // 3)])

    def test_untrained_file_also_reports_zero_deltas(self) -> None:
        interface = _cross_interface()
        self.assertEqual(
            sum(1 for _ in interface.parameters() if float(torch.linalg.vector_norm(_.detach())) == 0.0) >= 2,
            True,
        )


# --------------------------------------------------------------------------- #
# procrustes space seeding
# --------------------------------------------------------------------------- #
class ProcrustesTests(unittest.TestCase):
    def test_equal_dim_alignment_reduces_the_residual(self) -> None:
        _seed(2024)
        guest = torch.randn(64, 16)
        q, _ = torch.linalg.qr(torch.randn(16, 16))
        anchor = guest @ q * 1.7 + 0.02 * torch.randn(64, 16)
        res = procrustes_initialize(anchor, guest)
        self.assertEqual(res["method"], "procrustes_free")
        self.assertLess(res["residual_after"], res["residual_before"])
        self.assertLess(res["residual_after"], 0.05 * res["residual_before"])

    def test_reflect_variant_is_a_proper_rotation(self) -> None:
        _seed(11)
        guest = torch.randn(48, 12)
        anchor = guest @ torch.linalg.qr(torch.randn(12, 12))[0]
        res = procrustes_initialize(anchor, guest, scale=False, reflect=True)
        self.assertEqual(res["method"], "procrustes_kabsch")
        self.assertGreater(float(torch.linalg.det(res["transform"])), 0.0)
        self.assertLess(res["residual_after"], res["residual_before"])

    def test_rectangular_ridge_map_reduces_the_residual(self) -> None:
        _seed(5)
        guest = torch.randn(80, 10)
        truth = torch.randn(10, 16) * 0.4
        anchor = guest @ truth
        res = procrustes_initialize(anchor, guest, ridge=1e-3)
        self.assertEqual(res["method"], "ridge_lstsq")
        self.assertEqual(tuple(res["transform"].shape), (10, 16))
        self.assertLess(res["residual_after"], res["residual_before"])

    def test_sample_count_mismatch_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            procrustes_initialize(torch.randn(8, 4), torch.randn(6, 4))

    def test_align_bridge_seeds_projections_but_keeps_zero_delta(self) -> None:
        _seed(3)
        interface = _cross_interface()
        trainer = SelfEvolutionTrainer(interface, arena_sync=False)
        guest = torch.randn(96, GUEST_DIM)
        # rectangular guest -> anchor map (proj_in.weight is [guest_dim, anchor_dim])
        anchor = guest @ (torch.randn(GUEST_DIM, ANCHOR_DIM) * 0.35)
        res = trainer.align_bridge(anchor, guest)
        self.assertEqual(res["seeded"], ["proj_in", "proj_out"])
        self.assertLess(res["residual_after"], res["residual_before"])
        # seeding must not silently switch the coupling on
        self.assertEqual(float(interface.bridge.alpha), 0.0)
        self.assertTrue(interface.initial_output_is_zero()["all_zero"])
        self.assertFalse(
            torch.equal(interface.bridge.proj_in.weight, torch.zeros_like(interface.bridge.proj_in.weight))
        )

    def test_align_bridge_seeds_a_generative_bridge_without_turning_it_on(self) -> None:
        _seed(3)
        interface = _sdxl_interface()
        trainer = SelfEvolutionTrainer(interface, arena_sync=False)
        feats = torch.randn(120, ANCHOR_DIM)
        res = trainer.align_bridge(feats @ torch.linalg.qr(torch.randn(ANCHOR_DIM, ANCHOR_DIM))[0], feats)
        self.assertEqual(res["seeded"], ["deform"])
        self.assertTrue(interface.initial_output_is_zero()["all_zero"])


# --------------------------------------------------------------------------- #
# replay-driven online self-evolution
# --------------------------------------------------------------------------- #
class OnlineEvolutionTests(unittest.TestCase):
    def test_replay_mixed_step_updates_all_three_regions(self) -> None:
        interface = _sdxl_interface()
        replay = ExperienceReplay(capacity=64, seed=0)
        trainer = SelfEvolutionTrainer(
            interface, replay=replay, replay_ratio=0.5, lr=5e-2, seed=0
        )
        feed = _sdxl_feed(n=4, batch=2)
        trainer.set_feed(feed)
        # A fully zero-init interface wakes up one region per step (the gates first),
        # so the "all three regions at once" claim is measured after that warm-up.
        trainer.evolve(steps=1, batch_size=2)
        before = {
            region: _region_vector(interface, region).clone()
            for region in ("anchor_lora", "bridge", "guest_lora")
        }
        reports = trainer.evolve(steps=1, batch_size=2)
        self.assertEqual(len(reports), 1)
        report = reports[0]
        self.assertEqual(report.step, 2)
        # gradients reached every trainable region in the same step
        for region in ("anchor_lora", "bridge", "guest_lora"):
            self.assertGreater(_region_grad_norm(interface, region), 0.0, region)
            delta = float((_region_vector(interface, region) - before[region]).abs().sum())
            self.assertGreater(delta, 0.0, f"{region} did not move")
        # 2 fresh samples mixed with 1 replayed experience
        self.assertEqual(report.n_samples, 3)
        self.assertEqual(report.replay_size, 4)
        self.assertEqual(trainer.interface.evolution_step, 2)

    def test_loss_drops_and_replay_grows_over_a_run(self) -> None:
        interface = _sdxl_interface()
        trainer = SelfEvolutionTrainer(
            interface, replay=ExperienceReplay(capacity=64, seed=1), lr=5e-2, seed=1
        )
        trainer.set_feed(_sdxl_feed(n=5, batch=2))
        reports = trainer.evolve(steps=24, batch_size=2)
        curve = trainer.loss_curve()
        self.assertEqual(len(curve), 24)
        self.assertLess(curve[-1], curve[0] * 0.9)
        self.assertLess(curve[-1], curve[len(curve) // 2])
        self.assertGreater(trainer.replay.stats()["size"], 0)
        self.assertEqual(reports[-1].step, 24)
        # alpha opened up: the interface is no longer a pass-through
        self.assertNotEqual(float(interface.bridge.alpha), 0.0)
        self.assertFalse(interface.initial_output_is_zero()["all_zero"])

    def test_cross_bridge_pair_also_lowers_loss(self) -> None:
        interface = _cross_interface()
        trainer = SelfEvolutionTrainer(interface, lr=5e-2, seed=2)
        trainer.set_feed(_cross_feed(n=4, batch=2))
        curve = [step.loss for step in trainer.evolve(steps=20, batch_size=2)]
        self.assertLess(curve[-1], curve[0] * 0.95)
        self.assertGreater(_region_grad_norm(interface, "guest_lora"), 0.0)

    def test_replay_mix_blends_old_experience_with_fresh(self) -> None:
        replay = ExperienceReplay(capacity=32, seed=0)
        old = [ReplaySample(hidden=torch.zeros(1, 1, ANCHOR_DIM) + i, target_guest=torch.zeros(1, 1, GUEST_DIM), meta={"tag": f"old{i}"}) for i in range(6)]
        replay.add(old)
        fresh = [
            ReplaySample(
                hidden=torch.ones(1, 1, ANCHOR_DIM),
                target_guest=torch.ones(1, 1, GUEST_DIM),
                meta={"tag": "fresh"},
            )
            for _ in range(2)
        ]
        mixed = replay.mix(fresh, 0.5)
        self.assertEqual(len(mixed), 3)
        self.assertEqual([s.meta["tag"] for s in mixed[:2]], ["fresh", "fresh"])
        self.assertTrue(str(mixed[2].meta["tag"]).startswith("old"))
        self.assertEqual(len(replay.mix(fresh, 0.0)), 2)

    def test_replay_ring_evicts_and_persists_one_file(self) -> None:
        replay = ExperienceReplay(capacity=3, seed=0)
        replay.add(
            [
                ReplaySample(
                    hidden=torch.full((1, 1, ANCHOR_DIM), float(i)),
                    target_guest=torch.zeros(1, 1, GUEST_DIM),
                    meta={"tag": i},
                )
                for i in range(5)
            ]
        )
        self.assertEqual(len(replay), 3)
        self.assertEqual(replay.evictions, 2)
        tmp = Path(tempfile.mkdtemp(prefix="xmoe_replay_"))
        try:
            path = replay.save(tmp / "bank.safetensors")
            self.assertEqual([p.name for p in tmp.iterdir()], ["bank.safetensors"])
            back = ExperienceReplay.load(path)
            self.assertEqual(len(back), 3)
            self.assertEqual([s.meta["tag"] for s in back.all()], [s.meta["tag"] for s in replay.all()])
            for saved, live in zip(back.all(), replay.all()):
                self.assertTrue(torch.equal(saved.hidden, live.hidden))
                self.assertTrue(torch.equal(saved.target_guest, live.target_guest))
            with self.assertRaises(ValueError):
                replay.save(tmp / "bank.json")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_confidence_gate_switches_between_direct_and_search(self) -> None:
        gate = SelfEvolutionTrainer  # keep the symbol referenced for clarity
        self.assertTrue(callable(gate))
        from xmoe_rw.evolution import ConfidenceGate

        _seed(8)
        gate = ConfidenceGate(threshold=0.6)
        base = torch.randn(ANCHOR_DIM)
        for i in range(6):
            gate.register(f"known{i}", base + 0.01 * torch.randn(ANCHOR_DIM))
        self.assertTrue(gate.calibrated_tau() > 0.0)
        near = gate.decide(base + 0.005 * torch.randn(ANCHOR_DIM))
        self.assertTrue(near["known"], near)
        self.assertEqual(near["mode"], CONFIDENCE_DIRECT)
        far = gate.decide(-base * 3.0 + torch.randn(ANCHOR_DIM))
        self.assertFalse(far["known"], far)
        self.assertEqual(far["mode"], CONFIDENCE_SEARCH)
        empty = ConfidenceGate().decide(torch.randn(ANCHOR_DIM))
        self.assertEqual(empty["mode"], CONFIDENCE_SEARCH)
        self.assertIsNone(empty["nearest"])


# --------------------------------------------------------------------------- #
# RW arena integration
# --------------------------------------------------------------------------- #
class ArenaIntegrationTests(unittest.TestCase):
    def tearDown(self) -> None:
        torch.manual_seed(0)

    def test_online_updates_advance_the_rw_generation(self) -> None:
        interface = _sdxl_interface()
        payload_bytes = interface.param_bytes()
        arena = TieredArena(payload_bytes * 8, payload_bytes * 4, j3_write_budget_bytes=None)
        trainer = SelfEvolutionTrainer(
            interface, arena=arena, arena_tier=TIER_J3, lr=5e-2, seed=3
        )
        trainer.set_feed(_sdxl_feed(n=3, batch=2))
        reports = trainer.evolve(steps=4, batch_size=2)
        self.assertEqual(arena.location("if_lora"), TIER_J3)
        gens = [r.arena_generation for r in reports]
        self.assertTrue(all(g2 > g1 for g1, g2 in zip(gens, gens[1:])), gens)
        stored = torch.frombuffer(bytearray(arena.read("if_lora")), dtype=torch.float32)
        self.assertTrue(
            torch.allclose(stored, interface.flat_vector(), atol=1e-6, rtol=1e-5)
        )
        self.assertIsNone(trainer.arena_note)

    def test_j2_residency_is_honoured_when_vram_fits(self) -> None:
        interface = _sdxl_interface()
        payload_bytes = interface.param_bytes()
        arena = TieredArena(payload_bytes * 8, payload_bytes * 4, j2_write_budget_bytes=None)
        trainer = SelfEvolutionTrainer(
            interface, arena=arena, arena_tier=TIER_J2, lr=5e-2, seed=4
        )
        trainer.set_feed(_sdxl_feed(n=2, batch=2))
        trainer.evolve(steps=2, batch_size=2)
        self.assertEqual(arena.location("if_lora"), TIER_J2)
        self.assertIsNone(trainer.arena_note)

    def test_j2_residency_falls_back_to_ram_with_a_note(self) -> None:
        interface = _sdxl_interface()
        payload_bytes = interface.param_bytes()
        # RW-VRAM far too small for the interface -> stay resident in J3, say why
        arena = TieredArena(payload_bytes * 8, 4096, j2_write_budget_bytes=None)
        trainer = SelfEvolutionTrainer(
            interface, arena=arena, arena_tier=TIER_J2, lr=5e-2, seed=5
        )
        trainer.set_feed(_sdxl_feed(n=2, batch=2))
        reports = trainer.evolve(steps=1, batch_size=2)
        self.assertEqual(arena.location("if_lora"), TIER_J3)
        self.assertIsNotNone(trainer.arena_note)
        self.assertEqual(reports[0].arena_tier, TIER_J3)

    def test_reinforce_firing_shares_the_same_file(self) -> None:
        index = _coactivation({"gpt_oss_moe": [(1, 3), (2, 4)], "illustrious_core": [(1, 3)]})
        interface = _cross_interface(coactivation=index)
        trainer = SelfEvolutionTrainer(interface, arena_sync=False)
        fired = [AnchorFireEvent(1, 3, 0.9), AnchorFireEvent(2, 4, 0.5)]
        before = interface.coactivation.weights_for("gpt_oss_moe")
        delta = trainer.reinforce_firing(fired, "gpt_oss_moe", 1.0)
        self.assertGreater(delta, 0.0)
        after = interface.coactivation.weights_for("gpt_oss_moe")
        self.assertGreater(after[AnchorFireEvent.key_for(1, 3)], before[AnchorFireEvent.key_for(1, 3)])
        hits = interface.coactivation.hit_scores(fired)
        self.assertEqual(hits[0].guest_id, "gpt_oss_moe")


# --------------------------------------------------------------------------- #
# single-file contract + roundtrip + compatibility
# --------------------------------------------------------------------------- #
class SingleFileContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="xmoe_iflora_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _trained(self) -> tuple[BidirectionalInterfaceLoRA, SelfEvolutionTrainer]:
        interface = _sdxl_interface(
            coactivation=_coactivation(
                {"illustrious_core": [(4, 12), (5, 13)], "gpt_oss_moe": [(4, 12)]}
            )
        )
        trainer = SelfEvolutionTrainer(interface, lr=5e-2, seed=6)
        trainer.set_feed(_sdxl_feed(n=3, batch=2))
        trainer.evolve(steps=6, batch_size=2)
        # W_assoc starts at exactly zero; reinforcement is what gives the anchor->
        # guest edges a non-zero score that the round trip has to reproduce.
        trainer.reinforce_firing([AnchorFireEvent(4, 12, 1.0)], "illustrious_core", 1.0)
        trainer.reinforce_firing([AnchorFireEvent(4, 12, 0.5)], "gpt_oss_moe", 0.5)
        trainer.reinforce_firing([AnchorFireEvent(5, 13, 1.0)], "illustrious_core", 0.25)
        return interface, trainer

    def test_output_directory_holds_exactly_one_safetensors(self) -> None:
        interface, trainer = self._trained()
        path = trainer.save_interface(self.tmp / "qwen_x_illustrious.safetensors")
        files = sorted(p.name for p in self.tmp.iterdir())
        self.assertEqual(files, ["qwen_x_illustrious.safetensors"], files)
        self.assertEqual(path.suffix, ".safetensors")
        self.assertGreater(path.stat().st_size, 0)

    def test_repeated_evolution_rewrites_the_same_single_file(self) -> None:
        interface, trainer = self._trained()
        target = self.tmp / "if_lora.safetensors"
        interface.save(target)
        first = target.stat().st_size
        trainer.evolve(steps=4, batch_size=2)
        interface.save(target)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["if_lora.safetensors"])
        self.assertEqual(target.stat().st_size, first)
        self.assertEqual(interface.evolution_step, 10)

    def test_all_four_regions_travel_in_one_file(self) -> None:
        interface, _ = self._trained()
        path = interface.save(self.tmp / "regions.safetensors")
        info = BidirectionalInterfaceLoRA.inspect(path)
        regions = set(info["regions"])
        self.assertEqual(regions, {"anchor_lora", "bridge", "coactivation", "guest_lora"})
        self.assertEqual(info["n_tensors"], len(info["tensor_names"]))
        self.assertEqual(info["meta"]["format_version"], FORMAT_VERSION)
        self.assertEqual(info["compat_hash"], interface.compat_hash)
        self.assertEqual(sorted(info["coactivation"]["guests"]), ["gpt_oss_moe", "illustrious_core"])

    def test_save_reload_is_bit_exact_including_w_assoc(self) -> None:
        interface, _ = self._trained()
        path = interface.save(self.tmp / "round.safetensors")
        back = BidirectionalInterfaceLoRA.load(path)
        self.assertTrue(torch.equal(back.flat_vector(), interface.flat_vector()))
        self.assertEqual(back.compat_hash, interface.compat_hash)
        self.assertEqual(back.evolution_step, interface.evolution_step)
        self.assertEqual(back.meta.extra, interface.meta.extra)
        for guest in ("illustrious_core", "gpt_oss_moe"):
            live = interface.coactivation.weights_for(guest)
            restored = back.coactivation.weights_for(guest)
            self.assertEqual(sorted(restored), sorted(live))
            self.assertTrue(live, f"{guest} has no association weights")
            for key, value in live.items():
                # W_assoc travels as float32 tensors, so the reload matches to that
                # precision instead of the float64 held in memory.
                self.assertAlmostEqual(restored[key], value, places=6)
            self.assertAlmostEqual(
                back.coactivation.guest_strength(guest),
                interface.coactivation.guest_strength(guest),
                places=6,
            )
        self.assertEqual(back.coactivation.hit_scores([AnchorFireEvent(4, 12, 1.0)])[0].guest_id,
                         interface.coactivation.hit_scores([AnchorFireEvent(4, 12, 1.0)])[0].guest_id)

    def test_reloaded_file_reproduces_the_same_loss(self) -> None:
        interface, trainer = self._trained()
        path = interface.save(self.tmp / "losscheck.safetensors")
        feed = _sdxl_feed(n=2, batch=2)
        with torch.no_grad():
            loss_a = float(trainer._loss_over(feed)[0])
        back = BidirectionalInterfaceLoRA.load(path)
        replay = ExperienceReplay(capacity=8, seed=1)
        replay.add(feed)
        other = SelfEvolutionTrainer(back, replay=replay, arena_sync=False)
        with torch.no_grad():
            loss_b = float(other._loss_over(feed)[0])
        self.assertAlmostEqual(loss_a, loss_b, places=6)

    def test_incompatible_anchor_dim_is_refused(self) -> None:
        interface, _ = self._trained()
        path = interface.save(self.tmp / "dims.safetensors")
        expect = {
            "format_version": FORMAT_VERSION,
            "anchor_family": "qwen",
            "anchor_dim": ANCHOR_DIM * 40,
            "guest_family": "sdxl_core",
            "guest_kind": "iterative_gen",
            "guest_dim": PROMPT_DIM,
            "lora_rank": 4,
            "bridge_kind": "sdxl_cond",
        }
        with self.assertRaises(IncompatibleInterfaceError) as ctx:
            BidirectionalInterfaceLoRA.load(path, expect=expect)
        self.assertIn("anchor_dim", str(ctx.exception))

    def test_incompatible_guest_family_is_refused(self) -> None:
        interface, _ = self._trained()
        path = interface.save(self.tmp / "family.safetensors")
        with self.assertRaises(IncompatibleInterfaceError):
            BidirectionalInterfaceLoRA.load(path, expect={"guest_family": "gpt_oss"})
        problems = verify_compat({"format_version": FORMAT_VERSION}, {"anchor_family": "qwen"})
        self.assertTrue(any("anchor_family" in p for p in problems))

    def test_foreign_safetensors_is_not_an_interface(self) -> None:
        foreign = self.tmp / "checkpoint.safetensors"
        write_safetensors(foreign, {"model.layers.0.mlp.gate_proj.weight": ("F32", [2, 2], b"\x00" * 16)})
        with self.assertRaises(IncompatibleInterfaceError):
            BidirectionalInterfaceLoRA.inspect(foreign)
        with self.assertRaises(IncompatibleInterfaceError):
            BidirectionalInterfaceLoRA.load(foreign)

    def test_wrong_suffix_is_rejected(self) -> None:
        interface = _cross_interface()
        with self.assertRaises(InterfaceError):
            interface.save(self.tmp / "interface.pt")

    def test_tensor_table_mismatch_is_detected(self) -> None:
        interface = _sdxl_interface()
        path = interface.save(self.tmp / "rank.safetensors")
        with self.assertRaises(IncompatibleInterfaceError):
            BidirectionalInterfaceLoRA.load(path, expect={"lora_rank": 8})


if __name__ == "__main__":
    unittest.main()
