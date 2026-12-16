"""Mathematical proof that IF folding is exact, plus J3-driven channel pruning.

These checks are the heart of the re-training-free promotion path: a foreign
fragment folded by ``FusedExpertCompressor`` must behave *identically* to the
separated ``alpha * Q ( FFN( P x ) )`` path whenever the guest intermediate dim
fits the anchor slot.  Everything runs on CPU in ``float64``.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

try:
    import torch
except ImportError:  # pragma: no cover - the runner env always has torch
    torch = None

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from xmoe_rw.compressor import (
    ACTIVATIONS,
    BridgeAbsorption,
    CompressorError,
    FusedExpert,
    FusedExpertCompressor,
    GuestDeltaSet,
    ImportanceError,
    LowRankDelta,
    NeuronImportance,
    SwiGLUExpert,
    WorkspaceBudgetError,
)
from xmoe_rw.interface_lora import GuestLoRAAdapter, ZeroInitCrossBridge
from xmoe_rw.league import FireLeagueController, LicenseError, Tier
from xmoe_rw.slot_abi import SlotKind, SourceFamily

D_ANCHOR = 16
D_GUEST = 8
D_FF = 8
GUEST = "gpt_oss_e3"


def _rand(shape, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, dtype=torch.float64, generator=gen)


def make_expert(d_ff: int = D_FF, *, activation: str = "silu", seed: int = 1) -> SwiGLUExpert:
    return SwiGLUExpert(
        _rand((d_ff, D_GUEST), seed),
        _rand((d_ff, D_GUEST), seed + 100),
        _rand((D_GUEST, d_ff), seed + 200),
        activation=activation,
        guest_id=GUEST,
        source_family="gpt_oss",
    )


def make_bridge(alpha: float = 0.75, seed: int = 7) -> BridgeAbsorption:
    return BridgeAbsorption(
        _rand((D_GUEST, D_ANCHOR), seed),
        _rand((D_ANCHOR, D_GUEST), seed + 1),
        alpha,
    )


def probe(rows: int = 2, seed: int = 3) -> torch.Tensor:
    return _rand((rows, D_ANCHOR), seed)


def delta_for(out_dim: int, in_dim: int, *, rank: int = 4, seed: int = 5) -> LowRankDelta:
    return LowRankDelta(_rand((rank, in_dim), seed), _rand((out_dim, rank), seed + 1), 1.0)


def make_deltas(*, rank: int = 4, seed: int = 5, d_ff: int = D_FF) -> GuestDeltaSet:
    return GuestDeltaSet(
        gate=delta_for(d_ff, D_GUEST, rank=rank, seed=seed),
        up=delta_for(d_ff, D_GUEST, rank=rank, seed=seed + 20),
        down=delta_for(D_GUEST, d_ff, rank=rank, seed=seed + 40),
    )


def stats_for(d_ff: int, *, seed: int = 11) -> NeuronImportance:
    stats = NeuronImportance(guest_id=GUEST)
    stats.record(_rand((6, d_ff), seed), guest_id=GUEST)
    return stats


@unittest.skipIf(torch is None, "torch is required for the fusion algebra")
class ExactFoldTests(unittest.TestCase):
    """d_ff <= anchor slot  =>  separated and folded must be the same function."""

    def setUp(self) -> None:
        self.guest = make_expert()
        self.bridge = make_bridge()
        self.x = probe()

    def test_exact_match_without_lora(self) -> None:
        fused, report = FusedExpertCompressor(target_ffn_dim=32).fuse(
            self.guest, self.bridge, x=self.x
        )
        self.assertTrue(report.exact)
        self.assertLess(report.max_abs_error, 1e-9)
        reference = self.guest.separated(self.x, self.bridge)
        self.assertTrue(torch.allclose(reference, fused.ffn(self.x), atol=1e-5, rtol=0.0))

    def test_exact_match_with_guest_lora_absorbed(self) -> None:
        deltas = make_deltas()
        fused, report = FusedExpertCompressor(target_ffn_dim=32).fuse(
            self.guest, self.bridge, guest_deltas=deltas, x=self.x
        )
        self.assertEqual(report.lora_absorbed, ("gate", "up", "down"))
        self.assertTrue(report.exact)
        self.assertLess(report.max_abs_error, 1e-9)
        augmented = SwiGLUExpert(
            self.guest.w_gate + deltas.dense_gate(self.guest.w_gate),
            self.guest.w_up + deltas.dense_up(self.guest.w_up),
            self.guest.w_down + deltas.dense_down(self.guest.w_down),
            guest_id=GUEST,
        )
        reference = augmented.separated(self.x, self.bridge)
        self.assertTrue(torch.allclose(reference, fused.ffn(self.x), atol=1e-5, rtol=0.0))

    def test_partial_lora_reports_only_supplied_targets(self) -> None:
        deltas = GuestDeltaSet(gate=delta_for(D_FF, D_GUEST))
        _, report = FusedExpertCompressor().fuse(
            self.guest, self.bridge, guest_deltas=deltas, x=self.x
        )
        self.assertEqual(report.lora_absorbed, ("gate",))

    def test_alpha_zero_folds_to_exactly_zero(self) -> None:
        fused, report = FusedExpertCompressor().fuse(
            self.guest, make_bridge(alpha=0.0), x=self.x
        )
        self.assertEqual(report.alpha, 0.0)
        self.assertEqual(int(fused.ffn(self.x).abs().max().item()), 0)
        self.assertEqual(int(fused.w_down.abs().max().item()), 0)

    def test_alpha_one_leaves_the_guest_path_unscaled(self) -> None:
        bridge = make_bridge(alpha=1.0)
        fused, report = FusedExpertCompressor().fuse(self.guest, bridge, x=self.x)
        self.assertTrue(report.exact)
        reference = self.guest.ffn(self.x @ bridge.p.transpose(0, 1)) @ bridge.q.transpose(0, 1)
        self.assertTrue(torch.allclose(reference, fused.ffn(self.x), atol=1e-5, rtol=0.0))

    def test_every_supported_activation_folds_exactly(self) -> None:
        for name in ACTIVATIONS:
            with self.subTest(activation=name):
                guest = make_expert(activation=name)
                fused, report = FusedExpertCompressor().fuse(guest, self.bridge, x=self.x)
                self.assertTrue(report.exact)
                self.assertTrue(
                    torch.allclose(guest.separated(self.x, self.bridge), fused.ffn(self.x), atol=1e-5)
                )

    def test_fused_expert_lives_square_in_the_anchor_space(self) -> None:
        fused, report = FusedExpertCompressor(target_ffn_dim=D_ANCHOR).fuse(
            self.guest, self.bridge, x=self.x
        )
        self.assertEqual(fused.d_in, D_ANCHOR)
        self.assertEqual(fused.d_out, D_ANCHOR)
        self.assertEqual(tuple(fused.w_gate.shape), (D_FF, D_ANCHOR))
        self.assertEqual(tuple(fused.w_down.shape), (D_ANCHOR, D_FF))
        self.assertEqual(report.anchor_dim, D_ANCHOR)
        self.assertFalse(report.pruned)

    def test_verify_needs_the_same_deltas_it_folded_with(self) -> None:
        deltas = make_deltas()
        compressor = FusedExpertCompressor()
        fused, _ = compressor.fuse(self.guest, self.bridge, guest_deltas=deltas, x=self.x)
        self.assertLess(compressor.verify(self.guest, self.bridge, fused, self.x, guest_deltas=deltas), 1e-9)
        self.assertGreater(
            compressor.atol, 0.0
        )  # sanity: the tolerance is finite before comparing drift
        drifted = compressor.verify(self.guest, self.bridge, fused, self.x)
        self.assertGreater(drifted, compressor.atol)

    def test_unknown_activation_rejected(self) -> None:
        with self.assertRaises(CompressorError):
            make_expert(activation="swish")


@unittest.skipIf(torch is None, "torch is required for the fusion algebra")
class ChannelPruningTests(unittest.TestCase):
    """A guest wider than the anchor slot survives only as its best channels."""

    WIDE = 12
    SLOT = 5

    def setUp(self) -> None:
        self.guest = make_expert(self.WIDE)
        self.bridge = make_bridge()
        self.x = probe()

    def test_prune_to_anchor_slot(self) -> None:
        stats = stats_for(self.WIDE)
        fused, report = FusedExpertCompressor(
            target_ffn_dim=self.SLOT, importance=stats
        ).fuse(self.guest, self.bridge, x=self.x)
        self.assertTrue(report.pruned)
        self.assertEqual(report.kept_channels, self.SLOT)
        self.assertEqual(report.dropped_channels, self.WIDE - self.SLOT)
        self.assertEqual(tuple(fused.w_gate.shape), (self.SLOT, D_ANCHOR))
        self.assertEqual(tuple(fused.w_down.shape), (D_ANCHOR, self.SLOT))
        self.assertEqual(fused.channel_keep, tuple(sorted(stats.topk(self.SLOT))))

    def test_pruned_fold_is_lossy_but_still_j1_eligible(self) -> None:
        fused, report = FusedExpertCompressor(
            target_ffn_dim=self.SLOT, importance=stats_for(self.WIDE)
        ).fuse(self.guest, self.bridge, x=self.x)
        self.assertFalse(report.exact)
        self.assertGreater(report.max_abs_error, 0.0)
        self.assertTrue(report.j1_eligible)
        self.assertIn("pruned by J3 activity", " ".join(report.notes))
        self.assertEqual(fused.guest_ffn_dim, self.WIDE)

    def test_wide_fold_without_statistics_fails_closed(self) -> None:
        with self.assertRaises(ImportanceError):
            FusedExpertCompressor(target_ffn_dim=self.SLOT).fuse(
                self.guest, self.bridge, x=self.x
            )

    def test_explicit_keep_needs_no_statistics(self) -> None:
        keep = (0, 2, 4)
        fused, report = FusedExpertCompressor(target_ffn_dim=self.SLOT).fuse(
            self.guest, self.bridge, keep=keep, x=self.x
        )
        self.assertTrue(report.pruned)
        self.assertEqual(fused.channel_keep, keep)
        self.assertEqual(report.dropped_channels, self.WIDE - len(keep))

    def test_keep_full_width_is_not_counted_as_pruning(self) -> None:
        _, report = FusedExpertCompressor().fuse(
            self.guest, self.bridge, keep=list(range(self.WIDE)), x=self.x
        )
        self.assertFalse(report.pruned)
        self.assertEqual(report.kept_channels, self.WIDE)

    def test_out_of_range_keep_rejected(self) -> None:
        compressor = FusedExpertCompressor()
        with self.assertRaises(CompressorError):
            compressor.fuse(self.guest, self.bridge, keep=(0, self.WIDE), x=self.x)
        with self.assertRaises(CompressorError):
            compressor.fuse(self.guest, self.bridge, keep=(), x=self.x)

    def test_no_target_means_no_pruning(self) -> None:
        _, report = FusedExpertCompressor().fuse(self.guest, self.bridge, x=self.x)
        self.assertFalse(report.pruned)
        self.assertEqual(report.kept_channels, self.WIDE)
        self.assertTrue(report.exact)

    def test_pruning_below_slot_still_eligible(self) -> None:
        stats = stats_for(self.WIDE)
        fused, report = FusedExpertCompressor(target_ffn_dim=32).fuse(
            self.guest, self.bridge, keep=(1, 3), importance=stats, x=self.x
        )
        self.assertEqual(fused.d_ff, 2)
        self.assertTrue(report.j1_eligible)


@unittest.skipIf(torch is None, "torch is required for the fusion algebra")
class NeuronImportanceTests(unittest.TestCase):
    def test_running_mean_over_forward_passes(self) -> None:
        stats = NeuronImportance(guest_id=GUEST)
        first = _rand((4, 6), 21)
        second = _rand((4, 6), 22)
        stats.record(first)
        stats.record(second)
        self.assertEqual(stats.samples(), 2)
        expected = (first.abs().mean(dim=0) + second.abs().mean(dim=0)) / 2
        got = torch.tensor(stats.scores(), dtype=torch.float64)
        self.assertTrue(torch.allclose(got, expected, atol=1e-12))

    def test_topk_ranks_by_activity(self) -> None:
        stats = NeuronImportance(guest_id=GUEST)
        act = torch.zeros(3, 5, dtype=torch.float64)
        act[:, 3] = 9.0
        act[:, 0] = 7.0
        act[:, 4] = 1.0
        stats.record(act)
        self.assertEqual(stats.topk(3), [3, 0, 4])

    def test_tensor_roundtrip(self) -> None:
        stats = stats_for(12)
        records = stats.to_tensor_dict()
        restored = NeuronImportance.from_tensor_dict(
            {rec.name: rec.values for rec in records}, guest_id=GUEST
        )
        self.assertEqual(restored.samples(), stats.samples())
        self.assertEqual(restored.scores(), stats.scores())
        self.assertEqual(restored.topk(4), stats.topk(4))

    def test_missing_statistics_fail_closed(self) -> None:
        stats = NeuronImportance(guest_id=GUEST)
        with self.assertRaises(ImportanceError):
            stats.scores()
        with self.assertRaises(ImportanceError):
            stats.scores("nope")
        with self.assertRaises(ImportanceError):
            stats.topk(0)

    def test_multi_guest_requires_an_explicit_id(self) -> None:
        stats = NeuronImportance()
        stats.record(_rand((2, 4), 31), guest_id="a")
        stats.record(_rand((2, 4), 32), guest_id="b")
        self.assertEqual(stats.guests(), ("a", "b"))
        self.assertEqual(len(stats), 2)
        self.assertIn("a", stats)
        with self.assertRaises(ImportanceError):
            stats.scores()

    def test_scalar_activation_rejected(self) -> None:
        stats = NeuronImportance(guest_id=GUEST)
        with self.assertRaises(ImportanceError):
            stats.record(torch.tensor(1.0, dtype=torch.float64).reshape(()))


@unittest.skipIf(torch is None, "torch is required for the fusion algebra")
class WorkspaceBudgetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.guest = make_expert()
        self.bridge = make_bridge()
        self.x = probe()

    def test_cap_too_small_raises_in_strict_mode(self) -> None:
        with self.assertRaises(WorkspaceBudgetError):
            FusedExpertCompressor(workspace_cap_bytes=16).fuse(
                self.guest, self.bridge, x=self.x
            )

    def test_nonstrict_mode_reports_the_overage(self) -> None:
        _, report = FusedExpertCompressor(workspace_cap_bytes=16, strict=False).fuse(
            self.guest, self.bridge, x=self.x
        )
        self.assertFalse(report.fits_workspace)
        self.assertEqual(report.workspace_cap_bytes, 16)
        self.assertGreater(report.payload_bytes, 16)
        self.assertTrue(any("over resident workspace cap" in note for note in report.notes))

    def test_generous_cap_fits(self) -> None:
        probe_report = FusedExpertCompressor(strict=False).fuse(
            self.guest, self.bridge, x=self.x
        )[1]
        _, report = FusedExpertCompressor(workspace_cap_bytes=probe_report.payload_bytes).fuse(
            self.guest, self.bridge, x=self.x
        )
        self.assertTrue(report.fits_workspace)

    def test_no_cap_means_unlimited(self) -> None:
        _, report = FusedExpertCompressor().fuse(self.guest, self.bridge, x=self.x)
        self.assertEqual(report.workspace_cap_bytes, 0)
        self.assertTrue(report.fits_workspace)

    def test_nonpositive_cap_rejected(self) -> None:
        with self.assertRaises(CompressorError):
            FusedExpertCompressor(target_ffn_dim=0)


@unittest.skipIf(torch is None, "torch is required for the fusion algebra")
class PayloadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.guest = make_expert()
        self.bridge = make_bridge()
        self.x = probe()

    def test_payload_roundtrip_preserves_meta_and_weights(self) -> None:
        fused, _ = FusedExpertCompressor(
            target_ffn_dim=4, importance=stats_for(D_FF)
        ).fuse(self.guest, self.bridge, x=self.x)
        restored = FusedExpert.from_payload(fused.to_payload())
        self.assertTrue(torch.equal(restored.w_gate, fused.w_gate))
        self.assertTrue(torch.equal(restored.w_up, fused.w_up))
        self.assertTrue(torch.equal(restored.w_down, fused.w_down))
        self.assertEqual(restored.activation, fused.activation)
        self.assertEqual(restored.guest_id, fused.guest_id)
        self.assertEqual(restored.source_family, fused.source_family)
        self.assertEqual(restored.channel_keep, fused.channel_keep)
        self.assertEqual(restored.guest_ffn_dim, fused.guest_ffn_dim)
        self.assertTrue(
            torch.allclose(restored.ffn(self.x), fused.ffn(self.x), atol=0, rtol=0)
        )

    def test_to_tensors_uses_the_requested_prefix(self) -> None:
        fused, _ = FusedExpertCompressor().fuse(self.guest, self.bridge, x=self.x)
        tensors = fused.to_tensors("j1.slot7")
        self.assertEqual(
            sorted(tensors), ["j1.slot7.w_down", "j1.slot7.w_gate", "j1.slot7.w_up"]
        )
        again = FusedExpert.from_tensors(tensors, fused.meta(), prefix="j1.slot7")
        self.assertTrue(torch.equal(again.w_down, fused.w_down))

    def test_missing_tensor_rejected(self) -> None:
        with self.assertRaises(CompressorError):
            FusedExpert.from_tensors({"fused.w_gate": _rand((2, 2), 1)})

    def test_non_square_anchor_shape_rejected(self) -> None:
        with self.assertRaises(CompressorError):
            FusedExpert(_rand((4, 6), 1), _rand((4, 6), 2), _rand((5, 4), 3))

    def test_channel_keep_validated(self) -> None:
        with self.assertRaises(CompressorError):
            FusedExpert(
                _rand((4, 6), 1),
                _rand((4, 6), 2),
                _rand((6, 4), 3),
                channel_keep=(0, 4),
                guest_ffn_dim=4,
            )
        with self.assertRaises(CompressorError):
            FusedExpert(
                _rand((4, 6), 1),
                _rand((4, 6), 2),
                _rand((6, 4), 3),
                channel_keep=(1, 1),
                guest_ffn_dim=6,
            )
        with self.assertRaises(CompressorError):
            FusedExpert(
                _rand((4, 6), 1),
                _rand((4, 6), 2),
                _rand((6, 4), 3),
                channel_keep=(-1, 2),
                guest_ffn_dim=6,
            )


@unittest.skipIf(torch is None, "torch is required for the fusion algebra")
class BridgePlumbingTests(unittest.TestCase):
    def test_from_bridge_accepts_a_dict(self) -> None:
        absorption = BridgeAbsorption.from_bridge(
            {"P": _rand((D_GUEST, D_ANCHOR), 1), "Q": _rand((D_ANCHOR, D_GUEST), 2), "alpha": 0.5}
        )
        self.assertEqual((absorption.d_guest, absorption.d_anchor), (D_GUEST, D_ANCHOR))
        self.assertEqual(absorption.alpha, 0.5)

    def test_from_bridge_accepts_a_real_bridge_module(self) -> None:
        module = ZeroInitCrossBridge(D_ANCHOR, D_GUEST, alpha=0.25)
        absorption = BridgeAbsorption.from_bridge(module)
        self.assertEqual(absorption.d_guest, D_GUEST)
        self.assertEqual(absorption.d_anchor, D_ANCHOR)
        self.assertEqual(absorption.alpha, 0.25)

    def test_from_bridge_rejects_strangers(self) -> None:
        with self.assertRaises(CompressorError):
            BridgeAbsorption.from_bridge(object())

    def test_bridge_and_expert_dims_must_agree(self) -> None:
        wrong = BridgeAbsorption(_rand((7, D_ANCHOR), 1), _rand((D_ANCHOR, 7), 2), 1.0)
        with self.assertRaises(CompressorError):
            FusedExpertCompressor().fuse(make_expert(), wrong, x=probe())

    def test_guest_lora_shape_mismatch_rejected(self) -> None:
        deltas = GuestDeltaSet(gate=delta_for(9, D_GUEST))
        with self.assertRaises(CompressorError):
            FusedExpertCompressor().fuse(make_expert(), make_bridge(), guest_deltas=deltas, x=probe())


@unittest.skipIf(torch is None, "torch is required for the fusion algebra")
class LeagueLicenceIntegrationTests(unittest.TestCase):
    """A report that says ``j1_eligible`` is exactly what unlocks a J1 licence."""

    def test_eligible_fuse_grants_a_j1_licence(self) -> None:
        _, report = FusedExpertCompressor(target_ffn_dim=32).fuse(
            make_expert(), make_bridge(), x=probe()
        )
        self.assertTrue(report.j1_eligible)
        league = FireLeagueController()
        league.register(GUEST, SourceFamily.GPT_OSS, SlotKind.MOE_EXPERT)
        self.assertFalse(league.licensed_for_j1(GUEST))
        with self.assertRaises(LicenseError):
            league.promote(GUEST, Tier.J1)
        if report.j1_eligible:
            league.grant_j1_license(GUEST, reason="exact_fold")
        self.assertTrue(league.licensed_for_j1(GUEST))
        self.assertIs(league.entry(GUEST).ceiling, Tier.J1)
        transition = league.promote(GUEST, Tier.J1)
        self.assertIs(league.entry(GUEST).tier, Tier.J1)
        self.assertIn(
            transition.command.value,
            ("PROMOTE_J2_TO_J1", "PROMOTE_JFL_TO_J2", "PROMOTE_J3_TO_J2", "HOLD"),
        )

    def test_iterative_gen_core_stays_unlicensed(self) -> None:
        league = FireLeagueController()
        league.register("illustrious", SourceFamily.SDXL_CORE, SlotKind.ITERATIVE_GEN)
        with self.assertRaises(LicenseError):
            league.grant_j1_license("illustrious")
        self.assertFalse(league.licensed_for_j1("illustrious"))


if __name__ == "__main__":
    unittest.main()
