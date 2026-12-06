"""Offline checks for the meritocratic J1 licence and the seed/asset split.

Nothing here touches CUDA: the league is pure bookkeeping, a seed profile is
plain data, and the guest key vectors are small python lists.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from xmoe_rw.coactivation import AnchorFireEvent, CoactivationIndex
from xmoe_rw.league import (
    FireLeagueController,
    LeagueCommand,
    LeagueConfig,
    LicenseError,
    Tier,
)
from xmoe_rw.seed_profile import (
    SEED_PROFILES,
    IfLoraRef,
    NaturalizedSlot,
    PersonalEvolutionState,
    SeedCoreProfile,
    SeedProfileError,
    get_seed_profile,
    list_seed_profiles,
    register_seed_profile,
)

GIB = 1024**3


def card(capacity_j1: int = 2, **overrides: object) -> FireLeagueController:
    league = FireLeagueController(LeagueConfig(capacity_j1=capacity_j1, **overrides))
    league.register_anchor()
    return league


def to_j2(league: FireLeagueController, gid: str, *, score: float = 7.0) -> None:
    """Fish a licensed guest out of JFL with one big associative hit."""
    league.grant_j1_license(gid)
    league.observe(gid, assoc_score=score)
    assert league.tier_of(gid) is Tier.J2


# --------------------------------------------------------------------------- #
# the J1 seat contest
# --------------------------------------------------------------------------- #
class J1LicenceTests(unittest.TestCase):
    def test_foreign_module_starts_unlicensed(self) -> None:
        league = card()
        league.register("oss_e7", "gpt_oss", "moe_expert")
        self.assertFalse(league.licensed_for_j1("oss_e7"))
        self.assertEqual(league.entry("oss_e7").ceiling, Tier.J2)
        with self.assertRaises(LicenseError):
            league.promote("oss_e7", Tier.J1)

    def test_anchor_format_modules_are_licensed_at_birth(self) -> None:
        league = card()
        league.register("qwen_sib", "qwen", "dense_ffn")
        self.assertTrue(league.licensed_for_j1("qwen_sib"))

    def test_a_grant_licences_a_fused_foreign_expert(self) -> None:
        league = card()
        league.register("oss_e7", "gpt_oss", "moe_expert")
        entry = league.grant_j1_license("oss_e7", reason="exact_fold")
        self.assertTrue(entry.j1_licensed)
        self.assertEqual(entry.ceiling, Tier.J1)

    def test_generative_cores_can_never_hold_a_j1_licence(self) -> None:
        league = card()
        league.register("illustrious", "sdxl_core", "iterative_gen")
        with self.assertRaises(LicenseError):
            league.grant_j1_license("illustrious")
        self.assertFalse(league.licensed_for_j1("illustrious"))

    def test_unlicensed_guest_peaks_at_j2(self) -> None:
        league = card()
        league.register("oss_e7", "gpt_oss", "moe_expert")
        league.observe("oss_e7", assoc_score=7.0)
        self.assertEqual(league.tier_of("oss_e7"), Tier.J2)
        league.observe("oss_e7", contribution=4.0)
        self.assertEqual(league.tier_of("oss_e7"), Tier.J2)

    def test_licensed_guest_takes_a_free_j1_seat(self) -> None:
        league = card(capacity_j1=2)
        league.register("oss_e7", "gpt_oss", "moe_expert")
        to_j2(league, "oss_e7")
        transitions = league.observe("oss_e7", assoc_score=0.0)
        self.assertEqual(league.tier_of("oss_e7"), Tier.J1)
        self.assertIn(LeagueCommand.PROMOTE_J2_TO_J1, [t.command for t in transitions])
        self.assertEqual(league.stats()["j1_seats_used"], 2)

    def test_battle_points_bump_a_cold_incumbent_out_of_j1(self) -> None:
        league = card(capacity_j1=2)
        league.register("veteran", "qwen", "dense_ffn", score=6.5)
        league.promote("veteran", Tier.J2)
        league.promote("veteran", Tier.J1)
        league.tick(3, decay=False)  # let the incumbent's protect window lapse
        league.register("challenger", "gpt_oss", "moe_expert")
        to_j2(league, "challenger")
        transitions = league.observe("challenger", contribution=1.0)
        self.assertEqual(
            [(t.guest_id, t.command) for t in transitions],
            [
                ("veteran", LeagueCommand.DEMOTE_J1_TO_J2),
                ("challenger", LeagueCommand.PROMOTE_J2_TO_J1),
            ],
        )
        self.assertEqual(league.tier_of("veteran"), Tier.J2)
        self.assertEqual(league.tier_of("challenger"), Tier.J1)

    def test_protect_window_shields_a_freshly_promoted_incumbent(self) -> None:
        league = card(capacity_j1=2)
        league.register("veteran", "qwen", "dense_ffn", score=6.5)
        league.promote("veteran", Tier.J2)
        league.promote("veteran", Tier.J1)
        league.register("challenger", "gpt_oss", "moe_expert")
        to_j2(league, "challenger")
        self.assertEqual(league.tier_of("veteran"), Tier.J1)
        self.assertEqual(league.tier_of("challenger"), Tier.J2)

    def test_a_swap_needs_battle_points_not_only_score(self) -> None:
        league = card(capacity_j1=2)
        league.register("veteran", "qwen", "dense_ffn", score=6.5)
        league.promote("veteran", Tier.J2)
        league.promote("veteran", Tier.J1)
        league.tick(3, decay=False)
        league.register("challenger", "gpt_oss", "moe_expert")
        to_j2(league, "challenger")
        league.observe("challenger", assoc_score=0.5)
        self.assertEqual(league.tier_of("challenger"), Tier.J2)
        self.assertGreater(league.score_of("challenger"), league.score_of("veteran"))

    def test_the_anchor_is_never_battled_out_of_j1(self) -> None:
        league = card(capacity_j1=1)
        league.register("challenger", "gpt_oss", "moe_expert")
        to_j2(league, "challenger")
        league.observe("challenger", contribution=4.0)
        self.assertEqual(league.tier_of("challenger"), Tier.J2)
        seat = league.j1_seat()
        self.assertIsNotNone(seat)
        self.assertEqual(seat.guest_id, "anchor")

    def test_demote_from_j1_requires_a_licence(self) -> None:
        league = card(capacity_j1=2)
        league.register("qwen_sib", "qwen", "dense_ffn", score=7.0)
        league.promote("qwen_sib", Tier.J2)
        league.promote("qwen_sib", Tier.J1)
        league.entry("qwen_sib").j1_licensed = False
        with self.assertRaises(LicenseError):
            league.demote("qwen_sib")

    def test_the_anchor_backbone_never_leaves_j1(self) -> None:
        league = card()
        with self.assertRaises(ValueError):
            league.demote("anchor")
        with self.assertRaises(LicenseError):
            league.revoke_j1_license("anchor")

    def test_revoking_a_licence_returns_the_seat(self) -> None:
        league = card(capacity_j1=2)
        league.register("oss_e7", "gpt_oss", "moe_expert")
        to_j2(league, "oss_e7")
        league.observe("oss_e7", assoc_score=0.0)
        self.assertEqual(league.tier_of("oss_e7"), Tier.J1)
        transition = league.revoke_j1_license("oss_e7", reason="stopped_paying")
        self.assertEqual(transition.command, LeagueCommand.DEMOTE_J1_TO_J2)
        self.assertEqual(league.tier_of("oss_e7"), Tier.J2)
        self.assertFalse(league.licensed_for_j1("oss_e7"))

    def test_contest_can_be_switched_off(self) -> None:
        league = card(capacity_j1=2, j1_contest=False)
        league.register("oss_e7", "gpt_oss", "moe_expert")
        to_j2(league, "oss_e7")
        league.observe("oss_e7", contribution=2.0)
        self.assertEqual(league.tier_of("oss_e7"), Tier.J2)

    def test_stats_report_the_licence_book(self) -> None:
        league = card(capacity_j1=2)
        league.register("oss_e7", "gpt_oss", "moe_expert")
        league.register("illustrious", "sdxl_core", "iterative_gen")
        league.grant_j1_license("oss_e7")
        stats = league.stats()
        self.assertEqual(stats["j1_licensed"], 2)  # anchor + the fused guest
        self.assertFalse(stats["config"]["j1_contest"] is None)
        self.assertEqual(stats["by_tier"]["JFL"], 2)


# --------------------------------------------------------------------------- #
# the vessel: seed core profiles
# --------------------------------------------------------------------------- #
class SeedCoreProfileTests(unittest.TestCase):
    def test_two_ships_are_registered_as_pure_data(self) -> None:
        self.assertEqual(sorted(SEED_PROFILES), ["active_6b_ja_cs_seed", "qwen_125b_anchor"])
        ids = [row["seed_id"] for row in list_seed_profiles()]
        self.assertEqual(ids, ["active_6b_ja_cs_seed", "qwen_125b_anchor"])

    def test_unknown_seed_is_rejected_with_the_known_list(self) -> None:
        with self.assertRaises(SeedProfileError) as ctx:
            get_seed_profile("nope")
        self.assertIn("qwen_125b_anchor", str(ctx.exception))

    def test_profile_survives_a_dict_round_trip(self) -> None:
        for seed_id in sorted(SEED_PROFILES):
            profile = SEED_PROFILES[seed_id]
            clone = SeedCoreProfile.from_dict(profile.as_dict())
            self.assertEqual(clone.as_dict(), profile.as_dict())
            self.assertEqual(clone.estimate_anchor_params(), profile.estimate_anchor_params())

    def test_get_seed_profile_accepts_the_object_itself(self) -> None:
        profile = get_seed_profile("qwen_125b_anchor")
        self.assertIs(get_seed_profile(profile), profile)

    def test_duplicate_registration_needs_an_explicit_overwrite(self) -> None:
        twin = SeedCoreProfile(
            seed_id="qwen_125b_anchor", hidden_dim=4096, n_layers=32, ffn_dim=1024
        )
        with self.assertRaises(SeedProfileError):
            register_seed_profile(twin)
        try:
            register_seed_profile(twin, overwrite=True)
            self.assertEqual(get_seed_profile("qwen_125b_anchor").hidden_dim, 4096)
        finally:
            SEED_PROFILES["qwen_125b_anchor"] = SeedCoreProfile.from_dict(
                {
                    "seed_id": "qwen_125b_anchor",
                    "anchor_family": "qwen",
                    "display_name": "Qwen 125B MoE anchor (Int4)",
                    "hidden_dim": 5120,
                    "n_layers": 48,
                    "n_experts": 64,
                    "ffn_dim": 1408,
                    "vocab_size": 151936,
                    "context_len": 131072,
                    "quantization": "int4",
                    "weight_bytes": 70 * GIB,
                    "l1_slots": 4,
                    "j2_resident_cap_bytes": int(1.5 * GIB),
                    "vram_bytes": 12 * GIB,
                    "anchor_pinned_bytes": int(9.5 * GIB),
                    "j3_bytes": 24 * GIB,
                    "promotion": {
                        "t_j3": 1.0,
                        "t_j2": 4.0,
                        "t_j1": 6.0,
                        "j1_swap_margin": 0.5,
                    },
                }
            )
        self.assertEqual(get_seed_profile("qwen_125b_anchor").hidden_dim, 5120)

    def test_geometry_that_cannot_be_served_is_rejected(self) -> None:
        with self.assertRaises(SeedProfileError):
            SeedCoreProfile(seed_id="flat", hidden_dim=0, n_layers=4, ffn_dim=64)
        with self.assertRaises(SeedProfileError):
            SeedCoreProfile(
                seed_id="greedy",
                hidden_dim=4096,
                n_layers=4,
                ffn_dim=1024,
                vram_bytes=4 * GIB,
                anchor_pinned_bytes=9 * GIB,
            )
        with self.assertRaises(SeedProfileError):
            SeedCoreProfile(
                seed_id="wide_cap",
                hidden_dim=4096,
                n_layers=4,
                ffn_dim=1024,
                j2_resident_cap_bytes=13 * GIB,
            )

    def test_unknown_guest_kind_and_promotion_key_are_rejected(self) -> None:
        with self.assertRaises(SeedProfileError):
            SeedCoreProfile(
                seed_id="weird",
                hidden_dim=4096,
                n_layers=4,
                ffn_dim=1024,
                guest_kinds=("moe_expert", "quantum_slot"),
            )
        profile = SeedCoreProfile(
            seed_id="typo",
            hidden_dim=4096,
            n_layers=4,
            ffn_dim=1024,
            promotion={"t_j9": 1.0},
        )
        with self.assertRaises(SeedProfileError):
            profile.league_config()

    def test_local_absolute_paths_never_enter_a_profile(self) -> None:
        for kwargs in (
            {"seed_id": "/srv/models/seed"},
            {"anchor_family": "/Volumes/disk/qwen"},
            {"display_name": "/Volumes/someone/qwen"},
        ):
            base = {
                "seed_id": "clean",
                "hidden_dim": 4096,
                "n_layers": 4,
                "ffn_dim": 1024,
            }
            base.update(kwargs)
            with self.assertRaises(SeedProfileError):
                SeedCoreProfile(**base)

    def test_scheduler_config_carries_the_workspace_cap(self) -> None:
        from xmoe_rw.scheduler import J2CoProcessorScheduler

        for seed_id, cap in (
            ("qwen_125b_anchor", int(1.5 * GIB)),
            ("active_6b_ja_cs_seed", int(1.0 * GIB)),
        ):
            profile = get_seed_profile(seed_id)
            cfg = profile.scheduler_config()
            self.assertEqual(cfg.resident_workspace_cap_bytes, cap)
            sched = J2CoProcessorScheduler(cfg)
            self.assertEqual(sched.config.resident_workspace_cap_bytes, cap)

    def test_league_config_follows_the_vessel(self) -> None:
        qwen = get_seed_profile("qwen_125b_anchor").league_config()
        six_b = get_seed_profile("active_6b_ja_cs_seed").league_config()
        self.assertEqual((qwen.capacity_j1, qwen.t_j1), (4, 6.0))
        self.assertEqual((six_b.capacity_j1, six_b.t_j1), (8, 5.0))
        self.assertGreater(six_b.capacity_j3, 4)

    def test_one_code_path_drives_either_seed(self) -> None:
        outcomes = {}
        for seed_id in ("qwen_125b_anchor", "active_6b_ja_cs_seed"):
            profile = get_seed_profile(seed_id)
            league = FireLeagueController(profile.league_config(), anchor_family=profile.anchor_family)
            league.register_anchor()
            league.register("oss_e7", "gpt_oss", "moe_expert")
            to_j2(league, "oss_e7", score=5.2)
            league.observe("oss_e7", assoc_score=0.0)
            outcomes[seed_id] = league.tier_of("oss_e7")
        self.assertEqual(outcomes["active_6b_ja_cs_seed"], Tier.J1)
        self.assertEqual(outcomes["qwen_125b_anchor"], Tier.J2)

    def test_bigger_hull_estimates_more_parameters(self) -> None:
        qwen = get_seed_profile("qwen_125b_anchor")
        six_b = get_seed_profile("active_6b_ja_cs_seed")
        self.assertGreater(qwen.estimate_anchor_params(), six_b.estimate_anchor_params())
        self.assertGreater(six_b.estimate_anchor_params(), 0)

    def test_slot_width_and_guest_kinds_are_declared(self) -> None:
        qwen = get_seed_profile("qwen_125b_anchor")
        self.assertEqual(qwen.anchor_expert_slot_dim(), 1408)
        self.assertTrue(qwen.accepts_kind("moe_expert"))
        self.assertTrue(qwen.accepts_kind("iterative_gen"))
        narrow = SeedCoreProfile(
            seed_id="text_only",
            hidden_dim=4096,
            n_layers=4,
            ffn_dim=1024,
            guest_kinds=("moe_expert", "dense_ffn"),
        )
        self.assertFalse(narrow.accepts_kind("iterative_gen"))


# --------------------------------------------------------------------------- #
# the grown intelligence
# --------------------------------------------------------------------------- #
class PersonalEvolutionStateTests(unittest.TestCase):
    def state(self) -> PersonalEvolutionState:
        return PersonalEvolutionState("qwen_125b_anchor")

    def test_vessel_and_asset_are_separate_objects(self) -> None:
        state = self.state()
        profile = get_seed_profile("active_6b_ja_cs_seed")
        self.assertEqual(state.seed_id, "qwen_125b_anchor")
        self.assertNotEqual(profile.seed_id, state.seed_id)
        self.assertEqual(len(state), 0)
        self.assertEqual(state.slots, [])

    def test_ingestion_ledger_dedupes_in_place(self) -> None:
        state = self.state()
        state.record_ingestion("oss_e7", "gpt_oss", "moe_expert", params_estimate=100)
        state.record_ingestion("oss_e7", "gpt_oss", "moe_expert", params_estimate=140, fused=True)
        state.record_ingestion("dense_a", "llama", "dense_ffn", params_estimate=50)
        self.assertEqual(len(state), 2)
        record = state.find_ingested("oss_e7")
        self.assertEqual(record.params_estimate, 140)
        self.assertTrue(record.fused)
        self.assertEqual(record.ingested_step, 0)

    def test_naturalisation_replaces_the_previous_slot(self) -> None:
        state = self.state()
        state.record_ingestion("oss_e7", "gpt_oss", "moe_expert", params_estimate=100)
        state.record_naturalization("oss_e7", tier="J2", anchor_layer=11)
        slot = state.record_naturalization("oss_e7", tier="J1", anchor_layer=11, j1_licensed=True)
        self.assertEqual(len(state.slots), 1)
        self.assertEqual(slot.tier, "J1")
        self.assertTrue(state.find_ingested("oss_e7").fused)

    def test_a_j1_slot_flag_requires_a_fused_module(self) -> None:
        with self.assertRaises(SeedProfileError):
            NaturalizedSlot(guest_id="x", tier="J1", fused=False, j1_licensed=True)
        with self.assertRaises(SeedProfileError):
            NaturalizedSlot(guest_id="x", tier="J9")

    def test_if_lora_reference_is_opaque_and_single_file(self) -> None:
        state = self.state()
        ref = state.set_if_lora("if_e42", digest="ab12cd", params_estimate=9_000)
        self.assertEqual(ref.ref, "if_e42")
        state.advance(41)
        self.assertEqual(state.evolution_step, 41)
        with self.assertRaises(SeedProfileError):
            state.set_if_lora("/Volumes/disk/if.safetensors")
        with self.assertRaises(SeedProfileError):
            IfLoraRef(ref="ok", digest="zzz")

    def test_bad_ledger_entries_are_refused(self) -> None:
        state = self.state()
        with self.assertRaises(SeedProfileError):
            state.record_ingestion("oss", "gpt_oss", "wobble")
        with self.assertRaises(SeedProfileError):
            state.record_ingestion("oss", "gpt_oss", "moe_expert", notes="/Volumes/someone/notes")
        with self.assertRaises(SeedProfileError):
            PersonalEvolutionState("/srv/models/seed")

    def test_firing_locality_is_sharp_for_a_dedicated_slot(self) -> None:
        state = self.state()
        for _ in range(9):
            state.record_anchor_firing([AnchorFireEvent(18, 3, 1.0)])
        state.record_anchor_firing([AnchorFireEvent(2, 5, 1.0)])
        metrics = state.hit_locality_metrics(top_k=2)
        self.assertEqual(metrics["samples"], 10)
        self.assertEqual(metrics["distinct_slots"], 2)
        self.assertAlmostEqual(metrics["top1_share"], 0.9, places=9)
        self.assertAlmostEqual(metrics["topk_share"], 1.0, places=9)
        self.assertLess(metrics["normalized_entropy"], 0.6)
        self.assertEqual(metrics["dominant_slots"][0]["slot"], "L18E3")
        self.assertEqual(metrics["dominant_layers"][0]["layer"], 18)
        self.assertGreater(metrics["gini"], 0.0)

    def test_spread_firing_is_less_local_than_sharp_firing(self) -> None:
        sharp, flat = self.state(), self.state()
        for _ in range(16):
            sharp.record_anchor_firing([AnchorFireEvent(4, 1, 1.0)])
        for layer in range(16):
            flat.record_anchor_firing([AnchorFireEvent(layer, 1, 1.0)])
        sharp_metrics = sharp.hit_locality_metrics()
        flat_metrics = flat.hit_locality_metrics()
        self.assertEqual(sharp_metrics["entropy"], 0.0)
        self.assertLess(sharp_metrics["entropy"], flat_metrics["entropy"])
        self.assertGreater(sharp_metrics["top1_share"], flat_metrics["top1_share"])
        self.assertEqual(flat_metrics["distinct_slots"], 16)

    def test_firing_traces_accept_plain_shapes_and_drop_zero_weights(self) -> None:
        state = self.state()
        accepted = state.record_anchor_firing(
            [
                AnchorFireEvent(1, 2, 0.7),
                {"layer": 1, "expert_id": 2, "router_weight": 0.5},
                (3, 4, 0.9),
                [5, 6],
                {"layer": 7, "expert_id": 8, "router_weight": 0.0},
                "noise",
            ]
        )
        self.assertEqual(accepted, 4)
        metrics = state.hit_locality_metrics(top_k=4)
        self.assertEqual(metrics["samples"], 1)  # samples counts traces, not events
        self.assertNotIn("L7E8", [row["slot"] for row in metrics["dominant_slots"]])

    def test_locality_of_a_cold_state_is_all_zero(self) -> None:
        metrics = self.state().hit_locality_metrics()
        self.assertEqual(metrics["samples"], 0)
        self.assertEqual(metrics["distinct_slots"], 0)
        self.assertEqual(metrics["entropy"], 0.0)
        self.assertEqual(metrics["dominant_slots"], [])

    def test_effective_knowledge_counts_the_personal_share(self) -> None:
        state = self.state()
        state.record_ingestion("oss_e7", "gpt_oss", "moe_expert", params_estimate=40_000, fused=True)
        state.record_ingestion("dense_a", "llama", "dense_ffn", params_estimate=60_000)
        state.set_if_lora("if_e1", digest="ff", params_estimate=5_000)
        book = state.effective_knowledge_params("qwen_125b_anchor")
        self.assertTrue(book["seed_known"])
        self.assertEqual(book["ingested_params"], 100_000)
        self.assertEqual(book["naturalized_params"], 40_000)
        self.assertEqual(book["interface_params"], 5_000)
        self.assertEqual(
            book["total_params"], book["anchor_params"] + book["ingested_params"] + 5_000
        )
        self.assertAlmostEqual(
            book["personal_share"], 105_000 / book["total_params"], places=9
        )

    def test_switching_vessel_revalues_the_same_asset(self) -> None:
        state = self.state()
        state.record_ingestion("oss_e7", "gpt_oss", "moe_expert", params_estimate=100_000)
        qwen = state.effective_knowledge_params("qwen_125b_anchor")
        six_b = state.effective_knowledge_params("active_6b_ja_cs_seed")
        self.assertGreater(qwen["anchor_params"], six_b["anchor_params"])
        self.assertGreater(six_b["personal_share"], qwen["personal_share"])
        self.assertEqual(qwen["ingested_params"], six_b["ingested_params"])

    def test_state_round_trips_through_disk_without_paths(self) -> None:
        state = self.state()
        state.record_ingestion("oss_e7", "gpt_oss", "moe_expert", params_estimate=1234)
        state.record_naturalization("oss_e7", tier="J2", anchor_layer=7, j1_licensed=False)
        state.set_if_lora("if_e7", digest="beef00", params_estimate=77)
        state.record_anchor_firing([AnchorFireEvent(9, 4, 0.8)])
        with tempfile.TemporaryDirectory(prefix="xmoe-seed-") as tmp:
            path = Path(tmp) / "evolution.json"
            state.save(path)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["evolution.json"])
            clone = PersonalEvolutionState.load(path)
        self.assertEqual(clone.as_dict(), state.as_dict())
        self.assertEqual(clone.hit_locality_metrics()["samples"], 1)
        self.assertEqual(clone.find_ingested("oss_e7").params_estimate, 1234)

    def test_a_newer_schema_is_refused_rather_than_guessed(self) -> None:
        payload = self.state().as_dict()
        payload["schema_version"] = PersonalEvolutionState.schema_version + 1
        with self.assertRaises(SeedProfileError):
            PersonalEvolutionState.from_dict(payload)

    def test_dict_round_trip_keeps_the_whole_ledger(self) -> None:
        state = self.state()
        state.record_ingestion("a", "gpt_oss", "moe_expert", params_estimate=1)
        state.record_naturalization("a", tier="J1", j1_licensed=True)
        clone = PersonalEvolutionState.from_dict(state.as_dict())
        self.assertEqual(clone.seed_id, state.seed_id)
        self.assertEqual([s.as_dict() for s in clone.slots], [s.as_dict() for s in state.slots])
        self.assertEqual(len(clone), len(state))


# --------------------------------------------------------------------------- #
# lightweight normalised semantic keys (the +inf on-ramp)
# --------------------------------------------------------------------------- #
class GuestKeyVectorTests(unittest.TestCase):
    def index(self) -> CoactivationIndex:
        index = CoactivationIndex()
        index.register_guest("painter", "sdxl_core", "iterative_gen")
        index.register_guest("oss_e7", "gpt_oss", "moe_expert")
        index.register_guest("oss_e8", "gpt_oss", "moe_expert")
        return index

    def test_keys_are_stored_l2_normalised(self) -> None:
        index = self.index()
        stored = index.set_guest_key("painter", [3.0, 4.0])
        self.assertAlmostEqual(sum(value * value for value in stored), 1.0, places=12)
        self.assertEqual(index.key_dim, 2)
        self.assertEqual(index.guest_key("painter"), stored)
        self.assertIsNone(index.guest_key("oss_e7"))

    def test_keys_may_arrive_at_registration_time(self) -> None:
        index = CoactivationIndex()
        index.register_guest("painter", "sdxl_core", "iterative_gen", key=[0.0, 5.0, 0.0])
        self.assertEqual(index.guest_key("painter"), [0.0, 1.0, 0.0])
        self.assertEqual(index.key_guests, ["painter"])

    def test_bad_key_vectors_are_refused(self) -> None:
        index = self.index()
        index.set_guest_key("painter", [1.0, 2.0])
        with self.assertRaises(ValueError):
            index.set_guest_key("oss_e7", [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            index.set_guest_key("oss_e7", [])
        with self.assertRaises(ValueError):
            index.set_guest_key("oss_e7", [0.0, 0.0])
        with self.assertRaises(KeyError):
            index.set_guest_key("nobody", [1.0, 2.0])

    def test_similarity_and_neighbour_ranking(self) -> None:
        index = self.index()
        index.set_guest_key("painter", [1.0, 0.0, 0.0])
        index.set_guest_key("oss_e7", [1.0, 1.0, 0.0])
        index.set_guest_key("oss_e8", [0.0, 0.0, 1.0])
        self.assertAlmostEqual(index.key_similarity("painter", "oss_e7"), 2**-0.5, places=12)
        self.assertAlmostEqual(index.key_similarity("painter", "painter"), 1.0, places=12)
        neighbours = index.key_neighbors("painter")
        self.assertEqual([gid for gid, _ in neighbours], ["oss_e7", "oss_e8"])
        self.assertAlmostEqual(neighbours[0][1], 2**-0.5, places=12)
        top = index.key_neighbors([1.0, 0.0, 0.0], limit=1)
        self.assertEqual(len(top), 1)
        with self.assertRaises(ValueError):
            index.key_neighbors([1.0, 0.0])

    def test_forgetting_the_last_key_resets_the_dim(self) -> None:
        index = self.index()
        index.set_guest_key("painter", [1.0, 1.0])
        self.assertTrue(index.forget_guest_key("painter"))
        self.assertEqual(index.key_dim, 0)
        self.assertFalse(index.forget_guest_key("painter"))
        index.set_guest_key("oss_e7", [1.0, 2.0, 3.0])
        self.assertEqual(index.key_dim, 3)

    def test_keys_travel_inside_the_same_tensor_dict(self) -> None:
        index = self.index()
        index.link("painter", "L4E2", weight=0.8)
        index.set_guest_key("painter", [1.0, 2.0, 2.0])
        index.set_guest_key("oss_e7", [-1.0, 0.0, 3.0])
        records = index.to_tensor_dict()
        names = [rec.name for rec in records]
        self.assertIn("coactivation.key_dim", names)
        self.assertIn("coactivation.key_vectors", names)
        clone = CoactivationIndex.from_tensor_dict(
            {rec.name: rec.values for rec in records}, index.export_meta()
        )
        self.assertEqual(clone.key_dim, 3)
        for gid in ("painter", "oss_e7"):
            left, right = index.guest_key(gid), clone.guest_key(gid)
            self.assertEqual(len(right), 3)
            self.assertAlmostEqual(
                sum(a * b for a, b in zip(left, right)), 1.0, places=9
            )
        self.assertIsNone(clone.guest_key("oss_e8"))
        self.assertAlmostEqual(
            clone.key_similarity("painter", "oss_e7"),
            index.key_similarity("painter", "oss_e7"),
            places=9,
        )

    def test_phase_one_payload_is_untouched_without_keys(self) -> None:
        index = self.index()
        index.link("oss_e7", "L1E1", weight=0.4)
        names = [rec.name for rec in index.to_tensor_dict()]
        self.assertNotIn("coactivation.key_vectors", names)
        self.assertNotIn("coactivation.key_dim", names)
        clone = CoactivationIndex.from_tensor_dict(
            {rec.name: rec.values for rec in index.to_tensor_dict()}, index.export_meta()
        )
        self.assertEqual(clone.key_dim, 0)


class SingleFileKeyAndLicenceTests(unittest.TestCase):
    def test_key_vectors_join_the_single_if_lora_file(self) -> None:
        try:
            from safetensors.torch import save_file
        except ImportError:  # pragma: no cover - venv always has safetensors
            self.skipTest("safetensors is unavailable")
        import torch

        index = CoactivationIndex()
        index.register_guest("painter", "sdxl_core", "iterative_gen", key=[1.0, 2.0, 2.0])
        index.link("painter", "L4E2", weight=0.8)
        payload = {
            rec.name: torch.tensor(rec.values, dtype=torch.float32)
            for rec in index.to_tensor_dict()
        }
        with tempfile.TemporaryDirectory(prefix="xmoe-keys-") as tmp:
            path = Path(tmp) / "interface.safetensors"
            save_file(payload, str(path))
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["interface.safetensors"])
            self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
