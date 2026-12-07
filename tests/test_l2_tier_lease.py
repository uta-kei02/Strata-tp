"""Commit 8: the shared 5070 (L2) bank, proven with no GPU at all.

A drawing pass used to need the whole co-processor card, which meant parking the
anchor LLM's resident experts.  The fix is not a bigger card -- it is treating a
UNet block and an MoE expert as the *same* tier-managed object, and then keeping
the two honest about what each may do:

* **L1 non-intrusion is structural.**  A rendering block fires forty-plus times
  per image, so heat alone would promote it into the anchor stack.  ``max_tier``
  makes that impossible instead of unlikely: 1,200 consecutive hits and the block
  still sits in J2, ``l1_score`` is -inf, and ``stats()["l1_intrusions"]`` stays
  at zero.  A fused (licensed) text module in the same league does climb to J1,
  so the cap is aimed at rendering blocks, not at foreign modules in general;
* **inside J2 the score is its own thing.**  ``WaveScoredL2Policy`` boosts only
  the block under execution and its small prefetch window, so ``k, k+1, k+2``
  outbid cold LLM experts while a pass runs; a swept block loses the boost in the
  same tick, and the short vision half-life hands the bank straight back when the
  pass ends;
* **a streaming window must not change the picture.**  Full residency and the
  sliding window produce the *same* forward output bit for bit, and the same
  gradient for every parameter, while the resident footprint stays inside the
  window;
* **a clean drop never writes a byte.**  With source refs the passed block is
  released outright and re-read from the original ``.safetensors`` on the next
  step -- no stash, no anonymous swap, no spill file -- and the page table
  invariant check agrees;
* **the lease is an HTTP protocol, so it is testable without a server.**  A
  scripted transport pins the call order, payloads, retries, refusal on a short
  free-VRAM reading, and the promote-on-exception guarantee; a real
  ``http.server`` then proves the same sequence over a socket, chat included;
* **the CLIs report what they did.**  ``l2_lease`` and ``block_schedule`` land in
  the JSON, and a run that claims clean drop but wrote to disk is a failure, not
  a footnote.
"""

from __future__ import annotations

import argparse
import json
import shutil
import signal
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments" / "comfy_bridge"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch

import l2_tier_cli as T
import verify_rw_pipeline as rw
from xmoe_rw import llm_client
from xmoe_rw.league import (
    VISION_ROLE,
    FireLeagueController,
    LicenseError,
    Tier,
    TierAffinity,
    WavePolicyConfig,
    WaveScoredL2Policy,
)
from xmoe_rw.loaders import sdxl_runtime as R
from xmoe_rw.scheduler import J2CoProcessorScheduler
from xmoe_rw.slot_abi import SlotKind, SourceFamily

MIB = 1024 * 1024
FIXTURE = {"channels": (8, 16), "context_dim": 24, "depth": 1, "seed": 4242}


def post_json(url: str, payload: Dict[str, Any]) -> tuple:
    """POST raw JSON and report ``(status, body)``; 4xx and 5xx come back as-is."""
    blob = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=blob, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as reply:
            return int(reply.status), json.loads(reply.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        exc.close()
        try:
            return int(exc.code), json.loads(raw)
        except json.JSONDecodeError:  # pragma: no cover - the stub always answers JSON
            return int(exc.code), {"raw": raw}


def tier_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse only the Commit 8 flags, so every default stays the old behaviour."""
    parser = argparse.ArgumentParser()
    T.add_tier_args(parser)
    return parser.parse_args(argv or [])


def resp(
    state: str,
    free_mib: float,
    *,
    banks_demoted: int = 0,
    ok: bool = True,
    status: int = 200,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """One ``/v1/l2/*`` answer in the shape ``llm_client`` expects."""
    return {
        "ok": bool(ok),
        "status": int(status),
        "error": error,
        "elapsed_ms": 1.0,
        "body": {
            "enabled": True,
            "state": str(state),
            "tier_gpu": 2,
            "tier_free_mib": float(free_mib),
            "bank_mib": 128,
            "banks_total": 56,
            "banks_active": 56 - int(banks_demoted),
            "banks_demoted": int(banks_demoted),
            "l2_pf_active": state == "active",
            "demoted_experts": 4 * int(banks_demoted),
            "freed_vram_bytes": int(banks_demoted) * 128 * MIB,
            "ram_delta_bytes": 0,
        },
    }


class ScriptedTransport:
    """A stand-in server: routes answer from a queue, and every call is logged."""

    def __init__(self, answers: Dict[str, List[Dict[str, Any]]]) -> None:
        self.answers = {route: list(rows) for route, rows in answers.items()}
        self.calls: List[Dict[str, Any]] = []

    # ``l2_status`` passes ``method=``; demote / promote pass ``payload=``
    def __call__(
        self,
        url: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        method: Optional[str] = None,
    ) -> Dict[str, Any]:
        route = url.split("127.0.0.1:9")[-1]
        self.calls.append({"route": route, "payload": payload, "method": method})
        queue = self.answers.get(route) or []
        if not queue:
            return resp("active", 2100.0, ok=False, status=500, error=f"{route} exhausted")
        return queue.pop(0) if len(queue) > 1 else queue[0]

    @property
    def routes(self) -> List[str]:
        return [row["route"] for row in self.calls]

    def payload_for(self, route: str) -> Dict[str, Any]:
        for row in self.calls:
            if row["route"] == route:
                return dict(row["payload"] or {})
        return {}


class VisionL1NonIntrusionTests(unittest.TestCase):
    """Rendering blocks may never enter the anchor stack, however hot they get."""

    def setUp(self) -> None:
        self.ctrl = FireLeagueController()
        self.ctrl.register_anchor("anchor", score=8.0)
        self.blocks = [f"input_blocks.{i}.0" for i in range(3)]
        for block_id in self.blocks:
            self.ctrl.register_vision_block(block_id, bytes_estimate=64 * MIB)

    def test_1200_consecutive_hits_never_reach_l1(self) -> None:
        for _ in range(1200):
            for block_id in self.blocks:
                self.ctrl.observe(block_id, assoc_score=1.0)
        for block_id in self.blocks:
            self.assertIs(self.ctrl.tier_of(block_id), Tier.J2, block_id)
            self.assertFalse(self.ctrl.may_enter(block_id, Tier.J1), block_id)
            self.assertEqual(self.ctrl.l1_score(block_id), float("-inf"), block_id)
        stats = self.ctrl.stats()
        self.assertEqual(int(stats["l1_intrusions"]), 0, stats)
        self.assertEqual([e.guest_id for e in self.ctrl.entries(Tier.J1)], ["anchor"])
        # the wave did its job: the blocks climbed out of the warehouse, and the
        # anchor stack is the one place they were never allowed
        self.assertEqual(int(stats["by_tier"]["J2"]), len(self.blocks))

    def test_manual_promotion_into_l1_is_refused(self) -> None:
        # let the block win a J2 slot honestly first, then try to push it into
        # the anchor stack by hand: the ceiling has to stop it in that same tick
        for _ in range(4):
            self.ctrl.observe(self.blocks[0], assoc_score=1.0)
        self.assertIs(self.ctrl.tier_of(self.blocks[0]), Tier.J2)
        with self.assertRaises(LicenseError) as raised:
            self.ctrl.promote(self.blocks[0], Tier.J1)
        self.assertIn("J2", str(raised.exception))
        self.assertIs(self.ctrl.tier_of(self.blocks[0]), Tier.J2)
        # an ITERATIVE_GEN core cannot be naturalised into the anchor either, so
        # there is no route -- fired, manual, or licensed -- into the anchor tier
        with self.assertRaises(LicenseError):
            self.ctrl.grant_j1_license(self.blocks[0])
        self.assertIs(self.ctrl.tier_of(self.blocks[0]), Tier.J2)
        self.assertEqual(int(self.ctrl.stats()["l1_intrusions"]), 0)

    def test_a_licensed_text_module_does_reach_l1_by_contrast(self) -> None:
        self.ctrl.register("oss_expert", SourceFamily.GPT_OSS, SlotKind.MOE_EXPERT)
        with self.assertRaises(LicenseError):
            self.ctrl.promote("oss_expert", Tier.J1)
        self.ctrl.grant_j1_license("oss_expert")
        self.ctrl.promote("oss_expert", Tier.J2)
        self.ctrl.promote("oss_expert", Tier.J1)
        self.assertIs(self.ctrl.tier_of("oss_expert"), Tier.J1)
        self.assertEqual(int(self.ctrl.stats()["l1_intrusions"]), 0)
        self.assertNotEqual(self.ctrl.l1_score("oss_expert"), float("-inf"))

    def test_affinity_refuses_an_allowed_set_that_contains_l1(self) -> None:
        with self.assertRaises(ValueError):
            TierAffinity.for_role(VISION_ROLE, allowed_tiers={Tier.J1, Tier.J2, Tier.J3, Tier.JFL})
        affinity = TierAffinity.for_role(VISION_ROLE)
        self.assertIs(affinity.max_tier, Tier.J2)
        self.assertFalse(affinity.may_enter(Tier.J1))
        self.assertTrue(affinity.may_enter(Tier.J2))
        self.assertTrue(affinity.may_enter(Tier.J3))
        # a text module keeps its J1 reach
        self.assertTrue(TierAffinity.for_role("text_module").may_enter(Tier.J1))

    def test_descriptor_defaults_and_l1_refusal(self) -> None:
        desc = R.VisionBlockDescriptor(
            block_id="input_blocks.4.1", stage="input", order=4, param_bytes=64 * MIB, n_tensors=7
        )
        self.assertEqual(desc.max_tier, R.L2)
        self.assertEqual(tuple(desc.allowed_tiers), (R.L2, R.L3, R.L4))
        self.assertTrue(desc.is_vision)
        self.assertFalse(desc.dirty)
        with self.assertRaises(ValueError):
            R.VisionBlockDescriptor(
                block_id="out", stage="out", order=0, param_bytes=1, n_tensors=1, max_tier=R.L1
            )
        with self.assertRaises(ValueError):
            R.VisionBlockDescriptor(
                block_id="out", stage="out", order=0, param_bytes=1, n_tensors=1,
                allowed_tiers=(R.L1, R.L2, R.L3, R.L4),
            )


class WaveScoreTests(unittest.TestCase):
    """The inside-J2 contest: a wave wins its own slots, then hands them back."""

    def setUp(self) -> None:
        self.policy = WaveScoredL2Policy(WavePolicyConfig(l2_budget_bytes=512 * MIB))
        self.vision = [f"b{i}" for i in range(6)]
        for order, block_id in enumerate(self.vision):
            self.policy.register(block_id, nbytes=64 * MIB, vision=True, order=order)
        self.llm = ["llm_a", "llm_b", "llm_c", "llm_d"]
        for block_id in self.llm:
            self.policy.register(block_id, nbytes=64 * MIB, vision=False, heat=2.0)

    def test_wave_boost_shape(self) -> None:
        self.policy.begin_pass(cursor=2)
        self.assertEqual(self.policy.wave_boost("b2"), 1.0)
        self.assertEqual(self.policy.wave_boost("b3"), self.policy.config.prefetch_boost)
        self.assertEqual(self.policy.wave_boost("b4"), self.policy.config.prefetch_boost)
        self.assertEqual(self.policy.wave_boost("b5"), 0.0)
        self.assertEqual(self.policy.wave_boost("b1"), 0.0)
        self.assertEqual(self.policy.wave_boost("llm_a"), 0.0)
        self.policy.end_pass()
        self.assertEqual(self.policy.wave_boost("b2"), 0.0, "no cursor, no boost")

    def test_a_running_wave_outbids_cold_llm_experts(self) -> None:
        self.policy.begin_pass(cursor=2)
        ranked = [bid for bid, _ in self.policy.rank(self.vision + self.llm, 2)]
        self.assertEqual(ranked[:3], ["b2", "b3", "b4"])
        self.assertLess(ranked.index("b1"), len(ranked))
        self.assertGreater(ranked.index("llm_a"), 2, "a swept block yields to a cold LLM expert")
        # every one of the three fits the budget; the rest of the LLM side waits
        admit = self.policy.admit(self.vision[2:5] + self.llm, cursor=2, budget_bytes=192 * MIB)
        self.assertEqual(admit["keep"][:3], ["b2", "b3", "b4"])
        self.assertIn("llm_a", admit["evict_to_l3"])

    def test_ending_the_pass_degenerates_to_plain_heat(self) -> None:
        self.policy.begin_pass(cursor=2)
        for block_id in self.vision[2:5]:
            self.policy.note_fire(block_id)
        self.assertGreater(self.policy.beta_active, 0.0)
        self.policy.end_pass()
        self.assertEqual(self.policy.beta_active, 0.0)
        self.assertIsNone(self.policy.cursor)
        for block_id in self.vision + self.llm:
            expected = self.policy.heat_of(block_id) - self.policy.config.gamma * self.policy.size_penalty(block_id)
            self.assertAlmostEqual(self.policy.score_l2(block_id), expected, places=9)
        # the vision heat decays with a one-tick half-life, so within a handful of
        # ticks the conversation owns the bank again on its own
        for _ in range(6):
            self.policy.tick()
        ranked = [bid for bid, _ in self.policy.rank(self.vision + self.llm, 2)]
        self.assertIn(ranked[0], self.llm)
        # a 4-slot budget now holds every cold LLM expert and none of the swept
        # rendering blocks: the bank came back on its own, with no help asked for
        admit = self.policy.admit(self.vision[2:5] + self.llm, cursor=2, budget_bytes=256 * MIB)
        self.assertEqual(sorted(admit["keep"]), sorted(self.llm))
        self.assertEqual(admit["evict_to_l3"], self.vision[2:5])
        self.assertEqual(admit["admitted_bytes"], 4 * 64 * MIB)

    def test_admission_counts_the_slots_that_had_to_move(self) -> None:
        before = self.policy.swaps
        admit = self.policy.admit(self.llm, cursor=None, budget_bytes=192 * MIB)
        self.assertEqual(len(admit["keep"]), 3)
        self.assertEqual(len(admit["evict_to_l3"]), 1)
        self.assertEqual(self.policy.swaps, before + 1)
        self.assertEqual(admit["admitted_bytes"], 3 * 64 * MIB)
        self.assertEqual(admit["free_bytes"], 0)

    def test_size_penalty_keeps_a_big_block_from_bullying_small_ones(self) -> None:
        self.policy.register("hog", nbytes=256 * MIB, vision=False, heat=2.0)
        self.assertAlmostEqual(self.policy.size_penalty("hog"), (256.0 / 512.0), places=9)
        ranked = [bid for bid, _ in self.policy.rank(["hog", "llm_a"])]
        self.assertEqual(ranked, ["llm_a", "hog"])

    def test_register_league_mirrors_the_j2_residents(self) -> None:
        ctrl = FireLeagueController()
        ctrl.register_anchor("anchor", score=8.0)
        for order, block_id in enumerate(self.vision[:2]):
            ctrl.register_vision_block(block_id, bytes_estimate=64 * MIB)
            ctrl.observe(block_id, assoc_score=8.0)
        policy = WaveScoredL2Policy()
        policy.register_league(ctrl, tier=Tier.J2)
        for block_id in self.vision[:2]:
            member = policy.member(block_id)
            self.assertTrue(member.vision)
            self.assertEqual(int(member.nbytes), 64 * MIB)
        self.assertEqual(int(member.heat), int(ctrl.score_of(block_id)))


class BlockStreamingNumericTests(unittest.TestCase):
    """The window may move weights in and out; it may not move a single value.

    The reference model keeps every block resident, the subject model runs the
    same rebuilt core through the sliding window with clean drop on.  Same file,
    same tensors, same seed -- so any difference at all is a residency bug.
    """

    @classmethod
    def setUpClass(cls) -> None:
        work = Path(tempfile.mkdtemp(prefix="xmoe_tiertier_"))
        cls.addClassCleanup(shutil.rmtree, work, ignore_errors=True)
        cls.checkpoint = work / "synthetic.safetensors"
        cls.fixture = R.write_synthetic_sdxl(cls.checkpoint, **FIXTURE)
        cls.header = R.open_header(cls.checkpoint)
        cls.resident = R.load_sdxl_unet_only(
            cls.checkpoint, header=cls.header, device="cpu", dtype=torch.float32
        )
        cls.stream = R.load_sdxl_unet_only(
            cls.checkpoint, header=cls.header, device="cpu", dtype=torch.float32
        )
        cls.refs = T.source_refs(cls.checkpoint, header=cls.header, component="unet")
        cls.controller, cls.scheduler, cls.registration = T.open_residency(
            tier_args(["--block-streaming", "--l4-clean-drop"]),
            cls.stream.model,
            device="cpu",
            refs=cls.refs,
            clean_drop=True,
        )

    def _inputs(self, height: int = 8, width: int = 8, seed: int = 11):
        gen = torch.Generator().manual_seed(seed)
        sample = torch.randn(1, 4, height, width, generator=gen)
        ctx = torch.randn(1, 77, int(self.stream.spec.ctx_dim), generator=gen) * 0.1
        added = {
            "text_embeds": torch.randn(1, R.POOLED_DIM, generator=gen) * 0.1,
            "time_ids": torch.randn(1, R.TIME_IDS_DIM, generator=gen) * 0.1,
        }
        return sample, torch.tensor([1.0]), ctx, added

    def test_b_the_backward_pass_is_the_same_picture(self) -> None:
        # while a graph is live nothing gets dropped, so an RW step under the
        # window has to see exactly the resident model's gradients
        ref, sub = self.resident.model, self.stream.model
        ref.zero_grad(set_to_none=True)
        sub.zero_grad(set_to_none=True)
        sample, timestep, ctx, added = self._inputs()
        with torch.enable_grad():
            loss_ref = ref(sample, timestep, ctx, added).square().mean()
            loss_ref.backward()
            loss_sub = sub(sample, timestep, ctx, added).square().mean()
            loss_sub.backward()
        self.assertAlmostEqual(
            float(loss_ref.detach()), float(loss_sub.detach()), places=9
        )
        left = dict(ref.named_parameters())
        right = dict(sub.named_parameters())
        self.assertEqual(sorted(left), sorted(right))
        self.assertGreater(len(left), 1)
        graded = 0
        for name in left:
            grad_a, grad_b = left[name].grad, right[name].grad
            if grad_a is None or grad_b is None:
                self.assertIs(grad_a, grad_b, name)
                continue
            graded += 1
            self.assertTrue(torch.equal(grad_a, grad_b), f"grad {name}")
            self.assertTrue(torch.isfinite(grad_b).all(), f"grad {name} not finite")
        self.assertGreater(graded, 1, "no gradient reached any parameter")
        after = self.controller.stats()
        self.assertEqual(
            int(after["max_resident_blocks"]), int(after["blocks_total"]),
            "a live graph must keep every block resident, never drop one",
        )
        self.assertGreater(int(after["grad_peak_bytes"]), 0, after)

    def test_c_streamed_rows_are_bit_identical_over_several_passes(self) -> None:
        for index, (height, width) in enumerate(((8, 8), (6, 8), (8, 8))):
            sample, timestep, ctx, added = self._inputs(height, width, seed=11 + index)
            with torch.no_grad():
                reference = self.resident.model(sample, timestep, ctx, added)
                first = self.stream.model(sample, timestep, ctx, added)
                again = self.stream.model(sample, timestep, ctx, added)
            self.assertEqual(tuple(first.shape), (1, 4, height, width))
            self.assertTrue(torch.isfinite(first).all(), f"{height}x{width}")
            self.assertTrue(torch.equal(reference, first), f"{height}x{width} pass 1")
            # the second pass runs on blocks that were dropped and re-read from
            # the checkpoint, so it is the part a stash-based design usually fakes
            self.assertTrue(torch.equal(reference, again), f"{height}x{width} pass 2")

    def test_a_a_clean_drop_releases_memory_and_writes_no_bytes(self) -> None:
        # two inference passes over the window: the first loads cold blocks, the
        # second has to re-read the ones the first pass dropped outright
        sample, timestep, ctx, added = self._inputs(seed=5)
        with torch.no_grad():
            self.stream.model(sample, timestep, ctx, added)
            self.stream.model(sample, timestep, ctx, added)
        stats = self.controller.stats()
        self.assertEqual(stats["drop_mode"], "l4_clean_drop", stats)
        self.assertGreater(int(stats["passes"]), 0)
        self.assertGreater(int(stats["clean_drops"]), 0)
        self.assertGreater(int(stats["demand_loads"]), 0)
        self.assertTrue(bool(stats["within_window"]), stats)
        self.assertEqual(list(stats["violations"]), [])
        # the window is what bounds *inference* residency; a live graph keeps
        # every block on purpose (test_b), so the inference peak is the number
        # that has to stay well below the whole core
        self.assertLess(int(stats["inference_peak_bytes"]), int(stats["blocks_total_bytes"]))
        self.assertLessEqual(int(stats["resident_bytes"]), int(stats["window_bytes"]))
        self.assertEqual(int(stats["l1_intrusions"]), 0, stats)
        ledger = stats["l4"]
        self.assertEqual(int(ledger["disk_write_bytes"]), 0, ledger)
        self.assertEqual(int(ledger["spill_file_writes"]), 0, ledger)
        self.assertGreater(int(ledger["loads"]), 0)
        self.assertGreater(int(ledger["drops"]), 0)
        self.assertTrue(bool(ledger["clean"]), ledger)
        self.assertTrue(bool(stats["l4_invariants_ok"]))

    def test_d_without_clean_drop_the_passed_block_is_parked_in_l3(self) -> None:
        handle = R.load_sdxl_unet_only(
            self.checkpoint, header=self.header, device="cpu", dtype=torch.float32
        )
        controller, stash_sched, _ = T.open_residency(
            tier_args(["--block-streaming"]),
            handle.model,
            device="cpu",
            refs=self.refs,
            clean_drop=False,
        )
        stats_off = controller.stats()
        self.assertEqual(stats_off["drop_mode"], "l3_stash", stats_off)
        # stashing keeps its own copy instead of a page table, which is exactly
        # why the clean-drop path exists: no table, no provenance, RAM burned
        self.assertIsNone(stats_off["l4"], stats_off)
        self.assertEqual(int(stash_sched.block_schedule()["l4_disk_write_bytes"]), 0)
        sample, timestep, ctx, added = self._inputs(seed=99)
        with torch.no_grad():
            out = handle.model(sample, timestep, ctx, added)
            again = handle.model(sample, timestep, ctx, added)
            reference = self.resident.model(sample, timestep, ctx, added)
        self.assertTrue(torch.equal(reference, out))
        self.assertTrue(torch.equal(reference, again))
        stats = controller.stats()
        self.assertEqual(int(stats["clean_drops"]), 0, stats)
        self.assertGreater(int(stats["l3_stash_moves"]), 0, stats)
        self.assertEqual(int(stats["demand_loads"]), 0, stats)

    def test_e_descriptors_carry_provenance_and_the_ledger_stays_clean(self) -> None:
        descs = R.vision_block_descriptors(self.stream.model, refs=self.refs)
        self.assertGreater(len(descs), 1)
        self.assertTrue(all(desc.max_tier == R.L2 for desc in descs))
        self.assertTrue(all(tuple(desc.allowed_tiers) == (R.L2, R.L3, R.L4) for desc in descs))
        self.assertTrue(all(not desc.dirty for desc in descs))
        self.assertGreater(sum(1 for desc in descs if desc.refs), 0)
        self.assertEqual(
            int(self.registration["blocks"]), int(self.controller.stats()["blocks_total"])
        )
        ledger = self.scheduler.block_schedule()
        self.assertTrue(bool(ledger["block_streaming"]), ledger)
        self.assertEqual(int(ledger["l1_intrusions"]), 0, ledger)
        self.assertEqual(int(ledger["l4_disk_write_bytes"]), 0, ledger)
        self.assertEqual(int(ledger["l4_spill_file_writes"]), 0, ledger)
        self.assertTrue(bool(ledger["within_window"]), ledger)
        self.assertGreater(int(ledger["clean_drops"]), 0, ledger)
        self.assertGreater(int(ledger["demand_loads"]), 0, ledger)


BASE = "http://127.0.0.1:9"


def healthy_answers(
    *, demote_state: str = "partial_l3", free_mib: float = 4500.0
) -> Dict[str, List[Dict[str, Any]]]:
    """status active -> demote frees the request -> promote puts it back."""
    return {
        "/v1/l2/status": [resp("active", 2100.0)],
        "/v1/l2/demote": [resp(demote_state, free_mib, banks_demoted=28)],
        "/v1/l2/promote": [resp("active", 2100.0)],
    }


class L2LeaseTransportTests(unittest.TestCase):
    """The lease is an HTTP protocol, so every rule is pinned without a server."""

    def make(self, transport, *, mode: str = "partial", **kwargs: Any) -> llm_client.L2DemoteLease:
        kwargs.setdefault("handle_signals", False)
        return llm_client.L2DemoteLease(BASE, mode=mode, transport=transport, **kwargs)

    def test_the_demote_and_promote_sequence_and_payloads(self) -> None:
        transport = ScriptedTransport(healthy_answers())
        with self.make(transport):
            pass
        self.assertEqual(
            transport.routes, ["/v1/l2/status", "/v1/l2/demote", "/v1/l2/promote"]
        )
        status = next(row for row in transport.calls if row["route"] == "/v1/l2/status")
        self.assertEqual(status["method"], "GET")
        self.assertIsNone(status["payload"])
        self.assertEqual(
            transport.payload_for("/v1/l2/demote"),
            {
                "target_free_mib": 4000.0,
                "all": False,
                "allow_pf_bypass": True,
                "timeout_s": llm_client.DEFAULT_TIMEOUT,
            },
        )
        self.assertEqual(
            transport.payload_for("/v1/l2/promote"),
            {"all": True, "timeout_s": llm_client.DEFAULT_TIMEOUT},
        )
        idle = self.make(ScriptedTransport(healthy_answers()))
        self.assertTrue(bool(idle.as_dict()["requested"]), "a lease is requested by default")
        self.assertEqual(idle.as_dict()["target_free_mib"], 4000.0)

    def test_every_mib_field_leaves_as_a_whole_number(self) -> None:
        """The tier takes whole banks, so ``4500.0`` on the wire is a 400.

        The first machine run sent ``target_free_mib: 4500.0`` and the server
        refused it; every MiB figure now goes out as an ``int``.
        """
        transport = ScriptedTransport(healthy_answers())
        lease = self.make(transport, target_free_mib=4500.0)
        lease.acquire()
        sent = transport.payload_for("/v1/l2/demote")
        self.assertEqual(sent["target_free_mib"], 4500)
        self.assertIsInstance(sent["target_free_mib"], int)
        self.assertNotIsInstance(sent["target_free_mib"], bool)
        # nothing on the wire may carry a decimal point, or the strict server 400s
        self.assertEqual(json.dumps(sent["target_free_mib"]), "4500")
        lease.release()

        exact = ScriptedTransport(
            {
                "/v1/l2/status": [resp("active", 2100.0)],
                "/v1/l2/demote": [resp("partial_l3", 4100.0)],
                "/v1/l2/promote": [resp("active", 2100.0)],
            }
        )
        answer = llm_client.l2_demote(
            BASE, target_free_mib=4000.0, release_mib=129.2, transport=exact
        )
        self.assertTrue(bool(answer["ok"]), answer)
        sent = exact.payload_for("/v1/l2/demote")
        self.assertEqual(sent["release_mib"], 130, "a fraction of a bank rounds up, never down")
        self.assertIsInstance(sent["release_mib"], int)

        up = ScriptedTransport(
            {
                "/v1/l2/status": [resp("active", 2100.0)],
                "/v1/l2/promote": [resp("active", 2100.0)],
            }
        )
        answer = llm_client.l2_promote(BASE, restore_mib=2048.0, transport=up)
        self.assertTrue(bool(answer["ok"]), answer)
        sent = up.payload_for("/v1/l2/promote")
        self.assertEqual(sent["restore_mib"], 2048)
        self.assertIsInstance(sent["restore_mib"], int)
        # saying nothing about an amount stays null-shaped: no field at all
        bare = ScriptedTransport(
            {
                "/v1/l2/status": [resp("active", 2100.0)],
                "/v1/l2/promote": [resp("active", 2100.0)],
            }
        )
        llm_client.l2_promote(BASE, all=True, transport=bare)
        self.assertNotIn("restore_mib", bare.payload_for("/v1/l2/promote"))

    def test_a_refused_demote_leaves_the_lease_unacquired(self) -> None:
        """A 503 demote is not a borrow: the lease never claims the bank."""
        transport = ScriptedTransport(
            {
                "/v1/l2/status": [resp("active", 2100.0)],
                "/v1/l2/demote": [
                    resp("active", 2100.0, ok=False, status=503, error="no bank came down")
                ],
                "/v1/l2/promote": [resp("active", 2100.0)],
            }
        )
        lease = self.make(transport)
        lease.acquire()
        mid = lease.as_dict()
        self.assertFalse(bool(mid["acquired"]), mid)
        self.assertEqual(mid["errors"], ["demote failed: no bank came down"])
        self.assertEqual(mid["state_during"], "active")
        # the safety net still runs: banks that stepped down by accident get handed back
        lease.release()
        record = lease.as_dict()
        self.assertIn("/v1/l2/promote", transport.routes)
        self.assertFalse(bool(record["ok"]), record)

    def test_record_carries_exactly_the_documented_fields(self) -> None:
        transport = ScriptedTransport(healthy_answers())
        with self.make(transport) as lease:
            pass
        record = lease.as_dict()
        self.assertEqual(
            sorted(record),
            [
                "acquired",
                "banks_demoted",
                "chat_during_ok",
                "demote_ms",
                "errors",
                "free_after_demote_mib",
                "free_after_promote_mib",
                "free_before_mib",
                "mode",
                "ok",
                "promote_attempts",
                "promote_ms",
                "released",
                "requested",
                "state_after",
                "state_before",
                "state_during",
                "target_free_mib",
                "vram_trace",
            ],
        )
        self.assertTrue(bool(record["ok"]), record)
        self.assertEqual(record["state_before"], "active")
        self.assertEqual(record["state_during"], "partial_l3")
        self.assertEqual(record["state_after"], "active")
        self.assertEqual(float(record["free_before_mib"]), 2100.0)
        self.assertEqual(float(record["free_after_demote_mib"]), 4500.0)
        self.assertEqual(float(record["free_after_promote_mib"]), 2100.0)
        self.assertEqual(int(record["banks_demoted"]), 28)
        self.assertEqual([row["when"] for row in record["vram_trace"]], ["before_demote", "after_promote"])

    def test_full_mode_asks_for_the_whole_bank(self) -> None:
        transport = ScriptedTransport(
            healthy_answers(demote_state="demoted_l3", free_mib=8400.0)
        )
        with self.make(transport, mode="full") as lease:
            pass
        payload = transport.payload_for("/v1/l2/demote")
        self.assertEqual(float(payload["target_free_mib"]), 8000.0)
        self.assertTrue(bool(payload["all"]), "a full borrow must free every bank")
        record = lease.as_dict()
        self.assertEqual(record["mode"], "full")
        self.assertEqual(record["state_during"], "demoted_l3")
        self.assertTrue(bool(record["ok"]), record)
        # partial, by contrast, never sets ``all``
        half = ScriptedTransport(healthy_answers())
        with self.make(half, mode="partial"):
            pass
        self.assertFalse(bool(half.payload_for("/v1/l2/demote")["all"]))

    def test_an_unavailable_tier_never_calls_demote(self) -> None:
        transport = ScriptedTransport(
            {
                "/v1/l2/status": [resp("unavailable", 0.0)],
                "/v1/l2/demote": [resp("demoted_l3", 8400.0)],
                "/v1/l2/promote": [resp("active", 2100.0)],
            }
        )
        with self.make(transport, mode="full") as lease:
            pass
        record = lease.as_dict()
        self.assertEqual(transport.routes, ["/v1/l2/status"], "nothing to demote")
        self.assertEqual(record["state_during"], "unavailable")
        self.assertEqual(record["state_after"], "")
        self.assertFalse(bool(record["acquired"]))
        self.assertTrue(bool(record["released"]))
        self.assertFalse(bool(record["ok"]))
        self.assertTrue(any("unavailable" in row for row in record["errors"]), record)

    def test_a_short_free_reading_is_refused_but_the_banks_come_back(self) -> None:
        answers = healthy_answers(free_mib=1200.0)
        transport = ScriptedTransport(answers)
        with self.make(transport) as lease:
            pass
        record = lease.as_dict()
        self.assertTrue(
            any("MiB free" in row for row in record["errors"]),
            "a demote that missed its target must not count as acquired",
        )
        self.assertFalse(bool(record["ok"]))
        # ... but the LLM must not be left parked in L3 because we gave up
        self.assertEqual(
            transport.routes, ["/v1/l2/status", "/v1/l2/demote", "/v1/l2/promote"]
        )
        self.assertTrue(bool(record["acquired"]))
        self.assertTrue(bool(record["released"]))
        self.assertEqual(record["state_after"], "active")
        # and with the check off the same answer is simply accepted
        loose = ScriptedTransport(healthy_answers(free_mib=1200.0))
        with self.make(loose, verify_free=False) as quiet:
            pass
        self.assertEqual(quiet.as_dict()["errors"], [])
        self.assertTrue(bool(quiet.as_dict()["ok"]), quiet.as_dict())

    def test_promote_retries_until_the_budget_frees_up(self) -> None:
        answers = healthy_answers()
        answers["/v1/l2/promote"] = [
            resp("partial_l3", 300.0, ok=False, status=503, error="no free vram yet"),
            resp("active", 2100.0),
        ]
        transport = ScriptedTransport(answers)
        with mock.patch.object(llm_client.time, "sleep") as slept:
            with self.make(transport) as lease:
                pass
        record = lease.as_dict()
        self.assertEqual(int(record["promote_attempts"]), 2)
        self.assertEqual([row[0][0] for row in slept.call_args_list], [0.5])
        self.assertEqual(record["errors"], [])
        self.assertTrue(bool(record["ok"]), record)

    def test_promote_gives_up_without_stranding_or_crashing(self) -> None:
        answers = healthy_answers()
        answers["/v1/l2/promote"] = [
            resp("partial_l3", 300.0, ok=False, status=503, error="no free vram yet"),
            resp("partial_l3", 260.0, ok=False, status=503, error="still busy"),
        ]
        transport = ScriptedTransport(answers)
        with mock.patch.object(llm_client.time, "sleep") as slept:
            with self.make(transport) as lease:
                pass
        record = lease.as_dict()
        self.assertEqual(int(record["promote_attempts"]), 3)
        self.assertEqual([row[0][0] for row in slept.call_args_list], [0.5, 1.0])
        self.assertTrue(
            any("promote failed after 3 attempts" in row for row in record["errors"]),
            record,
        )
        self.assertEqual(record["state_after"], "partial_l3")
        self.assertTrue(bool(record["released"]))
        self.assertFalse(bool(record["ok"]))

    def test_an_exception_inside_the_pass_still_promotes(self) -> None:
        transport = ScriptedTransport(healthy_answers())
        with self.assertRaises(RuntimeError):
            with self.make(transport):
                raise RuntimeError("the sampler exploded")
        self.assertEqual(
            transport.routes, ["/v1/l2/status", "/v1/l2/demote", "/v1/l2/promote"]
        )

    def test_off_mode_says_nothing_to_anyone(self) -> None:
        transport = ScriptedTransport(healthy_answers())
        with self.make(transport, mode="off") as lease:
            pass
        self.assertEqual(transport.routes, [])
        record = lease.as_dict()
        self.assertEqual(record["mode"], "off")
        self.assertFalse(bool(record["requested"]))
        self.assertIsNone(record["target_free_mib"])
        self.assertTrue(bool(record["ok"]))

    def test_only_the_documented_modes_exist(self) -> None:
        for bad in ("half", "l1", "swap", "l3"):
            with self.assertRaises(ValueError):
                llm_client.L2DemoteLease(BASE, mode=bad, transport=ScriptedTransport({}))
        self.assertEqual(
            llm_client.L2DemoteLease(BASE, mode="  Full ", transport=ScriptedTransport({})).mode,
            "full",
        )

    def test_the_release_hook_runs_after_the_pass_and_before_promote(self) -> None:
        events: List[str] = []
        transport = ScriptedTransport(healthy_answers())

        def hook() -> None:
            # whatever the server had been asked for *when the GPU was freed*
            events.append("release_gpu")
            events.extend(row["route"].rsplit("/", 1)[-1] for row in transport.calls)

        with self.make(transport, release_hook=hook):
            pass
        # the model comes down first, the banks go back up afterwards
        self.assertEqual(events, ["release_gpu", "status", "demote"])
        self.assertEqual(transport.routes[-1], "/v1/l2/promote")

    def test_signal_handlers_are_installed_and_restored(self) -> None:
        prior = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        transport = ScriptedTransport(healthy_answers())
        lease = self.make(transport, handle_signals=True)
        try:
            lease.acquire()
            for sig in (signal.SIGINT, signal.SIGTERM):
                handler = signal.getsignal(sig)
                self.assertEqual(getattr(handler, "__func__", None), llm_client.L2DemoteLease._on_signal)
                self.assertIs(getattr(handler, "__self__", None), lease)
            lease.release()
            for sig in (signal.SIGINT, signal.SIGTERM):
                self.assertIs(signal.getsignal(sig), prior[sig])
        finally:
            for sig, handler in prior.items():
                signal.signal(sig, handler)

    def test_chat_during_the_lease_records_the_answer(self) -> None:
        transport = ScriptedTransport(healthy_answers())
        lease = self.make(transport)
        with lease:
            stub = {"ok": True, "content": "1girl, moon", "status": 200, "error": None}
            with mock.patch.object(llm_client, "chat", return_value=stub) as talked:
                answer = lease.chat_during("night scene")
        self.assertTrue(bool(answer["ok"]))
        self.assertTrue(bool(lease.as_dict()["chat_during_ok"]))
        self.assertEqual(talked.call_args[0][0], BASE)
        self.assertEqual(talked.call_args[0][1], "night scene")


def make_stub_handler() -> type:
    """A throwaway LLM server that owns a tier ledger, for socket-level proof."""

    class StubLlmHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        state = "active"
        free_mib = 2100.0
        bank_mib = 128
        banks_total = 56
        banks_demoted = 0
        demote_calls = 0
        promote_calls = 0
        chat_calls = 0
        promote_refusals = 0
        demote_refusals = 0
        demote_payload: Dict[str, Any] = {}
        promote_payload: Dict[str, Any] = {}
        state_when_chat = ""

        def log_message(self, fmt: str, *args: Any) -> None:  # keep the runner quiet
            return

        def _send(self, payload: Dict[str, Any], status: int = 200) -> None:
            blob = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def _body(self) -> Dict[str, Any]:
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except (TypeError, ValueError):
                length = 0
            if length <= 0:
                return {}
            try:
                parsed = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return {}
            return parsed if isinstance(parsed, dict) else {}

        def _ledger(self) -> Dict[str, Any]:
            cls = type(self)
            return {
                "enabled": True,
                "state": cls.state,
                "tier_gpu": 2,
                "tier_free_mib": float(cls.free_mib),
                "bank_mib": cls.bank_mib,
                "banks_total": cls.banks_total,
                "banks_active": cls.banks_total - cls.banks_demoted,
                "banks_demoted": cls.banks_demoted,
                "l2_pf_active": cls.state == "active",
                "demoted_experts": 4 * cls.banks_demoted,
                "freed_vram_bytes": cls.banks_demoted * cls.bank_mib * MIB,
                "ram_delta_bytes": 0,
                "last_demote_ms": 12.5,
                "last_promote_ms": 30.0,
            }

        @staticmethod
        def _whole_mib(body: Dict[str, Any], key: str, default: Any) -> Optional[int]:
            """The same strict rule ``server.py`` applies: whole numbers only.

            A tier bank is never a fraction of a MiB, so the real server reads
            these fields as ``isinstance(v, int) and not isinstance(v, bool)``
            and answers 400 for anything else.  Keeping the stub as strict as
            the real thing is what makes a client that sends ``4500.0`` fail
            here instead of passing a test that production would reject.
            """
            value = body.get(key, default)
            if value is None:
                return None
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{key}: a whole number of MiB (0 or more), or null")
            return int(value)

        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            cls = type(self)
            if self.path == "/v1/l2/status":
                self._send(self._ledger())
            elif self.path == "/v1/models":
                self._send({"object": "list", "data": [{"id": "stub-llm", "object": "model"}]})
            else:
                self._send({"error": "no such route"}, status=404)

        def do_POST(self) -> None:  # noqa: N802 - http.server naming
            cls = type(self)
            body = self._body()
            if self.path == "/v1/l2/demote":
                cls.demote_calls += 1
                cls.demote_payload = body
                try:
                    target = self._whole_mib(body, "target_free_mib", 0)
                except ValueError as exc:
                    self._send({"error": {"message": str(exc)}}, status=400)
                    return
                if cls.demote_refusals > 0:
                    cls.demote_refusals -= 1
                    self._send(
                        {"error": {"message": "no bank came down"}, "state": cls.state},
                        status=503,
                    )
                    return
                want_all = bool(body.get("all"))
                if want_all:
                    banks = cls.banks_total
                else:
                    gap = max(0.0, float(target or 0) - cls.free_mib)
                    banks = int(gap // cls.bank_mib) + (1 if gap > 0 else 0)
                cls.banks_demoted = min(cls.banks_total, cls.banks_demoted + banks)
                cls.free_mib += cls.banks_demoted * cls.bank_mib
                cls.state = "demoted_l3" if want_all else "partial_l3"
                self._send(self._ledger())
            elif self.path == "/v1/l2/promote":
                cls.promote_calls += 1
                cls.promote_payload = body
                try:
                    self._whole_mib(body, "restore_mib", None)
                except ValueError as exc:
                    self._send({"error": {"message": str(exc)}}, status=400)
                    return
                if cls.promote_refusals > 0:
                    cls.promote_refusals -= 1
                    self._send({"error": "no free vram yet", "state": cls.state}, status=503)
                    return
                cls.banks_demoted = 0
                cls.free_mib = 2100.0
                cls.state = "active"
                self._send(self._ledger())
            elif self.path == "/v1/chat/completions":
                cls.chat_calls += 1
                cls.state_when_chat = cls.state
                self._send(
                    {
                        "model": "stub-llm",
                        "object": "chat.completion",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "1girl, moon, night"},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 6},
                    }
                )
            else:
                self._send({"error": "no such route"}, status=404)

    return StubLlmHandler


class L2LeaseHttpServerTests(unittest.TestCase):
    """Same lease, real sockets: the LLM answers *while* its banks sit in L3."""

    def setUp(self) -> None:
        self.handler = make_stub_handler()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self.handler)
        self.port = int(self.server.server_address[1])
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.port}"

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)

    def test_full_lease_over_a_socket(self) -> None:
        with llm_client.L2DemoteLease(
            self.base, mode="full", handle_signals=False
        ) as lease:
            self.assertEqual(self.handler.state, "demoted_l3")
            self.assertGreaterEqual(self.handler.free_mib, 8000.0)
            answer = llm_client.chat(self.base, "night scene", model="stub-llm")
            lease.note_chat_during(answer)
        record = lease.as_dict()
        self.assertTrue(bool(answer["ok"]), answer)
        self.assertEqual(answer["content"], "1girl, moon, night")
        # the proof that matters: inference was served from L1 + L3, never a 503
        self.assertEqual(self.handler.state_when_chat, "demoted_l3")
        self.assertEqual(int(self.handler.chat_calls), 1)
        self.assertTrue(bool(record["chat_during_ok"]), record)
        self.assertEqual(record["state_before"], "active")
        self.assertEqual(record["state_during"], "demoted_l3")
        self.assertEqual(record["state_after"], "active")
        self.assertGreaterEqual(float(record["free_after_demote_mib"]), 8000.0)
        self.assertGreaterEqual(int(record["banks_demoted"]), 1)
        self.assertEqual(int(self.handler.demote_calls), 1)
        self.assertEqual(int(self.handler.promote_calls), 1)
        self.assertTrue(bool(self.handler.demote_payload["all"]))
        self.assertEqual(self.handler.state, "active")
        self.assertEqual(self.handler.banks_demoted, 0)
        self.assertTrue(bool(record["ok"]), record)
        self.assertEqual(record["errors"], [])

    def test_partial_lease_keeps_the_hot_half_and_resolves_the_model(self) -> None:
        with llm_client.L2DemoteLease(
            self.base, mode="partial", handle_signals=False
        ) as lease:
            # no model named: ``chat`` has to find one through /v1/models first
            answer = lease.chat_during("night scene")
        record = lease.as_dict()
        self.assertTrue(bool(answer["ok"]), answer)
        self.assertEqual(answer["model"], "stub-llm")
        self.assertEqual(self.handler.state_when_chat, "partial_l3")
        self.assertEqual(record["state_during"], "partial_l3")
        self.assertEqual(record["target_free_mib"], 4000.0)
        self.assertGreaterEqual(float(record["free_after_demote_mib"]), 4000.0)
        self.assertLess(
            int(record["banks_demoted"]), int(self.handler.banks_total), "not the whole bank"
        )
        self.assertFalse(bool(self.handler.demote_payload["all"]))
        self.assertEqual(record["state_after"], "active")
        self.assertTrue(bool(record["ok"]), record)

    def test_demote_and_promote_are_idempotent(self) -> None:
        first = llm_client.l2_demote(self.base, target_free_mib=4000.0, all=True)
        self.assertTrue(bool(first["ok"]), first)
        state = self.handler.state
        banks = self.handler.banks_demoted
        second = llm_client.l2_demote(self.base, target_free_mib=4000.0, all=True)
        self.assertTrue(bool(second["ok"]), second)
        self.assertEqual(self.handler.state, state)
        self.assertEqual(int(self.handler.demote_calls), 2)
        self.assertEqual(llm_client.l2_status(self.base)["body"]["state"], state)
        up = llm_client.l2_promote(self.base, all=True)
        self.assertTrue(bool(up["ok"]), up)
        self.assertEqual(self.handler.state, "active")
        again = llm_client.l2_promote(self.base, all=True)
        self.assertTrue(bool(again["ok"]), again)
        self.assertEqual(self.handler.state, "active")
        self.assertEqual(int(self.handler.promote_calls), 2)

    def test_a_refused_promote_retries_and_the_lease_still_lands(self) -> None:
        self.handler.promote_refusals = 1
        with mock.patch.object(llm_client.time, "sleep"):
            with llm_client.L2DemoteLease(
                self.base, mode="partial", handle_signals=False
            ) as lease:
                pass
        record = lease.as_dict()
        self.assertEqual(int(record["promote_attempts"]), 2)
        self.assertEqual(int(self.handler.promote_calls), 2)
        self.assertEqual(record["state_after"], "active")
        self.assertEqual(record["errors"], [])
        self.assertTrue(bool(record["ok"]), record)

    def test_off_mode_touches_neither_tier_nor_chat(self) -> None:
        with llm_client.L2DemoteLease(self.base, mode="off", handle_signals=False) as lease:
            pass
        self.assertEqual(int(self.handler.demote_calls), 0)
        self.assertEqual(int(self.handler.promote_calls), 0)
        self.assertEqual(int(self.handler.chat_calls), 0)
        self.assertEqual(self.handler.state, "active")
        self.assertTrue(bool(lease.as_dict()["ok"]))

    def test_the_tier_takes_whole_mib_only_and_the_lease_sends_whole_mib(self) -> None:
        """Strict stub, real socket: ``4500.0`` is a 400, the lease ships ``4500``."""
        status, body = post_json(f"{self.base}/v1/l2/demote", {"target_free_mib": 4500.0})
        self.assertEqual(status, 400, body)
        self.assertIn("whole number", str(body))
        self.assertEqual(self.handler.state, "active")
        self.assertEqual(int(self.handler.banks_demoted), 0)

        with llm_client.L2DemoteLease(
            self.base, mode="partial", target_free_mib=4500.0, handle_signals=False
        ) as lease:
            answer = llm_client.chat(self.base, "night scene", model="stub-llm")
        record = lease.as_dict()
        sent = self.handler.demote_payload["target_free_mib"]
        self.assertEqual(sent, 4500)
        self.assertIsInstance(sent, int)
        self.assertNotIsInstance(sent, bool)
        self.assertGreaterEqual(float(record["free_after_demote_mib"]), 4500.0)
        # and the LLM answered while its own banks sat in L3
        self.assertEqual(self.handler.state_when_chat, "partial_l3")
        self.assertTrue(bool(answer["ok"]), answer)
        self.assertTrue(bool(record["ok"]), record)
        self.assertEqual(record["state_after"], "active")

    def test_a_refused_demote_over_a_socket_never_claims_the_lease(self) -> None:
        """The server's 503 ("no bank came down") must not read as a borrow."""
        self.handler.demote_refusals = 1
        lease = llm_client.L2DemoteLease(self.base, mode="partial", handle_signals=False)
        lease.acquire()
        record = lease.as_dict()
        self.assertFalse(bool(record["acquired"]), record)
        self.assertEqual(self.handler.state, "active")
        self.assertEqual(int(self.handler.banks_demoted), 0)
        lease.release()
        self.assertEqual(int(self.handler.promote_calls), 1)
        self.assertEqual(self.handler.state, "active")
        self.assertFalse(bool(lease.as_dict()["ok"]), lease.as_dict())


def healthy_lease_row(*, mode: str = "partial") -> Dict[str, Any]:
    return llm_client.L2LeaseRecord(
        mode=mode,
        requested=True,
        acquired=True,
        released=True,
        target_free_mib=4000.0 if mode == "partial" else 8000.0,
        state_before="active",
        state_during="partial_l3" if mode == "partial" else "demoted_l3",
        state_after="active",
        free_before_mib=2100.0,
        free_after_demote_mib=4500.0,
        free_after_promote_mib=2100.0,
        banks_demoted=14,
        demote_ms=18.5,
        promote_ms=41.2,
        promote_attempts=1,
        chat_during_ok=True,
    ).as_dict()


def healthy_schedule_row() -> Dict[str, Any]:
    """A window that streamed, dropped cleanly, and never touched L1."""
    row = dict(J2CoProcessorScheduler().block_schedule())
    row.update(
        {
            "block_streaming": True,
            "controllers": 1,
            "max_resident_blocks": 3,
            "peak_resident_bytes": 192 * MIB,
            "peak_resident_mib": 192.0,
            "window_bytes": 192 * MIB,
            "window_mib": 192.0,
            "promotes_to_l2": 9,
            "demotes_to_l3": 9,
            "swaps": 9,
            "passes": 3,
            "drop_mode": "l4_clean_drop",
            "clean_drops": 9,
            "l3_stash_moves": 0,
            "demand_loads": 9,
            "demand_load_bytes": 192 * MIB,
        }
    )
    return row


class _LeaseStub:
    def __init__(self, row: Dict[str, Any]) -> None:
        self._row = row

    def as_dict(self) -> Dict[str, Any]:
        return dict(self._row)


class _SchedulerStub:
    def __init__(self, row: Dict[str, Any]) -> None:
        self._row = row

    def block_schedule(self) -> Dict[str, Any]:
        return dict(self._row)


class _ControllerStub:
    def __init__(self, violations: List[str]) -> None:
        self._violations = violations

    def stats(self) -> Dict[str, Any]:
        return {"violations": list(self._violations)}


class TierFinalizeTests(unittest.TestCase):
    """The report is a contract: a claim it cannot back up becomes a problem."""

    def finalize(self, argv: List[str], *, lease_row: Optional[Dict[str, Any]] = None,
                 schedule: Optional[Dict[str, Any]] = None,
                 violations: Optional[List[str]] = None,
                 problems: Optional[List[str]] = None,
                 lease_extra: Optional[Dict[str, Any]] = None) -> Tuple[List[str], Dict[str, Any]]:
        report: Dict[str, Any] = {"ok": True, "problems": []}
        lease = None if lease_row is None else _LeaseStub(lease_row)
        scheduler = None if schedule is None else _SchedulerStub(schedule)
        controller = None if violations is None else _ControllerStub(violations)
        new = T.finalize(
            report, tier_args(argv), lease, scheduler, controller,
            problems=problems, lease_extra=lease_extra,
        )
        return list(new), report

    def test_a_a_honest_run_adds_nothing(self) -> None:
        new, report = self.finalize(
            ["--l2-demote", "partial", "--block-streaming", "--l4-clean-drop"],
            lease_row=healthy_lease_row(),
            schedule=healthy_schedule_row(),
            violations=[],
            lease_extra={"chat_during": {"ok": True, "state_when_sent": "partial_l3",
                                         "reply_chars": 21}},
        )
        self.assertEqual(new, [])
        self.assertTrue(bool(report["l2_lease"]["ok"]), report["l2_lease"])
        self.assertEqual(report["l2_lease"]["chat_during"]["state_when_sent"], "partial_l3")
        self.assertEqual(report["l2_lease"]["mode"], "partial")
        self.assertEqual(report["block_schedule"]["l1_intrusions"], 0)

    def test_b_a_lease_that_never_landed_is_a_problem(self) -> None:
        row = dict(healthy_lease_row(), acquired=False)
        new, _ = self.finalize(
            ["--l2-demote", "partial", "--block-streaming"],
            lease_row=row, schedule=healthy_schedule_row(), violations=[],
        )
        self.assertTrue(any("never acquired" in item for item in new), new)

    def test_c_a_lease_left_open_is_called_out(self) -> None:
        row = dict(healthy_lease_row(), released=False)
        new, _ = self.finalize(
            ["--l2-demote", "full", "--block-streaming"],
            lease_row=row, schedule=healthy_schedule_row(), violations=[],
        )
        self.assertTrue(any("never released" in item and "parked in L3" in item for item in new), new)

    def test_d_lease_errors_are_forwarded_verbatim(self) -> None:
        row = dict(healthy_lease_row(), errors=["promote failed after 3 attempts: busy"])
        new, _ = self.finalize(
            ["--l2-demote", "partial", "--block-streaming"],
            lease_row=row, schedule=healthy_schedule_row(), violations=[],
        )
        self.assertIn("l2_lease: promote failed after 3 attempts: busy", new)

    def test_e_no_chat_turn_while_demoted_means_an_unproven_claim(self) -> None:
        row = dict(healthy_lease_row(), chat_during_ok=None)
        new, _ = self.finalize(
            ["--l2-demote", "partial", "--block-streaming"],
            lease_row=row, schedule=healthy_schedule_row(), violations=[],
        )
        self.assertTrue(any("no-stop proof is incomplete" in item for item in new), new)

    def test_f_a_window_that_is_not_running_is_detected(self) -> None:
        schedule = dict(healthy_schedule_row(), block_streaming=False)
        new, _ = self.finalize(
            ["--block-streaming"], schedule=schedule, violations=[]
        )
        self.assertTrue(any("no window is active" in item for item in new), new)

    def test_g_an_l1_intrusion_breaks_the_hard_invariant(self) -> None:
        schedule = dict(healthy_schedule_row(), l1_intrusions=2)
        new, _ = self.finalize(["--block-streaming"], schedule=schedule, violations=[])
        self.assertTrue(any("2 rendering" in item and "reached L1" in item for item in new), new)

    def test_h_controller_violations_are_forwarded(self) -> None:
        new, _ = self.finalize(
            ["--block-streaming"], schedule=healthy_schedule_row(),
            violations=["window overflow at pass 4"],
        )
        self.assertEqual(new, ["block_schedule: window overflow at pass 4"])

    def test_i_a_clean_drop_that_wrote_bytes_is_a_lie(self) -> None:
        for field, value, needle in (
            ("drop_mode", "l3_stash", "not running in clean-drop mode"),
            ("l4_disk_write_bytes", 4096, "wrote 4096 bytes"),
            ("l4_spill_file_writes", 1, "spill-file"),
            ("l4_invariants_ok", False, "page table reports broken"),
            ("clean_drops", 0, "not one block was dropped"),
        ):
            with self.subTest(field=field):
                schedule = dict(healthy_schedule_row())
                schedule[field] = value
                new, _ = self.finalize(
                    ["--block-streaming", "--l4-clean-drop"],
                    schedule=schedule, violations=[],
                )
                self.assertTrue(any(needle in item for item in new), (field, new))
                # the same row is fine while clean drop was never asked for
                quiet, _ = self.finalize(["--block-streaming"], schedule=schedule, violations=[])
                self.assertEqual(quiet, [])

    def test_j_off_mode_reports_without_complaining(self) -> None:
        new, report = self.finalize([], schedule=None, violations=None)
        self.assertEqual(new, [])
        self.assertFalse(bool(report["l2_lease"]["requested"]))
        self.assertTrue(bool(report["l2_lease"]["released"]))
        self.assertTrue(bool(report["l2_lease"]["ok"]))
        self.assertFalse(bool(report["block_schedule"]["block_streaming"]))
        self.assertEqual(int(report["block_schedule"]["l1_intrusions"]), 0)

    def test_k_only_new_problems_come_back(self) -> None:
        carried = ["audit: something already noticed"]
        schedule = dict(healthy_schedule_row(), l1_intrusions=1)
        known = list(carried)
        new, _ = self.finalize(
            ["--block-streaming"], schedule=schedule, violations=[], problems=carried
        )
        self.assertEqual(len(new), 1, new)
        self.assertNotIn(new[0], known)
        # the caller's list is the sink: the earlier finding stays in it, and
        # only the fresh problem comes back as new
        self.assertEqual(carried[: len(known)], known)
        self.assertEqual(carried[len(known) :], new)


class PipelineTierReportTests(unittest.TestCase):
    """The whole dry run, with the lease and the window switched on."""

    @classmethod
    def setUpClass(cls) -> None:
        answers = healthy_answers(demote_state="demoted_l3", free_mib=8400.0)
        cls.transport = ScriptedTransport(answers)
        cls.chat_stub = {
            "ok": True,
            "content": "1girl, moon, night",
            "status": 200,
            "error": None,
            "model": "stub-llm",
            "elapsed_ms": 3.0,
            "base_url": BASE,
            "finish_reason": "stop",
            "usage": None,
            "request": {},
        }
        args = rw.build_parser().parse_args(
            [
                "--dry-run",
                "--l2-demote",
                "full",
                "--l4-clean-drop",
                "--block-streaming",
                "--llm-url",
                BASE,
            ]
        )
        # the transport is a test seam, not a CLI flag
        args.tier_transport = cls.transport
        cls.before = sorted(Path(tempfile.gettempdir()).glob("xmoe_*"))
        with mock.patch.object(llm_client, "chat", return_value=dict(cls.chat_stub)) as talked:
            cls.talked = talked
            cls.report, cls.code = rw.run(args)
        cls.after = sorted(Path(tempfile.gettempdir()).glob("xmoe_*"))

    def test_the_pipeline_still_passes_with_the_tier_flags_on(self) -> None:
        self.assertEqual(self.code, rw.EXIT_OK)
        self.assertTrue(bool(self.report["ok"]), msg=str(self.report.get("problems")))
        self.assertEqual(self.report["problems"], [])
        self.assertEqual(
            [row["stage"] for row in self.report["stages"]],
            ["audit", "zero", "rw", "save", "reload", "regression"],
        )

    def test_the_lease_section_records_the_whole_sequence(self) -> None:
        lease = self.report["l2_lease"]
        self.assertTrue(bool(lease["requested"]), lease)
        self.assertEqual(lease["mode"], "full")
        self.assertEqual(lease["mode_requested"], "full")
        self.assertEqual(float(lease["target_free_mib"]), 8000.0)
        self.assertTrue(bool(lease["acquired"]), lease)
        self.assertTrue(bool(lease["released"]), lease)
        self.assertEqual(lease["errors"], [])
        self.assertEqual(lease["state_before"], "active")
        self.assertEqual(lease["state_during"], "demoted_l3")
        self.assertEqual(lease["state_after"], "active")
        self.assertGreaterEqual(float(lease["free_after_demote_mib"]), 8000.0)
        self.assertGreaterEqual(int(lease["banks_demoted"]), 1)
        self.assertTrue(bool(lease["chat_during_ok"]), lease)
        self.assertTrue(bool(lease["chat_during"]["ok"]), lease)
        self.assertEqual(lease["chat_during"]["state_when_sent"], "demoted_l3")
        self.assertEqual(self.transport.payload_for("/v1/l2/demote")["all"], True)
        self.assertEqual(self.transport.payload_for("/v1/l2/promote")["all"], True)
        self.assertEqual(
            self.transport.routes, ["/v1/l2/status", "/v1/l2/demote", "/v1/l2/promote"]
        )
        self.assertEqual(int(self.talked.call_count), 1)

    def test_the_block_schedule_reports_a_clean_window(self) -> None:
        schedule = self.report["block_schedule"]
        self.assertTrue(bool(schedule["block_streaming"]), schedule)
        self.assertGreaterEqual(int(schedule["controllers"]), 1)
        self.assertTrue(bool(schedule["within_window"]), schedule)
        self.assertEqual(int(schedule["l1_intrusions"]), 0, schedule)
        self.assertEqual(schedule["drop_mode"], "l4_clean_drop", schedule)
        self.assertEqual(int(schedule["l4_disk_write_bytes"]), 0, schedule)
        self.assertEqual(int(schedule["l4_spill_file_writes"]), 0, schedule)
        self.assertTrue(bool(schedule["l4_invariants_ok"]), schedule)
        self.assertGreater(int(schedule["clean_drops"]), 0, schedule)
        self.assertGreater(int(schedule["demand_loads"]), 0, schedule)
        # every rendering block in the fixture is described by the index, so a
        # passed block may always be dropped -- nothing gets parked in L3
        self.assertEqual(int(schedule["l3_stash_moves"]), 0, schedule)
        # a re-read can only follow a drop, never precede one; the tail of each
        # pass leaves dropped blocks that no later step fires again
        self.assertGreaterEqual(
            int(schedule["clean_drops"]), int(schedule["demand_loads"]), schedule
        )
        # the window governs the steady state (``within_window`` above), while
        # the admit-before-retire transient rides over it by about one block --
        # ``inference_peak_bytes`` is the figure the real card has to hold
        self.assertEqual(schedule["violations"], [], schedule)
        self.assertLessEqual(
            int(schedule["window_bytes"]), int(schedule["inference_peak_bytes"])
        )
        self.assertLess(
            int(schedule["inference_peak_bytes"]), int(schedule["window_bytes"]) * 2
        )
        self.assertLessEqual(
            int(schedule["inference_peak_bytes"]),
            int(schedule["peak_resident_bytes"]),
        )
        self.assertLess(
            int(schedule["peak_resident_bytes"]), int(schedule["window_bytes"]) * 4
        )
        runs = self.report["block_residency_runs"]
        self.assertGreaterEqual(len(runs), 1)
        self.assertTrue(all(row["drop_mode"] == "l4_clean_drop" for row in runs), runs)
        self.assertTrue(all(int(row["n_refs"]) > 0 for row in runs), runs)

    def test_no_temporary_directory_survives_the_run(self) -> None:
        self.assertEqual(self.after, self.before)
