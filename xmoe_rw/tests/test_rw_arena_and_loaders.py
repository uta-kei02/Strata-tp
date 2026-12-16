"""Offline checks for the RW arena plus the SSD random-access slice loaders.

Everything here runs on CPU against synthetic checkpoints written into a
throwaway temp directory, so no real model file and no GPU is ever touched.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from xmoe_rw.loaders.gguf_slice import (
    GgufSlicer,
    read_header,
    resolve_shards,
    write_gguf,
)
from xmoe_rw.loaders.safetensors_slice import (
    SafetensorsSlicer,
    expert_axis,
    read_safetensors_header,
    write_safetensors,
)
from xmoe_rw.loaders.sdxl_core import (
    SdxlCoreSlot,
    classify_component,
    inspect_sdxl_checkpoint,
)
from xmoe_rw.rw_arena import (
    TIER_J2,
    TIER_J3,
    TIER_JFL,
    ArenaError,
    BudgetExceededError,
    CapacityError,
    SlotNotCommittedError,
    SlotResidentError,
    SlotUnknownError,
    StaleGenerationError,
    ByteArrayBackend,
    RwArena,
    TieredArena,
)
from xmoe_rw.slot_abi import SlotKind, SourceFamily

KIB = 1024


def _fill(nbytes: int, seed: int = 0) -> bytes:
    return bytes((seed + index) & 0xFF for index in range(nbytes))


# --------------------------------------------------------------------------- #
# RwArena: random-access rewrite of resident slots
# --------------------------------------------------------------------------- #
class RwArenaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.arena = RwArena(256 * KIB)
        self.arena.alloc_slot("bridge", 8 * KIB, kind="bridge", family="qwen")
        self.payload = _fill(8 * KIB, 1)

    def tearDown(self) -> None:
        self.arena.close()

    def test_unknown_slot_is_rejected(self) -> None:
        with self.assertRaises(SlotUnknownError):
            self.arena.slot("nope")
        with self.assertRaises(SlotNotCommittedError):
            self.arena.read_slot("bridge")

    def test_write_then_read_roundtrip_bumps_generation(self) -> None:
        gen = self.arena.write_slot("bridge", self.payload)
        self.assertEqual(gen, 1)
        self.assertEqual(self.arena.read_slot("bridge"), self.payload)
        self.assertEqual(self.arena.read_committed("bridge"), (self.payload, 1))
        self.assertEqual(self.arena.slot("bridge").generation, 1)
        self.assertEqual(self.arena.resident_slots(), ["bridge"])

    def test_random_access_patch_leaves_other_bytes_intact(self) -> None:
        self.arena.write_slot("bridge", self.payload)
        gen = self.arena.patch_weights("bridge", 1024, b"\xEE" * 256)
        self.assertEqual(gen, 2)
        data = self.arena.read_slot("bridge")
        self.assertEqual(data[:1024], self.payload[:1024])
        self.assertEqual(data[1024:1280], b"\xEE" * 256)
        self.assertEqual(data[1280:], self.payload[1280:])

    def test_generation_guard_rejects_stale_writers(self) -> None:
        self.arena.write_slot("bridge", self.payload, expect_gen=0)
        with self.assertRaises(StaleGenerationError):
            self.arena.write_slot("bridge", self.payload, expect_gen=0)
        with self.assertRaises(StaleGenerationError):
            self.arena.patch_weights("bridge", 0, b"\x00" * 8, expect_gen=4)
        self.assertEqual(self.arena.slot("bridge").generation, 1)

    def test_staged_writes_stay_invisible_until_the_commit_boundary(self) -> None:
        self.arena.write_slot("bridge", self.payload)
        staged = _fill(8 * KIB, 9)
        gen = self.arena.write_slot("bridge", staged, commit=False)
        self.assertEqual(gen, 1, "generation must not move before the commit")
        self.assertEqual(self.arena.read_slot("bridge"), self.payload)
        self.assertEqual(self.arena.read_staged("bridge"), staged)
        self.assertEqual(self.arena.commit("bridge"), 2)
        self.assertEqual(self.arena.read_slot("bridge"), staged)

    def test_abort_rolls_back_staged_bytes(self) -> None:
        self.arena.write_slot("bridge", self.payload)
        self.arena.patch_weights("bridge", 64, b"\x11" * 32, commit=False)
        self.arena.abort("bridge")
        self.assertIsNone(self.arena.read_staged("bridge"))
        self.assertEqual(self.arena.read_slot("bridge"), self.payload)
        self.assertEqual(self.arena.slot("bridge").generation, 1)

    def test_commit_all_is_a_boundary_commit_across_slots(self) -> None:
        self.arena.alloc_slot("expert", 4 * KIB, kind="moe_expert", family="gpt_oss")
        self.arena.write_slot("bridge", self.payload, commit=False)
        self.arena.write_slot("expert", _fill(4 * KIB, 5), commit=False)
        gens = self.arena.commit_all()
        self.assertEqual(gens, {"bridge": 1, "expert": 1})
        self.assertEqual(self.arena.read_slot("expert"), _fill(4 * KIB, 5))

    def test_capacity_limits(self) -> None:
        with self.assertRaises(CapacityError):
            self.arena.write_slot("bridge", b"\x00" * (9 * KIB))
        self.arena.write_slot("bridge", self.payload)
        with self.assertRaises(CapacityError):
            self.arena.patch_weights("bridge", 8 * KIB - 4, b"\x00" * 8)

    def test_write_budget_rejects_then_recovers_on_the_next_window(self) -> None:
        arena = RwArena(256 * KIB, write_budget_bytes=10 * KIB)
        arena.alloc_slot("w", 8 * KIB)
        arena.write_slot("w", _fill(6 * KIB, 2))
        with self.assertRaises(BudgetExceededError):
            arena.write_slot("w", _fill(6 * KIB, 3))
        snap = arena.stats()["budget"]
        self.assertEqual(snap["window_bytes"], 10 * KIB)
        self.assertEqual(snap["used_bytes"], 6 * KIB)
        self.assertGreaterEqual(snap["rejected_count"], 1)
        arena.next_write_window()
        self.assertEqual(arena.write_slot("w", _fill(6 * KIB, 3)), 2)
        self.assertEqual(arena.stats()["budget"]["window_count"], 2)

    def test_evict_frees_the_block_and_reallocation_works(self) -> None:
        self.arena.write_slot("bridge", self.payload)
        self.assertEqual(self.arena.free_bytes(), self.arena.capacity_bytes - 8 * KIB)
        self.arena.evict_slot("bridge", reason="demoted")
        self.assertEqual(self.arena.free_bytes(), self.arena.capacity_bytes)
        self.assertEqual(self.arena.resident_slots(), [])
        rec = self.arena.slot("bridge")
        self.assertEqual((rec.offset, rec.capacity_bytes), (-1, 0))
        self.arena.alloc_slot("bridge", 8 * KIB)
        # generations never rewind across a re-allocation, so a reader holding an
        # old generation cannot be fooled by a recycled slot
        self.assertEqual(self.arena.write_slot("bridge", self.payload), 2)
        self.assertEqual(self.arena.read_slot("bridge"), self.payload)

    def test_double_allocation_of_a_resident_slot_is_rejected(self) -> None:
        self.arena.write_slot("bridge", self.payload)
        with self.assertRaises(SlotResidentError):
            self.arena.alloc_slot("bridge", 4 * KIB)

    def test_buddy_layout_never_fragments(self) -> None:
        ids = [f"s{index}" for index in range(6)]
        for slot_id in ids:
            self.arena.alloc_slot(slot_id, 16 * KIB)
            self.arena.write_slot(slot_id, _fill(16 * KIB, 7))
        for slot_id in ids[::2]:
            self.arena.evict_slot(slot_id)
        self.assertEqual(self.arena.external_fragmentation(), 0.0)
        self.arena.assert_no_fragmentation()

    def test_buddy_blocks_stay_inside_the_arena_and_never_overlap(self) -> None:
        spans: list[tuple[int, int]] = []
        base_free = self.arena.free_bytes()
        for index in range(8):
            slot_id = f"b{index}"
            size = (2 if index % 2 else 4) * KIB
            rec = self.arena.alloc_slot(slot_id, size)
            self.assertGreaterEqual(rec.offset, 0)
            self.assertLessEqual(rec.offset + rec.capacity_bytes, self.arena.capacity_bytes)
            self.assertGreaterEqual(rec.capacity_bytes, size)
            spans.append((rec.offset, rec.capacity_bytes))
        ordered = sorted(spans)
        for (_, high), (nxt_off, _) in zip(ordered, ordered[1:]):
            self.assertLessEqual(high, nxt_off)
        used = sum(size for _, size in spans)
        self.assertEqual(self.arena.free_bytes(), base_free - used)
        for index in range(8):
            self.arena.evict_slot(f"b{index}")
        self.assertEqual(self.arena.free_bytes(), base_free)

    def test_torch_backend_roundtrip_on_cpu(self) -> None:
        try:
            from xmoe_rw.rw_arena import TorchTensorBackend
        except Exception as exc:  # pragma: no cover - torch always present here
            self.skipTest(f"torch backend unavailable: {exc}")
        backend = TorchTensorBackend(64 * KIB, device="cpu")
        arena = RwArena(64 * KIB, backend=backend)
        arena.alloc_slot("t", 8 * KIB)
        arena.write_slot("t", _fill(8 * KIB, 11))
        arena.patch_weights("t", 512, b"\x77" * 128)
        data = arena.read_slot("t")
        self.assertEqual(len(data), 8 * KIB)
        self.assertEqual(data[512:640], b"\x77" * 128)
        self.assertEqual(data[:512], _fill(512, 11))
        arena.close()

    def test_bytearray_backend_is_the_default_and_size_checked(self) -> None:
        self.assertIsInstance(self.arena.backend, ByteArrayBackend)
        small = ByteArrayBackend(4 * KIB)
        with self.assertRaises(ValueError):
            RwArena(64 * KIB, backend=small)


# --------------------------------------------------------------------------- #
# TieredArena: J3 (host RAM) <-> J2 (RW-VRAM) <-> JFL (SSD)
# --------------------------------------------------------------------------- #
class TieredArenaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tiered = TieredArena(
            256 * KIB,
            128 * KIB,
            j3_write_budget_bytes=None,
            j2_write_budget_bytes=8 * KIB,
        )
        self.payload = _fill(8 * KIB, 3)

    def test_admit_promote_demote_keeps_the_slot_id_stable(self) -> None:
        gen = self.tiered.admit_j3("guest0", self.payload, kind="moe_expert", family="gpt_oss")
        self.assertEqual(self.tiered.location("guest0"), TIER_J3)
        self.assertEqual(self.tiered.read("guest0"), self.payload)
        self.assertEqual(gen, 1)

        gen2 = self.tiered.promote_to_j2("guest0")
        self.assertEqual(self.tiered.location("guest0"), TIER_J2)
        self.assertEqual(self.tiered.read("guest0"), self.payload)
        self.assertGreaterEqual(gen2, 1)
        self.assertEqual(self.tiered.ram.resident_slots(), [], "J3 must be released")
        self.assertEqual(self.tiered.vram.resident_slots(), ["guest0"])

        self.tiered.demote_to_j3("guest0")
        self.assertEqual(self.tiered.location("guest0"), TIER_J3)
        self.assertEqual(self.tiered.vram.resident_slots(), [])
        self.assertEqual(self.tiered.read("guest0"), self.payload)

    def test_promote_requires_a_j3_resident_copy(self) -> None:
        with self.assertRaises(ArenaError):
            self.tiered.promote_to_j2("ghost")

    def test_evict_to_jfl_drops_the_resident_copy(self) -> None:
        self.tiered.admit_j3("guest1", self.payload)
        self.tiered.promote_to_j2("guest1")
        self.tiered.evict_to_jfl("guest1")
        self.assertEqual(self.tiered.location("guest1"), TIER_JFL)
        self.assertEqual(self.tiered.generation("guest1"), -1)
        with self.assertRaises(SlotNotCommittedError):
            self.tiered.read("guest1")
        with self.assertRaises(SlotNotCommittedError):
            self.tiered.patch("guest1", 0, b"\x00" * 8)

    def test_j2_write_budget_is_independent_from_j3_traffic(self) -> None:
        self.tiered.admit_j3("guest2", self.payload)
        self.tiered.patch("guest2", 0, b"\x01" * 4 * KIB)
        self.tiered.promote_to_j2("guest2")
        self.assertEqual(self.tiered.vram.stats()["budget"]["used_bytes"], 8 * KIB)
        with self.assertRaises(BudgetExceededError):
            self.tiered.patch("guest2", 0, b"\x02" * 512)
        self.tiered.vram.next_write_window()
        self.assertGreaterEqual(self.tiered.patch("guest2", 0, b"\x02" * 512), 1)
        self.assertEqual(self.tiered.read("guest2", 0, 512), b"\x02" * 512)

    def test_generation_tracks_each_commit(self) -> None:
        self.tiered.admit_j3("guest3", self.payload)
        self.assertEqual(self.tiered.generation("guest3"), 1)
        self.tiered.patch("guest3", 0, b"\x09" * 16)
        self.assertEqual(self.tiered.generation("guest3"), 2)
        with self.assertRaises(StaleGenerationError):
            self.tiered.patch("guest3", 0, b"\x09" * 16, expect_gen=1)

    def test_stats_report_residency(self) -> None:
        self.tiered.admit_j3("guest4", self.payload)
        stats = self.tiered.stats()
        self.assertEqual(stats["residency"], {"guest4": TIER_J3})
        self.assertIn("j2", stats)
        self.assertIn("j3", stats)


# --------------------------------------------------------------------------- #
# GGUF random-access slicing
# --------------------------------------------------------------------------- #
class GgufSliceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_gguf_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.path = cls.tmp / "synthetic-moe-Q4.gguf"
        tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []
        cls.expected: dict[str, bytes] = {}
        for expert in range(3):
            for proj in ("gate", "up", "down"):
                name = f"blk.0.ffn.{expert}.{proj}.weight"
                blob = _fill(64, 17 + expert * 10 + "gud".index(proj[0]))
                tensors.append((name, (4, 8), 1, blob))
                cls.expected[name] = blob
        packed = _fill(192, 40)
        tensors.append(("blk.1.ffn_gate_exps.weight", (4, 8, 3), 1, packed))
        cls.packed = packed
        emb = _fill(64, 77)
        tensors.append(("token_embd.weight", (4, 8), 1, emb))
        write_gguf(
            cls.path,
            {
                "general.architecture": "qwen2moe",
                "general.name": "xmoe synthetic",
                "qwen2moe.block_count": 2,
                "qwen2moe.expert_count": 3,
            },
            tensors,
        )

    def test_header_index_only(self) -> None:
        header = read_header(self.path)
        self.assertEqual(header.version, 3)
        self.assertEqual(header.n_tensors, 11)
        self.assertEqual(header.architecture()["architecture"], "qwen2moe")
        self.assertEqual(header.architecture()["facts"].get("expert_count"), 3)
        total, exact = header.weights_bytes()
        self.assertTrue(exact)
        self.assertEqual(total, 9 * 64 + 192 + 64)
        self.assertEqual(len(header.by_prefix("blk.1.")), 1)

    def test_slicer_uses_the_declared_expert_count(self) -> None:
        with GgufSlicer(self.path) as slicer:
            self.assertEqual(slicer.n_experts, 3)
            stats = slicer.stats()
            self.assertEqual(stats["n_experts"], 3)
            self.assertEqual(stats["ffn_families"].get("qwen"), 10)
            self.assertEqual(resolve_shards(self.path), [self.path])

    def test_per_expert_named_tensors_are_read_directly(self) -> None:
        with GgufSlicer(self.path) as slicer:
            plan = slicer.expert_plan(0, 2)
            self.assertEqual(plan["n_ranges"], 3)
            self.assertEqual(plan["bytes"], 192)
            self.assertEqual(plan["family"], "qwen")
            self.assertEqual({item["proj"] for item in plan["ranges"]}, {"gate", "up", "down"})
            blobs = slicer.read_expert(0, 2)
            self.assertEqual(len(blobs), 3)
            self.assertEqual(sum(len(v) for v in blobs.values()), 192)
            names = {
                f"blk.0.ffn.2.{item['proj']}.weight": item
                for item in plan["ranges"]
            }
            for name, item in names.items():
                key = f"{item['proj']}@{item['offset']}+{item['length']}"
                self.assertEqual(blobs[key], self.expected[name])

    def test_packed_tensor_reads_only_one_expert_rows(self) -> None:
        with GgufSlicer(self.path) as slicer:
            plan = slicer.expert_plan(1, 1, projs=("gate",))
            self.assertEqual(plan["n_ranges"], 1)
            self.assertEqual(plan["bytes"], 64)
            item = plan["ranges"][0]
            self.assertEqual(item["name"], "blk.1.ffn_gate_exps.weight")
            blob = slicer.read_range(item)
            self.assertEqual(len(blob), 64)
            self.assertEqual(
                blob,
                self.packed[64:128],
                "the middle expert row must be served, not the whole tensor",
            )
        # a brand new slicer proves the SSD only ever served 64 bytes
        with GgufSlicer(self.path) as probe:
            plan = probe.expert_plan(1, 1, projs=("gate",))
            probe.read_range(plan["ranges"][0])
            self.assertEqual(probe.stats()["bytes_read"], 64)
            self.assertEqual(probe.stats()["reads"], 1)

    def test_non_ffn_tensors_are_not_part_of_the_plan(self) -> None:
        with GgufSlicer(self.path) as slicer:
            self.assertEqual(slicer.ffn_tensors(0, 0, projs=("gate",))[0].name,
                             "blk.0.ffn.0.gate.weight")
            header = slicer.header
            self.assertIsNotNone(header.tensor("token_embd.weight"))


# --------------------------------------------------------------------------- #
# safetensors random-access slicing
# --------------------------------------------------------------------------- #
class SafetensorsSliceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_st_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.path = cls.tmp / "synthetic-guest.safetensors"
        rows: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        for proj in ("gate_proj", "up_proj", "down_proj"):
            rows[f"model.layers.0.mlp.{proj}.weight"] = ("F32", (4, 8), _fill(128, ord(proj[0])))
        rows["model.layers.0.attn.q_proj.weight"] = ("F32", (4, 8), _fill(128, 200))
        rows["model.layers.1.mlp.experts.gate_up_proj"] = ("F32", (3, 4, 8), _fill(384, 30))
        cls.packed = rows["model.layers.1.mlp.experts.gate_up_proj"][2]
        for expert in range(2):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                name = f"model.layers.2.mlp.experts.{expert}.{proj}.weight"
                rows[name] = ("F32", (4, 8), _fill(128, expert * 7 + ord(proj[0])))
        write_safetensors(cls.path, rows, metadata={"format": "pt"})
        cls.rows = rows

    def test_header_summary(self) -> None:
        header = read_safetensors_header(self.path)
        self.assertEqual(header.n_tensors, 11)
        self.assertEqual(header.metadata.get("format"), "pt")
        self.assertEqual(header.dtype_summary()["F32"]["count"], 11)
        self.assertEqual(header.total_payload_bytes(), 10 * 128 + 384)

    def test_ffn_only_index_skips_attention(self) -> None:
        with SafetensorsSlicer(self.path) as slicer:
            ffn = slicer.names(ffn_only=True)
            self.assertEqual(len(ffn), 10)
            self.assertNotIn("model.layers.0.attn.q_proj.weight", ffn)
            self.assertIn("model.layers.1.mlp.experts.gate_up_proj", ffn)
            self.assertEqual(len(slicer.names()), 11)
            self.assertIn("model.layers.0.attn.q_proj.weight", slicer.names())

    def test_dense_ffn_plan_fetches_exactly_three_projections(self) -> None:
        with SafetensorsSlicer(self.path) as slicer:
            plan = slicer.ffn_plan(0)
            self.assertEqual(plan["n_tensors"], 3)
            self.assertEqual(plan["bytes"], 384)
            self.assertFalse(plan["contiguous"])
            self.assertEqual({item["proj"] for item in plan["ranges"]}, {"gate", "up", "down"})
            blobs = slicer.read_ffn(0)
            self.assertEqual(len(blobs), 3)
            for item in plan["ranges"]:
                key = f"{item['proj']}@{item['offset']}+{item['length']}"
                name = item["name"]
                self.assertEqual(blobs[key], self.rows[name][2])
            self.assertEqual(slicer.n_experts(0), 0)

    def test_packed_gpt_oss_expert_row_is_partial(self) -> None:
        with SafetensorsSlicer(self.path) as slicer:
            entry = slicer.tensor("model.layers.1.mlp.experts.gate_up_proj")
            self.assertEqual(entry.length, 384)
            self.assertEqual(expert_axis(entry), 0)
            plan = slicer.ffn_plan(1, 2, projs=("gate_up",))
            self.assertEqual(len(plan["ranges"]), 1)
            self.assertEqual(plan["bytes"], 128)
            item = plan["ranges"][0]
            blob = slicer.read_range(item["offset"], item["length"])
            self.assertEqual(blob, self.packed[256:384])
            self.assertEqual(
                slicer.read_ffn(1, 2, projs=("gate_up",)),
                {f"gate_up@{item['offset']}+128": blob},
            )

    def test_hf_per_expert_layer(self) -> None:
        with SafetensorsSlicer(self.path) as slicer:
            self.assertEqual(slicer.n_experts(2), 2)
            plan = slicer.ffn_plan(2, 1)
            self.assertEqual(plan["n_tensors"], 3)
            self.assertEqual(plan["bytes"], 384)
            for item in plan["ranges"]:
                self.assertEqual(item["expert"], 1)
                self.assertTrue(item["name"].startswith("model.layers.2.mlp.experts.1."))

    def test_io_counters_report_random_access_volume(self) -> None:
        with SafetensorsSlicer(self.path) as slicer:
            slicer.read_tensor("model.layers.0.mlp.gate_proj.weight")
            io = slicer.stats()["io"]
            self.assertEqual(io["range_reads"], 1)
            self.assertEqual(io["range_bytes"], 128)


# --------------------------------------------------------------------------- #
# SDXL core: CLIP keys must be excluded 100 %
# --------------------------------------------------------------------------- #
class SdxlCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_sdxl_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.path = cls.tmp / "synthetic-illustrious.safetensors"
        rows: dict[str, tuple[str, tuple[int, ...], bytes]] = {
            "model.diffusion_model.input_blocks.0.0.conv.weight": ("F32", (2, 2), _fill(16, 1)),
            "model.diffusion_model.output_blocks.3.0.norm.bias": ("F16", (4,), _fill(8, 2)),
            "first_stage_model.encoder.down.0.conv.weight": ("F16", (2, 2), _fill(8, 3)),
            "vae.decoder.mid.attn_1.q.weight": ("F32", (2, 2), _fill(16, 4)),
            "conditioner.embedders.0.transformer.text_model.embeddings.position_ids": (
                "F32",
                (4,),
                _fill(16, 5),
            ),
            "conditioner.embedders.1.model.visual.patch_embed.proj.weight": (
                "F32",
                (2, 2),
                _fill(16, 6),
            ),
            "conditioner.embedders.1.model.text_projection": ("F16", (4,), _fill(8, 7)),
            "measure.gamma": ("F32", (2,), _fill(8, 8)),
        }
        write_safetensors(cls.path, rows, metadata={"format": "pt"})
        cls.rows = rows

    def test_component_classification(self) -> None:
        self.assertEqual(classify_component("model.diffusion_model.x"), "unet")
        self.assertEqual(classify_component("diffusion_model.x"), "unet")
        self.assertEqual(classify_component("first_stage_model.x"), "vae")
        self.assertEqual(classify_component("vae.x"), "vae")
        self.assertEqual(classify_component("conditioner.embedders.0.transformer.x"), "clip_l")
        self.assertEqual(classify_component("conditioner.embedders.1.model.x"), "clip_open_clip")
        self.assertEqual(classify_component("cond_stage_model.transformer.x"), "clip_open_clip")
        self.assertEqual(classify_component("text_encoder.encoder.x"), "clip_l")
        self.assertEqual(classify_component("measure.gamma"), "other")
        self.assertEqual(classify_component("something.clip_helper"), "clip_open_clip")

    def test_inspection_counts_and_clip_exclusion(self) -> None:
        report = inspect_sdxl_checkpoint(self.path, budget_gib=9.0)
        counts = {name: row["tensors"] for name, row in report["components"].items()}
        self.assertEqual(counts, {"unet": 2, "vae": 2, "clip_l": 1, "clip_open_clip": 2, "other": 1})
        self.assertEqual(report["n_tensors"], 8)
        self.assertGreater(report["clip_excluded_bytes"], 0)
        core = report["components"]["unet"]["bytes"] + report["components"]["vae"]["bytes"]
        self.assertEqual(report["core_weights_bytes"], core)
        # F32 weights shrink to fp16, F16 ones stay as-is
        self.assertEqual(core, 48)
        # F32 weights cast down to fp16, F16 ones stay as-is
        self.assertEqual(report["core_fp16_bytes"], 32)
        self.assertEqual(report["payload_bytes"], 96)
        for key in ("pixels", "resident_weights_gib", "unet_activation_gib", "vae_activation_gib",
                    "context_overhead_gib", "peak_gib", "budget_gib", "headroom_gib",
                    "fits_budget"):
            self.assertIn(key, report["vram_estimate"])
        self.assertTrue(report["vram_estimate"]["fits_budget"])

    def test_slot_index_refuses_clip(self) -> None:
        with SdxlCoreSlot(self.path, budget_gib=9.0) as slot:
            core = slot.core_names()
            clip = slot.clip_names()
            self.assertEqual(len(core), 4)
            self.assertEqual(len(clip), 3)
            self.assertFalse(set(core) & set(clip))
            meta = slot.metadata
            self.assertIs(meta.source_family, SourceFamily.SDXL_CORE)
            self.assertIs(meta.slot_kind, SlotKind.ITERATIVE_GEN)
            self.assertEqual(meta.hidden_dim, 2048)
            self.assertEqual(meta.extra["n_clip_tensors"], 3)
            self.assertEqual(meta.extra["n_unet_tensors"], 2)
            self.assertGreater(slot.estimate_vram_bytes(), 0)

            default = slot.load_slice()
            self.assertEqual(default["clip_refused"], [])
            self.assertEqual(default["loaded"], 4)
            self.assertEqual(default["requested"], 4)

            mixed = slot.load_slice(core + clip)
            self.assertEqual(sorted(mixed["clip_refused"]), clip)
            self.assertEqual(mixed["loaded"], 4)
            self.assertEqual(len(mixed["payload"]), 4)

            limited = slot.load_slice(limit=2)
            self.assertEqual(limited["loaded"], 2)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
