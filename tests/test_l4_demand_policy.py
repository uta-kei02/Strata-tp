"""L4 (JFL / SSD) as a read-only page table over the original checkpoints.

Falling out of L2 must cost nothing and firing must be the same read path for
the base vessel's own experts and for a foreign part named by an associative
hit.  Every case here is CPU-only and runs against containers this repo wrote
itself, so the byte ranges are proven against real bytes rather than a stub.

Covered:

* source refs built from a parsed ``.safetensors`` index and from a parsed GGUF
  tensor table address the exact payload bytes of the original file;
* a clean drop writes 0 bytes, releases exactly the bytes a caller says it
  freed, and the same bytes come back from the source on the next fire;
* clean drop is refused for RW (dirty) blocks, for blocks with no provenance,
  and for roles that are not immutable source-backed weights;
* a dirty block must be flushed to one ``.safetensors`` before it may drop, and
  the invariant checker reports dirty-not-L3 / dirty-without-hook / spill writes;
* the ``audit_ssd_index`` tensor index converts straight into a page table for
  both formats, and neither the audit row nor the table leaks a local path.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments" / "comfy_bridge"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import l2_tier_cli as T
from xmoe_rw import audit
from xmoe_rw.l4_policy import (
    CleanDropRefusedError,
    L4Format,
    L4PageTable,
    L4PolicyError,
    L4Role,
    L4SourceMissingError,
    L4SourceRef,
    MmapSource,
    PATH_KNOB_ENV,
    display_path,
    expand_path_knob,
    l4_refs_from_audit_report,
    madvise_dont_need,
    page_table_from_refs,
    read_ref_payload,
    refs_from_gguf_header,
    refs_from_safetensors_header,
)
from xmoe_rw.league import Tier
from xmoe_rw.loaders import sdxl_runtime as R
from xmoe_rw.loaders.gguf_slice import GGML_TYPES, read_header as read_gguf_header
from xmoe_rw.loaders.gguf_slice import write_gguf
from xmoe_rw.loaders.safetensors_slice import read_safetensors_header, write_safetensors

ST_TENSORS: Dict[str, Tuple[str, Tuple[int, ...], bytes]] = {
    "model.diffusion_model.input_blocks.0.0.weight": ("F16", (4, 8), b"\x11" * 64),
    "model.diffusion_model.input_blocks.0.1.weight": ("F32", (2, 4), b"\x22" * 32),
    "model.diffusion_model.middle_block.0.weight": ("F16", (8, 4), b"\x33" * 64),
    "first_stage_model.encoder.0.weight": ("F32", (3, 3), b"\x44" * 36),
    "conditioner.embedders.0.transformer.text_model.a.weight": ("F32", (16, 8), b"\x55" * 512),
}


def _write_safetensors(path: Path) -> Path:
    return write_safetensors(path, ST_TENSORS, metadata={"format": "pt"})


def _write_gguf(path: Path) -> Path:
    type_ids = {name: gid for gid, (name, _sz, _n) in GGML_TYPES.items()}
    f16 = type_ids["F16"]
    rows = [("token_embd.weight", (4, 8), f16, b"\x66" * 64)]
    for expert in range(3):
        for proj in ("gate", "up", "down"):
            rows.append((f"blk.0.ffn.{expert}.{proj}.weight", (6, 5), f16, b"\x77" * 60))
    return write_gguf(
        path,
        {
            "general.architecture": "qwen2moe",
            "general.name": "xmoe synthetic moe",
            "qwen2moe.embedding_length": 64,
            "qwen2moe.block_count": 2,
            "qwen2moe.expert_count": 3,
        },
        rows,
        alignment=32,
    )


def _payload_of(path: Path, ref: L4SourceRef) -> bytes:
    with open(path, "rb") as handle:
        handle.seek(int(ref.offset))
        return handle.read(int(ref.nbytes))


class SourceRefTests(unittest.TestCase):
    """A ref is the index seen from the loader side: same bytes, same file."""

    def test_safetensors_refs_address_the_exact_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_safetensors(Path(tmp) / "core.safetensors")
            header = read_safetensors_header(path)
            refs = refs_from_safetensors_header(
                header, path=path, block_id_of=R.block_id_for_key
            )
            by_key = {ref.key: ref for ref in refs}
            self.assertEqual(set(by_key), set(ST_TENSORS))
            self.assertTrue(all(ref.fmt is L4Format.SAFETENSORS for ref in refs))
            # the block ids speak the league's naming, so a rendering block and a
            # base-vessel expert land in the same table
            self.assertEqual(
                by_key["model.diffusion_model.input_blocks.0.0.weight"].block_id,
                "input_blocks.0.0",
            )
            for name, (_dtype, _shape, payload) in ST_TENSORS.items():
                ref = by_key[name]
                self.assertEqual(ref.nbytes, len(payload))
                self.assertEqual(_payload_of(path, ref), payload)
                self.assertEqual(read_ref_payload(ref), payload)
            # refs never overlap and never run past EOF
            spans = sorted((ref.offset, ref.end) for ref in refs)
            for left, right in zip(spans, spans[1:]):
                self.assertLessEqual(left[1], right[0])
            self.assertLessEqual(max(ref.end for ref in refs), path.stat().st_size)

    def test_gguf_refs_address_the_exact_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_gguf(Path(tmp) / "moe.gguf")
            header = read_gguf_header(path)
            refs = refs_from_gguf_header(header, path=path)
            self.assertTrue(all(ref.fmt is L4Format.GGUF for ref in refs))
            self.assertEqual(len(refs), len(header.tensors))
            for ref, info in zip(refs, header.tensors):
                self.assertEqual(ref.key, info.name)
                self.assertEqual(ref.offset, int(info.offset))
                self.assertEqual(ref.quantization, info.type_name)
                self.assertEqual(_payload_of(path, ref), read_ref_payload(ref))
            # a quantised / unknown-type row still yields a byte count we can page
            self.assertTrue(all(ref.nbytes > 0 for ref in refs))

    def test_ref_dict_roundtrip_and_path_redaction(self) -> None:
        ref = L4SourceRef(
            block_id="blk.0.ffn.1.gate",
            key="blk.0.ffn.1.gate.weight",
            path="/some/where/model.gguf",
            fmt="gguf",
            offset=4096,
            nbytes=60,
            dtype="F16",
            dims=(6, 5),
        )
        row = ref.as_dict()
        self.assertEqual(row["path"], "model.gguf")
        with_knob = ref.as_dict(knob="JFL_SUBMODEL_PATH")
        self.assertEqual(with_knob["path"], "${JFL_SUBMODEL_PATH}")
        self.assertNotIn("/some/", json.dumps(row))
        back = L4SourceRef.from_dict({**row, "path": "/some/where/model.gguf"})
        # a dict round trip is stable even though a blank quant falls back to dtype
        self.assertEqual(back.as_dict(), row)
        self.assertEqual(back.offset, ref.offset)
        self.assertEqual(back.dims, ref.dims)
        self.assertEqual(display_path("/some/where/model.gguf"), "model.gguf")
        with self.assertRaises(L4PolicyError):
            L4SourceRef(block_id="b", key="k", path="", fmt="safetensors", offset=0, nbytes=1)

    def test_path_knob_expansion(self) -> None:
        previous = os.environ.get(PATH_KNOB_ENV)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                path = _write_safetensors(Path(tmp) / "core.safetensors")
                os.environ[PATH_KNOB_ENV] = str(path)
                self.assertEqual(expand_path_knob("${%s}" % PATH_KNOB_ENV), str(path))
                ref = L4SourceRef(
                    block_id="b",
                    key="k",
                    path="${%s}" % PATH_KNOB_ENV,
                    fmt="safetensors",
                    offset=0,
                    nbytes=8,
                )
                self.assertEqual(len(read_ref_payload(ref)), 8)
            os.environ.pop(PATH_KNOB_ENV, None)
            with self.assertRaises(L4SourceMissingError):
                expand_path_knob("${%s}" % PATH_KNOB_ENV)
        finally:
            if previous is None:
                os.environ.pop(PATH_KNOB_ENV, None)
            else:
                os.environ[PATH_KNOB_ENV] = previous

    def test_mmap_source_bounds_and_madvise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_safetensors(Path(tmp) / "core.safetensors")
            ref = L4SourceRef(
                block_id="b",
                key="k",
                path=str(path),
                fmt="safetensors",
                offset=0,
                nbytes=path.stat().st_size,
            )
            with MmapSource() as source:
                self.assertEqual(len(read_ref_payload(ref, source)), path.stat().st_size)
                self.assertEqual(source.opens, 1)
                # a second ref from the same file reuses the same mapping
                read_ref_payload(L4SourceRef(
                    block_id="b2", key="k2", path=str(path),
                    fmt="safetensors", offset=0, nbytes=16), source)
                self.assertEqual(source.opens, 1)
                too_far = L4SourceRef(
                    block_id="b3", key="k3", path=str(path),
                    fmt="safetensors", offset=0, nbytes=path.stat().st_size + 1)
                with self.assertRaises(L4SourceMissingError):
                    source.view(too_far)
            # madvise is best effort: it must answer with a bool, never raise
            buf = bytearray(4096)
            self.assertIsInstance(madvise_dont_need(buf), bool)
            self.assertIsInstance(madvise_dont_need(b"not-a-buffer"), bool)


class PageTableFireDropTests(unittest.TestCase):
    """One table, two directions: fire = demand read, fall = clean drop."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.st_path = _write_safetensors(self.tmp / "core.safetensors")
        self.st_refs = refs_from_safetensors_header(
            read_safetensors_header(self.st_path),
            path=self.st_path,
            block_id_of=R.block_id_for_key,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _table(self, **kw: Any) -> L4PageTable:
        return page_table_from_refs(self.st_refs, role=L4Role.VISION_BLOCK, **kw)

    def _for(self, block_id: str) -> List[L4SourceRef]:
        return [ref for ref in self.st_refs if ref.block_id == block_id]

    def _foreign(self, block_id: str) -> List[L4SourceRef]:
        return [ref for ref in self.st_refs if ref.block_id != block_id][:1]

    def test_fire_then_clean_drop_then_fire_again_is_byte_identical(self) -> None:
        table = self._table()
        table.assert_invariants()
        block_id = "input_blocks.0.0"
        row = table.block(block_id)
        self.assertTrue(row.clean_droppable)
        want = b"".join(_payload_of(self.st_path, ref) for ref in row.refs)

        fired = table.fire(block_id, into=Tier.J2)
        self.assertEqual(fired["action"], "demand_load")
        self.assertEqual(fired["disk_write_bytes"], 0)
        self.assertEqual(fired["into"], "J2")
        self.assertEqual(fired["format"], "safetensors")
        views, nbytes, took = table.demand_read(block_id, into=Tier.J2)
        self.assertEqual(b"".join(views), want)
        self.assertEqual(nbytes, len(want))
        self.assertGreaterEqual(took, 0.0)

        released: List[Tuple[int, int]] = []

        def release(record: Any) -> Tuple[int, int]:
            released.append((int(record.resident_bytes), 0))
            return int(record.resident_bytes), 0

        dropped = table.drop_to_l4(block_id, from_tier=Tier.J2, release_callback=release)
        self.assertEqual(dropped["action"], "clean_drop")
        self.assertEqual(dropped["disk_write_bytes"], 0)
        self.assertEqual(dropped["stash_bytes"], 0)
        self.assertEqual(dropped["to"], "JFL")
        self.assertEqual(dropped["vram_release_bytes"], len(want))
        self.assertEqual(released, [(len(want), 0)])
        self.assertEqual(table.block(block_id).tier, Tier.JFL)
        self.assertFalse(table.block(block_id).l3_resident)

        # demand re-read straight from the original file, no staging area
        again, nbytes_again, _took = table.demand_read(block_id, into=Tier.J2)
        self.assertEqual(b"".join(again), want)
        self.assertEqual(nbytes_again, len(want))

        stats = table.stats()
        self.assertEqual(stats["loads"], 3)
        self.assertEqual(stats["drops"], 1)
        self.assertEqual(stats["disk_write_bytes"], 0)
        self.assertEqual(stats["spill_file_writes"], 0)
        self.assertEqual(stats["vram_release_bytes"], len(want))
        self.assertEqual(stats["clean"], True)
        # the default arithmetic follows the recorded tier even without a callback
        table.note_tier("middle_block.0", Tier.J2)
        self.assertEqual(
            table.drop_to_l4("middle_block.0")["vram_release_bytes"],
            table.block("middle_block.0").resident_bytes,
        )

    def test_fire_rejects_a_tier_that_cannot_run_a_block(self) -> None:
        table = self._table()
        # JFL is storage, not a place to run: firing must land on L2 or L3
        with self.assertRaises(L4PolicyError):
            table.demand_read("input_blocks.0.0", into=Tier.JFL)
        with self.assertRaises(L4PolicyError):
            table.block("nope")

    def test_clean_drop_refusals(self) -> None:
        table = self._table()
        # dirty (RW) weights may never be clean-dropped
        table.mark_dirty("middle_block.0")
        with self.assertRaises(CleanDropRefusedError):
            table.drop_to_l4("middle_block.0")
        # no provenance -> nothing could read it back
        bare = L4PageTable()
        bare.register("orphan", None, role=L4Role.VISION_BLOCK)
        self.assertFalse(bare.block("orphan").clean_droppable)
        with self.assertRaises(CleanDropRefusedError):
            bare.drop_to_l4("orphan")
        # an interface model is never immutable, even while clean
        iface = L4PageTable()
        iface.register(
            "iface",
            [L4SourceRef(
                block_id="iface", key="bridge.gate.alpha", path=str(self.st_path),
                fmt="safetensors", offset=0, nbytes=4, dtype="F32", dims=(1,))],
            role=L4Role.IF_LORA,
        )
        self.assertFalse(iface.block("iface").clean_droppable)
        with self.assertRaises(CleanDropRefusedError):
            iface.drop_to_l4("iface")

    def test_dirty_block_must_flush_into_one_safetensors(self) -> None:
        table = self._table()
        table.mark_dirty("input_blocks.0.1")
        problems = table.invariants()
        self.assertTrue(any("no flush hook" in row for row in problems))
        with self.assertRaises(CleanDropRefusedError):
            table.flush_dirty("input_blocks.0.1", target=str(self.tmp / "iface.safetensors"))
        wrote: List[str] = []

        def hook(target: str, record: Any) -> int:
            wrote.append(target)
            Path(target).write_bytes(b"\x00" * 128)
            return 128

        table.set_flush_hook(hook)
        with self.assertRaises(L4PolicyError):
            table.flush_dirty("input_blocks.0.1", target=str(self.tmp / "iface.json"))
        with self.assertRaises(L4PolicyError):
            table.flush_dirty("input_blocks.0.1", target=str(self.tmp / "iface.pt"))
        flushed = table.flush_dirty("input_blocks.0.1", target=str(self.tmp / "iface.safetensors"))
        self.assertEqual(wrote, [str(self.tmp / "iface.safetensors")])
        self.assertEqual(flushed["single_file"], True)
        self.assertEqual(flushed["target"], "iface.safetensors")
        self.assertFalse(table.block("input_blocks.0.1").dirty)
        self.assertTrue(table.block("input_blocks.0.1").clean_droppable)
        self.assertEqual(table.stats()["disk_write_bytes"], 128)
        self.assertEqual(table.stats()["dirty_blocks"], 0)
        table.assert_invariants()
        # an idempotent second flush writes nothing
        self.assertEqual(
            table.flush_dirty("input_blocks.0.1", target=str(self.tmp / "iface.safetensors")),
            {"action": "flush", "block_id": "input_blocks.0.1", "skipped": True, "bytes": 0},
        )

    def test_invariants_report_spill_writes_and_foreign_refs(self) -> None:
        table = self._table()
        table.spill_file_writes = 1
        self.assertTrue(any("spill" in row for row in table.invariants()))
        with self.assertRaises(L4PolicyError):
            table.assert_invariants()
        table.spill_file_writes = 0
        table.register("input_blocks.0.0", self._for("input_blocks.0.0"),
                       role=L4Role.VISION_BLOCK)
        table.assert_invariants()
        # a re-registration that points a block at another block's bytes breaks the
        # one-owner rule, and the invariant checker must see it
        table.register("input_blocks.0.0", self._foreign("input_blocks.0.0"),
                       role=L4Role.VISION_BLOCK)
        self.assertTrue(any("carries a ref" in row for row in table.invariants()))


class AuditToPageTableTests(unittest.TestCase):
    """``audit_ssd_index`` output *is* the L4 page table; no re-reading of headers."""

    def test_audit_report_feeds_a_working_page_table_for_both_formats(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st_path = _write_safetensors(Path(tmp) / "core.safetensors")
            gg_path = _write_gguf(Path(tmp) / "moe.gguf")
            os.environ[PATH_KNOB_ENV] = "XMOE_L4_REF"
            try:
                st_report = audit.audit_safetensors_index(
                    st_path,
                    expect_unet=3,
                    expect_vae=1,
                    include_refs=True,
                    refs_block_id_of=R.block_id_for_key,
                )
                gg_report = audit.audit_gguf_header(
                    gg_path,
                    include_refs=True,
                    refs_block_id_of=lambda name: name.rsplit(".", 2)[0],
                )
            finally:
                os.environ.pop(PATH_KNOB_ENV, None)
            self.assertTrue(st_report["ok"], st_report["problems"])
            self.assertTrue(gg_report["ok"], gg_report["problems"])
            for report, path, expected_refs in (
                (st_report, st_path, len(ST_TENSORS)),
                (gg_report, gg_path, 10),
            ):
                self.assertEqual(len(report["l4_refs"]), expected_refs)
                self.assertEqual(report["l4_refs_meta"]["n_refs"], expected_refs)
                self.assertEqual(report["l4_refs_meta"]["path_rendered_as"], "${XMOE_L4_REF}")
                self.assertNotIn(str(tmp), json.dumps(report))
                refs = l4_refs_from_audit_report(report, path=path)
                self.assertEqual(len(refs), expected_refs)
                self.assertTrue(all(ref.path == str(path) for ref in refs))
                table = page_table_from_refs(refs, role=L4Role.VISION_BLOCK)
                for row in table.blocks():
                    fired, nbytes, _took = table.demand_read(row.block_id, into=Tier.J2)
                    self.assertEqual(nbytes, sum(int(r.nbytes) for r in row.refs))
                    self.assertEqual(
                        b"".join(fired),
                        b"".join(_payload_of(path, r) for r in row.refs),
                    )
                self.assertEqual(table.stats()["disk_write_bytes"], 0)
                table.assert_invariants()

    def test_tier_cli_source_refs_match_the_page_table(self) -> None:
        """The residency CLI hands the window the very refs the audit produced."""
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_safetensors(Path(tmp) / "core.safetensors")
            refs = T.source_refs(path)
            self.assertTrue(refs)
            self.assertTrue(all(ref.fmt is L4Format.SAFETENSORS for ref in refs))
            self.assertTrue(all(ref.block_id == ref.key for ref in refs))
            # the window only ever gets the rendering core, never a CLIP tower
            self.assertTrue(all(R.classify_component(ref.key) == "unet" for ref in refs))
            for ref in refs:
                self.assertEqual(_payload_of(path, ref), read_ref_payload(ref))
            self.assertEqual(
                [ref.key for ref in T.source_refs(path, component="vae")],
                ["first_stage_model.encoder.0.weight"],
            )
            # a CLIP tower is its own component: it never reaches the window
            self.assertEqual(
                [ref.key for ref in T.source_refs(path, component="clip_l")],
                ["conditioner.embedders.0.transformer.text_model.a.weight"],
            )
            # the same refs regroup into the league's own block naming
            table = page_table_from_refs(
                refs,
                role=L4Role.VISION_BLOCK,
                group_by_key=lambda ref: R.block_id_for_key(ref.key),
            )
            self.assertIn("input_blocks.0.0", {row.block_id for row in table.blocks()})
            row = table.block("input_blocks.0.0")
            views, nbytes, _took = table.demand_read("input_blocks.0.0", into=Tier.J2)
            self.assertEqual(b"".join(views), _payload_of(path, row.refs[0]))
            self.assertEqual(nbytes, int(row.refs[0].nbytes))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
