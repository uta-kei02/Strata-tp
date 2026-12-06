"""Read-only SSD warehouse forensics: safetensors index + GGUF header audits.

The engine promotes a slot from the SSD warehouse (JFL) only when the container
itself is provably intact, so the audit layer must answer that question without
ever materialising a weight tensor or opening a CUDA context.  Every case here
runs on a synthetic container written by this repo's own writers, and each
corruption is applied to the *bytes* of a previously clean file, so the checks
are proven against real damage rather than against a stub.

Covered:

* a clean synthetic SDXL container audits clean, splits UNet / VAE / CLIP-L /
  OpenCLIP / other, and proves CLIP is excluded from the core;
* header damage is caught: garbage JSON, a file smaller than its own header, a
  header length that runs past EOF, a truncated payload, an unsorted offset
  table, overlapping ranges, a duplicated key, an unknown dtype, and trailing
  bytes that break the data-region / payload equality;
* a clean synthetic MoE GGUF audits clean and reports the architecture facts a
  cross-model slot needs (``embedding_length`` / ``block_count`` /
  ``expert_count``) plus which MoE naming families its tensor table speaks;
* GGUF damage is caught: bad magic, a tensor count that does not match the
  table, an out-of-range offset, a misaligned offset, a duplicated name and an
  unknown ggml type id, plus a ``general.tensor_data_size`` lie;
* a stream finite scan finds the poisoned tensor and never lists a CLIP one;
* an unknown extension is itself a finding, and the CLI returns 0 / 2 / 5.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments" / "comfy_bridge"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import audit_ssd_index as audit_cli
from xmoe_rw import audit
from xmoe_rw.loaders import sdxl_runtime as R
from xmoe_rw.loaders.gguf_slice import GGML_TYPES, write_gguf
from xmoe_rw.loaders.safetensors_slice import write_safetensors

HEADER_LEN_BYTES = 8


def _emit_safetensors(path: Path, index: Dict[str, Any], blob: bytes) -> Path:
    """Re-serialise an arbitrary index over an arbitrary payload blob."""
    encoded = json.dumps(index, separators=(",", ":")).encode("utf-8")
    head = bytearray(struct.pack("<Q", len(encoded)) + encoded)
    while len(head) % 8:
        head.append(0)
    path.write_bytes(bytes(head) + blob)
    return path


def _split_safetensors(path: Path) -> Tuple[Dict[str, Any], bytes]:
    data = path.read_bytes()
    length = int(struct.unpack("<Q", data[:HEADER_LEN_BYTES])[0])
    index = json.loads(data[HEADER_LEN_BYTES:HEADER_LEN_BYTES + length].rstrip(b"\x00"))
    cursor = HEADER_LEN_BYTES + length
    while cursor % 8:
        cursor += 1
    return index, data[cursor:]


def _clean_safetensors(path: Path) -> Path:
    return write_safetensors(
        path,
        {
            "model.diffusion_model.a.weight": ("F16", (4, 8), b"\x01" * 64),
            "model.diffusion_model.b.weight": ("F32", (2, 4), b"\x02" * 32),
            "first_stage_model.c.weight": ("F16", (8, 4), b"\x03" * 64),
            "conditioner.embedders.0.transformer.text_model.a.weight": (
                "F32", (16, 8), b"\x04" * 512),
            "conditioner.embedders.1.transformer.text_model.a.weight": (
                "F32", (16, 8), b"\x05" * 512),
        },
        metadata={"format": "pt"},
    )


def _gguf_rows(n_expert: int = 3) -> List[Tuple[str, Tuple[int, ...], int, bytes]]:
    type_ids = {name: gid for gid, (name, _, _) in GGML_TYPES.items()}
    f16 = type_ids["F16"]
    rows: List[Tuple[str, Tuple[int, ...], int, bytes]] = [("token_embd.weight", (4, 8), f16, b"\x00" * 64)]
    for expert in range(n_expert):
        for proj in ("gate", "up", "down"):
            rows.append((f"blk.0.ffn.{expert}.{proj}.weight", (6, 5), f16, b"\x11" * 60))
    rows.append(("model.layers.1.mlp.experts.down_proj.weight", (6, 5), f16, b"\x22" * 60))
    return rows


def _clean_gguf(path: Path, *, extra_meta: Dict[str, Any] | None = None,
                alignment: int = 32) -> Path:
    meta: Dict[str, Any] = {
        "general.architecture": "qwen2moe",
        "general.name": "xmoe synthetic moe",
        "qwen2moe.embedding_length": 64,
        "qwen2moe.block_count": 2,
        "qwen2moe.expert_count": 3,
    }
    meta.update(extra_meta or {})
    return write_gguf(path, meta, _gguf_rows(), alignment=alignment)


def _walk_gguf_table(path: Path) -> List[Dict[str, int]]:
    """Locate the type / offset field of every tensor-info record, by position."""
    data = path.read_bytes()
    # magic(4) + version(4) + n_tensors(8) + n_kv(8) come before the KV table
    cursor = 24
    n_tensors = int(struct.unpack("<Q", data[8:16])[0])
    n_kv = int(struct.unpack("<Q", data[16:24])[0])

    def read_string(at: int) -> Tuple[str, int]:
        size = int(struct.unpack("<Q", data[at:at + 8])[0])
        return data[at + 8:at + 8 + size].decode("utf-8"), at + 8 + size

    value_size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 2, 5: 4, 6: 4, 7: 4, 10: 8, 12: 8}
    for _ in range(n_kv):
        _key, cursor = read_string(cursor)
        kind = int(struct.unpack("<I", data[cursor:cursor + 4])[0])
        cursor += 4
        if kind == 8:  # string
            _value, cursor = read_string(cursor)
        elif kind == 9:  # array
            element = int(struct.unpack("<I", data[cursor:cursor + 4])[0])
            count = int(struct.unpack("<Q", data[cursor + 4:cursor + 12])[0])
            cursor += 12
            if element == 8:
                for _ in range(count):
                    _item, cursor = read_string(cursor)
            else:
                cursor += count * int(value_size[element])
        else:
            cursor += int(value_size[kind])

    rows: List[Dict[str, int]] = []
    for _ in range(n_tensors):
        name, cursor = read_string(cursor)
        n_dims = int(struct.unpack("<I", data[cursor:cursor + 4])[0])
        cursor += 4 + 8 * n_dims
        rows.append({
            "name": name,  # type: ignore[dict-item]
            "type_pos": cursor,
            "offset_pos": cursor + 4,
        })
        cursor += 12
    return rows


# --------------------------------------------------------------------------- #
# safetensors index forensics
# --------------------------------------------------------------------------- #
class SafetensorsAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_audit_t_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)

    def _fresh(self, name: str) -> Path:
        return _clean_safetensors(self.tmp / name)

    def test_clean_container_is_reported_clean(self) -> None:
        path = self._fresh("clean.safetensors")
        row = audit.audit_path(path, expect_unet=2, expect_vae=1)
        self.assertTrue(row["ok"], row["problems"])
        self.assertEqual(row["format"], "safetensors")
        self.assertEqual(row["path"], "clean.safetensors")
        self.assertEqual(row["n_tensors"], 5)
        self.assertEqual(row["components"]["unet"]["tensors"], 2)
        self.assertEqual(row["components"]["vae"]["tensors"], 1)
        self.assertEqual(row["components"]["clip_l"]["tensors"], 1)
        self.assertEqual(row["components"]["clip_open_clip"]["tensors"], 1)
        self.assertEqual(row["components"]["other"]["tensors"], 0)
        self.assertEqual(row["core"]["n_core"], 3)
        self.assertEqual(row["core"]["n_clip"], 2)
        self.assertTrue(row["core"]["clip_excluded_from_core"])
        checks = row["checks"]
        self.assertTrue(checks["json_valid"])
        self.assertTrue(checks["offset_order_sorted"])
        self.assertEqual(checks["n_overlaps"], 0)
        self.assertEqual(checks["n_out_of_range"], 0)
        self.assertEqual(checks["duplicate_keys"], [])
        self.assertEqual(checks["unknown_dtypes"], {})
        self.assertTrue(checks["data_region_matches_payload"])
        self.assertEqual(checks["trailing_bytes"], 0)
        self.assertAlmostEqual(checks["coverage_ratio"], 1.0)
        self.assertEqual(row["stream_finite"]["scanned"], False)

    def test_reference_sdxl_shape_is_expected_by_default(self) -> None:
        self.assertEqual(
            audit.REFERENCE_SDXL_CORE, {"unet": 1680, "vae": 248, "clip": 587}
        )
        path = self._fresh("refcount.safetensors")
        row = audit.audit_path(path)
        self.assertFalse(row["ok"])
        self.assertIn("UNet tensor count 2 != expected 1680", row["problems"])
        self.assertFalse(row["core"]["matches_reference"])

    def test_garbage_header_json(self) -> None:
        path = self._fresh("garbage.safetensors")
        data = path.read_bytes()
        path.write_bytes(struct.pack("<Q", 64) + b"[not json at all]]" + data[8 + 64:])
        row = audit.audit_path(path)
        self.assertFalse(row["ok"])
        self.assertTrue(any("not valid JSON" in problem for problem in row["problems"]))
        # an unreadable index stops the audit before any structural check runs
        self.assertNotIn("json_valid", row["checks"])

    def test_file_too_small_for_a_header(self) -> None:
        path = self.tmp / "tiny.safetensors"
        path.write_bytes(b"abc")
        row = audit.audit_path(path)
        self.assertFalse(row["ok"])
        self.assertTrue(any("too small" in problem for problem in row["problems"]))

    def test_header_length_past_end_of_file(self) -> None:
        path = self._fresh("headerrange.safetensors")
        data = path.read_bytes()
        path.write_bytes(struct.pack("<Q", 10 ** 7) + data[8:])
        row = audit.audit_path(path)
        self.assertFalse(row["ok"])
        self.assertTrue(any("runs past the end" in problem for problem in row["problems"]))

    def test_payload_truncated(self) -> None:
        path = self._fresh("trunc.safetensors")
        path.write_bytes(path.read_bytes()[:-128])
        row = audit.audit_path(path)
        self.assertFalse(row["ok"])
        self.assertGreater(row["checks"]["n_out_of_range"], 0)
        self.assertGreater(row["checks"]["coverage_ratio"], 1.0)
        self.assertTrue(any("past the file size" in problem for problem in row["problems"]))

    def test_trailing_bytes_break_the_data_region(self) -> None:
        path = self._fresh("trail.safetensors")
        path.write_bytes(path.read_bytes() + b"\x00" * 96)
        row = audit.audit_path(path)
        self.assertFalse(row["ok"])
        self.assertEqual(row["checks"]["trailing_bytes"], 96)
        self.assertFalse(row["checks"]["data_region_matches_payload"])

    def test_unsorted_offset_table(self) -> None:
        path = self._fresh("clean2.safetensors")
        index, blob = _split_safetensors(path)
        names = [key for key in index if key != "__metadata__"]
        ordered = {key: index[key] for key in reversed(names)}
        if "format" in index:
            ordered["__metadata__"] = index["__metadata__"]
        _emit_safetensors(path, ordered, blob)
        row = audit.audit_path(path)
        self.assertFalse(row["ok"])
        self.assertFalse(row["checks"]["offset_order_sorted"])
        self.assertGreaterEqual(row["checks"]["first_unsorted_index"], 1)

    def test_overlapping_tensors(self) -> None:
        path = self._fresh("overlap.safetensors")
        index, blob = _split_safetensors(path)
        first, second = "model.diffusion_model.a.weight", "model.diffusion_model.b.weight"
        index[first]["data_offsets"] = [0, 64]
        index[second]["data_offsets"] = [32, 64]
        _emit_safetensors(path, index, blob)
        row = audit.audit_path(path)
        self.assertFalse(row["ok"])
        self.assertGreater(row["checks"]["n_overlaps"], 0)

    def test_duplicated_json_key(self) -> None:
        path = self._fresh("dupkey.safetensors")
        index, blob = _split_safetensors(path)
        name = "first_stage_model.c.weight"
        pair = (
            f'"{name}":'
            + json.dumps(index[name], separators=(",", ":"))
        )
        body = json.dumps(index, separators=(",", ":"))[1:-1]
        index_text = "{" + body + "," + pair + "}"
        encoded = index_text.encode("utf-8")
        head = bytearray(struct.pack("<Q", len(encoded)) + encoded)
        while len(head) % 8:
            head.append(0)
        path.write_bytes(bytes(head) + blob)
        row = audit.audit_path(path)
        self.assertFalse(row["ok"])
        self.assertEqual(row["checks"]["duplicate_keys"], [name])

    def test_unknown_dtype(self) -> None:
        path = self._fresh("dtype.safetensors")
        index, blob = _split_safetensors(path)
        index["model.diffusion_model.b.weight"]["dtype"] = "F99"
        _emit_safetensors(path, index, blob)
        row = audit.audit_path(path)
        self.assertFalse(row["ok"])
        self.assertIn("F99", row["checks"]["unknown_dtypes"])

    def test_missing_file_is_a_finding(self) -> None:
        row = audit.audit_path(self.tmp / "absent.safetensors")
        self.assertFalse(row["ok"])
        self.assertTrue(any("not a file" in problem for problem in row["problems"]))

    def test_unknown_extension_is_a_finding(self) -> None:
        path = self.tmp / "archive.bin"
        path.write_bytes(b"whatever")
        row = audit.audit_path(path)
        self.assertFalse(row["ok"])
        self.assertEqual(row["format"], "unknown")


# --------------------------------------------------------------------------- #
# synthetic real-shape SDXL + the finite stream scan
# --------------------------------------------------------------------------- #
class SyntheticSdxlAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_audit_sdxl_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.clean = R.write_synthetic_sdxl(cls.tmp / "sdxl.safetensors", seed=99)
        cls.poisoned = R.write_synthetic_sdxl(
            cls.tmp / "sdxl_poison.safetensors", seed=99, poison=True
        )

    def test_synthetic_sdxl_matches_its_own_component_counts(self) -> None:
        path = Path(self.clean["path"])
        row = audit.audit_path(
            path,
            expect_unet=int(self.clean["n_unet"]),
            expect_vae=int(self.clean["n_vae"]),
        )
        self.assertTrue(row["ok"], row["problems"])
        self.assertTrue(row["core"]["matches_reference"])
        self.assertEqual(row["core"]["n_clip"], int(self.clean["n_clip"]))
        self.assertEqual(row["core"]["n_other"], int(self.clean["n_other"]))
        self.assertTrue(row["core"]["clip_excluded_from_core"])
        self.assertEqual(
            row["core"]["n_core"], int(self.clean["n_unet"]) + int(self.clean["n_vae"])
        )
        self.assertLess(row["core"]["core_bytes"], row["payload_bytes"])

    def test_stream_scan_reports_clips_as_skipped(self) -> None:
        path = Path(self.clean["path"])
        row = audit.audit_path(path, stream_finite=True,
                               expect_unet=int(self.clean["n_unet"]),
                               expect_vae=int(self.clean["n_vae"]))
        scan = row["stream_finite"]
        self.assertTrue(scan["scanned"])
        self.assertTrue(scan["ok"])
        self.assertEqual(scan["n_nonfinite"], 0)
        self.assertGreater(scan["reads"], 0)
        self.assertGreater(scan["payload_gib"], 0.0)
        self.assertEqual(scan["n_clip_read"], 0)

    def test_stream_scan_finds_a_poisoned_tensor(self) -> None:
        path = Path(self.poisoned["path"])
        scan = audit.stream_finite_scan(path)
        self.assertFalse(scan["ok"])
        self.assertGreater(scan["n_nonfinite"], 0)
        self.assertEqual(scan["n_clip_read"], 0)
        self.assertTrue(scan["nonfinite"])

    def test_stream_scan_limit_stops_early(self) -> None:
        path = Path(self.clean["path"])
        row = audit.audit_safetensors_index(
            path, expect_sdxl_core=False, stream_finite=True,
            stream_finite_limit_gib=1e-9,
        )
        scan = row["stream_finite"]
        # a cap below the core payload skips the walk instead of starting it, so a
        # giant checkpoint can be swept next to a live service without a read spike
        self.assertFalse(scan["scanned"])
        self.assertIn("limit-gib", scan["reason"])
        self.assertGreater(scan["core_bytes"], 0)


# --------------------------------------------------------------------------- #
# GGUF header forensics
# --------------------------------------------------------------------------- #
class GgufAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_audit_gguf_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)

    def _fresh(self, name: str, **kwargs: Any) -> Path:
        return _clean_gguf(self.tmp / name, **kwargs)

    def test_clean_moe_header(self) -> None:
        path = self._fresh("clean.gguf")
        row = audit.audit_gguf_header(path)
        self.assertTrue(row["ok"], row["problems"])
        self.assertEqual(row["format"], "gguf")
        self.assertEqual(row["path"], "clean.gguf")
        self.assertEqual(row["version"], 3)
        self.assertEqual(row["n_tensors"], len(_gguf_rows()))
        self.assertEqual(row["architecture"]["name"], "qwen2moe")
        self.assertEqual(row["key_dims"]["embedding_length"], 64)
        self.assertEqual(row["key_dims"]["block_count"], 2)
        self.assertEqual(row["key_dims"]["expert_count"], 3)
        self.assertTrue(row["weights_bytes_exact"])
        self.assertEqual(row["checks"]["n_overlaps"], 0)
        self.assertEqual(row["checks"]["n_misaligned"], 0)
        self.assertEqual(row["checks"]["n_out_of_range"], 0)
        self.assertEqual(row["checks"]["duplicate_names"], [])
        self.assertEqual(row["checks"]["magic_ok"], True)
        # both MoE naming families the loaders map must be recognised
        self.assertEqual(
            sorted(row["moe_shape"]["families"]), ["gpt_oss", "qwen"]
        )
        self.assertEqual(row["moe_shape"]["n_expert_ids_seen"], 3)

    def test_bad_magic(self) -> None:
        path = self._fresh("magic.gguf")
        data = bytearray(path.read_bytes())
        data[0:4] = b"GGUx"
        path.write_bytes(bytes(data))
        row = audit.audit_gguf_header(path)
        self.assertFalse(row["ok"])
        self.assertTrue(any("magic" in problem for problem in row["problems"]))

    def test_tensor_count_that_lies(self) -> None:
        path = self._fresh("count.gguf")
        data = bytearray(path.read_bytes())
        data[8:16] = struct.pack("<Q", 999)
        path.write_bytes(bytes(data))
        row = audit.audit_gguf_header(path)
        self.assertFalse(row["ok"])

    def test_truncated_tensor_table(self) -> None:
        path = self._fresh("trunc.gguf")
        data = path.read_bytes()
        path.write_bytes(data[: int(len(data) * 0.4)])
        row = audit.audit_gguf_header(path)
        self.assertFalse(row["ok"])
        self.assertTrue(any("header unreadable" in problem for problem in row["problems"]))

    def test_out_of_range_tensor_offset(self) -> None:
        path = self._fresh("range.gguf")
        rows = _walk_gguf_table(path)
        data = bytearray(path.read_bytes())
        target = rows[-1]
        data[target["offset_pos"]:target["offset_pos"] + 8] = struct.pack(
            "<Q", int(path.stat().st_size) + 10 ** 7
        )
        path.write_bytes(bytes(data))
        row = audit.audit_gguf_header(path)
        self.assertFalse(row["ok"])
        self.assertGreater(row["checks"]["n_out_of_range"], 0)

    def test_misaligned_tensor_offset(self) -> None:
        path = self._fresh("tight.gguf", alignment=1)
        row = audit.audit_gguf_header(path)
        self.assertFalse(row["ok"])
        self.assertGreater(row["checks"]["n_misaligned"], 0)
        self.assertTrue(any("aligned" in problem for problem in row["problems"]))

    def test_unknown_ggml_type_id(self) -> None:
        path = self._fresh("qtype.gguf")
        rows = _walk_gguf_table(path)
        data = bytearray(path.read_bytes())
        target = rows[1]
        data[target["type_pos"]:target["type_pos"] + 4] = struct.pack("<I", 987)
        path.write_bytes(bytes(data))
        row = audit.audit_gguf_header(path)
        self.assertFalse(row["ok"])
        self.assertTrue(any(label.startswith("unknown_") for label in row["quant_types"]))
        self.assertTrue(any("ggml type" in problem for problem in row["problems"]))

    def test_declared_tensor_data_size_lie(self) -> None:
        path = self._fresh("declared.gguf", extra_meta={"general.tensor_data_size": 10 ** 12})
        row = audit.audit_gguf_header(path)
        self.assertFalse(row["ok"])
        self.assertEqual(row["declared_tensor_data_size"], 10 ** 12)
        self.assertTrue(any("tensor_data_size" in problem for problem in row["problems"]))

    def test_missing_file(self) -> None:
        row = audit.audit_gguf_header(self.tmp / "absent.gguf")
        self.assertFalse(row["ok"])


# --------------------------------------------------------------------------- #
# many paths at once + the CLI
# --------------------------------------------------------------------------- #
class AuditManyAndCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_audit_cli_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.good = _clean_safetensors(cls.tmp / "good.safetensors")
        cls.bad = _clean_safetensors(cls.tmp / "bad.safetensors")
        cls.bad.write_bytes(b"\x00\x00" + cls.bad.read_bytes()[2:])
        cls.moe = _clean_gguf(cls.tmp / "moe.gguf")

    def test_audit_many_keeps_good_and_bad_apart(self) -> None:
        result = audit.audit_many(
            [self.good, self.bad, self.moe], expect_unet=2, expect_vae=1
        )
        self.assertFalse(result["ok"])
        self.assertEqual(len(result["entries"]), 3)
        by_name = {row["path"]: row for row in result["entries"]}
        self.assertTrue(by_name["good.safetensors"]["ok"])
        self.assertFalse(by_name["bad.safetensors"]["ok"])
        self.assertTrue(by_name["moe.gguf"]["ok"])

    @staticmethod
    def _cli(argv: List[str]) -> Tuple[int, Dict[str, Any]]:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = audit_cli.main(argv)
        return code, json.loads(buffer.getvalue())

    def test_cli_dry_run_passes_without_a_target(self) -> None:
        code, report = self._cli(["--dry-run", "--no-expect-sdxl"])
        self.assertEqual(code, 0)
        self.assertTrue(report["ok"])
        self.assertEqual(report["mode"], "dry-run")
        self.assertFalse(report["gpu_touched"])
        formats = sorted(entry["format"] for entry in report["targets"])
        self.assertEqual(formats, ["gguf", "safetensors"])
        self.assertEqual(report["totals"]["n_targets"], 2)
        self.assertEqual(report["totals"]["n_failed"], 0)

    def test_cli_reports_findings_as_exit_five(self) -> None:
        code, report = self._cli(
            ["--extra-models", str(self.bad), "--no-expect-sdxl"]
        )
        self.assertEqual(code, 5)
        self.assertFalse(report["ok"])
        self.assertTrue(any(problem.startswith("bad.safetensors") for problem in report["problems"]))

    def test_cli_without_targets_is_exit_two(self) -> None:
        code, report = self._cli(["--no-expect-sdxl"])
        self.assertEqual(code, 2)
        self.assertTrue(any("no target" in problem for problem in report["problems"]))

    def test_cli_json_out_and_no_absolute_path_leak(self) -> None:
        target = self.tmp / "report.json"
        code = audit_cli.main(["--extra-models", str(self.moe), "--json-out", str(target)])
        self.assertEqual(code, 0)
        text = target.read_text(encoding="utf-8")
        self.assertIn('"format": "gguf"', text)
        # the report names files; it must never reveal where they live
        for leak in (str(Path.home()), "/run/", str(self.tmp)):
            self.assertNotIn(leak, text)
