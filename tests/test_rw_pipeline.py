"""Continuous self-rewrite (RW) pass-through verification, end to end on CPU.

Commit 1..6 verified single steps in isolation.  This pipeline is the one that
proves the *whole* self-modification story holds together on a single
checkpoint: index audit -> zero-diff initial state -> guarded RW writes -> a
single ``iface.safetensors`` -> reload into a freshly built core -> rollback of
a deliberately regressive update.  The dry run builds its own synthetic SDXL
container, so the test needs neither the real checkpoint nor a GPU, and it
leaves no file behind.

Covered:

* exit code 0, ``ok`` true and all six stages green, in the documented order;
* the audit stage sees the synthetic UNet / VAE counts and proves CLIP is out
  of the core;
* the initial interface is a strict identity: bit-identical UNet output, zero
  guest delta, conditioning identical to the base conditioning;
* guarded Adam really writes: the loss falls, the arena version advances,
  gradients reach all three regions (``anchor_lora`` / ``bridge`` /
  ``guest_lora``), and every attempt lands in exactly one bucket
  (``write_attempts == accepted + rolled_back + refused``) with no refusal;
* the interface lands as exactly one ``.safetensors`` file with zero sidecars
  on disk as well as in the report, carrying the compatibility header;
* reloading into a clean core reproduces every tensor bit for bit;
* an artificially regressive update changes the output, and restoring rewinds
  the version, the weights and the boundary plane exactly.
* the real-run gates: no CUDA means no full run, ``--allow-full-gpu`` is
  mandatory, and a low-VRAM reading refuses before any model is loaded.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments" / "comfy_bridge"):
    if str(_p) not in __import__("sys").path:
        __import__("sys").path.insert(0, str(_p))

import verify_rw_pipeline as rw

EXPECTED_STAGES = ["audit", "zero", "rw", "save", "reload", "regression"]

#: The single file keeps its header inside the safetensors ``__metadata__`` block
#: under the ``xmoe_rw.*`` namespace: the compatibility record, its hash and the
#: region map must all be there, because there is no sidecar to fall back on.
INTERFACE_META_KEYS = {
    "format_version",
    "anchor_family",
    "anchor_dim",
    "guest_family",
    "guest_kind",
    "guest_dim",
    "lora_rank",
    "bridge_kind",
    "evolution_step",
}
HEADER_NAMESPACE = ("xmoe_rw.interface", "xmoe_rw.compat_hash", "xmoe_rw.regions")


def _stage(report: Dict[str, Any], name: str) -> Dict[str, Any]:
    for row in report["stages"]:
        if row["stage"] == name:
            return row
    raise AssertionError(f"stage {name!r} missing from {[r['stage'] for r in report['stages']]}")


class RwPipelineDryRunTests(unittest.TestCase):
    """One dry run, asserted from six different angles."""

    report: Dict[str, Any] = {}
    code: int = -1
    out_dir: Path = Path(".")

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_rwpipeline_"))
        cls.out_dir = cls.tmp / "iface"
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            cls.code = rw.main(
                [
                    "--dry-run",
                    "--out-dir",
                    str(cls.out_dir),
                    "--json-out",
                    str(cls.tmp / "report.json"),
                    "--micro-steps",
                    "6",
                    "--latent-side",
                    "8",
                ]
            )
        cls.report = json.loads(buffer.getvalue())

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_exit_code_and_stage_order(self) -> None:
        self.assertEqual(self.code, rw.EXIT_OK)
        self.assertTrue(self.report["ok"], msg=str(self.report["problems"]))
        self.assertEqual(self.report["mode"], "dry-run")
        self.assertEqual(self.report["problems"], [])
        self.assertEqual([row["stage"] for row in self.report["stages"]], EXPECTED_STAGES)
        self.assertTrue(all(self.report["stages_ok"].values()))

    def test_json_out_matches_stdout(self) -> None:
        written = json.loads((self.tmp / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(written, self.report)

    def test_audit_stage_matches_the_synthetic_container(self) -> None:
        audit = _stage(self.report, "audit")
        self.assertTrue(audit["ok"], msg=str(audit["problems"]))
        fixture = self.report["fixture"]
        self.assertEqual(audit["n_tensors"], fixture["n_tensors"])
        core = audit["core"]
        self.assertEqual(core["n_unet"], fixture["n_unet"])
        self.assertEqual(core["n_vae"], fixture["n_vae"])
        self.assertEqual(core["n_core"], fixture["n_unet"] + fixture["n_vae"])
        self.assertEqual(core["n_clip"], fixture["n_clip"])
        self.assertTrue(core["clip_excluded_from_core"])
        for check in ("json_valid", "offset_order_sorted", "data_region_matches_payload"):
            self.assertTrue(audit["checks"][check], msg=check)

    def test_initial_interface_is_a_strict_identity(self) -> None:
        zero = _stage(self.report, "zero")
        self.assertTrue(zero["ok"], msg=str(zero["problems"]))
        self.assertTrue(zero["unet_output_bit_identical"])
        self.assertTrue(zero["guest_delta_zero"])
        self.assertTrue(zero["conditioning_equals_base"])
        self.assertTrue(zero["reference_finite"])
        self.assertTrue(all(zero["initial_zero_flags"].values()), msg=str(zero["initial_zero_flags"]))

    def test_rw_updates_all_three_regions_and_lowers_the_loss(self) -> None:
        stage = _stage(self.report, "rw")
        self.assertTrue(stage["ok"], msg=str(stage["problems"]))
        self.assertLess(stage["loss_final"], stage["loss_initial"])
        self.assertGreater(stage["accepted_writes"], 0)
        self.assertEqual(stage["refused_writes"], 0)
        self.assertEqual([], stage["grad_refusals"])
        # guarded loop invariant: each attempt is accepted, rolled back or refused
        self.assertEqual(
            stage["write_attempts"],
            stage["accepted_writes"] + stage["rolled_back_writes"] + stage["refused_writes"],
        )
        self.assertGreater(stage["rw_version"], stage["accepted_writes"] - 1)
        self.assertGreater(stage["trainable_params"], 0)
        self.assertTrue(stage["unet_output_finite"])
        # one boundary entry per accepted commit, plus the initial measurement
        self.assertEqual(len(stage["loss_curve"]), stage["accepted_writes"] + 1)
        curve = stage["loss_curve"]
        self.assertEqual(curve[0], stage["loss_initial"])
        self.assertEqual(curve[-1], stage["loss_final"])
        self.assertEqual(curve, sorted(curve, reverse=True))
        peaks = stage["grad_report_peak"]
        for region in ("anchor_lora", "bridge", "guest_lora"):
            self.assertIn(region, peaks)
            self.assertGreater(peaks[region], 0.0, msg=region)

    def test_interface_lands_as_one_file_with_zero_sidecars(self) -> None:
        save = _stage(self.report, "save")
        self.assertTrue(save["ok"], msg=str(save["problems"]))
        self.assertEqual(save["n_sidecars"], 0)
        self.assertEqual(save["output_files"], ["iface.safetensors"])
        self.assertEqual(save["interface_file"], "iface.safetensors")
        self.assertTrue(save["format_version"])
        self.assertTrue(save["compat"]["anchor_family"])
        self.assertEqual(save["compat_hash"], "0b6293c545d3d681")
        self.assertGreater(save["saved_tensors"], 0)
        self.assertEqual(
            sorted(save["regions"]), ["anchor_lora", "bridge", "coactivation", "guest_lora"]
        )

        on_disk = sorted(item.name for item in self.out_dir.iterdir())
        self.assertEqual(on_disk, ["iface.safetensors"])
        safetensors = [item for item in self.out_dir.iterdir() if item.suffix == ".safetensors"]
        self.assertEqual(len(safetensors), 1)
        self.assertEqual(
            len([item for item in self.out_dir.iterdir() if item.suffix == ".json"]), 0
        )
        # the file itself must carry the whole compatibility header: no sidecar
        # json can be trusted to hold it, so read the __metadata__ block back
        raw = (self.out_dir / "iface.safetensors").read_bytes()
        header_len = int.from_bytes(raw[:8], "little")
        header = json.loads(raw[8 : 8 + header_len])
        meta = header["__metadata__"]
        if isinstance(meta, str):
            meta = json.loads(meta)
        self.assertTrue(set(HEADER_NAMESPACE) <= set(meta), msg=str(sorted(meta)))
        record = meta["xmoe_rw.interface"]
        if isinstance(record, str):
            record = json.loads(record)
        self.assertTrue(INTERFACE_META_KEYS <= set(record), msg=str(sorted(record)))
        self.assertEqual(record["format_version"], save["format_version"])
        self.assertEqual(meta["xmoe_rw.compat_hash"], save["compat_hash"])
        self.assertEqual(sorted(json.loads(meta["xmoe_rw.regions"])), sorted(save["regions"]))
        for key, value in save["compat"].items():
            self.assertEqual(record[key], value, msg=key)
        self.assertEqual(len([k for k in header if k != "__metadata__"]), save["saved_tensors"])

    def test_reload_into_a_clean_core_is_bit_identical(self) -> None:
        reload_stage = _stage(self.report, "reload")
        self.assertTrue(reload_stage["ok"], msg=str(reload_stage["problems"]))
        self.assertTrue(reload_stage["flat_vector_bit_identical"])
        self.assertTrue(reload_stage["unet_and_context_bit_identical"])
        self.assertEqual(reload_stage["unet_output_max_abs_diff"], 0.0)
        self.assertEqual(reload_stage["conditioning_max_abs_diff"], 0.0)
        self.assertGreater(reload_stage["guest_delta_max_abs"], 0.0)
        self.assertEqual(reload_stage["saved_tensors"], _stage(self.report, "save")["saved_tensors"])
        self.assertEqual(reload_stage["compat_hash"], _stage(self.report, "save")["compat_hash"])

    def test_regressive_update_is_rolled_back_exactly(self) -> None:
        stage = _stage(self.report, "regression")
        self.assertTrue(stage["ok"], msg=str(stage["problems"]))
        self.assertTrue(stage["damage_changed_weights"])
        self.assertGreater(stage["damage_output_max_abs"], 0.0)
        self.assertTrue(stage["boundary_weights_restored_exact"])
        self.assertTrue(stage["boundary_output_restored_exact"])
        self.assertTrue(stage["boundary_version_rewound"])
        self.assertTrue(stage["loop_plane_restored_exact"])
        self.assertLessEqual(stage["loss_after_restore"], stage["loss_before"])
        self.assertEqual(stage["loop_refused_writes"], 0)

    def test_memory_block_reports_a_run_wide_peak(self) -> None:
        memory = self.report["memory"]
        self.assertEqual(memory["device"], "cpu")
        self.assertGreaterEqual(len(memory["step_peaks"]), 1)
        self.assertEqual(
            memory["peak_mib"], round(max(memory["max_allocated_mib"], memory["max_reserved_mib"]), 1)
        )


    def test_tier_sections_stay_inert_when_not_asked(self) -> None:
        # Commit 8 added --l2-demote / --block-streaming; a run that asks for
        # neither must still report the sections (the JSON shape is a contract)
        # and must still never touch the shared L2 bank
        lease = self.report["l2_lease"]
        self.assertFalse(bool(lease["requested"]))
        self.assertEqual(lease["mode"], "off")
        self.assertTrue(bool(lease["released"]))
        self.assertTrue(bool(lease["ok"]))
        schedule = self.report["block_schedule"]
        self.assertFalse(bool(schedule["block_streaming"]))
        self.assertEqual(int(schedule["controllers"]), 0)
        self.assertEqual(int(schedule["l1_intrusions"]), 0)
        self.assertEqual(int(schedule["l4_disk_write_bytes"]), 0)
        self.assertEqual(int(schedule["l3_stash_moves"]), 0)
        self.assertTrue(bool(schedule["within_window"]))
        self.assertNotIn("block_residency", self.report)


class RwPipelineGateTests(unittest.TestCase):
    """The real-run guards must fire before a single weight is loaded."""

    def test_cpu_without_dry_run_is_rejected(self) -> None:
        code = rw.main(["--device", "cpu"])
        self.assertEqual(code, rw.EXIT_ARGS)

    def test_cuda_without_allow_full_gpu_refuses(self) -> None:
        report, code = rw.run(
            rw.build_parser().parse_args(["--device", "cuda", "--checkpoint", "absent.safetensors"])
        )
        self.assertEqual(code, rw.EXIT_ARGS)
        self.assertTrue(report.get("refused"))
        self.assertIn("--allow-full-gpu", report["problems"][0])

    def test_low_free_vram_refuses_before_loading(self) -> None:
        with mock.patch.object(rw.U, "free_vram_mib", return_value=1234.0):
            report, code = rw.run(
                rw.build_parser().parse_args(
                    ["--device", "cuda", "--allow-full-gpu", "--checkpoint", "absent.safetensors"]
                )
            )
        self.assertEqual(code, rw.EXIT_LOW_VRAM)
        self.assertTrue(report.get("refused"))
        self.assertEqual(report["free_vram_before_mib"], 1234.0)
        self.assertIn("guard", report["problems"][0])

    def test_missing_checkpoint_is_reported_by_name(self) -> None:
        with mock.patch.object(rw.U, "free_vram_mib", return_value=99999.0):
            report, code = rw.run(
                rw.build_parser().parse_args(
                    ["--device", "cuda", "--allow-full-gpu", "--checkpoint", "not-here.safetensors"]
                )
            )
        self.assertEqual(code, rw.EXIT_ARGS)
        self.assertIn("not-here.safetensors", report["problems"][0])
