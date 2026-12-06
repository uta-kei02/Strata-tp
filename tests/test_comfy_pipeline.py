"""One-shot end-to-end check of the Experiment #1 pipeline (Comfy / Illustrious).

The three unit suites prove the parts; this one proves the *wiring*, on synthetic
data and CPU only:

* the firing simulation fishes JFL guests up into J3 / J2 and drives all three
  RTX-5070 coprocessor modes,
* ``extract_teacher`` emits the teacher cache as exactly one replay file,
* ``train_stage_a`` lowers the loss and emits exactly one interface-LoRA file
  (no sidecar) whose compat header matches the cache it was trained on,
* the ComfyUI node turns that file into ``CONDITIONING`` + preview ``IMAGE``,
  self-evolves into a single new file, and rejects an incompatible pair by header
  *before* any forward pass.

Every artefact lands in a temp directory that is removed on teardown.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments" / "comfy_bridge", ROOT / "comfy_nodes"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import extract_teacher
import simulate_firing_promotion as firing
import train_stage_a
import xmoe_rw_node
from xmoe_rw_node.nodes import (
    CATEGORY,
    DISPLAY_NAME,
    NODE_NAME,
    XmoeRwInterfaceBridge,
    apply_bridge,
    build_expect,
    default_out_dir,
    precheck,
)

from xmoe_rw.evolution import CONFIDENCE_SEARCH, ExperienceReplay
from xmoe_rw.interface_lora import (
    FORMAT_VERSION,
    BidirectionalInterfaceLoRA,
    IncompatibleInterfaceError,
    verify_compat,
)
from xmoe_rw.league import LeagueCommand
from xmoe_rw.rw_arena import BudgetExceededError
from xmoe_rw.loaders.safetensors_slice import write_safetensors
from xmoe_rw.scheduler import CoprocessorMode

#: small enough for a sub-second cache, big enough to exercise variable lengths
CACHE_ARGS = ["--anchor-dim", "64", "--prompt-dim", "32", "--pooled-dim", "16",
              "--latent-dim", "8", "--n-tokens", "12"]
TRAIN_ARGS = ["--steps", "20", "--batch-size", "2", "--lora-rank", "4",
              "--n-latents", "8", "--latent-dim", "16", "--heads", "2", "--seed", "5"]


def run_json(module, argv: list[str]) -> dict:
    """Run a pipeline CLI with ``--json`` and hand back the parsed report."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = module.main(list(argv))
    assert code == 0, f"{module.__name__} exited with {code}"
    return json.loads(buffer.getvalue())


# --------------------------------------------------------------------------- #
# firing-coupled promotion + the 5070 arbiter
# --------------------------------------------------------------------------- #
class FiringPromotionDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.result = firing.run_simulation()

    def test_four_conversation_phases_run_in_order(self) -> None:
        self.assertEqual(
            [phase["phase"] for phase in self.result["phases"]],
            ["chat_jp", "visual_focus", "code_focus", "chat_resume"],
        )

    def test_all_three_guests_end_resident_in_j2(self) -> None:
        self.assertEqual(
            self.result["final_tiers"],
            {"illustrious_core": "J2", "gpt_oss_experts": "J2", "dense_ffn_jp": "J2"},
        )

    def test_firing_promotion_uses_the_expected_league_commands(self) -> None:
        rows = self.result["promotion_log"]
        by_guest: dict[str, set[str]] = {}
        for row in rows:
            by_guest.setdefault(row["guest_id"], set()).add(row["command"])
            self.assertIn(row["command"], {cmd.value for cmd in LeagueCommand})
            self.assertIn(row["to"], {"J2", "J3", "JFL"})
        # the visual core jumps straight over the J3 trial slot
        self.assertEqual(by_guest["illustrious_core"], {LeagueCommand.PROMOTE_JFL_TO_J2.value})
        self.assertIn(LeagueCommand.PROMOTE_JFL_TO_J3.value, by_guest["dense_ffn_jp"])
        self.assertIn(LeagueCommand.PROMOTE_J3_TO_J2.value, by_guest["dense_ffn_jp"])

    def test_visual_phase_fishes_the_rendering_core_before_the_text_guests(self) -> None:
        visual = next(phase for phase in self.result["phases"] if phase["phase"] == "visual_focus")
        order = [row["guest_id"] for row in visual["hits"]]
        self.assertEqual(order[0], "illustrious_core")
        row = visual["hits"][0]
        self.assertEqual(row["tier_before"], "JFL")
        self.assertEqual(row["tier_after"], "J2")
        self.assertTrue(row["job"])

    def test_scheduler_visits_all_three_coprocessor_modes(self) -> None:
        histogram = self.result["summary"]["mode_histogram"]
        for mode in (CoprocessorMode.CO_EVOLVE_IDLE, CoprocessorMode.CROSS_MOE_EXEC,
                     CoprocessorMode.DIRECT_MULTIMODAL_GEN):
            self.assertGreater(histogram.get(mode.value, 0), 0, f"{mode.value} never ran")

    def test_j2_swap_off_leaves_trial_guests_in_ram(self) -> None:
        result = firing.run_simulation(j2_swap=False)
        self.assertFalse(result["summary"]["j2_swap"])
        notes = [
            row for phase in result["phases"] for row in phase["hits"]
            if row["note"] == "j2_swap off: stays in the J3 RAM trial slot"
        ]
        self.assertGreaterEqual(len(notes), 3)
        self.assertTrue(all(row["job"] is None for row in notes))
        self.assertEqual(
            {row["guest_id"] for row in notes}, {"dense_ffn_jp"}
        )

    def test_cli_emits_parseable_json_and_a_human_report(self) -> None:
        payload = run_json(firing, ["--json", "--quiet"])
        self.assertEqual(payload["final_tiers"], self.result["final_tiers"])
        plain = io.StringIO()
        with contextlib.redirect_stdout(plain):
            self.assertEqual(firing.main([]), 0)
        text = plain.getvalue()
        self.assertIn("final tiers", text)
        self.assertIn("league PROMOTE_JFL_TO_J2", text)
        quiet = io.StringIO()
        with contextlib.redirect_stdout(quiet):
            self.assertEqual(firing.main(["--quiet"]), 0)
        self.assertEqual(quiet.getvalue(), "")


# --------------------------------------------------------------------------- #
# teacher cache
# --------------------------------------------------------------------------- #
class TeacherCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_pipe_cache_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.cache = cls.tmp / "cache.safetensors"
        cls.report = run_json(extract_teacher, ["--out", str(cls.cache), *CACHE_ARGS, "--json"])

    def test_builtin_pairs_produce_variable_length_anchor_rows(self) -> None:
        self.assertEqual(len(extract_teacher.BUILTIN_PAIRS), 10)
        self.assertEqual(self.report["pairs"], 10)
        self.assertEqual(self.report["samples"], 10)
        tokens, width = self.report["shapes"]["hidden"][1:]
        self.assertEqual(self.report["shapes"]["hidden"][0], 1)
        self.assertGreaterEqual(tokens, 3)
        self.assertLessEqual(tokens, 12)
        self.assertEqual(width, 64)
        self.assertEqual(self.report["shapes"]["target_prompt_embeds"], [1, 12, 32])
        self.assertEqual(self.report["shapes"]["target_pooled"], [1, 16])
        self.assertGreater(len(self.report["sequence_lengths"]), 1)

    def test_cache_is_exactly_one_safetensors_file(self) -> None:
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["cache.safetensors"])
        self.assertEqual(Path(self.report["written"]).name, "cache.safetensors")
        self.assertGreater(self.report["bytes"], 0)
        buffer = ExperienceReplay.load(self.cache)
        self.assertEqual(buffer.stats()["size"], 10)
        self.assertEqual(buffer.stats()["kinds"], {"sdxl_cond": 10})

    def test_dry_run_writes_nothing(self) -> None:
        empty_dir = self.tmp / "unused"
        report = run_json(
            extract_teacher,
            ["--out", str(empty_dir / "cache.safetensors"), "--dry-run", *CACHE_ARGS, "--json"],
        )
        self.assertTrue(report["dry_run"])
        self.assertIsNone(report["written"])
        self.assertFalse(empty_dir.exists())

    def test_output_must_be_safetensors(self) -> None:
        with self.assertRaises(SystemExit):
            extract_teacher.main(["--out", str(self.tmp / "cache.json"), *CACHE_ARGS])

    def test_real_backends_refuse_without_the_model_load_opt_in(self) -> None:
        with self.assertRaises(SystemExit) as gate:
            extract_teacher.main(["--anchor-backend", "qwen", "--dry-run"])
        self.assertIn("--allow-model-load", str(gate.exception))
        with self.assertRaises(SystemExit) as phase2:
            extract_teacher.main(
                ["--teacher-backend", "clip", "--dry-run", "--allow-model-load"]
            )
        self.assertIn("Phase 2", str(phase2.exception))

    def test_missing_pair_file_fails_loudly(self) -> None:
        with self.assertRaises(SystemExit):
            extract_teacher.main(["--pairs", str(self.tmp / "nope.jsonl")])

    def test_jsonl_pairs_are_consumed_as_is(self) -> None:
        pairs = self.tmp / "pairs.jsonl"
        pairs.write_text(
            json.dumps({"jp": "灯台と夜の海", "tags": "lighthouse, night sea"}) + "\n"
            + "# comment line\n"
            + json.dumps({"jp": "砂漠の三日月", "tags": "desert, crescent moon"}) + "\n",
            encoding="utf-8",
        )
        report = run_json(extract_teacher, ["--pairs", str(pairs), "--dry-run", *CACHE_ARGS, "--json"])
        self.assertEqual(report["pairs"], 2)
        self.assertEqual(report["samples"], 2)

    def test_teacher_core_report_reads_the_core_from_the_environment(self) -> None:
        core = self.tmp / "synthetic-illustrious.safetensors"
        write_safetensors(
            core,
            {
                "model.diffusion_model.input_blocks.0.0.conv.weight": ("F32", (4, 4), b"\x01" * 64),
                "first_stage_model.encoder.down.0.conv.weight": ("F16", (4, 4), b"\x02" * 32),
                "conditioner.embedders.0.transformer.text_model.embeddings.word_embeddings.weight": (
                    "F16",
                    (16, 8),
                    b"\x03" * 256,
                ),
                "conditioner.embedders.1.model.text_projection": ("F16", (8,), b"\x04" * 16),
            },
            metadata={"format": "pt"},
        )
        with mock.patch.dict(os.environ, {"JFL_SUBMODEL_PATH": str(core)}):
            row = extract_teacher.teacher_core_report(os.environ.get("JFL_SUBMODEL_PATH"))
        self.assertTrue(row["present"])
        self.assertEqual(set(row["core_gib"]), {"unet", "vae"})
        self.assertEqual(row["clip_dropped"]["clip_l"]["tensors"], 1)
        self.assertEqual(row["clip_dropped"]["clip_open_clip"]["tensors"], 1)
        dropped_bytes = sum(part["bytes"] for part in row["clip_dropped"].values())
        self.assertEqual(dropped_bytes, 256 + 16)
        self.assertEqual(row["file"], core.name)
        self.assertGreaterEqual(row["total_gib"], 0.0)
        self.assertEqual(row["note"], "header only; no weight tensor was read")
        with mock.patch.dict(os.environ, {}, clear=True):
            absent = extract_teacher.teacher_core_report(os.environ.get("JFL_SUBMODEL_PATH"))
        self.assertFalse(absent["present"])


# --------------------------------------------------------------------------- #
# Stage A training -> the single interface file
# --------------------------------------------------------------------------- #
class StageATrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_pipe_train_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.cache = cls.tmp / "cache.safetensors"
        run_json(extract_teacher, ["--out", str(cls.cache), *CACHE_ARGS, "--json"])
        cls.out_dir = cls.tmp / "if"
        cls.report = run_json(
            train_stage_a,
            ["--cache", str(cls.cache), "--out-dir", str(cls.out_dir), *TRAIN_ARGS, "--json"],
        )

    def test_loss_actually_drops(self) -> None:
        self.assertTrue(self.report["improved"])
        self.assertLess(self.report["loss_last"], self.report["loss_first"])
        self.assertEqual(self.report["steps"], 20)
        self.assertEqual(self.report["feed_samples"], 7)
        self.assertEqual(self.report["replay_primed"], 3)
        # the CLI report keeps only the head of the curve; loss_first/last span all steps
        self.assertEqual(len(self.report["loss_curve"]), 12)

    def test_interface_starts_as_an_exact_identity(self) -> None:
        self.assertTrue(self.report["initial_zero"]["all_zero"], self.report["initial_zero"])

    def test_output_dir_holds_exactly_one_file(self) -> None:
        self.assertEqual(self.report["sidecars"], [])
        self.assertEqual(sorted(p.name for p in self.out_dir.iterdir()), ["if_lora.safetensors"])
        self.assertEqual(Path(self.report["interface_file"]).name, "if_lora.safetensors")
        self.assertGreater(self.report["interface_bytes"], 0)

    def test_all_four_regions_are_present_in_the_one_file(self) -> None:
        self.assertEqual(self.report["regions"], ["anchor_lora", "bridge", "coactivation", "guest_lora"])
        self.assertGreater(self.report["n_tensors"], 10)
        self.assertEqual(self.report["coactivation_guests"], ["illustrious_core"])

    def test_compat_header_matches_the_cache_pair(self) -> None:
        header = self.report["header"]
        self.assertEqual(header["format_version"], FORMAT_VERSION)
        self.assertEqual(header["anchor_family"], "qwen")
        self.assertEqual(header["anchor_dim"], 64)
        self.assertEqual(header["guest_family"], "sdxl_core")
        self.assertEqual(header["guest_kind"], "iterative_gen")
        self.assertEqual(header["guest_dim"], 32)
        self.assertEqual(header["bridge_kind"], "sdxl_cond")
        self.assertEqual(header["lora_rank"], 4)
        self.assertTrue(self.report["compat_hash"])
        self.assertEqual(
            {k: self.report["dims"][k] for k in ("anchor_dim", "prompt_dim", "pooled_dim", "n_prompt_tokens")},
            {"anchor_dim": 64, "prompt_dim": 32, "pooled_dim": 16, "n_prompt_tokens": 12},
        )

    def test_rw_arena_generation_advanced_during_evolution(self) -> None:
        slot = self.report["arena_slot"]
        self.assertEqual(slot["location"], "J3")
        self.assertGreater(slot["generation"], 1)
        self.assertGreater(self.report["final_step"]["patched_bytes"], 0)
        self.assertGreater(self.report["replay_after"]["size"], 0)

    def test_align_flag_reports_a_smaller_residual(self) -> None:
        report = run_json(
            train_stage_a,
            ["--cache", str(self.cache), "--out-dir", str(self.tmp / "aligned"),
             "--align", *TRAIN_ARGS, "--json"],
        )
        align = report["align"]
        self.assertEqual(align["method"], "ridge_lstsq")
        self.assertEqual(align["seeded"], ["deform"])
        self.assertEqual(align["baseline"], "identity_alignment")
        self.assertLess(align["residual_after"], 1e-6)
        # pre-alignment seeds weights only: alpha stays 0, so the interface is still an identity
        self.assertTrue(report["initial_zero"]["all_zero"], report["initial_zero"])
        self.assertEqual(sorted(p.name for p in (self.tmp / "aligned").iterdir()), ["if_lora.safetensors"])

    def test_arena_j2_moves_the_interface_into_rw_vram(self) -> None:
        report = run_json(
            train_stage_a,
            ["--cache", str(self.cache), "--out-dir", str(self.tmp / "j2"),
             "--arena-j2", *TRAIN_ARGS, "--json"],
        )
        self.assertEqual(report["arena_slot"]["location"], "J2")

    def test_generous_write_budget_is_recorded_on_the_j3_window(self) -> None:
        report = run_json(
            train_stage_a,
            ["--cache", str(self.cache), "--out-dir", str(self.tmp / "budgeted"),
             "--j3-write-budget", str(2 * 1024 * 1024), *TRAIN_ARGS, "--json"],
        )
        self.assertTrue(report["improved"])
        budget = report["arena"]["j3"]["budget"]
        self.assertEqual(budget["window_bytes"], 2 * 1024 * 1024)
        self.assertEqual(budget["rejected_count"], 0)
        self.assertGreater(budget["used_bytes"], 0)

    def test_dry_write_budget_refuses_the_first_commit(self) -> None:
        with self.assertRaises(BudgetExceededError):
            train_stage_a.main(
                ["--cache", str(self.cache), "--out-dir", str(self.tmp / "starved"),
                 "--j3-write-budget", "4096", "--steps", "3"]
            )

    def test_out_file_must_be_a_bare_safetensors_name(self) -> None:
        for bad in ("nested/if.safetensors", "if.bin"):
            with self.assertRaises(SystemExit):
                train_stage_a.main(
                    ["--cache", str(self.cache), "--out-dir", str(self.tmp / "bad"),
                     "--out-file", bad, "--steps", "1"]
                )

    def test_reload_rejects_a_foreign_anchor_family(self) -> None:
        path = self.out_dir / "if_lora.safetensors"
        header = BidirectionalInterfaceLoRA.inspect(path)
        self.assertEqual(header["meta"]["anchor_family"], "qwen")
        expect = dict(build_expect("qwen", "illustrious-core", header))
        expect["anchor_family"] = "gpt_oss"
        with self.assertRaises(IncompatibleInterfaceError):
            BidirectionalInterfaceLoRA.load(path, expect=expect)


# --------------------------------------------------------------------------- #
# ComfyUI node: contract, live call, guards
# --------------------------------------------------------------------------- #
def result_path(result: dict) -> str:
    """The interface path the node says is current (unchanged unless it evolved)."""
    return str(result["updated_if_lora"])



class ComfyNodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_pipe_node_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cache = cls.tmp / "cache.safetensors"
        run_json(extract_teacher, ["--out", str(cache), *CACHE_ARGS, "--json"])
        run_json(train_stage_a, ["--cache", str(cache), "--out-dir", str(cls.tmp / "if"),
                                 *TRAIN_ARGS, "--json"])
        cls.if_lora = cls.tmp / "if" / "if_lora.safetensors"
        cls.result = apply_bridge(
            llm_model="qwen",
            image_core="illustrious-core",
            if_lora=str(cls.if_lora),
            prompt="灯台と夜の海",
            image_height=6,
            image_width=7,
        )
        cls.log = json.loads(cls.result["promotion_log"])

    def test_node_pack_registers_one_node_with_four_typed_outputs(self) -> None:
        self.assertEqual(xmoe_rw_node.NODE_CLASS_MAPPINGS, {NODE_NAME: XmoeRwInterfaceBridge})
        self.assertEqual(xmoe_rw_node.NODE_DISPLAY_NAME_MAPPINGS[NODE_NAME], DISPLAY_NAME)
        self.assertEqual(CATEGORY, "XMOE_RW/Bridge")
        self.assertEqual(XmoeRwInterfaceBridge.FUNCTION, "apply")
        self.assertEqual(XmoeRwInterfaceBridge.RETURN_TYPES, ("CONDITIONING", "IMAGE", "STRING", "STRING"))
        self.assertEqual(
            XmoeRwInterfaceBridge.RETURN_NAMES,
            ("conditioning", "image", "updated_if_lora", "promotion_log"),
        )
        spec = XmoeRwInterfaceBridge.INPUT_TYPES()
        self.assertEqual(
            sorted(spec["required"]), ["if_lora", "image_core", "llm_model", "prompt"]
        )
        for option in ("train_if", "promote_threshold", "j2_swap", "confident_threshold", "evolve_steps"):
            self.assertIn(option, spec["optional"])

    def test_conditioning_is_the_standard_comfy_pair(self) -> None:
        conditioning = self.result["conditioning"]
        self.assertEqual(len(conditioning), 1)
        embeds, options = conditioning[0]
        self.assertEqual(tuple(embeds.shape), (1, 12, 32))
        self.assertEqual(list(options), ["pooled_output"])
        self.assertEqual(tuple(options["pooled_output"].shape), (1, 16))
        self.assertTrue(bool(embeds.abs().sum() > 0))

    def test_preview_image_shape_and_range(self) -> None:
        image = self.result["image"]
        self.assertEqual(tuple(image.shape), (1, 6, 7, 3))
        self.assertGreaterEqual(float(image.min()), 0.0)
        self.assertLessEqual(float(image.max()), 1.0)

    def test_promotion_log_carries_header_confidence_and_promotion(self) -> None:
        self.assertEqual(self.log["node"], NODE_NAME)
        self.assertEqual(self.log["if_lora"], "if_lora.safetensors")
        self.assertTrue(self.log["compat_hash"])
        self.assertEqual(self.log["header"]["guest_family"], "sdxl_core")
        self.assertEqual(self.log["promotion"]["guest_id"], "illustrious_core")
        self.assertEqual(self.log["promotion"]["tier_after"], "J2")
        self.assertEqual(
            [row["command"] for row in self.log["promotion"]["commands"]],
            [LeagueCommand.PROMOTE_JFL_TO_J2.value],
        )
        self.assertTrue(self.log["promotion"]["fired_anchor_keys"])
        self.assertEqual(self.log["j2"]["mode_hint"], "DIRECT_MULTIMODAL_GEN")
        self.assertEqual(self.log["paths_are_inputs_only"]["image_core"], "illustrious-core")

    def test_unseen_prompt_is_routed_to_teacher_search(self) -> None:
        confidence = self.log["confidence"]
        self.assertFalse(confidence["known"])
        self.assertEqual(confidence["mode"], CONFIDENCE_SEARCH)
        self.assertFalse(self.log["evolution"]["performed"])
        self.assertEqual(result_path(self.result), str(self.if_lora.resolve()))

    def test_train_if_rewrites_exactly_one_evolved_file(self) -> None:
        grown = self.tmp / "grown"
        result = apply_bridge(
            llm_model="qwen",
            image_core="illustrious-core",
            if_lora=str(self.if_lora),
            prompt="雪原を歩く旅人と狼",
            train_if=True,
            evolve_steps=6,
            image_height=4,
            image_width=5,
            out_dir=str(grown),
        )
        log = json.loads(result["promotion_log"])
        evolution = log["evolution"]
        self.assertTrue(evolution["performed"])
        self.assertEqual(evolution["steps"], 6)
        self.assertLess(evolution["loss_last"], evolution["loss_first"])
        self.assertEqual(evolution["arena_location"], "J2")
        self.assertGreater(evolution["arena_generation"], 1)
        updated = Path(result["updated_if_lora"])
        self.assertEqual(updated.parent, grown)
        self.assertEqual(sorted(p.name for p in grown.iterdir()), [updated.name])
        self.assertTrue(updated.name.startswith("if_lora.step"))
        self.assertNotEqual(str(updated), str(self.if_lora))
        header = BidirectionalInterfaceLoRA.inspect(updated)
        self.assertEqual(header["meta"]["evolution_step"], 26)
        self.assertEqual(header["compat_hash"], self.log["compat_hash"])

    def test_node_class_apply_returns_the_four_outputs_in_order(self) -> None:
        row = XmoeRwInterfaceBridge().apply(
            llm_model="qwen",
            image_core="illustrious-core",
            if_lora=str(self.if_lora),
            prompt="月明かりの廃墟と蔓草",
            image_height=4,
            image_width=4,
        )
        self.assertEqual(len(row), 4)
        self.assertEqual(tuple(row[1].shape), (1, 4, 4, 3))
        self.assertEqual(json.loads(row[3])["node"], NODE_NAME)

    def test_missing_interface_file_is_reported_clearly(self) -> None:
        with self.assertRaises(IncompatibleInterfaceError) as ctx:
            apply_bridge(
                llm_model="qwen",
                image_core="illustrious-core",
                if_lora=str(self.tmp / "absent.safetensors"),
                prompt="x",
            )
        self.assertIn("if_lora not found", str(ctx.exception))

    def test_wrong_anchor_family_is_caught_before_the_forward_pass(self) -> None:
        header, problems = precheck(
            llm_model="gpt_oss", image_core="illustrious-core", if_lora=str(self.if_lora)
        )
        self.assertEqual(header["meta"]["anchor_family"], "qwen")
        self.assertEqual(problems, ["anchor_family='qwen' but the running pair needs 'gpt_oss'"])

    def test_cross_model_bridge_file_is_rejected_by_the_image_node(self) -> None:
        cross = self.tmp / "cross_bridge.safetensors"
        BidirectionalInterfaceLoRA(
            64,
            24,
            lora_rank=4,
            anchor_family="qwen",
            guest_family="gpt_oss",
            guest_kind="moe_expert",
        ).save(cross)
        header, problems = precheck(
            llm_model="qwen", image_core="illustrious-core", if_lora=str(cross)
        )
        self.assertEqual(header["meta"]["bridge_kind"], "zero_init")
        joined = "; ".join(problems)
        for key in ("guest_family", "guest_kind", "bridge_kind"):
            self.assertIn(f"{key}=", joined)
        self.assertIn("this node drives an image core", joined)
        with self.assertRaises(IncompatibleInterfaceError):
            apply_bridge(
                llm_model="qwen",
                image_core="illustrious-core",
                if_lora=str(cross),
                prompt="テレポートする剣士",
            )

    def test_evolved_output_directory_comes_from_the_environment(self) -> None:
        target = self.tmp / "env_out"
        with mock.patch.dict(os.environ, {"XMOE_RW_IF_OUT": str(target)}, clear=False):
            self.assertEqual(default_out_dir(), target)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertTrue(str(default_out_dir()).endswith("output/xmoe_rw"))

    def test_build_expect_falls_back_to_the_header_for_unknown_names(self) -> None:
        header = BidirectionalInterfaceLoRA.inspect(self.if_lora)
        expect = build_expect("qwen-anchor-125b", "some-core", header)
        self.assertEqual(expect["anchor_family"], "qwen")
        self.assertEqual(expect["guest_family"], "sdxl_core")
        self.assertEqual(expect["guest_kind"], "iterative_gen")
        self.assertEqual(expect["anchor_dim"], 64)
        self.assertEqual(verify_compat(header["meta"], expect), [])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
