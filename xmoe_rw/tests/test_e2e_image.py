"""Text to PNG end to end: a mocked 8002 service, a synthetic core, real files.

Commit 7 wires four things that used to live in separate scripts into one
command: an optional text service on the other GPUs, the cross-model
conditioning path, a multi-step sampler, and the real VAE decode written out as
a PNG.  Nothing here touches a GPU: ``--dry-run`` builds its own synthetic
Illustrious-shaped container, and the service is a loopback stub, so the whole
pipeline -- including the HTTP contract with 8002 -- runs offline.

Covered:

* an untrained interface leaves the RW-ON and RW-OFF draws bit-identical, while
  still producing two valid, finite PNGs on disk;
* a trained (perturbed) single-file interface changes the latents and is
  reported as loaded, with a non-zero guest delta;
* ``clip_baseline`` draws one image, reports no interface, and states openly
  that it never loaded the checkpoint's CLIP tensors;
* the 8002 contract: ``/v1/models`` + ``/v1/chat/completions`` only (the real
  server has no ``/v1/embeddings``), tag expansion reaching ``prompt_used``, and
  a graceful fallback when the service answers badly or is unreachable;
* the memory / full-GPU gates refuse before any weight byte is opened, and a
  dry run never queries CUDA at all.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments" / "comfy_bridge"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch  # noqa: E402

import generate_e2e_image as e2e  # noqa: E402
import verify_illustrious_unit as U  # noqa: E402
from xmoe_rw import llm_client, png_io  # noqa: E402

DRAW_SIDE = 16
STUB_TAGS = "1girl, harbor, dawn light, blue_sky"


def _run_cli(argv: List[str]) -> tuple[int, Dict[str, Any], Path]:
    """Run ``main`` in a private temp dir and hand back (code, report, dir)."""
    tmp = Path(tempfile.mkdtemp(prefix="xmoe_e2etest_"))
    out_dir = tmp / "png"
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            code = e2e.main([*argv, "--out-dir", str(out_dir), "--json-out", str(tmp / "rep.json")])
        report = json.loads(buffer.getvalue())
    except Exception:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return code, report, tmp


class _StubHandler(BaseHTTPRequestHandler):
    server_version = "xmoe-8002-stub/1.0"
    routes: Dict[str, Any] = {}
    seen: List[str] = []

    def _reply(self, path: str) -> None:
        type(self).seen.append(path)
        spec = type(self).routes.get(path)
        if spec is None:
            self._send(404, {"error": {"message": "not found"}})
            return
        status, payload = spec if isinstance(spec, tuple) else (200, spec)
        self._send(status, payload)

    def _send(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        self._reply(self.path)

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            json.loads(self.rfile.read(length).decode("utf-8"))
        self._reply(self.path.split("?")[0])

    def log_message(self, *args: Any) -> None:  # silence the stub
        return


class E2eBridgeRwUntrainedTests(unittest.TestCase):
    """The default mode with no ``--iface``: two identical draws, two real PNGs."""

    code: int = -1
    report: Dict[str, Any] = {}
    tmp: Path = Path(".")
    out_dir: Path = Path(".")

    @classmethod
    def setUpClass(cls) -> None:
        cls.code, cls.report, cls.tmp = _run_cli(
            [
                "--dry-run",
                "--cond-mode",
                "bridge_rw",
                "--steps",
                "4",
                "--seed",
                "11",
                "--prompt",
                "a quiet harbor at dawn",
            ]
        )
        cls.out_dir = Path(cls.report["output_dir"])

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_cli_succeeds_offline(self) -> None:
        self.assertEqual(self.code, e2e.EXIT_OK)
        self.assertTrue(self.report["ok"], msg=str(self.report["problems"]))
        self.assertEqual(self.report["problems"], [])
        self.assertEqual(self.report["mode"], "dry-run")
        self.assertEqual(self.report["device"], "cpu")
        self.assertEqual(self.report["cond_mode"], "bridge_rw")
        self.assertEqual(self.report["dtype"], "torch.float32")
        # the synthetic container stands in for the 4.8 GiB real one
        fixture = self.report["fixture"]
        self.assertEqual(fixture["n_unet"], 230)
        self.assertEqual(fixture["n_vae"], 124)
        self.assertEqual(fixture["n_clip"], 6)
        self.assertEqual(self.report["checkpoint"], "synthetic.safetensors")

    def test_two_draws_written_as_valid_png_files(self) -> None:
        self.assertEqual(self.report["files"], ["rw_off.png", "rw_on.png", "synthetic.safetensors"])
        draws = {row["name"]: row for row in self.report["draws"]}
        self.assertEqual(sorted(draws), ["rw_off", "rw_on"])
        for name, row in draws.items():
            self.assertEqual(row["steps"], 4)
            self.assertTrue(row["latent_finite"], msg=name)
            self.assertEqual(row["image_shape"], [1, 3, DRAW_SIDE, DRAW_SIDE])
            self.assertTrue(row["image_finite"], msg=name)
            self.assertEqual(row["png"]["path"], f"{name}.png")
            self.assertTrue(row["png"]["ok"], msg=str(row["png"]))
            self.assertEqual([row["png"]["width"], row["png"]["height"]], [DRAW_SIDE, DRAW_SIDE])
            self.assertEqual(row["png"]["n_non_finite"], 0)

        pngs = sorted(path.name for path in self.out_dir.glob("*.png"))
        self.assertEqual(pngs, ["rw_off.png", "rw_on.png"])
        for name in pngs:
            path = self.out_dir / name
            self.assertTrue(png_io.png_signature_ok(path))
            self.assertGreater(path.stat().st_size, 0)
            info = png_io.read_png_size(path)
            self.assertTrue(info["ok"], msg=str(info))
            self.assertEqual((info["width"], info["height"], info["channels"]), (DRAW_SIDE, DRAW_SIDE, 3))
            decoded = png_io.decode_png(path)
            self.assertEqual(decoded["n_samples"], DRAW_SIDE * DRAW_SIDE * 3)
            self.assertTrue(0 <= decoded["min"] <= decoded["max"] <= 255)

    def test_untrained_interface_cannot_change_the_drawing(self) -> None:
        compare = self.report["rw_compare"]
        self.assertIsNotNone(compare)
        self.assertFalse(compare["interface_trained"])
        self.assertTrue(compare["expect_identical_when_untrained"])
        self.assertEqual(compare["off_vs_on_latent_max_abs_diff"], 0.0)
        self.assertEqual(compare["off_vs_on_latent_rms_diff"], 0.0)
        interface = self.report["interface"]
        self.assertFalse(interface["loaded"])
        self.assertFalse(interface["trained"])
        self.assertIn("untrained", interface["reason"])

    def test_clip_is_never_loaded_and_conditioning_shapes_are_sdxl(self) -> None:
        conditioning = self.report["conditioning"]
        self.assertFalse(conditioning["clip_loaded"])
        self.assertEqual(conditioning["cond_mode"], "bridge_rw")
        shapes = conditioning["shapes"]
        self.assertEqual(shapes["prompt_embeds"], [1, 77, 24])
        self.assertEqual(shapes["pooled"], [1, 1280])
        self.assertEqual(shapes["time_ids"], [1, 1536])
        self.assertEqual(shapes["h_anchor"][0], 1)
        self.assertEqual(shapes["h_anchor"][2], self.report["anchor_dim"])

    def test_real_vae_mapping_and_scaling_factor(self) -> None:
        vae = self.report["vae"]
        self.assertEqual(vae["n_tensors"], 124)
        self.assertEqual(vae["mapping"]["n_unmapped"], 0)
        self.assertEqual(vae["scaling_factor"], 0.13025)
        self.assertEqual(vae["config"]["latent_channels"], 4)
        self.assertEqual(self.report["vae_down_factor"], 2 ** (len(vae["config"]["block_out_channels"]) - 1))
        self.assertEqual(self.report["draw_size"], [DRAW_SIDE, DRAW_SIDE])

    def test_memory_block_is_run_wide_and_off_budget_free(self) -> None:
        memory = self.report["memory"]
        self.assertEqual([row["step"] for row in memory["step_peaks"]], ["denoise", "decode"])
        self.assertEqual(
            memory["peak_mib"], max(memory["max_allocated_mib"], memory["max_reserved_mib"])
        )
        self.assertTrue(memory["within_budget"])
        self.assertFalse(memory["measured"])
        self.assertIsNone(memory["free_vram_after_mib"])
        self.assertGreater(memory["peak_rss_mib"], 0.0)

    def test_same_seed_and_prompt_reproduce_the_exact_picture(self) -> None:
        """``--seed`` plus the deterministic prompt seeding must be bit-stable.

        The conditioning placeholder is seeded from the prompt text, so the
        prompt is part of the reproducibility contract, and a different seed
        has to produce a genuinely different picture.
        """
        argv = ["--dry-run", "--cond-mode", "bridge_rw", "--steps", "4", "--prompt", "a quiet harbor at dawn"]
        mine = png_io.decode_png(self.out_dir / "rw_on.png")["samples"]

        same_code, same, same_tmp = _run_cli([*argv, "--seed", "11"])
        other_code, other, other_tmp = _run_cli([*argv, "--seed", "27"])
        try:
            self.assertEqual(same_code, e2e.EXIT_OK)
            self.assertEqual(other_code, e2e.EXIT_OK)
            self.assertEqual(png_io.decode_png(Path(same["output_dir"]) / "rw_on.png")["samples"], mine)
            self.assertGreater(
                max(
                    abs(m - n)
                    for m, n in zip(
                        png_io.decode_png(Path(other["output_dir"]) / "rw_on.png")["samples"], mine
                    )
                ),
                0,
            )
        finally:
            shutil.rmtree(same_tmp, ignore_errors=True)
            shutil.rmtree(other_tmp, ignore_errors=True)


class E2eTrainedInterfaceTests(unittest.TestCase):
    """A perturbed single-file interface must actually move the picture."""

    code: int = -1
    report: Dict[str, Any] = {}
    tmp: Path = Path(".")

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_e2etest_iface_"))
        interface = U.build_interface(
            anchor_dim=2048,
            ctx_dim=24,
            prompt_tokens=77,
            lora_rank=8,
            device="cpu",
            dtype=U.TRAIN_DTYPE,
            stage="commit7_e2e_test",
        )
        with torch.no_grad():
            interface.bridge.alpha.fill_(1.0)
            interface.bridge.deform_gain.fill_(0.5)
            interface.guest_lora.up.weight.normal_(0.0, 0.05)
            interface.anchor_lora.up.weight.normal_(0.0, 0.05)
        saved = interface.save(cls.tmp / "iface.safetensors")
        cls.code, cls.report, run_tmp = _run_cli(
            [
                "--dry-run",
                "--cond-mode",
                "bridge_rw",
                "--steps",
                "4",
                "--seed",
                "5",
                "--iface",
                str(saved),
            ]
        )
        cls.run_tmp = run_tmp

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)
        shutil.rmtree(cls.run_tmp, ignore_errors=True)

    def test_interface_is_loaded_from_one_file(self) -> None:
        self.assertEqual(self.code, e2e.EXIT_OK)
        self.assertTrue(self.report["ok"], msg=str(self.report["problems"]))
        interface = self.report["interface"]
        self.assertTrue(interface["loaded"])
        self.assertTrue(interface["trained"])
        self.assertEqual(interface["file"], "iface.safetensors")
        self.assertEqual(interface["format_version"], "xmoe.if_lora.1")
        self.assertEqual(sorted(interface["regions"]), ["anchor_lora", "bridge", "coactivation", "guest_lora"])
        self.assertGreater(interface["n_tensors"], 0)

    def test_trained_interface_changes_latents_and_reaches_the_core(self) -> None:
        compare = self.report["rw_compare"]
        self.assertTrue(compare["interface_trained"])
        self.assertGreater(compare["off_vs_on_latent_max_abs_diff"], 0.0)
        self.assertGreater(compare["off_vs_on_latent_rms_diff"], 0.0)
        self.assertGreater(self.report["guest_delta_on_max_abs"], 0.0)
        self.assertEqual(self.report["files"], ["rw_off.png", "rw_on.png", "synthetic.safetensors"])
        off = Path(self.report["output_dir"]) / "rw_off.png"
        on = Path(self.report["output_dir"]) / "rw_on.png"
        self.assertTrue(png_io.decode_png(off)["ok"])
        self.assertTrue(png_io.decode_png(on)["ok"])

    def test_report_is_written_to_json_out_identically(self) -> None:
        written = json.loads((self.run_tmp / "rep.json").read_text(encoding="utf-8"))
        self.assertEqual(written, self.report)


class E2eClipBaselineTests(unittest.TestCase):
    """Baseline mode: one draw, no interface, and an honest CLIP caveat."""

    code: int = -1
    report: Dict[str, Any] = {}
    tmp: Path = Path(".")

    @classmethod
    def setUpClass(cls) -> None:
        cls.code, cls.report, cls.tmp = _run_cli(
            ["--dry-run", "--cond-mode", "clip_baseline", "--sampler", "euler_a", "--steps", "3"]
        )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_single_baseline_draw(self) -> None:
        self.assertEqual(self.code, e2e.EXIT_OK)
        self.assertTrue(self.report["ok"], msg=str(self.report["problems"]))
        self.assertEqual([row["name"] for row in self.report["draws"]], ["clip_baseline"])
        self.assertEqual(self.report["files"], ["clip_baseline.png", "synthetic.safetensors"])
        self.assertIsNone(self.report["rw_compare"])
        row = self.report["draws"][0]
        self.assertEqual(row["sampler"], "euler_a")
        self.assertTrue(row["png"]["ok"])
        self.assertEqual(self.report["interface"]["loaded"], False)

    def test_clip_caveat_is_stated(self) -> None:
        joined = " ".join(self.report["notes"])
        self.assertIn("clip_baseline never loads the checkpoint's CLIP tensors", joined)
        self.assertIn("deterministic placeholder", joined)
        self.assertFalse(self.report["conditioning"]["clip_loaded"])


class E2eLlmServiceTests(unittest.TestCase):
    """The 8002 contract: models probe plus chat completions, nothing else."""

    server: ThreadingHTTPServer
    base: str = ""
    thread: threading.Thread

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5.0)

    def setUp(self) -> None:
        _StubHandler.seen = []
        _StubHandler.routes = {
            "/v1/models": {"object": "list", "data": [{"id": "iq3_s"}]},
            "/v1/chat/completions": {
                "object": "chat.completion",
                "model": "iq3_s",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": STUB_TAGS},
                        "finish_reason": "stop",
                    }
                ],
            },
        }

    def test_service_expands_the_prompt_and_a_picture_still_lands(self) -> None:
        code, report, tmp = _run_cli(
            [
                "--dry-run",
                "--steps",
                "3",
                "--llm-url",
                self.base,
                "--prompt",
                "a quiet harbor at dawn",
            ]
        )
        try:
            self.assertEqual(code, e2e.EXIT_OK)
            self.assertTrue(report["ok"], msg=str(report["problems"]))
            llm = report["llm"]
            self.assertTrue(llm["requested"])
            self.assertEqual(llm["base_url"], self.base)
            self.assertTrue(llm["probe"]["ok"], msg=str(llm["probe"]))
            self.assertEqual(llm["probe"]["models"], ["iq3_s"])
            self.assertEqual(llm["source"], "llm")
            self.assertEqual(llm["positive"], STUB_TAGS)
            self.assertEqual(llm["tags"], [tag.strip() for tag in STUB_TAGS.split(",")])
            self.assertEqual(report["prompt_used"], STUB_TAGS)
            self.assertEqual(report["files"], ["rw_off.png", "rw_on.png", "synthetic.safetensors"])
            # the service owns 2080 Ti memory and this process owns the 5070:
            # the only calls allowed are the two endpoints the server really has
            self.assertTrue(set(_StubHandler.seen) <= {"/v1/models", "/v1/chat/completions"})
            self.assertIn("/v1/chat/completions", _StubHandler.seen)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_bad_service_answer_falls_back_without_failing_the_draw(self) -> None:
        _StubHandler.routes["/v1/chat/completions"] = (404, {"error": {"message": "not found"}})
        code, report, tmp = _run_cli(["--dry-run", "--steps", "3", "--llm-url", self.base])
        try:
            self.assertEqual(code, e2e.EXIT_OK)
            self.assertTrue(report["ok"], msg=str(report["problems"]))
            self.assertNotEqual(report["llm"]["source"], "llm")
            self.assertEqual(report["prompt_used"], report["prompt"])
            self.assertTrue(set(_StubHandler.seen) <= {"/v1/models", "/v1/chat/completions"})
            self.assertIn("text service answered as", " ".join(report["notes"]))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_unreachable_service_is_offline_safe(self) -> None:
        probe = llm_client.probe("http://127.0.0.1:1", timeout=2.0)
        self.assertFalse(probe["ok"])
        code, report, tmp = _run_cli(
            ["--dry-run", "--steps", "3", "--llm-url", "http://127.0.0.1:1"]
        )
        try:
            self.assertEqual(code, e2e.EXIT_OK)
            self.assertTrue(report["ok"], msg=str(report["problems"]))
            self.assertEqual(report["llm"]["source"], "offline")
            self.assertEqual(report["prompt_used"], report["prompt"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class E2eGateTests(unittest.TestCase):
    """A real draw must refuse loudly before loading anything."""

    def test_dry_run_never_queries_cuda(self) -> None:
        def boom(*args: Any, **kwargs: Any) -> float:
            raise AssertionError("a dry run must not touch CUDA")

        with mock.patch.object(e2e.U, "free_vram_mib", side_effect=boom):
            code, report, tmp = _run_cli(["--dry-run", "--steps", "3"])
        try:
            self.assertEqual(code, e2e.EXIT_OK)
            self.assertTrue(report["ok"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_full_gpu_flag_is_mandatory(self) -> None:
        code, report, tmp = _run_cli(["--device", "cuda", "--prompt", "x"])
        try:
            self.assertEqual(code, e2e.EXIT_ARGS)
            self.assertFalse(report["ok"])
            self.assertTrue(report["refused"])
            self.assertIn("--allow-full-gpu", report["problems"][0])
            self.assertNotIn("fixture", report)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_real_draw_refuses_a_cpu_device(self) -> None:
        code, report, tmp = _run_cli(["--allow-full-gpu", "--device", "cpu", "--prompt", "x"])
        try:
            self.assertEqual(code, e2e.EXIT_ARGS)
            self.assertIn("CUDA device", report["problems"][0])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_low_free_vram_refuses_before_any_weight_is_read(self) -> None:
        with mock.patch.object(e2e.U, "free_vram_mib", return_value=1234.0):
            code, report, tmp = _run_cli(
                ["--allow-full-gpu", "--device", "cuda", "--min-free-mib", "8000", "--prompt", "x"]
            )
        try:
            self.assertEqual(code, e2e.EXIT_LOW_VRAM)
            self.assertEqual(report["free_vram_before_mib"], 1234.0)
            self.assertIn("is the service still live?", report["problems"][0])
            self.assertNotIn("core", report)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_missing_cuda_device_is_reported(self) -> None:
        with mock.patch.object(e2e.U, "free_vram_mib", return_value=None):
            code, report, tmp = _run_cli(["--allow-full-gpu", "--device", "cuda", "--prompt", "x"])
        try:
            self.assertEqual(code, e2e.EXIT_ARGS)
            self.assertIn("no CUDA device visible", report["problems"][0])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_missing_checkpoint_is_named(self) -> None:
        with mock.patch.object(e2e.U, "free_vram_mib", return_value=99999.0):
            code, report, tmp = _run_cli(
                [
                    "--allow-full-gpu",
                    "--device",
                    "cuda",
                    "--checkpoint",
                    str(Path(tempfile.gettempdir()) / "xmoe-absent-checkpoint.safetensors"),
                    "--prompt",
                    "x",
                ]
            )
        try:
            self.assertEqual(code, e2e.EXIT_ARGS)
            self.assertIn(
                "xmoe-absent-checkpoint.safetensors", report["problems"][0]
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_without_out_dir_the_temp_output_is_removed(self) -> None:
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = e2e.main(["--dry-run", "--steps", "3"])
        self.assertEqual(code, e2e.EXIT_OK)
        report = json.loads(buffer.getvalue())
        self.assertIn("removed; pass --keep-temp to keep it", report["output_dir"])


if __name__ == "__main__":
    unittest.main()
