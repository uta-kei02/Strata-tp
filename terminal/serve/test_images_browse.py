"""The model browser and the three drawers behind image generation (serve/images.py): GET /v1/images/browse over a
folder tree of stand-in models, the 400s for a name that tries to walk out of its root, "gpu_policy": "l2_demote"
(the spare card steps down and back on its own while the LLM keeps answering), a single-file checkpoint through a
stand-in python worker, and somebody's ComfyUI through a mock server.  No GPU, no torch, no sd-cli.

    python -m unittest serve.test_images_browse -v
"""
from __future__ import annotations

import base64
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import images as images_api                                        # noqa: E402
from serve import sdxl_worker                                                 # noqa: E402
from serve.frontend import ChatTemplate                                       # noqa: E402
from serve.server import ByteTokenizer, MockEngine, ModelBusy, Service, serve  # noqa: E402
from serve.test_l2_tier import BankEngine                                     # noqa: E402
from serve.test_images import fake_args, image_cfg                            # noqa: E402

FAKE_SD = ROOT / "serve" / "fixtures" / "fake_sd_cli.py"
FAKE_SDXL = ROOT / "serve" / "fixtures" / "fake_sdxl_worker.py"
TEMPLATE = ROOT / "serve" / "chat_template.jinja"
REAL_ARGS = images_api.sd_cli_args

WORKFLOW = {"6": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{prompt}}"}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "{{negative_prompt}}"}},
            "9": {"class_type": "KSampler", "inputs": {"seed": "{{seed}}", "steps": "{{steps}}",
                                                       "cfg": "{{cfg_scale}}"}},
            "10": {"class_type": "EmptyLatentImage", "inputs": {"width": "{{width}}", "height": "{{height}}"}}}


def build_tree(base: Path) -> Path:
    """A models folder as it lives on a drive: checkpoints two levels deep, a GGUF, a ComfyUI workflow, a text file
    that is not a model, and a symlink into a folder outside the root the page must never be able to read."""
    root = base / "ssd"
    (root / "checkpoints" / "v170").mkdir(parents=True, exist_ok=True)   # the same tree, asked for twice
    (root / "workflows").mkdir(parents=True, exist_ok=True)
    (base / "outside").mkdir(parents=True, exist_ok=True)
    (base / "outside" / "evil.safetensors").write_bytes(b"e" * 4096)
    link = root / "link"
    if not link.is_symlink():
        link.symlink_to(base / "outside")
    (root / "checkpoints" / "illustrious.safetensors").write_bytes(b"x" * 2048)
    (root / "checkpoints" / "v170" / "deeper.safetensors").write_bytes(b"y" * 1024)
    (root / "qwen-image.gguf").write_bytes(b"z" * 4096)
    (root / "workflows" / "txt2img.json").write_text(json.dumps(WORKFLOW), encoding="utf-8")
    (root / "notes.txt").write_text("not a model at all")
    return root


def browse_cfg(d: Path, **roots_kw) -> dict:
    """An "images" section that offers a folder: the stand-in sd-cli beside a python venv and a ComfyUI server, so
    one server can draw every kind of file the browser lists."""
    ssd = build_tree(d)
    (d / "plain").mkdir(parents=True, exist_ok=True)
    extra = image_cfg(str(d / "plain"))                       # stand-in sd-cli: its exe, its tensors, an out_dir
    roots = [{"id": "ssd", "label": "SSD models", "path": str(ssd), "gpu_policy": "keep", **roots_kw},
             {"id": "hdd", "label": "HDD models", "path": str(d / "not-mounted-hdd")}]
    return {"runner": "sd-cli", "out_dir": extra["out_dir"], "keep_files": 3, "python": sys.executable,
            "worker": str(FAKE_SDXL), "exe": extra["exe"], "vae": extra["vae"], "llm": extra["llm"],
            "backend": "vulkan", "quant": "Q8_0", "browse_roots": roots,
            "profiles": {"deep": str(ssd / "checkpoints" / "v170" / "deeper.safetensors")}}


class Folders(unittest.TestCase):
    """The browser itself: one level at a time, what it lists, what it refuses, and which runner a pick chooses."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.cfg = browse_cfg(self.d)
        self.browser = images_api.ModelBrowser(self.cfg["browse_roots"], self.cfg["profiles"],
                                               defaults=self.cfg, default_model="qwen-image-2.1-turbo")

    def tearDown(self):
        self.tmp.cleanup()

    def test_one_level_and_only_one(self):
        out = self.browser.browse()
        self.assertEqual(out["root"], "ssd")                       # the first folder that is there
        self.assertEqual([x["name"] for x in out["dirs"]], ["checkpoints", "link", "workflows"])
        self.assertEqual([x["name"] for x in out["files"]], ["qwen-image.gguf"])   # notes.txt is not a model
        self.assertEqual(out["files"][0]["size_bytes"], 4096)
        self.assertEqual(out["files"][0]["suggested_backend"], "sd-cli")
        self.assertEqual(out["parent_subpath"], None)
        self.assertEqual(out["breadcrumbs"], [{"label": "SSD models", "subpath": ""}])
        self.assertFalse(out["truncated"])
        deep = self.browser.browse(subpath="checkpoints")
        self.assertEqual([x["name"] for x in deep["files"]], ["illustrious.safetensors"])
        self.assertEqual(deep["files"][0]["suggested_backend"], "sdxl_python")
        self.assertEqual(deep["parent_subpath"], "")
        self.assertEqual([c["subpath"] for c in deep["breadcrumbs"]], ["", "checkpoints"])
        deeper = self.browser.browse(subpath="checkpoints/v170")
        self.assertEqual(deeper["parent_subpath"], "checkpoints")
        self.assertEqual([x["name"] for x in deeper["files"]], ["deeper.safetensors"])

    def test_a_folder_that_is_not_mounted_lists_as_unavailable(self):
        out = self.browser.browse("hdd")
        self.assertFalse(out["available"])
        self.assertEqual((out["dirs"], out["files"]), ([], []))
        self.assertEqual([(r["id"], r["available"]) for r in out["roots"]], [("ssd", True), ("hdd", False)])
        # the page never learns where anything lives: no path, absolute or otherwise, is in the listing at all
        self.assertNotIn(str(self.d), json.dumps(out))
        self.assertTrue(all("/" not in r["label"] for r in out["roots"]))

    def test_a_name_that_walks_out_of_the_folder_is_refused(self):
        for bad in ("..", "../outside", "/etc/passwd", "checkpoints/../..", "link", "link/evil.safetensors",
                    "./checkpoints", "checkpoints//", "notes.txt/../qwen-image.gguf"):
            with self.subTest(bad=bad):
                with self.assertRaises(images_api.ImageRequestError):
                    self.browser.browse(subpath=bad)
                with self.assertRaises(images_api.ImageRequestError):
                    self.browser.pick(f"browse:ssd/{bad}")
        with self.assertRaises(images_api.ImageRequestError):
            self.browser.browse("nosuchroot")
        with self.assertRaises(images_api.ImageRequestError):
            self.browser.pick("browse:nosuchroot/checkpoints/illustrious.safetensors")
        with self.assertRaises(images_api.ImageRequestError):
            self.browser.pick({"root": "ssd", "rel_path": str(self.d / "ssd" / "qwen-image.gguf")})
        with self.assertRaises(images_api.ImageRequestError):
            self.browser.pick("browse:ssd/not-a-model.txt")

    def test_the_hdd_folder_refuses_a_draw_until_it_is_mounted(self):
        with self.assertRaises(images_api.ImageRequestError):
            self.browser.pick("browse:hdd/whatever.gguf")

    def test_which_program_draws(self):
        """The request's own backend, then the folder's, then the extension, then the server's default."""
        sd = self.browser.pick("browse:ssd/qwen-image.gguf")
        self.assertEqual((sd["backend"], sd["cfg"]["diffusion_model"][-len("qwen-image.gguf"):]),
                         ("sd-cli", "qwen-image.gguf"))
        py = self.browser.pick("browse:ssd/checkpoints/illustrious.safetensors")
        self.assertEqual((py["backend"], py["cfg"]["checkpoint"].endswith(".safetensors")), ("sdxl_python", True))
        wf = self.browser.pick("browse:ssd/workflows/txt2img.json")
        self.assertEqual((wf["backend"], wf["cfg"]["workflow"].endswith(".json")), ("comfy_api", True))
        forced = self.browser.pick("browse:ssd/checkpoints/illustrious.safetensors", backend="sd-cli")
        self.assertEqual(forced["backend"], "sd-cli")
        with self.assertRaises(images_api.ImageRequestError):
            self.browser.pick("browse:ssd/qwen-image.gguf", backend="notarunner")
        named = self.browser.pick("deep")
        self.assertEqual((named["backend"], named["label"]), ("sdxl_python", "deep"))
        # nothing browsed: this server's own model, exactly as before browse_roots existed
        own = self.browser.pick(None)
        self.assertEqual((own["backend"], own["path"], own["label"]), ("sd-cli", None, "qwen-image-2.1-turbo"))

    def test_a_folder_can_change_the_program_and_the_card(self):
        cfg = browse_cfg(self.d / "second")
        cfg["browse_roots"][0]["default_backend"] = "sdxl_python"
        cfg["browse_roots"][0]["gpu_index"] = 1
        browser = images_api.ModelBrowser(cfg["browse_roots"], None, default_backend="sd-cli", defaults=cfg)
        out = browser.browse()
        self.assertEqual(out["roots"][0]["default_backend"], "sdxl_python")
        picked = browser.pick("browse:ssd/qwen-image.gguf")          # the folder wins over the extension guess
        self.assertEqual((picked["backend"], picked["cfg"]["gpu_index"]), ("sdxl_python", 1))

    def test_a_relative_folder_follows_the_config_it_was_written_in(self):
        cfg = images_api.absolute_paths({"browse_roots": [{"id": "ssd", "path": "ssd", "python": "venv/bin/python"}],
                                         "profiles": {"deep": {"path": "ssd/deep.safetensors"}}},
                                        here=str(self.d))
        self.assertEqual(cfg["browse_roots"][0]["path"], os.path.join(str(self.d), "ssd"))
        self.assertEqual(cfg["browse_roots"][0]["python"], os.path.join(str(self.d), "venv/bin/python"))
        self.assertEqual(cfg["profiles"]["deep"]["path"], os.path.join(str(self.d), "ssd/deep.safetensors"))
        self.assertEqual(images_api.absolute_paths({"base_url": "http://127.0.0.1:8188"}, here=str(self.d)),
                         {"base_url": "http://127.0.0.1:8188"})         # a URL is not a path

    def test_a_config_that_registered_nothing_browses_nothing(self):
        quiet = images_api.ModelBrowser(None, None)
        self.assertFalse(quiet)
        with self.assertRaises(images_api.ImageRequestError):
            quiet.browse()
        self.assertEqual(quiet.pick("whatever-we-asked-for")["backend"], "sd-cli")   # "model" is ignored, as it was
        with self.assertRaises(ValueError):
            images_api.ModelBrowser([{"id": "ssd"}])                     # a folder needs a path
        with self.assertRaises(ValueError):
            images_api.ModelBrowser([{"id": "ssd", "path": "/tmp"}, {"id": "ssd", "path": "/tmp"}])


class OverHttp(unittest.TestCase):
    """GET /v1/images/browse and a browsed model through POST /v1/images/generations, over a real socket."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "</think>\n\nok")
        self.svc = Service(self.engine, tok, ChatTemplate(TEMPLATE))
        self.svc.images = images_api.ImageGen(browse_cfg(self.d))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def get(self, path):
        try:
            with urllib.request.urlopen(self.base + path, timeout=30) as r:
                raw, status = r.read(), r.status
        except urllib.error.HTTPError as e:
            with e:
                raw, status = e.read(), e.code
        return status, (json.loads(raw) if raw[:1] in (b"{", b"[") else raw)

    def post(self, body):
        req = urllib.request.Request(self.base + "/v1/images/generations", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                raw, status = r.read(), r.status
        except urllib.error.HTTPError as e:
            with e:
                raw, status = e.read(), e.code
        return status, (json.loads(raw) if raw[:1] in (b"{", b"[") else raw)

    def test_the_page_can_walk_the_folder(self):
        status, out = self.get("/v1/images/browse")
        self.assertEqual(status, 200, out)
        self.assertEqual(out["root"], "ssd")
        self.assertEqual([x["name"] for x in out["dirs"]], ["checkpoints", "link", "workflows"])
        status, deep = self.get("/v1/images/browse?root=ssd&subpath=checkpoints")
        self.assertEqual(status, 200, deep)
        self.assertEqual([x["rel_path"] for x in deep["files"]], ["checkpoints/illustrious.safetensors"])
        status, hdd = self.get("/v1/images/browse?root=hdd")
        self.assertEqual((status, hdd["available"]), (200, False))
        status, bad = self.get("/v1/images/browse?subpath=..")
        self.assertEqual(status, 400, bad)
        self.assertIn("error", bad)
        status, bad = self.get("/v1/images/browse?subpath=/etc/passwd")
        self.assertEqual((status, str(bad["error"]["type"])), (400, "invalid_request_error"))
        status, bad = self.get("/v1/images/browse?root=nope")
        self.assertEqual(status, 400, bad)

    def test_a_browsed_model_draws_and_says_which_program_did_it(self):
        with mock.patch.object(images_api, "sd_cli_args", fake_args):
            status, body = self.post({"prompt": "a fox on a stair", "seed": 5, "n": 2, "size": "512x768",
                                      "model": "browse:ssd/checkpoints/illustrious.safetensors"})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["strata"]["runner"], "sdxl_python")        # a .safetensors is a python checkpoint
        self.assertEqual(body["model"], "SSD models/checkpoints/illustrious.safetensors")
        self.assertEqual(len(body["data"]), 2)
        sys.path.insert(0, str(FAKE_SDXL.parent))
        import fake_sd_cli
        self.assertEqual(base64.b64decode(body["data"][0]["b64_json"]),
                         fake_sd_cli.png(512, 768, 5, "a fox on a stair|"))

    def test_the_request_can_overrule_the_program(self):
        with mock.patch.object(images_api, "sd_cli_args", fake_args):
            status, body = self.post({"prompt": "a lighthouse", "seed": 9, "backend": "sd-cli",
                                      "model": "browse:ssd/checkpoints/illustrious.safetensors"})
        self.assertEqual(status, 200, body)
        self.assertEqual((body["strata"]["runner"], body["strata"]["backend"]), ("sd-cli", "vulkan"))

    def test_a_model_outside_its_folder_is_a_400_before_anything_runs(self):
        for model in ("browse:ssd/link/evil.safetensors", "browse:ssd/../outside/evil.safetensors",
                      {"root": "ssd", "rel_path": "/etc/passwd"}, "browse:nosuch/x.gguf"):
            with self.subTest(model=model):
                status, body = self.post({"prompt": "x", "model": model})
                self.assertEqual(status, 400, body)
                self.assertEqual(body["error"]["type"], "invalid_request_error")

    def test_the_status_page_shows_the_folders_and_their_state(self):
        status, view = self.get("/v1/status")
        self.assertEqual(status, 200, view)
        offer = view["image_generation"]
        self.assertEqual([(r["id"], r["available"]) for r in offer["roots"]], [("ssd", True), ("hdd", False)])
        self.assertIn("sdxl_python", offer["backends"])


class NoBrowser(unittest.TestCase):
    """A plain config (no browse_roots, no profiles): every answer is the one it was before this existed."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "</think>\n\nok"), tok, ChatTemplate(TEMPLATE))
        self.svc.images = images_api.ImageGen(image_cfg(self.tmp.name))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def test_browse_is_a_404_and_the_old_draw_still_works(self):
        try:
            with urllib.request.urlopen(self.base + "/v1/images/browse", timeout=30) as r:
                status, raw = r.status, r.read()
        except urllib.error.HTTPError as e:
            with e:
                status, raw = e.code, e.read()
        self.assertEqual(status, 404)
        with mock.patch.object(images_api, "sd_cli_args", fake_args):
            req = urllib.request.Request(self.base + "/v1/images/generations",
                                         data=json.dumps({"prompt": "a cat", "seed": 3}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                body = json.loads(r.read())
        self.assertEqual(body["strata"]["runner"], "sd-cli")
        self.assertNotIn("roots", json.loads(raw.decode()))


# ---------------------------------------------------------------------------- the spare card, borrowed per draw
DEMOTE_ASK = ("demote", 5200, None, False, True, 30.0)
PROMOTE_ASK = ("promote", None, True, 30.0)


def l2_cfg(d: Path, **root_kw) -> dict:
    """A model folder whose draws borrow the spare card: "gpu_policy": "l2_demote", and the ask the image job
    will send while the LLM keeps answering over its first tier plus L3."""
    cfg = browse_cfg(d)
    cfg["browse_roots"][0].update({"gpu_policy": "l2_demote", "demote_mode": "target",
                                   "target_free_mib": 5200, **root_kw})
    return cfg


class L2Demote(unittest.TestCase):
    """"gpu_policy": "l2_demote": the tier steps down, the picture renders, the tier goes back - and the text
    engine is never asked for anything, so a chat request answers in the middle of a draw."""

    def setUp(self, engine=None, cfg=None):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        tok = ByteTokenizer()
        self.engine = engine if engine is not None else BankEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate(TEMPLATE))
        self.svc.images = images_api.ImageGen(cfg or l2_cfg(self.d))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.engine.loaded = True

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.engine.loaded = False
        self.tmp.cleanup()

    def retier(self, engine):
        """A different tier mock under the same server (a fresh ask log), the way a restart would be."""
        self.engine.loaded = False
        engine.loaded = True
        self.svc.engine = self.engine = engine

    def request(self, path, body=None):
        req = urllib.request.Request(self.base + path,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(req, timeout=120)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            raw = response.read()
            return response.status, (json.loads(raw) if raw[:1] in (b"{", b"[") else raw)

    def draw(self, **body):
        """One picture, out of the folder that asked for the card (sd-cli, so the stand-in runs it)."""
        with mock.patch.object(images_api, "sd_cli_args", fake_args):
            return self.request("/v1/images/generations",
                                {"prompt": "a bridge over fog", "seed": 4, "size": "512x512",
                                 "model": "browse:ssd/qwen-image.gguf", **body})

    def chat(self):
        return self.request("/v1/chat/completions", {"max_tokens": 8, "reasoning_effort": "none",
                                                     "messages": [{"role": "user", "content": "hi"}]})

    def test_a_draw_lends_the_card_and_hands_it_back(self):
        status, body = self.draw()
        self.assertEqual(status, 200, body)
        self.assertEqual(body["strata"]["gpu_policy"], "l2_demote")
        tier = body["strata"]["l2"]
        self.assertEqual((tier["mode"], tier["target_free_mib"]), ("target", 5200))
        self.assertTrue(tier["demote"]["ok"])
        self.assertGreaterEqual(tier["demote"]["free_after_mib"], 5200)
        self.assertTrue(tier["promote"]["ok"])
        self.assertEqual(self.engine.asks, [DEMOTE_ASK, PROMOTE_ASK])
        self.assertEqual(self.engine.state, "active")            # the arena is whole again
        self.assertEqual(sum(self.engine.live), self.engine.banks_total)
        self.assertTrue(self.engine.loaded)                      # nothing was ever unloaded

    def test_a_folder_can_ask_for_the_whole_tier(self):
        self.svc.images = images_api.ImageGen(l2_cfg(self.d, demote_mode="all"))
        status, body = self.draw()
        self.assertEqual(status, 200, body)
        self.assertEqual(self.engine.asks[0], ("demote", 5200, None, True, True, 30.0))
        self.assertEqual(body["strata"]["l2"]["mode"], "all")
        self.assertEqual(self.engine.state, "active")

    def test_partial_is_the_same_ask_as_target(self):
        self.svc.images = images_api.ImageGen(l2_cfg(self.d, demote_mode="partial"))
        status, body = self.draw()
        self.assertEqual(status, 200, body)
        self.assertEqual(self.engine.asks, [DEMOTE_ASK, PROMOTE_ASK])
        self.assertEqual(body["strata"]["l2"]["mode"], "target")

    def test_a_demote_mode_nobody_knows_fails_the_job(self):
        self.svc.images = images_api.ImageGen(l2_cfg(self.d, demote_mode="sideways"))
        status, body = self.draw()
        self.assertEqual(status, 500, body)
        self.assertIn("demote_mode", body["error"]["message"])
        self.assertEqual(self.engine.asks, [])                   # nothing moved, nothing to put back

    def test_the_llm_answers_while_the_card_is_busy(self):
        """The proof the policy exists for: the picture is being rendered, the tier is down, and a chat request
        answers without waiting - the FIFO is not held by an image job under this policy."""
        with mock.patch.dict(os.environ, {"FAKE_SD_SLEEP": "1.5"}):
            box = {}
            drawer = threading.Thread(target=lambda: box.update(result=self.draw()))
            drawer.start()
            time.sleep(0.4)
            t0 = time.monotonic()
            status, answer = self.chat()
            waited = time.monotonic() - t0
            code, tier = self.request("/v1/l2/status")
            drawer.join(120)
        self.assertEqual(status, 200, answer)
        self.assertLess(waited, 1.0, "the chat waited for the picture")
        self.assertEqual(code, 200, tier)
        self.assertEqual(tier["state"], "partial_l3")            # the tier really was down while it answered
        self.assertEqual(box["result"][0], 200, box["result"])
        self.assertEqual(self.engine.state, "active")

    def test_a_tier_that_will_not_fit_in_ram_warns_and_still_draws(self):
        self.retier(BankEngine(ByteTokenizer(), ram_room_mib=100))
        status, body = self.draw()
        self.assertEqual(status, 200, body)
        self.assertFalse(body["strata"]["l2"]["demote"]["ok"])
        self.assertIn("host RAM", body["strata"]["l2"]["demote"]["why"])
        self.assertTrue(body["strata"]["l2"]["promote"]["ok"])
        self.assertEqual(self.engine.state, "active")            # a refusal moved nothing

    def test_a_busy_engine_is_asked_again_until_the_token_boundary_comes(self):
        real, calls = self.svc.l2_demote, []

        def flaky(*args, **kw):
            calls.append(1)
            if len(calls) < 3:
                raise ModelBusy("a request is still being decoded")
            return real(*args, **kw)

        self.svc.l2_demote = flaky
        status, body = self.draw()
        self.assertEqual(status, 200, body)
        self.assertEqual(body["strata"]["l2"]["demote"]["tries"], 3)
        self.assertTrue(body["strata"]["l2"]["demote"]["ok"])

    def test_a_client_that_walks_away_still_hands_the_card_back(self):
        from serve.server import ClientGone
        gen, cancel = self.svc.images, threading.Event()
        job = images_api.parse_request({"prompt": "a bridge", "seed": 4,
                                        "model": "browse:ssd/qwen-image.gguf"}, gen.cfg)

        def busy(*args, **kw):
            self.engine.asks.append(("demote", *args))           # the ask, logged as the engine would
            cancel.set()                                        # the client hung up on the first try
            raise ModelBusy("a request is still being decoded")

        self.svc.l2_demote = busy
        with self.assertRaises(ClientGone):
            with images_api.gpu_turn(self.svc, gen, job, cancel):
                pass
        self.assertEqual(self.engine.asks, [DEMOTE_ASK, PROMOTE_ASK])
        self.assertEqual(self.engine.state, "active")

    def test_a_promote_that_fails_once_is_tried_again(self):
        real, calls = self.svc.l2_promote, []

        def flaky(*args, **kw):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("the engine did not answer the L2 command")
            return real(*args, **kw)

        self.svc.l2_promote = flaky
        status, body = self.draw()
        self.assertEqual(status, 200, body)
        self.assertEqual(body["strata"]["l2"]["promote"]["tries"], 2)
        self.assertTrue(body["strata"]["l2"]["promote"]["ok"])

    def test_a_card_that_keeps_its_room_leaves_the_llm_running(self):
        self.retier(BankEngine(ByteTokenizer(), give_back=False))
        status, body = self.draw()
        self.assertEqual(status, 200, body)
        self.assertFalse(body["strata"]["l2"]["promote"]["ok"])
        self.assertEqual(self.engine.state, "partial_l3")        # the tier stays down, on purpose
        self.assertEqual(self.chat()[0], 200)                    # and the LLM answers anyway

    def test_a_failed_draw_still_hands_the_card_back(self):
        with mock.patch.dict(os.environ, {"FAKE_SD_FAIL": "1"}):
            status, body = self.draw()
        self.assertEqual(status, 500, body)
        self.assertEqual([a[0] for a in self.engine.asks], ["demote", "promote"])
        self.assertEqual(self.engine.state, "active")


class SdxlWorkerBits(unittest.TestCase):
    """serve/sdxl_worker.py's planning helpers, which answer on a machine without torch: the dtype a card can
    actually run, whether that card is big enough for the draw, and what a job file that is not a job costs."""

    def test_auto_takes_the_better_half_the_card_offers(self):
        self.assertEqual(sdxl_worker.choose_dtype("auto", True, True), "bfloat16")
        self.assertEqual(sdxl_worker.choose_dtype("auto", True, False), "float16")
        self.assertEqual(sdxl_worker.choose_dtype("auto", False, False), "float32")
        self.assertEqual(sdxl_worker.choose_dtype(None, True, True), "bfloat16")     # nothing asked = auto

    def test_a_dtype_this_card_cannot_do_falls_back_instead_of_failing(self):
        self.assertEqual(sdxl_worker.choose_dtype("bf16", True, False), "float16")   # no bf16 on this card
        self.assertEqual(sdxl_worker.choose_dtype("fp16", False, False), "float32")  # half on a cpu is not half
        self.assertEqual(sdxl_worker.choose_dtype("fp32", True, True), "float32")
        for bad in ("q4_k", "8bit", "float8"):
            with self.subTest(dtype=bad), self.assertRaises(ValueError) as got:
                sdxl_worker.choose_dtype(bad, True, True)
            self.assertIn("dtype", str(got.exception))

    def test_the_host_hand_off_only_happens_when_the_card_is_smaller(self):
        self.assertFalse(sdxl_worker.should_offload(None, 9000))       # a card that cannot answer stays put
        self.assertTrue(sdxl_worker.should_offload(5000, 9000))
        self.assertFalse(sdxl_worker.should_offload(9000, 9000))       # enough is enough
        self.assertFalse(sdxl_worker.should_offload(12000, 9000))
        self.assertFalse(sdxl_worker.should_offload("unknown", 9000))

    def test_the_plan_is_the_checkpoint_plus_the_buffers(self):
        self.assertEqual(sdxl_worker.need_mib({"need_mib": 1234}), 1234)   # the job may say better
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "one.safetensors"
            ck.write_bytes(b"z" * (1 << 20))                              # exactly 1 MiB
            self.assertEqual(sdxl_worker.need_mib({"checkpoint": str(ck), "width": 1024, "height": 1024}),
                             1 + 2048 + 4096)
            self.assertEqual(sdxl_worker.need_mib({"checkpoint": str(ck), "width": 832, "height": 1216}),
                             1 + 2048 + int(4096 * 832 * 1216 / (1024 * 1024)))
            # a checkpoint that is not there still plans a draw, it does not answer 0
            self.assertEqual(sdxl_worker.need_mib({"checkpoint": str(Path(tmp) / "gone.safetensors")}), 2048 + 4096)

    def test_a_side_the_worker_refuses_to_draw(self):
        self.assertEqual(sdxl_worker._sides({"width": 832, "height": 1216}), (832, 1216))
        self.assertEqual(sdxl_worker._sides({}), (1024, 1024))            # the job's own default
        for w, h in ((60, 1024), (1024, 56), (1001, 1024), (1024, 1001), (5000, 1024)):
            with self.subTest(size=f"{w}x{h}"), self.assertRaises(ValueError) as got:
                sdxl_worker._sides({"width": w, "height": h})
            self.assertIn("multiple of 8", str(got.exception))

    def test_the_progress_line_is_the_one_the_server_watches(self):
        report, out = sdxl_worker._progress(4), io.StringIO()
        with contextlib.redirect_stdout(out):
            for step in range(4):
                self.assertEqual(report(step, 999, {}), {})              # diffusers' own call shape
            self.assertEqual(report(callback_kwargs={}), {})             # nothing that could be a step
        lines = out.getvalue().splitlines()
        self.assertEqual(len(lines), 4)
        self.assertEqual([images_api.STEP_LINE.search(line).groups() for line in lines],
                         [("1", "4"), ("2", "4"), ("3", "4"), ("4", "4")])

    def test_the_step_callback_hands_back_the_dict_it_was_given(self):
        """diffusers takes whatever a per-step callback returns as the kwargs of the step that follows, so a
        callback that answers None stops a real draw part way through (the 2026-12-08 card run stopped at step 1).
        Whatever was handed over has to come back as it was, and an empty dict when nothing dict-shaped came."""
        report = sdxl_worker._progress(3)
        given = {"step": 1, "timestep": 777, "latents": "a tensor of its own"}
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIs(report(1, 999, given), given)                  # positional: the current call shape
            self.assertIs(report(given), given)                          # the dict on its own
            self.assertIs(report(callback_kwargs=given), given)          # ... or handed over by name
            self.assertEqual(report(1, 999), {})                         # an older diffusers hands nothing over
            self.assertEqual(report(step=1), {})
            self.assertEqual(report(1, 999, ["not", "a", "dict"]), {})   # ... nor anything that is not a dict
            self.assertEqual(report(callback_kwargs=None), {})
            self.assertEqual(report(), {})                               # nothing at all is still a legal answer

    def test_the_vae_slicing_switch_finds_whichever_door_this_diffusers_has(self):
        """"enable_vae_slicing" moved onto the VAE itself between diffusers builds; the worker must open whichever
        door this machine's build has, and say when there is none instead of raising."""
        class Vae:
            def __init__(self):
                self.sliced = 0

            def enable_slicing(self):
                self.sliced += 1

        class New:                                        # a build with the switch on the VAE
            def __init__(self):
                self.vae, self.pipeline_calls = Vae(), 0

            def enable_vae_slicing(self):                 # the old name is still there, and must stay unused
                self.pipeline_calls += 1

        class Old:                                        # a build with the switch only on the pipeline
            def __init__(self):
                self.vae, self.pipeline_calls = object(), 0

            def enable_vae_slicing(self):
                self.pipeline_calls += 1

        new = New()
        self.assertEqual(sdxl_worker.vae_slicing(new), "vae")
        self.assertEqual((new.vae.sliced, new.pipeline_calls), (1, 0))
        old = Old()
        self.assertEqual(sdxl_worker.vae_slicing(old), "pipeline")
        self.assertEqual(old.pipeline_calls, 1)                       # it fell back, and only once
        self.assertEqual(sdxl_worker.vae_slicing(object()), "none")   # a pipeline with neither switch
        self.assertEqual(sdxl_worker.vae_slicing(None), "none")       # and no pipeline at all still answers

    def test_a_job_that_is_not_a_job_stops_before_any_torch_is_needed(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            good = d / "job.json"
            good.write_text(json.dumps({"prompt": "a fox", "checkpoint": str(d / "x.safetensors")}), encoding="utf-8")
            cases = [(str(d / "nothing.json"), 2), (None, 2), (str(d / "junk.txt"), 2), (str(d / "list.json"), 2)]
            (d / "junk.txt").write_text("this is not json", encoding="utf-8")
            (d / "list.json").write_text("[1, 2, 3]", encoding="utf-8")
            for path, want in cases:
                with self.subTest(job=path):
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        argv = ["--out", str(d)] + (["--job", path] if path else [])
                        if path is None:                                  # argparse answers the usage and quits
                            with self.assertRaises(SystemExit) as got:
                                sdxl_worker.main(argv)
                            self.assertEqual(got.exception.code, 2)
                        else:
                            self.assertEqual(sdxl_worker.main(argv), want)
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                code = sdxl_worker.main(["--job", str(good), "--out", str(d)])
            if importlib.util.find_spec("torch") is None:
                self.assertEqual(code, 1)                                 # the render failed, and said how
            self.assertFalse(any(d.glob("img_*.png")))


class Placeholders(unittest.TestCase):
    """The holes somebody's ComfyUI workflow leaves for a request.  A string that is nothing but one {{...}} takes
    the value itself - a node that wants 1024 gets a number, not "1024" - and a hole nobody offers is left alone."""

    VALUES = {"prompt": "a bridge", "negative_prompt": "blurry", "seed": 7, "steps": 12,
              "cfg_scale": 6.5, "width": 832, "height": 1216}

    def test_a_whole_placeholder_takes_the_value_itself(self):
        filled = images_api.fill_placeholders(WORKFLOW, self.VALUES)
        self.assertEqual(filled["6"]["inputs"]["text"], "a bridge")
        self.assertEqual(filled["7"]["inputs"]["text"], "blurry")
        self.assertEqual(filled["9"]["inputs"]["seed"], 7)
        self.assertEqual(filled["9"]["inputs"]["steps"], 12)
        self.assertEqual(filled["9"]["inputs"]["cfg"], 6.5)
        self.assertEqual((filled["10"]["inputs"]["width"], filled["10"]["inputs"]["height"]), (832, 1216))
        for node, key in (("9", "seed"), ("9", "steps"), ("10", "width"), ("10", "height")):
            self.assertIsInstance(filled[node]["inputs"][key], int)       # a sampler wants a number

    def test_a_placeholder_inside_a_longer_string_is_filled_where_it_sits(self):
        filled = images_api.fill_placeholders({"n": {"inputs": {"text": "score: {{prompt}} (seed {{seed}})"}}},
                                              {"prompt": "a lighthouse", "seed": 12})
        self.assertEqual(filled["n"]["inputs"]["text"], "score: a lighthouse (seed 12)")

    def test_a_hole_nobody_offers_is_left_as_it_was_written(self):
        self.assertEqual(images_api.fill_placeholders({"a": "{{sampler_name}}"}, self.VALUES),
                         {"a": "{{sampler_name}}"})
        self.assertEqual(images_api.fill_placeholders([3, None, True], self.VALUES), [3, None, True])


class ComfyMock(ThreadingHTTPServer):
    """A ComfyUI that answers exactly the four calls serve/images.py makes (/prompt, /history/<id>, /view, /free)
    and remembers every one of them, so a test can prove the card was handed back last."""

    daemon_threads = True

    def __init__(self, png: bytes):
        super().__init__(("127.0.0.1", 0), ComfyHandler)
        self.png, self.seen, self.emptied = png, [], []
        self.prompt_id, self.view_status, self.free_status = "9c1f2e", 200, 200
        self.first_history_empty = True

    def base(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"


class ComfyHandler(BaseHTTPRequestHandler):
    """The calls themselves; every state it answers from lives on ComfyMock, so one server can tell one story."""

    def log_message(self, *args):
        pass

    def _send(self, status: int, body: bytes, kind: str = "application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            try:
                self.wfile.write(body)
            except OSError:                               # the reader gave up
                pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        try:
            body = json.loads(raw.decode("utf-8")) if raw else None
        except ValueError:
            body = None
        self.server.seen.append(("POST", self.path, body))
        if self.path == "/prompt":
            if self.server.prompt_id is None:
                return self._send(400, json.dumps({"error": {"type": "invalid_graph",
                                                             "message": "the workflow has a hole in it"}}).encode())
            return self._send(200, json.dumps({"prompt_id": self.server.prompt_id}).encode())
        if self.path == "/free":
            return self._send(self.server.free_status, json.dumps({"ok": True}).encode())
        return self._send(404, b'{"error": {"message": "no such call"}}')

    def do_GET(self):
        self.server.seen.append(("GET", self.path, None))
        if self.path.startswith("/history/"):
            if self.server.first_history_empty and not self.server.emptied:
                self.server.emptied.append(self.path)
                return self._send(200, b"{}")             # the run has not finished yet: ask again
            return self._send(200, json.dumps({self.server.prompt_id: {
                "outputs": {"9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}}}}).encode())
        if self.path.startswith("/view"):
            if self.server.view_status != 200:
                return self._send(self.server.view_status, b"nothing to see here", "text/plain")
            return self._send(200, self.server.png, "image/png")
        return self._send(404, b'{"error": {"message": "no such call"}}')


class ComfyApi(unittest.TestCase):
    """A workflow picked out of the browser and run by somebody else's ComfyUI: the picture comes back, and the
    card is asked for back (POST /free) whether the draw worked, was refused, or lost its picture on the way."""

    def setUp(self):
        sys.path.insert(0, str(FAKE_SDXL.parent))
        import fake_sd_cli
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.png = fake_sd_cli.png(64, 64, 3, "comfy")
        self.comfy = ComfyMock(self.png)
        threading.Thread(target=self.comfy.serve_forever, daemon=True).start()
        self.gen = images_api.ImageGen(browse_cfg(self.d, base_url=self.comfy.base()))

    def tearDown(self):
        self.comfy.shutdown()
        self.comfy.server_close()
        self.tmp.cleanup()

    def draw(self, **req):
        self.comfy.seen.clear()
        req.setdefault("model", "browse:ssd/workflows/txt2img.json")
        job = images_api.parse_request({"prompt": "a fox on a stair", **req}, self.gen.cfg)
        with contextlib.redirect_stdout(io.StringIO()):       # the mock's story, not the test log's
            return self.gen.run(job)

    def test_a_browsed_workflow_draws_and_hands_the_card_back_last(self):
        images, figures = self.draw(size="832x1216", steps=12, seed=7, n=2, cfg_scale=6.5, negative_prompt="blurry")
        self.assertEqual(images, [self.png, self.png])
        self.assertEqual(figures["runner"], "comfy_api")
        self.assertEqual(figures["model"], "SSD models/workflows/txt2img.json")
        sent = [row for row in self.comfy.seen if row[:2] == ("POST", "/prompt")]
        self.assertEqual(len(sent), 2)
        graph = sent[0][2]["prompt"]
        self.assertEqual(graph["6"]["inputs"]["text"], "a fox on a stair")
        self.assertEqual(graph["7"]["inputs"]["text"], "blurry")
        self.assertEqual((graph["9"]["inputs"]["seed"], graph["9"]["inputs"]["steps"]), (7, 12))
        self.assertEqual(graph["9"]["inputs"]["cfg"], 6.5)
        self.assertEqual((graph["10"]["inputs"]["width"], graph["10"]["inputs"]["height"]), (832, 1216))
        self.assertEqual([row[2]["prompt"]["9"]["inputs"]["seed"] for row in sent], [7, 8])   # a new seed per pic
        self.assertEqual(len(self.comfy.emptied), 1)          # an empty history was polled again, not given up on
        self.assertEqual(self.comfy.seen[-1], ("POST", "/free", {"unload_models": True, "free_memory": True}))

    def test_a_workflow_refused_by_the_server_still_frees_the_card(self):
        self.comfy.prompt_id = None
        with self.assertRaises(images_api.ImageJobFailed) as got:
            self.draw()
        self.assertIn("refused the workflow", str(got.exception))
        self.assertIn("the workflow has a hole in it", str(got.exception))
        self.assertEqual(self.comfy.seen[-1], ("POST", "/free", {"unload_models": True, "free_memory": True}))

    def test_a_run_that_finished_without_a_picture_still_frees_the_card(self):
        self.comfy.view_status = 404
        with self.assertRaises(images_api.ImageJobFailed) as got:
            self.draw()
        self.assertIn("without a picture", str(got.exception))
        self.assertEqual(self.comfy.seen[-1][1], "/free")

    def test_an_older_server_whose_free_fails_still_delivers_the_picture(self):
        self.comfy.free_status = 500
        images, _figures = self.draw()
        self.assertEqual(images, [self.png])
        self.assertEqual(self.comfy.seen[-1][1], "/free")

    def test_a_comfy_draw_without_a_server_or_a_workflow_is_refused_without_calling_anything(self):
        gen = self.gen                            # the server is there, but this request picked no workflow
        with self.assertRaises(images_api.ImageJobFailed) as got:
            gen.run(images_api.parse_request({"prompt": "x", "backend": "comfy_api"}, gen.cfg))
        self.assertIn("needs a workflow and a server", str(got.exception))
        serverless = images_api.ImageGen(browse_cfg(self.d))          # a workflow, but nobody to run it
        with self.assertRaises(images_api.ImageJobFailed) as got:
            serverless.run(images_api.parse_request({"prompt": "x", "backend": "comfy_api",
                                                     "model": "browse:ssd/workflows/txt2img.json"},
                                                    serverless.cfg))
        self.assertIn("needs a workflow and a server", str(got.exception))
        self.assertEqual(self.comfy.seen, [])                         # nothing was asked of anybody


class SdxlPythonCanary(unittest.TestCase):
    """What the server actually hands the python worker: the checkpoint it picked, every number of the request, and
    the card the folder picked - in the worker's own environment, where a wrong index means drawing on someone
    else's GPU.  The stand-in worker writes both back so a test can read them."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.gen = images_api.ImageGen(browse_cfg(self.d, gpu_index=1))

    def tearDown(self):
        self.tmp.cleanup()

    def draw(self, **req):
        job = images_api.parse_request({"prompt": "a bridge at dusk", **req}, self.gen.cfg)
        return self.gen.run(job)

    def test_every_number_and_the_picked_card_reach_the_worker(self):
        jobfile, envfile = self.d / "job.json", self.d / "env.json"
        with mock.patch.dict(os.environ, {"FAKE_SDXL_JOB": str(jobfile), "FAKE_SDXL_ENV": str(envfile)}):
            images, figures = self.draw(model="browse:ssd/checkpoints/illustrious.safetensors", size="832x1216",
                                        steps=12, seed=7, n=2, negative_prompt="blurry", cfg_scale=6.5)
        job = json.loads(jobfile.read_text(encoding="utf-8"))
        self.assertTrue(job["checkpoint"].endswith("checkpoints/illustrious.safetensors"))
        self.assertEqual(job["prompt"], "a bridge at dusk")
        self.assertEqual(job["negative_prompt"], "blurry")
        self.assertEqual((job["width"], job["height"], job["steps"], job["n"], job["seed"]), (832, 1216, 12, 2, 7))
        self.assertEqual(job["cfg_scale"], 6.5)
        env = json.loads(envfile.read_text(encoding="utf-8"))
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "1")
        self.assertEqual(env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")           # so "1" is the same card everywhere
        self.assertEqual(env["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
        self.assertEqual(len(images), 2)
        self.assertEqual(figures["runner"], "sdxl_python")
        self.assertEqual(figures["model"], "SSD models/checkpoints/illustrious.safetensors")
        sys.path.insert(0, str(FAKE_SDXL.parent))
        import fake_sd_cli
        self.assertEqual(images[0], fake_sd_cli.png(832, 1216, 7, "a bridge at dusk|blurry"))
        self.assertEqual(images[1], fake_sd_cli.png(832, 1216, 8, "a bridge at dusk|blurry"))

    def test_a_folder_that_named_no_card_leaves_the_card_the_server_runs_on(self):
        envfile = self.d / "env.json"
        plain = images_api.ImageGen(browse_cfg(self.d))                   # no gpu_index anywhere
        with mock.patch.dict(os.environ, {"FAKE_SDXL_ENV": str(envfile)}):
            plain.run(images_api.parse_request({"prompt": "a gull", "seed": 2, "negative_prompt": "noise",
                                                "model": "browse:ssd/checkpoints/illustrious.safetensors"}, plain.cfg))
        env = json.loads(envfile.read_text(encoding="utf-8"))
        self.assertEqual(env.get("CUDA_VISIBLE_DEVICES"), os.environ.get("CUDA_VISIBLE_DEVICES"))
        self.assertNotIn("GGML_VK_VISIBLE_DEVICES", env)                  # "gpu" is not set either

    def test_a_worker_that_runs_out_of_memory_reports_the_end_of_its_log(self):
        with mock.patch.dict(os.environ, {"FAKE_SDXL_FAIL": "1"}):
            with contextlib.redirect_stdout(io.StringIO()):       # the worker's log tail belongs in the message
                with self.assertRaises(images_api.ImageJobFailed) as got:
                    self.draw(model="browse:ssd/checkpoints/illustrious.safetensors")
        self.assertIn("the SDXL worker exited with code 1", str(got.exception))
        self.assertIn("out of memory", str(got.exception))
        self.assertEqual(self.gen.totals["failed"], 1)

    def test_a_python_draw_needs_a_checkpoint_and_says_so(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(images_api.ImageJobFailed) as got:
                self.draw(backend="sdxl_python")                  # nothing browsed, no default file
        self.assertIn("needs a checkpoint", str(got.exception))

    def test_a_job_folder_is_left_behind_by_neither_a_win_nor_a_failure(self):
        before = sorted(p.name for p in self.gen.dir.iterdir())
        with mock.patch.dict(os.environ, {"FAKE_SDXL_FAIL": "1"}):
            with contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(images_api.ImageJobFailed):
                    self.draw(model="browse:ssd/checkpoints/illustrious.safetensors")
        self.draw(model="browse:ssd/checkpoints/illustrious.safetensors", seed=3)
        after = sorted(p.name for p in self.gen.dir.iterdir())
        self.assertEqual(after, before)                 # the pictures go to the response, the job folder is swept
