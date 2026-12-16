"""Commit 16: xmoe_rw's own synthesis, wired into serve - the tap, the Think-parallel step-down, the worker.

backend "xmoe_rw_jit" is not a text tool call: the vessel's own hidden states (h_pre, the [T, 2560] rows the prompt
pushed through a late layer, and h_post, the row that ended the answer) are leaked by the engine onto disk, the L2
tier on the spare card steps down while the answer is still being streamed, and xmoe_rw grows its cold-expert RW
clones beside the Think - CLIP in, then out, then UNet without CLIP at all.  Checked here with
serve/fixtures/fake_jit_worker.py: it speaks the same NDJSON (pre_evolve / finalize_and_render / abort / oneshot),
records every command it accepted, and writes the same seed-coded PNG, so a whole synthesis turn runs with no GPU,
no torch and no checkpoint.  What the turn may never do is leak the card: every path - picture, no picture, a
worker that died mid-grow, a client that hung up - ends with POST /v1/l2/promote, and the LLM answers throughout.

    python -m unittest serve.test_images_jit -v
"""
from __future__ import annotations

import ast
import base64
import contextlib
import http.client
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import types
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import images as images_api                                        # noqa: E402
from serve import server as serve_api                                        # noqa: E402
from serve.frontend import ChatTemplate                                      # noqa: E402
from serve.server import ByteTokenizer, Service, StrataEngine, serve         # noqa: E402
from serve.test_images import fake_args, image_cfg                           # noqa: E402
from serve.test_images_auto import ANSWER, DRAWN, NOT_ASKED, Counting       # noqa: E402
from serve.test_images_browse import browse_cfg, build_tree                  # noqa: E402
from serve.test_l2_tier import BankEngine                                    # noqa: E402

TEMPLATE = ROOT / "serve" / "chat_template.jinja"
FIXTURE = ROOT / "serve" / "fixtures" / "fake_jit_worker.py"
HELPER = ROOT / "serve" / "fixtures" / "fake_jit_helper.py"
CHAT = "/v1/chat/completions"
IMAGES = "/v1/images/generations"
CKPT = "browse:ssd/checkpoints/illustrious.safetensors"

# the 45 x 128 MiB arena of the vessel that was actually measured on the card, with its hot half still resident
BANKS, BANK_MIB, FREE_MIB, DIM = 45, 128, 1900, 2560


def read_stand_in() -> object:
    """The two fixture files read the way xmoe_rw reads its worker: from inside a package, so the worker's relative
    import has a sibling to point at.  `fake_xmoe_rw` and `fake_xmoe_rw.workers` stand in for the checkout's two
    __init__ files, `fake_xmoe_rw.helper` for its sibling module - all three registered by hand, because the
    fixtures stay two flat files rather than a folder tree.  Reading the worker on its own, with no parent package,
    is exactly the mistake Commit 19 fixed on the real card."""
    for name in ("fake_xmoe_rw", "fake_xmoe_rw.workers"):
        if name not in sys.modules:
            pkg = types.ModuleType(name)
            pkg.__path__ = []
            sys.modules[name] = pkg
    for name, where in (("fake_xmoe_rw.helper", HELPER), ("fake_xmoe_rw.workers.jit_image_worker", FIXTURE)):
        if name in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(name, where)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules["fake_xmoe_rw.workers.jit_image_worker"]


fake_jit = read_stand_in()


def npy(path: Path, rows: int, dim: int = DIM) -> Path:
    """A real (tiny) .npy of `rows` x `dim` fp16 zeros: the shape the engine's tap writes, so a test can hand the
    worker a file that a reader would accept instead of a blob nobody ever parses."""
    head = ("{'descr': '<f2', 'fortran_order': False, 'shape': (%d, %d), }" % (rows, dim)).encode()
    pad = b" " * (64 - (10 + len(head) + 1) % 64)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(head) + len(pad) + 1) + head + pad + b"\n"
                     + b"\x00" * (rows * dim * 2))
    return path


def install_worker(base: Path) -> Path:
    """A stand-in xmoe_rw checkout, laid out the way xmoe_rw lays itself out: the fixture as the worker, the helper
    as its sibling, and the two __init__ files that make `-m` mean something - so jit_enabled() finds a real file,
    `-m xmoe_rw.workers.jit_image_worker` really starts, and nothing here depends on where the real checkout is.

    workers/__init__.py imports the worker back the way xmoe_rw's own does.  That is also what makes python answer a
    module start with runpy's RuntimeWarning, so the warning this checkout produces - and the pipe that must not
    carry it (JitWorker.start sends stderr to the job log) - is the same one the card produces."""
    checkout = base / "xmoe_rw"
    src = checkout / "src" / "xmoe_rw"
    (src / "workers").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HELPER, src / "helper.py")
    shutil.copyfile(FIXTURE, src / "workers" / "jit_image_worker.py")
    (src / "__init__.py").write_text('"""Stand-in for the xmoe_rw package (serve/test_images_jit.py)."""\n',
                                     encoding="utf-8")
    (src / "workers" / "__init__.py").write_text(
        '"""Stand-in for xmoe_rw.workers, which imports its worker the way the real one does."""\n'
        'from .jit_image_worker import main\n', encoding="utf-8")
    return checkout


def jit_cfg(d: Path, **root_kw) -> dict:
    """An "images" section that offers the synthesis backend: a model folder, the stand-in checkout, and short
    waits - a test must not sit in a retry loop to discover that a dead worker is dead."""
    cfg = browse_cfg(d, gpu_policy="l2_demote", **root_kw)
    cfg.update({"xmoe_rw_dir": str(install_worker(d)), "xmoe_rw_python": sys.executable,
                "xmoe_rw_state_dir": str(d / "rw-state"),           # not created: a first turn bootstraps
                "xmoe_rw_idle_exit_s": 20, "xmoe_rw_timeout_s": 60, "xmoe_rw_demote_wait_s": 8,
                "xmoe_rw_per_try_s": 1.0, "xmoe_rw_tap_wait_s": 3, "xmoe_rw_target_free_mib": 3600,
                "xmoe_rw_worker_memory_max_mib": 0})
    # The cgroup guard is a fact about the machine a turn ran on, not about the turn: a test asks for the worker
    # directly so its command line, its pipe and its error text are the same on a CI runner and on the card.  The
    # guard itself is watched on purpose - jit_memory_wrap()'s shape below, and one real guarded worker.
    return cfg


class GrownEngine(BankEngine):
    """The 45-bank tier mock with a conversation under it and a tap over both: it writes the rows a real engine
    would leave (h_pre while the prompt is still being read, h_post after the answer ended) and hands the engine's
    own "TAP ..." lines to StrataEngine._tap_route, which is exactly how a live synthesis turn hears them.

    can_tap / tap_hooks are set by hand: the resident mocks never run StrataEngine.__init__, and an engine that
    does not announce the capability must not be able to arm a turn either."""

    def __init__(self, tok, script):
        super().__init__(tok, banks=BANKS, bank_mib=BANK_MIB, free_mib=FREE_MIB)
        self.reply = Counting(tok, script)
        self.can_tap = True
        self.tap_hooks: list = []
        self.seq = 0

    @property
    def calls(self) -> int:
        return self.reply.calls

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        where = getattr(cancel, "_strata_tap", None)
        row = None
        if where and self.can_tap:
            self.seq += 1
            tap = Path(where)
            tap.mkdir(parents=True, exist_ok=True)
            npy(tap / f"h_pre-{self.seq}.npy", 16)
            self._tap_route(f"TAP {self.seq} pre={tap / f'h_pre-{self.seq}.npy'} pre_rows=16 dim={DIM} "
                            f"layer=31 cold=3:12,7:900")
            row = self.seq
        got = list(self.reply.generate(ids, max_new, sampling, cancel, embeddings))
        for i, tok in enumerate(got):
            # the rows of the read that ended the answer leave with its last token: a live engine prints its post=
            # line as the decode closes, while a generator tail here would wait for somebody to drain the answer
            # past the stop token - and the server stops at the stop token, so the tap would never land.
            if row is not None and i == len(got) - 1:
                npy(Path(where) / f"h_post-{row}.npy", 1)
                self._tap_route(f"TAP {row} post={Path(where) / f'h_post-{row}.npy'} rows=1 dim={DIM} layer=31")
            yield tok


class UntappedEngine(GrownEngine):
    """The same tier and the same answers, but this prompt reused its whole cache: the prefill ran no rows through a
    late layer, so there is no "TAP" line.  A turn armed on it has nothing to grow from early - it must never step
    the tier down on its own, and must fall back to the standing worker the ordinary pipeline starts, with the rows
    taken from the server's own probe instead of from this prompt."""

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        yield from self.reply.generate(ids, max_new, sampling, cancel, embeddings)


def wait_tier_back(engine, seconds: float = 20.0) -> None:
    """The card is whole again and the promote really went out.  A synthesis turn hands it back from a thread's
    finally, so "the request came back" is not yet proof that it did: this is."""
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if engine.state == "active" and engine.asks and engine.asks[-1][0] == "promote":
            return
        time.sleep(0.05)
    raise AssertionError(f"the L2 tier never came back: state={engine.state} asks={engine.asks}")


def wait_gone(worker, seconds: float = 15.0) -> None:
    """A standing worker that was told to hang up, and did.  Nothing here may leave a process behind: the folder it
    draws into lives under the server's own store, and a worker that outlives the test outlives that folder too."""
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if worker.gone():
            return
        time.sleep(0.05)
    raise AssertionError(f"the worker never went away: pid={getattr(worker.proc, 'pid', None)}")


def probe_stub(gen: images_api.ImageGen, rows: int = 16):
    """The wiring _main gives a synthesis turn that has no rows of its own (images.tap_probe: one token of the
    picture's words through the live engine, which is what leaves a tap behind), installed by hand here - the HTTP
    tests build a Service directly, where no text-engine probe exists.  It leaves real files behind."""
    def probe(checkpoint, words, tap_dir, cold, taplayer):
        tap = Path(tap_dir)
        pre = npy(tap / "h_pre-1.npy", rows)
        post = npy(tap / "h_post-1.npy", 1)
        return ({"kind": "pre", "path": str(pre), "seq": 1, "rows": rows, "dim": DIM, "layer": 31,
                 "cold": [[3, 12]]},
                {"kind": "post", "path": str(post), "seq": 1, "rows": 1, "dim": DIM, "layer": 31})
    gen.tap_probe = probe


def xmoerw_config_kinds() -> set[str] | None:
    """The keys of xmoe_rw's own `_CONFIG_KINDS` table, read straight out of a real checkout.  Importing the module
    to ask would need torch, and the table is a plain dict literal, so parsing the file says the same thing on a
    machine with no torch at all.  None when this machine names no checkout - which is what a CI runner does, and
    not a failure there: the hardcoded twin of this list is checked below either way."""
    root = Path((os.environ.get("XMOE_RW_DIR") or "").strip())
    where = root / "src" / "xmoe_rw" / "jit_synthesis.py"
    if not root.is_dir() or not where.is_file():
        return None
    for node in ast.walk(ast.parse(where.read_text(encoding="utf-8"))):
        targets = node.targets if isinstance(node, ast.Assign) else (
            [node.target] if isinstance(node, ast.AnnAssign) else [])
        if not isinstance(getattr(node, "value", None), ast.Dict):
            continue
        if any(isinstance(t, ast.Name) and t.id == "_CONFIG_KINDS" for t in targets):
            return {str(k.value) for k in node.value.keys if isinstance(k, ast.Constant) and k.value is not None}
    return None


def deep_keys(node) -> set:
    """Every key name anywhere inside a JSON-shaped payload.  The user-facing page is supposed to know nothing about
    the pool, the strategy or the distillation, and the only clue it could ever be given is a key name - so this
    walks a whole response and hands back the names, which a test then subtracts from the words it forbids."""
    if isinstance(node, dict):
        return set(node) | {found for value in node.values() for found in deep_keys(value)}
    if isinstance(node, (list, tuple)):
        return {found for item in node for found in deep_keys(item)}
    return set()


class StandingPipe:
    """A standing worker whose answers come out when the test lets them, for the two status-page races.

    jit_status needs exactly six things of a worker: whether it is gone, whether a turn is speaking to it, its pid,
    and send / wait_for / close.  A real process answers as fast as it can, which makes "the page arrived while the
    turn still had the pipe" a matter of machine speed; this one holds its answer until the test opens a gate, so
    the readers that must never overlap are watched as a fact rather than hoped for.  `overlap` is the highest
    number of readers ever inside wait_for at once, which is the thing itself: one reader owns a real stdout, and
    wait_for throws away every answer it was not waiting for.  askable() is spelled as JitWorker spells it, so the
    claim is tested against the rule that is really in charge rather than against a convenient imitation."""

    def __init__(self):
        self.resident, self.busy, self._closed = True, False, False
        self.work = Path("stub-drawer")
        self.proc = types.SimpleNamespace(pid=424242)
        self.sent: list = []
        self.readers = 0
        self.overlap = 0
        self.inside = threading.Event()
        self.gate = threading.Event()
        self.raises = False
        self._gone = False

    def gone(self) -> bool:
        return bool(self._gone)

    def askable(self) -> bool:
        return bool(self.resident) and not self.busy and not self._closed and not self.gone()

    def send(self, row: dict) -> bool:
        self.sent.append(dict(row))
        return not self._closed

    def wait_for(self, events, timeout: float, cancel=None) -> dict | None:
        self.readers += 1
        self.overlap = max(self.overlap, self.readers)
        try:
            self.inside.set()
            if not self.gate.wait(20):
                raise AssertionError("the stub pipe was never let go")
            if self.raises:
                raise RuntimeError("this drawer broke in the middle of an answer")
            cmd = str(self.sent[-1].get("cmd") or "")
            return {"event": f"{cmd}_ok", "ok": True, "cmd": cmd}
        finally:
            self.readers -= 1

    def close(self) -> None:
        self._closed = True


class Settings(unittest.TestCase):
    """What turns the synthesis backend on, what one command to xmoe_rw looks like, and what the tier is asked for.
    None of it hardcodes a path: an xmoe_rw checkout lives wherever its owner put it, and a server that names none
    simply has no such backend - and draws exactly as it did before."""

    # Every key xmoe_rw's worker takes as configuration: its `_CONFIG_KINDS` table minus the six a request carries
    # itself (out_png / seed / width / height / steps / cfg_scale).  Written out here on purpose, so a key added
    # over there fails a test over here instead of quietly becoming a knob no settings file can reach - which is
    # exactly how the five that decide whether a sixth drawing can do without CLIP went missing.
    XMOE_RW_CONFIG = frozenset({
        "device", "dtype", "checkpoint", "rw_state_dir", "pool_mode", "teacher", "sampler", "anchor_dim", "rank",
        "n_prompt_tokens", "prompt_dim", "pooled_dim", "n_latents", "latent_dim", "heads", "bootstrap_steps",
        "evolve_steps", "finish_steps", "replay_capacity", "replay_batch", "teacher_latent_dim", "lora_rank",
        "max_pre_tap_tokens", "teacher_seed", "latent_side", "lr", "max_grad_norm", "skip_threshold",
        "quality_threshold", "blend_low", "blend_high", "clip_weight", "think_weight", "router_weight",
        "router_observe_rate", "decode_vae", "persist", "cold_experts", "teacher_kwargs", "blend_curve",
        "stage_a2_budget_s", "stage_a2_target_cos", "stage_a2_max_steps", "stage_a2_quality_patience",
        # and the five that decide how a learning pool is used: whether the picture goes out on the teacher
        # while the pool matures behind it, and how long that maturing may run and must reach.  "evolve_strategy"
        # is a name, not a number, so a twin of the table is the only place a renamed strategy can be caught.
        "evolve_strategy", "bg_evolve_max_steps", "bg_evolve_budget_s", "bg_evolve_target_cos",
        "bg_evolve_target_pooled",
        # and the seven that decide who conditions a picture and how the borrowed card is promised back: whose
        # encoder draws, whether a fork graduates on an absolute cosine or on the best it reached inside a time
        # budget, whether the very first picture may come from the learned expert, how long the distiller may run
        # before it must answer, whether the banks come home full or as empty slots, whether the learner may ask
        # for room, and which seats a fork may be grown on at all - the rows a prompt really fired on, or the
        # coldest ones the tier could find.  The last one went missing exactly the way the five above did: a
        # settings file that asked the pool for fired experts got no name to ask about.
        "use_default_encoder", "graduation_mode", "apply_from_first", "time_budget_s", "promote_mode",
        "bg_l2_auto_demote", "fork_source_policy",
        # and the six knobs of the progressive schedule: whether a chapter cycle walks continuously (each chapter
        # shipped at its deadline from the expert alone, every chapter already drawn shipped again from newer
        # weights), whether that walk keeps teaching after the last chapter, the four-cosine bar it teaches
        # towards, and the two caps that keep an unfinished walk from running the machine.  They are configuration
        # on the worker's side exactly like the seven above, so a settings file that names one must be able to
        # reach it - and a key added over there must fail a test over here.
        "progressive_rerender", "post_chapter_continue", "final_target_score", "post_chapter_budget_s",
        "post_chapter_max_steps", "post_chapter_rel_mse_ceiling"})
    # the front of a guarded command: a transient systemd scope, which execs the worker as this very process
    GUARD = ["systemd-run", "--user", "--scope", "--quiet"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.checkout = install_worker(self.d)

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_paths_come_from_the_config_or_the_environment(self):
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout), "xmoe_rw_python": "/venv/bin/python",
                                     "xmoe_rw_state_dir": str(self.d / "rw")})
        self.assertEqual((s["dir"], s["python"], s["state_dir"]),
                         (str(self.checkout), "/venv/bin/python", str(self.d / "rw")))
        with mock.patch.dict(os.environ, {"XMOE_RW_DIR": str(self.checkout), "XMOE_RW_COLD": "3",
                                          "XMOE_RW_DEMOTE_MODE": "all"}):
            s = images_api.jit_settings({})
            self.assertEqual((s["dir"], s["cold"], s["demote_mode"]), (str(self.checkout), 3, "all"))
        # the config outvotes the environment, and the short "demote_mode" of a gpu_policy still counts
        s = images_api.jit_settings({"xmoe_rw_dir": " /x ", "demote_mode": "partial"})
        self.assertEqual((s["dir"], s["demote_mode"]), ("/x", "target"))
        self.assertEqual(images_api.jit_worker_path(s), Path("/x/src/xmoe_rw/workers/jit_image_worker.py"))

    def test_auto_names_the_xmoe_rw_that_ships_inside_this_repo(self):
        """One clone answers a synthesis turn with no path written anywhere.  "auto" is the only word that means
        the xmoe_rw bundled next to terminal/; silence and every other string are read exactly as they were before,
        so the plain config keeps its contract of having no synthesis backend at all."""
        closed = {"XMOE_RW_DIR": "", "XMOE_RW_PYTHON": "", "XMOE_RW_STATE_DIR": ""}
        with mock.patch.dict(os.environ, closed):
            # a bundled install keeps the checkout, and its worker, at exactly this path
            self.assertTrue(images_api.JIT_BUNDLED_CHECKOUT.is_dir())
            self.assertTrue(images_api.jit_worker_path({"dir": str(images_api.JIT_BUNDLED_CHECKOUT)}).is_file())
            for cfg in ({"xmoe_rw_dir": "auto"}, {"xmoe_rw_dir": "AUTO"}, {"xmoe_rw_dir": " Auto "}):
                with self.subTest(cfg=cfg):
                    s = images_api.jit_settings(cfg)
                    self.assertEqual(s["dir"], str(images_api.JIT_BUNDLED_CHECKOUT))
                    self.assertTrue(images_api.jit_enabled(s))
            # the page may now be offered the backend that came with this clone, and nothing else changed
            auto = browse_cfg(self.d)
            auto["xmoe_rw_dir"] = "auto"
            self.assertIn(images_api.JIT_RUNNER, images_api.ImageGen(auto).status()["backends"])
            # silence is still silence: naming no checkout is the old no-backend server, byte for byte
            for cfg in ({}, {"xmoe_rw_dir": str(self.d / "no-checkout")}):
                with self.subTest(cfg=cfg):
                    self.assertFalse(images_api.jit_enabled(images_api.jit_settings(cfg)))
            # "auto" belongs to the checkout alone: an interpreter or a state dir spelled that way stays a word
            s = images_api.jit_settings({"xmoe_rw_python": "auto", "xmoe_rw_state_dir": "auto"})
            self.assertEqual((s["python"], s["state_dir"]), ("auto", "auto"))
        # and the environment spells the same word
        with mock.patch.dict(os.environ, {**closed, "XMOE_RW_DIR": "auto"}):
            self.assertEqual(images_api.jit_settings({})["dir"], str(images_api.JIT_BUNDLED_CHECKOUT))

    def test_the_backend_exists_only_when_the_worker_is_really_in_the_checkout(self):
        self.assertTrue(images_api.jit_enabled(images_api.jit_settings({"xmoe_rw_dir": str(self.checkout)})))
        # a machine that keeps an xmoe_rw somewhere really exists, so the environment is closed here: "a server
        # that names no checkout has no such backend" must be true on that machine too, not only on a bare runner
        away = {"XMOE_RW_DIR": "", "XMOE_RW_PYTHON": "", "XMOE_RW_STATE_DIR": ""}
        with mock.patch.dict(os.environ, away):
            for cfg in ({}, {"xmoe_rw_dir": str(self.d / "no-checkout")}):
                with self.subTest(cfg=cfg):
                    self.assertFalse(images_api.jit_enabled(images_api.jit_settings(cfg)))
            # the page only ever gets offered what this server can actually run
            bare = images_api.ImageGen(browse_cfg(self.d))
            self.assertNotIn(images_api.JIT_RUNNER, bare.status()["backends"])
        grown = images_api.ImageGen(jit_cfg(self.d))
        self.assertIn(images_api.JIT_RUNNER, grown.status()["backends"])

    def test_a_number_stays_the_kind_it_was_given(self):
        for cfg, bad in (({"xmoe_rw_cold": True}, "must be a number"), ({"xmoe_rw_probe": 1}, "must be true or "
                         "false"), ({"xmoe_rw_timeout_s": "later"}, "must be a number"),
                         ({"xmoe_rw_cold": 2.5}, "must be a whole number")):
            with self.subTest(cfg=cfg), self.assertRaises(ValueError) as got:
                images_api.jit_settings(cfg)
            self.assertIn(bad, str(got.exception))
        s = images_api.jit_settings({"xmoe_rw_probe": "no", "xmoe_rw_cold": "5", "xmoe_rw_taplayer": 31})
        self.assertIs(s["probe"], False)
        self.assertEqual((s["cold"], s["taplayer"]), (5, 31))

    def test_only_an_unknown_demote_mode_is_refused(self):
        for mode in ("all", "target", "partial"):
            with self.subTest(mode=mode):
                self.assertIn(images_api.jit_settings({"xmoe_rw_dir": "x", "demote_mode": mode})["demote_mode"],
                              ("all", "target"))
        with self.assertRaises(ValueError):
            images_api.jit_settings({"xmoe_rw_dir": "x", "demote_mode": "shuffle"})

    def test_the_worker_is_asked_to_end_by_itself(self):
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout), "xmoe_rw_idle_exit_s": 7.5,
                                     "xmoe_rw_worker_memory_max_mib": 0})
        self.assertEqual(images_api.jit_command(s),
                         [sys.executable, "-m", "xmoe_rw.workers.jit_image_worker", "--ndjson", "--idle-exit-s",
                          "7.5"])
        env = images_api.jit_env({}, s)
        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[0], str(self.checkout / "src"))
        # a PYTHONPATH that already names the checkout is not handed it twice, and an unrelated entry survives
        with mock.patch.dict(os.environ, {"PYTHONPATH": f"{self.checkout / 'src'}{os.pathsep}/elsewhere"}):
            self.assertEqual(images_api.jit_env({}, s)["PYTHONPATH"].split(os.pathsep),
                             [str(self.checkout / "src"), "/elsewhere"])

    def test_the_drawer_starts_as_a_module_because_it_reaches_into_its_package(self):
        """The bug the card hit, watched from the outside rather than argued about.  A worker that lives in a package
        and reaches its siblings by relative import - xmoe_rw's really does, at src/xmoe_rw/workers/
        jit_image_worker.py - cannot be started as a file: python stops it with "attempted relative import with no
        known parent package" before it reads a word.  Started as a module, with <checkout>/src on PYTHONPATH, the
        same files answer a whole NDJSON exchange.  python warns when a module start re-runs a module the package
        already imported; that warning is stderr's, never part of the answers."""
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout), "xmoe_rw_idle_exit_s": 5,
                                     "xmoe_rw_worker_memory_max_mib": 0})
        self.assertEqual(images_api.jit_python(s), [sys.executable, "-m", "xmoe_rw.workers.jit_image_worker"])
        self.assertEqual(images_api.jit_src(s), str(self.checkout / "src"))
        as_a_file = subprocess.run([sys.executable, str(images_api.jit_worker_path(s))], env=images_api.jit_env({}, s),
                                   cwd=str(self.d), capture_output=True, text=True, timeout=60)
        self.assertNotEqual(as_a_file.returncode, 0)
        self.assertIn("attempted relative import with no known parent package", as_a_file.stderr)
        proc = subprocess.Popen(images_api.jit_command(s), env=images_api.jit_env({}, s), cwd=str(self.d),
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, bufsize=1)
        try:
            answers = []
            for cmd in ({"cmd": "status"}, {"cmd": "abort", "reason": "test over"}):
                proc.stdin.write(json.dumps(cmd) + "\n")
                proc.stdin.flush()
                answers.append(json.loads(proc.stdout.readline()))
            self.assertEqual([row.get("event") for row in answers], ["status", "aborted"])
            self.assertEqual(answers[1].get("reason"), "test over")
            self.assertEqual(proc.wait(timeout=30), 0)
            self.assertEqual(proc.stdout.read(), "")              # the channel carried answers, and nothing else
            self.assertIn("found in sys.modules", proc.stderr.read())
        finally:
            proc.kill()
            proc.wait(timeout=30)

    def test_a_standing_drawer_answers_over_the_pipe_and_warns_only_in_its_log(self):
        """serve's own reader against serve's own stand-in checkout: a turn's three commands, one standing worker.
        What Commit 19 promised is that the module form answers exactly as the file form used to, and that runpy's
        RuntimeWarning - which a module start of this package always produces - is filed in the job log instead of
        riding the NDJSON pipe the turn is decided on."""
        gen = images_api.ImageGen(jit_cfg(self.d))
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout), "xmoe_rw_idle_exit_s": 5,
                                     "xmoe_rw_worker_memory_max_mib": 0})
        work = Path(tempfile.mkdtemp(prefix="jit-", dir=str(gen.dir)))
        worker = images_api.JitWorker(gen, {}, s, work)
        worker.start()
        try:
            self.assertEqual((worker.healthy(timeout=30) or {}).get("event"), "status")
            pre = npy(work / "h_pre-1.npy", 16)
            self.assertTrue(worker.send({"cmd": "pre_evolve", "hidden_pre_path": str(pre), "prompt": "a girl"}))
            self.assertEqual((worker.wait_for(("pre_evolve_ready",), 30) or {}).get("event"), "pre_evolve_ready")
        finally:
            worker.close()
        events = [row["event"] for row in worker.seen]
        self.assertEqual(events[:3], ["status", "pre_evolve_accepted", "pre_evolve_ready"])
        self.assertTrue(all(isinstance(row, dict) for row in worker.seen))     # no warning row reached the queue
        log = worker.log()
        self.assertIn("pre_evolve_ready", log)
        self.assertIn("found in sys.modules", log)

    def test_the_settings_a_job_carries_to_xmoe_rw(self):
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout), "xmoe_rw_state_dir": str(self.d / "rw")})
        cfg = {"xmoe_rw_config": {"evolve_steps": 32, "lr": 0.0002}, "xmoe_rw_bootstrap_steps": 120,
               "checkpoint": str(self.d / "illustrious.safetensors")}
        out = images_api.jit_config(cfg, s)
        self.assertEqual(out["evolve_steps"], 32)
        self.assertEqual(out["bootstrap_steps"], 120)
        self.assertEqual(out["rw_state_dir"], str(self.d / "rw"))
        self.assertEqual(out["checkpoint"], str(self.d / "illustrious.safetensors"))
        for bad in ({"xmoe_rw_config": {"bootstap_steps": 120}}, {"xmoe_rw_config": "120"}):
            with self.subTest(cfg=bad), self.assertRaises(images_api.ImageRequestError):
                images_api.jit_config(bad, s)

    def test_a_command_only_carries_keys_the_worker_knows(self):
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout)})
        row = images_api.jit_row("pre_evolve", {"xmoe_rw_config": {"evolve_steps": 8}}, s,
                                 hidden_pre_path="/x/h_pre-1.npy", prompt="a girl", cold_experts=None,
                                 bootstrap_prompts=[], threaded=True)
        # a command always says which strategy it means, so the worker never has to guess from a settings file it
        # cannot read: the default "inline" is the whole of the old behaviour, one extra name on the wire
        self.assertEqual(row, {"cmd": "pre_evolve", "evolve_steps": 8, "hidden_pre_path": "/x/h_pre-1.npy",
                               "device": "auto", "evolve_strategy": "inline", "prompt": "a girl",
                               "bootstrap_prompts": [], "threaded": True, "teacher": "auto",
                               # the two switches whose default is a value rather than "no opinion": the banks come
                               # home the way they always did, and no time budget binds the distiller unless named
                               "promote_mode": "restore", "time_budget_s": 0.0})
        with self.assertRaises(images_api.ImageRequestError) as got:
            images_api.jit_row("pre_evolve", {}, s, hiden_pre_path="/x/h_pre-1.npy")
        self.assertIn("hiden_pre_path", str(got.exception))

    def test_the_figures_a_caller_sees_beside_the_picture(self):
        rep = {"event": "done", "mode": "evolve", "clip_skipped": False, "teacher_blend": 0.3512345,
               "eval_cos": 0.9123456, "rw_version": 3, "cold_slots_used": 4, "stage_a1_sec": 1.234567,
               "stage_a2_sec": 0.5, "stage_b_sec": 2.5, "overlapped_with_think": True, "ok": True,
               "encoder_skipped": True, "graduation_mode": "anytime", "applied_from_first": True,
               "cutoff_reason": "time_budget", "best_cos_at_cutoff": 0.804321,
               "best_pooled_at_cutoff": 0.771234, "train_elapsed_s": 11.234567}
        got = images_api.jit_metrics(rep)
        self.assertEqual(got, {"synthesis_mode": "evolve", "clip_skipped": False, "teacher_blend": 0.351,
                               "eval_cos": 0.912, "rw_version": 3, "cold_slots_used": 4, "stage_a1_sec": 1.23,
                               "stage_a2_sec": 0.5, "stage_b_sec": 2.5, "overlapped_with_think": True,
                               "encoder_skipped": True, "graduation_mode": "anytime", "applied_from_first": True,
                               "cutoff_reason": "time_budget", "best_cos_at_cutoff": 0.804,
                               "best_pooled_at_cutoff": 0.771, "train_elapsed_s": 11.23})
        self.assertEqual(list(got), list(images_api.JIT_METRICS))    # every promised figure, in the promised order
        self.assertEqual(images_api.jit_metrics("nope"), {})
        self.assertEqual(images_api.jit_metrics({"mode": "direct_clip_free"}), {"synthesis_mode": "direct_clip_free"})

    def test_the_checkpoint_a_synthesis_turn_draws_from(self):
        """Which file a synthesis turn hands the worker.  A Think-parallel turn never goes through run(), so the
        model picker had never been asked and the worker was told to draw from no checkpoint at all - and xmoe_rw
        reads an absent checkpoint as Path(""), the folder a process happens to start in, so the turn died on
        "IsADirectoryError: [Errno 21] Is a directory: '.'" after the tier had already come down.  The model the
        browser picked beats every spelling the settings know; a blank beats none of them."""
        picked = "/models/checkpoints/illustrious.safetensors"
        self.assertEqual(images_api.jit_checkpoint({"checkpoint": "/models/a.safetensors"}, {"model_path": picked}),
                         picked)
        self.assertEqual(images_api.jit_checkpoint({}, {"checkpoint": picked}), picked)
        # with no request in hand (the plain image path) the settings still answer, in their own order
        self.assertEqual(images_api.jit_checkpoint({"checkpoint": "/models/a.safetensors",
                                                   "model_path": "/models/b.safetensors"}), "/models/a.safetensors")
        self.assertEqual(images_api.jit_checkpoint({"model_path": "/models/b.safetensors"}), "/models/b.safetensors")
        self.assertEqual(images_api.jit_checkpoint({"xmoe_rw_checkpoint": "/models/c.safetensors"}),
                         "/models/c.safetensors")
        self.assertEqual(images_api.jit_checkpoint({"xmoe_rw_config": {"checkpoint": "/models/d.safetensors"}}),
                         "/models/d.safetensors")
        # spaces around a name are trimmed, spaces alone are not a name, and a request that never resolved one
        # must not stop the settings from answering
        self.assertEqual(images_api.jit_checkpoint({}, {"model_path": f"  {picked}  "}), picked)
        for blank in ("", "   ", None, 0, False):
            with self.subTest(blank=blank):
                self.assertEqual(images_api.jit_checkpoint({"checkpoint": blank}, {"model_path": blank}), "")
        for shape in ({}, {"xmoe_rw_config": "not-a-dict"}, {"xmoe_rw_config": {"checkpoint": "   "}}):
            with self.subTest(shape=shape):
                self.assertEqual(images_api.jit_checkpoint(shape, {}), "")
        self.assertEqual(images_api.jit_checkpoint({}, None), "")
        # a job that is not a dict at all - a caller that had nothing to hand - is a miss, not a crash
        self.assertEqual(images_api.jit_checkpoint({"checkpoint": "/models/a.safetensors"}, "nope"),
                         "/models/a.safetensors")

    def test_a_blank_checkpoint_is_left_out_rather_than_sent_as_a_folder(self):
        """The other half of the same bug: sending "checkpoint": "" is worse than sending nothing, because the
        worker opens it.  A blank is dropped from the command instead.  And the two defaults that decide whether a
        draw happens on a card at all, and whether it teaches from the CLIP that really is inside the checkpoint,
        are said out loud rather than left to xmoe_rw's own (a cpu device and a synthetic teacher - a 10 GiB FP32
        UNet unfolded into host RAM, and every turn teaching from a made-up CLIP)."""
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout), "xmoe_rw_state_dir": str(self.d / "rw")})
        out = images_api.jit_config({"checkpoint": ""}, s)
        self.assertNotIn("checkpoint", out)
        self.assertEqual((out["device"], out["teacher"]), ("auto", "auto"))
        out = images_api.jit_config({"checkpoint": "/models/a.safetensors"}, s,
                                    {"model_path": "/models/picked.safetensors"})
        self.assertEqual(out["checkpoint"], "/models/picked.safetensors")
        out = images_api.jit_config({"xmoe_rw_config": {"checkpoint": "/models/nested.safetensors"}}, s, {})
        self.assertEqual(out["checkpoint"], "/models/nested.safetensors")
        # these are defaults, not overrides: a settings file that named either one keeps exactly what it named
        out = images_api.jit_config({"xmoe_rw_device": "cuda", "xmoe_rw_teacher": "clip_dual"}, s)
        self.assertEqual((out["device"], out["teacher"]), ("cuda", "clip_dual"))
        self.assertEqual(images_api.jit_config({"xmoe_rw_config": {"teacher": "synthetic"}}, s)["teacher"],
                         "synthetic")

    def test_the_clip_tokenizer_folder_reaches_the_worker(self):
        """A single-file checkpoint carries weights and no vocabulary, so a real CLIP teacher needs a tokenizer
        folder of its own.  Where that lives is a fact about the machine, not about a turn, so it travels by
        environment name: the one the server was started with reaches the worker untouched, and a settings file
        that names "xmoe_rw_clip_tokenizer_dir" outvotes it without ever having to repeat the machine's path."""
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout)})
        with mock.patch.dict(os.environ):
            os.environ.pop("XMOE_RW_CLIP_TOKENIZER_DIR", None)
            self.assertNotIn("XMOE_RW_CLIP_TOKENIZER_DIR", images_api.jit_env({}, s))
            os.environ["XMOE_RW_CLIP_TOKENIZER_DIR"] = "/models/clip-tokenizer"
            self.assertEqual(images_api.jit_env({}, s)["XMOE_RW_CLIP_TOKENIZER_DIR"], "/models/clip-tokenizer")
            self.assertEqual(images_api.jit_env({"xmoe_rw_clip_tokenizer_dir": "/models/other"}, s)
                             ["XMOE_RW_CLIP_TOKENIZER_DIR"], "/models/other")
            # a config that names it blank means "the environment's", not "none at all"
            self.assertEqual(images_api.jit_env({"xmoe_rw_clip_tokenizer_dir": "  "}, s)
                             ["XMOE_RW_CLIP_TOKENIZER_DIR"], "/models/clip-tokenizer")

    def test_a_runaway_worker_is_bounded_by_a_cgroup_of_its_own(self):
        """The shape of the guard, and the machines that must not get one.  A worker that fell back to the CPU once
        unfolded 22 GiB of RSS plus 13 GiB of swap and took the vessel, ssh, and every other app down with it
        until somebody killed it by hand.  Inside a transient scope with a ceiling and no swap the same mistake
        costs exactly one process: the kernel kills the worker, the turn reports a dead drawer, the tier goes
        back, and the machine never notices."""
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout)})
        self.assertEqual(s["worker_memory_max_mib"], 12288)       # a synthesis turn's whole budget, said out loud
        self.assertEqual(images_api.jit_memory_wrap(s, scoped=True),
                         self.GUARD + ["-p", "MemoryMax=12288M", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=kill",
                                       "--"])
        # the settings and the environment both say how much, and 0 says never mind
        with mock.patch.dict(os.environ, {"XMOE_RW_WORKER_MEMORY_MAX_MIB": "4096"}):
            big = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout)})
            self.assertIn("MemoryMax=4096M", " ".join(images_api.jit_memory_wrap(big, scoped=True)))
        for off in ({"xmoe_rw_worker_memory_max_mib": 0}, {"xmoe_rw_worker_memory_max_mib": "0"}):
            with self.subTest(off=off):
                self.assertEqual(images_api.jit_memory_wrap(images_api.jit_settings(off), scoped=True), [])
        # a machine that cannot scope - a Mac, a container, a CI runner - gets no guard and no warning
        self.assertEqual(images_api.jit_memory_wrap(s, scoped=False), [])
        with mock.patch.object(images_api.sys, "platform", "darwin"):
            self.assertEqual(images_api.jit_memory_wrap(s, scoped=True), [])
        # and when the guard is on it sits in front of exactly the command that always ran, ahead of `-m`
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout), "xmoe_rw_idle_exit_s": 7.5})
        with mock.patch.object(images_api, "jit_scope_ready", lambda: True):
            self.assertEqual(images_api.jit_command(s),
                             self.GUARD + ["-p", "MemoryMax=12288M", "-p", "MemorySwapMax=0",
                                           "-p", "OOMPolicy=kill", "--", sys.executable,
                                           "-m", "xmoe_rw.workers.jit_image_worker", "--ndjson", "--idle-exit-s",
                                           "7.5"])
        with mock.patch.object(images_api, "jit_scope_ready", lambda: False):
            self.assertEqual(images_api.jit_command(s),
                             [sys.executable, "-m", "xmoe_rw.workers.jit_image_worker", "--ndjson", "--idle-exit-s",
                              "7.5"])

    def test_the_cgroup_offer_is_asked_once_and_remembered(self):
        """Whether this machine can put a child into a transient cgroup is a fact about the machine, not about a
        turn: it is asked once and remembered, so a turn never pays a fork for it, and every answer but a clean
        exit 0 means no guard - quietly, because a machine without systemd is nobody's error."""
        saved = images_api._jit_scope_ready
        try:
            calls = []

            def yes(cmd, **_kw):
                calls.append(list(cmd))
                return types.SimpleNamespace(returncode=0)

            images_api._jit_scope_ready = None
            with mock.patch.object(images_api.subprocess, "run", yes), \
                    mock.patch.object(images_api.shutil, "which", lambda name: "/usr/bin/systemd-run"), \
                    mock.patch.object(images_api.sys, "platform", "linux"):
                self.assertTrue(images_api.jit_scope_ready())
                self.assertTrue(images_api.jit_scope_ready())     # the second ask is the remembered answer
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][:4], ["systemd-run", "--user", "--scope", "--quiet"])
            for prop in ("MemoryMax=64M", "MemorySwapMax=0", "OOMPolicy=kill"):
                self.assertIn(prop, calls[0])                     # the probe carries what the worker will get
            # no systemd-run on the path: never asked, never guarded
            images_api._jit_scope_ready = None
            calls.clear()
            with mock.patch.object(images_api.subprocess, "run", yes), \
                    mock.patch.object(images_api.shutil, "which", lambda name: None), \
                    mock.patch.object(images_api.sys, "platform", "linux"):
                self.assertFalse(images_api.jit_scope_ready())
            self.assertEqual(calls, [])
            # one that refuses the probe, and one that cannot even fork it, are the same quiet no
            for refusal in (lambda cmd, **_kw: types.SimpleNamespace(returncode=1),
                            mock.Mock(side_effect=OSError("no user bus"))):
                images_api._jit_scope_ready = None
                with mock.patch.object(images_api.subprocess, "run", refusal), \
                        mock.patch.object(images_api.shutil, "which", lambda name: "/usr/bin/systemd-run"), \
                        mock.patch.object(images_api.sys, "platform", "linux"):
                    self.assertFalse(images_api.jit_scope_ready())
        finally:
            images_api._jit_scope_ready = saved

    @unittest.skipUnless(images_api.jit_scope_ready(), "this machine will not put a child in a transient scope")
    def test_a_guarded_worker_still_answers_over_the_same_pipe(self):
        """The guard watched on the machine that has it, rather than argued about.  A scope must exec the worker as
        this very process, so the NDJSON pipe, the job log and worker.close() keep working exactly as they did
        unwrapped - a guard nobody can talk to would be worse than no guard, and this is the only way to know."""
        gen = images_api.ImageGen(jit_cfg(self.d))
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout), "xmoe_rw_idle_exit_s": 5,
                                     "xmoe_rw_worker_memory_max_mib": 4096})
        self.assertTrue(images_api.jit_memory_wrap(s))            # the guard really is in front of this one
        work = Path(tempfile.mkdtemp(prefix="jit-", dir=str(gen.dir)))
        worker = images_api.JitWorker(gen, {}, s, work)
        worker.start()
        try:
            self.assertEqual((worker.healthy(timeout=30) or {}).get("event"), "status")
            pre = npy(work / "h_pre-1.npy", 16)
            self.assertTrue(worker.send({"cmd": "pre_evolve", "hidden_pre_path": str(pre), "prompt": "a girl"}))
            self.assertEqual((worker.wait_for(("pre_evolve_ready",), 30) or {}).get("event"), "pre_evolve_ready")
        finally:
            worker.close()
        self.assertEqual([row["event"] for row in worker.seen][:3],
                         ["status", "pre_evolve_accepted", "pre_evolve_ready"])
        self.assertIn("pre_evolve_ready", worker.log())           # stderr went to the log, not into the pipe

    def test_the_settings_xmoe_rw_reads_are_the_ones_this_server_can_pass(self):
        """Every key the worker takes as configuration must be reachable from this server's settings, and nothing
        outside that set may be sent: the worker refuses an unknown key on purpose, and a refusal that names the
        settings beats one that names the worker."""
        self.assertEqual(set(images_api.JIT_CONFIG_FIELDS), self.XMOE_RW_CONFIG)
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout)})
        for key in sorted(self.XMOE_RW_CONFIG):
            with self.subTest(key=key):
                row = images_api.jit_row("pre_evolve", {"xmoe_rw_config": {key: 0.5}}, s,
                                         hidden_pre_path="/x/h_pre-1.npy")
                # the one path-shaped key is read as a path, so it arrives trimmed to a string
                self.assertEqual(row.get(key), "0.5" if key == "checkpoint" else 0.5)

    def test_the_config_fields_match_the_real_checkout_when_one_is_installed(self):
        """The same claim against the real thing, on a machine that has xmoe_rw: XMOE_RW_DIR says where the checkout
        is, the table is read out of jit_synthesis.py without importing it (that would need torch), and the six
        keys a request carries itself are the only difference.  A runner with no checkout installed skips."""
        kinds = xmoerw_config_kinds()
        if kinds is None:
            self.skipTest("no xmoe_rw checkout named by XMOE_RW_DIR on this machine")
        carried = {"out_png", "seed", "width", "height", "steps", "cfg_scale"}
        self.assertTrue(carried <= kinds)
        self.assertEqual(kinds - carried, set(images_api.JIT_CONFIG_FIELDS))

    def test_the_tier_is_asked_patiently_because_an_answer_is_still_running(self):
        s = images_api.jit_settings({"xmoe_rw_dir": "x", "xmoe_rw_per_try_s": 1.0, "xmoe_rw_demote_wait_s": 8,
                                     "xmoe_rw_target_free_mib": 3600})
        cfg = images_api.jit_policy_cfg({}, s)
        self.assertEqual((cfg["demote_mode"], cfg["target_free_mib"], cfg["allow_pf_bypass"]),
                         ("target", 3600, True))
        self.assertEqual(cfg["timeout_s"], 1.0)                       # one quiet token boundary per try
        self.assertEqual(cfg["tries"], 6)                             # ... for as long as demote_wait_s allows
        # a folder that wants the card to itself, and a target the config set, both still reach the same shape
        cfg = images_api.jit_policy_cfg({"demote_mode": "partial", "target_free_mib": 5200,
                                         "allow_pf_bypass": False}, s)
        self.assertEqual((cfg["demote_mode"], cfg["target_free_mib"], cfg["allow_pf_bypass"]),
                         ("target", 5200, False))
        with self.assertRaises(images_api.ImageJobFailed):
            images_api.jit_policy_cfg({"demote_mode": "shuffle"}, s)

    def test_a_line_grows_tap_words_only_for_a_turn_that_asked(self):
        self.assertEqual(images_api.jit_tap_suffix("/x/tap-1", 8), " tap=/x/tap-1 cold=8")
        self.assertEqual(images_api.jit_tap_suffix("/x/tap-1", 8, 31), " tap=/x/tap-1 cold=8 taplayer=31")
        for where in ("", None, " ", "/x/a tap", "/x\nnewline"):
            with self.subTest(tap_dir=where):
                self.assertEqual(images_api.jit_tap_suffix(where), "")

    def test_the_cold_list_of_a_tap_line(self):
        self.assertEqual(images_api.parse_cold("3:12,7:900"), [[3, 12], [7, 900]])
        self.assertEqual(images_api.parse_cold([[3, 12], "7:900", "junk", "1:2:3"]), [[3, 12], [7, 900]])
        self.assertEqual(images_api.parse_cold(None), [])
        self.assertEqual(images_api.parse_cold(7), [])

    def test_a_tap_line_is_ours_only_when_it_points_at_our_own_folder(self):
        line = ("TAP 3 pre=/img/tap-a/h_pre-3.npy pre_rows=16 dim=2560 layer=31 cold=3:12,7:900")
        out = images_api.tap_row(line, "/img/tap-a")
        self.assertEqual(out, {"kind": "pre", "path": "/img/tap-a/h_pre-3.npy", "seq": 3, "rows": 16, "dim": 2560,
                               "layer": 31, "cold": [[3, 12], [7, 900]]})
        self.assertEqual(images_api.tap_row("TAP 4 post=/img/tap-a/h_post-4.npy rows=1 dim=2560", "/img/tap-a")
                         ["kind"], "post")
        for other in ("", None, "BSTAT 1 ok=1", "READY 4096 tap", "TAP 3", "TAP 3 layer=31",
                      "TAP 3 pre=/img/tap-b/h_pre-3.npy", "TAP 3 post=/img/h_post-3.npy"):
            with self.subTest(line=other):
                self.assertIsNone(images_api.tap_row(other, "/img/tap-a"))
        # two turns alive at once: each only ever reads the rows under its own directory
        self.assertIsNotNone(images_api.tap_row(line, "/img/tap-a"))
        self.assertIsNone(images_api.tap_row(line, "/img/tap-b"))

    def test_only_words_that_read_like_a_request_for_a_picture_start_it_early(self):
        def said(words):
            return images_api.should_pre_evolve([{"role": "user", "content": words}])
        for words in ("猫耳の少女が本を読む絵を描いて", "イラストをお願い", "挿絵がほしい", "この写真Similar",
                      "please draw a lighthouse", "an illustration of a harbor", "Make me a WALLPAPER",
                      "sketch the harbour", "photo of a cat", "artwork of a robot"):
            with self.subTest(words=words):
                self.assertTrue(said(words))
        for words in ("what is the capital of japan", "withdraw the offer", "an imaginary friend",
                      "the image_processor changed", "こんにちは", "", None,
                      [{"role": "assistant", "content": "絵を描きました"}]):
            with self.subTest(words=words):
                self.assertFalse(images_api.should_pre_evolve(
                    words if isinstance(words, list) else [{"role": "user", "content": words}]))

    def test_the_newest_user_turn_is_the_one_that_is_read(self):
        self.assertEqual(images_api.last_words([{"role": "user", "content": "one"},
                                                {"role": "assistant", "content": "two"},
                                                {"role": "user", "content": "three"}]), "three")
        self.assertEqual(images_api.last_words([{"role": "user", "content": [
            {"type": "text", "text": "a cat"}, {"type": "image_url", "image_url": {"url": "x"}},
            {"type": "text", "text": "and a hat"}]}]), "a cat and a hat")
        for junk in (None, {}, "nope", [{"role": "user"}], [{"role": "user", "content": []}]):
            with self.subTest(messages=junk):
                self.assertEqual(images_api.last_words(junk), "")

    def test_the_bootstrap_pairs_a_first_turn_invents(self):
        lines = ('1. "a lighthouse at dusk",\n2. cat in a bakery\n\n\nshort\n'
                 + "x" * 300 + "\n" + "a bridge over fog")
        got = images_api.parse_seeds(json.dumps(["a lighthouse at dusk, warm light, sea", "cat in a bakery"]))
        self.assertEqual(got, ["a lighthouse at dusk, warm light, sea", "cat in a bakery"])
        got = images_api.parse_seeds(lines)
        self.assertEqual(got, ["a lighthouse at dusk", "cat in a bakery", "short", "a bridge over fog"])
        # the numbering, the quotes and the trailing comma went; the 300-char ramble was too long for a prompt
        self.assertTrue(all(images_api.JIT_SEED_MIN <= len(x) <= images_api.JIT_SEED_MAX for x in got))
        self.assertEqual(len(images_api.parse_seeds("\n".join(
            "a different seed prompt number %d" % i for i in range(20)))), images_api.JIT_SEED_LIMIT)
        self.assertEqual(images_api.parse_seeds(None), [])
        self.assertEqual(images_api.parse_seeds("\n \n"), [])

    def test_the_seeds_come_from_the_config_then_the_state_then_the_vessel(self):
        gen = images_api.ImageGen(jit_cfg(self.d))
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout), "xmoe_rw_state_dir": str(self.d / "rw")})
        self.assertEqual(images_api.jit_seeds(gen, {"xmoe_rw_bootstrap_prompts": [" a, b ", "", "c"]}, s),
                         ["a, b", "c"])
        self.assertEqual(images_api.jit_seeds(gen, {}, s), [])      # seed_ask is only wired by _main
        (self.d / "rw").mkdir()
        gen.seed_ask = lambda: "a lighthouse at dusk, warm light"
        self.assertEqual(images_api.jit_seeds(gen, {}, s), [])      # a state that exists needs no bootstrap
        (self.d / "rw").rmdir()
        self.assertEqual(images_api.jit_seeds(gen, {}, s), ["a lighthouse at dusk, warm light"])
        gen.seed_ask = lambda: (_ for _ in ()).throw(RuntimeError("the vessel had nothing to say"))
        self.assertEqual(images_api.jit_seeds(gen, {}, s), [])      # a missing vocabulary costs no picture

    def test_the_verdict_becomes_what_the_worker_draws(self):
        job = {"prompt": "猫耳の少女が本を読む絵を描いて", "negative_prompt": "", "width": 1024, "height": 1024}
        images_api.jit_apply_verdict(job, {"prompt": "1girl, cat ears, reading a book",
                                           "negative_prompt": "lowres", "size": "832x1216"},
                                     {"max_side": 2048})
        self.assertEqual((job["prompt"], job["negative_prompt"], job["width"], job["height"]),
                         ("1girl, cat ears, reading a book", "lowres", 832, 1216))
        images_api.jit_apply_verdict(job, {"prompt": "", "size": "nonsense"}, {})
        self.assertEqual((job["prompt"], job["width"], job["height"]),
                         ("1girl, cat ears, reading a book", 832, 1216))

    def test_the_probe_ask_is_one_token_of_the_pictures_own_words(self):
        body = images_api.jit_probe_body("", "1girl, cat ears")
        self.assertEqual(body["max_tokens"], 1)
        self.assertEqual(body["temperature"], 0.0)
        self.assertFalse(body["stream"])
        self.assertEqual(body["messages"], [{"role": "user", "content": "1girl, cat ears"}])
        self.assertEqual(body["model"], images_api.MODEL_NAME)

    def test_the_numbers_survive_in_the_workers_own_log(self):
        log = ('synthesis: pre_evolve_accepted\n{"event": "pre_evolve_ready", "mode": "evolve"}\n'
               'not json at all\n{"event": "done", "mode": "bootstrap", "eval_cos": 0.5}\n')
        self.assertEqual(images_api.jit_last_row(log)["mode"], "bootstrap")
        self.assertEqual(images_api.jit_last_row(""), {})
        self.assertEqual(images_api.jit_last_row("{broken"), {})

    def test_a_turns_tap_folder_is_its_own_and_ends_with_it(self):
        gen = images_api.ImageGen(jit_cfg(self.d))
        tap = images_api.jit_tap_dir(gen)
        self.assertTrue(tap.is_dir())
        self.assertEqual(tap.parent, Path(gen.dir))
        self.assertTrue(tap.name.startswith("jit-tap-"))               # one turn's own scratch folder
        npy(tap / "h_pre-1.npy", 16)
        npy(tap / "h_post-1.npy", 1)
        (tap / "keep.txt").write_text("not ours")
        images_api.jit_sweep_tap(tap)
        self.assertFalse((tap / "h_pre-1.npy").exists())
        self.assertTrue((tap / "keep.txt").exists())                   # a folder that still holds something stays
        (tap / "keep.txt").unlink()
        images_api.jit_sweep_tap(tap)
        self.assertFalse(tap.exists())


    # ---------------------------------------------------------------------- how a fork gets matured
    def test_the_strategy_is_named_once_and_defaults_to_inline(self):
        """Which of xmoe_rw's three maturations this server asks for.  Unnamed it is "inline", because a settings
        file written before the learning pool existed must go on sending exactly the lines it always sent; the two
        background spellings are what let a worker stay standing and learn in the window between requests.  The
        config beats the environment beats the default, and a name outside the three is refused here - where the
        mistake names the settings - rather than inside a worker that has already paid for a torch."""
        self.assertEqual(images_api.jit_settings({})["evolve_strategy"], images_api.JIT_STRATEGY_INLINE)
        picked = images_api.jit_settings({"xmoe_rw_evolve_strategy": " Background_After_Clip "})
        self.assertEqual(picked["evolve_strategy"], images_api.JIT_STRATEGY_BACKGROUND)
        with mock.patch.dict(os.environ, {"XMOE_RW_EVOLVE_STRATEGY": "silent_maturation"}):
            self.assertEqual(images_api.jit_settings({})["evolve_strategy"], images_api.JIT_STRATEGY_SILENT)
            self.assertEqual(images_api.jit_settings({"xmoe_rw_evolve_strategy": "inline"})["evolve_strategy"],
                             images_api.JIT_STRATEGY_INLINE)
        for bad in ("clip_free", "background", "auto"):
            with self.subTest(bad=bad), self.assertRaises(ValueError) as got:
                images_api.jit_settings({"xmoe_rw_evolve_strategy": bad})
            self.assertIn('evolve_strategy" must be one of', str(got.exception))
        self.assertIs(images_api.jit_resident({}), False)
        for name, resident in ((images_api.JIT_STRATEGY_INLINE, False),
                               (images_api.JIT_STRATEGY_BACKGROUND, True),
                               (images_api.JIT_STRATEGY_SILENT, True)):
            with self.subTest(name=name):
                s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout), "xmoe_rw_evolve_strategy": name})
                self.assertIs(images_api.jit_resident({"evolve_strategy": name}), resident)
                row = images_api.jit_config({"xmoe_rw_config": {"evolve_steps": 4}}, s)
                self.assertEqual(row["evolve_strategy"], name)
                self.assertIs(images_api.jit_resident(row), resident)
        # a settings file that named the strategy itself beats the one this server would have injected, and one that
        # named something which is not a name at all travels untouched: this is a carrier, and xmoe_rw's own kind
        # check is the referee, so a mistake there still reaches the caller as the worker's own refusal
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout)})
        self.assertEqual(images_api.jit_config({"xmoe_rw_config": {"evolve_strategy": "silent_maturation"}}, s)
                         ["evolve_strategy"], "silent_maturation")
        odd = {"xmoe_rw_config": {"evolve_strategy": 0.5}}
        self.assertEqual(images_api.jit_config(odd, s)["evolve_strategy"], 0.5)
        self.assertEqual(images_api.jit_row("pre_evolve", odd, s, hidden_pre_path="/x/h_pre-1.npy")
                         ["evolve_strategy"], 0.5)

    def test_the_learning_window_a_standing_worker_may_use_is_asked_by_name(self):
        """How long a kept-open worker may go on maturing its fork after the picture went out.  By default the
        command line never mentions it: the plain per-turn worker has no learner to hand a window to, so one chunk
        and done is what it has always paid.  Only a settings file that asks gets the flag, which is what keeps the
        line every server has run so far that exact line."""
        base = [sys.executable, "-m", images_api.JIT_MODULE, "--ndjson", "--idle-exit-s", "120"]
        off = {"xmoe_rw_dir": str(self.checkout), "xmoe_rw_worker_memory_max_mib": 0}
        s = images_api.jit_settings(dict(off))
        self.assertEqual(s["bg_grace_s"], 0.0)
        self.assertEqual(images_api.jit_command(s), base)
        s = images_api.jit_settings(dict(off, xmoe_rw_bg_grace_s=2.5))
        self.assertEqual(images_api.jit_command(s), base + ["--bg-grace-s", "2.5"])
        with mock.patch.dict(os.environ, {"XMOE_RW_BG_GRACE_S": "20"}):
            s = images_api.jit_settings(dict(off))
            self.assertEqual(s["bg_grace_s"], 20.0)
            self.assertEqual(images_api.jit_command(s), base + ["--bg-grace-s", "20"])
        with self.assertRaises(ValueError) as got:
            images_api.jit_settings({"xmoe_rw_bg_grace_s": "later"})
        self.assertIn("bg_grace_s", str(got.exception))

    def test_a_pool_command_carries_the_pool_keys_and_a_draw_command_refuses_them(self):
        """The pool keys belong to the pool commands.  "origin_key" means nothing to "pre_evolve" and would reach
        xmoe_rw's own config as an unknown field, so the permission is per command rather than global: one mistyped
        key stays one mistake instead of turning into a draw that was refused for a reason nobody expected."""
        with mock.patch.dict(os.environ, {"XMOE_RW_EVOLVE_STRATEGY": ""}):
            s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout),
                                         "xmoe_rw_state_dir": str(self.d / "rw")})
            job = {"model_path": "/models/illustrious.safetensors"}
            row = images_api.jit_row("fork_l2", {}, s, job=job, origin_key="L12/E88", prefill_weight=0.4,
                                     l1_promoted=True, track=images_api.JIT_TRACK_GEN)
            self.assertEqual(row, {"cmd": "fork_l2", "rw_state_dir": str(self.d / "rw"),
                                   "checkpoint": "/models/illustrious.safetensors", "device": "auto",
                                   "teacher": "auto", "evolve_strategy": "inline", "origin_key": "L12/E88",
                                   "prefill_weight": 0.4, "l1_promoted": True, "track": "modality_gen",
                                   "promote_mode": "restore", "time_budget_s": 0.0})
            for cmd in ("pre_evolve", "finalize_and_render", "abort"):
                with self.subTest(cmd=cmd), self.assertRaises(images_api.ImageRequestError) as got:
                    images_api.jit_row(cmd, {}, s, job=job, hidden_pre_path="/x/h_pre-1.npy", top_k=4)
                self.assertIn("top_k", str(got.exception))
            for cmd, over in (("meta_map", {"top_k": 4}), ("pool_status", {}), ("bg_evolve_status", {}),
                              ("linguistic_step", {"track": "linguistic_rw",
                                                   "h_post_path": "/x/h_post-1.npy"})):
                with self.subTest(cmd=cmd):
                    self.assertEqual(images_api.jit_row(cmd, {}, s, job=job, **over)["cmd"], cmd)
            self.assertIs(images_api.jit_row("finalize_and_render", {}, s, job=job, keep_open=True)
                          ["keep_open"], True)
            self.assertNotIn("keep_open", images_api.jit_row("finalize_and_render", {}, s, job=job))

    def test_the_fired_experts_become_pool_origins_whichever_way_the_engine_names_them(self):
        """Who this turn's children were cloned from.  Today the engine names cold slots as "layer:expert" pairs;
        when it learns to say how hard one fired during prefill, whether its parent went back to the 2080 Ti and
        which track it belongs to, those facts are carried through untouched and beat the cold list.  Both spellings
        of the cold list mean the same thing, and no turn may depend on which one a line happened to use."""
        for cold in ([[3, 12], [7, 900]], "3:12,7:900"):
            with self.subTest(cold=cold):
                rows = images_api.jit_fork_rows({"cold": cold})
                self.assertEqual([row["origin_key"] for row in rows], ["L3/E12", "L7/E900"])
                self.assertEqual([row["l1_promoted"] for row in rows], [True, True])
                self.assertEqual([row["track"] for row in rows], [images_api.JIT_TRACK_GEN] * 2)
                self.assertEqual([row["prefill_weight"] for row in rows], [0.0, 0.0])
        rich = {"cold": [[3, 12]], "forks": [{"origin_key": "L9/E77", "prefill_weight": 0.75,
                                              "l1_promoted": False, "track": "linguistic_rw"},
                                             {"origin_key": "L9/E77"}, {"origin_key": "  "}, "not-a-fork"]}
        rows = images_api.jit_fork_rows(rich)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0], {"origin_key": "L9/E77", "prefill_weight": 0.75, "l1_promoted": False,
                                   "track": "linguistic_rw"})
        self.assertEqual(images_api.jit_fork_rows({}), [])
        self.assertEqual(images_api.jit_fork_rows(None), [])

    def test_a_server_with_no_standing_worker_says_which_half_is_missing(self):
        """The operator's view, before anybody has drawn.  A server with no checkout, a server whose strategy ends
        its worker with the turn, and a server that wanted a standing worker and has none are three different
        answers - and none of them is an exception, because this page is read while the vessel is answering."""
        quiet = images_api.jit_status(images_api.ImageGen(browse_cfg(self.d)))
        self.assertEqual((quiet["ok"], quiet["enabled"], quiet["strategy"], quiet["keep_open"], quiet["resident"],
                          quiet["learner"], quiet["pool"]), (True, False, "inline", False, False, None, None))
        plain = images_api.jit_status(images_api.ImageGen(jit_cfg(self.d)))
        self.assertEqual((plain["enabled"], plain["keep_open"], plain["resident"]), (True, False, False))
        self.assertEqual(plain["why"], f'evolve_strategy "{images_api.JIT_STRATEGY_INLINE}" ends its worker '
                                       'with the turn')
        cfg = jit_cfg(self.d)
        cfg["xmoe_rw_evolve_strategy"] = images_api.JIT_STRATEGY_BACKGROUND
        waiting = images_api.jit_status(images_api.ImageGen(cfg))
        self.assertTrue(waiting["keep_open"])
        self.assertEqual(waiting["why"], "no synthesis worker is standing")
        self.assertEqual((waiting["idle_exit_s"], waiting["memory_max_mib"]), (20, 0))

    def test_a_standing_worker_is_adopted_handed_back_and_taken_down_for_good(self):
        """The life of the one worker a server keeps between turns, with a real process in front of it.  It is
        planted once, handed back idle, adopted by the next request that finds it free, and taken down for good by
        whoever asks; the folder it draws into belongs to it, so it goes when it does - and never before."""
        gen = images_api.ImageGen(jit_cfg(self.d))
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout), "xmoe_rw_idle_exit_s": 60,
                                     "xmoe_rw_worker_memory_max_mib": 0})
        first, adopted = images_api.jit_hatch(gen, {}, s)
        self.addCleanup(images_api.jit_retire, first)
        self.assertIs(adopted, False)
        self.assertIs(gen.jit_holder, first)
        self.assertTrue(first.resident and first.sweeps)
        self.assertTrue(Path(first.work).name.startswith("jit-resident-"))
        self.assertEqual(Path(first.work).parent, Path(gen.dir))
        self.assertEqual((first.healthy(timeout=30) or {}).get("event"), "status")
        images_api.jit_park(gen, first)
        self.assertIs(gen.jit_holder, first)
        self.assertIs(first.busy, False)
        self.assertTrue(Path(first.work).is_dir())
        again, adopted = images_api.jit_hatch(gen, {}, s)
        self.assertIs(adopted, True)
        self.assertIs(again, first)
        # a request that arrives while the standing one is drawing does not queue behind a grow it cannot
        # interrupt: it plants a private worker, and hands that one straight back, because the server already has
        # somebody warm - and the private one takes its own folder with it, leaving the standing one untouched
        first.busy = True
        second, adopted = images_api.jit_hatch(gen, {}, s)
        self.assertIs(adopted, False)
        self.assertIsNot(second, first)
        self.assertIs(gen.jit_holder, first)
        images_api.jit_park(gen, second)
        wait_gone(second)
        self.assertFalse(Path(second.work).exists())
        self.assertIs(gen.jit_holder, first)
        self.assertTrue(Path(first.work).is_dir())
        images_api.jit_park(gen, first)
        images_api.jit_retire(gen.jit_holder)
        gen.jit_holder = None
        wait_gone(first)
        self.assertFalse(Path(first.work).exists())

    def test_the_ledger_answers_and_refuses_a_ledger_with_nowhere_to_live(self):
        """The pool side of the wire, against a real process.  Five commands, each answered with "<cmd>_ok" and
        none of them ending the turn; and the same five refused, in xmoe_rw's own words, when neither the request
        nor the environment says where the ledger lives.  A refusal leaves the worker standing: losing a booking is
        one line in the log, and a picture that still came out is worth more than a ledger that did not."""
        gen = images_api.ImageGen(jit_cfg(self.d))
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout), "xmoe_rw_worker_memory_max_mib": 0})
        state = self.d / "rw-ledger"
        work = Path(tempfile.mkdtemp(prefix="jit-", dir=str(gen.dir)))
        worker = images_api.JitWorker(gen, {}, s, work)
        worker.start()
        self.addCleanup(worker.close)
        self.assertEqual((worker.healthy(timeout=30) or {}).get("event"), "status")
        asked = [{"cmd": "fork_l2", "rw_state_dir": str(state), "origin_key": "L12/E88", "prefill_weight": 0.4,
                  "l1_promoted": True, "track": "modality_gen"},
                 {"cmd": "pool_status", "rw_state_dir": str(state)},
                 {"cmd": "bg_evolve_status"},
                 {"cmd": "meta_map", "rw_state_dir": str(state), "top_k": 2},
                 {"cmd": "linguistic_step", "rw_state_dir": str(state), "track": "linguistic_rw",
                  "h_post_path": str(npy(work / "h_post-1.npy", 1))}]
        got = {}
        for row in asked:
            cmd = row["cmd"]
            self.assertTrue(worker.send(row), cmd)
            got[cmd] = worker.wait_for((cmd + "_ok",), 30) or {}
            self.assertTrue(got[cmd].get("ok"), got[cmd])
        self.assertEqual(got["fork_l2"]["fork"], {**got["fork_l2"]["fork"], "fork_id": "F00001"})
        self.assertEqual((got["fork_l2"]["fork"]["fork_id"], got["fork_l2"]["fork"]["origin_key"],
                          got["fork_l2"]["fork"]["l1_promoted"], got["fork_l2"]["fork"]["track"],
                          got["fork_l2"]["fork"]["state"]),
                         ("F00001", "L12/E88", True, "modality_gen", "maturing"))
        self.assertEqual(got["fork_l2"]["manifest"], str(state / "pool_manifest.json"))
        self.assertEqual(got["pool_status"]["pool"]["live"], 1)
        self.assertEqual([rec["origin_key"] for rec in got["pool_status"]["forks_by_track"]["modality_gen"]],
                         ["L12/E88"])
        self.assertEqual(got["pool_status"]["forks_by_track"]["linguistic_rw"], [])
        learner = got["bg_evolve_status"]
        self.assertEqual((learner["state"], learner["strategy"]), ("new", "background_after_clip"))
        self.assertNotIn("graduated", learner)
        self.assertEqual([c["origin_key"] for c in got["meta_map"]["candidates"]], ["L12/E88"])
        self.assertLessEqual(len(got["meta_map"]["candidates"]), 2)
        self.assertEqual(got["linguistic_step"]["fork"]["track"], "linguistic_rw")
        self.assertEqual(got["linguistic_step"]["linguistic"]["alpha"], 0.0)
        # the same five with nowhere to keep their ledger.  The directory is checked before the request itself, so
        # a caller that forgot rw_state_dir learns that first - and the worker stays alive to be asked again
        dry = Path(tempfile.mkdtemp(prefix="jit-", dir=str(gen.dir)))
        with mock.patch.dict(os.environ, {"XMOE_RW_STATE_DIR": ""}):
            nobody = images_api.JitWorker(gen, {}, s, dry)
            nobody.start()
        self.addCleanup(nobody.close)
        self.assertEqual((nobody.healthy(timeout=30) or {}).get("event"), "status")
        for cmd, over in (("fork_l2", {"origin_key": "L3/E12"}), ("pool_status", {}), ("meta_map", {}),
                          ("linguistic_step", {"track": "linguistic_rw",
                                               "h_post_path": str(npy(dry / "h_post-1.npy", 1))})):
            with self.subTest(cmd=cmd):
                self.assertTrue(nobody.send(dict(over, cmd=cmd)))
                refused = nobody.wait_for(("error",), 30) or {}
                self.assertEqual(refused.get("event"), "error")
                self.assertEqual(refused.get("cmd"), cmd)
                self.assertIn("rw_state_dir", refused["error"])
            self.assertIs(nobody.gone(), False)
        self.assertTrue(nobody.send({"cmd": "bg_evolve_status"}))
        self.assertTrue((nobody.wait_for(("bg_evolve_status_ok",), 30) or {}).get("ok"))

    def test_a_first_turn_owns_the_drawer_before_the_page_can_see_it(self):
        """The race the live card actually hit, on the very first turn of a standing worker.

        jit_hatch plants a worker and hands it to the turn that planted it, and from that instant the turn owns the
        one reader thread of that process: status, then pre_evolve, then the picture - one answer per ask.  Until
        Commit 22 the freshly planted one was published as the server holder while still unread, so a status page
        that arrived during the first draw saw an idle standing worker, sent bg_evolve_status into the same pipe,
        and its wait_for threw away the rows the first turn was waiting for: the draw timed out at 30 seconds
        holding a png that had already been written.  So the holder is marked busy before it becomes visible at
        all, and a page that arrives mid-turn keeps its hands off the pipe."""
        gen = images_api.ImageGen(jit_cfg(self.d))
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout), "xmoe_rw_idle_exit_s": 60,
                                     "xmoe_rw_worker_memory_max_mib": 0})
        fd, where = tempfile.mkstemp(prefix="calls-", suffix=".jsonl", dir=str(self.d))
        os.close(fd)
        # sleep_pre holds the grow open across the whole of the page visit, as a real grow does on a real card
        over = {fake_jit.CALLS: where, fake_jit.MOCK: json.dumps({"sleep_pre": 1.5})}
        with mock.patch.dict(os.environ, over):
            worker, adopted = images_api.jit_hatch(gen, {}, s)
        self.addCleanup(images_api.jit_retire, worker)
        self.assertIs(adopted, False)
        self.assertIs(gen.jit_holder, worker)
        # the regression itself: a holder that is still being spoken to is never published as if it were idle
        self.assertIs(worker.busy, True, "the turn that planted this worker still owns its pipe")
        self.assertFalse(worker.askable())
        self.assertEqual((worker.healthy(timeout=30) or {}).get("event"), "status")
        self.assertTrue(worker.send({"cmd": "pre_evolve", "hidden_pre_path": "", "prompt": "a girl reading"}))
        pages: list = []
        readers = [threading.Thread(target=lambda: pages.append(images_api.jit_status(gen, ask=20)))
                   for _ in range(3)]
        for page in readers:
            page.start()
        got = worker.wait_for(("pre_evolve_ready",), 25)
        for page in readers:
            page.join(25)
        self.assertEqual((got or {}).get("event"), "pre_evolve_ready", "the turn kept its own answers")
        self.assertEqual(len(pages), 3, pages)
        for row in pages:
            self.assertEqual(row["why"], "a turn is speaking to it right now", row)
            self.assertIs(row["resident"], True)
            self.assertIsNone(row["learner"], "the page kept out of the pipe entirely")
            self.assertIsNone(row["pool"])
        # and the drawer agrees: nothing but the two commands of the turn ever reached it
        rows = [json.loads(line) for line in Path(where).read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual([row["cmd"] for row in rows], ["status", "pre_evolve"], rows)
        # handed back idle, it answers the very two questions it refused - the pipe came through undamaged
        images_api.jit_park(gen, worker)
        after = images_api.jit_status(gen, ask=20)
        self.assertEqual(after["why"], "", after)
        self.assertIsInstance(after["learner"], dict, after)
        self.assertIsInstance(after["pool"], dict, after)

    def test_one_idle_pipe_never_carries_two_readers_at_once(self):
        """The other side of it: a second page, and a new turn, arriving while a page is still asking.

        The look at askable() and the claim of busy must be one movement under the holder lock.  Look first and
        claim later, and both a second status page and a draw that hatches in between pass the test - then one of
        them reads the other's answer and throws it away, which is the lost picture again.  The gate here is what
        makes that observable: the first page stays inside wait_for until the test lets go, so "exactly one reader"
        is a number rather than a hope, and an answer that falls over halfway still hands the worker back."""
        cfg = jit_cfg(self.d)
        cfg["xmoe_rw_evolve_strategy"] = images_api.JIT_STRATEGY_BACKGROUND
        gen = images_api.ImageGen(cfg)
        s = images_api.jit_settings({"xmoe_rw_dir": str(self.checkout), "xmoe_rw_idle_exit_s": 60,
                                     "xmoe_rw_worker_memory_max_mib": 0})
        holder = StandingPipe()
        gen.jit_holder = holder
        holder.gate = threading.Event()
        answers: list = []
        page = threading.Thread(target=lambda: answers.append(images_api.jit_status(gen, ask=20)))
        page.start()
        self.assertTrue(holder.inside.wait(10), "the page was still asking")
        # the page holds the pipe: a second page keeps out, rather than reading the first answer for itself
        busy = images_api.jit_status(gen, ask=20)
        self.assertEqual(busy["why"], "a turn is speaking to it right now", busy)
        self.assertIs(busy["resident"], True)
        self.assertIsNone(busy["learner"])
        self.assertEqual([row["cmd"] for row in holder.sent], ["bg_evolve_status"],
                         "the second page sent nothing at all")
        # neither does a turn that arrives now: it plants a drawer of its own instead of adopting a busy one
        turned, adopted = images_api.jit_hatch(gen, {}, s)
        try:
            self.assertIs(adopted, False)
            self.assertIsNot(turned, holder)
            self.assertIs(gen.jit_holder, holder)
        finally:
            images_api.jit_retire(turned)
        self.assertEqual([row["cmd"] for row in holder.sent], ["bg_evolve_status"],
                         "and it asked the standing worker nothing either")
        self.assertEqual(holder.overlap, 1, "one reader at a time, or somebody loses a picture")
        holder.gate.set()
        page.join(20)
        self.assertFalse(page.is_alive())
        self.assertEqual(answers[0]["why"], "", answers[0])
        self.assertEqual([row["cmd"] for row in holder.sent], ["bg_evolve_status", "pool_status"], holder.sent)
        self.assertIsInstance(answers[0]["learner"], dict, answers[0])
        self.assertIsInstance(answers[0]["pool"], dict, answers[0])
        self.assertIs(holder.busy, False, "the pipe went back to the turns")
        # an answer that falls over halfway hands it back too, and the next ask finds a worker still worth asking
        holder.raises = True
        holder.sent.clear()
        broken = images_api.jit_status(gen, ask=20)
        self.assertTrue(broken["why"].startswith("bg_evolve_status could not be asked"), broken)
        self.assertIs(holder.busy, False, "even a page that fell over hands the pipe back")
        holder.raises = False
        again = images_api.jit_status(gen, ask=20)
        self.assertEqual(again["why"], "", again)
        self.assertIs(holder.busy, False)


class TapLatch(unittest.TestCase):
    """Which of several taps one turn keeps.  A turn with tools answers twice on one request - the first block of
    rows is what the user's own prompt left, the newest is what ended the answer - and growing from the second
    round's activations would grow from another sentence entirely."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.gen = images_api.ImageGen(jit_cfg(Path(self.tmp.name)))

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_first_block_is_the_one_the_turn_grows_from(self):
        turn = images_api.JitTurn(self.gen, None, self.gen.cfg, self.gen.jit, {}, None, "")
        tap = str(turn.tap_dir)
        try:
            for name, rows in (("h_pre-1.npy", 16), ("h_pre-2.npy", 16), ("h_post-1.npy", 1), ("h_post-2.npy", 1)):
                npy(Path(tap) / name, rows)
            turn.tap(f"TAP 1 pre={tap}/h_pre-1.npy pre_rows=16 dim={DIM} layer=31 cold=3:12")
            turn.tap(f"TAP 2 pre={tap}/h_pre-2.npy pre_rows=16 dim={DIM} layer=31 cold=3:12")
            turn.tap(f"TAP 1 post={tap}/h_post-1.npy rows=1 dim={DIM} layer=31")
            turn.tap(f"TAP 2 post={tap}/h_post-2.npy rows=1 dim={DIM} layer=31")
            self.assertTrue(turn.has_pre.is_set())
            self.assertEqual(turn.pre["seq"], 1)              # the rows the user's own prompt left
            self.assertEqual(turn.post["seq"], 2)             # the row that really ended the answer
        finally:
            images_api.ImageGen._sweep(turn.work)
            images_api.jit_sweep_tap(turn.tap_dir)



class EngineTap(unittest.TestCase):
    """The two engine-side rules the tap rests on: a request line grows tap= words only for a request that asked,
    and a "TAP ..." line goes to the turns that hung a hook - never into the tokens the client reads, and never as
    a failure of the answer that carries it."""

    def test_the_words_are_opt_in_per_request(self):
        # the tap words hang off the request's own cancel event, which is what generate() hands the engine
        def request(tap=None, cold=None, taplayer=None):
            return types.SimpleNamespace(_strata_tap=tap, _strata_cold=cold, _strata_taplayer=taplayer)

        quiet = types.SimpleNamespace(can_tap=True)
        for can_tap, cancel in ((False, request("/x/tap-1")), (True, object()), (True, request()),
                                (True, request("   "))):
            eng = types.SimpleNamespace(can_tap=can_tap)
            with self.subTest(can_tap=can_tap, tap=getattr(cancel, "_strata_tap", None)):
                self.assertEqual(StrataEngine.tap_suffix(eng, cancel), "")
        self.assertEqual(StrataEngine.tap_suffix(quiet, request("/x/tap-1", 4, 31)),
                         " tap=/x/tap-1 cold=4 taplayer=31")
        # a turn that named no cold count still gets the engine's default of eight
        self.assertEqual(StrataEngine.tap_suffix(quiet, request("/x/tap-1")), " tap=/x/tap-1 cold=8")

    def test_a_hook_that_falls_over_is_dropped_and_the_answer_goes_on(self):
        hooks, seen = [], []
        eng = types.SimpleNamespace(tap_hooks=hooks)

        def good(line):
            seen.append(line)

        def bad(line):
            raise RuntimeError("this turn is already gone")

        hooks.extend([bad, good])
        eng2 = types.SimpleNamespace(tap_hooks=hooks)
        StrataEngine._tap_route(eng2, "TAP 1 pre=/x/h_pre-1.npy")
        self.assertEqual(seen, ["TAP 1 pre=/x/h_pre-1.npy"])
        self.assertEqual(hooks, [good])                               # the dead one went, the answer did not
        StrataEngine._tap_route(eng2, "TAP 2 post=/x/h_post-2.npy")
        self.assertEqual(len(seen), 2)


# what a grown turn reports, as serve puts the figures beside the picture: the two ratios to three decimals, the
# three stage timings to two, everything else exactly as xmoe_rw said it
GROWN = {"synthesis_mode": "evolve", "clip_skipped": False, "teacher_blend": 0.35, "eval_cos": 0.912,
         "rw_version": 3, "cold_slots_used": 4, "stage_a1_sec": 1.23, "stage_a2_sec": 0.54, "stage_b_sec": 2.5,
         "overlapped_with_think": True, "encoder_skipped": False, "graduation_mode": "threshold",
         "applied_from_first": False, "cutoff_reason": "gated", "best_cos_at_cutoff": 0.912,
         "best_pooled_at_cutoff": 0.888, "train_elapsed_s": 12.34}


class SynthesisOverHttp(unittest.TestCase):
    """One Think-parallel synthesis turn from the outside, and the promise it may never break: the tier comes back.

    Every case here is a real POST to a real server on a real port - the bank table of serve/test_l2_tier as the
    spare card, serve/fixtures/fake_jit_worker.py as the drawer - so "the answer was never stopped", "the banks
    went back" and "this is what xmoe_rw was actually handed" are read off the wire rather than asserted about a
    thread.  The stand-in records every command it accepted (STRATA_JIT_CALLS) and its PNG is a hash of the words,
    seed and size it was told, so a test can tell which prompt got drawn, by which half of the turn, and whether
    the growth figures are the worker's own."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.script = [ANSWER, DRAWN]
        self.httpd = None
        self.start()

    def retire_drawer(self) -> None:
        """A worker the server left standing is the server's to hang up on.  Tests play that part before teardown:
        a resident process survives the folder it was drawing into, and the next request must not adopt a worker
        whose job folder the last test has already taken away."""
        gen = getattr(getattr(self, "svc", None), "images", None)
        holder = getattr(gen, "jit_holder", None)
        if holder is not None:
            images_api.jit_retire(holder)
            gen.jit_holder = None

    def tearDown(self):
        self.retire_drawer()
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        self.tmp.cleanup()

    def start(self, cfg=None, script=None, engine=None):
        """A server to talk to.  Several cases need a second setup - another verdict, another engine - and the
        first server must be off before the next one answers, or its threads outlive the folder they draw into."""
        self.retire_drawer()
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        self.engine = engine if engine is not None else GrownEngine(ByteTokenizer(), script or self.script)
        tok = getattr(self.engine, "tok", None) or ByteTokenizer()
        self.engine.loaded = True          # Service only moves the tier of an engine it believes is answering
        self.svc = Service(self.engine, tok, ChatTemplate(TEMPLATE))
        self.svc.images = images_api.ImageGen(cfg if cfg is not None else jit_cfg(self.d))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    # ------------------------------------------------------------------ the two endpoints, and the stream
    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=60) as r:
            return r.status, r.read()

    def chat(self, body):
        return self.post(CHAT, body)

    def stream(self, body):
        """The raw frames of a streamed answer: what an OpenAI parser sees, frame for frame."""
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=60)
        try:
            c.request("POST", CHAT, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            raw, status = r.read(), r.status
        finally:
            c.close()
        self.assertEqual(status, 200, raw)
        frames = [f for f in raw.decode().split("\n\n") if f]
        return [json.loads(f.partition("data: ")[2]) for f in frames[:-1] if f.startswith("data: ")], frames[-1]

    def opts(self, **kw):
        return {"backend": images_api.JIT_RUNNER, "model": CKPT, "seed": 7, **kw}

    def asked(self, **kw):
        return {"messages": [{"role": "user", "content": "猫耳の少女が本を読む絵を描いて"}], **kw}

    def body(self, prompt: str = "a girl reading a book", seed: int = 7, **kw) -> dict:
        """A plain POST /v1/images/generations for the synthesis backend - what the web page's Images tab sends, and
        the one shape of this turn where no Think runs beside the grow."""
        return {"prompt": prompt, "model": CKPT, "backend": images_api.JIT_RUNNER, "size": "832x1216",
                "seed": seed, "response_format": "b64_json", **kw}

    # ---------------------------------------------------------------------- what the worker was handed
    @contextlib.contextmanager
    def watched(self, mock_row=None):
        """Watch the drawer.  STRATA_JIT_CALLS makes the stand-in record every command it accepted, STRATA_JIT_SPAWNS
        one line per process it started, and STRATA_JIT_MOCK says how it behaves; all three reach it because JitWorker
        builds the child's environment out of os.environ.  What comes back reads the commands, and its .spawns reads
        the processes: that pair is how a test knows the turn was one conversation with one standing worker, rather
        than something that merely ended with a picture.

        The three names are held until the test ends, not only for the request.  The early half of a Think-parallel
        turn opens its drawer on a thread of its own (images.py, _run), and that thread reaches popen whenever the
        scheduler lets it - a moment after the answer has already gone back, the window shut, and the child left with
        nothing to record into.  Reading the file then waits for lines that can never arrive.  Holding them is what
        makes the recording true whenever the process starts; a second window in the same test still wins, because it
        overwrites the names with files of its own."""
        fd, where = tempfile.mkstemp(prefix="calls-", suffix=".jsonl", dir=str(self.d))
        os.close(fd)
        fd, born = tempfile.mkstemp(prefix="spawns-", suffix=".jsonl", dir=str(self.d))
        os.close(fd)
        over = {fake_jit.CALLS: where, fake_jit.SPAWNS: born}
        if mock_row is not None:
            over[fake_jit.MOCK] = json.dumps(mock_row)

        def commands(want: int = 0) -> list:
            return self.read_calls(where, want)

        commands.spawns = lambda want=0: self.read_calls(born, want)
        held = getattr(self, "_watch_held", None)
        if held is None:
            held = self._watch_held = {}
            self.addCleanup(self._watch_release)
        for name, value in over.items():
            held.setdefault(name, os.environ.get(name))
            os.environ[name] = value
        yield commands

    def _watch_release(self) -> None:
        """Put the drawer's three names back the way the test found them, once the test is over."""
        for name, value in (getattr(self, "_watch_held", None) or {}).items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._watch_held = {}

    @staticmethod
    def read_calls(where: str, want: int = 0) -> list:
        """Every line the stand-in recorded at `where` - a command it accepted, or a process it started - in the
        order it wrote them.  The abort of a turn nobody waits for lands after the request has answered, so this
        waits for the lines instead of trusting the moment."""
        until, rows = time.monotonic() + 15.0, []
        while True:
            rows = [json.loads(line) for line in Path(where).read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(rows) >= max(1, want) or time.monotonic() > until:
                return rows
            time.sleep(0.05)

    def assert_tier_back(self, pairs: int | None = None) -> list:
        """The spare card is whole again: the banks went back, the promote really went out, and every step down was
        answered by one step up - the same command shape a live tier was measured answering."""
        wait_tier_back(self.engine)
        moves = [a[0] for a in self.engine.asks]
        self.assertEqual(moves.count("demote"), moves.count("promote"), self.engine.asks)
        self.assertEqual(moves[-1], "promote", self.engine.asks)
        if pairs is not None:
            self.assertEqual(moves, ["demote", "promote"] * pairs, self.engine.asks)
        return moves

    def watch_sweeps(self) -> list:
        """What a turn deleted on its way out.  The rows a synthesis turn grows from are one turn's private scratch,
        unlinked by the turn itself, so the list the sweep carried away is the only proof they were real files and
        not just names on a line."""
        real, seen = images_api.jit_sweep_tap, []

        def peek(where):
            folder = Path(where)
            if folder.is_dir():
                seen.extend(sorted(p.name for p in folder.glob("h_*.npy")))
            return real(where)

        images_api.jit_sweep_tap = peek
        self.addCleanup(setattr, images_api, "jit_sweep_tap", real)
        return seen

    def wait_swept(self, seen: list, seconds: float = 10.0) -> list:
        """Wait until the sweep has really run.  The answer is on the wire before the request's own finally
        (serve/server.py, _jit_finish) takes the tap folder away, so a client that already holds its rows can still
        be ahead of that finally: reading the list the moment the request comes back is scheduling luck, and on a
        quiet box the luck runs out.  Waiting is what makes the check say what it means."""
        until = time.monotonic() + seconds
        while not seen and time.monotonic() < until:
            time.sleep(0.02)
        return seen

    # ---------------------------------------------------------------------------------- the turn that grew
    def test_a_turn_the_prompt_asked_for_grows_beside_its_own_answer(self):
        with self.watched() as calls:
            status, out = self.chat(self.asked(auto_image=True, image_options=self.opts()))
        self.assertEqual(status, 200, out)
        # the answer is the client's, untouched: a synthesis turn adds a picture, it does not rewrite a sentence
        self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])
        pic = out["strata_image"]
        self.assertTrue(pic["draw"], pic)
        self.assertEqual(pic["backend"], images_api.JIT_RUNNER)
        self.assertEqual((pic["prompt"], pic["negative_prompt"], pic["size"]),
                         ("1girl, cat ears, reading a book", "lowres, jpeg artifacts", "832x1216"))
        self.assertEqual({k: pic[k] for k in images_api.JIT_METRICS}, GROWN)
        # the picture is stored like every other one, so the page and the download link behave identically
        self.assertIn("/v1/images/files/", pic["url"])
        self.assertEqual(self.get(pic["url"][len(self.base):])[1],
                         fake_jit.png(832, 1216, 7, "1girl, cat ears, reading a book"))
        # and the card: the hot half stayed, the ask was the configured target, and both halves of the move happened
        self.assertEqual((pic["l2"]["mode"], pic["l2"]["target_free_mib"]), ("target", 3600))
        self.assertTrue(pic["l2"]["demote"]["ok"], pic["l2"])
        self.assertTrue(pic["l2"]["promote"]["ok"], pic["l2"])
        self.assertEqual(self.engine.asks[0], ("demote", 3600, None, False, True, 1.0))
        self.assert_tier_back(1)
        self.assertEqual(self.engine.calls, 2)        # the answer, then the verdict - nothing else
        self.assertEqual(self.engine.seq, 1)          # one block of hidden states, the prompt's own
        self.assertEqual(self.svc.images.totals["images"], 0)   # the early half stores, the pipeline never ran

    def test_the_rows_cold_slots_and_picture_xmoe_rw_was_actually_handed(self):
        swept = self.watch_sweeps()
        with self.watched() as calls:
            self.chat(self.asked(auto_image=True, image_options=self.opts()))
        rows = calls(2)
        self.assertEqual([r["cmd"] for r in rows], ["pre_evolve", "finalize_and_render"])
        pre, fin = rows
        self.assertEqual(pre["cold_experts"], [[3, 12], [7, 900]])      # straight off the engine's TAP line
        self.assertTrue(pre["threaded"], "Stage A-1 must be offered as background work beside the Think")
        self.assertEqual(pre["rw_state_dir"], str(self.d / "rw-state"))
        self.assertTrue(pre["hidden_pre_path"].endswith("h_pre-1.npy"), pre["hidden_pre_path"])
        self.assertIn("/jit-tap-", pre["hidden_pre_path"])     # one turn's scratch, never /tmp
        self.assertIn(Path(pre["hidden_pre_path"]).name, self.wait_swept(swept),
                      "the rows the tap left have to really be there for the worker to grow from")
        self.assertNotIn("bootstrap_prompts", pre)   # no state folder and no vocabulary: nothing to bootstrap
        self.assertEqual(fin["h_post_path"], pre["hidden_pre_path"].replace("h_pre-1.npy", "h_post-1.npy"))
        self.assertEqual(fin["prompt"], "1girl, cat ears, reading a book")   # the verdict's words, not the user's
        self.assertEqual((fin["width"], fin["height"]), (832, 1216))
        self.assertEqual(fin["seed"], 7)
        self.assertTrue(fin["out_png"].endswith("out.png"), fin["out_png"])
        # the checkpoint, which is the whole reason this turn ever died.  Nothing in this server's "images" section
        # names one (jit_cfg does not): the model came on the request, as a browser pick, and the Think-parallel
        # half of the turn - which runs on its own thread, long before the pipeline - must be handed the same file
        # the request itself would have drawn from.  An empty one instead is a folder to xmoe_rw (Path("") == "."),
        # and the card reported "IsADirectoryError: [Errno 21] Is a directory: '.'"
        self.assertIn("checkpoint", pre, "Stage A-1 encodes the teacher, so it needs the file too")
        self.assertEqual(pre["checkpoint"], fin["checkpoint"])
        self.assertEqual(Path(pre["checkpoint"]).name, "illustrious.safetensors")
        self.assertEqual(Path(pre["checkpoint"]).parent.name, "checkpoints")   # resolved inside the browse root

    def test_a_verdict_that_said_no_stops_the_growth_and_draws_nothing(self):
        with self.watched() as calls:
            self.start(script=[ANSWER, NOT_ASKED])
            status, out = self.chat(self.asked(auto_image=True, image_options=self.opts()))
        self.assertEqual(status, 200, out)
        self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])
        self.assertEqual(out["strata_image"], {"draw": False, "prompt": "", "reason": "not asked"})
        self.assertEqual(self.svc.images.totals["images"], 0)
        self.assertEqual([r["cmd"] for r in calls(2)], ["pre_evolve", "abort"])   # no CLIP load for nobody's picture
        self.assert_tier_back(1)

    def test_a_streamed_answer_ends_with_the_picture_and_stays_an_openai_stream(self):
        chunks, last = self.stream(self.asked(auto_image=True, stream=True, image_options=self.opts()))
        self.assertEqual(last, "data: [DONE]")
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        for one in chunks[:-1]:
            self.assertNotIn("strata_image", one)      # the picture rides once, at the very end, never between tokens
        tail = chunks[-1]
        self.assertEqual(tail["choices"], [])
        self.assertTrue(tail["strata_image"]["draw"], tail)
        self.assertEqual({k: tail["strata_image"][k] for k in images_api.JIT_METRICS}, GROWN)
        self.assert_tier_back(1)

    def test_a_worker_that_never_says_it_is_ready_still_draws_when_asked(self):
        with self.watched({"silent": True}):
            status, out = self.chat(self.asked(auto_image=True, image_options=self.opts()))
        self.assertEqual(status, 200, out)
        pic = out["strata_image"]
        self.assertTrue(pic["draw"], pic)
        self.assertIn("/v1/images/files/", pic["url"])
        self.assertEqual({k: pic[k] for k in images_api.JIT_METRICS}, GROWN)
        self.assert_tier_back(1)

    def test_a_worker_that_died_before_the_picture_reports_it_and_keeps_the_answer(self):
        for mock_row, want_mode in (({"die_mid_render": True}, False), ({"no_png": True}, True)):
            with self.subTest(mock=mock_row):
                self.start()
                with self.watched(mock_row):
                    status, out = self.chat(self.asked(auto_image=True, image_options=self.opts()))
                self.assertEqual(status, 200, out)
                self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])
                pic = out["strata_image"]
                self.assertTrue(pic["draw"], pic)          # the turn did try; what failed was the picture
                self.assertIn("error", pic)
                self.assertNotIn("url", pic)
                self.assertEqual("synthesis_mode" in pic, want_mode)
                self.assert_tier_back(1)

    # --------------------------------------------------------------------- the fallbacks, and their one cost
    def test_a_worker_that_never_answered_falls_back_to_a_second_standing_worker(self):
        """The first drawer walked away before it had read a word.  Nothing was asked wrongly, so the fallback is not
        another kind of turn: the ordinary pipeline starts a standing worker of its own and asks it the same three
        questions in the same order - which is also why the card steps down and comes back twice here, not once."""
        with self.watched({"die_first": True}) as calls:
            probe_stub(self.svc.images)     # what _main wires when the answer left no rows for the early half
            status, out = self.chat(self.asked(auto_image=True, image_options=self.opts()))
        self.assertEqual(status, 200, out)
        self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])
        pic = out["strata_image"]
        self.assertTrue(pic["draw"], pic)
        self.assertIn("/v1/images/files/", pic["url"])
        self.assertEqual({k: pic[k] for k in images_api.JIT_METRICS}, GROWN)
        self.assertEqual(self.svc.images.totals["images"], 1)      # the ordinary pipeline drew it after all
        born = calls.spawns(2)
        self.assertEqual([r["form"] for r in born], ["ndjson", "ndjson"], born)
        self.assertEqual(len({r["pid"] for r in born}), 2, born)  # the drawer that died, and the one that replaced it
        rows = calls(3)
        self.assertEqual([r["cmd"] for r in rows], ["status", "pre_evolve", "finalize_and_render"], rows)
        self.assertEqual({r["_pid"] for r in rows}, {born[1]["pid"]},
                         "the picture came from the second worker, asked over NDJSON like any other turn")
        self.assert_tier_back(2)                          # the early step down went back before the second was asked

    def test_a_worker_that_died_while_growing_reports_the_picture_it_never_wrote(self):
        """A worker that took the grow and died there owns this turn: nothing was started wrongly, so there is
        nothing to redo - the turn says what failed, hands the card back once, and keeps the answer."""
        with self.watched({"die_after_pre": True}):
            status, out = self.chat(self.asked(auto_image=True, image_options=self.opts()))
        self.assertEqual(status, 200, out)
        self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])
        pic = out["strata_image"]
        self.assertTrue(pic["draw"], pic)                 # the turn did grow; what died was the picture
        self.assertIn("wrote no picture", pic["error"])
        self.assertNotIn("url", pic)
        self.assertEqual(self.svc.images.totals["images"], 0)    # it did not fall back: this half owns the turn
        self.assert_tier_back(1)

    def test_a_synthesis_draw_with_nowhere_to_take_a_tap_says_so_and_costs_the_answer_nothing(self):
        with self.watched({"die_on_start": True}):   # nothing grew early, so the fallback needs the server's probe
            status, out = self.chat(self.asked(auto_image=True, image_options=self.opts()))
        self.assertEqual(status, 200, out)
        self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])
        pic = out["strata_image"]
        self.assertIs(pic["draw"], False)
        self.assertIn("no text engine running", pic["error"])
        self.assertGreaterEqual(self.svc.images.totals["failed"], 1)
        self.assert_tier_back(2)              # the early step down, then the one the fallback draw itself asked for

    def test_a_prompt_that_reused_its_whole_cache_never_steps_the_card_down_on_its_own(self):
        cfg = jit_cfg(self.d)
        cfg["xmoe_rw_tap_wait_s"] = 1                     # nothing is coming: do not sit waiting for a TAP line
        self.start(cfg=cfg, engine=UntappedEngine(ByteTokenizer(), [ANSWER, DRAWN]))
        with self.watched():
            probe_stub(self.svc.images)        # only the fallback needs rows, and only the server can take them
            status, out = self.chat(self.asked(auto_image=True, image_options=self.opts()))
        self.assertEqual(status, 200, out)
        pic = out["strata_image"]
        self.assertTrue(pic["draw"], pic)
        self.assertEqual({k: pic[k] for k in images_api.JIT_METRICS}, GROWN)
        self.assertEqual(self.engine.seq, 0)              # the engine was never asked to leak anything it lacked
        self.assertEqual(self.svc.images.totals["images"], 1)
        self.assert_tier_back(1)                          # only the one demote the fallback draw itself asked for

    def test_a_plain_image_request_synthesizes_through_the_same_pipeline(self):
        probe_stub(self.svc.images)
        status, out = self.post(IMAGES, self.body())
        self.assertEqual(status, 200, out)
        self.assertEqual(out["data"][0]["b64_json"], base64.b64encode(
            fake_jit.png(832, 1216, 7, "a girl reading a book")).decode())
        self.assertEqual(list(out["strata"]["synthesis"]), list(images_api.JIT_METRICS))
        self.assertEqual(out["strata"]["gpu_policy"], "l2_demote")
        self.assertEqual(self.engine.calls, 0)            # the tap came from the stub, not from a second turn
        self.assertEqual(self.svc.images.totals["images"], 1)
        self.assert_tier_back(1)

    # ------------------------------------------------ the standing drawer, as the only way to ask for a synthesis
    def test_a_plain_image_request_walks_one_standing_worker_from_status_to_done(self):
        """The turn that used to be a child which exits when it is done.  xmoe_rw's loop answers one command per line
        and stops Stage A-1 inside finalize_and_render, so a picture asked for over HTTP is worth asking for exactly
        the way a Think-parallel turn asks for one - and the two files that prove it are the commands it was given
        and the single process they were given to.  A "--request" child answers one oneshot and exits, and that is
        how a real turn ended up reporting cold slots nobody could tell had grown: nothing sends one any more."""
        probe_stub(self.svc.images)
        with self.watched() as calls:
            status, out = self.post(IMAGES, self.body())
        self.assertEqual(status, 200, out)
        rows = calls(3)
        self.assertEqual([r["cmd"] for r in rows], ["status", "pre_evolve", "finalize_and_render"], rows)
        pre, fin = rows[1], rows[2]
        self.assertTrue(pre["threaded"], "the grow is opened as work, so a Think can run beside it")
        self.assertTrue(pre["hidden_pre_path"].endswith("h_pre-1.npy"), pre["hidden_pre_path"])
        self.assertEqual(fin["prompt"], "a girl reading a book")
        self.assertEqual(fin["seed"], 7)
        born = calls.spawns(1)
        self.assertEqual(len(born), 1, born)
        self.assertEqual(born[0]["form"], "ndjson", born)
        self.assertNotIn("--request", born[0]["argv"], born)
        self.assertEqual({r["_pid"] for r in rows}, {born[0]["pid"]}, "one turn, one conversation, one process")
        self.assertEqual(list(out["strata"]["synthesis"]), list(images_api.JIT_METRICS))
        self.assertEqual(self.svc.images.totals["images"], 1)
        self.assert_tier_back(1)

    def test_every_synthesis_turn_gets_a_drawer_of_its_own(self):
        """Two requests, two processes.  The loop holds one session - this turn's cold slots, its CLIP, its stage -
        and handing a second request the first one's drawer would draw a picture out of somebody else's growth."""
        probe_stub(self.svc.images)
        with self.watched() as calls:
            for seed in (7, 8):
                status, out = self.post(IMAGES, self.body(seed=seed))
                self.assertEqual(status, 200, out)
        born = calls.spawns(2)
        self.assertEqual([r["form"] for r in born], ["ndjson", "ndjson"], born)
        self.assertEqual([r["ordinal"] for r in born], [1, 2], born)
        self.assertEqual(len({r["pid"] for r in born}), 2, born)
        self.assertEqual([r["cmd"] for r in calls(6)], ["status", "pre_evolve", "finalize_and_render"] * 2)
        self.assertEqual(self.svc.images.totals["images"], 2)
        self.assert_tier_back(2)

    def test_a_drawer_that_stayed_alive_but_never_answered_says_which_question_it_missed(self):
        """Alive and mute is a third way a turn ends, and it used to look exactly like a draw that ran out of time.
        The worker answers nothing to the question that opens a turn, so the turn names that question - and ends on
        its own startup clock, not after a whole timeout_s of hoping for a picture that was never going to arrive."""
        cfg = jit_cfg(self.d)
        cfg["xmoe_rw_startup_timeout_s"] = 1                     # the clock that is supposed to fire, and only it
        self.start(cfg=cfg)
        probe_stub(self.svc.images)
        t0 = time.monotonic()
        with self.watched({"mute_status": True}):
            status, out = self.post(IMAGES, self.body(prompt="a girl by a window"))
        took = time.monotonic() - t0
        self.assertEqual(status, 500, out)
        self.assertIn("status check", out["error"]["message"], out)
        self.assertNotIn("timeout_s", out["error"]["message"], out)
        self.assertLess(took, 20.0, f"the startup clock did not shorten the turn: {took:g} s")
        self.assertEqual(self.svc.images.totals["images"], 0)
        self.assertGreaterEqual(self.svc.images.totals["failed"], 1)
        self.assert_tier_back(1)

    def test_a_checkout_without_a_working_interpreter_reports_that_and_hands_the_card_back(self):
        """The other way a worker never answers: there is nothing to exec.  Reported as what it is, once, and the
        spare card goes back up - the picture cost the turn, and the card cost anybody nothing."""
        cfg = jit_cfg(self.d)
        cfg["xmoe_rw_python"] = str(self.d / "no-venv" / "python")
        self.start(cfg=cfg)
        probe_stub(self.svc.images)
        status, out = self.post(IMAGES, self.body(prompt="a girl by a window"))
        self.assertEqual(status, 500, out)
        self.assertIn("did not start", out["error"]["message"], out)
        self.assertGreaterEqual(self.svc.images.totals["failed"], 1)
        self.assert_tier_back(1)

    def test_a_drawer_that_was_asked_nothing_frees_the_card_by_itself(self):
        """The self-timeout serve hands the drawer, by the name xmoe_rw reads it.  A server that went away mid-turn
        leaves a worker holding the spare card with nobody left to hang up, and --idle-exit-s is the only thing that
        ends such a process: this asks for one second of it and reads the worker's own answer, so a config that
        spells the number as xmoe_rw_idle_exit_s provably reaches the command line rather than sitting unread."""
        cfg = jit_cfg(self.d)
        cfg["xmoe_rw_idle_exit_s"] = 1                     # the worker's clock, not serve's: nobody asks it anything
        gen = images_api.ImageGen(cfg)
        work = Path(tempfile.mkdtemp(prefix="jit-", dir=str(gen.dir)))
        worker = images_api.JitWorker(gen, cfg, images_api.jit_settings(cfg), work)
        worker.start()
        self.addCleanup(worker.close)
        row = worker.wait_for(("idle_timeout",), 15)
        self.assertIsNotNone(row, "the idle clock serve asked for never went off")
        self.assertEqual(row["event"], "idle_timeout", row)
        self.assertEqual(row["state"], "new", row)
        # the answer arrives a moment before the process does: this waits for the exit, because "it said it was
        # finished" and "the card is free" are two facts, and the second one is the reason the clock exists
        until = time.monotonic() + 10.0
        while not worker.gone() and time.monotonic() < until:
            time.sleep(0.05)
        self.assertTrue(worker.gone(), row)

    # ----------------------------------------------------------------- what must stay exactly as it was
    def test_the_switch_off_leaves_the_answer_and_the_card_completely_alone(self):
        for extra in ({}, {"auto_image": False}, {"auto_image": "false"}):
            with self.subTest(extra=extra):
                self.start()
                status, out = self.chat(self.asked(**extra))
                self.assertEqual(status, 200, out)
                self.assertNotIn("strata_image", out)
                self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])
                self.assertEqual(self.engine.asks, [])    # no demote, no promote, no worker, no tap
                self.assertEqual(self.engine.seq, 0)

    def test_an_ordinary_backend_is_not_touched_by_any_of_this(self):
        with mock.patch.object(images_api, "sd_cli_args", fake_args), \
                mock.patch.object(images_api.JitWorker, "start") as started:
            status, out = self.chat(self.asked(auto_image=True, image_options={"backend": "sd-cli",
                                                                              "model": CKPT, "seed": 11}))
        self.assertEqual(status, 200, out)
        pic = out["strata_image"]
        self.assertTrue(pic["draw"], pic)
        self.assertEqual(pic["backend"], "sd-cli")
        self.assertEqual(pic["gpu_policy"], "l2_demote")
        self.assertNotIn("synthesis_mode", pic)
        self.assertEqual(started.call_count, 0)
        self.assertEqual(self.engine.seq, 0)
        self.assert_tier_back(1)

    def test_a_server_that_offers_no_synthesis_backend_answers_as_it_always_did(self):
        # the same claim with the environment closed: this machine may well keep an xmoe_rw, and a
        # server that names none must still answer exactly as it did before Commit 16 ever existed
        away = {"XMOE_RW_DIR": "", "XMOE_RW_PYTHON": "", "XMOE_RW_STATE_DIR": ""}
        with mock.patch.dict(os.environ, away):
            self.start(cfg=browse_cfg(self.d))               # folders, but no xmoe_rw checkout: no synthesis at all
            status, raw = self.get("/v1/status")
            self.assertEqual(status, 200)
            self.assertNotIn(images_api.JIT_RUNNER, json.loads(raw)["image_generation"]["backends"])
            status, out = self.post(IMAGES, {"prompt": "a girl", "model": CKPT,
                                             "backend": images_api.JIT_RUNNER})
            self.assertEqual(status, 500, out)
            self.assertIn("xmoe_rw_dir", out["error"]["message"])
            status, out = self.chat(self.asked(auto_image=True, image_options=self.opts()))
            self.assertEqual(status, 200, out)
            self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])
            self.assertIs(out["strata_image"]["draw"], False)
            self.assertIn("xmoe_rw_dir", out["strata_image"]["error"])
            self.assertEqual(self.engine.asks, [])            # and the spare card never heard a word about it

    # ---------------------------------------------- the learner that keeps working after the picture went out
    def test_a_background_turn_hands_the_card_back_and_keeps_learning_behind_it(self):
        """First the picture, then the learning - and one standing drawer for both.

        "background_after_clip" is the strategy that promises never to make anybody wait for a student: the first
        draw leaves on the teacher's conditioning, the L2 tier steps back up the moment the bytes are in hand, and
        the idle window between two requests is spent maturing the fork inside the worker that stayed behind.
        Watched here off the wire rather than off a thread - one process for both turns, the pool booked before the
        grow, the draw asking to keep the drawer, and every row of the second turn carrying the step it was handed
        the weights at.  Nothing in it waits for the learner: the answer, the picture and the card all come back
        while it is still running."""
        cfg = jit_cfg(self.d)
        cfg["xmoe_rw_evolve_strategy"] = images_api.JIT_STRATEGY_BACKGROUND
        self.start(cfg=cfg, script=[ANSWER, DRAWN, ANSWER, DRAWN])
        with self.watched() as calls:
            status, out = self.chat(self.asked(auto_image=True, image_options=self.opts()))
            self.assertEqual(status, 200, out)
            self.assertTrue(out["strata_image"]["draw"], out["strata_image"])
            self.assert_tier_back(1)                     # the vessel has its card back, and the learner did not
            rows = calls(4)
            self.assertEqual([r["cmd"] for r in rows],
                             ["fork_l2", "fork_l2", "pre_evolve", "finalize_and_render"], rows)
            self.assertEqual([r["origin_key"] for r in rows[:2]], ["L3/E12", "L7/E900"], rows)
            self.assertEqual({r["track"] for r in rows[:2]}, {images_api.JIT_TRACK_GEN}, rows)
            self.assertIs(rows[-1]["keep_open"], True, rows[-1])
            self.assertTrue(rows[0]["checkpoint"], "the pool was told from a real checkpoint, not an empty string")
            self.assertEqual(rows[0]["checkpoint"], rows[-1]["checkpoint"], rows)
            self.assertFalse(any("_yielded_at" in r for r in rows),
                             "nothing was maturing yet, so the first turn had nothing to be handed back")
            born = calls.spawns(1)
            self.assertEqual([r["form"] for r in born], ["ndjson"], born)
            first_pid = born[0]["pid"]
            holder = self.svc.images.jit_holder
            self.assertIsNotNone(holder, "the drawer went back to the server, it did not hang up")
            self.assertFalse(holder.gone(), holder)

            status, out = self.chat(self.asked(auto_image=True, image_options=self.opts(seed=9)))
            self.assertEqual(status, 200, out)
            self.assertTrue(out["strata_image"]["draw"], out["strata_image"])
            rows = calls(8)
            self.assertEqual(len(calls.spawns(1)), 1, "the second turn found the drawer it wanted already warm")
            self.assertEqual({r["_pid"] for r in rows[4:]}, {first_pid}, rows[4:])
            for row in rows[4:]:
                self.assertIsInstance(row.get("_yielded_at"), int,
                                     "the learner was still running, and every command had to wait for its step")
            self.assert_tier_back(2)
        self.assertEqual(self.svc.images.totals["images"], 0)   # a chat picture is still not an image job

    def test_a_graduated_fork_draws_the_next_picture_with_no_teacher_at_all(self):
        """The whole point of the background learner: the second picture needs no CLIP.

        The stand-in steps its learner once per status ask - xmoe_rw's runs on its own thread, and asking is all
        serve can do - so the gate is a fact a test can reach instead of a race against the machine.  Both cosines
        clearing is what opens it: the first picture comes out with a teacher, the learner graduates, and the
        second comes out direct_clip_free / clip_skipped / teacher_blend 0.0 from the very same process."""
        cfg = jit_cfg(self.d)
        cfg["xmoe_rw_evolve_strategy"] = images_api.JIT_STRATEGY_BACKGROUND
        self.start(cfg=cfg)
        probe_stub(self.svc.images)
        wanted = ("synthesis_mode", "clip_skipped", "teacher_blend")
        with self.watched() as calls:
            status, out = self.post(IMAGES, self.body())
            self.assertEqual(status, 200, out)
            self.assertEqual({k: out["strata"]["synthesis"][k] for k in wanted},
                             {"synthesis_mode": "evolve", "clip_skipped": False, "teacher_blend": 0.35}, out)
            rows = calls(4)
            self.assertEqual([r["cmd"] for r in rows],
                             ["status", "fork_l2", "pre_evolve", "finalize_and_render"], rows)
            self.assertEqual(rows[1]["rw_state_dir"], str(self.d / "rw-state"),
                             "the ledger has to be told where the ledger lives")
            self.assertIsNotNone(self.svc.images.jit_holder)

            st, until = {}, time.monotonic() + 15.0
            while time.monotonic() < until:
                st = self.svc.jit_status()
                if (st.get("learner") or {}).get("state") == "graduated":
                    break
                time.sleep(0.05)
            self.assertEqual((st.get("learner") or {}).get("state"), "graduated", st)
            self.assertEqual((st.get("pool") or {}).get("pool", {}).get("tracks", {})
                             .get(images_api.JIT_TRACK_GEN, {}).get("gated_active"), 1, st)

            status, out = self.post(IMAGES, self.body(seed=11))
            self.assertEqual(status, 200, out)
            self.assertEqual({k: out["strata"]["synthesis"][k] for k in wanted},
                             {"synthesis_mode": "direct_clip_free", "clip_skipped": True,
                              "teacher_blend": 0.0}, out)
            self.assertEqual(out["data"][0]["b64_json"], base64.b64encode(
                fake_jit.png(832, 1216, 11, "a girl reading a book")).decode())
            self.assertEqual(len(calls.spawns(1)), 1, "one drawer for both pictures, and no fresh torch")
            self.assert_tier_back(2)

    def test_the_operators_page_shows_the_strategy_the_learner_and_the_fork_ledger(self):
        """GET /v1/jit/status, the one place any of this may be seen.

        Nothing in the browser asks for it: it is for whoever runs the card, and for a log line.  One picture
        first, then the page - the strategy it names, the standing worker it found, and xmoe_rw's own ledger
        underneath, asked while the drawer was idle rather than in the middle of somebody's draw."""
        cfg = jit_cfg(self.d)
        cfg["xmoe_rw_evolve_strategy"] = images_api.JIT_STRATEGY_BACKGROUND
        self.start(cfg=cfg)
        with self.watched() as calls:
            status, out = self.chat(self.asked(auto_image=True, image_options=self.opts()))
            self.assertEqual(status, 200, out)
            self.assert_tier_back(1)
            pid = calls.spawns(1)[0]["pid"]
            status, raw = self.get("/v1/jit/status")
        self.assertEqual(status, 200)
        row = json.loads(raw)
        self.assertEqual((row["ok"], row["enabled"], row["strategy"], row["keep_open"], row["resident"],
                          row["alive"], row["pid"], row["idle_exit_s"], row["memory_max_mib"]),
                         (True, True, "background_after_clip", True, True, True, pid, 20, 0), row)
        self.assertIsInstance(row["learner"], dict, row)
        self.assertEqual(row["learner"]["strategy"], "background_after_clip", row)
        self.assertEqual(row["pool"]["pool"]["live"], 2, row)
        forks = row["pool"]["forks_by_track"][images_api.JIT_TRACK_GEN]
        self.assertEqual([f["origin_key"] for f in forks], ["L3/E12", "L7/E900"], forks)
        self.assertEqual([f["state"] for f in forks], ["maturing", "maturing"], forks)

    def test_nothing_about_the_pool_or_the_learner_reaches_the_browser(self):
        """The user must never learn which wheels were on.

        Commit 20 took the captions away; Commit 21 keeps the payload clean as well, because a key name is as good
        a clue as a caption was.  The chat answer, the image response and the public status page are walked key by
        key for every word the pool and the learner have for themselves, and the raw json of each is read too -
        a figure that shipped as a string would leak just as loudly as one that shipped as a number."""
        cfg = jit_cfg(self.d)
        cfg["xmoe_rw_evolve_strategy"] = images_api.JIT_STRATEGY_BACKGROUND
        self.start(cfg=cfg)
        probe_stub(self.svc.images)
        forbidden = {"evolve_strategy", "fork_l2", "bg_evolve_status", "pool_status", "meta_map", "learner",
                     "pool", "forks", "fork_id", "keep_open", "_yielded_at", "gated", "graduated", "maturing",
                     "gated_active", "bg_grace_s", "rw_state_dir"}
        spoken = ("cos=", "blend=", "CLIP-free", "JIT evolve", "while thinking", "background_after_clip")
        with self.watched():
            answers = self.chat(self.asked(auto_image=True, image_options=self.opts()))
            pictures = self.post(IMAGES, self.body())
            page = json.loads(self.get("/v1/status")[1])
        self.assertEqual(answers[0], 200, answers[1])
        self.assertEqual(pictures[0], 200, pictures[1])
        for name, payload in (("chat", answers[1]), ("images", pictures[1]), ("status", page)):
            with self.subTest(payload=name):
                self.assertEqual(deep_keys(payload) & forbidden, set(), sorted(deep_keys(payload) & forbidden))
                for word in spoken:
                    self.assertNotIn(word, json.dumps(payload))
        self.assertEqual(set(answers[1]["strata_image"]) - {"l2"},
                         {"draw", "url", "prompt", "negative_prompt", "size", "model", "seed", "steps",
                          "backend"} | set(images_api.JIT_METRICS),
                         "the picture carries the same fields it always did, and no more")

    def test_the_default_strategy_still_hands_a_fresh_drawer_to_every_picture(self):
        """A settings file that names no strategy must not notice Commit 21 at all.

        "inline" is what every server ran before it: no keep_open on the wire in any shape, one worker per
        picture, nothing standing between them and no resident folder left under the store.  That is the claim, so
        that is what is read back - the commands themselves, the processes behind them, and the empty folder list
        afterwards."""
        probe_stub(self.svc.images)
        with self.watched() as calls:
            for seed in (7, 8):
                status, out = self.post(IMAGES, self.body(seed=seed))
                self.assertEqual(status, 200, out)
        self.assertEqual(len(calls.spawns(2)), 2, "an inline server hangs up on its drawer every turn")
        rows = calls(6)
        self.assertEqual([r["cmd"] for r in rows], ["status", "pre_evolve", "finalize_and_render"] * 2, rows)
        for row in rows:
            if row["cmd"] == "status":
                continue
            self.assertNotIn("keep_open", row, "an inline draw never asks a worker to stay")
            self.assertEqual(row["evolve_strategy"], "inline", row)
        self.assertIsNone(self.svc.images.jit_holder)
        self.assertEqual(list(Path(self.svc.images.dir).glob("jit-resident-*")), [])
        self.assert_tier_back(2)

    def test_a_standing_drawer_that_is_asked_nothing_hangs_up_by_itself(self):
        """The idle clock still owns the resident worker.

        Keeping a drawer between turns is new; the promise that it cannot leak a card or a folder is not.  A
        background server that never gets its second request must still come back to nothing: the process gone on
        its own clock, the tier back, the status page honest about the empty seat, and no jit-resident-* left
        under the store to be found by the next restart."""
        cfg = jit_cfg(self.d)
        cfg["xmoe_rw_evolve_strategy"] = images_api.JIT_STRATEGY_BACKGROUND
        cfg["xmoe_rw_idle_exit_s"] = 1               # the worker's own clock, and nobody is going to ask it more
        self.start(cfg=cfg)
        probe_stub(self.svc.images)
        with self.watched():
            status, out = self.post(IMAGES, self.body())
        self.assertEqual(status, 200, out)
        holder = self.svc.images.jit_holder
        self.assertIsNotNone(holder)
        wait_gone(holder)
        self.assert_tier_back(1)
        row = self.svc.jit_status()
        self.assertFalse(row["resident"], row)
        self.assertEqual(row["why"], "no synthesis worker is standing", row)
        self.assertIsNone(self.svc.images.jit_holder)
        self.assertEqual(list(Path(self.svc.images.dir).glob("jit-resident-*")), [])
