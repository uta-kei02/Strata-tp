"""Regression: jit_tap_probe retries with a nonce when the conversation cache is fully hit (0 prefill rows).

The bug: a chapter cycle that hits 100% conversation cache produces no new prefill rows, so the tap catches
nothing and ImageJobFailed kills the illustration.  The fix: prepend a short nonce to the probe prompt on a
single retry, forcing at least a few new prefill rows.

Two things came out of the live box and are covered here too.  The nonce has to be fresh every trial rather than
one fixed word: the engine's prefix cache is keyed by the tokens it has read, so the second asking of the same
prompt found BOTH attempts already in that cache (the first asking had put the fixed-nonce retry there) and lost
its pictures.  And an empty probe has to say which failure it was - an engine that cannot tap, one with no model
loaded, a build with no tap hooks, a cache hit, an ask still queued behind somebody else's turn - because a bare
(None, None) reached the job as "this prompt reused its whole cache" for an engine that had crashed and was still
coming back up, and a bare raise left that reason out of the log entirely.

    python -m pytest serve/test_images_jit_cache_hit_tap.py -v
"""
from __future__ import annotations

import struct
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import images as images_api                                        # noqa: E402
from serve import server as serve_api                                        # noqa: E402

DIM = 2560
WORDS = "1girl, cat ears"


def npy(path: Path, rows: int, dim: int = DIM) -> Path:
    head = ("{'descr': '<f2', 'fortran_order': False, 'shape': (%d, %d), }" % (rows, dim)).encode()
    pad = b" " * (64 - (10 + len(head) + 1) % 64)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(head) + len(pad) + 1) + head + pad + b"\n"
                     + b"\x00" * (rows * dim * 2))
    return path


def make_svc(hooks, can_tap: bool = True, loaded: bool = True) -> types.SimpleNamespace:
    eng = types.SimpleNamespace(can_tap=can_tap, tap_hooks=hooks)
    svc = types.SimpleNamespace(
        engine=eng,
        model="test-model",
        images=types.SimpleNamespace(jit={"tap_wait_s": 1.0}),
    )
    svc.loaded = lambda: loaded
    return svc


def land_rows(tap: Path, hooks: list, seq: int, rows: int = 16) -> None:
    """One attempt's worth of hidden states, as the engine hands them over: real files plus the TAP line."""
    pre_file = npy(tap / f"h_pre-{seq}.npy", rows)
    npy(tap / f"h_post-{seq}.npy", 1)
    for h in list(hooks):
        h(f"TAP {seq} pre={tap}/h_pre-{seq}.npy pre_rows={rows} dim={DIM} layer=31 cold=3:12")
        h(f"TAP {seq} post={tap}/h_post-{seq}.npy rows=1 dim={DIM} layer=31")


class CacheHitTap(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_jit_probe_body_two_args_backward_compat(self):
        body = images_api.jit_probe_body("", WORDS)
        self.assertEqual(body["messages"], [{"role": "user", "content": WORDS}])
        self.assertEqual(body["max_tokens"], 1)
        self.assertEqual(body["temperature"], 0.0)
        self.assertFalse(body["stream"])
        self.assertEqual(body["model"], images_api.MODEL_NAME)

    def test_nonce_body_contains_original_words_and_differs(self):
        b1 = images_api.jit_probe_body("m", WORDS)
        b2 = images_api.jit_probe_body("m", WORDS, "u7k2")
        c1 = b1["messages"][0]["content"]
        c2 = b2["messages"][0]["content"]
        self.assertIn(WORDS, c2)
        self.assertNotEqual(c1, c2)
        self.assertTrue(c2.startswith("u7k2 "))

    def test_retry_with_nonce_produces_tap_rows(self):
        tap = self.d / "tap"
        tap.mkdir()
        hooks: list = []
        svc = make_svc(hooks)
        bodies: list = []

        def fake_side(svc_arg, body, cancel=None):
            bodies.append(body)
            if len(bodies) == 2:
                land_rows(tap, hooks, 1)
            return ""

        with mock.patch.object(serve_api, "side_generation", fake_side), \
                mock.patch.object(serve_api, "jit_tap_nonce", lambda: "a1b2c3"):
            pre, post, why = serve_api.jit_tap_probe(svc, "ckpt", "1girl", str(tap))
        self.assertIsNotNone(pre)
        self.assertIsNotNone(post)
        self.assertEqual(why, "")
        self.assertEqual(len(bodies), 2)
        self.assertNotIn("u7k2", bodies[0]["messages"][0]["content"])
        # the ask is the picture's own words with the fresh prefix in front of them, not a new sentence
        self.assertEqual(bodies[1]["messages"][0]["content"], "a1b2c3 1girl")

    def test_both_attempts_zero_rows_returns_none_no_exception(self):
        tap = self.d / "tap2"
        tap.mkdir()
        hooks: list = []
        svc = make_svc(hooks)
        bodies: list = []

        def fake_side(svc_arg, body, cancel=None):
            bodies.append(body)
            return ""

        with mock.patch.object(serve_api, "side_generation", fake_side):
            pre, post, why = serve_api.jit_tap_probe(svc, "ckpt", "1girl", str(tap))
        self.assertIsNone(pre)
        self.assertIsNone(post)
        self.assertEqual(len(bodies), 2)
        # both asks ran and read nothing new: a cache hit is the only thing left to say
        self.assertEqual(why, images_api.TAP_CACHE_HIT)


class TapReasons(unittest.TestCase):
    """Every way a probe comes back empty names itself.  A bare (None, None) made four different failures wear one
    sentence, and on the live box the sentence said "cache" for a failure a cache had nothing to do with: the engine
    had died and had not loaded again, and the log sent the operator off to look at a prompt."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name) / "tap"
        self.d.mkdir()

    def test_an_engine_that_cannot_tap_says_so(self):
        svc = make_svc([], can_tap=False)
        asked: list = []
        with mock.patch.object(serve_api, "side_generation", lambda *a: asked.append(1) or ""):
            pre, post, why = serve_api.jit_tap_probe(svc, "ckpt", "1girl", str(self.d))
        self.assertIsNone(pre)
        self.assertEqual(why, images_api.TAP_NO_BUILD)
        self.assertEqual(asked, [])                        # no ask is burned on an engine that cannot answer

    def test_an_engine_with_no_model_loaded_says_so(self):
        svc = make_svc([], loaded=False)
        asked: list = []
        with mock.patch.object(serve_api, "side_generation", lambda *a: asked.append(1) or ""):
            pre, post, why = serve_api.jit_tap_probe(svc, "ckpt", "1girl", str(self.d))
        self.assertIsNone(pre)
        self.assertEqual(why, images_api.TAP_NOT_LOADED)
        self.assertEqual(asked, [])

    def test_an_engine_without_tap_hooks_says_so(self):
        svc = make_svc(None)
        asked: list = []
        with mock.patch.object(serve_api, "side_generation", lambda *a: asked.append(1) or ""):
            pre, post, why = serve_api.jit_tap_probe(svc, "ckpt", "1girl", str(self.d))
        self.assertIsNone(pre)
        self.assertEqual(why, images_api.TAP_NO_HOOKS)
        self.assertEqual(asked, [])

    def test_an_ask_still_queued_says_so(self):
        """Somebody else holds the inference FIFO: the cap runs out while the ask is still waiting.  That is not the
        same answer as an ask that ran and read its whole prompt out of the cache, and only one of them is worth
        restarting the engine for."""
        svc = make_svc([])

        def queued(svc_arg, body, cancel=None):
            cancel.wait(5.0)                              # the probe cancels its own ask when the cap runs out
            return ""

        with mock.patch.object(serve_api, "side_generation", queued):
            pre, post, why = serve_api.jit_tap_probe(svc, "ckpt", "1girl", str(self.d))
        self.assertIsNone(pre)
        self.assertEqual(why, images_api.TAP_STILL_WAITING.format(wait=1.0))


class FreshNonce(unittest.TestCase):
    """The retry prefix has to be a prompt this engine has never read, which a constant can only be once."""

    def test_the_nonce_is_fresh_every_trial(self):
        got = [serve_api.jit_tap_nonce() for _ in range(200)]
        self.assertEqual(len(set(got)), 200)
        for one in got:
            self.assertRegex(one, r"^[0-9a-f]{6}$")

    def test_the_same_prompt_asked_twice_still_lands_rows(self):
        """The live box asked one 4-chapter novel twice: run #1 read the prompt and drew, run #2 found the prompt -
        and with the old fixed nonce the retry too - already in the prefix cache, and its illustration fell over.
        A fresh prefix per trial means the retry is always something the engine cannot have read."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tap = Path(tmp.name) / "tap"
        tap.mkdir()
        hooks: list = []
        svc = make_svc(hooks)
        seen: set = set()
        asked: list = []

        def engine(svc_arg, body, cancel=None):
            """The prefix cache as the engine has it: a prompt whose tokens were all read once answers with no new
            prefill rows, so no TAP line; a prompt it has not seen lands rows."""
            content = body["messages"][0]["content"]
            asked.append(content)
            if content in seen:
                return ""
            seen.add(content)
            land_rows(tap, hooks, len(asked))
            return ""

        with mock.patch.object(serve_api, "side_generation", engine):
            for run in (1, 2, 3):
                pre, post, why = serve_api.jit_tap_probe(svc, "ckpt", WORDS, str(tap))
                self.assertIsNotNone(pre, f"run {run}: {why}")
                self.assertEqual(why, "", f"run {run}")
        # run #1 lands on its first ask; run #2 and run #3 each need their own fresh prefix, and get one
        self.assertEqual(len(asked), 5, asked)
        self.assertEqual(asked[0], WORDS)
        self.assertEqual(asked[1], WORDS)                # the plain ask again: cached, so no rows
        self.assertEqual(asked[3], WORDS)
        # the two retries are the only chance runs #2 and #3 have, and they must not be the same prompt - which is
        # exactly what the fixed nonce made them, and what cost the live box its second novel's pictures
        self.assertNotEqual(asked[2], asked[4])
        for retry in (asked[2], asked[4]):
            prefix, _, rest = retry.partition(" ")
            self.assertRegex(prefix, r"^[0-9a-f]{6}$")
            self.assertEqual(rest, WORDS)


class JobSaysWhy(unittest.TestCase):
    """The synthesis job that gives up writes its reason down before raising.  The raise only ever reaches the
    client's chat answer: with no line in the log, a draw that fell over left the operator a picture-less answer and
    nothing to grep."""

    class Stub(images_api.ImageGen):
        """An ImageGen with only what a synthesis draw reads before it would start a worker: the folder, the
        settings, the probe's verdict, and a log that lands in a list instead of on stdout."""

        def __init__(self, d: Path, s: dict, verdict):
            self.dir, self.jit, self.tap_probe = d, s, (lambda *a: verdict)
            self.totals = {"images": 0, "jobs": 0, "seconds": 0.0, "failed": 0}
            self.log = None
            self.said: list = []

        def _say(self, text: str) -> None:
            self.said.append(text)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        # jit_enabled reads the filesystem: a checkout that really holds the worker file
        worker = self.d / "rw" / "src" / "xmoe_rw" / "workers" / "jit_image_worker.py"
        worker.parent.mkdir(parents=True)
        worker.write_text("# stand-in\n", encoding="utf-8")
        self.settings = {"dir": str(self.d / "rw"), "cold": 8, "taplayer": None}
        self.job = {"prompt": WORDS, "model_path": "browse:ssd/checkpoints/illustrious.safetensors"}

    def run_job(self, verdict):
        gen = self.Stub(self.d, self.settings, verdict)
        with self.assertRaises(images_api.ImageJobFailed) as got:
            images_api.ImageGen._run_jit(gen, dict(self.job), threading.Event(), {})
        return got.exception, gen

    def test_the_probe_s_reason_reaches_the_client_and_the_log(self):
        err, gen = self.run_job((None, None, images_api.TAP_NOT_LOADED))
        self.assertIn("no model loaded", str(err))
        self.assertEqual(gen.said, [f"image job failed: {images_api.TAP_NOT_LOADED}"])
        self.assertEqual(gen.totals["failed"], 1)

    def test_each_reason_is_kept_apart(self):
        for reason in (images_api.TAP_NO_ENGINE, images_api.TAP_NO_BUILD, images_api.TAP_NO_HOOKS,
                       images_api.TAP_CACHE_HIT, images_api.TAP_STILL_WAITING.format(wait=45)):
            with self.subTest(reason=reason):
                err, gen = self.run_job((None, None, reason))
                self.assertEqual(str(err), reason)
                self.assertIn(reason, gen.said[-1])

    def test_a_probe_that_only_says_pre_and_post_still_gets_an_answer(self):
        """Every harness that predates the reason - serve/test_images_jit.py's probe_stub among them - hands over a
        two-tuple.  It keeps drawing, and its failure keeps the sentence it always had."""
        err, gen = self.run_job((None, None))
        self.assertEqual(str(err), images_api.TAP_CACHE_HIT)
        self.assertEqual(gen.said, [f"image job failed: {images_api.TAP_CACHE_HIT}"])


if __name__ == "__main__":
    unittest.main()
