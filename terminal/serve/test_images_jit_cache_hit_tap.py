"""Regression: jit_tap_probe retries with a nonce when the conversation cache is fully hit (0 prefill rows).

The bug: a chapter cycle that hits 100% conversation cache produces no new prefill rows, so the tap catches
nothing and ImageJobFailed kills the illustration.  The fix: prepend a short nonce to the probe prompt on a
single retry, forcing at least a few new prefill rows.

    python -m pytest serve/test_images_jit_cache_hit_tap.py -v
"""
from __future__ import annotations

import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import images as images_api                                        # noqa: E402
from serve import server as serve_api                                        # noqa: E402

DIM = 2560


def npy(path: Path, rows: int, dim: int = DIM) -> Path:
    head = ("{'descr': '<f2', 'fortran_order': False, 'shape': (%d, %d), }" % (rows, dim)).encode()
    pad = b" " * (64 - (10 + len(head) + 1) % 64)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(head) + len(pad) + 1) + head + pad + b"\n"
                     + b"\x00" * (rows * dim * 2))
    return path


def make_svc(hooks: list) -> types.SimpleNamespace:
    eng = types.SimpleNamespace(can_tap=True, tap_hooks=hooks)
    svc = types.SimpleNamespace(
        engine=eng,
        model="test-model",
        images=types.SimpleNamespace(jit={"tap_wait_s": 1.0}),
    )
    svc.loaded = lambda: True
    return svc


class CacheHitTap(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_jit_probe_body_two_args_backward_compat(self):
        body = images_api.jit_probe_body("", "1girl, cat ears")
        self.assertEqual(body["messages"], [{"role": "user", "content": "1girl, cat ears"}])
        self.assertEqual(body["max_tokens"], 1)
        self.assertEqual(body["temperature"], 0.0)
        self.assertFalse(body["stream"])
        self.assertEqual(body["model"], images_api.MODEL_NAME)

    def test_nonce_body_contains_original_words_and_differs(self):
        b1 = images_api.jit_probe_body("m", "1girl, cat ears")
        b2 = images_api.jit_probe_body("m", "1girl, cat ears", "u7k2")
        c1 = b1["messages"][0]["content"]
        c2 = b2["messages"][0]["content"]
        self.assertIn("1girl, cat ears", c2)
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
                npy(tap / "h_pre-1.npy", 16)
                npy(tap / "h_post-1.npy", 1)
                line_pre = f"TAP 1 pre={tap}/h_pre-1.npy pre_rows=16 dim={DIM} layer=31 cold=3:12"
                line_post = f"TAP 1 post={tap}/h_post-1.npy rows=1 dim={DIM} layer=31"
                for h in list(hooks):
                    h(line_pre)
                    h(line_post)
            return ""

        with mock.patch.object(serve_api, "side_generation", fake_side):
            pre, post = serve_api.jit_tap_probe(svc, "ckpt", "1girl", str(tap))
        self.assertIsNotNone(pre)
        self.assertIsNotNone(post)
        self.assertEqual(len(bodies), 2)
        self.assertNotIn("u7k2", bodies[0]["messages"][0]["content"])
        self.assertIn("u7k2", bodies[1]["messages"][0]["content"])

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
            pre, post = serve_api.jit_tap_probe(svc, "ckpt", "1girl", str(tap))
        self.assertIsNone(pre)
        self.assertIsNone(post)
        self.assertEqual(len(bodies), 2)
if __name__ == "__main__":
    unittest.main()
