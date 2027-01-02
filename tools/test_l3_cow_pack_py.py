"""Step 8z Phase O2-b: the Python face of the desk packer (tools/l3_cow_pack.py), on the CPU alone.

No card is asked for anything and no server is started. The packer binary is built straight out of the tree the way
`build_packer()` does it (or taken from `STRATA_L3_COW_PACK` if somebody built it first), and the HTTP door is driven
through a stub `opener` so the three answers a growth loop has to tell apart -- a landing, a lease, and a run whose
ceiling switch is off -- are graded without touching the production 8010.

The things these tests exist to protect are the ones an external distiller (Phase O3-A's Illustrious fork, Phase
O3-B's projected DeepSeek slice) will actually trip on:

  * the byte counts. `strata_env/Strata-data/packs/iq3_s/native_experts.txt` is the ledger the shipped model's rows
    were cut from, and its own lines -- `0 18 20 2176000`, `1 22 42 1510400`, `2 22 20 1971200`,
    `45 21 20 2329600`, `47 23 20 2662400` -- are the numbers a producer must reproduce before it writes a byte. The
    per-card slices under TP=2 (627200 / 524800 / 704000 / 870400 gate|up, 460800 down) are what one CoW seat holds.
  * the failure modes that are NOT the packer's: float32 with a NaN in it, a matrix one row short, a caller that
    measured the wrong expert, a door that is shut. Every one of them has to come back as a named refusal with the
    intermediate files gone -- a half-written blob installed as a revised expert is a wrong weight, not an error.
  * the lease. `POST /v1/l3/cow` refuses while a `demote` has the bank out (`terminal/serve/server.py:10688`), and the
    loop must read that as "come back later" (`retryable`) rather than as a broken packer.
"""
import io
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
import urllib.error

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l3_cow_pack as L        # noqa: E402

RUNNER = os.path.join(HERE, "l3_cow_pack.py")
PACKER = None                   # resolved once, by setUpModule: one process at a time, never in parallel


_SCRATCH = []                 # every directory this suite makes, so tearDownModule can hand it back


def _tmp(prefix="l3cowpy-"):
    base = os.environ.get("STRATA_TEST_TMPDIR") or None
    d = tempfile.mkdtemp(prefix=prefix, dir=base) if base else tempfile.mkdtemp(prefix=prefix)
    # /tmp on this box is tmpfs, so a leaked scratch directory costs RAM, not disk -- and RAM is what the previous
    # turn ran out of (systemd-oomd). One list, one teardown, nothing left behind.
    _SCRATCH.append(d)
    return d


def setUpModule():
    """An already-built packer wins; otherwise compile one into the scratch tree. `-j 1` by construction: this builds
    one binary with one g++, and the gate that runs these tests runs one suite at a time."""
    global PACKER
    try:
        PACKER = L.find_packer()
    except L.PackerNotFound:
        try:
            PACKER = L.build_packer(out=os.path.join(_tmp("l3cowbin-"), "split_l3_cow_pack"))
        except L.CowPackError as e:
            raise unittest.SkipTest(f"no split_l3_cow_pack and no way to build it: {e}")


def tearDownModule():
    """The suite's scratch (packed blobs, the compiled packer) goes away with the suite."""
    for d in _SCRATCH:
        shutil.rmtree(d, ignore_errors=True)
    _SCRATCH.clear()


def expert(ff_width=640, gu_in=2560, dn_out=2560, seed=2027, scale=0.02):
    """one expert's float32 (gate, up, down), drawn deterministically at the scale a SwiGLU matrix has"""
    rng = np.random.default_rng(seed)
    gate = (rng.standard_normal((ff_width, gu_in)) * scale).astype(np.float32)
    up = (rng.standard_normal((ff_width, gu_in)) * scale).astype(np.float32)
    down = (rng.standard_normal((dn_out, ff_width)) * scale).astype(np.float32)
    return gate, up, down


def pack_one(tmp, **kw):
    """pack one expert into a scratch pair of files and hand back (result, manifest, blob)"""
    ff, gi, dn = int(kw.get("ff_width", 640)), int(kw.get("gu_in", 2560)), int(kw.get("dn_out", 2560))
    g, u, d = expert(ff, gi, dn, seed=int(kw.pop("seed", 2027)))
    man = os.path.join(tmp, "manifest.txt")
    blob = os.path.join(tmp, "expert.bin")
    res = L.pack(g, u, d, packer=PACKER, manifest_path=man, blob_path=blob, ff_width=ff, gu_in=gi, dn_out=dn, **kw)
    return res, man, blob


class TheLedger(unittest.TestCase):
    """the arithmetic a producer is allowed to promise, checked against the shipped ledger's own lines"""

    LEDGER = [   # layer, gu_type, dn_type, one expert's bytes -- a line of native_experts.txt, verbatim
        (0, 18, 20, 2176000, 627200, 460800),
        (2, 22, 20, 1971200, 524800, 460800),
        (45, 21, 20, 2329600, 704000, 460800),
        (47, 23, 20, 2662400, 870400, 460800),
    ]

    def test_every_ledger_line_prices_the_same_expert(self):
        for layer, gu_type, dn_type, blob_bytes, card_gu, card_dn in self.LEDGER:
            e = L.expected_row_bytes(2560, 640, 2560, gu_type, dn_type)
            self.assertEqual(e["gate_bytes"] + e["up_bytes"] + e["down_bytes"], blob_bytes,
                             f"layer {layer}: the packer and the ledger disagree about one expert")
            # one TP=2 card holds half of gate|up and a third... no: half the FF width of every down row
            c0 = L.expected_row_bytes(2560, 640, 2560, gu_type, dn_type, 0, 320)
            c1 = L.expected_row_bytes(2560, 640, 2560, gu_type, dn_type, 320, 640)
            self.assertEqual((c0["gs"], c0["ds"]), (card_gu, card_dn), f"layer {layer}: card 0's seat")
            self.assertEqual((c1["gs"], c1["ds"]), (card_gu, card_dn), f"layer {layer}: card 1's seat")
            self.assertEqual(L.default_slices(640, 2), [(0, 320), (320, 640)])

    def test_a_q2_0_down_still_has_no_named_card_slice(self):
        # 9 of the 48 layers are `22 42`: 1,049,600 gate|up + 460,800 down = 1,510,400, and src/expert_fill.hpp:187
        # cuts a down row by 32-value blocks while Q2_0 blocks at 64, so no card's slice of it can be named yet.
        self.assertEqual(2 * 640 * (2560 // 256 * 82) + 2560 * (640 // 64) * 18, 1510400)
        with self.assertRaises(L.CowPackError) as caught:
            L.expected_row_bytes(2560, 640, 2560, 22, 42)
        self.assertIn("not cut by 32-value blocks", str(caught.exception))


class PackingOneMotherShipExpert(unittest.TestCase):
    """float32 in, the two files install takes out -- at the model's own geometry, not a shrunk one"""

    def test_one_expert_lands_both_cards_rows(self):
        tmp = _tmp()
        res, man, blob = pack_one(tmp, gu_type=18, dn_type=20, layer=7, expert=100,
                                  expect_gu_bytes=627200, expect_dn_bytes=460800)
        self.assertTrue(res["ok"])
        self.assertEqual([r["card"] for r in res["rows"]], [0, 1])
        for r in res["rows"]:
            self.assertEqual((r["layer"], r["expert"]), (7, 100))
            self.assertEqual((r["gu_bytes"], r["dn_bytes"]), (627200, 460800))
            self.assertNotEqual(r["gu_crc"], 0)
        self.assertEqual(res["blob_bytes"], 2 * (627200 + 460800))
        self.assertEqual(os.path.getsize(blob), res["blob_bytes"])
        lines = [ln for ln in open(man).read().splitlines() if ln.startswith("card=")]
        self.assertEqual(len(lines), 2, "one manifest line per card's row")
        for ln in lines:
            fields = dict(w.split("=", 1) for w in ln.split() if "=" in w)
            self.assertEqual((fields["gu_type"], fields["dn_type"]), ("18", "20"))
            self.assertEqual(int(fields["gu_bytes"]), 627200)
        # and the checksums are the blob's own, the way install will re-measure them
        again = L.verify(man, blob, packer=PACKER)
        self.assertTrue(again["ok"], again.get("why"))
        self.assertEqual(again["rows_announced"], 2)
        self.assertEqual(again["blob_bytes"], res["blob_bytes"])

    def test_the_same_float32_bakes_the_same_bytes_twice(self):
        # a re-bake of an unchanged teacher must not shuffle the row: the CoW ledger's generation moves, its bits do not
        tmp = _tmp()
        a, _, blob_a = pack_one(tmp, gu_type=18, dn_type=20, layer=3, expert=9)
        b_dir = _tmp()
        b, _, blob_b = pack_one(b_dir, gu_type=18, dn_type=20, layer=3, expert=9)
        self.assertEqual([r["gu_crc"] for r in a["rows"]], [r["gu_crc"] for r in b["rows"]])
        self.assertEqual([r["dn_crc"] for r in a["rows"]], [r["dn_crc"] for r in b["rows"]])
        self.assertEqual(open(blob_a, "rb").read(), open(blob_b, "rb").read())

    def test_a_promised_row_length_that_is_wrong_is_a_refusal(self):
        tmp = _tmp()
        with self.assertRaises(L.CowPackError) as caught:
            pack_one(tmp, gu_type=18, dn_type=20, layer=1, expert=1, expect_gu_bytes=627201)
        self.assertIn("627201", str(caught.exception))
        self.assertEqual(os.listdir(tmp), [], "a refusal writes nothing")

    def test_pass_through_carries_the_models_own_blocks_byte_for_byte(self):
        # bake at one card holding the whole FF width, then hand those SAME blocks back through pass_through: the row
        # must be identical, because a Phase O3 distiller that lifts an expert out of another GGUF never quantizes
        tmp = _tmp()
        g, u, d = expert(64, 256, 96, seed=5150)
        baked = L.pack(g, u, d, packer=PACKER, gu_in=256, ff_width=64, dn_out=96, gu_type=18, dn_type=20,
                       n_cards=1, layer=0, expert=0, manifest_path=os.path.join(tmp, "b.manifest"),
                       blob_path=os.path.join(tmp, "b.blob"))
        gu_all = open(os.path.join(tmp, "b.blob"), "rb").read()
        half = baked["expected"]["gate_bytes"]
        native_gate = np.frombuffer(gu_all[:half], dtype=np.uint8)
        native_up = np.frombuffer(gu_all[half:2 * half], dtype=np.uint8)
        native_dn = np.frombuffer(gu_all[2 * half:], dtype=np.uint8)
        self.assertEqual(len(native_dn), baked["expected"]["down_bytes"])
        through = L.pack(native_gate, native_up, native_dn, packer=PACKER, mode="pass_through",
                         gu_in=256, ff_width=64, dn_out=96, gu_type=18, dn_type=20, n_cards=1, layer=0, expert=0,
                         manifest_path=os.path.join(tmp, "t.manifest"), blob_path=os.path.join(tmp, "t.blob"))
        self.assertEqual(open(os.path.join(tmp, "t.blob"), "rb").read(), gu_all)
        self.assertEqual(through["rows"][0]["gu_crc"], baked["rows"][0]["gu_crc"])
        # opaque means opaque: a byte count is the only honest check, and a short one is refused before the packer runs
        with self.assertRaises(L.CowPackError) as caught:
            L.pack(native_gate[:-4], native_up, native_dn, packer=PACKER, mode="pass_through",
                   gu_in=256, ff_width=64, dn_out=96, gu_type=18, dn_type=20, n_cards=1, layer=0, expert=0,
                   manifest_path=os.path.join(tmp, "s.manifest"), blob_path=os.path.join(tmp, "s.blob"))
        self.assertIn("native blocks", str(caught.exception))
        self.assertFalse(os.path.exists(os.path.join(tmp, "s.manifest")))


class RefusalsLeaveNothingBehind(unittest.TestCase):
    """every local refusal: a named reason, and no half-written files for a caller to install by mistake"""

    def _try(self, mutate, expect):
        tmp = _tmp()
        g, u, d = expert(64, 256, 96, seed=77)
        g, u, d = mutate(g, u, d)
        with self.assertRaises(L.CowPackError) as caught:
            L.pack(g, u, d, packer=PACKER, gu_in=256, ff_width=64, dn_out=96, gu_type=22, dn_type=20,
                   layer=0, expert=0, manifest_path=os.path.join(tmp, "m"), blob_path=os.path.join(tmp, "b"))
        self.assertIn(expect, str(caught.exception))
        self.assertEqual(os.listdir(tmp), [], f"{expect}: leftovers")

    def test_a_nan_weight_refuses(self):
        def poison(g, u, d):
            g[0, 0] = np.float32("nan")
            return g, u, d
        self._try(poison, "NaN")

    def test_an_infinite_weight_refuses(self):
        def poison(g, u, d):
            d[7, 3] = np.float32("inf")
            return g, u, d
        self._try(poison, "infinite")

    def test_a_short_matrix_refuses(self):
        self._try(lambda g, u, d: (g[:60], u, d), "shape")

    def test_the_wrong_dtype_refuses(self):
        # float64 in is the mistake a matrix that came through scipy makes: the packer eats little-endian float32
        self._try(lambda g, u, d: (g.astype(np.float64), u, d), "float32")

    def test_a_type_without_an_encoder_says_so(self):
        tmp = _tmp()
        with self.assertRaises(L.CowPackError) as caught:
            pack_one(tmp, gu_type=12, dn_type=20, layer=0, expert=0)     # Q4_K: the loader knows it, this does not
        self.assertIn("pass_through", str(caught.exception))

    def test_a_refusal_from_the_packer_itself_keeps_its_sentence(self):
        tmp = _tmp()
        _, man, blob = pack_one(tmp, gu_type=18, dn_type=20, layer=9, expert=3)
        raw = bytearray(open(blob, "rb").read())
        raw[10] ^= 0xFF                                       # one byte of one gate block, checksum left honest
        with open(blob, "wb") as fh:
            fh.write(bytes(raw))
        again = L.verify(man, blob, packer=PACKER)
        self.assertFalse(again["ok"])
        self.assertIn("promised", again["why"])


class TheHttpDoor(unittest.TestCase):
    """the three answers a growth loop must tell apart, driven through a stub opener: no port, no 8010"""

    @staticmethod
    def _responder(status, body):
        class Call:
            def __init__(self):
                self.payload = None
                self.url = None

        state = Call()

        def opener(req, timeout=None):
            state.url = req.full_url
            state.payload = json.loads(req.data.decode())

            if status == 0:
                raise socket.timeout("the engine is thinking")
            if status != 200:
                raise urllib.error.HTTPError(req.full_url, status, "no", {}, io.BytesIO(json.dumps(body).encode()))

            class Resp(io.BytesIO):
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    self.close()
                    return False

            return Resp(json.dumps(body).encode())

        return opener, state

    def test_install_names_the_two_files_and_the_action(self):
        opener, state = self._responder(200, {"ok": True, "rows": 2, "gen": 3, "pinned_mib": 2})
        out = L.install("/tmp/m.manifest", "/tmp/m.blob", base_url="http://127.0.0.1:59999", opener=opener)
        self.assertEqual(state.payload["action"], "install")
        self.assertEqual((state.payload["manifest"], state.payload["blob"]), ("/tmp/m.manifest", "/tmp/m.blob"))
        self.assertTrue(state.url.endswith("/v1/l3/cow"))
        self.assertEqual(out["gen"], 3)

    def test_a_lease_out_is_a_retry_and_nothing_moved(self):
        busy = {"ok": False, "why": "not a quiet boundary: the bank is leased out", "retryable": True}
        opener, _ = self._responder(409, busy)
        with self.assertRaises(L.CowApiError) as caught:
            L.status(base_url="http://127.0.0.1:59999", opener=self._responder(409, busy)[0])
        self.assertEqual(caught.exception.status, 409)
        self.assertTrue(caught.exception.retryable)
        self.assertEqual(caught.exception.code, "model_busy")
        quiet = L.install("/tmp/m", "/tmp/b", base_url="http://127.0.0.1:59999", opener=opener,
                          raise_on_error=False)
        self.assertFalse(quiet["ok"])
        self.assertTrue(quiet["retryable"])
        self.assertFalse(quiet["unavailable"])

    def test_a_ceiling_switched_off_is_not_a_retry(self):
        off = {"ok": False, "why": "FNX_L3_COW_MIB names 0: this run pins no revised rows"}
        opener, _ = self._responder(400, off)
        out = L.status(base_url="http://127.0.0.1:59999", opener=opener, raise_on_error=False)
        self.assertFalse(out["ok"])
        self.assertTrue(out["unavailable"])
        self.assertFalse(out["retryable"])
        with self.assertRaises(L.CowApiError) as caught:
            L.revert_all(base_url="http://127.0.0.1:59999", opener=self._responder(400, off)[0])
        self.assertTrue(caught.exception.unavailable)

    def test_a_silent_engine_is_a_timeout_the_loop_can_retry(self):
        opener, _ = self._responder(0, {})
        with self.assertRaises(L.CowApiError) as caught:
            L.status(base_url="http://127.0.0.1:59999", opener=opener)
        self.assertEqual(caught.exception.status, 0)
        self.assertEqual(caught.exception.code, "timeout")
        self.assertTrue(caught.exception.retryable)

    def test_a_revert_names_the_seat_it_hands_back(self):
        opener, state = self._responder(200, {"ok": True, "reverted": 1})
        L.revert("0:7:100", base_url="http://127.0.0.1:59999", opener=opener)
        self.assertEqual(state.payload["row"], "0:7:100")

    def test_a_path_with_a_space_never_reaches_the_control_line(self):
        with self.assertRaises(L.CowPackError):
            L.install("/tmp/a manifest", "/tmp/b", base_url="http://127.0.0.1:59999")


class TheCommandLine(unittest.TestCase):
    """the same two calls a distiller shell-drives: `facts` before a byte is drawn, `pack` after"""

    def _cli(self, *args):
        return subprocess.run([sys.executable, RUNNER] + list(args), capture_output=True, text=True, timeout=600)

    def test_facts_answers_one_cards_row(self):
        done = self._cli("facts", "--gu-type", "18", "--dn-type", "20")
        self.assertEqual(done.returncode, 0, done.stderr[-400:])
        doc = json.loads(done.stdout)
        self.assertEqual((doc["gs"], doc["ds"]), (627200, 460800))
        self.assertEqual(doc["slices"], [[0, 320], [320, 640]])

    def test_facts_refuses_a_q2_0_down_with_a_reason_and_a_nonzero_exit(self):
        done = self._cli("facts", "--gu-type", "22", "--dn-type", "42")
        self.assertEqual(done.returncode, 2)
        self.assertIn("COWPACK ok=0", done.stderr)
        self.assertIn("not cut by 32-value blocks", done.stderr)

    def test_pack_then_verify_from_the_command_line(self):
        tmp = _tmp()
        def dump(name, arr):
            p = os.path.join(tmp, name)
            np.ascontiguousarray(arr).tofile(p)
            return p
        g, u, d = expert(64, 256, 96, seed=31337)
        done = self._cli("pack", "--gate", dump("g.bin", g), "--up", dump("u.bin", u), "--down", dump("d.bin", d),
                         "--layer", "5", "--expert", "12", "--gu-in", "256", "--ff-width", "64", "--dn-out", "96",
                         "--gu-type", "18", "--dn-type", "20", "--manifest", os.path.join(tmp, "m"),
                         "--blob", os.path.join(tmp, "b"), "--packer", PACKER)
        self.assertEqual(done.returncode, 0, done.stderr[-400:])
        doc = json.loads(done.stdout)
        self.assertTrue(doc["ok"])
        self.assertEqual([r["gu_bytes"] for r in doc["rows"]], [6272, 6272])
        checked = self._cli("verify", "--manifest", os.path.join(tmp, "m"), "--blob", os.path.join(tmp, "b"),
                            "--packer", PACKER)
        self.assertEqual(checked.returncode, 0, checked.stderr[-400:])
        self.assertTrue(json.loads(checked.stdout)["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
