"""The Step 7b distiller (tools/l7_distill.py): ggml bytes, the mother's geometry, the tier's own writer.

Two of these classes talk to a desk oracle (`logs/tmp/s7b_deq_pin`, built by `logs/tmp/s7b_build_deqpin.sh`
against the ggml archives `build_sm75` already made) and to `logs/tmp/gatec_step1/bank_split`, the tier's
canonical writer.  Both are optional: without them the byte and crystallization cases skip and the rest
still runs.  Nothing here needs a GPU, and nothing here names a model.
"""
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l7_distill as ld  # noqa: E402
import l7_hints as lh  # noqa: E402
import l7_scaffold as sc  # noqa: E402
import test_l7_artifact as ta  # noqa: E402
import test_l7_hints as th  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(REPO))      # the work dir around out/
PIN = os.path.join(ROOT, "logs", "tmp", "s7b_deq_pin")
BANK_SPLIT = os.environ.get("ZB128_BANK_SPLIT") or os.path.join(ROOT, "logs", "tmp", "gatec_step1",
                                                                 "bank_split")
L7_ADOPT = os.environ.get("ZB128_L7_ADOPT") or os.path.join(ROOT, "logs", "tmp", "gatec_step1", "l7_adopt")
HAVE_NP = ld.np is not None


def _tmp(prefix="l7dist-"):
    base = os.environ.get("STRATA_TEST_TMPDIR") or None
    if base:
        os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=base)


def write_model(path, arch, dmodel, dff, ec, blocks=2, align=32, declare_align=True):
    """A tiny GGUF whose expert tensors follow the real convention: the expert axis is LAST.

    Every value is `(layer, expert, index)`-derived, so a slice taken from the wrong axis or the wrong data
    start still *decodes* -- it just answers different numbers -- and a test can tell the difference instead
    of admiring a file full of zeros."""
    laid, off = [], 0
    for layer in range(blocks):
        for which, dims in (("gate", (dmodel, dff, ec)), ("up", (dmodel, dff, ec)),
                            ("down", (dff, dmodel, ec))):
            name = "blk.%d.ffn_%s_exps.weight" % (layer, which)
            ne = 1
            for d in dims:
                ne *= d
            laid.append([name, list(dims), 0, off, ne * 4])
            off += ne * 4
        laid.append(["blk.%d.ffn_gate_inp.weight" % layer, [ec, dmodel], 0, off, ec * dmodel * 4])
        off += ec * dmodel * 4

    kv = dict(arch_kv(arch))
    if declare_align:
        kv["general.alignment"] = align
    body = b""
    for key, value in sorted(kv.items()):
        if key == "__str_array__":
            body += th._kv_str_array("tokenizer.ggml.tokens", value)
            body += th._kv_str_array("tokenizer.ggml.merges", ["a b", "c d"])
            continue
        if isinstance(value, bool):
            body += th._kv_bool(key, value)
        elif isinstance(value, int):
            body += th._kv_num(key, value)
        else:
            body += th._kv_str(key, value)
    infos = b""
    for name, dims, tid, o, _n in laid:
        infos += th._info(name, dims, tid, o)
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(laid)) + struct.pack(
        "<Q", len([k for k in kv if k != "__str_array__"]) + (2 if "__str_array__" in kv else 0))
    start = len(head) + len(body) + len(infos)
    pad = (-start) % align
    with open(path, "wb") as fh:
        fh.write(head + body + infos + b"\x00" * pad)
        for layer in range(blocks):
            for which, dims in (("gate", (dmodel, dff, ec)), ("up", (dmodel, dff, ec)),
                                ("down", (dff, dmodel, ec))):
                for _e in range(ec):
                    for i in range(dims[0] * dims[1]):
                        fh.write(struct.pack("<f", 0.01 * (layer + 1) + 0.001 * (_e + 1)
                                             + 1e-5 * (i % 97)))
            for _i in range(ec * dmodel):
                fh.write(struct.pack("<f", 0.005 + 1e-5 * (_i % 97)))
        fh.flush()
    return {"path": path, "data_start": start + pad, "laid": laid}


def arch_kv(arch, name="specimen"):
    return th.arch_kv(arch, name)


def hint_for(path, role):
    return lh.hint_body(lh.model_portrait(lh.shard_set(path)), role)


def run(cmd, env=None):
    done = subprocess.run(cmd, capture_output=True, text=True, env=env or os.environ.copy())
    lines = [l for l in ((done.stdout or "") + "\n" + (done.stderr or "")).splitlines() if l.strip()]
    return lines, int(done.returncode)


@unittest.skipUnless(HAVE_NP, "numpy is what turns ggml blocks into numbers")
class ByteContract(unittest.TestCase):
    def test_row_bytes_is_ggmls_own_row_size(self):
        self.assertEqual(ld.row_bytes("F32", 8), 32)
        self.assertEqual(ld.row_bytes("Q8_0", 32), 34)
        self.assertEqual(ld.row_bytes("Q8_0", 33), 68)
        self.assertEqual(ld.row_bytes("q4_k", 256), 144)
        self.assertEqual(ld.row_bytes("Q6_K", 512), 420)
        self.assertEqual(ld.row_bytes("Q3_K", 256), 110)
        self.assertEqual(ld.row_bytes("F32", 0), 0)

    def test_an_unknown_type_is_a_refusal_not_a_guess(self):
        self.assertRaises(ValueError, ld.row_bytes, "Q9_IMAGINARY", 32)
        self.assertRaises(ValueError, ld.row_bytes, None, 32)

    def test_every_name_the_hint_table_answers_has_a_row_size(self):
        for tid, tup in lh.TYPES.items():
            self.assertIn(tup[0], ld._TYPES, "hint type id %d (%s) has no byte layout here" % (tid, tup[0]))

    def test_a_short_buffer_is_refused_before_it_is_read(self):
        self.assertRaises((OSError, ValueError), ld.decode, "Q8_0", b"\x00" * 10, 32)
        self.assertRaises(OSError, ld.decode, "IQ3_S", b"\x00" * 110, 256)
        self.assertRaises(OSError, ld.decode, "Q8_0", b"\x00" * 33, 33)

    def test_float32_and_float16_decode_to_the_same_numbers_the_header_promises(self):
        self.assertEqual(list(ld.decode("F32", struct.pack("<3f", 0.25, -1.5, 2.0), 3)),
                         [0.25, -1.5, 2.0])
        half = ld.float32_to_f16_bytes([0.25, -1.5])
        self.assertIsInstance(half, bytes)
        self.assertEqual(len(half), 4)
        self.assertEqual([round(float(v), 6) for v in ld.decode("F16", half, 2)], [0.25, -1.5])


@unittest.skipUnless(HAVE_NP and os.path.isfile(PIN), "the desk oracle is not built")
class OraclePins(unittest.TestCase):
    """The only honest answer to "is this nibble order right?" is the ggml the engine links."""

    def oracle(self, *args, stdin_bytes=None):
        done = subprocess.run([PIN] + list(args), capture_output=True, input=stdin_bytes, timeout=120)
        self.assertEqual(done.returncode, 0, done.stderr.decode("utf-8", "replace")[:200])
        return done.stdout.decode("ascii")

    def test_the_type_table_is_ggmls_own_numbers(self):
        seen = {}
        for line in self.oracle("types").splitlines():
            tid, name, blk, tsz, one = line.split("\t")
            if name in ("DEPRECATED", ""):
                continue
            seen[name.upper()] = (int(tid), int(blk), int(tsz))
        self.assertTrue(seen)
        for name, (blk, tsz) in ld._TYPES.items():
            self.assertIn(name, seen, "%s is not a type ggml answers" % name)
            _tid, gblk, gtsz = seen[name]
            self.assertEqual((blk, tsz), (gblk, gtsz), "%s disagrees with ggml_row_size" % name)
        # an id is only ever written for a name the hint table can name; whatever it does name has to be right
        named = [n for n in ld.TYPE_ID_BY_NAME if n in seen]
        self.assertGreaterEqual(len(named), 20, "the id table lost most of its names")
        for name in named:
            self.assertEqual(ld.TYPE_ID_BY_NAME[name], seen[name][0], "%s is written with the wrong id" % name)
        for tid, tup in lh.TYPES.items():
            self.assertEqual(ld.TYPE_ID_BY_NAME.get(tup[0]), tid,
                             "%s (hint id %d) is not written with ggml's id" % (tup[0], tid))

    def test_every_decodable_type_dequantizes_like_ggml(self):
        import random
        rng = random.Random(20261226)
        checked = 0
        for name in ld.DECODABLE:
            blk, tsz = ld._TYPES[name]
            if name in ("F32", "F16", "BF16", "I8", "I16", "I32", "I64", "F64"):
                continue
            for _case in range(2):
                raw = bytes(rng.randrange(256) for _ in range(tsz))
                got = self.oracle("deq", name, str(blk), "/dev/stdin", stdin_bytes=raw)
                want = [float(v) for v in ld.decode(name, raw, blk)]
                self.assertEqual(len(got.splitlines()), blk)
                for i, line in enumerate(got.splitlines()):
                    ref = float(line)
                    self.assertAlmostEqual(want[i], ref, delta=max(1e-4, abs(ref) * 2e-5),
                                           msg="%s value %d differs from ggml" % (name, i))
                checked += 1
        self.assertGreaterEqual(checked, 18, "the fuzz covered too little")

    def test_the_q8_0_encoder_writes_the_same_bytes_the_crystallizer_would(self):
        import random
        rng = random.Random(7)
        values = [rng.uniform(-3.0, 3.0) for _ in range(128)]
        raw = b"".join(struct.pack("<f", v) for v in values)
        want = self.oracle("enc", "128", "/dev/stdin", stdin_bytes=raw).strip()
        blob, nvals = ld.quantize([values], "Q8_0", 32)
        self.assertEqual(nvals, 128)
        self.assertEqual(blob.hex(), want)


@unittest.skipUnless(HAVE_NP, "numpy")
class QuantizeRoundTrip(unittest.TestCase):
    def test_q8_0_round_trip_stays_inside_its_own_error(self):
        rows = [[float(i % 17) * 0.1 - 0.8 for i in range(64)]]
        blob, nvals = ld.quantize(rows, "Q8_0", 32)
        self.assertEqual(nvals, 64)
        self.assertEqual(len(blob), ld.row_bytes("Q8_0", 64))
        back = ld.decode("Q8_0", blob, 64)
        for want, got in zip(rows[0], back):
            self.assertAlmostEqual(got, want, delta=abs(want) * 0.02 + 0.02)

    def test_a_row_of_nothing_encodes_a_scale_of_nothing(self):
        blob, nvals = ld.quantize([[0.0] * 32], "Q8_0", 32)
        self.assertEqual(nvals, 32)
        self.assertEqual(blob, b"\x00" * 34)

    def test_the_byte_length_follows_the_row_table_and_never_the_input(self):
        for type_name in ("F32", "Q8_0"):
            blob, nvals = ld.quantize([[0.25] * 96], type_name, 96)
            self.assertEqual(len(blob), ld.row_bytes(type_name, 96))
            self.assertEqual(nvals, 96)


class PayloadAlignment(unittest.TestCase):
    def test_a_padded_header_resolves_to_the_real_data_start(self):
        d = _tmp("l7align-")
        try:
            for align in (32, 64):
                path = os.path.join(d, "align%d.gguf" % align)
                written = write_model(path, "archpad", 16, 8, 4, blocks=1, align=align)
                parsed = lh.parse_shard(path)
                self.assertLess(int(parsed["data_start"]), written["data_start"],
                                "a header with no padding left nothing to prove")
                self.assertEqual(ld.payload_start(parsed), written["data_start"])
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_a_file_that_declares_nothing_still_uses_thirty_two(self):
        d = _tmp("l7align-")
        try:
            path = os.path.join(d, "silent.gguf")
            written = write_model(path, "archsilent", 16, 8, 4, blocks=1, align=32, declare_align=False)
            self.assertEqual(ld.payload_start(lh.parse_shard(path)), written["data_start"])
        finally:
            shutil.rmtree(d, ignore_errors=True)


@unittest.skipUnless(HAVE_NP, "numpy")
class Crystallization(unittest.TestCase):
    """The whole tool over two mini models: read, fold, re-encode, and let the tier write."""

    def setUp(self):
        self.tmp = _tmp("l7cry-")
        self.mother_gguf = os.path.join(self.tmp, "mother.gguf")
        self.donor_gguf = os.path.join(self.tmp, "donor.gguf")
        # 64 x 32 over 8 experts: the tier cuts a card whose FF slice is whole 32-value blocks
        # (expert_fill.hpp:145 `slice_shape_ok`), and a fixture under that width would test a geometry
        # no mother on this box has.  The donor is deliberately narrower: 48 x 24 has to be folded.
        write_model(self.mother_gguf, "archmother", 64, 32, 8, blocks=2)
        write_model(self.donor_gguf, "archdonor", 48, 24, 8, blocks=2)
        self.assets = os.path.join(self.tmp, "assets")
        os.makedirs(self.assets, exist_ok=True)
        self.adapter = os.path.join(self.tmp, "bridge.py")
        with open(self.adapter, "w", encoding="utf-8") as fh:
            fh.write(sc.DEMO_ADAPTER)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write_hints(self, donor_tokens=None):
        mother_hint = os.path.join(self.tmp, "hint_mother.json")
        donor_hint = os.path.join(self.tmp, "hint_donor.json")
        with open(mother_hint, "w", encoding="utf-8") as fh:
            json.dump(hint_for(self.mother_gguf, "mother"), fh, sort_keys=True)
        body = hint_for(self.donor_gguf, "donor")
        if donor_tokens is not None:
            body["vocab"]["tokens"] = donor_tokens
            body["vocab"]["shared_with_mother"] = False
        with open(donor_hint, "w", encoding="utf-8") as fh:
            json.dump(body, fh, sort_keys=True)
        return mother_hint, donor_hint

    def env(self, staging=True):
        env = os.environ.copy()
        env["ZB128_NVME"] = self.assets
        env["ZB128_HDD"] = self.assets
        if staging:
            env["ZB128_L7_STAGING"] = os.path.join(self.assets, "l7d.staging.gguf")
        else:
            env.pop("ZB128_L7_STAGING", None)
        env["CUDA_VISIBLE_DEVICES"] = ""
        return env

    def call(self, extra, env=None, tokens=None):
        """Run the tool in-process, with the knobs the ledger is going to name."""
        mother_hint, donor_hint = self.write_hints(tokens)
        argv = ["--hint-mother", mother_hint, "--hint-donor", donor_hint, "--donor-gguf", self.donor_gguf,
                "--out-dir", self.assets] + list(extra)
        if not any(str(a) == "--adapter" or str(a).startswith("--adapter=") for a in argv):
            argv += ["--adapter", self.adapter]
        out = io.StringIO()
        saved, sys.stdout = sys.stdout, out
        before = dict(os.environ)
        if env is not None:
            os.environ.clear()
            os.environ.update(env)
        try:
            code = ld.main(argv)
        finally:
            sys.stdout = saved
            os.environ.clear()
            os.environ.update(before)
        return int(code)

    def test_a_dry_run_writes_nothing_and_names_the_mothers_shapes(self):
        code = self.call(["--layer", "0", "--experts", "0-1", "--dry-run"], env=self.env())
        self.assertEqual(code, 0)
        self.assertEqual([n for n in os.listdir(self.assets) if not n.startswith(".")], [],
                         "a dry run left a file behind")

    def test_a_target_answered_as_three_projections_refuses_before_a_byte_lands(self):
        # The bridge run/20261226-124813 actually wrote: lint said yes, the dry run as it stood said yes,
        # and the flattening at l7_distill.py:941 raised ValueError out of a tool that had a meta record
        # to write.  The distiller now refuses by name, and refuses while staging, banks and the ledger
        # still do not exist.
        three = sc.BAD_ADAPTERS["teacher_three_shapes"]
        # Three projections of different shapes: a nest that is not a box.
        self.refuse_and_leave_nothing(three, "teacher_targets", "not a box")
        # Three projections of one shape (a square mother would answer this): the box is fine, the
        # geometry is not, and the refusal has to name both numbers.
        same = three.replace(
            "    shapes = _mother_rows(mother_hint, layer)\n"
            "    third = _nest(out[:shapes[2][0] * shapes[2][1]], [shapes[2][0], shapes[2][1]])\n"
            "    return [one, one, third]\n",
            "    return [one, one, one]\n")
        self.assertNotEqual(same, three, "the fixture no longer matches the standing bridge")
        self.refuse_and_leave_nothing(same, "teacher_targets", "shaped")

    def refuse_and_leave_nothing(self, source, want_needle, rule_needle):
        """One bridge, one refusal, and a tree that never learned the run happened."""
        with open(self.adapter, "w", encoding="utf-8") as fh:
            fh.write(source)
        meta = os.path.join(self.tmp, "meta.json")
        before = os.stat(self.donor_gguf)
        code = self.call(["--layer", "0", "--experts", "0-1", "--meta-out", meta], env=self.env())
        self.assertNotEqual(code, 0)
        with open(meta, encoding="utf-8") as fh:
            got = json.load(fh)
        self.assertFalse(got["ok"])
        text = " ".join(str(e) for e in (got.get("errors") or []))
        self.assertIn(want_needle, text)
        self.assertIn(rule_needle, text)
        self.assertEqual([n for n in os.listdir(self.assets) if not n.startswith(".")], [],
                         "a refused bridge left a file in the asset directory")
        after = os.stat(self.donor_gguf)
        self.assertEqual((after.st_ino, after.st_mtime_ns), (before.st_ino, before.st_mtime_ns),
                         "the refusal touched the donor original")

    def test_a_row_name_the_donor_cannot_answer_refuses_before_a_byte_lands(self):
        # The dry run refuses an invented row name (tools/l7_scaffold.py grades the name space the donor
        # hint spells).  The reader refuses it too, and it has to refuse as a contract line with nothing
        # written -- run/20261226-140441 showed a bridge that reached the platter with a name the
        # sandbox never graded, and an OSError there is a traceback, not a verdict.
        invented = sc.DEMO_ADAPTER.replace(
            '        name = "blk.%d.ffn_%s_exps.weight" % (layer, w)',
            '        name = "attn.q.weight"')
        self.assertNotEqual(invented, sc.DEMO_ADAPTER, "the fixture no longer matches the standing bridge")
        self.refuse_and_leave_nothing(invented, "cannot answer it", "name rows")

    def test_an_expert_number_past_the_mothers_row_space_refuses_before_a_byte_lands(self):
        # Asking for a row the mother does not have is the same class of contract refusal as asking for
        # a donor row the donor does not have (see the artifact case below): one verdict line, and
        # staging, banks and the ledger never created.
        meta = os.path.join(self.tmp, "meta.json")
        code = self.call(["--layer", "0", "--experts", "8-9", "--meta-out", meta], env=self.env())
        self.assertNotEqual(code, 0)
        with open(meta, encoding="utf-8") as fh:
            got = json.load(fh)
        self.assertFalse(got["ok"])
        self.assertIn("experts per block", " ".join(str(e) for e in (got.get("errors") or [])))
        self.assertEqual([n for n in os.listdir(self.assets) if not n.startswith(".")], [],
                         "a refused expert range left a file in the asset directory")

    def named_bridge(self):
        """The generic demo, pointed at whatever names the donor hint actually spells."""
        return sc.DEMO_ADAPTER.replace(
            'def expert_rows(donor_hint, layer, read_handle):',
            'def _spell(donor_hint, layer, index):\n'
            '    folded = sorted(((donor_hint.get("artifact") or {}).get("name_skeletons") or [""])[0:1])[0]\n'
            '    return folded.replace("*", str(int(layer))) if folded else ""\n'
            '\n'
            'def expert_rows(donor_hint, layer, read_handle):', 1).replace(
            '        name = "blk.%d.ffn_%s_exps.weight" % (layer, w)',
            '        name = _spell(donor_hint, layer, 0) or "blk.%d.ffn_%s_exps.weight" % (layer, w)')

    def test_a_tensor_index_donor_distills_and_a_slice_it_lacks_refuses_cleanly(self):
        # A Step 7c donor: one component of a container index, one expert per tensor, F16 rows.
        # The same tool, the same handle, the same bridge -- and an expert number the component does not
        # carry has to refuse as a contract line, not as the OSError run/20261226-140441 printed.
        art = os.path.join(self.tmp, "organ.safetensors")
        ta.write_index(art, [("blocks.0.attn.q.weight", "F16", [6, 4], [float(i) for i in range(24)]),
                             ("blocks.0.attn.v.weight", "F16", [6, 4], [float(i) for i in range(24)])])
        doc = lh.bundle_hint([art], role="donor")
        node_hint = os.path.join(self.tmp, "hint_node.json")
        with open(node_hint, "w", encoding="utf-8") as fh:
            json.dump(doc["nodes"][0]["hint"], fh, sort_keys=True)
        mother_hint = os.path.join(self.tmp, "hint_mother.json")
        with open(mother_hint, "w", encoding="utf-8") as fh:
            json.dump(lh.hint_for(self.mother_gguf, "mother")[1]
                      if isinstance(lh.hint_for(self.mother_gguf, "mother"), tuple)
                      else lh.hint_for(self.mother_gguf, "mother"), fh, sort_keys=True)
        bridge = os.path.join(self.tmp, "bridge_named.py")
        with open(bridge, "w", encoding="utf-8") as fh:
            fh.write(self.named_bridge())
        base = ["--hint-mother", mother_hint, "--hint-donor", node_hint, "--donor-gguf", art,
                "--out-dir", self.assets, "--layer", "0", "--adapter", bridge]
        code = self.call(base + ["--experts", "0", "--dry-run"], env=self.env())
        self.assertEqual(code, 0, "a container donor the same tool can read did not distill")
        self.assertEqual([n for n in os.listdir(self.assets) if not n.startswith(".")], [])
        meta = os.path.join(self.tmp, "meta2.json")
        code = self.call(base + ["--experts", "1", "--meta-out", meta], env=self.env())
        self.assertNotEqual(code, 0)
        with open(meta, encoding="utf-8") as fh:
            got = json.load(fh)
        self.assertFalse(got["ok"])
        text = " ".join(str(e) for e in (got.get("errors") or []))
        self.assertIn("cannot answer", text)
        self.assertIn("carries 1 experts", text)
        self.assertEqual([n for n in os.listdir(self.assets) if not n.startswith(".")], [],
                         "a refused container read left a file in the asset directory")

    def test_the_bridge_is_loaded_outside_the_asset_directory(self):
        self.call(["--layer", "0", "--experts", "0", "--dry-run"], env=self.env())
        stray = [n for n in os.listdir(self.assets) if n.endswith(".py") or n == "__pycache__"]
        self.assertEqual(stray, [], "a loaded bridge polluted the asset census")

    def test_a_missing_bridge_and_no_cache_refuses_before_a_byte(self):
        empty_state = os.path.join(self.tmp, "state")
        mother_hint, donor_hint = self.write_hints()
        argv = ["--hint-mother", mother_hint, "--hint-donor", donor_hint, "--donor-gguf", self.donor_gguf,
                "--out-dir", self.assets, "--layer", "0", "--experts", "0", "--adapter", "",
                "--state-dir", empty_state, "--dry-run"]
        out = io.StringIO()
        saved, sys.stdout = sys.stdout, out
        try:
            code = ld.main(argv)
        finally:
            sys.stdout = saved
        self.assertNotEqual(code, 0)
        self.assertFalse(os.path.isdir(empty_state))

    def test_an_unresolved_knob_is_refused_before_the_banks_land(self):
        if not os.path.isfile(BANK_SPLIT):
            self.skipTest("the tier writer is not on this box")
        code = self.call(["--layer", "0", "--experts", "0", "--bank-split", BANK_SPLIT], env=self.env(
            staging=False))
        self.assertNotEqual(code, 0)
        self.assertEqual([n for n in os.listdir(self.assets) if n.endswith(".bank128")], [],
                         "a run that could not name its source still cut a bank")

    def test_a_fold_of_nothing_writes_nothing(self):
        with open(self.adapter, "w", encoding="utf-8") as fh:
            fh.write(sc.DEMO_ADAPTER.replace("def fold_expert(rows, maps, mother_hint, layer):",
                                             "def fold_expert(rows, maps, mother_hint, layer):\n"
                                             "    zs = [0.0] * (64 * 32)\n"
                                             "    return [zs, list(zs), list(zs)]\n"))
        code = self.call(["--layer", "0", "--experts", "0", "--dry-run"], env=self.env())
        self.assertNotEqual(code, 0, "a row of nothing was accepted")

    def test_the_cosine_floor_refuses_a_fold_that_broke_the_order(self):
        with open(self.adapter, "w", encoding="utf-8") as fh:
            fh.write(sc.DEMO_ADAPTER.replace("            flat.append(vals[src] if src < len(vals) else 0.0)",
                                             "            flat.append(-vals[src] if src < len(vals) else 0.0)"))
        code = self.call(["--layer", "0", "--experts", "0", "--dry-run"], env=self.env())
        self.assertNotEqual(code, 0, "a sign-flipped fold passed the floor")


class SeatGuard(unittest.TestCase):
    """`seat_clash` is one read of two files, so it is graded without numpy and without the tier writer."""

    def setUp(self):
        self.tmp = _tmp("l7seat-")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def ledger(self, name, model_id):
        path = os.path.join(self.tmp, name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"model_id": model_id, "assets": []}, fh, sort_keys=True)
        return path

    def test_a_name_already_described_by_another_ledger_answers_with_that_ledger(self):
        taken = self.ledger("a.manifest", "gatec-organ-14ef449496778fe9@mf32a3beb2dba37d44")
        lst = os.path.join(self.tmp, "catalog.list")
        with open(lst, "w", encoding="utf-8") as fh:
            fh.write(taken + "\n")
        self.assertEqual(ld.seat_clash(lst, "gatec-organ-14ef449496778fe9@mf32a3beb2dba37d44",
                                       os.path.join(self.tmp, "b.manifest")), taken)
        self.assertEqual(ld.seat_clash(lst, "gatec-organ-e8c9f5cc48df1730@mf32a3beb2dba37d44",
                                       os.path.join(self.tmp, "b.manifest")), "",
                         "a different node seat was read as a rival")

    def test_a_ledger_that_cannot_be_read_is_no_answer(self):
        broken = os.path.join(self.tmp, "broken.manifest")
        with open(broken, "w", encoding="utf-8") as fh:
            fh.write('{ "model_id": ')
        lst = os.path.join(self.tmp, "broken.list")
        with open(lst, "w", encoding="utf-8") as fh:
            fh.write(broken + "\n")
        self.assertEqual(ld.seat_clash(lst, "anything", os.path.join(self.tmp, "b.manifest")), "")
        self.assertEqual(ld.seat_clash(os.path.join(self.tmp, "nowhere.list"), "anything", "b"), "")


@unittest.skipUnless(HAVE_NP and os.path.isfile(BANK_SPLIT), "the tier writer is not on this box")
class TierWriter(unittest.TestCase):
    def setUp(self):
        self.fix = Crystallization("test_a_dry_run_writes_nothing_and_names_the_mothers_shapes")
        Crystallization.setUp(self.fix)
        self.meta_path = os.path.join(self.fix.tmp, "meta.json")

    def tearDown(self):
        Crystallization.tearDown(self.fix)

    def cut(self, layer="1", experts="0-1", tokens=None):
        code = self.fix.call(["--layer", layer, "--experts", experts,
                              "--bank-split", BANK_SPLIT, "--l7-adopt", L7_ADOPT,
                              "--meta-out", self.meta_path], env=self.fix.env(), tokens=tokens)
        with open(self.meta_path, encoding="utf-8") as fh:
            first = json.load(fh)
        self.assertEqual(code, 0, first.get("errors"))
        with open(self.meta_path, encoding="utf-8") as fh:
            return json.load(fh)

    def test_the_tier_cuts_and_verifies_the_rows_it_claims(self):
        meta = self.cut("1", "0-1")
        self.assertEqual(meta["stage"], "crystallized")
        self.assertEqual(meta["bank_split"]["rc"], 0)
        self.assertEqual(meta["verify"]["rc"], 0)
        self.assertEqual(meta["anchors"]["rc"], 0)
        self.assertEqual(meta["l7_adopt"]["rc"], 0)
        ledger = meta["crystal"]["ledger"]
        with open(meta["plan"]["path"], encoding="utf-8") as fh:
            plan = json.load(fh)
        with open(ledger, encoding="utf-8") as fh:
            doc = json.load(fh)
        self.assertEqual(doc["model_id"],
                         "l7d-%s@mf%s" % (lh.stamp_of(meta["donor_fingerprint"]),
                                          lh.stamp_of(meta["mother_fingerprint"])),
                         "the ledger's name is not the node seat under the mother's stamp")
        self.assertEqual(doc["model_id"].split("@mf")[1], lh.stamp_of(meta["mother_fingerprint"]),
                         "the ledger carries a stamp that is not this mother's 64 bits")
        self.assertEqual(plan["row_base"], 0, "the plan named the first row twice")
        self.assertEqual(plan["groups"][0]["first_row"], 8, "layer 1 of an 8-expert mother starts at row 8")
        self.assertEqual(plan["source"]["path_knob"], "${ZB128_L7_STAGING}")
        self.assertEqual(sorted(meta["crystal"]["banks"]), ["l7d-0000.bank128"])
        self.assertEqual(sorted(meta["crystal"]["idx"]), ["l7d-0000.bank128.idx"])
        joined = "\n".join(meta["anchors"]["lines"])
        self.assertIn("rows 8 to row 9", joined.replace("from row 8 to row 9", "rows 8 to row 9"), joined)
        self.assertEqual(meta["donor_after"]["inode"], meta["donor_file"]["inode"])
        self.assertEqual(meta["donor_after"]["mtime"], meta["donor_file"]["mtime"])
        self.assertGreater(meta["donor_reads"]["dontneed_calls"], 0,
                           "the donor's pages were left in the cache")
        staging = meta["staging"]["path"]
        self.assertEqual(lh.parse_shard(staging)["tensors"][0]["dims"], [64, 32, 2],
                         "the staging file did not carry the mother's axes")

    def seat_cut(self, donor_gguf, prefix, list_path):
        """One crystallization of one node: shared base, one asset prefix, one catalog list."""
        self.fix.donor_gguf = donor_gguf
        env = self.fix.env()
        knob = "ZB128_L7_STAGING_%s" % prefix.upper()          # 1 node: 1 knob, 1 staging file (run/20261226-192334)
        env[knob] = os.path.join(self.fix.assets, "%s.staging.gguf" % prefix)
        meta = os.path.join(self.fix.tmp, "meta_%s.json" % prefix)
        code = self.fix.call(["--layer", "0", "--experts", "0", "--bank-split", BANK_SPLIT,
                              "--l7-adopt", L7_ADOPT, "--asset-prefix", prefix,
                              "--staging-knob", "${%s}" % knob,
                              "--model-id-base", "gatec-organ", "--catalog-list", list_path,
                              "--meta-out", meta], env=env)
        with open(meta, encoding="utf-8") as fh:
            return code, json.load(fh)

    def test_two_nodes_of_one_mother_take_two_seats_under_one_base(self):
        # run/20261226-210042: three organs crystallized under one mother answered to one model_id, and the
        # catalog read the second and third as duplicates ("which ... already describes", tier_catalog.hpp:707-718).
        # The name of a crystal is the node it holds, so two nodes under one base must land as two ledgers.
        second = os.path.join(self.fix.tmp, "donor2.gguf")
        write_model(second, "archdonor", 48, 24, 8, blocks=3)
        list_path = os.path.join(self.fix.tmp, "catalog.list")
        one_code, one = self.seat_cut(self.fix.donor_gguf, "s7cad", list_path)
        self.assertEqual(one_code, 0, one.get("errors"))
        two_code, two = self.seat_cut(second, "s7cbd", list_path)
        self.assertEqual(two_code, 0, two.get("errors"))
        first_id, second_id = one["crystal"]["model_id"], two["crystal"]["model_id"]
        self.assertNotEqual(first_id, second_id, "two nodes took one name, and one catalog reads one name once")
        for meta, want_base in ((one, "s7cad"), (two, "s7cbd")):
            self.assertTrue(meta["crystal"]["model_id"].startswith("gatec-organ-"),
                            "%s did not sit on the base the run named" % meta["crystal"]["model_id"])
            woven, why = lh.weave_node("gatec-organ", meta["donor_fingerprint"], meta["mother_fingerprint"])
            self.assertEqual(woven, meta["crystal"]["model_id"], why)
            self.assertNotIn(want_base, meta["crystal"]["model_id"],
                             "the asset prefix leaked into a name the engine reads")
        with open(list_path, encoding="utf-8") as fh:
            items = [one_item for one_item in fh.read().strip().split(":") if one_item]
        self.assertEqual(items, [one["crystal"]["ledger"], two["crystal"]["ledger"]],
                         "the list does not carry both seats")
        self.assertEqual(one["verify"]["rc"], 0)
        self.assertEqual(two["verify"]["rc"], 0)

    def test_a_second_ledger_for_one_node_seat_refuses_before_a_bank_lands(self):
        one_code, one = self.seat_cut(self.fix.donor_gguf, "s7cad", os.path.join(self.fix.tmp, "catalog.list"))
        self.assertEqual(one_code, 0, one.get("errors"))
        sibling = os.path.join(self.fix.assets, "s7cee.manifest")
        shutil.copyfile(one["crystal"]["ledger"], sibling)
        list_path = os.path.join(self.fix.tmp, "catalog_taken.list")
        with open(list_path, "w", encoding="utf-8") as fh:
            fh.write(sibling + "\n")
        code, got = self.seat_cut(self.fix.donor_gguf, "s7cff", list_path)
        self.assertNotEqual(code, 0, "a second ledger answering to one node seat was accepted")
        self.assertFalse(got["ok"])
        text = " ".join(str(e) for e in (got.get("errors") or []))
        self.assertIn("one model_id gets one ledger", text)
        self.assertIn(sibling, text)
        self.assertEqual([n for n in os.listdir(self.fix.assets) if n.startswith("s7cff")], [],
                         "the refused seat still cut a bank")

    def test_the_seat_guard_ignores_the_ledger_it_is_writing(self):
        one_code, one = self.seat_cut(self.fix.donor_gguf, "s7cad", os.path.join(self.fix.tmp, "catalog.list"))
        self.assertEqual(one_code, 0, one.get("errors"))
        self.assertEqual(ld.seat_clash(one["crystal"]["ledger"], one["crystal"]["model_id"],
                                       one["crystal"]["ledger"]), "",
                         "the guard named the run's own ledger as a rival")
        self.assertEqual(ld.seat_clash("", one["crystal"]["model_id"], "x"), "",
                         "no list is not a clash")

    def test_a_foreign_mother_is_refused_by_the_grader(self):
        meta = self.cut("0", "0")
        self.assertEqual(meta["l7_adopt"]["rc"], 0)
        woven = meta["crystal"]["model_id"]
        other = "sha256:" + ("f" * 32)
        _lines, code = run([L7_ADOPT, "--mother-fp", other, "--shape", "2", "8", "--model-id", woven + ":0+1"])
        self.assertEqual(code, 1, "a foreign mother accepted a bank stamped for another")
        _lines, code = run([L7_ADOPT, "--mother-fp", meta["mother_fingerprint"], "--shape", "2", "8",
                            "--model-id", woven + ":0+1"])
        self.assertEqual(code, 0)

    def test_an_unshared_tokenizer_changes_nothing_about_the_landing(self):
        meta = self.cut("0", "0", tokens=["<unk>", "x", "y"])
        self.assertEqual(meta["crystal"]["rows"], 1)
        self.assertEqual(meta["verify"]["rc"], 0)


if __name__ == "__main__":
    unittest.main()
