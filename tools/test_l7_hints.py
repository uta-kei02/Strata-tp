"""The structure hint extractor (tools/l7_hints.py): header only, name independent, deterministic.

Every file here is a GGUF this test wrote itself, so nothing depends on a model being
plugged in; the three real GGUFs on this box are checked by the Step 7a runner run
(logs/tmp/gatec_step1/run_gatec_step1.sh, Run 19b), not from a test suite.
"""
import json
import os
import re
import struct
import subprocess
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l7_hints as lh  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GGML_H = os.path.join(REPO, "engine", "third_party", "strata-ggml", "ggml", "include", "ggml.h")

# Types the vendored header defines and this table deliberately leaves out: nothing on
# this box ships a file in them, and `label` answers `id34` rather than guessing a name.
NOT_TRACKED = {"TQ1_0", "TQ2_0", "MXFP4", "NVFP4"}


def _s(v):
    b = v.encode("utf-8") if isinstance(v, str) else v
    return struct.pack("<Q", len(b)) + b


def _kv_str(key, val):
    return _s(key) + struct.pack("<I", 8) + _s(val)


def _kv_num(key, val, tid=4):
    return _s(key) + struct.pack("<I", tid) + struct.pack("<I", val)


def _kv_bool(key, val):
    return _s(key) + struct.pack("<I", 7) + struct.pack("<?", bool(val))


def _kv_str_array(key, vals):
    body = _s(key) + struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(vals))
    for v in vals:
        body += _s(v)
    return body


def _info(name, dims, tid, off):
    out = _s(name) + struct.pack("<I", len(dims))
    for d in dims:
        out += struct.pack("<Q", d)
    return out + struct.pack("<I", tid) + struct.pack("<Q", off)


def write_gguf(path, arch, kvs, tensors, ec=8, dff=16, dmodel=32, blocks=2, payload=True):
    """A tiny but honest GGUF: KV, then the tensor-info array, then payload bytes.

    `tensors` is a list of names; each one is laid out back to back at its real
    F32 / Q8_0 block size, because a hint derives a tensor's byte size from the delta
    between two offsets -- a file whose offsets lie would test a lie."""
    names = list(tensors)
    off, laid = 0, []
    for nm in names:
        if nm.endswith("_exps.weight"):
            dims, tid = (ec, dff, dmodel), 0
        elif nm.endswith("_inp.weight"):
            dims, tid = (ec, dmodel), 0
        elif nm.endswith("per_layer_token_embd.weight"):
            dims, tid = (dmodel, 4), 8
        else:
            dims, tid = (dmodel, dmodel), 0
        ne = 1
        for d in dims:
            ne *= d
        _nm, nblk, tsz = lh.TYPES[tid]
        nbytes = ((ne + nblk - 1) // nblk) * tsz
        laid.append((nm, dims, tid, off, nbytes))
        off += nbytes
    kv = b""
    for k, v in (kvs or {}).items():
        if k == "__str_array__":
            kv += _kv_str_array("tokenizer.ggml.tokens", v)
            kv += _kv_str_array("tokenizer.ggml.merges", ["a b", "c d"])
            continue
        if isinstance(v, bool):
            kv += _kv_bool(k, v)
        elif isinstance(v, int):
            kv += _kv_num(k, v)
        else:
            kv += _kv_str(k, v)
    # the on-disk order: header, KV metadata, the tensor-info array, then payload
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(laid)) + struct.pack("<Q", _nkv(kvs))
    for nm, dims, tid, o, _n in laid:
        kv += _info(nm, dims, tid, o)
    with open(path, "wb") as fh:
        fh.write(head + kv)
        data_start = fh.tell()
        if payload:
            fh.write(b"\x00" * off)
        fh.flush()
    return {"path": path, "data_start": data_start, "laid": laid}


def _nkv(kvs):
    return len([k for k in (kvs or {}) if k != "__str_array__"]) + (2 if "__str_array__" in (kvs or {}) else 0)


def arch_kv(arch, name="test-model", extra=None):
    d = {"general.architecture": arch,
         arch + ".block_count": 2, arch + ".embedding_length": 32, arch + ".feed_forward_length": 64,
         arch + ".expert_count": 8, arch + ".expert_used_count": 2,
         arch + ".expert_feed_forward_length": 16, arch + ".expert_shared_count": 1,
         arch + ".attention.head_count": 4, arch + ".attention.head_count_kv": 2,
         arch + ".context_length": 4096, "general.name": name, "__str_array__": ["<pad>", "a", "b"]}
    d.update(extra or {})
    return d


TENSORS = (["blk.%d.ffn_gate_exps.weight" % L for L in (0, 1)]
           + ["blk.%d.ffn_up_exps.weight" % L for L in (0, 1)]
           + ["blk.%d.ffn_down_exps.weight" % L for L in (0, 1)]
           + ["blk.%d.ffn_gate_inp.weight" % L for L in (0, 1)]
           + ["blk.0.attn_q.weight", "blk.1.ssm_conv.weight", "blk.1.nextn.e_head.weight",
              "per_layer_token_embd.weight", "token_embd.weight", "output.weight"])


class TypeTable(unittest.TestCase):
    def test_every_tracked_type_matches_the_vendored_enum(self):
        self.assertTrue(os.path.isfile(GGML_H), GGML_H)
        with open(GGML_H, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        import re
        active, commented = {}, set()
        for line in text.splitlines():
            m = re.match(r"\s*(//\s*)?GGML_TYPE_([A-Z0-9_]+)\s*=?\s*(\d+)?", line)
            if not m:
                continue
            nm, num = m.group(2), m.group(3)
            if nm == "COUNT":
                continue
            if m.group(1):
                commented.add(nm)
            else:
                active[int(num)] = nm
        for tid, (nm, _blk, _tsz) in lh.TYPES.items():
            self.assertEqual(active.get(tid), nm, "table id %d is not %s in ggml.h" % (tid, nm))
        for tid, nm in sorted(active.items()):
            if nm in NOT_TRACKED:
                continue
            self.assertIn(tid, lh.TYPES, "ggml.h defines %s and the hint table lost it" % nm)

    def test_a_type_whose_measured_bpw_disagrees_is_flagged(self):
        self.assertEqual(lh.label(0, 32.0), "F32")
        self.assertEqual(lh.label(0, 31.9), "F32")       # inside the 2 % tolerance
        self.assertEqual(lh.label(0, 4.0), "F32?!")      # named F32, measured an eighth of the bpw
        self.assertEqual(lh.label(12, 4.5), "Q4_K")
        self.assertEqual(lh.label(12, 1.0), "Q4_K?!")
        self.assertEqual(lh.label(99, None), "id99")


class HeaderParse(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.dir = tempfile.mkdtemp(prefix="l7hints-")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def _one(self, arch="archor", name="test-model", extra=None, tensors=TENSORS):
        p = os.path.join(self.dir, "%s.gguf" % name)
        write_gguf(p, arch, arch_kv(arch, name, extra), tensors)
        return p

    def test_no_tensor_payload_is_read(self):
        p = self._one()
        part = lh.parse_shard(p)
        self.assertLess(part["data_start"], os.path.getsize(p))
        self.assertEqual(len(part["tensors"]), len(TENSORS))
        self.assertEqual(lh.parse_shard(p)["n_tensors"], len(TENSORS))

    def test_a_file_that_is_not_gguf_is_a_refusal(self):
        p = os.path.join(self.dir, "nope.gguf")
        with open(p, "wb") as fh:
            fh.write(b"NOTG" + b"\0" * 64)
        with self.assertRaises(IOError):
            lh.parse_shard(p)

    def test_sizes_come_from_offset_deltas_and_the_file_tail(self):
        p = self._one()
        _parts, _arch, infos = lh.merge([p])
        by = dict((t["name"], t) for t in infos)
        g = by["blk.0.ffn_gate_exps.weight"]
        self.assertEqual(g["bytes"], 8 * 16 * 32 * 4)              # ec * dff * dmodel * 4
        self.assertEqual(g["how"], "delta")
        tail = by["output.weight"]
        self.assertEqual(tail["how"], "file-tail")
        self.assertEqual(tail["bytes"], 32 * 32 * 4)
        self.assertAlmostEqual(g["bpw"], 32.0, places=6)
        lay = lh.expert_layers(infos, 8, 16, 32)
        self.assertEqual(sorted(lay), [0, 1])
        self.assertEqual([lay[0][w]["type"] for w in ("gate", "up", "down")], ["F32"] * 3)
        self.assertEqual(lay[0]["gate"]["expert_axis"], 0)
        self.assertEqual(lay[0]["gate"]["d_ff_axis"], 1)
        self.assertEqual(lay[0]["gate"]["d_model_axis"], 2)
        self.assertEqual(lay[0]["gate"]["KiB_per_expert"], 2.0)
        self.assertEqual(sorted(lh.routers(infos, 8, 32)), ["ffn_gate_inp"])

    def test_a_half_found_shard_set_refuses(self):
        import shutil
        base = self._one(name="halfmodel")
        os.rename(base, base.replace("halfmodel.gguf", "halfmodel-00001-of-00003.gguf"))
        shutil.copyfile(base.replace("halfmodel.gguf", "halfmodel-00001-of-00003.gguf"),
                        base.replace("halfmodel.gguf", "halfmodel-00003-of-00003.gguf"))
        # one file of a three-part model is a refusal, whether it is named or globbed
        with self.assertRaises(IOError):
            lh.shard_set(base.replace("halfmodel.gguf", "halfmodel-*-of-00003.gguf"))
        with self.assertRaises(IOError):
            lh.shard_set(base.replace("halfmodel.gguf", "halfmodel-00001-of-00003.gguf"))
        shutil.copyfile(base.replace("halfmodel.gguf", "halfmodel-00001-of-00003.gguf"),
                        base.replace("halfmodel.gguf", "halfmodel-00002-of-00003.gguf"))
        self.assertEqual(len(lh.shard_set(base.replace("halfmodel.gguf", "halfmodel-*-of-00003.gguf"))), 3)


class Hints(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.dir = tempfile.mkdtemp(prefix="l7hints-")

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def _portrait(self, arch="archor", name="test-model", extra=None):
        p = os.path.join(self.dir, "%s.gguf" % name)
        write_gguf(p, arch, arch_kv(arch, name, extra), TENSORS)
        return lh.model_portrait(lh.shard_set(p))

    def test_the_hint_carries_the_schema_and_no_model_name_branch(self):
        body = lh.hint_body(self._portrait(arch="anythingatall", name="whatever"), "mother")
        self.assertEqual(sorted(body), sorted([
            "hint_schema_version", "role", "identity", "dims", "attention", "recurrence_and_extras",
            "vocab", "experts", "banking", "router", "block_tensor_suffixes", "global_tensors",
            "embed_output", "ple", "mtp", "kv_axes", "unknown_axes", "size"]))
        self.assertEqual(body["hint_schema_version"], lh.HINT_SCHEMA_VERSION)
        self.assertEqual(body["dims"]["expert_count"], 8)
        self.assertEqual(body["dims"]["d_model"], 32)
        self.assertEqual(body["dims"]["d_ff_expert"], 16)
        self.assertEqual(body["identity"]["arch_namespace"], "anythingatall")

    def test_an_axis_nobody_has_met_ships_in_unknown_axes(self):
        body = lh.hint_body(self._portrait(extra={"archor.engram.pad_token_id": 7,
                                                   "archor.attention.q_lora_rank": 1536}), "donor")
        self.assertIn("engram.pad_token_id", body["unknown_axes"])
        self.assertIn("attention.q_lora_rank", body["unknown_axes"])
        self.assertIn("attention.head_count", body["kv_axes"])
        self.assertNotIn("attention.head_count", body["unknown_axes"])
        self.assertEqual(body["role"], "donor")

    def test_signature_table_compresses_layers_and_maps_every_layer(self):
        body = lh.hint_body(self._portrait(), "mother")
        sigs = body["experts"]["signature_table"]
        self.assertEqual(len(sigs), 1)                      # both layers are the same shape and type
        self.assertEqual(sigs[0]["n_layers"], 2)
        self.assertEqual(sigs[0]["layers"], "0-1")
        self.assertEqual(body["experts"]["signature_per_layer"], {"0": "sig0", "1": "sig0"})
        # one expert is 3 x (16 x 32) f32 = 6 KiB, and a 128 MiB bank holds 21,845 of them
        self.assertEqual(body["experts"]["per_expert_KiB"]["mean"], 6.0)
        self.assertEqual(body["banking"]["experts_per_128MiB_bank"], 21845)

    def test_two_runs_are_byte_identical_and_a_move_changes_no_fingerprint(self):
        first = self._portrait(name="movable")
        a, b = lh.hint_json(lh.hint_body(first, "mother")), lh.hint_json(lh.hint_body(first, "mother"))
        self.assertEqual(a, b)
        p = os.path.join(self.dir, "movable.gguf")
        moved = os.path.join(self.dir, "elsewhere")
        os.makedirs(moved)
        import shutil
        shutil.copyfile(p, os.path.join(moved, "renamed-differently.gguf"))
        fp_a = first["fingerprint"]
        fp_b = lh.model_portrait(lh.shard_set(os.path.join(moved, "renamed-differently.gguf")))["fingerprint"]
        self.assertEqual(fp_a, fp_b)

    def test_requantizing_the_same_named_file_moves_the_fingerprint(self):
        p = os.path.join(self.dir, "same.gguf")
        write_gguf(p, "archor", arch_kv("archor", "same"), TENSORS)
        fp1 = lh.model_portrait([p])["fingerprint"]
        write_gguf(p, "archor", arch_kv("archor", "same", {"archor.context_length": 8192}), TENSORS)
        fp2 = lh.model_portrait([p])["fingerprint"]
        self.assertNotEqual(fp1, fp2)
        self.assertTrue(fp1.startswith("sha256:") and len(fp1) == 39)

    def test_vocab_arrays_are_hashed_not_dumped(self):
        body = lh.hint_body(self._portrait(), "mother")
        self.assertEqual(body["vocab"]["tokens"]["n"], 3)
        self.assertEqual(len(body["vocab"]["tokens"]["sha256"]), 32)   # truncated on purpose
        self.assertNotIn("tokenizer.ggml.tokens", json.dumps(body["kv_axes"]))
        # a chat template over 64 bytes costs a length and a hash, never the prose
        # the portrait keeps a KV string up to 120 characters, so a long template reaches the
        # hint as a length plus a hash -- which is the 123 byte figure design 3.1 measured
        body2 = lh.hint_body(self._portrait(extra={"tokenizer.chat_template": "x" * 5000}), "mother")
        self.assertEqual(body2["vocab"]["chat_template_bytes"], 123)
        self.assertEqual(len(body2["vocab"]["chat_template_sha256"]), 32)

    def test_the_size_block_is_measured_from_the_serialized_hint(self):
        body = lh.hint_body(self._portrait(), "mother")
        self.assertGreater(body["size"]["hint_bytes_compact"], 1000)
        self.assertEqual(body["size"]["tokens_estimate"]["bytes_div_4"],
                         int(body["size"]["hint_bytes_compact"] / 4))


class Cli(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.dir = tempfile.mkdtemp(prefix="l7hints-")
        self.model = os.path.join(self.dir, "clip.gguf")
        write_gguf(self.model, "archor", arch_kv("archor", "clip"), TENSORS)

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_stdout_fingerprint_and_out_file(self):
        out = os.path.join(self.dir, "hint.json")
        self.assertEqual(lh.main(["--gguf", self.model, "--out", out]), 0)
        with open(out, encoding="utf-8") as fh:
            body = json.load(fh)
        self.assertEqual(body["role"], "mother")
        self.assertEqual(lh.main(["--gguf", self.model, "--fingerprint-only"]), 0)

    def test_an_over_budget_hint_fails_the_run_instead_of_filling_the_window(self):
        self.assertEqual(lh.main(["--gguf", self.model, "--out", os.path.join(self.dir, "h.json"),
                                  "--max-hint-bytes", "10"]), 3)

    def test_a_token_counter_that_answers_is_reported_and_one_that_does_not_fails(self):
        self.assertEqual(lh.main(["--gguf", self.model, "--out", os.path.join(self.dir, "h.json"),
                                  "--token-counter", 'python3 -c "import sys;print(len(sys.stdin.buffer.read())//4)"']), 0)
        self.assertEqual(lh.main(["--gguf", self.model, "--out", os.path.join(self.dir, "h.json"),
                                  "--token-counter", 'python3 -c "import sys;sys.stdin.buffer.read();print(\'lots\')"']), 4)

    def test_a_missing_model_is_a_refusal_not_an_empty_hint(self):
        self.assertEqual(lh.main(["--gguf", os.path.join(self.dir, "not-here-*.gguf")]), 2)


class Media(unittest.TestCase):
    def test_media_names_the_drive_and_never_a_model(self):
        self.assertIn(lh.media_of(__file__), ("SSD", "HDD", "array", "unknown"))
        self.assertEqual(lh.media_of("/definitely/not/here"), "unknown")



# ------------------------------------------------------------------ the stamp contract, pinned across two languages
# The vector table lives in the C++ header, next to the code that answers it.  This test reads those very lines back
# and grades tools/l7_hints.py against them, so a change on one side that the other side has not followed fails a
# Python test instead of surfacing as a token of garbage on the working drive.
L7_HEADER = os.path.join(REPO, "engine", "src", "split", "src", "l7_adopt.hpp")
L7VEC = re.compile(r'L7VEC\("([^"]*)", "([^"]*)", "([^"]*)", "([^"]*)", "([^"]*)"\)')


class StampVectors(unittest.TestCase):
    def setUp(self):
        # Only code lines count: the sentence above the table quotes the same shape, and a doc comment is not a
        # vector. A line that starts with `//` is prose whatever it contains.
        self.vectors = []
        with open(L7_HEADER, encoding="utf-8") as fh:
            for line in fh:
                if line.lstrip().startswith("//"):
                    continue
                self.vectors.extend(L7VEC.findall(line))

    def test_the_header_still_pins_a_table_worth_reading(self):
        self.assertGreaterEqual(len(self.vectors), 12,
                                "l7_adopt.hpp's pinned vector table has %d rows: a table that shrinks by accident "
                                "proves nothing" % len(self.vectors))

    def test_python_answers_the_same_claim_and_the_same_accept(self):
        for model_id, mother, claim, strict_yes, loose_yes in self.vectors:
            with self.subTest(model_id=model_id, mother=mother):
                self.assertEqual(lh.classify(model_id, mother), claim)
                self.assertEqual(lh.accept(claim, True)[0], strict_yes == "yes")
                self.assertEqual(lh.accept(claim, False)[0], loose_yes == "yes")

    def test_a_weave_round_trips_through_the_same_16_digits(self):
        mother = "sha256:" + "32a3beb2dba37d443b2b0c781bfcfee1"
        woven, why = lh.weave("Qwen4-35B-A3B-abliterated", mother)
        self.assertEqual(why, "")
        self.assertTrue(woven.endswith(lh.STAMP_TAG + "32a3beb2dba37d44"), woven)
        self.assertEqual(lh.classify(woven, mother), "same")
        again, why2 = lh.weave(woven, mother)
        self.assertEqual((again, why2), (woven, ""), "re-stamping the same mother moved the name")
        twice, why3 = lh.weave(woven, "sha256:" + "14ef449496778fe96170ad58980f97c8")
        self.assertEqual(twice, "")
        self.assertIn("two mothers", why3)

    def test_a_stamp_for_another_mother_is_refused_at_every_strictness(self):
        other = "naturalized@mf" + "14ef449496778fe9"
        mother = "sha256:32a3beb2dba37d443b2b0c781bfcfee1"
        for strict in (True, False):
            ok, why = lh.accept(lh.classify(other, mother), strict)
            self.assertFalse(ok, "strict=%s admitted a bank from another mother" % strict)
            self.assertIn("mother", why)

    def test_row_claims_are_graded_against_the_models_own_row_space(self):
        self.assertTrue(lh.rows_fit_model(48, 512, 24576 - 8, 8)[0])
        self.assertFalse(lh.rows_fit_model(48, 512, 24576 - 4, 8)[0])
        self.assertFalse(lh.rows_fit_model(48, 512, 0, 2 ** 63)[0])
        self.assertFalse(lh.rows_fit_model(0, 0, 0, 1)[0])
        gone = lh.stamp_verdict("x@mf32a3beb2dba37d44", "sha256:32a3beb2dba37d443b2b0c781bfcfee1", True,
                                48, 512, 24574, 4)
        self.assertFalse(gone["accepted"], gone)
        self.assertIn("do not fit", gone["reason"])

    def test_a_fingerprint_that_is_not_one_refuses_by_name(self):
        for junk in ("", "sha256:", "sha256:deadbeef", "sha256:32a3beb2dba37d443b2b0c781bfcfee",
                     "sha256:32a3beb2dba37d443b2b0c781bfcfee!"):
            with self.subTest(junk=junk):
                self.assertIsNone(lh.stamp_of(junk))
        good = "sha256:32a3beb2dba37d443b2b0c781bfcfee1"
        self.assertEqual(lh.stamp_of(good), "32a3beb2dba37d44")
        self.assertEqual(lh.stamp_of(good.upper()), "32a3beb2dba37d44")
        self.assertEqual(lh.stamp_of(good[7:]), "32a3beb2dba37d44")
        self.assertEqual(lh.stamp_of("sha256:" + good[7:] + "0123456789abcdef0123456789abcdef"),
                         "32a3beb2dba37d44")


class NodeSeats(unittest.TestCase):
    """The seat run/20261226-210042 was missing: one catalog reads one model_id once, and Step 7c has several nodes.

    `tier_catalog.hpp:707-718` refuses a second ledger that describes a name a ledger already describes, so a mother
    stamp alone cannot name three nodes distilled from one organ. These tests hold the rule that names them: the
    node's own header fingerprint, cut to 16 hex and woven under the mother's stamp. Nothing here is a model name."""

    MOTHER = "sha256:32a3beb2dba37d443b2b0c781bfcfee1"
    NODES = ("sha256:14ef449496778fe96170ad58980f97c8",
             "sha256:e8c9f5cc48df17304745a0ef4712468a",
             "sha256:913b46a79f7dd3c95a07887cf07a4c3e")

    def test_three_nodes_of_one_mother_take_three_names_under_one_base(self):
        ids = [lh.weave_node("gatec-organ", one, self.MOTHER) for one in self.NODES]
        for woven, why in ids:
            self.assertEqual(why, "")
            self.assertTrue(woven.startswith("gatec-organ-"), woven)
            self.assertTrue(woven.endswith(lh.STAMP_TAG + "32a3beb2dba37d44"), woven)
            self.assertEqual(lh.classify(woven, self.MOTHER), "same")
        self.assertEqual(len(set(name for name, _why in ids)), 3, "three nodes answered to one name")

    def test_the_seat_is_16_hex_and_never_a_word(self):
        for one in self.NODES:
            woven, _why = lh.weave_node("gatec-organ", one, self.MOTHER)
            base, stamp, readable = lh.unweave(woven)
            self.assertTrue(readable and stamp, woven)
            seat = base[len("gatec-organ"):]
            self.assertTrue(re.match(r"\A-[0-9a-f]{16}\Z", seat),
                            "the seat of a node is not a digest: %s" % seat)
            self.assertEqual(seat[1:], lh.node_tag(one))

    def test_one_node_answers_to_one_name_whichever_bundle_carries_it(self):
        # The shared component of two bundles is one node: the second bundle re-reads the crystal the first earned,
        # and the catalog has one ledger to read for it.
        shared = self.NODES[2]
        self.assertEqual(lh.weave_node("gatec-organ", shared, self.MOTHER)[0],
                         lh.weave_node("gatec-organ", shared.upper().replace("SHA256:", "sha256:"), self.MOTHER)[0])

    def test_re_seating_a_name_moves_nothing(self):
        for one in self.NODES:
            first, _why = lh.weave_node("gatec-organ", one, self.MOTHER)
            again, why2 = lh.weave_node(first, one, self.MOTHER)
            self.assertEqual((again, why2), (first, ""), "a re-run of one node moved its seat")

    def test_a_seat_cannot_sit_on_another_seat(self):
        first, _why = lh.weave_node("gatec-organ", self.NODES[0], self.MOTHER)
        clash, why = lh.weave_node(first, self.NODES[1], self.MOTHER)
        self.assertEqual(clash, "")
        self.assertIn("node seat", why)

    def test_a_name_stamped_for_another_mother_is_still_refused(self):
        foreign = "gatec-organ-14ef449496778fe9@mf" + "0" * 16
        woven, why = lh.weave_node(foreign, self.NODES[0], self.MOTHER)
        self.assertEqual(woven, "")
        self.assertIn("two mothers", why)

    def test_a_node_fingerprint_that_is_not_one_refuses_by_name(self):
        for junk in ("", "sha256:", "sha256:zz32a3beb2dba37d44", "gatec-organ"):
            with self.subTest(junk=junk):
                woven, why = lh.weave_node("gatec-organ", junk, self.MOTHER)
                self.assertEqual(woven, "")
                self.assertIn("node seat", why)
        woven, why = lh.weave_node("gatec-organ", self.NODES[0], "sha256:zz")
        self.assertEqual(woven, "")
        self.assertIn("mother fingerprint", why)

    def test_a_long_base_with_a_seat_still_fits_the_ceiling(self):
        long_base = "n" * (lh.MAX_MODEL_ID - lh.STAMP_LEN)
        self.assertEqual(lh.weave(long_base, self.MOTHER)[1], "")
        woven, why = lh.weave_node(long_base, self.NODES[0], self.MOTHER)
        self.assertEqual(woven, "")
        self.assertIn("ceiling", why)



if __name__ == "__main__":
    unittest.main(verbosity=2)
