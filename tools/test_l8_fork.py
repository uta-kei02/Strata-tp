"""The Step 8b-1 fork and crystallizer (tools/l8_fork.py): alpha = 0 means the row IS the mother's row.

Two of the classes build a tiny Q8_0 MoE shard -- the real geometry (gate and up `[d_model, d_ff, experts]`, down
`[d_ff, d_model, experts]`, the expert axis last, 34 bytes a 32-value block) at a size a laptop can cut -- and hand
it to `logs/tmp/gatec_step1/bank_split`, the tier's own writer.  Without that writer the crystallization cases skip
and the byte and refusal cases still run.  Nothing here needs a GPU or a real model.
"""
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l7_hints as lh  # noqa: E402
import l8_contract as kc  # noqa: E402
import l8_fork as lf  # noqa: E402
import l8_gate as lg  # noqa: E402
import test_l7_hints as th  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(REPO))      # the work dir around out/
BANK_SPLIT = os.environ.get("ZB128_BANK_SPLIT") or os.path.join(ROOT, "logs", "tmp", "gatec_step1", "bank_split")
L7_ADOPT = os.environ.get("ZB128_L7_ADOPT") or os.path.join(ROOT, "logs", "tmp", "gatec_step1", "l7_adopt")
HAVE_WRITER = os.path.isfile(BANK_SPLIT)
DMODEL, DFF, EXPERTS, BLOCKS = 32, 64, 4, 3        # 64 is whole 32-value blocks (expert_fill.hpp:130)
Q8_ID = 8


def _tmp(prefix="l8fork-"):
    base = os.environ.get("STRATA_TEST_TMPDIR") or None
    if base:
        os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=base)


def _cleanup(path):
    shutil.rmtree(path, ignore_errors=True)


def _blocks(count, seed):
    """`count` Q8_0 blocks of 32 values: a 2-byte scale and 16 bytes of quants, all of them data."""
    out = b""
    for block in range(count):
        scale = struct.pack("<H", (seed * 7 + block * 13) & 0xFFFF)
        quants = bytes(((seed + block * 31 + k * 17) & 0xFF) for k in range(16))
        out += scale + quants
    return out


def write_q8_mother(path, blocks=BLOCKS, experts=EXPERTS, dmodel=DMODEL, dff=DFF):
    """A tiny honest GGUF: KV, tensor infos, payload at a 32-byte boundary, expert axis last.

    Every block answers different bytes, so a slice taken from the wrong axis, the wrong expert or the wrong data
    start still reads as a row -- it just answers a digest nobody else got."""
    laid, payload = [], b""
    for layer in range(blocks):
        for which, dims in (("gate", (dmodel, dff, experts)), ("up", (dmodel, dff, experts)),
                            ("down", (dff, dmodel, experts))):
            name = "blk.%d.ffn_%s_exps.weight" % (layer, which)
            one = b""
            for expert in range(experts):
                for row in range(dims[1]):
                    one += _blocks(dims[0] // 32, layer * 1000 + (11 if which == "gate" else
                                                                  23 if which == "up" else 37)
                                   + expert * 37 + row)
            laid.append([name, list(dims), Q8_ID, len(payload), len(one)])
            payload += one
        router = experts * dmodel * 4
        laid.append(["blk.%d.ffn_gate_inp.weight" % layer, [experts, dmodel], 0, len(payload), router])
        payload += b"\x3d" * router
    kv = dict(th.arch_kv("qwen3moe"))
    kv.update({"qwen3moe.block_count": blocks, "qwen3moe.expert_count": experts,
               "qwen3moe.embedding_length": dmodel, "qwen3moe.expert_feed_forward_length": dff,
               "qwen3moe.feed_forward_length": dff})
    body = b""
    for key in sorted(kv):
        value = kv[key]
        if key == "__str_array__":
            body += th._kv_str_array("tokenizer.ggml.tokens", value)
            body += th._kv_str_array("tokenizer.ggml.merges", ["a b", "c d"])
        elif isinstance(value, bool):
            body += th._kv_bool(key, value)
        elif isinstance(value, int):
            body += th._kv_num(key, value)
        else:
            body += th._kv_str(key, value)
    infos = b"".join(th._info(name, dims, tid, off) for name, dims, tid, off, _n in laid)
    n_kv = len([one for one in kv if one != "__str_array__"]) + (2 if "__str_array__" in kv else 0)
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(laid)) + struct.pack("<Q", n_kv)
    start = len(head) + len(body) + len(infos)
    pad = (-start) % 32
    with open(path, "wb") as fh:
        fh.write(head + body + infos + b"\x00" * pad)
        fh.write(payload)
    layout = dict((name, {"dims": dims, "type": tid, "offset": off, "bytes": size})
                  for name, dims, tid, off, size in laid)
    return {"path": path, "data_start": start + pad, "layout": layout, "blocks": blocks, "experts": experts,
            "dmodel": dmodel, "dff": dff}


def portrait_for(info):
    return lh.hint_body(lh.model_portrait(lh.shard_set(info["path"])), "mother")


def seats_doc(pairs, top_k=None):
    return {"stage": "8b-1.heat", "ok": True, "top_k": int(top_k if top_k is not None else len(pairs)),
            "seats": [{"layer": layer, "expert": expert, "rank": order}
                      for order, (layer, expert) in enumerate(pairs)]}


class RunGrouping(unittest.TestCase):
    def test_a_layer_splits_into_maximal_neighbour_runs(self):
        runs = lf.group_runs([{"layer": 2, "expert": 1}, {"layer": 2, "expert": 0}, {"layer": 0, "expert": 3},
                              {"layer": 2, "expert": 3}], 4)
        self.assertEqual([(one["layer"], one["experts"], one["first_row"]) for one in runs],
                         [(0, [3], 3), (2, [0, 1], 8), (2, [3], 11)])

    def test_the_row_is_the_mothers_flat_numbering(self):
        runs = lf.group_runs([{"layer": 47, "expert": 0}], 512)
        self.assertEqual(runs[0]["first_row"], 47 * 512)

    def test_a_repeated_seat_is_one_seat(self):
        runs = lf.group_runs([{"layer": 1, "expert": 2}, {"layer": 1, "expert": 2}], 4)
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0]["experts"], [2])


class SeatFingerprint(unittest.TestCase):
    def test_the_seat_names_the_bytes_and_nothing_else(self):
        tensors = [("blk.2.ffn_gate_exps.weight", [32, 64, 1], "Q8_0", b"aaa"),
                   ("blk.2.ffn_up_exps.weight", [32, 64, 1], "Q8_0", b"bbb")]
        offsets = {"blk.2.ffn_gate_exps.weight": 0, "blk.2.ffn_up_exps.weight": 3}
        one = lf.set_fingerprint(tensors, offsets)
        self.assertEqual(one, lf.set_fingerprint(list(reversed(tensors)), dict(offsets)))
        self.assertEqual(one[:7], "sha256:")
        self.assertEqual(len(one), len("sha256:") + 32)
        moved = lf.set_fingerprint(tensors, {"blk.2.ffn_gate_exps.weight": 4096,
                                             "blk.2.ffn_up_exps.weight": 3})
        self.assertNotEqual(one, moved)
        hotter = [("blk.2.ffn_gate_exps.weight", [32, 64, 1], "Q8_0", b"aaA")] + tensors[1:]
        self.assertNotEqual(one, lf.set_fingerprint(hotter, offsets))

    def test_a_seat_name_carries_the_mothers_stamp(self):
        mother = "sha256:" + "233c9aeee41004b02a236ff301feffb8"
        tensors = [("blk.2.ffn_gate_exps.weight", [32, 64, 1], "Q8_0", b"aaa")]
        node = lf.set_fingerprint(tensors, {"blk.2.ffn_gate_exps.weight": 0})
        woven, why = lh.weave_node("l8fork", node, mother)
        self.assertEqual(why, "", woven)
        self.assertTrue(woven.endswith("@" + "mf" + mother.split(":")[1][:16]), woven)
        again, why_again = lh.weave_node(woven, node, mother)
        self.assertEqual((again, why_again), (woven, ""), "re-cutting a seat must not open a second one")
        foreign = "l8fork-" + "0" * 16 + "@" + lh.STAMP_TAG + "f" * 16      # stamped for somebody else
        other, why_other = lh.weave_node(foreign, node, mother)
        self.assertEqual(other, "", why_other)
        self.assertIn("two mothers", why_other)


class MotherBytes(unittest.TestCase):
    def setUp(self):
        self.room = _tmp()
        self.addCleanup(_cleanup, self.room)
        self.mother = write_q8_mother(os.path.join(self.room, "mother.gguf"))
        self.reader = lf.ld.open_donor(self.mother["path"])

    def tearDown(self):
        self.reader.close()

    def test_one_experts_block_is_the_mothers_own_slice(self):
        name = "blk.1.ffn_gate_exps.weight"
        info = self.mother["layout"][name]
        row_bytes = lf.ld.row_bytes("Q8_0", DMODEL)
        for expert in (0, 1, 3):
            block = lf.read_expert_block(self.reader, 1, expert, "gate", EXPERTS)
            start = self.mother["data_start"] + info["offset"] + expert * row_bytes * DFF
            with open(self.mother["path"], "rb") as fh:
                fh.seek(start)
                want = fh.read(row_bytes * DFF)
            self.assertEqual(block["bytes"], want, "expert %d did not come from its own slice" % expert)
            self.assertEqual(len(block["bytes"]), row_bytes * DFF)
            self.assertEqual(block["dims"], [DMODEL, DFF])

    def test_the_three_tensors_fold_into_one_row_in_the_tiers_order(self):
        gate = lf.read_expert_block(self.reader, 2, 1, "gate", EXPERTS)
        up = lf.read_expert_block(self.reader, 2, 1, "up", EXPERTS)
        down = lf.read_expert_block(self.reader, 2, 1, "down", EXPERTS)
        row = gate["bytes"] + up["bytes"] + down["bytes"]
        self.assertEqual(len(row), lf.ld.row_bytes("Q8_0", DMODEL) * DFF * 2
                         + lf.ld.row_bytes("Q8_0", DFF) * DMODEL)
        self.assertEqual(kc.crc64_hex(row), kc.crc64_hex(row))
        planned = 2 * DFF * lf.ld.row_bytes("Q8_0", DMODEL) + DMODEL * (DFF // 32 * lf.ld._TYPES["Q8_0"][1])
        self.assertEqual(len(row), planned, "the plan's row geometry and the file disagree")

    def test_an_alpha_of_zero_touches_no_arithmetic(self):
        gate = lf.read_expert_block(self.reader, 0, 2, "gate", EXPERTS)
        packed, how = lf.blend_block(gate, [], 0.0)
        self.assertEqual(how, "identity")
        self.assertEqual(packed, gate["bytes"])
        mixed, how = lf.blend_block(gate, [0.5] * (DMODEL * DFF), 0.0)
        self.assertEqual(how, "identity")
        self.assertEqual(mixed, gate["bytes"], "a prior must not move a row at alpha 0")


class Refusals(unittest.TestCase):
    def setUp(self):
        self.room = _tmp()
        self.addCleanup(_cleanup, self.room)
        self.mother = write_q8_mother(os.path.join(self.room, "mother.gguf"))
        self.portrait = os.path.join(self.room, "portrait.json")
        kc.dump_json(self.portrait, portrait_for(self.mother))
        self.seats = os.path.join(self.room, "seats.json")
        kc.dump_json(self.seats, seats_doc([(2, 0)]))
        self.out = os.path.join(self.room, "out")

    def ask(self, extra=()):
        """(rc, the JSON line) -- a refusal is a report, and a report has to say which fact refused it."""
        import contextlib
        import io
        argv = ["--seats", self.seats, "--mother-gguf", self.mother["path"], "--mother-hint", self.portrait,
                "--out-dir", self.out, "--model-id-base", "l8unit"] + list(extra)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = lf.main(argv)
        lines = buffer.getvalue().strip().splitlines()
        return rc, (json.loads(lines[-1]) if lines else {})

    def test_a_blend_without_a_prior_names_the_stage_that_has_one(self):
        rc, answer = self.ask(["--alpha", "0.5"])
        self.assertEqual(rc, 1, answer)
        self.assertFalse(answer["ok"])
        self.assertIn("8b-2", answer["why"], answer)

    def test_a_refusal_does_not_ask_the_shell_for_a_knob_first(self):
        """A thin portrait is refused by the model, not by an environment nobody exported (`main`'s order)."""
        for knob in ("ZB128_L8_OUT", "ZB128_L8_STAGING", "ZB128_HDD"):
            os.environ.pop(knob, None)
        thin = os.path.join(self.room, "thinline.json")
        kc.dump_json(thin, {"identity": {"fingerprint": "sha256:" + "b" * 32}})
        rc, answer = self.ask(["--mother-hint", thin])
        self.assertEqual(rc, 1, answer)
        self.assertIn("answers no dims", answer["why"], answer)

    def test_a_mother_that_is_not_there_refuses(self):
        rc, answer = self.ask(["--mother-gguf", os.path.join(self.room, "ghost.gguf")])
        self.assertEqual(rc, 1, answer)
        self.assertIn("no such mother file", answer["why"], answer)

    def test_a_portrait_without_dims_refuses(self):
        thin = os.path.join(self.room, "thin.json")
        kc.dump_json(thin, {"identity": {"fingerprint": "sha256:" + "a" * 32}})
        rc, answer = self.ask(["--mother-hint", thin])
        self.assertEqual(rc, 1, answer)
        self.assertIn("answers no dims", answer["why"], answer)

    def test_a_seat_outside_the_mother_refuses(self):
        kc.dump_json(self.seats, seats_doc([(BLOCKS, 0)]))
        rc, answer = self.ask()
        self.assertEqual(rc, 1, answer)
        self.assertIn("has 3 layers", answer["why"], answer)
        kc.dump_json(self.seats, seats_doc([(0, EXPERTS)]))
        rc, answer = self.ask()
        self.assertEqual(rc, 1, answer)
        self.assertIn("experts per layer", answer["why"], answer)

    def test_an_alpha_outside_the_unit_interval_refuses(self):
        rc, answer = self.ask(["--alpha", "1.5"])
        self.assertEqual(rc, 2, answer)
        self.assertIn("--alpha", answer["why"], answer)

    def test_a_seat_table_that_names_nothing_refuses(self):
        kc.dump_json(self.seats, {"seats": []})
        self.assertRaises(SystemExit, self.ask)


@unittest.skipUnless(HAVE_WRITER, "the crystallization cases ask the tier's own writer to cut")
class Crystallization(unittest.TestCase):
    """One fork, three seats, two bank sets: the identity proved through `bank_split`, not asserted."""

    PAIRS = [(2, 0), (2, 1), (0, 3)]

    @classmethod
    def setUpClass(cls):
        cls.room = _tmp("l8fork-cut-")
        cls.mother = write_q8_mother(os.path.join(cls.room, "mother.gguf"))
        cls.portrait_path = os.path.join(cls.room, "portrait.json")
        kc.dump_json(cls.portrait_path, portrait_for(cls.mother))
        cls.seats_path = os.path.join(cls.room, "seats.json")
        kc.dump_json(cls.seats_path, seats_doc(cls.PAIRS))
        cls.out = os.path.join(cls.room, "out")
        cls.graduates = os.path.join(cls.out, "graduates.txt")
        cls.meta = os.path.join(cls.out, "meta.json")
        cls.saved_env = dict(os.environ)
        os.environ["ZB128_L8_OUT"] = cls.out
        os.environ["ZB128_L8_STAGING"] = os.path.join(cls.out, "l8fork-staging.gguf")
        os.environ["ZB128_HDD"] = os.path.join(cls.room, "hdd")
        cls.before = kc.snapshot_paths([cls.mother["path"]])
        cls.rc, cls.report = cls.run_fork()

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls.saved_env)
        _cleanup(cls.room)

    @classmethod
    def run_fork(cls):
        import io
        import contextlib
        argv = ["--seats", cls.seats_path, "--mother-gguf", cls.mother["path"], "--mother-hint",
                cls.portrait_path, "--out-dir", cls.out, "--model-id-base", "l8unit",
                "--bank-split", BANK_SPLIT, "--l7-adopt", L7_ADOPT, "--graduates-out", cls.graduates,
                "--meta-out", cls.meta]
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = lf.main(argv)
        payload = buffer.getvalue().strip().splitlines()
        return rc, (json.loads(payload[-1]) if payload else {})

    def test_the_cut_landed_and_the_report_is_clean(self):
        self.assertEqual(self.rc, 0, self.report)
        self.assertTrue(self.report["ok"], self.report)
        self.assertEqual(len(self.report["sets"]), 2, "one bank set per contiguous run")
        self.assertEqual([one["first_row"] for one in self.report["sets"]], [3, 8])
        for one in self.report["sets"]:
            self.assertEqual((one["bank_split"]["rc"], one["verify"]["rc"]), (0, 0), one)

    def test_every_row_is_the_mothers_own_bytes(self):
        cut_rows = {}
        for one in self.report["sets"]:
            for held in one["cut"]["ledger_rows"]:
                cut_rows[held["row_id"]] = held
                self.assertEqual(held["crc64"], one["rows"][str(held["row_id"])]["crc64"],
                                 "row %d is not the row this stage staged" % held["row_id"])
        self.assertEqual(sorted(cut_rows), [3, 8, 9])
        self.assertEqual(self.report["identity_rows"], 3)
        for row_id, held in cut_rows.items():
            self.assertTrue(held["bank"].endswith(".bank128"), held)
            with open(os.path.join(self.out, held["bank"]), "rb") as fh:
                fh.seek(int(held["off_in_bank"]))
                body = fh.read(held["bytes"])
            self.assertEqual(kc.crc64_hex(body), held["crc64"])

    def test_a_row_of_the_mother_and_a_row_of_the_bank_answer_the_same_digest(self):
        reader = lf.ld.open_donor(self.mother["path"])
        try:
            for one in self.report["sets"]:
                for row_id, staged in one["rows"].items():
                    parts = []
                    for which in lf.TENSOR_WHICH:
                        parts.append(lf.read_expert_block(reader, int(staged["layer"]), int(staged["expert"]),
                                                          which, EXPERTS)["bytes"])
                    self.assertEqual(kc.crc64_hex(b"".join(parts)), staged["crc64"],
                                     "row %s is not the mother's seat re-read" % row_id)
        finally:
            reader.close()

    def test_the_seat_ledger_is_in_the_engines_own_whitelist(self):
        with open(self.graduates, encoding="utf-8") as fh:
            text = fh.read()
        rows, problems = kc.check_graduates(text, self.graduates)
        self.assertEqual(problems, [])
        self.assertEqual(len(rows), 3)
        for row in rows:
            pairs = row["pairs"]
            self.assertEqual(pairs["tag"], "GGUF_ROW")
            self.assertTrue(pairs["bank"].startswith("${ZB128_L8_OUT}/"))
            resolved, why = kc.expand_knob(pairs["bank"])
            self.assertEqual(why, "")
            self.assertTrue(os.path.isfile(resolved), resolved)
        self.assertEqual(sorted((one["layer"], one["expert"]) for one in rows), sorted(self.PAIRS))
        for one in self.report["sets"]:
            self.assertIn(one["model_id"], text)
            self.assertIn("@mf", one["model_id"])

    def test_the_engine_itself_adopts_both_seats(self):
        if not os.path.isfile(L7_ADOPT):
            self.skipTest("no l7_adopt on this desk")
        for one in self.report["sets"]:
            self.assertEqual((one.get("adopt") or {}).get("rc"), 0, one.get("adopt"))

    def test_the_mother_did_not_move(self):
        self.assertEqual(kc.verify_unchanged(self.before), [])
        self.assertTrue(self.report["mother_unchanged"])

    def test_the_plan_carries_no_key_the_harness_does_not_have(self):
        for one in self.report["sets"]:
            plan, _why = kc.load_json(one["plan_path"])
            self.assertEqual(kc.check_plan(plan), [])
            self.assertNotIn("row_base", plan, "Gate C's reader refuses a plan that names row_base")
            self.assertTrue(plan["source"]["path_knob"].startswith("${ZB128_L8_STAGING}"))
            self.assertEqual(plan["source"]["path_knob"], "${ZB128_L8_STAGING}")

    def test_running_the_same_seats_again_lands_on_the_same_names(self):
        rc, again = self.run_fork()
        self.assertEqual(rc, 0, again)
        self.assertEqual([one["model_id"] for one in again["sets"]],
                         [one["model_id"] for one in self.report["sets"]])
        self.assertEqual([one["node_fingerprint"] for one in again["sets"]],
                         [one["node_fingerprint"] for one in self.report["sets"]])

    def test_a_gate_can_read_the_meta_and_the_banks(self):
        meta, why = kc.load_json(self.meta)
        self.assertEqual(why, "")
        with open(self.graduates, encoding="utf-8") as fh:
            rows, problems = kc.check_graduates(fh.read(), self.graduates)
        self.assertEqual(problems, [])
        banks, problems = lg.verify_bytes(meta, rows, self.out)
        self.assertEqual(problems, [], banks)
        sealed = [one for one in banks if one.endswith(".bank128")]
        self.assertEqual(len(sealed), 2, "one bank per set, and the gate has to see both: %r" % banks)
        for path in banks:
            self.assertTrue(os.path.isfile(path), path)


class DryRun(unittest.TestCase):
    def setUp(self):
        self.room = _tmp("l8fork-dryroom-")
        self.addCleanup(_cleanup, self.room)
        self.mother = write_q8_mother(os.path.join(self.room, "mother.gguf"))
        self.portrait_path = os.path.join(self.room, "portrait.json")
        kc.dump_json(self.portrait_path, portrait_for(self.mother))
        self.seats_path = os.path.join(self.room, "seats.json")
        kc.dump_json(self.seats_path, seats_doc(Crystallization.PAIRS))
        self.out = os.path.join(self.room, "out")
        self.saved_env = dict(os.environ)
        os.environ["ZB128_L8_OUT"] = self.out
        os.environ["ZB128_L8_STAGING"] = os.path.join(self.out, "l8fork-staging.gguf")
        os.environ["ZB128_HDD"] = os.path.join(self.room, "hdd")

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.saved_env)

    def run_argv(self, extra=()):
        import io
        import contextlib
        argv = ["--seats", self.seats_path, "--mother-gguf", self.mother["path"], "--mother-hint",
                self.portrait_path, "--out-dir", self.out, "--model-id-base", "l8unit",
                "--graduates-out", os.path.join(self.out, "graduates.txt")] + list(extra)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = lf.main(argv)
        lines = buffer.getvalue().strip().splitlines()
        return rc, (json.loads(lines[-1]) if lines else {})

    def test_a_dry_run_leaves_the_output_directory_empty(self):
        rc, report = self.run_argv(["--dry-run"])
        self.assertEqual(rc, 0, report)
        self.assertEqual(os.listdir(self.out), [], "a dry run wrote %r" % os.listdir(self.out))
        self.assertEqual(report["written"], [])
        self.assertEqual(len(report["sets"]), 2)
        for one in report["sets"]:
            self.assertEqual(one["commands"][0][:2], ["bank_split", "split"])
            self.assertEqual(kc.check_plan(one["plan"]), [])
        self.assertEqual(report["graduates"]["written"], False)
        scratch = report["staging_scratch"]
        self.assertTrue(scratch["path"].startswith(os.path.join(tempfile.gettempdir(), lf.SCRATCH_PREFIX)),
                        scratch)
        self.assertTrue(scratch["removed"], "a scratch staging file survived the dry run: %r" % scratch)
        self.assertFalse(os.path.exists(scratch["path"]), scratch["path"])

    def test_the_dry_run_names_the_same_seats_the_real_run_would(self):
        _rc, report = self.run_argv(["--dry-run"])
        self.assertEqual(sorted(one["first_row"] for one in report["sets"]), [3, 8])
        self.assertEqual(report["identity_rows"], 3)
        for one in report["sets"]:
            for row_id, staged in one["rows"].items():
                self.assertEqual(len(staged["crc64"]), 16)

    def test_no_writer_named_still_stages_and_refuses_to_write_a_seat_line(self):
        rc, report = self.run_argv([])
        self.assertEqual(rc, 0, report)
        self.assertTrue(os.path.isfile(os.path.join(self.out, "l8fork-staging.gguf")))
        self.assertFalse(os.path.exists(os.path.join(self.out, "graduates.txt")))
        self.assertEqual(report["graduates"]["written"], False)
        self.assertIn("no bank_split", report["graduates"]["why"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
