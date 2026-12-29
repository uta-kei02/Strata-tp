"""The Step 8b-2 solver (tools/l8b2_distill.py): guards, the tap framing, and a delta that actually fits.

Nothing here asks a card for anything: the module's three guards are checked against a card they refuse, and the
solver runs on small synthetic blocks (32 wide, 16 FF, three matrices = 1536 channels) so a rank-2 fit finishes in
seconds.  The byte-level cases write the framing src/l8_tap_rules.hpp:197-228 describes and read it back through
the tool's own reader, and the plan case hands the document to the same whitelist the engine's writer is checked
against (l8_contract.check_plan).  No GPU, no real model, no writer needed.
"""
import argparse
import io
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import types
import unittest

# A unit test never asks a card: the guards are tested by refusal, and the solver by arithmetic.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l7_distill as ld  # noqa: E402  (require_knob: the tier's own knob rule, bank128.hpp:1093-1108)
import l8_contract as kc  # noqa: E402
import l8b2_distill as gb  # noqa: E402

DMODEL, DFF = 32, 16                      # gate/up [DMODEL, DFF], down [DFF, DMODEL]: the mother's own GGUF
                                        # axes (its 24:370 seat says [2560, 640] / [640, 2560]), so ffn adds no
                                        # transpose and a row is DMODEL wide like a recorded h_pre
CHANS = 2 * DFF * DMODEL + DMODEL * DFF  # 1536: gate's, then up's, then down's


def _tmp(prefix="l8b2-"):
    base = os.environ.get("STRATA_TEST_TMPDIR") or None
    if base:
        os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=base)


def _blocks(seed=7):
    import numpy as np
    rng = np.random.default_rng(seed)
    return {"gate": {"values": rng.standard_normal((DMODEL, DFF), dtype=np.float32) * 0.05},
            "up": {"values": rng.standard_normal((DMODEL, DFF), dtype=np.float32) * 0.05},
            "down": {"values": rng.standard_normal((DFF, DMODEL), dtype=np.float32) * 0.05}}


def _shapes(blocks):
    return dict((k, (int(v["values"].shape[0]), int(v["values"].shape[1]))) for k, v in blocks.items())


def write_tap(path, dim, records, cards=1, cap=2048, seats=((24, 370),)):
    """One tap file exactly as src/l8_tap.cpp:159 and :258-272 write it: 64 header bytes, then whole records."""
    import numpy as np
    head = bytearray(64)
    head[0:8] = b"L8TAP1\0\0"
    struct.pack_into("<IIIII", head, 8, 1, int(dim), int(cards), int(cap), len(seats))
    for k, (lay, exp) in enumerate(seats[:(64 - 28) // 4]):
        struct.pack_into("<HH", head, 28 + k * 4, int(lay), int(exp))
    body = b""
    for (layer, expert, token_pos, seq, h_pre, h_post) in records:
        rec = struct.pack("<IIII", int(layer), int(expert), int(token_pos), int(seq))
        rec += np.asarray(h_pre, dtype=np.float16).tobytes()
        rec += np.asarray(h_post, dtype=np.float16).tobytes()
        body += rec
    with open(path, "wb") as f:
        f.write(bytes(head))
        f.write(body)
    return path


class Guards(unittest.TestCase):
    SRC = io.open(os.path.join(gb.TOOLS_DIR, "l8b2_distill.py"), encoding="utf-8").read()

    def setUp(self):
        self.saved = os.environ.get("CUDA_VISIBLE_DEVICES")

    def tearDown(self):
        if self.saved is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = self.saved

    def test_parse_seat_takes_one_pair_and_refuses_everything_else(self):
        self.assertEqual(gb.parse_seat("24:370"), (24, 370))
        self.assertEqual(gb.parse_seat("0:0"), (0, 0))
        for bad in ("", "24", "24:", ":370", "a:b", "24:370x", "-1:3", "24:370,15:494", " 24:370", "24:0370"):
            with self.assertRaises(SystemExit, msg=bad):
                gb.parse_seat(bad)

    def test_the_cpu_path_skips_the_card_and_says_so(self):
        report = gb.gpu_guards("cpu")
        self.assertIn("skipped", report)
        self.assertEqual(report["fraction"], gb.MEM_FRACTION)
        self.assertEqual(report["peak_budget_mib"], gb.PEAK_BUDGET_MIB)

    def test_another_card_than_the_5070_is_refused(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-00000000-0000-0000-0000-000000000001"
        with self.assertRaises(SystemExit) as caught:
            gb.gpu_guards("cuda")
        self.assertIn("2080 Ti", str(caught.exception))

    def test_the_tool_fixes_the_visible_device_itself_when_nothing_was_said(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        real = gb.free_vram_mib
        gb.free_vram_mib = lambda uuid=gb.GPU_UUID: 4096
        try:
            report = gb.gpu_guards("cuda")
        finally:
            gb.free_vram_mib = real
        self.assertTrue(report.get("uuid_set_by_tool"))
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], gb.GPU_UUID)
        self.assertEqual(report["free_mib_before"], 4096)

    def test_a_card_without_the_floor_never_allocates(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = gb.GPU_UUID
        real = gb.free_vram_mib
        for answer, why in ((1535, "under the floor"), (None, "nvidia-smi silent")):
            gb.free_vram_mib = lambda uuid=gb.GPU_UUID, a=answer: a
            with self.assertRaises(SystemExit, msg=why):
                gb.gpu_guards("cuda")
        gb.free_vram_mib = real

    def test_ranks_above_the_fold_are_refused_before_anything_runs(self):
        for argv in (["--seat", "24:370", "--mother-gguf", "/nope", "--out-dir", "/tmp", "--rank", "9"],
                     ["--seat", "24:370", "--mother-gguf", "/nope", "--out-dir", "/tmp", "--rank", "0"],
                     ["--seat", "24:37", "--mother-gguf", "/nope", "--out-dir", "/tmp"]):
            with self.assertRaises(SystemExit, msg=str(argv)):
                gb.main(argv)
    def test_make_base_above_rank_1_is_refused_before_the_card_and_the_mother(self):
        # What the RTX 5070 measured (logs/tmp/s8b9_gpu/summary_before_early_refusal.json): a rank-4 and a rank-8
        # fit ran 3.09 s / 6.00 s on a real 24:370 seat and cost 639 MiB / 799 MiB, and only then did the
        # crystallization refuse them -- `bank_split.hpp:2475` bounds a delta bank's meta row by count x the diff's
        # row width (bank128.hpp:1726-1731), and `--make-base` cuts ONE identity row.  Refuse at the cut.
        sentinels = {}

        def refuse_read_seat(*a, **k):
            sentinels["read_seat"] = a
            raise AssertionError("read_seat ran: the rank cut did not happen first")

        def refuse_guards(*a, **k):
            sentinels["guards"] = a
            raise AssertionError("gpu_guards ran: the rank cut did not happen first")

        real_read, real_guards = gb.read_seat, gb.gpu_guards
        try:
            gb.read_seat, gb.gpu_guards = refuse_read_seat, refuse_guards
            for rank in ("2", "4", "8"):
                argv = ["--seat", "24:370", "--mother-gguf", "/nope", "--out-dir", "/tmp",
                        "--make-base", "--rank", rank, "--device", "cpu", "--dry-run"]
                with self.assertRaises(SystemExit, msg="rank " + rank) as caught:
                    gb.main(argv)
                why = str(caught.exception)
                self.assertIn("--make-base cuts one identity row", why, "rank " + rank)
                self.assertIn("bank_split.hpp:2475", why, "rank " + rank)
                self.assertIn("bank128.hpp:1726-1731", why, "rank " + rank)
                self.assertIn("--rank 1", why, "rank " + rank)   # the way out, said out loud
                self.assertIn("l8_fork.py", why, "rank " + rank)  # and how to get a bank that can hold rank N
                self.assertEqual(sentinels, {}, "the refusal must be the first thing main() does")
            # rank 1 is the shape that works, so it has to walk past the cut and on to the mother
            def stop_at_read_seat(*a, **k):
                sentinels["read_seat"] = True
                raise AssertionError("stopped at read_seat, as it should")

            gb.read_seat, gb.gpu_guards = stop_at_read_seat, real_guards
            sentinels.clear()
            with self.assertRaises(AssertionError) as past:
                gb.main(["--seat", "24:370", "--mother-gguf", "/nope", "--out-dir", "/tmp",
                         "--make-base", "--rank", "1", "--device", "cpu", "--dry-run"])
            self.assertIn("stopped at read_seat", str(past.exception))
            self.assertTrue(sentinels.get("read_seat"))
        finally:
            gb.read_seat, gb.gpu_guards = real_read, real_guards

    def test_the_rank_help_says_one_seat_is_rank_1(self):
        # a runner that passes --rank through from a template needs the ceiling in --help, not in a crash
        self.assertIn("--make-base one seat carries rank 1", self.SRC)


class MotherReadOnly(unittest.TestCase):
    def test_a_write_that_names_a_mother_leaf_is_refused_before_the_open(self):
        tmp = _tmp()
        leaf = os.path.join(tmp, "M-00001-of-00002.gguf")
        open(leaf, "wb").write(b"GGUF" + b"\0" * 64)
        mine = os.path.join(tmp, "hint.json")
        self.assertEqual(gb.refuse_mother_write(mine, [leaf], "a portrait"), os.path.abspath(mine))
        with self.assertRaises(SystemExit) as caught:
            gb.refuse_mother_write(leaf, [leaf], "a portrait")
        self.assertIn("read-only", str(caught.exception))
        # the incident itself: a hint path taken out of a command list, index 5 being --mother-gguf's value
        cmd = ["python3", "l8_fork.py", "--seats", "s.json", "--mother-gguf", leaf, "--mother-hint", mine]
        self.assertNotEqual(cmd[5], mine)
        with self.assertRaises(SystemExit):
            gb.refuse_mother_write(cmd[5], [leaf], "the mother's own portrait")
        self.assertTrue(os.path.isfile(leaf))          # refused means nothing was written
        del tmp


class Geometry(unittest.TestCase):
    def test_a_wide_row_packs_and_splits_back_in_the_tiers_order(self):
        import numpy as np
        blocks = _blocks()
        wide = gb.wide_pack(blocks)
        self.assertEqual(wide.size, CHANS)
        self.assertTrue(np.array_equal(wide[:DFF * DMODEL], blocks["gate"]["values"].reshape(-1)))
        parts = gb.wide_split(wide, _shapes(blocks))
        for which in ("gate", "up", "down"):
            self.assertEqual(parts[which].shape, blocks[which]["values"].shape)
            self.assertTrue(np.array_equal(parts[which], blocks[which]["values"]))

    def test_split_wide_refuses_a_width_that_is_not_the_model(self):
        import torch
        blocks = _blocks()
        with self.assertRaises(SystemExit):
            gb.split_wide(torch.zeros(CHANS + 1), _shapes(blocks))
        self.assertEqual(int(gb.split_wide(torch.ones(CHANS), _shapes(blocks))["down"].numel()), DMODEL * DFF)

    def test_a_teacher_delta_is_rank_orthonormal_directions(self):
        import numpy as np
        basis, coef = gb.teacher_delta(CHANS, 4, 11, 0.5)
        self.assertEqual(basis.shape, (4, CHANS))
        self.assertEqual(coef.shape, (4,))
        gram = basis @ basis.T
        self.assertTrue(np.allclose(gram, np.eye(4), atol=1e-4))
        self.assertTrue(np.isfinite(basis).all() and np.isfinite(coef).all())
        self.assertTrue(float(np.abs(coef).max()) > 0.0)

    def test_the_diff_writer_lays_payload_off_on_the_first_byte(self):
        import numpy as np
        tmp = _tmp()
        path = os.path.join(tmp, "d.safetensors")
        arr = np.arange(CHANS, dtype=np.float32)
        off, nbytes = gb.write_safetensors(path, "delta_wide", arr)
        with open(path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hlen).rstrip(b" "))
            self.assertEqual(header["delta_wide"]["dtype"], "F32")
            self.assertEqual(header["delta_wide"]["shape"], [1, CHANS])
            self.assertEqual(header["delta_wide"]["data_offsets"], [0, CHANS * 4])
            self.assertEqual(off, 8 + hlen)
            self.assertEqual(nbytes, CHANS * 4)
            f.seek(off)
            self.assertTrue(np.array_equal(np.frombuffer(f.read(CHANS * 4), dtype="<f4"), arr))
        del tmp

    def test_plain_types_dequantize_without_help(self):
        import numpy as np
        f32 = np.array([1.0, -2.5, 3.25], dtype=np.float32)
        self.assertTrue(np.array_equal(gb.dequant_flat(f32.tobytes(), "F32"), f32))
        f16 = np.array([1.0, -2.5, 0.5], dtype=np.float16)
        self.assertTrue(np.array_equal(gb.dequant_flat(f16.tobytes(), "F16").astype(np.float16), f16))
        bf = np.zeros(3, dtype=np.uint16)
        self.assertEqual(gb.dequant_flat(bf.tobytes(), "BF16").tolist(), [0.0, 0.0, 0.0])

    def test_a_missing_oracle_says_it_was_asked_and_why(self):
        import numpy as np
        tmp = _tmp()
        got = gb.oracle_check(os.path.join(tmp, "no-such-oracle"), "iq2_s", 4, b"\0" * 4, tmp)
        self.assertFalse(got["asked"])
        got = gb.oracle_check("", "iq2_s", 4, b"\0" * 4, tmp)
        self.assertFalse(got["asked"])
        del tmp


class TapFraming(unittest.TestCase):
    def test_a_written_tap_reads_back_row_for_row(self):
        import numpy as np
        tmp = _tmp()
        path = write_tap(os.path.join(tmp, "l8tap-dim32-card0.bin"), 32,
                         [(24, 370, 5, 0, np.ones(32, dtype=np.float16), np.full(32, 2.0, dtype=np.float16)),
                          (24, 370, 6, 1, np.full(32, 3.0, dtype=np.float16), np.full(32, 4.0, dtype=np.float16)),
                          (0, 0, 7, 0, np.zeros(32, dtype=np.float16), np.zeros(32, dtype=np.float16))])
        files, report = gb.read_tap(path, 24, 370, 32)
        self.assertEqual(report["records_total"], 3)
        self.assertEqual(report["seat_records_total"], 2)          # the layer 0 rows are another seat's
        self.assertEqual(report["dim"], 32)
        self.assertEqual(sorted(files[os.path.basename(path)]), [5, 6])
        pre, post = files[os.path.basename(path)][6]
        self.assertTrue(np.allclose(pre, 3.0) and np.allclose(post, 4.0))
        del tmp

    def test_a_foreign_header_and_a_wrong_width_are_refused(self):
        tmp = _tmp()
        leaf = os.path.join(tmp, "l8tap-dim32-card0.bin")
        write_tap(leaf, 32, [(24, 370, 5, 0, [1.0] * 32, [1.0] * 32)])
        raw = bytearray(open(leaf, "rb").read())
        raw[0:6] = b"XXXXXX"
        with open(leaf, "wb") as f:
            f.write(bytes(raw))
        with self.assertRaises(SystemExit):
            gb.read_tap(leaf, 24, 370, 32)
        write_tap(leaf, 16, [(24, 370, 5, 0, [1.0] * 16, [1.0] * 16)])
        with self.assertRaises(SystemExit):
            gb.read_tap(leaf, 24, 370, 32)     # 16 wide against a 32 wide seat

    def test_a_header_shorter_than_64_bytes_is_refused(self):
        tmp = _tmp()
        leaf = os.path.join(tmp, "l8tap-dim32-card0.bin")
        with open(leaf, "wb") as f:
            f.write(b"L8TAP1\0\0" + b"\0" * 20)
        with self.assertRaises(SystemExit):
            gb.read_tap(leaf, 24, 370, 32)

    def test_a_partial_record_is_reported_not_silently_dropped(self):
        import numpy as np
        tmp = _tmp()
        leaf = os.path.join(tmp, "l8tap-dim32-card0.bin")
        write_tap(leaf, 32, [(24, 370, 5, 0, [1.0] * 32, [1.0] * 32)])
        with open(leaf, "ab") as f:
            f.write(b"\0" * 7)
        files, report = gb.read_tap(leaf, 24, 370, 32)
        self.assertEqual(len(files[os.path.basename(leaf)]), 1)
        self.assertTrue(report["truncated"])
        del tmp

    def test_two_cards_partials_add_and_h_pre_is_checked(self):
        import numpy as np
        tmp = _tmp()
        write_tap(os.path.join(tmp, "l8tap-dim32-card0.bin"), 32,
                  [(24, 370, 5, 0, np.ones(32, dtype=np.float16), np.full(32, 1.0, dtype=np.float16))])
        write_tap(os.path.join(tmp, "l8tap-dim32-card1.bin"), 32,
                  [(24, 370, 5, 0, np.ones(32, dtype=np.float16), np.full(32, 2.0, dtype=np.float16))])
        x, y, report = gb.load_tap_pairs(tmp, "", 24, 370, 32, 64)
        self.assertEqual(report["pre_cards"], ["l8tap-dim32-card0.bin", "l8tap-dim32-card1.bin"])
        self.assertEqual(report["rows_used"], 1)
        self.assertTrue(np.allclose(x[0], 1.0))
        self.assertTrue(np.allclose(y[0], 3.0))           # kernels.cu:901-907 adds the cards' partials
        self.assertEqual(report["problems"], [])

    def test_two_runs_of_different_record_counts_pair_on_their_common_tokens(self):
        """A 555-row boot against a 1,036-row boot (the desk run of 2026-12-28's `tap_before` / `tap_hinted`).

        The two runs route different token counts and `FNX_TAP_MAX_SAMPLES` caps each side on its own, so the join
        is the intersection of `token_pos`, never a positional zip: the rows only one side saw are dropped and named
        in the report, `--rows` then cuts the pair the solver fits, and nothing raises."""
        import numpy as np
        pre_dir, tgt_dir = os.path.join(_tmp(), "pre"), os.path.join(_tmp(), "tgt")
        os.makedirs(pre_dir)
        os.makedirs(tgt_dir)
        rng = np.random.default_rng(11)
        pre_h = {}
        pre_rows = []
        for i, tok in enumerate(range(5, 5 + 7)):
            row = rng.standard_normal(32).astype(np.float16)
            pre_h[tok] = row
            pre_rows.append((24, 370, tok, i, row, np.full(32, float(tok), dtype=np.float16)))
        tgt_rows = [(24, 370, tok, i, rng.standard_normal(32).astype(np.float16),
                     np.full(32, float(tok) * 2, dtype=np.float16)) for i, tok in enumerate(range(9, 9 + 12))]
        write_tap(os.path.join(pre_dir, "l8tap-dim32-card0.bin"), 32, pre_rows)
        write_tap(os.path.join(tgt_dir, "l8tap-dim32-card0.bin"), 32, tgt_rows)
        (pre, post), report = gb.tap_input(pre_dir, tgt_dir, 24, 370, 32, 64)
        self.assertEqual(report["rows_used"], 3)                   # tokens 9, 10 and 11 only
        self.assertEqual(int(pre.shape[0]), 3)
        self.assertEqual(report["problems"], [])
        self.assertGreaterEqual(report["tokens_dropped"], 4 + 9)
        self.assertEqual(pre.shape, (3, 32))
        for k, tok in enumerate((9, 10, 11)):
            self.assertTrue(np.allclose(pre[k], pre_h[tok].astype(np.float32)), "row %d is not token %d's h_pre" % (k, tok))
        self.assertTrue(np.allclose(post, np.array([18.0, 20.0, 22.0]).reshape(3, 1)))
        (cut_pre, cut_post), cut = gb.tap_input(pre_dir, tgt_dir, 24, 370, 32, 2)
        self.assertEqual(cut["rows_used"], 2, "--rows cuts the pair, it does not refuse a longer tap")
        self.assertEqual(int(cut_pre.shape[0]), 2)
        self.assertEqual(int(cut_post.shape[0]), 2)

    def test_the_pair_main_feeds_the_solver_is_two_arrays_of_the_same_height(self):
        """`pairs` goes straight into `distill()`, so an arity drift there loses every `--tap` run.

        The desk run of 2026-12-28 (run B of logs/tmp/s8b2b_gpu.sh) died before the first number with
        `ValueError: too many values to unpack (expected 2, got 3)`: `load_tap_pairs` answers rows, target rows and
        its report, and main unpacked two.  `tap_input` pairs them once, and this is the shape the solver eats."""
        import numpy as np
        tmp = _tmp()
        write_tap(os.path.join(tmp, "l8tap-dim32-card0.bin"), 32,
                  [(24, 370, 5, 0, np.ones(32, dtype=np.float16), np.ones(32, dtype=np.float16)),
                   (24, 370, 6, 1, np.full(32, 2.0, dtype=np.float16), np.full(32, 3.0, dtype=np.float16))])
        pairs, report = gb.tap_input(tmp, "", 24, 370, 32, 64)
        self.assertEqual(len(pairs), 2)
        pre, post = pairs
        self.assertEqual(pre.shape, post.shape)
        self.assertEqual(int(pre.shape[0]), report["rows_used"])
        self.assertEqual(int(pre.shape[1]), 32)
        self.assertTrue(np.allclose(pre[0], 1.0))
        self.assertTrue(np.allclose(post[0], 1.0))
        del tmp

    def test_a_token_one_card_missed_is_dropped_rather_than_half_summed(self):
        import numpy as np
        tmp = _tmp()
        write_tap(os.path.join(tmp, "l8tap-dim32-card0.bin"), 32,
                  [(24, 370, 5, 0, np.ones(32, dtype=np.float16), np.ones(32, dtype=np.float16)),
                   (24, 370, 6, 1, np.ones(32, dtype=np.float16), np.ones(32, dtype=np.float16))])
        write_tap(os.path.join(tmp, "l8tap-dim32-card1.bin"), 32,
                  [(24, 370, 5, 0, np.ones(32, dtype=np.float16), np.full(32, 2.0, dtype=np.float16))])
        x, y, report = gb.load_tap_pairs(tmp, "", 24, 370, 32, 64)
        self.assertEqual(report["rows_used"], 1)
        self.assertTrue(np.allclose(y[0], 3.0))
        self.assertGreaterEqual(report["tokens_dropped"], 1)

    def test_a_seat_that_never_fired_is_a_refusal_not_an_empty_fit(self):
        import numpy as np
        tmp = _tmp()
        write_tap(os.path.join(tmp, "l8tap-dim32-card0.bin"), 32,
                  [(0, 0, 5, 0, np.ones(32, dtype=np.float16), np.ones(32, dtype=np.float16))])
        with self.assertRaises(SystemExit) as caught:
            gb.load_tap_pairs(tmp, "", 24, 370, 32, 64)
        self.assertIn("never fired", str(caught.exception))
        with self.assertRaises(SystemExit):
            gb.load_tap_pairs(os.path.join(tmp, "nothing-here"), "", 24, 370, 32, 64)

    def test_pre_and_target_come_from_different_files_when_asked(self):
        import numpy as np
        tmp = _tmp()
        pre_dir, tgt_dir = os.path.join(tmp, "pre"), os.path.join(tmp, "tgt")
        os.makedirs(pre_dir)
        os.makedirs(tgt_dir)
        write_tap(os.path.join(pre_dir, "l8tap-dim32-card0.bin"), 32,
                  [(24, 370, 5, 0, np.ones(32, dtype=np.float16), np.ones(32, dtype=np.float16))])
        write_tap(os.path.join(tgt_dir, "l8tap-dim32-card0.bin"), 32,
                  [(24, 370, 5, 0, np.zeros(32, dtype=np.float16), np.full(32, 9.0, dtype=np.float16))])
        x, y, report = gb.load_tap_pairs(pre_dir, tgt_dir, 24, 370, 32, 64)
        self.assertTrue(np.allclose(x[0], 1.0))
        self.assertTrue(np.allclose(y[0], 9.0))           # the hint run's answer, not the hint-less one's
        self.assertEqual(report["pre_cards"], ["l8tap-dim32-card0.bin"])
        del tmp

    def test_a_directory_a_glob_and_a_leaf_all_find_the_same_file(self):
        import numpy as np
        tmp = _tmp()
        leaf = write_tap(os.path.join(tmp, "l8tap-dim32-card0.bin"), 32,
                         [(24, 370, 5, 0, np.ones(32, dtype=np.float16), np.ones(32, dtype=np.float16))])
        self.assertEqual(gb.tap_files_for(leaf), [leaf])
        self.assertEqual(gb.tap_files_for(tmp), [leaf])
        self.assertEqual(gb.tap_files_for(os.path.join(tmp, "*.bin")), [leaf])
        self.assertEqual(gb.tap_files_for(os.path.join(tmp, "nope*.bin")), [])
        self.assertEqual(gb.tap_files_for(""), [])
        del tmp


class Solver(unittest.TestCase):
    def test_the_rank_r_fit_removes_the_displacement_it_cannot_see(self):
        import numpy as np
        import torch
        blocks = _blocks()
        out = gb.distill(torch, (0, 0), blocks, CHANS, 16, 2, 20261228, False, 8, 7, 2)
        self.assertEqual(out["device"], "cpu")
        self.assertEqual(out["dw"].shape, (1, CHANS))
        self.assertGreater(out["before_mse"], 0.0)
        self.assertLess(out["after_mse"], out["before_mse"] * 0.5,
                        "a rank-2 fit must take off half of a rank-2 teacher's error, curve=%r" % (out["curve"],))
        self.assertGreater(out["removed_pct"], 50.0)
        self.assertTrue(np.isfinite(out["after_mse"]))
        self.assertEqual(len(out["coef"]), 2)
        self.assertGreater(float(np.abs(np.asarray(out["coef"])).max()), 0.0)
        self.assertGreater(out["worst_abs_over_weights"], 0.0)
        self.assertEqual(out["curve"][0][1], out["before_mse"])
        self.assertLessEqual(out["curve"][-1][1], out["after_mse"] * 1.000001 + 1e-12)

    def test_alpha_zero_is_the_identity_8b1_crystallized(self):
        import torch
        out = gb.distill(torch, (0, 0), _blocks(), CHANS, 16, 2, 20261228, True, 8, 7, 2)
        self.assertEqual(out["after_mse"], out["before_mse"])
        self.assertEqual(out["coef"], [0.0, 0.0])
        self.assertFalse(bool((out["dw"] != 0).any()))
        self.assertEqual(out["note"], "--alpha-zero-only")

    def test_ffn_meets_the_row_on_the_tensors_own_input_axis(self):
        """The axis, not the algebra: a tap row is n_model wide and gate's dim0 is n_model.

        A transpose here is invisible to a fixture that generates its own target, so it is pinned against the
        way the tier's GEMM reads the same bytes: x (B, dim0) against the matrix as stored, answering dim1 wide
        (l2_pf.cu:2735 moe_gate_up_mma -> :2740 moe_down_mma).  The desk run of 2026-12-28 multiplied the
        transpose and died on "mm: mat1 and mat2 shapes cannot be multiplied (48x2560 and 640x2560)".
        """
        import numpy as np
        import torch
        blocks = _blocks()
        gate, up, down = (blocks[k]["values"] for k in ("gate", "up", "down"))
        self.assertEqual(gate.shape, (DMODEL, DFF))            # stored the way GGUF names it
        self.assertEqual(down.shape, (DFF, DMODEL))
        x = np.random.default_rng(3).standard_normal((5, DMODEL), dtype=np.float32)
        got = gb.ffn(torch.as_tensor(x), {k: torch.as_tensor(v["values"]) for k, v in blocks.items()}).numpy()
        want = (torch.nn.functional.silu(torch.as_tensor(x @ gate)) * torch.as_tensor(x @ up)).numpy() @ down
        self.assertEqual(got.shape, (5, DMODEL))               # the width h_post is recorded at
        self.assertTrue(np.allclose(got, want, rtol=1e-5, atol=1e-6))

    def test_recorded_rows_are_fit_the_same_way_as_synthetic_ones(self):
        import numpy as np
        import torch
        blocks = _blocks()
        rng = np.random.default_rng(5)
        x = rng.standard_normal((12, DMODEL), dtype=np.float32)
        wide = torch.zeros(CHANS)
        tb, tc = gb.teacher_delta(CHANS, 2, 3, 0.4)
        wide = torch.as_tensor((tc[:, None] * tb).sum(axis=0), dtype=torch.float32)
        y = gb.ffn(torch.as_tensor(x), {k: torch.as_tensor(v["values"]) for k, v in blocks.items()},
                   gb.split_wide(wide, _shapes(blocks))).detach().numpy()
        out = gb.distill(torch, (0, 0), blocks, CHANS, 12, 2, 20261228, False, 8, 7, 2, pairs=(x, y))
        self.assertIn("tap", out["source"])
        self.assertEqual(out["rows"], 12)
        self.assertLess(out["after_mse"], out["before_mse"])
        self.assertEqual(out["oracle_mse"], None)

    def test_the_writers_own_tap_file_feeds_the_solver(self):
        import numpy as np
        import torch
        blocks = _blocks()
        tmp = _tmp()
        rng = np.random.default_rng(9)
        x = rng.standard_normal((6, DMODEL), dtype=np.float32)
        y = rng.standard_normal((6, DMODEL), dtype=np.float32)
        write_tap(os.path.join(tmp, "l8tap-dim32-card0.bin"), DMODEL,
                  [(24, 370, tok, k, x[k], y[k]) for k, tok in enumerate((0, 1, 2, 5, 9, 11))])
        px, py, report = gb.load_tap_pairs(tmp, "", 24, 370, DMODEL, 64)
        pairs = (px, py)
        self.assertEqual(report["rows_used"], 6)
        out = gb.distill(torch, (24, 370), blocks, CHANS, 6, 2, 20261228, False, 8, 7, 1, pairs=pairs)
        self.assertEqual(out["rows"], 6)
        self.assertLess(out["after_mse"], out["before_mse"])
        del tmp


class PlanAndBank(unittest.TestCase):
    def test_a_delta_plan_is_the_vocabulary_the_writers_whitelist_has(self):
        tmp = _tmp()
        args = types.SimpleNamespace(family="qwen", out_knob="${L8B2_OUT}", diff_knob="${L8B2_DIFF}",
                                     hdd_knob="${ZB128_HDD}", asset_prefix="l8b2")
        os.environ["L8B2_OUT"] = tmp
        os.environ["ZB128_HDD"] = tmp
        base = {"path_knob": "${L8B2_OUT}", "idx_knob": "${L8B2_OUT}/base-0000.bank128.idx", "payload_off": 480,
                "row_bytes": 6528, "first_row": 948, "count": 1, "dtype": "iq2_s"}
        plan = gb.delta_plan("l8b2-l24-e370-r4", tmp, args, base, "${L8B2_DIFF}", 40, CHANS, 4, "iq2_s",
                             os.path.join(tmp, "l8b2.manifest"), "a rank-4 delta")
        self.assertEqual(kc.check_plan(plan), [])
        self.assertEqual(plan["format_tag"], "LOWRANK_DELTA")
        self.assertEqual(plan["diff"]["elems_per_row"], CHANS)
        self.assertEqual(plan["base"]["first_row"], 948)
        bad = dict(plan)
        bad["family"] = "not-a-family"
        self.assertTrue(kc.check_plan(bad))
        del os.environ["L8B2_OUT"], os.environ["ZB128_HDD"], tmp

    def test_a_delta_bank_reads_back_its_coefficients_and_shared_basis(self):
        import numpy as np
        tmp = _tmp()
        rank, chans = 2, 64
        coef = np.array([0.25, -0.5], dtype="<f4")
        basis = np.arange(rank * chans, dtype=np.float32).reshape(rank, chans) / 100.0
        meta_row = int(1e9) + 0
        bank = os.path.join(tmp, "d.bank128")
        with open(bank, "wb") as f:
            f.write(coef.tobytes())
            f.write(basis.astype("<f4").tobytes())
        idx = {"magic": "FNBX", "bank_bytes": 134217728, "rows": [
            {"row_id": 948, "off_in_bank": 0, "bytes": rank * 4, "dtype": "f32", "quant": "f32",
             "crc64": kc.crc64_hex(coef.tobytes())},
            {"row_id": meta_row, "off_in_bank": rank * 4, "bytes": rank * chans * 4, "dtype": "f32", "quant": "f32",
             "crc64": kc.crc64_hex(basis.astype("<f4").tobytes())}]}
        idx_path = os.path.join(tmp, "d.bank128.idx")
        kc.dump_json(idx_path, idx)
        back = gb.read_delta_bank(idx_path, bank, rank, chans)
        self.assertEqual(back["row_id"], 948)
        self.assertEqual(back["meta_row_id"], meta_row)
        self.assertEqual(back["crc_problems"], [])
        self.assertTrue(np.allclose(back["restored"], (coef.astype(np.float32)[:, None] * basis).sum(axis=0)))
        # a row whose bytes moved is caught by the .idx's own crc64
        with open(bank, "r+b") as f:
            f.seek(0)
            f.write(b"\x00\x00\x00\x00")
        self.assertTrue(gb.read_delta_bank(idx_path, bank, rank, chans)["crc_problems"])
        del tmp


class SubByteWalk(unittest.TestCase):
    """Strata's own 1-bit and 2-bit types -- ggml 41 / 42 -- which this box's `gguf` package has never heard of.

    The Phase A desk run of 2026-12-29 lost seat 8:370 to exactly this: nine of the mother's 144 expert tensors are
    Q2_0 (every one of them a `ffn_down_exps.weight`, at blk.1 / 8 / 10 / 12 / 13 / 20 / 21 / 30 / 36), and
    `getattr(GGMLQuantizationType, "Q2_0")` answered AttributeError inside `dequant_flat`."""

    def test_one_block_walks_the_bits_the_engine_walks(self):
        import numpy as np
        one = np.float16(1.0).tobytes()                       # fp16 0x3c00, little endian: d = 1.0
        q2 = gb.sub2_flat(np, one + bytes([0b11100100] * 16), "Q2_0")
        self.assertEqual(q2.size, 64, "a Q2_0 block is 18 bytes and 64 values (ggml-common.h:183-192)")
        self.assertEqual(q2[:4].tolist(), [-1.0, 0.0, 1.0, 2.0],
                         "dequantize_row_q2_0 (ggml-quants.c:439-455) takes 2 bits at a time, low bits first, and "
                         "answers (code - 1) * d")
        self.assertTrue(np.allclose(q2, np.tile(np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float32), 16)))
        q1 = gb.sub2_flat(np, one + bytes([0b00000101] * 16), "Q1_0")
        self.assertEqual(q1.size, 128, "a Q1_0 block is 18 bytes and 128 values")
        self.assertEqual(q1[:8].tolist(), [1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
                         "dequantize_row_q1_0 answers one bit per value: bit set is d, clear is -d")
        half = np.float16(0.5).tobytes()
        self.assertTrue(np.allclose(gb.sub2_flat(np, half + bytes([0b11100100] * 16), "Q2_0"), q2 * 0.5),
                        "the fp16 at the head of the block is the scale, and nothing else moves")

    def test_an_independent_bit_walk_and_every_chunk_size_agree(self):
        """The walk is one loop over one block; the chunking is a memory shape, not a different answer.

        It chunks because the desk of 2026-12-29 watched a whole row through one broadcast temporary stall for
        minutes under the live engine's reclaim pressure (/proc/vmstat compact_stall 107,899) where the same walk
        over 4096 blocks answers in 0.15 s."""
        import numpy as np
        rng = np.random.default_rng(11)
        raw = b"".join(np.float16(float(v)).tobytes() + bytes(rng.integers(0, 256, 16, dtype=np.uint8))
                       for v in (0.5, -0.25, 3.0, 0.0))

        def plain_walk(raw, name):
            qk, per = (64, 4) if name == "Q2_0" else (128, 8)
            out = []
            for off in range(0, len(raw), 18):
                blk = raw[off:off + 18]
                d = float(np.frombuffer(blk[0:2], dtype=np.float16).astype(np.float32)[0])
                for j in range(qk):
                    byte = blk[2 + j // per]
                    if name == "Q2_0":
                        out.append((((byte >> ((j % 4) * 2)) & 3) - 1) * d)
                    else:
                        out.append(d if (byte >> (j % 8)) & 1 else -d)
            return out

        for name in ("Q2_0", "Q1_0"):
            for chunk in (1, 2, 3, 4096):
                mine = gb.sub2_flat(np, raw, name, chunk=chunk).tolist()
                self.assertEqual(mine, plain_walk(raw, name), "%s walked differently at chunk %d" % (name, chunk))
        with self.assertRaises(SystemExit):
            gb.sub2_flat(np, b"\0" * 17, "Q2_0")             # a row is a whole number of blocks

    def test_a_type_nobody_can_name_is_refused_rather_than_guessed(self):
        with self.assertRaises(SystemExit) as caught:
            gb.dequant_flat(b"\0" * 18, "not_a_quant_type")
        self.assertIn("stops here", str(caught.exception),
                      "a guessed byte layout is how a bank full of noise gets crystallized")

    def test_every_expert_type_the_mother_carries_decodes_one_real_row(self):
        """48 layers x 3 matrices, read out of the header, and one real row per distinct type.

        Header census only (l7_hints.parse_shard promises "Payload bytes read: 0"), and the decode asks for one
        expert's own slice -- never a layer, never a whole tensor (the mother's own tensors run to gigabytes and the
        live 8010 is holding the page cache)."""
        import collections
        import l7_hints as lh
        import l8_fork as lf
        import l8b2_pilot as gp
        mother = os.environ.get("STRATA_MOTHER_GGUF") or gp.MOTHER_DEFAULT
        if not os.path.exists(mother):
            self.skipTest("the mother shard is not mounted: %s" % mother)
        paths = lf.resolve_mother_shards(mother)
        kv = (lh.parse_shard(paths[0]) or {}).get("kvs") or {}
        arch = str(kv.get("general.architecture") or "")
        nexp = int(kv.get("%s.expert_count" % arch) or 0)
        nlayers = int(kv.get("%s.block_count" % arch) or 0)
        self.assertTrue(nexp and nlayers, "the mother names no expert_count / block_count")
        seen, first = collections.Counter(), {}
        reader = lf.MotherSet(paths)
        try:
            for layer in range(nlayers):
                for which in lf.TENSOR_WHICH:
                    name = str(reader.type_of(lf.tensor_name(layer, which)))
                    seen[name] += 1
                    first.setdefault(name, (layer, which))
        finally:
            reader.close()
        self.assertEqual(sum(seen.values()), 3 * nlayers, "one gate / up / down per layer, and no other expert tensor")
        self.assertEqual(seen.get("Q2_0"), 9, "the nine `ffn_down_exps.weight` that broke the Phase A desk run "
                                              "(blk.1/8/10/12/13/20/21/30/36): %s" % dict(seen))
        self.assertEqual(sorted(seen), sorted(["IQ3_XXS", "IQ2_S", "IQ3_S", "IQ4_NL", "IQ4_XS", "Q2_0"]),
                         "a new quant in the mother is a new decoder, not a silent wrong answer: %s" % dict(seen))
        import numpy as np
        reader = lf.MotherSet(paths)
        tmp = _tmp("l8b2-types-")
        try:
            for name in sorted(first):
                layer, which = first[name]
                expert = 370 if name == "Q2_0" else 0          # the seat the desk run actually asked for
                got = lf.read_expert_block(reader, layer, expert, which, nexp)
                self.assertEqual(str(got["type"]), name)
                vals = gb.dequant_flat(got["bytes"], got["type"])
                self.assertEqual(vals.size, int(got["per_values"]), "%s answered the wrong value count" % name)
                self.assertTrue(np.isfinite(vals).all(), "%s decoded a NaN: the walk does not match the bytes" % name)
                self.assertTrue(float(np.abs(vals).max()) > 0.0, "%s decoded silence" % name)
                del vals
        finally:
            reader.close()
            os.rmdir(tmp)

    def test_the_ggml_the_engine_links_agrees_bit_for_bit(self):
        """The pinned oracle (logs/tmp/s8b2_deq_pin, built against the engine's own ggml) is the last word."""
        import l8_fork as lf
        import l8b2_pilot as gp
        oracle, mother = gb.DEQ_ORACLE, (os.environ.get("STRATA_MOTHER_GGUF") or gp.MOTHER_DEFAULT)
        if not os.path.isfile(oracle):
            self.skipTest("the pinned oracle is not built: %s" % oracle)
        if not os.path.exists(mother):
            self.skipTest("the mother shard is not mounted: %s" % mother)
        paths = lf.resolve_mother_shards(mother)
        import l7_hints as lh
        kv = (lh.parse_shard(paths[0]) or {}).get("kvs") or {}
        arch = str(kv.get("general.architecture") or "")
        nexp = int(kv.get("%s.expert_count" % arch) or 0)
        tmp = _tmp("l8b2-oracle-")
        reader = lf.MotherSet(paths)
        try:
            got = lf.read_expert_block(reader, 1, 370, "down", nexp)      # Q2_0, the type venv gguf cannot name
            self.assertEqual(str(got["type"]), "Q2_0")
            check = gb.oracle_check(oracle, got["type"], got["per_values"], got["bytes"], tmp)
            self.assertTrue(check["asked"], check.get("why"))
            self.assertTrue(check["ok"], "the engine's ggml and the python walk disagree: %s" % check.get("why"))
            self.assertEqual(check["worst_abs_diff"], 0.0)
            self.assertEqual(int(check["values"]), int(got["per_values"]))
        finally:
            reader.close()
            for leaf in os.listdir(tmp):
                os.unlink(os.path.join(tmp, leaf))
            os.rmdir(tmp)


class Bundle(unittest.TestCase):
    """N neighbours, one bank, rank up to `min(N, 8)`: what Step 8b-5 crystallizes when one seat cannot."""

    def test_a_seat_list_is_read_in_the_order_it_was_asked(self):
        self.assertEqual(gb.parse_seat_list("24:370"), [(24, 370)], "one seat stays one seat, exactly as before")
        self.assertEqual(gb.parse_seat_list(" 8:370 , 8:371 ,8:372"), [(8, 370), (8, 371), (8, 372)])
        self.assertEqual(gb.parse_seat_list("24:370,24:370"), [(24, 370)],
                         "one seat written twice would ask the encoder for a rank nobody meant to buy")
        for bad in ("", ",", "24", "a:b", "24:370;24:371", "-1:370"):
            with self.assertRaises(SystemExit, msg=bad):
                gb.parse_seat_list(bad)

    def test_a_two_row_diff_is_laid_out_row_by_row(self):
        import numpy as np
        tmp = _tmp()
        path = os.path.join(tmp, "two.safetensors")
        arr = np.arange(2 * CHANS, dtype=np.float32).reshape(2, CHANS)
        off, nbytes = gb.write_safetensors(path, "delta_wide", arr)
        with open(path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hlen).rstrip(b" "))
            self.assertEqual(header["delta_wide"]["shape"], [2, CHANS],
                             "the diff's own row count is what bounds the rank (bank_split.hpp:2475)")
            self.assertEqual(header["delta_wide"]["data_offsets"], [0, 2 * CHANS * 4])
            self.assertEqual(nbytes, 2 * CHANS * 4)
            f.seek(off)
            back = np.frombuffer(f.read(2 * CHANS * 4), dtype="<f4").reshape(2, CHANS)
            self.assertTrue(np.array_equal(back, arr), "row 1 must not start where row 0's bytes end by luck")
        # and one seat's diff still says [1, chans], which is what every earlier run wrote
        one_path = os.path.join(tmp, "one.safetensors")
        gb.write_safetensors(one_path, "delta_wide", np.arange(CHANS, dtype=np.float32))
        with open(one_path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            self.assertEqual(json.loads(f.read(hlen).rstrip(b" "))["delta_wide"]["shape"], [1, CHANS])
        del tmp

    def test_a_bank_of_two_rows_reads_back_two_different_rows(self):
        """One shared basis, one coefficient set per seat row -- and the old keys still name the first row.

        A fold that read the first row's coefficients for both seats would look exactly as healthy and teach one
        expert somebody else's difference."""
        import numpy as np
        tmp = _tmp()
        rank, chans = 2, 64
        basis = np.arange(rank * chans, dtype=np.float32).reshape(rank, chans) / 100.0
        coefs = [np.array([0.25, -0.5], dtype="<f4"), np.array([-1.5, 2.0], dtype="<f4")]
        meta_row = int(1e9)
        bank, rows = os.path.join(tmp, "two.bank128"), []
        with open(bank, "wb") as f:
            off = 0
            for coef in coefs:
                f.write(coef.tobytes())
                rows.append({"row_id": 948 + len(rows), "off_in_bank": off, "bytes": rank * 4, "dtype": "f32",
                             "quant": "f32", "crc64": kc.crc64_hex(coef.tobytes())})
                off += rank * 4
            f.write(basis.astype("<f4").tobytes())
            rows.append({"row_id": meta_row, "off_in_bank": off, "bytes": rank * chans * 4, "dtype": "f32",
                         "quant": "f32", "crc64": kc.crc64_hex(basis.astype("<f4").tobytes())})
        idx_path = os.path.join(tmp, "two.bank128.idx")
        kc.dump_json(idx_path, {"magic": "FNBX", "bank_bytes": 134217728, "rows": rows})
        back = gb.read_delta_bank(idx_path, bank, rank, chans)
        self.assertEqual([int(one["row_id"]) for one in back["per_row"]], [948, 949])
        self.assertEqual(back["crc_problems"], [])
        for index, coef in enumerate(coefs):
            want = (coef[:, None] * basis).sum(axis=0)
            self.assertTrue(np.allclose(back["per_row"][index]["restored"], want),
                            "row %d folded the wrong coefficients" % index)
        self.assertFalse(np.allclose(back["per_row"][0]["restored"], back["per_row"][1]["restored"]))
        self.assertEqual(back["row_id"], 948, "the pre-8b-5 keys keep naming the first payload row")
        self.assertTrue(np.allclose(back["restored"], back["per_row"][0]["restored"]))
        del tmp

    def _mother(self):
        import l8b2_pilot as gp
        mother = os.environ.get("STRATA_MOTHER_GGUF") or gp.MOTHER_DEFAULT
        if not os.path.exists(mother):
            self.skipTest("the mother shard is not mounted: %s" % mother)
        return mother

    def _main(self, argv):
        import contextlib
        stream, old = io.StringIO(), sys.stdout
        try:
            sys.stdout = stream
            rc = gb.main(argv)
        finally:
            sys.stdout = old
        return rc, stream.getvalue()

    def test_scattered_seats_are_refused_before_the_card_and_the_fork(self):
        """`24:370,40:449` are four good seats and one bank cannot hold them: l8_fork.py:218-241."""
        tmp = _tmp()
        argv = ["--seat", "24:370,40:449", "--mother-gguf", self._mother(), "--rank", "4", "--make-base",
                "--device", "cpu", "--out-dir", tmp, "--dry-run"]
        with self.assertRaises(SystemExit) as caught:
            self._main(argv)
        why = str(caught.exception)
        self.assertIn("l8_fork.py:218-241", why)
        self.assertIn("24:370,24:371,24:372,24:373", why, "the refusal has to name a shape that would work")
        self.assertIn("--rank 1", why)
        self.assertEqual(os.listdir(tmp), [], "a refusal writes nothing")
        del tmp

    def test_rank_above_the_seat_count_is_refused_before_the_card(self):
        tmp = _tmp()
        argv = ["--seat", "8:370,8:371", "--mother-gguf", self._mother(), "--rank", "4", "--make-base",
                "--device", "cpu", "--out-dir", tmp, "--dry-run"]
        with self.assertRaises(SystemExit) as caught:
            self._main(argv)
        why = str(caught.exception)
        self.assertIn("rank 4 over 2 seat row(s)", why)
        self.assertIn("bank_split.hpp:2475", why)
        self.assertIn("DA_RANK_MAX", why, "the fold's own ceiling is the other half of the answer")
        self.assertEqual(os.listdir(tmp), [])
        del tmp

    def test_a_bundle_of_four_neighbours_prices_itself_without_touching_a_card(self):
        # Layer 24, not 8: a bundle also needs a base the fork can *cut*, and blk.8's `ffn_down_exps` is `Q2_0`
        # (64 values, not 32) -- the refusal the two tests below hold.
        tmp = _tmp()
        argv = ["--seat", "24:370,24:371,24:372,24:373", "--mother-gguf", self._mother(), "--rank", "4", "--make-base",
                "--device", "cpu", "--out-dir", tmp, "--json-out", os.path.join(tmp, "plan.json"), "--dry-run"]
        rc, text = self._main(argv)
        self.assertEqual(rc, 0, text)
        doc = json.loads(text)
        self.assertEqual(doc["stage"], "8b-2.distill.bundle")
        self.assertEqual(doc["rank"], 4)
        self.assertEqual([one["row"] for one in doc["seats"]],
                         [gb.kc.row_of(24, expert, doc["mother"]["experts"]) for expert in (370, 371, 372, 373)])
        self.assertEqual(doc["would"]["rows_of_one_bank"], 4)
        self.assertEqual(doc["would"]["diff_rows"], [4, doc["mother"]["chans"]])
        self.assertEqual(doc["mother_ro"], [], "a dry run read the header and left the mother alone")
        self.assertIn("FNX_PF_DELTA_FOLD_MIB", json.dumps(doc["bundle"]), "rank 4 needs the tier budget opened")
        self.assertEqual(doc["fork_block_rule"]["ok"], True, "the plan carries the rule it checked")
        self.assertEqual(os.listdir(tmp), [], "the plan printed; nothing was cut")
        del tmp

    def test_a_q2_0_bundle_is_refused_before_the_fit_it_would_have_won(self):
        """Four neighbours of one layer, one legal run, rank legal -- and still no bank: the layer has no cuttable base.

        Measured on the 5070 (2026-12-29, logs/tmp/s8b10_bundle8*): `8:370..373` fitted -64.35% .. -66.45% and died at
        `l8_fork.py:418` ninety seconds later.  The refusal costs one header parse, so it comes first."""
        tmp = _tmp()
        argv = ["--seat", "8:370,8:371,8:372,8:373", "--mother-gguf", self._mother(), "--rank", "4", "--make-base",
                "--device", "cpu", "--out-dir", tmp, "--dry-run"]
        with self.assertRaises(SystemExit) as caught:
            self._main(argv)
        why = str(caught.exception)
        self.assertIn("cannot be crystallized at all", why)
        self.assertIn("Q2_0", why, "the quantization is the fact")
        self.assertIn("64 values in one block, not 32", why, "and the block width is why it matters")
        self.assertIn("expert_fill.hpp:156", why)
        self.assertIn("l8_fork.py:418", why)
        self.assertIn("24:370,24:371,24:372,24:373", why, "the shape that would have worked")
        self.assertEqual(os.listdir(tmp), [], "a refusal writes nothing")
        del tmp

    def test_one_seat_on_a_q2_0_layer_is_refused_before_the_card(self):
        """Rank 1 is no way out of it: `--make-base` still cuts a row, and layer 8 has no row the tier can slice."""
        sentinels = []

        def refuse(*args, **kw):
            sentinels.append("walked past the block rule")
            raise AssertionError("read_seat / gpu_guards ran: the block rule did not happen first")

        real_read, real_guards = gb.read_seat, gb.gpu_guards
        try:
            gb.read_seat, gb.gpu_guards = refuse, refuse
            with self.assertRaises(SystemExit) as caught:
                gb.main(["--seat", "8:370", "--mother-gguf", self._mother(), "--out-dir", "/tmp",
                         "--make-base", "--rank", "1", "--device", "cpu", "--dry-run"])
            why = str(caught.exception)
            self.assertIn("8:370 cannot be crystallized at all", why)
            self.assertIn("Q2_0", why)
            self.assertEqual(sentinels, [], "the refusal is the first thing the solver does")
        finally:
            gb.read_seat, gb.gpu_guards = real_read, real_guards
        self.assertIsNone(gb.cut_rules_or_none("/nope", [(8, 370)]),
                          "a mother this call cannot read answers nothing: the fork gives the verdict there instead")


class ForkBlockRule(unittest.TestCase):
    """The slice rule the identity base lives by, answered for every one of the mother's 48 layers.

    `l8_fork.py:418` refuses a cut unless `ffn_down_exps` arrives in 32-value blocks, and nine of this mother's layers
    carry `Q2_0` (`QK2_0 = 64`, engine/third_party/strata-ggml/ggml/src/ggml-common.h:187-192).  The probe has to name
    the three matrices the way the mother's tensor-info array spells them -- `blk.8.ffn_down_exps.weight`, with the
    `ffn_` prefix (`l8_fork.py:243`) -- because a table without it matches no matrix at all and then reports *every*
    layer as uncutable.  That wrong direction is what this test pins."""

    def _mother(self):
        import l8b2_pilot as gp
        mother = os.environ.get("STRATA_MOTHER_GGUF") or gp.MOTHER_DEFAULT
        if not os.path.exists(mother):
            self.skipTest("the mother shard is not mounted: %s" % mother)
        return mother

    def test_the_rule_answers_all_48_layers_and_names_exactly_the_nine_q2_0_ones(self):
        mother = self._mother()
        geom = gb.mother_geometry(mother)
        ff = int(geom["ff"])
        import l7_hints as lh
        import l8_fork as lf
        kv = (lh.parse_shard(lf.resolve_mother_shards(mother)[0]) or {}).get("kvs") or {}
        nlayers = int(kv.get("%s.block_count" % geom["arch"]) or 0)
        self.assertTrue(nlayers, "the mother names no block_count")
        uncutable = []
        for layer in range(nlayers):
            rule = gb.expert_matrix_types(mother, layer)
            self.assertEqual(sorted(rule["types"]), sorted(gb.FFN_WHICH),
                             "layer %d: the header's own matrix names, prefix and all" % layer)
            self.assertEqual(rule["ff_width"], ff, "layer %d read a different FF width than the mother's KV" % layer)
            for which in gb.FFN_WHICH:
                self.assertIsNotNone(rule["types"][which]["values_per_block"],
                                     "layer %d's %s has no block size in the table the tool decodes with"
                                     % (layer, which))
            if not rule["cut_ok"]:
                uncutable.append(int(layer))
                self.assertIn("expert_fill.hpp:156", rule["why"], "layer %d" % layer)
        self.assertEqual(uncutable, [1, 8, 10, 12, 13, 20, 21, 30, 36],
                         "the uncutable layers are exactly the nine whose ffn_down_exps is Q2_0")

    def test_layer_8_says_the_type_the_width_and_the_shape_that_works(self):
        mother = self._mother()
        eight, twentyfour = gb.expert_matrix_types(mother, 8), gb.expert_matrix_types(mother, 24)
        self.assertEqual((eight["types"]["ffn_down_exps"]["type"], eight["types"]["ffn_down_exps"]["values_per_block"]),
                         ("Q2_0", 64))
        self.assertEqual((twentyfour["types"]["ffn_down_exps"]["type"],
                          twentyfour["types"]["ffn_down_exps"]["values_per_block"]), ("IQ4_NL", 32))
        self.assertTrue(twentyfour["cut_ok"], twentyfour["why"])
        self.assertFalse(eight["cut_ok"])
        for needle in ("l8_fork.py:418", "expert_fill.hpp:156", "24:370,24:371,24:372,24:373"):
            self.assertIn(needle, eight["why"], needle)
        self.assertFalse(gb.bundle_cut_rules(mother, [(8, 370), (8, 371)])["ok"])
        self.assertTrue(gb.bundle_cut_rules(mother, [(24, 370), (24, 371), (24, 372), (24, 373)])["ok"])
        self.assertEqual(len(gb.bundle_cut_rules(mother, [(8, 370), (24, 370)])["layers"]), 2,
                         "a scattered table is checked layer by layer, not by the first seat")



class EngineContracts(unittest.TestCase):
    """The five places 8b-2 first guessed the engine wrong, each pinned against the engine's own words.

    run/2026-12-28's desk runs refused, in order: a staging knob pointing at this tool's scratch instead of
    `l8_fork.staging_path_for`, an empty name to weave the mother's stamp onto, a manifest named after the asset
    prefix instead of the `ledger_path` the fork answered, a delta plan with no `plane_index`, a `${L8B2_DIFF}`
    naming a directory where `encode-delta` stats a file, and a rank the bank cannot carry.  Every one of them is
    answerable from a source line, so a test can hold the line.
    """

    SRC = io.open(os.path.join(gb.TOOLS_DIR, "l8b2_distill.py"), encoding="utf-8").read()
    HEADER = os.path.join(gb.REPO_DIR, "engine", "src", "split", "src", "bank_split.hpp")

    def _plan(self, rank=1):
        """A delta plan the writer will accept: `${NAME}` knobs have to be exported to the real place, because
        `l7_distill.require_knob` resolves them exactly the way the tier does (bank128.hpp:1093-1108)."""
        out_dir = _tmp("l8b2-plan-")
        os.environ["L8B2_TEST_OUT"] = out_dir
        plan = gb.delta_plan("m-rank%d" % rank, out_dir,
                             argparse.Namespace(out_knob="${L8B2_TEST_OUT}", asset_prefix="l8b2", rank=rank,
                                                family="qwen", out_dir=out_dir, hdd_knob=out_dir),
                             {"path_knob": "${L8B2_TEST_OUT}/b.bank128",
                              "idx_knob": "${L8B2_TEST_OUT}/b.bank128.idx", "payload_off": 0, "row_bytes": 100,
                              "first_row": 1, "count": 1, "dtype": "iq2_s"},
                             "${L8B2_DIFF}", 8, 100, rank, "iq2_s", os.path.join(out_dir, "m.manifest"), "note")
        del os.environ["L8B2_TEST_OUT"]
        return plan

    def test_the_delta_plan_holds_exactly_the_keys_encode_delta_reads(self):
        # `plane_index` is named by exactly one whitelist in the writer: the one `encode-delta` parses.
        text = io.open(self.HEADER, encoding="utf-8").read()
        at = text.index('"plane_index"')
        start = text.rindex("kKeys[]", 0, at)
        keys = set(re.findall(r'"([a-z_]+)"', text[start:text.index("};", start)]))
        self.assertTrue(keys and "model_id" in keys and "plane_index" in keys)
        plan = self._plan(rank=1)
        self.assertFalse(set(plan) - keys, "keys encode-delta has never heard of: %s" % (sorted(set(plan) - keys),))
        for needed in ("model_id", "rank", "plane_index", "base", "diff", "manifest", "out_knob"):
            self.assertIn(needed, plan)

    def test_main_wires_the_tap_through_tap_input_and_never_unpacks_three(self):
        # the desk run of 2026-12-28: `main()` did `pairs, tap_report = load_tap_pairs(...)`, which answers three
        self.assertIn("pairs, tap_report = tap_input(", self.SRC)
        self.assertNotIn("pairs, tap_report = load_tap_pairs", self.SRC)

    def test_a_lowrank_plan_pins_plane_index_to_zero(self):
        # bank_split.hpp:2143 refuses any other plane for a LOWRANK_DELTA, and :2060 refuses its absence
        plan = self._plan(rank=1)
        self.assertEqual(plan["plane_index"], 0)
        self.assertEqual(plan["format_tag"], "LOWRANK_DELTA")

    def test_the_diff_knob_names_the_leaf_and_the_fork_knob_follows_the_fork(self):
        # `encode-delta` stats the resolved diff knob ("cannot stat the diff ... a delta is cut from"), and l8_fork
        # insists ${ZB128_L8_STAGING} is the leaf staging_path_for answers (l8_fork.py:883 -> :394-396).
        self.assertIn('os.environ["L8B2_DIFF"] = diff_path', self.SRC)
        self.assertNotIn('os.environ["L8B2_DIFF"] = tmp', self.SRC)
        leaf = gb.lf.staging_path_for("/tmp/base", "l8b2-id")
        self.assertEqual(leaf, "/tmp/base/l8b2-id-staging.gguf")
        os.environ["L8B2_TEST_STAGING"] = leaf
        self.assertEqual(ld.require_knob("${L8B2_TEST_STAGING}", leaf, "the staging file"), "${L8B2_TEST_STAGING}")
        with self.assertRaises(SystemExit):
            ld.require_knob("${L8B2_TEST_STAGING}", "/tmp/work/l8b2-staging.gguf", "the staging file")
        del os.environ["L8B2_TEST_STAGING"]

    def test_the_fork_is_handed_a_name_to_weave_the_mother_onto(self):
        # l8_fork.py:629 -> l7_hints.weave_node:1406 refuses an empty base ("a seat needs a name to sit on")
        done = subprocess.run([sys.executable, os.path.join(gb.TOOLS_DIR, "l8b2_distill.py"), "--help"],
                              capture_output=True, text=True, timeout=120)
        self.assertEqual(done.returncode, 0)
        self.assertIn("--model-id-base", done.stdout)
        self.assertIn('"--model-id-base", args.model_id_base', self.SRC)

    def test_the_base_asset_is_the_bank_and_not_the_staging_gguf(self):
        # a fork ledger lists the staging GGUF first, with an empty idx_knob (bank_split writes it that way: the
        # `.idx` belongs to the bank), so asset 0 is the base's original rather than the base
        self.assertIn('str(one.get("idx_knob") or "") and str(one.get("path_knob") or "").endswith(".bank128")',
                      self.SRC)
        self.assertIn('fork_sets[0].get("ledger_path")', self.SRC)

    def test_a_rank_the_bank_cannot_carry_is_refused_with_the_line_that_refuses_it(self):
        # bank_split.hpp:2475 sets payload_bytes = count x row width, bank128.hpp:1726-1731 bounds the meta row by it
        self.assertIn('if int(args.rank) > int(base["count"])', self.SRC)
        self.assertIn("bank_split.hpp:2475", self.SRC)
        self.assertIn("bank128.hpp:1726-1731", self.SRC)

    def test_a_report_never_carries_a_tensor(self):
        # 4.9M floats belong in the safetensors leaf; kc.dump_json is strict and died on a Tensor
        self.assertIn('del d["dw"]', self.SRC)
        for summary in ("dw_rows", "dw_absmax", "dw_l2", "dw_nonzero"):
            self.assertIn('d["%s"]' % summary, self.SRC)


class FoldLedger(unittest.TestCase):
    """The line `FNX_PF_DELTA_FOLD_SRC` hands the tier: whitelisted keys, `${NAME}` refs, and no promised quant.

    A reload POST answers 200 whether or not a weight moved -- the ledger is read once per process
    (`st.fold_src_done`, engine.cu:1997-1998) and the POST only publishes a catalog generation
    (l4_reload.hpp:179-190) -- so the one thing that says a delta joined is this line surviving
    delta_fold::parse_src_line (engine/src/split/src/delta_fold.hpp:933) and the two resolves it feeds
    (engine.cu:2067, :2097).  run/2026-12-28's desk run wrote it with absolute `bank=` / `base=` paths:
    bank128::resolve_ref (bank128.hpp:1093-1097) refuses every one of them, and `quant=` promised a fact the
    solver cannot know from outside the process (engine.cu:2121 compares it with the base row's own quant).
    """

    SRC = io.open(os.path.join(gb.TOOLS_DIR, "l8b2_distill.py"), encoding="utf-8").read()
    PARSER = io.open(os.path.join(gb.REPO_DIR, "engine", "src", "split", "src", "delta_fold.hpp"),
                     encoding="utf-8").read()

    BANK = "${L8B2_OUT}/l8b2-0000.bank128"
    BASE = "${ZB128_L8_OUT}/l8b2-id-l24-r12658-0000.bank128"

    def _line(self, bank=BANK, base=BASE):
        return gb.fold_ledger_line(24, 370, 12658, bank, base, "4a3137b5c3fcad9a")

    def test_the_line_names_only_keys_the_parsers_whitelist_has(self):
        # parse_src_line breaks on any key it does not know (delta_fold.hpp:972-976), so a key invented here
        # refuses the whole line and the seat silently keeps its mother weight
        body = self.PARSER[self.PARSER.index("inline bool parse_src_line"):
                           self.PARSER.index("names a key this engine does not know")]
        known = set(re.findall(r'k == "([a-z_]+)"', body))
        self.assertTrue({"layer", "expert", "row", "bank", "base", "tag"} <= known,
                        "the engine's own reader is the whitelist, and it has to answer for these keys")
        fields = dict(one.split("=", 1) for one in self._line().strip().split())
        self.assertEqual(sorted(fields), sorted(["digest", "layer", "expert", "row", "tag", "bank", "base"]))
        for key, value in fields.items():
            self.assertIn(key, known, "%s= is not a key the parser knows" % key)
            self.assertNotIn("", (key, value))
        self.assertEqual(fields["tag"], "LOWRANK_DELTA")
        self.assertEqual(fields["layer"], "24")
        self.assertEqual(fields["expert"], "370")

    def test_a_fold_ledger_ref_is_a_knob_the_tier_can_resolve(self):
        # bank128.hpp:1093-1097: `${NAME}` or `${NAME}/a/relative/path`, nothing else
        shape = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}(?:/[^\s]*)?$")
        fields = dict(one.split("=", 1) for one in self._line().strip().split())
        for key in ("bank", "base"):
            self.assertRegex(fields[key], shape,
                             "%s=%s is refused by resolve_ref before the tier ever opens the bank"
                             % (key, fields[key]))

    def test_an_absolute_bank_ref_is_refused_before_the_ledger_is_written(self):
        for bad_bank, bad_base, what in (("/tmp/wherever/l8b2-0000.bank128", self.BASE, "the delta bank"),
                                         (self.BANK, "/tmp/wherever/base.bank128", "the identity base bank")):
            with self.assertRaises(SystemExit) as caught:
                gb.fold_ledger_line(24, 370, 12658, bad_bank, bad_base, "")
            message = str(caught.exception)
            self.assertIn(what, message)
            self.assertIn("bank128.hpp", message, "the refusal names the line that refuses it")

    def test_no_quant_is_promised_because_the_base_row_holds_that_fact(self):
        # engine.cu:2121: `the base ... row N is <quant>, the ledger line asked for <quant>`
        self.assertNotIn("quant=", self._line())
        self.assertNotIn('quant=%s', self.SRC)

    def test_the_pilot_names_its_own_ledger_and_main_writes_the_line_through_the_helper(self):
        # one shared graduates_delta.txt lets a second seat overwrite the first seat's line
        self.assertIn('graduates = args.delta_ledger or os.path.join(args.out_dir, "graduates_delta.txt")', self.SRC)
        self.assertIn("line = fold_ledger_line(layer, expert, back[\"row_id\"], bank_ref, base_ref, digest)", self.SRC)
        self.assertIn("f.write(line)", self.SRC)


class PerItemPairWindows(unittest.TestCase):
    """The `--tap-pairs` path: one plain window and one hinted window per failed question.

    Step 8b-4 fed the solver two whole passes and joined them on a bare `token_pos`
    (`logs/tmp/s8b8_online/distill_24_370.json`: 1,136 recorded rows in, 96 fitted out, `first_token 1`,
    `last_token 95`).  Twelve questions' token columns pile onto the same 0..95 band, and the hinted side's task has
    moved up by the teacher prefix's own token count, so what was learned was question A's row against question B's
    target -- which is why the answers did not move.  `pair_rows` joins a pair only where both windows hold the same
    question's token (`target = plain + shift`, `plain < question_tokens`), and `tap_pairs_input` concatenates the
    pairs into one fit.  These cases are the proof that it cannot mix again."""

    DIM = 32

    def setUp(self):
        import numpy as np
        self.root = _tmp("l8b2-pairs-")
        self.np = np

    def window(self, name):
        """One closed window: `l8tap-dim32-cardN.bin` leaves under `root/name`."""
        leaf_dir = os.path.join(self.root, name)
        os.makedirs(leaf_dir, exist_ok=True)
        return leaf_dir

    def plain_leaf(self, leaf_dir, tokens, tag=0.0, cards=1):
        per = [(24, 370, tok, seq, self.np.full(self.DIM, float(tok) + tag, dtype=self.np.float16),
                self.np.zeros(self.DIM, dtype=self.np.float16)) for seq, tok in enumerate(tokens)]
        for card in range(cards):
            write_tap(os.path.join(leaf_dir, "l8tap-dim32-card%d.bin" % card), self.DIM, per)
        return leaf_dir

    def hinted_leaf(self, leaf_dir, tokens, shift, tag=0.0, cards=1, seat=(24, 370), extra=()):
        rows = []
        for seq, tok in enumerate(tokens):
            h_pre = self.np.full(self.DIM, float(tok) + tag, dtype=self.np.float16)
            h_post = self.np.full(self.DIM, float(tok) + tag, dtype=self.np.float16)
            rows.append((seat[0], seat[1], tok, seq, h_pre, h_post))
        for tok in extra:
            rows.append((seat[0], seat[1], tok, 900 + int(tok),
                         self.np.full(self.DIM, -1.0, dtype=self.np.float16),
                         self.np.full(self.DIM, -2.0, dtype=self.np.float16)))
        for card in range(cards):
            write_tap(os.path.join(leaf_dir, "l8tap-dim32-card%d.bin" % card), self.DIM, rows)
        return leaf_dir

    def manifest(self, doc):
        path = os.path.join(self.root, "tap_pairs.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, sort_keys=True)
        return path

    def fit(self, manifest_path, max_rows=64, expert=370):
        return gb.tap_pairs_input(manifest_path, 24, expert, self.DIM, max_rows)

    def test_a_pair_is_joined_on_the_tasks_own_token_column(self):
        """plain 0..9 against hinted 5..14: the same ten question tokens, five places apart."""
        plain = self.plain_leaf(self.window("w_plain"), list(range(10)) + [20])
        hinted = self.hinted_leaf(self.window("w_hinted"), list(range(5, 15)), 5, extra=(0, 1, 2, 3, 4))
        path = self.manifest({"alignment_mode": "per_item_suffix", "pairs": [
            {"item": "b", "plain": plain, "target": hinted, "question_tokens": 10, "shift": 5}]})
        (pre, post), report = self.fit(path)
        self.assertEqual(report["alignment_mode"], "per_item_suffix")
        self.assertEqual(report["aligned_pairs"], 1)
        self.assertEqual(report["pairs_asked"], 1)
        self.assertEqual(report["skipped_pairs"], [])
        self.assertEqual(report["rows_used"], 10, "one pair, ten tokens of its own question")
        self.assertEqual([one["rows"] for one in report["per_item_rows"]], [10])
        self.assertEqual(report["per_item_rows"][0]["shift"], 5)
        self.assertEqual(report["first_token"], 0)
        self.assertEqual(report["last_token"], 9)
        self.assertEqual(report["problems"], [])
        self.assertEqual(pre.shape, (10, self.DIM))
        self.assertEqual(post.shape, (10, self.DIM))
        for k in range(10):
            self.assertAlmostEqual(float(pre[k][0]), float(k), msg="row %d is not plain token %d" % (k, k))
            self.assertAlmostEqual(float(post[k][0]), float(k + 5),
                                   msg="row %d is not hinted token %d" % (k, k + 5))
        self.assertGreater(report["tokens_dropped"], 0, "the plain row past the task and the hint's own rows are dropped")

    def test_the_hints_own_rows_are_never_a_target(self):
        """The teacher's text sits in front of the task, so its rows are context -- not an answer to relearn."""
        plain = self.plain_leaf(self.window("w_plain_b"), list(range(10)))
        hinted = self.hinted_leaf(self.window("w_hinted_b"), list(range(5, 15)), 5, extra=tuple(range(5)))
        path = self.manifest({"alignment_mode": "per_item_suffix", "pairs": [
            {"item": "b", "plain": plain, "target": hinted, "question_tokens": 10, "shift": 5}]})
        (_pre, post), _report = self.fit(path)
        targets = sorted({round(float(one), 3) for one in post[:, 0]})
        self.assertEqual(targets, [float(one) for one in range(5, 15)],
                         "a target taken from the hint's own rows (-2) or from another question is the 8b-4 bug")
        self.assertNotIn(-2.0, targets)

    def test_a_search_finds_the_column_a_partial_window_hides(self):
        """A window that recorded only part of the hinted prompt can hide the task column behind the nominal shift."""
        plain = self.plain_leaf(self.window("w_plain_c"), list(range(10)))
        hinted = self.hinted_leaf(self.window("w_hinted_c"), list(range(6, 16)), 6)
        path = self.manifest({"alignment_mode": "per_item_suffix", "pairs": [
            {"item": "c", "plain": plain, "target": hinted, "question_tokens": 10, "shift": 5}]})
        (_pre, post), report = self.fit(path)
        one = report["per_item_rows"][0]
        self.assertEqual(one["rows"], 10, "the search has to find the column that matches all ten")
        self.assertEqual(one["nominal_shift"], 5, "what the endpoint answered is still reported")
        self.assertEqual(one["shift"], 6, "what actually matched is reported too")
        self.assertAlmostEqual(float(post[0][0]), 6.0, msg="plain token 0 has to meet hinted token 6")
        self.assertEqual(report["problems"], [])

    def test_a_contiguous_hinted_band_keeps_the_endpoints_nominal_shift(self):
        """Honest about the band: when both windows are one contiguous run, any shift inside it matches equally.

        The hinted prefill records every token from 0 to H+Q-1, so +-SHIFT_SEARCH cannot tell H from H+-1 by row
        count alone -- and the tie is broken towards the shift the endpoint itself answered, which is the only
        number in the contract that is not a guess.  A one-token glue error there costs a neighbour's row per
        token -- the pair below aims one low, so the first target it reads is the hint's last row -- and never
        another question's row, which is what 8b-4 did to all twelve at once.
        """
        plain = self.plain_leaf(self.window("w_plain_c2"), list(range(10)))
        hinted = self.hinted_leaf(self.window("w_hinted_c2"), list(range(6, 16)), 6, extra=tuple(range(6)))
        path = self.manifest({"alignment_mode": "per_item_suffix", "pairs": [
            {"item": "c2", "plain": plain, "target": hinted, "question_tokens": 10, "shift": 5}]})
        (_pre, post), report = self.fit(path)
        one = report["per_item_rows"][0]
        self.assertEqual((one["rows"], one["shift"], one["nominal_shift"]), (10, 5, 5))
        self.assertAlmostEqual(float(post[0][0]), -2.0, msg="one low: the hint's last row is what it read")
        self.assertAlmostEqual(float(post[1][0]), 6.0, msg="from the second token on it is back on the task")

    def test_the_hint_rows_themselves_are_never_a_target_column(self):
        """The reference rides in front of the task, so the pair has to skip its H rows even when they exist."""
        plain = self.plain_leaf(self.window("w_plain_c3"), list(range(10)))
        hinted = self.hinted_leaf(self.window("w_hinted_c3"), list(range(6, 16)), 6, extra=tuple(range(6)))
        path = self.manifest({"alignment_mode": "per_item_suffix", "pairs": [
            {"item": "c3", "plain": plain, "target": hinted, "question_tokens": 10, "shift": 6}]})
        (_pre, post), report = self.fit(path)
        one = report["per_item_rows"][0]
        self.assertEqual((one["rows"], one["shift"]), (10, 6))
        self.assertEqual([round(float(one), 3) for one in post[:, 0]], [float(k) for k in range(6, 16)])

    def test_a_shift_the_search_cannot_reach_is_skipped_and_said_out_loud(self):
        """A pair whose hinted window is somewhere else entirely is a skipped pair, not a silent zero-row fit."""
        plain = self.plain_leaf(self.window("w_plain_d"), list(range(10)))
        near = self.hinted_leaf(self.window("w_hinted_d1"), list(range(5, 15)), 5)
        far = self.hinted_leaf(self.window("w_hinted_d2"), list(range(20, 30)), 5)
        path = self.manifest({"alignment_mode": "per_item_suffix", "pairs": [
            {"item": "ok", "plain": plain, "target": near, "question_tokens": 10, "shift": 5},
            {"item": "far", "plain": plain, "target": far, "question_tokens": 10, "shift": 5}]})
        (_pre, _post), report = self.fit(path)
        self.assertEqual(report["aligned_pairs"], 1, "the pair that aligned still carries the fit")
        self.assertEqual([one["item"] for one in report["skipped_pairs"]], ["far"])
        self.assertIn("shift", report["skipped_pairs"][0]["why"])

    def test_two_pairs_concatenate_into_one_fit_round_robin(self):
        """One ledger row per seat, so every question's rows go into the same fit -- question first, then depth."""
        pa = self.plain_leaf(self.window("w_plain_e1"), list(range(10)), tag=0.0)
        ha = self.hinted_leaf(self.window("w_hinted_e1"), list(range(5, 15)), 5)
        pb = self.plain_leaf(self.window("w_plain_e2"), list(range(8)), tag=50.0)
        hb = self.hinted_leaf(self.window("w_hinted_e2"), list(range(9, 17)), 9, tag=50.0)
        path = self.manifest({"alignment_mode": "per_item_suffix", "pairs": [
            {"item": "alpha", "plain": pa, "target": ha, "question_tokens": 10, "shift": 5},
            {"item": "beta", "plain": pb, "target": hb, "question_tokens": 8, "shift": 9}]})
        (pre, post), report = self.fit(path)
        self.assertEqual(report["aligned_pairs"], 2)
        self.assertEqual(report["rows_used"], 18)
        self.assertEqual([one["rows"] for one in report["per_item_rows"]], [10, 8])
        self.assertEqual([one["item"] for one in report["per_item_rows"]], ["alpha", "beta"])
        self.assertAlmostEqual(float(pre[0][0]), 0.0, msg="the first row has to be alpha's token 0")
        self.assertAlmostEqual(float(pre[1][0]), 50.0, msg="the second row has to be beta's token 0, not alpha's token 1")
        self.assertEqual(len([one for one in pre[:, 0] if one >= 50.0]), 8, "beta's eight rows are all in the fit")

    def test_the_row_budget_is_spent_round_robin_across_questions(self):
        """A long question may not spend the whole budget: --rows 6 out of 18 takes three from each."""
        pa = self.plain_leaf(self.window("w_plain_f1"), list(range(10)))
        ha = self.hinted_leaf(self.window("w_hinted_f1"), list(range(5, 15)), 5)
        pb = self.plain_leaf(self.window("w_plain_f2"), list(range(8)), tag=50.0)
        hb = self.hinted_leaf(self.window("w_hinted_f2"), list(range(9, 17)), 9, tag=50.0)
        path = self.manifest({"alignment_mode": "per_item_suffix", "pairs": [
            {"item": "alpha", "plain": pa, "target": ha, "question_tokens": 10, "shift": 5},
            {"item": "beta", "plain": pb, "target": hb, "question_tokens": 8, "shift": 9}]})
        (pre, _post), report = self.fit(path, max_rows=6)
        self.assertEqual(report["rows_used"], 6)
        self.assertEqual(len([one for one in pre[:, 0] if one >= 50.0]), 3, "--rows 6 is three questions each")

    def test_a_window_the_seat_never_fired_in_is_a_skipped_pair_not_a_dead_run(self):
        """`l2: dyn` moves seats while the process runs: one empty window cannot sink the other pairs."""
        plain = self.plain_leaf(self.window("w_plain_g"), list(range(10)))
        near = self.hinted_leaf(self.window("w_hinted_g1"), list(range(5, 15)), 5)
        moved = self.hinted_leaf(self.window("w_hinted_g2"), list(range(5, 15)), 5, seat=(40, 449))
        path = self.manifest({"alignment_mode": "per_item_suffix", "pairs": [
            {"item": "here", "plain": plain, "target": near, "question_tokens": 10, "shift": 5},
            {"item": "moved", "plain": plain, "target": moved, "question_tokens": 10, "shift": 5}]})
        (_pre, _post), report = self.fit(path)
        self.assertEqual(report["aligned_pairs"], 1)
        self.assertEqual([one["item"] for one in report["skipped_pairs"]], ["moved"])
        self.assertIn("layer 24 expert 370", report["skipped_pairs"][0]["why"])

    def test_a_manifest_promiseing_another_alignment_is_refused(self):
        plain = self.plain_leaf(self.window("w_plain_h"), list(range(10)))
        hinted = self.hinted_leaf(self.window("w_hinted_h"), list(range(5, 15)), 5)
        path = self.manifest({"alignment_mode": "whole_pass", "pairs": [
            {"item": "b", "plain": plain, "target": hinted, "question_tokens": 10, "shift": 5}]})
        with self.assertRaises(SystemExit) as caught:
            self.fit(path)
        message = str(caught.exception)
        self.assertIn("alignment_mode", message)
        self.assertIn("per_item_suffix", message, "the refusal has to name the mode the tool does read")

    def test_no_pair_matching_at_all_refuses_instead_of_fitting_nothing(self):
        plain = self.plain_leaf(self.window("w_plain_i"), list(range(10)))
        far = self.hinted_leaf(self.window("w_hinted_i"), list(range(40, 50)), 40)
        path = self.manifest({"alignment_mode": "per_item_suffix", "pairs": [
            {"item": "far", "plain": plain, "target": far, "question_tokens": 10, "shift": 5}]})
        with self.assertRaises(SystemExit) as caught:
            self.fit(path)
        self.assertIn("no pair", str(caught.exception))

    def test_a_window_leaf_that_is_not_there_refuses_instead_of_fitting_one_window_against_itself(self):
        """A pair naming a window the run never wrote has to die, not fall back to self-distillation.

        `tap_files_for` answers an empty list for a glob that matched nothing, and `read_tap` refuses there
        ("no tap file is there").  Without that refusal the old `--tap` path quietly reads `--tap-target`'s
        directory fallback (l8b2_distill.py:314-318) as the same window, fits the mother against the mother and
        answers rc=0 -- a cycle that rotated once more than it planned would have believed it.
        """
        plain = self.plain_leaf(self.window("w_plain_m"), list(range(10)))
        path = self.manifest({"alignment_mode": "per_item_suffix", "pairs": [
            {"item": "m", "plain": plain, "target": os.path.join(self.root, "never_written"),
             "question_tokens": 10, "shift": 5}]})
        with self.assertRaises(SystemExit) as caught:
            self.fit(path)
        self.assertIn("no tap file is there", str(caught.exception))
        self.assertIn("never_written", str(caught.exception), "the refusal has to name the window that is missing")

    def test_a_pair_without_a_question_bound_still_joins_on_the_nominal_shift(self):
        """`question_tokens` is what trims the hint's own rows; a manifest that omits it degrades, it does not mix."""
        plain = self.plain_leaf(self.window("w_plain_n"), list(range(10)))
        hinted = self.hinted_leaf(self.window("w_hinted_n"), list(range(5, 15)), 5, extra=tuple(range(5)))
        path = self.manifest({"alignment_mode": "per_item_suffix", "pairs": [
            {"item": "n", "plain": plain, "target": hinted, "shift": 5}]})
        (_pre, post), report = self.fit(path)
        one = report["per_item_rows"][0]
        self.assertEqual((one["rows"], one["shift"], one["question_tokens"]), (10, 5, 0))
        self.assertEqual([round(float(one), 3) for one in post[:, 0]], [float(k) for k in range(5, 15)])

    def test_a_pair_on_two_cards_sums_the_targets_partials(self):
        """A card's h_post is that card's partial of the down product (kernels.cu:901-907): a pair needs the sum."""
        tokens = list(range(6))
        plain = self.plain_leaf(self.window("w_plain_j"), tokens, cards=2)
        hinted_dir = self.window("w_hinted_j")
        for card in range(2):
            per = [(24, 370, 5 + tok, seq, self.np.full(self.DIM, float(tok), dtype=self.np.float16),
                    self.np.full(self.DIM, float(card + 1) * (tok + 5), dtype=self.np.float16))
                   for seq, tok in enumerate(tokens)]
            write_tap(os.path.join(hinted_dir, "l8tap-dim32-card%d.bin" % card), self.DIM, per)
        path = self.manifest({"alignment_mode": "per_item_suffix", "pairs": [
            {"item": "j", "plain": plain, "target": hinted_dir, "question_tokens": 6, "shift": 5}]})
        (_pre, post), report = self.fit(path)
        self.assertEqual(report["pre_cards"], ["l8tap-dim32-card0.bin", "l8tap-dim32-card1.bin"])
        self.assertEqual(report["target_cards"], ["l8tap-dim32-card0.bin", "l8tap-dim32-card1.bin"])
        self.assertEqual(report["rows_used"], 6)
        self.assertEqual(report["problems"], [])
        for k in range(6):
            self.assertAlmostEqual(float(post[k][0]), 3.0 * float(k + 5), places=2,
                                   msg="card0's and card1's partials have to add up")

    def test_two_cards_that_disagree_on_h_pre_say_so(self):
        """h_pre is the same row of xh on every card that carries the token (l8_tap.cpp), so a disagreement is a bug."""
        tokens = list(range(6))
        plain_dir = self.window("w_plain_k")
        for card in range(2):
            per = [(24, 370, tok, seq, self.np.full(self.DIM, float(tok) + (3.0 if card else 0.0),
                                                    dtype=self.np.float16),
                    self.np.zeros(self.DIM, dtype=self.np.float16)) for seq, tok in enumerate(tokens)]
            write_tap(os.path.join(plain_dir, "l8tap-dim32-card%d.bin" % card), self.DIM, per)
        hinted = self.hinted_leaf(self.window("w_hinted_k"), list(range(5, 11)), 5)
        path = self.manifest({"alignment_mode": "per_item_suffix", "pairs": [
            {"item": "k", "plain": plain_dir, "target": hinted, "question_tokens": 6, "shift": 5}]})
        (_pre, _post), report = self.fit(path)
        self.assertEqual(len(report["problems"]), 6, report["problems"])
        self.assertIn("two cards disagree", report["problems"][0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
