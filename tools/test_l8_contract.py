"""The Step 8b-1 contract reader (tools/l8_contract.py): the tier's own numbers, read the tier's own way.

Nothing here needs a GPU, a model, or an engine: these are the shapes the four pilot stages shake hands over, and
each case names the implementation line the shape comes from.
"""
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l8_contract as kc  # noqa: E402


def _tmp(prefix="l8contract-"):
    base = os.environ.get("STRATA_TEST_TMPDIR") or None
    if base:
        os.makedirs(base, exist_ok=True)
    path = tempfile.mkdtemp(prefix=prefix, dir=base)
    return path


def _cleanup(path):
    shutil.rmtree(path, ignore_errors=True)


class Crc64(unittest.TestCase):
    def test_check_value_is_the_tiers_own(self):
        self.assertEqual(kc.crc64_hex(b"123456789"), kc.CRC64_CHECK_VALUE)

    def test_splitting_a_stream_does_not_move_the_answer(self):
        whole = bytes((i * 7 + 3) & 0xFF for i in range(10000))
        one = kc.crc64_hex(whole)
        for size in (1, 37, 4096, 9999, 10000):
            seed = 0
            for at in range(0, len(whole), size):
                seed = kc.crc64_xz(whole[at:at + size], seed)
            self.assertEqual(kc.crc64_hex(whole, 0), one)
            self.assertEqual("%016x" % seed, one, "a %d byte fold disagrees with one pass" % size)

    def test_file_fold_equals_the_byte_fold(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        path = os.path.join(room, "bank.slice")
        body = bytes((i * 13 + 5) & 0xFF for i in range(20001))
        with open(path, "wb") as fh:
            fh.write(body)
        self.assertEqual(kc.crc64_file(path), (kc.crc64_hex(body), len(body)))
        self.assertEqual(kc.crc64_file(path, chunk_bytes=512, limit=8000)[0], kc.crc64_hex(body[:8000]))


class HeatAnswer(unittest.TestCase):
    def test_a_plain_answer_is_read_as_cells(self):
        doc = {"layers": 2, "experts": 3, "ranked": 4, "rank": [0, 1, -1, 2, -1, 3]}
        fields, why = kc.parse_heat(doc)
        self.assertEqual(why, "")
        self.assertEqual([(one["layer"], one["expert"], one["rank"]) for one in kc.ranked_seats(fields)],
                         [(0, 0, 0), (0, 1, 1), (1, 0, 2), (1, 2, 3)])

    def test_a_404_and_a_moved_schema_are_both_refused(self):
        for doc, needle in (({"error": {"message": "no profile for this model yet"}}, "refused the heat"),
                            ({"layers": 2, "experts": 3, "ranked": 1}, "no rank key"),
                            ({"layers": 0, "experts": 3, "ranked": 1, "rank": [0, 1]}, "layers=0"),
                            ({"layers": 2, "experts": 3, "ranked": 2, "rank": [0, 1, 2, 3, 4, 5]},
                             "outside -1 .. ranked-1"),
                            ({"layers": 2, "experts": 3, "ranked": 9, "rank": [0] * 6}, "more pairs than the answer"),
                            ({"layers": 2, "experts": 3, "ranked": 1, "rank": [0, "x", 0, 0, 0, 0]}, "not a rank"),
                            ([], "not a JSON object")):
            fields, why = kc.parse_heat(doc)
            self.assertIsNone(fields, doc)
            self.assertIn(needle, why)


def routes_image(picks, layers, experts, prompt=None):
    """A `$FNX_ROUTE_FILE` image: u32 little endian `[decode | prompt][layers][experts]` (`engine.hpp:148`)."""
    cells = [0] * (kc.ROUTE_PASS_BLOCK * layers * experts)
    for layer, expert, count in picks:
        cells[layer * experts + expert] = count
    for layer, expert, count in (prompt or []):
        cells[layers * experts + layer * experts + expert] = count
    return struct.pack("<%dI" % len(cells), *cells)


class RoutesTally(unittest.TestCase):
    def test_the_engines_layout_is_two_passes_of_u32_cells(self):
        self.assertEqual((kc.ROUTE_PASS_BLOCK, kc.ROUTE_ENTRY_BYTES), (2, 4))
        # the mother of the pilot: 48 layers x 512 experts (logs/tmp/step8_probe/qwen_hint.json dims)
        self.assertEqual(len(routes_image([], 48, 512)), 196608)

    def test_a_tally_reads_as_the_apis_own_answer(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        path = os.path.join(room, "routes.bin")
        with open(path, "wb") as fh:
            fh.write(routes_image([(0, 1, 3), (2, 0, 9)], 3, 4, prompt=[(2, 0, 2), (1, 3, 20)]))
        cells, why = kc.read_routes(path, 3, 4)
        self.assertEqual(why, "")
        doc, why = kc.heat_from_routes(cells, 3, 4, source=path)
        self.assertEqual(why, "")
        fields, why = kc.parse_heat(doc)
        self.assertEqual(why, "")
        # ranked_seats walks the answer row by row, exactly as the API answer's own order does
        self.assertEqual([(one["layer"], one["expert"], one["rank"]) for one in kc.ranked_seats(fields)],
                         [(0, 1, 2), (1, 3, 0), (2, 0, 1)])
        self.assertEqual(doc["counts"][2 * 4 + 0], 11)
        self.assertEqual(doc["rank"].count(-1), 12 - 3)

    def test_a_tally_and_the_same_ranks_as_json_answer_the_same_seats(self):
        image = routes_image([(2, 1, 40), (0, 3, 20), (1, 2, 5)], 3, 4)
        room = _tmp()
        self.addCleanup(_cleanup, room)
        path = os.path.join(room, "tally.bin")
        with open(path, "wb") as fh:
            fh.write(image)
        cells, why = kc.read_routes(path, 3, 4)
        tally, _ = kc.heat_from_routes(cells, 3, 4)
        json_doc = {"layers": 3, "experts": 4, "ranked": 3, "rank": [-1] * 12}
        for place, (layer, expert) in enumerate([(2, 1), (0, 3), (1, 2)]):
            json_doc["rank"][layer * 4 + expert] = place
        direct, _ = kc.parse_heat(json_doc)
        derived, _ = kc.parse_heat(tally)
        self.assertEqual(kc.ranked_seats(direct), kc.ranked_seats(derived))

    def test_a_tie_falls_on_the_pair_not_on_the_write_order(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        path = os.path.join(room, "ties.bin")
        with open(path, "wb") as fh:
            fh.write(routes_image([(2, 3, 7), (0, 0, 7), (0, 2, 7)], 3, 4))
        cells, _why = kc.read_routes(path, 3, 4)
        doc, _ = kc.heat_from_routes(cells, 3, 4)
        self.assertEqual([(one["layer"], one["expert"]) for one in kc.ranked_seats(kc.parse_heat(doc)[0])],
                         [(0, 0), (0, 2), (2, 3)])

    def test_a_file_that_is_not_this_models_tally_refuses(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        short = os.path.join(room, "short.bin")
        with open(short, "wb") as fh:
            fh.write(routes_image([(0, 1, 3)], 3, 3))
        _cells, why = kc.read_routes(short, 3, 4)
        self.assertIn("bytes, not the", why)
        _cells, why = kc.read_routes(os.path.join(room, "nobody-wrote-this.bin"), 3, 4)
        self.assertIn("cannot read", why)
        _cells, why = kc.read_routes(short, 0, 4)
        self.assertIn("layer x expert shape", why)
        _cells, why = kc.read_routes(short, 3, 99999)
        self.assertIn("layer x expert shape", why)

    def test_a_tally_with_no_pick_is_not_heat(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        path = os.path.join(room, "quiet.bin")
        with open(path, "wb") as fh:
            fh.write(routes_image([], 3, 4))
        cells, why = kc.read_routes(path, 3, 4)
        self.assertEqual(why, "")
        doc, why = kc.heat_from_routes(cells, 3, 4)
        self.assertIsNone(doc)
        self.assertIn("no pick", why)
        _doc, why = kc.heat_from_routes([1, 2, 3], 3, 4)
        self.assertIn("has to carry", why)


class RowsAndSeats(unittest.TestCase):
    def test_the_flat_row_is_the_mothers_own_numbering(self):
        self.assertEqual(kc.row_of(47, 0, 512), 47 * 512)
        self.assertEqual(kc.row_of(2, 1, 4), 9)
        for args in ((0, 4, 4), (-1, 0, 4), (0, 0, 0), (0, 0, -4)):
            self.assertRaises(ValueError, kc.row_of, *args)


class GraduatesLedger(unittest.TestCase):
    LINE = ("layer=47 expert=3 row=24067 organ=g47-3 gen=1 crc64=0xb8633b4885239f9e "
            "bank=${ZB128_NVME}/gatec-l47-0000.bank128 tag=GGUF_ROW")

    def test_a_real_line_round_trips_and_passes_the_whitelist(self):
        row = {"layer": 47, "expert": 3, "row": 24067, "organ": "g47-3", "gen": 1,
               "crc64": "0xb8633b4885239f9e", "bank": "${ZB128_NVME}/gatec-l47-0000.bank128", "tag": "GGUF_ROW"}
        self.assertEqual(kc.graduates_line(row), self.LINE)
        rows, problems = kc.check_graduates(self.LINE + "\n# a comment\n", "unit")
        self.assertEqual(problems, [])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["layer"], 47)
        self.assertEqual(rows[0]["pairs"]["tag"], "GGUF_ROW")

    def test_a_key_the_engine_does_not_have_is_refused(self):
        bad = self.LINE + " flavour=vanilla"
        rows, problems = kc.check_graduates(bad + "\n", "unit")
        self.assertEqual(rows, [])
        self.assertIn("flavour", " ".join(problems))

    def test_a_tag_outside_the_dictionary_is_refused(self):
        bad = self.LINE.replace("tag=GGUF_ROW", "tag=MYSTERY")
        rows, problems = kc.check_graduates(bad + "\n", "unit")
        self.assertEqual(rows, [])
        self.assertIn("MYSTERY", " ".join(problems))

    def test_a_delta_tag_is_allowed_but_must_name_a_base(self):
        row = {"layer": 1, "expert": 2, "row": 10, "gen": 1, "crc64": "0x0000000000000001",
               "bank": "${ZB128_NVME}/a.bank128", "tag": "LOWRANK_DELTA"}
        _, problems = kc.check_graduates(kc.graduates_line(row) + "\n", "unit")
        self.assertTrue(problems, "a delta row without base= should be refused")
        self.assertIn("base", " ".join(problems))
        row["base"] = "${ZB128_NVME}/b.bank128"
        _, problems = kc.check_graduates(kc.graduates_line(row) + "\n", "unit")
        self.assertEqual(problems, [])


class PlanAndLedger(unittest.TestCase):
    def plan(self):
        return {"model_id": "l8fork-0fe8@mf233c9aeee410", "family": "unknown", "payload_class": "COLD_STREAM",
                "format_tag": "GGUF_ROW", "dirty": False, "rows_per_bank_max": 50, "first_bank_index": 0,
                "out_knob": "${ZB128_L8_OUT}", "asset_prefix": "l8fork",
                "source": {"file_format": "gguf", "path_knob": "${ZB128_L8_STAGING}", "payload_off": 480,
                           "payload_bytes": 19584, "dtype": "q8_0"},
                "manifest": {"path": "/tmp/x.manifest", "nvme_knob": "${ZB128_L8_OUT}", "hdd_knob": "${ZB128_HDD}",
                             "quant": "q8_0", "arch_note": "unit"},
                "groups": [{"first_row": 3, "ff0": 0, "ff1": 64, "dn_block": 32, "dn_type_bytes": 34,
                            "min_experts": 1, "gate": {"off": 480, "bytes": 2176, "type": 8, "ne0": 32, "ne1": 64,
                                                       "ne2": 1, "row_bytes": 34}}]}

    def test_a_plan_in_the_tiers_words_passes(self):
        self.assertEqual(kc.check_plan(self.plan()), [])

    def test_an_unknown_plan_key_is_named(self):
        doc = self.plan()
        doc["row_base"] = 0
        self.assertEqual(kc.check_plan(doc), [])          # bank_split.hpp:1146 accepts it
        doc["seat_count"] = 3
        self.assertTrue(any("seat_count" in one for one in kc.check_plan(doc)))

    def test_a_source_knob_with_a_leaf_is_refused(self):
        doc = self.plan()
        doc["source"]["path_knob"] = "${ZB128_L8_OUT}/staging.gguf"
        problems = kc.check_plan(doc)
        self.assertTrue(any("path_knob" in one for one in problems))

    def test_a_family_or_class_the_tier_does_not_name_is_refused(self):
        doc = self.plan()
        doc["family"] = "deepseek"
        doc["payload_class"] = "FREE"
        problems = kc.check_plan(doc)
        self.assertEqual(len(problems), 2, problems)

    def test_a_ledger_is_read_by_its_own_vocabulary(self):
        ledger = {"model_id": "m", "family": "unknown", "quant": "q8_0", "arch_note": "unit",
                  "assets": [{"path_knob": "${ZB128_L8_OUT}/a.bank128", "idx_knob": "${ZB128_L8_OUT}/a.bank128.idx",
                              "tier_hint": "nvme", "payload_class": "COLD_STREAM", "format_tag": "GGUF_ROW",
                              "size": 134217728, "mtime_ns": 1, "payload_crc64": "0" * 16,
                              "resident_default": False}],
                  "tiers": {"nvme": {"path_knob": "${ZB128_L8_OUT}"}, "hdd": {"path_knob": "${ZB128_HDD}"}},
                  "split": {"bank_bytes": 134217728, "rows_per_bank_max": 1}}
        self.assertEqual(kc.check_ledger(ledger), [])
        ledger["assets"][0]["tier_hint"] = "pm931"
        self.assertTrue(any("tier_hint" in one for one in kc.check_ledger(ledger)))


class Knobs(unittest.TestCase):
    def setUp(self):
        self.saved = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.saved)

    def test_both_ledger_spellings_resolve(self):
        os.environ["ZB128_L8_OUT"] = "/tmp/l8out"
        self.assertEqual(kc.expand_knob("${ZB128_L8_OUT}"), ("/tmp/l8out", ""))
        self.assertEqual(kc.expand_knob("${ZB128_L8_OUT}/a.bank128"), ("/tmp/l8out/a.bank128", ""))

    def test_an_unset_knob_refuses_rather_than_guesses(self):
        os.environ.pop("ZB128_UNSET", None)
        path, why = kc.expand_knob("${ZB128_UNSET}/a.bank128")
        self.assertIsNone(path)
        self.assertIn("getenv", why)

    def test_a_plain_path_and_a_broken_mask(self):
        self.assertEqual(kc.expand_knob("/plain/path"), ("/plain/path", ""))
        self.assertIsNone(kc.expand_knob("")[0])
        self.assertIsNone(kc.expand_knob("${}x")[0])
        self.assertIsNone(kc.expand_knob("${A}B")[0])
        self.assertIsNone(kc.expand_knob("${9BAD}/x")[0])


class TextHealth(unittest.TestCase):
    def test_the_counters_gate_c_counts(self):
        health = kc.text_health("ok \ufffd plain\x00word NaN and inf")
        self.assertEqual(health["replacement"], 1)
        self.assertEqual(health["control"], 1)
        self.assertEqual(health["nan_words"], 2)
        self.assertEqual(kc.text_health("2, 3, 5, 7")["replacement"], 0)

    def test_an_ordinary_english_word_is_not_a_nan_word(self):
        """The Gate refused a healthy general answer because "inf" sits inside "information".

        `run/20261228-104405`: `s8b1_general_baseline` answered pass@1 1.0 / 破綻 0 and the Gate still closed with
        "the general answer carries mojibake 0, control 0, NaN words 1".  The runner's own sanity gate asks for the
        *word* (logs/tmp/gatec_step1/run_gatec_step1.sh:1392 and :1545 use `\\b(nan|inf|infinity)\\b`), so this
        reader has to count the same way."""
        sentence = ("A byte is a unit of digital information that typically consists of eight bits. It is commonly "
                    "used to represent a single character, such as a letter or number, in computer systems.")
        self.assertEqual(kc.text_health(sentence)["nan_words"], 0)
        self.assertEqual(kc.text_health(sentence)["replacement"], 0)
        for probe, want in (("NaN", 1), ("inf", 1), ("float('inf')", 1), ("nan out of range", 1),
                            ("Infinity", 1), ("information", 0), ("inference", 0), ("Nancy", 0),
                            ("the bank is infinite", 0)):
            self.assertEqual(kc.text_health(probe)["nan_words"], want, probe)

    def test_primes_are_counted_from_the_first_number(self):
        self.assertEqual(kc.first_primes(6), [2, 3, 5, 7, 11, 13])
        self.assertTrue(kc.is_prime_prefix(kc.number_list("2, 3, 5"), 3))
        self.assertFalse(kc.is_prime_prefix(kc.number_list("3, 5, 7"), 3))
        self.assertEqual(kc.number_list("2, 3, 5 and then prose"), [2, 3, 5])


class ReloadBody(unittest.TestCase):
    def test_the_manifests_list_is_one_word_or_null(self):
        body, why = kc.reload_request("a.manifest:b.manifest")
        self.assertEqual(why, "")
        self.assertEqual(body, {"manifests": "a.manifest:b.manifest"})
        body, _ = kc.reload_request(None)
        self.assertEqual(body, {"manifests": None})
        self.assertEqual(kc.reload_request("a.manifest: b.manifest")[0], None)
        self.assertEqual(kc.reload_request("a", timeout_s=-1)[0], None)

    def test_the_command_survives_a_paste_into_a_shell(self):
        line = kc.republish_command("http://127.0.0.1:8010/", "a.manifest:b.manifest")
        self.assertIn("-X POST \"http://127.0.0.1:8010/v1/l4/catalog/reload\"", line)
        self.assertTrue(line.endswith("-d '{\"manifests\": \"a.manifest:b.manifest\"}'"), line)

    def test_a_catalog_list_is_read_as_the_boot_reads_it(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        path = os.path.join(room, "boot.list")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("a.manifest:b.manifest\n")
        self.assertEqual(kc.read_catalog_list(path), (["a.manifest", "b.manifest"], ""))
        self.assertEqual(kc.read_catalog_list(os.path.join(room, "nope.list"))[0], None)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("   \n")
        self.assertEqual(kc.read_catalog_list(path), ([], ""))


class MotherReadOnly(unittest.TestCase):
    def test_a_moved_file_is_named(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        path = os.path.join(room, "mother.gguf")
        with open(path, "wb") as fh:
            fh.write(b"0123456789")
        before = kc.snapshot_paths([path])
        self.assertEqual(kc.verify_unchanged(before), [])
        with open(path, "wb") as fh:
            fh.write(b"0123456789x")
        problems = kc.verify_unchanged(before)
        self.assertEqual(len(problems), 2, problems)          # the size and the mtime both moved
        self.assertTrue(all(one.startswith(path) for one in problems), problems)
        self.assertTrue(any("size moved 10 -> 11" in one for one in problems), problems)

    def test_a_vanished_file_is_named(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        path = os.path.join(room, "mother.gguf")
        with open(path, "wb") as fh:
            fh.write(b"abc")
        before = kc.snapshot_paths([path])
        os.remove(path)
        self.assertTrue(kc.verify_unchanged(before))


if __name__ == "__main__":
    unittest.main(verbosity=2)
