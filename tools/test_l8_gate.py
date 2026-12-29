#!/usr/bin/env python3
"""Step 8b-1's quality gate (tools/l8_gate.py): a catalog only appears on the far side of a yes.

The cut-based class asks the tier's own writer for one real fork -- two bank sets, three seats -- and then walks
the gate through the answers a pilot could bring back: a clean pass, a coding regression, a general answer with
mojibake in it, a seat line that seals a CRC nobody staged, and a ledger the drive has forgotten.  A refusal has
to leave the output directory empty: a gate that writes its catalog on the way past "no" was never closed.

Nothing here needs a GPU, a real model, or the production endpoint.
"""
import json
import os
import shlex
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l8_contract as kc  # noqa: E402
import l8_fork as lf  # noqa: E402
import l8_gate as lg  # noqa: E402
import l8_teacher as lt  # noqa: E402
from test_l8_fork import (BANK_SPLIT, HAVE_WRITER, L7_ADOPT, ROOT, _cleanup, _tmp, portrait_for, seats_doc,  # noqa: E402
                          write_q8_mother)

CHECK_INPUTS = os.path.join(ROOT, "logs", "tmp", "gatec_step1", "check_inputs.py")
HAVE_CHECKER = os.path.isfile(CHECK_INPUTS)
PAIRS = [(2, 0), (2, 1), (0, 3)]
MOJIBAKE = "\ufffd"


def grade_doc(questions, passed, answered=None, broken=0, cut=0, rows=None):
    """A coding-set grade in the shape `l8_teacher.grade` answers."""
    questions = int(questions)
    return {"stage": lt.STAGE, "questions": questions,
            "answered": questions if answered is None else int(answered), "passed": int(passed),
            "cut": int(cut), "broken": int(broken),
            "pass_at_1": round(int(passed) / float(questions), 6) if questions else 0.0,
            "rows": rows if rows is not None else []}


def general_grade_doc(text, item_id="primes-20"):
    """The general set graded by hand from one answer: the gate reads the counters, not the prose."""
    health = kc.text_health(text)
    rows = [{"id": item_id, "ok": not (health["replacement"] or health["control"]), "why": "",
             "answered": True, "cut": False, "broken": bool(health["replacement"] or health["control"]),
             "chars": len(text), "finish": "stop", "health": health}]
    passed = 1 if rows[0]["ok"] else 0
    return grade_doc(1, passed, answered=1, broken=1 - passed, rows=rows)


def read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def prime_answer_text(count):
    return ", ".join(str(one) for one in kc.first_primes(count))


@unittest.skipUnless(HAVE_WRITER, "the gate reads the banks a real cut left behind")
class OneCut(unittest.TestCase):
    """The gate over one honest fork: 3 seats, 2 bank sets, and the answers a pilot hands back."""

    @classmethod
    def setUpClass(cls):
        cls.room = _tmp("l8gate-")
        cls.mother = write_q8_mother(os.path.join(cls.room, "mother.gguf"))
        cls.portrait_path = os.path.join(cls.room, "portrait.json")
        kc.dump_json(cls.portrait_path, portrait_for(cls.mother))
        cls.seats_path = os.path.join(cls.room, "seats.json")
        kc.dump_json(cls.seats_path, seats_doc(PAIRS))
        cls.out = os.path.join(cls.room, "out")
        cls.graduates = os.path.join(cls.out, "graduates.txt")
        cls.meta = os.path.join(cls.out, "meta.json")
        cls.saved_env = dict(os.environ)
        os.environ["ZB128_L8_OUT"] = cls.out
        os.environ["ZB128_L8_STAGING"] = os.path.join(cls.out, "l8fork-staging.gguf")
        os.environ["ZB128_HDD"] = os.path.join(cls.room, "hdd")
        rc = lf.main(["--seats", cls.seats_path, "--mother-gguf", cls.mother["path"], "--mother-hint",
                      cls.portrait_path, "--out-dir", cls.out, "--model-id-base", "l8gate", "--bank-split",
                      BANK_SPLIT, "--l7-adopt", L7_ADOPT, "--graduates-out", cls.graduates,
                      "--meta-out", cls.meta])
        if rc != 0:
            raise RuntimeError("the fork refused before the gate could read it (rc=%d)" % rc)
        meta, why = kc.load_json(cls.meta)
        if meta is None:
            raise RuntimeError("no fork meta: %s" % why)
        cls.ledgers = [one["ledger_path"] for one in meta["sets"]]
        # the boot catalog already carries one of these ledgers: the coding catalog has to be the boot list plus
        # the other one, so a list nobody meant to drop cannot quietly disappear
        cls.boot = os.path.join(cls.room, "boot.list")
        with open(cls.boot, "w", encoding="utf-8") as fh:
            fh.write(cls.ledgers[0] + "\n")
        cls.coding_before = os.path.join(cls.room, "coding_before.json")
        cls.coding_after = os.path.join(cls.room, "coding_after.json")
        cls.general_before = os.path.join(cls.room, "general_before.json")
        cls.general_after = os.path.join(cls.room, "general_after.json")
        kc.dump_json(cls.coding_before, grade_doc(14, 10))
        kc.dump_json(cls.coding_after, grade_doc(14, 10))
        kc.dump_json(cls.general_before, general_grade_doc(prime_answer_text(20)))
        kc.dump_json(cls.general_after, general_grade_doc(prime_answer_text(20)))

    @classmethod
    def tearDownClass(cls):
        os.environ.clear()
        os.environ.update(cls.saved_env)
        _cleanup(cls.room)

    # ------------------------------------------------------------------ the machinery of one gate run
    def gate(self, extra=(), name="gate", fork_meta=None, graduates=None):
        import contextlib
        import io
        out_dir = os.path.join(self.room, name)
        argv = ["--fork-meta", fork_meta if fork_meta is not None else self.meta,
                "--graduates", graduates if graduates is not None else self.graduates,
                "--coding-before", self.coding_before, "--coding-after", self.coding_after,
                "--normal-catalog", self.boot, "--out-dir", out_dir] + list(extra)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = lg.main(argv)
        lines = buffer.getvalue().strip().splitlines()
        return rc, (json.loads(lines[-1]) if lines else {}), out_dir

    def rewrite(self, name, text):
        path = os.path.join(self.room, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text)
        return path

    def rewrite_meta(self, name, mutate):
        meta, _why = kc.load_json(self.meta)
        mutate(meta)
        path = os.path.join(self.room, name)
        kc.dump_json(path, meta)
        return path

    def assert_refused(self, rc, report, out_dir, phrase):
        joined = " / ".join(report.get("refusals") or [])
        self.assertEqual(rc, 1, report)
        self.assertFalse(report["ok"], report)
        self.assertIn(phrase, joined, report)
        self.assertEqual(self.catalog_files(out_dir), [], "a refusal wrote %r" % (report,))
        self.assertNotIn("catalog", report, report)

    @staticmethod
    def catalog_files(out_dir):
        return sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else []

    # ------------------------------------------------------------------ the gate opens
    def test_a_clean_gate_opens_and_writes_exactly_four_files(self):
        rc, report, out_dir = self.gate()
        self.assertEqual(rc, 0, report)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["refusals"], [], report)
        self.assertEqual(self.catalog_files(out_dir),
                         sorted([lg.CATALOG_NORMAL, lg.CATALOG_CODING, lg.COMMAND_CODING, lg.COMMAND_NORMAL]))

    def test_the_coding_catalog_is_the_boot_list_plus_the_new_seats(self):
        _rc, report, out_dir = self.gate()
        catalog = report["catalog"]
        self.assertEqual(catalog["new"], [self.ledgers[1]], catalog)
        self.assertEqual(catalog["normal"], [self.ledgers[0]], catalog)
        self.assertEqual(catalog["coding"], [self.ledgers[0], self.ledgers[1]], catalog)
        self.assertEqual(catalog["missing"], [], catalog)
        with open(os.path.join(out_dir, lg.CATALOG_NORMAL), encoding="utf-8") as fh:
            self.assertEqual(fh.read().strip(), self.ledgers[0])
        with open(os.path.join(out_dir, lg.CATALOG_CODING), encoding="utf-8") as fh:
            self.assertEqual(fh.read().strip(), ":".join([self.ledgers[0], self.ledgers[1]]))

    def test_the_command_survives_a_paste_and_names_the_reload_route(self):
        _rc, report, out_dir = self.gate()
        with open(os.path.join(out_dir, lg.COMMAND_CODING), encoding="utf-8") as fh:
            line = fh.read().strip()
        self.assertTrue(line.startswith("curl -sS -X POST "), line)
        self.assertIn("/v1/l4/catalog/reload", line)
        argv = shlex.split(line)                       # one long -d payload, not three words the reader refuses
        self.assertEqual(argv[argv.index("-d") + 1], json.dumps({"manifests": report["catalog"]["coding"][0]
                                                                + ":" + report["catalog"]["coding"][1]},
                                                                sort_keys=True))
        self.assertNotIn("--deploy", line)

    def test_nothing_was_applied_and_the_note_says_who_fires_it(self):
        rc, report, _out = self.gate()
        self.assertFalse(report["applied"], "a pilot gets switched in by a person, once")
        self.assertIn("FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1", report["note"], report)
        self.assertIn(lg.COMMAND_CODING, report["note"], report)

    def test_the_gate_sees_both_banks_and_seals_nothing_them_with(self):
        rc, report, _out = self.gate()
        sealed = [one for one in report["banks"] if one.endswith(".bank128")]
        self.assertEqual(len(sealed), 2, report["banks"])
        for path in report["banks"]:
            self.assertTrue(os.path.isfile(path), path)

    @unittest.skipUnless(HAVE_CHECKER, "the whitelist reader lives beside the tier's own writer")
    def test_the_harness_whitelist_reader_passes_everything_this_run_produced(self):
        rc, report, _out = self.gate(["--check-inputs", CHECK_INPUTS])
        self.assertEqual(rc, 0, report)
        self.assertTrue(report["check_inputs"]["ran"], report)
        self.assertTrue(report["check_inputs"]["ok"], report["check_inputs"])

    def test_a_dry_run_opens_the_gate_and_still_writes_nothing(self):
        rc, report, out_dir = self.gate(["--dry-run"], name="gate_dry")
        self.assertEqual(rc, 0, report)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["catalog"]["written"], [], report)
        self.assertEqual(self.catalog_files(out_dir), [])
        self.assertEqual(report["catalog"]["coding"], [self.ledgers[0], self.ledgers[1]])

    def test_a_json_out_is_the_same_report_the_stdout_carried(self):
        out_dir = os.path.join(self.room, "gate_json")
        json_out = os.path.join(self.room, "gate.json")
        rc, report, _out = self.gate(["--json-out", json_out], name="gate_json")
        self.assertEqual(rc, 0, report)
        written, why = kc.load_json(json_out)
        self.assertEqual(why, "")
        self.assertEqual(written["stage"], report["stage"])
        self.assertEqual(written["refusals"], [])
        self.assertTrue(os.path.isdir(out_dir))

    # ------------------------------------------------------------------ quality refusals
    def test_a_coding_regression_refuses(self):
        kc.dump_json(self.coding_after, grade_doc(14, 9))
        try:
            rc, report, out_dir = self.gate(name="gate_fell")
        finally:
            kc.dump_json(self.coding_after, grade_doc(14, 10))
        self.assert_refused(rc, report, out_dir, "coding pass@1 fell from")

    def test_a_coding_grade_below_the_floor_refuses(self):
        rc, report, out_dir = self.gate(["--min-pass-at-1", "0.9"], name="gate_floor")
        self.assert_refused(rc, report, out_dir, "below the floor")

    def test_a_question_the_fork_never_answered_refuses(self):
        kc.dump_json(self.coding_after, grade_doc(14, 10, answered=13, broken=1))
        try:
            rc, report, out_dir = self.gate(name="gate_unanswered")
        finally:
            kc.dump_json(self.coding_after, grade_doc(14, 10))
        self.assert_refused(rc, report, out_dir, "left 1 coding question(s) unanswered of 14")

    def test_a_general_answer_carrying_mojibake_refuses(self):
        kc.dump_json(self.general_after, general_grade_doc("2, 3, 5, %s%s" % (MOJIBAKE, MOJIBAKE)))
        try:
            rc, report, out_dir = self.gate(["--general-before", self.general_before,
                                             "--general-after", self.general_after], name="gate_mojibake")
        finally:
            kc.dump_json(self.general_after, general_grade_doc(prime_answer_text(20)))
        self.assert_refused(rc, report, out_dir, "carries mojibake 2")

    def test_a_general_side_on_its_own_refuses(self):
        rc, report, out_dir = self.gate(["--general-after", self.general_after], name="gate_one_sided")
        self.assert_refused(rc, report, out_dir, "graded on both sides, or on neither")

    # ------------------------------------------------------------------ byte and document refusals
    def test_a_seat_line_that_seals_a_crc_the_fork_never_staged_refuses(self):
        """The header comments name `crc64=` too, so only a seat line may be touched."""
        lines = read_text(self.graduates).splitlines()
        seats = [idx for idx, one in enumerate(lines) if one.startswith("layer=")]
        self.assertEqual(len(seats), 3, lines)
        at, line = seats[0], lines[seats[0]]
        head, value = line.split("crc64=", 1)
        sealed = value.split()[0]
        self.assertTrue(sealed.startswith("0x") and len(sealed) == 18, sealed)
        flipped = "0x" + ("1" if sealed[2] == "0" else "0") + sealed[3:]
        lines[at] = head + "crc64=" + flipped + value[len(sealed):]
        path = self.rewrite("tampered.txt", "\n".join(lines) + "\n")
        rc, report, out_dir = self.gate(graduates=path, name="gate_crc")
        self.assert_refused(rc, report, out_dir, "the fork staged")

    def test_a_row_sealed_but_never_seated_refuses(self):
        """Drop the seat line for row 3: the row is cut and sealed in the `.idx`, and nobody seats it."""
        lines = [one for one in read_text(self.graduates).splitlines()
                 if not (one.startswith("layer=") and " row=3 " in one)]
        self.assertEqual(len([one for one in lines if one.startswith("layer=")]), 2, lines)
        path = self.rewrite("one_row_short.txt", "\n".join(lines) + "\n")
        rc, report, out_dir = self.gate(graduates=path, name="gate_unseated")
        self.assert_refused(rc, report, out_dir, "staged and sealed but never seated")

    def test_a_seat_line_for_a_row_this_fork_never_staged_refuses(self):
        """One more seat -- layer 1 expert 1 -- that this fork never staged, sealed on a bank it did cut."""
        lines = [one for one in read_text(self.graduates).splitlines() if one]
        bank = [one.split("bank=", 1)[1].split()[0] for one in lines if one.startswith("layer=")][0]
        ghost = kc.graduates_line({"layer": 1, "expert": 1, "row": 5, "organ": "ghost-r5", "gen": 1,
                                   "crc64": "0x" + "0" * 16, "bank": bank, "tag": "GGUF_ROW"})
        path = self.rewrite("ghost_row.txt", "\n".join(lines + [ghost]) + "\n")
        rc, report, out_dir = self.gate(graduates=path, name="gate_ghost")
        self.assert_refused(rc, report, out_dir, "which this fork never staged")

    def test_a_ledger_the_drive_has_forgotten_refuses(self):
        def move(meta):
            meta["sets"][0]["ledger_path"] = os.path.join(self.room, "gone.manifest")
        path = self.rewrite_meta("moved_ledger.json", move)
        rc, report, out_dir = self.gate(fork_meta=path, name="gate_ledger")
        self.assert_refused(rc, report, out_dir, "which is not on the drive")

    def test_a_catalog_that_would_boot_a_missing_ledger_refuses(self):
        with open(self.boot, "w", encoding="utf-8") as fh:
            fh.write(os.path.join(self.room, "gone-on-disk.manifest") + "\n")
        try:
            rc, report, out_dir = self.gate(["--normal-catalog", self.boot], name="gate_missing_boot")
        finally:
            with open(self.boot, "w", encoding="utf-8") as fh:
                fh.write(self.ledgers[0] + "\n")
        self.assert_refused(rc, report, out_dir, "which the drive does not answer")

    def test_a_missing_meta_refuses_and_a_missing_graduates_refuses(self):
        rc, report, out_dir = self.gate(fork_meta=os.path.join(self.room, "no-meta.json"), name="gate_no_meta")
        self.assert_refused(rc, report, out_dir, "cannot be read")
        rc, report, out_dir = self.gate(graduates=os.path.join(self.room, "no-grad.txt"), name="gate_no_grad")
        self.assert_refused(rc, report, out_dir, "cannot be read")

    def test_a_meta_that_names_no_sets_refuses(self):
        path = os.path.join(self.room, "empty_sets.json")
        kc.dump_json(path, {"stage": lf.STAGE, "ok": True, "sets": []})
        rc, report, out_dir = self.gate(fork_meta=path, name="gate_no_sets")
        self.assert_refused(rc, report, out_dir, "answers no bank sets")


class Grades(unittest.TestCase):
    """The two spellings of a grade, and the counters the gate refuses on."""

    def setUp(self):
        self.room = _tmp("l8gategrade-")
        self.addCleanup(_cleanup, self.room)

    def test_a_grade_summary_is_read_as_it_stands(self):
        path = os.path.join(self.room, "g.json")
        kc.dump_json(path, grade_doc(4, 3))
        got, why = lg.load_grade(path, "coding")
        self.assertEqual(why, "")
        self.assertEqual(got["pass_at_1"], 0.75)

    def test_a_responses_file_and_a_summary_are_one_fact(self):
        """One answer per question of the set: the answers file and the summary mark the same sheet."""
        answers = [{"id": "primes-20", "content": prime_answer_text(20), "finish_reason": "stop"},
                   {"id": "primes-10", "content": prime_answer_text(10), "finish_reason": "stop"},
                   {"id": "primes-30", "content": prime_answer_text(30), "finish_reason": "stop"},
                   {"id": "plain-greeting", "content": "hello there"},
                   {"id": "plain-unit-note", "content": "A byte is eight bits. It is the smallest unit an API can "
                                                        "hand over."},
                   {"id": "plain-recap", "content": "the cache is warm"}]
        path = os.path.join(self.room, "answers.jsonl")
        lt._write_jsonl(path, answers)
        got, why = lg.load_grade(path, "general")
        self.assertEqual(why, "")
        self.assertEqual(got["questions"], 6, got)
        self.assertEqual(got["answered"], 6, got)
        self.assertEqual(got["pass_at_1"], 1.0, got)
        straight = lt.grade(lt.load_items(lt.set_path("general")), answers)
        self.assertEqual(got["pass_at_1"], straight["pass_at_1"], "the two spellings are one fact")

    def test_a_json_that_is_neither_a_grade_nor_a_responses_file_refuses(self):
        path = os.path.join(self.room, "other.json")
        kc.dump_json(path, {"hello": "world"})
        got, why = lg.load_grade(path, "coding")
        self.assertIsNone(got)
        self.assertIn("neither a grade summary", why)

    def test_a_missing_responses_file_refuses_instead_of_tracing_back(self):
        got, why = lg.load_grade(os.path.join(self.room, "gone.jsonl"), "coding")
        self.assertIsNone(got)
        self.assertIn("cannot be read", why)

    def test_a_missing_summary_refuses(self):
        got, why = lg.load_grade(os.path.join(self.room, "gone.json"), "coding")
        self.assertIsNone(got)
        self.assertTrue(why, why)

    def test_the_health_counters_are_summed_over_the_rows(self):
        summary = general_grade_doc("2, 3, 5, %s" % MOJIBAKE)
        totals = lg.health_of(summary)
        self.assertEqual(totals["replacement"], 1, totals)
        self.assertEqual(totals["broken"], 1, totals)
        self.assertEqual(lg.health_of(None)["answered"], 0)

    def test_a_grade_without_both_sides_refuses(self):
        class _Args(object):
            min_pass_at_1 = 0.0

        ok, reasons = lg.decide(None, grade_doc(4, 3), None, None, _Args())
        self.assertFalse(ok)
        self.assertIn("the coding set was not graded on both sides", reasons)

    def test_a_clean_pair_opens_the_quality_question(self):
        class _Args(object):
            min_pass_at_1 = 0.0

        ok, reasons = lg.decide(grade_doc(4, 3), grade_doc(4, 4), None, None, _Args())
        self.assertTrue(ok, reasons)


class Catalogs(unittest.TestCase):
    """The staging of the two lists, asked directly."""

    def setUp(self):
        self.room = _tmp("l8gatecat-")
        self.addCleanup(_cleanup, self.room)

    def test_no_boot_list_and_no_new_seat_refuses(self):
        out, why = lg.stage_catalogs("", [], self.room, lg.DEFAULT_BASE_URL, False)
        self.assertIsNone(out)
        self.assertIn("would be empty", why)

    def test_a_new_ledger_the_drive_does_not_answer_refuses(self):
        ledger = os.path.join(self.room, "gone.manifest")
        out, why = lg.stage_catalogs("", [ledger], self.room, lg.DEFAULT_BASE_URL, False)
        self.assertIsNone(out)
        self.assertIn("which the drive does not answer", why)

    def test_a_boot_list_that_is_not_there_refuses(self):
        out, why = lg.stage_catalogs(os.path.join(self.room, "nope.list"), [], self.room, lg.DEFAULT_BASE_URL,
                                     False)
        self.assertIsNone(out)
        self.assertIn("cannot be read", why)

    def test_a_passing_pair_writes_the_lists_under_the_default_url(self):
        ledger = os.path.join(self.room, "seat.manifest")
        with open(ledger, "w", encoding="utf-8") as fh:
            fh.write("{}\n")
        out, why = lg.stage_catalogs("", [ledger], os.path.join(self.room, "cat"), "http://127.0.0.1:8010", False)
        self.assertEqual(why, "", out)
        self.assertEqual(len(out["written"]), 4, out)
        with open(os.path.join(self.room, "cat", lg.COMMAND_CODING), encoding="utf-8") as fh:
            command = fh.read().strip()
        self.assertIn('"http://127.0.0.1:8010/v1/l4/catalog/reload"', command)
        self.assertIn(ledger, command)
        with open(os.path.join(self.room, "cat", lg.COMMAND_NORMAL), encoding="utf-8") as fh:
            back_out = fh.read().strip()
        self.assertNotIn(ledger, back_out, "the normal command goes back to the list the engine booted with")

    def test_an_empty_normal_list_asks_the_endpoint_for_what_it_started_with(self):
        ledger = os.path.join(self.room, "seat.manifest")
        with open(ledger, "w", encoding="utf-8") as fh:
            fh.write("{}\n")
        command = kc.republish_command("http://127.0.0.1:8010", None)
        self.assertIn("-d '{\"manifests\": null}'", command, command)


class Seats(unittest.TestCase):
    """The seat table behind the byte check, asked directly."""

    def test_a_row_under_another_layers_set_refuses(self):
        meta = {"sets": [{"layer": 2, "asset_prefix": "p", "model_id": "m", "ledger_path": "l",
                          "rows": {"5": {"layer": 7, "expert": 1, "crc64": "ab"}}}]}
        seats, why = lg.normalize_seats(meta)
        self.assertIsNone(seats)
        self.assertIn("belongs to layer 7", why)

    def test_string_and_integer_row_keys_are_one_fact(self):
        meta = {"sets": [{"layer": 2, "asset_prefix": "p", "model_id": "m", "ledger_path": "l",
                          "rows": {"11": {"layer": 2, "expert": 3, "crc64": "AB"}}}]}
        seats, why = lg.normalize_seats(meta)
        self.assertEqual(why, "")
        self.assertEqual(seats[11]["crc64"], "ab", "a CRC read as upper case is the same seal")

    def test_a_meta_without_sets_answers_no_seats(self):
        seats, why = lg.normalize_seats({"sets": []})
        self.assertEqual(seats, {})
        self.assertEqual(why, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
