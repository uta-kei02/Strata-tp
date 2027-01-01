"""Step 8b-3's online idle distiller (tools/l8b2_online_idle.py), on the CPU alone.

No server is started and no card is asked for anything: the CLI is driven to `--dry-run`, which answers the whole
cycle plan without touching a port, and the helpers that decide whether a cycle may call itself a pass are walked
through every quiet way an online run can fail.  The three things these tests exist to protect are the ones the
offline shape could not answer at all: that `fired` (not `rows`, not `noted`) is what proves a difference rode on an
answer (logs/work.log:20217-20220), that a window hand-over names the leaves it closed rather than the ones it
opened, and that `ok` means the process at the end is the process that was asked at the start.
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l8b2_distill as b2         # noqa: E402
import l8_teacher as lt           # noqa: E402
import l8b2_pilot as pilot        # noqa: E402  (the helpers the online cycle borrows, verbatim)
import l8b2_online_idle as oi     # noqa: E402

RUNNER = os.path.join(HERE, "l8b2_online_idle.py")


def _tmp(prefix="l8b2o-"):
    base = os.environ.get("STRATA_TEST_TMPDIR") or None
    return tempfile.mkdtemp(prefix=prefix, dir=base) if base else tempfile.mkdtemp(prefix=prefix)


def run_cli(*extra):
    return subprocess.run([sys.executable, RUNNER] + list(extra), capture_output=True, text=True, timeout=900)


class ThePlan(unittest.TestCase):
    def test_a_dry_run_names_the_cycle_and_touches_nothing(self):
        out_dir = os.path.join(_tmp("l8b2o-dry-"), "never-created")
        done = run_cli("--dry-run", "--out-dir", out_dir, "--seat", "24:370,15:494", "--rows", "256")
        self.assertEqual(done.returncode, 0, done.stderr[-500:])
        doc = json.loads(done.stdout)
        self.assertEqual(doc["step"], "8b-3.online_idle")
        self.assertTrue(doc["ok"], doc.get("dry_run_problems"))
        self.assertEqual(doc["seats"], ["24:370", "15:494"], "seats are a comma list and stay one")
        self.assertEqual(doc["missing"], [], "a path the cycle needs is not there: %s" % doc["missing"])
        self.assertEqual(doc["dry_run_problems"], [],
                         "a plan with no solver interpreter is not a plan: %s" % doc["dry_run_problems"])
        self.assertTrue(doc.get("solver_python", {}).get("path"), "the solver needs an interpreter that imports torch")
        self.assertFalse(os.path.exists(out_dir), "--dry-run created %s" % out_dir)
        joined = "\n".join(doc["cycle"])
        for word in ("/v1/l8/tap", "/v1/l2/fold", "--make-base", "memory.free"):
            self.assertIn(word, joined, "the plan does not say what it will do about %s" % word)
        self.assertNotIn("8010", joined, "production's port must never be part of an online cycle")
        self.assertEqual(doc["port"], 8002)

    def test_a_stage_that_cannot_reload_is_refused_before_it_boots(self):
        done = run_cli("--dry-run", "--boot", "--out-dir", os.path.join(_tmp("l8b2o-stage-"), "x"),
                       "--install-stage")
        doc = json.loads(done.stdout)
        self.assertEqual(doc["binaries"]["ship_md5"], oi.SHIP_MD5_WANTED, "the shipping binary moved")
        self.assertEqual(doc["binaries"]["stage_md5"], oi.STAGE_MD5_WANTED,
                         "the stage leaf follows build_sm75, so Gate B moving is what moves it")
        self.assertEqual([one for one in doc["missing"] if "reload build" in one], [],
                         "a --boot run against the Gate B stage should not refuse itself: %s" % doc["missing"])

    def test_a_missing_set_is_a_plan_problem_not_a_maybe(self):
        out_dir = os.path.join(_tmp("l8b2o-miss-"), "x")
        done = run_cli("--dry-run", "--out-dir", out_dir, "--coding-set", "/nonexistent/set.jsonl")
        self.assertEqual(done.returncode, 1, done.stdout[-300:])
        doc = json.loads(done.stdout)
        self.assertFalse(doc["ok"])
        self.assertIn("coding set", doc["missing"])


class Doors(unittest.TestCase):
    def test_the_fold_bodies_say_swap_and_the_way_back(self):
        self.assertEqual(oi.fold_ask("status"), {"action": "status"})
        self.assertEqual(oi.fold_ask("reload", "/run/fold_source_online.txt"),
                         {"action": "reload", "ledger": "/run/fold_source_online.txt"})
        self.assertEqual(oi.fold_ask("reload"), {"action": "reload"},
                         "no ledger is the rollback, so an empty ledger key would be a different ask")
        self.assertEqual(oi.tap_ask("rotate"), {"action": "rotate"})

    def test_ports_are_read_out_of_the_url_not_guessed(self):
        self.assertEqual(oi.port_of("http://127.0.0.1:8002"), 8002)
        self.assertEqual(oi.port_of("http://localhost:8002/"), 8002)
        self.assertEqual(oi.port_of("http://127.0.0.1"), 80)
        self.assertEqual(oi.port_of("http://127.0.0.1:abc"), 0)


def self_clean():
    """A cycle in which everything the runner can check, checked out.

    The key set here is main()'s, not an idea of it: every entry judge() reads has to be a document main() really
    writes.  `apply` / `rollback` were once spelled here while the run kept them in locals, the two confirm asks keep
    their problems in `*_meta` (ask_texts answers (texts, meta)), and `--boot` hands its stage back into
    `stage_stop` - a stage left holding the GPU is the failure the desk of 2026-12-29 actually had."""
    empty = {"problems": [], "ok": True}
    return {"dry_run": False, "startup_problems": [], "tap_door": dict(empty), "windows": {"1": dict(empty)},
            "idle": dict(empty), "distill": dict(empty), "apply": dict(empty), "rollback": dict(empty),
            "coding": dict(empty), "fired": dict(empty), "same_process": dict(empty),
            "confirm_before_meta": dict(empty), "confirm_after_meta": dict(empty), "final_health": dict(empty),
            "stage_stop": dict(empty)}


class Windows(unittest.TestCase):
    def test_one_window_is_named_and_never_a_whole_directory(self):
        self.assertEqual(oi.window_glob("/tap", 0), "/tap/l8tap-dim*-card*.bin",
                         "generation 0 keeps the leaf name every reader already knows")
        self.assertEqual(oi.window_glob("/tap", 2), "/tap/l8tap-dim*-g2-card*.bin")
        self.assertNotEqual(oi.window_glob("/tap", 1), oi.window_glob("/tap", 2),
                            "two windows that gather the same leaves train on the pass before them")

    def test_a_rotate_answer_reports_the_window_it_closed_and_the_one_it_opened(self):
        answer = {"ok": True, "action": "rotate", "closed": 1110, "gen": 1, "armed": 1, "records": 1110,
                  "seat_0": "24:370:555:1493", "seat_1": "15:494:0:2048",
                  "file_0": "/tap/l8tap-dim2560-g1-card0.bin", "file_1": "/tap/l8tap-dim2560-g1-card1.bin",
                  "next_gen": 2, "next_file_0": "/tap/l8tap-dim2560-g2-card0.bin"}
        self.assertEqual(oi.seat_counts(answer), {"24:370": 555, "15:494": 0},
                         "a seat with budget left and no rows is 0, and that is a fact about the prompt")
        self.assertEqual(oi.window_leaves(answer, "file_"),
                         ["/tap/l8tap-dim2560-g1-card0.bin", "/tap/l8tap-dim2560-g1-card1.bin"],
                         "the solver must be handed the closed window's leaves")
        self.assertEqual(oi.window_leaves(answer, "next_file_"), ["/tap/l8tap-dim2560-g2-card0.bin"],
                         "... and not the ones this cycle will tap next")

    def test_a_window_that_recorded_nothing_is_a_problem_not_an_empty_pass(self):
        # the bug that started all this: a 64-byte header and nothing to train on (logs/work.log:20211-20215)
        self.assertEqual(oi.window_problems(1110, 1, "the forward pass"), [])
        self.assertEqual(oi.window_problems("1110", 1, "the forward pass"), [])
        quiet = oi.window_problems(0, 1, "the forward pass")
        self.assertEqual(len(quiet), 1, "a window with no rows has to say so, and only once")
        self.assertIn("64-byte header", quiet[0])
        self.assertEqual(len(oi.window_problems(None, 3, "after the hinted pass")), 1)
        self.assertEqual(len(oi.window_problems("many", 3, "after the hinted pass")), 1,
                         "a window that cannot answer how many rows it closed is not a window")
        doc = self_clean()
        doc["windows"]["1"] = {"gen": 1, "closed_rows": 0, "problems": quiet}
        self.assertFalse(oi.judge(doc)["ok"], "0 rows handed to the solver is a run that distilled nothing")


class IdleWindow(unittest.TestCase):
    def test_the_window_is_proven_on_both_halves(self):
        good = oi.idle_proof(200, {"ok": True}, 9_000)
        self.assertTrue(good["server_up"] and good["fold_door_ok"])
        self.assertEqual(good["problems"], [])

        tight = oi.idle_proof(200, {"ok": True}, oi_b2_floor() - 1)
        self.assertTrue(tight["problems"], "the card is what guard 2 fails closed on")
        self.assertIn("1536", " ".join(tight["problems"]))

        dark = oi.idle_proof(0, {"ok": True}, 9_000)
        self.assertTrue(any("/health" in one for one in dark["problems"]),
                        "a server that stopped answering is not an idle window, it is an outage")
        silent = oi.idle_proof(200, {"ok": False, "why": "the door is shut"}, 9_000)
        self.assertTrue(silent["problems"], "no quiet boundary, no reload")
        blind = oi.idle_proof(200, {"ok": True}, None)
        self.assertTrue(any("nvidia-smi" in one for one in blind["problems"]))


def oi_b2_floor():
    return b2.VRAM_FLOOR_MIB


class ItFired(unittest.TestCase):
    def test_a_registered_ledger_and_a_fired_difference_are_two_facts(self):
        grown = oi.fired_delta({"fired": 12, "fired_rows": 40}, {"fired": 57, "fired_rows": 190})
        self.assertEqual(grown["delta"], 45)
        self.assertEqual(grown["problems"], [])

        flat = oi.fired_delta({"fired": 12, "fired_rows": 40}, {"fired": 12, "fired_rows": 40})
        self.assertTrue(flat["problems"],
                        "rows=1 noted=1 with fired unmoved is a door that opened onto a wall")

        back = oi.fired_delta({"fired": 12}, {"fired": 4})
        self.assertTrue(any("backwards" in one for one in back["problems"]),
                        "a live counter that went down is a process that was replaced")

        junk = oi.fired_delta({"fired": "many"}, {"fired": 3})
        self.assertTrue(junk["problems"])

    def test_a_fired_that_will_not_move_says_which_door_was_shut(self):
        """`fired 0` with a seated ledger was the desk run's dead end: two different faults, one sentence."""
        shut = oi.fired_delta({"fired": 0, "fired_rows": 0},
                              fold_status(1, rows=1, fired=0, fired_rows=0, arena_seats=0, no_mirror=0))
        self.assertTrue(any("0 arena seat" in one and "FNX_PF_DELTA_FOLD_SEAT" in one for one in shut["problems"]),
                        "a plan that folded nothing at all has to name the stream floor / seat door, not just the "
                        "flat counter (logs/tmp/s8b3_online/run.json)")

        mirror = oi.fired_delta({"fired": 0, "fired_rows": 0},
                               fold_status(1, rows=1, fired=0, fired_rows=0, arena_seats=0, no_mirror=1))
        self.assertTrue(any("refused 1 streamed" in one for one in mirror["problems"]),
                        "a streamed row refused for want of a base mirror is a different fault, and is named as one")

        riding = oi.fired_delta({"fired": 0, "fired_rows": 0},
                                fold_status(1, rows=1, fired=45, fired_rows=180, arena_seats=1))
        self.assertEqual(riding["delta"], 45, "a seat wired from the arena is the same counter going up")
        self.assertEqual(riding["problems"], [])

        old = oi.fired_delta({"fired": 0}, {"fired": 0})
        self.assertTrue(old["problems"], "a stage that answers neither field is still a failure")
        self.assertTrue(any("answers neither" in one for one in old["problems"]),
                        "and the sentence says the stage predates the two fields")
        self.assertEqual(oi.why_still_flat({"arena_seats": "junk", "no_mirror": None}), "",
                         "a field that is not a number adds nothing rather than a stack trace")

    # ------------------------------------------------------------------ the decode half (Step 8b-5)
    def test_a_prompt_that_folded_and_tokens_that_did_not_are_named_apart(self):
        """`fired` counts the additions a prompt pass sent out; `dec_fired` counts the ones the windows that *write*
        an answer sent out (src/l2_dec.cu's fold_window).  Before Step 8b-5 a run at `fired 720` with the tokens of
        the answer still on the mother's weights read as a success, and nothing on the status line said otherwise."""
        flat_dec = oi.fired_delta({"fired": 0, "dec_fired": 0},
                                  fold_status(1, rows=1, fired=45, fired_rows=180, arena_seats=1,
                                              dec_fired=0, dec_fired_rows=0))
        self.assertEqual(flat_dec["delta"], 45, "the prompt half keeps its own verdict")
        self.assertEqual(flat_dec["problems"], [], "and its problem list stays empty when it did fire")
        self.assertEqual(flat_dec["dec_delta"], 0)
        self.assertTrue(any("decode windows" in one and "FNX_PF_DELTA_FOLD_DEC" in one
                            for one in flat_dec["dec_problems"]),
                        "a flat decode pair is its own sentence, with the knob that asks for that shape named")

    def test_a_decode_pair_that_moves_is_reported_with_the_rows_it_covered(self):
        grown = oi.fired_delta({"fired": 0, "dec_fired": 0},
                               fold_status(1, rows=1, fired=45, fired_rows=180, arena_seats=1,
                                           dec_fired=96, dec_fired_rows=384))
        self.assertTrue(grown["dec_reported"])
        self.assertEqual((grown["dec_delta"], grown["after_dec_fired"], grown["after_dec_fired_rows"]),
                         (96, 96, 384))
        self.assertEqual(grown["dec_problems"], [])
        self.assertEqual(grown["problems"], [])

    def test_a_stage_older_than_the_decode_columns_is_not_read_as_a_zero(self):
        old = oi.fired_delta({"fired": 0}, fold_status(1, rows=1, fired=45, fired_rows=180, arena_seats=1))
        self.assertFalse(old["dec_reported"])
        self.assertIsNone(old["dec_delta"])
        self.assertEqual(old["dec_problems"], [], "an engine that never counted a decode window is not a failure")

    def test_decode_counters_that_run_backwards_are_a_different_process(self):
        back = oi.fired_delta({"fired": 9, "dec_fired": 40},
                              fold_status(2, rows=1, fired=12, fired_rows=40, arena_seats=1,
                                          dec_fired=4, dec_fired_rows=2))
        self.assertIsNone(back["dec_delta"], "a pair that went down never became a delta")
        self.assertTrue(any("backwards" in one for one in back["dec_problems"]))

    def test_decode_counters_that_are_not_numbers_say_so(self):
        junk = oi.fired_delta({"fired": 9, "dec_fired": 4},
                              fold_status(1, rows=1, fired=12, fired_rows=40, arena_seats=1,
                                          dec_fired="lots", dec_fired_rows=2))
        self.assertTrue(any("not numbers" in one for one in junk["dec_problems"]))

    def test_the_process_is_the_one_we_asked_about(self):
        held = oi.same_process(4242, True, 0, 2, 1, 4)
        self.assertEqual(held["restarts"], 0)
        self.assertEqual(held["problems"], [])
        self.assertTrue(any("pid" in one for one in held["evidence"]))

        gone = oi.same_process(4242, False, 0, 2, 1, 4)
        self.assertEqual(gone["restarts"], 1)
        self.assertTrue(gone["problems"], "a pid that vanished is a restart, whatever the answers look like")

        inferred = oi.same_process(0, None, 0, 1, 1, 3)
        self.assertEqual(inferred["problems"], [])
        self.assertTrue(any("fold 0 -> 1" in one for one in inferred["evidence"]),
                        "without a pid, the two generations inside the engine are the proof")

        reset = oi.same_process(0, None, 3, 0, 4, 1)
        self.assertTrue(reset["problems"], "a counter back at zero means a new process")

    def test_an_answer_that_did_not_move_is_said_out_loud(self):
        moved = oi.outputs_changed({"a": "one", "b": "two"}, {"a": "ONE", "b": "two"})
        self.assertEqual(moved["changed"], 1)
        self.assertEqual(moved["changed_ids"], ["a"])
        still = oi.outputs_changed({"a": "one"}, {"a": "one"})
        self.assertEqual(still["changed"], 0)
        empty = oi.outputs_changed({"a": "one"}, {"a": "   "})
        self.assertEqual(empty["empty_ids"], ["a"], "an answer that came back blank is not a changed answer")


class Asking(unittest.TestCase):
    """`ask_texts` is the pin: the same questions, greedy, on both sides of the swap."""

    def setUp(self):
        self.real_ask, self.real_load = lt.ask, lt.load_items
        self.calls = []

    def tearDown(self):
        lt.ask, lt.load_items = self.real_ask, self.real_load

    def test_content_wins_and_reasoning_only_is_recorded_as_not_answering(self):
        items = [{"id": "q1", "prompt": "one"}, {"id": "q2", "prompt": "two"}, {"id": "q3", "prompt": "three"}]
        lt.load_items = lambda path: items

        def fake_ask(base_url, item, model="", system="", temperature=0.0, max_tokens=64, timeout_s=60.0,
                     reasoning_effort=""):
            self.calls.append({"id": item["id"], "temperature": temperature, "max_tokens": max_tokens})
            if item["id"] == "q1":
                return {"content": "answer one", "reasoning_content": "hmm", "completion_tokens": 3,
                        "elapsed_s": 0.4}, ""
            if item["id"] == "q2":
                return {"content": "", "reasoning_content": "thought it away", "completion_tokens": 9,
                        "elapsed_s": 0.9}, ""
            return None, "http://x/v1/chat/completions: HTTP Error 500"

        lt.ask = fake_ask
        root = _tmp("l8b2o-ask-")
        texts, meta = oi.ask_texts("http://127.0.0.1:8002", "set.jsonl", os.path.join(root, "resp.jsonl"),
                                   "probe", 0.0, 64)
        self.assertEqual(texts["q1"], "answer one", "content is the answer")
        self.assertEqual(texts["q2"], "thought it away", "a thinking-only answer is recorded as it stands")
        self.assertEqual(len(meta["problems"]), 1, "a question that never answered is a problem, not a blank row")
        self.assertEqual([one["temperature"] for one in self.calls], [0.0, 0.0, 0.0],
                         "the comparison is only readable at temperature 0")
        self.assertTrue(os.path.exists(os.path.join(root, "resp.jsonl")), "the pass leaves its own evidence")
        self.assertEqual(meta["sha_responses"], oi.pilot.md5_of(os.path.join(root, "resp.jsonl")))
        self.assertEqual(meta["out_tokens"], 12)

    def test_a_missing_parent_directory_does_not_stop_the_pass(self):
        lt.load_items = lambda path: [{"id": "q1", "prompt": "one"}]
        lt.ask = lambda *a, **k: ({"content": "ok", "reasoning_content": "", "completion_tokens": 1,
                                   "elapsed_s": 0.1}, "")
        deep = os.path.join(_tmp("l8b2o-deep-"), "not", "yet", "resp.jsonl")
        texts, _meta = oi.ask_texts("http://127.0.0.1:8002", "set.jsonl", deep, "probe", 0.0, 64)
        self.assertEqual(texts, {"q1": "ok"})


class Verdict(unittest.TestCase):
    def clean(self):
        return self_clean()

    def test_a_clean_cycle_is_a_pass(self):
        self.assertTrue(oi.judge(self.clean())["ok"])

    def test_every_way_it_can_quietly_fail(self):
        for key, why in (("idle", "the idle window was never proven"),
                         ("distill", "the solver refused the seat"),
                         ("apply", "the reload was refused"),
                         ("rollback", "the way back failed"),
                         ("coding", "the coding set went down"),
                         ("fired", "the difference never fired"),
                         ("same_process", "the engine changed under us"),
                         ("confirm_before_meta", "a confirm ask before the swap never came back"),
                         ("confirm_after_meta", "a confirm ask after the swap never came back"),
                         ("stage_stop", "the stage this run booted is still holding the GPU"),
                         ("final_health", "the server is not answering at the end")):
            doc = self.clean()
            doc[key] = {"problems": [why], "ok": False}
            self.assertFalse(oi.judge(doc)["ok"], "%s: %s" % (key, why))
            self.assertIn(why, doc["problems"])

    def test_a_window_that_handed_over_nothing_fails_the_cycle(self):
        doc = self.clean()
        doc["windows"]["2"] = {"problems": ["window 2 closed with 0 rows"], "gen": 2}
        self.assertFalse(oi.judge(doc)["ok"])

    def test_a_startup_problem_says_so(self):
        doc = self.clean()
        doc["startup_problems"] = ["the tap answers armed=0"]
        self.assertFalse(oi.judge(doc)["ok"])

    def test_a_dry_run_is_not_judged_on_things_it_did_not_do(self):
        doc = self.clean()
        doc["dry_run"] = True
        doc["idle"] = {"problems": ["never asked"]}
        self.assertTrue(oi.judge(doc)["ok"])


class LeavingNoWeightBehind(unittest.TestCase):
    def test_the_sweep_takes_the_banks_and_every_window_of_taps(self):
        root = _tmp("l8b2o-sweep-")
        tap = os.path.join(root, "tap")
        os.makedirs(os.path.join(root, "base"))
        os.makedirs(os.path.join(root, "work"))
        os.makedirs(tap)
        made = [os.path.join(root, "l8b2-l24-e370-r1.bank128"), os.path.join(root, "base", "id.bank128"),
                os.path.join(root, "seat.staging.gguf"), os.path.join(tap, "l8tap-dim2560-card0.bin"),
                os.path.join(tap, "l8tap-dim2560-g1-card0.bin"), os.path.join(tap, "l8tap-dim2560-g2-card1.bin"),
                os.path.join(root, "l8b2-40-449-l40-e449-r1.bank128"),
                os.path.join(root, "l8b2-40-449-l40-e449-r1.bank128.idx"),
                os.path.join(root, "base", "l8b2-40-449-id.bank128"),
                os.path.join(root, "base", "l8b2-40-449-id.bank128.idx"),
                os.path.join(root, "base", "l8b2-40-449-id-staging.gguf"),
                os.path.join(root, "work", "l8b2-40-449-l40-e449-r1-diff.safetensors")]
        for one in made:
            with open(one, "wb") as fh:
                fh.write(b"\0" * 128)
        kept = os.path.join(root, "fold_source_online.txt")
        with open(kept, "w", encoding="utf-8") as fh:
            fh.write("layer=24 expert=370 row=1 tag=LOWRANK_DELTA bank=x base=y digest=0123456789abcdef\n")
        gone = oi.sweep(root, tap)
        for one in made:
            self.assertFalse(os.path.exists(one), "%s survived the sweep" % one)
        self.assertTrue(os.path.exists(kept), "the ledgers and the answers are what a reader needs; they stay")
        self.assertEqual(gone["bytes"], 128 * len(made))
        self.assertEqual(len(gone["removed"]), len(made))
        self.assertEqual(oi.sweep(os.path.join(root, "no-such-dir"), tap)["removed"], [],
                         "a sweep of nothing is not an error")



# ----------------------------------------------------------------------------- the live path, on fake answers
#
# The desk run of 2026-12-29 died at `forward, grade_before = pilot.ask_grade(...)`: the grader answers a 12-key
# document and the runner unpacked it as a pair.  Nothing in this file could see it, because every earlier test
# either walked one helper or drove `--dry-run`, and the dry run never calls the grader at all.  So the cycle is now
# run through main() itself, with only the outside world faked - and every fake answers in the shape the real thing
# answers in (tools/l8b2_pilot.py, tools/l8_teacher.py, sfnx.cpp's L2FOLD / L8TAP lines through server.py's
# _l2_parse), which is what the next two classes lock down.

GRADE_KEYS = {"tag", "collect_rc", "grade_rc", "responses", "grade", "pass_at_1", "passed", "broken", "answered",
              "ok_ids", "sha_responses", "tail"}

# what tools/l8_teacher.py:291-298 really hands back for one answered question
ASK_KEYS = {"content", "reasoning_content", "finish_reason", "reasoning_effort", "prompt_tokens",
            "completion_tokens", "reasoning_tokens", "elapsed_s"}


class FakeProc:
    """Stand in for Popen: a pid that is really alive, so the no-restart proof can be checked against it."""

    def __init__(self, pid):
        self.pid = int(pid)

    def poll(self):
        return None


def _three_paths(root, coding_items=None):
    """The three files main() insists on seeing, and nothing else."""
    coding = os.path.join(root, "coding.jsonl")
    with open(coding, "w", encoding="utf-8") as fh:
        # `reference` is what --use-reference-teacher puts in front of a failed answer: the correction, not an echo
        # of an answer that was already right.  The grader never reads the key (l8_teacher.py:57), so the same file
        # grades exactly as it did before Step 8b-4.
        for one in (coding_items or (
                {"id": "a", "prompt": "reverse a list", "reference": "def rev(xs):\n    return xs[::-1]\n"},
                {"id": "b", "prompt": "sum a range",
                 "reference": "def total(n):\n    return n * (n + 1) // 2\n"})):
            fh.write(json.dumps(one, ensure_ascii=False, sort_keys=True) + "\n")
    general = os.path.join(root, "general.jsonl")
    with open(general, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"id": "g1", "prompt": "name three primes"}, ensure_ascii=False) + "\n")
    mother = os.path.join(root, "mother-00001-of-00002.gguf")
    with open(mother, "wb") as fh:
        fh.write(b"GGUF")
    return coding, general, mother


@contextmanager
def seams(pairs):
    """Swap module attributes for the duration of a call, and put them back whatever happens."""
    saved = []
    try:
        for owner, name, value in pairs:
            saved.append((owner, name, getattr(owner, name)))
            setattr(owner, name, value)
        yield
    finally:
        for owner, name, value in saved:
            setattr(owner, name, value)


def seat_columns(seats, closed, cap=2048):
    """`seat_k=L:E:rows:left` for every seat the writer was armed with, the way sfnx.cpp spells them.

    A fake that answers one seat while the run asked for four is a fake that hides the Step 8b-4 bug: the runner has
    to know which seats really fired, or a seat the pass never reached gets handed a 64-byte header."""
    every = list(seats or ["24:370"])
    out = {}
    for index, one in enumerate(every):
        layer, expert = str(one).split(":")
        each = int(closed) // len(every)
        out["seat_%d" % index] = "%d:%s:%d:%d" % (int(layer), expert, each, int(cap) - each)
    return out


def tap_status(tap_dir, gen=0, rows=1110, seats=("24:370",)):
    """`L8TAP ok=1 action=status armed=1 ... out=.. seat_0=.. file_k=..` as _l2_parse answers it (server.py:1764).

    Numbers come back as numbers, `ok` as a bool, and everything else as a string - `armed` is NOT one of the five
    keys turned into a bool, so a fake that sends `True` is not testing the same door."""
    answer = {"ok": True, "action": "status", "armed": 1, "broken": 0, "gen": int(gen), "cap": 2048,
              "records": int(rows), "tier_records": 0, "seats": len(list(seats)), "files": 2, "out": tap_dir,
              "file_0": os.path.join(tap_dir, "l8tap-dim2560-card0.bin")}
    answer.update(seat_columns(seats, rows))
    return answer


def tap_rotate(tap_dir, gen, closed, seats=("24:370",)):
    """One hand-over: the closed window's rows and leaves, then the next window's name (sfnx.cpp:1553-1566)."""
    named = ("" if int(gen) <= 0 else "-g%d" % int(gen))
    out = {"ok": True, "action": "rotate", "closed": int(closed), "armed": 1, "broken": 0, "gen": int(gen),
           "cap": 2048, "records": int(closed), "tier_records": 0, "seats": len(list(seats)), "files": 2,
           "out": tap_dir,
           "file_0": os.path.join(tap_dir, "l8tap-dim2560%s-card0.bin" % named),
           "file_1": os.path.join(tap_dir, "l8tap-dim2560%s-card1.bin" % named),
           "next_gen": int(gen) + 1,
           "next_file_0": os.path.join(tap_dir, "l8tap-dim2560-g%d-card0.bin" % (int(gen) + 1))}
    out.update(seat_columns(seats, closed))
    return out


def fold_status(gen=0, rows=0, fired=0, fired_rows=0, took_ms=None, armed=1, arena_seats=0, no_mirror=0,
                dec_fired=None, dec_fired_rows=None):
    """`L2FOLD ok=1 action=status armed=.. gen=.. rows=.. noted=.. fired=.. fired_rows=.. arena_seats=.. no_mirror=..`
    (sfnx.cpp:225-250).  The last two are the desk run's question -- 24/370 answered on the tier 1,104 times in one
    window while its difference rode 0 times, and the status line could not say why
    (logs/tmp/s8b3_online/run.json, logs/tmp/s8b5_gateB.txt)."""
    doc = {"ok": True, "action": "status", "armed": int(armed), "off": 0 if int(armed) else 1, "gen": int(gen),
           "rows": int(rows), "noted": int(rows), "seats": int(rows), "nonzero": int(rows), "zero": 0,
           "bases": int(rows), "masks": 0, "fired": int(fired), "fired_rows": int(fired_rows),
           "arena_seats": int(arena_seats), "no_mirror": int(no_mirror)}
    # Step 8b-5: the decode half, appended behind the columns Step 8b-3 promised.  Left out entirely by default,
    # because an engine older than those columns answers the line without them and the runner has to read that as
    # "not reported" rather than as a zero (sfnx.cpp:247-252, tools/l8b2_online_idle.py's fired_delta).
    if dec_fired is not None:
        doc["dec_fired"] = dec_fired            # not coerced: one test hands over a value that is not a number,
        doc["dec_fired_rows"] = 0 if dec_fired_rows is None else dec_fired_rows   # which the helper must not fix
    if took_ms is not None:
        doc["took_ms"] = int(took_ms)
    return doc


class World:
    """One live cycle's outside world: a server on 8002, a solver, an ask, and a stage to hand back."""

    def __init__(self, root, solver_doc=None, tap_first_closed=6, seats=("24:370",), report_dec=True,
                 out_dir="", write_banks=False, tap_rotate_fails=()):
        self.root = root
        self.seats = tuple(seats) or ("24:370",)
        self.tap_dir = os.path.join(root, "tap")
        # An adopt reads the drive: the ledger's `bank=` / `base=` refs resolve under the run's own out_dir, so a
        # cycle that wants to be judged on its adoption has to leave real bytes there (8b-6's first live run died
        # inside exactly that copy).  Off by default: nothing else in this file looks at the files.
        self.out_dir = str(out_dir or "")
        self.write_banks = bool(write_banks)
        self.state = {"applied": False, "fold_gen": 0, "fired": 0, "asked_after": 0, "solver_doc": solver_doc,
                      "dec_fired": 0, "dec_fired_rows": 0, "stop_calls": 0, "rotates": 0, "statuses": 0, "boots": [],
                      "solver_argv": [], "grade_argv": [], "stops": [], "reloads": [], "stuck_at": -1}
        self.tap_first_closed = int(tap_first_closed)
        # Which rotate calls answer NOTHING at all, by their order in this cycle: 0 is the boot's own window,
        # 1 the forward pass, then one plain and one hinted per pair.  The grow box of 2027-01-01 answered
        # `0: ...: timed out` for one of them and the cycle lost gen_0006 (`grow_loop.log:3129-:3131`).  A stuck
        # close stays stuck: every retry of it answers the same way, which is the case the cycle has to survive.
        self.tap_rotate_fails = frozenset(int(one) for one in (tap_rotate_fails or ()))
        # Whether this fake answers the Step 8b-5 decode columns at all.  Off in the tests that walk a stage older
        # than them, on everywhere else -- the stage this runner insists on (STAGE_MD5_WANTED) answers both.
        self.report_dec = bool(report_dec)

    # -- the two doors, answered the way server.py answers them
    def http_json(self, url, body=None, timeout=8.0):
        path = "/v1/l8/tap" if "/v1/l8/tap" in str(url) else "/v1/l2/fold"
        act = str((body or {}).get("action") or "status")
        if path == "/v1/l8/tap":
            if act == "status":
                self.state["statuses"] += 1
                return 200, tap_status(self.tap_dir, gen=0, rows=self.state["fired"], seats=self.seats), 1
            self.state["rotates"] += 1
            gen = self.state["rotates"] - 1
            if int(self.state.get("stuck_at", -1)) >= 0:
                # the close that stopped answering never starts answering again -- a retry asks the same busy door
                return 0, "http://127.0.0.1:8002/v1/l8/tap: timed out", 45000
            if gen in self.tap_rotate_fails:
                self.state["stuck_at"] = gen
                # the transport answer and nothing else: no status, no body, no generation inside it
                return 0, "http://127.0.0.1:8002/v1/l8/tap: timed out", 45000
            closed = self.tap_first_closed if gen == 0 else (1110 if gen == 1 else 2090)
            return 200, tap_rotate(self.tap_dir, gen, closed, seats=self.seats), 3
        dec = ({"dec_fired": self.state["dec_fired"], "dec_fired_rows": self.state["dec_fired_rows"]}
               if self.report_dec else {})
        if act == "status":
            return 200, fold_status(self.state["fold_gen"], rows=1 if self.state["applied"] else 0,
                                    fired=self.state["fired"], **dec), 1
        # Every reload, in order, with the ledger it was asked for: "the swap worked" and "the engine now reads the
        # *adopted* copy" are two different claims, and a fake that forgets the sequence cannot tell them apart.
        self.state["reloads"].append({"ledger": str((body or {}).get("ledger") or ""),
                                      "gen": self.state["fold_gen"] + 1})
        back = not str((body or {}).get("ledger") or "")
        self.state["applied"] = not back
        self.state["fold_gen"] += 1
        if not back and self.state["fired"] == 0:
            self.state["fired"] = 45          # the tier only ever counts up (l2_pf.cu:1505)
        if not back and self.state["dec_fired"] == 0:
            # ... and so does the decode half, from the window after the swap (l2_dec.cu's fold_window).
            self.state["dec_fired"], self.state["dec_fired_rows"] = 96, 384
        return 200, fold_status(self.state["fold_gen"], rows=0 if back else 1, fired=self.state["fired"],
                                fired_rows=0 if back else 180, took_ms=2, **dec), 2

    # -- the grader: the 12-key document tools/l8b2_pilot.py:853-872 really returns
    def ask_grade(self, port, set_path, out_dir, tag, max_tokens, reasoning):
        resp = os.path.join(out_dir, "resp_%s.jsonl" % tag)
        grade = os.path.join(out_dir, "grade_%s.json" % tag)
        after = bool(self.state["applied"])
        rows = [{"id": "a", "content": ("with the difference: reversed" if after else "reversed")},
                {"id": "b", "content": "the whole sum"}]
        pilot.write_jsonl(resp, rows)
        with open(grade, "w", encoding="utf-8") as fh:
            json.dump({"pass_at_1": 0.75 if after else 0.5, "passed": 2 if after else 1, "broken": 0,
                       "answered": 2, "rows": [{"id": "a", "ok": True}, {"id": "b", "ok": after}]}, fh)
        return {"tag": tag, "collect_rc": 0, "grade_rc": 0, "responses": resp, "grade": grade,
                "pass_at_1": 0.75 if after else 0.5, "passed": 2 if after else 1, "broken": 0, "answered": 2,
                "ok_ids": ["a"] if after else ["a"], "sha_responses": pilot.md5_of(resp), "tail": ["graded"]}

    # -- the solver, and the interpreter it runs under
    def grade_sh(self, argv):
        """`grade_only` scores the merged per-question hinted answers through the same shell it uses for the solver
        (l8b2_online_idle.py:248), so the fake answers it in l8_teacher's own shape instead of hunting for solver
        flags it was never given."""
        self.state["grade_argv"].append(argv)
        json_out = argv[argv.index("--json-out") + 1]
        responses = argv[argv.index("--responses") + 1] if "--responses" in argv else ""
        rows = pilot.read_jsonl(responses) if responses and os.path.exists(responses) else []
        graded = [{"id": str(one.get("id") or ""), "ok": "difference" in str(one.get("content") or "")}
                  for one in rows]
        passed = sum(1 for one in graded if one["ok"])
        with open(json_out, "w", encoding="utf-8") as fh:
            json.dump({"pass_at_1": (float(passed) / len(graded)) if graded else 0.0, "passed": passed,
                       "broken": 0, "answered": len(graded), "rows": graded}, fh)
        return ["graded %d/%d" % (passed, len(graded))], 0

    def solver_sh(self, argv, env=None, timeout=3600.0):
        argv = [str(one) for one in argv]
        if "grade" in argv:
            return self.grade_sh(argv)
        self.state["solver_argv"].append(argv)
        json_out = argv[argv.index("--json-out") + 1]
        ledger = argv[argv.index("--delta-ledger") + 1]
        seat = argv[argv.index("--seat") + 1]
        # bank_split cuts the delta leaf from the plan's asset_prefix and l8_fork cuts the staging leaf from
        # `<prefix>-id` (l8b2_distill.py:664, :921 / l8_fork.py:394), so a fake that ignores --asset-prefix cannot
        # see four seats colliding on one name -- which is the Step 8b-4 bug this file exists to keep shut.
        prefix = argv[argv.index("--asset-prefix") + 1] if "--asset-prefix" in argv else "l8b2"
        rank = int(argv[argv.index("--rank") + 1])
        # a bundle hands the whole comma list to one fork: one bank, one basis, N rows (l8_fork.py:218-241)
        seats = [one for one in str(seat).split(",") if one]
        bundle = len(seats) > 1
        layer, expert = seats[0].split(":")
        leaf = "%s-l%s-e%s-r%d" % (prefix, layer, expert, rank)
        doc = self.state["solver_doc"] or {
            "stage": "8b-2.distill.bundle" if bundle else "8b-2.distill", "ok": True, "rank": rank,
            "guards": {"device": "cuda", "uuid": b2.GPU_UUID, "free_mib": 2051, "fraction": b2.MEM_FRACTION},
            "mother_ro": [], "tap": {"rows_before": 1110, "rows_target": 2090},
            "distilled": {"before_mse": 0.00097896, "after_mse": 0.00074322, "oracle_mse": 0.0007,
                          "removed_pct": 24.08, "seconds": 0.712, "peak_alloc_mib": 512.4,
                          "peak_reserved_mib": 640.0, "card_used_delta_mib": 515.2},
            "crystallized": {"encode_rc": 0, "bank": os.path.join(self.root, "%s.bank128" % leaf),
                             "idx": os.path.join(self.root, "%s.idx" % leaf), "rows": 2, "crc_problems": [],
                             "restoration_rel_l2": 2.42e-08},
            "base": {"how": "l8_fork identity cut",
                     "bank": os.path.join(self.root, "base", "%s-id.bank128" % prefix)}}
        if bundle:
            doc["bundle"] = {"rank_requested": rank, "rank": rank, "rows": len(seats), "seats": seats}
            doc["crystallized"]["per_row"] = [{"row_id": index, "restoration_rel_l2": 2.42e-08}
                                              for index in range(len(seats))]
        with open(json_out, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, sort_keys=True)
        with open(ledger, "w", encoding="utf-8") as fh:
            # per-seat mode writes one line; a bundle writes N rows over ONE delta bank and one base digest
            for named in seats:
                seat_layer, seat_expert = named.split(":")
                fh.write("layer=%s expert=%s row=1 tag=LOWRANK_DELTA bank=${L8B2_OUT}/%s-0000.bank128 "
                         "base=${ZB128_L8_OUT}/%s-id.bank128 digest=0123456789abcdef\n"
                         % (seat_layer, seat_expert, prefix, prefix))
        if self.write_banks:
            # The ledger names those two refs; an adopt copies the bytes they resolve to.  So the bank lives where
            # the *running engine* would read it -- `<out_dir>/<prefix>-0000.bank128` and
            # `<out_dir>/base/<prefix>-id.bank128` -- and an adoption test can delete the originals afterwards and
            # watch the adopted generation still resolve.  Contents differ per file, so a byte comparison means
            # something: a copied index that happened to carry the bank's bytes would otherwise look fine.
            live = self.out_dir or os.path.dirname(os.path.abspath(json_out))
            for folder, name in ((live, "%s-0000.bank128" % prefix), (live, "%s-0000.bank128.idx" % prefix),
                                 (os.path.join(live, "base"), "%s-id.bank128" % prefix),
                                 (os.path.join(live, "base"), "%s-id.bank128.idx" % prefix)):
                os.makedirs(folder, exist_ok=True)
                with open(os.path.join(folder, name), "wb") as fh:
                    fh.write(("%s|" % name).encode("utf-8") * 64)
            with open(os.path.join(live, "%s.manifest" % prefix), "w", encoding="utf-8") as fh:
                fh.write("rows=1 rank=%d\n" % rank)
        return ["l8b2: ok"], 0

    # -- the asks that read an answer move (tools/l8_teacher.py:250, and its record keys above)
    def load_items(self, path):
        """The real `l8_teacher.load_items` reads the file; a fake that invents items cannot see a narrowed set."""
        if path and os.path.exists(path):
            return pilot.read_jsonl(path)
        return [{"id": "g1", "prompt": "name three primes"}]

    def ask(self, base_url, item, model="", system="", temperature=0.0, max_tokens=512, timeout_s=600.0,
            reasoning_effort=""):
        self.state["asked_after"] += 1
        assert float(temperature) == 0.0, "the comparison is only readable greedy"
        text = "seven primes, and the difference says eight" if self.state["applied"] else "seven primes"
        # The endpoint counts the prompt it was given, and a teacher hint rides in front of the same task
        # (l8b2_pilot.py:622): a fake that always answers 9 hides the shift a per-question pair is joined on.
        prompt_tokens = 4 + len(str((item or {}).get("prompt") or "").split())
        return ({"content": text, "reasoning_content": "", "finish_reason": "stop",
                 "reasoning_effort": str(reasoning_effort), "prompt_tokens": prompt_tokens, "completion_tokens": 4,
                 "reasoning_tokens": 0, "elapsed_s": 0.2}, "")

    def pairs(self, coding, general, mother, boot=None):
        out = [(pilot, "http_json", self.http_json), (pilot, "ask_grade", self.ask_grade),
               (pilot, "sh", self.solver_sh),
               (pilot, "resolve_solver_python", lambda explicit="": {"path": "/usr/bin/python3", "torch": "fake",
                                                                     "explicit": False, "tried": [], "problems": []}),
               (pilot, "health", lambda port: 200),
               (b2, "free_vram_mib", lambda uuid=b2.GPU_UUID: 2051),
               (lt, "load_items", self.load_items), (lt, "ask", self.ask)]
        if boot is not None:
            out += [(pilot, "boot", boot), (pilot, "wait_health", lambda port, want, wait_s, step=3: (200, 7)),
                    (pilot, "stop", self.stop)]
        return out

    def stop(self, proc, port=0, run_jsons=()):
        self.state["stop_calls"] += 1
        self.state["stops"].append({"port": port, "run_jsons": tuple(run_jsons),
                                    "how": "stopped", "launcher_pid": int(getattr(proc, "pid", 0) or 0),
                                    "killed_pids": [], "port_still_open": False, "waited_s": 4})
        return dict(self.state["stops"][-1])


class AnswersMatchTheRealOnes(unittest.TestCase):
    """A fake that answers something else is not a test, it is a second bug waiting to happen."""

    def test_the_graders_document_is_the_one_l8b2_pilot_answers(self):
        root = _tmp("l8b2o-keys-")
        real_sh = pilot.sh

        def fake_sh(argv, env=None, timeout=3600.0):
            argv = [str(one) for one in argv]
            if "collect" in argv:
                pilot.write_jsonl(argv[argv.index("--out") + 1], [{"id": "a", "content": "reversed"}])
            else:
                with open(argv[argv.index("--json-out") + 1], "w", encoding="utf-8") as fh:
                    json.dump({"pass_at_1": 1.0, "passed": 1, "broken": 0, "answered": 1,
                               "rows": [{"id": "a", "ok": True}]}, fh)
            return ["graded"], 0
        try:
            pilot.sh = fake_sh
            doc = pilot.ask_grade(8002, os.path.join(root, "set.jsonl"), root, "before", 64, "none")
        finally:
            pilot.sh = real_sh
        self.assertEqual(set(doc), GRADE_KEYS, "the key set this file fakes is not the grader's")
        world = World(root)
        one = world.ask_grade(8002, os.path.join(root, "set.jsonl"), root, "before", 64, "none")
        self.assertEqual(set(one), set(doc), "the fake and the real grader answer different keys")

    def test_one_ask_carries_the_columns_a_record_really_has(self):
        import inspect
        source = inspect.getsource(lt.ask)
        for key in ASK_KEYS:
            self.assertIn('"%s"' % key, source, "tools/l8_teacher.py no longer answers %s" % key)

    def test_the_solver_answers_in_its_own_books_not_at_the_top(self):
        # l8b2_distill.py:872 writes distilled, :1011 writes crystallized and :967/:984 write base; a flat read of
        # the top level found none of them, so an ok run reported no before_mse, no encode_rc and no bank at all
        import inspect
        source = inspect.getsource(b2)
        for book in ('report["distilled"]', 'report["crystallized"]', 'report["base"]'):
            self.assertIn(book, source, "the solver no longer writes %s, and the reader has to follow it" % book)
        for key in ("before_mse", "after_mse", "removed_pct", "peak_alloc_mib", "card_used_delta_mib"):
            self.assertIn('"%s"' % key, source)
            self.assertNotIn('report["%s"]' % key, source,
                             "%s moved to the top level: the reader would read None and call it evidence" % key)


class OneProcessStartToFinish(unittest.TestCase):
    """The whole cycle, one process, no restart - and the answers it is judged on."""

    def run_cycle(self, **kwargs):
        return run_live_cycle(**kwargs)

    def test_a_clean_cycle_names_every_piece_of_itself(self):
        rc, doc, world, run_dir, _booted = self.run_cycle()
        self.assertEqual(rc, 0, "problems: %s" % doc.get("problems"))
        self.assertTrue(doc["ok"], doc.get("problems"))
        self.assertEqual(doc["problems"], [])
        self.assertEqual(world.state["rotates"], 3,
                         "the boot's own window, then the forward pass, then the hinted pass - and no empty "
                         "hand-over invented after them")
        self.assertEqual(sorted(doc["windows"]), ["0", "1", "2"])
        for gen in ("1", "2"):
            self.assertEqual(doc["windows"][gen]["problems"], [])
        self.assertEqual(doc["tap_door"]["problems"], [])
        self.assertEqual(doc["idle"]["problems"], [], "the idle window has to name the server, the door and the card")
        self.assertEqual(doc["idle"]["free_mib"], 2051)

        # the solver's own numbers, read out of its books
        seat = doc["distill"]["seats"][0]
        for key in ("mse_before", "mse_after", "removed_pct", "elapsed_s", "peak_alloc_mib", "peak_vram_mib",
                    "encode_rc", "crc_problems", "restoration_rel_l2", "delta_bank", "base_bank"):
            self.assertIn(key, seat, "the solver said ok and left no %s behind" % key)
        self.assertEqual(seat["encode_rc"], 0)
        self.assertEqual(seat["crc_problems"], [])
        self.assertGreater(seat["mse_before"], seat["mse_after"])

        # the tap leaves the solver was handed are the closed windows, never the one still open
        argv = " ".join(seat["argv"])
        self.assertIn(os.path.join("l8tap-dim*-g1-card*.bin"), argv, "the solver was not handed the forward window")
        self.assertIn("l8tap-dim*-g2-card*.bin", argv, "the solver was not handed the hinted window")
        for flag in ("--make-base", "--keep-work", "--delta-ledger", "--rows 256"):
            self.assertIn(flag, argv)

        # the swap, the proof, and the way back
        self.assertEqual(doc["apply"]["problems"], [])
        self.assertEqual(doc["apply"]["took_ms"], 2, "a hot swap measured in milliseconds is the point of the step")
        self.assertEqual(doc["fired"]["delta"], 45, "a ledger registered is not a difference added")
        # Step 8b-5: the same proof for the tokens being written, not only for the prompt that was read
        self.assertTrue(doc["fired"]["dec_reported"],
                        "the stage this run boots answers the decode columns (sfnx.cpp:247-252)")
        self.assertEqual(doc["fired"]["dec_delta"], 96,
                         "a swap that armed the prompt pass and left the writing tokens on the mother is the shape "
                         "that read as a success at fired 720")
        self.assertEqual(doc["fired"]["after_dec_fired_rows"], 384, "the rows covered come back beside the launches")
        self.assertEqual(doc["fired"]["dec_problems"], [])
        self.assertGreaterEqual(doc["changed"]["changed"], 1, "nothing moved, so nothing was proven")
        self.assertEqual(doc["changed"]["problems"], [])
        self.assertEqual(doc["coding"]["problems"], [])
        self.assertEqual(doc["same_process"]["problems"], [])
        self.assertEqual(doc["same_process"]["restarts"], 0)
        self.assertEqual(doc["rollback"]["gen"], 2, "the way back is another reload, not a reboot")
        self.assertTrue(doc["rollback"]["restored"], "the confirm answers came back different after the rollback")
        self.assertEqual(doc["final_health"]["health"], 200)
        self.assertEqual(doc["reload_gen_final"], 2)
        self.assertTrue(os.path.exists(os.path.join(run_dir, "fold_source_online.txt")),
                        "the reload was asked out of a ledger this run wrote")

    def test_a_stage_without_the_decode_columns_is_still_a_pass(self):
        """An engine older than Step 8b-5 answers L2FOLD without the decode columns.  The cycle records that as
        "not reported" and stays green: `dec_fired` is the evidence an operator reads, not a second door the run
        has to open -- the prompt proof, the changed answers and the same pid are still what `ok` means."""
        rc, doc, _world, _run, _booted = self.run_cycle(report_dec=False)
        self.assertEqual(rc, 0, "problems: %s" % doc.get("problems"))
        self.assertTrue(doc["ok"], doc.get("problems"))
        self.assertEqual(doc["fired"]["delta"], 45)
        self.assertFalse(doc["fired"]["dec_reported"])
        self.assertIsNone(doc["fired"]["dec_delta"])
        self.assertEqual(doc["fired"]["dec_problems"], [])

    def test_the_window_the_boot_threw_away_may_be_empty(self):
        # --boot started the server a minute ago: window 0 has whatever it answered, and 0 is not a failure there
        rc, doc, _world, _run, _booted = self.run_cycle(tap_first_closed=0)
        self.assertEqual(rc, 0, doc.get("problems"))
        self.assertEqual(doc["windows"]["0"]["problems"], [])
        self.assertEqual(doc["windows"]["1"]["problems"], [])
        self.assertIn("handed over nothing", doc["windows"]["0"].get("note", ""))

    def test_a_solver_that_says_ok_false_is_not_an_ok_run(self):
        broken = {"stage": "8b-2.distill", "ok": False, "guards": {}, "mother_ro": [],
                  "distilled": {"before_mse": 1.0, "after_mse": 1.0, "removed_pct": 0.0, "seconds": 0.1,
                                "peak_alloc_mib": 1.0},
                  "crystallized": {"encode_rc": 0, "crc_problems": [], "restoration_rel_l2": 0.0,
                                   "bank": "/no/bank"},
                  "base": {"bank": "/no/base"}}
        rc, doc, _world, _run, _booted = self.run_cycle(solver_doc=broken)
        self.assertNotEqual(rc, 0)
        self.assertFalse(doc["ok"])
        self.assertTrue(any("ok=false" in one for one in doc["distill"]["problems"]),
                        "a solver that answers ok=false and rc=0 has to be refused by name")

    def test_a_boot_arms_the_fold_door_and_names_its_own_empty_ledger(self):
        rc, doc, _world, run_dir, booted = self.run_cycle(boot=True)
        self.assertEqual(rc, 0, doc.get("problems"))
        self.assertTrue(booted.get("fold_src"),
                        "a boot with no fold_src leaves FNX_PF_DELTA_FOLD off, and every L2FOLD ask is a 400")
        self.assertTrue(os.path.exists(booted["fold_src"]))
        self.assertEqual(os.path.getsize(booted["fold_src"]), len(
            "# 8b-3: the boot of this run notes no difference; a reload with no ledger means this file.\n"))
        self.assertEqual(doc["booted"]["fold_ledger"], booted["fold_src"])
        self.assertEqual(doc["idle"]["fold_armed"], 1)
        self.assertEqual(sorted(doc["booted"]["env"]), ["FNX_PF_DELTA_FOLD", "FNX_TAP_SPEC"])

    def test_a_crash_still_hands_the_booted_stage_back(self):
        """The unpack that started this: the run raised, and its 8002 kept holding the GPU."""
        root = _tmp("l8b2o-crash-")
        coding, general, mother = _three_paths(root)
        run_dir = os.path.join(root, "run")
        world = World(root)
        calls = []

        def exploding_ask_grade(port, set_path, out_dir, tag, max_tokens, reasoning):
            raise ValueError("too many values to unpack (expected 2, got 12)")

        def fake_boot(port, conf, run_json, log_path, tap_dir, catalog, spec, cap, out_dir="", fold_src="",
                      fold_mib=0):
            calls.append(fold_src)
            return FakeProc(os.getpid()), {}, ""

        pairs = world.pairs(coding, general, mother, boot=fake_boot)
        pairs.append((pilot, "ask_grade", exploding_ask_grade))
        stream = _Capture()
        old_stdout = sys.stdout
        try:
            sys.stdout = stream
            with seams(pairs):
                rc = oi.main(["--seat", "24:370", "--allow-self-hint", "--rows", "256", "--coding-set", coding,
                              "--confirm-set", general, "--mother-gguf", mother, "--out-dir", run_dir, "--boot"])
        finally:
            sys.stdout = old_stdout
        doc = json.loads(stream.text())
        self.assertNotEqual(rc, 0, "a cycle that raised must not exit 0")
        self.assertFalse(doc["ok"])
        self.assertTrue(str(doc.get("aborted", "")).startswith("ValueError"), doc.get("aborted"))
        self.assertIn("too many values to unpack", doc.get("traceback", ""))
        self.assertTrue(any("raised" in one for one in doc["problems"]), doc["problems"])
        self.assertEqual(world.state["stop_calls"], 1, "the stage this run started has to be stopped exactly once")
        self.assertEqual(doc["stage_stop"]["how"], "stopped")
        self.assertEqual(doc["stage_stop"]["problems"], [])
        self.assertTrue(calls and calls[0], "even a crash should have booted with the fold door open")


def run_live_cycle(solver_doc=None, boot=False, tap_first_closed=6, seats=("24:370",), fired_seats=None,
                   extra=(), run_dir="", coding_items=None, mother="", report_dec=True, write_banks=False,
                   rollback_ledger="", abort=None, tap_rotate_fails=()):
    """One online cycle, end to end, with only the outside world faked.

    A module-level driver rather than a method, because Step 8b-4 asks the same cycle with four seats, a reference
    teacher and a held-out set -- and a second class that copy-pasted this would be a second bug waiting to happen.
    `abort` is what the idle loop hands in (8b-6.1): a callback that names a reason when the inference slot has to
    come back, and "" while the cycle still owns it."""
    root = _tmp("l8b2o-live-")
    coding, general, stub_mother = _three_paths(root, coding_items)
    mother = mother or stub_mother        # a bundle is priced from the mother's header (l8_fork group_runs): a
                                        # four-byte stub cannot answer it, so the bundle tests hand over the real one
    run_dir = run_dir or os.path.join(root, "run")
    world = World(root, solver_doc=solver_doc, tap_first_closed=tap_first_closed,
                  seats=tuple(fired_seats or seats), report_dec=report_dec, out_dir=run_dir,
                  write_banks=write_banks, tap_rotate_fails=tap_rotate_fails)
    argv = ["--seat", ",".join(seats), "--allow-self-hint", "--rows", "256", "--coding-set", coding,
            "--confirm-set", general, "--mother-gguf", mother, "--out-dir", run_dir]
    argv += list(extra)
    argv += ["--boot"] if boot else ["--engine-pid", str(os.getpid())]
    if rollback_ledger:
        # the way back is a file the run has to be able to read, so a test that names one has to put it on the drive
        world.rollback_ledger = os.path.join(root, rollback_ledger)
        parent = os.path.dirname(world.rollback_ledger)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(world.rollback_ledger, "w", encoding="utf-8") as fh:
            fh.write("layer=24 expert=370 row=1 tag=LOWRANK_DELTA bank=${L8B2_OUT}/l8b2-24-370-0000.bank128 "
                     "base=${ZB128_L8_OUT}/l8b2-24-370-id.bank128 digest=0123456789abcdef\n")
        argv += ["--rollback-ledger", world.rollback_ledger]
    else:
        world.rollback_ledger = ""
    booted = {}

    def fake_boot(port, conf, run_json, log_path, tap_dir, catalog, spec, cap, out_dir="", fold_src="",
                  fold_mib=0):
        booted["fold_src"] = fold_src
        booted["fold_mib"] = int(fold_mib)
        booted["spec"] = spec
        booted["run_json"] = run_json
        booted["tap_dir"] = tap_dir
        return FakeProc(os.getpid()), {"FNX_TAP_SPEC": spec, "FNX_PF_DELTA_FOLD": "1"}, ""

    captured = []
    stream = _Capture()
    old_stdout = sys.stdout
    try:
        sys.stdout = stream
        with seams(world.pairs(coding, general, mother, boot=fake_boot if boot else None)):
            rc = oi.main(argv, abort=abort)
    finally:
        sys.stdout = old_stdout
    captured.append(stream.text())
    doc = json.loads(captured[-1])
    return rc, doc, world, run_dir, booted

class HandingTheSlotBack(unittest.TestCase):
    """8b-6.1: a live cycle is asked, at every question boundary, whether it still owns the inference slot.

    The live grow run of 2026-12-30 held one slot for 41 minutes and could not be interrupted inside it
    (grow_state_8010/grow_loop.log ends with `SIGTERM received during a cycle`, then a cycle that carried on).  The
    hook is `main(abort=..)`: the loop's guard, an ordinary callable that answers "" or a reason."""

    def test_no_caller_means_the_cycle_behaves_exactly_as_it_did(self):
        """`abort=None` is every desk-run there has ever been: no hook, no new key, no new problem."""
        rc, doc, world, _run, _booted = run_live_cycle()
        self.assertEqual(rc, 0, doc.get("problems"))
        self.assertNotIn("interrupted", doc, "a cycle nobody interrupted must not write the key")
        self.assertEqual(doc["aborted"], "")

    def test_a_stop_asked_after_the_swap_lands_the_engine_back_without_a_restart(self):
        asked = {"n": 0}

        def abort():
            asked["n"] += 1
            return "SIGTERM asked this loop to stop" if asked["n"] >= 4 else ""

        rc, doc, world, _run, _booted = run_live_cycle(abort=abort)
        self.assertEqual(rc, 1, "an unfinished measurement is not a finished cycle")
        self.assertIn("after-side held-out pass", doc.get("interrupted") or "",
                      "the fourth boundary is the held-out pass on the difference: %r" % doc.get("interrupted"))
        back = doc.get("rollback") or {}
        self.assertTrue(back.get("fail_closed"),
                        "an interrupted cycle left an uncertified difference loaded: %s" % back)
        reloads = world.state["reloads"]
        self.assertTrue(reloads, "the swap was asked, so the way back has to be asked too")
        self.assertEqual(reloads[-1]["ledger"], "", "the way back is a no-ledger reload: the mother")
        self.assertFalse((doc.get("decision") or {}).get("action"), "a cycle that stopped mid-measure adopts nothing")
        self.assertTrue(any("interrupted" in one for one in doc["problems"]), doc["problems"])
        self.assertEqual(doc["final_health"]["health"], 200, "the server was never restarted to land it")

    def test_a_stop_asked_before_the_swap_owes_the_engine_nothing(self):
        rc, doc, world, _run, _booted = run_live_cycle(abort=lambda: "the operator wants the slot back")
        self.assertEqual(rc, 1)
        self.assertIn("crystallization of seat 24:370", doc.get("interrupted") or "",
                      "the first boundary a single-seat cycle reaches is the solver call: %r"
                      % doc.get("interrupted"))
        self.assertEqual(world.state["reloads"], [],
                         "nothing was swapped, so a reload would be a write this cycle never earned")
        self.assertTrue(any("interrupted" in one for one in doc["problems"]), doc["problems"])

    def test_the_hook_is_asking_at_the_question_boundaries_and_nowhere_hot(self):
        """A boundary is a whole prefill apart: the callback may not be asked on a per-token or per-row path."""
        asked = []
        rc, doc, _world, _run, _booted = run_live_cycle(abort=lambda: asked.append(1) or "")
        self.assertEqual(rc, 0, doc.get("problems"))
        self.assertLessEqual(len(asked), 4, "the hook was asked %d times in one cycle" % len(asked))
        self.assertGreaterEqual(len(asked), 1, "a cycle with boundaries must ask at least once")


class DoorsAnswerWithTheirOwnWords(unittest.TestCase):
    """A refusal is the diagnosis: the status code and the engine's sentence both have to survive into the JSON."""

    def test_a_front_end_400_keeps_the_sentence_it_answered(self):
        real = pilot.http_json
        try:
            pilot.http_json = lambda url, body=None, timeout=8.0: (
                400, {"error": {"type": "invalid_request_error", "message": 'action: "status" or "reload"'}}, 4)
            got = oi.answer_at("http://127.0.0.1:8002", "/v1/l2/fold", {"action": "status"})
        finally:
            pilot.http_json = real
        self.assertEqual(got["http"], 400, "a 400 rounded down to 0 cannot be told from a server that never answered")
        self.assertFalse(got["ok"])
        self.assertEqual(got["why"], 'action: "status" or "reload"')
        self.assertTrue(any("400" in one and "status" in one for one in got["problems"]), got["problems"])

    def test_a_refused_reload_keeps_the_engine_s_reason_and_its_columns(self):
        real = pilot.http_json
        try:
            pilot.http_json = lambda url, body=None, timeout=8.0: (
                503, dict(fold_status(1, 1, 0), ok=False, why="the tier would not hand its fold registry back"), 3)
            got = oi.answer_at("http://127.0.0.1:8002", "/v1/l2/fold", {"action": "reload", "ledger": "/a/b.txt"})
        finally:
            pilot.http_json = real
        self.assertEqual(got["http"], 503)
        self.assertEqual(got["why"], "the tier would not hand its fold registry back")
        self.assertEqual(got["gen"], 1, "a 503 from the engine still carries every column it printed")
        self.assertTrue(any("registry" in one for one in got["problems"]))

    def test_a_stage_left_on_the_port_is_a_problem_not_a_shrug(self):
        real = pilot.stop
        try:
            pilot.stop = lambda proc, port=0, run_jsons=(): {"how": "killed", "launcher_pid": 4242,
                                                             "killed_pids": [4242], "port_still_open": True,
                                                             "waited_s": 120}
            stuck = oi.stop_ours(FakeProc(4242), 8002, "/tmp/run_online.json")
        finally:
            pilot.stop = real
        self.assertEqual(len(stuck["problems"]), 1, stuck["problems"])
        self.assertIn("still LISTEN", stuck["problems"][0])
        self.assertIn("8002", stuck["problems"][0])

    def test_a_stage_that_closed_is_not_reported_as_a_problem(self):
        real = pilot.stop
        try:
            pilot.stop = lambda proc, port=0, run_jsons=(): {"how": "stopped", "launcher_pid": 4242,
                                                             "killed_pids": [], "port_still_open": False,
                                                             "waited_s": 4}
            clean = oi.stop_ours(FakeProc(4242), 8002, "/tmp/run_online.json")
        finally:
            pilot.stop = real
        self.assertEqual(clean["problems"], [])

    def test_a_fold_door_that_answers_with_armed_zero_is_no_fold(self):
        quiet = oi.idle_proof(200, fold_status(0, 0, 0, armed=0), 9_000)
        self.assertTrue(any("armed=0" in one for one in quiet["problems"]),
                        "engine.cu:2362 refuses every reload with armed=0; saying so here is cheaper")
        open_door = oi.idle_proof(200, fold_status(0, 0, 0, armed=1), 9_000)
        self.assertEqual(open_door["problems"], [])
        self.assertEqual(open_door["fold_armed"], 1)


class AHandOverThatIsBusyOrSilent(unittest.TestCase):
    """The grow box of 2027-01-01: the tap door was timing out all around a cycle, ONE window hand-over answered
    nothing, the cycle logged `window None ... closed with None row(s):` as a normal close, and died in `int(None)`
    with the reason reaching `state.json` as an empty string (`grow_state_8010/grow_loop.log:3124-:3131`)."""

    def test_a_hand_over_that_times_out_then_answers_is_kept(self):
        real = pilot.http_json
        calls = []
        try:
            def busy_then_there(url, body=None, timeout=8.0):
                calls.append(float(timeout))
                if len(calls) < 3:
                    return 0, "%s: timed out" % url, 45000
                return 200, tap_rotate("/tmp/tap", 5, 240), 3
            pilot.http_json = busy_then_there
            got = oi.answer_turn("http://127.0.0.1:8010", "/v1/l8/tap", oi.tap_ask("rotate"), backoff=0.0)
        finally:
            pilot.http_json = real
        self.assertTrue(got["ok"], got["problems"])
        self.assertEqual(got["gen"], 5, "the window that answered is the window this cycle names")
        self.assertEqual(got["turn_attempts"], 3, "three attempts, and the cycle stopped asking after them")
        self.assertEqual(len(got["turn_notes"]), 2, "every failed attempt is written down, not swallowed")
        self.assertEqual(got["problems"], [], "an answer that arrived is not a problem, however late it arrived")
        self.assertTrue(all(one >= oi.TAP_TURN_TIMEOUT_S for one in calls),
                        "one hand-over flushes two leaves: the wait has to be longer than the 45 s that timed out")

    def test_a_hand_over_that_never_answers_names_the_door_instead_of_raising_typeerror(self):
        real = pilot.http_json
        try:
            pilot.http_json = lambda url, body=None, timeout=8.0: (0, "%s: timed out" % url, 1000)
            got = oi.answer_turn("http://127.0.0.1:8010", "/v1/l8/tap", oi.tap_ask("rotate"), backoff=0.0)
        finally:
            pilot.http_json = real
        self.assertEqual(int(got.get("turn_attempts") or 0), int(oi.TAP_TURN_TRIES),
                         "the patience is finite, and all of it is spent before the cycle gives up")
        self.assertFalse(got["ok"])
        self.assertIsNone(oi.whole_number(got.get("gen")), "nothing answered, so there is no generation to read")
        self.assertTrue(any("never answered after %d attempt" % oi.TAP_TURN_TRIES in one and "timed out" in one
                            for one in got["problems"]), got["problems"])

    def test_no_number_is_a_fact_about_the_door_and_never_a_typeerror(self):
        for given in (None, "", "   ", "n/a", 1.5):
            self.assertIsNone(oi.whole_number(given), "%r is not a number this cycle may trust" % (given,))
        for given, want in ((0, 0), ("7", 7), (3.0, 3), (12, 12)):
            self.assertEqual(oi.whole_number(given), want, "%r names a window and must be read" % (given,))
        with self.assertRaises(oi.HandoverLost) as lost:
            oi.window_glob("/tap", None)
        self.assertIn("generation None", str(lost.exception),
                      "the sentence has to name the missing number, not just the exception type")
        self.assertEqual(oi.window_glob("/tap", 0), "/tap/l8tap-dim*-card*.bin", "the boot's own naming still stands")

    def test_a_pair_whose_hinted_hand_over_never_answers_stops_with_its_own_reason(self):
        rc, doc, world, _run, _ = run_live_cycle(extra=["--use-reference-teacher", "--focus-failed"],
                                                 tap_rotate_fails=(3,))
        self.assertNotEqual(rc, 0, "a cycle that cannot name a pair window may not claim it distilled one")
        self.assertNotIn("TypeError", json.dumps(doc), "the grow box's crash is gone from the whole run document")
        self.assertIn("HandoverLost", str(doc.get("aborted") or ""),
                      "the stop is a named domain failure the loop can put into its reason")
        self.assertIn("timed out", str(doc.get("aborted") or ""), "the door's own sentence is the reason")
        self.assertNotIn("None", doc.get("windows") or {},
                         "an unnamed window is never filed under the name 'None' next to the real ones")
        filed = [str(one) for one in (doc.get("windows") or {})]
        self.assertEqual(sorted(one for one in filed if not one.startswith("unnamed")), ["0", "1", "2"],
                         "the windows the door DID answer keep their generations")
        self.assertTrue(any(one.startswith("unnamed (") for one in filed),
                        "the window it could not name is still written down, under a name that says it is nameless")
        self.assertEqual(sorted((doc.get("pairs") or {}).get("ids") or []), [],
                         "a pair with a lost window never enters the manifest")
        self.assertTrue(doc.get("tap_after_loss"), "the document says where the tap stands after the loss")
        self.assertEqual(int(world.state["rotates"]), 3 + int(oi.TAP_TURN_TRIES),
                         "the lost close was asked exactly TAP_TURN_TRIES times and no further")

    def test_a_whole_pass_hand_over_that_never_answers_is_a_problem_not_a_crash(self):
        rc, doc, _world, _run, _ = run_live_cycle(tap_rotate_fails=(2,))
        self.assertNotEqual(rc, 0, "the hinted window is the solver's target: an unnamed one cannot be silently used")
        self.assertNotIn("TypeError", json.dumps(doc), "no raw int(None) crash on a door that was simply busy")
        named = list(doc.get("startup_problems") or []) + list(doc.get("problems") or [])
        self.assertTrue(any("the hinted pass" in one and "no generation" in one for one in named), named)
        self.assertNotIn("None", doc.get("windows") or {})
        self.assertTrue((doc.get("distill") or {}).get("skipped"),
                        "the solver is never handed a window this cycle cannot name")


class FourSeatsOneCycle(unittest.TestCase):
    """Step 8b-4: several seats distilled and hot-swapped together, and nothing writing over anything.

    The Step 8b-3 desk run cut one seat and its delta landed in `logs/tmp/s8b3_online/l8b2-0000.bank128` -- a leaf
    named by bank_split's plan `asset_prefix` (l8b2_distill.py:664), not by the seat.  Four seats on that default
    would each write the same leaf and the combined ledger would point all four at whichever seat finished last."""

    FOUR = ("24:370", "40:449", "27:311", "15:494")

    def test_four_seats_get_their_own_leaves_and_one_ledger_for_the_swap(self):
        rc, doc, world, run_dir, _ = run_live_cycle(seats=self.FOUR)
        self.assertEqual(rc, 0, "problems: %s" % doc.get("problems"))
        self.assertEqual(len(world.state["solver_argv"]), 4, "the solver is called once per seat")
        prefixes = [one[one.index("--asset-prefix") + 1] for one in world.state["solver_argv"]]
        self.assertEqual(prefixes, ["l8b2-24-370", "l8b2-40-449", "l8b2-27-311", "l8b2-15-494"],
                         "the delta bank and the staging GGUF are both named by --asset-prefix, so four seats on the "
                         "default prefix write over one another")
        ledgers = [one[one.index("--delta-ledger") + 1] for one in world.state["solver_argv"]]
        self.assertEqual(len(set(ledgers)), 4, "one shared ledger leaf is the same collision one file over")
        with io.open(doc["distill"]["ledger"], encoding="utf-8") as fh:
            rows = [line for line in fh.read().splitlines() if line.strip() and not line.startswith("#")]
        self.assertEqual(len(rows), 4, "the hot swap is asked with one noted row per seat, not %d" % len(rows))
        banks = sorted({line.split("bank=")[1].split()[0] for line in rows})
        bases = sorted({line.split("base=")[1].split()[0] for line in rows})
        self.assertEqual(len(banks), 4, "two seats point at one bank: %s" % banks)
        self.assertEqual(len(bases), 4, "two seats sit on one base: %s" % bases)
        for one in banks:
            self.assertTrue(one.startswith("${L8B2_OUT}/"),
                            "%s is not a ${NAME} reference the engine can resolve (bank128.hpp:1069-1090)" % one)
        for one in bases:
            self.assertTrue(one.startswith("${ZB128_L8_OUT}/"),
                            "%s is not a ${NAME} reference the engine can resolve (engine.cu resolve_ref)" % one)
        self.assertEqual(doc["distill"]["skipped_seats"], [])
        self.assertEqual(doc["apply"]["problems"], [])
        self.assertEqual(len(doc["distill"]["seats"]), 4)

    def test_a_seat_the_pass_never_fired_in_is_skipped_and_said_out_loud(self):
        # `l2: dyn` moves seats between the cards and the tier while the process runs: a seat that did not fire in
        # this cycle has no rows, and the solver would be handed a 64-byte header for it.
        rc, doc, world, _run, _ = run_live_cycle(seats=self.FOUR, fired_seats=("24:370", "40:449"))
        self.assertEqual(rc, 0, "a seat that fired nothing must not sink the cycle: %s" % doc.get("problems"))
        self.assertEqual(len(world.state["solver_argv"]), 2, "only the seats that fired get a solver call")
        skipped = {one["seat"]: one for one in doc["distill"]["skipped_seats"]}
        self.assertEqual(sorted(skipped), ["15:494", "27:311"], doc["distill"]["skipped_seats"])
        self.assertIn("window 1", skipped["27:311"]["why"], "the reader has to know which window was empty")
        with io.open(doc["distill"]["ledger"], encoding="utf-8") as fh:
            rows = [line for line in fh.read().splitlines() if line.strip() and not line.startswith("#")]
        self.assertEqual(len(rows), 2, "a skipped seat must not leave a stale row in the swap")

    def test_more_than_eight_seats_says_the_tap_stopped_reporting(self):
        """`L8TAP` answers the first eight named seats (src/l8_tap.hpp:81 kStatsSeats), so a ninth seat cannot be
        read as "fired zero times" -- the runner may skip it, but it has to say which of the two facts it saw."""
        nine = ("24:370", "40:449", "8:370", "40:141", "27:311", "44:402", "3:78", "15:494", "11:311")
        rc, doc, _world, _run, _ = run_live_cycle(seats=nine, fired_seats=nine[:2])
        self.assertEqual(rc, 0, doc.get("problems"))
        skipped = {one["seat"]: one for one in doc["distill"]["skipped_seats"]}
        self.assertEqual(len(skipped), 7, sorted(skipped))
        for seat in ("11:311", "44:402"):
            self.assertIn("src/l8_tap.hpp:81", skipped[seat]["why"], skipped[seat]["why"])
            self.assertIn("did not report", skipped[seat]["why"])

    def test_a_stale_ledger_from_a_dead_run_does_not_ride_into_the_swap(self):
        """A cycle that distills 24/370 must not reload a 40/449 row some earlier run left in the same directory."""
        run_dir = os.path.join(_tmp("l8b2o-stale-"), "run")
        rc, _doc, _world, _run, _ = run_live_cycle(seats=("24:370",), run_dir=run_dir)
        self.assertEqual(rc, 0)
        with open(os.path.join(run_dir, "graduates_40_449.txt"), "w", encoding="utf-8") as fh:
            fh.write("layer=40 expert=449 row=1 tag=LOWRANK_DELTA bank=${L8B2_OUT}/ghost.bank128 "
                     "base=${ZB128_L8_OUT}/ghost-id.bank128 digest=0123456789abcdef\n")
        rc, doc, world, _run, _ = run_live_cycle(seats=("24:370",), run_dir=run_dir)
        self.assertEqual(rc, 0, doc.get("problems"))
        self.assertEqual(doc["distill"]["ledger_lines_from"], ["graduates_24_370.txt"],
                         "the combined ledger may only name ledgers this cycle wrote: %s"
                         % doc["distill"]["ledger_lines_from"])
        self.assertFalse(os.path.exists(os.path.join(run_dir, "graduates_40_449.txt")),
                         "a dead run's ledger is what a reload would fold next time, so it has to go first")
        self.assertEqual(len(world.state["solver_argv"]), 1)

    def test_the_reference_a_question_carries_is_the_teacher_and_only_failures_are_hinted(self):
        rc, doc, _world, run_dir, _ = run_live_cycle(extra=["--use-reference-teacher", "--focus-failed"])
        self.assertEqual(rc, 0, doc.get("problems"))
        self.assertEqual(doc["hint"]["source"], "reference")
        self.assertEqual(doc["hint"]["from_reference"], 2, "both questions carry a correction")
        self.assertEqual(doc["hint"]["focus_failed"]["ids"], ["b"],
                         "the fake grader passes a, so the correction the cycle needs is b's")
        self.assertEqual(doc["hint"]["focus_failed"]["covered"], 1)
        self.assertEqual(doc["hint"]["carried"], 1, "the hint rides into exactly the failed question")
        hinted = pilot.read_jsonl(os.path.join(run_dir, "set_hinted.jsonl"))
        self.assertEqual([str(one.get("id")) for one in hinted], ["b"])
        self.assertIn("Reference solution:", hinted[0]["prompt"])
        self.assertIn("n * (n + 1) // 2", hinted[0]["prompt"], "the reference did not reach the hinted prompt")

    def test_a_teacher_that_covers_none_of_the_failures_says_so_instead_of_restating_the_mother(self):
        rc, doc, _world, _run, _ = run_live_cycle(extra=["--focus-failed"])    # self-hint only: no correction exists
        self.assertEqual(rc, 0, doc.get("problems"))
        self.assertEqual(doc["hint"]["source"], "self-hint")
        self.assertEqual(doc["hint"]["focus_failed"]["covered"], 0)
        self.assertIn("no correction", str(doc["hint"]["focus_failed"].get("warning", "")),
                      "a focused pass with nothing to correct has to be reported, not scored as a teacher pass")


class PerItemPairCollection(unittest.TestCase):
    """One question per window on both sides, joined on the task's own token column (Step 8b-4b).

    The desk run of 2026-12-29 (`97a64bb49`, `logs/tmp/s8b8_online/run.json`) asked twelve questions into one window
    and six into the next, then handed both whole passes to the solver.  `l8b2_distill.py:tap_input` joined them on a
    bare `token_pos`, so question A's token 3 met question B's token 3 -- and the hinted question had also moved up
    behind the reference the teacher put in front of it (`l8b2_pilot.py:622`).  Out of 1,136..1,334 recorded rows the
    fit read 87..96 (`first_token 1`, `last_token 95`), and both scores stood still.  The cycle now rotates the tap
    between the two windows of each failed question, and `--tap-pairs` carries the pairing to the solver: a token in
    one of those windows can only be that question's token."""

    TEACH = ["--use-reference-teacher", "--focus-failed"]

    def paired(self, extra=()):
        return run_live_cycle(extra=list(self.TEACH) + list(extra))

    def test_a_failed_question_becomes_two_windows_and_one_pair(self):
        rc, doc, world, run_dir, _ = self.paired()
        self.assertEqual(rc, 0, doc.get("problems"))
        self.assertEqual(doc["pairs"]["mode"], "per_item_suffix")
        self.assertEqual(doc["pairs"]["ids"], ["b"], "the fake grader passes a, so b is the pair to take")
        self.assertEqual(doc["pairs"]["asked"], 1)
        self.assertEqual(doc["pairs"]["uncovered"], [])
        self.assertEqual(doc["pairs"]["problems"], [])
        self.assertEqual(world.state["rotates"], 4,
                         "the boot's window, the forward pass, then one plain and one hinted window per pair")
        self.assertEqual(sorted(doc["windows"]), ["0", "1", "2", "3"])
        for leaf in ("b.plain.jsonl", "b.hinted.jsonl", "resp_b_plain.jsonl", "resp_b_hinted.jsonl"):
            self.assertTrue(os.path.exists(os.path.join(run_dir, "pairs", leaf)),
                            "%s is the pair's own evidence and it is missing" % leaf)
        self.assertTrue(os.path.exists(os.path.join(run_dir, "set_failed.jsonl")))

    def test_the_manifest_names_two_windows_and_never_the_same_one_twice(self):
        rc, doc, _world, run_dir, _ = self.paired()
        self.assertEqual(rc, 0, doc.get("problems"))
        path = doc["pairs"]["manifest"]
        self.assertEqual(path, os.path.join(run_dir, "tap_pairs.json"))
        with io.open(path, encoding="utf-8") as fh:
            man = json.load(fh)
        self.assertEqual(man["alignment_mode"], "per_item_suffix")
        self.assertEqual(len(man["pairs"]), 1)
        pair = man["pairs"][0]
        self.assertEqual(pair["item"], "b")
        self.assertNotEqual(pair["plain"], pair["target"],
                            "a pair that names one window twice is 8b-4's mix with a new name")
        self.assertIn("-g2-", os.path.basename(pair["plain"]))
        self.assertIn("-g3-", os.path.basename(pair["target"]))
        self.assertGreater(pair["question_tokens"], 0)

    def test_the_shift_is_what_the_endpoint_answered_and_nothing_else(self):
        rc, doc, _world, _run, _ = self.paired()
        self.assertEqual(rc, 0, doc.get("problems"))
        one = doc["pairs"]["windows"][0]
        self.assertEqual(one["item"], "b")
        self.assertGreater(one["hinted_prompt_tokens"], one["question_tokens"],
                           "the reference rides in front of the task, so the hinted prompt is the longer one")
        self.assertEqual(one["shift"], one["hinted_prompt_tokens"] - one["question_tokens"])
        self.assertGreater(one["plain_rows"].get("24:370", 0), 0)
        self.assertGreater(one["hinted_rows"].get("24:370", 0), 0)

    def test_the_solver_is_handed_the_manifest_and_not_two_whole_passes(self):
        rc, doc, world, _run, _ = self.paired()
        self.assertEqual(rc, 0, doc.get("problems"))
        argv = world.state["solver_argv"][0]
        self.assertIn("--tap-pairs", argv)
        self.assertEqual(argv[argv.index("--tap-pairs") + 1], doc["pairs"]["manifest"])
        self.assertNotIn("--tap", argv, "a mixed whole pass must not ride along behind the manifest")
        self.assertNotIn("--tap-target", argv)
        self.assertIn("pair", doc["distill"]["tap_source"], doc["distill"]["tap_source"])

    def test_the_hinted_side_is_still_graded_from_the_pairs_it_asked(self):
        rc, doc, _world, run_dir, _ = self.paired()
        self.assertEqual(rc, 0, doc.get("problems"))
        hinted = doc["pass_hinted"]
        self.assertTrue(GRADE_KEYS.issubset(set(hinted)), sorted(GRADE_KEYS - set(hinted)))
        self.assertEqual(hinted["grade_rc"], 0)
        self.assertEqual(hinted["responses"], os.path.join(run_dir, "resp_hinted.jsonl"))
        self.assertIn("per-question", str(hinted.get("graded_from", "")), "the reader has to know it was not a pass")
        self.assertEqual([one["id"] for one in pilot.read_jsonl(hinted["responses"])], ["b"])
        merged = pilot.read_jsonl(os.path.join(run_dir, "set_hinted.jsonl"))
        self.assertEqual([one["id"] for one in merged], ["b"])
        self.assertIn("n * (n + 1) // 2", merged[0]["prompt"], "the correction has to be in the hinted prompt")

    def test_no_align_per_item_keeps_the_two_whole_passes(self):
        rc, doc, world, _run, _ = self.paired(extra=["--no-align-per-item"])
        self.assertEqual(rc, 0, doc.get("problems"))
        self.assertEqual(doc["pairs"]["mode"], "whole_pass")
        self.assertEqual(world.state["rotates"], 3, "the 8b-4 shape is still reachable, and still three windows")
        argv = world.state["solver_argv"][0]
        self.assertNotIn("--tap-pairs", argv)
        self.assertIn("--tap", argv)
        self.assertIn("--tap-target", argv)
        self.assertNotIn("graded_from", doc["pass_hinted"], "the whole pass is graded by the grader, not merged")

    def test_a_teacher_that_covers_nobody_pairs_nothing_and_says_so(self):
        rc, doc, world, _run, _ = run_live_cycle(extra=["--focus-failed"])       # self-hint only: nothing to correct
        self.assertEqual(rc, 0, doc.get("problems"))
        self.assertEqual(doc["pairs"]["mode"], "whole_pass")
        self.assertIn("nothing was left to pair", str(doc["pairs"].get("note", "")),
                      "a focused pass with no corrections is a note, not a silent whole pass")
        self.assertEqual(world.state["rotates"], 3)
        self.assertNotIn("--tap-pairs", world.state["solver_argv"][0])

    def test_the_pair_cap_spends_its_windows_on_the_worst_questions_first(self):
        three = [{"id": "a", "prompt": "reverse a list", "reference": "def rev(xs):\n    return xs[::-1]\n"},
                 {"id": "b", "prompt": "sum a range", "reference": "def total(n):\n    return n * (n + 1) // 2\n"},
                 {"id": "c", "prompt": "count the vowels in a word", "reference": "def cs(s):\n    return 0\n"}]
        capped = run_live_cycle(coding_items=three, extra=list(self.TEACH) + ["--per-item-cap", "1"])
        self.assertEqual(capped[0], 0, capped[1].get("problems"))
        self.assertEqual(capped[1]["hint"]["focus_failed"]["ids"], ["b", "c"], "two failures, one pair asked")
        self.assertEqual(capped[1]["pairs"]["asked"], 1)
        self.assertEqual(capped[1]["pairs"]["uncovered"], ["c"], "the pair left out is named, not dropped quietly")
        self.assertEqual(capped[2].state["rotates"], 4, "the boot, the forward pass, then one plain and one hinted")
        every = run_live_cycle(coding_items=three, extra=list(self.TEACH))
        self.assertEqual(every[0], 0, every[1].get("problems"))
        self.assertEqual(every[1]["pairs"]["asked"], 2, "with no cap both failures get a pair")
        self.assertEqual(every[1]["pairs"]["uncovered"], [])
        self.assertEqual(every[2].state["rotates"], 6, "two pairs is two window-pairs more, one question each")

    def test_a_seat_the_pair_windows_never_fired_in_is_skipped_naming_the_pair_windows(self):
        rc, doc, _world, _run, _ = run_live_cycle(seats=("24:370", "40:449"), fired_seats=("24:370",),
                                                  extra=list(self.TEACH))
        self.assertEqual(rc, 0, doc.get("problems"))
        self.assertEqual([one["seat"] for one in doc["distill"]["skipped_seats"]], ["40:449"])
        self.assertIn("the pair windows", doc["distill"]["skipped_seats"][0]["why"],
                      "with a manifest the emptiness is in the pair windows, not in window 1 or 2")
        self.assertEqual(len(doc["distill"]["seats"]), 1)

    def test_the_pass_reports_the_prompt_token_count_of_every_question(self):
        """The shift is read off the endpoint, so `ask_texts` has to keep the count the answer came with."""
        import l8_teacher as lt_mod
        old_ask, old_load = lt_mod.ask, lt_mod.load_items
        try:
            lt_mod.load_items = lambda path: [{"id": "q1", "prompt": "one two three"},
                                              {"id": "q2", "prompt": "four five six seven"}]
            lt_mod.ask = lambda base, item, **kw: ({"content": "an answer", "reasoning_content": "",
                                                    "prompt_tokens": 1 + len(str(item["prompt"]).split()),
                                                    "completion_tokens": 2, "elapsed_s": 0.1}, "")
            got, meta = oi.ask_texts("http://127.0.0.1:8002", "set.jsonl",
                                     os.path.join(_tmp("l8b2o-pt-"), "resp.jsonl"), "probe", 0.0, 64)
        finally:
            lt_mod.ask, lt_mod.load_items = old_ask, old_load
        self.assertEqual(meta["prompt_tokens"], {"q1": 4, "q2": 5}, meta["prompt_tokens"])
        self.assertEqual(sorted(got), ["q1", "q2"])

class ReadingTheShift(unittest.TestCase):
    """Before against after: the experience set may gain, the held-out set may not lose."""

    def test_a_gain_is_reported_and_a_held_out_loss_fails_the_run(self):
        before = {"pass_at_1": 0.5, "ok_ids": ["a"], "sha_responses": "s1", "broken": 0}
        after = {"pass_at_1": 1.0, "ok_ids": ["a", "b"], "sha_responses": "s2", "broken": 0}
        row = oi.shift_row(before, after, "experience set (exp.jsonl)", gate=True)
        self.assertEqual(row["problems"], [])
        self.assertTrue(row["improved"])
        self.assertEqual(row["fixed_ids"], ["b"])
        self.assertEqual(row["broke_ids"], [])
        back = oi.shift_row(after, before, "held-out set (heldout.jsonl)", gate=True)
        self.assertTrue(back["regressed"])
        self.assertEqual(back["broke_ids"], ["b"])
        self.assertEqual(len(back["problems"]), 1, back["problems"])

    def test_more_broken_answers_gate_even_when_the_pass_at_1_stands_still(self):
        before = {"pass_at_1": 0.5, "ok_ids": ["a"], "sha_responses": "s1", "broken": 0}
        after = {"pass_at_1": 0.5, "ok_ids": ["a"], "sha_responses": "s2", "broken": 2}
        row = oi.shift_row(before, after, "held-out set", gate=True)
        self.assertTrue(any("broken" in one for one in row["problems"]), row["problems"])
        loose = oi.shift_row(before, after, "experience set", gate=False)
        self.assertEqual(loose["problems"], [], "only the held-out set is certified here")

    def test_an_answer_with_no_number_is_a_problem_and_never_a_zero(self):
        row = oi.shift_row({}, {}, "held-out set", gate=True)
        self.assertTrue(any("not a number" in one for one in row["problems"]), row["problems"])
        self.assertNotIn("improved", row, "a shift that was never measured cannot be called an improvement")

    def test_the_helpers_that_build_the_teacher(self):
        self.assertEqual(oi.seat_asset_prefix("24:370"), "l8b2-24-370")
        self.assertEqual(oi.seat_asset_prefix("40:449"), "l8b2-40-449")
        root = _tmp("l8b2o-refs-")
        leaf = os.path.join(root, "set.jsonl")
        with open(leaf, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": "a", "prompt": "p", "check": "plain",
                                 "reference": "def a():" + chr(92) + "n    return 1" + chr(92) + "n"}) + chr(10))
            fh.write(json.dumps({"id": "b", "prompt": "q", "check": "plain"}) + chr(10))
        refs = oi.reference_answers(leaf)
        self.assertEqual(sorted(refs), ["a"], "a question with no reference cannot teach anything")
        narrowed, kept = oi.narrow_items(leaf, ["b"], os.path.join(root, "narrow.jsonl"))
        self.assertEqual(kept, 1)
        self.assertEqual([str(one.get("id")) for one in pilot.read_jsonl(narrowed)], ["b"])



class _Capture:
    """Stand in for stdout so main()'s printed document can be read back as JSON."""

    def __init__(self):
        self._lines = []

    def write(self, text):
        self._lines.append(str(text))
        return len(str(text))

    def flush(self):
        pass

    def text(self):
        return "".join(self._lines)


class BundleAndCodeTokens(unittest.TestCase):
    """Step 8b-5: N neighbours crystallized into ONE bank at rank > 1, and the answer's own tokens in the pair.

    One seat, one bank, rank 1: a delta bank's basis is its own meta row, so `encode-delta` charges the difference
    `count x row_bytes` and one row carries one rank term (bank_split.hpp:2475, bank128.hpp:1726-1731).  The capacity
    the Phase A desk run needed is the shape `l8_fork.py --seats` already cuts -- neighbours of one layer inside one
    run (l8_fork.py:218-241) fork one multi-row base bank, and rank <= min(N, DA_RANK_MAX=8) is legal on it.  The
    other half of the step is the pair's content: the tokens that write the code, not only the tokens that read the
    question (`--distill-code-tokens`)."""

    # Layer 24 and not layer 8: a bundle needs a base the fork can cut, and blk.8's `ffn_down_exps` is `Q2_0`
    # (64 values in a block where the tier slices in 32s -- l8_fork.py:418, expert_fill.hpp:156).  Two tests below
    # hold what 8:370 now answers instead.
    NEIGHBOURS = ("24:370", "24:371", "24:372", "24:373")
    HELDOUT = os.path.join(HERE, "l8_bench_online_heldout.jsonl")

    @staticmethod
    def _mother():
        mother = os.environ.get("STRATA_MOTHER_GGUF") or pilot.MOTHER_DEFAULT
        if not os.path.exists(mother):
            raise unittest.SkipTest("the mother shard is not mounted: %s" % mother)
        return mother

    def test_rank_four_over_four_seats_is_one_fork_and_one_ledger_of_four_rows(self):
        rc, doc, world, run_dir, booted = run_live_cycle(
            seats=self.NEIGHBOURS, boot=True, mother=self._mother(),
            extra=["--rank", "4", "--use-reference-teacher", "--focus-failed"])
        self.assertEqual(rc, 0, "problems: %s" % doc.get("problems"))
        self.assertEqual(len(world.state["solver_argv"]), 1,
                         "a bundle forks once; four calls would be four rank-1 banks wearing a bundle's name")
        argv = world.state["solver_argv"][0]
        self.assertEqual(argv[argv.index("--seat") + 1], ",".join(self.NEIGHBOURS),
                         "the list goes whole to the solver, which decides which seats have rows")
        self.assertEqual(argv[argv.index("--rank") + 1], "4")
        self.assertEqual(argv[argv.index("--asset-prefix") + 1], "l8b2b-24-370",
                         "a bundle under the per-seat prefix would write over a single seat's bank")
        self.assertEqual(argv[argv.index("--delta-ledger") + 1],
                         os.path.join(run_dir, "graduates_bundle_24_370_x4.txt"))
        self.assertIn("--tap-pairs", argv)
        one = doc["distill"]["seats"][0]
        self.assertTrue(one["bundle"], "the row has to say it was a bundle, not pretend to be a seat")
        self.assertEqual(one["rank"], 4)
        self.assertEqual(doc["distill"]["skipped_seats"], [])
        self.assertEqual(doc["apply"]["problems"], [])
        with io.open(doc["distill"]["ledger"], encoding="utf-8") as fh:
            rows = [line for line in fh.read().splitlines() if line.strip() and not line.startswith("#")]
        self.assertEqual(len(rows), 4, "the swap notes one row per seat, not %d" % len(rows))
        banks = {line.split("bank=")[1].split()[0] for line in rows}
        bases = {line.split("base=")[1].split()[0] for line in rows}
        self.assertEqual(len(banks), 1, "N rows share ONE delta bank, which is what makes the rank legal: %s" % banks)
        self.assertEqual(len(bases), 1, "one forked base bank sits under all N rows: %s" % bases)
        self.assertNotEqual(banks.pop(), bases.pop(), "the delta and the base it adds itself onto are different banks")
        self.assertEqual(booted["fold_mib"], 256,
                         "rank 4 needs FNX_PF_DELTA_FOLD_MIB opened: the default 128 splits into 64 MiB of basis, "
                         "three rank terms at 2560 channels (delta_fold.hpp:103-110)")

    def test_a_rank_1_pair_of_seats_still_distills_one_seat_at_a_time(self):
        """Backwards compatibility: bundling is an ask, not a default."""
        rc, doc, world, _run, booted = run_live_cycle(seats=("8:370", "8:371"), boot=True)
        self.assertEqual(rc, 0, doc.get("problems"))
        self.assertFalse(doc["bundle"]["asked"], "rank 1 over two seats is two rank-1 banks, as it always was")
        self.assertEqual(len(world.state["solver_argv"]), 2)
        for argv in world.state["solver_argv"]:
            self.assertNotIn(",", argv[argv.index("--seat") + 1])
            self.assertTrue(argv[argv.index("--asset-prefix") + 1].startswith("l8b2-8-"),
                            "a single seat keeps its own leaf")
        self.assertEqual(booted["fold_mib"], 0, "no bundle, no knob: the stage keeps delta_fold.hpp's own split")

    def _dry(self, seats, rank, extra=()):
        mother = self._mother()
        done = run_cli("--dry-run", "--out-dir", os.path.join(_tmp("l8b2o-bdry-"), "x"), "--seat",
                       ",".join(seats), "--rank", str(rank), "--mother-gguf", mother, *extra)
        return done, json.loads(done.stdout)

    def test_a_neighbour_bundle_and_code_tokens_price_themselves_on_the_mother_header(self):
        done, doc = self._dry(self.NEIGHBOURS, 4, extra=["--distill-code-tokens", "--use-reference-teacher",
                                                          "--focus-failed", "--eval-set", self.HELDOUT])
        self.assertEqual(done.returncode, 0, done.stdout[-600:])
        self.assertTrue(doc["ok"], doc.get("dry_run_problems"))
        self.assertEqual(doc["rank"], 4)
        self.assertTrue(doc["distill_code_tokens"], "the plan has to say the pair carries the answer's tokens")
        self.assertEqual(doc["code_tokens_max_new"], 1, "the pair is a prefill: nothing is generated")
        self.assertEqual(doc["bundle"]["can"], True, doc["bundle"].get("why"))
        self.assertEqual(doc["bundle"]["runs"], 1, "one run of neighbouring experts is one bank")
        self.assertEqual(len(doc["bundle"]["rows"]), 4)
        self.assertEqual([doc["bundle"]["rows"][i + 1] - doc["bundle"]["rows"][i] for i in range(3)], [1, 1, 1],
                         "the fork's rows are consecutive experts of one layer (l8_fork.py:218-241)")
        self.assertEqual(doc["bundle"]["fold_mib"], 256)
        self.assertEqual(doc["bundle"]["prefix"], "l8b2b-24-370")
        self.assertTrue(doc["bundle"]["ledger"].endswith("graduates_bundle_24_370_x4.txt"))
        joined = "\n".join(doc["cycle"])
        self.assertIn("bundle: one solver call", joined, "the plan says four seats, one fork")
        self.assertIn("code_token_items", joined, "the plan says which pass carries the code tokens")

    def test_a_q2_0_bundle_is_refused_by_the_header_before_a_single_question_is_asked(self):
        """`8:370..373` is one legal run of neighbours at a legal rank, and the plan still says no.

        The Phase A desk run found this at minute five: the four seats fitted on the 5070 (-64% MSE each) and only
        then did the fork refuse to cut their identity base."""
        done, doc = self._dry(("8:370", "8:371", "8:372", "8:373"), 4)
        self.assertEqual(done.returncode, 1, "a layer that cannot be crystallized must not exit 0")
        self.assertFalse(doc["ok"])
        self.assertEqual(doc["bundle"]["can"], False)
        joined = "\n".join(list(doc.get("dry_run_problems") or []) + [str(doc["bundle"].get("why"))])
        self.assertIn("Q2_0", joined, "the type is the fact the plan has to say")
        self.assertIn("64 values in one block, not 32", joined)
        self.assertIn("expert_fill.hpp:156", joined)
        self.assertIn("l8_fork.py:418", joined)
        self.assertIn("24:370,24:371,24:372,24:373", joined, "and the shape that would have worked")

    def test_rank_one_names_the_layer_it_would_have_lost(self):
        """A scattered rank-1 table skips the bundle question entirely -- and the base is still a fork's cut.

        The plan therefore answers the block rule for every seat it names, whatever the rank.  Layer 8 is the seat the
        desk run lost at 8:370; a plan that carried it silently would ask 12 questions first."""
        done, doc = self._dry(("8:370",), 1)
        self.assertEqual(done.returncode, 1, done.stdout[-600:])
        self.assertFalse(doc["ok"], "naming an uncutable layer is a problem, not a note")
        self.assertFalse(doc["bundle"]["asked"], "one seat at rank 1 is still no bundle")
        self.assertEqual([one["layer"] for one in doc["seats_cut"]["layers"] if not one["cut_ok"]], [8])
        joined = "\n".join(doc.get("dry_run_problems") or [])
        self.assertIn("layer 8 cannot be crystallized", joined)
        self.assertIn("Q2_0", joined)
        good = self._dry(("24:370", "40:449"), 1)[1]
        self.assertTrue(good["ok"], good.get("dry_run_problems"))
        self.assertEqual([one["layer"] for one in good["seats_cut"]["layers"] if not one["cut_ok"]], [])

    def test_seats_from_two_layers_refuse_the_bundle_before_a_single_question_is_asked(self):
        done, doc = self._dry(("24:370", "40:449"), 4)
        self.assertEqual(done.returncode, 1, "a bundle that cannot exist must not exit 0")
        self.assertFalse(doc["ok"])
        self.assertEqual(doc["bundle"]["can"], False)
        joined = "\n".join(list(doc.get("dry_run_problems") or []) + [str(doc["bundle"].get("why"))])
        self.assertIn("l8_fork.py:218-241", joined, "the refusal has to name the layout rule it hit")
        self.assertIn("24:370,24:371,24:372,24:373", joined, "and the shape that would have worked")

    def test_code_token_items_paste_the_answer_behind_the_question_and_pin_one_token(self):
        root = _tmp("l8b2o-ct-")
        coding = os.path.join(root, "coding.jsonl")
        with io.open(coding, "w", encoding="utf-8") as fh:
            for one in ({"id": "a", "prompt": "reverse a list", "reference": "def rev(xs):\n    return xs[::-1]\n"},
                        {"id": "b", "prompt": "sum a range",
                         "reference": "def total(n):\n    return n * (n + 1) // 2\n"}):
                fh.write(json.dumps(one, ensure_ascii=False, sort_keys=True) + "\n")
        answers = {"b": "def total(n):\n    return n * (n + 1) // 2\n"}
        pair_dir = os.path.join(root, "pairs")
        os.makedirs(pair_dir, exist_ok=True)   # main() creates it first (l8b2_online_idle.py:1055-1056), and so do we
        path, count = oi.code_token_items(coding, ["b"], answers, os.path.join(pair_dir, "b.plain.jsonl"))
        rows = pilot.read_jsonl(path)
        self.assertEqual((count, len(rows)), (1, 1), "only the question being paired is written")
        self.assertEqual(rows[0]["id"], "b")
        self.assertEqual(rows[0]["max_tokens"], 1, "the endpoint prefills the code and answers one token")
        self.assertTrue(str(rows[0]["prompt"]).startswith("sum a range"), "the question still comes first")
        self.assertIn("Reference solution (write exactly this yourself):", rows[0]["prompt"])
        self.assertTrue(str(rows[0]["prompt"]).endswith("    return n * (n + 1) // 2\n"),
                        "the code sits at the END, so both sides of the pair share that suffix")
        self.assertNotIn("reverse", json.dumps(rows), "a question nobody failed is not carried along")

    def test_a_code_token_pair_carries_the_same_code_on_both_sides_and_says_it_generated_nothing(self):
        rc, doc, world, run_dir, _ = run_live_cycle(extra=["--use-reference-teacher", "--focus-failed",
                                                           "--distill-code-tokens"])
        self.assertEqual(rc, 0, "problems: %s" % doc.get("problems"))
        self.assertEqual(doc["pairs"]["mode"], "per_item_suffix")
        self.assertTrue(doc["pairs"]["code_tokens"], "the reader has to know the pair carried the answer too")
        plain = pilot.read_jsonl(os.path.join(run_dir, "pairs", "b.plain.jsonl"))
        hinted = pilot.read_jsonl(os.path.join(run_dir, "pairs", "b.hinted.jsonl"))
        self.assertEqual([str(one["id"]) for one in (plain + hinted)], ["b", "b"])
        self.assertEqual(plain[0]["max_tokens"], 1)
        self.assertNotIn("Study the reference", plain[0]["prompt"],
                         "the plain window's code is teacher-forced, not hinted")
        self.assertIn("Study the reference", hinted[0]["prompt"])
        self.assertTrue(str(hinted[0]["prompt"]).endswith(str(plain[0]["prompt"])),
                        "the hint rides in FRONT, so question and code stay one shared suffix")
        self.assertIn("says nothing about the answer", str(doc["pass_hinted"].get("note", "")),
                      "a one-token prefill cannot be scored: the cycle has to say so")
        self.assertIn("--tap-pairs", world.state["solver_argv"][0])


class Adoption(unittest.TestCase):
    """Step 8b-6's other door: keep what a cycle proved, and never leave a server holding an uncertified one.

    The live run of 2026-12-30 (logs/tmp/s8b16_loop_r2/loop_once.json) is why all four tests below exist.  The
    improvement was real -- held-out 0.583 -> 0.667, 536 prefill and 15,670 decode launches -- and the *copy* died:
    `promote_cycle` reached `io.open(...)` in a file that never imports `io`, raised `NameError: name 'io' is not
    defined`, and the run walked out with the **temporary** ledger loaded at gen 1 in an 8002 nobody restarted, while
    the loop wrote `action: error` and adopted nothing.  So an adopt is now judged on three things it was not: that
    the adopted ledger names bytes which exist and keep existing once the temp files are swept, that the running
    engine is actually reloaded onto that copy rather than left on the temp ledger, and that a failure or a raise
    anywhere inside the adopt puts the engine back the way it came."""

    PREFIX = "l8b2-24-370"
    ROW = ("layer=24 expert=370 row=1 tag=LOWRANK_DELTA bank=${L8B2_OUT}/%s "
           "base=${ZB128_L8_OUT}/%s digest=0123456789abcdef\n")

    def _crystallized_run(self, prefix="l8b2o-adopt-"):
        """A run directory as a crystallized cycle leaves it: delta bank, index, identity base, and the ledger."""
        out_dir = os.path.join(_tmp(prefix), "run")
        os.makedirs(os.path.join(out_dir, "base"), exist_ok=True)
        payloads = {}
        for folder, name in ((out_dir, "%s-0000.bank128" % self.PREFIX),
                             (out_dir, "%s-0000.bank128.idx" % self.PREFIX),
                             (os.path.join(out_dir, "base"), "%s-id.bank128" % self.PREFIX),
                             (os.path.join(out_dir, "base"), "%s-id.bank128.idx" % self.PREFIX)):
            body = ("%s|" % name).encode("utf-8") * 64        # each file its own bytes, so a swap of copies fails
            with open(os.path.join(folder, name), "wb") as writer:
                writer.write(body)
            payloads[name] = body
        ledger = os.path.join(out_dir, "fold_source_online.txt")
        with open(ledger, "w", encoding="utf-8") as writer:
            writer.write(self.ROW % ("%s-0000.bank128" % self.PREFIX, "%s-id.bank128" % self.PREFIX))
        # the solver's own book of what went into the bank: small, and the only thing that says which rows an
        # adopted generation carries (`promote_cycle` copies `*.manifest` and `graduates_*.txt` alongside the rows)
        with open(os.path.join(out_dir, "%s.manifest" % self.PREFIX), "w", encoding="utf-8") as writer:
            writer.write("layer=24 expert=370 rows=1 rank=1\n")
        with open(os.path.join(out_dir, "graduates_24_370.txt"), "w", encoding="utf-8") as writer:
            writer.write(self.ROW % ("%s-0000.bank128" % self.PREFIX, "%s-id.bank128" % self.PREFIX))
        return out_dir, ledger, payloads

    @staticmethod
    def _adopted_row(path):
        """The one non-comment row of an adopted ledger, as `{key: value}`."""
        with open(path, encoding="utf-8") as reader:
            rows = [one.strip() for one in reader.read().splitlines()
                    if one.strip() and not one.startswith("#")]
        assert len(rows) == 1, "an adopt of one cycle notes one row, and it said %r" % rows
        return dict(one.split("=", 1) for one in rows[0].split())

    def test_an_adopt_copies_the_banks_and_the_ledger_that_names_the_copies(self):
        """The line that raised, walked with real files on a real drive."""
        out_dir, ledger, payloads = self._crystallized_run()
        place = oi.promote_place(out_dir, "")
        self.assertTrue(place["ok"], place.get("why"))
        self.assertEqual(place["rel"], "adopted/gen_0001")
        promoted = oi.promote_cycle(out_dir, place, ledger)
        self.assertEqual(promoted["problems"], [], promoted["problems"])
        self.assertEqual(promoted["rows"], 1)
        self.assertGreater(promoted["bytes"], 0, "an adopt that copied nothing copied nothing")
        self.assertEqual(promoted["ledger"],
                         os.path.join(out_dir, "adopted", "gen_0001", "fold_source_adopted.txt"))
        self.assertTrue(os.path.exists(promoted["ledger"]), "an adopted ledger has to be a file a reload can read")

        row = self._adopted_row(promoted["ledger"])
        self.assertEqual(row["bank"], "${L8B2_OUT}/adopted/gen_0001/%s-0000.bank128" % self.PREFIX,
                         "a row still naming the temp leaf is a row the next cycle overwrites")
        # The identity base does NOT travel. Its digest was folded over the reference STRING the ledger carried
        # (delta_decode.hpp:185-195), and the engine asks with that same string (engine.cu:2838-2845), so rebasing
        # `base=` onto a copy is enough to refuse every row -- which is what the grow run of 2026-12-31 lost
        # gen_0001 and gen_0002 to (grow log 5777-5784: `delta fold ... 6 refused`, tier registry 0 rows).
        self.assertEqual(row["base"], "${ZB128_L8_OUT}/%s-id.bank128" % self.PREFIX,
                         "an adopted row that re-points its base re-folds a digest the bytes never moved")
        self.assertEqual(row["digest"], "0123456789abcdef",
                         "an adopt that copied a bank also has to leave the digest it certified alone")
        self.assertEqual([one["ref"] for one in promoted["bases"]],
                         ["${ZB128_L8_OUT}/%s-id.bank128" % self.PREFIX],
                         "the cycle has to record which original leaf its adopted row still leans on")
        self.assertEqual([one["path"] for one in promoted["bases"]],
                         [os.path.join(out_dir, "base", "%s-id.bank128" % self.PREFIX)])
        self.assertFalse(os.path.isdir(os.path.join(out_dir, "base", "adopted", "gen_0001")),
                         "a second copy of the identity bank is bytes nobody folds against -- the production "
                         "run grew 1.6 GiB of them for a digest nothing was reading")
        for key, leaf in (("bank", "%s-0000.bank128" % self.PREFIX), ("base", "%s-id.bank128" % self.PREFIX)):
            copied = oi.resolve_ledger_ref(row[key], out_dir)
            self.assertTrue(copied and os.path.exists(copied),
                            "%s=%s does not resolve to a file the engine could read" % (key, row[key]))
            with open(copied, "rb") as reader:
                self.assertEqual(reader.read(), payloads[leaf],
                                 "the adopted copy of %s is not the bytes this cycle ran" % leaf)
            self.assertTrue(os.path.exists(copied + ".idx"),
                            "%s went out without its index: a delta bank alone is a refusal at the next plan" % leaf)
        self.assertTrue(os.path.exists(os.path.join(out_dir, "adopted", "gen_0001", "%s.manifest" % self.PREFIX)),
                        "an adopted generation that cannot say which rows it carries is not an option a reader can use")

        # and it has to survive the thing that comes next: the following cycle's sweep takes the temp names back
        gone = oi.sweep(out_dir, os.path.join(out_dir, "tap"))
        self.assertIn("%s-0000.bank128" % self.PREFIX, gone["removed"],
                      "the sweep did not even reach the temp bank, so nothing was proven about the adopt")
        for key, leaf in (("bank", "%s-0000.bank128" % self.PREFIX), ("base", "%s-id.bank128" % self.PREFIX)):
            self.assertTrue(os.path.exists(oi.resolve_ledger_ref(row[key], out_dir)),
                            "%s disappeared with the temp files: the loaded difference is now a missing file" % key)
        # and it was the RULE that kept it, not the caller remembering: this sweep was handed no protect list at all
        self.assertIn("%s-id.bank128" % self.PREFIX, gone["protected"],
                      "the base leaf sits in the very directory the next cycle sweeps -- adopted_protected is the "
                      "only reason a rollback or a restart still finds the row it was certified against")

    def test_a_passing_cycle_with_keep_on_pass_reloads_the_adopted_ledger(self):
        """The adopt is not the copy: it is the engine reading the copy, so the LAST reload names the generation."""
        rc, doc, world, run_dir, _booted = run_live_cycle(extra=["--keep-on-pass"], write_banks=True)
        self.assertEqual(rc, 0, "problems: %s" % doc.get("problems"))
        decision = doc["decision"]
        self.assertTrue(decision["promote_asked"])
        self.assertEqual(decision["action"], "promote", decision["reason"])
        self.assertEqual(decision["problems"], [], decision["problems"])
        self.assertEqual(decision["gain"], 0.25, "the fake gains one of two questions: that is what is adopted")
        self.assertEqual(decision["promoted"]["generation"], "gen_0001")

        onto = decision["promoted_reload"]
        self.assertTrue(onto.get("ok"), "the adopted ledger never loaded: %s" % onto)
        self.assertEqual([one["gen"] for one in world.state["reloads"]], [1, 2],
                         "a swap and an adopt are two reloads, in that order")
        self.assertEqual(world.state["reloads"][0]["ledger"], doc["apply"]["ledger"])
        self.assertNotEqual(world.state["reloads"][0]["ledger"], decision["promoted_ledger"])
        self.assertEqual(world.state["reloads"][1]["ledger"], decision["promoted_ledger"],
                         "the engine was left on the temporary ledger, which is the 8b-6 bug wearing a green ok")
        self.assertEqual(decision["promoted_ledger"],
                         os.path.join(run_dir, "adopted", "gen_0001", "fold_source_adopted.txt"))
        self.assertTrue(os.path.exists(decision["promoted_ledger"]))

        # the way back is now that ledger, and the originals it was copied from stay where the live delta reads them
        self.assertTrue(doc["rollback"]["skipped"], doc["rollback"])
        self.assertIn("adopted ledger", doc["rollback"]["reason"])
        self.assertIn("%s-0000.bank128" % self.PREFIX, doc["sweep"]["protected"],
                      "the sweep took a bank the running engine is still reading")
        self.assertEqual(doc["same_process"]["restarts"], 0)
        self.assertEqual(doc["final_health"]["health"], 200)

    def test_an_adopt_that_raises_lands_the_engine_on_the_way_back(self):
        """8b-6's own first live run, reproduced: the copy raises, and the server must not keep the temp ledger."""
        real = oi.promote_cycle

        def explode(*_args, **_kwargs):
            raise NameError("name 'io' is not defined")

        oi.promote_cycle = explode
        try:
            rc, doc, world, run_dir, _booted = run_live_cycle(extra=["--keep-on-pass"], write_banks=True)
        finally:
            oi.promote_cycle = real
        self.assertEqual(rc, 1, "an adopt that raised cannot report a clean cycle")
        self.assertFalse(doc["ok"], doc.get("problems"))
        decision = doc["decision"]
        self.assertEqual(decision["action"], "rollback", decision)
        self.assertTrue(str(decision["promoted_raise"]).startswith("NameError: name 'io'"), decision["promoted_raise"])
        self.assertIn("the adopt raised NameError: name 'io' is not defined", doc["problems"], doc["problems"])
        self.assertFalse(doc["rollback"].get("skipped", False), "the engine was left wherever the copy died")
        self.assertEqual(doc["rollback"]["ledger"], "(the boot's own fold source: the mother with nothing added)")
        self.assertEqual(doc["rollback"]["gen"], 2)
        self.assertEqual(doc["reload_gen_final"], 2)
        self.assertEqual(world.state["reloads"][-1]["ledger"], "",
                         "the last thing the engine was told has to be the way back, not the temp ledger")
        self.assertFalse(os.path.isdir(os.path.join(run_dir, "adopted")),
                         "a generation that was never written must not read like one a later rollback could load")

    def test_a_broken_cycle_after_the_swap_lands_on_the_ledger_the_operator_named(self):
        """Nothing below the apply is reachable on a broken run, so the landing lives in the crash path too."""
        real = oi.promote_decision

        def explode(*_args, **_kwargs):
            raise RuntimeError("the shift table had no experience row")

        oi.promote_decision = explode
        try:
            rc, doc, world, _run, _booted = run_live_cycle(write_banks=True,
                                                           rollback_ledger=os.path.join("adopted", "gen_0007",
                                                                                       "fold_source_adopted.txt"))
        finally:
            oi.promote_decision = real
        self.assertEqual(rc, 1)
        self.assertTrue(str(doc.get("aborted", "")).startswith("RuntimeError: the shift table"), doc.get("aborted"))
        back = doc["rollback"]
        self.assertTrue(back.get("fail_closed"), "the crash path handed the engine back nowhere: %s" % back)
        self.assertEqual(back["ledger"], world.rollback_ledger,
                         "an operator who named a way back and had it on the drive should not be sent to the mother")
        self.assertEqual(world.state["reloads"][-1]["ledger"], world.rollback_ledger)
        self.assertEqual(doc["reload_gen_final"], 2)
        self.assertEqual(doc["final_health"]["health"], 200, "landing is a reload, never a restart")


class RepairedAdoptedBaseRefs(unittest.TestCase):
    """The damage the `base=` rebase left on the production drive, and the one desk command that undoes it.

    Every adopted generation the grow route wrote up to 2026-12-31 refused all six of its rows at the reload. The
    improvement behind them was real -- `l2: dyn: fired decode 31,318 / 32,444`, two `promotes` -- but the tier
    registry came back with 0 rows (grow log 5777-5784), because the old `promote_cycle` re-based `base=` onto
    `<out>/base/adopted/gen_NNNN/` and the digest a delta carries is folded over that reference STRING
    (delta_decode.hpp:185-195, asked with the ledger's own text at engine.cu:2838-2845). Same bytes, different
    digest, total refusal. The fix is in `promote_cycle`; these tests pin what it owes the drive it already wrote:
    a dry repair that writes nothing, an applied repair that keeps the digest, a base leaf the sweep had already
    taken back restored byte-for-byte out of the generation's own copy, and a fail-closed refusal to rewrite a
    ledger nothing on the drive can answer -- all of it without an engine, a port or a card."""

    LEAF = "l8b2-24-370-0000.bank128"
    BASE = "l8b2-24-370-id.bank128"
    DIGEST = "2e0f364fcf95d7c1"
    BROKEN = ("layer=24 expert=370 row=1 tag=LOWRANK_DELTA bank=${L8B2_OUT}/adopted/gen_0002/%s "
              "base=${ZB128_L8_OUT}/adopted/gen_0002/%s digest=%s\n")

    def _generation(self, base_leaf_on_drive=True):
        """One generation exactly as the broken code wrote it: banks copied, base copied, `base=` rebased."""
        out_dir = os.path.join(_tmp("l8b2o-repair-"), "live")
        gen = os.path.join(out_dir, "adopted", "gen_0002")
        gen_base = os.path.join(out_dir, "base", "adopted", "gen_0002")
        for folder in (gen, gen_base, os.path.join(out_dir, "base")):
            os.makedirs(folder, exist_ok=True)
        payloads = {}
        for folder, name in ((gen, self.LEAF), (gen, self.LEAF + ".idx"),
                             (gen_base, self.BASE), (gen_base, self.BASE + ".idx")):
            body = ("%s|" % name).encode("utf-8") * 32
            with open(os.path.join(folder, name), "wb") as writer:
                writer.write(body)
            payloads[name] = body
        ledger = os.path.join(gen, oi.ADOPTED_LEDGER_NAME)
        with open(ledger, "w", encoding="utf-8") as writer:
            writer.write(self.BROKEN % (self.LEAF, self.BASE, self.DIGEST))
        if base_leaf_on_drive:
            body = ("%s|" % self.BASE).encode("utf-8") * 32
            with open(os.path.join(out_dir, "base", self.BASE), "wb") as writer:
                writer.write(body)
            payloads[self.BASE] = body
        return out_dir, ledger, payloads

    @staticmethod
    def _row(path):
        with open(path, encoding="utf-8") as reader:
            rows = [one.strip() for one in reader.read().splitlines() if one.strip() and not one.startswith("#")]
        assert len(rows) == 1, rows
        return dict(one.split("=", 1) for one in rows[0].split())

    def test_un_rebase_base_ref_only_moves_an_adopted_sub_path(self):
        self.assertEqual(oi.un_rebase_base_ref("${ZB128_L8_OUT}/adopted/gen_0002/%s" % self.BASE),
                         "${ZB128_L8_OUT}/%s" % self.BASE)
        for untouched in ("${ZB128_L8_OUT}/%s" % self.BASE,
                          "${ZB128_L8_OUT}/adopted/gen_x/%s" % self.BASE,
                          "${ZB128_L8_OUT}/base/adopted/gen_0002/%s" % self.BASE,
                          "${ZB128_L8_OUT}/adopted/gen_0002",
                          "/an/absolute/leaf.bank128", ""):
            self.assertEqual(oi.un_rebase_base_ref(untouched), untouched,
                             "a repair that guesses at a reference it does not recognise is a second opinion nobody asked for")

    def test_a_dry_repair_names_the_repoint_and_writes_nothing(self):
        out_dir, ledger, _payloads = self._generation()
        with open(ledger, encoding="utf-8") as reader:
            before = reader.read()
        report = oi.repair_adopted_ledgers(out_dir)
        self.assertEqual(report["problems"], [], report["problems"])
        self.assertEqual(report["missing"], [], report["missing"])
        one = report["ledgers"][0]
        self.assertEqual(one["generation"], "gen_0002")
        self.assertEqual((one["rows"], one["refs_fixed"]), (1, 1), report)
        self.assertEqual(one["restored"], [], "the leaf is on the drive: a repair only re-points at it")
        self.assertFalse(one["applied"])
        with open(ledger, encoding="utf-8") as reader:
            self.assertEqual(reader.read(), before, "a dry repair wrote the ledger")
        self.assertFalse(os.path.exists(ledger + ".bak_base_ref"))
        done = run_cli("--repair-adopted", "--out-dir", out_dir)
        self.assertEqual(done.returncode, 0, done.stdout[-400:] + done.stderr[-400:])
        doc = json.loads(done.stdout)
        self.assertEqual([one["refs_fixed"] for one in doc["ledgers"]], [1])
        stale = doc["stale_base_copies"]
        self.assertEqual([one["generation"] for one in stale], ["gen_0002"],
                         "the copies a repaired ledger no longer names are dead weight the operator should see")
        self.assertEqual((stale[0]["dir"], stale[0]["banks"]),
                         (os.path.join(out_dir, "base", "adopted", "gen_0002"), 1), stale)
        self.assertGreater(stale[0]["bytes"], 0, stale)

    def test_an_applied_repair_points_at_the_original_leaf_and_keeps_the_digest(self):
        out_dir, ledger, _payloads = self._generation()
        report = oi.repair_adopted_ledgers(out_dir, apply_changes=True)
        self.assertEqual(report["problems"], [], report["problems"])
        self.assertEqual(report["missing"], [], report["missing"])
        row = self._row(ledger)
        self.assertEqual(row["base"], "${ZB128_L8_OUT}/%s" % self.BASE,
                         "the repaired row must name the leaf its digest was folded from")
        self.assertEqual(row["bank"], "${L8B2_OUT}/adopted/gen_0002/%s" % self.LEAF,
                         "the DELTA bank keeps its adopted place: that ref was never the problem")
        self.assertEqual(row["digest"], self.DIGEST,
                         "a repair that moved the digest would be a second refusal, not a fix")
        self.assertTrue(os.path.exists(ledger + ".bak_base_ref"),
                        "the text a repair replaced has to stay readable next to it")
        self.assertEqual(oi.repair_adopted_ledgers(out_dir)["ledgers"][0]["refs_fixed"], 0,
                         "a repaired ledger must not stay a thing that needs repairing")
        self.assertTrue(os.path.exists(oi.resolve_ledger_ref(row["base"], out_dir)))

    def test_an_applied_repair_restores_a_base_leaf_the_sweep_took_back(self):
        """The production shape: the next cycle's sweep already deleted `<out>/base/<leaf>` (03:17, 2026-12-31)."""
        out_dir, ledger, payloads = self._generation(base_leaf_on_drive=False)
        report = oi.repair_adopted_ledgers(out_dir, apply_changes=True)
        one = report["ledgers"][0]
        self.assertEqual(one["refs_fixed"], 1, report)
        self.assertEqual([row["copied"] for row in one["restored"]], [True],
                         "the leaf had to come back out of the generation's own copy")
        restored = os.path.join(out_dir, "base", self.BASE)
        with open(restored, "rb") as reader:
            self.assertEqual(reader.read(), payloads[self.BASE],
                             "the restored leaf is not byte for byte the row the encoder folded")
        self.assertTrue(os.path.exists(restored + ".idx"),
                        "a base leaf without its index is a refusal at the next plan (delta_decode.hpp)")
        self.assertEqual(self._row(ledger)["base"], "${ZB128_L8_OUT}/%s" % self.BASE)
        gone = oi.sweep(out_dir, os.path.join(out_dir, "tap"))
        self.assertTrue(os.path.exists(restored),
                        "the next cycle's sweep took straight back the leaf this repair just restored: %s"
                        % gone["removed"])

    def test_a_repair_never_rewrites_a_ledger_whose_base_nothing_can_answer(self):
        out_dir, ledger, _payloads = self._generation(base_leaf_on_drive=False)
        for name in (self.BASE, self.BASE + ".idx"):
            os.remove(os.path.join(out_dir, "base", "adopted", "gen_0002", name))
        with open(ledger, encoding="utf-8") as reader:
            before = reader.read()
        report = oi.repair_adopted_ledgers(out_dir, apply_changes=True)
        # `missing` IS the fail-closed signal: the repair says which leaf it could not answer and leaves the text
        # alone rather than writing a reference the reload would refuse all the same. `main` turns it into rc=1.
        self.assertEqual(len(report["missing"]), 1, report)
        self.assertEqual(report["missing"][0]["path"], os.path.join(out_dir, "base", self.BASE), report)
        with open(ledger, encoding="utf-8") as reader:
            self.assertEqual(reader.read(), before, "the fail-closed repair rewrote the text anyway")
        self.assertFalse(os.path.exists(ledger + ".bak_base_ref"))
        done = run_cli("--repair-adopted", "--out-dir", out_dir)
        self.assertEqual(done.returncode, 1,
                         "an unrecoverable generation is an exit code, not a success line\n%s" % done.stdout[-400:])
        self.assertEqual(len(json.loads(done.stdout)["missing"]), 1)

    def test_adopted_protected_names_every_file_a_generation_still_needs(self):
        """Protection follows the ledger's own words -- which is why repairing the words protects the leaf.

        On the broken shape the generation protects `<out>/base/adopted/gen_NNNN/<leaf>`: the file the broken
        ledger names, not the one a decode actually needs. Once the reference is put back, `adopted_protected`
        guards `<out>/base/<leaf>` -- the leaf that sits in the very directory the NEXT cycle sweeps."""
        out_dir, _ledger, _payloads = self._generation()
        self.assertIn(os.path.abspath(os.path.join(out_dir, "base", "adopted", "gen_0002", self.BASE)),
                      set(os.path.abspath(one) for one in oi.adopted_protected(out_dir)),
                      "a broken ledger protects the copy it names, and nothing else")
        self.assertEqual(oi.repair_adopted_ledgers(out_dir, apply_changes=True)["missing"], [])
        protected = set(os.path.abspath(one) for one in oi.adopted_protected(out_dir))
        for folder, name in ((os.path.join(out_dir, "adopted", "gen_0002"), self.LEAF),
                             (os.path.join(out_dir, "adopted", "gen_0002"), self.LEAF + ".idx"),
                             (os.path.join(out_dir, "base"), self.BASE),
                             (os.path.join(out_dir, "base"), self.BASE + ".idx")):
            self.assertIn(os.path.abspath(os.path.join(folder, name)), protected,
                          "%s is named by an adopted ledger, so the sweep may not reach it" % name)
        gone = oi.sweep(out_dir, os.path.join(out_dir, "tap"))
        self.assertEqual(gone["removed"], [], "a sweep with nothing disposable removed something: %s"
                         % gone["removed"])

    def test_a_repair_boots_nothing_and_asks_no_port(self):
        """The command has to work while 8010 is running the broken generation -- no engine, no socket, no card."""
        out_dir, _ledger, _payloads = self._generation()
        done = run_cli("--repair-adopted", "--out-dir", out_dir, "--base-url", "http://127.0.0.1:1")
        self.assertEqual(done.returncode, 0, done.stdout[-400:] + done.stderr[-400:])
        self.assertNotIn("health", done.stdout, "a desk command that phoned a port would be a port nobody asked for")



if __name__ == "__main__":
    unittest.main(verbosity=2)
