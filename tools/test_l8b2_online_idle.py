"""Step 8b-3's online idle distiller (tools/l8b2_online_idle.py), on the CPU alone.

No server is started and no card is asked for anything: the CLI is driven to `--dry-run`, which answers the whole
cycle plan without touching a port, and the helpers that decide whether a cycle may call itself a pass are walked
through every quiet way an online run can fail.  The three things these tests exist to protect are the ones the
offline shape could not answer at all: that `fired` (not `rows`, not `noted`) is what proves a difference rode on an
answer (logs/work.log:20217-20220), that a window hand-over names the leaves it closed rather than the ones it
opened, and that `ok` means the process at the end is the process that was asked at the start.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l8b2_distill as b2         # noqa: E402
import l8_teacher as lt           # noqa: E402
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
    """A cycle in which everything the runner can check, checked out."""
    empty = {"problems": [], "ok": True}
    return {"dry_run": False, "startup_problems": [], "tap_door": dict(empty), "windows": {"1": dict(empty)},
            "idle": dict(empty), "distill": dict(empty), "apply": dict(empty), "rollback": dict(empty),
            "coding": dict(empty), "fired": dict(empty), "same_process": dict(empty), "final_health": dict(empty)}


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
        os.makedirs(tap)
        made = [os.path.join(root, "l8b2-l24-e370-r1.bank128"), os.path.join(root, "base", "id.bank128"),
                os.path.join(root, "seat.staging.gguf"), os.path.join(tap, "l8tap-dim2560-card0.bin"),
                os.path.join(tap, "l8tap-dim2560-g1-card0.bin"), os.path.join(tap, "l8tap-dim2560-g2-card1.bin")]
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
