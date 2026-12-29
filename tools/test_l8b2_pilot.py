"""The Step 8b-2 desk pilot (tools/l8b2_pilot.py): the plan it promises, the text it feeds a teacher pass, and the
way it decides whether the run it just finished may call itself a pass.

No production server is started and no card is asked for anything: the CLI is driven to `--dry-run`, which answers
the whole plan without touching a port, and the helpers that build the hinted question set are exercised against
synthetic teacher rows.  `StoppingTheStage` does boot a throwaway `setsid bash` stub -- no launcher, no model, no
card -- because the bug it guards (2026-12-28) is precisely a process-group bug, and `Verdict` walks `judge()`
through every way a desk run can quietly fail.  The two things these tests exist to protect are that `--dry-run` really is dry (a person can read
the plan before 8010 is parked), and that the reference solution rides in the *prompt* -- `l8_teacher.py` puts one
`--system` string in front of every item, so a per-item teacher answer has nowhere else to go and still has to
leave the grader's own fields (`check`, `test`, `kind`) alone.
"""
import io
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import unittest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import l8_contract as kc          # noqa: E402
import l8b2_distill as b2         # noqa: E402
import l8b2_pilot as gp           # noqa: E402

PILOT = os.path.join(HERE, "l8b2_pilot.py")
FROZEN = ("run_gatec_step1.sh", "mock_check.sh", "s7b_mock_mutation.sh")


def _tmp(prefix="l8b2p-"):
    base = os.environ.get("STRATA_TEST_TMPDIR") or None
    root = tempfile.mkdtemp(prefix=prefix, dir=base) if base else tempfile.mkdtemp(prefix=prefix)
    return root


def run_cli(*extra):
    done = subprocess.run([sys.executable, PILOT] + list(extra), capture_output=True, text=True, timeout=600)
    return done


class DryRun(unittest.TestCase):
    def test_the_plan_answers_and_touches_nothing(self):
        out_dir = os.path.join(_tmp("l8b2p-dry-"), "never-created")
        done = run_cli("--dry-run", "--out-dir", out_dir, "--seat", "24:370,15:494")
        self.assertEqual(done.returncode, 0, done.stderr[-400:])
        doc = json.loads(done.stdout)
        self.assertEqual(doc["stage"], "8b-2.pilot")
        self.assertTrue(doc["dry_run"])
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["missing"], [], "a path the pilot needs is not there: %s" % doc["missing"])
        self.assertEqual(doc["binary_problems"], [])
        self.assertEqual(doc["dry_run_problems"], [], "a dry run that cannot name a solver interpreter is not a plan: %s"
                         % doc["dry_run_problems"])
        solver = doc["solver_python"]
        self.assertTrue(solver["tried"], "the probe has to say what it tried, not just what it picked")
        self.assertEqual(doc["commands"]["distill"][0], solver["path"],
                         "the distill command a person reads is the interpreter that will run it")
        self.assertEqual(doc["solver_python_wanted"], solver["path"])
        self.assertEqual(doc["seats"], ["24:370", "15:494"], "the tap takes the seats exactly as named")
        for name in ("boot", "before", "distill", "apply", "rollback", "restore_8010", "park_8010"):
            self.assertIn(name, doc["commands"])
        self.assertFalse(os.path.exists(out_dir), "--dry-run created %s" % out_dir)

    def test_the_guards_are_the_solvers_guards_not_a_second_copy(self):
        done = run_cli("--dry-run", "--out-dir", os.path.join(_tmp("l8b2p-g-"), "x"))
        doc = json.loads(done.stdout)
        self.assertEqual(doc["guards"], {"uuid": b2.GPU_UUID, "free_mib_floor": b2.VRAM_FLOOR_MIB,
                                        "fraction": b2.MEM_FRACTION, "peak_budget_mib": b2.PEAK_BUDGET_MIB})

    def test_a_path_that_is_not_there_refuses_the_run(self):
        out_dir = os.path.join(_tmp("l8b2p-bad-"), "x")
        done = run_cli("--dry-run", "--out-dir", out_dir, "--conf", "/nonexistent/strata_tp.conf")
        self.assertEqual(done.returncode, 1)
        doc = json.loads(done.stdout)
        self.assertIn("production conf", doc["missing"])

    def test_a_reload_list_survives_the_body_rule(self):
        # l8_contract.reload_request:566-570 refuses a manifest list carrying whitespace
        done = run_cli("--dry-run", "--out-dir", os.path.join(_tmp("l8b2p-r-"), "x"))
        doc = json.loads(done.stdout)
        for cmd in (doc["commands"]["apply"], doc["commands"]["rollback"]):
            body = cmd.split("-d ")[-1].strip("'")
            asked = json.loads(body).get("manifests")
            if asked is None:
                self.assertEqual(json.loads(body), {"manifests": None}, "rollback means the boot ledgers")
            else:
                self.assertFalse(any(ch.isspace() for ch in asked), body)
                self.assertIsNotNone(kc.reload_request(asked)[0])


class TeacherText(unittest.TestCase):
    def test_a_reference_rides_in_the_prompt_and_keeps_the_grader(self):
        src = os.path.join(_tmp("l8b2p-set-"), "set.jsonl")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": "a", "prompt": "sum it", "check": "assert f(2)==4", "kind": "algo",
                                 "test": "t", "max_tokens": 512}) + "\n")
            fh.write(json.dumps({"id": "b", "prompt": "sort it", "check": "assert s([])==[]", "kind": "algo",
                                 "test": "u", "max_tokens": 512}) + "\n")
        out = os.path.join(_tmp("l8b2p-hint-"), "hinted.jsonl")
        path, carried = gp.hinted_items(src, {"a": "def f(x):\n    return x + x"}, out)
        rows = gp.read_jsonl(path)
        self.assertEqual(carried, 1, "only the item with a reference gains one")
        self.assertEqual([r["id"] for r in rows], ["a", "b"])
        self.assertEqual(rows[0]["check"], "assert f(2)==4")
        self.assertEqual(rows[0]["max_tokens"], 512)
        self.assertIn("Reference solution:", rows[0]["prompt"])
        self.assertIn("sum it", rows[0]["prompt"])
        self.assertEqual(rows[1]["prompt"], "sort it", "an item nobody answered keeps its bare question")

    def test_a_teacher_file_is_read_whichever_shape_it_arrives_in(self):
        tmp = _tmp("l8b2p-t-")
        plain = os.path.join(tmp, "plain.jsonl")
        with open(plain, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": "a", "content": "  def f(): pass  "}) + "\n")
            fh.write(json.dumps({"id": "b", "answer": "def g(): pass"}) + "\n")
            fh.write(json.dumps({"id": "c", "content": ""}) + "\n")
        wire = os.path.join(tmp, "wire.jsonl")
        with open(wire, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"id": "d", "choices": [{"message": {"content": "def h(): pass"}}]}) + "\n")
        got = gp.teacher_answers(plain)
        self.assertEqual(got, {"a": "def f(): pass", "b": "def g(): pass"}, "an empty answer carries nothing")
        self.assertEqual(gp.teacher_answers(wire), {"d": "def h(): pass"})
        self.assertEqual(gp.teacher_answers(""), {})


class Shape(unittest.TestCase):
    def test_stopping_nothing_is_an_answer_not_a_crash(self):
        # the finally-block calls this whatever else went wrong
        answered = gp.stop(None)
        self.assertIsInstance(answered, dict)
        self.assertEqual(answered["how"], "no stage process")
        self.assertFalse(answered["port_still_open"])

    def test_md5_of_a_missing_file_is_empty_so_the_guard_fires(self):
        self.assertEqual(gp.md5_of("/nonexistent/engine/strata-split-2-sm75"), "")

    def test_the_frozen_harness_is_never_named(self):
        with io.open(PILOT, encoding="utf-8") as fh:
            text = fh.read()
        for name in FROZEN:
            self.assertNotIn(name, text, "%s names the frozen %s" % (os.path.basename(PILOT), name))


if __name__ == "__main__":
    unittest.main(verbosity=2)


def _stub_launcher(dir_path, name="stub-launcher.sh", sleep_s="30"):
    """A stand-in for `run_strata_tp.sh`: it announces its pid the way the real launcher does, then stays up."""
    path = os.path.join(dir_path, name)
    with io.open(path, "w", encoding="utf-8") as fh:
        fh.write("#!/usr/bin/env bash\n"
                 'echo "[start] launcher pid=$$ / server pid=$$ / kill target = this tree only"\n'
                 "exec sleep %s\n" % sleep_s)
    os.chmod(path, 0o755)
    return path


def _happy():
    """A desk run where everything the pilot promises really happened -- the baseline `judge` must accept."""
    tap = {"records_total": 61, "seat_records": {"24:370": 61}, "problems": [], "files": []}
    return {"stage": "8b-2.pilot", "ports": {"production": 8010, "stage": 8002}, "seats": ["24:370"],
            "missing": [], "binary_problems": [],
            "park_8010": {"pid": 111, "health_after": 0, "waited_s": 4},
            "boot_before": {"health": 200, "waited_s": 55, "launcher_pid": 10, "launcher_pid_log": 10},
            "before": {"collect_rc": 0, "grade_rc": 0, "pass_at_1": 0.928571},
            "tap_stats": {"before": dict(tap), "hinted": {"records_total": 58, "seat_records": {"24:370": 58},
                                                          "problems": [], "files": []}},
            "stop_before": {"how": "stopped", "launcher_pid": 10, "killed_pids": [], "port_still_open": False,
                            "waited_s": 3},
            "stage_freed": {"port_open": False, "waited_s": 0, "free_mib": 1893, "free_mib_floor": 1536},
            "boot_hinted": {"health": 200, "waited_s": 52, "launcher_pid": 20, "launcher_pid_log": 20},
            "hinted_grade": {"collect_rc": 0, "grade_rc": 0, "pass_at_1": 1.0},
            "stop_hinted": {"how": "stopped", "launcher_pid": 20, "killed_pids": [], "port_still_open": False,
                            "waited_s": 2},
            "solver_window": {"port_open": False, "waited_s": 0, "free_mib": 10454, "free_mib_floor": 1536},
            "boot_apply": {"health": 200, "waited_s": 51, "launcher_pid": 30, "launcher_pid_log": 30},
            "distill": [{"seat": "24:370", "rc": 0, "encode_rc": 0, "ledger": "l8b2-pilot-l24-e370-r1.manifest"}],
            "apply": {"http": 200, "reload_ms": 4},
            # the line the engine really prints (engine.cu:2293-2300), and the only proof the apply boot was handed
            # the delta: a 200 from the POST says nothing about the fold, which is read once per process
            "apply_fold": {"log": "/run/s8b2_pilot/strata-tp.log", "readable": True,
                           "window": ["fnx: l2pf: foldsrc: /run/s8b2_pilot/fold_source_l8b2.txt: 1 streamed row(s) "
                                      "noted as a base plus a difference, 0 refused, 0 checked against the tier's own "
                                      "copies and 1 with no copy at this boundary (rank cap 8, 128 MiB of bases and "
                                      "vectors: 1 carry coefficients, 0 carry masked channels and 0 carry bit planes)"],
                           "noted_rows": 1, "refused_rows": 0, "off_lines": [], "refused_lines": []},
            "after": {"collect_rc": 0, "grade_rc": 0, "pass_at_1": 1.0},
            "rollback": {"http": 200, "reload_ms": 3},
            "stop_stage": {"how": "stopped", "launcher_pid": 20, "killed_pids": [], "port_still_open": False,
                           "waited_s": 2},
            "stage_port_cleared": {"health": 0, "waited_s": 0, "tcp_open": False, "waited_tcp_s": 0},
            "restore_8010_launch": {"rc": 0, "tail": []}, "restore_8010": {"health": 200, "waited_s": 95},
            "mother_ro": [], "ship_md5_after": gp.SHIP_MD5_WANTED,
            "solver_python": {"path": "/venv/bin/python", "torch": "torch 2.15.0 cuda True", "explicit": False,
                              "tried": [{"path": "/venv/bin/python", "ok": True, "detail": "", "why": ""}],
                              "problems": []}}


class FreshScratch(unittest.TestCase):
    """A boot has to own its log and its tap directory.  The desk run of 2026-12-28 read `launcher_pid_log:
    2811511` out of the log a 16:18 run had left in place while the launcher this run started was 2835300, and the
    same directory can carry a dead run's tap leaves (`l8_tap.cpp` opens a leaf `"wb"`, but only once it can answer)."""

    def test_a_stale_log_and_stale_tap_leaves_are_cut_before_a_boot(self):
        tmp = _tmp("l8b2p-fresh-")
        log_path = os.path.join(tmp, "engine_before.log")
        tap = os.path.join(tmp, "tap_before")
        os.makedirs(tap)
        with open(log_path, "wb") as fh:
            fh.write(b"[start] launcher pid=111\n")
        with open(os.path.join(tap, "l8tap-dim2560-card0.bin"), "wb") as fh:
            fh.write(b"L8TAP1\0\0" + b"\0" * 56)
        self.assertEqual(gp.launcher_pid_from_log(log_path), 111, "the stale line is what the old code read")
        gp.fresh_run_scratch(log_path, tap)
        self.assertEqual(gp.launcher_pid_from_log(log_path), 0, "a boot does not inherit a dead run's launcher pid")
        self.assertEqual(os.listdir(tap), [], "and it does not inherit a dead run's tap leaves")
        self.assertTrue(os.path.isdir(tap), "the directory is there for the engine to open into")
        with open(log_path, "ab") as fh:
            fh.write(b"[start] launcher pid=222\n")
        self.assertEqual(gp.launcher_pid_from_log(log_path), 222)

    def test_the_newest_announcement_wins_when_a_log_was_appended_to(self):
        tmp = _tmp("l8b2p-pid-")
        log_path = os.path.join(tmp, "engine_hinted.log")
        with open(log_path, "wb") as fh:
            fh.write(b"[start] launcher pid=2811511\n" * 3 + b"[start] launcher pid=2835300\n")
        self.assertEqual(gp.launcher_pid_from_log(log_path), 2835300,
                         "the tail is scanned back to front, so the launcher that answers now is the one named")

    def test_the_engine_boots_with_the_log_open_for_writing_not_appending(self):
        with io.open(PILOT, encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn('log_path, tap_dir = fresh_run_scratch(log_path, tap_dir)', src)
        self.assertIn('with open(log_path, "wb") as sink:', src,
                      "an append would carry the previous run's `launcher pid=` line into this run's decision")


class SolverInterpreter(unittest.TestCase):
    """`l8b2_distill.py` needs torch and gguf; the interpreter that starts the pilot need not have them.  On
    2026-12-28 it did not: every seat died on `ModuleNotFoundError: No module named 'gguf'` after the stage had
    already been booted and 8010 parked, because the pilot launched the solver with its own `/usr/bin/python3`."""

    def test_the_candidates_are_the_venvs_and_the_running_python_without_repeats(self):
        env = {"STRATA_SOLVER_PYTHON": "/venv/bin/python", "VIRTUAL_ENV": "/activated",
               "PATH": os.pathsep.join(["/nonexistent-dir", "/usr/bin"]), "HOME": "/home"}
        got = gp.solver_candidates(env=env, exe="/usr/bin/python3")
        self.assertEqual(got[0], "/venv/bin/python", "$STRATA_SOLVER_PYTHON wins the probe order")
        self.assertIn("/activated/bin/python", got)
        self.assertIn("/usr/bin/python3", got)
        self.assertEqual(len(got), len(set(got)), "one interpreter named twice is one probe, not two")
        self.assertIn(gp.DESK_VENV, got, "the venv this checkout's 8b tools use is on the list")

    def test_an_explicit_interpreter_is_probed_on_its_own_and_a_bad_one_is_a_refusal(self):
        stub = os.path.join(_tmp("l8b2p-stub-"), "solver.py")
        with open(stub, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/sh\nexit 3\n")
        os.chmod(stub, 0o755)
        seen = []

        def runner(argv):
            seen.append(argv)
            return ["ModuleNotFoundError: No module named 'gguf'"], 3

        doc = gp.resolve_solver_python(stub, runner=runner)
        self.assertEqual(doc["path"], "")
        self.assertTrue(doc["explicit"])
        self.assertEqual(len(seen), 1, "a named interpreter is asked once, and nothing else is tried")
        self.assertEqual(seen[0][:2], [stub, "-c"])
        self.assertIn("was named on purpose", " ".join(doc["problems"]))
        self.assertIn("rc=3", " ".join(doc["problems"]), "and the refusal says what the interpreter answered")

    def test_the_first_interpreter_that_carries_torch_and_gguf_is_the_one_used(self):
        root = _tmp("l8b2p-two-")
        bad, good = os.path.join(root, "plain"), os.path.join(root, "withtorch")
        for path, rc in ((bad, 1), (good, 0)):
            with open(path, "w", encoding="utf-8") as fh:
                fh.write("#!/bin/sh\nexit %d\n" % rc)
            os.chmod(path, 0o755)

        def runner(argv):
            if argv[0] == good:
                return ["torch 2.15.0+cu132 cuda True", "gguf 0.17.1"], 0
            return ["ModuleNotFoundError: No module named 'torch'"], 1

        # bad comes from $STRATA_SOLVER_PYTHON and good from the interpreter running the pilot, so the walk has to
        # stop at the second one rather than at the first name in the list
        env = {"STRATA_SOLVER_PYTHON": bad, "PATH": "", "HOME": "/home"}
        doc = gp.resolve_solver_python("", runner=runner, env=env, exe=good)
        self.assertEqual(doc["path"], good, "the probe walks the list until one imports both")
        self.assertEqual([one["path"] for one in doc["tried"]][0], bad)
        self.assertFalse(doc["tried"][0]["ok"])
        self.assertEqual(doc["problems"], [], "a list that ends in a hit is not a problem list")

    def test_the_probe_empties_the_visible_devices_so_trying_never_touches_a_card(self):
        root = _tmp("l8b2p-env-")
        stub = os.path.join(root, "solver")
        with open(stub, "w", encoding="utf-8") as fh:
            fh.write("#!/bin/sh\nexit 0\n")
        os.chmod(stub, 0o755)
        caught = {}
        real = gp.sh

        def fake_sh(cmd, env=None, timeout=3600.0):
            caught["cmd"] = cmd
            caught["env"] = dict(env or {})
            return ["torch 2.15.0 cuda True"], 0

        gp.sh = fake_sh
        try:
            ok, detail, why = gp.probe_python(stub)
        finally:
            gp.sh = real
        self.assertTrue(ok and not why, detail)
        self.assertEqual(caught["env"].get("CUDA_VISIBLE_DEVICES"), "",
                         "importing torch must not be the thing that reaches for a card")
        self.assertIn("import torch, gguf", caught["cmd"][2])

    def test_a_missing_interpreter_is_a_problem_before_anything_is_asked_of_it(self):
        doc = gp.resolve_solver_python("/no/such/python", runner=lambda argv: ([], 0))
        self.assertEqual(doc["path"], "")
        self.assertTrue(any("not an interpreter" in one for one in doc["problems"]))

    def test_the_solver_interpreter_is_part_of_what_a_run_promised(self):
        doc = _happy()
        doc["solver_python"] = {"path": "", "explicit": False, "tried": [], "problems": ["no torch anywhere"]}
        found = gp.judge(doc)
        self.assertTrue(any("torch and gguf" in one for one in found), json.dumps(found))
        doc = _happy()
        doc["solver_python"]["path"] = ""
        self.assertTrue(any("torch and gguf" in one for one in gp.judge(doc)))


class StoppingTheStage(unittest.TestCase):
    """The 2026-12-28 desk run lost its stage: `setsid` *and* `start_new_session` made the launcher a grandchild, so
    `stop()` read "already stopped", the hinted boot was refused with rc=64 on a port still LISTEN, the tap_hinted
    directory stayed empty, production 8010 never came back inside the wait, and the document still said ok: true."""

    def test_setsid_with_start_new_session_is_the_bug_we_fixed(self):
        tmp = _tmp("l8b2p-setsid-")
        stub = _stub_launcher(tmp, sleep_s="3")
        with io.open(os.path.join(tmp, "old.log"), "ab") as sink:
            old = subprocess.Popen(["setsid", "bash", stub, "--port", "8002"], stdout=sink,
                                   stderr=subprocess.STDOUT, start_new_session=True)
            time.sleep(1.0)
            self.assertIsNotNone(old.poll(), "setsid forks when it is already a group leader, so the pid we hold dies")
        self.assertNotEqual(gp.launcher_pid_from_log(os.path.join(tmp, "old.log")), old.pid,
                            "the launcher announces a pid the caller cannot signal -- exactly engine_before.log:65")

    def test_boot_hands_back_the_session_leader_and_stop_reaches_it(self):
        tmp = _tmp("l8b2p-boot-")
        real = _stub_launcher(tmp)
        saved, gp.LAUNCHER = gp.LAUNCHER, real
        try:
            proc, _env, why = gp.boot(8102, os.path.join(tmp, "conf"), os.path.join(tmp, "run_x.json"),
                                      os.path.join(tmp, "engine.log"), os.path.join(tmp, "tap"), "", "24:370", "64")
            self.assertEqual(why, "")
            self.assertEqual(os.getpgid(proc.pid), proc.pid, "Popen's pid must be the session leader, or killpg misses")
            logged = 0
            for _ in range(20):
                logged = gp.launcher_pid_from_log(os.path.join(tmp, "engine.log"))
                if logged:
                    break
                time.sleep(0.2)
            self.assertEqual(logged, proc.pid, "the launcher's own line has to name the pid we hold")
            answered = gp.stop(proc, 0)
            self.assertIn(answered["how"], ("stopped", "killed"))
            self.assertFalse(answered["port_still_open"])
            self.assertIsNotNone(proc.poll(), "the stub is gone, which is what a real stage closing the port means")
        finally:
            gp.LAUNCHER = saved
            subprocess.run(["pkill", "-TERM", "-P", str(proc.pid)], capture_output=True, check=False)

    def test_a_port_that_answers_is_never_reported_free(self):
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(16)
        port = listener.getsockname()[1]
        try:
            self.assertTrue(gp.port_open(port))
            still_open, waited = gp.wait_port_closed(port, 0.0)
            self.assertTrue(still_open, "a survivor on the port is the failure, not a wait to be patient through")
            self.assertLess(waited, 1)
        finally:
            listener.close()
        closed, waited = gp.wait_port_closed(port, 2)
        self.assertFalse(closed)
        self.assertEqual(waited, 0)

    def test_a_sweep_only_reaches_processes_naming_this_runs_run_json(self):
        tmp = _tmp("l8b2p-own-")
        mine = os.path.join(tmp, "run_before.json")
        other = os.path.join(tmp, "run_hinted.json")
        proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(8)", mine])
        try:
            time.sleep(0.6)
            found = gp.owned_pids([mine, other])
            self.assertIn(proc.pid, found, "the launcher's child names our run.json and must be swept")
            self.assertNotIn(os.getpid(), found, "the pilot never sweeps itself")
        finally:
            proc.terminate()
            proc.wait(timeout=10)

    def test_tap_stats_counts_the_records_a_run_left_behind(self):
        tmp = _tmp("l8b2p-tap-")
        leaf = os.path.join(tmp, "l8tap-dim4-card0.bin")
        head = bytearray(b"L8TAP1\0\0" + struct.pack("<IIIII", 1, 4, 1, 2048, 1))
        head += struct.pack("<HH", 24, 370)
        head += b"\0" * (64 - len(head))
        width = 16 + 4 * 4
        with io.open(leaf, "wb") as fh:
            fh.write(bytes(head))
            for token in range(3):
                fh.write(struct.pack("<IIII", 24, 370, token, token))
                fh.write(b"\x00" * (width - 16))
            fh.write(struct.pack("<IIII", 15, 494, 9, 9))
            fh.write(b"\x00" * (width - 16))
        got = gp.tap_stats(tmp, ["24:370", "15:494"])
        self.assertEqual(got["records_total"], 4)
        self.assertEqual(got["seat_records"], {"24:370": 3, "15:494": 1})
        self.assertEqual(got["files"][0]["dim"], 4)
        self.assertEqual(got["files"][0]["header_seats"], ["24:370"])
        self.assertEqual(got["problems"], [])
        empty = gp.tap_stats(os.path.join(tmp, "nowhere"), ["24:370"])
        self.assertEqual(empty["records_total"], 0, "a tap that never fired answers 0, and judge() turns that into a FAIL")
        self.assertEqual(empty["seat_records"], {"24:370": 0})

    def test_the_solver_is_called_with_make_base(self):
        import argparse
        args = argparse.Namespace(mother_gguf="/mother.gguf", rank=1, out_dir="/out", port=8002)
        argv = gp.distill_argv("24:370", args, "/tap/a", "/tap/b", "/out/d.json", "/venv/bin/python")
        self.assertEqual(argv[0], "/venv/bin/python",
                         "the solver runs under the interpreter that carries torch and gguf, not sys.executable")
        argv = gp.distill_argv("24:370", args, "/tap/a", "/tap/b", "/out/d.json", "/venv/bin/python")
        self.assertIn("--make-base", argv, "a delta adds itself onto whole rows: l8b2_distill.py:748-749 refuses it")
        self.assertEqual(argv[argv.index("--tap-target") + 1], "/tap/b")
        done = run_cli("--dry-run", "--out-dir", os.path.join(_tmp("l8b2p-mb-"), "x"))
        self.assertIn("--make-base", json.loads(done.stdout)["commands"]["distill"],
                      "the plan a person reads before running has to be the call that actually runs")

    def test_a_paired_run_hands_the_solver_the_manifest_instead_of_two_passes(self):
        """Step 8b-4b: two whole passes joined on `token_pos` taught one question from another's answer.

        `logs/tmp/s8b8_online/run.json` measured it: 12 questions in one window, 6 in the next, 1,136..1,334 recorded
        rows for a seat and 87..96 fitted, `first_token 1` / `last_token 95`, and both scores stood still.  A caller
        that collected one question per window passes `tap_pairs`; `l8b2_distill.py:tap_pairs_input` then joins each
        pair on the task's shared suffix, and the two mixed windows must not be offered at all -- otherwise a reader
        (or a later edit) can quietly hand the old pair back."""
        import argparse
        args = argparse.Namespace(mother_gguf="/mother.gguf", rank=4, out_dir="/out", port=8002)
        argv = gp.distill_argv("24:370", args, "/tap/a", "/tap/b", "/out/d.json", "/venv/bin/python",
                               asset_prefix="l8b2-24-370", tap_pairs="/out/pairs/tap_pairs.json")
        self.assertEqual(argv[argv.index("--tap-pairs") + 1], "/out/pairs/tap_pairs.json")
        self.assertNotIn("--tap", argv, "a whole plain pass alongside the manifest is the mix coming back")
        self.assertNotIn("--tap-target", argv)
        self.assertIn("--make-base", argv, "the pair changes what the rows are, not what a delta needs")
        self.assertEqual(argv[argv.index("--asset-prefix") + 1], "l8b2-24-370")
        self.assertEqual(argv[argv.index("--rank") + 1], "4")
        without = gp.distill_argv("24:370", args, "/tap/a", "/tap/b", "/out/d.json", "/venv/bin/python")
        self.assertNotIn("--tap-pairs", without, "an unpaired caller keeps the 8b-2 call exactly as it was")
        self.assertIn("--tap", without)
        self.assertIn("--tap-target", without)

    def test_a_second_seat_cannot_write_over_the_first_seats_leaves(self):
        """The Step 8b-4 collision: `bank_split` names the delta leaf and `l8_fork` the staging leaf after the
        asset prefix, not after the seat (l8b2_distill.py:664, :921 / l8_fork.py:394-396), so a cycle that distills
        several seats has to name one prefix per seat -- and a caller that names none keeps the old default."""
        import argparse
        args = argparse.Namespace(mother_gguf="/mother.gguf", rank=1, out_dir="/out", port=8002)
        first = gp.distill_argv("24:370", args, "/tap/a", "/tap/b", "/out/d.json", "/venv/bin/python",
                                asset_prefix="l8b2-24-370")
        second = gp.distill_argv("40:449", args, "/tap/a", "/tap/b", "/out/e.json", "/venv/bin/python",
                                 asset_prefix="l8b2-40-449")
        self.assertEqual(first[first.index("--asset-prefix") + 1], "l8b2-24-370")
        self.assertEqual(second[second.index("--asset-prefix") + 1], "l8b2-40-449")
        self.assertNotEqual(first[first.index("--asset-prefix") + 1], second[second.index("--asset-prefix") + 1])
        plain = gp.distill_argv("24:370", args, "/tap/a", "/tap/b", "/out/d.json", "/venv/bin/python")
        self.assertNotIn("--asset-prefix", plain, "an unnamed prefix stays bank_split's default, as before 8b-4")


    def test_the_run_site_hands_the_solver_the_interpreter_it_probed(self):
        """The 2026-12-28 desk run: `resolve_solver_python` found the venv, and `main()` still ran `/usr/bin/python3`.

        `distill_argv` used to default `solver_python=""` to `sys.executable`, so the one call site inside main()
        that left the argument out (`l8b2_pilot.py:864`) sent every seat to an interpreter without gguf and
        `l8b2_distill.py:168` (`from gguf import quants`) answered ModuleNotFoundError.  The default is gone, so the
        omission is a TypeError now, and the call site is pinned here as well."""
        import argparse
        args = argparse.Namespace(mother_gguf="/mother.gguf", rank=1, out_dir="/out", port=8002)
        with self.assertRaises(TypeError):
            gp.distill_argv("24:370", args, "/tap/a", "/tap/b", "/out/d.json")
        with io.open(PILOT, encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn("sh(distill_argv(seat, args, tap_a, tap_b, js, solver", src,
                      "the seat must reach the interpreter that imports torch and gguf")
        self.assertNotIn("sh(distill_argv(seat, args, tap_a, tap_b, js),", src,
                         "a call site that names no interpreter is the bug, not a style choice")

    def test_a_solver_it_cannot_run_is_refused_before_the_seat_is_wasted(self):
        """With no interpreter at all, the run says so instead of losing every seat to a ModuleNotFoundError."""
        seats = ["24:370"]
        doc = _happy()
        doc["solver_python"] = {"path": "", "problems": ["none of the 2 interpreters this run probed carries torch"]}
        doc["distill"] = [{"seat": s, "rc": 127, "solver_python": "",
                           "tail": ["no interpreter on this box imports torch and gguf"]} for s in seats]
        problems = gp.judge(doc)
        self.assertTrue(any("torch and gguf" in one for one in problems), problems)

    def test_a_failing_run_keeps_the_two_boot_taps_and_a_passing_one_does_not(self):
        """`tap_before` / `tap_hinted` cost a stage boot each, so the sweep only erases them on a pass."""
        doc = _happy()
        self.assertEqual(gp.taps_to_keep(doc), [])
        self.assertEqual(gp.taps_to_keep(doc, True), ["tap_before", "tap_hinted"])
        broken = _happy()
        broken["distill"] = [{"seat": "24:370", "rc": 1, "solver_python": "/venv/bin/python", "encode_rc": None,
                              "ledger": None, "tail": ["ModuleNotFoundError: No module named 'gguf'"]}]
        self.assertTrue(gp.judge(broken), "a solver that died has to make the run fail")
        self.assertEqual(gp.taps_to_keep(broken), ["tap_before", "tap_hinted"])

    def test_the_sweep_drops_what_taps_to_keep_keeps_and_nothing_else(self):
        """`taps_to_keep` answers what survives, so the sweep's predicate has to be its inverse.

        Written the other way round it erased exactly the two directories it had promised to keep, which is how the
        desk run of 2026-12-28 lost 555 + 1,036 tier rows to a `rm -rf` before anyone had read them."""
        leaves = ["engine_before.log", "grade_before.json", "distill_24_370.json", "base", "work",
                  "l8b2-pilot-l24-e370-r1.bank128", "l8b2-pilot-l24-e370-r1.idx", "tap_before", "tap_hinted",
                  "tap_apply"]
        big = ["base", "work", "l8b2-pilot-l24-e370-r1.bank128", "l8b2-pilot-l24-e370-r1.idx", "tap_apply"]
        gone = gp.sweep_targets(_happy(), False, leaves)
        self.assertEqual(sorted(gone), sorted(big + ["tap_before", "tap_hinted"]),
                         "a passing run leaves the small logs and no bulk")
        broken = _happy()
        broken["distill"] = [{"seat": "24:370", "rc": 1, "encode_rc": None, "ledger": None}]
        self.assertEqual(sorted(gp.sweep_targets(broken, False, leaves)), sorted(big),
                         "a failing run keeps the two taps it paid two stage boots for")
        self.assertEqual(sorted(gp.sweep_targets(_happy(), True, leaves)), sorted(big),
                         "--keep-taps-on-fail keeps them even on a pass")


class Verdict(unittest.TestCase):
    def test_a_run_that_did_everything_passes(self):
        doc = _happy()
        self.assertEqual(gp.judge(doc), [], json.dumps(gp.judge(doc)))
        doc["aborted"] = "and the ok flag was still true when the plan was written"
        self.assertTrue(any("stopped early" in one for one in gp.judge(doc)))

    def test_a_survivor_on_the_stage_port_is_a_failure(self):
        for field, value in (("stop_before", "port_still_open"), ("stage_freed", "port_open")):
            doc = _happy()
            doc[field][value] = True
            self.assertTrue(gp.judge(doc), "%s.%s has to fail the run" % (field, value))
        for field in ("stop_hinted", "solver_window"):
            doc = _happy()
            doc[field]["port_still_open" if field == "stop_hinted" else "port_open"] = True
            self.assertTrue(gp.judge(doc), "%s.port_open has to fail the run" % field)

    def test_the_solver_distills_between_the_hinted_stop_and_the_apply_boot(self):
        """Guard 2 refuses below 1,536 MiB free and a booted 8002 holds ~10.4 GiB of the 5070.

        The desk run never reached the solver (no gguf), so nobody had found that step 5 distilled beside a running
        stage: free there is a couple of hundred MiB, so every seat would have answered "fail-closed, no allocation".
        The order is the fix, so it is pinned against the source as well as against `judge`."""
        with io.open(PILOT, encoding="utf-8") as fh:
            src = fh.read()
        stopped = src.index('doc["stop_hinted"] = stop(')
        distilled = src.index("sh(distill_argv(seat, args, tap_a, tap_b, js, solver")
        booted = src.index('doc["boot_apply"] = {')
        self.assertTrue(stopped < distilled < booted,
                        "stop the stage, distill in the window, boot again -- in that order")
        doc = _happy()
        doc["solver_window"]["free_mib"] = 210         # what 8002 leaves standing on a 12 GiB 5070
        self.assertTrue(any("guard 2" in one for one in gp.judge(doc)))
        for field in ("boot_apply", "solver_window"):
            doc = _happy()
            del doc[field]
            self.assertTrue(any(field in one for one in gp.judge(doc)), "%s is not optional" % field)

    def test_a_delta_that_folds_back_as_nothing_is_not_an_apply(self):
        """encode-delta answering rc=0 is not the same as a weight moving.

        The 2026-12-28 retry's rank-1 fit on the asymmetric fixture removed 0.0012% of the MSE and the 8-byte delta
        row read back `coef: [0.0]` (`restoration_rel_l2: 1.0`), so the reload would have been a 4 ms no-op graded as
        a verdict.  A fold that survives (the 5070 run B of the same day: rel_l2 2.328e-10) stays a pass."""
        doc = _happy()
        doc["distill"][0]["restoration_rel_l2"] = 1.0
        self.assertTrue(any("reads back as nothing" in one for one in gp.judge(doc)))
        doc = _happy()
        doc["distill"][0]["restoration_rel_l2"] = 2.328e-10
        self.assertEqual(gp.judge(doc), [], json.dumps(gp.judge(doc)))
        doc = _happy()
        doc["distill"][0]["crc_problems"] = ["l8b2-0000.bank128: crc 00000000, expected deadbeef"]
        self.assertTrue(any("fails its CRC" in one for one in gp.judge(doc)))
        doc = _happy()
        doc["stage_port_cleared"] = {"health": 200, "waited_s": 180, "tcp_open": True, "waited_tcp_s": 30}
        self.assertTrue(any("still serving" in one for one in gp.judge(doc)))

    def test_a_boot_that_answered_in_zero_seconds_road_on_a_survivor(self):
        doc = _happy()
        doc["boot_hinted"] = {"health": 200, "waited_s": 0, "launcher_pid": 20, "launcher_pid_log": 0}
        problems = gp.judge(doc)
        self.assertTrue(any("rode on a server that was already there" in one for one in problems), problems)

    def test_a_launcher_we_do_not_hold_is_a_failure(self):
        doc = _happy()
        doc["boot_before"]["launcher_pid_log"] = 2811511       # engine_before.log:65
        self.assertTrue(any("killpg would miss it" in one for one in gp.judge(doc)))

    def test_an_empty_tap_or_a_failed_solver_is_a_failure(self):
        doc = _happy()
        doc["tap_stats"]["hinted"]["records_total"] = 0
        doc["tap_stats"]["hinted"]["seat_records"]["24:370"] = 0
        self.assertTrue(any("0 records" in one for one in gp.judge(doc)))
        self.assertTrue(any("no row for seat" in one for one in gp.judge(doc)))
        doc = _happy()
        doc["distill"] = [{"seat": "24:370", "rc": 1, "encode_rc": None, "ledger": None,
                           "tail": ["a delta has to add itself onto whole rows: give --make-base"]}]
        problems = gp.judge(doc)
        self.assertTrue(any("rc=1" in one for one in problems), problems)
        self.assertTrue(any("nothing to republish" in one for one in problems), problems)

    def test_production_8010_must_be_up_at_the_end(self):
        for patch in ({"health": 0, "waited_s": 1800}, {"health": 503, "waited_s": 240}):
            doc = _happy()
            doc["restore_8010"] = patch
            self.assertTrue(any("answers" in one and "after the pilot" in one for one in gp.judge(doc)), patch)
        doc = _happy()
        doc["restore_8010_launch"] = {"rc": 64, "tail": ["待受ポートが使用中"]}
        self.assertTrue(any("restarter returned rc=64" in one for one in gp.judge(doc)))
        doc = _happy()
        doc["park_8010"] = {"pid": 1, "health_after": 200, "waited_s": 180}
        doc["restore_8010"] = {"health": 0, "waited_s": 240}
        self.assertTrue(gp.judge(doc))

    def test_a_moved_mother_or_ship_binary_is_a_failure(self):
        doc = _happy()
        doc["mother_ro"] = [{"path": "/mother-00001.gguf", "why": "size moved"}]
        self.assertTrue(any("mother moved" in one for one in gp.judge(doc)))
        doc = _happy()
        doc["ship_md5_after"] = "0" * 32
        self.assertTrue(any("shipping binary moved" in one for one in gp.judge(doc)))


class ApplyingTheDelta(unittest.TestCase):
    """The desk run of 2026-12-28 got everything through the solver and died on the last step: POST
    /v1/l4/catalog/reload answered `HTTP Error 400: Bad Request`, and the pilot's POST helper threw both the status
    and the body away (`http: 0`, `"<url>: HTTP Error 400: Bad Request"`).

    The endpoint answers 400 with the engine's sentence *before the engine hears the ask* when the reload door is
    shut (server.py:5852-5856, :5877-5879, :10316-10318), and the door has two gates: `l4cat::armed()` is "the knob
    is not empty" (l4_catalog.hpp:66-71) and `reload_armed()` is that AND FNX_L4_CATALOG_RELOAD (:651-655).  The
    boot armed only the second, so the engine never printed `l4_reload=1` (sfnx.cpp:1660-1662) -- which is why not
    one `l4cat` line reached the engine log either."""

    def test_a_refused_post_keeps_its_status_and_its_body(self):
        message = ("this engine cannot re-read its bank catalog (start it with FNX_L4_CATALOG and "
                   "FNX_L4_CATALOG_RELOAD=1)")
        body = json.dumps({"error": {"type": "invalid_request_error", "message": message}}).encode("utf-8")

        def refused(req, timeout=0.0):
            raise urllib.error.HTTPError("http://127.0.0.1:8002/v1/l4/catalog/reload", 400, "Bad Request", {},
                                         io.BytesIO(body))

        real = gp.urllib.request.urlopen
        try:
            gp.urllib.request.urlopen = refused
            code, got, ms = gp.http_json("http://127.0.0.1:8002/v1/l4/catalog/reload", {"manifests": "a"})
        finally:
            gp.urllib.request.urlopen = real
        self.assertEqual(code, 400, "an HTTP error is an answer: rounding it to 0 hides which door refused")
        self.assertEqual(got["error"]["message"], message, "the body is the diagnosis, so the body is kept")
        self.assertIsInstance(ms, int)

    def test_an_http_error_with_a_body_that_is_not_json_keeps_the_text(self):
        def refused(req, timeout=0.0):
            raise urllib.error.HTTPError("http://127.0.0.1:8002/v1/l4/catalog/reload", 503,
                                         "Service Unavailable", {}, io.BytesIO(b"the catalog was not re-read"))

        real = gp.urllib.request.urlopen
        try:
            gp.urllib.request.urlopen = refused
            code, got, _ms = gp.http_json("http://127.0.0.1:8002/v1/l4/catalog/reload", {"manifests": "a"})
        finally:
            gp.urllib.request.urlopen = real
        self.assertEqual(code, 503)
        self.assertIn("not re-read", got)

    def test_the_apply_boot_arms_every_door_the_delta_needs(self):
        env = gp.boot_env(8002, "/conf", "/out/run_apply.json", "/out/tap_apply", "24:370", 2048, "/out",
                          "/out/a.manifest:/out/b.manifest", "/out/fold_source_l8b2.txt")
        self.assertEqual(env["FNX_L4_CATALOG"], "/out/a.manifest:/out/b.manifest",
                         "an empty FNX_L4_CATALOG leaves reload_armed() false and every ask answered 400")
        self.assertEqual(env["FNX_L4_CATALOG_RELOAD"], "1")
        self.assertEqual(env["FNX_L4_CATALOG_RELOAD_ALLOW_LIST"], "1")
        # l2_pf.cu:841-846 switches the fold off by itself without the swap, and fold_apply (l2_pf.cu:2740, :2752)
        # is the one place a LOWRANK_DELTA reaches a token
        self.assertEqual(env["FNX_PF_DELTA_FOLD"], "1")
        self.assertEqual(env["FNX_PF_DELTA_SWAP"], "1")
        self.assertEqual(env["FNX_PF_DELTA_FOLD_SRC"], "/out/fold_source_l8b2.txt")
        # ... and the door the desk run was missing: fold_plan() only folded rows the pass streams, and a 19-48 token
        # prompt streams nothing ("3060 resident, 0 streamed",
        # logs/tmp/gatec_step1/run/20261222-133005/s3bon/strata-tp.log:160,171), so the hot seat answered 1,104
        # times on the tier and its difference rode 0 times (logs/tmp/s8b3_online/run.json).
        self.assertEqual(env["FNX_PF_DELTA_FOLD_SEAT"], "1",
                         "without the seat door a difference cannot ride on a prompt shorter than the stream floor")
        # the two knobs the fold ledger and the delta manifest resolve by name (bank128.hpp:1093-1108)
        self.assertEqual(env["L8B2_OUT"], "/out")
        self.assertEqual(env["ZB128_L8_OUT"], "/out/base")
        # a tap pass keeps the default shape: no catalog, no fold, so the engine prints neither line
        quiet = gp.boot_env(8002, "/conf", "/out/run_before.json", "/out/tap_before", "24:370", 2048, "/out")
        for word in ("FNX_L4_CATALOG", "FNX_PF_DELTA_FOLD", "FNX_PF_DELTA_FOLD_SRC", "FNX_PF_DELTA_SWAP",
                     "FNX_PF_DELTA_FOLD_SEAT"):
            self.assertNotIn(word, quiet, "the before pass measures the mother with nothing added")
        self.assertEqual(quiet["L8B2_OUT"], "/out")

    def test_the_solver_leaves_its_banks_for_the_boot_and_its_own_fold_ledger(self):
        """`cleaned: true` while the stage still has to open the banks is the desk run's other half-bug."""
        import argparse
        args = argparse.Namespace(mother_gguf="/mother.gguf", rank=1, out_dir="/out", port=8002)
        argv = gp.distill_argv("24:370", args, "/tap/a", "/tap/b", "/out/d.json", "/venv/bin/python")
        self.assertIn("--keep-work", argv, "the fold ledger names the delta bank and the base bank: they have to"
                                           " still exist when the apply boot opens them (engine.cu:2067, :2097)")
        self.assertEqual(argv[argv.index("--delta-ledger") + 1], os.path.join("/out", "graduates_24_370.txt"),
                         "one shared ledger name lets a second seat overwrite the first seat's line")
        done = run_cli("--dry-run", "--out-dir", os.path.join(_tmp("l8b2p-kw-"), "x"))
        planned = json.loads(done.stdout)
        self.assertIn("--keep-work", planned["commands"]["distill"])
        self.assertEqual(planned["paths"]["fold_source"], os.path.join(planned["paths"]["out_dir"],
                                                                       "fold_source_l8b2.txt"))
        self.assertEqual(planned["commands"]["boot_apply_env"]["FNX_PF_DELTA_FOLD_SRC"],
                         planned["paths"]["fold_source"],
                         "the plan a person reads names the same fold source the boot is handed")

    def test_the_fold_source_joins_the_seat_ledgers_and_keeps_the_knobs(self):
        tmp = _tmp("l8b2p-fold-")
        one = os.path.join(tmp, "graduates_24_370.txt")
        two = os.path.join(tmp, "graduates_15_494.txt")
        rows = ["layer=24 expert=370 row=12658 tag=LOWRANK_DELTA bank=${L8B2_OUT}/l8b2-0000.bank128 "
                "base=${ZB128_L8_OUT}/l8b2-id-l24-r12658-0000.bank128 digest=4a3137b5c3fcad9a",
                "layer=15 expert=494 row=8142 tag=LOWRANK_DELTA bank=${L8B2_OUT}/l8b2-0001.bank128 "
                "base=${ZB128_L8_OUT}/l8b2-id-l15-r8142-0000.bank128 digest=5a43dd85f6b147f4"]
        for path, row in ((one, rows[0]), (two, rows[1])):
            with io.open(path, "w", encoding="utf-8") as fh:
                fh.write("# a comment the engine's own reader skips, like plans/fold_source_step3b.txt\n"
                         + row + "\n")
        joined, kept = gp.combine_fold_ledgers([one, two, os.path.join(tmp, "never-written.txt")],
                                               os.path.join(tmp, "fold_source_l8b2.txt"))
        with io.open(joined, encoding="utf-8") as fh:
            lines = [line for line in fh.read().splitlines() if not line.startswith("#")]
        self.assertEqual(lines, rows, "one FNX_PF_DELTA_FOLD_SRC for the whole stage: load_src reads one file")
        self.assertEqual(kept, [one, two], "a seat whose ledger is not there is named, not silently dropped")
        for row in lines:
            self.assertIn("bank=${L8B2_OUT}/", row, "an absolute bank= is refused by resolve_ref (bank128.hpp:1093)")
            self.assertIn("base=${ZB128_L8_OUT}/", row)
            self.assertNotIn("quant=", row, "optional, and compared against the base row's own quant (engine.cu:2121)")

    def test_a_post_that_landed_without_a_fold_is_not_an_apply(self):
        """200 from the endpoint is not a weight moving: the POST only publishes a catalog generation
        (l4_reload.hpp:179-190) while the fold ledger is read once per process (engine.cu:1997-1998)."""
        for patch in ({"noted_rows": 0},
                      {"refused_rows": 1, "refused_lines": ["fnx: l2pf: foldsrc: line 1 (layer 24 expert 370): path "
                                                            "knob ${L8B2_OUT} is not set"]},
                      {"off_lines": ["fnx: l2pf: fold: off (FNX_PF_DELTA_FOLD is on with no FNX_PF_DELTA_SWAP, and a"
                                     " difference nobody has written down has nothing to be added onto)"]},
                      {"readable": False}):
            doc = _happy()
            doc["apply_fold"].update(patch)
            self.assertTrue(gp.judge(doc), "apply_fold %s has to fail the run" % sorted(patch))
        doc = _happy()
        del doc["apply_fold"]
        self.assertTrue(any("apply_fold" in one for one in gp.judge(doc)))
        # and the run the desk person actually wants to read: noted 1, refused 0
        self.assertEqual(gp.judge(_happy()), [])

    def test_the_run_site_boots_the_apply_with_the_delta_ledgers(self):
        with io.open(PILOT, encoding="utf-8") as fh:
            src = fh.read()
        self.assertIn('catalog_c = args.catalog or ":".join(os.path.abspath(one) for one in ledgers)', src,
                      "the apply boot has to start with the ledgers the POST is going to re-read")
        self.assertIn('doc["apply_fold"] = fold_evidence(engine_log, tp_c)', src,
                      "the fold note has to be read out of the apply boot's own window in the engine log")
        self.assertIn("args.out_dir, fold_src)", src, "the third boot is the one handed the fold ledger")

class BundlingSeveralSeats(unittest.TestCase):
    """What the pilot has to hand a solver that distills several seats into ONE bank.

    One seat can only ever carry rank 1 (a delta bank's basis is its own meta row, so `encode-delta` charges
    `count x row_bytes` -- bank_split.hpp:2475, bank128.hpp:1726-1731), and the way to more capacity is the way
    `l8_fork.py --seats` already bundles N neighbours into one multi-row base bank: rank <= min(N, DA_RANK_MAX=8).
    Two things change in the plumbing, and both were unprepared before Step 8b-5.
    """

    def test_a_bundle_names_its_own_ledger_instead_of_the_seat_default(self):
        """N seats, ONE fold ledger -- the per-seat name would be overwritten by the next seat."""
        import argparse
        args = argparse.Namespace(mother_gguf="/mother.gguf", rank=4, out_dir="/out", port=8002)
        seats = "8:370,8:371,8:372,8:373"
        argv = gp.distill_argv(seats, args, "/tap/a", "/tap/b", "/out/d.json", "/venv/bin/python",
                               asset_prefix="l8b2b-8-370", delta_ledger="/out/graduates_bundle_8_370_x4.txt")
        self.assertEqual(argv[argv.index("--seat") + 1], seats, "the seat list goes through untouched")
        self.assertEqual(argv[argv.index("--rank") + 1], "4")
        self.assertEqual(argv[argv.index("--delta-ledger") + 1], "/out/graduates_bundle_8_370_x4.txt")
        self.assertEqual(argv[argv.index("--asset-prefix") + 1], "l8b2b-8-370")
        self.assertIn("--make-base", argv)
        self.assertIn("--keep-work", argv, "a bundle boots a fold ledger that names the bundle's base bank")

    def test_one_seat_still_gets_the_per_seat_ledger_it_always_had(self):
        """Backwards compatibility: leaving `delta_ledger` out is the pre-8b-5 answer, not a crash."""
        import argparse
        args = argparse.Namespace(mother_gguf="/mother.gguf", rank=1, out_dir="/out", port=8002)
        argv = gp.distill_argv("24:370", args, "/tap/a", "/tap/b", "/out/d.json", "/venv/bin/python")
        self.assertEqual(argv[argv.index("--delta-ledger") + 1], gp.fold_ledger_path("/out", "24:370"))
        self.assertNotIn("--asset-prefix", argv)
        self.assertNotIn("--tap-pairs", argv)

    def test_a_rank_4_bundle_boots_with_the_tier_budget_opened(self):
        """`FNX_PF_DELTA_FOLD_MIB` is one reservation that fold_setup() splits in two.

        The default 128 MiB leaves 64 for basis -- three rank terms at this model's width (2560 channels), so a
        rank-4 delta answers Why::BasisOverCap.  256 is the clamp's ceiling, so it is also the biggest ask."""
        env = gp.boot_env(8002, "/conf", "/out/run_apply.json", "/out/tap_apply", "8:370,8:371,8:372,8:373", 2048,
                          "/out", catalog=":", fold_src="/out/fold_source_online.txt", fold_mib=256)
        self.assertEqual(env["FNX_PF_DELTA_FOLD_MIB"], "256")
        self.assertEqual(env["FNX_PF_DELTA_FOLD_SEAT"], "1")
        # and a run that never asks for a bundle keeps the engine's own default, byte for byte
        for quiet in (gp.boot_env(8002, "/conf", "/out/run_before.json", "/out/tap_before", "24:370", 2048, "/out"),
                      gp.boot_env(8002, "/conf", "/out/run_apply.json", "/out/tap_apply", "24:370", 2048, "/out",
                                  fold_src="/out/fold.txt")):
            self.assertNotIn("FNX_PF_DELTA_FOLD_MIB", quiet,
                             "no ask, no knob: the stage keeps delta_fold.hpp's own default split")





if __name__ == "__main__":
    unittest.main(verbosity=2)
