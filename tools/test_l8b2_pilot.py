"""The Step 8b-2 desk pilot (tools/l8b2_pilot.py): the plan it promises, and the text it feeds a teacher pass.

No server is started and no card is asked for anything: the CLI is driven to `--dry-run`, which answers the whole
plan without touching a port, and the helpers that build the hinted question set are exercised against synthetic
teacher rows.  The two things these tests exist to protect are that `--dry-run` really is dry (a person can read
the plan before 8010 is parked), and that the reference solution rides in the *prompt* -- `l8_teacher.py` puts one
`--system` string in front of every item, so a per-item teacher answer has nowhere else to go and still has to
leave the grader's own fields (`check`, `test`, `kind`) alone.
"""
import io
import json
import os
import subprocess
import sys
import tempfile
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
        self.assertIsInstance(gp.stop(None), str)

    def test_md5_of_a_missing_file_is_empty_so_the_guard_fires(self):
        self.assertEqual(gp.md5_of("/nonexistent/engine/strata-split-2-sm75"), "")

    def test_the_frozen_harness_is_never_named(self):
        with io.open(PILOT, encoding="utf-8") as fh:
            text = fh.read()
        for name in FROZEN:
            self.assertNotIn(name, text, "%s names the frozen %s" % (os.path.basename(PILOT), name))


if __name__ == "__main__":
    unittest.main(verbosity=2)
