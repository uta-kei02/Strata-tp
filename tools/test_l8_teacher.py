"""The Step 8b-1 teacher harness (tools/l8_teacher.py): questions, a sandbox, a cache, and no opinions.

The coding marks come from running the answer against the question's own test, so these cases check that the
sandbox says yes to a working program and no to a broken one.  No endpoint is called: the HTTP path is exercised
against a stand-in answer, and the cache path is exercised against a file.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l8_contract as kc  # noqa: E402
import l8_teacher as lt  # noqa: E402


def _tmp(prefix="l8teacher-"):
    base = os.environ.get("STRATA_TEST_TMPDIR") or None
    if base:
        os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=base)


def _cleanup(path):
    shutil.rmtree(path, ignore_errors=True)


class SetsOnDisk(unittest.TestCase):
    def test_both_shipped_sets_load(self):
        coding = lt.load_items(lt.set_path("coding"))
        general = lt.load_items(lt.set_path("general"))
        self.assertGreaterEqual(len(coding), 12)
        self.assertGreaterEqual(len(general), 4)
        for item in coding:
            self.assertEqual(item["check"], "python")
            self.assertIn("def check(", item["test"])
        for item in general:
            self.assertIn(item["check"], ("primes", "plain"))

    def test_a_bad_line_refuses_the_set(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        cases = [
            json.dumps({"id": "a", "prompt": "p", "check": "plain", "flavour": "x"}) + "\n",
            json.dumps({"id": "a", "prompt": "p", "check": "plain"}) + "\n"
            + json.dumps({"id": "a", "prompt": "q", "check": "plain"}) + "\n",
            json.dumps({"id": "a", "prompt": "p", "check": "gestalt"}) + "\n",
            json.dumps({"id": "a", "prompt": "p", "check": "python", "test": "no checker here"}) + "\n",
            json.dumps({"id": "a", "prompt": "p", "check": "primes"}) + "\n",
            json.dumps({"id": "bad id", "prompt": "p", "check": "plain"}) + "\n",
            "{ not json }\n",
        ]
        for idx, body in enumerate(cases):
            path = os.path.join(room, "set%d.jsonl" % idx)
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(body)
            self.assertRaises(SystemExit, lt.load_items, path)

    def test_set_path_names_a_shipped_set_or_a_file(self):
        self.assertTrue(os.path.isfile(lt.set_path("general")))
        self.assertRaises(SystemExit, lt.set_path, "no-such-set")


class AnswersAsCode(unittest.TestCase):
    ITEM = {"id": "tiny", "kind": "coding", "check": "python", "prompt": "write solve(n) that doubles",
            "test": "def check(ns):\n    return ns['solve'](2) == 4 and ns['solve'](3) == 6\n"}

    def test_fenced_blocks_are_read_as_the_answer(self):
        self.assertEqual(lt.extract_python("```python\ndef f():\n    return 1\n```").strip(),
                         "def f():\n    return 1")
        joined = lt.extract_python("```py\ndef a():\n    pass\n```\nprose\n```py\ndef b():\n    pass\n```")
        self.assertIn("def a():", joined)
        self.assertIn("def b():", joined)
        self.assertEqual(lt.extract_python("def c():\n    pass").strip(), "def c():\n    pass")

    def test_the_sandbox_marks_a_working_answer_and_a_broken_one(self):
        ok, why = lt.run_python_sandbox("```python\ndef solve(x):\n    return x * 2\n```", self.ITEM)
        self.assertTrue(ok, why)
        self.assertEqual(why, "")
        ok, why = lt.run_python_sandbox("```python\ndef solve(x):\n    return x + 1\n```", self.ITEM)
        self.assertFalse(ok)
        self.assertTrue(why)
        ok, why = lt.run_python_sandbox("I would use a loop.", self.ITEM)
        self.assertFalse(ok)
        # prose has no definition to run: the sandbox says what broke rather than scoring a formatting guess
        self.assertTrue(("solve" in why) or ("SyntaxError" in why), why)
        ok, why = lt.run_python_sandbox("def solve(x):\n    while True:\n        pass\n", self.ITEM, timeout_s=3)
        self.assertFalse(ok)
        self.assertIn("did not finish", why)

    def test_an_answer_is_graded_in_a_directory_it_leaves_behind(self):
        before = sorted(os.listdir(tempfile.gettempdir()))
        lt.run_python_sandbox("```python\ndef solve(x):\n    return x * 2\n```", self.ITEM)
        after = sorted(os.listdir(tempfile.gettempdir()))
        self.assertEqual([one for one in after if one.startswith("l8sandbox-")],
                         [one for one in before if one.startswith("l8sandbox-")])


class ProseMarks(unittest.TestCase):
    PRIMES = {"id": "primes-5", "kind": "general", "check": "primes", "primes": 5, "prompt": "list 5 primes"}
    PLAIN = {"id": "plain-1", "kind": "general", "check": "plain", "prompt": "say hi"}

    def test_the_whole_list_is_a_pass(self):
        self.assertEqual(lt.grade_one(self.PRIMES, ", ".join(str(p) for p in kc.first_primes(5))), (True, ""))

    def test_a_right_prefix_cut_short_is_a_cut_not_a_break(self):
        ok, why = lt.grade_one(self.PRIMES, "2, 3, 5", finish="length")
        self.assertFalse(ok)
        self.assertEqual(why, lt.REASON_CUT)
        ok, why = lt.grade_one(self.PRIMES, "2, 3, 5", finish="stop")
        self.assertFalse(ok)
        self.assertNotEqual(why, lt.REASON_CUT)

    def test_mojibake_and_an_empty_answer_are_refused(self):
        ok, why = lt.grade_one(self.PLAIN, "hello \ufffd\ufffd")
        self.assertFalse(ok)
        self.assertIn("replacement", why)
        self.assertFalse(lt.grade_one(self.PLAIN, "   ")[0])

    def test_plain_prose_passes_and_primes_in_prose_break(self):
        self.assertTrue(lt.grade_one(self.PLAIN, "Hello there.")[0])
        ok, why = lt.grade_one(self.PRIMES, "The primes are two, three, five, seven and eleven.")
        self.assertFalse(ok)
        self.assertIn("enumerates", why)


class GradeSummary(unittest.TestCase):
    def setUp(self):
        self.items = lt.load_items(lt.set_path("general"))

    def answers(self, primes_right=True):
        rows = []
        for item in self.items:
            if item["check"] == "primes":
                body = ", ".join(str(p) for p in kc.first_primes(int(item["primes"]))) if primes_right else "nope"
            else:
                body = "A fine short sentence."
            rows.append({"id": item["id"], "role": "mother", "content": body, "reasoning_content": "",
                         "finish_reason": "stop"})
        return rows

    def test_a_clean_set_scores_full_marks(self):
        report = lt.grade(self.items, self.answers())
        self.assertEqual(report["questions"], len(self.items))
        self.assertEqual(report["answered"], len(self.items))
        self.assertEqual(report["broken"], 0)
        self.assertEqual(report["pass_at_1"], 1.0)

    def test_prose_answered_primes_come_back_broken(self):
        report = lt.grade(self.items, self.answers(primes_right=False))
        prime_rows = [one for one in report["rows"] if one["id"].startswith("primes")]
        self.assertTrue(all(one["broken"] for one in prime_rows), prime_rows)
        self.assertLess(report["pass_at_1"], 1.0)

    def test_a_question_nobody_answered_is_broken_not_blank(self):
        report = lt.grade(self.items, self.answers()[:1])
        self.assertEqual(report["answered"], 1)
        self.assertGreater(report["broken"], 0)


class CacheAndDryRun(unittest.TestCase):
    def setUp(self):
        self.room = _tmp()
        self.addCleanup(_cleanup, self.room)
        self.items = lt.load_items(lt.set_path("general"))
        self.cache = os.path.join(self.room, "cache.jsonl")

    def install_cache(self):
        table = {}
        for item in self.items:
            want = int(item.get("primes") or 0)
            body = (", ".join(str(p) for p in kc.first_primes(want)) if want else "A fine short sentence.")
            for role in ("teacher", "mother"):
                key = (item["id"], role, lt.prompt_sha(item))
                table[key] = {"id": item["id"], "role": role, "prompt_sha": lt.prompt_sha(item),
                              "content": body, "reasoning_content": "", "finish_reason": "stop"}
        lt.write_cache(self.cache, table)

    def test_a_cached_answer_is_reused_and_no_endpoint_is_asked(self):
        self.install_cache()
        out, why = lt.collect(self.items, role="mother", cache_path=self.cache)
        self.assertEqual(why, "")
        self.assertEqual(out["asked"], 0)
        self.assertEqual(out["reused"], len(self.items))
        self.assertEqual(lt.grade(self.items, out["responses"])["broken"], 0)

    def test_a_dry_run_refuses_to_ask_and_records_the_would_ask(self):
        out, why = lt.collect(self.items, role="mother", cache_path=self.cache, dry_run=True)
        self.assertEqual(why, "")
        self.assertEqual(out["asked"], 0)
        self.assertTrue(all(one["would_ask"] for one in out["responses"] if one.get("content") == ""))

    def test_an_uncached_question_without_an_endpoint_refuses(self):
        got, why = lt.collect(self.items, role="teacher", cache_path="", base_url="")
        self.assertIsNone(got)
        self.assertIn("no --base-url", why)

    def test_a_broken_cache_line_refuses_the_cache(self):
        self.install_cache()
        with open(self.cache, "a", encoding="utf-8") as fh:
            fh.write("{ not json }\n")
        got, why = lt.collect(self.items, role="mother", cache_path=self.cache)
        self.assertIsNone(got)
        self.assertIn("is not JSON", why)


class HttpShape(unittest.TestCase):
    """The OpenAI-compatible reply, against a stand-in that answers once."""

    class _Reply:
        def __init__(self, payload):
            self.payload = payload

        def read(self):
            return json.dumps(self.payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def setUp(self):
        self.saved = urllib.request.urlopen
        self.item = {"id": "q1", "kind": "coding", "check": "python", "prompt": "write it"}

    def tearDown(self):
        urllib.request.urlopen = self.saved

    def install(self, payload):
        urllib.request.urlopen = lambda req, timeout=None: self._Reply(payload)

    def test_content_and_finish_are_recorded_as_they_arrive(self):
        self.install({"choices": [{"message": {"content": "the answer", "reasoning_content": "the thinking"},
                                   "finish_reason": "length"}]})
        record, why = lt.ask("http://127.0.0.1:1", self.item)
        self.assertEqual(why, "")
        self.assertEqual(record["content"], "the answer")
        self.assertEqual(record["reasoning_content"], "the thinking")
        self.assertEqual(record["finish_reason"], "length")

    def test_an_answer_that_only_thought_stays_an_empty_answer(self):
        self.install({"choices": [{"message": {"content": None, "reasoning_content": "thinking hard"},
                                   "finish_reason": "length"}]})
        record, _ = lt.ask("http://127.0.0.1:1", self.item)
        self.assertEqual(record["content"], "")
        self.assertEqual(record["reasoning_content"], "thinking hard")

    def test_a_message_with_neither_field_refuses(self):
        self.install({"choices": [{"message": {}}]})
        record, why = lt.ask("http://127.0.0.1:1", self.item)
        self.assertIsNone(record)
        self.assertIn("neither content nor reasoning_content", why)

    def test_a_reply_with_no_choice_refuses(self):
        self.install({"choices": []})
        record, why = lt.ask("http://127.0.0.1:1", self.item)
        self.assertIsNone(record)
        self.assertIn("no choice", why)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class AskedWithThePricesOfTheSet(unittest.TestCase):
    """A set prices each question, so collect has to ask with that price and fall back only for the ones naming none."""

    class _Reply:
        def read(self):
            return json.dumps({"choices": [{"message": {"content": "A fine short sentence."},
                                            "finish_reason": "stop"}]}).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def setUp(self):
        self.saved = urllib.request.urlopen
        self.bodies = []

    def tearDown(self):
        urllib.request.urlopen = self.saved

    def fake(self, req, timeout=None):
        self.bodies.append(json.loads(req.data.decode("utf-8")))
        return self._Reply()

    def test_each_question_is_asked_with_its_own_max_tokens(self):
        urllib.request.urlopen = self.fake
        items = [
            {"id": "priced-short", "kind": "general", "check": "plain", "prompt": "greet", "max_tokens": 128},
            {"id": "priced-long", "kind": "general", "check": "plain", "prompt": "recap", "max_tokens": 512},
            {"id": "unpriced", "kind": "general", "check": "plain", "prompt": "names no budget"},
        ]
        room = _tmp()
        self.addCleanup(_cleanup, room)
        out, why = lt.collect(items, role="mother", base_url="http://127.0.0.1:1",
                              cache_path=os.path.join(room, "cache.jsonl"), max_tokens=256)
        self.assertEqual(why, "")
        self.assertEqual([one["max_tokens"] for one in self.bodies], [128, 512, 256])
        self.assertEqual(out["asked"], 3)

    def test_the_shipped_sets_are_asked_at_their_own_prices(self):
        urllib.request.urlopen = self.fake
        room = _tmp()
        self.addCleanup(_cleanup, room)
        items = lt.load_items(lt.set_path("general"))
        priced = [int(one["max_tokens"]) for one in items if one.get("max_tokens")]
        self.assertGreater(len(set(priced)), 1)      # the set really does price a greeting and a 30-prime list apart
        out, why = lt.collect(items, role="mother", base_url="http://127.0.0.1:1",
                              cache_path=os.path.join(room, "cache.jsonl"))
        self.assertEqual(why, "")
        self.assertEqual([one["max_tokens"] for one in self.bodies],
                         [int(one["max_tokens"]) for one in items])


class AskedWithoutTheThinkingBlock(unittest.TestCase):
    """The pilot asks with the thinking block off, and records that it did.

    `run/20261228-104405` spent all 256 tokens on reasoning for 13 of its 14 coding questions and left `content`
    empty; a probe reply showed the same split the other way (`det_s8b1base.json`: 173 completion tokens, of which
    `usage.completion_tokens_details.reasoning_tokens` says 97).  `terminal/serve/frontend.py:773-778` reads a
    client's `reasoning_effort` and `effort_kwargs` turns "none" into the template's off kwargs, so a run can ask
    both sides of a comparison cold -- and must not reuse an answer taken warm for one taken cold."""

    class _Reply:
        payload = {"choices": [{"message": {"content": "def solve(x):\n    return x * 2\n"},
                                "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52,
                             "completion_tokens_details": {"reasoning_tokens": 9}}}

        def read(self):
            return json.dumps(self.payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def setUp(self):
        self.saved = urllib.request.urlopen
        self.bodies = []
        self.item = {"id": "q1", "kind": "coding", "check": "python", "prompt": "write it"}

        def fake(req, timeout=None):
            self.bodies.append(json.loads(req.data.decode("utf-8")))
            return AskedWithoutTheThinkingBlock._Reply()

        urllib.request.urlopen = fake

    def tearDown(self):
        urllib.request.urlopen = self.saved

    def test_the_effort_is_sent_and_the_replys_own_numbers_are_kept(self):
        record, why = lt.ask("http://127.0.0.1:1", self.item, reasoning_effort="none")
        self.assertEqual(why, "")
        self.assertEqual(self.bodies[0]["reasoning_effort"], "none")
        self.assertEqual(record["reasoning_effort"], "none")
        self.assertEqual((record["completion_tokens"], record["reasoning_tokens"]), (12, 9))
        self.assertEqual(record["prompt_tokens"], 40)
        self.assertGreaterEqual(record["elapsed_s"], 0.0)

    def test_an_effort_not_named_asks_the_endpoints_own_default(self):
        record, _ = lt.ask("http://127.0.0.1:1", self.item)
        self.assertNotIn("reasoning_effort", self.bodies[0])
        self.assertEqual(record["reasoning_effort"], "")

    def test_an_answer_taken_with_thinking_on_is_not_reused_for_one_taken_with_it_off(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        cache = os.path.join(room, "cache.jsonl")
        self.assertNotEqual(lt.prompt_sha(self.item), lt.prompt_sha(self.item, reasoning_effort="none"))
        warm, why = lt.collect([self.item], base_url="http://127.0.0.1:1", cache_path=cache)
        self.assertEqual(why, "")
        self.assertEqual((warm["asked"], warm["reused"]), (1, 0))
        again, _ = lt.collect([self.item], base_url="http://127.0.0.1:1", cache_path=cache)
        self.assertEqual((again["asked"], again["reused"]), (0, 1), "the same question was asked twice")
        cold, _ = lt.collect([self.item], base_url="http://127.0.0.1:1", cache_path=cache,
                             reasoning_effort="none")
        self.assertEqual((cold["asked"], cold["reused"]), (1, 0),
                         "an answer taken with thinking on was reused as one taken with it off")
        self.assertEqual(cold["reasoning_effort"], "none")

    def test_a_run_totals_the_thinking_and_the_seconds_it_spent(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        out, _ = lt.collect([self.item], base_url="http://127.0.0.1:1",
                            cache_path=os.path.join(room, "cache.jsonl"), reasoning_effort="none")
        self.assertEqual(out["asked_tokens"], 12)
        self.assertEqual(out["reasoning_tokens"], 9)
        self.assertIsInstance(out["elapsed_s"], float)
        self.assertGreaterEqual(out["elapsed_s"], 0.0)


class ThinkingIsNotAnAnswer(unittest.TestCase):
    """An answer that never reached `content` is not prose to be exec'd.

    The scorer read `content or reasoning_content`, so 13 ordinary English thinking blocks became 13 lines of
    `SyntaxError: unterminated string literal` and pass@1 read 0.071429 (1/14) for a model that had simply run out
    of tokens before answering -- `resp_coding_before.jsonl` answers `content=""`, `finish_reason=length`,
    `reasoning_content` 715..1,253 characters on 13 of 14 questions."""

    ITEMS = [{"id": "cold-thought", "kind": "coding", "check": "python", "prompt": "double it",
              "test": "def check(ns):\n    return ns['solve'](2) == 4\n"}]

    def test_a_thinking_only_answer_fails_by_name_and_not_with_a_syntax_error(self):
        out = lt.grade(self.ITEMS, [{"id": "cold-thought", "content": "", "finish_reason": "length",
                                     "reasoning_content": "Let me think about this. First I will open a list, "
                                                          "then I will walk it, and then I will",
                                     "reasoning_tokens": 256, "completion_tokens": 256}])
        self.assertEqual(out["pass_at_1"], 0.0)
        self.assertEqual((out["answered"], out["broken"], out["thinking_only"]), (1, 1, 1))
        row = out["rows"][0]
        self.assertIn("reasoning_content", row["why"])
        self.assertNotIn("SyntaxError", row["why"])
        self.assertEqual(row["chars"], 0)
        self.assertEqual(row["health"]["chars"], 0)
        self.assertGreater(row["reasoning_chars"], 0)
        self.assertEqual(row["reasoning_tokens"], 256)

    def test_an_answer_with_nothing_in_either_field_is_simply_empty(self):
        out = lt.grade(self.ITEMS, [{"id": "cold-thought", "content": "", "reasoning_content": "   ",
                                     "finish_reason": "length"}])
        self.assertEqual(out["rows"][0]["why"], "the answer is empty")
        self.assertFalse(out["rows"][0]["thinking_only"])

    def test_the_thinking_next_to_an_answer_does_not_become_the_answer(self):
        out = lt.grade(self.ITEMS, [{"id": "cold-thought", "finish_reason": "stop",
                                     "content": "def solve(x):\n    return x * 2\n",
                                     "reasoning_content": "some prose that would never compile"}])
        self.assertEqual(out["pass_at_1"], 1.0)
        self.assertEqual(out["thinking_only"], 0)
        self.assertEqual(out["rows"][0]["chars"], len("def solve(x):\n    return x * 2\n"))

    def test_the_shipped_coding_set_leaves_room_for_an_answer(self):
        """256 was the thinking's budget, not the answer's: the set has to price an answer."""
        items = lt.load_items(lt.set_path("coding"))
        self.assertEqual(len(items), 14)
        for one in items:
            self.assertGreaterEqual(int(one.get("max_tokens") or 0), 512,
                                    "%s leaves no room past the thinking block" % one["id"])
