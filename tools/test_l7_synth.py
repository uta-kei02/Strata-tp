"""The Step 7b synthesis loop (tools/l7_synth.py): prompt, repair, fail-closed, cache.

The mother in here is a callable or a stdlib HTTP server, so the whole suite runs with no GPU and no
model plugged in -- and nothing in this file names one either: the pair is two hint dicts.
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l7_scaffold as sc  # noqa: E402
import l7_synth as sy  # noqa: E402
import test_l7_scaffold as ts  # noqa: E402


def fenced(code):
    return "Sure. Here is the bridge:\n\n```python\n%s```\n" % code


def answer(code, **extra):
    out = {"ok": True, "text": code, "usage": {"prompt_tokens": 40, "completion_tokens": 80,
                                               "total_tokens": 120}, "finish": "stop",
           "elapsed_sec": 0.1, "error": ""}
    out.update(extra)
    return out


class PairFixture(unittest.TestCase):
    """One pair of portraits and one state dir, shared by the loop tests."""

    def setUp(self):
        self.tmp, self.mother, self.donor = ts.tiny_hints()
        self.state = os.path.join(self.tmp, "state")
        self.mfp = self.mother["identity"]["fingerprint"]
        self.dfp = self.donor["identity"]["fingerprint"]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def cached_names(self):
        if not os.path.isdir(self.state):
            return []
        return sorted(os.listdir(self.state))


class PromptShape(PairFixture):
    def messages(self, errors=None):
        return sy.build_messages(self.mother, self.donor, None, errors)

    def test_the_contract_names_every_hook_with_the_harness_arity(self):
        contract = sy.contract_text()
        self.assertEqual(len(sc.REQUIRED_HOOKS), 8)
        for name, arity in sc.REQUIRED_HOOKS.items():
            self.assertIn("%s/%d" % (name, arity), contract, "%s is not asked for by name and arity" % name)
            self.assertIn(sy.HOOK_NOTES[name], contract, "%s has no sentence beside it" % name)
        self.assertIn("ADAPTER_API_VERSION = %d" % sc.ADAPTER_API_VERSION, contract)
        for name in sc.BAD_ADAPTERS:
            self.assertTrue(name.isidentifier(), name)

    def test_the_contract_pins_the_shape_each_hook_owes(self):
        # run/20261226-124813 lost a whole run to one missing word: teacher_targets was described as
        # "targets the loss measures against", so the mother answered the three projections, the dry run
        # agreed, and the distiller refused.  A shape sentence is the cheapest repair round there is.
        contract = sy.contract_text()
        self.assertIn("three rectangular tensors", contract)
        self.assertIn("ONE rectangular tensor", contract)
        self.assertIn("MUST be a box", contract)
        self.assertIn("same shape", contract)

    def test_the_request_carries_both_portraits(self):
        blob = "\n".join(m["content"] for m in self.messages())
        self.assertIn(self.mfp, blob)
        self.assertIn(self.dfp, blob)

    def test_the_request_is_the_same_bytes_twice(self):
        a = json.dumps(self.messages(), sort_keys=True)
        b = json.dumps(self.messages(), sort_keys=True)
        self.assertEqual(a, b)

    def test_a_repair_round_carries_the_complaints(self):
        plain = self.messages()
        again = sy.build_messages(self.mother, self.donor, None,
                                  ["the answer imported os", "line 3: import 'os' is not allowed"], 2)
        self.assertEqual(len(again), len(plain) + 1)
        self.assertIn("import 'os' is not allowed", again[-1]["content"])
        self.assertIn("round 2", again[-1]["content"])

    def test_the_prose_moves_the_prompt_but_never_the_cache_key(self):
        base = json.dumps(self.messages(), sort_keys=True)
        taught = json.dumps(sy.build_messages(self.mother, self.donor, "Teach it differently."),
                            sort_keys=True)
        self.assertNotEqual(base, taught)
        key = sc.cache_key(self.mfp, self.dfp)
        self.assertEqual(sorted(key.keys()), ["donor_fingerprint", "mother_fingerprint", "scaffold_version"])

    def test_no_literal_or_name_in_the_pipeline_names_a_model(self):
        """A sentence may mention a specimen; a literal, a defined name or a branch key may not.

        The dispatch design 1.2 promises is metadata-only, so this guard reads the syntax tree instead of the
        text: every string constant that is not a docstring, and every defined or referenced name.  An
        `if arch == "qwen..."` would be caught here even when the paragraph above it says the opposite, and a
        docstring that cites the byte-format lineage stays untouched."""
        import ast
        here = os.path.dirname(os.path.abspath(__file__))
        needles = ("qwen", "deepseek", "a6b", "mistral", "llama", "gemma", "gpt_")
        for module in ("l7_synth.py", "l7_scaffold.py", "l7_hints.py", "l7_distill.py"):
            with open(os.path.join(here, module), encoding="utf-8") as fh:
                source = fh.read()
            tree = ast.parse(source, filename=module)
            docstrings = set()
            for node in ast.walk(tree):
                if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    body = getattr(node, "body", None)
                    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                            and isinstance(body[0].value.value, str):
                        docstrings.add(id(body[0].value))
            found = []
            for node in ast.walk(tree):
                words = []
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                    words.append(node.value)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    words.append(node.name)
                elif isinstance(node, ast.Name):
                    words.append(node.id)
                elif isinstance(node, ast.Attribute):
                    words.append(node.attr)
                elif isinstance(node, (ast.alias, ast.arg)):
                    words.append(getattr(node, "name", ""))
                for blob in words:
                    low = str(blob).lower()
                    for needle in needles:
                        if needle in low:
                            found.append((getattr(node, "lineno", 0), needle, str(blob)[:60]))
            self.assertEqual(found, [], "%s names a model or a vendor in code: %s" % (module, found[:4]))

    def test_the_prompt_text_itself_carries_no_model_name(self):
        blob = "\n".join(m["content"] for m in sy.build_messages(self.mother, self.donor))
        for needle in ("qwen", "deepseek", "a6b", "mistral", "llama", "gemma"):
            self.assertNotIn(needle, blob.lower())


class ExtractSource(unittest.TestCase):
    def test_a_fenced_block_is_picked(self):
        source, why = sy.extract_source(fenced(sc.DEMO_ADAPTER))
        self.assertEqual(why, "")
        self.assertIn("def pair_layers", source)
        self.assertTrue(source.strip().endswith(sc.DEMO_ADAPTER.strip().splitlines()[-1]))

    def test_a_plain_signed_answer_is_accepted(self):
        source, why = sy.extract_source(sc.DEMO_ADAPTER)
        self.assertEqual((why, source), ("", sc.DEMO_ADAPTER))

    def test_an_unsigned_answer_is_refused(self):
        body = sc.DEMO_ADAPTER.replace("ADAPTER_API_VERSION = 1", "SOMETHING_ELSE = 1")
        source, why = sy.extract_source(fenced(body))
        self.assertIn("ADAPTER_API_VERSION", why)

    def test_an_answer_with_no_code_is_refused(self):
        _source, why = sy.extract_source("I am not sure about this pair.")
        self.assertIn("no python code block", why)

    def test_a_cut_off_answer_is_named_as_cut(self):
        self.assertTrue(sy.looks_truncated("def pair_layers(a, b):\n    return [(a, b,"))
        self.assertTrue(sy.looks_truncated("def pair_layers(a, b):\n   "))
        self.assertFalse(sy.looks_truncated(sc.DEMO_ADAPTER))
        self.assertTrue(sy.looks_truncated(""))
        self.assertTrue(sy.looks_truncated("prose only, no code at all"))

    def test_an_unclosed_fence_yields_the_module_and_names_the_cut(self):
        # run/20261226-112525 attempt 1: prose, a ```python fence, and an answer the endpoint ran out of
        # room in. Swallowing the whole reply instead turns the cut into "syntax error at line 1".
        half = sc.DEMO_ADAPTER[:len(sc.DEMO_ADAPTER) // 2]
        source, why = sy.extract_source("Sure, here it is:\n\n```python\n" + half)
        self.assertIn("never closed", why)
        self.assertIn("def ", source)
        self.assertNotIn("Sure, here it is", source, "the prose of the answer became the module")
        self.assertTrue(sy.looks_truncated(source))


class CutCeilings(unittest.TestCase):
    """A cut is a property of the ceiling, so the ceiling is what has to move."""

    def test_a_cut_doubles_the_ceiling_inside_the_room_the_endpoint_has(self):
        self.assertEqual(sy.grow_after_cut(4096), (8192, True))
        self.assertEqual(sy.grow_after_cut(4096, 6000), (6000, True))
        self.assertEqual(sy.grow_after_cut(6000, 6000), (6000, False))
        self.assertEqual(sy.grow_after_cut(sy.TRUNCATION_TOKEN_CEILING), (sy.TRUNCATION_TOKEN_CEILING, False))
        self.assertLessEqual(sy.grow_after_cut(16384)[0], sy.TRUNCATION_TOKEN_CEILING)


class ChatUrl(unittest.TestCase):
    def test_the_three_spellings_all_reach_the_same_endpoint(self):
        want = "http://127.0.0.1:8099/v1/chat/completions"
        for base in ("http://127.0.0.1:8099", "http://127.0.0.1:8099/", "http://127.0.0.1:8099/v1",
                     want):
            self.assertEqual(sy.chat_url(base), want)
        self.assertEqual(sy.chat_url(""), "")


class LoopWithASpy(PairFixture):
    """`ask_fn` is the seam: a mother that answers well, badly, or not at all."""

    def test_one_clean_answer_is_enough(self):
        calls = []

        def spy(messages):
            calls.append(messages)
            return answer(fenced(sc.DEMO_ADAPTER))

        out_path = os.path.join(self.tmp, "bridge.py")
        meta = sy.synthesize(self.mother, self.donor, self.state, ask_fn=spy, adapter_out=out_path)
        self.assertEqual(len(calls), 1, meta.get("errors"))
        self.assertTrue(meta["ok"], meta.get("errors"))
        self.assertEqual(meta["stage"], "synthesized")
        self.assertEqual(meta["attempts"], 1)
        self.assertEqual(meta["ask_calls"], 1)
        self.assertEqual(meta["cache_hit"], False)
        self.assertEqual(meta["tokens"]["total"], 120)
        self.assertTrue(os.path.isfile(out_path))
        self.assertTrue(meta["checks"], "the harness ran no check")
        self.assertTrue(all(c["ok"] for c in meta["checks"]))
        self.assertEqual(len(self.cached_names()), 1, self.cached_names())

    def test_a_second_call_never_asks_again(self):
        def never(messages):
            raise AssertionError("a cached pair must not reach the endpoint")

        first = sy.synthesize(self.mother, self.donor, self.state,
                              ask_fn=lambda m: answer(fenced(sc.DEMO_ADAPTER)))
        self.assertTrue(first["ok"], first.get("errors"))
        again = sy.synthesize(self.mother, self.donor, self.state, ask_fn=never,
                              adapter_out=os.path.join(self.tmp, "again.py"))
        self.assertTrue(again["ok"])
        self.assertTrue(again["cache_hit"])
        self.assertEqual(again["stage"], "cached")
        self.assertEqual(again["ask_calls"], 0)
        self.assertEqual(again["source_sha256"], first["source_sha256"])

    def test_reteaching_the_prose_does_not_re_solve_the_pair(self):
        sy.synthesize(self.mother, self.donor, self.state,
                      ask_fn=lambda m: answer(fenced(sc.DEMO_ADAPTER)))

        def never(messages):
            raise AssertionError("different prose must not cost an inference")

        again = sy.synthesize(self.mother, self.donor, self.state, prose="Say it another way.", ask_fn=never)
        self.assertTrue(again["ok"] and again["cache_hit"])

    def test_a_refused_first_answer_is_repaired(self):
        replies = [answer(fenced(sc.BAD_ADAPTERS["imports_os"])), answer(fenced(sc.DEMO_ADAPTER))]
        seen = []

        def spy(messages):
            seen.append(messages)
            return replies.pop(0)

        meta = sy.synthesize(self.mother, self.donor, self.state, ask_fn=spy)
        self.assertTrue(meta["ok"], meta.get("errors"))
        self.assertEqual(meta["attempts"], 2)
        self.assertEqual(len(seen), 2)
        self.assertIn("not allowed", seen[1][-1]["content"])
        self.assertEqual(len(self.cached_names()), 1)

    def test_every_refusal_closes_the_run_and_writes_nothing(self):
        out_path = os.path.join(self.tmp, "bridge.py")

        def spy(messages):
            return answer(fenced(sc.BAD_ADAPTERS["missing_hook"]))

        meta = sy.synthesize(self.mother, self.donor, self.state, max_repair=2, ask_fn=spy,
                             adapter_out=out_path)
        self.assertFalse(meta["ok"])
        self.assertEqual(meta["stage"], "fail-closed")
        self.assertEqual(meta["ask_calls"], 3, "1 shot plus 2 repair rounds")
        self.assertTrue(any("nothing was cached" in e for e in meta["errors"]), meta["errors"])
        self.assertFalse(os.path.exists(out_path))
        self.assertEqual(self.cached_names(), [], "a closed run wrote a file")

    def test_a_malicious_bridge_is_refused_before_it_runs(self):
        for name in ("imports_os", "writes_a_file", "work_at_import", "dunder_escape", "star_import"):
            meta = sy.synthesize(self.mother, self.donor, os.path.join(self.tmp, "st-" + name),
                                 max_repair=0,
                                 ask_fn=lambda m, n=name: answer(fenced(sc.BAD_ADAPTERS[n])))
            self.assertFalse(meta["ok"], name)
            self.assertEqual(meta["refused_stage"], "lint", "%s slipped past the lint" % name)
            self.assertEqual(meta["stage"], "fail-closed")

    def test_a_bridge_that_invents_a_number_is_refused_by_the_dry_run(self):
        for name in ("invented_quant_type", "infinite_numbers"):
            meta = sy.synthesize(self.mother, self.donor, os.path.join(self.tmp, "sb-" + name),
                                 max_repair=0,
                                 ask_fn=lambda m, n=name: answer(fenced(sc.BAD_ADAPTERS[n])))
            self.assertFalse(meta["ok"], name)
            self.assertEqual(meta["refused_stage"], "sandbox", "%s slipped past the dry run" % name)
            self.assertEqual(self.cached_names(), [], "%s was cached anyway" % name)

    def test_an_endpoint_that_gives_nothing_closes_the_run(self):
        meta = sy.synthesize(self.mother, self.donor, self.state, max_repair=1,
                             ask_fn=lambda m: {"ok": False, "text": "", "usage": {}, "error":
                                               "cannot reach http://127.0.0.1:1: refused"})
        self.assertFalse(meta["ok"])
        self.assertEqual(meta["ask_calls"], 2)
        self.assertTrue(any("refused" in e for e in meta["errors"]), meta["errors"])
        self.assertEqual(self.cached_names(), [])

    def test_no_cache_and_no_endpoint_is_a_refusal_not_a_crash(self):
        meta = sy.synthesize(self.mother, self.donor, self.state, base_url="")
        self.assertFalse(meta["ok"])
        self.assertEqual(meta["stage"], "no-endpoint")
        self.assertEqual(self.cached_names(), [])

    def test_a_truncated_answer_is_named_before_the_lint_wastes_a_round(self):
        # the second half of the file: a real module body, cut mid-line, and no signature left in it
        cut = sc.DEMO_ADAPTER[len(sc.DEMO_ADAPTER) // 2:]
        meta = sy.synthesize(self.mother, self.donor, self.state, max_repair=0,
                             ask_fn=lambda m: answer(fenced(cut)))
        self.assertFalse(meta["ok"])
        self.assertIn("cut off", meta["attempt_log"][0]["refused"], meta["attempt_log"][0])
        self.assertEqual(self.cached_names(), [])

    def test_a_cut_at_the_ceiling_is_named_and_the_next_ask_is_wider(self):
        # run/20261226-112525/s7b/synth_on.json: attempts 1 and 3 came back finish=length at 4,096 token(s)
        # and were graded "syntax error at line 1"; the same mother wrote the whole bridge in 4,261
        # completion token(s) once she was given 8,192 (s7b/synth_two.json).
        seen, half = [], sc.DEMO_ADAPTER[:len(sc.DEMO_ADAPTER) // 2]

        def spy(messages):
            seen.append(messages)
            if len(seen) == 1:
                return answer("Sure:\n\n```python\n" + half, finish="length")
            return answer(fenced(sc.DEMO_ADAPTER))

        meta = sy.synthesize(self.mother, self.donor, self.state, max_tokens=4096, ask_fn=spy)
        self.assertTrue(meta["ok"], meta.get("errors"))
        self.assertEqual(meta["attempts"], 2)
        self.assertEqual(meta["attempt_log"][0]["grade_stage"], "truncated")
        self.assertIn("finish_reason=length", meta["attempt_log"][0]["refused"], meta["attempt_log"][0])
        self.assertEqual(meta["attempt_log"][0]["lint_errors"], [], "a cut must not reach the lint")
        self.assertEqual(meta["attempt_log"][0]["max_tokens"], 4096)
        self.assertEqual(meta["attempt_log"][1]["max_tokens"], 8192, "the next ask has to be wider")
        self.assertEqual(meta["max_tokens"], 8192)
        self.assertEqual(meta["max_tokens_grown"], 1)
        self.assertEqual(meta["refused_stage"], "", "the attempt that landed was not refused")
        self.assertIn("finish_reason=length", seen[1][-1]["content"], "the mother was not told what broke")
        self.assertEqual(len(self.cached_names()), 1)

    def test_a_ceiling_the_mother_never_fits_closes_the_run_and_writes_nothing(self):
        out_path = os.path.join(self.tmp, "bridge.py")
        half = sc.DEMO_ADAPTER[:len(sc.DEMO_ADAPTER) // 2]

        def spy(messages):
            return answer("Sure:\n\n```python\n" + half, finish="length")

        meta = sy.synthesize(self.mother, self.donor, self.state, max_repair=2, max_tokens=4096,
                             ask_fn=spy, adapter_out=out_path)
        self.assertFalse(meta["ok"])
        self.assertEqual(meta["stage"], "fail-closed")
        self.assertEqual(meta["ask_calls"], 3, "1 shot plus 2 repair rounds")
        self.assertEqual([e["grade_stage"] for e in meta["attempt_log"]], ["truncated"] * 3)
        self.assertTrue(any("finish_reason=length" in e for e in meta["errors"]), meta["errors"])
        self.assertEqual(meta["max_tokens"], 16384, "4,096 -> 8,192 -> 16,384 inside the ceiling")
        self.assertEqual(self.cached_names(), [])
        self.assertFalse(os.path.exists(out_path))

    def test_the_meta_record_is_written_even_when_the_run_closes(self):
        meta_path = os.path.join(self.tmp, "meta.json")
        sy.synthesize(self.mother, self.donor, self.state, max_repair=0,
                      ask_fn=lambda m: answer(fenced(sc.BAD_ADAPTERS["unsigned"])), meta_out=meta_path)
        self.assertTrue(os.path.isfile(meta_path))
        with open(meta_path, encoding="utf-8") as fh:
            doc = json.load(fh)
        self.assertEqual(doc["ok"], False)
        self.assertEqual(doc["mother_fingerprint"], self.mfp)
        self.assertEqual(doc["protocol"]["scaffold_tag"], sc.scaffold_version_tag())


class ServedIdentity(PairFixture):
    """The loop against a server that answers only to its own id -- the strata shape, no model named.

    run/20261226-031043 lost three asks to `model_not_found` because the request carried a hint's display
    name. The server here refuses exactly that (404, param `model`, code `model_not_found`) and names its
    loaded id on GET /v1/models, which is what the harness has to read instead."""

    LOADED = "size-of-this-deployment"
    OTHER = "a-row-still-loading"
    OUTPUT_LIMIT = 262136

    class Handler(BaseHTTPRequestHandler):
        seen = []
        gets = []
        reply_text = ""
        models_endpoint = True
        status_endpoint = False
        strict_models = True

        def _reply(self, doc, code=200):
            body = json.dumps(doc).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            ServedIdentity.Handler.gets.append(self.path)
            if self.path in ("/v1/models", "/models"):
                if not ServedIdentity.Handler.models_endpoint:
                    self._reply({"error": {"message": "no such endpoint", "type": "not_found"}}, 404)
                    return
                rows = [{"id": ServedIdentity.LOADED, "object": "model", "owned_by": "strata",
                         "status": {"value": "loaded"},
                         "limit": {"context": 262144, "output": ServedIdentity.OUTPUT_LIMIT}},
                        {"id": ServedIdentity.OTHER, "object": "model", "owned_by": "strata",
                         "status": {"value": "loading"}}]
                self._reply({"object": "list", "data": rows})
                return
            if self.path in ("/v1/status", "/status"):
                if not ServedIdentity.Handler.status_endpoint:
                    self._reply({"error": {"message": "no such endpoint", "type": "not_found"}}, 404)
                    return
                self._reply({"service": "strata", "model": ServedIdentity.LOADED, "loaded": True})
                return
            self._reply({"error": {"message": "no such endpoint", "type": "not_found"}}, 404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            ServedIdentity.Handler.seen.append(req)
            if ServedIdentity.Handler.strict_models and str(req.get("model") or "") != ServedIdentity.LOADED:
                self._reply({"error": {
                    "message": "The model '%s' is not loaded; currently serving '%s'"
                               % (req.get("model"), ServedIdentity.LOADED),
                    "type": "invalid_request_error", "param": "model", "code": "model_not_found"}}, 404)
                return
            self._reply({
                "id": "mock", "object": "chat.completion", "model": ServedIdentity.LOADED,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": self.reply_text}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 22, "total_tokens": 33}})

        def log_message(self, *args):
            pass

    def setUp(self):
        PairFixture.setUp(self)
        Handler = ServedIdentity.Handler
        Handler.seen, Handler.gets = [], []
        Handler.reply_text = fenced(sc.DEMO_ADAPTER)
        Handler.models_endpoint, Handler.status_endpoint, Handler.strict_models = True, False, True
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        PairFixture.tearDown(self)

    def test_a_display_name_is_replaced_by_the_id_the_endpoint_answers_to(self):
        meta = sy.synthesize(self.mother, self.donor, self.state, base_url=self.base,
                             model="Portrait Of Some Deployment", max_repair=2,
                             adapter_out=os.path.join(self.tmp, "b.py"),
                             meta_out=os.path.join(self.tmp, "meta.json"))
        self.assertTrue(meta["ok"], meta.get("errors"))
        self.assertEqual(meta["ask_calls"], 1, "a wrong id burned repair rounds")
        self.assertEqual(meta["model"], self.LOADED)
        self.assertEqual(meta["model_source"], "discovered")
        self.assertEqual(meta["model_requested"], "Portrait Of Some Deployment")
        self.assertEqual([r["model"] for r in self.Handler.seen], [self.LOADED])
        self.assertEqual(len([p for p in self.Handler.gets if p.endswith("/models")]), 1,
                         "identity is read once, not once per attempt")

    def test_an_id_the_endpoint_is_serving_stays_as_requested(self):
        meta = sy.synthesize(self.mother, self.donor, self.state, base_url=self.base, model=self.LOADED)
        self.assertTrue(meta["ok"], meta.get("errors"))
        self.assertEqual(meta["model_source"], "requested (served)")
        self.assertEqual([r["model"] for r in self.Handler.seen], [self.LOADED])

    def test_the_loaded_row_wins_when_several_are_listed(self):
        found = sy.discover_model(self.base)
        self.assertTrue(found["ok"])
        self.assertEqual(found["model"], self.LOADED)
        self.assertEqual(found["source"], "models")
        self.assertEqual(found["output_limit"], self.OUTPUT_LIMIT)

    def test_the_status_shape_answers_when_models_names_nothing(self):
        self.Handler.models_endpoint = False
        self.Handler.status_endpoint = True
        meta = sy.synthesize(self.mother, self.donor, self.state, base_url=self.base, model="")
        self.assertTrue(meta["ok"], meta.get("errors"))
        self.assertEqual(meta["model_source"], "discovered")
        self.assertEqual(meta["model"], self.LOADED)
        self.assertEqual([r["model"] for r in self.Handler.seen], [self.LOADED])

    def test_an_endpoint_with_no_identity_left_the_requested_id_alone(self):
        """A plain endpoint that names nothing and accepts anything is still asked exactly as told."""
        self.Handler.models_endpoint, self.Handler.strict_models = False, False
        meta = sy.synthesize(self.mother, self.donor, self.state, base_url=self.base, model="preferred-id")
        self.assertTrue(meta["ok"], meta.get("errors"))
        self.assertEqual(meta["model_source"], "requested (discovery found nothing)")
        self.assertIn("/v1/models", meta.get("discovery_error", ""))
        self.assertEqual({r["model"] for r in self.Handler.seen}, {"preferred-id"})

    def test_discovery_can_be_switched_off(self):
        meta = sy.synthesize(self.mother, self.donor, self.state, base_url=self.base,
                             model="Portrait Of Some Deployment", discover=False, max_repair=2)
        self.assertFalse(meta["ok"])
        self.assertIn("model_not_found", json.dumps(meta))
        self.assertEqual({r["model"] for r in self.Handler.seen}, {"Portrait Of Some Deployment"})
        self.assertEqual(meta["ask_calls"], 3, "a switched-off discovery still spends every round on the same id")

    def test_the_request_leaves_the_mother_room_to_answer(self):
        meta = sy.synthesize(self.mother, self.donor, self.state, base_url=self.base, model=self.LOADED,
                             max_tokens=4096)
        self.assertTrue(meta["ok"], meta.get("errors"))
        sent = self.Handler.seen[-1]
        self.assertGreater(sent["reasoning_budget_tokens"], 0)
        self.assertLess(sent["reasoning_budget_tokens"], sent["max_tokens"])
        self.assertEqual(meta["thinking_budget_tokens"], sent["reasoning_budget_tokens"])

    def test_a_named_thinking_budget_goes_through_as_it_was(self):
        sy.ask(self.base, self.LOADED, [{"role": "user", "content": "hi"}], max_tokens=512,
               reasoning_budget=37)
        self.assertEqual(self.Handler.seen[-1]["reasoning_budget_tokens"], 37)
        sy.ask(self.base, self.LOADED, [{"role": "user", "content": "hi"}], max_tokens=512, reasoning_budget=0)
        self.assertEqual(self.Handler.seen[-1]["reasoning_budget_tokens"], 0)
        sy.ask(self.base, self.LOADED, [{"role": "user", "content": "hi"}], max_tokens=512)
        self.assertNotIn("reasoning_budget_tokens", self.Handler.seen[-1])

    def test_max_tokens_is_clamped_to_the_room_the_endpoint_reports(self):
        meta = sy.synthesize(self.mother, self.donor, self.state, base_url=self.base, model=self.LOADED,
                             max_tokens=self.OUTPUT_LIMIT + 4096)
        self.assertTrue(meta["ok"], meta.get("errors"))
        self.assertEqual(self.Handler.seen[-1]["max_tokens"], self.OUTPUT_LIMIT)
        self.assertTrue(meta.get("max_tokens_clamped"))
        self.assertEqual(meta["output_limit"], self.OUTPUT_LIMIT)

    def test_a_thinking_budget_is_a_quarter_of_the_room_between_bounds(self):
        self.assertEqual(sy.thinking_budget_for(4096), 1024)
        self.assertEqual(sy.thinking_budget_for(256), 128)
        self.assertEqual(sy.thinking_budget_for(1024), 256)
        self.assertEqual(sy.thinking_budget_for(4096, 0), 0)
        self.assertEqual(sy.thinking_budget_for(4096, 300), 300)

    def test_the_identity_urls_follow_the_same_base_as_the_chat_url(self):
        for base in ("http://h:1", "http://h:1/", "http://h:1/v1", "http://h:1/v1/chat/completions"):
            self.assertEqual(sy.chat_url(base), "http://h:1/v1/chat/completions")
            self.assertEqual(sy.models_url(base), "http://h:1/v1/models")
            self.assertEqual(sy.status_url(base), "http://h:1/v1/status")
        self.assertEqual(sy.models_url(""), "")
        self.assertEqual(sy.status_url(""), "")


class MockEndpoint(PairFixture):
    """A stdlib server in the OpenAI shape: the real `ask`, with nobody at home."""

    class Handler(BaseHTTPRequestHandler):
        seen = {}
        reply_text = ""
        status = 200

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            MockEndpoint.Handler.seen = json.loads(self.rfile.read(length).decode("utf-8"))
            body = json.dumps({
                "id": "mock", "object": "chat.completion", "model": self.seen.get("model"),
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": self.reply_text}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 22, "total_tokens": 33},
            }).encode("utf-8")
            self.send_response(self.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    def setUp(self):
        PairFixture.setUp(self)
        self.Handler.seen = {}
        self.Handler.reply_text = fenced(sc.DEMO_ADAPTER)
        self.Handler.status = 200
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self.Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        PairFixture.tearDown(self)

    def test_the_http_shape_round_trips(self):
        got = sy.ask(self.base, "stage-mother", [{"role": "user", "content": "hi"}])
        self.assertTrue(got["ok"], got.get("error"))
        self.assertEqual(got["text"], fenced(sc.DEMO_ADAPTER))
        self.assertEqual(self.Handler.seen["model"], "stage-mother")
        self.assertEqual(self.Handler.seen["temperature"], 0.0)
        self.assertEqual(self.Handler.seen["messages"][0]["content"], "hi")

    def test_a_http_refusal_is_an_error_not_a_stack(self):
        self.Handler.status = 503
        got = sy.ask(self.base, "stage-mother", [{"role": "user", "content": "hi"}])
        self.assertFalse(got["ok"])
        self.assertIn("HTTP 503", got["error"])

    def test_an_unreachable_port_is_named_by_url(self):
        got = sy.ask("http://127.0.0.1:1", "x", [{"role": "user", "content": "hi"}], timeout=2)
        self.assertFalse(got["ok"])
        self.assertIn("127.0.0.1:1", got["error"])

    def test_the_loop_over_http_lands_a_cached_bridge(self):
        meta = sy.synthesize(self.mother, self.donor, self.state, base_url=self.base,
                             model="stage-mother", adapter_out=os.path.join(self.tmp, "b.py"))
        self.assertTrue(meta["ok"], meta.get("errors"))
        self.assertEqual(meta["attempts"], 1)
        sent = json.dumps(self.Handler.seen)
        self.assertIn(self.mfp, sent)
        self.assertIn(self.dfp, sent)
        for name in sc.REQUIRED_HOOKS:
            self.assertIn(name, sent)
        again = sy.synthesize(self.mother, self.donor, self.state, base_url="http://127.0.0.1:1")
        self.assertTrue(again["cache_hit"], "a cached pair reached the network again")


if __name__ == "__main__":
    unittest.main()
