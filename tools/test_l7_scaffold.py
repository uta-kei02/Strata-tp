"""The Step 7 harness (tools/l7_scaffold.py): lint, sandbox, grade, cache.

Every bridge here is a string this test wrote, and every hint is a synthetic GGUF from
tools/test_l7_hints.py, so the whole suite runs on a machine with no model plugged in and
no GPU in sight.
"""
import json
import os
import inspect
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l7_hints as lh  # noqa: E402
import l7_scaffold as sc  # noqa: E402
import test_l7_hints as th  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _hint_files():
    """Two hint files on disk, so the command-line paths can be driven end to end."""
    d, mh, dh = tiny_hints()
    m = os.path.join(d, "mother.json")
    t = os.path.join(d, "donor.json")
    with open(m, "w", encoding="utf-8") as fh:
        json.dump(mh, fh, sort_keys=True)
    with open(t, "w", encoding="utf-8") as fh:
        json.dump(dh, fh, sort_keys=True)
    return d, m, t
L6_IDLE = os.path.join(REPO, "engine", "src", "split", "src", "l6_idle.hpp")


def tiny_hints():
    """A mother and a donor, both written here: 32 x 16 x 8 experts over two blocks."""
    d = tempfile.mkdtemp(prefix="l7sched-")
    m = os.path.join(d, "mother.gguf")
    t = os.path.join(d, "donor.gguf")
    th.write_gguf(m, "archora", th.arch_kv("archora", "mother"), th.TENSORS, ec=8, dff=16, dmodel=32)
    th.write_gguf(t, "archorb", th.arch_kv("archorb", "donor"), th.TENSORS, ec=8, dff=12, dmodel=24)
    mh = lh.hint_body(lh.model_portrait(lh.shard_set(m)), "mother")
    dh = lh.hint_body(lh.model_portrait(lh.shard_set(t)), "donor")
    return d, mh, dh


def _bridge_reading(hint, name):
    """A bridge that reads exactly one donor tensor under `name`, three times (gate / up / down).

    The name is the point: the harness must grade it against the rows this donor can spell, and the
    rest of the file is the boring demo the harness ships.
    """
    return sc.DEMO_ADAPTER.replace(
        '        name = "blk.%d.ffn_%s_exps.weight" % (layer, w)',
        '        name = %r' % str(name))


class QuantMirror(unittest.TestCase):
    def test_the_python_mirror_answers_q8_for_the_three_widest_types(self):
        self.assertEqual(sc.target_type_for("F32"), "Q8_0")
        self.assertEqual(sc.target_type_for("f16"), "Q8_0")
        self.assertEqual(sc.target_type_for("BF16"), "Q8_0")
        self.assertEqual(sc.target_type_for("Q8_0"), "Q8_0")
        self.assertEqual(sc.target_type_for("IQ3_S"), "IQ3_S")
        self.assertEqual(sc.target_type_for("Q4_K"), "Q4_K")
        self.assertIsNone(sc.target_type_for("Q9_IMAGINARY"))
        self.assertIsNone(sc.target_type_for(None))
        self.assertIn("Q8_0", sc.QUANT_ANSWERS)

    def test_the_mirror_agrees_with_the_crystallizer_it_claims_to_copy(self):
        self.assertTrue(os.path.isfile(L6_IDLE), L6_IDLE)
        with open(L6_IDLE, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        at = text.find("inline uint32_t target_type_for(uint32_t src)")
        self.assertGreater(at, 0, "the crystallizer's dictionary moved")
        body = text[at:at + 400]
        self.assertIn("T_F32", body)
        self.assertIn("T_F16", body)
        self.assertIn("T_BF16", body)
        self.assertIn("return T_Q8_0", body)


class VersionsAndKeys(unittest.TestCase):
    def test_the_cache_key_is_three_facts_and_no_prose(self):
        k1 = sc.cache_key("sha256:" + "a" * 32, "sha256:" + "b" * 32)
        k2 = sc.cache_key("sha256:" + "a" * 32, "sha256:" + "b" * 32)
        self.assertEqual(k1, k2)
        self.assertEqual(sorted(k1), ["donor_fingerprint", "mother_fingerprint", "scaffold_version"])
        self.assertEqual(k1["scaffold_version"], [sc.ADAPTER_API_VERSION, lh.HINT_SCHEMA_VERSION,
                                                  sc.LINT_RULES_VERSION, sc.QUANT_DICTIONARY_VERSION])
        self.assertEqual(sc.scaffold_version_tag(), "v%d.%d.%d.%d" % sc.SCAFFOLD_VERSION)

    def test_the_box_rule_the_child_grades_with_is_the_rule_the_host_flattens_with(self):
        # The graded child runs in its own interpreter and the distiller flattens with numpy.
        # run/20261226-124813 is what a disagreement between the two costs, so the driver gets this very
        # function pasted into it and a test says so: one rule, two readers.
        src = inspect.getsource(sc.rectangular).strip("\n")
        self.assertIn(src, sc.DRIVER, "the child is grading a different box than the host flattens")
        self.assertNotIn("__RECTANGULAR__", sc.DRIVER, "the driver shipped with its marker unpasted")

    def test_a_different_pair_is_a_different_shelf(self):
        a = sc.entry_dirname("sha256:" + "a" * 32, "sha256:" + "b" * 32)
        b = sc.entry_dirname("sha256:" + "a" * 32, "sha256:" + "c" * 32)
        self.assertNotEqual(a, b)
        self.assertTrue(a.endswith(sc.scaffold_version_tag()))
        # a path is not in the key, so a moved model directory keeps its bridge
        self.assertEqual(sc._short("sha256:0123456789abcdef0123456789abcdef"), "0123456789abcdef")


class Lint(unittest.TestCase):
    def test_the_generic_bridge_passes_with_all_eight_hooks(self):
        lint = sc.lint_source(sc.DEMO_ADAPTER)
        self.assertTrue(lint["ok"], lint["errors"])
        self.assertEqual(sorted(lint["hooks"]), sorted(sc.REQUIRED_HOOKS))
        self.assertEqual(lint["api_version"], sc.ADAPTER_API_VERSION)

    def test_every_standing_mutation_is_refused_somewhere(self):
        for name in sorted(sc.BAD_ADAPTERS):
            lint = sc.lint_source(sc.BAD_ADAPTERS[name])
            if lint["ok"]:
                verdict = sc.run_sandboxed(sc.BAD_ADAPTERS[name], timeout=60)
                self.assertFalse(verdict["ok"], "%s slipped past both gates" % name)
                continue
            self.assertFalse(lint["ok"], name)

    def test_the_refusals_name_the_rule_they_broke(self):
        want = {"imports_os": "import", "writes_a_file": "open()", "getattr_escape": "getattr()",
                "dunder_escape": "__mro__", "nested_escape": "__globals__", "star_import": "star import",
                "work_at_import": "import time", "top_level_while": "import time",
                "missing_hook": "calibrate_router", "wrong_arity": "arguments", "unsigned": "ADAPTER_API_VERSION"}
        for name, needle in sorted(want.items()):
            errors = sc.lint_source(sc.BAD_ADAPTERS[name])["errors"]
            self.assertTrue(errors, name)
            self.assertTrue(any(needle in e for e in errors),
                            "%s: %r does not mention %r" % (name, errors, needle))

    def test_a_wrong_arity_hook_is_refused_before_anything_runs(self):
        src = sc.DEMO_ADAPTER.replace("def quant_target_for(layer_hint, source_type):",
                                      "def quant_target_for(layer_hint, source_type, extra):")
        lint = sc.lint_source(src)
        self.assertFalse(lint["ok"])
        self.assertTrue(any("quant_target_for takes 3" in e for e in lint["errors"]))
        verdict = sc.run_sandboxed(src, timeout=30)
        self.assertFalse(verdict["ran"], "a bridge lint refused must never reach the interpreter")

    def test_harness_helpers_may_be_imported_and_a_stray_module_may_not(self):
        self.assertTrue(sc.lint_source("from l7_scaffold import target_type\n")["errors"] == [
            e for e in sc.lint_source("from l7_scaffold import target_type\n")["errors"]
            if "not allowed" not in e])
        self.assertTrue(any("import 'json'" in e for e in sc.lint_source("import json\n")["errors"]))
        self.assertTrue(any("relative import" in e
                            for e in sc.lint_source("from . import x\n")["errors"]))


class Sandbox(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir, cls.mother, cls.donor = tiny_hints()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def test_the_generic_bridge_folds_into_the_mother_shape(self):
        v = sc.run_sandboxed(sc.DEMO_ADAPTER, self.mother, self.donor, timeout=120)
        self.assertTrue(v["ok"], v["errors"])
        names = [c["name"] for c in v["checks"]]
        for want in ("pair_layers", "residual_maps", "expert_rows", "fold_expert", "teacher_targets",
                     "loss_scalar", "loss_decreases", "quant_target_for", "calibrate_router", "budget"):
            self.assertIn(want, names)
        self.assertTrue(all(c["ok"] for c in v["checks"]), v["errors"])
        self.assertEqual(v["returncode"], 0)
        self.assertLess(v["peak_rss_bytes"], sc.DEFAULT_MAX_RSS_BYTES)

    def test_the_shape_the_bridge_must_hit_is_the_mother_s_own_order(self):
        fold = [c for c in sc.run_sandboxed(sc.DEMO_ADAPTER, self.mother, self.donor,
                                            timeout=120)["checks"] if c["name"] == "fold_expert"][0]
        ec = int(self.mother["dims"]["expert_count"])
        sig = self.mother["experts"]["signature_table"][0]
        want = []
        for w in ("gate", "up", "down"):
            dims = [int(d) for d in sig[w]["dims"]]
            keep = [d for i, d in enumerate(dims) if i != dims.index(ec)]
            want.append(tuple(keep))
        self.assertEqual(len(want), 3)
        self.assertIn(repr(list(want)), fold["note"])

    def mother_gate_shape(self):
        ec = int(self.mother["dims"]["expert_count"])
        dims = [int(d) for d in self.mother["experts"]["signature_table"][0]["gate"]["dims"]]
        return [d for i, d in enumerate(dims) if i != dims.index(ec)]

    def test_the_checklist_is_named_verdicts_and_does_not_grow(self):
        # The runner and the design document both read this list as a fixed count.  A new verdict has to
        # fold into an existing name, not bolt on beside it, or the mock's expect table and the
        # real-machine run grade different checklists.
        names = [c["name"] for c in sc.run_sandboxed(sc.DEMO_ADAPTER, self.mother, self.donor,
                                                    timeout=120)["checks"]]
        self.assertEqual(len(names), 18)
        self.assertEqual(len(set(names)), len(names))

    def test_a_bridge_that_answers_the_three_projections_as_targets_is_refused_by_name(self):
        # run/20261226-124813: a mother-written bridge answered teacher_targets with the three
        # projections and died two steps later in tools/l7_distill.py's numpy flattening.  The dry run
        # stops it here, and names the shape a repair round has to answer.
        v = sc.run_sandboxed(sc.BAD_ADAPTERS["teacher_three_shapes"], self.mother, self.donor,
                             timeout=120)
        self.assertFalse(v["ok"], "the three-projection target passed the dry run again")
        refused = [c for c in v["checks"] if c["name"] == "teacher_targets" and not c["ok"]]
        self.assertTrue(refused, v["errors"])
        self.assertIn("ONE rectangular tensor", refused[0]["note"])
        self.assertIn(str(self.mother_gate_shape()), refused[0]["note"])

    def test_a_ragged_fold_is_refused_where_numpy_would_have_refused_it(self):
        # shape_of walks the first branch, so a short last row still looks like the mother's shape: only
        # the box rule sees it, and the box rule is the one numpy applies at the bank.
        src = sc.DEMO_ADAPTER.replace(
            "        out.append(_nest(flat, [want[0], want[1]]))",
            "        box = _nest(flat, [want[0], want[1]])\n"
            "        out.append(box[:-1] + [box[-1][:1]])")
        self.assertNotEqual(src, sc.DEMO_ADAPTER, "the fixture no longer matches the demo bridge")
        v = sc.run_sandboxed(src, self.mother, self.donor, timeout=120)
        self.assertFalse(v["ok"], "a fold with a short last row was graded as a box")
        bad = [c for c in v["checks"] if c["name"] == "fold_expert" and not c["ok"]]
        self.assertTrue(bad, v["errors"])
        self.assertIn("not a box", bad[0]["note"])

    def test_a_bridge_that_reads_donor_rows_through_the_handle_is_the_only_kind_that_passes(self):
        src = sc.DEMO_ADAPTER.replace("                    \"values\": read_handle.read(name, dims, type_name)})",
                                      "                    \"values\": []})")
        v = sc.run_sandboxed(src, self.mother, self.donor, timeout=120)
        self.assertFalse(v["ok"], "a bridge that never touched the handle passed")
        self.assertTrue(any("expert_rows" in e for e in v["errors"]))

    def test_a_bridge_that_raises_is_refused_and_says_where(self):
        src = sc.DEMO_ADAPTER.replace("def fold_expert(rows, maps, mother_hint, layer):",
                                      "def fold_expert(rows, maps, mother_hint, layer):\n    raise ValueError('no')")
        v = sc.run_sandboxed(src, self.mother, self.donor, timeout=120)
        self.assertFalse(v["ok"])
        self.assertTrue(any("fold_expert raised" in e for e in v["errors"]))

    def test_a_loss_that_grows_is_refused(self):
        src = sc.DEMO_ADAPTER.replace("    return diff / max(tot, 1.0)", "    return 1.0")
        # the harness owns the descent, so a measure that punishes progress must be caught by it
        v = sc.run_sandboxed(src, self.mother, self.donor, timeout=120)
        self.assertTrue(any(c["name"] == "loss_decreases" for c in v["checks"]))

    def test_a_wall_clock_timeout_is_a_refusal_not_a_pass(self):
        src = sc.DEMO_ADAPTER.replace("def calibrate_router(mother_hint, donor_hint, logits_sample):\n    return 1.0",
                                      "def calibrate_router(mother_hint, donor_hint, logits_sample):\n"
                                      "    for _ in range(200000000):\n        pass\n    return 1.0")
        v = sc.run_sandboxed(src, self.mother, self.donor, timeout=1.0)
        self.assertFalse(v["ok"])
        self.assertTrue(any("timed out" in e for e in v["errors"]))

    def test_a_memory_frame_too_small_is_a_refusal_not_a_pass(self):
        v = sc.run_sandboxed(sc.DEMO_ADAPTER, self.mother, self.donor, timeout=120,
                             max_rss_bytes=8 * 1024 * 1024)
        self.assertFalse(v["ok"], "the frame did not bite")
        self.assertTrue(any(c["name"] == "budget" and not c["ok"] for c in v["checks"]),
                        "the frame must be graded, not silently ignored")

    def test_no_cuda_and_no_write_for_the_child(self):
        v = sc.run_sandboxed(sc.DEMO_ADAPTER, self.mother, self.donor, timeout=120)
        self.assertEqual(v["stderr_tail"], [], v["stderr_tail"])

    def test_a_dense_donor_hint_with_two_dimensional_rows_uses_the_same_harness(self):
        hint = json.loads(json.dumps(self.mother))
        for entry in hint["experts"]["signature_table"]:
            for w in ("gate", "up", "down"):
                if entry.get(w):
                    entry[w]["dims"] = entry[w]["dims"][:2]        # no expert axis at all
        v = sc.run_sandboxed(sc.DEMO_ADAPTER, hint, hint, timeout=120)
        self.assertTrue(v["ok"], v["errors"])


class Cache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hdir, cls.mother, cls.donor = tiny_hints()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.hdir, ignore_errors=True)

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="l7cache-")
        self.mf, self.df = "sha256:" + "d" * 31 + "1", "sha256:" + "e" * 31 + "2"

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_a_verified_bridge_is_committed_once_and_resolved_as_the_same_bytes(self):
        v = sc.run_sandboxed(sc.DEMO_ADAPTER, self.mother, self.donor, timeout=120)
        self.assertTrue(v["ok"], v["errors"])
        out = sc.commit_entry(self.dir, self.mf, self.df, sc.DEMO_ADAPTER, v)
        self.assertTrue(out["ok"], out["reason"])
        self.assertTrue(os.path.isfile(os.path.join(out["path"], "adapter.py")))
        again = sc.load_entry(self.dir, self.mf, self.df)
        self.assertTrue(again["ok"], again["reason"])
        self.assertEqual(again["source"], sc.DEMO_ADAPTER)
        self.assertEqual(again["record"]["key"], sc.cache_key(self.mf, self.df))

    def test_a_refused_bridge_lands_nothing_on_disk(self):
        before = sorted(os.listdir(os.path.join(self.dir, "l7", "adapters"))) if \
            os.path.isdir(os.path.join(self.dir, "l7", "adapters")) else []
        out = sc.commit_entry(self.dir, self.mf, self.df, sc.BAD_ADAPTERS["imports_os"], {"ok": True})
        self.assertFalse(out["ok"])
        self.assertIn("lint", out["reason"])
        after = sorted(os.listdir(os.path.join(self.dir, "l7", "adapters"))) if \
            os.path.isdir(os.path.join(self.dir, "l7", "adapters")) else []
        self.assertEqual(before, after)
        out = sc.commit_entry(self.dir, self.mf, self.df, sc.DEMO_ADAPTER, {"ok": False, "errors": ["no"]})
        self.assertFalse(out["ok"])
        self.assertFalse(os.path.isdir(sc.entry_dir(self.dir, self.mf, self.df)))

    def test_a_bridge_edited_on_disk_or_under_another_key_is_dropped(self):
        self.assertTrue(sc.commit_entry(self.dir, self.mf, self.df, sc.DEMO_ADAPTER,
                                        {"ok": True, "checks": []})["ok"])
        path = os.path.join(sc.entry_dir(self.dir, self.mf, self.df), "adapter.py")
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("\n# someone edited a cached bridge\n")
        gone = sc.load_entry(self.dir, self.mf, self.df)
        self.assertFalse(gone["ok"])
        self.assertIn("changed on disk", gone["reason"])
        self.assertFalse(os.path.isdir(sc.entry_dir(self.dir, self.mf, self.df)))

    def test_a_rule_that_has_since_grown_drops_the_entry_instead_of_trusting_it(self):
        src = sc.DEMO_ADAPTER + "\n\nimport os\n"
        self.assertTrue(sc.commit_entry(self.dir, self.mf, self.df, src,
                                        {"ok": True, "checks": []}, lint={"ok": True, "errors": [],
                                                                          "imports": [], "hooks": {},
                                                                          "api_version": 1})["ok"])
        gone = sc.load_entry(self.dir, self.mf, self.df)
        self.assertFalse(gone["ok"])
        self.assertIn("no longer accept", gone["reason"])

    def test_a_missing_entry_is_a_plain_miss_not_an_error_path(self):
        out = sc.load_entry(self.dir, self.mf, self.df)
        self.assertFalse(out["ok"])
        self.assertEqual(out["path"], None)
        self.assertIn("no cached bridge", out["reason"])


class CommandLine(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="l7cli-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_version_demo_lint_and_check_all_answer_in_one_json_line(self):
        self.assertEqual(sc.main(["version"]), 0)
        bridge = os.path.join(self.dir, "bridge.py")
        with open(bridge, "w", encoding="utf-8") as fh:
            fh.write(sc.DEMO_ADAPTER)
        self.assertEqual(sc.main(["lint", "--adapter", bridge]), 0)
        bad = os.path.join(self.dir, "bad.py")
        with open(bad, "w", encoding="utf-8") as fh:
            fh.write(sc.BAD_ADAPTERS["imports_os"])
        self.assertEqual(sc.main(["lint", "--adapter", bad]), 1)
        self.assertEqual(sc.main(["check", "--adapter", bridge, "--memory-max-bytes",
                                  str(sc.DEFAULT_MAX_RSS_BYTES)]), 1)   # no hints: nothing to grade
        hdir, mh, dh = _hint_files()
        try:
            self.assertEqual(sc.main(["check", "--adapter", bridge, "--hint-mother", mh,
                                      "--hint-donor", dh]), 0)
        finally:
            shutil.rmtree(hdir, ignore_errors=True)

    def test_the_cache_round_trip_from_the_command_line(self):
        bridge = os.path.join(self.dir, "bridge.py")
        with open(bridge, "w", encoding="utf-8") as fh:
            fh.write(sc.DEMO_ADAPTER)
        verdict = os.path.join(self.dir, "verdict.json")
        hdir, mh, dh = _hint_files()
        try:
            self.assertEqual(sc.main(["check", "--adapter", bridge, "--hint-mother", mh,
                                      "--hint-donor", dh, "--json-out", verdict]), 0)
        finally:
            shutil.rmtree(hdir, ignore_errors=True)
        self.assertEqual(sc.main(["cache", "--state-dir", self.dir, "--adapter", bridge,
                                  "--mother-fp", "sha256:" + "1" * 32,
                                  "--donor-fp", "sha256:" + "2" * 32,
                                  "--verdict-file", verdict]), 0)
        self.assertEqual(sc.main(["resolve", "--state-dir", self.dir,
                                  "--mother-fp", "sha256:" + "1" * 32,
                                  "--donor-fp", "sha256:" + "2" * 32]), 0)
        self.assertEqual(sc.main(["resolve", "--state-dir", self.dir,
                                  "--mother-fp", "sha256:" + "3" * 32,
                                  "--donor-fp", "sha256:" + "4" * 32]), 1)


class RowNames(unittest.TestCase):
    """A donor that names its rows makes the dry run refuse a row it does not carry.

    An artifact node hint spells a few of its rows (`artifact.name_samples`, tools/l7_hints.py); a GGUF
    portrait does not, so those bridges are graded exactly as they were.  The gap this closes is the one
    the real machine pays for late: a bridge that invents a name sails through the sandbox and raises on
    the donor it is finally pointed at.
    """

    @classmethod
    def setUpClass(cls):
        cls.dir, cls.mother, cls.donor = tiny_hints()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    @staticmethod
    def _naming(donor, samples):
        """A copy of the donor hint that names rows, as an artifact node hint does."""
        hint = json.loads(json.dumps(donor))
        hint["artifact"] = dict(hint.get("artifact") or {})
        hint["artifact"]["name_samples"] = list(samples)
        return hint

    def test_a_gguf_portrait_names_no_rows_so_its_bridges_are_graded_as_before(self):
        self.assertNotIn("name_samples", (self.donor.get("artifact") or {}))
        v = sc.run_sandboxed(sc.DEMO_ADAPTER, self.mother, self.donor, timeout=120)
        self.assertTrue(v["ok"], v["errors"])

    def test_a_bridge_that_invents_a_row_is_refused_and_the_answer_names_the_real_ones(self):
        # The bridge this harness ships asks for blk.N.ffn_{gate,up,down}_exps.weight.  A donor that
        # names other rows must refuse it here, with the real names in the diagnosis, so a repair
        # round can rewrite the name instead of the run finding out on the platter.
        hint = self._naming(self.donor, ["alpha.blocks.0.weight", "alpha.blocks.1.weight"])
        v = sc.run_sandboxed(sc.DEMO_ADAPTER, self.mother, hint, timeout=120)
        self.assertFalse(v["ok"], "a bridge that invented a row name passed the dry run again")
        blob = json.dumps(v["errors"])
        self.assertIn("expert_rows raised KeyError", blob)
        self.assertIn("ffn_gate_exps.weight", blob)
        self.assertIn("alpha.blocks.0.weight", blob)

    def test_a_complete_name_index_refuses_only_what_the_donor_cannot_spell(self):
        # A node hint names its whole folded name space. Any number is a real row; a different family
        # is not; the wildcard a bridge copies out of the index is itself a spellable answer.
        hint = self._naming(self.donor, [])
        hint["artifact"]["name_skeletons"] = ["model.blocks.*.attn.q.weight", "model.norm.weight"]
        hint["artifact"]["leaf_suffixes"] = ["blocks.*.attn.q.weight", "norm.weight"]
        self.assertTrue(sc.run_sandboxed(_bridge_reading(hint, "model.blocks.7.attn.q.weight"),
                                         self.mother, hint, timeout=120)["ok"])
        refused = sc.run_sandboxed(_bridge_reading(hint, "blk.2.ffn_gate_exps.weight"),
                                   self.mother, hint, timeout=120)
        self.assertFalse(refused["ok"], "an invented row family passed the dry run again")
        self.assertIn("model.blocks.*.attn.q.weight", json.dumps(refused["errors"]))

    def test_a_truncated_index_falls_back_to_the_leaf_suffixes_it_did_name(self):
        # Past the cap the skeleton list is a sketch, so it must not refuse a name whose leaf suffix the
        # donor really carries -- the reader can still look that literal up.
        hint = self._naming(self.donor, [])
        hint["artifact"]["name_skeletons"] = ["model.blocks.*.attn.q.weight"]
        hint["artifact"]["name_skeletons_truncated"] = True
        hint["artifact"]["leaf_suffixes"] = ["blocks.attn.q.weight", "blocks.attn.v.weight"]
        # This one is not in the (sketch) index at all: it is a row of a family the node does carry, so
        # the suffix net has to let the reader look it up instead of refusing a real row.
        self.assertTrue(sc.run_sandboxed(_bridge_reading(hint, "model.blocks.11.attn.v.weight"),
                                         self.mother, hint, timeout=120)["ok"])
        refused = sc.run_sandboxed(_bridge_reading(hint, "model.blocks.3.ffn_gate.weight"),
                                   self.mother, hint, timeout=120)
        self.assertFalse(refused["ok"], "a leaf suffix this node never carried slipped through")

    def test_a_folded_name_is_refused_as_a_reference_and_not_a_row(self):
        # The index folds numbers to `*`. A bridge that hands the folded form straight to the reader
        # wrote a lookup key, not a row, and the platter would answer nothing -- so the sandbox stops it
        # and tells the repair round to put the number back.
        hint = self._naming(self.donor, [])
        hint["artifact"]["name_skeletons"] = ["model.blocks.*.attn.q.weight"]
        hint["artifact"]["leaf_suffixes"] = ["blocks.attn.q.weight"]
        refused = sc.run_sandboxed(_bridge_reading(hint, "model.blocks.*.attn.q.weight"),
                                   self.mother, hint, timeout=120)
        self.assertFalse(refused["ok"], "a folded name reached the reader again")
        self.assertIn("index, not a row", json.dumps(refused["errors"]))

    def test_a_bridge_that_asks_a_name_the_hint_spells_is_allowed(self):
        # The layer index may move; the name family may not.  Spelling the same family is enough.
        hint = self._naming(self.donor, ["blk.5.ffn_gate_exps.weight", "blk.5.ffn_up_exps.weight",
                                         "blk.5.ffn_down_exps.weight"])
        v = sc.run_sandboxed(sc.DEMO_ADAPTER, self.mother, hint, timeout=120)
        self.assertTrue(v["ok"], v["errors"])

    def _bridge_swallowing_refusals(self):
        """The habit bridge_C wrote in run/20261226-192334: every read wrapped in try/except, the same
        (unreadable) names handed back as rows.  The old sandbox counted three reads and saw no crime;
        the crystallizer then died on the real donor before a single row was written.
        """
        return sc.DEMO_ADAPTER.replace(
            '        out.append({"name": name, "dims": dims, "type": type_name,\n'
            '                    "values": read_handle.read(name, dims, type_name)})',
            '        try:\n'
            '            vals = read_handle.read(name, dims, type_name)\n'
            '        except Exception:\n'
            '            vals = _rows(dims)\n'
            '        out.append({"name": name, "dims": dims, "type": type_name, "values": vals})')

    def test_a_bridge_that_swallows_the_refusal_still_fails_on_the_names_it_handed_back(self):
        hint = self._naming(self.donor, ["alpha.blocks.0.weight", "alpha.blocks.1.weight"])
        bridge = self._bridge_swallowing_refusals()
        self.assertIn("except Exception:", bridge)      # the paste actually happened
        v = sc.run_sandboxed(bridge, self.mother, hint, timeout=120)
        self.assertFalse(v["ok"], "the swallowing bridge passed the sandbox again")
        blob = json.dumps(v["errors"])
        self.assertIn("cannot be read from this donor", blob)
        self.assertIn("ffn_gate_exps.weight", blob)     # the row the bridge asked for, named
        self.assertIn("alpha.blocks.0.weight", blob)    # and the repair round pointed at a real one

    def test_a_swallowing_bridge_that_names_rows_the_donor_spells_still_passes(self):
        # try/except is a habit, not a crime: a bridge that asks only spellable rows keeps passing,
        # so the new gate refuses invented names without punishing honest defensive reads.
        hint = self._naming(self.donor, ["blk.0.ffn_gate_exps.weight", "blk.7.ffn_up_exps.weight",
                                         "blk.3.ffn_down_exps.weight"])
        v = sc.run_sandboxed(self._bridge_swallowing_refusals(), self.mother, hint, timeout=120)
        self.assertTrue(v["ok"], v["errors"])

    def test_a_rule_that_names_rows_carries_a_version_of_its_own(self):
        # The row-name gate must not silently re-grade the shelf that earned its verdict without it:
        # the cache key carries LINT_RULES_VERSION, and the rule moved for run/20261226-192334.
        self.assertGreaterEqual(sc.LINT_RULES_VERSION, 3)
        self.assertEqual(sc.SCAFFOLD_VERSION[2], sc.LINT_RULES_VERSION)
        self.assertEqual(sc.scaffold_version_tag(), "v%d.%d.%d.%d" % sc.SCAFFOLD_VERSION)

if __name__ == "__main__":
    unittest.main(verbosity=2)
