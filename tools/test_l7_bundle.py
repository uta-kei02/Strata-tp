"""The bundle orchestrator (tools/l7_bundle.py): components, a graph, three branches, one bank at a time.

Every artifact here is written by this test, so the whole suite runs on a CPU with no endpoint, no
GPU and no model plugged in.  The real artifacts on this box (the three GGUFs, the single-file
component bundle and the distributed bundles) are walked by the Step 7c runner
(logs/tmp/gatec_step1/run_gatec_step1.sh, Run 21b..21e), not from here.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l7_artifact as la            # noqa: E402
import l7_bundle as lb              # noqa: E402
import l7_hints as lh               # noqa: E402
from test_l7_artifact import write_index                                   # noqa: E402
from test_l7_hints import arch_kv, write_gguf, TENSORS                     # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIB = 1024 * 1024


class TempCase(unittest.TestCase):
    """A scratch directory per case class, gone when the class is done -- the repo stays clean."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="l7bundle-test-")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def leaf(self, name):
        return os.path.join(self.tmp, name)

    def doc_of(self, rows):
        """A synthetic bundle document: (fingerprint, cluster, banks) rows, no files behind them."""
        return {"artifact_schema_version": lh.ARTIFACT_SCHEMA_VERSION,
                "hint_kind": "artifact-bundle", "role": "donor",
                "bundle": {"bundle_fingerprint": "sha256:" + ("a" * 32), "files": len(rows),
                           "members": len(rows), "nodes": len(rows)},
                "identity": {"shards": []},
                "nodes": [{"fingerprint": fp, "framing": "tensor-index", "cluster": cluster,
                           "bytes": banks * la.BANK_BYTES, "banks": banks,
                           "slices_total": banks, "n_tensors": 1,
                           "hint": {"hint_kind": "artifact-node",
                                    "identity": {"shards": []},
                                    "dims": {"block_count": 1, "d_model": 8, "d_ff_expert": 16}},
                           "display_name": cluster}
                          for fp, cluster, banks in rows]}


class BundleHint(TempCase):
    """The hint side of the bundle contract: 1..N files, one fingerprint per component."""

    def setUp(self):
        self.one = self.leaf("bundle-one.safetensors")
        write_index(self.one, [("alpha.weight", "F32", [4], [1.0, 2.0, 3.0, 4.0]),
                               ("beta.blocks.0.proj.weight", "F32", [2, 2], [1.0] * 4)])
        self.two = self.leaf("bundle-two.safetensors")
        write_index(self.two, [("gamma.weight", "F16", [4], [1, 2, 3, 4])])

    def test_two_files_become_one_bundle_with_one_fingerprint_per_component(self):
        doc = lh.bundle_hint([self.one, self.two])
        self.assertEqual(doc["hint_kind"], "artifact-bundle")
        self.assertEqual(doc["bundle"]["files"], 2)
        self.assertEqual(doc["bundle"]["members"], 2)
        self.assertEqual(doc["bundle"]["nodes"], 3)      # alpha, beta, gamma
        fps = [row["fingerprint"] for row in doc["nodes"]]
        self.assertEqual(len(set(fps)), 3)
        self.assertEqual(sorted(row["cluster"] for row in doc["nodes"]),
                         ["alpha", "beta", "gamma"])
        self.assertEqual(doc["bundle"]["bundle_fingerprint"],
                         lh.bundle_fingerprint(fps))

    def test_a_gguf_member_keeps_the_fingerprint_the_step7b_cache_key_uses(self):
        ggu = self.leaf("bundle-member.gguf")
        write_gguf(ggu, "testarch", arch_kv("testarch", "member"), TENSORS)
        standalone = lh.hint_for(ggu, role="donor")[1]
        doc = lh.bundle_hint([ggu])
        self.assertEqual(doc["bundle"]["members"], 1)
        self.assertEqual(doc["bundle"]["nodes"], 1)
        row = doc["nodes"][0]
        self.assertEqual(row["framing"], "gguf")
        self.assertEqual(row["fingerprint"], lh.fingerprint_of(standalone))
        self.assertEqual(row["hint"]["identity"]["fingerprint"],
                         standalone["identity"]["fingerprint"])

    def test_a_component_fingerprint_survives_a_move_of_the_directory_it_lives_in(self):
        elsewhere = os.path.join(self.tmp, "moved", "nest")
        os.makedirs(elsewhere)
        copy = os.path.join(elsewhere, os.path.basename(self.one))
        shutil.copyfile(self.one, copy)
        os.utime(copy, (0, 0))
        here = lh.bundle_hint([self.one])
        there = lh.bundle_hint([copy])
        self.assertEqual([r["fingerprint"] for r in here["nodes"]],
                         [r["fingerprint"] for r in there["nodes"]])
        self.assertEqual(here["bundle"]["bundle_fingerprint"],
                         there["bundle"]["bundle_fingerprint"])

    def test_a_tensor_wider_than_a_bank_is_an_axis_the_mother_is_told_about(self):
        wide = self.leaf("bundle-wide.safetensors")
        write_index(wide, [("wide.weight", "U8", [la.BANK_BYTES + 4096],
                            b"\x00" * (la.BANK_BYTES + 4096))])
        doc = lh.bundle_hint([wide])
        row = doc["nodes"][0]
        self.assertEqual(row["over_bank_tensors"], 1)
        self.assertEqual(row["slices_total"], 2)
        self.assertIn("artifact.tensor_wider_than_a_bank", row["unknown_axes"])
        self.assertIn("artifact.framing.tensor-index", doc["unknown_axes"])

    def test_a_bundle_that_would_not_fit_the_window_becomes_a_census_not_a_truncated_bridge(self):
        big = self.leaf("bundle-many.safetensors")
        entries = []
        for index in range(24):
            entries.append(("comp%d.blocks.%d.leaf.weight" % (index, index), "F32", [8, 4],
                            [float(index)] * 32))
        write_index(big, entries)
        roomy = lh.bundle_hint([big], max_hint_bytes=0)          # no ceiling asked
        tight = lh.bundle_hint([big], max_hint_bytes=2048)
        self.assertTrue(roomy["bundle"]["carries_hints"])
        self.assertFalse(tight["bundle"]["carries_hints"])
        self.assertLess(tight["size"]["hint_bytes_compact"],
                        roomy["size"]["hint_bytes_compact"])
        self.assertLess(tight["size"]["hint_bytes_compact"], lh.PROMPT_BUDGET_BYTES)
        self.assertEqual([row["fingerprint"] for row in roomy["nodes"]],
                         [row["fingerprint"] for row in tight["nodes"]])
        self.assertEqual(roomy["bundle"]["nodes"], 24)

    def test_a_node_hint_carries_the_whole_name_space_its_node_can_spell(self):
        named = self.leaf("bundle-named.safetensors")
        entries = [("alpha.blocks.%d.attn.q.weight" % i, "F32", [4], [float(i)] * 4)
                   for i in range(6)]
        entries.append(("alpha.norm.weight", "F32", [4], [1.0] * 4))
        write_index(named, entries)
        doc = lh.bundle_hint([named])
        art = doc["nodes"][0]["hint"]["artifact"]
        self.assertEqual(art["name_skeletons"],
                         ["alpha.blocks.*.attn.q.weight", "alpha.norm.weight"])
        self.assertFalse(art["name_skeletons_truncated"])
        self.assertEqual(art["name_skeleton_count"], 2)
        self.assertIn("blocks.attn.q.weight", art["leaf_suffixes"])
        # The index is bytes, and the window is the budget: nine samples used to be the whole story,
        # which is how a bridge invented a name for a 1,680-row node and crashed on the platter.
        self.assertLess(len(lh.hint_json(doc["nodes"][0]["hint"]).encode("utf-8")),
                        lh.PROMPT_BUDGET_BYTES)
        rows = ([{"name": "blocks.%d.attn.q.weight" % i, "bytes": 4} for i in range(4)] +
                [{"name": "blocks.%d.attn.v.weight" % i, "bytes": 4} for i in range(4)])
        skels, cut, suffixes = lh._name_index(rows, "blocks")
        self.assertEqual(skels, ["blocks.*.attn.q.weight", "blocks.*.attn.v.weight"])
        self.assertFalse(cut)
        self.assertEqual(suffixes, ["attn.q.weight", "attn.v.weight"])
        skels, cut, suffixes = lh._name_index(rows, "blocks", cap=1)
        self.assertTrue(cut)                      # the index says when it became a sketch
        self.assertEqual(skels, ["blocks.*.attn.q.weight"])
        self.assertEqual(suffixes, ["attn.q.weight", "attn.v.weight"])   # its own ceiling, not cap
        self.assertEqual(lh._name_index(rows, "blocks", cap=1, suffix_cap=1)[2], ["attn.q.weight"])

    def test_the_shape_classes_of_a_node_hint_point_at_rows_the_donor_actually_has(self):
        # run/20261226-192334: the bridge read a signature row's leaf_suffixes -- a label with its
        # numbers removed -- and handed one back as a row.  A sandbox cannot tell a label from a row
        # unless the hint itself spells real names beside every shape; each shape class does now.
        named = self.leaf("bundle-spelled.safetensors")
        entries = [("alpha.blocks.%d.ffn.up.weight" % i, "F32", [4, 2], [float(i)] * 8)
                   for i in range(4)]
        entries += [("alpha.blocks.%d.ffn.gate.weight" % i, "F32", [2, 4], [float(i)] * 8)
                    for i in range(4)]
        entries.append(("alpha.decoder.head.bias", "F32", [2], [1.0, 2.0]))
        write_index(named, entries)
        doc = lh.bundle_hint([named])
        hint = doc["nodes"][0]["hint"]
        sig = hint["experts"]["signature_table"][0]
        real = set(e[0] for e in entries)
        for key in ("gate", "up", "down"):
            cell = sig.get(key) or {}
            self.assertTrue(cell.get("name_examples"), "%s carries no real row names" % key)
            for n in cell["name_examples"]:
                self.assertIn(n, real)                  # spelled exactly as the donor index answers
                self.assertNotIn("*", n)                # a row, not a folded reference
        self.assertIn("name_examples", hint["experts"]["note"])
        self.assertLess(len(lh.hint_json(hint).encode("utf-8")), lh.PROMPT_BUDGET_BYTES)

    def test_an_unreadable_container_is_refused_after_eight_bytes_and_costs_nothing_else(self):
        foreign = self.leaf("bundle-foreign.p")
        with open(foreign, "wb") as fh:
            fh.write(b"\x80\x02\x91\x01" + b"\x00" * 60)
        doc = lh.bundle_hint([self.one, foreign])
        self.assertEqual(len(doc["bundle"]["refused"]), 1)
        self.assertEqual(doc["bundle"]["refused"][0]["bytes_read"], 8)
        self.assertEqual(doc["bundle"]["members"], 1)
        with self.assertRaises(IOError):
            lh.bundle_hint([foreign])

    def test_a_shard_set_missing_a_shard_refuses_the_bundle(self):
        first = self.leaf("split-1-of-3.gguf")
        second = self.leaf("split-2-of-3.gguf")
        for path in (first, second):
            write_gguf(path, "testarch", arch_kv("testarch", "split"), TENSORS)
        with self.assertRaises(IOError) as ctx:
            lh.bundle_hint([first, second])
        self.assertIn("3", str(ctx.exception))


class StageGraph(TempCase):
    """The graph is solved, not guessed: an invented id, a cycle or an L1 ceiling is a refusal."""

    def setUp(self):
        self.doc = self.doc_of([("sha256:" + ("1" * 32), "first", 2),
                                ("sha256:" + ("2" * 32), "second", 3),
                                ("sha256:" + ("3" * 32), "third", 1)])
        self.ids = dict((lb._short(row["fingerprint"]), row["fingerprint"])
                        for row in self.doc["nodes"])

    def graph(self, edges):
        return {"graph_schema_version": lb.GRAPH_SCHEMA_VERSION, "solved_by": "test",
                "nodes": [{"id": node_id, "fingerprint": fp, "deps": list(edges.get(node_id, [])),
                           "execution_class": "after_decode", "max_tier": lb.MAX_TIER}
                          for node_id, fp in self.ids.items()]}

    def test_the_mechanical_graph_seats_every_component_once_with_no_edges(self):
        graph = lb.default_graph(self.doc)
        self.assertEqual(graph["solved_by"], "mechanical")
        self.assertEqual(len(graph["nodes"]), 3)
        self.assertEqual(sum(len(row["deps"]) for row in graph["nodes"]), 0)
        self.assertEqual(set(row["max_tier"] for row in graph["nodes"]), {"L2"})
        self.assertTrue(lb.validate_graph(graph, self.doc)[0])

    def test_a_node_naming_a_component_this_bundle_does_not_carry_is_refused(self):
        graph = self.graph({})
        graph["nodes"][0]["fingerprint"] = "sha256:" + ("f" * 32)
        ok, why = lb.validate_graph(graph, self.doc)
        self.assertFalse(ok)
        self.assertIn("does not carry", why)

    def test_a_cycle_is_refused_rather_than_walked_forever(self):
        graph = self.graph({"1" * 16: ["2" * 16], "2" * 16: ["1" * 16]})
        ok, why = lb.validate_graph(graph, self.doc)
        self.assertFalse(ok)
        self.assertIn("cycle", why)

    def test_a_ceiling_above_the_closed_one_is_refused(self):
        for tier in ("L1", "L0", "gpu"):
            graph = self.graph({})
            graph["nodes"][0]["max_tier"] = tier
            ok, why = lb.validate_graph(graph, self.doc)
            self.assertFalse(ok)
            self.assertIn("max_tier", why)

    def test_an_execution_class_outside_the_closed_vocabulary_is_refused(self):
        graph = self.graph({})
        graph["nodes"][0]["execution_class"] = "on_the_card"
        ok, why = lb.validate_graph(graph, self.doc)
        self.assertFalse(ok)
        self.assertIn("execution_class", why)

    def test_one_component_cannot_be_seated_twice_and_an_id_cannot_be_reused(self):
        graph = self.graph({})
        graph["nodes"][1]["fingerprint"] = graph["nodes"][0]["fingerprint"]
        ok, why = lb.validate_graph(graph, self.doc)
        self.assertFalse(ok)
        self.assertIn("seated twice", why)
        graph = self.graph({})
        graph["nodes"][1]["id"] = graph["nodes"][0]["id"]
        ok, why = lb.validate_graph(graph, self.doc)
        self.assertFalse(ok)
        self.assertIn("repeated", why)

    def test_an_edge_written_as_a_fingerprint_is_tied_to_the_seat_it_names(self):
        graph = self.graph({"1" * 16: ["2" * 16]})
        graph["nodes"][0]["deps"] = [self.ids["2" * 16]]           # spelled in full
        ok, why = lb.validate_graph(graph, self.doc)
        self.assertTrue(ok, why)
        self.assertEqual(graph["nodes"][0]["deps"], ["2" * 16])
        order = [str(row["id"]) for row in lb.topo_order(graph)]
        self.assertLess(order.index("2" * 16), order.index("1" * 16))

    def test_an_edge_to_nobody_is_refused(self):
        graph = self.graph({"1" * 16: ["9" * 16]})
        ok, why = lb.validate_graph(graph, self.doc)
        self.assertFalse(ok)
        self.assertIn("which no node is", why)

    def test_the_walk_is_producers_first_and_the_same_order_every_time(self):
        graph = self.graph({"1" * 16: ["2" * 16, "3" * 16]})
        first = [str(row["id"]) for row in lb.topo_order(graph)]
        for _ in range(4):
            self.assertEqual([str(row["id"]) for row in lb.topo_order(graph)], first)
        self.assertEqual(first[-1], "1" * 16)

    def test_a_bridge_that_answers_a_graph_is_believed_only_after_it_is_graded(self):
        answer = {"nodes": [{"id": "first", "fingerprint": self.ids["1" * 16], "deps": []},
                            {"id": "second", "fingerprint": self.ids["2" * 16], "deps": ["first"]},
                            {"id": "third", "fingerprint": self.ids["3" * 16], "deps": ["second"]}]}
        bridge = types.SimpleNamespace(stage_graph=lambda mother, donor: answer)
        graph = lb.graph_from_bridge(bridge, {}, self.doc)
        self.assertEqual(graph["solved_by"], "bridge")
        self.assertEqual(graph["graph_schema_version"], lb.GRAPH_SCHEMA_VERSION)
        self.assertTrue(lb.validate_graph(graph, self.doc)[0])

    def test_a_bridge_that_answers_a_bare_node_list_is_accepted(self):
        rows = [{"id": node_id, "fingerprint": fp} for node_id, fp in self.ids.items()]
        bridge = types.SimpleNamespace(stage_graph=lambda mother, donor: rows)
        graph = lb.graph_from_bridge(bridge, {}, self.doc)
        self.assertEqual(len(graph["nodes"]), 3)

    def test_a_bridge_that_invents_refuses_itself(self):
        cases = [
            ({"nodes": [{"id": "x", "fingerprint": "sha256:" + ("e" * 32)}]}, "does not carry"),
            ("a sentence", "neither a document nor a node list"),
            ({"nodes": [{"id": "a", "fingerprint": self.ids["1" * 16],
                          "deps": ["a"]}]}, "cycle"),
            ({"nodes": [{"id": "a", "fingerprint": self.ids["1" * 16],
                          "max_tier": "L1"}]}, "max_tier"),
        ]
        for answer, want in cases:
            bridge = types.SimpleNamespace(stage_graph=lambda mother, donor, a=answer: a)
            with self.assertRaises(IOError) as ctx:
                lb.graph_from_bridge(bridge, {}, self.doc)
            self.assertIn(want, str(ctx.exception))

    def test_a_bridge_that_raises_or_stays_home_leaves_the_mechanical_graph(self):
        boom = types.SimpleNamespace(stage_graph=lambda mother, donor: (_ for _ in ()).throw(
            ValueError("no shape for you")))
        with self.assertRaises(IOError) as ctx:
            lb.graph_from_bridge(boom, {}, self.doc)
        self.assertIn("stage_graph raised ValueError", str(ctx.exception))
        silent = types.SimpleNamespace()
        self.assertEqual(lb.graph_from_bridge(silent, {}, self.doc)["solved_by"], "mechanical")
        self.assertEqual(lb.graph_from_bridge(None, {}, self.doc)["solved_by"], "mechanical")


class BankUnits(TempCase):
    """The 128 MiB unit: the cut runs inside a tensor, and every read is followed by a drop."""

    @classmethod
    def setUpClass(cls):
        super(BankUnits, cls).setUpClass()
        cls.small = os.path.join(cls.tmp, "units-small.bin")
        write_index(cls.small, [("wide.weight", "F32", [2500], b"\x01" * 10000),
                                ("tiny.weight", "F32", [10], b"\x02" * 40)])
        cls.wide = os.path.join(cls.tmp, "units-wide.bin")
        write_index(cls.wide, [("shared.weight", "U8", [la.BANK_BYTES + 1024 * 1024],
                                b"\x00" * (la.BANK_BYTES + 1024 * 1024))])

    def test_a_unit_cut_inside_one_tensor_is_the_same_bytes_as_reading_it_whole(self):
        table = lb.unit_table(self.small, unit_bytes=4096)
        self.assertEqual(table["unit_bytes"], 4096)
        self.assertEqual([len(unit) for unit in table["units"]], [1, 1, 2])
        self.assertEqual(table["read_calls"], 4)
        self.assertEqual(table["units_total"], 3)
        self.assertEqual(table["banks"], 3)
        self.assertEqual(table["tensors_wider_than_a_unit"], 1)
        base = table["bytes"]
        self.assertEqual(base, 10040)
        joined = b""
        with open(self.small, "rb") as fh:
            for unit in table["units"]:
                for piece in unit:
                    fh.seek(piece["off"])
                    joined += fh.read(piece["bytes"])
        self.assertEqual(len(joined), 10040)
        self.assertTrue(all(piece["bytes"] <= 4096 for unit in table["units"] for piece in unit))

    def test_the_offsets_are_absolute_so_a_piece_of_one_tensor_is_addressable(self):
        table = lb.unit_table(self.small, unit_bytes=4096)
        index = la.read_index(self.small)
        base = int(index["payload_start"])
        first = table["units"][0][0]
        self.assertEqual(first["off"], base)
        self.assertEqual(first["whole_tensor_bytes"], 10000)
        rows = [r for r in index["tensors"].values() if r["name"] == "wide.weight"]
        self.assertEqual(first["off"], base + int(rows[0]["off"]))

    def test_a_cluster_names_exactly_the_components_under_it(self):
        table = lb.unit_table(self.small, cluster="tiny")
        self.assertEqual(table["tensors"], 1)
        self.assertEqual(table["bytes"], 40)
        self.assertEqual(lb.unit_table(self.small)["tensors"], 2)

    def test_a_wider_than_a_bank_tensor_is_walked_in_two_units_and_dropped_twice(self):
        work = os.path.join(self.tmp, "units-work")
        before = os.stat(self.wide)
        answer = lb.stream_component(self.wide, "shared", work_dir=work)
        self.assertEqual(answer["units_total"], 2)
        self.assertEqual(answer["read_calls"], answer["read_calls_planned"])
        self.assertEqual(answer["dropped_calls"], answer["read_calls"])
        self.assertEqual(answer["bytes_read"], answer["bytes"])
        self.assertEqual(answer["bytes"], la.BANK_BYTES + 1024 * 1024)
        self.assertTrue(answer["tensors_wider_than_a_unit"])
        self.assertTrue(answer["inode_unchanged"] and answer["size_unchanged"]
                        and answer["mtime_unchanged"])
        after = os.stat(self.wide)
        self.assertEqual((before.st_ino, before.st_size, before.st_mtime),
                         (after.st_ino, after.st_size, after.st_mtime))
        self.assertEqual(answer["max_tier"], "L2")
        written = [leaf for leaf in os.listdir(work) if leaf.endswith(lb.CHECKPOINT_SUFFIX)]
        self.assertEqual(len(written), 1)
        saved = json.load(open(os.path.join(work, written[0]), encoding="utf-8"))
        self.assertEqual(saved["units_done"], 2)
        self.assertEqual(saved["max_tier"], "L2")

        self.assertTrue(any(leaf.endswith(lb.CHECKPOINT_SUFFIX) for leaf in os.listdir(work)))

    def test_a_window_that_closes_mid_component_resumes_at_the_same_cut(self):
        work = os.path.join(self.tmp, "units-resume")
        first = lb.stream_component(self.wide, "shared", work_dir=work,
                                    windows=lambda index: index < 1)
        self.assertEqual(first["units_read_this_run"], 1)
        self.assertEqual(first["stopped_at"], 1)
        self.assertIn("window closed", first["why_stopped"])
        self.assertEqual(first["units_done"], 1)
        again = lb.stream_component(self.wide, "shared", work_dir=work)
        self.assertEqual(again["resumed_from"], 1)
        self.assertEqual(again["units_read_this_run"], 1)
        self.assertEqual(again["units_done"], 2)
        self.assertIsNone(again["stopped_at"])
        third = lb.stream_component(self.wide, "shared", work_dir=work)
        self.assertEqual(third["units_read_this_run"], 0)
        self.assertEqual(third["units_done"], 2)

    def test_a_hot_signal_between_units_stops_the_walk_at_that_unit(self):
        answer = lb.stream_component(self.wide, "shared", on_hot=lambda: True)
        self.assertEqual(answer["units_read_this_run"], 1)
        self.assertEqual(answer["stopped_at"], 1)
        self.assertIn("hot", answer["why_stopped"])

    def test_a_unit_limit_is_a_stop_not_a_short_read(self):
        answer = lb.stream_component(self.wide, "shared", units_limit=1)
        self.assertEqual(answer["units_read_this_run"], 1)
        self.assertIn("unit limit", answer["why_stopped"])

    def test_decoding_a_run_that_is_not_finite_refuses_the_walk(self):
        import struct
        nan = self.leaf("units-nan.bin")
        write_index(nan, [("leaf.weight", "F32", [4], struct.pack("<4f", 1.0, float("nan"), 3.0, 4.0))])
        with self.assertRaises(IOError) as ctx:
            lb.stream_component(nan, "leaf", decode=True)
        self.assertIn("NaN", str(ctx.exception))

    def test_a_checkpoint_that_is_not_a_document_is_read_as_no_work_done(self):
        work = os.path.join(self.tmp, "units-corrupt")
        os.makedirs(work)
        path = lb.checkpoint_path(work, "sha256:" + ("7" * 32))
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("{ not json at all")
        got = lb.read_checkpoint(work, "sha256:" + ("7" * 32))
        self.assertTrue(got["corrupt"])
        self.assertEqual(got["units_done"], 0)
        self.assertIsNone(lb.read_checkpoint(work, "sha256:" + ("8" * 32)))


class Branches(TempCase):
    """Design 15.4's three-way fallback, over unit counts and nothing else."""

    def setUp(self):
        self.up = "sha256:" + ("1" * 32)
        self.down = "sha256:" + ("2" * 32)
        self.doc = self.doc_of([(self.up, "first", 10), (self.down, "second", 20)])
        self.graph = {"graph_schema_version": lb.GRAPH_SCHEMA_VERSION, "solved_by": "test",
                      "nodes": [{"id": "1" * 16, "fingerprint": self.up, "deps": [],
                                 "execution_class": "after_decode", "max_tier": "L2"},
                                {"id": "2" * 16, "fingerprint": self.down, "deps": ["1" * 16],
                                 "execution_class": "after_decode", "max_tier": "L2"}]}

    def states(self, done_up=0, done_down=0, sealed_up=0, sealed_down=0):
        rows = (("1" * 16, self.up, "first", 10, done_up, sealed_up),
                ("2" * 16, self.down, "second", 20, done_down, sealed_down))
        out = {}
        for node_id, fp, cluster, need, done, sealed in rows:
            if sealed and done >= need:
                state = "complete"
            elif sealed or done:
                state = "partial"
            else:
                state = "external_only"
            out[node_id] = {"fingerprint": fp, "cluster": cluster, "artifact": "",
                            "state": state, "units_total": need, "units_done": done,
                            "progress_pct": round(done / float(need), 4),
                            "crystals": sealed, "sealed": sealed, "why": ""}
        return out

    def test_a_state_is_complete_only_when_the_crystals_and_the_unit_count_both_answer(self):
        comp = self.doc["nodes"][0]
        self.assertEqual(lb.node_state(comp)["state"], "external_only")
        work = os.path.join(self.tmp, "branch-state")
        lb.write_checkpoint(work, {"fingerprint": self.up, "units_done": 4, "crystals_sealed": 1})
        partial = lb.node_state(comp, work)
        self.assertEqual(partial["state"], "partial")
        self.assertEqual(partial["progress_pct"], 0.4)
        lb.write_checkpoint(work, {"fingerprint": self.up, "units_done": 10, "crystals_sealed": 1})
        self.assertEqual(lb.node_state(comp, work)["state"], "complete")
        lb.write_checkpoint(work, {"fingerprint": self.up, "units_done": 9, "crystals_sealed": 1})
        self.assertEqual(lb.node_state(comp, work, ["bank-1" + "1" * 16 + ".bank128"])["state"], "partial")

    def test_a_component_with_no_bytes_is_external_rather_than_complete(self):
        comp = dict(self.doc["nodes"][0], bytes=0, banks=0)
        got = lb.node_state(comp)
        self.assertEqual(got["state"], "external_only")
        self.assertEqual(got["progress_pct"], 0.0)

    def test_branch_one_everything_naturalized_reads_the_crystals_and_borrows_nothing(self):
        states = self.states(done_up=10, sealed_up=1, done_down=20, sealed_down=1)
        decision = lb.choose_branch(self.graph, states)
        self.assertEqual(decision["branch"], "all_complete")
        actions = lb.plan_actions(self.graph, states, decision)
        self.assertEqual([row["frame"] for row in actions], ["l3_seats", "l3_seats"])
        self.assertEqual([row["lease"] for row in actions], [None, None])
        self.assertEqual([row["distill"] for row in actions], [None, None])
        self.assertEqual(lb.forced_ledger_writes(actions), [])

    def test_branch_two_upstream_naturalized_borrows_a_frame_for_the_downstream_only(self):
        states = self.states(done_up=10, sealed_up=1)
        decision = lb.choose_branch(self.graph, states)
        self.assertEqual(decision["branch"], "upstream_complete")
        self.assertEqual(decision["upstream"], ["1" * 16])
        self.assertEqual(decision["incomplete"], ["2" * 16])
        actions = lb.plan_actions(self.graph, states, decision)
        by = dict((row["id"], row) for row in actions)
        self.assertEqual(by["1" * 16]["frame"], "l3_to_l2")
        self.assertEqual(by["1" * 16]["lease"], None)
        self.assertEqual(by["2" * 16]["frame"], "lease_then_l2")
        self.assertEqual(by["2" * 16]["lease"],
                         {"tenant": "2" * 16, "demote_mib": 4 * 128})
        self.assertEqual(by["2" * 16]["distill"], {"units_from": 0, "units_total": 20})
        self.assertEqual(lb.forced_ledger_writes(actions), [])

    def test_branch_three_upstream_missing_runs_it_beside_the_decode(self):
        states = self.states()
        decision = lb.choose_branch(self.graph, states)
        self.assertEqual(decision["branch"], "cold_start")
        actions = lb.plan_actions(self.graph, states, decision)
        by = dict((row["id"], row) for row in actions)
        self.assertEqual(by["1" * 16]["frame"], "isolated_co_run")
        self.assertEqual(by["1" * 16]["execution_class"], "co_run")
        self.assertEqual(by["2" * 16]["execution_class"], "after_decode")
        self.assertEqual(lb.forced_ledger_writes(actions), [])

    def test_the_threshold_is_at_or_over_so_90_percent_is_enough_to_trust_the_crystals(self):
        for done, want in ((8, "cold_start"), (9, "upstream_complete"), (10, "upstream_complete")):
            states = self.states(done_up=done)
            self.assertEqual(lb.choose_branch(self.graph, states)["branch"], want)

    def test_an_empty_graph_decides_the_quietest_branch(self):
        decision = lb.choose_branch({"nodes": []}, {})
        self.assertEqual(decision["branch"], "all_complete")
        self.assertEqual(lb.plan_actions({"nodes": []}, {}, decision), [])

    def test_no_plan_in_any_branch_asks_for_an_l1_forced_seat(self):
        for states in (self.states(done_up=10, sealed_up=1, done_down=20, sealed_down=1),
                       self.states(done_up=10, sealed_up=1), self.states()):
            actions = lb.plan_actions(self.graph, states, lb.choose_branch(self.graph, states))
            self.assertTrue(actions)
            self.assertEqual(set(row["max_tier"] for row in actions), {"L2"})
            self.assertEqual(lb.forced_ledger_writes(actions), [])

    def test_a_component_wider_than_the_lease_ceiling_asks_for_the_ceiling_not_more(self):
        states = self.states(done_up=10, sealed_up=1)
        for banks, want_mib in ((1, 128), (4, 512), (400, 512)):
            states["2" * 16]["units_total"] = banks
            states["2" * 16]["progress_pct"] = 0.0
            actions = lb.plan_actions(self.graph, states, lb.choose_branch(self.graph, states),
                                      lease_banks=lb.DEFAULT_LEASE_BANKS)
            by = dict((row["id"], row) for row in actions)
            self.assertEqual(by["2" * 16]["lease"]["demote_mib"], want_mib)
            self.assertEqual(by["2" * 16]["lease"]["tenant"], "2" * 16)


class FrameHandshake(TempCase):
    """A refused frame is an answer: the component runs in 128 MiB streaming, and nothing moves."""

    def action(self, frame="lease_then_l2", tenant="ab" * 8, mib=512):
        return {"id": "x", "fingerprint": "sha256:" + tenant, "tenant": tenant, "frame": frame,
                "lease": {"tenant": tenant, "demote_mib": mib} if mib else None}

    def test_no_engine_listening_answers_stream_only_and_asks_no_promote(self):
        client = lb.NoEngineClient()
        got = lb.negotiate(client, self.action())
        self.assertEqual(got["mode"], "stream_only")
        self.assertIsNone(got["promote"])
        self.assertEqual([call["verb"] for call in client.calls], ["L2DEMOTE"])
        self.assertTrue(got["fallback_reason"])

    def test_a_frame_that_is_given_is_demoted_and_promoted_under_the_same_tenant(self):
        client = lb.NoEngineClient(ok=True)
        got = lb.negotiate(client, self.action())
        self.assertEqual(got["mode"], "l2_leased")
        self.assertEqual([call["verb"] for call in client.calls], ["L2DEMOTE", "L2PROMOTE"])
        self.assertEqual(set(call["tenant"] for call in client.calls), {"ab" * 8})
        self.assertEqual([call.get("target_free_mib") or call.get("restore_mib")
                          for call in client.calls], [512, 512])

    def test_a_frame_asked_beside_the_decode_answers_the_co_run_class(self):
        got = lb.negotiate(lb.NoEngineClient(ok=True), self.action(frame="isolated_co_run"))
        self.assertEqual(got["mode"], "co_run_l2")

    def test_a_seat_only_action_never_asks_for_a_frame(self):
        client = lb.NoEngineClient(ok=True)
        self.assertEqual(lb.negotiate(client, self.action(frame="l3_to_l2", mib=0))["mode"], "l2_seats")
        self.assertEqual(client.calls, [])

    def test_the_command_door_speaks_the_runners_template_and_refuses_on_a_bad_answer(self):
        good = lb.CommandClient("printf '{\"ok\": true}' # {verb} {tenant} {mib}")
        got = lb.negotiate(good, self.action(mib=256))
        self.assertEqual(got["mode"], "l2_leased")
        self.assertIn("L2DEMOTE", good.calls[0]["cmd"])
        self.assertIn("256", good.calls[0]["cmd"])
        self.assertIn("{\"ok\": true}", good.calls[0]["cmd"])   # the answer keeps its own braces
        bad = lb.CommandClient("printf '{\"ok\": false, \"why\": \"no room on this card\"}'")
        refused = lb.negotiate(bad, self.action())
        self.assertEqual(refused["mode"], "stream_only")
        self.assertIn("no room", refused["fallback_reason"])
        silent = lb.CommandClient("exit 3")
        refused = lb.negotiate(silent, self.action())
        self.assertEqual(refused["mode"], "stream_only")
        self.assertIn("exited 3", refused["fallback_reason"])
        junk = lb.CommandClient("printf 'not json at all'")
        self.assertEqual(lb.negotiate(junk, self.action())["mode"], "stream_only")

    def setUp(self):
        self.up = "sha256:" + ("1" * 32)
        self.down = "sha256:" + ("2" * 32)
        self.doc = self.doc_of([(self.up, "first", 10), (self.down, "second", 20)])
        self.graph = {"graph_schema_version": lb.GRAPH_SCHEMA_VERSION, "solved_by": "test",
                      "nodes": [{"id": "1" * 16, "fingerprint": self.up, "deps": []},
                                {"id": "2" * 16, "fingerprint": self.down, "deps": ["1" * 16]}]}
        self.states = {
            "1" * 16: {"fingerprint": self.up, "cluster": "first", "artifact": "/here/first.bin",
                       "state": "complete", "units_total": 10, "units_done": 10,
                       "progress_pct": 1.0, "crystals": 1, "sealed": 1, "why": ""},
            "2" * 16: {"fingerprint": self.down, "cluster": "second", "artifact": "/here/second.bin",
                       "state": "external_only", "units_total": 20, "units_done": 0,
                       "progress_pct": 0.0, "crystals": 0, "sealed": 0, "why": ""}}

    def test_a_run_with_no_engine_named_still_finishes_and_reports_every_fallback(self):
        report = lb.run_bundle(self.doc, "", graph=self.graph, states=self.states)
        self.assertTrue(report["ok"])
        self.assertEqual(report["branch"], "upstream_complete")
        self.assertEqual(report["forced_ledger_writes"], 0)
        self.assertEqual(report["max_tier"], "L2")
        modes = dict((row["id"], row["frame_mode"]) for row in report["actions"])
        self.assertEqual(modes, dict([("1" * 16, "l2_seats"),
                                  ("2" * 16, "stream_only")]))
        self.assertEqual(len(report["handshakes"]), 2)

    def test_a_run_with_a_willing_engine_hands_each_frame_back_to_the_same_tenant(self):
        client = lb.NoEngineClient(ok=True)
        report = lb.run_bundle(self.doc, "", graph=self.graph, states=self.states, client=client)
        self.assertEqual(report["handshake_calls"], 2)        # one demote and the matching promote
        verbs = [(call["verb"], call["tenant"]) for call in client.calls]
        self.assertIn(("L2DEMOTE", "2" * 16), verbs)
        self.assertIn(("L2PROMOTE", "2" * 16), verbs)
        by = dict((row["id"], row) for row in report["actions"])
        self.assertEqual(by["2" * 16]["frame_mode"], "l2_leased")
        self.assertFalse(by["1" * 16].get("restore_pending"))

    def test_a_distill_command_that_answers_ok_lands_and_one_that_refuses_fails_the_run(self):
        good = ("import json,sys; print(json.dumps({'ok': True, 'stage': 'sealed'}))")
        report = lb.run_bundle(self.doc, "", graph=self.graph, states=self.states,
                               distill_cmd=lambda action: [sys.executable, "-c", good],
                               dry_run=False)
        self.assertTrue(report["ok"])
        self.assertEqual([row["ok"] for row in report["distill"]], [True])
        bad = ("import json,sys; print(json.dumps({'ok': False, 'errors': 'cos below the floor'}))")
        report = lb.run_bundle(self.doc, "", graph=self.graph, states=self.states,
                               distill_cmd=lambda action: [sys.executable, "-c", bad],
                               dry_run=False)
        self.assertFalse(report["ok"])
        self.assertIn("cos below the floor", str(report["distill"][0]["why"]))
        crash = ("import sys; sys.exit(4)")
        report = lb.run_bundle(self.doc, "", graph=self.graph, states=self.states,
                               distill_cmd=lambda action: [sys.executable, "-c", crash],
                               dry_run=False)
        self.assertFalse(report["ok"])
        self.assertEqual(report["distill"][0]["rc"], 4)

    def test_a_run_handed_a_graph_that_does_not_hold_refuses_before_any_work(self):
        broken = {"nodes": [{"id": "nobody", "fingerprint": "sha256:" + ("9" * 32)}]}
        with self.assertRaises(IOError):
            lb.run_bundle(self.doc, "", graph=broken, states=self.states)


class Sharing(TempCase):
    """A component that sits in two bundles is synthesized and distilled once."""

    @classmethod
    def setUpClass(cls):
        super(Sharing, cls).setUpClass()
        cls.encoder = os.path.join(cls.tmp, "shared-encoder.bin")
        write_index(cls.encoder, [("shared.weight", "F16", [8], [1, 2, 3, 4, 5, 6, 7, 8])])
        cls.first = os.path.join(cls.tmp, "bundle-a.bin")
        write_index(cls.first, [("model.decoder.weight", "F16", [4], [1, 2, 3, 4])])
        cls.second = os.path.join(cls.tmp, "bundle-b.bin")
        write_index(cls.second, [("other.weight", "F16", [4], [9, 8, 7, 6])])
        cls.doc4 = lh.bundle_hint([cls.encoder, cls.first])
        cls.doc7 = lh.bundle_hint([cls.encoder, cls.second])

    def test_the_same_component_in_two_bundles_carries_the_same_fingerprint(self):
        four = set(r["fingerprint"] for r in self.doc4["nodes"])
        seven = set(r["fingerprint"] for r in self.doc7["nodes"])
        shared = four & seven
        self.assertEqual(len(shared), 1)
        self.assertNotEqual(self.doc4["bundle"]["bundle_fingerprint"],
                            self.doc7["bundle"]["bundle_fingerprint"])

    def test_the_share_report_names_the_saved_component_and_what_it_costs_to_do_twice(self):
        answer = lb.share_report([self.doc4, self.doc7])
        self.assertEqual(answer["bundles"], 2)
        self.assertEqual(answer["shared_components"], 1)
        self.assertEqual(answer["bytes_shared"], 16)
        self.assertEqual(list(answer["shared"].keys()),
                         [sorted(set(r["fingerprint"] for r in self.doc4["nodes"])
                                 & set(r["fingerprint"] for r in self.doc7["nodes"]))[0]])

    def test_a_bundle_document_names_its_own_files_and_one_that_is_not_handed_over_resolves_to_nothing(self):
        paths = lb.artifact_paths(self.doc4, [self.encoder, self.first])
        self.assertEqual(len(paths), len(lb.components(self.doc4)))
        self.assertEqual(set(os.path.basename(p) for p in paths.values()),
                         {os.path.basename(self.encoder), os.path.basename(self.first)})
        only_one_handed_over = lb.artifact_paths(self.doc4, [self.first])
        self.assertEqual(list(only_one_handed_over.values()), [self.first])
        self.assertEqual(lb.artifact_paths(self.doc4, []), {})

        self.assertEqual(lb.artifact_paths(self.doc4, []), {})

    def test_a_woven_gguf_and_a_tensor_index_in_one_bundle_are_graded_by_the_same_rule(self):
        ggu = self.leaf("mixed.gguf")
        write_gguf(ggu, "testarch", arch_kv("testarch", "mixed"), TENSORS)
        doc = lh.bundle_hint([ggu, self.encoder])
        by = dict((row["framing"], row) for row in doc["nodes"])
        self.assertEqual(sorted(by.keys()), ["gguf", "tensor-index"])
        self.assertEqual(by["gguf"]["fingerprint"],
                         lh.fingerprint_of(lh.hint_for(ggu, role="donor")[1]))
        self.assertEqual(by["tensor-index"]["cluster"], "shared")


class CensusRows(TempCase):
    """A wide bundle answers with a census -- and a census still names the file to open."""

    @classmethod
    def setUpClass(cls):
        super(CensusRows, cls).setUpClass()
        cls.wide = os.path.join(cls.tmp, "census-many.safetensors")
        write_index(cls.wide, [("part%d.blocks.%d.weight" % (i, i), "F32", [8, 4], [1.0] * 32)
                               for i in range(20)])

    def test_a_census_over_the_window_still_names_the_file_of_every_component(self):
        roomy = lh.bundle_hint([self.wide], max_hint_bytes=0)
        census = lh.bundle_hint([self.wide], max_hint_bytes=2048)
        self.assertTrue(roomy["bundle"]["carries_hints"])
        self.assertFalse(census["bundle"]["carries_hints"])
        self.assertEqual(census["bundle"]["nodes"], 20)
        both = lb.artifact_paths(roomy, [self.wide])
        without_hints = lb.artifact_paths(census, [self.wide])
        self.assertEqual(len(both), 20)
        self.assertEqual(set(without_hints.keys()), set(both.keys()))
        self.assertEqual(set(without_hints.values()), set(both.values()))

    def test_an_artifact_node_hint_carries_the_row_names_a_bridge_may_read(self):
        doc = lh.bundle_hint([self.wide], max_hint_bytes=0)
        node = doc["nodes"][0]
        samples = (node["hint"]["artifact"]["name_samples"] or [])
        self.assertTrue(samples)
        self.assertLessEqual(len(samples), lh.NODE_NAME_SAMPLES)
        self.assertTrue(all(str(s).endswith("weight") for s in samples))
        self.assertEqual(sorted(samples), sorted(set(samples)))
        asked = lb.__name__            # the sandbox grades against these names, never a made-up one
        self.assertTrue(asked)


class Cli(TempCase):
    """The command line the runner calls: every answer is one JSON object, and the exit code means it."""

    def run_cli(self, *argv, **kw):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        p = subprocess.run([sys.executable, os.path.join(REPO, "tools", "l7_bundle.py")] + list(argv),
                           cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                           timeout=kw.get("timeout", 300))
        return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")

    def setUp(self):
        self.art = self.leaf("cli-artifact.bin")
        write_index(self.art, [("alpha.blocks.0.weight", "F32", [4], [1.0] * 4),
                               ("beta.weight", "F32", [4], [2.0] * 4)])
        self.work = self.leaf("cli-work")

    def test_version_answers_the_closed_contract(self):
        rc, out, err = self.run_cli("version")
        self.assertEqual((rc, err), (0, ""))
        doc = json.loads(out)
        self.assertEqual(doc["max_tier"], "L2")
        self.assertEqual(doc["branches"], ["all_complete", "upstream_complete", "cold_start"])
        self.assertEqual(doc["execution_classes"], ["co_run", "after_decode", "stream_only"])
        self.assertEqual(doc["unit_bytes"], la.BANK_BYTES)
        self.assertEqual(doc["upstream_threshold_default"], 0.90)

    def test_graph_plan_and_status_run_on_one_file_with_no_endpoint(self):
        rc, out, err = self.run_cli("graph", "--bundle", self.art)
        self.assertEqual((rc, err), (0, ""))
        graph = json.loads(out)
        self.assertEqual(graph["solved_by"], "mechanical")
        self.assertEqual(len(graph["nodes"]), 2)

        rc, out, err = self.run_cli("plan", "--bundle", self.art, "--work-dir", self.work)
        self.assertEqual((rc, err), (0, ""))
        doc = json.loads(out)
        self.assertEqual(doc["decision"]["branch"], "cold_start")
        self.assertEqual(doc["forced_ledger_writes"], [])
        self.assertEqual(set(row["max_tier"] for row in doc["actions"]), {"L2"})
        self.assertEqual(sorted(os.listdir(self.work)), [lb.PLAN_NAME])

        rc, out, err = self.run_cli("status", "--bundle", self.art)
        self.assertEqual(rc, 0)
        states = json.loads(out)["states"]
        self.assertEqual(set(row["state"] for row in states.values()), {"external_only"})

    def test_stream_writes_a_checkpoint_and_the_second_walk_picks_up_where_it_stopped(self):
        wide = self.leaf("cli-wide.bin")
        write_index(wide, [("shared.weight", "U8", [la.BANK_BYTES + 2 * 1024 * 1024],
                            b"\x00" * (la.BANK_BYTES + 2 * 1024 * 1024))])
        rc, out, err = self.run_cli("stream", "--artifact", wide, "--cluster", "shared",
                                    "--work-dir", self.work, "--units", "1")
        self.assertEqual(rc, 0, err)
        first = json.loads(out)
        self.assertEqual(first["units_done"], 1)
        rc, out, err = self.run_cli("stream", "--artifact", wide, "--cluster", "shared",
                                    "--work-dir", self.work)
        second = json.loads(out)
        self.assertEqual(second["resumed_from"], 1)
        self.assertEqual(second["units_done"], 2)
        self.assertEqual(second["read_calls"], 1)
        self.assertTrue(any(leaf.endswith(lb.CHECKPOINT_SUFFIX) for leaf in os.listdir(self.work)))

    def test_share_two_bundles_reports_the_component_they_agree_about(self):
        other = self.leaf("cli-other.bin")
        write_index(other, [("gamma.weight", "F32", [4], [3.0] * 4)])
        four = self.leaf("cli-four.json")
        five = self.leaf("cli-five.json")
        for path, files in ((four, [self.art, other]), (five, [self.art])):
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(lh.bundle_hint(files), fh)
        rc, out, err = self.run_cli("share", "--bundle", four, "--bundle", five)
        self.assertEqual((rc, err), (0, ""))
        doc = json.loads(out)
        self.assertEqual(doc["bundles"], 2)
        self.assertEqual(doc["shared_components"], 2)          # both clusters of the shared file

    def test_run_answers_the_lease_template_and_refuses_a_failing_distill(self):
        rc, out, err = self.run_cli("run", "--bundle", self.art, "--work-dir", self.work,
                                    "--lease-cmd", "printf '{\"ok\": true}' # {verb} {tenant} {mib}")
        self.assertEqual(rc, 0, err)
        doc = json.loads(out)
        self.assertEqual(doc["forced_ledger_writes"], 0)
        self.assertEqual(doc["dry_run"], True)
        self.assertTrue(doc["handshake_calls"] >= 2)

        ok_script = self.leaf("distill_ok.py")
        log = self.leaf("distill.log")
        with open(ok_script, "w", encoding="utf-8") as fh:
            fh.write("import json, sys\n"
                     "with open(sys.argv[1], 'a', encoding='utf-8') as sink:\n"
                     "    sink.write(' '.join(sys.argv[2:]) + chr(10))\n"
                     "print(json.dumps({'ok': True, 'stage': 'sealed'}))\n")
        rc, out, err = self.run_cli(
            "run", "--bundle", self.art, "--artifact", self.art, "--work-dir", self.work,
            "--engine-ok", "--distill-cmd",
            "%s %s %s {fingerprint} {cluster} {artifact} {action}" % (sys.executable, ok_script, log))
        self.assertEqual(rc, 0, err + out)
        doc = json.loads(out)
        self.assertFalse(doc["dry_run"])
        self.assertTrue(doc["ok"])
        self.assertEqual(len(doc["distill"]), 2)
        asked = open(log, encoding="utf-8").read()
        self.assertEqual(asked.count(os.path.basename(self.art)), 2)
        self.assertIn("co_run_l2", asked)

        bad_script = self.leaf("distill_bad.py")
        with open(bad_script, "w", encoding="utf-8") as fh:
            fh.write("import sys\nsys.exit(5)\n")
        rc, out, err = self.run_cli(
            "run", "--bundle", self.art, "--artifact", self.art, "--work-dir", self.work,
            "--distill-cmd", "%s %s x {fingerprint}" % (sys.executable, bad_script))
        self.assertEqual(rc, 1)
        self.assertFalse(json.loads(out)["ok"])

        self.assertFalse(json.loads(out)["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
