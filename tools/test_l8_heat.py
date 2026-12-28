"""The Step 8b-1 seat picker (tools/l8_heat.py): the engine's own ranking, and nothing invented on top of it."""
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l8_contract as kc  # noqa: E402
import l8_heat as lh  # noqa: E402


def _tmp(prefix="l8heat-"):
    base = os.environ.get("STRATA_TEST_TMPDIR") or None
    if base:
        os.makedirs(base, exist_ok=True)
    return tempfile.mkdtemp(prefix=prefix, dir=base)


def _cleanup(path):
    shutil.rmtree(path, ignore_errors=True)


def heat(layers, experts, ranked, ranked_pairs):
    """An `/api/expert-heat` shaped answer: rank cells row by row, -1 for an unranked pair."""
    rank = [-1] * (layers * experts)
    for place, (layer, expert) in enumerate(ranked_pairs[:ranked]):
        rank[layer * experts + expert] = place
    return {"configured": True, "every_min": 15, "saved_at": "2026-12-28T00:00:00Z", "layers": layers,
            "experts": experts, "ranked": ranked, "rank": rank}


def portrait(layers=3, experts=4, ki=2600.0):
    return {"dims": {"block_count": layers, "expert_count": experts, "d_model": 32, "d_ff_expert": 64},
            "experts": {"per_expert_KiB": {"min": ki, "mean": ki, "max": ki}},
            "identity": {"fingerprint": "sha256:%032x" % 7}}


def tally_cells(picks, layers, experts, prompt=None):
    """The cells of one `$FNX_ROUTE_FILE` tally: u32 `[decode | prompt][layers][experts]` (engine.hpp:148)."""
    cells = [0] * (kc.ROUTE_PASS_BLOCK * layers * experts)
    for layer, expert, count in picks:
        cells[layer * experts + expert] = count
    for layer, expert, count in (prompt or []):
        cells[layers * experts + layer * experts + expert] = count
    return cells


def routes_image(picks, layers, experts, prompt=None):
    """The same cells as the bytes the engine writes (sfnx.cpp:715-723 write_u32s)."""
    return struct.pack("<%dI" % len(tally_cells(picks, layers, experts, prompt)),
                       *tally_cells(picks, layers, experts, prompt))


def write_tally(room, name, picks, layers, experts, prompt=None):
    path = os.path.join(room, name)
    with open(path, "wb") as fh:
        fh.write(routes_image(picks, layers, experts, prompt))
    return path


def heat_from(picks, layers, experts, prompt=None):
    """What the contract reader makes of a tally -- the picker's input without a file in between."""
    doc, why = kc.heat_from_routes(tally_cells(picks, layers, experts, prompt), layers, experts, source="test")
    assert doc is not None, why
    return doc


class RoutesTally(unittest.TestCase):
    def test_a_tally_answers_the_same_seats_as_the_api_answer(self):
        by_tally, why = lh.build(heat_from([(2, 1, 40), (2, 0, 20), (0, 3, 9)], 3, 4), top_k=3)
        by_api, _ = lh.build(heat(3, 4, 3, [(2, 1), (2, 0), (0, 3)]), top_k=3)
        self.assertEqual(why, "")
        self.assertEqual([(one["layer"], one["expert"]) for one in by_tally["seats"]],
                         [(one["layer"], one["expert"]) for one in by_api["seats"]])
        self.assertEqual([one["rank"] for one in by_tally["seats"]], [0, 1, 2])

    def test_a_row_read_only_by_the_prompt_is_still_heat(self):
        report, _ = lh.build(heat_from([(0, 0, 1)], 3, 4, prompt=[(2, 2, 99)]), top_k=2)
        self.assertEqual([(one["layer"], one["expert"]) for one in report["seats"]], [(2, 2), (0, 0)])
        self.assertEqual(report["seats"][0]["count_before"], 99)

    def test_the_report_carries_the_numbers_and_not_only_the_places(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        before = write_tally(room, "before.bin", [(0, 0, 5), (1, 1, 30)], 3, 4)
        after = write_tally(room, "after.bin", [(0, 0, 6), (1, 1, 32), (2, 3, 500)], 3, 4)
        out = os.path.join(room, "seats.json")
        self.assertEqual(lh.main(["--routes", before, "--routes-after", after, "--route-layers", "3",
                                  "--route-experts", "4", "--top-k", "3", "--out", out]), 0)
        with open(out, encoding="utf-8") as fh:
            doc = json.load(fh)
        self.assertEqual(doc["heat_source"], "routes")
        # first the pair that only the coding run picked, then the one that held its place, then the one that
        # lost places to it -- the tie rule is (gain, layer, expert), so a repeat run answers the same order
        self.assertEqual([(one["layer"], one["expert"]) for one in doc["seats"]], [(2, 3), (0, 0), (1, 1)])
        self.assertEqual([one["gain"] for one in doc["seats"]], [3, -1, -1])
        self.assertEqual([one.get("count_before") for one in doc["seats"]], [0, 5, 30])
        self.assertEqual([one.get("count_after") for one in doc["seats"]], [500, 6, 32])
        self.assertEqual(doc["inputs"]["routes"], before)

    def test_the_shape_can_come_from_the_portrait(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        tally = write_tally(room, "tally.bin", [(2, 1, 9), (0, 2, 5), (1, 0, 4)], 3, 4)
        hint = os.path.join(room, "hint.json")
        with open(hint, "w", encoding="utf-8") as fh:
            json.dump(portrait(), fh)
        out = os.path.join(room, "seats.json")
        self.assertEqual(lh.main(["--routes", tally, "--hint-mother", hint, "--top-k", "3", "--out", out]), 0)
        with open(out, encoding="utf-8") as fh:
            doc = json.load(fh)
        self.assertEqual(doc["layers"], 3)
        self.assertEqual(doc["est_kib_per_row"], 2600.0)
        self.assertEqual([(one["layer"], one["expert"]) for one in doc["seats"]], [(2, 1), (0, 2), (1, 0)])

    def test_a_bare_tally_without_a_shape_refuses(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        tally = write_tally(room, "tally.bin", [(2, 1, 9), (0, 2, 5)], 3, 4)
        out = os.path.join(room, "seats.json")
        self.assertEqual(lh.main(["--routes", tally, "--top-k", "2", "--out", out]), 2)
        self.assertFalse(os.path.exists(out))

    def test_a_quiet_tally_and_a_wrong_shape_tally_refuse(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        quiet = write_tally(room, "quiet.bin", [], 3, 4)
        wrong = write_tally(room, "wrong.bin", [], 3, 3)
        for path in (quiet, wrong):
            self.assertEqual(lh.main(["--routes", path, "--route-layers", "3", "--route-experts", "4",
                                      "--top-k", "1"]), 1)

    def test_a_tally_and_an_api_answer_are_not_one_before(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        tally = write_tally(room, "tally.bin", [(2, 1, 9)], 3, 4)
        api = os.path.join(room, "api.json")
        with open(api, "w", encoding="utf-8") as fh:
            json.dump(heat(3, 4, 1, [(2, 1)]), fh)
        self.assertEqual(lh.main(["--routes", tally, "--heat", api, "--route-layers", "3",
                                  "--route-experts", "4"]), 2)
        self.assertEqual(lh.main(["--routes-after", tally, "--route-layers", "3", "--route-experts", "4"]), 2)


class SingleSnapshot(unittest.TestCase):
    def test_the_engine_order_is_the_seat_order(self):
        doc = heat(3, 4, 6, [(2, 1), (2, 0), (0, 3), (1, 2), (2, 2), (0, 0)])
        report, why = lh.build(doc, top_k=4)
        self.assertEqual(why, "")
        self.assertEqual([(one["layer"], one["expert"]) for one in report["seats"]],
                         [(2, 1), (2, 0), (0, 3), (1, 2)])
        self.assertEqual([one["rank"] for one in report["seats"]], [0, 1, 2, 3])
        self.assertEqual([one["row"] for one in report["seats"]], [9, 8, 3, 6])
        self.assertEqual(report["mode"], "single")

    def test_the_size_estimate_comes_from_the_portrait_or_not_at_all(self):
        doc = heat(3, 4, 6, [(2, 1), (2, 0), (0, 3), (1, 2), (2, 2), (0, 0)])
        report, _ = lh.build(doc, top_k=2, hint=portrait(), mother_fp="sha256:%032x" % 7)
        self.assertEqual(report["est_kib_per_row"], 2600.0)
        self.assertEqual(report["est_total_mib"], round(2 * 2600.0 / 1024.0, 3))
        self.assertEqual(report["mother_fingerprint"], "sha256:%032x" % 7)
        bare, why = lh.build(doc, top_k=2, hint={})
        self.assertIsNone(bare)
        self.assertIn("per_expert_KiB", why)

    def test_a_portrait_of_another_model_refuses_the_run(self):
        doc = heat(3, 4, 6, [(2, 1), (2, 0), (0, 3), (1, 2), (2, 2), (0, 0)])
        other = portrait(layers=48)
        _report, why = lh.build(doc, top_k=2, hint=other)
        self.assertIn("one mother, one shape", why)


class BeforeAfter(unittest.TestCase):
    def test_a_seat_that_only_lights_up_for_code_wins(self):
        before = heat(3, 4, 6, [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)])
        after = heat(3, 4, 4, [(2, 3), (0, 1), (1, 0), (0, 0)])
        report, why = lh.build(before, after, top_k=3)
        self.assertEqual(why, "")
        self.assertEqual([(one["layer"], one["expert"]) for one in report["seats"]],
                         [(2, 3), (1, 0), (0, 1)])
        self.assertEqual([one["gain"] for one in report["seats"]], [7, 2, 0])
        self.assertEqual(report["seats"][0]["rank_before"], -1)
        self.assertEqual(report["mode"], "before_after")

    def test_a_pair_that_cooled_out_is_not_a_candidate(self):
        before = heat(3, 4, 4, [(0, 0), (0, 1), (0, 2), (0, 3)])
        after = heat(3, 4, 3, [(0, 1), (0, 2), (0, 3)])
        report, _ = lh.build(before, after, top_k=3)
        self.assertNotIn((0, 0), [(one["layer"], one["expert"]) for one in report["seats"]])

    def test_two_shapes_are_not_a_pair(self):
        _report, why = lh.build(heat(3, 4, 4, [(0, 0), (0, 1), (0, 2), (0, 3)]),
                                heat(4, 4, 4, [(0, 0), (0, 1), (0, 2), (0, 3)]), top_k=2)
        self.assertIn("different shapes", why)


class FailClosed(unittest.TestCase):
    def test_an_answer_that_ranked_nothing_refuses(self):
        _report, why = lh.build(heat(3, 4, 0, []), top_k=1)
        self.assertIn("ranked=0", why)
        _report, why = lh.build(heat(3, 4, 2, [(0, 0), (0, 1)]), heat(3, 4, 0, []), top_k=1)
        self.assertIn("ranked=0", why)

    def test_fewer_ranked_seats_than_top_k_refuses(self):
        _report, why = lh.build(heat(3, 4, 5, [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0)]), top_k=8)
        self.assertIn("--top-k asked for 8", why)

    def test_a_404_answer_refuses(self):
        _report, why = lh.build({"error": {"message": "this model saves no profile"}}, top_k=1)
        self.assertIn("refused the heat", why)


class CommandLine(unittest.TestCase):
    def test_a_run_writes_the_seat_table_and_a_dry_run_does_not(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        before = os.path.join(room, "before.json")
        out = os.path.join(room, "seats.json")
        with open(before, "w", encoding="utf-8") as fh:
            json.dump(heat(3, 4, 8, [(2, 1), (2, 0), (0, 3), (1, 2), (2, 2), (0, 0), (1, 1), (1, 3)]), fh)
        rc = lh.main(["--heat", before, "--top-k", "8", "--dry-run", "--out", out])
        self.assertEqual(rc, 0)
        self.assertFalse(os.path.exists(out))
        rc = lh.main(["--heat", before, "--top-k", "8", "--out", out])
        self.assertEqual(rc, 0)
        with open(out, encoding="utf-8") as fh:
            doc = json.load(fh)
        self.assertEqual(len(doc["seats"]), 8)
        self.assertEqual(doc["seats"][0]["layer"], 2)

    def test_a_refusal_answers_a_reason_and_writes_nothing(self):
        room = _tmp()
        self.addCleanup(_cleanup, room)
        before = os.path.join(room, "before.json")
        out = os.path.join(room, "seats.json")
        with open(before, "w", encoding="utf-8") as fh:
            json.dump({"error": {"message": "no profile"}}, fh)
        self.assertEqual(lh.main(["--heat", before, "--top-k", "8", "--out", out]), 1)
        self.assertFalse(os.path.exists(out))
        self.assertEqual(lh.main(["--top-k", "8"]), 2)
        self.assertEqual(lh.main(["--heat", before, "--top-k", "0"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
