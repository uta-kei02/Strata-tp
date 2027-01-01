"""Step 8z Phase O2 - the L3 copy-on-write overlay behind POST /v1/l3/cow.

One control line (tools/sfnx.cpp:1599's L3COW -> Engine::l3_cow, src/engine.cu:2904) and one HTTP door.  The overlay
is how an expert row distilled AFTER this engine booted reaches the cards without a restart and without touching the
original GGUF or a single .bank128: every tier is answered from one pinned revision table instead (src/l3_cow.hpp),
through the one supply point src/expert_fill.hpp:209 - so the L3 pool, the L2 banks' fill_seats(), the prefill cut
and the L1 host pairs all follow a revision without ever learning the word.

What this test owns, because a GPU and a model own the bytes:

  * the control line's shape - four actions, paths and `row=card:layer:expert` as one word each, and a refusal that
    comes back as the engine's own sentence rather than as a wire error;
  * the OFF contract - FNX_L3_COW_MIB unset is 0 is "this run pins nothing", so the endpoint refuses in front of the
    engine and nothing moves (the same two-word INFO discipline Step 8b-3 learned the hard way);
  * the busy contract - an install that lands while a 128 MiB bank is still lent to the growth loop is a 409, not a
    500: src/l2_naturalize.hpp:609's quiet boundary said "not yet", the table is exactly as it was, and a runner can
    come back after its lease is home;
  * that a status ask is a poll and an install is an exchange - a request inside the engine never blocks the first
    and does block the second, which is how a loop can watch an overlay it is about to change.

No GPU, no model: the engine is the mock.

    python -m unittest serve.test_l3_cow_api -v
"""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, COW_ANSWER_PREFIXES, EngineDied, Service, StrataEngine,  # noqa: E402
                          serve)
from serve.test_l2_tier import PROMISED  # the 18 keys GET /v1/l2/status has always promised  # noqa: E402
from serve.test_lifecycle import ResidentEngine  # noqa: E402

# What tools/sfnx.cpp answers for a table armed with FNX_L3_COW_MIB=4096 that nothing has landed on yet.  `on=1` is
# what src/engine.cu:2917 prints beside the ceiling; `storage=page_locked` is the one-word form of the allocator's
# log spelling ("page-locked (cudaHostAlloc)") -- a control line value may not hold a space, because the reader cuts
# the line on spaces.  `unclaimed_gib` is what fnx::mem::plan() has NOT yet counted (src/tp_opt.hpp's note_cow).
COW_STATUS_LINE = ("L3COW ok=1 action=status on=1 ceiling_mib=4096 pinned_mib=0 rows=0 installs=0 reverts=0 "
                   "refused=0 gen=0 unclaimed_gib=4.00 storage=page_locked\n")
COW_EMPTY_LINE = ("L3COW ok=1 action=status on=1 ceiling_mib=4096 pinned_mib=0 rows=0 installs=0 reverts=0 "
                  "refused=1 gen=0 unclaimed_gib=4.00 storage=none_bound\n")
COW_INSTALL_LINE = "L3COW ok=1 action=install rows=2 gen=1 pinned_mib=12 pairs=2 first_tier_seats=1 arena_rows=1\n"
# An install that landed but could not move one seat: the seat's host block belongs to a park, so only the published
# pair moved.  The note is prose (engine.cu:2988), so it has to survive as one field and not as five empty ones.
COW_NOTED_LINE = ("L3COW ok=1 action=install rows=1 gen=2 pinned_mib=18 pairs=1 first_tier_seats=0 arena_rows=0 "
                  "note=a park owns this seat's host block, so only the published pair moved\n")
COW_REVERT_LINE = "L3COW ok=1 action=revert rows=1 gen=3 pinned_mib=6 pairs=1 first_tier_seats=1 arena_rows=1\n"
COW_REVERT_ALL_LINE = "L3COW ok=1 action=revert_all rows=2 gen=4 pinned_mib=0 pairs=2 first_tier_seats=2 arena_rows=2\n"
# The boundary not quiet yet (a bank the growth loop still holds).  Nothing moved, and the table is where it was.
COW_LEASE_LINE = "L3COW ok=0 why=not a quiet boundary: a bank is leased out\n"
# A ceiling that is full is a different refusal: the run has the door, the change simply does not fit.
COW_FULL_LINE = "L3COW ok=0 why=these rows need 1.20 GiB of a 0.50 GiB ceiling, so nothing was pinned\n"
# And the shut door: a run with FNX_L3_COW_MIB unset does not take the line at all.
COW_OFF_LINE = "ERR L3COW: FNX_L3_COW_MIB is 0: this run pins no revised rows, so it has no overlay to read\n"


class EngineLines(unittest.TestCase):
    """What StrataEngine writes for the overlay, and how the answer or the refusal comes back."""

    def ask(self, call, reply=COW_STATUS_LINE):
        e = StrataEngine("missing-executable", [], lazy=True)
        e.proc = mock.Mock()
        e.proc.poll.return_value = None
        e.ended = False
        e.wlock = threading.Lock()
        sent: list = []

        def wire(text):
            sent.append(text)
            e._l2_queue().put(reply)        # the same side queue the tier's and the catalog's lines ride

        e.proc.stdin = mock.Mock()
        e.proc.stdin.write.side_effect = wire
        out = call(e)                       # the write has to land before the line can be read back
        return "".join(sent), out

    # ------------------------------------------------------------------ what the line asks for
    def test_status_moves_nothing_and_asks_for_the_book(self):
        sent, out = self.ask(lambda e: e.l3_cow())
        self.assertEqual(sent, "L3COW action=status\n")
        self.assertTrue(out["ok"])
        self.assertEqual(out["action"], "status")
        self.assertEqual(out["on"], 1, "the engine says which runs have a table at all")
        self.assertEqual(out["ceiling_mib"], 4096)
        self.assertEqual((out["pinned_mib"], out["rows"], out["gen"]), (0, 0, 0))
        self.assertEqual(out["storage"], "page_locked", "an overlay a promotion cannot DMA from is not an overlay")
        self.assertEqual(out["unclaimed_gib"], 4.0, "the RAM planner's uncounted share is on the same line")

    def test_a_table_before_any_allocator_is_bound_says_so(self):
        _, out = self.ask(lambda e: e.l3_cow(), reply=COW_EMPTY_LINE)
        self.assertEqual(out["storage"], "none_bound")
        self.assertEqual(out["refused"], 1)

    def test_an_install_names_its_two_files_as_one_word_each(self):
        sent, out = self.ask(lambda e: e.l3_cow("install", "/run/cow/o.manifest", "/run/cow/o.blob"),
                             reply=COW_INSTALL_LINE)
        self.assertEqual(sent, "L3COW action=install manifest=/run/cow/o.manifest blob=/run/cow/o.blob\n")
        self.assertTrue(out["ok"])
        self.assertEqual(out["rows"], 2, "the manifest applied as ONE change")
        self.assertEqual(out["gen"], 1)
        self.assertEqual(out["pinned_mib"], 12)
        self.assertEqual((out["pairs"], out["first_tier_seats"], out["arena_rows"]), (1 + 1, 1, 1),
                         "the host pair, the first tier and the arena all moved, or the answer would be a lie")

    def test_a_seat_that_could_not_move_is_said_and_not_swallowed(self):
        _, out = self.ask(lambda e: e.l3_cow("install", "/run/a.manifest", "/run/a.blob"), reply=COW_NOTED_LINE)
        self.assertTrue(out["ok"], "the change landed; one seat is a caveat, not a failure")
        self.assertEqual(out["note"], "a park owns this seat's host block, so only the published pair moved",
                         "the note is prose and arrives as one field")
        for junk in ("so", "only", "host", "block"):
            self.assertNotIn(junk, out, "a sentence read as k=v would park empty keys in the answer")

    def test_a_revert_names_one_seat_and_revert_all_names_none(self):
        sent, out = self.ask(lambda e: e.l3_cow("revert", row="0:12:370"), reply=COW_REVERT_LINE)
        self.assertEqual(sent, "L3COW action=revert row=0:12:370\n")
        self.assertEqual((out["action"], out["rows"], out["gen"]), ("revert", 1, 3))
        sent, out = self.ask(lambda e: e.l3_cow("revert_all"), reply=COW_REVERT_ALL_LINE)
        self.assertEqual(sent, "L3COW action=revert_all\n")
        self.assertEqual((out["rows"], out["pinned_mib"], out["gen"]), (2, 0, 4),
                         "every row back, nothing pinned")

    def test_an_install_missing_one_of_its_two_files_never_reaches_the_wire(self):
        for args in (("install", "/run/o.manifest", ""), ("install", "", "/run/o.blob"),
                     ("install", None, None)):
            with self.subTest(args=args):
                with self.assertRaises(ValueError) as caught:
                    self.ask(lambda e: e.l3_cow(*args))
                self.assertIn("manifest", str(caught.exception))

    def test_a_revert_without_a_seat_never_reaches_the_wire(self):
        with self.assertRaises(ValueError) as caught:
            self.ask(lambda e: e.l3_cow("revert"))
        self.assertIn("card:layer:expert", str(caught.exception))

    def test_a_path_with_a_space_never_reaches_the_engine_as_a_half_name(self):
        for kwargs in ({"manifest": "/run/cow/o o.manifest"}, {"blob": "/run/cow/o blob"},
                       {"row": "0:12 370"}):
            with self.subTest(**kwargs):
                with self.assertRaises(ValueError) as caught:
                    self.ask(lambda e: e.l3_cow("install" if "row" not in kwargs else "revert", **kwargs))
                self.assertIn("no spaces", str(caught.exception))

    def test_an_action_the_command_does_not_take_is_refused_before_the_wire(self):
        for bad in ("swap", "reload", "rotate", "install_all"):
            with self.subTest(action=bad):
                with self.assertRaises(ValueError):
                    self.ask(lambda e: e.l3_cow(bad))
        # an empty action is `status`, exactly as an empty ledger is the boot's own fold: a poll is the answer to a
        # half-written ask, never an error a runner has to read
        sent, _ = self.ask(lambda e: e.l3_cow(""))
        self.assertEqual(sent, "L3COW action=status\n")

    # ------------------------------------------------------------------ how a refusal comes back
    def test_a_boundary_that_is_not_quiet_comes_back_as_the_engines_own_sentence(self):
        _, out = self.ask(lambda e: e.l3_cow("install", "/run/a.manifest", "/run/a.blob"), reply=COW_LEASE_LINE)
        self.assertFalse(out["ok"])
        self.assertEqual(out["why"], "not a quiet boundary: a bank is leased out")
        for moved in ("rows", "gen", "pairs"):
            self.assertNotIn(moved, out, "nothing moved, so the answer must not claim a number for it")

    def test_a_ceiling_that_is_full_is_a_refusal_with_its_own_why(self):
        _, out = self.ask(lambda e: e.l3_cow("install", "/run/big.manifest", "/run/big.blob"), reply=COW_FULL_LINE)
        self.assertFalse(out["ok"])
        self.assertIn("ceiling", out["why"])

    def test_a_run_without_the_knob_answers_the_shut_door(self):
        with self.assertRaises(ValueError) as caught:
            self.ask(lambda e: e.l3_cow(), reply=COW_OFF_LINE)
        self.assertIn("FNX_L3_COW_MIB is 0", str(caught.exception))

    def test_the_answer_words_are_the_side_queue_and_never_a_token(self):
        self.assertEqual(COW_ANSWER_PREFIXES, ("L3COW ", "ERR L3COW:"))
        self.assertEqual(StrataEngine._l2_parse("L3COW ok=1 rows=2\n", "L3COW ")["rows"], 2)
        # `note` is prose only for this line, so only this ask asks for it.  Read as k=v the sentence would arrive as
        # one word and a dozen empty keys; read as prose it arrives whole and pollutes nothing.
        sentence = "a park owns this seat's host block, so only the published pair moved"
        plain = StrataEngine._l2_parse(COW_NOTED_LINE.rstrip("\n"), "L3COW ")
        self.assertEqual(plain["rows"], 1, "the columns a caller knows are still the columns it gets")
        self.assertEqual(plain["note"], "a", "a caller that did not ask for prose reads one word of it")
        self.assertEqual(plain.get("so"), "", "...and the rest of the sentence becomes junk keys")
        with_prose = StrataEngine._l2_parse(COW_NOTED_LINE.rstrip("\n"), "L3COW ", ("why", "note"))
        self.assertEqual(with_prose["note"], sentence)
        self.assertEqual(with_prose["rows"], 1)
        for junk in ("so", "only", "park", "moved"):
            self.assertNotIn(junk, with_prose, "the sentence the L3COW ask asked for stays one field")

    def test_an_engine_that_ends_mid_install_is_an_engine_died(self):
        e = StrataEngine("missing-executable", [], lazy=True)
        e.proc = mock.Mock()
        e.proc.poll.return_value = None
        e.ended = False
        e.wlock = threading.Lock()
        e.proc.stdin = mock.Mock()
        e.proc.stdin.write.side_effect = lambda text: e._l2_queue().put(None)
        with self.assertRaises(EngineDied):
            e.l3_cow("install", "/run/a.manifest", "/run/a.blob")


class CowEngine(ResidentEngine):
    """The resident test engine with a pinned overlay it can install onto and hand back.

    One INFO word, because that is how sfnx says which doors exist (tools/sfnx.cpp:1851): `l3_cow=1` is printed
    exactly when FNX_L3_COW_MIB is above 0, which is the ceiling of a table that pins nothing until a row lands.  A
    run with the knob unset has no overlay to read, and `door=False` reproduces that answer.  `lease` is the growth
    loop still holding a 128 MiB bank: the quiet boundary's lease_zero condition (src/l2_naturalize.hpp:609)."""

    def __init__(self, tok, door=True, lease=False, refuse_why="", note=""):
        super().__init__(tok)
        if door:
            self.info["l3_cow"] = 1
        self.door, self.lease, self.refuse_why, self.note = door, lease, refuse_why, note
        self.ceiling_mib, self.pinned_mib = 4096, 0
        self.rows, self.installs, self.reverts, self.refused, self.gen = 0, 0, 0, 0, 0
        self.asks: list = []

    def _book(self, action):
        return {"ok": True, "action": action, "on": 1, "ceiling_mib": self.ceiling_mib,
                "pinned_mib": self.pinned_mib, "rows": self.rows, "installs": self.installs,
                "reverts": self.reverts, "refused": self.refused, "gen": self.gen,
                "unclaimed_gib": round(self.ceiling_mib / 1024.0, 2), "storage": "page_locked"}

    def l3_cow(self, action: str = "status", manifest: str = "", blob: str = "", row: str = "",
               timeout: float = 30.0) -> dict:
        self.asks.append(("cow", action, manifest, blob, row, timeout))
        if not self.door:
            raise ValueError("FNX_L3_COW_MIB is 0: this run pins no revised rows, so it has no overlay to read")
        if action == "status":
            return self._book("status")
        if self.lease:
            self.refused += 1
            return {"ok": False, "why": "not a quiet boundary: a bank is leased out"}
        if self.refuse_why:
            self.refused += 1
            return {"ok": False, "why": self.refuse_why}
        if action == "install":
            self.installs += 1
            self.gen += 1
            self.rows, self.pinned_mib = 2, 12                # two rows of 6 MiB, page-locked
            out = {**self._book("install"), "rows": 2, "gen": self.gen, "pinned_mib": 12,
                   "pairs": 2, "first_tier_seats": 1, "arena_rows": 1, "took_ms": 4}
            if self.note:
                out["note"] = self.note
            return out
        moved = self.rows if action == "revert_all" else 1
        if action == "revert_all":
            self.rows, self.pinned_mib = 0, 0
        else:
            self.rows, self.pinned_mib = self.rows - 1, max(0, self.pinned_mib - 6)
        self.reverts += 1
        self.gen += 1
        return {**self._book(action), "rows": moved, "gen": self.gen, "pairs": moved,
                "first_tier_seats": moved, "arena_rows": moved, "took_ms": 3}


class Http(unittest.TestCase):
    """POST /v1/l3/cow over the mock: the install, the lease, the shut door, and the LLM beside it."""

    def setUp(self, engine=None):
        tok = ByteTokenizer()
        self.engine = engine if engine is not None else CowEngine(tok)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve" / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.engine.loaded = True

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.engine.loaded = False

    def request(self, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path,
                                     data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            response = urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            raw = response.read()
            return response.status, (json.loads(raw) if raw[:1] in (b"{", b"[") else raw)

    def cow(self, **body):
        return self.request("/v1/l3/cow", body)

    # ------------------------------------------------------------------ the book, and a change that lands
    def test_a_status_ask_answers_with_the_ceiling_and_the_book(self):
        code, body = self.cow()
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["status"], "ok")
        self.assertEqual((body["ceiling_mib"], body["pinned_mib"], body["rows"], body["gen"]), (4096, 0, 0, 0))
        self.assertEqual(body["storage"], "page_locked")
        self.assertEqual(self.engine.asks[-1], ("cow", "status", "", "", "", Service.fold_wait_s))

    def test_an_install_names_its_files_and_reports_every_tier_it_moved(self):
        code, body = self.cow(action="install", manifest="/run/cow/o.manifest", blob="/run/cow/o.blob")
        self.assertEqual(code, 200)
        self.assertEqual(self.engine.asks[-1][1:4], ("install", "/run/cow/o.manifest", "/run/cow/o.blob"))
        self.assertEqual((body["rows"], body["gen"], body["pinned_mib"]), (2, 1, 12))
        self.assertEqual((body["pairs"], body["first_tier_seats"], body["arena_rows"]), (2, 1, 1),
                         "host pair, first tier and arena: the revision reaches all three or the word install is a lie")
        after = self.cow()[1]
        self.assertEqual((after["rows"], after["pinned_mib"]), (2, 12), "the book is the same table, not a story")

    def test_an_install_that_had_to_leave_a_seat_says_which_and_still_succeeded(self):
        self.engine.note = "a park owns this seat's host block, so only the published pair moved"
        code, body = self.cow(action="install", manifest="/run/a.manifest", blob="/run/a.blob")
        self.assertEqual(code, 200)
        self.assertEqual(body["note"], self.engine.note)

    def test_a_revert_hands_one_expert_back_and_revert_all_hands_every_one_back(self):
        self.cow(action="install", manifest="/run/a.manifest", blob="/run/a.blob")
        code, body = self.cow(action="revert", row="0:12:370")
        self.assertEqual(code, 200)
        self.assertEqual(self.engine.asks[-1][4], "0:12:370")
        self.assertEqual((body["rows"], body["pinned_mib"]), (1, 6), "one seat back to the model's own bytes")
        code, body = self.cow(action="revert_all")
        self.assertEqual(code, 200)
        self.assertEqual((body["rows"], body["pinned_mib"]), (1, 0), "the last row back, nothing pinned")
        self.assertEqual(self.cow()[1]["rows"], 0)

    # ------------------------------------------------------------------ the busy contract
    def test_an_install_behind_a_leased_bank_is_a_409_that_moved_nothing(self):
        """The growth loop's own case: a 128 MiB bank still lent out owns its rows, so the overlay refuses and says
        which of the four quiet conditions answered.  A 409 with a reason is a door to come back through; a 500 would
        read as a broken engine and a loop would give up on a table that is fine."""
        self.engine.lease = True
        code, body = self.cow(action="install", manifest="/run/a.manifest", blob="/run/a.blob")
        self.assertEqual(code, 409)
        self.assertEqual(body["error"]["type"], "model_busy")
        self.assertIn("a bank is leased out", body["error"]["message"])
        self.assertFalse(body["ok"])
        self.assertEqual((self.engine.rows, self.engine.pinned_mib, self.engine.gen), (0, 0, 0), "nothing moved")
        # ... and the same door, once the lease is home
        self.engine.lease = False
        self.assertEqual(self.cow(action="install", manifest="/run/a.manifest", blob="/run/a.blob")[0], 200)

    def test_a_row_that_does_not_fit_the_ceiling_is_a_503_with_the_engines_sentence(self):
        self.engine.refuse_why = "these rows need 1.20 GiB of a 0.50 GiB ceiling, so nothing was pinned"
        code, body = self.cow(action="install", manifest="/run/big.manifest", blob="/run/big.blob")
        self.assertEqual(code, 503)
        self.assertEqual(body["error"]["type"], "server_error")
        self.assertIn("ceiling", body["error"]["message"])
        self.assertFalse(body["ok"])
        # a refusal answers with its reason and nothing else -- no rows=, no gen= -- because it moved nothing: the
        # table itself is the witness (src/engine.cu:2907-2981 returns before any seat is touched)
        self.assertNotIn("gen", body, "a refusal that carried a generation would invite a reader to trust a number")
        self.assertEqual((self.engine.rows, self.engine.pinned_mib, self.engine.gen), (0, 0, 0))

    def test_a_status_ask_is_a_poll_and_never_queues_behind_a_streaming_answer(self):
        with self.svc.fifo:                       # a request inside the engine
            self.assertEqual(self.cow()[0], 200)  # read the book: nothing moves, nobody waits
            self.assertEqual(self.cow(action="install", manifest="/run/a.manifest", blob="/run/a.blob",
                                      timeout_s=0)[0], 409, "an exchange queues, and with no patience it answers busy")
            self.assertEqual(self.cow(action="revert_all", timeout_s=0)[0], 409)
            self.assertEqual(self.engine.installs, 0)

    def test_an_unloaded_engine_reads_no_overlay(self):
        self.engine.loaded = False
        code, body = self.cow()
        self.assertEqual(code, 400)
        self.assertIn("not loaded", body["error"]["message"])
        self.assertEqual(self.engine.asks, [])

    # ------------------------------------------------------------------ the OFF contract
    def test_a_run_without_the_word_is_refused_in_front_of_the_engine(self):
        """FNX_L3_COW_MIB unset is 0 is "this run pins no revised rows", and 0 must never mean "on by accident":
        the endpoint refuses before the wire, so a 56 GiB boot that never asked for an overlay cannot be told it has
        one -- and an operator who unset the knob mid-incident gets the shut door, not a table nobody budgeted."""
        self.engine.info.pop("l3_cow", None)
        code, body = self.cow()
        self.assertEqual(code, 400)
        self.assertIn("FNX_L3_COW_MIB", body["error"]["message"])
        self.assertEqual(self.engine.asks, [])
        for value in (0, "0"):
            self.engine.info["l3_cow"] = value
            code, body = self.cow(action="install", manifest="/run/a.manifest", blob="/run/a.blob")
            self.assertEqual(code, 400, "l3_cow=%r is the ceiling being 0, not a door" % value)
            self.assertEqual(self.engine.asks, [])

    # ------------------------------------------------------------------ the body contract
    def test_a_body_that_names_an_action_the_line_does_not_take_never_reaches_the_engine(self):
        for bad in ("swap", "reload", "rotate", 42):
            with self.subTest(action=bad):
                code, body = self.cow(action=bad)
                self.assertEqual(code, 400)
                self.assertIn("status", body["error"]["message"])
        self.assertEqual(self.engine.asks, [])
        code, _ = self.cow(action=None)                        # a null action is the poll, as everywhere else
        self.assertEqual(code, 200)
        self.assertEqual(self.engine.asks[-1][1], "status")

    def test_an_install_without_both_files_is_refused_as_an_install(self):
        for body in ({"action": "install"}, {"action": "install", "manifest": "/run/a.manifest"},
                     {"action": "install", "blob": "/run/a.blob"},
                     {"action": "install", "manifest": None, "blob": None}):
            with self.subTest(**body):
                code, answer = self.cow(**body)
                self.assertEqual(code, 400)
                self.assertIn("manifest", answer["error"]["message"])
        self.assertEqual(self.engine.asks, [])

    def test_a_revert_without_a_seat_is_refused_as_a_revert(self):
        code, body = self.cow(action="revert")
        self.assertEqual(code, 400)
        self.assertIn("card:layer:expert", body["error"]["message"])
        code, body = self.cow(action="revert", row=0)
        self.assertEqual(code, 400)
        self.assertIn("card:layer:expert", body["error"]["message"])
        self.assertEqual(self.engine.asks, [])

    def test_a_name_with_a_space_is_refused_before_the_wire(self):
        for word in ("manifest", "blob"):
            code, body = self.cow(action="install", **{word: "/run/cow/a b"})
            self.assertEqual(code, 400, word)
            self.assertIn("no spaces", body["error"]["message"])
        code, body = self.cow(action="revert", row="0:12 370")
        self.assertEqual(code, 400)
        self.assertIn("no spaces", body["error"]["message"])
        self.assertEqual(self.engine.asks, [])

    def test_a_timeout_that_is_not_seconds_is_refused(self):
        for bad in (True, "30", -1):
            with self.subTest(timeout_s=bad):
                code, body = self.cow(timeout_s=bad)
                self.assertEqual(code, 400)
                self.assertIn("timeout_s", body["error"]["message"])
        self.assertEqual(self.cow(timeout_s=None)[0], 200)
        self.assertEqual(self.cow(action="install", manifest="/run/a.manifest", blob="/run/a.blob",
                                   timeout_s=12)[1]["took_ms"], 4.0)
        self.assertEqual(self.engine.asks[-1][5], 12.0, "the operator's patience reaches the exchange, not just the HTTP")

    def test_only_json_from_a_trusted_page_moves_the_overlay(self):
        self.assertEqual(self.request("/v1/l3/cow", {}, {"Origin": "https://other.example"})[0], 403)
        self.assertEqual(self.request("/v1/l3/cow", {}, {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.engine.asks, [])

    def test_the_tiers_status_keeps_exactly_the_keys_it_always_had(self):
        """A third control line, and GET /v1/l2/status still answers the 18 keys it has always answered: the overlay
        is its own door, not new words on the tier's view."""
        code, body = self.request("/v1/l2/status")
        self.assertEqual(code, 200)
        self.assertEqual(sorted(body), sorted(PROMISED))
        self.cow(action="install", manifest="/run/a.manifest", blob="/run/a.blob")
        self.cow(action="revert_all")
        self.assertEqual(sorted(self.request("/v1/l2/status")[1]), sorted(PROMISED))


if __name__ == "__main__":
    unittest.main()
