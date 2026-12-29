"""Step 8b-3 - the difference ledger re-read inside a process that is already answering, and the activation tap's
window book.  Two control lines (sfnx.cpp's L2FOLD and L8TAP, behind POST /v1/l2/fold and POST /v1/l8/tap), the
columns that say a difference *fired* rather than merely being registered, and the OFF contract: a run that never
armed FNX_PF_DELTA_FOLD with a wired tier has no ledger to swap, refuses in front of the engine, and moves nothing.

What this step exists to end is a restart.  A distilled LOWRANK_DELTA used to be readable exactly once per process
(engine.cu's NatState::fold_src_done), so the desk run of 2026-12-28 booted a third engine to fold the row it had
just written (logs/tmp/s8b2_pilot/strata-tp.log:2458); and the tap that feeds the solver latched itself off the
first time the dynamic tier moved a seat, which is how a run went from 555 rows per card to 3
(logs/work.log:20211-20215).  Both are now questions a live server can answer: `fired` / `fired_rows`, and a window
that can be handed over.  No GPU, no model: the engine is the mock.

    python -m unittest serve.test_l2_fold_hot_reload -v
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
from serve.server import (ByteTokenizer, EngineDied, FOLD_ANSWER_PREFIXES, Service, StrataEngine,  # noqa: E402
                          TAP_ANSWER_PREFIXES, serve)
from serve.test_l2_tier import PROMISED  # the 18 keys GET /v1/l2/status has always promised  # noqa: E402
from serve.test_lifecycle import ResidentEngine  # noqa: E402

# what tools/sfnx.cpp answers for a ledger that holds one seat's difference and for a tier that has added it.  The
# pair of columns at the end is the whole point of the step: `rows=1 noted=1` on its own is a door, and
# `fired=57 fired_rows=190` is the answer moving (logs/work.log:20217-20220 is the run that had to read two logs to
# find out which of the two it had).
FOLD_STATUS_LINE = ("L2FOLD ok=1 action=status armed=1 off=0 gen=0 rows=1 noted=1 seats=1 nonzero=1 zero=0 bases=1 "
                    "masks=0 fired=57 fired_rows=190\n")
FOLD_RELOAD_LINE = ("L2FOLD ok=1 action=reload armed=1 off=0 gen=1 rows=1 noted=1 seats=1 nonzero=1 zero=0 bases=1 "
                    "masks=0 fired=61 fired_rows=204 took_ms=2\n")
# ... and a reload the engine attempted and refused: the door was open, so it answered with every column and its own
# sentence last, and the tier is left on the ledger it had (gen unmoved).
FOLD_REFUSED_LINE = ("L2FOLD ok=0 action=reload armed=1 off=0 gen=0 rows=0 noted=0 seats=0 nonzero=0 zero=0 bases=0 "
                     "masks=0 fired=0 fired_rows=0 took_ms=1 why=the tier would not hand its fold registry back: a "
                     "table refused to be written, so nothing was swapped\n")
FOLD_OFF_LINE = "ERR L2FOLD: FNX_PF_DELTA_FOLD is off: this run folds nothing, so it has no ledger to read\n"

# Step 8b-5: the same two lines as the current sfnx.cpp answers them.  The pair at the end is the decode half of the
# same question -- `fired` counts the additions a *prompt* pass sent out, and a run whose prompt folded while the
# tokens of the answer ran on the mother's weights read as a success (logs/work.log:20505-20510).  `dec_fired` /
# `dec_fired_rows` are appended behind the columns Step 8b-3 promised (`arena_seats` / `no_mirror`) and ahead of
# `took_ms`, so a reader that stops at what it knows sees the line it always saw (src/l2_pf.hpp, sfnx.cpp:247-252).
FOLD_STATUS_LINE_DEC = ("L2FOLD ok=1 action=status armed=1 off=0 gen=0 rows=1 noted=1 seats=1 nonzero=1 zero=0 "
                        "bases=1 masks=0 fired=57 fired_rows=190 arena_seats=1 no_mirror=0 dec_fired=312 "
                        "dec_fired_rows=1248\n")
FOLD_RELOAD_LINE_DEC = ("L2FOLD ok=1 action=reload armed=1 off=0 gen=1 rows=1 noted=1 seats=1 nonzero=1 zero=0 "
                        "bases=1 masks=0 fired=61 fired_rows=204 arena_seats=1 no_mirror=0 dec_fired=312 "
                        "dec_fired_rows=1248 took_ms=64\n")

TAP_STATUS_LINE = ("L8TAP ok=1 action=status armed=1 broken=0 gen=2 cap=2048 records=1036 tier_records=0 seats=1 "
                   "out=/run/tap seat_0=24:370:518:1530 file_0=/run/tap/l8tap-dim2560-g2-card0.bin "
                   "file_1=/run/tap/l8tap-dim2560-g2-card1.bin\n")
TAP_ROTATE_LINE = ("L8TAP ok=1 action=rotate closed=1036 armed=1 broken=0 gen=2 cap=2048 records=1036 tier_records=0 "
                   "seats=1 out=/run/tap seat_0=24:370:518:1530 file_0=/run/tap/l8tap-dim2560-g2-card0.bin "
                   "next_gen=3 next_file_0=/run/tap/l8tap-dim2560-g3-card0.bin\n")

PROMISED_FOLD = ("action", "armed", "bases", "fired", "fired_rows", "gen", "masks", "nonzero", "noted", "off",
                 "rows", "seats", "status", "ok", "took_ms", "dec_fired", "dec_fired_rows")


class EngineLines(unittest.TestCase):
    """What StrataEngine writes for the ledger and the tap, and how the answer or the refusal comes back."""

    def ask(self, call, reply=FOLD_STATUS_LINE):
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

    def test_status_moves_nothing_and_asks_for_the_book(self):
        sent, out = self.ask(lambda e: e.l2_fold())
        self.assertEqual(sent, "L2FOLD action=status\n")
        self.assertTrue(out["ok"])
        self.assertEqual((out["rows"], out["noted"], out["nonzero"], out["zero"]), (1, 1, 1, 0))
        self.assertEqual((out["fired"], out["fired_rows"]), (57, 190), "the fired columns are the verdict")
        self.assertEqual(out["gen"], 0)

    def test_a_reload_names_the_ledger_as_one_word(self):
        sent, out = self.ask(lambda e: e.l2_fold("reload", "/run/fold_source_online.txt"), reply=FOLD_RELOAD_LINE)
        self.assertEqual(sent, "L2FOLD action=reload ledger=/run/fold_source_online.txt\n")
        self.assertEqual(out["gen"], 1)                       # the registry moved: reload 1 of this process
        self.assertEqual(out["took_ms"], 2)                   # milliseconds, which is the whole argument

    def test_no_ledger_is_the_way_back(self):
        sent, _ = self.ask(lambda e: e.l2_fold("reload"), reply=FOLD_RELOAD_LINE)
        self.assertEqual(sent, "L2FOLD action=reload\n", "an empty ledger asks for what the run booted with")

    def test_a_path_with_a_space_never_reaches_the_engine_as_a_half_name(self):
        with self.assertRaises(ValueError):
            self.ask(lambda e: e.l2_fold("reload", "/run/fold source.txt"))

    def test_an_action_the_command_does_not_take_is_refused_before_the_wire(self):
        for bad in ("swap", "rotate"):
            with self.assertRaises(ValueError):
                self.ask(lambda e: e.l2_fold(bad))

    def test_a_refusal_comes_back_as_the_engines_own_sentence(self):
        with self.assertRaises(ValueError) as caught:
            self.ask(lambda e: e.l2_fold(), reply=FOLD_OFF_LINE)
        self.assertEqual(str(caught.exception), "L2FOLD: FNX_PF_DELTA_FOLD is off: this run folds nothing, so it "
                                                "has no ledger to read")

    def test_a_refused_reload_keeps_every_column_and_leaves_the_generation_alone(self):
        sent, out = self.ask(lambda e: e.l2_fold("reload"), reply=FOLD_REFUSED_LINE)
        self.assertEqual(sent, "L2FOLD action=reload\n")
        self.assertFalse(out["ok"])
        self.assertEqual(out["gen"], 0)                       # the ledger it booted with, one byte
        self.assertEqual((out["fired"], out["fired_rows"]), (0, 0))
        self.assertIn("would not hand its fold registry back", out["why"])

    def test_the_decode_columns_come_back_as_their_own_pair(self):
        """`fired` is the prompt pass and `dec_fired` is the tokens being written (Step 8b-5, src/l2_pf.hpp's
        dec_fold_fired / dec_fold_fired_rows).  Two numbers, not one: the desk run of 2026-12-29 had `fired 720`
        beside a `dec_fired` that did not exist, and the answer an operator reads has to say which half moved."""
        _, out = self.ask(lambda e: e.l2_fold(), reply=FOLD_STATUS_LINE_DEC)
        self.assertEqual((out["fired"], out["fired_rows"]), (57, 190))
        self.assertEqual((out["dec_fired"], out["dec_fired_rows"]), (312, 1248),
                         "one per low-rank launch, and the rows it covered beside it")
        self.assertEqual(out["arena_seats"], 1, "the columns Step 8b-3 promised are still in their place")
        _, moved = self.ask(lambda e: e.l2_fold("reload", "/run/fold_source_online.txt"), reply=FOLD_RELOAD_LINE_DEC)
        self.assertEqual((moved["dec_fired"], moved["gen"], moved["took_ms"]), (312, 1, 64),
                         "a hot swap answers with the decode half it just armed, in the same reply")

    def test_a_stage_that_predates_the_decode_columns_reports_nothing(self):
        """An engine older than Step 8b-5 answers the same line without them, and the walk simply has no such key -
        which tools/l8b2_online_idle.py reads as "not reported", not as a zero and not as a failure."""
        _, out = self.ask(lambda e: e.l2_fold())
        self.assertNotIn("dec_fired", out)
        self.assertNotIn("dec_fired_rows", out)

    def test_the_tap_reads_the_window_it_closed_and_names_the_one_it_opened(self):
        sent, out = self.ask(lambda e: e.l8_tap("rotate"), reply=TAP_ROTATE_LINE)
        self.assertEqual(sent, "L8TAP action=rotate\n")
        self.assertTrue(out["ok"])
        self.assertEqual(out["closed"], 1036)                 # the rows the solver came for
        self.assertEqual(out["gen"], 2)
        self.assertEqual(out["next_gen"], 3)
        self.assertEqual(out["file_0"], "/run/tap/l8tap-dim2560-g2-card0.bin")
        self.assertEqual(out["next_file_0"], "/run/tap/l8tap-dim2560-g3-card0.bin",
                         "a runner that read the wrong name would train on an empty leaf")
        self.assertEqual(out["seat_0"], "24:370:518:1530")

    def test_a_tap_answer_that_cannot_rotate_says_why(self):
        with self.assertRaises(ValueError) as caught:
            self.ask(lambda e: e.l8_tap("spin"))
        self.assertEqual(str(caught.exception), "action: status or rotate")
        # a hand-over the engine attempted and turned away is an answer, not a wire error: every column arrives and
        # says why, exactly as a refused ledger swap does (the endpoint answers 503 with the columns it kept).
        _, out = self.ask(lambda e: e.l8_tap("rotate"),
                          reply="L8TAP ok=0 action=rotate armed=0 why=FNX_TAP_SPEC named no seat\n")
        self.assertFalse(out["ok"])
        self.assertEqual(out["armed"], 0)
        self.assertIn("named no seat", out["why"])
        self.assertNotIn("next_gen", out, "no window closed, so no next generation to name")

    def test_the_answer_words_are_the_side_queue_and_never_a_token(self):
        self.assertEqual(FOLD_ANSWER_PREFIXES, ("L2FOLD ", "ERR L2FOLD:"))
        self.assertEqual(TAP_ANSWER_PREFIXES, ("L8TAP ", "ERR L8TAP:"))
        self.assertEqual(StrataEngine._l2_parse("L2FOLD ok=1 fired=3\n", "L2FOLD ")["fired"], 3)

    def test_an_engine_that_ends_mid_reload_is_an_engine_died(self):
        e = StrataEngine("missing-executable", [], lazy=True)
        e.proc = mock.Mock()
        e.proc.poll.return_value = None
        e.ended = False
        e.wlock = threading.Lock()
        e.proc.stdin = mock.Mock()
        e.proc.stdin.write.side_effect = lambda text: e._l2_queue().put(None)
        with self.assertRaises(EngineDied):
            e.l2_fold("reload")
        with self.assertRaises(EngineDied):
            e.l8_tap("rotate")


class FoldEngine(ResidentEngine):
    """The resident test engine with a fold ledger and a tap window it can hand over.

    Three INFO words, because that is how sfnx says which doors exist (tools/sfnx.cpp): `l2_fold=1` is
    FNX_PF_DELTA_FOLD, `l2_fold_wired=1` is the tier actually reading it (l2_pf.cu:841-846 turns the fold off by
    itself without FNX_PF_DELTA_SWAP), and `l8_tap=1` is FNX_TAP_SPEC naming seats.  A run that noted a row while the
    tier declined the optimization is the 2026-12-28 desk case, and `wired=False` reproduces it."""

    def __init__(self, tok, door=True, wired=True, tap=True, raise_why="", refuse_why=""):
        super().__init__(tok)
        if door:
            self.info["l2_fold"] = 1
        if wired:
            self.info["l2_fold_wired"] = 1
        if tap:
            self.info["l8_tap"] = 1
        self.door, self.wired, self.tap = door, wired, tap
        self.raise_why, self.refuse_why = raise_why, refuse_why
        self.gen, self.fired, self.fired_rows = 0, 57, 190
        # Step 8b-5: the tier answers a decode pair beside the prompt pair (sfnx.cpp:247-252), and this engine answers
        # what sfnx writes -- a ledger that notes one seat has a decode half the moment an answer is written.
        self.dec_fired, self.dec_fired_rows = 312, 1248
        self.tap_gen, self.tap_records, self.closes = 2, 1036, 0
        self.asks: list = []

    def l2_fold(self, action: str = "status", ledger: str = "", timeout: float = 30.0) -> dict:
        self.asks.append(("fold", action, ledger, timeout))
        if not self.door:
            raise ValueError("FNX_PF_DELTA_FOLD is off: this run folds nothing, so it has no ledger to read")
        if self.raise_why:
            raise ValueError(self.raise_why)
        book = {"ok": True, "action": action, "armed": 1, "off": 0, "gen": self.gen, "rows": 1, "noted": 1,
                "seats": 1, "nonzero": 1, "zero": 0, "bases": 1, "masks": 0, "fired": self.fired,
                "fired_rows": self.fired_rows, "arena_seats": 1, "no_mirror": 0, "dec_fired": self.dec_fired,
                "dec_fired_rows": self.dec_fired_rows}
        if action != "reload":
            return book
        if self.refuse_why:
            return {**book, "ok": False, "rows": 0, "noted": 0, "seats": 0, "nonzero": 0, "bases": 0, "took_ms": 1,
                    "why": self.refuse_why}
        self.gen += 1
        self.fired, self.fired_rows = self.fired + 4, self.fired_rows + 14
        self.dec_fired, self.dec_fired_rows = self.dec_fired + 96, self.dec_fired_rows + 384
        return {**book, "gen": self.gen, "fired": self.fired, "fired_rows": self.fired_rows,
                "dec_fired": self.dec_fired, "dec_fired_rows": self.dec_fired_rows, "took_ms": 2}

    def l8_tap(self, action: str = "status", timeout: float = 30.0) -> dict:
        self.asks.append(("tap", action, timeout))
        if not self.tap:
            raise ValueError("this process has no tap: FNX_TAP_SPEC named no seat")
        if self.raise_why:
            raise ValueError(self.raise_why)
        if action != "rotate":
            return {"ok": True, "action": "status", "armed": 1, "broken": 0, "gen": self.tap_gen, "cap": 2048,
                    "records": self.tap_records, "tier_records": 0, "seats": 1, "out": "/run/tap",
                    "seat_0": "24:370:518:1530", "file_0": "/run/tap/l8tap-dim2560-g2-card0.bin"}
        closed, self.closes = self.tap_records, self.closes + 1
        self.tap_gen += 1
        self.tap_records = 0
        return {"ok": True, "action": "rotate", "closed": closed, "armed": 1, "broken": 0, "gen": self.tap_gen - 1,
                "cap": 2048, "records": closed, "tier_records": 0, "seats": 1, "out": "/run/tap",
                "seat_0": "24:370:518:1530", "file_0": "/run/tap/l8tap-dim2560-g2-card0.bin",
                "next_gen": self.tap_gen, "next_file_0": "/run/tap/l8tap-dim2560-g3-card0.bin"}


class Http(unittest.TestCase):
    """POST /v1/l2/fold and POST /v1/l8/tap over the mock: the swap, the shut door, and the LLM beside it."""

    def setUp(self, engine=None):
        tok = ByteTokenizer()
        self.engine = engine if engine is not None else FoldEngine(tok)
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

    def fold(self, **body):
        return self.request("/v1/l2/fold", body)

    def tap(self, **body):
        return self.request("/v1/l8/tap", body)

    # ------------------------------------------------------------------ the swap, and the proof it fired
    def test_a_status_ask_answers_with_the_fired_columns(self):
        code, body = self.fold()
        self.assertEqual(code, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["status"], "ok")
        for key in PROMISED_FOLD:
            self.assertIn(key, body)
        self.assertEqual((body["fired"], body["fired_rows"]), (57, 190))
        self.assertEqual(self.engine.asks, [("fold", "status", "", Service.fold_wait_s)])

    def test_a_reload_swaps_the_ledger_and_the_counters_move_in_the_same_reply(self):
        before = self.fold()[1]
        code, body = self.fold(action="reload", ledger="/run/fold_source_online.txt")
        self.assertEqual(code, 200)
        self.assertEqual(self.engine.asks[-1], ("fold", "reload", "/run/fold_source_online.txt",
                                                Service.fold_wait_s))
        self.assertEqual((body["gen"], before["gen"]), (1, 0), "one reload boundary, counted by the tier")
        self.assertGreater(int(body["fired"]), int(before["fired"]))
        self.assertLessEqual(float(body["took_ms"]), 50.0, "a hot swap is milliseconds; a boot is not")

    def test_the_decode_half_rises_beside_the_prompt_half(self):
        """One swap arms both halves, and the reply carries both counts (src/l2_dec.cu's fold_window, which adds the
        same tab the prompt pass adds at l2_pf.cu:2877).  A reload that moved `fired` and left `dec_fired` flat is
        the shape that read as a success on 2026-12-29 at `fired 720`, so the two are asserted apart."""
        before = self.fold()[1]
        code, body = self.fold(action="reload", ledger="/run/fold_source_online.txt")
        self.assertEqual(code, 200)
        self.assertGreater(int(body["fired"]), int(before["fired"]))
        self.assertGreater(int(body["dec_fired"]), int(before["dec_fired"]),
                           "the tokens of an answer are the half an operator wants smarter")
        self.assertGreater(int(body["dec_fired_rows"]), int(before["dec_fired_rows"]))

    def test_an_ask_with_no_ledger_is_the_way_back(self):
        self.fold(action="reload", ledger="/run/fold_source_online.txt")
        code, body = self.fold(action="reload")
        self.assertEqual(code, 200)
        self.assertEqual(self.engine.asks[-1][2], "", "no ledger named is the boot's own answer")

    def test_a_refused_reload_is_a_503_that_keeps_the_columns(self):
        self.engine.refuse_why = ("the tier would not hand its fold registry back: a table refused to be written, "
                                  "so nothing was swapped")
        code, body = self.fold(action="reload", ledger="/run/bad.manifest")
        self.assertEqual(code, 503)
        self.assertIn("would not hand its fold registry back", body["error"]["message"])
        self.assertFalse(body["ok"])
        self.assertEqual(body["gen"], 0)              # the ledger it booted with, still standing
        self.assertEqual(body["fired"], 57)

    def test_an_unloaded_engine_reads_no_ledger(self):
        self.engine.loaded = False
        code, body = self.fold()
        self.assertEqual(code, 400)
        self.assertIn("not loaded", body["error"]["message"])
        self.assertEqual(self.engine.asks, [])

    # ------------------------------------------------------------------ the OFF contract
    def test_a_run_without_the_fold_word_is_refused_in_front_of_the_engine(self):
        for word in ("l2_fold", "l2_fold_wired"):
            self.engine.info.pop(word, None)
            code, body = self.fold()
            self.assertEqual(code, 400, "%s is the word that arms the door" % word)
            self.assertIn("FNX_PF_DELTA_FOLD", body["error"]["message"])
            self.assertEqual(self.engine.asks, [])
            self.engine.info[word] = 1

    def test_a_ledger_noted_but_a_tier_not_wired_refuses_the_ask(self):
        """The 2026-12-28 desk case: the engine noted a row and the tier printed `fnx: l2pf: fold: off` beside it
        (logs/work.log:20217-20220).  One INFO word would have called that a fold; two words say what it is."""
        self.engine.info["l2_fold_wired"] = 0
        code, body = self.fold()
        self.assertEqual(code, 400)
        self.assertIn("FNX_L2_PF", body["error"]["message"])
        self.assertEqual(self.engine.asks, [])

    def test_a_body_that_names_an_action_the_line_does_not_take_never_reaches_the_engine(self):
        code, body = self.fold(action="swap")
        self.assertEqual(code, 400)
        self.assertIn("status", body["error"]["message"])
        self.assertEqual(self.engine.asks, [])
        code, body = self.tap(action="reload")
        self.assertEqual(code, 400)
        self.assertIn("rotate", body["error"]["message"])
        self.assertEqual(self.engine.asks, [])

    def test_a_ledger_with_a_space_is_refused_as_a_path_problem(self):
        code, body = self.fold(action="reload", ledger="/run/fold source.txt")
        self.assertEqual(code, 400)
        self.assertIn("no spaces", body["error"]["message"])
        self.assertEqual(self.engine.asks, [])

    def test_a_null_ledger_is_the_plain_way_back(self):
        code, _ = self.fold(action="reload", ledger=None)
        self.assertEqual(code, 200)
        self.assertEqual(self.engine.asks[-1][2], "")

    def test_a_tap_that_was_never_armed_says_so_instead_of_rotating_nothing(self):
        self.engine.tap = False
        code, body = self.tap(action="rotate")
        self.assertEqual(code, 400)
        self.assertIn("FNX_TAP_SPEC", body["error"]["message"])

    # ------------------------------------------------------------------ the tap's windows
    def test_a_rotate_hands_over_a_window_and_names_the_leaves_both_sides_of_it(self):
        code, body = self.tap(action="rotate")
        self.assertEqual(code, 200)
        self.assertEqual(body["closed"], 1036, "the rows this cycle came to distil")
        self.assertEqual((body["gen"], body["next_gen"]), (2, 3))
        self.assertEqual(body["file_0"], "/run/tap/l8tap-dim2560-g2-card0.bin")
        self.assertEqual(body["next_file_0"], "/run/tap/l8tap-dim2560-g3-card0.bin")
        self.assertEqual(self.engine.asks[-1], ("tap", "rotate", Service.fold_wait_s))

    def test_a_status_ask_is_a_poll_and_never_queues_behind_a_streaming_answer(self):
        with self.svc.fifo:                       # a request inside the engine
            self.assertEqual(self.tap()[0], 200)  # read the book: nothing moves, nobody waits
            self.assertEqual(self.fold()[0], 200)
            # a swap is an exchange, so it queues: with no patience at all, a request in the engine answers 409
            self.assertEqual(self.fold(action="reload", timeout_s=0)[0], 409)
            self.assertEqual(self.tap(action="rotate", timeout_s=0)[0], 409)
            self.assertEqual(self.engine.closes, 0)

    def test_only_json_from_a_trusted_page_moves_the_ledger(self):
        self.assertEqual(self.request("/v1/l2/fold", {}, {"Origin": "https://other.example"})[0], 403)
        self.assertEqual(self.request("/v1/l8/tap", {}, {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.engine.asks, [])

    def test_the_tiers_status_keeps_exactly_the_keys_it_always_had(self):
        """Two new control lines, and GET /v1/l2/status still answers the 18 keys it has always answered - the fold
        and the tap are their own doors, not new words on somebody else's view."""
        code, body = self.request("/v1/l2/status")
        self.assertEqual(code, 200)
        self.assertEqual(sorted(body), sorted(PROMISED))
        self.fold(action="reload", ledger="/run/fold_source_online.txt")
        self.tap(action="rotate")
        self.assertEqual(sorted(self.request("/v1/l2/status")[1]), sorted(PROMISED))


if __name__ == "__main__":
    unittest.main()
