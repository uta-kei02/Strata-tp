"""#L2 - the spare card's expert tier moved in banks while the LLM keeps answering.  The engine's three control
lines (L2STATUS / L2DEMOTE / L2PROMOTE, src/l2_banks.hpp), the shape the endpoints promise, and the states a caller
that wants the card for a draw can rely on: a partial demote, a full one, the LLM answering over L1 + L3 through it,
an ask the tier already satisfies (idempotent), the banks back, a card that will not hand its room back (503 with
the LLM unharmed), and an arena the run never banked (a 400, not a lie).  No GPU, no pack: the bank table is a mock.

    python -m unittest serve.test_l2_tier -v
"""
from __future__ import annotations

import json
import queue
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, EngineDied, Service, StrataEngine, serve  # noqa: E402
from serve.test_lifecycle import ResidentEngine  # noqa: E402

MIB = 1024 * 1024

# GET /v1/l2/status promises exactly these keys, whether or not the tier can be moved - and whether or not
# FNX_L2_BANK_CLASS is on.  The three keys that switch added (`bank_cls` / `bank_cls_hot_banks` / `bank_tenants`) are
# NOT part of this set: src/l2_banks.cu:1346 leaves them off the engine's line while the knob is off, and
# serve/server.py invents no stand-in for them, so an OFF run (the default) answers exactly these 18 keys - the same
# 18 keys a production run answers, one byte per byte.  Turning the knob on is what adds them: PROMISED_CLS below.
PROMISED = ("enabled", "state", "tier_gpu", "tier_free_mib", "bank_mib", "banks_total", "banks_active",
            "banks_demoted", "l2_pf_active", "demoted_experts", "freed_vram_bytes", "ram_delta_bytes",
            "free_mib", "free_slots", "park_rows", "mode", "last_demote_ms", "last_promote_ms")
PROMISED_CLS = PROMISED + ("bank_cls", "bank_cls_hot_banks")

ACTIVE_LINE = ("L2 ok=1 enabled=1 state=active tier_gpu=0 tier_free_mib=4100 bank_mib=128 banks_total=56 "
               "banks_active=56 banks_demoted=0 l2_pf_active=1 demoted_experts=0 freed_bytes=0 ram_bytes=0 "
               "free_mib=0 free_slots=0 park_rows=0 last_demote_ms=0 last_promote_ms=0\n")

UNBANKED_LINE = ACTIVE_LINE.replace("ok=1 enabled=1 state=active", "ok=1 enabled=0 state=unavailable").replace(
    "tier_gpu=0 tier_free_mib=4100 bank_mib=128 banks_total=56", "tier_gpu=-1 tier_free_mib=0 bank_mib=0 banks_total=0")


class BankEngine(ResidentEngine):
    """The resident test engine with the tier's bank table (src/l2_banks.hpp).  `banks` banks of `bank_mib` sit on
    the card and the coldest are at the end of the row, so a demote takes the fewest of them that reach the ask.
    What `drop_host` had dropped from L3 is parked in host RAM (a plain pageable block, never page-locked); with
    `drop_host=0` the L3 copies never left, so the bank is simply clean-dropped and a promote reads the bytes back
    from the model's own GGUF - either way there is no spill file and no swap.  `give_back` is the card's answer to
    a promote: True, False, or the MiB it is willing to hand back."""

    def __init__(self, tok, banks=56, bank_mib=128, free_mib=4100, tier_gpu=0, pf_mib=1780, experts_per_bank=8,
                 drop_host=2, ram_room_mib=1 << 20, give_back=True, may_go=None):
        super().__init__(tok)
        self.info["l2_banks"] = banks                          # the INFO line only says it when FNX_L2_BANK_MIB is on
        self.bank_mib, self.banks_total, self.tier_gpu = bank_mib, banks, tier_gpu
        self.pf_mib, self.pf_active = pf_mib, True             # the prompt path's streamed slots, part of the tier
        self.free = free_mib
        self.live = [True] * banks
        self.experts_per_bank, self.drop_host = experts_per_bank, drop_host
        self.ram_room, self.parked_mib = ram_room_mib, 0       # what may still be parked above the RAM floor
        self.give_back = give_back
        self.may_go = may_go                                   # banks the tier will not hand back (a pinned row)
        self.status_raises = False
        self.last_demote_ms = self.last_promote_ms = 0.0
        self.asks: list[tuple] = []
        self.modes: list[str] = []                             # the word each promote was asked with ("" = never asked)
        # src/l2_banks.cu's own ledger, mirrored: `rows_out` is every row this lease answers from L3 (a parked block,
        # or - with drop_host=0 - the model's own file), `seats` is the rows of it whose bank is mapped again and
        # therefore belongs to nobody yet.  Both derive from the same demote, so a restore promote moves them
        # together and an "empty" promote moves neither.
        self.rows_out, self.seats = 0, 0
        self.seat_mib = max(1, self.bank_mib // max(1, self.experts_per_bank))

    @property
    def state(self) -> str:
        if not self.banks_total:
            return "unavailable"
        if not any(self.live):
            return "demoted_l3"
        return "partial_l3" if not all(self.live) else "active"

    def _raw(self, **extra) -> dict:
        """the tier as the engine's own line reports it: the totals under the names the control line uses."""
        demoted = self.banks_total - sum(self.live)
        out = {"enabled": True, "state": self.state, "tier_gpu": self.tier_gpu, "tier_free_mib": self.free,
               "bank_mib": self.bank_mib, "banks_total": self.banks_total, "banks_active": sum(self.live),
               "banks_demoted": demoted, "l2_pf_active": self.pf_active,
               "demoted_experts": self.rows_out,
               "freed_bytes": (demoted * self.bank_mib + (0 if self.pf_active else self.pf_mib)) * MIB,
               "ram_bytes": self.parked_mib * MIB, "free_mib": self.seats * self.seat_mib,
               "free_slots": self.seats, "park_rows": self.rows_out,
               "last_demote_ms": self.last_demote_ms, "last_promote_ms": self.last_promote_ms}
        out.update(extra)
        return out

    def _mode_word(self) -> dict:
        """the word the last promote was asked with, echoed back exactly as the engine's line does (`mode=empty`).
        A status line carries no mode of its own, and neither does a caller that never learned the word."""
        return {"mode": self.modes[-1]} if self.modes and self.modes[-1] else {}

    def l2_refill(self, rows: int) -> int:
        """What the tier's own scoring does at a standstill (q2::boundary / q2::relay_picks calling
        banks::refill_parked, src/l2_offload.cu): it copies hot L3 rows into the empty seats.  Nothing outside the
        engine calls it, so a test drives it the way a decode round would - each row that lands takes one seat out
        of the ledger, and once its parked block is empty the host RAM goes with it."""
        moved = max(0, min(int(rows), self.seats, self.rows_out))
        self.seats -= moved
        self.rows_out -= moved
        self.parked_mib = max(0, self.parked_mib - moved * self.seat_mib)
        return moved

    def l2_status(self, timeout: float = 15.0) -> dict:
        if self.status_raises:
            raise ValueError("the engine did not answer the L2 command")
        return self._raw(ok=True)

    def l2_demote(self, target_free_mib: int = 0, release_mib: int | None = None, all_: bool = False,
                  allow_pf_bypass: bool = True, timeout: float = 30.0) -> dict:
        self.asks.append(("demote", target_free_mib, release_mib, all_, allow_pf_bypass, timeout))
        t0 = time.monotonic()
        live = [i for i, up in enumerate(self.live) if up and (self.may_go is None or i in self.may_go)]
        want = 0 if all_ else int(release_mib if release_mib is not None
                                  else max(0, int(target_free_mib) - self.free))
        if not all_ and want <= 0:
            return self._raw(ok=True, met=True, banks=0, experts=0, freed_mib=0, ram_mib=self.parked_mib,
                             pf_bypassed=False, free_before_mib=self.free, free_after_mib=self.free, take_ms=0.0,
                             why="the tier already has the room it was asked for")
        n = len(live) if all_ else min(len(live), max(0, -(-want // self.bank_mib)))
        take = live[len(live) - n:] if n else []
        room, pf_down = len(take) * self.bank_mib, False
        if (all_ or room < want) and allow_pf_bypass and self.pf_active:
            pf_down, room = True, room + self.pf_mib
        need = len(take) * self.bank_mib if self.drop_host else 0    # DROP_HOST=0: the L3 answer never left
        if need and need > self.ram_room - self.parked_mib:          # never trade VRAM room for an OOM
            return self._raw(ok=False, met=False, banks=0, experts=0, freed_mib=0, ram_mib=self.parked_mib,
                             pf_bypassed=False, free_before_mib=self.free, free_after_mib=self.free,
                             take_ms=round((time.monotonic() - t0) * 1000, 3),
                             why=f"host RAM will not take the bytes the cold banks hold "
                                 f"({self.ram_room - self.parked_mib} MiB above the floor, {need} MiB wanted): "
                                 f"free host RAM or accept FNX_L2_DEMOTE_ALLOW_FILE=1")
        for i in take:
            self.live[i] = False
        self.parked_mib += need
        self.rows_out += len(take) * self.experts_per_bank     # every row of a cold bank answers from L3 now
        if pf_down:
            self.pf_active = False
        before, self.free = self.free, self.free + room
        self.last_demote_ms = round((time.monotonic() - t0) * 1000, 3)
        # the ask is an increment; the free level has to clear free_before + ask, exactly as src/l2_banks.cu does
        met = all_ or self.free >= before + want
        # a partial ask that brought no bank down is a refusal (503), not a smile: that is the machine bug this file
        # was written against, and the reason has to say how many banks stayed pinned.
        if not take:
            why = ("every bank that may go is already in L3" if all_ else
                   f"no bank came down: every cold bank is crossed by a row with no L3 answer "
                   f"({sum(self.live)} of {self.banks_total} banks still resident)"
                   + ("; only the prompt path's streamed slots gave room back" if pf_down else ""))
        else:
            why = "the prompt path's streamed slots went with the cold banks" if pf_down else ""
        return self._raw(ok=all_ or met or bool(take), met=met, banks=len(take),
                         experts=len(take) * self.experts_per_bank,
                         freed_mib=room, ram_mib=self.parked_mib, pf_bypassed=pf_down, free_before_mib=before,
                         free_after_mib=self.free, take_ms=self.last_demote_ms,
                         why=why)

    def l2_promote(self, restore_mib: int | None = None, all_: bool = True, timeout: float = 30.0,
                   mode: str = "") -> dict:
        """`mode="empty"` (src/l2_banks.cu's hand-back that writes nothing): the banks are mapped again and the
        parked rows stay in L3, so the arena comes back as seats the point policy fills with whatever is hot now.
        Any other word - and every caller that predates it - restores the weights, exactly as before."""
        self.asks.append(("promote", restore_mib, all_, timeout))
        self.modes.append(str(mode or "").strip().lower())
        empty = self.modes[-1] == "empty"
        t0 = time.monotonic()
        down = [i for i, up in enumerate(self.live) if not up]
        if not down:
            return self._raw(ok=True, met=True, banks=0, experts=0, freed_mib=0, ram_mib=self.parked_mib,
                             pf_bypassed=not self.pf_active, free_before_mib=self.free, free_after_mib=self.free,
                             take_ms=0.0, why="the arena is already whole", **self._mode_word())
        want = down if all_ or restore_mib is None else down[: -(-int(restore_mib) // self.bank_mib)]
        budget = (len(down) * self.bank_mib + self.pf_mib) if self.give_back is True else (
            0 if self.give_back is False else int(self.give_back))
        back, left = [], budget
        for i in want:
            if left < self.bank_mib:
                break                                           # the card stopped giving: what came back is live
            back.append(i)
            left -= self.bank_mib
        pf_back = (not self.pf_active) and len(back) == len(want) and left >= self.pf_mib
        for i in back:
            self.live[i] = True
        if empty:
            # nothing was written: the memory is mapped again and owns nobody, so it is a seat, not a row
            self.seats += len(back) * self.experts_per_bank
        else:
            self.rows_out = max(0, self.rows_out - len(back) * self.experts_per_bank)
            if self.drop_host:
                self.parked_mib = max(0, self.parked_mib - len(back) * self.bank_mib)
        self.pf_active = self.pf_active or pf_back
        # a promote takes the room back: what was free on the card is allocated to the tier again
        before, self.free = self.free, self.free - len(back) * self.bank_mib - (self.pf_mib if pf_back else 0)
        self.last_promote_ms = round((time.monotonic() - t0) * 1000, 3)
        met = len(back) == len(want)
        if met and self.pf_active and empty:
            why = (f"the banks came back as empty seats: {len(back)} mapped, nothing written back, "
                   f"{self.rows_out} rows still answering from L3 until the point policy fills them")
        elif not met:
            why = (f"the card gave back {len(back)} of {len(want)} banks (free {self.free} MiB): retry when it "
                   f"is quieter")
        else:
            why = ("the arena is whole again" if self.pf_active else
                   "the prompt path's streamed slots are still out: the card will not give their memory back yet")
        return self._raw(ok=met and self.pf_active, met=met, banks=len(back),
                         experts=0 if empty else len(back) * self.experts_per_bank,
                         freed_mib=len(back) * self.bank_mib + (self.pf_mib if pf_back else 0),
                         ram_mib=self.parked_mib, pf_bypassed=not self.pf_active, free_before_mib=before,
                         free_after_mib=self.free, take_ms=self.last_promote_ms, why=why,
                         **self._mode_word())


class EngineLines(unittest.TestCase):
    """What StrataEngine writes to the engine's stdin, and how an answer (or a refusal, or a dead process) comes back."""

    def ask(self, call, reply=ACTIVE_LINE):
        e = StrataEngine("missing-executable", [], lazy=True)
        e.proc = mock.Mock()
        e.proc.poll.return_value = None
        e.ended = False
        e.wlock = threading.Lock()          # _send writes stdin under it, exactly as a started engine does
        sent: list = []

        def wire(text):                     # the engine answers once it has read the line.  A leftover answer that sat
            sent.append(text)               # in the queue is swept before the send, so the reply belongs to the send
            e._l2_queue().put(reply)

        e.proc.stdin = mock.Mock()
        e.proc.stdin.write.side_effect = wire
        out = call(e)
        return "".join(sent), out

    def test_the_status_line_becomes_the_tier(self):
        sent, out = self.ask(lambda e: e.l2_status())
        self.assertEqual(sent, "L2STATUS\n")
        self.assertTrue(out["ok"])
        self.assertTrue(out["enabled"])
        self.assertTrue(out["l2_pf_active"])
        self.assertEqual(out["state"], "active")
        self.assertEqual(out["tier_free_mib"], 4100)
        self.assertEqual(out["banks_total"], 56)
        self.assertEqual(out["freed_bytes"], 0)
        self.assertNotIn("why", out)

    def test_an_unbanked_arena_answers_too_rather_than_erroring(self):
        sent, out = self.ask(lambda e: e.l2_status(), reply=UNBANKED_LINE)
        self.assertEqual(sent, "L2STATUS\n")
        self.assertTrue(out["ok"])
        self.assertFalse(out["enabled"])
        self.assertEqual(out["state"], "unavailable")
        self.assertEqual(out["banks_total"], 0)

    def test_the_demote_line_says_the_ask_in_full(self):
        sent, _ = self.ask(lambda e: e.l2_demote(target_free_mib=4000))
        self.assertEqual(sent, "L2DEMOTE target_free_mib=4000 release_mib=none all=0 allow_pf_bypass=1\n")
        sent, _ = self.ask(lambda e: e.l2_demote(release_mib=1024, all_=True, allow_pf_bypass=False))
        self.assertEqual(sent, "L2DEMOTE target_free_mib=0 release_mib=1024 all=1 allow_pf_bypass=0\n")

    def test_the_promote_line_says_how_much_to_take_back(self):
        sent, _ = self.ask(lambda e: e.l2_promote())
        self.assertEqual(sent, "L2PROMOTE restore_mib=none all=1\n")
        sent, _ = self.ask(lambda e: e.l2_promote(restore_mib=512, all_=False))
        self.assertEqual(sent, "L2PROMOTE restore_mib=512 all=0\n")

    def test_the_promote_line_can_ask_for_the_seats_instead_of_the_weights(self):
        """`mode=` is one more key on the same line (tools/sfnx.cpp).  A word the front end does not know is never
        written at all, so the engine before the word sees the line it has always seen."""
        sent, _ = self.ask(lambda e: e.l2_promote(mode="empty"))
        self.assertEqual(sent, "L2PROMOTE restore_mib=none all=1 mode=empty\n")
        sent, _ = self.ask(lambda e: e.l2_promote(restore_mib=1024, all_=False, mode="restore"))
        self.assertEqual(sent, "L2PROMOTE restore_mib=1024 all=0 mode=restore\n")
        sent, _ = self.ask(lambda e: e.l2_promote(mode="sideways"))
        self.assertEqual(sent, "L2PROMOTE restore_mib=none all=1\n")

    def test_the_empty_hand_back_line_carries_the_seat_ledger_and_the_word(self):
        # what sfnx answers a promote(mode=empty) with: the banks back as seats (experts=0 - not one weight moved),
        # the ledger showing every row still answered from L3, and `mode=empty` on the same line it answered on
        line = ("L2 ok=1 met=1 banks=21 experts=0 freed_mib=2688 ram_mib=2688 pf_bypassed=0 free_before_mib=4593 "
                "free_after_mib=1906 take_ms=41 state=active enabled=1 tier_gpu=0 tier_free_mib=1906 bank_mib=128 "
                "banks_total=45 banks_active=45 banks_demoted=0 l2_pf_active=1 demoted_experts=1326 freed_bytes=0 "
                "ram_bytes=3473408000 free_mib=2688 free_slots=1326 park_rows=1326 last_demote_ms=1671 "
                "last_promote_ms=41 mode=empty why=the banks came back as empty seats: 21 mapped, nothing written "
                "back, 1326 rows still answering from L3 until the point policy fills them\n")
        out = StrataEngine._l2_parse(line)
        self.assertEqual(out["mode"], "empty")
        self.assertEqual(out["experts"], 0)
        self.assertEqual((out["free_mib"], out["free_slots"], out["park_rows"]), (2688, 1326, 1326))
        self.assertTrue(out["why"].startswith("the banks came back as empty seats"))
        view = Service._l2_view(out)
        self.assertEqual(view["mode"], "empty")
        self.assertEqual(view["state"], "active")
        self.assertEqual((view["banks_active"], view["banks_demoted"]), (45, 0))
        self.assertEqual((view["free_mib"], view["free_slots"], view["park_rows"]), (2688, 1326, 1326))
        self.assertEqual(view["tier_free_mib"], 1906)             # the driver's room, a different number entirely

    def test_a_refusal_is_the_engines_reason_and_a_dead_engine_is_engine_died(self):
        with self.assertRaisesRegex(ValueError, "host RAM"):
            self.ask(lambda e: e.l2_demote(target_free_mib=9000),
                     reply="ERR host RAM will not take the bytes the cold banks hold\n")
        with self.assertRaises(EngineDied):
            self.ask(lambda e: e.l2_status(), reply=None)

    def test_a_move_line_keeps_both_sides_of_the_tier_and_the_engines_own_sentence(self):
        line = ("L2 ok=0 met=0 banks=16 experts=128 freed_mib=2048 ram_mib=0 pf_bypassed=1 free_before_mib=1724 "
                "free_after_mib=3772 take_ms=1200 state=partial_l3 enabled=1 tier_gpu=0 tier_free_mib=3772 "
                "bank_mib=128 banks_total=56 banks_active=40 banks_demoted=16 l2_pf_active=0 demoted_experts=128 "
                "freed_bytes=268435456 ram_bytes=0 last_demote_ms=900 last_promote_ms=0 why=the card gave back 16 "
                "of 30 banks (free 3772 MiB): retry when it is quieter\n")
        out = StrataEngine._l2_parse(line)
        self.assertFalse(out["ok"])
        self.assertFalse(out["met"])
        self.assertTrue(out["pf_bypassed"])
        self.assertEqual(out["banks"], 16)
        self.assertEqual(out["free_before_mib"], 1724)
        self.assertEqual(out["free_after_mib"], 3772)
        self.assertEqual(out["last_demote_ms"], 900)
        self.assertEqual(out["why"], "the card gave back 16 of 30 banks (free 3772 MiB): retry when it is quieter")

    # sfnx.cpp answers a demote with the move's own fields and then the tier's fields, and both lines are built by
    # one helper (tools/sfnx.cpp:92-133). The first live run pasted `l2_status_line().substr(6)` instead: "L2 ok=1"
    # is 7 characters, so the "1" of the ok= was left behind and welded onto the tail of take_ms. The machine's
    # 1,671 ms demote came back through the server as 16,711 ms.
    def test_the_take_ms_of_a_move_line_survives_the_fields_that_follow(self):
        fields = (" enabled=1 state=partial_l3 tier_gpu=0 tier_free_mib=4593 bank_mib=128 banks_total=45 "
                  "banks_active=24 banks_demoted=21 l2_pf_active=1 demoted_experts=1326 freed_bytes=2726297600 "
                  "ram_bytes=2818329600 last_demote_ms=1671 last_promote_ms=0")
        head = ("L2 ok=1 met=1 banks=21 experts=1326 freed_mib=2688 ram_mib=2688 pf_bypassed=0 "
                "free_before_mib=1906 free_after_mib=4594 take_ms=1671")
        out = StrataEngine._l2_parse(head + fields + "\n")
        self.assertEqual(out["take_ms"], 1671)
        self.assertEqual(out["free_after_mib"], 4594)
        self.assertEqual(out["last_demote_ms"], 1671)
        self.assertEqual(out["state"], "partial_l3")
        self.assertEqual(out["banks_demoted"], 21)
        # the same line the way it went out before the fix: one leftover digit, ten times the time
        skewed = StrataEngine._l2_parse(head + "1" + fields + "\n")
        self.assertEqual(skewed["take_ms"], 16711)
        self.assertNotEqual(skewed["take_ms"], out["take_ms"])

    def test_the_engine_builds_both_of_its_L2_lines_from_one_field_list(self):
        src = (Path(__file__).resolve().parents[2] / "engine/src/split/tools/sfnx.cpp").read_text()
        self.assertIn("std::string l2_status_fields(const fnx::l2::banks::Status& st)", src)
        self.assertIn('return "L2 ok=1" + l2_status_fields(fnx::l2::banks::status());', src)
        self.assertIn("s += l2_status_fields(fnx::l2::banks::status());", src)
        self.assertNotIn("l2_status_line().substr", src)


def drained(q: queue.Queue) -> list:
    """Everything a queue holds, in order, EOF and all: the `None` that says the engine ended stays in the list."""
    out: list = []
    while True:
        try:
            out.append(q.get_nowait())
        except queue.Empty:
            return out


# The two lines the machine's own tier answered with (the 3-GPU 8002 run): the status while all 45 banks of 128 MiB
# sit on the card, and the demote that took 21 of them off in 1,671 ms while the LLM kept answering all the while.
TIER_ACTIVE = ("L2 ok=1 enabled=1 state=active tier_gpu=0 tier_free_mib=1906 bank_mib=128 banks_total=45 "
               "banks_active=45 banks_demoted=0 l2_pf_active=1 demoted_experts=0 freed_bytes=0 ram_bytes=0 "
               "last_demote_ms=0 last_promote_ms=0")
TIER_DOWN = ("L2 ok=1 met=1 banks=21 experts=1326 freed_mib=2688 ram_mib=2688 pf_bypassed=0 free_before_mib=1906 "
             "free_after_mib=4593 take_ms=1671 state=partial_l3 enabled=1 tier_gpu=0 tier_free_mib=4593 "
             "bank_mib=128 banks_total=45 banks_active=24 banks_demoted=21 l2_pf_active=1 demoted_experts=1326 "
             "freed_bytes=2818329600 ram_bytes=2818329600 last_demote_ms=1671 last_promote_ms=0")
# ... and the promote that took those 21 banks back in 261 ms: the tier whole again, nothing left demoted, and the
# 4,593 MiB of room handed back to the banks.  A replace() on the demote line leaves the demoted counts behind.
TIER_WHOLE = ("L2 ok=1 met=1 banks=0 experts=0 freed_mib=0 ram_mib=0 pf_bypassed=0 free_before_mib=4593 "
              "free_after_mib=1906 take_ms=261 state=active enabled=1 tier_gpu=0 tier_free_mib=1906 bank_mib=128 "
              "banks_total=45 banks_active=45 banks_demoted=0 l2_pf_active=1 demoted_experts=0 freed_bytes=0 "
              "ram_bytes=0 last_demote_ms=1671 last_promote_ms=261")

# sfnx answers L2STATUS / L2DEMOTE / L2PROMOTE between two decode windows (engine/src/split/tools/sfnx.cpp:1205-1221:
# the reader only queues the line and the thread that decodes answers it).  This fake does exactly that: it streams
# tokens and, in the gap after each one, serves whatever control line arrived.  `--mode` picks its answer: the tier's
# own line, a refusal naming the command, or the process ending without an answer at all.
TIER_LANE_FAKE = r'''
import queue
import sys
import threading
import time

ARGS = sys.argv
TOKENS = int(ARGS[ARGS.index("--tokens") + 1])
MODE = ARGS[ARGS.index("--mode") + 1]
GAP = 0.003

STATUS = (
    "L2 ok=1 enabled=1 state=active tier_gpu=0 tier_free_mib=1906 bank_mib=128 banks_total=45 "
    "banks_active=45 banks_demoted=0 l2_pf_active=1 demoted_experts=0 freed_bytes=0 ram_bytes=0 "
    "last_demote_ms=0 last_promote_ms=0")
MOVED = (
    "L2 ok=1 met=1 banks=21 experts=1326 freed_mib=2688 ram_mib=2688 pf_bypassed=0 free_before_mib=1906 "
    "free_after_mib=4593 take_ms=1671 state=partial_l3 enabled=1 tier_gpu=0 tier_free_mib=4593 bank_mib=128 "
    "banks_total=45 banks_active=24 banks_demoted=21 l2_pf_active=1 demoted_experts=1326 "
    "freed_bytes=2818329600 ram_bytes=2818329600 last_demote_ms=1671 last_promote_ms=0")
WHOLE = (
    "L2 ok=1 met=1 banks=0 experts=0 freed_mib=0 ram_mib=0 pf_bypassed=0 free_before_mib=4593 "
    "free_after_mib=1906 take_ms=261 state=active enabled=1 tier_gpu=0 tier_free_mib=1906 bank_mib=128 "
    "banks_total=45 banks_active=45 banks_demoted=0 l2_pf_active=1 demoted_experts=0 freed_bytes=0 "
    "ram_bytes=0 last_demote_ms=1671 last_promote_ms=261")


def answer(cmd):
    if MODE == "hangup":
        sys.exit(0)                      # it ends unanswered: the caller must learn that the engine is gone
    if MODE == "refuse":
        print("ERR %s: host RAM will not take the bytes the cold banks hold" % cmd.split()[0], flush=True)
    elif cmd.startswith("L2DEMOTE"):
        print(MOVED, flush=True)
    elif cmd.startswith("L2PROMOTE"):
        print(WHOLE, flush=True)
    else:
        print(STATUS, flush=True)


inbox = queue.Queue()


def reader():
    for line in sys.stdin:
        inbox.put(line.rstrip("\n"))


threading.Thread(target=reader, daemon=True).start()
print("READY 4096 stop", flush=True)
while True:
    line = inbox.get()
    if line.startswith("QUIT"):
        sys.exit(0)
    if line.startswith("GEN"):
        break
    if line.startswith("L2"):
        answer(line)
for i in range(TOKENS):
    print("T %d" % (900 + i), flush=True)
    # the gap the real engine answers in: what came in since the last window is served here, before the next one
    until = time.monotonic() + GAP
    while time.monotonic() < until:
        try:
            line = inbox.get(timeout=GAP)
        except queue.Empty:
            break
        if line.startswith("QUIT"):
            sys.exit(0)
        if line.startswith("L2"):
            answer(line)
print("DONE %d 3 1.0 %d.0 stop" % (TOKENS, TOKENS), flush=True)
'''


class TierAnswersKeepTheirOwnLane(unittest.TestCase):
    """The tier is asked while an answer is still being decoded - a polled GET /v1/l2/status during a Think, or the
    early L2DEMOTE a synthesis turn takes before its draw - and the engine answers in the middle of that stream.
    One queue for both was the machine's bug: the control line read the token queue for its answer and threw the
    request's `T` lines away with it, so the answer ran out of output and the silence watchdog ended the engine
    (parallel 1 never waits for the control lines: `_exclusive_control` yields at once).  The tier's lines and the
    tokens now have one queue each (`L2_ANSWER_PREFIXES`, `StrataEngine._l2_q`); these tests run the real pipe and
    check that neither lane costs the other a single line, in both modes of the engine (solo and --batch)."""

    def stub(self, tokens=(), reply=TIER_ACTIVE, stale=()):
        """An engine with only what the three tier calls touch: no process, somebody's answer pre-filled in the token
        queue, a `stale` tier answer left behind by a caller that gave up, and stdin that hands back `reply` the
        moment the command has been written - the order the real engine answers in."""
        e = StrataEngine("missing-executable", [], lazy=True)
        e.proc = mock.Mock()
        e.proc.poll.return_value = None
        e.ended = False
        e.wlock = threading.Lock()
        e.lines = queue.Queue()
        answers = e._l2_queue()
        e.sent: list = []
        for line in tokens:
            e.lines.put(line)
        for line in stale:
            answers.put(line)

        def wire(text):
            e.sent.append(text)
            if reply is not None:
                answers.put(reply)

        e.proc.stdin = mock.Mock()
        e.proc.stdin.write.side_effect = wire
        return e

    def engine(self, mode="answer", tokens=60):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        if os.name == "nt":                   # no shebangs on Windows: a .cmd runs the same fake engine
            py = root / "tier_engine.py"
            py.write_text(TIER_LANE_FAKE)
            script = root / "tier_engine.cmd"
            script.write_text(f'@"{sys.executable}" "{py}" %*\r\n')
        else:
            script = root / "tier_engine.py"
            script.write_text("#!" + sys.executable + "\n" + TIER_LANE_FAKE)
            script.chmod(0o700)
        e = StrataEngine(str(script), ["--tokens", str(tokens), "--mode", mode])
        self.addCleanup(e.close)
        return e

    def test_the_token_queue_loses_not_one_line_to_a_tier_command(self):
        stream = ("T 900\n", "T 901\n", "T 902\n", "DONE 3 3 1.0 3.0 stop\n")
        e = self.stub(tokens=stream)
        out = e.l2_status(timeout=5)
        self.assertEqual(out["state"], "active")
        self.assertEqual(out["tier_free_mib"], 1906)
        self.assertEqual(drained(e.lines), list(stream))      # all of somebody's answer, none of it eaten
        self.assertEqual(e.sent, ["L2STATUS\n"])

    def test_an_answer_left_behind_by_a_caller_that_gave_up_is_swept_not_answered_twice(self):
        e = self.stub(stale=[TIER_DOWN])                        # an answer that came in after its caller left
        out = e.l2_status(timeout=5)
        self.assertEqual(out["state"], "active")              # this exchange's line, never the leftover one
        self.assertEqual(e.sent, ["L2STATUS\n"])
        self.assertEqual(drained(e._l2_q), [])                  # swept: not waiting to answer the next caller twice

    def test_the_pump_hands_the_tiers_lines_to_the_tier_and_every_other_line_to_its_owner(self):
        e = self.stub()
        e.slot_q, e.slot_busy = [queue.Queue(), queue.Queue()], [False, True]   # --batch: slot 1 is claimed

        class Pipe:
            def __init__(self, out):
                self.stdout, self.returncode = iter(out), 0

            def poll(self):
                return self.returncode

        fed = [TIER_DOWN + "\n", TIER_WHOLE + "\n", "ERR L2DEMOTE: host RAM will not take the bytes the cold banks hold\n",
               "ERR L2PROMOTE: a negative MiB is not a room to take\n", "ERR L2STATUS: not supported by sfnx\n",
               "ERR GEN: the prompt exceeds the context\n", "T 900\n", "BT 1 still mine\n", "BDONE 1 1 0 1 stop\n",
               "DONE 1 1 0 1 stop\n"]
        e.proc = Pipe(fed)
        e._pump()
        # the tier's five lines - and only those - went to the tier; the ERR of another command stayed a request's
        self.assertEqual(drained(e._l2_q), fed[:5] + [None])
        self.assertEqual(drained(e.lines), [fed[5], fed[6], fed[9], None])
        self.assertEqual(drained(e.slot_q[1]), [fed[7], fed[8], None])           # a batch slot keeps its own lane
        self.assertEqual(drained(e.slot_q[0]), [None])                           # ... and every slot learns of the end
        self.assertTrue(e.ended)

    def test_a_tier_move_between_two_windows_costs_the_stream_no_token(self):
        e, seen, answers, first = self.engine(), [], [], threading.Event()

        def drive():
            if not first.wait(20):
                return                                      # the request never began: the asserts below say so
            for call in (lambda: e.l2_status(timeout=10),
                         lambda: e.l2_demote(target_free_mib=4500, timeout=10),
                         lambda: e.l2_promote(timeout=10)):
                try:
                    answers.append(call())
                except BaseException as err:                # reported where it can fail the test
                    answers.append(f"{type(err).__name__}: {err}")

        thread = threading.Thread(target=drive, daemon=True)
        thread.start()
        for tok in e.generate([1, 2, 3], 60, {}, threading.Event()):
            if tok is not None:
                seen.append(tok)
            first.set()
        thread.join(30)
        self.assertFalse(thread.is_alive(), "the tier's three commands hung")
        self.assertEqual(seen, list(range(900, 960)), "a control line ate a token of the answer beside it")
        self.assertEqual(e.last["generated"], 60)
        self.assertEqual(e.last["finish"], "stop")          # the DONE came to the request, not to the tier
        self.assertEqual([a["state"] if isinstance(a, dict) else a for a in answers],
                         ["active", "partial_l3", "active"])
        self.assertEqual(answers[1]["take_ms"], 1671)       # the machine's milliseconds, not ten times them
        self.assertEqual(answers[1]["banks_demoted"], 21)
        self.assertEqual(answers[2]["banks_demoted"], 0)
        self.assertTrue(e.alive(), "the tier's traffic must never end the engine")

    def test_a_refusal_is_the_tier_callers_own_and_never_breaks_the_answer(self):
        e, seen, outcomes, first = self.engine("refuse"), [], [], threading.Event()

        def drive():
            first.wait(20)
            for call in (lambda: e.l2_status(timeout=10),
                         lambda: e.l2_demote(target_free_mib=9000, timeout=10),
                         lambda: e.l2_promote(timeout=10)):
                try:
                    call()
                    outcomes.append("answered")
                except ValueError as err:
                    outcomes.append(str(err))
                except BaseException as err:
                    outcomes.append(f"{type(err).__name__}: {err}")

        thread = threading.Thread(target=drive, daemon=True)
        thread.start()
        for tok in e.generate([1, 2, 3], 60, {}, threading.Event()):
            if tok is not None:
                seen.append(tok)
            first.set()
        thread.join(30)
        self.assertEqual(seen, list(range(900, 960)), "the tier's ERR lines must not cost the request a token")
        # the engine names the command it refused (sfnx.cpp:1209-1219), and that sentence is what its caller reads
        self.assertEqual(outcomes, [f"{c}: host RAM will not take the bytes the cold banks hold"
                                    for c in ("L2STATUS", "L2DEMOTE", "L2PROMOTE")])
        self.assertEqual(e.last["finish"], "stop")
        self.assertTrue(e.alive())

    def test_an_engine_that_hangs_up_on_a_tier_command_says_so_to_its_caller(self):
        e, box, first = self.engine("hangup", tokens=6), [], threading.Event()

        def drive():
            first.wait(20)
            try:
                e.l2_status(timeout=10)
                box.append("answered")
            except BaseException as err:
                box.append(type(err).__name__)

        started, thread = time.monotonic(), threading.Thread(target=drive, daemon=True)
        thread.start()
        with self.assertRaises(EngineDied):
            for _ in e.generate([1, 2, 3], 6, {}, threading.Event()):
                first.set()
        thread.join(20)
        self.assertEqual(box, ["EngineDied"])
        self.assertLess(time.monotonic() - started, 10, "the tier caller sat on a dead engine")
        self.assertFalse(e.alive())


class TheView(unittest.TestCase):
    """The endpoint's shape: every promised key, the two running totals named in full, bools where the wire has 1."""

    def test_every_key_and_the_two_renamed_totals(self):
        raw = StrataEngine._l2_parse(ACTIVE_LINE)
        view = Service._l2_view(raw)
        self.assertEqual(sorted(view), sorted(PROMISED))
        self.assertEqual(view["freed_vram_bytes"], raw["freed_bytes"])
        self.assertEqual(view["ram_delta_bytes"], raw["ram_bytes"])
        self.assertIsInstance(view["enabled"], bool)
        self.assertIsInstance(view["l2_pf_active"], bool)
        self.assertEqual(view["state"], "active")

    def test_a_line_that_leaves_keys_out_still_answers_every_key(self):
        view = Service._l2_view({"state": "demoted_l3", "tier_free_mib": 13048})
        self.assertEqual(sorted(view), sorted(PROMISED))
        self.assertEqual(view["state"], "demoted_l3")
        self.assertEqual(view["tier_free_mib"], 13048)
        self.assertEqual(view["banks_total"], 0)
        self.assertIs(view["enabled"], False)

    def test_a_tier_that_was_never_moved_reports_no_seats_and_no_word(self):
        view = Service._l2_view({"state": "active", "banks_total": 45, "banks_active": 45})
        self.assertEqual(sorted(view), sorted(PROMISED))
        self.assertEqual((view["free_mib"], view["free_slots"], view["park_rows"]), (0, 0, 0))
        self.assertEqual(view["mode"], "")

    def test_the_class_breakdown_passes_through_as_one_value(self):
        # FNX_L2_BANK_CLASS=1: the engine names its banks, and the breakdown travels as a single value with no spaces
        # (serve/server.py's _l2_parse splits the line on whitespace, so a space here would split the figure).
        line = ACTIVE_LINE.rstrip("\n") + " bank_cls=FREE:6,L2_COLD:36 bank_cls_hot_banks=20\n"
        raw = StrataEngine._l2_parse(line)
        self.assertEqual(raw["bank_cls"], "FREE:6,L2_COLD:36")
        view = Service._l2_view(raw)
        self.assertEqual(sorted(view), sorted(PROMISED_CLS))
        self.assertEqual(view["bank_cls"], "FREE:6,L2_COLD:36")
        self.assertEqual(view["bank_cls_hot_banks"], 20)

    def test_a_run_that_never_named_its_banks_reports_none_of_the_three_keys(self):
        # FNX_L2_BANK_CLASS=0 (the default): the engine's line carries none of the three words, and the endpoint
        # invents nothing for them - no "off", no 0, no empty ledger.  A caller that diffs key sets against an older
        # build (a production 8010 answer, say) must see no addition at all, which is what the 18-key PROMISED set
        # holds the view to here.  A caller that wants to know whether the knob is on asks for the key.
        raw = StrataEngine._l2_parse(ACTIVE_LINE)
        for key in ("bank_cls", "bank_cls_hot_banks", "bank_tenants"):
            self.assertNotIn(key, raw)
        view = Service._l2_view(raw)
        self.assertEqual(sorted(view), sorted(PROMISED))
        for key in ("bank_cls", "bank_cls_hot_banks", "bank_tenants"):
            self.assertNotIn(key, view)

    def test_the_tenant_ledger_passes_through_and_answers_for_whole_lease(self):
        # FNX_L2_BANK_CLASS=1 with borrowers: whose banks they are travels as one value, the same shape as bank_cls
        # (no spaces, so _l2_parse's whitespace split keeps it whole).  img_core:6,clip:2 is what src/l2_banks.cu's
        # note_tenant leaves behind once a clip pass has handed its two banks home - see l2_bank_class_test section 9.
        line = ACTIVE_LINE.rstrip("\n") + (" bank_cls=FREE:6,L2_COLD:36 bank_cls_hot_banks=20 "
                                           "bank_tenants=img_core:6,clip:2\n")
        raw = StrataEngine._l2_parse(line)
        self.assertEqual(raw["bank_tenants"], "img_core:6,clip:2")
        view = Service._l2_view(raw)
        self.assertEqual(view["bank_tenants"], "img_core:6,clip:2")
        self.assertEqual(sorted(view), sorted(PROMISED_CLS + ("bank_tenants",)))
        self.assertEqual(view["bank_cls"], "FREE:6,L2_COLD:36")

    def test_a_tier_with_no_borrower_leaves_the_key_out_rather_than_inventing_one(self):
        # An empty ledger is not a column of zeroes: src/l2_bank_class.hpp's Tenants.line() answers "" and
        # l2_banks.cu leaves the word off, so the endpoint keeps the key set it has always had.  A caller reads the
        # absence as "nobody is borrowing", which is the truth; an empty string here would be a second way to say it.
        raw = StrataEngine._l2_parse(ACTIVE_LINE)
        self.assertNotIn("bank_tenants", raw)
        view = Service._l2_view(raw)
        self.assertNotIn("bank_tenants", view)
        self.assertEqual(sorted(view), sorted(PROMISED))


class Http(unittest.TestCase):
    """The three endpoints over the mock: a partial demote, a full one, the LLM through it, and back."""

    def setUp(self, engine=None):
        tok = ByteTokenizer()
        self.engine = engine if engine is not None else BankEngine(tok)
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

    def demote(self, **body):
        return self.request("/v1/l2/demote", body)

    def promote(self, **body):
        return self.request("/v1/l2/promote", body)

    def tier(self):
        return self.request("/v1/l2/status")[1]

    def chat(self):
        return self.request("/v1/chat/completions", {"model": "m", "max_tokens": 8, "reasoning_effort": "none",
                                                     "messages": [{"role": "user", "content": "hi"}]})

    # ------------------------------------------------------------------ the tier as it stands
    def test_status_reports_the_tier_as_banks(self):
        code, body = self.request("/v1/l2/status")
        self.assertEqual(code, 200)
        self.assertEqual(sorted(body), sorted(PROMISED))
        self.assertTrue(body["enabled"])
        self.assertEqual(body["state"], "active")
        self.assertEqual((body["banks_total"], body["banks_active"], body["banks_demoted"]), (56, 56, 0))
        self.assertEqual(body["bank_mib"], 128)
        self.assertTrue(body["l2_pf_active"])

    def test_the_endpoint_adds_the_class_keys_only_when_the_line_named_them(self):
        # The mock engine answers an unclassed line, exactly as a run with FNX_L2_BANK_CLASS off does: over HTTP the
        # answer is the 18 keys and nothing else, so a key-set diff against a production baseline comes out empty.
        code, body = self.request("/v1/l2/status")
        self.assertEqual(code, 200)
        self.assertEqual(sorted(body), sorted(PROMISED))
        for key in ("bank_cls", "bank_cls_hot_banks", "bank_tenants"):
            self.assertNotIn(key, body)
        # Same endpoint, a line that does name its banks: the class keys arrive, and only because the line named them.
        base = self.engine.l2_status()
        self.engine.l2_status = lambda timeout=15.0: {**base, "bank_cls": "FREE:6,L2_COLD:36",
                                                      "bank_cls_hot_banks": 20, "bank_tenants": "img_core:6"}
        code, body = self.request("/v1/l2/status")
        self.assertEqual(code, 200)
        self.assertEqual(sorted(body), sorted(PROMISED_CLS + ("bank_tenants",)))
        self.assertEqual(body["bank_tenants"], "img_core:6")

    def test_a_tier_was_banked_only_when_the_engine_says_so(self):
        self.engine.info.pop("l2_banks")                        # FNX_L2_BANK_MIB was left at 0: one allocation
        code, body = self.request("/v1/l2/status")
        self.assertEqual(code, 200)
        self.assertEqual(body["state"], "unavailable")
        self.assertFalse(body["enabled"])
        code, body = self.demote(target_free_mib=4000)          # a demote is a 400 rather than a lie
        self.assertEqual(code, 400)
        self.assertIn("FNX_L2_BANK_MIB", body["error"]["message"])
        self.assertEqual(self.engine.asks, [])

    # ------------------------------------------------------------------ demote
    def test_a_partial_demote_takes_the_coldest_banks_and_leaves_the_rest_running(self):
        code, body = self.demote(target_free_mib=8000)
        self.assertEqual(code, 200, body)
        self.assertTrue(body["ok"])
        self.assertTrue(body["met_target"])
        self.assertEqual(body["state"], "partial_l3")
        self.assertEqual((body["banks_demoted"], body["banks_active"]), (31, 25))   # ceil(3900 / 128) banks
        self.assertEqual((body["free_before_mib"], body["free_after_mib"]), (4100, 8068))
        self.assertEqual(body["freed_vram_bytes"], 31 * 128 * MIB)
        self.assertEqual(body["ram_delta_bytes"], 31 * 128 * MIB)                   # DROP_HOST=2 parked it in RAM
        self.assertEqual(self.tier()["state"], "partial_l3")

    def test_the_ask_the_tier_already_satisfies_moves_nothing(self):
        self.assertEqual(self.demote(target_free_mib=8000)[0], 200)
        code, body = self.demote(target_free_mib=8000)                              # idempotent: the same ask again
        self.assertEqual(code, 200, body)
        self.assertTrue(body["ok"])
        self.assertEqual((body["banks_demoted"], body["banks_active"]), (31, 25))   # nothing further went down
        self.assertEqual(body["free_after_mib"], 8068)
        self.assertEqual(self.tier()["banks_demoted"], 31)

    def test_a_full_demote_empties_the_tier_and_bypasses_the_prompt_slots(self):
        code, body = self.demote(all=True)
        self.assertEqual(code, 200, body)
        self.assertEqual(body["state"], "demoted_l3")
        self.assertEqual((body["banks_demoted"], body["banks_active"]), (56, 0))
        self.assertEqual(body["freed_vram_bytes"], (56 * 128 + 1780) * MIB)         # the streamed slots went too
        self.assertFalse(body["l2_pf_active"])
        self.assertEqual(body["demoted_experts"], 56 * 8)
        self.assertEqual(body["free_after_mib"], 4100 + 7168 + 1780)
        self.assertEqual(body["ram_delta_bytes"], 7168 * MIB)

    def test_a_full_demote_that_left_its_l3_copies_behind_parks_no_ram(self):
        self.tearDown()
        self.setUp(BankEngine(ByteTokenizer(), drop_host=0))                        # DROP_HOST=0: L3 still has them
        code, body = self.demote(all=True)
        self.assertEqual(code, 200, body)
        self.assertEqual(body["state"], "demoted_l3")
        self.assertEqual(body["freed_vram_bytes"], (56 * 128 + 1780) * MIB)
        self.assertEqual(body["ram_delta_bytes"], 0)                                # a clean drop: nothing to hold
        code, body = self.promote(all=True)
        self.assertEqual(code, 200, body)                                           # back from the model's own GGUF
        self.assertEqual(body["state"], "active")
        self.assertEqual(body["ram_delta_bytes"], 0)

    def test_the_llm_answers_from_l1_plus_l3_while_the_tier_is_down(self):
        self.assertEqual(self.demote(all=True)[0], 200)
        self.assertEqual(self.tier()["state"], "demoted_l3")
        for _ in range(3):                                                          # tokens, not a frozen engine
            code, body = self.chat()
            self.assertEqual(code, 200, body)
            self.assertIn("Hello", body["choices"][0]["message"]["content"])
        self.assertEqual(self.tier()["state"], "demoted_l3")
        self.assertEqual(self.demote(target_free_mib=12000)[1]["state"], "demoted_l3")   # an ask with no bank left

    def test_a_demote_the_host_ram_cannot_carry_is_refused_before_anything_moves(self):
        self.tearDown()
        self.setUp(BankEngine(ByteTokenizer(), ram_room_mib=1024))
        code, body = self.demote(all=True)
        self.assertEqual(code, 503)
        self.assertFalse(body["ok"])
        self.assertIn("host RAM", body["error"]["message"])
        self.assertEqual(self.tier()["state"], "active")                            # nothing moved
        self.assertEqual(self.engine.live.count(False), 0)
        self.assertEqual(self.chat()[0], 200)                                       # and the LLM never noticed

    def test_the_machine_run_demotes_half_of_45_banks_and_the_llm_answers_through_it(self):
        """The first real 3-GPU run, bank for bank: 45 banks of 128 MiB (5.62 GiB, 2835 experts), FNX_L2_DROP_HOST=2
        so every one of them had its L3 copy dropped, 223 of the experts also holding a first-tier slot, and the card
        came with 1913 MiB free.  An ask of 4500 MiB must take the coldest banks until it is over the line - and the
        LLM must keep answering over L1 + L3 the whole time, then get the whole arena back."""
        self.tearDown()
        self.setUp(BankEngine(ByteTokenizer(), banks=45, bank_mib=128, free_mib=1913, drop_host=2,
                              experts_per_bank=63))                                 # 45 * 63 = 2835 experts
        code, body = self.demote(target_free_mib=4500.0, allow_pf_bypass=True, timeout_s=30)
        self.assertEqual(code, 200, body)
        self.assertTrue(body["ok"])
        self.assertTrue(body["met_target"])
        self.assertEqual(body["state"], "partial_l3")
        self.assertEqual((body["banks_demoted"], body["banks_active"]), (21, 24))   # ceil(2587 / 128) coldest banks
        self.assertEqual((body["free_before_mib"], body["free_after_mib"]), (1913, 4601))
        self.assertEqual(body["freed_vram_bytes"], 21 * 128 * MIB)
        self.assertEqual(body["demoted_experts"], 21 * 63)
        self.assertEqual(body["ram_delta_bytes"], 21 * 128 * MIB)                    # parked pageable, never mlocked
        self.assertTrue(body["l2_pf_active"])                                        # the streamed slots stayed up
        self.assertEqual(self.engine.asks[-1], ("demote", 4500, None, False, True, 30.0))
        self.assertIsInstance(self.engine.asks[-1][1], int)                           # 4500.0 never reached the line
        for _ in range(3):                                                           # tokens all the way through
            code, reply = self.chat()
            self.assertEqual(code, 200, reply)
            self.assertIn("Hello", reply["choices"][0]["message"]["content"])
        self.assertEqual(self.tier()["state"], "partial_l3")
        code, body = self.promote(all=True)                                          # the card gets itself back
        self.assertEqual(code, 200, body)
        self.assertEqual(body["state"], "active")
        self.assertEqual((body["banks_demoted"], body["banks_active"]), (0, 45))
        self.assertEqual(body["free_after_mib"], 1913)
        self.assertEqual(body["ram_delta_bytes"], 0)                                 # the park released with it
        self.assertEqual(self.chat()[0], 200)

    def test_a_partial_ask_that_frees_nothing_is_a_503_with_the_reason(self):
        self.tearDown()
        engine = BankEngine(ByteTokenizer(), banks=45, bank_mib=128, free_mib=1913, drop_host=2, experts_per_bank=63)
        engine.may_go = set()                                                        # every cold bank pinned
        self.setUp(engine)
        code, body = self.demote(target_free_mib=4500)
        self.assertEqual(code, 503, body)
        self.assertFalse(body["ok"])
        self.assertFalse(body["met_target"])
        self.assertEqual(body["state"], "active")                                    # nothing moved: still whole
        self.assertEqual((body["banks_demoted"], body["banks_active"]), (0, 45))
        self.assertEqual(self.engine.live.count(False), 0)
        self.assertIn("no bank came down", body["error"]["message"])
        self.assertIn("45 of 45 banks still resident", body["error"]["message"])     # the refusal names the tally
        self.assertEqual(self.chat()[0], 200)                                        # and the LLM is fine

    def test_the_streamed_slots_go_only_when_the_banks_alone_fall_short(self):
        self.tearDown()
        engine = BankEngine(ByteTokenizer(), banks=45, bank_mib=128, free_mib=1913, drop_host=2, experts_per_bank=63)
        engine.may_go = set(range(20))                                               # 25 banks are crossed by L2-only rows
        self.setUp(engine)
        code, body = self.demote(target_free_mib=4500, allow_pf_bypass=True)         # 2560 MiB short by 11 MiB
        self.assertEqual(code, 200, body)
        self.assertTrue(body["met_target"])
        self.assertEqual(body["state"], "partial_l3")
        self.assertEqual((body["banks_demoted"], body["banks_active"]), (20, 25))
        self.assertFalse(body["l2_pf_active"])                                       # so the prompt path gave too
        self.assertEqual(body["freed_vram_bytes"], (20 * 128 + 1780) * MIB)
        self.assertEqual(body["free_after_mib"], 1913 + 20 * 128 + 1780)
        code, body = self.promote(all=True)
        self.assertEqual(code, 200, body)
        self.assertTrue(body["l2_pf_active"])                                        # the slots came back with it
        self.assertEqual(body["state"], "active")
        self.assertEqual(body["free_after_mib"], 1913)

    # ------------------------------------------------------------------ promote
    def test_promote_gives_the_whole_tier_back(self):
        self.demote(all=True)
        code, body = self.promote(all=True)
        self.assertEqual(code, 200, body)
        self.assertEqual(body["state"], "active")
        self.assertEqual((body["banks_demoted"], body["banks_active"]), (0, 56))
        self.assertEqual(body["free_after_mib"], 4100)
        self.assertEqual(body["ram_delta_bytes"], 0)                                # the park went back with it
        self.assertTrue(body["l2_pf_active"])
        self.assertEqual(self.chat()[0], 200)

    def test_promote_is_idempotent_once_the_arena_is_whole(self):
        self.assertEqual(self.promote(all=True)[0], 200)                            # nothing was ever demoted
        self.demote(release_mib=1024)
        self.assertEqual(self.promote(all=True)[1]["state"], "active")
        code, body = self.promote(all=True)
        self.assertEqual(code, 200, body)
        self.assertEqual((body["banks_demoted"], body["banks_active"]), (0, 56))

    def test_a_partial_demote_comes_back_as_a_partial_promote(self):
        self.assertEqual(self.demote(target_free_mib=8000)[1]["banks_demoted"], 31)
        code, body = self.promote(restore_mib=1280)                                # an amount: only that much back
        self.assertEqual(code, 200, body)
        self.assertEqual((body["banks_demoted"], body["banks_active"]), (21, 35))
        self.assertEqual(body["state"], "partial_l3")                               # the hot half stays on the card
        self.assertEqual(self.chat()[0], 200)
        self.assertEqual(self.promote(restore_mib=1280, all=True)[1]["state"], "active")   # all: the rest of the way

    def test_a_card_that_will_not_give_its_room_back_is_a_503_that_leaves_the_llm_running(self):
        self.demote(all=True)
        self.engine.give_back = False
        code, body = self.promote(all=True)
        self.assertEqual(code, 503)
        self.assertFalse(body["ok"])
        self.assertFalse(body["met_target"])
        self.assertEqual(body["state"], "demoted_l3")                               # consistent, just not whole
        self.assertIn("retry when it is quieter", body["error"]["message"])
        for _ in range(2):
            self.assertEqual(self.chat()[0], 200)
        self.assertEqual(self.tier()["state"], "demoted_l3")
        self.engine.give_back = 2048                                                # a quieter card: part way
        code, body = self.promote(all=True)
        self.assertEqual(code, 503)
        self.assertEqual((body["banks_demoted"], body["banks_active"]), (40, 16))
        self.assertEqual(self.engine.live.count(True), 16)                          # what came back is live
        self.engine.give_back = True                                                # and the retry finishes it
        self.assertEqual(self.promote(all=True)[1]["state"], "active")

    # ------------------------------------------------------------------ the hand-back that writes nothing
    def test_a_promote_in_empty_mode_hands_back_the_seats_and_keeps_every_weight_in_l3(self):
        """The borrower that finished mid-story wants the room, not the arena's old tenants.  The banks are mapped
        again, no D2H copy runs, so `park_rows` (and the host RAM holding them) does not move - which is exactly what
        keeps the prefill staging safety valve shut - while the whole card is answerable again as empty seats."""
        self.assertEqual(self.demote(all=True)[1]["state"], "demoted_l3")
        code, body = self.promote(all=True, mode="empty")
        self.assertEqual(code, 200, body)
        self.assertTrue(body["ok"])
        self.assertTrue(body["met_target"])
        self.assertEqual(body["state"], "active")
        self.assertEqual((body["banks_demoted"], body["banks_active"]), (0, 56))
        self.assertEqual(body["mode"], "empty")                                 # the word the engine understood
        self.assertEqual((body["free_slots"], body["free_mib"]), (56 * 8, 56 * 128))
        self.assertEqual(sum(self.engine.live), 56)                             # every bank mapped again
        self.assertEqual(body["park_rows"], 56 * 8)                             # all of them still answered from L3
        self.assertEqual(body["demoted_experts"], 56 * 8)                       # rows_out did not move
        self.assertEqual(body["ram_delta_bytes"], 56 * 128 * MIB)               # and neither did the parked RAM
        self.assertEqual(body["free_after_mib"], 4100)                          # the room went back to the banks
        self.assertTrue(body["l2_pf_active"])
        self.assertEqual(self.engine.modes, ["empty"])
        self.assertEqual(self.chat()[0], 200)                                   # the LLM never stopped

    def test_a_restore_hand_back_moves_the_weights_and_leaves_no_seats(self):
        """The same tier, the ordinary word: the parked rows are written back, so the ledger empties with the park."""
        self.assertEqual(self.demote(all=True)[1]["state"], "demoted_l3")
        code, body = self.promote(all=True, mode="restore")
        self.assertEqual(code, 200, body)
        self.assertEqual(body["mode"], "restore")
        self.assertEqual((body["free_mib"], body["free_slots"], body["park_rows"]), (0, 0, 0))
        self.assertEqual(self.engine.seats, 0)                                  # seats only ever come from "empty"
        self.assertEqual(body["demoted_experts"], 0)
        self.assertEqual(body["ram_delta_bytes"], 0)                            # the park released with it
        self.assertEqual(self.engine.modes, ["restore"])

    def test_a_partial_empty_hand_back_leaves_the_cold_banks_down_and_their_seats_empty(self):
        """Status through a partial demote and a partial hand-back: seats only ever appear in banks the promote
        mapped again, and the banks it left out keep answering from L3."""
        self.assertEqual(self.demote(target_free_mib=8000)[1]["banks_demoted"], 31)
        code, body = self.promote(restore_mib=1280, mode="empty")               # 10 banks back, as seats
        self.assertEqual(code, 200, body)
        self.assertEqual((body["banks_demoted"], body["banks_active"]), (21, 35))
        self.assertEqual(body["state"], "partial_l3")
        self.assertEqual(body["free_slots"], 10 * 8)                            # only what it mapped again
        self.assertEqual(body["park_rows"], 31 * 8)                             # nothing came out of L3
        self.assertEqual(self.tier()["state"], "partial_l3")
        self.assertEqual(self.tier()["free_slots"], 10 * 8)
        self.assertEqual(self.promote(all=True, mode="empty")[1]["state"], "active")
        tier = self.tier()
        self.assertEqual((tier["banks_demoted"], tier["banks_active"]), (0, 56))
        self.assertEqual(tier["free_slots"], 31 * 8)                            # all 31 banks are seats now
        self.assertEqual(tier["park_rows"], 31 * 8)

    def test_the_tier_fills_its_own_seats_and_the_ledger_walks_down_with_them(self):
        """The reason an empty hand-back is not a lie about the weights: FNX_L2_DYN / 2Q fill the seats from L3 at
        their own standstill (banks::refill_parked), each row that lands closing one seat and - when its parked
        block is empty - giving the host RAM back.  The status line is what a caller watches happen."""
        self.assertEqual(self.demote(all=True)[0], 200)
        self.assertEqual(self.promote(all=True, mode="empty")[1]["free_slots"], 56 * 8)
        self.assertEqual(self.engine.l2_refill(64), 64)                         # one decode round's hot rows
        body = self.tier()
        self.assertEqual((body["banks_active"], body["banks_demoted"]), (56, 0))  # the banks never went back down
        self.assertEqual((body["free_slots"], body["free_mib"]), (56 * 8 - 64, (56 * 8 - 64) * 16))
        self.assertEqual((body["park_rows"], body["demoted_experts"]), (56 * 8 - 64, 56 * 8 - 64))
        self.assertEqual(body["ram_delta_bytes"], (56 * 128 - 64 * 16) * MIB)   # parked blocks freed as they land
        self.assertEqual(self.engine.l2_refill(1 << 20), 56 * 8 - 64)           # the rest of the way, capped
        whole = self.tier()
        self.assertEqual((whole["free_mib"], whole["free_slots"], whole["park_rows"]), (0, 0, 0))
        self.assertEqual(whole["ram_delta_bytes"], 0)
        self.assertEqual(whole["state"], "active")
        self.assertEqual(self.demote(target_free_mib=8000)[1]["banks_demoted"], 31)   # and it all demotes again

    def test_a_demote_that_parked_nothing_still_hands_back_seats(self):
        """FNX_L2_DROP_HOST=0: the L3 copies never left, so the rows answer from the model's own file.  The empty
        hand-back is the same shape - seats, no writes - and the RAM figure it reports stays zero."""
        self.tearDown()
        self.setUp(BankEngine(ByteTokenizer(), drop_host=0))
        self.assertEqual(self.demote(all=True)[1]["state"], "demoted_l3")
        code, body = self.promote(all=True, mode="empty")
        self.assertEqual(code, 200, body)
        self.assertEqual((body["banks_demoted"], body["banks_active"]), (0, 56))
        self.assertEqual(body["free_slots"], 56 * 8)
        self.assertEqual(body["park_rows"], 56 * 8)
        self.assertEqual(body["ram_delta_bytes"], 0)
        self.assertEqual(self.promote(all=True)[1]["state"], "active")           # restore afterwards: still fine

        # ------------------------------------------------------------------ the body and the window
    def test_the_body_is_validated_before_the_tier_moves(self):
        for bad in ({"target_free_mib": True}, {"target_free_mib": -1}, {"target_free_mib": 1.5},
                    {"target_free_mib": "8 GiB"}, {"release_mib": -100}, {"all": "maybe"}, {"all": 2},
                    {"allow_pf_bypass": None}, {"timeout_s": -1}, {"timeout_s": "30s"}):
            with self.subTest(bad=bad):
                self.assertEqual(self.demote(**bad)[0], 400, bad)
        for bad in ({"restore_mib": True}, {"restore_mib": -1}, {"restore_mib": 1.5}, {"all": "maybe"},
                    {"mode": "sideways"}, {"mode": 2}, {"timeout_s": -0.5}):
            with self.subTest(bad=bad):
                self.assertEqual(self.promote(**bad)[0], 400, bad)
        self.assertEqual(self.engine.asks, [])
        self.assertEqual(self.engine.modes, [])                                 # a bad body never reaches the tier

    def test_a_whole_number_of_mib_written_as_a_float_is_still_a_whole_number(self):
        """The client that serializes its ask as JSON writes 4500.0; the tier is banks, so a whole number of floats
        is the same ask (the engine's control line only ever sees an int).  1.5 MiB stays a 400."""
        self.assertEqual(self.demote(target_free_mib=4500.0)[0], 200)
        self.assertEqual(self.engine.asks[-1][1], 4500)
        self.assertIsInstance(self.engine.asks[-1][1], int)
        self.assertEqual(self.demote(release_mib=256.0)[0], 200)
        self.assertIsInstance(self.engine.asks[-1][2], int)
        self.assertEqual(self.promote(restore_mib=1280.0)[0], 200)
        self.assertIsInstance(self.engine.asks[-1][1], int)
        self.assertEqual(self.engine.asks[-1][1], 1280)
        self.assertEqual(self.demote(target_free_mib=4500.4)[0], 400)                # not a whole bank, not a ask

    def test_a_string_flag_a_null_and_no_body_at_all_are_understood(self):
        self.assertEqual(self.request("/v1/l2/promote", {})[0], 200)                # promote defaults to "all"
        self.assertEqual(self.demote(all="yes")[1]["state"], "demoted_l3")
        self.demote(target_free_mib=4500, release_mib=None, timeout_s=None)
        self.assertEqual(self.engine.asks[-1], ("demote", 4500, None, False, True, self.svc.l2_wait_s))

    def test_a_timeout_asked_for_is_clamped_to_the_servers_own_ceiling(self):
        self.demote(target_free_mib=4500, timeout_s=99999)
        self.assertEqual(self.engine.asks[-1][5], Service.L2_WAIT_MAX_S)
        self.promote(all=True, timeout_s=1.5)
        self.assertEqual(self.engine.asks[-1][3], 1.5)

    def test_a_request_that_is_decoding_gets_its_answer_first(self):
        with self.svc.fifo:                                                         # a request inside the engine
            self.assertEqual(self.demote(target_free_mib=4500, timeout_s=0)[0], 409)
            self.assertEqual(self.promote(all=True, timeout_s=0)[0], 409)
        self.assertEqual(self.engine.asks, [])

    def test_only_json_from_a_trusted_page_moves_the_tier(self):
        self.assertEqual(self.request("/v1/l2/demote", {"all": True}, {"Origin": "https://other.example"})[0], 403)
        self.assertEqual(self.request("/v1/l2/demote", {"all": True}, {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.engine.asks, [])

    def test_an_unloaded_engine_moves_nothing_and_reports_the_tier_as_unavailable(self):
        self.engine.loaded = False
        code, body = self.demote(all=True)
        self.assertEqual(code, 400)
        self.assertIn("not loaded", body["error"]["message"])
        self.assertEqual(self.request("/v1/l2/status")[1]["state"], "unavailable")
        self.assertEqual(self.engine.asks, [])

    def test_a_polled_status_never_becomes_an_error(self):
        self.engine.status_raises = True
        code, body = self.request("/v1/l2/status")
        self.assertEqual(code, 200)
        self.assertEqual(body["state"], "unavailable")
        self.assertIn("did not answer", body["why"])


if __name__ == "__main__":
    unittest.main()
