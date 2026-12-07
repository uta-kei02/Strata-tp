"""#L2 - the spare card's expert tier moved in banks while the LLM keeps answering.  The engine's three control
lines (L2STATUS / L2DEMOTE / L2PROMOTE, src/l2_banks.hpp), the shape the endpoints promise, and the states a caller
that wants the card for a draw can rely on: a partial demote, a full one, the LLM answering over L1 + L3 through it,
an ask the tier already satisfies (idempotent), the banks back, a card that will not hand its room back (503 with
the LLM unharmed), and an arena the run never banked (a 400, not a lie).  No GPU, no pack: the bank table is a mock.

    python -m unittest serve.test_l2_tier -v
"""
from __future__ import annotations

import io
import json
import queue
import sys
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

# GET /v1/l2/status promises exactly these keys, whether or not the tier can be moved
PROMISED = ("enabled", "state", "tier_gpu", "tier_free_mib", "bank_mib", "banks_total", "banks_active",
            "banks_demoted", "l2_pf_active", "demoted_experts", "freed_vram_bytes", "ram_delta_bytes",
            "last_demote_ms", "last_promote_ms")

ACTIVE_LINE = ("L2 ok=1 enabled=1 state=active tier_gpu=0 tier_free_mib=4100 bank_mib=128 banks_total=56 "
               "banks_active=56 banks_demoted=0 l2_pf_active=1 demoted_experts=0 freed_bytes=0 ram_bytes=0 "
               "last_demote_ms=0 last_promote_ms=0\n")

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
               "demoted_experts": demoted * self.experts_per_bank,
               "freed_bytes": (demoted * self.bank_mib + (0 if self.pf_active else self.pf_mib)) * MIB,
               "ram_bytes": self.parked_mib * MIB, "last_demote_ms": self.last_demote_ms,
               "last_promote_ms": self.last_promote_ms}
        out.update(extra)
        return out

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

    def l2_promote(self, restore_mib: int | None = None, all_: bool = True, timeout: float = 30.0) -> dict:
        self.asks.append(("promote", restore_mib, all_, timeout))
        t0 = time.monotonic()
        down = [i for i, up in enumerate(self.live) if not up]
        if not down:
            return self._raw(ok=True, met=True, banks=0, experts=0, freed_mib=0, ram_mib=self.parked_mib,
                             pf_bypassed=not self.pf_active, free_before_mib=self.free, free_after_mib=self.free,
                             take_ms=0.0, why="the arena is already whole")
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
        if self.drop_host:
            self.parked_mib = max(0, self.parked_mib - len(back) * self.bank_mib)
        self.pf_active = self.pf_active or pf_back
        # a promote takes the room back: what was free on the card is allocated to the tier again
        before, self.free = self.free, self.free - len(back) * self.bank_mib - (self.pf_mib if pf_back else 0)
        self.last_promote_ms = round((time.monotonic() - t0) * 1000, 3)
        met = len(back) == len(want)
        why = (f"the card gave back {len(back)} of {len(want)} banks (free {self.free} MiB): retry when it is quieter"
               if not met else ("the arena is whole again" if self.pf_active else
                                "the prompt path's streamed slots are still out: the card will not give their "
                                "memory back yet"))
        return self._raw(ok=met and self.pf_active, met=met, banks=len(back),
                         experts=len(back) * self.experts_per_bank,
                         freed_mib=len(back) * self.bank_mib + (self.pf_mib if pf_back else 0),
                         ram_mib=self.parked_mib, pf_bypassed=not self.pf_active, free_before_mib=before,
                         free_after_mib=self.free, take_ms=self.last_promote_ms, why=why)


class EngineLines(unittest.TestCase):
    """What StrataEngine writes to the engine's stdin, and how an answer (or a refusal, or a dead process) comes back."""

    def ask(self, call, reply=ACTIVE_LINE):
        e = StrataEngine("missing-executable", [], lazy=True)
        e.proc = mock.Mock()
        e.proc.poll.return_value = None
        e.proc.stdin = io.StringIO()
        e.ended = False
        e.lines = queue.Queue()
        e.lines.put(reply)
        out = call(e)
        return e.proc.stdin.getvalue(), out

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

    # ------------------------------------------------------------------ the body and the window
    def test_the_body_is_validated_before_the_tier_moves(self):
        for bad in ({"target_free_mib": True}, {"target_free_mib": -1}, {"target_free_mib": 1.5},
                    {"target_free_mib": "8 GiB"}, {"release_mib": -100}, {"all": "maybe"}, {"all": 2},
                    {"allow_pf_bypass": None}, {"timeout_s": -1}, {"timeout_s": "30s"}):
            with self.subTest(bad=bad):
                self.assertEqual(self.demote(**bad)[0], 400, bad)
        for bad in ({"restore_mib": True}, {"restore_mib": -1}, {"restore_mib": 1.5}, {"all": "maybe"},
                    {"timeout_s": -0.5}):
            with self.subTest(bad=bad):
                self.assertEqual(self.promote(**bad)[0], 400, bad)
        self.assertEqual(self.engine.asks, [])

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
