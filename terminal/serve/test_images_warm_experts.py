"""The experts one prompt's prefill fired, handed to the learner that grows a fork on them.

"cold_experts" says which seats on the tier are the emptiest, because how many cold slots to clone is a decision
about the machine.  "warm_experts" says something else entirely: which rows this one prompt really walked through,
how often the router chose each of them, and which tier still holds their weights.  Only the second lets xmoe_rw's
learning pool mature a fork where a card can run it, which is why a turn that reported warm_experts: [] answered
"the tier named nothing" and grew on cold slots nobody asked for.

Three ends of that one fact are checked here:

  * the word the tier prints.  A live strata-split-2 leaves " warm=l:e:fires:TIER,..." at the end of its pre= TAP
    line (engine/src/split/tools/sfnx.cpp, how many of them FNX_TAP_WARM caps).  tap_row reads it as gently as it
    reads cold=, so an engine that has never heard the word keeps answering byte for byte as it did before.
  * what reaches the learner.  jit_warm_experts keeps only the rows that fired and that some tier can run right
    now - a row with no fire count and a row only RAM still holds are not seats a fork can be grown on this
    instant - in the six keys xmoe_rw's warm_experts_from_rows reads, and jit_warm_note says the count out loud.
  * the request, and the version gap.  A checkout of xmoe_rw older than this contract refuses an unknown key
    rather than ignoring it, so jit_send_once pays exactly one round trip to learn that and every turn after it
    sends the request that used to work.  A new key may never cost a picture.

    python -m unittest serve.test_images_warm_experts -v
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import images as images_api                                        # noqa: E402
from serve.frontend import ChatTemplate                                       # noqa: E402
from serve.server import ByteTokenizer, Service, serve                        # noqa: E402
from serve.test_images_auto import ANSWER, DRAWN                              # noqa: E402
from serve.test_images_jit import (CKPT, CHAT, TEMPLATE, fake_jit,            # noqa: E402
                                   GrownEngine, jit_cfg, wait_tier_back)

# the two rows the tier may offer, in the six keys xmoe_rw's pool books them.  fire_count is the ordering the
# engine used and score carries the same number, so a reader never has to guess which figure decided it
WARM_ROWS = [
    {"layer": 12, "expert": 345, "tier": "L2", "fire_count": 42, "router_weight": 0.0, "score": 42.0},
    {"layer": 20, "expert": 9, "tier": "L1", "fire_count": 7, "router_weight": 0.0, "score": 7.0},
]
# one engine's word, with the two rows that must not reach the pool left in on purpose: a row the tally never
# fired, and a row no tier can run this instant because only RAM still holds its weights
WARM_WORD = "12:345:42:L2,13:5:0:L2,20:9:7:L1,1:1:3:L3"
# an older checkout's refusal, in the words its own request-key check writes: the names it has no key for come
# first, then the ones it does
WARM_REFUSAL = {"event": "error",
                "error": "pre_evolve: JitSynthesisError: unknown request key(s): warm_experts; valid keys: "
                         "apply_from_first, bg_l2_auto_demote, bg_evolve_max_steps"}


class FiredRowsEngine(GrownEngine):
    """The grown tier mock with the one word a live engine adds to its pre= line.

    Overriding _tap_route rather than generate keeps the rows, the answer and the post= line exactly as
    serve/test_images_jit.py measured them: a real engine prints warm= beside its own pre= line and never beside
    the read that ended the answer, so that is the only difference a turn sees here."""

    def _tap_route(self, line: str) -> None:
        if " pre=" in line and " warm=" not in line:
            line = f"{line} warm={WARM_WORD}"
        super()._tap_route(line)


class WarmRowsOffTheTapLine(unittest.TestCase):
    """The tier's word, and the two decisions taken the moment it is read: what counts as runnable, and in what
    order.  Both belong here rather than in xmoe_rw, because the tier is the only thing that knows which rows a
    prompt walked through and which of them a card can still run."""

    def test_the_tier_names_the_rows_it_fired_and_only_the_runnable_ones_survive(self):
        row = images_api.tap_row("TAP 7 pre=/served/jit-tap-abcd/h_pre-7.npy pre_rows=4 dim=2560 layer=46 "
                                 "cold=1:2 warm=" + WARM_WORD)
        self.assertEqual(row["kind"], "pre")
        self.assertEqual(row["cold"], [[1, 2]])                # the cold list is parsed exactly as it was
        self.assertEqual(len(row["warm"]), 4)                  # the reader keeps everything, the gate decides
        self.assertEqual(images_api.jit_warm_experts(row), WARM_ROWS)
        # an older engine, and a newer one that found nothing to say: no warm word, an empty one, or a line that
        # is all numbers and tier names.  None of them is an error, and none of them is a lost picture either
        for line in ("TAP 7 pre=/served/jit-tap-abcd/h_pre-7.npy rows=1 dim=2560 layer=46 cold=1:2",
                     "TAP 7 pre=/served/jit-tap-abcd/h_pre-7.npy rows=1 dim=2560 layer=46 warm="):
            with self.subTest(line=line[-24:]):
                gone = images_api.tap_row(line)
                self.assertEqual(images_api.jit_warm_experts(gone), [])

    def test_the_order_is_the_tiers_and_a_long_list_is_cut_at_the_cap(self):
        # handed the rows in the wrong order on purpose: what reaches the learner is fires descending, then the
        # lower layer, then the lower expert, whatever order the writer had in mind
        shuffled = "20:9:7:L1,12:345:42:L2,4:77:7:L2,9:9:9:L2-L1"
        self.assertEqual([row["fire_count"] for row in
                          images_api.jit_warm_experts({"warm": shuffled})], [42, 9, 7, 7])
        # a pair named twice is one seat, not two forks growing on it
        self.assertEqual(images_api.jit_warm_experts({"warm": "3:4:5:L2,3:4:9:L1"}),
                         [{"layer": 3, "expert": 4, "tier": "L2", "fire_count": 5, "router_weight": 0.0,
                           "score": 5.0}])
        many = ",".join(f"{layer}:{layer * 10 + 1}:{layer + 1}:L2" for layer in range(20))
        kept = images_api.jit_warm_experts({"warm": many})
        self.assertEqual(len(kept), images_api.JIT_WARM_CAP)
        self.assertEqual([row["fire_count"] for row in kept[:3]], [20, 19, 18])

    def test_a_richer_engine_that_names_its_fields_is_read_the_same_way(self):
        # the dict shape is what a tier that ships a JSON tap will send one day; a fire count arrives under any of
        # the three names it honestly may, and a lower-case tier is still the same tier
        rows = images_api.jit_warm_experts({"warm": [
            {"layer": 3, "expert": 4, "count": 9, "tier": "l2"},
            {"layer": 8, "expert": 1, "fire_count": 2, "tier": " L1 "},
            {"layer": 9, "expert": 2, "fires": 4, "tier": "L3"},
            {"layer": "x", "expert": 2, "fires": 4, "tier": "L2"},
        ]})
        self.assertEqual([(row["layer"], row["expert"], row["tier"], row["fire_count"]) for row in rows],
                         [(3, 4, "L2", 9), (8, 1, "L1", 2)])

    def test_the_log_says_the_count_the_worker_is_handed_and_nothing_else(self):
        lines: list = []
        warm = images_api.jit_warm_note(lines.append, {"warm": WARM_WORD})
        self.assertEqual(warm, WARM_ROWS)
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("warm_experts=2", lines[0])
        # the hottest row is quoted, because that is the one a reader compares against the tier's own numbers
        for part in ("layer=12", "expert=345", "fire_count=42", "tier=L2"):
            self.assertIn(part, lines[0])
        self.assertNotIn("/", lines[0])         # numbers and tier names: never a path, never the prompt
        quiet: list = []
        self.assertEqual(images_api.jit_warm_note(quiet.append, {"warm": "1:1:0:L2"}), [])
        self.assertIn("warm_experts=0", quiet[0])
        # a caller with nothing to say to is still answered with the list, not with a crash
        self.assertEqual(images_api.jit_warm_note(None, {"warm": WARM_WORD}), WARM_ROWS)


class RefusingDrawer:
    """A drawer that answers from a script, and remembers every command it was told.

    The real thing is a child process on a pipe; this is the same two methods, so the negotiation - one answer,
    maybe one retry - is checked without waiting on a torch import to time out."""

    def __init__(self, replies, may_send: bool = True):
        self.replies = list(replies)
        self.sent: list = []
        self.may_send = may_send

    def send(self, row) -> bool:
        if not self.may_send:
            return False
        self.sent.append(dict(row))
        return True

    def wait_for(self, events, timeout: float, cancel=None):
        return self.replies.pop(0) if self.replies else None


class WarmRowsInTheRequest(unittest.TestCase):
    """What one synthesis command carries, and what happens when the drawer on the other end predates it.

    _jit_refused_keys is process-wide on purpose - every drawer here comes out of the same checkout - so each case
    starts and ends by forgetting what was refused, or the order the tests ran in would decide whether the first
    one ever saw a retry."""

    def setUp(self):
        images_api.jit_reset_refusals()
        self.tmp = tempfile.TemporaryDirectory()
        self.s = images_api.jit_settings({"xmoe_rw_dir": str(Path(self.tmp.name))})

    def tearDown(self):
        self.tmp.cleanup()
        images_api.jit_reset_refusals()

    def asked(self, **over) -> dict:
        return images_api.jit_row("pre_evolve", {}, self.s, {}, hidden_pre_path="h.npy", **over)

    def test_the_request_names_the_fired_rows_and_the_settings_reach_their_field(self):
        row = self.asked(warm_experts=WARM_ROWS)
        self.assertEqual(row["cmd"], "pre_evolve")
        self.assertEqual(row["warm_experts"], WARM_ROWS)
        # nothing to offer is not the same as an answer nobody asked for: the callers send None, and None leaves
        # the key off entirely, so a request for a tier that said nothing is byte for byte the old one
        self.assertNotIn("warm_experts", self.asked(warm_experts=None))
        # and the policy that decides who may be grown on those rows is reachable from a settings file at all,
        # in both of its spellings - a settings key that never reaches the worker silently means cold slots
        for cfg in ({"xmoe_rw_fork_source_policy": "warm_l2_l1"},
                    {"xmoe_rw_config": {"fork_source_policy": "cold_legacy"}}):
            with self.subTest(cfg=sorted(cfg)):
                given = images_api.jit_config(cfg, self.s, {})
                self.assertEqual(given["fork_source_policy"],
                                 cfg["xmoe_rw_fork_source_policy"] if "xmoe_rw_fork_source_policy" in cfg
                                 else "cold_legacy")
        # a field name that xmoe_rw does not have still falls over loudly, here rather than on the pipe
        with self.assertRaises(images_api.ImageRequestError):
            images_api.jit_config({"xmoe_rw_config": {"fork_source_polici": "warm_l2_l1"}}, self.s, {})

    def test_an_older_drawer_that_has_no_such_key_costs_one_round_trip_not_a_picture(self):
        worker = RefusingDrawer([WARM_REFUSAL, {"event": "pre_evolve_accepted"}])
        got, alive = images_api.jit_send_once(worker, self.asked(warm_experts=WARM_ROWS),
                                              ("pre_evolve_accepted", "error"), 1.0)
        self.assertTrue(alive)
        self.assertEqual(got["event"], "pre_evolve_accepted", got)
        self.assertEqual(len(worker.sent), 2, worker.sent)
        self.assertIn("warm_experts", worker.sent[0])
        self.assertNotIn("warm_experts", worker.sent[1])
        self.assertEqual(worker.sent[1]["hidden_pre_path"], "h.npy")   # the rest of the command is untouched
        # the lesson is kept for every later turn, so the round trip is paid once and the drawer is asked once
        later = self.asked(warm_experts=WARM_ROWS)
        self.assertNotIn("warm_experts", later)
        second = RefusingDrawer([{"event": "pre_evolve_accepted"}])
        got, alive = images_api.jit_send_once(second, later, ("pre_evolve_accepted", "error"), 1.0)
        self.assertEqual(len(second.sent), 1, second.sent)
        self.assertEqual(got["event"], "pre_evolve_accepted", got)

    def test_a_drawer_that_knows_the_key_is_asked_once_with_it(self):
        worker = RefusingDrawer([{"event": "pre_evolve_accepted"}])
        got, alive = images_api.jit_send_once(worker, self.asked(warm_experts=WARM_ROWS),
                                              ("pre_evolve_accepted", "error"), 1.0)
        self.assertTrue(alive)
        self.assertEqual(got["event"], "pre_evolve_accepted", got)
        self.assertEqual(len(worker.sent), 1, worker.sent)
        self.assertEqual(worker.sent[0]["warm_experts"], WARM_ROWS)

    def test_a_command_that_failed_for_a_real_reason_is_never_retried(self):
        broken = {"event": "error",
                  "error": "pre_evolve: JitWorkerError: hidden_pre_path is required: no rows on disk"}
        worker = RefusingDrawer([broken])
        got, alive = images_api.jit_send_once(worker, self.asked(warm_experts=WARM_ROWS),
                                              ("pre_evolve_accepted", "error"), 1.0)
        self.assertTrue(alive)                      # the pipe is fine, the argument is not
        self.assertEqual(got, broken)
        self.assertEqual(len(worker.sent), 1, worker.sent)
        # ... and it teaches nothing: the next turn still offers the rows it has
        self.assertNotIn("warm_experts", images_api.jit_row("pre_evolve", {}, self.s, {},
                                                            hidden_pre_path="h.npy", warm_experts=None))
        self.assertEqual(images_api.jit_warm_experts({"warm": WARM_WORD}), WARM_ROWS)

    def test_only_a_name_this_server_can_drop_is_booked_as_a_refusal(self):
        self.assertFalse(images_api.jit_note_refusal({"event": "pre_evolve_accepted"}))
        self.assertFalse(images_api.jit_note_refusal(None))
        self.assertFalse(images_api.jit_note_refusal({"event": "error", "error": "no such command: oneshot"}))
        # a refusal that names only keys this server never sends is a real failure, not a version gap: it is
        # handed straight back to the turn instead of being retried forever
        other = {"event": "error", "error": "unknown request key(s): fork_id; valid keys: cmd"}
        self.assertFalse(images_api.jit_note_refusal(other))
        self.assertEqual(images_api.jit_warm_experts({"warm": WARM_WORD}), WARM_ROWS)
        self.assertTrue(images_api.jit_note_refusal(WARM_REFUSAL))
        self.assertFalse(images_api.jit_note_refusal(WARM_REFUSAL))   # learned once, reported once

    def test_a_pipe_that_closed_before_the_answer_is_reported_as_gone(self):
        worker = RefusingDrawer([], may_send=False)
        got, alive = images_api.jit_send_once(worker, self.asked(warm_experts=WARM_ROWS),
                                              ("pre_evolve_accepted", "error"), 1.0)
        self.assertIsNone(got)
        self.assertFalse(alive)                     # the caller says, in its own words, that the drawer died
        self.assertEqual(worker.sent, [])


class WarmExpertsOverHttp(unittest.TestCase):
    """One whole synthesis turn over a real socket, on a tier that names the rows its prefill fired.

    Everything else about this turn - the answer, the verdict, the tap, the step-down, the drawer, the picture -
    is already pinned in serve/test_images_jit.py.  What is pinned here is only the difference this feature
    makes, read off the commands the drawer accepted rather than asserted about a thread: a tier that offered fired
    rows is handed them, and a tier that has never heard the word is handed nothing and draws anyway."""

    def setUp(self):
        images_api.jit_reset_refusals()
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.script = [ANSWER, DRAWN]
        self.engine = None
        self.svc = None
        self.httpd = None
        self.said: list = []
        self.calls = self.d / "calls.jsonl"
        self.calls.write_text("", encoding="utf-8")
        # the drawer records what it accepted into these two files, because JitWorker builds the child's
        # environment out of os.environ; held until the test ends, so a thread that opens its drawer late still
        # has somewhere to write
        self._names = {}
        for name, where in ((fake_jit.CALLS, self.calls), (fake_jit.SPAWNS, self.d / "spawns.jsonl")):
            self._names[name] = os.environ.get(name)
            os.environ[name] = str(where)

    def tearDown(self):
        # a resident drawer outlives the folder it draws into, so it goes home first, then the server, then the
        # environment, then the directory: this order is the one serve/test_images_jit.py was written to
        gen = getattr(self.svc, "images", None) if self.svc is not None else None
        holder = getattr(gen, "jit_holder", None) if gen is not None else None
        if holder is not None:
            images_api.jit_retire(holder)
            gen.jit_holder = None
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        for name, value in self._names.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self.tmp.cleanup()
        images_api.jit_reset_refusals()

    def start(self, engine) -> None:
        engine.loaded = True            # Service only moves the tier of an engine it believes is answering
        self.engine = engine
        tok = getattr(engine, "tok", None) or ByteTokenizer()
        self.svc = Service(engine, tok, ChatTemplate(TEMPLATE))
        self.svc.images = images_api.ImageGen(jit_cfg(self.d))
        self.svc.images._say = self.said.append     # both halves of the turn speak through this one object
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def ask_for_a_picture(self):
        body = {"messages": [{"role": "user", "content": "Draw a picture of a girl reading a book"}],
                "auto_image": True, "image_options": {"backend": images_api.JIT_RUNNER, "model": CKPT, "seed": 7}}
        request = urllib.request.Request(self.base + CHAT, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=60) as answer:
            return answer.status, json.loads(answer.read())

    def commands(self, want: int = 2) -> list:
        """Every command the drawer accepted.  The early half of the turn opens its drawer on a thread of its own,
        so this waits for the lines instead of trusting the moment the answer came back."""
        until = time.monotonic() + 15.0
        while True:
            rows = [json.loads(line) for line in
                    self.calls.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(rows) >= want or time.monotonic() > until:
                return rows
            time.sleep(0.05)

    def test_a_turn_hands_the_learner_the_rows_the_prefill_fired(self):
        self.start(FiredRowsEngine(ByteTokenizer(), self.script))
        status, out = self.ask_for_a_picture()
        self.assertEqual(status, 200, out)
        self.assertTrue(out["strata_image"]["draw"], out)
        rows = self.commands()
        self.assertEqual([row["cmd"] for row in rows], ["pre_evolve", "finalize_and_render"])
        for row in rows:
            self.assertEqual(row["warm_experts"], WARM_ROWS, row["cmd"])
        # the cold list is where it always was, and the rows are the same rows: this is one more thing the tier
        # can say about a fork, not a different way of saying the old one
        self.assertEqual(rows[0]["cold_experts"], [[3, 12], [7, 900]])
        self.assertEqual(rows[1]["prompt"], "1girl, cat ears, reading a book")
        self.assertTrue(any("warm_experts=2" in line for line in self.said), self.said)
        wait_tier_back(self.engine)
        self.assertEqual([ask[0] for ask in self.engine.asks], ["demote", "promote"], self.engine.asks)

    def test_an_engine_that_has_never_heard_the_warm_word_asks_for_none_and_still_draws(self):
        self.start(GrownEngine(ByteTokenizer(), self.script))
        status, out = self.ask_for_a_picture()
        self.assertEqual(status, 200, out)
        self.assertTrue(out["strata_image"]["draw"], out)
        rows = self.commands()
        self.assertEqual([row["cmd"] for row in rows], ["pre_evolve", "finalize_and_render"])
        for row in rows:
            self.assertNotIn("warm_experts", row, row["cmd"])   # nothing to say, so nothing to say about it
        self.assertTrue(any("warm_experts=0" in line for line in self.said), self.said)
        self.assertNotIn("warm", images_api.tap_row(
            "TAP 1 post=/served/jit-tap-abcd/h_post-1.npy rows=1 dim=1 layer=31"))
        wait_tier_back(self.engine)
