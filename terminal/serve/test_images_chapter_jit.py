"""Commit 46: the room a chapter asks for BEFORE its first word, and the one picture a chapter may earn.

Three live-box failures are pinned here, all three of them read off one 8002 run:

1. A synthesis turn armed the way a plain turn is armed waits for the request's own tap, and on a chapter-cycled
   answer that tap is chapter one's prefill - which never happens, because chapter one is only asked after Step 0.
   The worker therefore sat waiting for a "draw" command nobody sent: pre_evolve was accepted, pre_evolve_ready
   came back, and 180 s later the pipe was closed by idle_exit_s without a single finalize_and_render on stdin.
   What the watcher now does is draw THROUGH that turn (serve/server.py InlinePictureTurn.attach_jit / _report),
   which is the only half that can answer with the learned expert - and the order the worker must see,
   pre_evolve then finalize_and_render, is asserted below against a stand-in pipe.
2. Chapter one used to be asked with the reader's own turn and the whole answer budget, so the model answered the
   entire story in one pass (5,208 tokens, four markers) and the four pictures left together at the end.  Every
   chapter, the first included, is now asked with one chapter's worth of budget and serve/images.py
   chapter_words in front of it, and serve/server.py arm_chapter_markers leaves each chapter exactly one
   marker's room.  A chapter that writes two scenes therefore keeps the picture of every chapter after it.
3. The demote was asked from inside a running answer, so it waited for a quiet token boundary for 77 s and nothing
   learned beside chapter one.  A synthesis turn built for the cycle is now a claim turn: it holds off until Step
   0 ends, steps the tier down there, and only then waits for its tap.  The ordering - no demote before the claim,
   one demote after it, the picture drawn in that room, one promote with mode "empty" at the end - is what the
   first class below measures.

4. A fourth, read off the same run: chapter two's picture had stepped the spare card down to 2 banks of 43
   (8,596 MiB free) and was about to render when the synthesis worker's background walk - which had let go of the
   card at that very moment, cutoff_reason=render_arrived, for that very picture - asked for the whole tier back on
   its way out.  Forty-one banks landed on the card the draw was standing on and pre_evolve died at 400 MiB beside
   the 7.46 GiB already there.  A demote is therefore a lease now (serve/images.py L2Room): while one draw's demote
   is live, a promote from any other voice is refused before it ever reaches the engine, and the tier comes home
   only from the hand-back of the draw that stepped it down.  The last two classes measure that, on the CPU.

    python -m unittest serve.test_images_chapter_jit -v
"""
from __future__ import annotations

import contextlib
import gc
import io
import json
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import images as images_api                                          # noqa: E402
from serve import server as server_api                                          # noqa: E402
from serve.frontend import ChatTemplate                                         # noqa: E402
from serve.server import ByteTokenizer, InlinePictureTurn, Service, serve        # noqa: E402
from serve.test_images import fake_args, image_cfg                              # noqa: E402
from serve.test_images_chapter_cycle import CH_ONE                              # noqa: E402
from serve.test_images_auto import fake_png                                     # noqa: E402
from serve.test_images_inline_lease import DOWN, UP, Staged                     # noqa: E402
from serve.test_images_inline_stream import (                                   # noqa: E402
    HEAD, MARK_ONE, MARK_TWO, SCENE_ONE, SCENE_TWO, TAIL, VERDICT, pictures_in, slots_in, words_in)
from serve.test_images_jit import (                                             # noqa: E402
    CKPT, DIM, GrownEngine, jit_cfg, npy, wait_tier_back)
from serve.test_l2_tier import BankEngine                                       # noqa: E402

TEMPLATE = ROOT / "serve" / "chat_template.jinja"
CHAT = "/v1/chat/completions"

SCENE_EXTRA = "a second lantern, lit by a different hand, on the very same stair"
MARK_EXTRA = f"{HEAD} {SCENE_EXTRA}{TAIL}"

OUTLINE = ("</think>\n\nBlock PLAN:\nThe keeper climbs the stair; inside, the lamp burns low.\n"
           "Block CAST:\nThe keeper: an old man, grey wool coat, brass lantern in hand, standing by the stair.")
# chapter one answering with two marked scenes, which is what the live model did: one picture for this chapter,
# and chapter two's picture still owed to chapter two
CH_ONE_TWICE = (f"</think>\n\nChapter one.  The keeper climbed the stair before the sun.\n{MARK_ONE}\n"
                f"{MARK_EXTRA}\nThe light turned once and the sea went gold.")
CH_TWO = (f"</think>\n\nChapter two.  Inside, the lamp burned low.\n{MARK_TWO}\n"
          "He slept, and the tower kept its watch.")
READER = {"role": "user", "content": "Write me a short story of two chapters, with an illustration for each."}


def asked(**kw):
    return {"messages": [dict(READER)], **kw}


def wait_for(what, seconds: float = 10.0) -> bool:
    """Spin on a predicate until it holds or the seconds run out; its verdict, never an assert."""
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if what():
            return True
        time.sleep(0.02)
    return bool(what())


class CardStandIn:
    """The two tier asks of a synthesis turn, recorded instead of sent.

    Both halves are the real ones (serve/images.py _l2_demote_turn / _l2_step_up / _l2_promote_move); only the
    engine's answer is a script, so what lands here is exactly the call a live vessel would get - including
    whether POST /v1/l2/promote was asked with mode="empty" or with no mode word at all."""

    def __init__(self):
        self.moves = []
        self.gpu_lease = None                 # nobody else is standing on the card
        self.last_request_at = 0.0
        self.l2_wait_s = 1.0

    def l2_demote(self, *args, **kwargs):
        self.moves.append({"which": "demote", "args": args, "kwargs": kwargs})
        return dict(DOWN)

    def l2_promote(self, *args, **kwargs):
        self.moves.append({"which": "promote", "args": args, "kwargs": kwargs})
        return dict(UP)

    def which(self, name: str) -> list:
        return [m for m in self.moves if m["which"] == name]


class PipeStandIn:
    """The NDJSON pipe of a synthesis turn, answered without a subprocess.

    pre_evolve is answered "ready" the moment it lands, and finalize_and_render writes the picture under the name
    the turn handed it.  Every command is kept, so the ORDER the worker was asked in is an assertion - which is
    the whole of bug 1: a turn that never sends finalize_and_render leaves a ready worker sitting until its idle
    timeout closes the pipe, and nothing about the answer itself shows that."""

    def __init__(self):
        self.sent, self.closed = [], False
        self.gone_flag = threading.Event()

    def start(self) -> None:
        pass

    def send(self, row) -> bool:
        self.sent.append(dict(row or {}))
        return True

    def wait_for(self, events, timeout, cancel=None):
        want = set(events or ())
        last = self.sent[-1] if self.sent else {}
        if "pre_evolve_accepted" in want or "pre_evolve_ready" in want:
            return {"event": "pre_evolve_ready"}
        if last.get("cmd") == "finalize_and_render":
            name = str(last.get("out_png") or "")
            if name:
                Path(name).write_bytes(fake_png(64, 64, 5, "a keeper with a lantern"))
            return {"event": "done", "seed": 5, "steps": 4, "device": "cpu",
                    "encoder_skipped": True, "teacher_blend": 0.0, "eval_cos": 0.83}
        if last.get("cmd") == "abort":
            return {"event": "aborted"}
        return {"event": "eof"}

    def gone(self) -> bool:
        return self.gone_flag.is_set()

    def close(self) -> None:
        self.closed = True

    @property
    def commands(self) -> list:
        return [str(row.get("cmd") or "") for row in self.sent]


@mock.patch.object(images_api, "sd_cli_args", fake_args)
class TheRoomIsClaimed(unittest.TestCase):
    """A claim turn steps the tier down when it is handed the room, not when its tap lands - and its worker sees
    pre_evolve before finalize_and_render, which is the command that was never sent on the live box."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.said = []
        self.pipes = []

    def build(self, claim: bool, promote_mode: str = "", tap_wait_s: float = 1.0):
        cfg = jit_cfg(Path(self.tmp.name))
        cfg["xmoe_rw_bootstrap_prompts"] = []          # no vocabulary ask: this test is about ordering
        cfg["xmoe_rw_tap_wait_s"] = tap_wait_s
        gen = images_api.ImageGen(cfg)
        gen._say = lambda text: self.said.append(str(text))
        card, pipe = CardStandIn(), PipeStandIn()
        self.pipes.append(pipe)
        patcher = mock.patch.object(images_api, "JitWorker", lambda *a, **kw: pipe)
        patcher.start()
        self.addCleanup(patcher.stop)
        job = {"prompt": "an old keeper with a brass lantern", "negative_prompt": "", "width": 1024,
               "height": 1024, "steps": 4, "seed": 5, "model_label": "a checkpoint",
               "model_path": str(Path(self.tmp.name) / "unused.safetensors"), "l2": None}
        turn = images_api.JitTurn(gen, card, gen.cfg, gen.jit, job, None, "http://127.0.0.1:8002",
                                  claim, promote_mode)
        turn.has_pre.set()                             # chapter one's prefill rows have landed
        self.card, self.pipe, self.turn = card, pipe, turn
        return turn

    # ---- claim mode: the room, then the tier, then the picture, then one empty hand-back -----------------

    def test_a_claim_turn_steps_nothing_down_until_the_quiet_boundary_hands_it_the_room(self):
        turn = self.build(True, images_api.JIT_PROMOTE_EMPTY)
        turn.start()
        self.addCleanup(turn.finish)
        # the tap is already here, so on the old timing this turn would have demoted at once; it must not
        time.sleep(0.5)
        self.assertEqual(self.card.moves, [], "a claim turn demoted before anyone handed it the room")
        self.assertFalse(turn.room_ready(), "the chapter was told the room was its own before it was")
        self.assertFalse(turn.holds_room())

        self.assertTrue(turn.claim_room(), "a claim turn must answer that it did claim a room")
        self.assertTrue(wait_for(lambda: self.card.which("demote")), self.said)
        self.assertEqual(len(self.card.which("demote")), 1)
        self.assertEqual(self.card.which("promote"), [], "the tier went back before the picture was drawn")
        self.assertTrue(wait_for(turn.holds_room), "the chapter was never told it could write and draw")

        info = turn.draw({"draw": True, "prompt": "an old keeper with a brass lantern"})
        self.assertIsNotNone(info, "the watcher was told there was nothing to draw from its own turn")
        self.assertTrue(info.get("draw"), info)
        self.assertIn("/v1/images/files/", str(info.get("url") or ""), info)
        self.assertIs(True, info.get("encoder_skipped"))
        self.assertEqual(0.0, info.get("teacher_blend"))

        self.assertEqual(self.pipe.commands, ["pre_evolve", "finalize_and_render"],
                         "the worker never saw the command that draws the picture")
        self.assertTrue(wait_for(lambda: self.card.which("promote")), self.said)
        self.assertEqual([m["which"] for m in self.card.moves], ["demote", "promote"])
        self.assertEqual("empty", self.card.which("promote")[0]["kwargs"].get("mode"))
        self.assertTrue(turn.done.is_set())
        self.assertFalse(turn.holds_room(), "the turn went home still standing in the room")
        self.assertTrue(turn.room_ready())

    def test_a_room_that_never_arrives_draws_the_ordinary_way_and_steps_nothing_down(self):
        turn = self.build(True, images_api.JIT_PROMOTE_EMPTY, tap_wait_s=5.0)
        turn.start()
        self.addCleanup(turn.finish)
        time.sleep(0.3)
        self.assertEqual(self.card.moves, [])
        started = time.monotonic()
        turn.abandon("the verdict said no")             # the room wait must not outlive the request
        self.assertTrue(turn.finish() is None and wait_for(lambda: turn.state == "no claim", 4.0))
        self.assertLess(time.monotonic() - started, 3.0, "abandon did not wake the room wait")
        self.assertEqual(self.card.moves, [], "a turn that never got its room still moved the tier")
        self.assertEqual(self.pipe.commands, [], "and it still started a synthesis")
        self.assertIsNone(turn.draw({"draw": True, "prompt": "anything"}))

    def test_an_ordinary_turn_keeps_catching_its_tap_and_hands_the_tier_back_unmodified(self):
        turn = self.build(False, "")
        turn.start()
        self.addCleanup(turn.finish)
        # nothing to wait for: claim_room answers False for a turn that was never built to claim, and the tier
        # came down on the tap exactly as it did before this switch existed
        self.assertFalse(turn.claim_room())
        self.assertTrue(turn.room_ready())
        self.assertTrue(wait_for(lambda: self.card.which("demote")), self.said)
        info = turn.draw({"draw": True, "prompt": "an old keeper with a brass lantern"})
        self.assertIsNotNone(info)
        self.assertEqual(self.pipe.commands, ["pre_evolve", "finalize_and_render"])
        self.assertTrue(wait_for(lambda: self.card.which("promote")), self.said)
        promote = self.card.which("promote")[0]
        self.assertNotIn("mode", promote["kwargs"], "a plain turn asked the engine with a word it never asked")


class StubJit:
    """The synthesis half of a chapter turn, asked without a worker and without a card.

    It answers the three questions a drawing watcher asks of it - may chapter one write now, are you standing in the
    room, draw this verdict - and keeps every ask, so "the first picture went to the expert and the second went the
    ordinary way" is a count rather than a reading of the code."""

    def __init__(self, claim: bool = True, holds: bool = False, answer=None):
        self._claim, self._holds, self.answer = claim, holds, answer
        self.asks = []

    def claim_room(self) -> bool:
        self.asks.append("claim")
        return self._claim

    def room_ready(self) -> bool:
        self.asks.append("room_ready")
        return True

    def holds_room(self) -> bool:
        return self._holds

    def draw(self, verdict: dict):
        self.asks.append("draw")
        return dict(self.answer) if isinstance(self.answer, dict) else None


class RoomStandIn:
    """A borrowed spare card: it answers the two asks of a chapter boundary and nothing else."""

    def __init__(self):
        self.asks = []

    def retake(self, cancel=None) -> bool:
        self.asks.append("retake")
        return True

    def hand_back(self, mode: str = "") -> bool:
        self.asks.append(("hand_back", str(mode or "")))
        return True


EXPERT = {"draw": True, "url": "/v1/images/files/the-keeper.png", "encoder_skipped": True,
          "teacher_blend": 0.0, "prompt": "an old keeper with a brass lantern"}


def watcher(limit: int = 4, chapter: bool = True, chapters: int = 4, svc=None) -> InlinePictureTurn:
    """A drawing watcher built the way serve/server.py builds one, on a service thin enough to need no engine.

    A watcher that is going to borrow the spare card needs the one thing a thin stand-in does not carry: an image
    setup to build a job from (serve/server.py _take_lease).  Pass one in for those, and nothing for the rest."""
    return InlinePictureTurn(svc if svc is not None else types.SimpleNamespace(model_for=lambda req: "m"),
                             {"auto_image": True, "max_images": limit}, "", None, limit, chapter, chapters)


class DrawStandIn:
    """server_api.strata_image_for, counted: the ordinary per-picture path every watcher falls back to."""

    def __init__(self):
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append({"args": args, "kwargs": kwargs})
        return {"draw": True, "url": "/v1/images/files/ordinary.png",
                "prompt": str(args[2]) if len(args) > 2 else ""}


class TheFirstPictureComesFromTheExpert(unittest.TestCase):
    """A marker of a story whose answer is growing beside an xmoe_rw slot has to reach THAT turn.

    serve/server.py InlinePictureTurn._report is the one place a marker becomes a picture, and until attach_jit it
    knew nothing of the synthesis half: it borrowed the spare card a second time - which steps the L2 tier back up
    under the picture that half is still standing on - and when that half was waiting for a "draw" command nobody
    sent, the picture was never asked for at all.  One verdict per story: the first marker goes to the expert, and
    every scene after it goes the ordinary way, through the parked fork that by then IS the learned expert."""

    def setUp(self):
        self.ordinary = DrawStandIn()
        patcher = mock.patch.object(server_api, "strata_image_for", self.ordinary)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_first_marker_of_a_story_is_drawn_by_the_expert_that_already_holds_the_room(self):
        turn, expert = watcher(), StubJit(answer=EXPERT)
        turn.attach_jit(expert)
        turn._report(0, SCENE_ONE)
        self.assertEqual(expert.asks, ["draw"], "the watcher never handed its first scene to the synthesis turn")
        self.assertEqual(self.ordinary.calls, [], "the card the expert stands on was borrowed a second time")
        frames = turn._take()
        self.assertEqual([f["strata_image"]["slot"] for f in frames], [0], frames)
        self.assertIs(True, frames[0]["strata_image"].get("encoder_skipped"), frames[0])
        self.assertEqual(0.0, frames[0]["strata_image"].get("teacher_blend"), frames[0])
        self.assertIs(True, turn.encoder_skipped, "the next chapter's log would report nothing about this one")
        # the second scene of the same story must not read that very fork back a second time
        turn._report(1, SCENE_EXTRA)
        self.assertEqual(expert.asks, ["draw"], "the expert was asked to draw the same picture twice")
        self.assertEqual(len(self.ordinary.calls), 1, "chapter two lost its picture with nobody left to draw it")
        self.assertEqual(self.ordinary.calls[0]["args"][2], SCENE_EXTRA)
        self.assertEqual([f["strata_image"]["slot"] for f in turn._take()], [1])

    def test_a_synthesis_turn_with_nothing_to_draw_leaves_the_picture_to_the_card(self):
        turn, expert = watcher(), StubJit(answer=None)
        turn.attach_jit(expert)
        turn._report(0, SCENE_ONE)
        self.assertEqual(expert.asks, ["draw"])
        self.assertEqual(len(self.ordinary.calls), 1, "an empty synthesis turn left the reader with no picture")
        self.assertIn("ordinary", str(turn._take()[0]["strata_image"].get("url")))

    def test_a_watcher_that_never_got_a_synthesis_half_draws_exactly_as_it_always_did(self):
        turn = watcher()
        self.assertIsNone(turn.jit)
        self.assertFalse(turn.claim_room())
        self.assertTrue(turn.room_ready())
        self.assertFalse(turn.holds_room())
        turn._report(0, SCENE_ONE)
        self.assertEqual(len(self.ordinary.calls), 1)
        self.assertEqual([f["strata_image"]["slot"] for f in turn._take()], [0])


@mock.patch.object(images_api, "sd_cli_args", fake_args)
class TheRoomComesBeforeTheFirstWord(unittest.TestCase):
    """The ordering serve/server.py chapter_chunks depends on: the room is claimed before chapter one is asked,
    the drawing gate follows the room, and no two halves of one answer stand on the spare card at once."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.box = types.SimpleNamespace(model_for=lambda req: "m",
                                         images=images_api.ImageGen(
                                             image_cfg(self.tmp.name, gpu_policy="l2_demote")))
        self.ordinary = DrawStandIn()
        self.taken = []
        for target, name, hook in ((server_api, "strata_image_for", self.ordinary),
                                   (images_api, "take_gpu_lease", self._saw_lease)):
            patcher = mock.patch.object(target, name, hook)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _saw_lease(self, *args, **kwargs):
        room = RoomStandIn()
        self.taken.append(room)
        return room

    def test_only_a_turn_built_to_claim_opens_the_drawing_gate_before_the_first_word(self):
        turn, expert = watcher(), StubJit(claim=True)
        turn.attach_jit(expert)
        self.assertTrue(turn._gate_closed(), "a chapter turn started its story with the drawing gate wide open")
        self.assertTrue(turn.claim_room(), "chapter one was never told the room had come to it")
        self.assertFalse(turn._gate_closed(), "chapter one claimed a room its markers still cannot draw in")
        # a synthesis turn that was never built to claim - every plain auto_image turn - changes nothing at all
        plain = watcher()
        plain.attach_jit(StubJit(claim=False))
        self.assertFalse(plain.claim_room())
        self.assertTrue(plain._gate_closed())
        self.assertIsNone(plain.lease)

    def test_the_room_the_expert_stands_in_is_never_borrowed_a_second_time(self):
        turn = watcher(svc=self.box)
        turn.attach_jit(StubJit(holds=True))
        turn._jobs.append((0, SCENE_ONE))                 # this chapter marked a scene and is owed a picture
        self.assertTrue(turn.borrow_room(), "chapter one was sent away from a room its own turn had claimed")
        self.assertEqual(self.taken, [], "a second lease promoted the tier under the expert's own picture")
        self.assertIsNone(turn.lease)
        self.assertFalse(turn._gate_closed())
        self.assertFalse(turn.hand_room_back(), "there was nothing of ours to hand back")
        self.assertTrue(turn._gate_closed(), "the next chapter may not draw in the middle of its own decoding")

    def test_a_chapter_boundary_with_a_picture_waiting_borrows_the_card_once(self):
        turn = watcher(svc=self.box)
        turn._jobs.append((0, SCENE_ONE))
        self.assertTrue(turn.borrow_room())
        self.assertEqual(len(self.taken), 1, "one boundary took the spare card more than once")
        self.assertIsNotNone(turn.lease)
        self.assertTrue(turn.hand_room_back())
        self.assertTrue(turn._gate_closed(), "the chapter after this one drew without asking for a room")
        self.assertEqual(self.taken[0].asks, [("hand_back", images_api.JIT_PROMOTE_EMPTY)],
                         "the room went back as the weights of the scene just drawn, not as free slots")

    def test_a_boundary_that_owes_the_card_nothing_borrows_nothing(self):
        turn = watcher()
        self.assertFalse(turn.borrow_room())
        self.assertEqual(self.taken, [], "a chapter that marked no scene still stepped the tier down")
        self.assertFalse(turn._gate_closed(), "and it closed the gate on the one verdict the turn may still fall back to")

    def test_a_chapter_that_writes_two_scenes_still_owes_the_next_chapter_its_picture(self):
        turn = watcher()
        turn.arm_chapter_markers()
        first = turn.markers.feed(MARK_ONE)[1]
        twice = turn.markers.feed(MARK_EXTRA)[1]
        self.assertEqual(first, [SCENE_ONE])
        self.assertEqual(twice, [], "one chapter was allowed to earn two pictures")
        self.assertEqual(turn.markers.found, 2, "a dropped marker stopped counting, so the ceiling drifted")
        turn.slots = 1                                    # the picture chapter one actually earned
        turn.arm_chapter_markers()                        # chapter two's boundary
        self.assertEqual(turn.markers.feed(MARK_TWO)[1], [SCENE_TWO],
                         "chapter two lost its picture to a marker chapter one had already dropped")

    def test_once_the_requests_own_ceiling_is_full_no_further_marker_is_accepted(self):
        turn = watcher(limit=2)
        for _ in range(2):
            turn.arm_chapter_markers()
            self.assertEqual(turn.markers.feed(MARK_ONE)[1], [SCENE_ONE])
            turn.slots += 1
        turn.arm_chapter_markers()
        self.assertEqual(turn.markers.feed(MARK_TWO)[1], [], "the ceiling the reader set was overrun")

    def test_a_turn_written_in_one_breath_keeps_the_ceiling_of_the_whole_request(self):
        turn = watcher(limit=4, chapter=False, chapters=1)
        turn.arm_chapter_markers()
        self.assertEqual(turn.markers.limit, 4, "a plain turn was capped to one chapter's picture")
        for _ in range(4):
            self.assertEqual(turn.markers.feed(MARK_ONE)[1], [SCENE_ONE])
        self.assertEqual(turn.markers.feed(MARK_TWO)[1], [])

    def test_a_turn_only_promises_another_chapter_while_its_own_ceiling_still_has_room(self):
        """serve/server.py chapter_chunks asks for the next chapter only while arm_chapter_markers answers True.

        A chapter that wrote no marker used to end the story; it no longer does, and the one case that must still
        end it is a request whose pictures are all filled - there is nothing left for a later chapter to write
        towards.  That answer is a return value now, so it is pinned here rather than left to the loop."""
        turn = watcher(limit=2)
        self.assertTrue(turn.arm_chapter_markers(), "a story that still owed a picture was told it was over")
        turn.markers.feed(MARK_ONE)
        turn.slots = 1                                    # the picture chapter one actually earned
        self.assertTrue(turn.arm_chapter_markers(), "one picture short of the ceiling, and the loop was told to stop")
        turn.markers.feed(MARK_TWO)
        turn.slots = 2                                    # the ceiling the reader set is now full
        self.assertFalse(turn.arm_chapter_markers(), "a full ceiling was reported as room for another chapter")
        # a plain turn was never asked to answer this: it has one ceiling and no chapter loop
        self.assertTrue(watcher(limit=4, chapter=False, chapters=1).arm_chapter_markers())


class HttpBox:
    """The POST /v1/chat/completions harness of serve/test_images_chapter_cycle.py, kept private to this file.

    Reusing that class would run its whole suite a second time under another name, so this is the same five spies
    and nothing else: the two tier asks of the spare card, every draw, every lease, what the server said, and every
    prompt the engine was handed.  No xmoe_rw backend here, so the watcher has no synthesis half - the story draws
    the ordinary way, which is exactly the path that has to keep working after attach_jit exists."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.httpd = None
        self.marks, self.tier, self.draws, self.leases, self.said, self.prompts = [], [], [], [], [], []
        self.real_lease, self.real_draw = images_api.take_gpu_lease, server_api.strata_image_for
        for target, name, hook in ((images_api, "take_gpu_lease", self._saw_lease),
                                   (server_api, "strata_image_for", self._saw_draw)):
            patcher = mock.patch.object(target, name, hook)
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None

    def _saw_lease(self, *args, **kwargs):
        room = self.real_lease(*args, **kwargs)
        self.leases.append(room)
        return room

    def _saw_draw(self, *args, **kwargs):
        self.draws.append({"prompt": args[2] if len(args) > 2 else "",
                           "with_lease": kwargs.get("lease") is not None,
                           "answer_running": getattr(self.engine, "running", False)})
        return self.real_draw(*args, **kwargs)

    def _tier(self, which, answer, *args, **kwargs):
        self.tier.append({"which": which, "args": args, "kwargs": kwargs})
        return dict(answer)

    def build(self, script):
        tok = ByteTokenizer()
        self.engine = Staged(tok, script, self.marks)
        self.svc = Service(self.engine, tok, ChatTemplate(TEMPLATE))
        self.svc.images = images_api.ImageGen(image_cfg(self.tmp.name, gpu_policy="l2_demote"))
        self.svc.images._say = lambda text: self.said.append(str(text))
        self.svc.l2_demote = lambda *a, **kw: self._tier("demote", DOWN, *a, **kw)
        self.svc.l2_promote = lambda *a, **kw: self._tier("promote", UP, *a, **kw)
        real_prepare = self.svc.prepare

        def spy(messages, *args, **kwargs):
            self.prompts.append([dict(m) if isinstance(m, dict) else m for m in (messages or [])])
            return real_prepare(messages, *args, **kwargs)

        self.svc.prepare = spy
        return self.svc

    def serve_it(self) -> int:
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        return self.port

    def stream(self, body):
        """One streamed answer, read whole: its frames as json, and the last frame on the wire."""
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            c.request("POST", CHAT, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            raw, status = r.read(), r.status
        finally:
            c.close()
        self.assertEqual(status, 200, raw[:400])
        frames = [f for f in raw.decode().split("\n\n") if f]
        payloads = [f.partition("data: ")[2] for f in frames if f.startswith("data: ")]
        return ([json.loads(p) for p in payloads if p.strip() != "[DONE]"], frames[-1])

    @staticmethod
    def endings(payloads) -> list:
        return [c for c in payloads if c.get("choices") and c["choices"][0].get("finish_reason")]


@mock.patch.object(images_api, "sd_cli_args", fake_args)
class OnePicturePerChapterOverHttp(HttpBox, unittest.TestCase):
    """What the live box got wrong over HTTP: chapter one answering the whole story, and its second marker taking
    chapter two's picture.  Slots, words, prompts and the tier's own ledger are read off one streamed answer."""

    CYCLED = {"max_images": 2, "chapter_cycle": True, "steps": 4, "seed": 7, "response_format": "b64_json"}

    def test_a_chapter_that_marks_two_scenes_earns_one_picture_and_the_next_chapter_keeps_hers(self):
        self.build([OUTLINE, CH_ONE_TWICE, CH_TWO])
        self.serve_it()
        payloads, last = self.stream(asked(auto_image=True, stream=True, max_tokens=400,
                                           image_options=dict(self.CYCLED)))
        self.assertEqual(last, "data: [DONE]")
        self.assertEqual([s["slot"] for s in slots_in(payloads)], [0, 1],
                         "one chapter filled the whole ceiling, the way the live box filled four slots in two seconds")
        pictures = pictures_in(payloads)
        self.assertEqual(len(pictures), 2, pictures)
        self.assertTrue(all(p.get("draw") for p in pictures), pictures)
        self.assertEqual([d["prompt"] for d in self.draws], [SCENE_ONE, SCENE_TWO],
                         "a marker the ceiling dropped still reached the card")
        words = words_in(payloads)
        for needle in ("Chapter one.", "Chapter two."):
            self.assertIn(needle, words)
        self.assertNotIn(SCENE_EXTRA, words, "a dropped marker leaked its own words into the story")
        self.assertNotIn("[[", words, "a marker left its brackets in the words the reader sees")
        self.assertEqual(len(self.endings(payloads)), 1, "the answer ended more than once")
        self.assertEqual([t["which"] for t in self.tier], ["demote", "promote", "demote", "promote"],
                         "the tier did not round trip once per chapter")
        for move in self.tier:
            if move["which"] == "promote":
                self.assertEqual("empty", move["kwargs"].get("mode"), move)
        self.assertEqual(len(self.leases), 1, "the spare card was borrowed more than once by one answer")

    def test_every_chapter_is_asked_for_alone_so_one_pass_cannot_write_the_whole_story(self):
        """Chapter one used to be asked with the reader's own turn and the whole of the reply budget, which is how
        a 2-chapter request came back as 5,208 tokens and four markers at once on the live box."""
        self.build([OUTLINE, CH_ONE_TWICE, CH_TWO])
        self.serve_it()
        payloads, last = self.stream(asked(auto_image=True, stream=True, max_tokens=400,
                                           image_options=dict(self.CYCLED)))
        self.assertEqual(last, "data: [DONE]")
        last_words = [p[-1].get("content") for p in self.prompts if p]
        first = [c for c in last_words if isinstance(c, str) and c.startswith("Write chapter 1 of 2 now.")]
        self.assertEqual(len(first), 1, "chapter one was asked with the whole story in front of it again")
        second = [c for c in last_words if isinstance(c, str)
                  and "continuing exactly where the previous chapter stopped" in c]
        self.assertEqual(len(second), 1, self.prompts)
        self.assertEqual(self.engine.calls, 3, "one pass per chapter plus Step 0: the engine was asked a different "
                                              "number of times")

    def test_a_request_that_never_asked_for_chapters_never_hears_of_them(self):
        """One picture is what one picture always was: no slot frame, the marker left in the prose the reader
        sees, the verdict this switch has always asked for, and the tier handed back with no mode word."""
        self.build([CH_ONE, VERDICT])
        self.serve_it()
        payloads, last = self.stream(asked(auto_image=True, stream=True, max_tokens=400,
                                           image_options={"max_images": 1, "steps": 4, "seed": 7,
                                                          "response_format": "b64_json"}))
        self.assertEqual(last, "data: [DONE]")
        self.assertEqual(slots_in(payloads), [], "a single-picture answer opened an inline slot nobody asked for")
        pics = pictures_in(payloads)
        self.assertEqual(len(pics), 1, pics)
        self.assertTrue(pics[0]["draw"], pics)
        self.assertNotIn("slot", pics[0], "the ordinary single picture grew a slot number")
        self.assertEqual(pics[0]["prompt"], "one ordinary picture", pics)
        self.assertIn(HEAD, words_in(payloads), "a marker nobody was watching for was swallowed from the prose")
        self.assertEqual(self.engine.calls, 2, "the answer plus the one verdict auto_image has always asked for")
        self.assertNotIn("Write chapter", json.dumps(self.prompts), "a plain turn was told about chapters")
        self.assertEqual([t["which"] for t in self.tier], ["demote", "promote"], self.tier)
        self.assertNotIn("mode", self.tier[-1]["kwargs"],
                         "a plain turn asked the engine for a mode word it never asked before")
        self.assertEqual(len(self.endings(payloads)), 1)


class TurnStandIn:
    """A turn's card lease, as the room's book sees it: a plain instance, which is the kind of thing a weak
    reference fits (a bare `object()` is not - and `L2Room._ref` then falls back to holding it by force)."""


class TheRoomIsLeased(unittest.TestCase):
    """The fourth bug, and the defence inside serve: a draw's demote is a lease, not a suggestion.

    Chapter two's picture had the spare card down at 2 banks of 43 (8,596 MiB free) and had not started rendering
    yet, when the synthesis worker's background walk - already yielded, cutoff_reason=render_arrived, for that very
    picture - asked for the whole tier back on its way out.  Nothing in the server knew the two were the same
    transaction, so it answered: 41 banks landed on the card the draw was standing on and pre_evolve died at
    400 MiB beside the 7.46 GiB already there.  Read it off the live log -
    out/logs/verify_c46_20261213_184331/server_8002.log L290 (the draw's demote), L341 (a promote with no
    "image job:" line beside it, which is how you can tell it was not the draw's), L344 (the OOM).

    What answers now: serve/images.py writes the name of whoever stepped the tier down into Service.l2_room
    (L2Room, held weakly) and Service.l2_promote (serve/server.py) turns any other voice away before the FIFO and
    before the engine.  The draw itself always gets through - it is the hand-back its own finally makes - so two
    turns that each borrowed a room cannot deadlock each other, and a name whose job or lease went away stops
    blocking the tier by itself.  The bookkeeping is invisible while the book is empty, which is every draw that
    never asked for the card.

    The engine is serve/test_l2_tier.py's own bank-table mock, sized to that box (43 banks of 170 MiB, plus the
    prompt path's 24 MiB, banks 0 and 1 pinned): 1,602 -> 8,596 MiB free on the way down and 43/43 active,
    1,602 MiB free on the way back are the exact numbers the live log printed, not numbers invented here."""

    BANKS, BANK_MIB, FREE_BEFORE, FREE_DURING = 43, 170, 1602, 8596

    def setUp(self):
        tok = ByteTokenizer()
        self.engine = BankEngine(tok, banks=self.BANKS, bank_mib=self.BANK_MIB, free_mib=self.FREE_BEFORE,
                                 pf_mib=24, may_go=set(range(2, self.BANKS)))
        self.engine.loaded = True
        self.svc = Service(self.engine, tok, ChatTemplate(TEMPLATE))
        self.said = []
        self.gen = types.SimpleNamespace(_say=lambda text: self.said.append(str(text)))
        self.cfg = {"allow_pf_bypass": True}

    # ------------------------------------------------------------------ what the box did, in miniature

    def tier(self) -> tuple:
        """(state, banks still resident, MiB free on the spare card) - the three numbers the log printed."""
        return (self.engine.state, sum(self.engine.live), self.engine.free)

    def promotes_asked(self) -> list:
        return [a for a in self.engine.asks if a[0] == "promote"]

    def step_down(self, lease=None, holders: int = 1) -> dict:
        """One picture's ask, through the real serve/images.py: demote all, then write the draw's name in the book."""
        job = {"l2": {}}
        if lease is not None:
            job["l2_lease"] = lease
            self.svc.gpu_lease = lease
        images_api._l2_step_down(self.svc, self.gen, job, self.cfg, "all", 0, 5.0, None, 1)
        self.assertTrue(job["l2"]["demote"]["ok"], job["l2"])
        self.assertEqual(len(self.svc.l2_room), holders, "the room the demote made is not in the draw's name")
        self.assertEqual(self.tier(), ("partial_l3", 2, self.FREE_DURING), self.said)
        return job

    # ------------------------------------------------------------------ the stranger, turned away

    def test_a_walk_that_gave_the_card_to_a_draw_cannot_step_the_banks_back_under_it(self):
        """The ask xmoe_rw's background tidy-up used to send: whole tier, no owner, no mode word.

        On the box it came a second before pre_evolve, and it was answered.  It may no longer be: the card belongs
        to the picture while its demote is live, and the walk that yielded (cutoff_reason=render_arrived) is not
        the hand-back's owner - the draw is."""
        job = self.step_down()
        out = self.svc.l2_promote(None, True, 1.0)
        self.assertIs(out["ok"], False, out)
        self.assertEqual(out["status"], "refused", out)
        self.assertIn("still standing in the room", out["why"], out)
        self.assertEqual([a[0] for a in self.engine.asks], ["demote"], "the refused ask never reached the engine")
        self.assertEqual(self.tier(), ("partial_l3", 2, self.FREE_DURING), "the draw kept the card it was given")
        self.assertEqual(job["l2"].get("promote"), None, "a refusal is somebody else's promote, not this job's")

    def test_a_refused_promote_says_why_once_and_never_prints_a_tier_move(self):
        """One line about the refusal, and no "[strata] L2 promote: ok=" line: a reader counting tier moves from
        the log must count only the moves that really moved the tier."""
        job = self.step_down()                                       # the draw is still standing in the room
        box = io.StringIO()
        with contextlib.redirect_stdout(box):
            out = self.svc.l2_promote(None, True, 1.0)
        self.assertIs(out["ok"], False, out)
        said = box.getvalue()
        self.assertIn("L2 promote: refused", said, said)
        self.assertNotIn("L2 promote: ok=", said, "the engine was never asked, so the log may not say it moved")

    def test_a_voice_that_never_borrowed_the_room_is_not_its_owner(self):
        """The book's own question, asked directly: an owner that is one of the holders gets "" (its own
        hand-back), and every other voice - including nobody at all - gets the reason it will be refused."""
        job = self.step_down()
        self.assertEqual(images_api.l2_room_busy(self.svc, images_api.l2_room_owner(job)), "",
                         "the draw standing in the room is the one voice that always gets through")
        self.assertIn("standing in the room", images_api.l2_room_busy(self.svc, None))
        self.assertIn("standing in the room", images_api.l2_room_busy(self.svc, object()))
        self.assertEqual(images_api.l2_room_busy(types.SimpleNamespace(), None), "",
                         "a service nobody has stepped a tier down for asks nobody's leave")

    # ------------------------------------------------------------------ the draw, handing it home

    def test_the_draw_hands_the_tier_home_exactly_once_and_only_then_may_a_stranger_ask(self):
        """The order the 8002 box needed: demote (lease), render, promote mode="empty" - one promote in total.

        The stranger's ask from the tests above is what would have made it two, and it never became one: here the
        walk asks first, is refused, and the picture's own hand-back is the only promote the engine hears."""
        job = self.step_down()
        self.assertIs(self.svc.l2_promote(None, True, 1.0)["ok"], False, "the walk asked first, as it did on the box")
        images_api._l2_step_up(self.svc, self.gen, job, 1.0, 3, images_api.JIT_PROMOTE_EMPTY)
        self.assertEqual(len(self.promotes_asked()), 1, self.engine.asks)
        self.assertEqual(self.engine.modes, ["empty"], "a chapter cycle hands back empty slots, as promised")
        self.assertEqual(self.tier(), ("active", self.BANKS, self.FREE_BEFORE), "the banks came home, all of them")
        self.assertEqual(len(self.svc.l2_room), 0, "the draw's name left the book with its draw")
        self.assertTrue(job["l2"]["promote"]["ok"], job["l2"])
        self.assertEqual(job["l2"]["promote"]["mode"], "empty", job["l2"]["promote"])
        # only now is the tier anybody else's to move again
        self.assertIs(self.svc.l2_promote(None, True, 1.0)["ok"], True, "the room is free once the picture is in hand")
        self.assertEqual(len(self.promotes_asked()), 2, self.engine.asks)

    def test_two_draws_that_each_borrowed_a_room_still_get_their_own_hand_back(self):
        """The design decision that keeps this from deadlocking: a holder is never held off by another holder.

        Two turns, each stepped down for its own picture (the second demote is idempotent, so both names are in
        the book).  Neither may be refused its way out, or the second turn would sit there until its lease timed
        out - only the voice from outside every holding is turned away."""
        first_lease, second_lease = TurnStandIn(), TurnStandIn()
        first = self.step_down(first_lease)
        self.svc.gpu_lease = None                                # turn one's answer is done; its room is not
        second = self.step_down(second_lease, holders=2)
        self.svc.gpu_lease = None
        self.assertEqual(len(self.svc.l2_room), 2, "two draws standing in the room")
        self.assertIn("standing in the room", images_api.l2_room_busy(self.svc, object()),
                      "a voice from outside both holdings is the one turned away")
        self.assertIs(self.svc.l2_promote(None, True, 1.0, mode="empty",
                                          owner=images_api.l2_room_owner(second))["ok"], True,
                      "a holder may not be refused its own hand-back by another holder")
        self.assertEqual(len(self.promotes_asked()), 1, self.engine.asks)
        images_api._l2_step_up(self.svc, self.gen, first, 1.0, 3, images_api.JIT_PROMOTE_EMPTY)
        self.assertEqual(len(self.svc.l2_room), 1, "one name leaves the book with its own draw")
        self.assertEqual(len(self.promotes_asked()), 2, self.engine.asks)
        images_api._l2_step_up(self.svc, self.gen, second, 1.0, 3, images_api.JIT_PROMOTE_EMPTY)
        self.assertEqual(len(self.svc.l2_room), 0, "both names leave, each with its own draw")
        self.assertEqual(len(self.promotes_asked()), 3, self.engine.asks)

    def test_a_name_that_went_away_without_a_hand_back_stops_blocking_the_tier_by_itself(self):
        """The book holds its names weakly, so the worst a missed line of bookkeeping can cost is one late promote.

        A job that was dropped without ever handing its room back must not leave the tier unable to come home for
        as long as the process lives: its token dies with the job dict, and the next promote simply goes through."""
        job = self.step_down()
        self.assertIs(self.svc.l2_promote(None, True, 1.0)["ok"], False, "while the job lives, the room is its own")
        del job
        gc.collect()
        self.assertEqual(len(self.svc.l2_room), 0, "the token went the way of the dict that kept it alive")
        self.assertIs(self.svc.l2_promote(None, True, 1.0)["ok"], True, "and the tier came home on the next ask")

    def test_a_lease_that_vanished_without_releasing_lets_the_tier_come_home(self):
        """Same healing on the other kind of name: the turn's lease, which the book also holds weakly."""
        lease = TurnStandIn()
        job = self.step_down(lease)
        self.assertIs(self.svc.gpu_lease, lease)
        job.clear()                      # the request's finally forgot the room had been borrowed
        self.svc.gpu_lease = None        # ... and the turn itself went away without release()
        del lease
        gc.collect()
        self.assertEqual(len(self.svc.l2_room), 0)
        self.assertIs(self.svc.l2_promote(None, True, 1.0)["ok"], True)

    def test_a_draw_that_never_asked_for_the_card_is_left_exactly_as_it_was(self):
        """Nothing here reaches a plain turn: an empty book is an open door, and the promote it makes is the
        promote it always made - one ask, whole tier, no mode word, the engine's own line printed as ever."""
        box = io.StringIO()
        with contextlib.redirect_stdout(box):
            out = self.svc.l2_promote(None, True, 2.5)
        self.assertIs(out["ok"], True, out)
        self.assertEqual(self.engine.asks, [("promote", None, True, 2.5)], self.engine.asks)
        self.assertEqual(self.engine.modes, [""], "no mode word for a draw that never asked for one")
        self.assertIn("[strata] L2 promote: ok=True", box.getvalue())
        self.assertNotIn("refused", box.getvalue())


class TheRoomIsLeasedOverHttp(TheRoomIsLeased):
    """The same lease seen from the wire, which is how the worker's tidy-up asks: POST /v1/l2/promote.

    Subclassing keeps the whole suite running twice - once through the service object, once through a real socket
    - which is worth it here because the live bug came in over HTTP with nobody holding a Python reference to
    anything.  One test of its own cares about the status code: a stranger gets 503 with the reason, an operator
    gets past it with "force": true, and the draw standing in the room never needed either."""

    def setUp(self):
        super().setUp()
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def post(self, path: str, body: dict) -> tuple:
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            response = urllib.request.urlopen(req, timeout=30)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            raw = response.read()
            return response.status, (json.loads(raw) if raw[:1] in (b"{", b"[") else raw)

    def test_the_wires_answer_a_stranger_503_and_an_operator_with_force(self):
        job = self.step_down()
        code, body = self.post("/v1/l2/promote", {"mode": "empty"})
        self.assertEqual(code, 503, body)
        self.assertIn("still standing in the room", body["error"]["message"], body)
        self.assertIs(body["ok"], False, body)
        self.assertEqual([a[0] for a in self.engine.asks], ["demote"], "a refused promote never reached the engine")
        self.assertEqual(self.tier(), ("partial_l3", 2, self.FREE_DURING), body)
        # the operator's way out of a tier that will not come home on its own
        code, body = self.post("/v1/l2/promote", {"force": True})
        self.assertEqual(code, 200, body)
        self.assertEqual(self.engine.modes, [""], "force with no mode word is the ordinary whole-tier hand-back")
        self.assertEqual(self.tier(), ("active", self.BANKS, self.FREE_BEFORE), body)
        # and the draw that is still standing there hands it back the usual way, without a fight
        images_api._l2_step_up(self.svc, self.gen, job, 1.0, 3, images_api.JIT_PROMOTE_EMPTY)
        self.assertEqual(len(self.promotes_asked()), 2, self.engine.asks)
        self.assertEqual(len(self.svc.l2_room), 0)


class StrictTapEngine(GrownEngine):
    """The tier-and-tap mock of serve/test_images_jit.py, except that it refuses a folder that is already gone.

    A live engine flushes its hidden states into the directory the request line named with tap=, and a directory
    that is gone makes it print "h_pre-10.npy.tmp-...: No such file or directory" and take nothing at all
    (engine/src/split/src/tap_rules.hpp; the words themselves come from engine/src/split/tools/sfnx.cpp).
    GrownEngine mkdirs the folder back before writing, so the live box's failure could never show up here: the
    second chapter's ask simply grew its own folder again and every row looked fine.  This mock records, for each
    ask that arrived with tap words, the folder it was handed and whether that folder was still there, and leaves
    rows only when it was - which is what turns "the folder outlived the chapter that made it" into a measurement.
    """

    def __init__(self, tok, script):
        super().__init__(tok, script)
        self.tap_asks: list = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        where = getattr(cancel, "_strata_tap", None)
        row = None
        if where and self.can_tap:
            self.seq += 1
            tap = Path(where)
            live = tap.is_dir()
            self.tap_asks.append({"seq": self.seq, "folder": tap.name, "live": live})
            if live:
                npy(tap / f"h_pre-{self.seq}.npy", 16)
                self._tap_route(f"TAP {self.seq} pre={tap / f'h_pre-{self.seq}.npy'} pre_rows=16 dim={DIM} "
                                f"layer=31 cold=3:12,7:900")
                row = self.seq
        got = list(self.reply.generate(ids, max_new, sampling, cancel, embeddings))
        for i, tok in enumerate(got):
            if row is not None and i == len(got) - 1:
                npy(Path(where) / f"h_post-{row}.npy", 1)
                self._tap_route(f"TAP {row} post={Path(where) / f'h_post-{row}.npy'} rows=1 dim={DIM} layer=31")
            yield tok


@mock.patch.object(images_api, "sd_cli_args", fake_args)
class TheTapFolderOutlivesTheChapterThatMadeIt(unittest.TestCase):
    """Bug 5, read off the same 8002 run: chapters two and three asked the engine to flush into a folder that
    chapter one's synthesis turn had already swept, so neither of them ever got a hidden state back.

    The folder is put on the request's own cancel event (serve/server.py _jit_arm), and serve/server.py
    tap_suffix reads that event afresh for every request line - so serve/server.py chapter_chunks, which asks each
    chapter through the same event, keeps re-arming the engine with the words chapter one's line put there.  The
    turn that grew beside chapter one ends with chapter one's picture, and until now its finally swept the folder
    with it: engine_8002.log then printed the same missing file twice per chapter, for the one directory
    served/jit-tap-dyf8s0u_, at seq 10 and again at seq 14.  The request owns the folder now and serve/server.py
    _jit_finish is the only thing that sweeps it, which is what this measures: every ask gets a live folder, all
    the chapters' rows sit in ONE directory, that directory is swept exactly once, and after it nothing named
    jit-tap-* is left behind.  The drawer is stood in for (serve/images.py JitWorker) so the whole thing runs on
    the CPU, and chapter two's ordinary draw is stood in for as well - this test is about a folder, not a GPU."""

    ASK = {"backend": images_api.JIT_RUNNER, "model": CKPT, "seed": 7, "max_images": 2, "steps": 4,
           "response_format": "b64_json"}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.httpd = None
        self.ordinary = DrawStandIn()
        patcher = mock.patch.object(server_api, "strata_image_for", self.ordinary)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None

    def watch_sweeps(self) -> list:
        """Every tap folder removed while the request ran, with the rows still inside it at that moment.  Both
        halves ask for the module global (serve/server.py _jit_finish and serve/images.py JitTurn._run), so one
        wrapper sees whichever of them decided the folder had had its turn."""
        real, seen = images_api.jit_sweep_tap, []

        def peek(where):
            folder = Path(where)
            rows = sorted(p.name for p in folder.glob("h_*.npy")) if folder.is_dir() else []
            seen.append({"folder": folder.name, "rows": rows})
            return real(where)

        images_api.jit_sweep_tap = peek
        self.addCleanup(setattr, images_api, "jit_sweep_tap", real)
        return seen

    def build(self):
        cfg = jit_cfg(self.d)
        cfg["xmoe_rw_bootstrap_prompts"] = []     # no vocabulary ask: this test is about one folder's lifetime
        self.engine = StrictTapEngine(ByteTokenizer(), [OUTLINE, CH_ONE, CH_TWO])
        self.engine.loaded = True                 # Service only moves the tier of an engine it believes is answering
        self.svc = Service(self.engine, getattr(self.engine, "tok", None) or ByteTokenizer(), ChatTemplate(TEMPLATE))
        self.svc.images = images_api.ImageGen(cfg)
        pipe = PipeStandIn()
        patcher = mock.patch.object(images_api, "JitWorker", lambda *a, **kw: pipe)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.swept = self.watch_sweeps()
        self.httpd = serve(self.svc, port=0)
        return self.svc

    def stream(self, body):
        """One streamed answer, read whole: its frames as json, and the last frame on the wire."""
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=120)
        try:
            c.request("POST", CHAT, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            raw, status = r.read(), r.status
        finally:
            c.close()
        self.assertEqual(status, 200, raw[:400])
        frames = [f for f in raw.decode().split("\n\n") if f]
        payloads = [f.partition("data: ")[2] for f in frames if f.startswith("data: ")]
        return ([json.loads(p) for p in payloads if p.strip() != "[DONE]"], frames[-1])

    def test_every_chapter_of_an_answer_is_still_handed_the_folder_the_first_one_opened(self):
        self.build()
        payloads, last = self.stream(asked(auto_image=True, stream=True, max_tokens=400,
                                           image_options=dict(self.ASK)))
        self.assertEqual(last, "data: [DONE]")
        # the story itself came through: two chapters, two slots, chapter one's picture from the expert that
        # already held the room and chapter two's from the card, which is how it was before this fix as well
        self.assertEqual([s["slot"] for s in slots_in(payloads)], [0, 1], payloads)
        pictures = pictures_in(payloads)
        self.assertEqual(len(pictures), 2, pictures)
        self.assertIs(True, pictures[0].get("encoder_skipped"), pictures[0])
        self.assertEqual([c["args"][2] for c in self.ordinary.calls], [SCENE_TWO], self.ordinary.calls)
        self.assertEqual(self.engine.calls, 3, "Step 0 plus one ask per chapter, and nothing else")
        # ... and what the live box lost: the tap folder every one of those asks was handed
        asks = self.engine.tap_asks
        self.assertGreaterEqual(len(asks), 2, f"only the first chapter was ever armed with a tap: {asks}")
        self.assertEqual([a for a in asks if not a["live"]], [],
                         f"a chapter asked the engine to flush into a folder that had already been swept: {asks}")
        folders = {a["folder"] for a in asks}
        self.assertEqual(len(folders), 1, f"one request grew more than one tap folder: {asks}")
        # The sweep is the request's own finally (serve/server.py, _jit_finish), which runs after the last frame is
        # on the wire, so the list can still be empty when a streamed answer has already been read whole: waiting
        # for it is what makes "swept exactly once, with every chapter's rows inside" a check instead of luck.
        self.assertTrue(wait_for(lambda: bool(self.swept), 10.0),
                        f"the tap folder was never swept: {self.swept}")
        swept = [s for s in self.swept if s["folder"] in folders]
        self.assertEqual(len(swept), 1, f"the tap folder was swept more than once: {self.swept}")
        rows = sorted(r for r in swept[0]["rows"] if r.startswith("h_pre-"))
        self.assertGreaterEqual(len(rows), 2,
                                f"the folder left with chapter one's rows, and the later chapters wrote nothing: "
                                f"{swept}")
        self.assertEqual([s["folder"] for s in self.swept], [swept[0]["folder"]] * len(self.swept), self.swept)
        wait_tier_back(self.engine)
        # nothing of this request outlives it: no folder, and no row inside one
        store = Path(self.svc.images.dir)
        self.assertTrue(wait_for(lambda: not list(store.glob("jit-tap-*")), 10.0),
                        f"a tap folder outlived its own request: {sorted(p.name for p in store.iterdir())}")
