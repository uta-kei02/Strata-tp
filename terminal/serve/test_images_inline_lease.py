"""Commit 41: one turn borrows the spare card once, before its answer is asked.

"auto_image": true with "image_options": {"max_images": n} lets a long answer mark its own scenes, and Commit 40
wove those pictures into the stream.  The live box then showed what each of those draws was really paying for: it
stepped the engine's L2 tier down and back by itself, and that cost twice.  Scene #1 could not demote while its
own story was still decoding (serve/server.py _l2_cmd is read between token windows, nothing else), so it started
drawing 27 s late - when the story was over; and a turn of four scenes paid for four round trips, 29.1 s of them.

serve/images.py take_gpu_lease asks once instead, while the answer has not started and the engine's stage is
empty, and serve/server.py InlinePictureTurn.arm_card calls it at exactly that moment.  Every scene of that turn
then rides the lease (gpu_turn(lease=...)) and asks for nothing, and the tier goes home once, in the request's own
finally.  These tests watch the two tier moves, the answer's own progress and the card's visits from outside, so
"the first picture drew beside the words" and "one demote, one promote, three scenes" are measurements.

Commit 42 joins them for the last half of the same story: the answer ended, the card was still drawing, and the
frames for those scenes were collected and written only once the LAST picture landed - so a reader watched
placeholders for ~100 s and then every illustration appeared together.  serve/server.py iter_wait_frames() hands
each frame to the connection as the card finishes it, and the tests below read the raw stream as it arrives to
prove that: a scene is readable while the next one is still blocked on the card.

    python -m unittest serve.test_images_inline_lease -v
"""
from __future__ import annotations

import base64
import contextlib
import http.client
import json
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import images as images_api                                       # noqa: E402
from serve import server as server_api                                      # noqa: E402
from serve.frontend import ChatTemplate                                     # noqa: E402
from serve.server import (ByteTokenizer, InlinePictureTurn, Service, inline_results,
                          serve)                                             # noqa: E402
from serve.test_images import fake_args, image_cfg                           # noqa: E402
from serve.test_images_auto import Counting, fake_png                        # noqa: E402
from serve.test_images_inline_stream import (                               # noqa: E402
    CLEAN_TWO, MARK_ONE, MARK_TWO, PLAIN, SCENE_ONE, SCENE_THREE, SCENE_TWO, STORY, STORY_TWO, VERDICT, asked,
    pictures_in, words_in)

TEMPLATE = ROOT / "serve" / "chat_template.jinja"
CHAT = "/v1/chat/completions"

# what the spare card says when it is asked for room, and when that room is handed back
DOWN = {"ok": True, "state": "partial_l3", "took_ms": 2378.0, "met_target": True, "free_before_mib": 1647.0,
        "free_after_mib": 3417.5, "banks_active": 34, "banks_total": 43, "banks_demoted": 9}
UP = {"ok": True, "state": "active", "took_ms": 780.0, "met_target": True, "free_after_mib": 980.0,
      "banks_active": 43, "banks_total": 43}

MOVES = ("demote", "promote", "draw_end")     # the card's ledger: one room, then every picture, then home
TIER = ("demote", "promote")                 # the two engine moves on their own
GATE_WAIT_S = 30.0                           # how long a stand-in picture is allowed to be held by a test
FIRST_FRAME_S = 8.0                          # ... and how long a finished scene may take to reach the reader


def chunk(text, finish=False):
    choice = {"delta": {"content": text}} if text else {"delta": {}}
    if finish:
        choice["finish_reason"] = "stop"
    return {"id": "chatcmpl-lease", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [choice]}


def moves_in(marks, which=MOVES) -> list:
    """The card's ledger, out of a timeline that also holds the answer's own start and end."""
    return [m for m in marks if m in which]


def frames_until(stream, needle: str, timeout: float = FIRST_FRAME_S) -> bool:
    """Read until a frame containing `needle` has arrived; False when the wait ran out.  `until()` reads payloads,
    and the end of a stream is not a payload - so this is how a test knows the reader saw the word "done"."""
    deadline = time.monotonic() + timeout
    while needle not in stream.frames:
        left = deadline - time.monotonic()
        if left <= 0 or stream.ended:
            return False
        stream.event(min(left, 0.5))
    return True


class LiveStream:
    """One /v1/chat/completions stream read straight off the socket, event by event.

    `stream()` below is what the commit-41 tests use, and it reads the whole response before looking at it - the
    exact blind spot Commit 42 is about.  A frame the server flushed while scene #2 was still on the card has to
    be readable at that moment, so this takes the raw bytes and cuts them where an SSE event ends, and keeps
    every event in arrival order for the assertions that come after.  This server speaks HTTP/1.0 for exactly
    that reason (serve/server.py Handler.protocol_version): the connection closing is the end of the stream."""

    def __init__(self, port: int, body: dict, timeout: float = 60.0):
        self.sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
        raw = json.dumps(body).encode()
        head = (f"POST {CHAT} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(raw)}\r\n\r\n").encode()
        self.sock.sendall(head + raw)
        self.buf, self.ended, self.frames = b"", False, []
        self._read_head(timeout)

    def _pump(self, deadline: float) -> bool:
        """One socket read into the buffer; False when the peer is gone or the deadline ran out."""
        left = deadline - time.monotonic()
        if left <= 0:
            return False
        self.sock.settimeout(min(left, 0.25))
        try:
            piece = self.sock.recv(65536)
        except (TimeoutError, socket.timeout):
            return True                                     # nothing yet, but the stream is still open
        except OSError:
            self.ended = True
            return False
        if not piece:
            self.ended = True
            return False
        self.buf += piece
        return True

    def _read_head(self, timeout: float) -> int:
        deadline = time.monotonic() + timeout
        while b"\r\n\r\n" not in self.buf:
            if not self._pump(deadline):
                raise AssertionError(f"the stream sent no response headers: {self.buf[:200]!r}")
        head, self.buf = self.buf.split(b"\r\n\r\n", 1)
        self.status = int(head.split(b"\r\n", 1)[0].split(b" ")[1])
        return self.status

    def event(self, timeout: float = 8.0):
        """The next SSE event body, or None when `timeout` ran out (or the connection ended).  `elapsed` is how
        long that wait took: the number the live box got wrong by about a hundred seconds.  A pump that hands back
        False IS the deadline (or the peer going away), so the wait ends there: spinning on it would hold a test
        open forever on a stream with nothing more to say - which is exactly what a tail nobody flushed looks
        like, and the reason this harness ever needs to notice the difference."""
        deadline, started = time.monotonic() + timeout, time.monotonic()
        while b"\n\n" not in self.buf and not self.ended:
            if not self._pump(deadline):
                break                                       # ran out, or the connection is over
        self.elapsed = time.monotonic() - started
        if b"\n\n" not in self.buf:
            return None
        body, self.buf = self.buf.split(b"\n\n", 1)
        self.frames.append(body.decode())
        return self.frames[-1]

    def payloads(self) -> list:
        """The JSON payloads read so far, in order - keep-alive comments and [DONE] are not payloads."""
        out = []
        for frame in self.frames:
            for line in frame.split("\n"):
                if line.startswith("data: ") and line[6:].strip() not in ("", "[DONE]"):
                    out.append(json.loads(line[6:]))
        return out

    def until(self, pick, timeout: float = FIRST_FRAME_S):
        """Read until `pick(payloads)` finds something and hand it back; None when the wait ran out.  Everything
        read on the way stays in `frames`, so the order the stream really delivered can still be asserted."""
        deadline = time.monotonic() + timeout
        while True:
            hit = pick(self.payloads())
            if hit is not None:
                return hit
            left = deadline - time.monotonic()
            if left <= 0 or self.ended:
                return None
            self.event(min(left, 0.5))

    def drain(self, timeout: float = 60.0) -> list:
        """The rest of the stream, to the end.  HTTP/1.0: the connection closes right after [DONE], so the end of
        the stream is also the end of the request - its finally, promote included, has run by then."""
        deadline = time.monotonic() + timeout
        while not self.ended and time.monotonic() < deadline:
            self.event(min(1.0, max(0.05, deadline - time.monotonic())))
        return self.frames

    def walk_away(self) -> None:
        """Close the tab: an RST, so the write the server makes when the scene it was waiting for lands fails
        instead of vanishing into a buffer nobody will ever read."""
        with contextlib.suppress(OSError):
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        with contextlib.suppress(OSError):
            self.sock.close()

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.sock.close()


class Staged(Counting):
    """The scripted engine, plus the two moments that matter here: the answer started decoding, and it stopped.
    `running` is what a picture is measured against - drawing while it is set means drawing beside the words."""

    def __init__(self, tok, script, marks=None, delay_s: float = 0.0):
        super().__init__(tok, script)
        self.delay = delay_s
        self.marks, self.running = marks if marks is not None else [], False

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.running = True
        self.marks.append("answer_start")
        try:
            yield from super().generate(ids, max_new, sampling, cancel, embeddings)
        finally:
            self.running = False
            self.marks.append("answer_end")


@mock.patch.object(images_api, "sd_cli_args", fake_args)
class CardStandIn(unittest.TestCase):
    """A service whose spare card answers both tier asks on request, under a story that marks its own scenes.

    Both sides are watched with spies around the real code - images_api.take_gpu_lease, and server_api's
    strata_image_for - so the pictures are the real stand-in pngs and the tier moves are the real ones, only
    counted.  One build per test; its ledgers are cleared as it runs, so a subTest starts clean too."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.marks, self.tier, self.draws, self.leases = [], [], [], []
        self.gates = {}                     # prompt -> Event: hold one scene on the card, on purpose
        self.refuse_lease = False
        self.httpd = None
        self.real_lease, self.real_draw = images_api.take_gpu_lease, server_api.strata_image_for
        for target, name, hook in ((images_api, "take_gpu_lease", self._saw_lease),
                                   (server_api, "strata_image_for", self._saw_draw)):
            patcher = mock.patch.object(target, name, hook)
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        self.stop_server()
        self.tmp.cleanup()

    # ---- the two spies ---------------------------------------------------------------------------------------

    def _saw_lease(self, *args, **kwargs):
        """Did this turn ask for the room, and did it get it?  `refuse_lease` stands in for a card already busy
        with somebody else's picture, or an engine that will not move its tier: the turn must carry on anyway."""
        out = None if self.refuse_lease else self.real_lease(*args, **kwargs)
        self.leases.append(out)
        return out

    def _saw_draw(self, *args, **kwargs):
        """One visit to the card: whether the answer was still being decoded when it started, the lease it rode on
        if any, and when it finished.  The pipeline underneath is the real one."""
        record = {"engine_calls": self.engine.calls, "answer_running": self.engine.running,
                  "with_lease": kwargs.get("lease") is not None, "prompt": args[2] if len(args) > 2 else "",
                  "finished": False}
        self.draws.append(record)
        self.marks.append("draw_start")
        gate = self.gates.get(record["prompt"])
        if gate is not None:
            gate.wait(GATE_WAIT_S)                          # the test is looking; the card may wait
        try:
            return self.real_draw(*args, **kwargs)
        finally:
            record["finished"] = True
            self.marks.append("draw_end")

    def _tier(self, which, answer, *args, **kwargs):
        self.marks.append(which)
        self.tier.append({"which": which, "args": args, "engine_calls": self.engine.calls,
                          "answer_running": self.engine.running})
        return dict(answer)

    # ---- the stage -------------------------------------------------------------------------------------------

    def build(self, script, gpu_policy: str = "l2_demote", delay_s: float = 0.0):
        for bucket in (self.marks, self.tier, self.draws, self.leases):
            del bucket[:]
        self.gates.clear()
        tok = ByteTokenizer()
        self.engine = Staged(tok, script, self.marks, delay_s)
        self.svc = Service(self.engine, tok, ChatTemplate(TEMPLATE))
        self.svc.images = images_api.ImageGen(image_cfg(self.tmp.name, gpu_policy=gpu_policy))
        self.svc.l2_demote = lambda *a, **kw: self._tier("demote", DOWN, *a, **kw)
        self.svc.l2_promote = lambda *a, **kw: self._tier("promote", UP, *a, **kw)
        return self.svc

    def serve_it(self):
        self.stop_server()
        self.httpd = serve(self.svc, port=0)
        return self.httpd.server_address[1]

    def stop_server(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None

    def stream(self, body):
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

    def settle(self, promotes: int = 1, seconds: float = 8.0) -> bool:
        """Wait for the tier to come home.  [DONE] goes out before the request's finally does, so a test that read
        the whole stream still has a moment to wait for the last move it is measuring."""
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            if sum(1 for t in self.tier if t["which"] == "promote") >= promotes:
                return True
            time.sleep(0.02)
        return False

    def held(self) -> bool:
        """Is somebody else holding the drawer?  ImageGen.lock is reentrant, so the only honest answer comes from a
        thread that never took it - and a lease must never take it, because the turn that borrows the card asks on
        its own thread and draws on a worker's (serve/images.py _card_idle)."""
        box = []

        def knock():
            got = self.svc.images.lock.acquire(blocking=False)
            if got:
                self.svc.images.lock.release()
            box.append(got)

        knock_thread = threading.Thread(target=knock, daemon=True)
        knock_thread.start()
        knock_thread.join(5.0)
        return not box

    def picture_options(self, **kw) -> dict:
        return {"max_images": 4, "seed": 5, "response_format": "b64_json", **kw}

    # ---- the live box, reproduced ----------------------------------------------------------------------------

    def test_the_first_scene_draws_beside_the_answer_because_the_room_was_taken_first(self):
        """The 27 s wait, in one assertion: scene #1 used to be granted its demote only once the story had ended.
        Borrowed first, the marker's picture is on the card while the words are still arriving."""
        self.build([STORY_TWO], delay_s=0.010)
        self.serve_it()
        chunks, last = self.stream(asked(auto_image=True, stream=True, image_options=self.picture_options()))
        self.assertTrue(self.settle(1), self.tier)
        self.assertEqual(last, "data: [DONE]")
        self.assertEqual(words_in(chunks), CLEAN_TWO)
        pics = pictures_in(chunks)
        self.assertEqual([p["slot"] for p in pics], [0, 1])
        self.assertTrue(all(p["draw"] and p["gpu_policy"] == "l2_demote" for p in pics), pics)
        self.assertEqual(base64.b64decode(pics[0]["b64_json"]), fake_png(1024, 1024, 5, SCENE_ONE))
        closing = next(i for i, c in enumerate(chunks)
                       if c.get("choices") and c["choices"][0].get("finish_reason"))
        drawn = [i for i, c in enumerate(chunks) if "strata_image" in c]
        self.assertTrue(all(i < closing for i in drawn), (drawn, closing))
        # the room: borrowed once, and borrowed before the engine was asked for a single token of this answer
        self.assertEqual(len(self.leases), 1)
        self.assertIsNotNone(self.leases[0])
        self.assertEqual([t["which"] for t in self.tier], ["demote", "promote"])
        self.assertEqual(self.tier[0]["engine_calls"], 0)
        self.assertEqual(self.marks[:2], ["demote", "answer_start"])
        # and the proof that this is parallel: the first scene drew while this same answer was still decoding
        self.assertIs(self.draws[0]["answer_running"], True)
        self.assertEqual(self.draws[0]["engine_calls"], 1)
        self.assertTrue(all(d["with_lease"] for d in self.draws), self.draws)
        self.assertEqual(self.engine.calls, 1)

    def test_three_scenes_step_the_tier_down_once_and_back_once(self):
        """Four round trips - 29.1 s on the live box - become one: demote, every picture, promote.  Nothing in
        between belongs to the tier, because the turn never let go of the room it had already taken."""
        self.build([STORY], delay_s=0.008)
        self.serve_it()
        chunks, last = self.stream(asked(auto_image=True, stream=True, image_options=self.picture_options()))
        self.assertTrue(self.settle(1), self.tier)
        self.assertEqual(last, "data: [DONE]")
        pics = pictures_in(chunks)
        self.assertEqual([p["slot"] for p in pics], [0, 1, 2])
        self.assertTrue(all(p["draw"] for p in pics), pics)
        self.assertEqual([p["prompt"] for p in pics], [SCENE_ONE, SCENE_TWO, SCENE_THREE])
        self.assertEqual(self.engine.calls, 1)                                  # a marked story needs no verdict
        self.assertEqual(moves_in(self.marks), ["demote", "draw_end", "draw_end", "draw_end", "promote"])
        self.assertEqual(len(self.leases), 1)
        self.assertTrue(all(d["with_lease"] for d in self.draws), self.draws)

    def test_an_answer_that_marked_nothing_draws_its_one_picture_in_the_same_room(self):
        """No marker is no reason to hand the tier back and take it down again: the ordinary one-picture verdict is
        served in the room this turn already borrowed, and then that room goes home exactly once."""
        self.build([PLAIN, VERDICT])
        self.serve_it()
        chunks, last = self.stream(asked(auto_image=True, stream=True, image_options=self.picture_options()))
        self.assertTrue(self.settle(1), self.tier)
        self.assertEqual(last, "data: [DONE]")
        pics = pictures_in(chunks)
        self.assertEqual(len(pics), 1)
        self.assertTrue(pics[0]["draw"], pics)
        self.assertEqual(pics[0]["prompt"], "one ordinary picture")
        self.assertNotIn("slot", pics[0])                                       # the old picture, the old shape
        self.assertEqual(self.engine.calls, 2)                                  # the answer, then the verdict
        self.assertEqual(moves_in(self.marks), ["demote", "draw_end", "promote"])
        self.assertEqual(self.tier[0]["engine_calls"], 0)                       # no second demote for the verdict
        self.assertIs(self.draws[0]["with_lease"], True)

    def test_a_turn_that_never_raised_its_ceiling_never_borrows_the_card(self):
        """Backward compatibility, measured at the tier: a request that did not ask for several pictures never
        hears of the lease, and its picture takes and gives back its room exactly the way it always did."""
        for label, options in (("no image_options at all", None), ("one picture", {"max_images": 1})):
            with self.subTest(label):
                self.build([PLAIN, VERDICT])
                self.serve_it()
                body = asked(auto_image=True, stream=True)
                if options is not None:
                    body["image_options"] = options
                chunks, last = self.stream(body)
                self.assertTrue(self.settle(1), self.tier)
                self.assertEqual(last, "data: [DONE]")
                self.assertEqual(self.leases, [])                               # arm_card was never even asked
                self.assertEqual([p["prompt"] for p in pictures_in(chunks)], ["one ordinary picture"])
                self.assertEqual(moves_in(self.marks, TIER), ["demote", "promote"])
                demote = next(t for t in self.tier if t["which"] == "demote")
                self.assertGreaterEqual(demote["engine_calls"], 1)              # the old path: after the answer
                self.assertIs(demote["answer_running"], False)

    def test_a_turn_still_tells_its_story_when_the_room_cannot_be_borrowed(self):
        """A lease is a favour.  When it cannot be had the reader loses nothing: every scene still draws, each
        with its own demote and promote - which is precisely the behaviour the lease exists to improve on."""
        self.build([STORY_TWO], delay_s=0.010)
        self.refuse_lease = True
        self.serve_it()
        chunks, last = self.stream(asked(auto_image=True, stream=True, image_options=self.picture_options()))
        self.assertTrue(self.settle(2), self.tier)
        self.assertEqual(last, "data: [DONE]")
        self.assertEqual(words_in(chunks), CLEAN_TWO)
        pics = pictures_in(chunks)
        self.assertEqual([p["slot"] for p in pics], [0, 1])
        self.assertTrue(all(p["draw"] for p in pics), pics)
        self.assertEqual(self.leases, [None])
        self.assertEqual(moves_in(self.marks, TIER), ["demote", "promote", "demote", "promote"])
        self.assertIs(self.draws[0]["with_lease"], False)                       # no draw rode on anything
        self.assertTrue(all(d["answer_running"] for d in self.draws), self.draws)

    def test_a_reader_that_walks_away_hands_the_room_back_once(self):
        """The request's finally releases the lease whatever else happened - an abort, a join, a finally that ran
        twice for one request - and the tier goes back exactly once.  The drawer was never the lease's to hold
        (serve/images.py _card_idle), so nothing of anybody else's is waiting on it either."""
        self.build([STORY_TWO])
        turn = InlinePictureTurn(self.svc, {"steps": 4}, "", threading.Event(), 4)
        turn.arm_card(asked()["messages"])
        lease = turn.lease
        self.assertIsNotNone(lease)
        self.assertEqual([t["which"] for t in self.tier], ["demote"])
        self.assertIs(self.svc.gpu_lease, lease)                                # the tier is this turn's
        self.assertFalse(self.held())                                           # the drawer is still open
        turn.abort()
        turn.join()
        turn.give_card_back()
        turn.give_card_back()                                                   # a second ending steps nothing
        self.assertEqual([t["which"] for t in self.tier], ["demote", "promote"])
        self.assertTrue(lease.released)
        self.assertIs(lease.l2["held"], False)
        self.assertIsNone(turn.lease)
        self.assertIsNone(self.svc.gpu_lease)                                   # the room is the next turn's

    def test_a_picture_still_on_the_card_is_allowed_to_finish_before_the_promote(self):
        """A reader that goes away mid-scene must not leave the banks stepping back up under a draw: the card
        finishes the picture it has, and only then does the tier go home."""
        self.build([STORY_TWO])
        turn = InlinePictureTurn(self.svc, {"steps": 4}, "", threading.Event(), 4)
        turn.arm_card(asked()["messages"])
        turn.watch(chunk(f"one {MARK_ONE} two"))
        until = time.monotonic() + 5.0
        while not self.draws and time.monotonic() < until:                      # scene #1 is on the card
            time.sleep(0.02)
        self.assertEqual(len(self.draws), 1, self.draws)
        turn.abort()
        turn.join()
        turn.give_card_back()
        self.assertIs(self.draws[0]["finished"], True)
        self.assertEqual(moves_in(self.marks), ["demote", "draw_end", "promote"])

    # ---- the stream, scene by scene (Commit 42) --------------------------------------------------------------

    @staticmethod
    def _closing(payloads):
        """The chunk that ended the answer, once it has been read."""
        return next((c for c in payloads if c.get("choices") and c["choices"][0].get("finish_reason")), None)

    @staticmethod
    def _scene(payloads, slot: int):
        """The frame that carries scene `slot`'s finished picture, once it has been read."""
        return next((x for x in pictures_in(payloads) if x.get("slot") == slot), None)

    def test_a_late_scene_reaches_the_reader_the_moment_the_card_finishes_it(self):
        """The ~100 s batch, undone.  wait_frames() used to collect every owed frame and hand the list back only
        once the LAST promised picture had landed, so while the story's remaining scenes drew the connection
        wrote nothing at all - and then every illustration appeared together.  serve/server.py
        iter_wait_frames() hands each frame to the request as the card finishes it, so here scene #1 is readable
        with scene #2 still on the card.

        Both scenes are gated on the card and let go one at a time, so "the next one is not finished yet" is a
        fact this test holds open rather than a race it hopes to win."""
        self.build([STORY_TWO], delay_s=0.008)
        scene_one, scene_two = threading.Event(), threading.Event()
        self.gates.update({SCENE_ONE: scene_one, SCENE_TWO: scene_two})
        port = self.serve_it()
        body = asked(auto_image=True, stream=True, image_options=self.picture_options())
        stream = LiveStream(port, body)
        self.addCleanup(stream.close)
        self.assertIsNotNone(stream.until(self._closing), stream.frames)
        # the words are over and both pictures are still owed: not one of them has reached the reader yet
        self.assertIn("answer_end", self.marks)
        self.assertEqual([m for m in self.marks if m == "draw_end"], [])
        self.assertNotIn("data: [DONE]", stream.frames)
        started = time.monotonic()
        scene_one.set()                                    # the card finishes scene #1, now
        first = stream.until(lambda p: self._scene(p, 0))
        waited = time.monotonic() - started
        self.assertIsNotNone(first, stream.frames)         # and the reader has it at that moment
        self.assertTrue(first["draw"], first)
        self.assertEqual(first["prompt"], SCENE_ONE)
        self.assertLess(waited, FIRST_FRAME_S, stream.frames)
        # ... which is the whole difference: scene #2 has not left the card, and the stream is still open
        self.assertTrue(len(self.draws) < 2 or not self.draws[1]["finished"], self.draws)
        self.assertEqual([m for m in self.marks if m == "draw_end"], ["draw_end"])
        self.assertEqual([t["which"] for t in self.tier], ["demote"])   # the tier waits; the reader does not
        self.assertNotIn("data: [DONE]", stream.frames)
        scene_two.set()                                    # scene #2 follows, one frame later
        self.assertIsNotNone(stream.until(lambda p: self._scene(p, 1)), stream.frames)
        self.assertEqual(stream.drain()[-1], "data: [DONE]")
        self.assertTrue(self.settle(1), self.tier)
        pics = pictures_in(stream.payloads())
        self.assertEqual([p["slot"] for p in pics], [0, 1])
        self.assertTrue(all(p["draw"] and p["gpu_policy"] == "l2_demote" for p in pics), pics)
        self.assertEqual(words_in(stream.payloads()), CLEAN_TWO)         # the words themselves: untouched
        self.assertEqual(moves_in(self.marks), ["demote", "draw_end", "draw_end", "promote"])
        self.assertEqual([t["which"] for t in self.tier], ["demote", "promote"])   # one round trip, as of 41

    def test_a_reader_that_hangs_up_mid_wait_leaves_no_hang_and_one_promote(self):
        """The tab closes while the request is parked waiting for its next scene.  Two ways that lands: the write
        the released scene makes fails and serve/server.py note_client_disconnect cancels the wait, or the frames
        go into a socket nobody reads and the owed count runs out anyway.  Either way the wait must let go - it
        must not sit on the card for its whole INLINE_TURN_WAIT_S - and the tier goes back exactly once, whoever
        noticed.  Nothing else in this file measures that, because nothing else closes the connection mid-wait."""
        self.build([STORY_TWO], delay_s=0.008)
        scene_one, scene_two = threading.Event(), threading.Event()
        self.gates.update({SCENE_ONE: scene_one, SCENE_TWO: scene_two})
        port = self.serve_it()
        body = asked(auto_image=True, stream=True, image_options=self.picture_options())
        stream = LiveStream(port, body)
        self.addCleanup(stream.close)
        self.assertIsNotNone(stream.until(self._closing), stream.frames)
        stream.walk_away()                                 # gone, with both scenes still gated on the card
        scene_one.set()
        scene_two.set()
        self.assertTrue(self.settle(1, seconds=15.0), (self.marks, self.tier))
        self.assertEqual([t["which"] for t in self.tier], ["demote", "promote"])   # once, not once per scene
        self.assertLessEqual(len(self.draws), 2)           # and no scene was drawn for a reader that had gone

    def test_a_wait_the_reader_abandons_lets_go_immediately(self):
        """The wait is a Condition the request parks itself in, and abort() needs that same lock to wake it: held
        across a yield, a disconnect would sit on it until INLINE_TURN_WAIT_S and the card would go back late or
        never.  Driven here without a socket, so the timing is the test's own - the walker is parked with a scene
        still owed, and abort() ends the walk on the spot."""
        self.build([STORY_TWO])
        scene_two = threading.Event()
        self.gates.update({SCENE_TWO: scene_two})          # scene #1 draws, scene #2 waits on the card
        turn = InlinePictureTurn(self.svc, {"steps": 4}, "", threading.Event(), 4)
        turn.arm_card(asked()["messages"])
        turn.watch(chunk(f"one {MARK_ONE} two {MARK_TWO} three"))
        frames, done = [], threading.Event()

        def walk():                                         # the request's own thread, parked in its wait
            try:
                for ready in turn.iter_wait_frames(timeout=30.0):
                    frames.extend(ready)
            finally:
                done.set()                                  # the walk is over: the wait let go

        threading.Thread(target=walk, name="strata-wait-under-abort", daemon=True).start()
        until = time.monotonic() + 8.0
        while not any("strata_image" in f for f in frames) and time.monotonic() < until:
            time.sleep(0.02)
        self.assertEqual([f["strata_image"]["slot"] for f in frames if "strata_image" in f], [0], frames)
        self.assertFalse(done.is_set())                    # still parked: scene #2 is owed and gated
        turn.abort()
        self.assertTrue(done.wait(2.0), self.marks)        # let go at once, not after INLINE_TURN_WAIT_S
        scene_two.set()                                    # the half-drawn scene finishes before the promote
        turn.join(timeout=5.0)
        turn.give_card_back()
        self.assertEqual([t["which"] for t in self.tier], ["demote", "promote"])

    def test_an_answer_that_was_never_streamed_still_gets_the_whole_list(self):
        """The other half of the promise: an answer written in one go has no placeholders to watch, so its reply
        keeps every picture as one list.  inline_results() goes through wait_frames(), which now rides
        iter_wait_frames() - neither may change the shape, the order, or the drained-is-empty rule."""
        self.build([STORY_TWO])
        turn = InlinePictureTurn(self.svc, {"steps": 4, "response_format": "b64_json"}, "", None, 4)
        turn.watch(chunk(f"one {MARK_ONE} two {MARK_TWO} three"))
        pics = inline_results(turn)
        self.assertEqual([p["slot"] for p in pics], [0, 1])
        self.assertEqual([p["prompt"] for p in pics], [SCENE_ONE, SCENE_TWO])
        self.assertTrue(all(p["draw"] and p["b64_json"] for p in pics), pics)
        self.assertEqual(inline_results(turn), [])         # drained, exactly as it was before this change

    # ---- the lease itself, without a socket ------------------------------------------------------------------

    def test_a_turn_that_means_no_picture_is_never_asked_to_hold_the_card(self):
        """arm_card asks images_api.should_pre_evolve first: an ordinary question, with the web page's default
        ceiling of four pictures still on, pays not one engine command for a picture nobody wanted."""
        self.build([PLAIN])
        for label, messages in (("an ordinary question", [{"role": "user", "content": "what time is it"}]),
                               ("a turn that wants a picture", asked()["messages"])):
            with self.subTest(label):
                turn = InlinePictureTurn(self.svc, {"steps": 4}, "", threading.Event(), 4)
                turn.arm_card(messages)
                if label.startswith("an ordinary"):
                    self.assertIsNone(turn.lease)
                    self.assertEqual(self.leases, [])
                    self.assertEqual(self.tier, [])
                else:
                    self.assertIsNotNone(turn.lease)

    def test_the_lease_is_only_good_for_its_own_policy_and_only_while_the_turn_holds_it(self):
        """A room belongs to one policy and one turn.  Under another policy the lease is never taken at all, and a
        released lease is not a room: its next draw steps the tier down and back for itself.  Under either policy
        the drawer stays open, because a lease borrows the engine's L2 tier and nothing else."""
        for policy in ("keep", "auto"):
            with self.subTest(policy):
                self.build([PLAIN], gpu_policy=policy)
                gen = self.svc.images
                job = images_api.parse_request({"prompt": SCENE_ONE, "steps": 4}, gen.cfg)
                self.assertIsNone(images_api.take_gpu_lease(self.svc, gen, job, None))
                self.assertEqual(self.leases, [None])                           # asked, and refused at once
                self.assertEqual(self.tier, [])                                 # the tier was never spoken of
                self.assertTrue(gen.lock.acquire(blocking=False))               # and the drawer was never held
                gen.lock.release()

        self.build([PLAIN])
        gen = self.svc.images
        job = images_api.parse_request({"prompt": SCENE_ONE, "steps": 4}, gen.cfg)
        lease = images_api.take_gpu_lease(self.svc, gen, job, None)
        self.assertIsNotNone(lease)
        self.assertEqual([t["which"] for t in self.tier], ["demote"])
        self.assertIs(self.svc.gpu_lease, lease)                                # the tier, and only the tier
        self.assertTrue(gen.lock.acquire(blocking=False))                       # the card stays free to draw
        gen.lock.release()
        self.assertTrue(lease.usable_for("l2_demote"))
        self.assertFalse(lease.usable_for("keep"))
        job2 = images_api.parse_request({"prompt": SCENE_TWO, "steps": 4}, gen.cfg)
        with images_api.gpu_turn(self.svc, gen, job2, None, lease=lease) as policy:
            self.assertEqual(policy, "l2_demote")
            self.assertIs(job2["l2"], lease.l2)                                 # its report reads the lease's own
        self.assertEqual([t["which"] for t in self.tier], ["demote"])           # the draw asked for nothing
        lease.release()
        self.assertEqual([t["which"] for t in self.tier], ["demote", "promote"])
        self.assertFalse(lease.usable_for("l2_demote"))
        self.assertTrue(gen.lock.acquire(blocking=False))
        gen.lock.release()
        job3 = images_api.parse_request({"prompt": SCENE_THREE, "steps": 4}, gen.cfg)
        with images_api.gpu_turn(self.svc, gen, job3, None, lease=lease):
            pass
        self.assertEqual([t["which"] for t in self.tier], ["demote", "promote", "demote", "promote"])

    def test_a_picture_that_never_borrowed_the_room_leaves_the_return_to_whoever_did(self):
        """Somebody else's picture must not step the banks back up under a turn that still means to draw its next
        scene in that room: while a lease is live the promote belongs to it, and the tier goes home exactly once -
        when that turn's last frame is out.  The picture that asked for room is none the worse for waiting."""
        self.build([PLAIN])
        gen = self.svc.images
        job = images_api.parse_request({"prompt": SCENE_ONE, "steps": 4}, gen.cfg)
        lease = images_api.take_gpu_lease(self.svc, gen, job, None)
        self.assertIsNotNone(lease)
        other = images_api.parse_request({"prompt": SCENE_TWO, "steps": 4}, gen.cfg)
        with images_api.gpu_turn(self.svc, gen, other, None) as policy:         # a job that knows nothing of it
            self.assertEqual(policy, "l2_demote")
        self.assertEqual([t["which"] for t in self.tier], ["demote", "demote"])
        self.assertEqual(other["l2"]["promote"]["why"], "left to the turn holding the card")
        lease.release()
        self.assertEqual([t["which"] for t in self.tier], ["demote", "demote", "promote"])
        self.assertIsNone(self.svc.gpu_lease)

    def test_the_marker_contract_asks_for_english_words_inside_the_marker(self):
        """A marker's words go to the card as they stand.  Words the drawer cannot read would make the server ask
        its own text engine to translate them - the very engine still writing this answer - so the contract says
        plainly what a marker is written in, and still names no model and no fixed number."""
        hint = server_api.INLINE_IMAGE_HINT.format(max_images=4)
        self.assertIn("plain english words only", hint)
        self.assertIn("the engine that is still writing your answer", hint)
        self.assertIn(images_api.MARKER_HEAD, hint)
        self.assertNotIn("{", hint)                                             # the placeholder was the only brace
        for word in ("SDXL", "sdxl", "Stable Diffusion", "Qwen", "scaled_linear", "beta", "0.00085", "1024",
                     "cosplay"):
            self.assertNotIn(word, hint)


    # ---- the last bytes of a stream ----------------------------------------------------------------------------

    def test_the_end_of_the_stream_reaches_the_reader_while_the_card_is_still_being_handed_back(self):
        """The live box, in its last second: all four illustrations drawn, the answer visibly still running, and
        7.44 s of nothing - the L2 promote that runs in the request's own finally (serve/server.py _inline_finish
        -> give_card_back) finished before the reader ever saw [DONE].  The write of [DONE] was never followed by a
        flush, so on a buffered connection those bytes sat in the server until the socket closed.

        The standard server is unbuffered by default (socketserver.BaseRequestHandler.wbufsize == 0: every write
        goes straight to the socket), which is why no test ever caught it.  wbufsize -1 is the switch: what a
        proxy, or any platform that buffers, is closer to.  Here the promote is held open on purpose, so "the
        reader has the end of the stream, the card does not" is a fact this test holds rather than a race."""
        self.build([STORY_TWO], delay_s=0.008)
        reader, waiting = threading.Event(), []

        def slow_promote(*args, **kwargs):
            out = self._tier("promote", UP, *args, **kwargs)
            # A live promote is seconds of card work (7.44 s on the box that was recorded).  Hold it open and
            # ask who has the end of the answer at that moment: a reader that is still waiting is the bug.  The
            # wait is bounded, so an unflushed tail fails this test instead of hanging it - the handler lets go
            # two seconds later, the connection closes, and the bytes arrive with it.
            if not reader.wait(2.0):
                waiting.append("the reader was still waiting while the L2 promote ran")
            return out

        self.svc.l2_promote = slow_promote
        with mock.patch.object(server_api.BaseHTTPRequestHandler, "wbufsize", -1):
            port = self.serve_it()
            stream = LiveStream(port, asked(auto_image=True, stream=True,
                                            image_options=self.picture_options()))
            self.addCleanup(stream.close)
            self.assertIsNotNone(stream.until(self._closing), stream.frames)   # the words are over
            self.assertTrue(frames_until(stream, "data: [DONE]"), stream.frames)
            # ... and it arrived with the connection still open: the card has not been handed back yet
            self.assertFalse(stream.ended, stream.frames)
            reader.set()                                      # let the room go home
            self.assertEqual(stream.drain()[-1], "data: [DONE]", stream.frames)
        self.assertTrue(self.settle(1), self.tier)
        self.assertEqual(waiting, [], stream.frames)          # the promote never once ran ahead of the reader
        self.assertEqual([t["which"] for t in self.tier], ["demote", "promote"])   # once, after the stream ended

    def test_the_written_end_of_a_stream_is_flushed_before_anything_slow_follows_it(self):
        """The shape that makes the test above true, pinned in the source: the flush sits between the [DONE] bytes
        and everything after them.  The rest of that block is teardown - serve/server.py _inline_finish hands the
        spare card back, several seconds of it - so a tail written without a flush is the end of the stream only
        when the connection closes, not when the answer is really over."""
        lines = (ROOT / "serve" / "server.py").read_text(encoding="utf-8").splitlines()
        wrote = [i for i, line in enumerate(lines) if line.strip() == r'self.wfile.write(b"data: [DONE]\n\n")']
        self.assertEqual(len(wrote), 1, wrote)                # the one place a normal stream ends
        after = [line.strip() for line in lines[wrote[0] + 1:wrote[0] + 14]
                 if line.strip() and not line.strip().startswith("#")]
        self.assertEqual(after[0], "self.wfile.flush()", after)
        self.assertNotIn("give_card_back", after)             # nothing hands the card back before the flush


if __name__ == "__main__":
    unittest.main()
