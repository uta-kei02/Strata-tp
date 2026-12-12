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

    python -m unittest serve.test_images_inline_lease -v
"""
from __future__ import annotations

import base64
import http.client
import json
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
from serve.server import ByteTokenizer, InlinePictureTurn, Service, serve    # noqa: E402
from serve.test_images import fake_args, image_cfg                           # noqa: E402
from serve.test_images_auto import Counting, fake_png                        # noqa: E402
from serve.test_images_inline_stream import (                               # noqa: E402
    CLEAN_TWO, MARK_ONE, PLAIN, SCENE_ONE, SCENE_THREE, SCENE_TWO, STORY, STORY_TWO, VERDICT, asked, pictures_in,
    words_in)

TEMPLATE = ROOT / "serve" / "chat_template.jinja"
CHAT = "/v1/chat/completions"

# what the spare card says when it is asked for room, and when that room is handed back
DOWN = {"ok": True, "state": "partial_l3", "took_ms": 2378.0, "met_target": True, "free_before_mib": 1647.0,
        "free_after_mib": 3417.5, "banks_active": 34, "banks_total": 43, "banks_demoted": 9}
UP = {"ok": True, "state": "active", "took_ms": 780.0, "met_target": True, "free_after_mib": 980.0,
      "banks_active": 43, "banks_total": 43}

MOVES = ("demote", "promote", "draw_end")     # the card's ledger: one room, then every picture, then home
TIER = ("demote", "promote")                 # the two engine moves on their own


def chunk(text, finish=False):
    choice = {"delta": {"content": text}} if text else {"delta": {}}
    if finish:
        choice["finish_reason"] = "stop"
    return {"id": "chatcmpl-lease", "object": "chat.completion.chunk", "created": 1, "model": "m",
            "choices": [choice]}


def moves_in(marks, which=MOVES) -> list:
    """The card's ledger, out of a timeline that also holds the answer's own start and end."""
    return [m for m in marks if m in which]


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


if __name__ == "__main__":
    unittest.main()
