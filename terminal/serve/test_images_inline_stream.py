"""Commit 40: a story that illustrates itself, checked over HTTP - the frames, their order, and the card's queue.

"auto_image": true with "image_options": {"max_images": n} (n > 1) lets the answer mark its own scenes: one lone line
of the form [[IMAGE: short english scene]] wherever a picture belongs.  serve/server.py InlinePictureTurn reads those
markers out of the answer's own chunks, takes them out of the words the client is shown, sends a `strata_image_slot`
("queued") frame the moment a marker closes, and draws each scene through the ordinary pipeline (serve/server.py
strata_image_for) on one worker thread - one picture at a time, so the spare card never holds two at once.  A
`strata_image` frame with the same "slot" goes out when that picture is done, and [DONE] never closes the stream
before every slot it promised has been answered.  A request that did not raise its ceiling - and an answer that held
no marker - is answered byte for byte the way it always was, verdict included.

The four-chapter turn the live box recorded is checked as one stream: four slots, four pictures, every chapter still
readable.  And a url is checked too, because a phone on the LAN is a different reader: a picture url built on another
host is refused by the page's own whitelist (serve/web/app.js imgSrc), so it is built from the Host the request sent.

    python -m unittest serve.test_images_inline_stream -v
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import re
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import images as images_api                                         # noqa: E402
from serve.frontend import ChatTemplate                                        # noqa: E402
from serve.server import ByteTokenizer, InlinePictureTurn, Service, serve      # noqa: E402
from serve.test_images import fake_args, image_cfg                             # noqa: E402
from serve.test_images_auto import Counting, fake_png                          # noqa: E402

TEMPLATE = ROOT / "serve" / "chat_template.jinja"
CHAT = "/v1/chat/completions"

SCENE_ONE = "a lighthouse at dawn, gulls over grey water"
SCENE_TWO = "a brass lamp, old glass, a bowl of oil"
SCENE_THREE = "a fox asleep in a heap of nets"
HEAD, TAIL = images_api.MARKER_HEAD, images_api.MARKER_TAIL
MARK_ONE = f"{HEAD} {SCENE_ONE}{TAIL}"
MARK_TWO = f"{HEAD} {SCENE_TWO}{TAIL}"
MARK_THREE = f"{HEAD} {SCENE_THREE}{TAIL}"

# a long answer that marks three of its scenes; CLEAN is the same story with the markers taken out of it
BODY = (f"Chapter one.  The keeper climbed the stair before the sun.\n{MARK_ONE}\n"
        f"The light turned once and the sea went gold.\nChapter two.  Inside, the lamp burned low.\n{MARK_TWO}\n"
        f"He slept, and the tower kept its watch.\n{MARK_THREE}\nNothing else was asked for.")
CLEAN = BODY.replace(MARK_ONE, "").replace(MARK_TWO, "").replace(MARK_THREE, "")
STORY = "</think>\n\n" + BODY
# the same tale up to its second scene: a request that allowed four pictures is told by three of them
BODY_TWO = BODY.partition(f"\n{MARK_THREE}")[0]
CLEAN_TWO = BODY_TWO.replace(MARK_ONE, "").replace(MARK_TWO, "")
STORY_TWO = "</think>\n\n" + BODY_TWO
SCENE_FOUR = "a young keeper lighting the lamp with her own hands"
MARK_FOUR = f"{HEAD} {SCENE_FOUR}{TAIL}"
# the live turn, reproduced: four chapters, four marked scenes, a request whose ceiling was four
BODY_FOUR = (f"Chapter one.  The keeper climbed the stair before the sun.\n{MARK_ONE}\n"
             f"The light turned once and the sea went gold.\nChapter two.  Inside, the lamp burned low.\n{MARK_TWO}\n"
             f"He slept, and the tower kept its watch.\nChapter three.  A fox came in out of the fog.\n{MARK_THREE}\n"
             f"Nothing else was asked for.\nChapter four.  She was not the keeper anybody remembered.\n{MARK_FOUR}\n"
             "The tower kept her name anyway.")
CLEAN_FOUR = (BODY_FOUR.replace(MARK_ONE, "").replace(MARK_TWO, "")
              .replace(MARK_THREE, "").replace(MARK_FOUR, ""))
STORY_FOUR = "</think>\n\n" + BODY_FOUR
PLAIN = "</think>\n\nChapter one.  The keeper climbed the stair, and that was the whole of it."

# the words the page's own whitelist may show (serve/web/app.js imgSrc); a url built on another host is invisible
APP_URL_WHITELIST = r"^/v1/images/files/[A-Za-z0-9-]+(?:\.png)?$"
# a reader on another machine, named from the documentation range (RFC 5737) so it is no real address of any box
LAN_HOST = "192.0.2.20:8002"

# the one-picture verdict of the old path, for the turns that must still fall back to it
VERDICT = '</think>\n\n{"draw": true, "prompt": "one ordinary picture", "negative_prompt": "", "size": ""}'


def asked(**kw):
    return {"messages": [{"role": "user", "content": "長編小説を書いて。挿絵も入れて。"}], **kw}


def words_in(chunks):
    """The words this stream showed its reader: every content delta, in order, concatenated."""
    return "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))


def slots_in(chunks):
    return [c["strata_image_slot"] for c in chunks if "strata_image_slot" in c]


def pictures_in(chunks):
    return [c["strata_image"] for c in chunks if "strata_image" in c]


@mock.patch.object(images_api, "sd_cli_args", fake_args)
class InlineScenesOverHttp(unittest.TestCase):
    """POST /v1/chat/completions with the ceiling raised: markers read, slots announced, pictures woven in."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.httpd = None

    def tearDown(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
        self.tmp.cleanup()

    def start(self, script, images=True, cfg=None):
        tok = ByteTokenizer()
        self.engine = Counting(tok, script)
        self.svc = Service(self.engine, tok, ChatTemplate(TEMPLATE))
        self.svc.images = images_api.ImageGen(cfg if cfg is not None else image_cfg(self.tmp.name)) if images else None
        self.httpd = serve(self.svc, port=0)

    def chat(self, body):
        url = f"http://127.0.0.1:{self.httpd.server_address[1]}{CHAT}"
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())

    def stream(self, body, host: str = ""):
        """The streamed answer, read whole.  `host` replaces the Host header: that is how a phone on another
        machine reaches this very server, and serve/server.py _base_url builds every picture url from it."""
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=120)
        try:
            raw = json.dumps(body)
            if host:
                # putrequest would add its own Host first, and a handler reads the first one it is given
                c.putrequest("POST", CHAT, skip_host=True, skip_accept_encoding=True)
                c.putheader("Host", host)
                c.putheader("Content-Type", "application/json")
                c.putheader("Content-Length", str(len(raw.encode())))
                c.endheaders(raw.encode())
            else:
                c.request("POST", CHAT, raw, {"Content-Type": "application/json"})
            r = c.getresponse()
            raw, status = r.read(), r.status
        finally:
            c.close()
        self.assertEqual(status, 200, raw[:400])
        frames = [f for f in raw.decode().split("\n\n") if f]
        payloads = [f.partition("data: ")[2] for f in frames if f.startswith("data: ")]
        return ([json.loads(p) for p in payloads if p.strip() != "[DONE]"], frames[-1])

    # ---- the streamed case: the story and its pictures, in the order the story asked for them ------------------

    def test_a_story_that_marks_its_scenes_gets_each_picture_where_it_was_asked(self):
        self.start([STORY_TWO])
        chunks, last = self.stream(asked(auto_image=True, stream=True,
                                         image_options={"max_images": 4, "seed": 5, "response_format": "b64_json"}))
        self.assertEqual(last, "data: [DONE]")
        self.assertEqual(words_in(chunks), CLEAN_TWO)                             # the words, minus every marker
        self.assertNotIn("[[IMAGE", json.dumps([c for c in chunks if c.get("choices")]))
        self.assertEqual([s["slot"] for s in slots_in(chunks)], [0, 1])            # two scenes, numbered in order
        self.assertEqual([s["prompt"] for s in slots_in(chunks)], [SCENE_ONE, SCENE_TWO])
        self.assertEqual({s["status"] for s in slots_in(chunks)}, {"queued"})
        pics = pictures_in(chunks)
        self.assertEqual([p["slot"] for p in pics], [0, 1])
        self.assertTrue(all(p["draw"] for p in pics), pics)
        self.assertEqual([p["prompt"] for p in pics], [SCENE_ONE, SCENE_TWO])      # those words, and no others
        self.assertEqual(base64.b64decode(pics[0]["b64_json"]), fake_png(1024, 1024, 5, SCENE_ONE))
        self.assertEqual(base64.b64decode(pics[1]["b64_json"]), fake_png(1024, 1024, 5, SCENE_TWO))
        self.assertEqual(self.svc.images.totals["images"], 2)
        self.assertEqual(self.engine.calls, 1)                                     # the story marked itself: no verdict

    def test_the_slot_of_a_scene_announces_itself_while_the_answer_is_still_being_written(self):
        """The queued frame must not wait for the end of the stream: it is what lets the page open the picture's
        place in the story while the card is still busy with it.  The closing chunk of the answer is the proof."""
        self.start([STORY_TWO])
        chunks, _ = self.stream(asked(auto_image=True, stream=True, image_options={"max_images": 4}))
        closing = next(i for i, c in enumerate(chunks)
                       if c.get("choices") and c["choices"][0].get("finish_reason"))
        queued = [i for i, c in enumerate(chunks) if "strata_image_slot" in c]
        self.assertEqual(len(queued), 2)
        self.assertTrue(all(i < closing for i in queued), (queued, closing))
        pics = [i for i, c in enumerate(chunks) if "strata_image" in c]
        self.assertEqual(len(pics), 2)
        self.assertLess(queued[0], pics[0])                                        # announced first, delivered after
        self.assertLess(queued[1], pics[1])
        for frame in chunks:
            if "strata_image" in frame or "strata_image_slot" in frame:
                self.assertEqual(frame["choices"], [])                             # invisible to an OpenAI parser
        self.assertEqual({c["id"] for c in chunks}, {chunks[0]["id"]})              # one stream's own frames

    def test_the_ceiling_a_request_raised_is_the_ceiling_the_card_obeyes(self):
        self.start([STORY])
        chunks, last = self.stream(asked(auto_image=True, stream=True,
                                         image_options={"max_images": 2, "seed": 7, "response_format": "b64_json"}))
        self.assertEqual(last, "data: [DONE]")
        self.assertEqual([p["slot"] for p in pictures_in(chunks)], [0, 1])         # three markers, two pictures
        self.assertEqual([p["prompt"] for p in pictures_in(chunks)], [SCENE_ONE, SCENE_TWO])
        self.assertEqual(words_in(chunks), CLEAN)                                  # the third marker is still removed
        self.assertNotIn(SCENE_THREE, words_in(chunks))
        self.assertEqual(self.svc.images.totals["images"], 2)

    def test_four_chapters_keep_their_four_scenes_in_the_order_the_story_asked_for_them(self):
        """The turn the live box recorded: four chapters, four markers, a ceiling of four.  Nothing may be dropped on
        the way - not a chapter of the story, not a slot, not a picture - and every slot must be announced while the
        chapter beside it is still being written."""
        self.start([STORY_FOUR])
        chunks, last = self.stream(asked(auto_image=True, stream=True,
                                         image_options={"max_images": 4, "seed": 5, "response_format": "b64_json"}))
        self.assertEqual(last, "data: [DONE]")
        self.assertEqual(words_in(chunks), CLEAN_FOUR)
        for chapter in ("Chapter one.", "Chapter two.", "Chapter three.", "Chapter four."):
            self.assertIn(chapter, words_in(chunks))                     # every chapter is still there to read
        self.assertNotIn("[[IMAGE", json.dumps([c for c in chunks if c.get("choices")]))
        scenes = [SCENE_ONE, SCENE_TWO, SCENE_THREE, SCENE_FOUR]
        self.assertEqual([s["slot"] for s in slots_in(chunks)], [0, 1, 2, 3])
        self.assertEqual([s["prompt"] for s in slots_in(chunks)], scenes)
        pics = pictures_in(chunks)
        self.assertEqual([p["slot"] for p in pics], [0, 1, 2, 3])
        self.assertEqual([p["prompt"] for p in pics], scenes)
        self.assertTrue(all(p["draw"] for p in pics), pics)
        closing = next(i for i, c in enumerate(chunks)
                       if c.get("choices") and c["choices"][0].get("finish_reason"))
        queued = [i for i, c in enumerate(chunks) if "strata_image_slot" in c]
        got = [i for i, c in enumerate(chunks) if "strata_image" in c]
        for i in range(4):                                               # announced while the story ran, drawn after
            self.assertLess(queued[i], closing)
            self.assertLess(queued[i], got[i])
        self.assertEqual(len(set(got)), 4)                               # every promise answered, none twice
        self.assertEqual(len(queued), 4)
        self.assertEqual(self.svc.images.totals["images"], 4)
        self.assertEqual(self.engine.calls, 1)

    def test_a_picture_for_a_reader_on_another_machine_is_a_url_that_reader_can_reach(self):
        """A phone at http://<lan>:8002 sends its own Host, and the page will only show a picture whose url is its own
        origin (serve/web/app.js imgSrc).  A url built on 127.0.0.1 - or on any other host - would be silently
        refused, and the illustration would never appear.  The url therefore follows the Host of the request."""
        self.start([STORY_TWO])
        chunks, _ = self.stream(asked(auto_image=True, stream=True,
                                      image_options={"max_images": 4, "seed": 5, "response_format": "url"}),
                                host=LAN_HOST)
        pics = pictures_in(chunks)
        self.assertEqual([p["slot"] for p in pics], [0, 1])
        for pic in pics:
            self.assertTrue(pic["draw"], pic)
            self.assertNotIn("b64_json", pic)                            # the reader asked for urls, not megabytes
            parts = urlsplit(pic["url"])
            self.assertEqual(f"{parts.scheme}://{parts.netloc}", f"http://{LAN_HOST}", pic["url"])
            self.assertTrue(re.fullmatch(APP_URL_WHITELIST, parts.path), pic["url"])
        again, _ = self.stream(asked(auto_image=True, stream=True,
                                     image_options={"max_images": 4, "seed": 5, "response_format": "url"}))
        for pic in pictures_in(again):                                   # the same server, a different reader
            self.assertNotEqual(urlsplit(pic["url"]).netloc, LAN_HOST, pic["url"])
            self.assertEqual(urlsplit(pic["url"]).netloc,
                             f"127.0.0.1:{self.httpd.server_address[1]}", pic["url"])
            self.assertTrue(re.fullmatch(APP_URL_WHITELIST, urlsplit(pic["url"]).path), pic["url"])

    def test_a_draw_that_failed_its_runner_still_answers_its_slot(self):
        self.start([STORY])
        with mock.patch.dict(os.environ, {"FAKE_SD_FAIL": "1"}):
            chunks, last = self.stream(asked(auto_image=True, stream=True, image_options={"max_images": 3}))
        self.assertEqual(last, "data: [DONE]")
        self.assertEqual(words_in(chunks), CLEAN)                                  # the story is never the casualty
        self.assertEqual([s["slot"] for s in slots_in(chunks)], [0, 1, 2])
        pics = pictures_in(chunks)
        self.assertEqual([p["slot"] for p in pics], [0, 1, 2])
        self.assertTrue(all(p["draw"] is False and p.get("error") for p in pics), pics)

    def test_a_server_that_cannot_draw_reports_it_inside_the_slots_and_keeps_telling_the_story(self):
        self.start([STORY], images=False)
        chunks, last = self.stream(asked(auto_image=True, stream=True, image_options={"max_images": 4}))
        self.assertEqual(last, "data: [DONE]")
        self.assertEqual(words_in(chunks), CLEAN)
        pics = pictures_in(chunks)
        self.assertEqual([p["slot"] for p in pics], [0, 1, 2])
        for pic in pics:
            self.assertIs(pic["draw"], False)
            self.assertIn("image generation is not set up", pic["error"])
        self.assertEqual(self.engine.calls, 1)

    # ---- backward compatibility: nothing changed for a request that did not raise its ceiling -------------------

    def test_a_request_that_never_raised_its_ceiling_still_hears_the_markers_as_prose(self):
        """No "max_images", so nobody taught the model the marker and nobody is watching for one: the answer is the
        answer, and the picture (if any) comes from the one verdict this switch has always asked for."""
        self.start([STORY, VERDICT])
        chunks, last = self.stream(asked(auto_image=True, stream=True))
        self.assertEqual(last, "data: [DONE]")
        self.assertEqual(words_in(chunks), BODY)                                   # markers kept, exactly as written
        self.assertEqual(slots_in(chunks), [])
        pics = pictures_in(chunks)
        self.assertEqual(len(pics), 1)                                             # the ordinary single picture
        self.assertNotIn("slot", pics[0])
        self.assertEqual(pics[0]["prompt"], "one ordinary picture")
        self.assertEqual(self.engine.calls, 2)                                     # the answer and the verdict

    def test_a_story_with_no_marker_in_it_falls_back_to_the_verdict_it_always_asked_for(self):
        self.start([PLAIN, VERDICT])
        chunks, last = self.stream(asked(auto_image=True, stream=True, image_options={"max_images": 4}))
        self.assertEqual(last, "data: [DONE]")
        self.assertEqual(words_in(chunks), PLAIN.partition("\n\n")[2])
        self.assertEqual(slots_in(chunks), [])
        pics = pictures_in(chunks)
        self.assertEqual(len(pics), 1)
        self.assertNotIn("slot", pics[0])
        self.assertTrue(pics[0]["draw"])
        self.assertEqual(self.engine.calls, 2)

    def test_a_turn_without_the_switch_carries_no_picture_frames_at_all(self):
        self.start([STORY])
        chunks, last = self.stream(asked(stream=True))
        self.assertEqual(last, "data: [DONE]")
        self.assertEqual(words_in(chunks), BODY)
        self.assertEqual(slots_in(chunks) + pictures_in(chunks), [])
        self.assertEqual(self.engine.calls, 1)

    # ---- the reply that was not streamed ------------------------------------------------------------------------

    def test_an_answer_that_was_not_streamed_carries_its_pictures_as_an_array(self):
        self.start([STORY_TWO])
        status, out = self.chat(asked(auto_image=True, image_options={"max_images": 4, "seed": 5,
                                                                     "response_format": "b64_json"}))
        self.assertEqual(status, 200)
        self.assertEqual(out["choices"][0]["message"]["content"], CLEAN_TWO)
        pics = out["strata_images"]
        self.assertEqual([p["slot"] for p in pics], [0, 1])
        self.assertEqual(out["strata_image"], pics[0])                             # the one-picture name, still first
        self.assertEqual(base64.b64decode(pics[1]["b64_json"]), fake_png(1024, 1024, 5, SCENE_TWO))
        self.assertEqual(self.svc.images.totals["images"], 2)
        self.assertEqual(self.engine.calls, 1)

    def test_an_unstreamed_answer_with_no_marker_is_answered_exactly_as_before(self):
        self.start([PLAIN, VERDICT])
        status, out = self.chat(asked(auto_image=True, image_options={"max_images": 4}))
        self.assertEqual(status, 200)
        self.assertEqual(out["choices"][0]["message"]["content"], PLAIN.partition("\n\n")[2])
        self.assertNotIn("strata_images", out)
        self.assertEqual(out["strata_image"]["prompt"], "one ordinary picture")
        self.assertEqual(self.engine.calls, 2)


class TheCardsQueue(unittest.TestCase):
    """The queue behind those frames, without a socket in the way: one picture at a time, and none at all once the
    reader has gone.  serve/server.py strata_image_for stands in for the card, so timing is the test's own."""

    @staticmethod
    def chunk(text, finish=False):
        choice = {"delta": {"content": text}} if text else {"delta": {}}
        if finish:
            choice["finish_reason"] = "stop"
        return {"id": "chatcmpl-queue", "object": "chat.completion.chunk", "created": 1, "model": "m",
                "choices": [choice]}

    @staticmethod
    def turn(limit=8, cancel=None):
        return InlinePictureTurn(object(), {"steps": 4}, "", cancel, limit)

    def test_the_card_draws_one_picture_at_a_time_in_the_order_the_scenes_appeared(self):
        seen, live = [], []
        lock = threading.Lock()

        def fake_for(svc, options, prompt, negative=None, size="", base_url="", cancel=None, lease=None,
                     scene_tag=None):
            with lock:
                live.append(1)
                seen.append((prompt, len(live)))
            threading.Event().wait(0.05)
            with lock:
                live.pop()
            return {"draw": True, "prompt": prompt}

        turn = self.turn()
        with mock.patch("serve.server.strata_image_for", fake_for):
            for text in (f"one {MARK_ONE} two {MARK_TWO} three {MARK_THREE} four", ""):
                turn.watch(self.chunk(text))
            closing = self.chunk("", finish=True)
            turn.watch(closing)
            frames = turn.wait_frames(timeout=30.0)
            turn.join()
        self.assertEqual([p for p, _ in seen], [SCENE_ONE, SCENE_TWO, SCENE_THREE])
        self.assertTrue(all(count == 1 for _, count in seen), seen)                 # never two on the card at once
        pics = [f["strata_image"] for f in frames if "strata_image" in f]
        self.assertEqual([p["slot"] for p in pics], [0, 1, 2])
        self.assertTrue(all(f["choices"] == [] for f in frames), frames)

    def test_four_markers_inside_one_delta_open_their_slots_in_the_order_they_stood(self):
        """A real engine delivers several tokens at once, so one content delta can carry whole scenes.  Numbering them
        in reading order - and answering all four - is what a chapter-by-chapter story depends on."""
        seen = []

        def fake_for(svc, options, prompt, negative=None, size="", base_url="", cancel=None, lease=None,
                     scene_tag=None):
            seen.append(prompt)
            return {"draw": True, "prompt": prompt}

        words = ("Chapter one.  The sea.\n" + MARK_ONE + "\nChapter two.  The lamp.\n" + MARK_TWO + "\n"
                 "Chapter three.  The nets.\n" + MARK_THREE + "\nChapter four.  Her own hands.\n" + MARK_FOUR
                 + "\nThe end.")
        clean = words.replace(MARK_ONE, "").replace(MARK_TWO, "").replace(MARK_THREE, "").replace(MARK_FOUR, "")
        turn = self.turn(limit=4)
        shown = ""
        with mock.patch("serve.server.strata_image_for", fake_for):
            shown += turn.watch(self.chunk(words))["choices"][0]["delta"]["content"]
            closing = self.chunk("", finish=True)
            turn.watch(closing)
            shown += closing["choices"][0]["delta"].get("content") or ""
            frames = turn.wait_frames(timeout=30.0)
        turn.join()
        self.assertEqual(shown, clean)                                   # four markers out, every word left in
        self.assertEqual(turn.slots, 4)
        self.assertEqual(seen, [SCENE_ONE, SCENE_TWO, SCENE_THREE, SCENE_FOUR])
        self.assertEqual([f["strata_image_slot"]["slot"] for f in frames if "strata_image_slot" in f], [0, 1, 2, 3])
        self.assertEqual([f["strata_image"]["slot"] for f in frames if "strata_image" in f], [0, 1, 2, 3])

    def test_a_marker_the_answer_closes_in_its_last_chunk_is_still_a_scene(self):
        """finish_reason can ride the very delta whose bytes close a marker.  That scene asked for a picture like any
        other: the promise it is owed must not be dropped because the answer was over on the same frame - and the
        characters of a marker that really closed must not come back as prose."""
        seen = []

        def fake_for(svc, options, prompt, negative=None, size="", base_url="", cancel=None, lease=None,
                     scene_tag=None):
            seen.append(prompt)
            return {"draw": True, "prompt": prompt}

        turn = self.turn()
        with mock.patch("serve.server.strata_image_for", fake_for):
            closing = self.chunk(f"the last page\n{MARK_FOUR}", finish=True)
            shown = turn.watch(closing)["choices"][0]["delta"].get("content") or ""
            frames = turn.wait_frames(timeout=30.0)
        turn.join()
        self.assertEqual(shown, "the last page\n")                        # the marker closed: nothing came back as text
        self.assertEqual(turn.slots, 1)
        self.assertEqual(seen, [SCENE_FOUR])
        self.assertEqual([f["strata_image_slot"]["slot"] for f in frames if "strata_image_slot" in f], [0])
        pics = [f["strata_image"] for f in frames if "strata_image" in f]
        self.assertEqual([p["slot"] for p in pics], [0])
        self.assertTrue(all(p["draw"] and p["prompt"] == SCENE_FOUR for p in pics), pics)

    def test_a_reader_that_hung_up_stops_every_picture_still_in_line(self):
        started, gate = [], threading.Event()
        drawing = threading.Event()

        def fake_for(svc, options, prompt, negative=None, size="", base_url="", cancel=None, lease=None,
                     scene_tag=None):
            started.append(prompt)
            drawing.set()
            gate.wait(10.0)                                                        # the card is busy with #1
            return {"draw": True, "prompt": prompt}

        cancel = threading.Event()
        turn = self.turn(cancel=cancel)
        with mock.patch("serve.server.strata_image_for", fake_for):
            turn.watch(self.chunk(f"a {MARK_ONE} b"))
            self.assertTrue(drawing.wait(5.0))                                      # slot 0 is on the card
            turn.watch(self.chunk(f" c {MARK_TWO} d {MARK_THREE} e"))
            self.assertEqual(turn.slots, 3)
            cancel.set()
            turn.abort()
            gate.set()
            turn.join(timeout=5.0)
            frames = turn.wait_frames(timeout=1.0)
        self.assertEqual(started, [SCENE_ONE])                                      # 2 and 3 were never drawn
        self.assertEqual([f["strata_image"]["slot"] for f in frames if "strata_image" in f], [0])

    def test_a_marker_the_model_never_closed_comes_back_as_the_words_it_was(self):
        """The answer ends with "[[IMAGE:" half-open (or with a stray "[[IMA"): those characters belong to the reader,
        not to a picture that was never asked for."""
        turn = self.turn()
        shown = ""
        with mock.patch("serve.server.strata_image_for", lambda *a, **k: {"draw": True}):
            for text in ("the tale ends at ", "[[IMA", "GE: who never closed"):
                shown += turn.watch(self.chunk(text))["choices"][0]["delta"]["content"]
            closing = self.chunk(".", finish=True)
            turn.watch(closing)
        shown += closing["choices"][0]["delta"]["content"]
        self.assertEqual(shown, "the tale ends at [[IMAGE: who never closed.")
        self.assertEqual(turn.slots, 0)


if __name__ == "__main__":
    unittest.main()
