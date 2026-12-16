"""Phase B: a long answer written one chapter at a time, and the switches that decide it.

A turn that raises its ceiling ("image_options": {"max_images": n}, n > 1) used to think and decode the WHOLE story
on the L1 cards and only then queue its n pictures at the spare card: the moment scene #1 started drawing, the
learning window that was open beside the writing closed for good, and every later chapter wrote on an L2 tier left
flat on L3.  serve/server.py chapter_chunks asks for one chapter at a time instead, lets that chapter's picture
draw, and hands the tier back as empty slots (POST /v1/l2/promote mode=empty) so the NEXT chapter's words refill it
from L3 while the distiller keeps the rest of the card.  The reader still sees one answer: the same deltas, the same
slot frames, exactly one finish_reason and one [DONE] (serve/test_images_chapter_cycle tests that over HTTP).

The other half of the commit is the switch set that makes the card worth borrowing at all: "use_default_encoder"
(tri-state, so "the client said nothing" stays different from "the client said no" - serve/images.py option_flag),
the xmoe_rw settings that ride into the worker's environment, the header-only model appraisal that picks a
checkpoint nobody named, and one self-contained sentence in the marker hint so a marker never draws a stranger.

    python -m unittest serve.test_images_chapter_cycle -v
"""
from __future__ import annotations

import base64
import contextlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import images as images_api                                          # noqa: E402
from serve import server as server_api                                          # noqa: E402
from serve.frontend import ChatTemplate                                         # noqa: E402
from serve.images import GpuLease, _l2_promote_move, _l2_step_up       # noqa: E402
from serve.server import ByteTokenizer, InlinePictureTurn, Service, _chapter_pass, serve  # noqa: E402
from serve.test_images import fake_args, image_cfg                              # noqa: E402
from serve.test_images_auto import fake_png                                    # noqa: E402
from serve.test_images_inline_lease import (                                    # noqa: E402
    DOWN, UP, GATE_WAIT_S, LiveStream, Staged)
from serve.test_images_inline_stream import (                                   # noqa: E402
    CLEAN_TWO, MARK_ONE, MARK_TWO, SCENE_ONE, SCENE_TWO, STORY_TWO, VERDICT, asked, pictures_in,
    slots_in, words_in)

TEMPLATE = ROOT / "serve" / "chat_template.jinja"
CHAT = "/v1/chat/completions"

OUTLINE = ("</think>\n\nBlock PLAN:\nThe keeper climbs the stair; inside, the lamp burns low.\n"
           "Block CAST:\nThe keeper: an old man, grey wool coat, brass lantern in hand, standing by the stair.")
CH_ONE = (f"</think>\n\nChapter one.  The keeper climbed the stair before the sun.\n{MARK_ONE}\n"
          "The light turned once and the sea went gold.")
CH_TWO = (f"</think>\n\nChapter two.  Inside, the lamp burned low.\n{MARK_TWO}\n"
          "He slept, and the tower kept its watch.")
ONE_CHAPTER = "</think>\n\nChapter one.  The keeper lit the lamp and said nothing more."


def chunk(text, finish=False, usage=None):
    choice = {"delta": {"content": text}} if text else {"delta": {}}
    if finish:
        choice["finish_reason"] = "stop"
    out = {"id": "chatcmpl-chap", "object": "chat.completion.chunk", "created": 1, "model": "m",
           "choices": [choice]}
    if usage:
        out["usage"] = usage
    return out


def drive(chunks, state, last, folded):
    """Run one chapter pass to the end and hand back (what it yielded, what it returned).  The chapter's own text
    is the generator's return value, which next() cannot see - only StopIteration.value can - and a pass that
    forgets to return it leaves the caller with no previous chapter to put in front of chapter two."""
    it, out = iter(_chapter_pass(iter(chunks), state, last, folded)), []
    while True:
        try:
            out.append(next(it))
        except StopIteration as stop:
            return out, stop.value


class ChapterSwitchReading(unittest.TestCase):
    """The tri-state reading every one of these switches depends on, and the hint a marker is written from."""

    def test_a_switch_absent_a_name_or_a_junk_word_is_the_default_and_never_a_refusal(self):
        for options, want in (({}, None), ({"use_default_encoder": None}, None),
                              ({"use_default_encoder": True}, True), ({"use_default_encoder": False}, False),
                              ({"use_default_encoder": "true"}, True), ({"use_default_encoder": "FALSE"}, False),
                              ({"use_default_encoder": "yes"}, True), ({"use_default_encoder": "off"}, False),
                              ({"use_default_encoder": "1"}, True), ({"use_default_encoder": 1}, None),
                              ({"use_default_encoder": ""}, None), ({"use_default_encoder": "maybe"}, None)):
            with self.subTest(options):
                self.assertEqual(images_api.option_flag(options, "use_default_encoder"), want)
                self.assertEqual(images_api.option_flag("not a dict", "chapter_cycle", False), False)
                self.assertEqual(images_api.option_flag({}, "chapter_cycle", True), True)

    def test_cycling_is_the_clients_to_say_and_otherwise_the_learned_backends_to_decide(self):
        for options, ready, limit, want in (
                ({}, False, 4, False),                        # nothing said, no backend that could use the window
                ({}, True, 4, True),                          # nothing said, but the ceiling is 4 and it can learn
                ({}, True, 1, False),                         # one picture has no between-chapters to fill
                ({"chapter_cycle": False}, True, 4, False),   # said on the request: the client wins
                ({"chapter_cycle": True}, False, 4, True),    # ... either way round
                ({"chapter_cycle": "false"}, True, 4, False),
                ({"chapter_cycle": "junk"}, True, 3, True)):
            with self.subTest(options=options, ready=ready, limit=limit):
                self.assertEqual(images_api.chapter_cycle(options, jit_ready=ready, limit=limit), want)

    def test_the_marker_hint_names_no_model_and_demands_a_scene_that_explains_itself(self):
        hint = server_api.INLINE_IMAGE_HINT
        self.assertIn("{max_images}", hint)
        self.assertIsNone(images_api.NON_ASCII.search(hint))                    # english words only, by contract
        for banned in ("SDXL", "sdxl", "Stable Diffusion", "Qwen", "scaled_linear", "beta", "0.00085", "1024",
                       "cosplay", "lora"):
            self.assertNotIn(banned, hint)
        for clause in ("kind or species", "hair, clothing and build", "where it stands in the frame",
                       "what it is doing", "rather than leaning on a name"):
            self.assertIn(clause, hint)                                         # the self-contained sentence
        one = server_api.auto_image_line({"auto_image": True, "image_options": {"max_images": 1}})
        self.assertEqual(one, server_api.AUTO_IMAGE_HINT)                       # a byte for byte older line
        four = server_api.auto_image_line({"auto_image": True, "image_options": {"max_images": 4}})
        self.assertTrue(four.startswith(server_api.AUTO_IMAGE_HINT))
        self.assertIn("at most 4 marker lines", four)
        self.assertNotIn("{max_images}", four)


class PlanAsk(unittest.TestCase):
    """Step 0 of a cycled answer: the plan and cast memo, asked of the engine that is already on the cards."""

    def test_the_ask_is_cold_short_untreated_and_names_the_right_number_of_chapters(self):
        body = images_api.chapter_plan_body("m", "Write me a story.", 3)
        self.assertIs(body["stream"], False)
        self.assertEqual(body["max_tokens"], images_api.CHAPTER_PLAN_TOKENS)
        self.assertEqual(body["reasoning_budget_tokens"], images_api.CHAPTER_PLAN_THINKING)
        system = body["messages"][0]["content"]
        self.assertIn("Block PLAN:", system)
        self.assertIn("Block CAST:", system)
        self.assertIn("at most 3 lines", system)
        self.assertNotIn("{chapters}", system)
        self.assertEqual(body["messages"][1]["content"], "Write me a story.")

    def test_a_plan_survives_a_thinking_block_a_code_fence_and_a_whole_payload(self):
        said = ("<think>long working out</think>\n\n```\nBlock PLAN:\nfirst the stair\n\n\n"
                "then the lamp\n```\n\nextra chatter")
        plan = images_api.chapter_plan_text(said)
        # the thinking block, the fences and the blank runs go; the rest of the answer stays, because a memo the
        # model wrote about its own story is worth keeping whole rather than guessing where it ended
        self.assertEqual(plan, "Block PLAN:\nfirst the stair\n\nthen the lamp\n\nextra chatter")
        self.assertNotIn("think", plan)
        self.assertNotIn("```", plan)
        self.assertNotIn("\n\n\n", plan)
        self.assertEqual(images_api.chapter_plan_text({"choices": [{"message": {"content": "PLAN ok"}}]}), "PLAN ok")
        for nothing in ("", None, "   \n  ", "</think>\n\n", 42):
            self.assertEqual(images_api.chapter_plan_text(nothing), "")

    def test_each_chapter_is_asked_for_on_its_own_and_told_where_the_story_stopped(self):
        second = images_api.chapter_words(2, 4, "Block CAST:\nan old keeper, grey coat")
        self.assertIn("Write chapter 2 of 4 now", second)
        self.assertIn("continuing exactly where the previous chapter stopped", second)
        self.assertIn("PLAN:\nBlock CAST:\nan old keeper, grey coat", second)
        self.assertIn("[[IMAGE:", second)
        self.assertEqual(images_api.chapter_words(1, 4), images_api.chapter_words(1, 4, ""))
        self.assertIn("Write chapter 1 of 4 now.", images_api.chapter_words(1, 4))
        self.assertNotIn("previous chapter stopped", images_api.chapter_words(1, 4))
        for banned in ("SDXL", "Qwen", "1024", "cosplay"):
            self.assertNotIn(banned, second)

    def test_a_plan_that_never_came_back_is_no_reason_a_story_cannot_start(self):
        svc = mock.Mock(model="m")

        def answered(_svc, body, cancel=None):
            self.assertEqual(body["max_tokens"], images_api.CHAPTER_PLAN_TOKENS)
            return "</think>\n\nBlock PLAN:\nthe stair\nthe lamp"

        with mock.patch.object(server_api, "side_generation", answered):
            self.assertEqual(server_api.chapter_plan_ask(svc, [{"role": "user", "content": "story"}], 2),
                             "Block PLAN:\nthe stair\nthe lamp")
        for name, boom in (("the engine is dead", RuntimeError("engine gone")),
                           ("the ask was refused", ValueError("bad request"))):
            with self.subTest(name), mock.patch.object(server_api, "side_generation", side_effect=boom):
                self.assertEqual(server_api.chapter_plan_ask(svc, [{"role": "user", "content": "story"}], 2), "")

    def test_a_slow_plan_is_given_up_on_and_the_answer_starts_without_it(self):
        svc = mock.Mock(model="m")
        started = time.monotonic()
        with mock.patch.object(server_api, "CHAPTER_PLAN_ASK_S", 0.2), \
                mock.patch.object(server_api, "side_generation", lambda *a: time.sleep(1.6)):
            self.assertEqual(server_api.chapter_plan_ask(svc, [{"role": "user", "content": "story"}], 2), "")
        waited = time.monotonic() - started
        self.assertLess(waited, 1.5)                                           # capped join, not the whole ask


class ChapterNotes(unittest.TestCase):
    """The chapter log's shape, the usage one swallowed chapter owes, and the pass that collects a chapter."""

    def test_every_boundary_is_exactly_one_line_of_the_agreed_shape(self):
        seen = []
        gen = mock.Mock(_say=lambda text: seen.append(text))
        server_api.chapter_note(gen, 2, 4, "render", True)
        server_api.chapter_note(gen, 2, 4, "promote_empty", False)
        server_api.chapter_note(gen, 1, 1, "outline", None)
        line = re.compile(r"^jit: chapter=\d+/\d+ phase=(outline|write|render|promote_empty)"
                          r" encoder_skipped=(0|1|unknown)$")
        self.assertEqual(len(seen), 3, seen)
        for text in seen:
            self.assertRegex(text, line)
        self.assertEqual(seen[0], "jit: chapter=2/4 phase=render encoder_skipped=1")
        self.assertEqual(seen[2], "jit: chapter=1/1 phase=outline encoder_skipped=unknown")
        out = []

        class Tap:
            def write(self, text):
                out.append(text)
                return len(text)

            def flush(self):
                pass

        with contextlib.redirect_stdout(Tap()):
            server_api.chapter_note(None, 3, 4, "write", None)
        self.assertEqual("".join(out), "[strata] jit: chapter=3/4 phase=write encoder_skipped=unknown\n")

    def test_a_chapters_tokens_fold_into_one_answer_not_four(self):
        total = {}
        server_api.chapter_usage_fold(total, {"prompt_tokens": 40, "completion_tokens": 7, "total_tokens": 47})
        server_api.chapter_usage_fold(total, {"prompt_tokens": 60, "completion_tokens": 9, "total_tokens": 69,
                                              "prompt_tokens_details": {"cached_tokens": 40}})
        self.assertEqual(total["prompt_tokens"], 60)                           # the prompt once, at its largest
        self.assertEqual(total["completion_tokens"], 16)                       # ... and every chapter's words
        self.assertEqual(total["total_tokens"], 76)
        self.assertEqual(total["prompt_tokens_details"], {"cached_tokens": 40})
        server_api.chapter_usage_fold(total, {"prompt_tokens": 10, "completion_tokens": 2})
        self.assertEqual(total["prompt_tokens"], 60)
        self.assertEqual(total["completion_tokens"], 18)
        self.assertNotIn("completion_tokens_details", total)                   # an answer without them keeps its shape
        bare = {}
        server_api.chapter_usage_fold(bare, None)
        self.assertEqual(bare.get("completion_tokens"), 0)

    def test_a_chapters_closing_chunk_is_held_back_but_its_text_is_returned(self):
        """The two halves of the bargain of one chapter: the client must not see finish_reason before the last
        chapter, and the caller must get the chapter's own words back to put in front of the next one."""
        state, folded = {}, {}
        yielded, text = drive([chunk("The keeper climbed. "), chunk("He stopped.", finish=True,
                                                                   usage={"prompt_tokens": 30,
                                                                          "completion_tokens": 8,
                                                                          "total_tokens": 38}),
                              chunk("never shown")], state, False, folded)
        self.assertEqual(text, "The keeper climbed. He stopped.")
        self.assertIs(state["ended"], True)
        self.assertEqual(words_in(yielded), "The keeper climbed. He stopped.")
        self.assertEqual([c for c in yielded if c.get("choices") and c["choices"][0].get("finish_reason")], [])
        self.assertEqual(len(yielded), 2, yielded)                             # the tail rides on a content chunk
        self.assertEqual(yielded[1]["choices"][0]["delta"]["content"], "He stopped.")
        self.assertEqual(folded.get("completion_tokens"), 8)
        self.assertIsNone(next(iter([]), None))

    def test_the_last_chapters_closing_chunk_goes_out_with_the_answers_total_usage(self):
        state, folded = {}, {}
        yielded, text = drive([chunk("End of the story.", finish=True, usage={"prompt_tokens": 55,
                                                                              "completion_tokens": 11,
                                                                              "total_tokens": 66})],
                              state, True, folded)
        self.assertEqual(text, "End of the story.")
        self.assertIs(state["ended"], True)
        self.assertEqual(len(yielded), 1)
        self.assertEqual(yielded[0]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(yielded[0]["usage"], {"prompt_tokens": 55, "completion_tokens": 11, "total_tokens": 66})

    def test_a_chapter_cut_short_before_its_end_reports_that_it_owes_a_closing_chunk(self):
        state, folded = {}, {}
        yielded, text = drive([chunk("half a chapter"), None], state, True, folded)
        self.assertEqual(text, "half a chapter")
        self.assertIs(state.get("ended", False), False)
        self.assertEqual(words_in([y for y in yielded if y]), "half a chapter")


class LeaseHandBack(unittest.TestCase):
    """One lease, borrowed before the answer and stepped up as empty slots between two chapters."""

    def setUp(self):
        self.moves = []
        self.svc = mock.Mock()
        self.svc.gpu_lease = None
        self.svc.last_request_at = 0.0
        self.svc.l2_demote = lambda *a, **kw: self._move("demote", *a, **kw)
        self.svc.l2_promote = lambda *a, **kw: self._move("promote", *a, **kw)
        self.gen = mock.Mock(_say=lambda text: None)
        self.gen.lock = threading.RLock()
        self.job = {}

    def _move(self, which, *args, **kwargs):
        self.moves.append((which, args, kwargs))
        return dict(DOWN if which == "demote" else UP)

    def _lease(self):
        return GpuLease(self.svc, self.gen, self.job, "target", 3400, 2.0, 3,
                        {"demote_mode": "target", "target_free_mib": 3400})

    def test_a_chapter_hands_its_room_back_as_empty_slots(self):
        lease = self._lease()
        lease.held = True
        self.assertIs(lease.hand_back(), True)
        promotes = [m for m in self.moves if m[0] == "promote"]
        self.assertEqual(len(promotes), 1, self.moves)
        self.assertEqual(promotes[0][2].get("mode"), "empty")
        self.assertIs(lease.held, False)
        self.assertEqual(lease.handbacks, 1)
        self.assertIs(lease.l2["held"], False)
        self.assertIs(lease.usable_for("l2_demote"), False)                    # that room is closed until retake
        self.assertIs(lease.hand_back(), False)                                # nothing left to hand back

    def test_the_next_chapter_asks_the_same_room_back_and_the_name_stays_on_the_service(self):
        lease = self._lease()
        lease.held = True
        lease.hand_back()
        self.assertEqual([m[0] for m in self.moves], ["promote"])
        self.assertIs(self.svc.gpu_lease, None)
        with mock.patch.object(images_api, "_card_idle", lambda gen, timeout, cancel=None: True):
            self.assertIs(lease.retake(), True)
        self.assertEqual([m[0] for m in self.moves], ["promote", "demote"])
        self.assertIs(lease.held, True)
        self.assertEqual(lease.retakes, 1)
        self.assertIs(self.svc.gpu_lease, lease)
        self.assertIs(lease.usable_for("l2_demote"), True)                     # the next picture rides it
        self.assertIs(lease.retake(), True)                                    # already held: asks nothing more
        self.assertEqual([m[0] for m in self.moves], ["promote", "demote"])

    def test_a_card_busy_for_somebody_else_sends_the_chapter_back_the_ordinary_way(self):
        lease = self._lease()
        with mock.patch.object(images_api, "_card_idle", lambda gen, timeout, cancel=None: False):
            self.assertIs(lease.retake(), False)
        self.assertEqual(self.moves, [])                                       # no demote asked of a busy card
        self.assertIs(lease.held, False)

    def test_release_promotes_only_a_room_still_borrowed_and_never_the_empty_one(self):
        lease = self._lease()
        lease.held = True
        lease.release()
        self.assertEqual([m[0] for m in self.moves], ["promote"])
        self.assertNotIn("mode", self.moves[0][2])                             # an ordinary hand-back, as before
        lease.release()                                                        # a second ending steps nothing
        self.assertEqual([m[0] for m in self.moves], ["promote"])
        self.assertIs(lease.released, True)
        self.assertIs(self.svc.gpu_lease, None)
        # and the shape a chapter cycle actually ends in: every chapter gave its own room back first
        other = self._lease()
        other.held = True
        other.hand_back()
        other.release()
        self.assertEqual([m[0] for m in self.moves].count("promote"), 2)
        self.assertEqual(other.l2["promote"]["why"], "handed back by the last chapter")

    def test_an_engine_that_has_no_word_for_a_mode_falls_back_without_losing_the_tier(self):
        """A tier that has never heard of "empty" still comes home: the plain promote is what it has always
        answered, so both ways of saying so (no such argument, or ok=false naming the mode) fall back to it."""
        plain = {"ok": True, "banks_active": 43, "banks_total": 43}

        def no_such_argument(*args, **kwargs):
            if "mode" in kwargs:
                raise TypeError("l2_promote() got an unexpected keyword argument 'mode'")
            return dict(plain)

        def refuses_the_word(*args, **kwargs):
            if kwargs.get("mode"):
                return dict(plain, ok=False, why="no such promote mode: empty")
            return dict(plain)

        def understands(*args, **kwargs):
            return dict(plain)

        for name, promote, want, used, fell in (
                ("an older serve with no mode argument", no_such_argument, "empty", "", True),
                ("an engine that refuses the word", refuses_the_word, "empty", "", True),
                ("an engine that understands empty", understands, "empty", "empty", False),
                ("no mode asked for at all", understands, "", "", False)):
            with self.subTest(name):
                with mock.patch.object(self.svc, "l2_promote", promote):
                    out, landed, fallback = _l2_promote_move(self.svc, 1.0, want)
                self.assertIs(out["ok"], True, name)
                self.assertEqual(landed, used, name)
                self.assertIs(fallback, fell, name)
        # and the byte for byte call an older serve sees: this server's own promote, exactly as it was before
        # modes existed - no "mode" keyword anywhere in it
        before = len(self.moves)
        _l2_promote_move(self.svc, 2.5, "")
        self.assertEqual(self.moves[before][:1], ("promote",), self.moves)
        self.assertEqual(self.moves[before][1], (None, True, 2.5), self.moves)
        self.assertEqual(self.moves[before][2], {}, self.moves)

    def test_a_promote_while_another_turn_holds_the_card_is_left_to_that_turn(self):
        holder = object()
        self.svc.gpu_lease = holder
        job = {"l2": {}, "l2_lease": object()}
        _l2_step_up(self.svc, self.gen, job, 1.0, 3, "empty")
        self.assertEqual(self.moves, [])
        self.assertEqual(job["l2"]["promote"]["tries"], 0)
        self.assertEqual(job["l2"]["promote"]["why"], "left to the turn holding the card")
        job = {"l2": {}, "l2_lease": holder}
        _l2_step_up(self.svc, self.gen, job, 1.0, 3, "empty")
        self.assertEqual([m[0] for m in self.moves], ["promote"])
        self.assertEqual(self.moves[0][2].get("mode"), "empty")


@mock.patch.object(images_api, "sd_cli_args", fake_args)
class ChaptersOverHttp(unittest.TestCase):
    """POST /v1/chat/completions written one chapter at a time: the words, the frames, and one tier round trip per
    chapter (never one per picture, and never zero while a picture waits)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.httpd = None
        self.marks, self.tier, self.draws, self.leases, self.said, self.prompts = [], [], [], [], [], []
        self.gates = {}
        self.real_lease, self.real_draw = images_api.take_gpu_lease, server_api.strata_image_for
        for target, name, hook in ((images_api, "take_gpu_lease", self._saw_lease),
                                   (server_api, "strata_image_for", self._saw_draw)):
            patcher = mock.patch.object(target, name, hook)
            patcher.start()
            self.addCleanup(patcher.stop)

    # ---- the two spies, and the record of what the engine was asked ------------------------------------------------------------------------------------

    def _saw_lease(self, *args, **kwargs):
        out = self.real_lease(*args, **kwargs)
        self.leases.append(out)
        return out

    def _saw_draw(self, *args, **kwargs):
        record = {"engine_calls": self.engine.calls, "answer_running": self.engine.running,
                  "with_lease": kwargs.get("lease") is not None, "prompt": args[2] if len(args) > 2 else "",
                  "finished": False}
        self.draws.append(record)
        gate = self.gates.get(record["prompt"])
        if gate is not None:
            gate.wait(GATE_WAIT_S)
        try:
            return self.real_draw(*args, **kwargs)
        finally:
            record["finished"] = True

    def _tier(self, which, answer, *args, **kwargs):
        self.tier.append({"which": which, "args": args, "kwargs": kwargs, "engine_calls": self.engine.calls})
        return dict(answer)

    def build(self, script):
        for bucket in (self.marks, self.tier, self.draws, self.leases, self.said, self.prompts):
            del bucket[:]
        self.gates.clear()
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

    def serve_it(self):
        self.stop_server()
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        return self.port

    def stop_server(self):
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None

    def stream(self, body):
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

    def reply(self, body):
        """One whole answer, read the way a stream: false client reads it: as a single json body."""
        import http.client
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            c.request("POST", CHAT, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            raw, status = r.read(), r.status
        finally:
            c.close()
        self.assertEqual(status, 200, raw[:400])
        return json.loads(raw)

    def settle(self, promotes: int = 1, seconds: float = 10.0) -> bool:
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            if sum(1 for t in self.tier if t["which"] == "promote") >= promotes:
                return True
            time.sleep(0.02)
        return False

    @staticmethod
    def phases(said):
        return [m.group(0) for m in (re.search(r"jit: chapter=(\d+)/(\d+) phase=(\w+)", line) for line in said) if m]

    @staticmethod
    def closing_index(payloads):
        return next((i for i, c in enumerate(payloads)
                     if c.get("choices") and c["choices"][0].get("finish_reason")), None)

    # ---- the cycled turn, end to end -----------------------------------------------------------------------

    def test_two_chapters_are_written_drawn_and_the_tier_handed_back_between_them(self):
        self.build([OUTLINE, CH_ONE, CH_TWO])
        port = self.serve_it()
        body = asked(auto_image=True, stream=True, max_tokens=400,
                     image_options={"max_images": 2, "seed": 5, "response_format": "b64_json",
                                    "chapter_cycle": True})
        stream = LiveStream(port, body)
        self.addCleanup(stream.close)
        self.assertEqual(stream.drain()[-1], "data: [DONE]")
        payloads, frames = stream.payloads(), stream.frames
        words = words_in(payloads)
        # both chapters reached their reader (a loop that broke after chapter one would have stopped at the stair)
        for needle in ("Chapter one.", "Chapter two.", "The light turned once and the sea went gold.",
                       "He slept, and the tower kept its watch."):
            self.assertIn(needle, words)
        self.assertNotIn("[[", words)
        self.assertNotIn(SCENE_ONE, words)
        self.assertNotIn(SCENE_TWO, words)
        self.assertEqual([s["slot"] for s in slots_in(payloads)], [0, 1])
        pics = pictures_in(payloads)
        self.assertEqual([p["slot"] for p in pics], [0, 1])
        self.assertTrue(all(p["draw"] for p in pics), pics)
        self.assertEqual(base64.b64decode(pics[0]["b64_json"]), fake_png(1024, 1024, 5, SCENE_ONE))
        self.assertEqual(base64.b64decode(pics[1]["b64_json"]), fake_png(1024, 1024, 5, SCENE_TWO))
        # one answer to the client: exactly one finish_reason, at the very end of the words
        closings = [i for i, c in enumerate(payloads) if c.get("choices") and c["choices"][0].get("finish_reason")]
        self.assertEqual(len(closings), 1, closings)
        # and the interleaving a cycle exists for: scene #1 landed BEFORE chapter two was even written
        scene = next(i for i, c in enumerate(payloads) if "strata_image" in c)
        chapter_two, running = None, ""
        for i, c in enumerate(payloads):
            running += words_in([c])                        # the deltas arrive a few characters at a time, so a
            if "Chapter two." in running:                   # phrase only ever shows up across chunk borders
                chapter_two = i
                break
        self.assertIsNotNone(chapter_two, frames[:40])
        self.assertLess(scene, chapter_two, frames[:40])
        # the tier: borrowed before the answer, handed back as empty slots per chapter, retaken for the next
        self.assertEqual([t["which"] for t in self.tier], ["demote", "promote", "demote", "promote"])
        for promote in [t for t in self.tier if t["which"] == "promote"]:
            self.assertEqual(promote["kwargs"].get("mode"), "empty")
        self.assertEqual(len(self.leases), 1)                                  # one borrow, not one per chapter
        self.assertIsNotNone(self.leases[0])
        self.assertTrue(all(d["with_lease"] for d in self.draws), self.draws)
        self.assertEqual(self.engine.calls, 3)                                 # the plan, then two chapters
        # the chapter log, in order, on the main server's output
        notes = self.phases(self.said)
        self.assertEqual(notes, ["jit: chapter=1/2 phase=outline", "jit: chapter=1/2 phase=write",
                                 "jit: chapter=1/2 phase=render", "jit: chapter=1/2 phase=promote_empty",
                                 "jit: chapter=2/2 phase=write", "jit: chapter=2/2 phase=render",
                                 "jit: chapter=2/2 phase=promote_empty"], self.said)
        self.assertTrue(self.settle(2), self.tier)
        self.assertIsNone(self.svc.gpu_lease)                                  # the room is the next turn's
        self.settle(3, seconds=1.0)
        self.assertEqual(sum(1 for t in self.tier if t["which"] == "promote"), 2)

    def test_the_render_line_reports_the_verdict_of_its_own_chapter(self):
        """A reader judges a chapter's picture by one log line, so that line may only carry what THAT chapter's draw
        answered.  The flag is written when the frame lands (serve/server.py TurnRunner._draw_one), and chapters 2,
        3 and 4 of verify_c46_20261216_072003 printed their render line BEFORE waiting for the frame, so each one
        reported chapter one's answer: encoder_skipped=0 on pictures that had in fact skipped CLIP.  Two chapters,
        two different verdicts, and the boundary order the log promises (write, render, promote_empty) unchanged."""
        self.build([OUTLINE, CH_ONE, CH_TWO])
        self.serve_it()
        verdicts = iter([False, True])                       # chapter one kept its encoder, chapter two skipped it

        def draw_with_verdict(*args, **kwargs):
            info = self._saw_draw(*args, **kwargs)
            info["encoder_skipped"] = next(verdicts)
            return info

        with mock.patch.object(server_api, "strata_image_for", draw_with_verdict):
            body = asked(auto_image=True, stream=True, max_tokens=400,
                         image_options={"max_images": 2, "seed": 5, "response_format": "b64_json",
                                        "chapter_cycle": True})
            payloads, _ = self.stream(body)
        pics = pictures_in(payloads)
        self.assertEqual([p.get("encoder_skipped") for p in pics], [False, True], pics)
        renders = [str(line) for line in self.said
                   if re.match(r"^jit: chapter=\d+/\d+ phase=render ", str(line))]
        self.assertEqual(renders, ["jit: chapter=1/2 phase=render encoder_skipped=0",
                                   "jit: chapter=2/2 phase=render encoder_skipped=1"], self.said)
        self.assertEqual(self.phases(self.said),
                         ["jit: chapter=1/2 phase=outline", "jit: chapter=1/2 phase=write",
                          "jit: chapter=1/2 phase=render", "jit: chapter=1/2 phase=promote_empty",
                          "jit: chapter=2/2 phase=write", "jit: chapter=2/2 phase=render",
                          "jit: chapter=2/2 phase=promote_empty"], self.said)

    def test_chapter_two_is_asked_with_chapter_one_still_in_front_of_it(self):
        """The prefix the engine's cache reads as one story: the previous chapter's own words have to travel back
        in front of the next ask, which is only true if the pass handed them back."""
        self.build([OUTLINE, CH_ONE, CH_TWO])
        self.serve_it()
        body = asked(auto_image=True, stream=True, max_tokens=400,
                     image_options={"max_images": 2, "seed": 5, "response_format": "b64_json",
                                    "chapter_cycle": True})
        chunks, last = self.stream(body)
        self.assertEqual(last, "data: [DONE]")
        next_chapter = [p for p in self.prompts if p and isinstance(p[-1].get("content"), str)
                        and "continuing exactly where the previous chapter stopped" in p[-1]["content"]]
        self.assertEqual(len(next_chapter), 1, self.prompts)
        asked_messages = next_chapter[0]
        # the whole of chapter one's ask, verbatim and in front: that is the prefix the engine's own cache reads
        # as one continuing story, and it is only there if the pass handed its own chapter text back.  Chapter one
        # is the ask that still ends on the reader's own words; every later chapter ends on a memo of mine.
        first_chapter = next(p for p in self.prompts if p and p[-1].get("role") == "user"
                             and p[-1].get("content") == body["messages"][0]["content"])
        self.assertLess(len(first_chapter), len(asked_messages))
        self.assertEqual(asked_messages[:len(first_chapter)], first_chapter)
        self.assertEqual(asked_messages[len(first_chapter)]["role"], "assistant")   # chapter one, as it was written
        self.assertEqual(asked_messages[-2]["role"], "assistant")
        self.assertIn("Chapter one.", asked_messages[-2]["content"])
        self.assertIn("The light turned once and the sea went gold.", asked_messages[-2]["content"])
        self.assertNotIn("[[", asked_messages[-2]["content"])                  # the marker went, the prose stayed
        memo = asked_messages[-1]["content"]
        self.assertIn("Write chapter 2 of 2 now", memo)
        self.assertIn("Block CAST:", memo)                                     # the cast memo rides with it

    def test_a_turn_that_said_no_never_hears_of_chapters(self):
        """Backward compatibility at the call site: chapter_cycle false (and any request that never raised its
        ceiling) is answered by the single-write path this server had before, tier moves included."""
        for label, options in (("said no", {"max_images": 2, "seed": 5, "response_format": "b64_json",
                                            "chapter_cycle": False}),
                               ("one picture", {"max_images": 1, "seed": 5, "response_format": "b64_json"})):
            with self.subTest(label):
                self.build([STORY_TWO] if label == "said no" else ["</think>\n\nA plain answer.", VERDICT])
                self.serve_it()
                seen = []
                spy = lambda *a, **k: (seen.append(1), None)[1]                # noqa: E731 - the spy IS the point
                with mock.patch.object(server_api, "chapter_chunks", spy):
                    chunks, last = self.stream(asked(auto_image=True, stream=True, image_options=options))
                self.assertEqual(seen, [])
                self.assertEqual(last, "data: [DONE]")
                pics = pictures_in(chunks)
                self.assertTrue(all(p["draw"] for p in pics), pics)
                if label == "said no":
                    self.assertEqual(words_in(chunks), CLEAN_TWO)
                    self.assertEqual([p["slot"] for p in pics], [0, 1])
                else:
                    self.assertEqual([p["prompt"] for p in pics], ["one ordinary picture"])
                    self.assertNotIn("slot", pics[0])
                self.assertEqual([t["which"] for t in self.tier], ["demote", "promote"])
                for promote in [t for t in self.tier if t["which"] == "promote"]:
                    self.assertNotIn("mode", promote["kwargs"])                # the byte for byte promote

    def test_a_chapter_that_marked_no_picture_still_ends_the_answer_once(self):
        self.build([OUTLINE, ONE_CHAPTER])
        port = self.serve_it()
        body = asked(auto_image=True, stream=True, max_tokens=400,
                     image_options={"max_images": 2, "seed": 5, "response_format": "b64_json",
                                    "chapter_cycle": True})
        stream = LiveStream(port, body)
        self.addCleanup(stream.close)
        self.assertEqual(stream.drain()[-1], "data: [DONE]")
        payloads = stream.payloads()
        self.assertIn("The keeper lit the lamp and said nothing more.", words_in(payloads))
        closings = [c for c in payloads if c.get("choices") and c["choices"][0].get("finish_reason")]
        self.assertEqual(len(closings), 1, payloads)                           # the closing it owed, exactly once
        self.assertEqual([p["slot"] for p in slots_in(payloads)], [])          # it promised nothing, drew nothing
        self.assertTrue(self.settle(1), (self.tier, self.said))
        self.assertEqual([t["which"] for t in self.tier], ["demote", "promote"])
        self.assertNotIn("mode", self.tier[-1]["kwargs"])                      # no chapter ever borrowed a room

    def test_a_quiet_chapter_does_not_end_a_story_that_still_owes_pictures(self):
        """The live box lost a book this way: chapter 3 of 4 decoded 1,002 tokens, ended its own turn cleanly
        (finish_reason "stop", no truncation - its block right after the chapter note reads "done: 1002 tokens in
        35 s ... (stop, cancel=False)"), and simply chose not to bracket a scene.  The loop read "this chapter drew
        no picture" as "the story is over", so a request with two chapters and two slots still open stopped at two
        pictures (verify_c46_20261214_021459: its chapter log ends at "chapter=3/4 phase=write", and its pictures
        are chapter_0 and chapter_1).  The ask was never the problem, so one quiet chapter is now skipped, not
        fatal.
        """
        self.build([OUTLINE, CH_ONE, ONE_CHAPTER, CH_TWO])
        port = self.serve_it()
        body = asked(auto_image=True, stream=True, max_tokens=400,
                     image_options={"max_images": 3, "seed": 5, "response_format": "b64_json",
                                    "chapter_cycle": True})
        stream = LiveStream(port, body)
        self.addCleanup(stream.close)
        self.assertEqual(stream.drain()[-1], "data: [DONE]")
        payloads = stream.payloads()
        words = words_in(payloads)
        self.assertIn("The keeper lit the lamp and said nothing more.", words)   # the quiet chapter, still read
        self.assertIn("Chapter two.  Inside, the lamp burned low.", words)       # ... and the chapter after it
        self.assertEqual([s["slot"] for s in slots_in(payloads)], [0, 1], payloads)
        pics = pictures_in(payloads)
        self.assertEqual([p["slot"] for p in pics], [0, 1], pics)                # the skipped slot was never faked
        self.assertEqual([d["prompt"] for d in self.draws], [SCENE_ONE, SCENE_TWO], self.draws)
        closings = [c for c in payloads if c.get("choices") and c["choices"][0].get("finish_reason")]
        self.assertEqual(len(closings), 1, closings)                             # still ONE answer to the client
        self.assertEqual(self.engine.calls, 4, "a plan and three chapters, not a plan and two")
        # the chapter log: no render and no promote_empty for the chapter that promised nothing
        self.assertEqual(self.phases(self.said), ["jit: chapter=1/3 phase=outline", "jit: chapter=1/3 phase=write",
                                                  "jit: chapter=1/3 phase=render",
                                                  "jit: chapter=1/3 phase=promote_empty",
                                                  "jit: chapter=2/3 phase=write", "jit: chapter=3/3 phase=write",
                                                  "jit: chapter=3/3 phase=render",
                                                  "jit: chapter=3/3 phase=promote_empty"], self.said)
        # the tier moved once per chapter that drew: the quiet one borrowed no room and handed nothing back
        self.assertEqual([t["which"] for t in self.tier], ["demote", "promote", "demote", "promote"], self.tier)
        self.assertTrue(self.settle(2), self.tier)
        self.assertIsNone(self.svc.gpu_lease)

    def test_a_chapter_cut_off_at_its_own_token_cap_is_not_the_last_chapter(self):
        """The cap is a chapter's own, not the story's: chapter one here is handed 64 tokens for a 71 token script,
        so it stops mid-sentence ("length") and writes no marker.  That is one quiet chapter, and a quiet chapter
        no longer ends the book - chapter two is asked with a fresh cap, and the answer still closes exactly once
        with no picture, which is what the one-picture verdict afterwards is for.  Nothing extra is spent: every
        chapter is asked with one chapter's budget (serve/server.py: max(64, max_new // chapters)) and the loop
        asks at most `chapters` of them, so the whole story cannot outrun the client's max_tokens."""
        self.build([OUTLINE, ONE_CHAPTER])
        port = self.serve_it()
        body = asked(auto_image=True, stream=True, max_tokens=100,
                     image_options={"max_images": 2, "seed": 5, "response_format": "b64_json",
                                    "chapter_cycle": True})
        stream = LiveStream(port, body)
        self.addCleanup(stream.close)
        self.assertEqual(stream.drain()[-1], "data: [DONE]")
        payloads = stream.payloads()
        words = words_in(payloads)
        self.assertIn("The keeper lit the lamp", words)
        self.assertNotIn("said nothing more.", words, "no chapter was cut off, so this pins nothing")
        self.assertEqual([p["slot"] for p in slots_in(payloads)], [])
        closings = [c for c in payloads if c.get("choices") and c["choices"][0].get("finish_reason")]
        self.assertEqual(len(closings), 1, closings)                             # one answer, one end
        # the plan, then BOTH chapters (each cut at 64), then the single-picture verdict a markerless turn owes
        self.assertEqual(self.engine.calls, 4, [p[-1].get("content") for p in self.prompts if p])
        self.assertEqual([t["which"] for t in self.tier], ["demote", "promote"], self.tier)
        self.assertNotIn("mode", self.tier[-1]["kwargs"])                        # no chapter ever borrowed a room
        self.assertIsNone(self.svc.gpu_lease)

    def test_a_reader_that_walks_away_mid_picture_hands_the_room_back_once(self):
        self.build([OUTLINE, CH_ONE, CH_TWO])
        gate = threading.Event()
        self.gates[SCENE_ONE] = gate
        port = self.serve_it()
        body = asked(auto_image=True, stream=True, max_tokens=400,
                     image_options={"max_images": 2, "seed": 5, "response_format": "b64_json",
                                    "chapter_cycle": True})
        stream = LiveStream(port, body)
        self.addCleanup(stream.close)
        queued = stream.until(lambda p: slots_in(p))
        self.assertIsNotNone(queued, stream.frames)                            # chapter one asked for its picture
        stream.walk_away()                                                     # the tab closes, mid-draw
        gate.set()
        started = time.monotonic()
        self.assertTrue(self.settle(1, seconds=15.0), (self.marks, self.tier))
        self.assertLess(time.monotonic() - started, 14.0)                      # it let go, it did not sit 900 s
        self.assertEqual([t["which"] for t in self.tier][-1:], ["promote"])
        self.assertEqual(sum(1 for t in self.tier if t["which"] == "promote"), 1)
        self.assertIsNone(self.svc.gpu_lease)

    def test_an_answer_never_streamed_keeps_its_whole_picture_list(self):
        """stream: false has no placeholders to fill, so it keeps the array shape (and, with no chapters to cycle,
        the ordinary single-write path)."""
        self.build([STORY_TWO])
        self.serve_it()
        body = asked(auto_image=True, stream=False, max_tokens=400,
                     image_options={"max_images": 2, "seed": 5, "response_format": "b64_json"})
        payload = self.reply(body)
        self.assertEqual([p["slot"] for p in payload["strata_images"]], [0, 1])
        self.assertEqual(payload["strata_image"], payload["strata_images"][0])
        self.assertNotIn("[[", payload["choices"][0]["message"]["content"])


class WebEncoderSwitch(unittest.TestCase):
    """The page's side of the reversal flag: one box in the Images tab, one key on the wire, ten catalogs."""

    def app_js(self) -> str:
        return (ROOT / "serve" / "web" / "app.js").read_text(encoding="utf-8")

    def index_html(self) -> str:
        return (ROOT / "serve" / "web" / "index.html").read_text(encoding="utf-8")

    def test_the_box_exists_and_only_the_page_can_turn_it_into_a_switch(self):
        html = self.index_html()
        for needle in ('id="img-encoder-row"', 'id="img-encoder-default"', 'data-i18n="images.encoderDefault"',
                       'data-i18n-title="images.encoderDefaultTitle"'):
            self.assertIn(needle, html)
        self.assertIn('<div class="img-row img-words-row" id="img-encoder-row" hidden>', html)
        # the page still paints its pictures the way it always did (test_web_inline_pictures whitelists the two
        # places it may); nothing this feature touches goes anywhere near innerHTML
        for line in self.app_js().splitlines():
            if "img-encoder" in line or "use_default_encoder" in line:
                self.assertNotIn("innerHTML", line, line.strip())

    def test_only_an_explicit_yes_travels_and_it_travels_with_the_other_picture_choices(self):
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed")
        fmt = re.search(r"^const fmt = .*$", self.app_js(), re.M).group(0)
        start = "// ---- images: the plain parts begin ----"
        end = "// ---- images: the plain parts end ----"
        block = self.app_js().split(start)[1].split(end)[0]
        script = f"""
{fmt}
{block}
console.log(JSON.stringify([
  imgChatOptions({{ }}),
  imgChatOptions({{use_default_encoder: true}}),
  imgChatOptions({{use_default_encoder: false}}),
  imgChatOptions({{use_default_encoder: "true"}}),
  imgChatOptions({{use_default_encoder: undefined}}),
  imgChatOptions({{steps: "20", seed: "3", size: "1024x1024", use_default_encoder: true}})
]));
"""
        out = subprocess.run([node, "-e", script], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        got = json.loads(out.stdout)
        self.assertEqual(got[0], {})
        self.assertEqual(got[1], {"use_default_encoder": True})
        self.assertEqual(got[2], {})                                       # off = the server's own default
        self.assertEqual(got[3], {})                                       # a string is not the box being ticked
        self.assertEqual(got[4], {})
        self.assertEqual(got[5], {"size": "1024x1024", "steps": 20, "seed": 3, "use_default_encoder": True})

    def test_all_ten_languages_name_the_box_and_the_hint(self):
        keys = ("images.encoderDefault", "images.encoderDefaultTitle")
        for lang in ("en", "de", "es", "fr", "he", "ja", "ko", "pt", "ru", "zh"):
            catalog = json.loads((ROOT / "serve" / "web" / "locales" / f"{lang}.json").read_text(encoding="utf-8"))
            for key in keys:
                self.assertIn(key, catalog, lang)
                self.assertIsInstance(catalog[key], str, lang)
                self.assertTrue(catalog[key].strip(), lang)


if __name__ == "__main__":
    unittest.main(verbosity=2)
