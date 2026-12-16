"""Commit 14: the two switches a request carries, checked from the outside.

"auto_image" on POST /v1/chat/completions (+ "image_options"): once the answer is written, the server asks its own
text engine - the one already on the card, no second model, no extra VRAM - for one line of json saying whether this
turn wanted a picture; when it did, the picture is made through the very same pipeline POST /v1/images/generations
runs (the gpu_policy, "l2_demote" included) and rides back beside the answer as "strata_image", streamed or not.
"auto_translate" on POST /v1/images/generations: the words are put into english tags by that same engine before the
drawing program sees them, and the original words are the fallback.  Both default to off, and off means the request
is answered exactly as it was before the switch existed.  No GPU, no torch, no sd-cli: serve/fixtures/fake_sd_cli.py
draws, and its png is a hash of the words it was handed, so a test can prove which prompt actually got drawn.

    python -m unittest serve.test_images_auto -v
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import images as images_api                                     # noqa: E402
from serve.frontend import ChatTemplate                                    # noqa: E402
from serve.server import (AUTO_IMAGE_HINT, ByteTokenizer, MockEngine, Service, auto_image_hint,
                          serve)                                           # noqa: E402
from serve.test_images import fake_args, image_cfg                         # noqa: E402
from serve.test_images_browse import browse_cfg                            # noqa: E402
from serve.test_l2_tier import BankEngine                                  # noqa: E402

TEMPLATE = ROOT / "serve" / "chat_template.jinja"
CHAT = "/v1/chat/completions"
IMAGES = "/v1/images/generations"

# a thinking model's answer: what it thought, then the words.  Every script below is shaped like that, because the
# side asks go through the same thinking split a chat request does.
ANSWER = "</think>\n\nthe answer, exactly as it was before these switches existed"
DRAWN = ('</think>\n\n{"draw": true, "prompt": "1girl, cat ears, reading a book", '
         '"negative_prompt": "lowres, jpeg artifacts", "size": "832x1216"}')
NOT_ASKED = '</think>\n\n{"draw": false, "prompt": "", "negative_prompt": "", "size": ""}'
PROSE = "</think>\n\nSure, I would draw a girl with cat ears reading a book. How about that?"
TAGS = "</think>\n\n1girl, sunset lighthouse, waves, golden hour"


def fake_png(w, h, seed, text):
    """The picture stand-in sd-cli would have made for these words: the same hash the file's pixels are built from."""
    sys.path.insert(0, str(ROOT / "serve" / "fixtures"))
    import fake_sd_cli
    return fake_sd_cli.png(w, h, seed, text)


class Counting(MockEngine):
    """The mock engine, plus how many times the server asked it for a turn - so "did not ask" is a fact, not a guess."""

    def __init__(self, tok, script):
        super().__init__(tok, script)
        self.calls = 0

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.calls += 1
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class BankedAnswers(BankEngine):
    """The spare card's tier mock (serve/test_l2_tier) with a scripted conversation under it.  A BankEngine answers
    through the MockEngine ResidentEngine built for it, so handing that one over is all it takes to run an
    auto_image verdict - and count the asks - while a draw borrows the card."""

    def __init__(self, tok, script):
        super().__init__(tok)
        self.reply = Counting(tok, script)

    @property
    def calls(self) -> int:
        return self.reply.calls


class Switches(unittest.TestCase):
    """The decisions both switches rest on, all of them pure functions in serve/images.py."""

    def test_the_switch_is_a_json_boolean_or_the_words_around_it(self):
        for req, want in (({}, False), ({"auto_translate": False}, False), ({"auto_translate": True}, True),
                          ({"auto_translate": "true"}, True), ({"auto_translate": " ON "}, True),
                          ({"auto_translate": "false"}, False), ({"auto_translate": ""}, False)):
            with self.subTest(req=req):
                self.assertIs(images_api._bool_field(req, "auto_translate"), want)
        for junk in ("maybe", 1, 0, [], {}):
            with self.subTest(junk=junk), self.assertRaises(images_api.ImageRequestError):
                images_api._bool_field({"auto_translate": junk}, "auto_translate")

    def test_only_words_outside_plain_ascii_are_offered_to_the_model(self):
        for words in ("1girl, cherry blossoms", "", None, "café", "全角読点、です", "桜の下の少女"):
            with self.subTest(words=words):
                self.assertIs(images_api.needs_translation(words), words in ("café", "全角読点、です", "桜の下の少女"))

    def test_both_asks_are_cold_short_and_think_as_little_as_they_can(self):
        for body in (images_api.side_body("m", images_api.TRANSLATE_SYSTEM, "桜の下の少女"),
                     images_api.judge_body("m", [{"role": "user", "text": "猫を描いて"}])):
            with self.subTest(system=body["messages"][0]["content"][:20]):
                self.assertEqual([body["temperature"], body["max_tokens"]], [0.2, 256])
                self.assertEqual(body["reasoning_budget_tokens"], 64)   # the thinking gets clipped, not hoped for
                self.assertFalse(body["stream"])
                self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
                for word in ("one line", "Danbooru", "Think as little as possible"):
                    self.assertIn(word, body["messages"][0]["content"])

    def test_the_verdict_is_made_from_the_last_words_said_in_the_right_order(self):
        turns = images_api.recent_turns([{"role": "system", "content": "a persona"},
                                         {"role": "user", "content": "first"},
                                         {"role": "tool", "content": "tool traffic is not conversation"},
                                         {"role": "assistant", "content": [{"type": "text", "text": "second"},
                                                                           {"type": "image_url", "image_url": {}}]},
                                         {"role": "user", "content": "  "},
                                         {"role": "user", "content": "third"}])
        self.assertEqual([(t["role"], t["text"]) for t in turns],
                         [("user", "first"), ("assistant", "second"), ("user", "third")])
        self.assertEqual([t["text"] for t in images_api.recent_turns(
            [{"role": "user", "content": str(n)} for n in range(10)], limit=3)], ["7", "8", "9"])
        self.assertEqual(len(images_api.recent_turns([{"role": "user", "content": "x" * 4000}], cap=900)[0]["text"]), 900)
        asked = images_api.judge_body("m", turns)["messages"][1]["content"]
        self.assertTrue(asked.startswith("Conversation:\nuser: first\n"))
        self.assertIn("user: third", asked[asked.index("user: first"):])   # oldest first, as the model should read it

    def test_a_verdict_survives_thinking_a_fence_and_a_label(self):
        for line in ('{"draw": true, "prompt": "a fox", "size": "1024x1024"}',
                     '```json\n{"draw": true, "prompt": "a fox", "size": "1024x1024"}\n```',
                     '<think>Let me consider. The user wants a picture of a fox.</think>'
                     '{"draw": true, "prompt": "a fox", "size": "1024x1024"}'):
            with self.subTest(line=line[:40]):
                out = images_api.parse_verdict(line)
                self.assertEqual((out["draw"], out["prompt"], out["size"]), (True, "a fox", "1024x1024"))
                self.assertEqual(out["negative_prompt"], "")               # an absent field is no negative prompt
        self.assertEqual(images_api.answer_line({"choices": [{"message": {
            "content": '<thinking>long reasoning here</thinking>Prompt: 1girl, cat ears\n\nAnd here is why.'}}]}),
            "1girl, cat ears")

    def test_a_verdict_the_model_mangled_draws_nothing(self):
        mangled = ["", None, "just prose about a picture", "[1, 2, 3]", "{not json at all}",
                   '{"draw": "true", "prompt": "a fox"}',                    # a string is not the boolean true
                   '{"draw": true, "prompt": "   "}',                        # no words to draw with
                   '{"draw": false, "prompt": "a fox"}', "<think>nothing after the thinking</think>"]
        for text in mangled:
            with self.subTest(text=str(text)[:40]):
                out = images_api.parse_verdict(text)
                self.assertIs(out["draw"], False)
                self.assertEqual(set(out), {"draw", "prompt", "negative_prompt", "size"})

    def test_a_made_up_size_is_simply_left_out(self):
        cfg = {"max_side": 2048}
        self.assertEqual(images_api.usable_size("832x1216", cfg), "832x1216")
        self.assertEqual(images_api.usable_size("auto", cfg), "")
        for junk in (None, "", "square", "99999x99999", "100x100", 5):
            with self.subTest(junk=junk):
                self.assertEqual(images_api.usable_size(junk, cfg), "")

    def test_what_the_client_asked_for_beats_what_the_verdict_invented(self):
        verdict = {"prompt": "a fox", "negative_prompt": "lowres", "size": "1216x832"}
        job = images_api.image_request({"model": "browse:ssd/mine.safetensors", "backend": "sdxl_python",
                                        "size": "1024x1024", "steps": 30, "cfg_scale": 6, "seed": 7,
                                        "negative_prompt": "worst quality", "response_format": "b64_json"},
                                       **dict(prompt="a fox", **{k: v for k, v in verdict.items() if k != "prompt"}))
        self.assertEqual(job["model"], "browse:ssd/mine.safetensors")
        self.assertEqual([job["backend"], job["steps"], job["cfg_scale"], job["seed"]], ["sdxl_python", 30, 6, 7])
        self.assertEqual([job["size"], job["negative_prompt"], job["response_format"]],
                         ["1024x1024", "worst quality", "b64_json"])
        # with nothing but the verdict: a picture, one of them, addressed by url so a chat history stays small
        bare = images_api.image_request({}, "a fox", "lowres", "1216x832", {"max_side": 2048})
        self.assertEqual([bare["n"], bare["response_format"], bare["size"]], [1, "url", "1216x832"])
        self.assertNotIn("model", bare)
        for broken in [{"size": "square"}, {"steps": 0}, {"backend": "paint"}, {"seed": -1}]:
            with self.subTest(broken=broken):
                with self.assertRaises(images_api.ImageRequestError):
                    images_api.parse_request(images_api.image_request(broken, "a fox"), {"max_side": 2048})

    def test_images_generations_reads_the_switch_and_refuses_a_junk_one(self):
        cfg = {"max_n": 4, "max_side": 2048}
        self.assertIs(images_api.parse_request({"prompt": "a cat"}, cfg)["auto_translate"], False)
        self.assertIs(images_api.parse_request({"prompt": "a cat", "auto_translate": True}, cfg)["auto_translate"],
                      True)
        with self.assertRaises(images_api.ImageRequestError):
            images_api.parse_request({"prompt": "a cat", "auto_translate": "please"}, cfg)


@mock.patch.object(images_api, "sd_cli_args", fake_args)
class AutoImageOverHttp(unittest.TestCase):
    """POST /v1/chat/completions with the switch on: the answer first, then the verdict, then maybe a picture."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.script = [ANSWER, DRAWN]
        self.start()

    def start(self, script=None, cfg=None, images=True, engine=None):
        tok = ByteTokenizer()
        self.engine = engine if engine is not None else Counting(tok, script or self.script)
        self.svc = Service(self.engine, tok, ChatTemplate(TEMPLATE))
        gen_cfg = cfg if cfg is not None else image_cfg(self.tmp.name)
        self.svc.images = images_api.ImageGen(gen_cfg) if images else None
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def chat(self, body, path=CHAT):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def stream(self, body):
        """The raw frames of a streamed answer: what an OpenAI parser sees, frame for frame."""
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=60)
        try:
            c.request("POST", CHAT, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            body, status = r.read(), r.status
        finally:
            c.close()
        self.assertEqual(status, 200, body)
        frames = [f for f in body.decode().split("\n\n") if f]
        return [json.loads(f.partition("data: ")[2]) for f in frames[:-1] if f.startswith("data: ")], frames[-1]

    def asked(self, **kw):
        return {"messages": [{"role": "user", "content": "猫耳の少女が本を読む絵を描いて"}], **kw}

    def test_a_request_that_did_not_ask_carries_no_picture_at_all(self):
        for extra in ({}, {"auto_image": False}, {"auto_image": "false"}, {"image_options": {"steps": 30}}):
            with self.subTest(extra=extra):
                self.start()
                status, out = self.chat(self.asked(**extra))
                self.assertEqual(status, 200, out)
                self.assertNotIn("strata_image", out)
                self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])
                self.assertEqual(self.engine.calls, 1)     # no verdict, no second turn on the engine

    def test_a_turn_the_model_answered_without_a_picture_says_so_and_draws_nothing(self):
        self.start(script=[ANSWER, NOT_ASKED])
        status, out = self.chat(self.asked(auto_image=True))
        self.assertEqual(status, 200, out)
        self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])
        self.assertEqual(out["strata_image"]["draw"], False)
        self.assertEqual(self.svc.images.totals["images"], 0)                    # nothing was rendered
        self.assertEqual(self.engine.calls, 2)                                   # the answer and the verdict

    def test_a_verdict_of_prose_or_garbage_costs_the_answer_nothing(self):
        for script in ([ANSWER, PROSE], [ANSWER, "</think>\n\n"], [ANSWER, "</think>\n\n```json\n{broken,"]):
            with self.subTest(verdict=script[1][10:30]):
                self.start(script=script)
                status, out = self.chat(self.asked(auto_image=True))
                self.assertEqual(status, 200, out)
                self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])
                self.assertIs(out["strata_image"]["draw"], False)
                self.assertEqual(self.svc.images.totals["images"], 0)

    def test_the_picture_a_verdict_asked_for_rides_beside_the_answer(self):
        status, out = self.chat(self.asked(auto_image=True, image_options={"seed": 11,
                                                                          "response_format": "b64_json"}))
        self.assertEqual(status, 200, out)
        self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])
        self.assertEqual(out["choices"][0]["finish_reason"], "stop")
        pic = out["strata_image"]
        self.assertTrue(pic["draw"])
        self.assertEqual(pic["prompt"], "1girl, cat ears, reading a book")
        self.assertEqual(pic["negative_prompt"], "lowres, jpeg artifacts")
        self.assertEqual(pic["size"], "832x1216")
        self.assertEqual([pic["steps"], pic["seed"], pic["gpu_policy"]], [8, 11, "keep"])
        self.assertGreater(pic["seconds"], 0)
        self.assertEqual(base64.b64decode(out["strata_image"].get("b64_json") or pic["b64_json"]),
                         fake_png(832, 1216, 11, "1girl, cat ears, reading a book"))   # those words, drawn
        self.assertEqual(self.svc.images.totals["images"], 1)

    def test_a_picture_for_a_streamed_answer_arrives_immediately_before_done(self):
        chunks, last = self.stream(self.asked(auto_image=True, stream=True,
                                              image_options={"seed": 3, "response_format": "b64_json"}))
        self.assertEqual(last, "data: [DONE]")
        self.assertEqual(chunks[-1]["choices"], [])                 # no new choice, no usage: the parser sees nothing else
        pic = chunks[-1]["strata_image"]
        self.assertTrue(pic["draw"])
        self.assertEqual(pic["size"], "832x1216")
        self.assertEqual(base64.b64decode(pic["b64_json"]), fake_png(832, 1216, 3, "1girl, cat ears, reading a book"))
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        words = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
        self.assertEqual(words, ANSWER.partition("\n\n")[2])        # the answer streamed as it always did
        for c in chunks[:-1]:
            self.assertNotIn("strata_image", c)                     # one picture chunk, the last one

    def test_a_stream_that_drew_nothing_still_answers_exactly_as_it_began(self):
        """The switch on and the verdict "no picture": the answer's frames are the frames they always were - role,
        the words, finish_reason stop, [DONE] - and the only thing the switch adds is one last frame with no choice
        in it at all.  A client that reads choices never sees it, and a client that wants to know why there is no
        picture can."""
        self.start(script=[ANSWER, NOT_ASKED])
        chunks, last = self.stream(self.asked(auto_image=True, stream=True))
        self.assertEqual(last, "data: [DONE]")
        self.assertTrue(all(c.get("choices") for c in chunks[:-1]), chunks[-1])
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        words = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
        self.assertEqual(words, ANSWER.partition("\n\n")[2])
        closed = [c["choices"][0]["finish_reason"] for c in chunks if c.get("choices") and c["choices"][0].get("finish_reason")]
        self.assertEqual(closed, ["stop"])                    # one answer, closed the way it always was
        self.assertEqual(chunks[-1]["choices"], [])           # the picture frame carries no choice
        self.assertIs(chunks[-1]["strata_image"]["draw"], False)
        self.assertNotIn("strata_image", json.dumps(chunks[:-1]))

    def test_a_draw_that_failed_still_leaves_the_answer_a_whole_answer(self):
        with mock.patch.dict(os.environ, {"FAKE_SD_FAIL": "1"}):
            for method in (False, True):
                with self.subTest(stream=method):
                    self.start()
                    if method:
                        chunks, last = self.stream(self.asked(auto_image=True, stream=True))
                        self.assertEqual(last, "data: [DONE]")
                        pic, words = chunks[-1]["strata_image"], "".join(
                            c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
                    else:
                        status, out = self.chat(self.asked(auto_image=True))
                        self.assertEqual(status, 200, out)
                        pic, words = out["strata_image"], out["choices"][0]["message"]["content"]
                    self.assertIs(pic["draw"], False)
                    self.assertIn("error", pic)
                    self.assertEqual(words, ANSWER.partition("\n\n")[2])

    def test_a_server_that_cannot_draw_says_so_only_inside_the_field(self):
        self.start(images=False)
        status, out = self.chat(self.asked(auto_image=True))
        self.assertEqual(status, 200, out)
        self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])
        self.assertIs(out["strata_image"]["draw"], False)
        self.assertIn("image generation", out["strata_image"]["error"])

    def test_an_image_options_that_is_not_an_object_is_ignored_rather_than_refused(self):
        for junk in ("a string", 7, ["steps"], None):
            with self.subTest(junk=junk):
                self.start()
                status, out = self.chat(self.asked(auto_image=True, image_options=junk))
                self.assertEqual(status, 200, out)
                self.assertTrue(out["strata_image"]["draw"])           # the default settings drew it
                self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])

    def test_a_request_that_sends_its_own_words_draws_them(self):
        """A client that already knows the prompt does not need the model's opinion: the verdict still decides,
        but the shape and the words travel through image_options exactly as an external node sends them."""
        self.start(cfg=browse_cfg(Path(self.tmp.name)))     # the model names a folder this server offers
        status, out = self.chat(self.asked(auto_image=True, image_options={
            "model": "browse:ssd/qwen-image.gguf", "backend": "sd-cli", "size": "512x768", "steps": 4,
            "cfg_scale": 7, "seed": 2, "negative_prompt": "blurry", "response_format": "b64_json"}))
        self.assertEqual(status, 200, out)
        pic = out["strata_image"]
        self.assertEqual([pic["size"], pic["steps"], pic["seed"], pic["negative_prompt"]],
                         ["512x768", 4, 2, "blurry"])
        self.assertEqual(base64.b64decode(pic["b64_json"]),
                         fake_png(512, 768, 2, "1girl, cat ears, reading a book"))

    def test_the_draw_takes_the_gpu_policy_the_config_asked_for(self):
        """auto_image is not a side door around the lease: an "l2_demote" config steps the spare card down for the
        picture and back up again, while the text engine - which just answered - was never touched."""
        engine = BankedAnswers(ByteTokenizer(), [ANSWER, DRAWN])
        cfg = image_cfg(self.tmp.name, gpu_policy="l2_demote")
        self.start(cfg=cfg, engine=engine)
        self.assertEqual(engine.state, "active")
        status, out = self.chat(self.asked(auto_image=True, image_options={"seed": 9}))
        self.assertEqual(status, 200, out)
        self.assertEqual(out["strata_image"]["gpu_policy"], "l2_demote")
        self.assertEqual(engine.state, "active")                       # the tier came back on its own
        self.assertFalse(engine.unloaded)                              # and the text engine kept its weights

    def test_a_bad_image_option_is_reported_and_the_answer_is_unaffected(self):
        status, out = self.chat(self.asked(auto_image=True, image_options={"size": "square", "steps": 999}))
        self.assertEqual(status, 200, out)
        self.assertIs(out["strata_image"]["draw"], False)
        self.assertIn("error", out["strata_image"])
        self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])

    def test_an_auto_image_draw_can_translate_its_words_too(self):
        """Both switches at once.  A verdict that answers in the user's own language is no use to an SDXL
        checkpoint, so "auto_translate" inside image_options puts those words through the english-tags ask before
        the drawing program sees them, and strata_image says which words it ended up drawing.  Switch off, the very
        same verdict is drawn exactly as the model wrote it and no third ask happens; and a verdict already
        speaking english tags never goes near the engine a second time, switch on or not."""
        jp = '{"draw": true, "prompt": "猫耳の少女が本を読む絵", "negative_prompt": "低解像度", ' \
             '"size": "1024x1024"}'
        english, tags = TAGS.partition("\n\n")[2], "</think>\n\nlowres, worst quality"
        self.start(script=[ANSWER, "</think>\n\n" + jp, TAGS, tags])
        status, out = self.chat(self.asked(auto_image=True, image_options={"auto_translate": True, "seed": 13,
                                                                          "response_format": "b64_json"}))
        self.assertEqual(status, 200, out)
        self.assertEqual(out["choices"][0]["message"]["content"], ANSWER.partition("\n\n")[2])
        pic = out["strata_image"]
        self.assertTrue(pic["draw"])
        self.assertEqual(pic["prompt"], english)
        self.assertEqual(pic["negative_prompt"], "lowres, worst quality")
        self.assertEqual(pic["size"], "1024x1024")
        self.assertEqual(pic["translated_prompt"], english)
        self.assertEqual(pic["translated_negative_prompt"], "lowres, worst quality")
        self.assertEqual(base64.b64decode(pic["b64_json"]), fake_png(1024, 1024, 13, english))
        self.assertEqual(self.engine.calls, 4)      # answer, verdict, prompt tags, negative tags
        # the same verdict with the switch off: the model's own words are drawn, and no third ask happens
        self.start(script=[ANSWER, "</think>\n\n" + jp])
        status, out = self.chat(self.asked(auto_image=True, image_options={"seed": 14,
                                                                          "response_format": "b64_json"}))
        self.assertEqual(status, 200, out)
        pic = out["strata_image"]
        self.assertTrue(pic["draw"])
        self.assertEqual(pic["prompt"], "猫耳の少女が本を読む絵")
        self.assertNotIn("translated_prompt", pic)
        self.assertEqual(base64.b64decode(pic["b64_json"]), fake_png(1024, 1024, 14, pic["prompt"]))
        self.assertEqual(self.engine.calls, 2)
        # a verdict that already speaks tags: switch on, and still nothing is asked of the engine
        self.start(script=[ANSWER, DRAWN])
        status, out = self.chat(self.asked(auto_image=True, image_options={"auto_translate": True, "seed": 15,
                                                                          "response_format": "b64_json"}))
        self.assertEqual(status, 200, out)
        self.assertTrue(out["strata_image"]["draw"])
        self.assertNotIn("translated_prompt", out["strata_image"])
        self.assertEqual(self.engine.calls, 2)

    def prepare_spy(self):
        """The message list every engine turn of one request was prepared from, in order: the first is the answers
        own turn, the ones after it are the servers side asks (the verdict, the english tags)."""
        seen, real = [], Service.prepare

        def spy(self_, messages, *rest, **kw):
            seen.append(messages)
            return real(self_, messages, *rest, **kw)

        return seen, mock.patch.object(Service, "prepare", spy)

    @staticmethod
    def systems(messages):
        """The system lines a prepared conversation carries, oldest first."""
        return [m for m in messages if isinstance(m, dict) and m.get("role") == "system"]

    def test_a_turn_that_asked_for_a_picture_is_told_a_picture_is_coming(self):
        """Why the switch speaks to the model at all: left alone it answers "I cannot draw images" - or spends its
        tokens on ascii art - and the real picture the switch drew then rode beside an answer that denied it."""
        seen, patcher = self.prepare_spy()
        with patcher:
            status, out = self.chat(self.asked(auto_image=True))
        self.assertEqual(status, 200, out)
        prepared = seen[0]                                                # the answer itself, before any side ask
        self.assertEqual(len(self.systems(prepared)), 1)
        words = self.systems(prepared)[0]["content"]
        self.assertIn("image generator is switched on", words)
        self.assertIn("ascii art", words)
        self.assertLess(len(words), 600)                                  # one short line, not an essay
        self.assertEqual(prepared[-1], {"role": "user", "content": "猫耳の少女が本を読む絵を描いて"})
        # the verdict is still made from the very same words: a system line is not a turn of the conversation
        self.assertEqual(images_api.recent_turns(prepared), images_api.recent_turns(prepared[1:]))

    def test_a_turn_that_did_not_ask_is_prepared_from_the_messages_it_sent(self):
        for extra in ({}, {"auto_image": False}, {"auto_image": "false"}, {"image_options": {"steps": 30}}):
            with self.subTest(extra=extra):
                self.start()
                asked = self.asked(**extra)
                seen, patcher = self.prepare_spy()
                with patcher:
                    status, out = self.chat(asked)
                self.assertEqual(status, 200, out)
                self.assertEqual(seen[0], asked["messages"])       # not one message added, not one word changed
                self.assertNotIn("strata_image", out)

    def test_a_server_that_cannot_draw_says_nothing_about_a_picture(self):
        """auto_image on a server with no image setup: the answer is a plain answer, and the model is not told a
        picture is coming that will never come."""
        self.start(images=False)
        asked = self.asked(auto_image=True)
        seen, patcher = self.prepare_spy()
        with patcher:
            status, out = self.chat(asked)
        self.assertEqual(status, 200, out)
        self.assertEqual(seen[0], asked["messages"])
        self.assertIs(out["strata_image"]["draw"], False)

    def test_a_streamed_answer_hears_the_hint_and_keeps_its_own_system_line_first(self):
        asked = {"messages": [{"role": "system", "content": "You are terse."},
                              {"role": "user", "content": "夕暮れの灯台の絵を描いて"}],
                 "auto_image": True, "stream": True, "image_options": {"response_format": "b64_json"}}
        seen, patcher = self.prepare_spy()
        with patcher:
            chunks, last = self.stream(asked)
        self.assertEqual(last, "data: [DONE]")
        self.assertTrue(chunks[-1]["strata_image"]["draw"])
        prepared = seen[0]
        self.assertEqual(prepared[0], {"role": "system", "content": "You are terse."})     # the caller's own words
        self.assertEqual(prepared[1], {"role": "system", "content": AUTO_IMAGE_HINT})      # the hint joins, behind
        self.assertEqual(prepared[2:], [{"role": "user", "content": "夕暮れの灯台の絵を描いて"}])
        self.assertEqual(len(prepared), 3)


class TheHint(unittest.TestCase):
    """serve/server.py auto_image_hint by itself: the one line a model hears about the picture its own turn may
    earn, and every request that hears nothing at all - off, absent, or a server with nothing to draw."""

    MSGS = [{"role": "user", "content": "絵を描いて"}]

    def test_only_an_asking_turn_on_a_server_that_can_draw_hears_it(self):
        for req in ({}, {"auto_image": False}, {"auto_image": "false"}, {"auto_image": 0}):
            with self.subTest(req=req):
                self.assertIs(auto_image_hint(self.MSGS, req, True), self.MSGS)      # the very same list object
        self.assertIs(auto_image_hint(self.MSGS, {"auto_image": True}, False), self.MSGS)   # nothing to draw
        said = auto_image_hint(self.MSGS, {"auto_image": True}, True)
        self.assertIsNot(said, self.MSGS)
        self.assertEqual(len(said), 2)
        self.assertEqual(said[1:], self.MSGS)                   # appended to, never rewritten
        self.assertEqual(self.MSGS, [{"role": "user", "content": "絵を描いて"}])    # the callers list untouched

    def test_the_hint_joins_the_system_block_without_burying_the_callers_own_words(self):
        msgs = [{"role": "system", "content": "You are terse."}, {"role": "system", "content": "答は日本語。"},
                {"role": "user", "content": "絵を描いて"}]
        said = auto_image_hint(msgs, {"auto_image": "on"}, True)
        self.assertEqual(said[:2], msgs[:2])                    # what the caller sent stays at the front
        self.assertEqual(said[2], {"role": "system", "content": AUTO_IMAGE_HINT})
        self.assertEqual(said[3:], msgs[2:])                    # and one user turn, exactly as sent
        self.assertEqual(len(said), len(msgs) + 1)

    def test_a_shape_the_switch_never_asked_about_is_handed_straight_back(self):
        for msgs in (None, [], ["a string"], [{"role": "user"}]):
            with self.subTest(msgs=msgs):
                self.assertIs(auto_image_hint(msgs, {}, True), msgs)

    def test_the_line_itself_says_only_that_a_picture_is_possible(self):
        for word in ("image generator", "ascii art", "one or two short sentences"):
            self.assertIn(word, AUTO_IMAGE_HINT)
        self.assertNotIn("{", AUTO_IMAGE_HINT)                  # no placeholder left half filled, no markdown
        self.assertNotIn("\n", AUTO_IMAGE_HINT)


@mock.patch.object(images_api, "sd_cli_args", fake_args)
class AutoTranslateOverHttp(unittest.TestCase):
    """POST /v1/images/generations with "auto_translate": the drawing program sees english tags, the user's own
    words are the fallback, and what changed is said back."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.start([TAGS])

    def start(self, script):
        tok = ByteTokenizer()
        self.engine = Counting(tok, script)
        self.svc = Service(self.engine, tok, ChatTemplate(TEMPLATE))
        self.svc.images = images_api.ImageGen(image_cfg(self.tmp.name))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def draw(self, body):
        req = urllib.request.Request(self.base + IMAGES, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_the_words_become_english_tags_before_the_drawing_program_sees_them(self):
        status, body = self.draw({"prompt": "夕暮れの灯台と波", "seed": 4, "auto_translate": True})
        self.assertEqual(status, 200, body)
        english = TAGS.partition("\n\n")[2]
        self.assertEqual(base64.b64decode(body["data"][0]["b64_json"]), fake_png(1024, 1024, 4, english))
        self.assertEqual(body["translated_prompt"], english)
        self.assertNotIn("translated_negative_prompt", body)      # nothing to translate, nothing said
        self.assertEqual(self.engine.calls, 1)                    # one ask, not one per field

    def test_both_the_prompt_and_the_negative_prompt_are_rewritten(self):
        self.start([TAGS, "</think>\n\nlowres, worst quality"])     # one ask per field, in that order
        status, body = self.draw({"prompt": "夕暮れの灯台", "negative_prompt": "低解像度", "seed": 6,
                                  "auto_translate": True})
        self.assertEqual(status, 200, body)
        english, negative = TAGS.partition("\n\n")[2], "</think>\n\nlowres, worst quality"
        self.assertEqual(base64.b64decode(body["data"][0]["b64_json"]), fake_png(1024, 1024, 6, english))
        self.assertEqual(body["translated_prompt"], english)
        self.assertEqual(body["translated_negative_prompt"], negative.partition("\n\n")[2])
        self.assertEqual(self.engine.calls, 2)

    def test_words_that_are_already_tags_are_left_alone(self):
        status, body = self.draw({"prompt": "1girl, lighthouse, sunset", "seed": 8, "auto_translate": True})
        self.assertEqual(status, 200, body)
        self.assertEqual(base64.b64decode(body["data"][0]["b64_json"]),
                         fake_png(1024, 1024, 8, "1girl, lighthouse, sunset"))
        self.assertNotIn("translated_prompt", body)
        self.assertEqual(self.engine.calls, 0)                    # plain ascii never goes near the engine

    def test_a_translation_of_nothing_keeps_the_users_own_words(self):
        for said in ("</think>\n\n<reasoning>hmm, what does that mean</reasoning>", "</think>\n\n"):
            with self.subTest(said=said[10:30]):
                self.start([said])
                status, body = self.draw({"prompt": "夕暮れの灯台", "seed": 1, "auto_translate": True})
                self.assertEqual(status, 200, body)
                self.assertEqual(base64.b64decode(body["data"][0]["b64_json"]),
                                 fake_png(1024, 1024, 1, "夕暮れの灯台"))
                self.assertNotIn("translated_prompt", body)

    def test_no_text_engine_loaded_draws_the_words_as_they_are(self):
        with mock.patch.object(Service, "loaded", lambda self: False):
            status, body = self.draw({"prompt": "夕暮れの灯台", "seed": 2, "auto_translate": True})
        self.assertEqual(status, 200, body)
        self.assertEqual(base64.b64decode(body["data"][0]["b64_json"]), fake_png(1024, 1024, 2, "夕暮れの灯台"))
        self.assertEqual(self.engine.calls, 0)                    # it was not even asked

    def test_the_switch_off_is_the_request_it_always_was(self):
        for extra in ({}, {"auto_translate": False}, {"auto_translate": "false"}):
            with self.subTest(extra=extra):
                status, body = self.draw({"prompt": "夕暮れの灯台", "seed": 3, **extra})
                self.assertEqual(status, 200, body)
                self.assertEqual(base64.b64decode(body["data"][0]["b64_json"]),
                                 fake_png(1024, 1024, 3, "夕暮れの灯台"))
                self.assertNotIn("translated_prompt", body)
                self.assertEqual(self.engine.calls, 0)

