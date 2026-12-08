"""Commit 14: the switch above the send button, and the json it puts on the wire.

"auto_image" is a server switch (serve/server.py auto_image_switch / strata_image_for / _auto_image); what lives in
serve/web is the page's side of it - whether the request carries the switch at all, which of the Images tab's boxes
travel as "image_options", and what one chat message does with the "strata_image" field that comes back on the frame
just before [DONE].  All three are decisions the page makes by itself, so node runs them out of app.js here, the way
serve/test_web_image_browser.py runs the file browser's.  The rest is read out of the markup: the switch sits directly
above the send button, it is hidden on a server that cannot draw, and every word it prints is textContent.

Commit 16 adds two more things the page decides on its own: the Images tab only offers the self-evolving runner
(xmoe_rw_jit) when the server lists it, and a picture that came from a jit turn grows a second caption line with the
numbers the worker reported (mode, whether it ran beside the thinking, how close it got, what is still blended).

    python -m unittest serve.test_web_auto_image -v
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "serve" / "web"
NODE = shutil.which("node")
LANGS = ("en", "de", "es", "fr", "he", "ja", "ko", "pt", "ru", "zh")
PLAIN_START = "// ---- images: the plain parts begin ----"
PLAIN_END = "// ---- images: the plain parts end ----"
AUTO = "// ------------------------------------------------------------------ a picture the server drew for one turn"
RENDER = "function renderChat()"
SPEAK = ("chat.autoImage", "chat.autoImageTitle", "chat.autoDrawing", "chat.autoImagePrompt", "chat.autoImageFail",
         "chat.autoSynthBootstrap", "chat.autoSynthEvolve", "chat.autoSynthDirect", "chat.autoSynthThink",
         "images.backendJit")

# a stored picture's real name: images.py store() names it with 32 hex digits and ".png", and images.py FILE_NAME
# serves nothing else, so this is the only url shape a response_format "url" answer can ever put on the wire
HEX = "0123456789abcdef" * 2
STORED = "/v1/images/files/" + HEX + ".png"

# the pages own helpers, with the two things they read from the rest of app.js stood in for
NODE_RUN = """
%FMT%
globalThis.location = {origin: "http://127.0.0.1:8002"};
%BLOCK%
const HEX = "0123456789abcdef0123456789abcdef";
const PICK = {model: "browse:ssd/qwen-image.gguf", backend: "sd-cli", size: "1024x1024", steps: "20",
              cfg_scale: "6", seed: "3", negative_prompt: "lowres"};
console.log(JSON.stringify({
  off: [chatAutoImageBody(false, {}), chatAutoImageBody(false, PICK)],
  on: [chatAutoImageBody(true, {}), chatAutoImageBody(true, PICK)],
  opts: [imgChatOptions(), imgChatOptions({model: "", backend: "", size: "", steps: "", cfg_scale: "", seed: ""}),
         imgChatOptions(PICK), imgChatOptions({steps: "eight", seed: null, cfg_scale: NaN, size: 512})],
  states: [autoImageState(null), autoImageState("a string"), autoImageState(0), autoImageState({draw: false}),
           autoImageState({draw: false, prompt: "", reason: "not asked"}), autoImageState({drawing: true}),
           autoImageState({draw: true, url: "/v1/images/files/abc-1", prompt: "1girl, cat ears", seed: 7}),
           autoImageState({draw: true, b64_json: "QUJD", prompt: "1girl, cat ears"}),
           autoImageState({draw: true, url: "https://evil.example/x.png"}),
           autoImageState({draw: true, url: "javascript:alert(1)"}),
           autoImageState({draw: false, error: "\\"ssd\\" is not a folder this server offers"}),
           autoImageState({draw: false, error: ""}),
           autoImageState({draw: true, url: "/v1/images/files/" + HEX + ".png", prompt: "1girl, sunset lighthouse"}),
           autoImageState({draw: true, url: "/v1/images/files/" + HEX + ".svg", prompt: "1girl, cat ears"}),
           autoImageState({draw: true, url: "/v1/images/files/../etc/passwd", prompt: "1girl, cat ears"})],
  src: [imgSrc("/v1/images/files/" + HEX + ".png"),
        imgSrc("http://127.0.0.1:8002/v1/images/files/" + HEX + ".png"),
        imgSrc("/v1/images/files/abc-1"), imgSrc("/v1/images/files/" + HEX + ".svg"),
        imgSrc("/v1/images/files/" + HEX + ".png?x=1"),
        imgSrc("/v1/images/files/deep/" + HEX + ".png"), imgSrc("/v1/images/files/../etc/passwd"),
        imgSrc("/v1/images/files/%2e%2e%2f.png"), imgSrc("https://evil.example/v1/images/files/" + HEX + ".png"),
        imgSrc("javascript:alert(1)"), imgSrc(".png"), imgSrc(""), imgSrc("/v1/images/files/" + HEX + ".PNG")],
  grew: [synthesisParts(null), synthesisParts("a string"), synthesisParts(0), synthesisParts({}),
         synthesisParts({prompt: "1girl, cat ears", seed: 7}),
         synthesisParts({eval_cos: 0.9}),
         synthesisParts({synthesis_mode: "evolve", eval_cos: 0.9231, teacher_blend: 0, rw_version: 3,
                         overlapped_with_think: true, clip_skipped: false}),
         synthesisParts({synthesis_mode: "direct_clip_free", clip_skipped: true, rw_version: 4}),
         synthesisParts({synthesis_mode: "bootstrap", eval_cos: null, teacher_blend: "", rw_version: 0,
                         overlapped_with_think: false}),
         synthesisParts({synthesis: {synthesis_mode: "evolve", eval_cos: 0.5, teacher_blend: 0.25, rw_version: 12}}),
         synthesisParts({synthesis_mode: "made-up-next-release"}),
         synthesisParts({synthesis_mode: "evolve", eval_cos: "0.42", teacher_blend: "NaN", rw_version: -2.7})],
  facts: [synthesisFacts(null, "while thinking"),
          synthesisFacts(synthesisParts({prompt: "1girl"}), "while thinking"),
          synthesisFacts(synthesisParts({synthesis_mode: "evolve", eval_cos: 0.9231, teacher_blend: 0, rw_version: 3,
                                         overlapped_with_think: true}), "while thinking"),
          synthesisFacts(synthesisParts({synthesis_mode: "direct_clip_free", clip_skipped: true, rw_version: 4}),
                         "while thinking"),
          synthesisFacts(synthesisParts({synthesis_mode: "bootstrap"}), "while thinking"),
          synthesisFacts(synthesisParts({synthesis_mode: "evolve", eval_cos: 0.9}), "while thinking"),
          synthesisFacts(synthesisParts({synthesis_mode: "evolve", eval_cos: 0.9, overlapped_with_think: true}),
                         "while thinking"),
          synthesisFacts(synthesisParts({synthesis_mode: "made-up-next-release"}), "while thinking")],
}));
"""


def app_js() -> str:
    return (WEB / "app.js").read_text(encoding="utf-8")


def plain_block() -> str:
    text = app_js()
    start = text.index(PLAIN_START)
    return text[start + len(PLAIN_START):text.index(PLAIN_END, start)]


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class PlainHelpers(unittest.TestCase):
    """The three decisions the page makes without asking the server: send the switch, pack the boxes, show the png."""

    @classmethod
    def setUpClass(cls):
        line = re.search(r"^const fmt = .*$", app_js(), re.M)
        assert line, "app.js lost its fmt helper"
        script = NODE_RUN.replace("%FMT%", line.group(0)).replace("%BLOCK%", plain_block())
        done = subprocess.run([NODE, "-e", script], capture_output=True, text=True,
                              encoding="utf-8", timeout=60, check=True)
        cls.out = json.loads(done.stdout)

    def test_the_switch_off_leaves_the_request_exactly_as_it_was(self):
        bare, with_boxes = self.out["off"]
        self.assertEqual([bare, with_boxes], [{}, {}])      # not "auto_image": false - nothing at all

    def test_the_switch_on_asks_and_carries_the_images_tabs_choices(self):
        nothing, picked = self.out["on"]
        self.assertEqual(nothing, {"auto_image": True})                      # an untouched tab sends the switch only
        self.assertIs(picked["auto_image"], True)
        self.assertEqual(picked["image_options"], {"model": "browse:ssd/qwen-image.gguf", "backend": "sd-cli",
                                                   "size": "1024x1024", "steps": 20, "cfg_scale": 6, "seed": 3,
                                                   "negative_prompt": "lowres"})

    def test_an_empty_box_is_left_out_so_the_servers_own_default_wins(self):
        nothing, blanks, picked = self.out["opts"][:3]
        self.assertEqual([nothing, blanks], [{}, {}])
        self.assertEqual(sorted(picked), ["backend", "cfg_scale", "model", "negative_prompt", "seed", "size",
                                          "steps"])

    def test_only_a_real_number_travels_as_a_number(self):
        junk = self.out["opts"][3]
        self.assertEqual(junk, {"size": "512"})                              # text boxes come over as text
        for key in ("steps", "seed", "cfg_scale"):
            self.assertNotIn(key, junk)                                      # "eight" / null / NaN are left out
        self.assertEqual(self.out["opts"][2]["steps"], 20)                   # a filled box is a number, not "20"

    def test_only_our_own_png_makes_a_picture(self):
        (url, b64, away, javascript) = (self.out["states"][6], self.out["states"][7],
                                        self.out["states"][8], self.out["states"][9])
        self.assertEqual(url["kind"], "picture")
        self.assertEqual(url["src"], "/v1/images/files/abc-1")
        self.assertEqual(url["prompt"], "1girl, cat ears")
        self.assertEqual(b64["src"], "data:image/png;base64,QUJD")           # b64_json answers the same way
        self.assertEqual([away["kind"], javascript["kind"]], ["none", "none"])   # the imgSrc whitelist decides

    def test_a_turn_that_wanted_no_picture_reserves_no_room(self):
        for state in self.out["states"][:5] + [self.out["states"][11]]:
            with self.subTest(state=state):
                self.assertEqual(state, {"kind": "none", "src": "", "prompt": "", "error": ""})

    def test_the_only_words_a_failed_draw_shows_are_the_servers(self):
        drawing, failed = self.out["states"][5], self.out["states"][10]
        self.assertEqual(drawing["kind"], "drawing")                          # the state while the card is busy
        self.assertEqual(failed["kind"], "error")
        self.assertEqual(failed["error"], '"ssd" is not a folder this server offers')
        self.assertEqual(failed["src"], "")

    def test_the_picture_the_server_stored_is_one_the_page_can_show(self):
        """The reason this is here.  store() (serve/images.py:1308) names a kept picture 32 hex digits plus ".png",
        and FILE_NAME (serve/images.py:86) serves nothing else - so every url this server answers with ends in
        ".png".  imgSrc()'s whitelist did not allow the dot, answered "", and no auto_image picture - nor any
        response_format "url" picture - was ever put on the screen."""
        drawn = self.out["states"][12]                                        # the url form the server really uses
        self.assertEqual(drawn["kind"], "picture")
        self.assertEqual(drawn["src"], STORED)
        self.assertEqual(drawn["prompt"], "1girl, sunset lighthouse")
        self.assertEqual(self.out["src"][0], STORED)

    def test_a_name_that_is_not_our_png_is_still_refused(self):
        (stored, whole_url, nameless, other_ending, with_query, deeper, up_one, escaped, away, javascript,
         only_ending, empty, capitals) = self.out["src"]
        self.assertEqual([stored, whole_url, nameless, with_query],
                         [STORED, STORED, "/v1/images/files/abc-1", STORED])  # our host, our folder, our name
        self.assertEqual([other_ending, deeper, up_one, escaped, away, javascript, only_ending, empty, capitals],
                         [""] * 9)                                            # another ending, another folder, a
        # "../" the URL resolves away, a %-escaped one, somebody else's host, a scheme that is not http, a bare
        # ".png", nothing at all, and ".PNG" (FILE_NAME is lowercase hex) are no picture this page may show
        self.assertEqual([s["kind"] for s in self.out["states"][13:15]], ["none", "none"])

    def test_a_backend_that_grew_nothing_has_no_growth_line(self):
        """sd-cli, sdxl_python and comfy_api answer with a picture and no synthesis_mode.  The caption line this
        commit adds must then not exist at all - a plain turn looks exactly as it did before it."""
        for grew in self.out["grew"][:6]:
            with self.subTest(grew=grew):
                self.assertIsNone(grew)                                   # no mode, no numbers, nothing to say
        self.assertEqual(self.out["facts"][1], "")                        # the same answer from the fact builder

    def test_the_figures_a_jit_turn_reports_are_the_ones_the_worker_sent(self):
        (evolved, direct, boot, nested, unknown, junk) = self.out["grew"][6:]
        self.assertEqual(evolved, {"mode": "evolve", "cos": 0.9231, "blend": 0, "version": 3,
                                   "think": True, "skipped": False})
        self.assertEqual([direct["mode"], direct["cos"], direct["blend"], direct["version"], direct["skipped"]],
                         ["direct_clip_free", None, None, 4, True])        # CLIP never loaded: a fact of its own
        self.assertEqual([boot["cos"], boot["blend"]], [None, None])       # a first turn may report only a mode
        self.assertEqual(boot["version"], 0)                              # revision 0 is the first rw file, not "no"
        self.assertEqual([nested["mode"], nested["cos"], nested["blend"], nested["version"]],
                         ["evolve", 0.5, 0.25, 12])                       # a saved report nests the same figures
        self.assertEqual(unknown["mode"], "made-up-next-release")          # a mode invented later still names itself
        self.assertEqual([junk["cos"], junk["blend"], junk["version"]], [0.42, None, -2.7])
        # "0.42" is a number in the workers words, "NaN" is not a number at all, and a figure the worker left out
        # is left out here too - the page invents nothing it was not told

    def test_the_growth_line_reads_in_the_order_a_reader_weighs_it(self):
        (nothing, noMode, evolved, direct, bare, noThink, thinking, unknown) = self.out["facts"]
        self.assertEqual([nothing, noMode, bare], ["", "", ""])            # nothing to report says nothing
        self.assertEqual(evolved, "while thinking, cos=0.92, blend=0.00, v3")   # the order: overlapped, cos, blend,
        # revision - the first two say how good the growth got, the last says how much CLIP is still holding the
        # drawing back and which rw file made it
        self.assertEqual(direct, "v4")                                    # a CLIP-free turn has no cos to show
        self.assertEqual([noThink, thinking, unknown], ["cos=0.90", "while thinking, cos=0.90", ""])
        # the think phrase only appears when the worker itself said the growth ran beside the thinking - the page
        # has the word available but never spends it on a turn it was not told about


class TheMarkup(unittest.TestCase):
    """Where the switch sits, when it exists, and how the picture it earns is put on the screen."""

    def setUp(self):
        self.html = (WEB / "index.html").read_text(encoding="utf-8")
        self.js = app_js()

    def test_the_switch_sits_between_the_prompt_and_the_buttons(self):
        for part in ('id="chat-auto-image-row"', 'type="checkbox" id="chat-auto-image"',
                     'data-i18n="chat.autoImage"', 'data-i18n-title="chat.autoImageTitle"'):
            self.assertIn(part, self.html)
        row = self.html.index('id="chat-auto-image-row"')
        self.assertLess(self.html.index('id="input"'), row)                   # under the text box ...
        self.assertLess(row, self.html.index('class="st-composer__bar"'))     # ... and right above send

    def test_the_switch_only_shows_on_a_server_that_can_draw(self):
        self.assertRegex(self.html, r'class="composer-auto"[^>]*id="chat-auto-image-row"[^>]*hidden')
        self.assertIn('$("chat-auto-image-row").hidden = !health.image_generation;', self.js)
        self.assertIn('$("chat-auto-image").checked = !!health.image_generation', self.js)

    def test_the_page_only_asks_when_the_switch_and_the_server_agree(self):
        self.assertIn('return !!(health && health.image_generation) && $("chat-auto-image").checked;',
                      self.js)                                                # a stale box cannot start a draw
        self.assertIn("const autoImage = chatAutoImageBody(chatAutoImageWanted(), imgChatSelection());", self.js)
        self.assertIn("Object.assign(body, autoImage);", self.js)             # off -> nothing assigned at all
        self.assertLess(self.js.index("const autoImage = chatAutoImageBody("),
                        self.js.index('fetch("v1/chat/completions"'))         # the switch is on the first request

    def test_the_images_tab_answers_for_the_picture_it_will_draw(self):
        block = self.js[self.js.index("function imgChatSelection()"):]
        block = block[:block.index("\n}\n")]
        for box in ('$("img-backend").value', '$("img-size").value', '$("img-steps").value', '$("img-cfg").value'):
            self.assertIn(box, block)
        self.assertIn('`browse:${IMG.file.root}:${IMG.file.rel_path}`', block)   # the picked model, in the servers words
        self.assertNotIn("response_format", block)                          # a chat history keeps its url, not a blob

    def test_a_streamed_picture_rides_the_frame_after_the_last_word(self):
        loop = self.js[self.js.index('fetch("v1/chat/completions"'):]
        picture = loop.index("if (j.strata_image) onAutoImage(m, j.strata_image);")
        words = loop.index('const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};')
        self.assertLess(picture, words)                                       # the picture is read, then the delta
        self.assertLess(loop.index('if (data === "[DONE]") continue;'), picture)   # the sentinel goes first, the
        # picture frame is a real frame: it arrives while the stream is still open, and the parser keeps going
        self.assertRegex(loop, r"j\.choices && j\.choices\[0\]")              # a frame with choices: [] is still safe

    def test_the_picture_lives_beside_the_bubble_and_survives_a_stream(self):
        block = self.js[self.js.index(AUTO):self.js.index(RENDER)]
        self.assertIn("el.insertBefore(box, bubble ? bubble.nextSibling : null)", block)
        self.assertIn("shown.dataset.key === key", block)                     # rebuilt only when something changed
        self.assertNotIn("innerHTML", block)                                  # the answer redrew its own html, often

    def test_every_word_the_box_prints_arrives_as_text(self):
        block = self.js[self.js.index(AUTO):self.js.index(RENDER)]
        self.assertIn('imgEl("span", "msg-error", state.error)', block)
        self.assertIn('imgEl("span", "auto-caption", tr("chat.autoImagePrompt"', block)
        self.assertIn("img.src = state.src", block)
        self.assertIn("img.alt = state.prompt", block)

    def test_the_switch_is_remembered_and_a_half_drawn_picture_is_not(self):
        self.assertIn('$("chat-auto-image").onchange = () => store.set("auto_image", $("chat-auto-image").checked);',
                      self.js)
        self.assertIn("if (m.autoImage && m.autoImage.drawing) m.autoImage = null;", self.js)

    def test_a_failed_draw_says_so_without_breaking_the_answer(self):
        block = self.js[self.js.index(AUTO):self.js.index(RENDER)]
        self.assertIn('tr("chat.autoImageFail", "The picture could not be drawn")', block)
        self.assertIn('m.autoImage = (info && typeof info === "object") ? info : null;', block)

    def test_the_backend_select_offers_the_jit_runner_only_when_the_server_has_it(self):
        option = '<option value="xmoe_rw_jit" data-i18n="images.backendJit" hidden>'
        self.assertIn(option, self.html)
        select = self.html.index('id="img-backend"')
        self.assertLess(select, self.html.index(option))                    # inside the backend box, not somewhere
        self.assertLess(self.html.index(option), self.html.index("</select>", select))   # else it is a stray option
        self.assertIn('const JIT_BACKEND = "xmoe_rw_jit";', self.js)
        self.assertIn('const grew = (gen.backends || []).indexOf(JIT_BACKEND) >= 0;', self.js)
        self.assertIn("if (opt) opt.hidden = !grew;", self.js)
        self.assertIn('if (!grew && $("img-backend").value === JIT_BACKEND) $("img-backend").value = "";',
                      self.js)                                              # a saved choice from a server that had
        # it must not quietly ask a server that does not, and every other option is left exactly as it was

    def test_a_grown_picture_adds_a_second_caption_and_never_any_html(self):
        block = self.js[self.js.index(AUTO):self.js.index(RENDER)]
        self.assertIn("const grew = synthesisParts(m.autoImage);", block)
        self.assertIn('grew ? JSON.stringify(grew) : ""', block)            # new numbers redraw the line, same
        # numbers do not rebuild it
        self.assertIn('imgEl("span", "auto-caption auto-synthesis"', block)
        self.assertIn('tr("chat.autoSynthesis", "{mode} ({facts})"', block)
        self.assertIn('tr("chat.autoSynthThink", "while thinking")', block)
        self.assertNotIn("innerHTML", block)                                # the drawn prompt is a model's words
        names = self.js[self.js.index("function synthesisName("):self.js.index(RENDER)]
        for mode, key in (("bootstrap", "chat.autoSynthBootstrap"), ("evolve", "chat.autoSynthEvolve"),
                          ("direct_clip_free", "chat.autoSynthDirect")):
            self.assertIn(f'if (mode === "{mode}") return tr("{key}"', names)
        self.assertIn("return String(mode)", names)                         # a mode invented later still names itself


class Catalogs(unittest.TestCase):
    """Every language the page offers answers for the switch, in its own words."""

    def catalog(self, lang):
        return json.loads((WEB / "locales" / f"{lang}.json").read_text("utf-8"))

    def test_every_language_has_the_switch_strings(self):
        en = self.catalog("en")
        for lang in LANGS:
            cat = self.catalog(lang)
            for key in SPEAK:
                self.assertIn(key, cat, (lang, key))
                self.assertTrue(str(cat[key]).strip(), (lang, key))
                for holder in re.findall(r"\{(\w+)\}", en[key]):
                    self.assertIn("{" + holder + "}", cat[key], (lang, key))

    def test_the_other_languages_say_it_themselves(self):
        en = self.catalog("en")
        for lang in LANGS[1:]:
            cat = self.catalog(lang)
            for key in SPEAK:
                self.assertNotEqual(cat[key], en[key], (lang, key))

    def test_every_language_can_read_a_growth_line(self):
        # chat.autoSynthesis is the frame the mode name and its numbers are poured into: a language that lost it,
        # or that dropped one of the two holes, would print a bare name or a literal "{facts}"
        for lang in LANGS:
            line = self.catalog(lang)["chat.autoSynthesis"]
            self.assertIn("{mode}", line, lang)
            self.assertIn("{facts}", line, lang)
            self.assertTrue(str(line).strip(), lang)


if __name__ == "__main__":
    unittest.main()
