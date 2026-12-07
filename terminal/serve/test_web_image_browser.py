"""Commit 12: the Images tab picks a model out of a folder the server registered, so the page never types a path.
GET /v1/images/browse answers one level at a time and the drawing runs on the spare card while the chat keeps
answering (gpu_policy "l2_demote", serve/images.py).  What the page itself does is checked three ways: the plain
helpers run in node out of serve/web/app.js, the markup and wiring are read out of serve/web, and every catalog is
asked for the new strings.  The server side - routes, path escapes, the three runners, the L2 lease - is
serve/test_images_browse.py; here the browser is the thing under test.

Commit 13 adds the words themselves: a prompt written in Japanese is handed to the chat model that is already
loaded, and what comes back is squeezed into the one line of english tags the checkpoints were trained on.  Which
text needs that, what the request looks like, and how a thinking model's answer is read down to that one line are
the page's own decisions as well, so node runs them here too."""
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
SECTION = "// ------------------------------------------------------------------ images (POST /v1/images/generations)"

# the page's own helpers, with the two things they read from the rest of app.js stood in for
NODE_RUN = """
%FMT%
globalThis.location = {origin: "http://127.0.0.1:8002"};
%BLOCK%
const FILES = [{name: "illustrious_v170.safetensors", suggested_backend: ""}, {name: "qwen3.gguf"},
               {name: "workflow.json", suggested_backend: "sdxl_python"}, {name: "no-extension"}];
const LISTING = {dirs: [{name: "checkpoints"}, {name: "LoRA"}, {name: "notes"}],
                 files: [{name: "illustrious_v170.safetensors"}, {name: "readme.md"}]};
const SRC = ["data:image/png;base64,AAAA", "/v1/images/files/abc-1", "http://127.0.0.1:8002/v1/images/files/abc-1",
             "https://evil.example/x.png", "https://127.0.0.1:9999/v1/images/files/x", "javascript:alert(1)",
             "data:image/svg+xml;base64,PEhUTUw+", ""];
const WORDS = ["1girl, 桜の下の少女", "1girl, cherry blossoms", "", "全角読点、です", "café"];
const SAID = [
  {choices: [{message: {content: "  1girl, cherry blossoms, smiling  "}}]},
  {choices: [{message: {content: "<thinking>A person wrote in Japanese. I should explain my reasoning at some "
                                   + "length first, because that is what a thinking model does.</thinking>"
                                   + "1girl, holding an umbrella, rain"}}]},
  {choices: [{message: {content: "Prompt: 1girl, cat ears\\n\\nThose are the tags I would use for this picture."}}]},
  {choices: [{message: {content: "\\"1girl, night sky, stars\\""}}]},
  {choices: [{delta: {text: "1girl, reading a book"}}]},
  {choices: [{message: {content: "<reasoning>hmm, nothing left after the thinking</reasoning>"}}]},
  {choices: [{message: {content: ""}}]}, {choices: []}, {}, null,
];
console.log(JSON.stringify({
  bytes: [6.9 * 1073741824, 940 * 1048576, 512 * 1024, 512, null].map(imgBytes),
  exts: ["illustrious.SAFETENSORS", "a/b/c.gguf", "no-extension", ".hidden"].map(imgExt),
  backends: FILES.map((f) => [f.name, imgBackendFor(f, "sd-cli"), imgBackendFor(f, "")]),
  rows: [imgRows(LISTING, ""), imgRows(LISTING, "  lor "), imgRows({}, "x"), imgRows(LISTING, "readme")],
  srcs: SRC.map(imgSrc),
  need: WORDS.map(imgNeedsTranslate),
  body: imgTranslateBody("qwen3.8-it", "桜の下の少女"),
  said: SAID.map(imgTranslatedText),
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
    """The decisions the page makes by itself: the file browser's, and the ones about the words to draw with."""

    @classmethod
    def setUpClass(cls):
        line = re.search(r"^const fmt = .*$", app_js(), re.M)
        assert line, "app.js lost its fmt helper"
        script = NODE_RUN.replace("%FMT%", line.group(0)).replace("%BLOCK%", plain_block())
        done = subprocess.run([NODE, "-e", script], capture_output=True, text=True,
                              encoding="utf-8", timeout=60, check=True)
        cls.out = json.loads(done.stdout)

    def test_sizes_read_like_a_models_folder(self):
        self.assertEqual(self.out["bytes"], ["6.9 GiB", "940 MiB", "512 KiB", "512 B", "\u2013"])

    def test_the_extension_comes_off_the_name_and_case_does_not_matter(self):
        self.assertEqual(self.out["exts"], [".safetensors", ".gguf", "", ""])

    def test_the_server_suggestion_beats_the_extension_beats_the_folders_own_default(self):
        self.assertEqual(self.out["backends"], [
            ["illustrious_v170.safetensors", "sdxl_python", "sdxl_python"],
            ["qwen3.gguf", "sd-cli", "sd-cli"],
            ["workflow.json", "sdxl_python", "sdxl_python"],
            ["no-extension", "sd-cli", ""],
        ])

    def test_the_filter_narrows_folders_and_files_alike(self):
        every, lora, empty, readme = self.out["rows"]
        self.assertEqual([len(every["dirs"]), len(every["files"])], [3, 2])
        self.assertEqual([d["name"] for d in lora["dirs"]], ["LoRA"])
        self.assertEqual(lora["files"], [])
        self.assertEqual([empty["dirs"], empty["files"]], [[], []])
        self.assertEqual([f["name"] for f in readme["files"]], ["readme.md"])

    def test_only_our_own_png_reaches_an_img_tag(self):
        png, ours, ours_full, away, other_port, javascript, svg, blank = self.out["srcs"]
        self.assertEqual(png, "data:image/png;base64,AAAA")
        self.assertEqual([ours, ours_full], ["/v1/images/files/abc-1"] * 2)
        self.assertEqual([away, other_port, javascript, svg, blank], [""] * 5)

    def test_only_words_in_another_language_are_worth_a_translation(self):
        japanese, english, nothing, fullwidth, accented = self.out["need"]
        self.assertEqual([japanese, fullwidth, accented], [True, True, True])   # anything outside ascii travels
        self.assertEqual([english, nothing], [False, False])                    # a normal tag list stays put

    def test_the_translation_request_is_cold_short_and_thinks_as_little_as_it_can(self):
        body = self.out["body"]
        self.assertEqual(body["model"], "qwen3.8-it")
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertEqual(body["messages"][1]["content"], "桜の下の少女")
        self.assertFalse(body["stream"])
        self.assertEqual([body["temperature"], body["max_tokens"]], [0.2, 256])
        self.assertEqual(body["reasoning_budget_tokens"], 64)         # Qwen-style thinking gets clipped
        asked = body["messages"][0]["content"]
        for word in ("one line", "Danbooru", "Think as little as possible", "No explanation"):
            self.assertIn(word, asked)

    def test_a_thinking_models_answer_is_read_down_to_the_one_line_we_asked_for(self):
        padded, thought, labelled, quoted, streamed, only_thought = self.out["said"][:6]
        self.assertEqual(padded, "1girl, cherry blossoms, smiling")
        self.assertEqual(thought, "1girl, holding an umbrella, rain")  # the thinking block comes off
        self.assertEqual(labelled, "1girl, cat ears")                  # "Prompt:" and the chatter after it too
        self.assertEqual(quoted, "1girl, night sky, stars")
        self.assertEqual(streamed, "1girl, reading a book")            # a streamed shape answers the same way
        for nothing in self.out["said"][6:]:
            self.assertEqual(nothing, "")                              # "" is the caller's cue to draw anyway


class TheMarkup(unittest.TestCase):
    """The Browse ... button, the modal it opens, and the wiring that keeps the page out of trouble."""

    def setUp(self):
        self.html = (WEB / "index.html").read_text(encoding="utf-8")
        self.js = app_js()

    def test_the_model_line_carries_a_browse_button(self):
        self.assertIn('id="img-model-name"', self.html)
        self.assertRegex(self.html, r'<button[^>]*id="img-browse-btn"[^>]*data-i18n="images\.browse"')

    def test_the_modal_is_the_dialog_it_opens_and_starts_closed(self):
        for part in ("img-browser", "img-browser-roots", "img-browser-up", "img-browser-crumbs",
                     "img-browser-filter", "img-browser-list", "img-browser-hint"):
            self.assertIn(f'id="{part}"', self.html)
        self.assertRegex(self.html, r'id="img-browser"[^>]*hidden[^>]*role="dialog"')

    def test_the_backend_select_offers_the_three_runners_and_automatic(self):
        for value in ('value=""', 'value="sdxl_python"', 'value="sd-cli"', 'value="comfy_api"'):
            self.assertIn(value, self.html)

    def test_the_page_asks_the_server_for_one_level_at_a_time(self):
        self.assertIn('fetch("v1/images/browse?"', self.js)
        self.assertIn('q.set("root", root)', self.js)
        self.assertIn('q.set("subpath", subpath)', self.js)
        self.assertNotIn('"../"', self.js[app_js().index(SECTION):])

    def test_the_images_page_never_builds_html_out_of_a_name(self):
        block = self.js[self.js.index(SECTION):]
        self.assertNotIn("innerHTML", block)
        self.assertIn("el.textContent = text", block)
        self.assertIn("img.src = src", block)
        self.assertIn('imgSrc("data:image/png;base64,"', block)

    def test_the_tab_only_shows_up_when_this_server_draws(self):
        self.assertRegex(self.js, r'\$\("tab-btn-images"\)\.hidden = !health\.image_generation;')
        self.assertIn("if (health.image_generation) loadImageSettings();", self.js)
        self.assertRegex(self.html, r'id="view-images"[^>]*hidden')

    def test_the_tab_says_the_chat_is_free_while_it_draws(self):
        said = re.search(r'tr\("images\.drawing", "([^"]+)"', self.js)
        self.assertIsNotNone(said)
        self.assertIn("{s}", said.group(1))
        self.assertIn("{s})", self.js[said.end():said.end() + 12])

    def test_the_prompt_box_offers_the_english_tags_switch(self):
        self.assertRegex(self.html, r'<input[^>]*type="checkbox"[^>]*id="img-translate"[^>]*checked')
        self.assertRegex(self.html, r'<button[^>]*id="img-translate-btn"[^>]*data-i18n="images\.translateBtn"')
        self.assertIn('id="img-prompt-used"', self.html)      # the words actually drawn with, shown as text
        self.assertIn('data-i18n="images.translate"', self.html)

    def test_the_cfg_box_starts_at_the_number_sdxl_is_drawn_with(self):
        self.assertRegex(self.html, r'id="img-cfg"[^>]*value="6"')
        self.assertIn("$(\"img-cfg\").oninput = () => { IMG.cfgTouched = true; };", self.js)
        self.assertIn('if (!IMG.cfgTouched && Number.isFinite(cfg)) $("img-cfg").value = String(cfg);', self.js)

    def test_the_words_go_to_the_chat_model_before_anything_is_drawn(self):
        block = self.js[self.js.index(SECTION):]
        submit = block[block.index('$("img-form").onsubmit'):]
        self.assertIn("imgTranslateBody(health.model, text)", block)    # the ask goes to the model already loaded
        order = ["imageBusy = true;", '$("img-translate").checked', "await imgToEnglish(prompt)",
                 'fetch("v1/images/generations"']
        at = [submit.index(needle) for needle in order]
        self.assertEqual(at, sorted(at), order)     # locked, then asked, then translated, then drawn with
        self.assertLess(submit.index('$("img-translate").checked'),
                        submit.index("const t0 = performance.now();"))  # the clock counts the drawing only
        self.assertIn('"images.translateKept"', submit)                 # a failed translation keeps the words
        self.assertIn('$("img-prompt-used").textContent', block)        # and shows them as text, never as html


class Catalogs(unittest.TestCase):
    """Every language the page offers answers for the Images tab, in its own words."""

    def catalog(self, lang):
        return json.loads((WEB / "locales" / f"{lang}.json").read_text("utf-8"))

    def test_every_language_has_every_images_string(self):
        en = self.catalog("en")
        keys = sorted(k for k in en if k.startswith("images."))
        self.assertTrue(keys)
        for lang in LANGS:
            cat = self.catalog(lang)
            for key in keys:
                self.assertIn(key, cat, (lang, key))
                self.assertTrue(str(cat[key]).strip(), (lang, key))
                for holder in re.findall(r"\{(\w+)\}", en[key]):
                    self.assertIn("{" + holder + "}", cat[key], (lang, key))

    def test_the_other_languages_say_it_themselves(self):
        en = self.catalog("en")
        speak = ("images.title", "images.browse", "images.generate", "images.model", "images.size", "images.steps",
                 "images.negative", "images.download", "images.noImage", "images.modelServer", "images.hintIdle",
                 "images.browserTitle", "images.browserUp", "images.browserClose", "images.browserFolders",
                 "images.browserEmpty", "images.browserNone", "images.browserNoDrive", "images.backendAuto",
                 "images.translate", "images.translateBtn", "images.translating", "images.translateUsed",
                 "images.translateKept", "images.translateEmpty", "images.translateFail")
        for lang in LANGS[1:]:
            cat = self.catalog(lang)
            for key in speak:
                self.assertNotEqual(cat[key], en[key], (lang, key))
            changed = sum(1 for k in en if k.startswith("images.") and cat[k] != en[k])
            self.assertGreaterEqual(changed, 26, lang)


if __name__ == "__main__":
    unittest.main()
