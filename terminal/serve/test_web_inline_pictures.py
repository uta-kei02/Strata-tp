"""Commit 40: the page's side of a self-illustrating answer - the woven runs, and where its pictures may appear.

serve/server.py InlinePictureTurn takes the [[IMAGE: ...]] lines out of a long answer, numbers the places they stood
and draws one picture per place behind the answer as it comes.  What serve/web does with that is its own decision, so
node runs it out of app.js here the way serve/test_web_auto_image.py runs the plain helpers: the answer is kept as an
ordered list of text runs and picture frames, a frame opens the moment "strata_image_slot" arrives, the picture itself
replaces that frame when its own frame arrives, and a frame that never filled is taken away when the stream ends.  The
rest is read out of the markup and the catalogs: the ceiling box next to the switch (1/2/4/6/8, four by default, only
while the switch is on), the request that carries "max_images", the woven renderer that never rebuilds a picture the
card has already drawn, the runs riding through serve/web/history.js into the browser's own store so a reload puts
every picture back in the middle of the sentence it was drawn for, and every language saying the three new lines in
its own words.

    python -m unittest serve.test_web_inline_pictures -v
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import web_i18n                                             # noqa: E402
from serve.test_web_auto_image import (HEX, PLAIN_END, PLAIN_START, WEB, STORED, app_js,  # noqa: E402
                                       plain_block)

NODE = shutil.which("node")
LANGS = ("en", "de", "es", "fr", "he", "ja", "ko", "pt", "ru", "zh")
REV_B = "b0123456789abcdef0123456789abcde"                 # a re-draw, named like images.py store() names one
REV_C = "c0123456789abcdef0123456789abcde"
SPEAK = ("chat.autoImageMax", "chat.autoImageMaxTitle", "chat.inlineDrawing",
       "images.progressive", "images.progressiveTitle", "chat.inlineRevisions")
WEAVE_START = "// ------------------------------------------------------------------ an answer with its illustrations woven in"
WEAVE_END = "\n// Follow the answer while"

# the plain helpers, plus a story told in three runs: words, a place that wants a picture, more words
NODE_RUN = """
%FMT%
globalThis.location = {origin: "http://127.0.0.1:8002"};
%BLOCK%
const runs = [];
const seg = [];
inlineWords(seg, "Chapter one. ");
inlineWords(seg, "The lamp was lit.");
const opened = [inlineOpen(seg, 0, "a brass lamp, old glass"), inlineOpen(seg, 0, "the same lamp again"),
                inlineOpen(seg, 1, "dawn over the water")];
inlineWords(seg, " Chapter two.");
const kindsOpen = seg.map((s) => (s.kind === "text" ? "t" : "p" + s.slot + ":" + s.state));
const filled = [inlinePlace(seg, {slot: 0, draw: true, url: "/v1/images/files/" + A + ".png",
                                  prompt: "a brass lamp, old glass", seed: 7}),
                inlinePlace(seg, {slot: 9, draw: true, url: "/x.png"}),
                inlinePlace(seg, {slot: 1, draw: false, error: "the card was busy"})];
const refused = [inlinePlace([], {slot: 0, draw: true, url: "/x.png"})];
const kept = inlineForgetWaiting(seg.map((s) => ({...s})));
runs.push({
  ceiling: [inlineMaxChoice(1), inlineMaxChoice(2), inlineMaxChoice(4), inlineMaxChoice(6), inlineMaxChoice(8),
            inlineMaxChoice("4"), inlineMaxChoice(0), inlineMaxChoice(8.5), inlineMaxChoice("x"),
            inlineMaxChoice(null), inlineMaxChoice(40)],
  opened,
  kindsOpen,
  kinds: seg.map((s) => (s.kind === "text" ? "t" : "p" + s.slot + ":" + s.state)),
  filled,
  refused,
  states: seg.filter((s) => s.kind === "pic").map((s) => [s.state, s.src, s.error, s.seed]),
  text: inlineText(seg),
  kept: kept.map((s) => (s.kind === "text" ? "t" : "p" + s.slot)),
});
// a slot the server promised and then took back ("none") leaves no hole in the middle of the story
const withdrawn = [];
inlineWords(withdrawn, "before ");
inlineOpen(withdrawn, 3, "a gull");
inlineWords(withdrawn, "after");
inlinePlace(withdrawn, {slot: 3, draw: false, reason: "not asked"});
runs.push({kinds: withdrawn.map((s) => (s.kind === "text" ? "t" : "p" + s.slot)), text: inlineText(withdrawn)});
// a stream that ended while a frame was still waiting: the story closes as if the picture had never been promised,
// and the words on both sides of it stay joined
const unfinished = [];
inlineWords(unfinished, "Chapter one. ");
inlineOpen(unfinished, 0, "a lamp");
inlineWords(unfinished, "Chapter two.");
inlineForgetWaiting(unfinished);
runs.push({kinds: unfinished.map((s) => (s.kind === "text" ? "t" : "p" + s.slot)), text: inlineText(unfinished)});
// a re-draw of a chapter the page already shows: the picture that shipped stays, the pass joins its history,
// and a pass the story never opened - or the same pass twice - changes nothing at all
const REV_B = "b0123456789abcdef0123456789abcde", REV_C = "c0123456789abcdef0123456789abcde";
const revising = [];
inlineWords(revising, "Chapter one. ");
inlineOpen(revising, 0, "a lamp at dusk");
inlineWords(revising, " Chapter two.");
inlinePlace(revising, {slot: 0, draw: true, url: "/v1/images/files/" + A + ".png", seed: 7});
const revAdds = [inlineRevise(revising, {slot: 0, draw: true, revision: "rev2", url: "/v1/images/files/" + REV_B
                                          + ".png", prompt: "a lamp at dusk", seed: 7}),
                 inlineRevise(revising, {slot: 0, draw: true, revision_label: "rev2",
                                          url: "/v1/images/files/" + REV_C + ".png"}),
                 inlineRevise(revising, {slot: 0, draw: true, revision_label: "final",
                                          url: "/v1/images/files/" + REV_C + ".png"}),
                 inlineRevise(revising, {slot: 5, draw: true, revision_label: "rev9",
                                          url: "/v1/images/files/" + A + ".png"}),
                 inlineRevise([], {slot: 0, draw: true, revision_label: "rev3",
                                   url: "/v1/images/files/" + A + ".png"}),
                 inlineRevise(revising, {slot: 0, draw: false, revision_label: "rev4",
                                         error: "the card was busy"}),
                 inlineRevise(revising, null)];
runs.push({
  revAdds,
  shipped: [revising[1].state, revising[1].src],
  passes: (revising[1].revisions || []).map((r) => [r.label, r.state, r.src, r.error]),
  kinds: revising.map((s) => (s.kind === "text" ? "t" : "p" + s.slot)),
  text: inlineText(revising),
  untouched: [revising[0].text, revising[2].text],
});
console.log(JSON.stringify(runs));
"""

# the woven renderer, with the four things it reads from the rest of the page stood in for
WOVEN_RUN = """
%FMT%
const made = [];
function node(tag) {
  const el = {tag, children: [], dataset: {}, className: "", innerHTML: "", alt: "", src: "",
              download: "", href: "", onclick: null, classList: {add() {}, remove() {}},
              appendChild(child) { this.children.push(child); return child; }};
  let words = "";
  // like the real page, emptying an element's text throws its children out - which is how a frame gets rewritten
  Object.defineProperty(el, "textContent", {get: () => words,
                                            set: (v) => { words = String(v); if (!words) el.children.length = 0; }});
  made.push(el);
  return el;
}
globalThis.document = {createElement: node, body: node("body")};
const tr = (key, fallback, vars) => (typeof fallback === "string" ? fallback.replace("{n}", vars ? vars.n : "") : key);
const imgEl = (tag, cls, text) => { const el = node(tag); el.className = cls || ""; el.textContent = text || ""; return el; };
const imgZoom = () => {};
const imgSrc = (s) => (/^\\/v1\\/images\\/files\\/[A-Za-z0-9-]+\\.png$/.test(String(s)) ? String(s) : "");
const answerMarkdown = (t) => "<p>" + String(t).replace(/[&<>"]/g, "") + "</p>";
const settings = {math: false};
globalThis.StrataMath = {hydrate() {}};
// the download link lives inside the tools row, exactly as the box beside a plain bubble always built it
const deep = (box, tag) => {
  for (const child of (box && box.children) || []) {
    if (child.tag === tag) return child;
    const lower = deep(child, tag);
    if (lower) return lower;
  }
  return null;
};
%BLOCK%
const m = {text: "Chapter one.", segments: [{kind: "text", text: "Chapter one."},
                                            {kind: "pic", slot: 0, state: "queued", prompt: "a lighthouse",
                                             src: "", seed: null, error: ""},
                                            {kind: "text", text: "Chapter two."}]};
const bubble = node("div");
renderWovenAnswer(bubble, m);
const first = bubble.children.map((c) => c);
const htmlAfterOpen = made.reduce((n, el) => n + (el.innerHTML ? 1 : 0), 0);
const waiting = [first[1].children.length, first[1].children.map((c) => c.textContent).join("|")];
// the picture arrives: only its own frame changes, the words and the other frame stay where they are
m.segments[1] = {...m.segments[1], state: "picture", src: "/v1/images/files/0123456789abcdef0123456789abcdef.png",
                 seed: 7};
renderWovenAnswer(bubble, m);
const picture = bubble.children[1];
const wordsUntouched = bubble.children[0] === first[0] && bubble.children[2] === first[2];
// one more word in the last run: the drawn picture is still the very same node, so its png never reloads
m.segments[2].text += " And the sea.";
renderWovenAnswer(bubble, m);
const stillSame = bubble.children[1] === picture && bubble.children.length === 3;
// an url that is not ours: the whitelist says no, and no picture of it is put on the page
const evil = node("div");
renderWovenAnswer(evil, {segments: [{kind: "pic", slot: 0, state: "picture", prompt: "x",
                                     src: "javascript:alert(1)", seed: null, error: ""}]});
// a run that grew gets its own markdown again, a frame that failed says the server's reason
const grew = node("div");
const m2 = {segments: [{kind: "text", text: "a"}, {kind: "pic", slot: 0, state: "error", prompt: "", src: "",
                        seed: null, error: "the card was busy"}]};
renderWovenAnswer(grew, m2);
m2.segments[0].text = "ab";
renderWovenAnswer(grew, m2);
// the server sends a newer pass for a chapter already on the page: the frame is still the very same node, the
// shipped png is still the first thing it shows, and each pass lands under it - whitelist included
const reads = (box) => ({
  tags: box.children.filter((c) => c.className === "img-revision")
        .map((c) => c.children[0].textContent),
  pics: box.children.filter((c) => c.className === "img-revision")
        .map((c) => (c.children[1].tag === "img" ? c.children[1].src : c.children[1].textContent)),
  labels: box.children.filter((c) => c.className === "img-revision-label").length,
  first: [box.children[0].tag, box.children[0].src],
});
m.segments[1].revisions = [{label: "rev2", state: "picture", src: "/v1/images/files/" + "b".repeat(32) + ".png",
                            prompt: "a lamp at dusk", error: ""}];
renderWovenAnswer(bubble, m);
const frame = bubble.children[1];
const onePass = reads(frame);
// the next chapter is redrawn too: the pass already shown keeps its place and only the new row is added
m.segments[1].revisions = m.segments[1].revisions.concat([
  {label: "final", state: "picture", src: "/v1/images/files/" + "c".repeat(32) + ".png", prompt: "", error: ""},
  {label: "rev3", state: "error", src: "javascript:alert(1)", prompt: "", error: "the card was busy"}]);
renderWovenAnswer(bubble, m);
const threePass = reads(bubble.children[1]);
// the same passes again: the key did not move, so the frame is not even opened a second time
const stableKey = frame.dataset.key;
const stableKids = frame.children.length;
renderWovenAnswer(bubble, m);
const sameTwice = frame.dataset.key === stableKey && frame.children.length === stableKids &&
                  bubble.children[1] === frame;
console.log(JSON.stringify({
  shape: bubble.dataset.woven,
  classes: bubble.children.map((c) => c.className),
  slots: bubble.children.map((c) => c.dataset.imgSlot || ""),
  queuedFrames: waiting[0],
  queuedWords: waiting[1],
  htmlAfterOpen,
  wordsUntouched,
  stillSame,
  img: (() => { const im = deep(picture, "img"); return [im.src, im.alt]; })(),
  download: (() => { const a = deep(picture, "a"); return [a.href, a.download]; })(),
  evilSrc: (() => { const im = deep(evil.children[0], "img"); return im.src; })(),
  errorWords: grew.children[1].children[0].textContent,
  regrew: grew.children[0].innerHTML,
  frameSame: frame === picture,
  topNodes: bubble.children.length,
  onePass,
  threePass,
  sameTwice,
  wordsStill: bubble.children[0] === first[0] && bubble.children[2] === first[2],
}));
"""


def _run(script: str, block: str) -> object:
    line = re.search(r"^const fmt = .*$", app_js(), re.M)
    assert line, "app.js lost its fmt helper"
    done = subprocess.run([NODE, "-e", script.replace("%FMT%", line.group(0)).replace("%BLOCK%", block)],
                          capture_output=True, text=True, encoding="utf-8", timeout=60, check=True)
    return json.loads(done.stdout)


# the browser's own store: what survives a reload of a chat whose answer had illustrations woven into it
HISTORY_RUN = """
const H = require("%HIST%");
const story = {role: "assistant", text: "Chapter one. Chapter two.",
               segments: [{kind: "text", text: "Chapter one. "},
                          {kind: "pic", slot: 0, state: "picture", src: "%STORED%", prompt: "a lamp",
                           seed: 7, error: "", revisions: [{label: "rev2", state: "picture", src: "%REV%",
                                                            prompt: "a lamp", seed: 7, error: ""}]},
                          {kind: "text", text: "Chapter two."}]};
const back = JSON.parse(JSON.stringify(H.cleanMessages([story])));
console.log(JSON.stringify({
  kinds: back[0].segments.map((s) => (s.kind === "text" ? "t" : "p" + s.slot + ":" + s.state)),
  src: back[0].segments[1].src,
  place: back[0].segments[1].slot,
  passes: (back[0].segments[1].revisions || []).map((r) => [r.label, r.src]),
  text: back[0].text,
}));
"""


def _history_run() -> object:
    script = (HISTORY_RUN.replace("%HIST%", str(WEB / "history.js")).replace("%STORED%", STORED)
                .replace("%REV%", f"/v1/images/files/{REV_B}.png"))
    done = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", timeout=60,
                          check=True)
    return json.loads(done.stdout)


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class TheRuns(unittest.TestCase):
    """The story is kept as runs of words and frames, in node, with no server and no DOM."""

    @classmethod
    def setUpClass(cls):
        hex_name = 'const A = "0123456789abcdef0123456789abcdef";\n'   # the 32 hex digits images.py store() names with
        cls.out = _run(NODE_RUN, hex_name + plain_block())

    def test_the_ceiling_is_the_pages_own_clamp_of_the_servers_one(self):
        (one, two, four, six, eight, text, zero, half, junk, nothing, big) = self.out[0]["ceiling"]
        self.assertEqual([one, two, four, six, eight, text], [1, 2, 4, 6, 8, 4])
        self.assertEqual([zero, half, junk, nothing, big], [1, 1, 1, 1, 8])   # junk means one, as it did before

    def test_the_story_is_words_then_a_frame_then_more_words(self):
        self.assertEqual(self.out[0]["kindsOpen"], ["t", "p0:queued", "p1:queued", "t"])
        self.assertEqual(self.out[0]["opened"], [True, False, True])          # one slot number, one frame

    def test_a_picture_lands_in_its_own_frame_and_a_failure_keeps_the_servers_words(self):
        self.assertEqual(self.out[0]["filled"][:2], [True, False])            # slot 9 was never opened
        self.assertEqual(self.out[0]["refused"], [False])                     # a frame in no story at all
        self.assertEqual(self.out[0]["kinds"], ["t", "p0:picture", "p1:error", "t"])
        (drawn, failed) = self.out[0]["states"]
        self.assertEqual(drawn[:3], ["picture", STORED, ""])
        self.assertEqual(drawn[3], 7)                                         # the seed the reply carried
        self.assertEqual(failed[:3], ["error", "", "the card was busy"])

    def test_the_words_of_the_runs_are_exactly_the_answer(self):
        self.assertEqual(self.out[0]["text"], "Chapter one. The lamp was lit. Chapter two.")

    def test_a_frame_that_never_filled_leaves_the_story_as_it_was(self):
        self.assertEqual(self.out[0]["kept"], ["t", "p0", "p1", "t"])         # a drawn frame outlives the stream
        self.assertEqual(self.out[1]["kinds"], ["t"])                         # promised, then taken back
        self.assertEqual(self.out[1]["text"], "before after")
        self.assertEqual(self.out[2]["kinds"], ["t"])                         # promised, and never drawn at all
        self.assertEqual(self.out[2]["text"], "Chapter one. Chapter two.")

    def test_a_newer_pass_joins_the_chapter_that_already_shipped(self):
        answers = self.out[3]["revAdds"]
        self.assertEqual(answers, [True, True, True, False, False, True, False])
        # the same label twice is one row, a pass for a slot this story never opened is none, and null is none
        self.assertEqual(self.out[3]["shipped"], ["picture", STORED])       # a re-draw never takes the shipped one
        self.assertEqual(self.out[3]["passes"], [
            ["rev2", "picture", f"/v1/images/files/{REV_B}.png", ""],
            ["final", "picture", f"/v1/images/files/{REV_C}.png", ""],
            ["rev4", "error", "", "the card was busy"]])
        self.assertEqual(self.out[3]["kinds"], ["t", "p0", "t"])            # no chapter of the story moved
        self.assertEqual(self.out[3]["untouched"], ["Chapter one. ", " Chapter two."])


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class TheWovenAnswer(unittest.TestCase):
    """The renderer itself: one node per run, and only the run that changed is ever rewritten."""

    @classmethod
    def setUpClass(cls):
        text = app_js()
        start = text.index(WEAVE_START)
        cls.block = text[start + len(WEAVE_START):text.index(WEAVE_END, start)]
        cls.out = _run(WOVEN_RUN, cls.block)

    def test_the_runs_are_built_once_in_the_order_the_story_asked(self):
        self.assertEqual(self.out["shape"], "t,p0,t")
        self.assertEqual(self.out["classes"], ["msg-seg", "msg-auto-image msg-inline-slot", "msg-seg"])
        self.assertEqual(self.out["slots"], ["", "0", ""])
        self.assertEqual(self.out["queuedFrames"], 1)                         # while it waits a frame holds one line
        self.assertIn("#1", self.out["queuedWords"])                          # ... and says which picture waits

    def test_a_drawn_picture_is_never_rebuilt_by_the_words_around_it(self):
        self.assertTrue(self.out["wordsUntouched"])                           # the frames around it did not move
        self.assertTrue(self.out["stillSame"])                                # and it is still the same node

    def test_the_picture_uses_only_the_whitelisted_png(self):
        (src, alt) = self.out["img"]
        self.assertEqual(src, STORED)
        self.assertEqual(alt, "a lighthouse")
        self.assertEqual(self.out["evilSrc"], "")                             # javascript: never reaches the page

    def test_the_frame_offers_the_same_download_the_box_always_did(self):
        self.assertEqual(self.out["download"], [STORED, "strata-7.png"])

    def test_a_failed_frame_says_why_in_the_servers_own_words(self):
        self.assertEqual(self.out["errorWords"], "the card was busy")

    def test_only_the_run_that_grew_reprints_its_markdown(self):
        self.assertEqual(self.out["htmlAfterOpen"], 2)                        # the two words runs, never the frame
        self.assertEqual(self.out["regrew"], "<p>ab</p>")

    def test_a_newer_pass_is_added_under_the_picture_that_shipped(self):
        self.assertTrue(self.out["frameSame"])                                # the frame is never replaced ...
        self.assertEqual(self.out["shape"], "t,p0,t")                          # ... and no run joins the story ...
        self.assertEqual(self.out["topNodes"], 3)                             # ... so nothing around it moved
        self.assertTrue(self.out["wordsStill"])
        one, three = self.out["onePass"], self.out["threePass"]
        self.assertEqual(one["first"], ["img", STORED])                       # the shipped png stays first
        self.assertEqual(one["tags"], ["rev2"])
        self.assertEqual(three["tags"], ["rev2", "final", "rev3"])            # older passes keep their places
        self.assertEqual([one["labels"], three["labels"]], [1, 1])            # one heading, however many passes
        self.assertEqual(three["pics"], [f"/v1/images/files/{'b' * 32}.png",
                                         f"/v1/images/files/{'c' * 32}.png",
                                         "the card was busy"])                # a pass goes through the whitelist
        self.assertTrue(self.out["sameTwice"])                                # the same passes print nothing new


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class TheRestoredStory(unittest.TestCase):
    """A saved chat keeps its runs, so after a reload every illustration sits where the story asked for it."""

    @classmethod
    def setUpClass(cls):
        cls.out = _history_run()

    def test_the_saved_chat_keeps_the_words_and_the_frames_in_their_places(self):
        self.assertEqual(self.out["kinds"], ["t", "p0:picture", "t"])
        self.assertEqual(self.out["place"], 0)
        self.assertEqual(self.out["text"], "Chapter one. Chapter two.")

    def test_a_reloaded_frame_keeps_the_url_the_whitelist_accepts(self):
        self.assertEqual(self.out["src"], STORED)                             # a name, never a base64 blob
        self.assertEqual(self.out["src"], f"/v1/images/files/{HEX}.png")

    def test_a_reloaded_answer_keeps_the_passes_it_had_shown(self):
        self.assertEqual(self.out["passes"], [["rev2", f"/v1/images/files/{REV_B}.png"]])


class TheMarkup(unittest.TestCase):
    def setUp(self):
        self.html = (WEB / "index.html").read_text(encoding="utf-8")
        self.js = app_js()

    def test_a_box_for_the_ceiling_sits_next_to_the_switch(self):
        for part in ('id="chat-auto-image-max-row"', 'id="chat-auto-image-max"', 'data-i18n="chat.autoImageMax"',
                     'data-i18n-title="chat.autoImageMaxTitle"', '<option value="4" selected>4</option>'):
            self.assertIn(part, self.html)
        row = self.html.index('id="chat-auto-image-max-row"')
        self.assertLess(self.html.index('id="chat-auto-image-row"'), row)     # beside the switch it belongs to ...
        self.assertLess(row, self.html.index('class="st-composer__bar"'))     # ... and nowhere near the send box

    def test_the_box_offers_only_the_choices_the_server_accepts(self):
        select = self.html[self.html.index('id="chat-auto-image-max"'):self.html.index("</select>")]
        self.assertEqual(re.findall(r'<option value="(\d+)"', select), ["1", "2", "4", "6", "8"])
        self.assertRegex(self.html, r'id="chat-auto-image-max-row"[^>]*\shidden')   # off until the switch is on

    def test_the_box_shows_only_while_the_switch_is_on(self):
        self.assertIn('$("chat-auto-image-max-row").hidden = !$("chat-auto-image").checked;', self.js)
        self.assertIn('$("chat-auto-image-max").value = String(inlineMaxChoice(store.get("auto_image_max", 4)));',
                      self.js)                                                # four by default, remembered after

    def test_the_request_carries_the_ceiling_only_for_a_turn_that_asks_for_pictures(self):
        self.assertIn("(autoImage.image_options = autoImage.image_options || {}).max_images = weave;", self.js)
        send = self.js[self.js.index("const autoImage = chatAutoImageBody("):self.js.index('fetch("v1/chat/completions"')]
        self.assertIn('const weave = inlineMaxChoice($("chat-auto-image-max").value);', send)
        self.assertIn("Object.assign(body, autoImage);", send)                # the ceiling rides with the switch
        self.assertIn("if (autoImage.auto_image && weave <= 1) m.autoImage = {drawing: true};", send)
        # a woven answer needs no box beside the bubble: every picture comes into the answer itself

    def test_a_slot_is_read_before_the_words_of_the_same_frame(self):
        loop = self.js[self.js.index('fetch("v1/chat/completions"'):]
        slot = loop.index("if (j.strata_image_slot) onInlineSlot(m, j.strata_image_slot);")
        words = loop.index('const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};')
        self.assertLess(slot, words)
        self.assertLess(loop.index('if (data === "[DONE]") continue;'), slot)

    def test_the_words_go_into_the_answer_and_into_its_runs(self):
        self.assertIn("addAnswerWords(m, d.content);", self.js)
        self.assertNotIn("m.text += d.content;", self.js)                     # one place, never two shapes by hand
        self.assertIn("if (m.segments) inlineForgetWaiting(m.segments);", self.js)
        self.assertLess(self.js.index("if (m.autoImage && m.autoImage.drawing) m.autoImage = null;"),
                        self.js.index("if (m.segments) inlineForgetWaiting(m.segments);"))

    def test_the_woven_bubble_is_rebuilt_only_when_a_run_appears_or_goes(self):
        self.assertIn("} else if (m.segments && m.segments.length && !(m.tools && m.tools.length)) {", self.js)
        self.assertIn("renderWovenAnswer(bubble, m);", self.js)               # a tool reply keeps the box instead
        self.assertIn('if (bubble.dataset.woven !== shape) {', self.js)
        self.assertIn("if (node.dataset.md !== seg.text) wovenWords(node, seg);", self.js)
        self.assertIn("node.dataset.key !== wovenKey(seg)", self.js)
        self.assertLess(self.js.index("function renderChat()"), self.js.index("function renderWovenAnswer"))

    def test_the_only_html_the_woven_answer_builds_is_the_answers_own_markdown(self):
        block = self.js[self.js.index(WEAVE_START):self.js.index(WEAVE_END)]
        html = [line.strip() for line in block.splitlines() if "innerHTML" in line]
        self.assertEqual(html, ['node.innerHTML = answerMarkdown(seg.text);           // the escaper inside '
                                'markdown() owns this text, as it always did'])
        self.assertIn("const src = imgSrc(seg.src);", block)                  # every pixel through the whitelist
        self.assertIn('box.textContent = "";', block)                         # and every word through textContent
        self.assertIn("img.alt = seg.prompt", block)
        self.assertNotIn("<img", block)                                       # no markup built out of a reply

    def test_the_styles_for_the_new_boxes_exist(self):
        css = (WEB / "app.css").read_text(encoding="utf-8")
        for rule in (".img-check--max .st-input{", ".msg-seg+.msg-seg{", ".msg-inline-slot{"):
            self.assertIn(rule, css)
        self.assertIn(".msg-auto-image{", css)                                # the frame keeps the old width cap

    def test_a_switch_for_the_redraw_sits_with_the_other_image_choices(self):
        for part in ('id="img-progressive-row"', 'id="img-progressive-toggle"',
                     'data-i18n="images.progressive"', 'data-i18n-title="images.progressiveTitle"'):
            self.assertIn(part, self.html)
        row = self.html.index('id="img-progressive-row"')
        self.assertLess(self.html.index('id="img-encoder-row"'), row)        # under the encoder switch it belongs
        self.assertRegex(self.html, r'id="img-progressive-row"[^>]*\shidden')   # off until the tab shows it

    def test_the_switch_is_remembered_and_only_an_explicit_on_travels(self):
        self.assertIn('$("img-progressive-toggle").checked = store.get("img_progressive", false) === true;',
                      self.js)                                                # a reload keeps the reader's choice
        self.assertIn('$("img-progressive-toggle").onchange = () => store.set("img_progressive", '
                      '$("img-progressive-toggle").checked);', self.js)
        self.assertIn('progressive_rerender: $("img-progressive-toggle").checked === true});', self.js)
        self.assertIn("if (s.progressive_rerender === true) out.progressive_rerender = true;", self.js)
        self.assertIn('$("img-progressive-row").hidden = !grew;', self.js)   # a plain drawing server shows nothing

    def test_a_revision_never_replaces_the_picture_it_revises(self):
        self.assertIn('if (info && typeof info === "object" && info.revision) {', self.js)
        self.assertIn('if (!(m.tools || []).length && reviseInlinePicture(m, info)) return;', self.js)
        block = self.js[self.js.index(WEAVE_START):self.js.index(WEAVE_END)]
        self.assertIn('box.dataset.revisions = "";', block)                  # an emptied frame prints them again
        self.assertIn('if (!box.dataset.revisions) {', block)
        self.assertIn('(seg.revisions || []).map((r) => [r.label, r.state, r.src, r.error].join(":"))'
                      '.join(",");', block)                              # the passes belong to the frame's key

    def test_the_styles_for_the_revision_rows_exist(self):
        css = (WEB / "app.css").read_text("utf-8")
        for rule in (".img-revision-label{", ".img-revision{", ".img-revision img{", ".img-revision-tag{"):
            self.assertIn(rule, css)


class Catalogs(unittest.TestCase):
    """All ten languages say the ceiling and the waiting frame themselves, and the checker still passes."""

    def catalog(self, lang):
        return json.loads((WEB / "locales" / f"{lang}.json").read_text("utf-8"))

    def test_every_language_has_the_new_strings(self):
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

    def test_the_catalogs_match_the_text_in_the_code(self):
        self.assertEqual(web_i18n.check(), [])

    def test_the_checker_itself_is_happy(self):
        done = subprocess.run([sys.executable, "tools/web_i18n.py"], cwd=str(ROOT), capture_output=True, text=True,
                              encoding="utf-8", timeout=120)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)


if __name__ == "__main__":
    unittest.main()
