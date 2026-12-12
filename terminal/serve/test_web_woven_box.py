"""Commit 43: whose picture box is whose, and how much one broken run costs a woven answer.

serve/server.py hands a self-illustrating answer its numbered slots, and serve/web/app.js weaves one node per run into
the bubble (renderWovenAnswer).  The bubble of a woven answer builds its frames with class "msg-auto-image msg-inline-
slot" (wovenNode), which is the same class renderAutoImage's box wears beside a plain bubble.  When renderAutoImage
looked for that box with el.querySelector(".msg-auto-image"), a search walks the whole row in document order and found
the first woven frame inside the bubble instead - and a woven turn has no m.autoImage, so every frame of the stream
deleted one illustration and, because the bubble's shape had already been claimed, nothing rebuilt it: the story simply
stopped mid-answer with no error and no placeholder.  ownAutoImageBox now looks only at the row's own children.

The other half is resilience.  renderWovenAnswer used to stamp bubble.dataset.woven before appending anything, so a
helper that threw part-way through the runs left the remaining chapters never painted.  The nodes are built first, the
shape is claimed only once the last one is in place, and one bad run costs that run alone (wovenWords / wovenPicture
each catch, say so, and try again on the next frame).

    python -m unittest serve.test_web_woven_box -v
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.test_web_auto_image import AUTO, RENDER, app_js, plain_block       # noqa: E402
from serve.test_web_inline_pictures import WEAVE_END, WEAVE_START, _run       # noqa: E402

NODE = shutil.which("node")
HEX = "0123456789abcdef" * 2
STORED = "/v1/images/files/" + HEX + ".png"

# a DOM small enough to read, but with the two things this bug turns on: querySelector walks document order into the
# bubble, and emptying an element's text throws its children out
PRELUDE = """
%FMT%
globalThis.location = {origin: "http://127.0.0.1:8002"};
const made = [];
const classes = (el) => String(el.className || "").split(/\\s+/).filter(Boolean);
function node(tag) {
  const el = {tag, children: [], parent: null, dataset: {}, className: "", innerHTML: "", alt: "", src: "",
              download: "", href: "", onclick: null, hidden: false,
              classList: {
                contains: (c) => classes(el).includes(String(c)),
                add: (c) => { const list = classes(el); if (!list.includes(String(c))) list.push(String(c));
                              el.className = list.join(" "); },
                remove: (c) => { el.className = classes(el).filter((x) => x !== String(c)).join(" "); },
              },
              detach(child) { const at = el.children.indexOf(child); if (at >= 0) el.children.splice(at, 1);
                              child.parent = null; },
              appendChild(child) { if (child.parent) child.parent.detach(child);
                                   child.parent = el; el.children.push(child); return child; },
              insertBefore(child, ref) {
                if (child.parent) child.parent.detach(child);
                const at = ref ? el.children.indexOf(ref) : el.children.length;
                if (at < 0) throw new Error("insertBefore: the reference node is not a child of this node");
                child.parent = el; el.children.splice(at, 0, child); return child; },
              remove() { if (el.parent) el.parent.detach(el); },
              get nextSibling() {
                if (!el.parent) return null;
                const at = el.parent.children.indexOf(el);
                return el.parent.children[at + 1] || null;
              },
              get firstChild() { return el.children[0] || null; },
              querySelector(sel) {
                const want = String(sel).replace(/^\\./, "");
                for (const child of el.children) {
                  if (classes(child).includes(want)) return child;
                  const lower = child.querySelector(want);
                  if (lower) return lower;
                }
                return null;
              },
              querySelectorAll(sel) {
                const want = String(sel).replace(/^\\./, "");
                const hits = [];
                for (const child of el.children) {
                  if (classes(child).includes(want)) hits.push(child);
                  hits.push(...child.querySelectorAll(want));
                }
                return hits;
              }};
  let words = "";
  // like the real DOM, writing an element's text replaces everything inside it - which is how a frame gets rewritten,
  // and how a frame that threw ends up saying one plain line instead of half a picture
  Object.defineProperty(el, "textContent", {get: () => words,
                                            set: (v) => { words = String(v); el.children.length = 0; }});
  made.push(el);
  return el;
}
globalThis.document = {createElement: node, body: node("body")};
const tr = (key, fallback, vars) => {
  if (vars && (vars.p === "BOOM" || vars.n === "BOOM")) throw new Error("the catalog threw for " + key);
  let out = typeof fallback === "string" ? fallback : key;
  if (vars) out = out.replace("{n}", vars.n != null ? vars.n : "{n}")
                     .replace("{p}", vars.p != null ? vars.p : "{p}")
                     .replace("{s}", vars.s != null ? vars.s : "{s}");
  return out;
};
const imgEl = (tag, cls, text) => { const el = node(tag); el.className = cls || ""; el.textContent = text || ""; return el; };
const imgZoom = () => {};
const toasts = [];
const toast = (kind, title, body) => toasts.push([kind, title, body]);
const answerMarkdown = (t) => {
  if (String(t).indexOf("BOOM") >= 0) throw new Error("markdown refused this run");
  return "<p>" + String(t).replace(/[&<>"]/g, "") + "</p>";
};
const settings = {math: false};
globalThis.StrataMath = {hydrate() {}, markdown(t) {
  if (String(t).indexOf("BOOM") >= 0) throw new Error("math refused this run");
  return "<p>" + t + "</p>";
}};
// find the img (or link) a box built, however deep the tools row nested it
const deep = (box, tag) => {
  for (const child of (box && box.children) || []) {
    if (child.tag === tag) return child;
    const lower = deep(child, tag);
    if (lower) return lower;
  }
  return null;
};
// a message row as updateAssistant builds it: the thinking block, the bubble, then the tools row
function row(cls) {
  const el = node("div");
  el.className = cls || "msg msg--assistant";
  const det = node("details");
  det.className = "think";
  const bubble = node("div");
  bubble.className = "st-bubble";
  const tail = node("div");
  tail.className = "msg-tools-row";
  el.appendChild(det);
  el.appendChild(bubble);
  el.appendChild(tail);
  return {el, bubble, tail};
}
"""

RUN = PRELUDE + """
%BLOCK%
// ---- a four chapter answer whose four illustrations arrive one after another, as the stream brings them
const woven = (() => {
  const {el, bubble} = row();
  const m = {role: "assistant", text: "", reasoning: "", tools: []};
  const frames = [], side = [], boxes = [];
  const paint = (words, slot, img) => {
    if (words) addAnswerWords(m, words);
    if (slot) onInlineSlot(m, slot);
    if (img) onAutoImage(m, img);
    renderWovenAnswer(bubble, m);
    renderAutoImage(el, m);
    frames.push(bubble.querySelectorAll(".msg-inline-slot").length);
    side.push(el.children.filter((c) => c.classList.contains("msg-auto-image")).length);
    boxes.push(el.querySelectorAll(".msg-auto-image").length);
    return frames[frames.length - 1] === (m.segments || []).filter((s) => s.kind === "pic").length;
  };
  const keeps = [paint("Chapter one. ", null, null),
                 paint(null, {slot: 0, prompt: "a brass lamp"}, null),
                 paint(" Chapter two. ", null, null),
                 paint(null, {slot: 1, prompt: "a stone bridge"}, null),
                 paint(" Chapter three. ", null, null),
                 paint(null, {slot: 2, prompt: "the guardian gate"}, null),
                 paint(" Chapter four.", null, null),
                 paint(null, {slot: 3, prompt: "the garden wall"}, null),
                 paint(null, null, {slot: 0, draw: true, url: "%STORED%", prompt: "a brass lamp", seed: 7}),
                 paint(null, null, {slot: 1, draw: true, url: "%STORED%", prompt: "a stone bridge", seed: 8}),
                 paint(null, null, {slot: 2, draw: true, url: "%STORED%", prompt: "the guardian gate", seed: 9}),
                 paint(null, null, {slot: 3, draw: true, url: "%STORED%", prompt: "the garden wall", seed: 10})];
  const words = (c) => c.innerHTML || c.textContent;
  return {
    keeps,
    frames,
    side,
    boxes,
    shape: bubble.dataset.woven,
    order: bubble.children.map((c) => (c.dataset.imgSlot != null ? "p" + c.dataset.imgSlot : "t")),
    chapters: bubble.children.filter((c) => c.className === "msg-seg").map(words),
    drawn: bubble.children.filter((c) => c.dataset.imgSlot != null).map((c) => {
      const im = deep(c, "img");
      return [c.dataset.key !== "", im ? im.src : "", im ? im.alt : "", c.querySelectorAll(".auto-caption").length];
    }),
    wovenSide: ownAutoImageBox(el),
    toasts,
  };
})();

// ---- a plain one-picture turn: the box belongs to the row, right after the bubble, and only ever one of it
const plain = (() => {
  const {el, bubble} = row();
  const m = {role: "assistant", text: "", reasoning: "", tools: []};
  addAnswerWords(m, "Only words, nothing woven.");
  onAutoImage(m, {draw: true, url: "%STORED%", prompt: "a plain picture", seed: 3});
  renderAutoImage(el, m);
  const box = ownAutoImageBox(el);
  const first = [el.children.indexOf(box), box === el.querySelector(".msg-auto-image"),
                 bubble.querySelectorAll(".msg-auto-image").length, box.dataset.key !== "",
                 deep(box, "img").src, box.children.length];
  renderAutoImage(el, m);                     // the next frame of the same turn must not build a second box
  const again = [el.querySelectorAll(".msg-auto-image").length, el.children.indexOf(ownAutoImageBox(el)),
                 ownAutoImageBox(el) === box];
  return {first, again, classes: el.children.map((c) => c.className)};
})();

// ---- something outside this function took a frame away: the next frame rebuilds the story whole, in order
const theft = (() => {
  const {el, bubble} = row();
  const m = {role: "assistant", text: "", reasoning: "", tools: []};
  addAnswerWords(m, "Chapter one. ");
  onInlineSlot(m, {slot: 0, prompt: "a lamp"});
  addAnswerWords(m, "Chapter two.");
  renderWovenAnswer(bubble, m);
  const before = bubble.children.length;
  bubble.children[1].remove();               // as a rewrite from elsewhere in the page would
  renderWovenAnswer(bubble, m);
  renderAutoImage(el, m);
  return [before, bubble.children.length, bubble.children.map((c) => (c.dataset.imgSlot != null ? "p" : "t")),
          bubble.dataset.woven];
})();

// ---- one illustration whose own helper threw: that frame loses its picture, the chapters around it do not
const captionBoom = (() => {
  const {el, bubble} = row();
  const m = {role: "assistant", text: "", reasoning: "", tools: []};
  addAnswerWords(m, "Chapter one. ");
  onInlineSlot(m, {slot: 0, prompt: "BOOM"});
  addAnswerWords(m, " Chapter two.");
  renderWovenAnswer(bubble, m);
  renderAutoImage(el, m);
  const frame = bubble.children[1];
  const opened = [bubble.children.length, frame.dataset.key !== ""];
  // the picture arrives for that slot, and the words describing it are the ones that throw
  onAutoImage(m, {slot: 0, draw: true, url: "%STORED%", prompt: "BOOM", seed: 4});
  renderWovenAnswer(bubble, m);
  renderAutoImage(el, m);
  const broke = [bubble.children.length, frame.dataset.key, frame.textContent,
                 bubble.children[0].innerHTML, bubble.children[2].innerHTML,
                 bubble.querySelectorAll(".msg-inline-slot").length, deep(frame, "img") === null];
  // the same slot, with words the catalog can handle: the frame kept no key, so it is built again
  onAutoImage(m, {slot: 0, draw: true, url: "%STORED%", prompt: "a lighthouse", seed: 5});
  renderWovenAnswer(bubble, m);
  const healed = [bubble.children.length, bubble.children[1] === frame, frame.dataset.key !== "",
                  deep(frame, "img") ? deep(frame, "img").src : "", frame.className,
                  frame.querySelectorAll(".auto-caption").length];
  return {opened, broke, healed, toasts: toasts.slice()};
})();

// ---- one text run whose markdown threw: the run prints plainly, its neighbours keep their markup
const wordsBoom = (() => {
  const bubble = node("div");
  const m = {segments: [{kind: "text", text: "safe"}, {kind: "text", text: "BOOM"}, {kind: "text", text: "also safe"}]};
  renderWovenAnswer(bubble, m);
  const broke = [bubble.children.length, bubble.children[0].innerHTML, bubble.children[1].innerHTML,
                 bubble.children[1].textContent, bubble.children[1].dataset.md, bubble.children[2].innerHTML,
                 bubble.dataset.woven];
  m.segments[1].text = "fixed";
  renderWovenAnswer(bubble, m);
  return {broke, fixed: [bubble.children[1].innerHTML, bubble.children[1].dataset.md]};
})();

// ---- reached from another machine: the server's url carries that host, the page's whitelist still says yes
const lan = (() => {
  globalThis.location = {origin: "http://192.0.2.20:8002"};
  const mine = "http://192.0.2.20:8002" + "%STORED%";
  const foreign = "http://elsewhere.example" + "%STORED%";
  const bubble = node("div");
  renderWovenAnswer(bubble, {segments: [{kind: "pic", slot: 0, state: "picture", prompt: "a lamp", src: mine,
                                         seed: 1, error: ""},
                                        {kind: "pic", slot: 1, state: "picture", prompt: "a gull", src: foreign,
                                         seed: 2, error: ""}]});
  return {same: imgSrc(mine), other: imgSrc(foreign),
          frames: bubble.querySelectorAll(".msg-inline-slot").length,
          srcs: bubble.children.map((c) => (deep(c, "img") || {src: ""}).src)};
})();

console.log(JSON.stringify({woven, plain, theft, captionBoom, wordsBoom, lan}));
"""


def _run_all() -> object:
    text = app_js()
    block = (plain_block() + "\n" + text[text.index(AUTO):text.index(RENDER, text.index(AUTO))]
             + "\n" + text[text.index(WEAVE_START):text.index(WEAVE_END, text.index(WEAVE_START))])
    return _run(RUN.replace("%STORED%", STORED), block)


class TheWovenRow(unittest.TestCase):
    """node runs the page's own renderer; nothing here touches a server or a browser."""

    @classmethod
    def setUpClass(cls):
        if not NODE:
            raise unittest.SkipTest("node is needed to run the page's own code")
        cls.out = _run_all()

    def test_a_woven_stream_never_loses_a_frame_it_opened(self):
        self.assertEqual(self.out["woven"]["keeps"], [True] * 12)
        self.assertEqual(self.out["woven"]["frames"], [0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 4])
        self.assertEqual(self.out["woven"]["boxes"], self.out["woven"]["frames"])   # none of them is the side box

    def test_a_woven_answer_never_gets_a_box_beside_the_bubble(self):
        self.assertEqual(self.out["woven"]["side"], [0] * 12)
        self.assertIsNone(self.out["woven"]["wovenSide"])
        self.assertEqual(self.out["woven"]["toasts"], [])

    def test_all_four_chapters_and_all_four_frames_are_still_in_the_bubble(self):
        self.assertEqual(self.out["woven"]["order"], ["t", "p0", "t", "p1", "t", "p2", "t", "p3"])
        for chapter in ("Chapter one.", "Chapter two.", "Chapter three.", "Chapter four."):
            self.assertTrue(any(chapter in html for html in self.out["woven"]["chapters"]),
                            self.out["woven"]["chapters"])
        self.assertEqual(len(self.out["woven"]["chapters"]), 4)

    def test_every_frame_that_filled_carries_its_picture_and_its_prompt(self):
        self.assertEqual(self.out["woven"]["drawn"],
                         [[True, STORED, "a brass lamp", 1], [True, STORED, "a stone bridge", 1],
                          [True, STORED, "the guardian gate", 1], [True, STORED, "the garden wall", 1]])
        self.assertEqual(self.out["woven"]["shape"], "t,p0,t,p1,t,p2,t,p3")


class TheSideBox(unittest.TestCase):
    """The box a plain turn owns: a direct child of the row, beside the bubble, exactly one."""

    @classmethod
    def setUpClass(cls):
        if not NODE:
            raise unittest.SkipTest("node is needed to run the page's own code")
        cls.out = _run_all()

    def test_the_box_sits_between_the_bubble_and_the_tools_row(self):
        (index, is_first, inside, keyed, src, parts) = self.out["plain"]["first"]
        self.assertEqual(index, 2)                             # between the bubble and the tools row, never inside it
        self.assertTrue(is_first)
        self.assertEqual(inside, 0)                            # nothing of it inside the answer
        self.assertTrue(keyed)
        self.assertEqual(src, STORED)
        self.assertEqual(parts, 3)                             # the png, its tools row, the prompt it was drawn with

    def test_repainting_the_same_turn_never_builds_a_second_box(self):
        self.assertEqual(self.out["plain"]["again"], [1, 2, True])   # the same one box, in the same place


class TheWovenAnswerHolds(unittest.TestCase):
    """One bad run, or one stolen node, costs that run alone - not the rest of the story."""

    @classmethod
    def setUpClass(cls):
        if not NODE:
            raise unittest.SkipTest("node is needed to run the page's own code")
        cls.out = _run_all()

    def test_a_stolen_frame_is_rebuilt_whole_in_order(self):
        before, after, order, shape = self.out["theft"]
        self.assertEqual([before, after], [3, 3])
        self.assertEqual(order, ["t", "p", "t"])
        self.assertEqual(shape, "t,p0,t")

    def test_a_frame_whose_caption_threw_keeps_the_chapters_and_rebuilds_itself(self):
        self.assertEqual(self.out["captionBoom"]["opened"], [3, True])   # the frame itself opened cleanly
        (nodes, key, words, first, last, frames, no_img) = self.out["captionBoom"]["broke"]
        self.assertEqual([nodes, frames, no_img], [3, 1, True])           # this one frame has no picture
        self.assertEqual(key, "")                              # no key left: the next frame tries this one again
        self.assertEqual(words, "BOOM")                        # it still says what it was going to draw
        self.assertIn("Chapter one.", first)
        self.assertIn("Chapter two.", last)
        (rebuilt, same_node, keyed, src, cls_name, captions) = self.out["captionBoom"]["healed"]
        self.assertEqual([rebuilt, same_node, keyed, captions], [3, True, True, 1])
        self.assertEqual(src, STORED)
        self.assertEqual(cls_name, "msg-auto-image msg-inline-slot")
        self.assertEqual(self.out["captionBoom"]["toasts"], [])

    def test_a_text_run_whose_markdown_threw_prints_plainly_and_fixes_itself(self):
        (nodes, first_html, boom_html, boom_words, boom_md, last_html, shape) = self.out["wordsBoom"]["broke"]
        self.assertEqual([nodes, shape], [3, "t,t,t"])
        self.assertIn("safe", first_html)
        self.assertIn("also safe", last_html)
        self.assertEqual([boom_html, boom_words, boom_md], ["", "BOOM", ""])
        self.assertEqual(self.out["wordsBoom"]["fixed"], ["<p>fixed</p>", "fixed"])


class TheLanOrigin(unittest.TestCase):
    """Reached over the LAN, the server's own url is still this origin; somebody else's is not."""

    @classmethod
    def setUpClass(cls):
        if not NODE:
            raise unittest.SkipTest("node is needed to run the page's own code")
        cls.out = _run_all()

    def test_an_absolute_url_for_this_server_is_drawn_and_a_foreign_one_is_not(self):
        self.assertEqual(self.out["lan"]["same"], STORED)
        self.assertEqual(self.out["lan"]["other"], "")
        self.assertEqual(self.out["lan"]["frames"], 2)         # a refused url keeps its frame, it does not delete it
        self.assertEqual(self.out["lan"]["srcs"], [STORED, ""])



class TheSourceGuards(unittest.TestCase):
    """The three things the fix must keep saying, read straight out of serve/web/app.js."""

    def test_the_row_never_reaches_into_the_story_for_its_box(self):
        text = app_js()
        auto = text[text.index(AUTO):text.index(RENDER, text.index(AUTO))]
        self.assertIn("function ownAutoImageBox(el) {", auto)
        self.assertNotIn('el.querySelector(".msg-auto-image")', auto)
        self.assertIn('el.querySelector(".st-bubble")', auto)
        self.assertIn('el.insertBefore(box, bubble ? bubble.nextSibling : null);', auto)

    def test_the_shape_is_claimed_only_after_the_last_run_is_in_place(self):
        text = app_js()
        weave = text[text.index(WEAVE_START):text.index(WEAVE_END, text.index(WEAVE_START))]
        self.assertLess(weave.index("nodes.forEach((n) => bubble.appendChild(n));"),
                        weave.index("bubble.dataset.woven = shape;"))
        self.assertNotIn("bubble.dataset.woven = shape;\n    return;", weave.replace("  ", ""))

    def test_both_run_builders_guard_against_a_helper_that_threw(self):
        weave = (lambda t: t[t.index(WEAVE_START):t.index(WEAVE_END, t.index(WEAVE_START))])(app_js())
        for head in ("function wovenWords(", "function wovenPicture("):
            body = weave[weave.index(head):weave.index("\nfunction ", weave.index(head) + 1)]
            self.assertIn("try {", body, head)
            self.assertIn("} catch (err) {", body, head)
            self.assertIn("console.warn", body, head)
        self.assertRegex(weave, r"node\.dataset\.md = seg\.text;")
        self.assertEqual(len(re.findall(r"^\s*node\.innerHTML = ", weave, re.M)), 1)


if __name__ == "__main__":
    unittest.main()
