#!/usr/bin/env python3
"""Build the GitHub Pages site for this repository out of the Markdown we already keep.

Standard library only: no pip install in the workflow, and nothing here needs a GPU or a network.

What it publishes (and what it deliberately does not):

  * ``README.md``, ``README.ja.md``, ``README_tp_opt.md``, ``README_tp_opt.en.md``
  * every current top level ``docs/*.md`` -- "current" is the same definition the release check and
    the link check already agree on (``tools/doc_pages.py``), so ``docs/history/``,
    ``docs/bench-results/``, ``docs/release-notes-*`` and the per-folder notes under ``app/``,
    ``engine/``, ``terminal/`` and ``tools/`` stay out of the site

Everything else keeps working: a link that points at a Markdown file outside the published set is
rewritten to the GitHub source tree instead of to a page that does not exist, and a relative link to
a file or folder (LICENSE, scripts, a PDF) is rewritten to GitHub as well, so the site never emits a
dangling relative link.

Usage:

    python3 tools/pages_build.py --out _site
    python3 tools/pages_build.py --out /tmp/preview --base-url https://uta-kei02.github.io/Strata-tp

The verification file ``google192d100f8cc22583.html`` is copied byte for byte at the site root and is
left out of ``sitemap.xml`` -- Google wants that file verbatim, not wrapped in a page.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import importlib.util
import os
import posixpath
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = "https://uta-kei02.github.io/Strata-tp"
REPO = "uta-kei02/Strata-tp"
BRANCH = "main"
VERIFY_FILE = "google192d100f8cc22583.html"

# The four covers at the repository root, in the order the navigation shows them.
COVERS = ("README.md", "README.ja.md", "README_tp_opt.md", "README_tp_opt.en.md")

# One line each for the engine design records this fork writes; the rest of the list gets an
# excerpt of the page itself, which is honest enough without anyone having to maintain it.
CURATED = {
    "docs/step0_to_step4_commit_report.md":
        "Commit-by-commit development report for Step 0 through Step 4e, with every Gate A / B / C number read from a run directory.",
    "docs/step1_unified_128m_bank_design.md":
        "Step 1 design: five tiers of memory split onto unified 128 MiB banks, with a named-class evacuation book and a sliding window.",
    "docs/step2_delta_naturalize_design.md":
        "Step 2 design: delta banks (low-rank, masked-channel, bit-plane) and what L2 to L1 naturalization means for the OCuLink swap.",
    "docs/step3_delta_fold_design.md":
        "Step 3 design: folding a difference into the expert on the card, so the steady-state byte count that actually travels goes down.",
    "docs/step4_unified_bank_catalog_design.md":
        "Step 4 design (4a-4f): every expert under one tier_catalog, .bank128 fragments read straight from NVMe, delta shelf as first-class entries, parallel window fill.",
    "docs/step5_dynamic_catalog_staging_design.md":
        "Step 5 design (5a built): a catalog re-read while the engine answers tokens, plus firing-driven L5 (HDD) to L4 (SSD) staging.",
    "docs/step6_idle_quant_and_heterogeneous_routing_design.md":
        "Step 6 design (6a-6c built): a minimal L1/L2/L3 budget, an SSD original read through 128 MiB virtual banks, and an idle window that re-quantises rows into .bank128 crystals.",
    "docs/step7_heterogeneous_distillation_and_naturalization_design.md":
        "Step 7 design (7a-7c built): header-only hints, a bridge the running mother writes for an unknown model or container, and its crystals adopted by the same reload door - no model-specific code.",
}

BLOCK_TAGS = ("details", "summary", "div", "section", "figure", "figcaption", "img", "table", "thead",
              "tbody", "tfoot", "tr", "td", "th", "p", "br", "hr", "center", "a", "b", "i", "strong",
              "em", "span", "code", "pre", "sup", "sub", "kbd", "blockquote", "h1", "h2", "h3")
RAW_BLOCK_RE = re.compile(r"^</?(?:%s)\b" % "|".join(BLOCK_TAGS), re.I)
FENCE_RE = re.compile(r"^\s*(```+|~~~+)\s*([A-Za-z0-9_+.#-]*)\s*$")
HEAD_RE = re.compile(r"^ {0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
HR_RE = re.compile(r"^ {0,3}([-*_])( *\1){2,} *$")
UL_RE = re.compile(r"^(\s*)([-*+])\s+(.*)$")
OL_RE = re.compile(r"^(\s*)(\d+)([.)])\s+(.*)$")
QUOTE_RE = re.compile(r"^ {0,3}>\s?(.*)$")
TBL_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-+:?\s*)+\|?\s*$")
COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
# A link or an image, where the label may itself contain a code span -- `[`docs/x.md`](docs/x.md)`
# is how this repository writes its links, so the label pattern has to allow backticks.
_LABEL = r"(?:[^\[\]]|`[^`]*`)*"
_TITLE = r"(?:\s+\"[^\"]*\")?"
TOKEN_RE = re.compile(r"(`+[^`]+`+)|(!?\[%s\]\(([^)\s]+)%s\))" % (_LABEL, _TITLE), re.S)
LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
ATTR_RE = re.compile(r"(href|src)\s*=\s*\"([^\"]*)\"", re.I)


def log(msg):
    print(msg)


# ------------------------------------------------------------------ the publish set

def current_pages():
    """The repo's own idea of a current page, so this never disagrees with tools/check_links.py."""
    path = os.path.join(ROOT, "tools", "doc_pages.py")
    try:
        spec = importlib.util.spec_from_file_location("doc_pages", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return set(mod.current_pages(ROOT))
    except Exception as exc:                                    # noqa: BLE001 - a plain fallback
        log("pages_build: tools/doc_pages.py unavailable (%s); falling back to a glob" % exc)
        out = set()
        for base, dirs, files in os.walk(ROOT):
            dirs[:] = [d for d in dirs if d not in {".git", "node_modules", "build", "__pycache__"}]
            for name in files:
                if name.endswith(".md"):
                    out.add(os.path.relpath(os.path.join(base, name), ROOT).replace(os.sep, "/"))
        return out


def publish_set():
    """(source rel path, site rel path) for every page we publish, index.html added by the caller."""
    current = current_pages()
    # The covers go in whatever the checker thinks of them; the docs tree goes in only if current.
    out = list(COVERS)
    for rel in sorted(current):
        if rel.startswith("docs/") and "/" not in rel[len("docs/"):]:
            out.append(rel)
    seen, uniq = set(), []
    for rel in out:
        if rel in seen or not os.path.isfile(os.path.join(ROOT, rel)):
            continue
        seen.add(rel)
        uniq.append((rel, rel[:-3] + ".html"))
    return sorted(uniq)


# ------------------------------------------------------------------ markdown -> html

def slugify(text, used):
    """The heading anchor rule of the page we render -- kept byte for byte the way
    ``tools/check_links.py:66`` (and GitHub) compute it, so a hand written ``docs/A.md#heading`` link
    still lands here.  That means every space becomes one hyphen, so " / " leaves two of them."""
    s = re.sub(r"<[^>]+>", "", text).strip().lower()
    s = re.sub(r"[`*~]", "", s)
    s = re.sub(r"[^\w\- ]", "", s, flags=re.UNICODE) or "section"
    s = s.replace(" ", "-")
    base, n = s, used.get(s, 0)
    while s in used:
        n += 1
        s = "%s-%d" % (base, n)
    used[s] = 1 if n == 0 else n + 1
    return s


def split_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    cells, buf, esc = [], "", False
    for ch in line:
        if esc:
            buf += ch
            esc = False
        elif ch == "\\":
            buf += ch
            esc = True
        elif ch == "|":
            cells.append(buf.strip())
            buf = ""
        else:
            buf += ch
    cells.append(buf.strip())
    return cells


def table_aligns(sep):
    out = []
    for cell in split_row(sep):
        left, right = cell.startswith(":"), cell.endswith(":")
        out.append("center" if left and right else "right" if right else "left" if left else "")
    return out


class Page:
    """One page's worth of state: where it came from, where it goes, and how links resolve out of it."""

    def __init__(self, rel, out_rel, published, stats):
        self.rel = rel
        self.out_rel = out_rel
        self.published = published
        self.stats = stats
        self.slugs = {}
        self.title = posixpath.basename(rel)
        self.description = ""

    def href(self, target):
        """Rewrite one markdown or html link so it resolves on the site, or on GitHub when we do not publish it."""
        if not target or target.startswith(("#", "mailto:", "tel:")):
            return target, False
        if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*://", target):
            return target, False
        path, _, frag = target.partition("#")
        if not path:
            return target, False
        if path.startswith("/"):
            return target, False
        full = posixpath.normpath(posixpath.join(posixpath.dirname(self.rel), path))
        if full in self.published:
            here = posixpath.dirname(self.out_rel)
            new = posixpath.relpath(self.published[full], here) if here else self.published[full]
            self.stats["links_internal"] += 1
            return (new + ("#" + frag if frag else "")), True
        # Not published: send the reader to the source tree rather than to a page that does not exist.
        self.stats["links_source"] += 1
        kind = "tree" if os.path.isdir(os.path.join(ROOT, full)) else "blob"
        return "%s/%s/%s/%s%s" % (
            "https://github.com/" + REPO, kind, BRANCH, full, ("#" + frag if frag else "")), True

    def raw_attrs(self, line):
        def sub(match):
            name, value = match.group(1), match.group(2)
            new, changed = self.href(value)
            return '%s="%s"' % (name, new) if changed else match.group(0)
        return ATTR_RE.sub(sub, line)

    def inline(self, text):
        """Inline markdown.  One scanner, so a link whose label holds a code span -- which is how this
        repository writes almost every link -- is still one token."""
        return self._inline(text, True)

    def _inline(self, text, allow_links):
        out, pos = [], 0
        pattern = TOKEN_RE if allow_links else CODE_SPAN_RE
        for match in pattern.finditer(text):
            out.append(self._plain(text[pos:match.start()]))
            token = match.group(0)
            if not allow_links or token.startswith("`"):
                code = token.strip("`")
                out.append("<code>%s</code>" % html.escape(code))
            else:
                out.append(self._anchor(token))
            pos = match.end()
        out.append(self._plain(text[pos:]))
        return "".join(out)

    def _plain(self, text):
        """Escape everything that is not a tag we let through, then emphasis."""
        if not text:
            return ""
        parts, pos = [], 0
        for match in HTML_TAG_RE.finditer(text):
            parts.append(html.escape(text[pos:match.start()]))
            parts.append(match.group(0))
            pos = match.end()
        parts.append(html.escape(text[pos:]))
        out = "".join(parts)
        out = re.sub(r"~~(?=\S)(.+?)(?<=\S)~~", r"<del>\1</del>", out)
        out = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"<strong>\1</strong>", out)
        out = re.sub(r"(?<![\w*])__(?=\S)(.+?)(?<=\S)__(?![\w*])", r"<strong>\1</strong>", out)
        out = re.sub(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])", r"<em>\1</em>", out)
        return out

    def _anchor(self, token):
        """One ``[label](target)`` or ``![alt](target)`` token, target rewritten, label inlined."""
        image = token.startswith("!")
        bracket = token.index("[")
        close = token.rindex("]")
        label = token[bracket + 1:close]
        tail = token[close + 1:]
        target = tail[1:-1].strip()
        title = ""
        tm = re.match(r'^(\S+)\s+"(.*)"$', target)
        if tm:
            target, title = tm.group(1), tm.group(2)
        new, changed = self.href(target)
        if not changed:
            return token
        tattr = ' title="%s"' % html.escape(title) if title else ""
        if image:
            return '<img src="%s" alt="%s"%s>' % (new, html.escape(self._text_of(label)), tattr)
        return '<a href="%s"%s>%s</a>' % (new, tattr, self._inline(label, False))

    @staticmethod
    def _text_of(label):
        return re.sub(r"`|\[|\]", "", label).strip()

    def blocks(self, lines):
        out, i, n = [], 0, len(lines)
        while i < n:
            line = lines[i]
            stripped = line.strip()
            if not stripped:
                i += 1
                continue
            fence = FENCE_RE.match(line)
            if fence:
                marker, lang = fence.group(1), fence.group(2)
                body, i = [], i + 1
                close = re.compile(r"^\s*%s\s*$" % re.escape(marker[0] * 3))
                while i < n and not close.match(lines[i]):
                    body.append(lines[i])
                    i += 1
                i += 1
                cls = ' class="language-%s"' % html.escape(lang) if lang else ""
                out.append("<pre><code%s>%s\n</code></pre>" % (cls, html.escape("\n".join(body))))
                continue
            head = HEAD_RE.match(line)
            if head:
                level, text = len(head.group(1)), head.group(2)
                if level == 1 and self.title == posixpath.basename(self.rel):
                    self.title = re.sub(r"`", "", text).strip()
                sid = slugify(text, self.slugs)
                out.append('<h%d id="%s">%s</h%d>' % (level, sid, self.inline(text), level))
                i += 1
                continue
            if HR_RE.match(line):
                out.append("<hr>")
                i += 1
                continue
            if stripped.startswith("<!--") and stripped.endswith("-->") and stripped.count("-->") == 1:
                i += 1
                continue
            if QUOTE_RE.match(line):
                inner = []
                while i < n and (QUOTE_RE.match(lines[i]) or (inner and lines[i].strip()
                                                              and not HEAD_RE.match(lines[i]))):
                    m = QUOTE_RE.match(lines[i])
                    inner.append(m.group(1) if m else lines[i].strip())
                    i += 1
                out.append("<blockquote>\n%s\n</blockquote>"
                           % "\n".join(self.blocks(inner)))
                continue
            if "|" in line and i + 1 < n and TBL_SEP_RE.match(lines[i + 1]):
                aligns = table_aligns(lines[i + 1])
                rows, i = [split_row(line)], i + 2
                while i < n and "|" in lines[i] and lines[i].strip():
                    rows.append(split_row(lines[i]))
                    i += 1
                out.append(self.table(rows, aligns))
                continue
            if UL_RE.match(line) or OL_RE.match(line):
                chunk, i = [line], i + 1
                while i < n and (UL_RE.match(lines[i]) or OL_RE.match(lines[i])
                                 or (lines[i].startswith(("  ", "\t")) and lines[i].strip())):
                    chunk.append(lines[i])
                    i += 1
                out.append(self.list_html(chunk))
                continue
            if RAW_BLOCK_RE.match(stripped):
                out.append(self.raw_attrs(COMMENT_RE.sub("", line).rstrip()))
                i += 1
                continue
            para = []
            while i < n and lines[i].strip() and not HEAD_RE.match(lines[i]) and not HR_RE.match(lines[i]) \
                    and not FENCE_RE.match(lines[i]) and not QUOTE_RE.match(lines[i]) \
                    and not UL_RE.match(lines[i]) and not OL_RE.match(lines[i]) \
                    and not RAW_BLOCK_RE.match(lines[i].strip()):
                para.append(lines[i])
                i += 1
            text = "\n".join(para)
            if not self.description:
                self.description = plain_excerpt(text)
            out.append("<p>%s</p>" % self.inline(text))
        return out

    def table(self, rows, aligns):
        def cells(row, tag):
            out = []
            for idx, cell in enumerate(row):
                align = ' class="al-%s"' % aligns[idx] if idx < len(aligns) and aligns[idx] else ""
                out.append("<%s%s>%s</%s>" % (tag, align, self.inline(cell), tag))
            return "".join(out)
        head = "<thead><tr>%s</tr></thead>" % cells(rows[0], "th")
        body = "".join("<tr>%s</tr>" % cells(r, "td") for r in rows[1:])
        return "<table>\n%s\n<tbody>\n%s\n</tbody>\n</table>" % (head, body)

    def list_html(self, chunk):
        """Nested lists from indentation, which is all the markdown in this repo relies on."""
        out, stack = [], []      # stack items: (indent, ordered)

        def close_to(indent):
            while stack and stack[-1][0] > indent:
                out.append("</li></%s>" % ("ol" if stack[-1][1] else "ul"))
                stack.pop()

        pending_in = None
        for line in chunk:
            if not line.strip():
                continue
            m = UL_RE.match(line) or OL_RE.match(line)
            if not m:                                    # a continuation line of the previous item
                out.append("<br>%s" % self.inline(line.strip()))
                continue
            indent = len(m.group(1).expandtabs(4))
            ordered = bool(OL_RE.match(line))
            text = m.group(4) if ordered else m.group(3)
            if not stack or indent > stack[-1][0]:
                out.append("<ol>" if ordered else "<ul>")
                stack.append((indent, ordered))
                pending_in = indent
            elif indent < stack[-1][0]:
                close_to(indent)
                if not stack or stack[-1][0] != indent:
                    out.append("<ol>" if ordered else "<ul>")
                    stack.append((indent, ordered))
                else:
                    out.append("</li><li>")
            else:
                out.append("</li><li>")
            if ordered and stack and stack[-1][1]:
                pass
            out.append(self.inline(text))
        while stack:
            out.append("</li></%s>" % ("ol" if stack[-1][1] else "ul"))
            stack.pop()
        return "\n".join(out).replace("<li>\n", "<li>")

    def convert(self, text):
        lines = COMMENT_RE.split(text)[0] if False else text
        lines = COMMENT_RE.sub("", lines).replace("\r\n", "\n").split("\n")
        return "\n".join(self.blocks(lines))


CODE_SPAN_RE = re.compile(r"(`+)(.+?)\1(?!`)", re.S)
IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HTML_TAG_RE = re.compile(r"</?(?:%s)[^>]*>" % "|".join(BLOCK_TAGS), re.I)


def plain_excerpt(text, limit=180):
    t = re.sub(r"`", "", text)
    t = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"[#*_>|]", " ", t)
    t = " ".join(t.split())
    return t[:limit] + ("..." if len(t) > limit else "")


# ------------------------------------------------------------------ page furniture

STYLE = """
:root { --fg:#1c1e21; --muted:#5b6169; --line:#dcdfe4; --bg:#ffffff; --soft:#f6f7f9; --accent:#0769ad; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#e8eaed; --muted:#a7adb5; --line:#3a3f46; --bg:#16181c; --soft:#1e2126; --accent:#7db8e8; }
}
* { box-sizing: border-box; }
body { margin:0; color:var(--fg); background:var(--bg); font:16px/1.65 -apple-system,"Segoe UI",Roboto,
  "Noto Sans JP","Hiragino Sans",Helvetica,Arial,sans-serif; }
header.top { border-bottom:1px solid var(--line); background:var(--soft); }
nav.top, footer.top { max-width:60rem; margin:0 auto; padding:.65rem 1.1rem; display:flex;
  flex-wrap:wrap; gap:.35rem 1.1rem; align-items:center; }
nav.top a, footer.top a { color:var(--fg); text-decoration:none; }
nav.top a:hover, footer.top a:hover { color:var(--accent); text-decoration:underline; }
nav.top .brand { font-weight:700; }
nav.top .spacer { flex:1; }
main { max-width:60rem; margin:0 auto; padding:1.6rem 1.1rem 4rem; }
article { overflow-wrap:break-word; }
h1,h2,h3,h4 { line-height:1.3; margin:2rem 0 .7rem; }
h1 { font-size:1.9rem; margin-top:0; }
h2 { font-size:1.4rem; border-bottom:1px solid var(--line); padding-bottom:.25rem; }
h3 { font-size:1.15rem; }
a { color:var(--accent); }
p, ul, ol, blockquote { margin:.7rem 0; }
code { font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,"Noto Sans Mono",monospace;
  font-size:.9em; background:var(--soft); padding:.1em .35em; border-radius:3px; }
pre { background:var(--soft); border:1px solid var(--line); border-radius:6px; padding:.85rem 1rem;
  overflow:auto; }
pre code { background:none; padding:0; font-size:.88em; }
blockquote { border-left:3px solid var(--line); padding:.1rem .9rem; color:var(--muted); }
table { border-collapse:collapse; width:100%; margin:.9rem 0; display:block; overflow-x:auto; }
th, td { border:1px solid var(--line); padding:.42rem .6rem; vertical-align:top; text-align:left; }
th { background:var(--soft); }
.al-center { text-align:center; } .al-right { text-align:right; }
img { max-width:100%; height:auto; }
hr { border:0; border-top:1px solid var(--line); margin:1.6rem 0; }
ul.doclist { list-style:none; padding:0; margin:0; }
ul.doclist li { padding:.42rem 0; border-bottom:1px solid var(--line); }
ul.doclist a { font-weight:600; }
ul.doclist .desc { display:block; color:var(--muted); font-weight:400; font-size:.92rem; margin-top:.15rem; }
.langtag { font-size:.78rem; color:var(--muted); border:1px solid var(--line); border-radius:999px;
  padding:0 .45rem; margin-left:.4rem; }
.meta { color:var(--muted); font-size:.86rem; margin:0 0 1.4rem; }
"""


def lang_for(text):
    cjk = sum(1 for ch in text if "\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff"
              or "\u3000" <= ch <= "\u303f")
    return "ja" if cjk > max(20, len(text) // 60) else "en"


NAV = [
    ("", "Home"),
    ("README.html", "README"),
    ("README.ja.html", "日本語"),
    ("docs/step5_dynamic_catalog_staging_design.html", "Step 5 design"),
    ("docs/step6_idle_quant_and_heterogeneous_routing_design.html", "Step 6 design"),
    ("docs/step7_heterogeneous_distillation_and_naturalization_design.html", "Step 7 design"),
    ("sitemap.xml", "Sitemap"),
    ("llms.txt", "llms.txt"),
]


def root_href(out_rel):
    """The site root as a relative link -- ``./`` from a root page, ``../`` from ``docs/`` -- because the
    canonical URL of the home page is ``.../`` and a nav that points at ``index.html`` would create a
    second address for the same page. The link is the directory itself: ``index.html/`` with a trailing
    slash is a path GitHub Pages does not serve."""
    here = posixpath.dirname(out_rel)
    return "./" if not here else "../" * (here.count("/") + 1)


def nav_html(out_rel):
    here = posixpath.dirname(out_rel)
    items = []
    for target, label in NAV:
        if not target:
            items.append('<a href="%s">%s</a>' % (root_href(out_rel), label))
            continue
        href = posixpath.relpath(target, here) if here else target
        items.append('<a href="%s">%s</a>' % (href, label))
    return ('<nav class="top"><a class="brand" href="%s">Strata-TP</a><span class="spacer"></span>%s</nav>'
            % (root_href(out_rel), "".join(items)))


def render_page(title, description, out_rel, body, source_rel, updated):
    here = root_href(out_rel)
    canonical = SITE + "/" if out_rel == "index.html" else "%s/%s" % (SITE, out_rel)
    source = "https://github.com/%s/blob/%s/%s" % (REPO, BRANCH, source_rel)
    lang = lang_for(body)
    return """<!doctype html>
<html lang="{lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} - Strata-TP</title>
<meta name="description" content="{desc}">
<link rel="canonical" href="{canonical}">
<link rel="alternate" type="text/markdown" href="{source}">
<style>{style}</style>
</head>
<body>
<header class="top">{nav}</header>
<main>
<article>
<h1>{title}</h1>
<p class="meta">Updated {updated} &middot; <a href="{source}">Markdown source</a> &middot; <a href="{home}">All documents</a></p>
{body}
</article>
</main>
<footer class="top">{nav}</footer>
</body>
</html>
""".format(lang=lang, title=html.escape(title), desc=html.escape(description[:200] or title),
           canonical=canonical, source=source, style=STYLE, nav=nav_html(out_rel),
           home=here, body=body, updated=updated)


def ordered(rows, rels):
    """Rows in the order we chose, not the order the filesystem chose."""
    by = {r["rel"]: r for r in rows}
    return [by[rel] for rel in rels if rel in by]


def render_index(rows, updated):
    step_rows = ordered(rows, [r for r in sorted(r["rel"] for r in rows) if r.startswith("docs/step")])
    cover_rows = ordered(rows, list(COVERS))
    other_rows = [r for r in rows if r not in step_rows and r not in cover_rows]

    def group(title, note, items):
        lis = []
        for r in items:
            lis.append('<li><a href="%s">%s</a><span class="langtag">%s</span>'
                       '<span class="desc">%s</span></li>'
                       % (posixpath.relpath(r["out"], ""), html.escape(r["title"]), r["lang"],
                          html.escape(r["desc"])))
        return '<h2>%s</h2>\n<p class="meta">%s</p>\n<ul class="doclist">\n%s\n</ul>' % (
            title, note, "\n".join(lis))

    body = """
<p><strong>Strata-TP</strong> &mdash; Transformer Parallel &amp; Read-Write: a local <strong>Read-Write AI
runtime</strong>. One mixture-of-experts model is kept under a single 128 MiB bank discipline across five tiers
of memory (L1 VRAM, L2 the expert arena on a card of another generation, L3 Host RAM, L4 an NVMe
<code>.bank128</code> warehouse, L5 an archive platter), on cards of different generations placed by measured
wiring rather than by a model name.</p>
<p>While it answers, it keeps moving: the table that says where every row sleeps is re-read between the quiet
windows in <strong>4 ms</strong>, carrying the leases already open and leaving the generated answer unchanged
byte for byte; an idle window re-quantises rows into <code>.bank128</code> crystals; and a container it has no
code for is absorbed by <strong>0 lines of model-specific C++</strong> &mdash; the running mother reads the
other header, writes the distillation bridge herself, and that bridge is verified in a separate process inside
a cgroup before its crystals are adopted through the same reload door. The bundled <code>xmoe_rw</code> distils
a new expert beside the token stream. Every behaviour here is opt-in and off by default.</p>
<p>このリポジトリの日本語版は <a href="README.ja.html">README.ja.html</a>、設計記録は下の <strong>Step 0 &ndash; 7</strong> の節にまとめてあります。</p>
<p class="meta">%d pages built from <a href="https://github.com/%s/tree/%s">the repository</a> at %s.
Markdown stays the single source of truth; these pages are generated by <code>tools/pages_build.py</code>.</p>
""" % (len(rows), REPO, BRANCH, updated)
    body += group("Engine design records (Step 0 &ndash; 7)",
                  "What this fork built, stage by stage, with the Gate A / B / C numbers each stage measured.",
                  step_rows)
    body += group("Project readme and guides", "Start here.", cover_rows)
    body += group("Repository documentation", "The rest of <code>docs/</code>: platforms, backends, "
                  "settings, protocols and measurements.", other_rows)
    return render_page("Strata-TP documentation",
                       "Strata-TP: a local Transformer Parallel & Read-Write runtime - five tiers of memory "
                       "under one 128 MiB bank discipline, a weight catalogue re-read in 4 ms while the engine "
                       "serves, and a model it has never met naturalised by a bridge the mother writes itself. "
                       "Design records for Step 0 to Step 7, the project readme in English and Japanese, and "
                       "the full repository documentation as HTML.",
                       "index.html", body, "README.md", updated)


# ------------------------------------------------------------------ side files

def git_dates(rels):
    """The last committer date of each file, which is the only honest <lastmod> we have."""
    out = {}
    for rel in rels:
        try:
            r = subprocess.run(["git", "-C", ROOT, "log", "-1", "--format=%cs", "--", rel],
                               capture_output=True, text=True, timeout=30)
            value = r.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            value = ""
        if not value:
            value = dt.date.fromtimestamp(os.path.getmtime(os.path.join(ROOT, rel))).isoformat()
        out[rel] = value
    return out


def sitemap(rows, dates):
    urls = [("", dates.get("README.md", ""))]
    urls += [(r["out"], dates.get(r["rel"], "")) for r in rows]
    entries = []
    for loc, when in urls:
        lastmod = "\n  <lastmod>%s</lastmod>" % when if when else ""
        entries.append("<url>\n  <loc>%s%s</loc>%s\n</url>" % (SITE, "/" + loc if loc else "/", lastmod))
    return ('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/'
            'sitemap/0.9">\n%s\n</urlset>\n' % "\n".join(entries))


def robots():
    return ("User-agent: *\nAllow: /\n\n"
            "Sitemap: %s/sitemap.xml\n" % SITE)


def llms(rows, dates):
    lines = ["# Strata-TP", "",
             "> Transformer Parallel & Read-Write: a local Read-Write AI runtime. One "
             "mixture-of-experts model is kept under a single 128 MiB bank discipline across five tiers "
             "(L1 VRAM, L2 the expert arena on a card of another generation, L3 host RAM, L4 an NVMe "
             ".bank128 warehouse, L5 an archive platter); the weight catalogue is re-read in 4 ms while the "
             "engine is still generating, carrying the leases already open; idle windows re-quantise rows "
             "into .bank128 crystals; and a container the engine has no code for is naturalised with 0 "
             "lines of model-specific C++ - the running mother reads the other header, writes the bridge "
             "herself, and a separate process inside a cgroup verifies it before its crystals are adopted "
             "through that same reload door. The bundled xmoe_rw distils a new expert beside the answer. "
             "Every new behaviour is opt-in and off by default.", "",
             "Repository: https://github.com/%s" % REPO, "Site: %s" % SITE, "",
             "## Readme and guides", ""]
    for r in ordered(rows, list(COVERS)):
        lines.append("- [%s](%s/%s): %s" % (r["title"], SITE, r["out"], r["desc"]))
    lines += ["", "## Engine design records (Step 0 - 7)", ""]
    for r in rows:
        if r["rel"].startswith("docs/step"):
            lines.append("- [%s](%s/%s): %s (updated %s)"
                         % (r["title"], SITE, r["out"], r["desc"], dates.get(r["rel"], "n/a")))
    lines += ["", "## Full documentation index", ""]
    for r in rows:
        if r["rel"] not in COVERS and not r["rel"].startswith("docs/step"):
            lines.append("- [%s](%s/%s)" % (r["title"], SITE, r["out"]))
    lines.append("")
    return "\n".join(lines)


# ------------------------------------------------------------------ main

def main():
    global SITE
    ap = argparse.ArgumentParser(description="Build the GitHub Pages site from the repository Markdown.")
    ap.add_argument("--out", default=os.path.join(ROOT, "build", "pages"),
                    help="output directory (the workflow passes _site)")
    ap.add_argument("--base-url", default=SITE, help="canonical site root")
    args = ap.parse_args()
    SITE = args.base_url.rstrip("/")

    out = os.path.abspath(args.out)
    pairs = publish_set()
    published = {rel: out_rel for rel, out_rel in pairs}
    stats = {"links_internal": 0, "links_source": 0, "links_dangling": 0}
    rows, dates = [], git_dates([rel for rel, _ in pairs])

    for rel, out_rel in pairs:
        with open(os.path.join(ROOT, rel), encoding="utf-8") as handle:
            text = handle.read()
        page = Page(rel, out_rel, published, stats)
        body = page.convert(text)
        page_title = page.title if page.title != posixpath.basename(rel) else posixpath.basename(rel)[:-3]
        desc = page.description or ("%s - Strata-TP documentation" % page_title)
        render = render_page(page_title, desc, out_rel, body, rel, dates.get(rel, ""))
        target = os.path.join(out, out_rel)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "w", encoding="utf-8") as handle:
            handle.write(render)
        rows.append({"rel": rel, "out": out_rel, "title": page_title,
                     "desc": CURATED.get(rel) or plain_excerpt(desc), "lang": lang_for(text)})

    index_target = os.path.join(out, "index.html")
    os.makedirs(os.path.dirname(index_target), exist_ok=True)
    with open(index_target, "w", encoding="utf-8") as handle:
        handle.write(render_index(rows, dates.get("README.md", "")))

    for name, content in (("sitemap.xml", sitemap(rows, dates)),
                          ("robots.txt", robots()),
                          ("llms.txt", llms(rows, dates))):
        with open(os.path.join(out, name), "w", encoding="utf-8") as handle:
            handle.write(content)

    # The verification file goes in verbatim: no doctype, no wrap, no trailing newline added.
    verify_src = os.path.join(ROOT, VERIFY_FILE)
    if os.path.isfile(verify_src):
        shutil.copyfile(verify_src, os.path.join(out, VERIFY_FILE))
    else:
        log("pages_build: %s is not in the tree -- the site will not verify with Google" % VERIFY_FILE)

    log("pages_build: %d markdown pages + index.html -> %s" % (len(rows), out))
    log("pages_build: links rewritten to site pages %d, to the GitHub source tree %d, left as-is %d"
        % (stats["links_internal"], stats["links_source"], stats["links_dangling"]))
    log("pages_build: sitemap.xml %d urls, robots.txt, llms.txt, %s copied byte for byte"
        % (len(rows) + 1, VERIFY_FILE))
    return 0


if __name__ == "__main__":
    sys.exit(main())
