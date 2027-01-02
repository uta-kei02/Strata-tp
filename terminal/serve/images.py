"""serve/images.py - image generation (Qwen-Image-2.1-Turbo) through stable-diffusion.cpp's sd-cli.

POST /v1/images/generations takes OpenAI's request shape (prompt, size, n, response_format b64_json|url, background)
plus Strata's own fields seed and steps.  Each request runs one `sd-cli` process with the arguments the model's card
gives for stable-diffusion.cpp (8 steps, CFG 1, euler, Turbo's sigmas, --diffusion-fa).  The model writes RGBA; by
default each picture is put on white and returned as an 8-bit RGB PNG with sd-cli's other chunks (its "parameters"
text) unchanged (flatten_png); background "transparent" returns the PNG exactly as sd-cli wrote it.

The GPU is shared with the text engine one job at a time: an image job takes the service's turn (the FIFO every chat
request takes), so no chat turn runs on the GPU meanwhile, and the config's "gpu_policy" says what happens to the
text engine during the job (gpu_turn):
  keep    - it stays loaded and idle (an APU's shared memory, a card with room for both)
  shrink  - an engine started with --vram-elastic gives the image job VRAM from its expert cache and takes it back
            afterwards (POST /v1/vram's mechanism; the conversation stays in the engine)
  unload  - its conversation is saved to a session file, the engine is stopped, and the next start restores it
  auto    - (default) keep when there is room for the image job next to it, else shrink when the engine can,
            else unload
  l2_demote - the text engine keeps answering over its first tier plus L3: the spare card's L2 expert tier is
            handed down for the length of the job (POST /v1/l2/demote), the draw runs in the room that made,
            and the tier is put back afterwards (POST /v1/l2/promote, retried).  No chat turn waits for a
            picture and none is stopped by one: the tier waits for a quiet token boundary.
            A chat turn that means to draw several pictures holds that room once for the whole turn instead of
            once per picture (GpuLease / take_gpu_lease): the tier steps down before the answer is asked, while
            nothing is decoding, every picture of the turn draws in the room that made, and the tier comes home
            when the turn's last picture is out - one round trip instead of one per scene.
The process per request keeps nothing on the GPU between images: when the job ends, all of its memory is free again.

The config's "images" section (written by setup --images, tools/image/install.py):
  {"exe": "engine-image/sd-cli", "backend": "vulkan", "diffusion_model": "...Q8_0.gguf", "vae": "...",
   "llm": "...Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf", "quant": "Q8_0", "args": ["--diffusion-fa"],
   "gpu_policy": "auto", "reload": "lazy"|"eager", "max_n": 4, "max_side": 2048, "timeout_s": 3600,
   "lib_dirs": [...], "uma": false, "need_mib": null, "out_dir": null, "keep_files": 64,
   "native": false, "noise": "sdcpp"}
   (native: Strata's own DiT runner, tools/image/sdcpp_native; CUDA / HIP builds.  noise: "sdcpp" (default) is
   stable-diffusion.cpp's own noise; "strata" is Strata's generator, tools/image/sdcpp_noise: the same stream on every
   operating system and CPU, built into sd-cli by setup --image-noise on.  "vae_decoder": "sdcpp" (default) is
   stable-diffusion.cpp's VAE decoder; "strata" is Strata's own, src/image/vae via tools/image/sdcpp_vae, CUDA / HIP
   builds only, built into sd-cli by setup --image-vae on)

   "browse_roots" (the model folders the web page may look through, see ModelBrowser) and "profiles" (named
   models of any of the three runners) are optional; with them "runner" picks the default program
   ("sd-cli" when unset) and the four sd-cli keys above are only needed for a job that runs sd-cli.
   A "browse_roots" entry: {"id", "label", "path", "default_backend", "extensions", "python",
   "gpu_index", "worker", "base_url", "gpu_policy", "width", "height", "steps", "cfg_scale", "dtype",
   "scheduler", "demote_mode", "allow_pf_bypass", "target_free_mib", "timeout_s"}.
"""
from __future__ import annotations

import base64
import contextlib
import json
import os
import random
import queue
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import weakref
from pathlib import Path

from strata_control.childenv import quiet_crash_env

# Qwen-Image-2.1-Turbo's own schedule (model_index.json "sample_sigmas") plus the terminal 0, as Unsloth's card passes
# it to sd-cli; it is an 8-step schedule, so another step count leaves the schedule to sd.cpp
TURBO_SIGMAS = "1.0,0.978453,0.95418,0.926626,0.89508,0.845148,0.704534,0.414568,0.0"
TURBO_STEPS = 8
MODEL_NAME = "qwen-image-2.1-turbo"
POLICIES = ("auto", "keep", "shrink", "unload", "l2_demote")
NOISES = ("sdcpp", "strata")
# shown (log line at start, and as the failure of an image request) when the config asks for Strata's noise but the
# built sd-cli does not have it: ONE next step, in plain words
NOISE_MISSING = ("Image generation is set to use Strata's own noise (\"noise\": \"strata\" in the images settings), but "
                 "the image program here was built without it. Run setup again with: --images qwen-image --image-noise on")
VAE_DECODERS = ("sdcpp", "strata")
VAE_DECODER_BACKENDS = ("cuda", "hip")
# the same two cases for Strata's own VAE decoder (the owner's wording, 11-11)
VAE_MISSING = ("Image generation is set to use Strata's own picture decoder (\"vae_decoder\": \"strata\" in the images "
               "settings), but the image program here was built without it. Run setup again with: --images qwen-image "
               "--image-vae on")
VAE_BACKEND = ("Image generation is set to use Strata's own picture decoder (\"vae_decoder\": \"strata\" in the images "
               "settings), which needs the CUDA (NVIDIA) or ROCm (AMD) build of the image program; this one was built "
               "for {backend}. Set \"vae_decoder\" to \"sdcpp\" in the images settings.")   # {backend}: as setup prints it
SIZE_STEP = 32                     # sd.cpp's Qwen-Image-2.1 docs: dimensions divisible by 32
MIN_SIDE = 256
FILE_NAME = re.compile(r"^[0-9a-f]{32}\.png$")
STEP_LINE = re.compile(r"\|\s*(\d+)/(\d+)\s*-")      # sd.cpp's progress bar: "|====    | 3/8 - 14.1s/it"

# what the web page's file picker may offer, and which program each of those files needs
DEFAULT_EXTENSIONS = (".safetensors", ".ckpt", ".gguf", ".json")
BACKEND_BY_EXT = {".safetensors": "sdxl_python", ".ckpt": "sdxl_python", ".gguf": "sd-cli", ".json": "comfy_api"}
RUNNERS = ("sd-cli", "sdxl_python", "comfy_api")
# xmoe_rw's own synthesis worker (Commit 16): the cold-expert clone grown while the LLM thinks, then a CLIP-free
# UNet draw.  Not in RUNNERS, because RUNNERS is what a plain config can run with nothing but its own settings -
# this one needs an xmoe_rw checkout, and a server without one must not offer it (jit_enabled).  ALL_RUNNERS is
# what a request or a browse_roots entry may name.
JIT_RUNNER = "xmoe_rw_jit"
ALL_RUNNERS = RUNNERS + (JIT_RUNNER,)
# Why a synthesis draw found no hidden states to grow from, said in one sentence each.  The probe (serve/server.py
# jit_tap_probe), the job that gives up (ImageGen._run_jit) and the turn that falls back (JitTurn._run) all quote
# this table, so the operator sees which of the four it was rather than one guess covering all of them: the live box
# answered "this prompt reused its whole cache" for an engine that had died and not finished loading, which is the
# one of these a cache can do nothing about.
TAP_NO_ENGINE = ("a synthesis draw needs the engine's tap, and this server has no text engine running to take one "
                 "from")
TAP_NOT_LOADED = ("a synthesis draw needs the engine's tap, and the text engine that is running has no model loaded "
                  "to take one from")
TAP_NO_BUILD = "a synthesis draw needs the engine's tap, and this engine build cannot leave one behind"
TAP_NO_HOOKS = "a synthesis draw needs the engine's tap, and this engine exposes no tap hooks to catch it"
TAP_CACHE_HIT = ("the vessel left no hidden states to grow from: this prompt reused its whole cache, so there was "
                 "nothing to tap")
TAP_STILL_WAITING = ("the vessel left no hidden states to grow from: the probe's ask was still waiting behind the "
                     "engine when its {wait:g} s cap ran out")
# one directory listing stops here (a model folder can hold thousands of files; the page filters what it got)
BROWSE_LIMIT = 1000
# "browse:<root id>:<rel path>", the way a request names one picked file; the rel path may hold ":" but never "\"
BROWSE_REF = re.compile(r"^browse:([\w.\-]+)[:/](.+)$")
CFG_SCALE_MAX = 20.0


class ImageRequestError(ValueError):
    """A request the image endpoint refuses (400)."""


class ImageJobFailed(RuntimeError):
    """sd-cli ended without the images (500); the message carries the end of its log."""


def parse_size(value, max_side: int) -> tuple[int, int]:
    """OpenAI's size, "1024x1024" (or "auto": 1024x1024) -> (width, height); each side a multiple of 32 from 256 to
    max_side."""
    if value is None or value == "auto":
        return 1024, 1024
    if not isinstance(value, str):
        raise ImageRequestError("size: a string WIDTHxHEIGHT, e.g. \"1024x1024\"")
    m = re.fullmatch(r"\s*(\d{2,5})\s*[xX×]\s*(\d{2,5})\s*", value)
    if not m:
        raise ImageRequestError(f"size: WIDTHxHEIGHT, e.g. \"1024x1024\", not {value!r}")
    w, h = int(m.group(1)), int(m.group(2))
    for side in (w, h):
        if side < MIN_SIDE or side > max_side or side % SIZE_STEP:
            raise ImageRequestError(f"size {w}x{h}: each side a multiple of {SIZE_STEP} from {MIN_SIDE} to {max_side}")
    return w, h


def _int_field(req: dict, key: str, lo: int, hi: int, default):
    v = req.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ImageRequestError(f"{key}: a whole number from {lo} to {hi}")
    return v


def _model_field(req: dict):
    """Which model the request wants: nothing (this server's own model), a name (an images.profiles entry, or the
    model GET /v1/models advertises), one file picked out of a browsable folder ("browse:<root>:<rel path>"), or
    that same file as {"root": ..., "rel_path": ...}.  A bare absolute path is not accepted: the server owns where
    models live, the page only names what it saw under a folder the config registered (ModelBrowser).  Only the
    shape is checked here - whether the name exists is decided when the job is put together, so an OpenAI client
    that sends some other model string still gets a plain request rather than a refusal."""
    model = req.get("model")
    if model is None:
        return None
    if isinstance(model, str):
        if not model.strip() or len(model) > 1024 or "\0" in model:
            raise ImageRequestError("model: a name or \"browse:<root>:<path>\", at most 1024 characters")
        return model
    if isinstance(model, dict):
        root, rel = model.get("root"), model.get("rel_path")
        if not isinstance(root, str) or not SAFE_ID.match(root):
            raise ImageRequestError("model.root: the id of a registered model folder")
        if not isinstance(rel, str):
            raise ImageRequestError("model.rel_path: the file's path inside that folder")
        return {"root": root, "rel_path": _safe_rel(rel, "model.rel_path")}
    raise ImageRequestError("model: a name, \"browse:<root>:<path>\", or {\"root\": ..., \"rel_path\": ...}")


# ---- the two side asks the text engine already on the card can make for a request: english words, and a verdict
# on whether this turn of the conversation wants a picture at all.  Both are ordinary chat requests made through
# the same engine the answer comes from (server.translate_words, server.auto_image_draw), so no second model is
# loaded and no extra VRAM is spent; and both are pure here, so a test can check them without a server.

# What the model is asked to do with words written in the user's own language.  Deliberately the same words the
# web page uses (web/app.js IMG_TRANSLATE_SYSTEM): a request that sets "auto_translate" must draw the picture the
# Images tab would have drawn, not a different one.
TRANSLATE_SYSTEM = ("Rewrite the image prompt I give you as an English image prompt. Answer with exactly one "
                    "line: comma separated Danbooru style tags first, then a short plain English description of "
                    "the same scene. Keep every detail, invent nothing. Think as little as possible. No "
                    "explanation, no label, no quotes, no markdown, no line break.")

# The other ask: draw, or just answer?  One line of json back and nothing else, because the verdict travels to an
# auto_image client as strata_image and must never leak into the chat text it also asked for.
DRAW_JUDGE_SYSTEM = ("Decide whether the last user message asks you to draw or generate a picture. Answer with "
                     "exactly one line of json and nothing else: {\"draw\": true or false, \"prompt\": \"english "
                     "image prompt\", \"negative_prompt\": \"optional english negative prompt\", \"size\": "
                     "\"1024x1024\" or \"832x1216\" or \"1216x832\"}. The prompt is comma separated Danbooru "
                     "style tags first, then a short plain English description of the scene the user described. "
                     "Answer draw false when the user asks a question, talks about code or text, or does not "
                     "clearly want a new picture. Think as little as possible.")

# The third side ask, for a turn written one chapter at a time (server.chapter_chunks): before the first chapter is
# thought, the engine sketches the whole answer and fixes, once, what every recurring figure looks like.  Neither
# block is a prompt to a drawer - the first is read back as the plan of the story, the second rides in front of every
# later chapter, which is what keeps the third picture showing the same character as the first.  Nothing here names
# a model, a tag vocabulary or a size: the same words plan a novel, a report or a picture book.
CHAPTER_OUTLINE_SYSTEM = ("You are planning one long illustrated answer that will be written chapter by chapter, "
                          "each chapter earning one illustration.  From my request answer with exactly two blocks "
                          "and nothing else.  Block PLAN: at most {chapters} lines, one per chapter, each line a "
                          "short statement of what that chapter shows and where it stops, written in the language I "
                          "asked in.  Block CAST: one line for each person, creature or place that appears in more "
                          "than one chapter, written in english, saying what it is (its kind or species), what it "
                          "looks like, its hair, clothing and build, where it usually stands in a scene, and what it "
                          "is doing.  Those lines are read back to you before every later chapter and every "
                          "illustration, so somebody who sees only the third chapter must still know it is the same "
                          "figure.  Invent nothing that my request contradicts.  Think as little as possible.")

# A plan is longer than a verdict, so this ask gets its own ceiling rather than the 256 tokens of a tags rewrite.
CHAPTER_PLAN_TOKENS = 700
CHAPTER_PLAN_THINKING = 128

# Both asks are cold and short on purpose: the point is tags or a verdict, not an essay.  A Qwen-style thinking
# model that spends its reasoning budget on the ask leaves too little for the answer afterwards, so the budget is
# clipped in the request itself (Service.reasoning_budget reads it from exactly these fields).
SIDE_TEMPERATURE = 0.2
SIDE_MAX_TOKENS = 256
SIDE_THINKING_BUDGET = 64
ANSWER_CAP = 4000
JUDGE_TURNS = 6
JUDGE_TURN_CHARS = 900

NON_ASCII = re.compile(r"[^\x00-\x7F]")
THINK_BLOCK = re.compile(r"<\s*(think|thinking|reasoning|thought)\b[^>]*>[\s\S]*?(<\s*/\s*\1\s*>|$)", re.I)
# ... and the tail of one: an engine that ran out of thinking budget hands back the closing tag on its own, and a
# plan memo is read back before EVERY later chapter, so a stray "</think>" there is a stray in the story's ear n times.
THINK_TAIL = re.compile(r"<\s*/\s*(?:think|thinking|reasoning|thought)\s*>", re.I)
CODE_FENCE = re.compile(r"```[A-Za-z0-9_+-]*|```")
PROMPT_LABEL = re.compile(r"^[\s\-*#>]*?(?:prompt|tags?)\s*[:：]\s*", re.I)


def needs_translation(text) -> bool:
    """Worth handing to the model?  Japanese, korean, chinese, full-width punctuation: anything outside plain
    ascii, because sd-cli and the SDXL checkpoints behind this endpoint were both trained on english tags.  The
    twin of the page's own check (web/app.js imgNeedsTranslate)."""
    return bool(NON_ASCII.search(text if isinstance(text, str) else ""))


def side_body(model, system: str, user) -> dict:
    """One chat request for a side ask: cold, short, reasoning budget clipped, never a stream."""
    return {"model": model, "messages": [{"role": "system", "content": system},
                                         {"role": "user", "content": str(user or "")}],
            "stream": False, "temperature": SIDE_TEMPERATURE, "max_tokens": SIDE_MAX_TOKENS,
            "reasoning_budget_tokens": SIDE_THINKING_BUDGET}


def said_text(said) -> str:
    """The words of an answer, whether what came back was the whole payload or the raw text: content, then a
    completion-style "text", then nothing.  Whatever the wrapper, a thinking block belongs to the model's own work
    and is dropped here, so every reader of an ask sees the same body."""
    if isinstance(said, str):
        return said
    if not isinstance(said, dict):
        return ""
    choices = said.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
    part = choice.get("message") or choice.get("delta") or {}
    for holder in (part if isinstance(part, dict) else {}, said):
        for key in ("content", "text"):
            value = holder.get(key)
            if isinstance(value, str) and value.strip():
                return value
    return ""


def chapter_plan_body(model, words, chapters) -> dict:
    """The Step 0 ask of a chapter-cycled turn: the story's plan and its cast memo, from the engine that is already
    on the cards.  Never a stream, never a second model; a ceiling of its own because a plan of eight chapters is
    longer than a one-line verdict."""
    body = side_body(model, CHAPTER_OUTLINE_SYSTEM.format(chapters=max(1, int(chapters or 1))), words)
    body["max_tokens"] = CHAPTER_PLAN_TOKENS
    body["reasoning_budget_tokens"] = CHAPTER_PLAN_THINKING
    return body


def chapter_plan_text(said) -> str:
    """The plan block out of whatever the engine answered.  Thinking blocks and code fences go, blank runs squeeze
    to one line break, the whole thing is capped like every other answer this server reads.  "" means the ask said
    nothing usable - and a chapter-cycled turn then writes its chapters with no plan, exactly as it would have
    before the plan ask existed."""
    text = THINK_TAIL.sub("", THINK_BLOCK.sub("", CODE_FENCE.sub("", said_text(said))))
    lines = [line.strip() for line in re.split(r"\r?\n", text)]
    out: list = []
    for line in lines:
        if line:
            out.append(line)
        elif out:
            if out[-1]:
                out.append("")
    return "\n".join(out).strip()[:ANSWER_CAP]


def chapter_words(index: int, total: int, plan: str = "") -> str:
    """The ask that opens one chapter of a planned answer.

    It goes after the chapters already written, as one more user turn, so every token of the story so far stays
    byte for byte in front of it - that is the shape the engine's prefix cache reads as the same prefix, and a
    chapter-cycled answer therefore prefills the story once instead of n times.  The plan and the cast memo ride in
    front of the ask for the same reason: without them chapter three invents a second heroine, because chapter
    three's own context never saw chapter one decide what she looked like.
    """
    index, total = max(1, int(index or 1)), max(1, int(total or 1))
    head = ("Write chapter %d of %d now, continuing exactly where the previous chapter stopped."
            % (index, total)) if index > 1 else "Write chapter 1 of %d now." % total
    memo = str(plan or "").strip()
    if memo:
        head += "\n\nPLAN:\n" + memo
    return (head + "\n\nWrite this chapter only, in the language of my request, and stop at its end: the next "
            "chapter is asked for separately.  Where this chapter's illustration belongs, put one "
            "[[IMAGE: ...]] marker alone on its own line, describing that one scene in plain english words - "
            "every figure in it by what it is and looks like, not by a name alone.")


def answer_line(said) -> str:
    """The drawable line out of a side ask.  ``said`` is the whole payload dict or the raw text the engine spoke.
    A thinking model wraps its work in <think> / <reasoning> blocks and likes to open with "Prompt:", and a
    json verdict may arrive inside a code fence; the ask was for one line, so the first non-empty line that
    survives is the answer and everything after it is chatter.  "" means "nothing usable", a failure."""
    if isinstance(said, dict):
        choices = said.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else {}
        part = choice.get("message") or choice.get("delta") or {} if isinstance(choice, dict) else {}
        text = part.get("content") if isinstance(part, dict) else None
        if not isinstance(text, str):
            text = part.get("text") if isinstance(part, dict) else None
        if not isinstance(text, str):
            text = said.get("text") if isinstance(said.get("text"), str) else ""
    else:
        text = said if isinstance(said, str) else ""
    lines = [line.strip() for line in re.split(r"\r?\n", THINK_BLOCK.sub("", text)) if line.strip()]
    if not lines:
        return ""
    line = PROMPT_LABEL.sub("", lines[0]).strip()
    return line.strip("'\"").strip().strip("`").strip()[:ANSWER_CAP]


def recent_turns(messages, limit: int = JUDGE_TURNS, cap: int = JUDGE_TURN_CHARS) -> list:
    """The last turns of the conversation as plain text, oldest first - what a draw verdict is made from.  Only
    user and assistant turns with real words count; tool traffic, system prompts and empty answers are dropped,
    and each turn is clipped so one long paste cannot crowd the rest out."""
    turns = []
    for msg in messages if isinstance(messages, list) else []:
        if not isinstance(msg, dict) or msg.get("role") not in ("user", "assistant"):
            continue
        text = msg.get("content")
        if isinstance(text, list):  # openai content parts: keep the words, drop the pictures
            text = " ".join(str(part.get("text") or "") for part in text
                            if isinstance(part, dict) and part.get("type") in (None, "text"))
        if not isinstance(text, str):
            text = ""
        text = text.strip()
        if text:
            turns.append({"role": msg["role"], "text": text[:cap]})
    keep = max(1, int(limit or 1))
    return turns[-keep:]


def judge_body(model, turns) -> dict:
    """The chat request that decides whether this turn wants a picture: the last turns as plain text in, one
    verdict line back."""
    lines = [f"{t.get('role')}: {t.get('text')}" for t in turns
             if isinstance(t, dict) and t.get("text")]
    return side_body(model, DRAW_JUDGE_SYSTEM, "Conversation:\n" + "\n".join(lines))


def parse_verdict(text) -> dict:
    """The draw verdict out of whatever the engine answered.  Thinking blocks and code fences are dropped, then
    the outermost braces are read as json.  Anything else - no json, a json array, draw false, a prompt the model
    left empty - is the safe shape below: a client that asked for auto_image still gets its chat answer, it just
    does not come with a picture.  Model output, so nothing in here may raise."""
    safe = {"draw": False, "prompt": "", "negative_prompt": "", "size": ""}
    s = CODE_FENCE.sub("", THINK_BLOCK.sub("", text if isinstance(text, str) else ""))
    first, last = s.find("{"), s.rfind("}")
    if first < 0 or last <= first:
        return safe
    try:
        data = json.loads(s[first:last + 1])
    except Exception:
        return safe
    if not isinstance(data, dict):
        return safe
    out = dict(safe)
    for key in ("prompt", "negative_prompt", "size"):
        value = data.get(key)
        out[key] = value.strip() if isinstance(value, str) else ""
    out["draw"] = data.get("draw") is True and bool(out["prompt"])
    return out


def usable_size(value, cfg=None) -> str:
    """A size the verdict may actually use: "" when it invented one ("square", "99999x99999", "100x100"),
    otherwise the shape parse_size accepts.  Falling back to the configured default is better than refusing a
    picture over a size string."""
    if not isinstance(value, str) or not value.strip() or value == "auto":
        return ""
    try:
        w, h = parse_size(value, int((cfg or {}).get("max_side") or 2048))
    except ImageRequestError:
        return ""
    return f"{w}x{h}"


# An answer that illustrates itself.  A long story or a guide often wants a picture at several places in it, and one
# verdict for the whole turn cannot say where they belong - so on a turn that allows more than one picture, the model
# writes a marker line where each picture goes:  [[IMAGE: short english scene description]]  alone on a line.  The
# server watches the answer's own chunks for these markers (serve/server.py InlinePictureTurn), takes the marker out
# of the words the client is shown, and asks the ordinary image pipeline for that picture while the text keeps
# coming.  The marker is ours and deliberately loud: ordinary prose never contains "[[IMAGE:".
MARKER_HEAD = "[[IMAGE:"
MARKER_TAIL = "]]"
MARKER_MAX_IMAGES = 8
MARKER_SPAN_CAP = 2000


def inline_limit(options) -> int:
    """How many inline pictures one request allows: "image_options": {"max_images": n}, 1..8, with absent or 1
    meaning the single picture an auto_image turn has always drawn.  A chat request is never refused over a field
    that only concerns a picture (auto_image_switch), so anything the request did not mean - a name, a bool, 0, 400 -
    is clamped to what the drawing can serve rather than turned into a 400."""
    value = options.get("max_images") if isinstance(options, dict) else None
    if value is None or isinstance(value, bool):
        return 1
    if isinstance(value, float):
        if not float(value).is_integer():
            return 1
        value = int(value)
    if isinstance(value, str):
        try:
            value = int(value.strip())
        except ValueError:
            return 1
    if not isinstance(value, int):
        return 1
    return max(1, min(value, MARKER_MAX_IMAGES))


def option_flag(options, key: str, default=None):
    """A switch inside "image_options", read the way a chat request allows it to be read: absent, a name, a bool
    where a word belongs - all of those mean "the client did not say", which is `default` and never a 400.  A chat
    answer is not refused over a field that only concerns a picture (auto_image_switch), so a junk switch has to
    land somewhere harmless, and the place it lands is whatever the server would have done anyway.

    The answer is tri-state on purpose.  Several of these switches (use_default_encoder above all) have a real
    meaning on the far side, in a synthesis worker whose own default is not this server's default - and "the client
    said nothing" must stay distinguishable from "the client said no", or a settings file can never be heard."""
    value = options.get(key) if isinstance(options, dict) else None
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off"):
            return False
    return default


def chapter_cycle(options, jit_ready: bool = False, limit: int = 1) -> bool:
    """Should a multi-picture turn be written one chapter at a time, each chapter drawing its own picture before
    the next one is thought?

    Written in one breath, a four-scene story spends the whole of its thinking and decoding time on the L1 cards
    and then queues four pictures at the spare card - the learning window closes the moment scene #1 is drawn and
    never opens again.  Cycled, the same turn hands the card a picture at the end of every chapter and takes the
    tier back up (POST /v1/l2/promote mode=empty) before the next chapter is written, so between two chapters the
    LLM decodes over a full L2 tier again and the distiller keeps the rest of the card.  The browser sees one
    answer either way: the same deltas, the same slot frames, one [DONE].

    Said on the request, it is the client's ("image_options": {"chapter_cycle": true|false}).  Unsaid, it is on for
    a turn that both put its ceiling above one picture and has a synthesis backend that could use the window - and
    off for every other request, which is every request written before this existed."""
    asked = option_flag(options, "chapter_cycle")
    if asked is not None:
        return bool(asked)
    return bool(jit_ready) and int(limit or 1) > 1


def marker_prompt(inner: str) -> str:
    """The words between a marker's brackets, ready to be drawn: one line, no runs of whitespace, capped like every
    other prompt this server reads off an answer (ANSWER_CAP).  Empty means the marker asked for nothing, and a
    marker that asked for nothing reserves no picture."""
    return re.sub(r"\s+", " ", inner or "").strip()[:ANSWER_CAP]


def _opener_hold(text: str) -> int:
    """How much of the end of `text` may still turn into a marker: the length of the longest tail of `text` that is
    a prefix of MARKER_HEAD.  A chunk that ends in "[[IMA" is held back rather than shown, because the next chunk may
    close the opener - and a reader that was handed half a marker would be looking at it for the rest of the story."""
    for n in range(min(len(text), len(MARKER_HEAD) - 1), 0, -1):
        if MARKER_HEAD.startswith(text[-n:]):
            return n
    return 0


class InlineMarkers:
    """The chunk-by-chunk half of the marker reader: feed it the words of one content delta, get back the words the
    client should see and the prompt of every marker that just finished.  A marker cut in half between two deltas and
    a marker whose closing "]]" never arrives are both handled here, so nothing above this class has to know how the
    answer was tokenized.  Flush at the end: what was still being watched is not a marker, and comes back as text.

    A marker past `limit` is taken out of the answer all the same - the reader asked for at most `limit` pictures, not
    for a body that repeats the marker - but it is not returned, so it earns no slot and no draw.  An empty marker
    (`[[IMAGE:]]`) is removed just as politely and asks for nothing, so it spends none of the ceiling either: the
    pictures the reader allowed stay available to the markers that actually named a scene."""

    def __init__(self, limit: int = 1):
        self.limit = max(1, int(limit))
        self.found = 0
        self._rest = ""

    def feed(self, words) -> tuple[str, list]:
        out, prompts = [], []
        rest = self._rest + (words if isinstance(words, str) else "")
        while rest:
            at = rest.find(MARKER_HEAD)
            if at < 0:                                             # no opener: every word but a possible half one
                hold = _opener_hold(rest)
                out.append(rest[:len(rest) - hold])
                rest = rest[len(rest) - hold:]
                break
            end = rest.find(MARKER_TAIL, at + len(MARKER_HEAD))
            if end < 0:                                            # the marker is still open: watch it
                if len(rest) - at > MARKER_SPAN_CAP:               # an answer that never closes it: stop watching,
                    out.append(rest[:at + len(MARKER_HEAD)])       # keep the words as words, and scan behind them
                    rest = rest[at + len(MARKER_HEAD):]
                    continue
                out.append(rest[:at])
                rest = rest[at:]
                break
            out.append(rest[:at])
            inner = rest[at + len(MARKER_HEAD):end]
            rest = rest[end + len(MARKER_TAIL):]
            prompt = marker_prompt(inner)
            if prompt:                                        # only a marker that named a scene is a picture asked
                self.found += 1                               #  for; an empty one asked for nothing, so it counts 0
                if self.found <= self.limit:
                    prompts.append(prompt)
        self._rest = rest
        return "".join(out), prompts

    def flush(self) -> tuple[str, list]:
        """The answer is over: what was still being watched was no marker after all."""
        rest, self._rest = self._rest, ""
        return rest, []


def split_inline_markers(text, limit: int = 1) -> tuple[str, list]:
    """The whole answer at once - a reply that was not streamed: the text with every marker taken out of it, and the
    prompts of the first `limit` markers, in the order they appeared in the story."""
    reader = InlineMarkers(limit)
    clean, prompts = reader.feed(text if isinstance(text, str) else "")
    rest, _ = reader.flush()
    return clean + rest, prompts


# what one runner names the file it draws with; "images" writes it there and the drawer reads it back from there.
# sd-cli is deliberately absent: its "diffusion_model" is the ggml weight the start line never named, and the line a
# setup-written sd-cli section printed has to stay the line it always printed.
STARTUP_FILE_KEY = {"sdxl_python": "checkpoint", "comfy_api": "workflow", JIT_RUNNER: "checkpoint"}


def _startup_name(value) -> str:
    """A file name, never a folder: the start line says what this server draws with, not where it lives."""
    text = str(value if value is not None else "").strip()
    return Path(text).name if text else ""


def _startup_model_name(cfg: dict, runner: str) -> str:
    """The model the settings point at, as a bare name.

    Three spellings, in the order a draw reads them: an explicit "model_name" label, then a named "model" (a profile
    id, a "browse:<folder>/<file>" reference, or the section the web page filled in), then this runner's own file key -
    sd-cli excepted, which never named a file here and falls back to the default name below.
    Nothing here touches the disk - a machine with the model drive unmounted still starts, and still says what it was
    set up to draw."""
    label = _startup_name(cfg.get("model_name"))
    if label:
        return label
    picked = cfg.get("model")
    if isinstance(picked, str) and picked.strip():
        for entry in ModelBrowser._named(cfg.get("profiles")):
            if str(entry.get("id") or "") == picked.strip():
                hit = _startup_name(entry.get("path"))
                if hit:
                    return hit
        found = BROWSE_REF.match(picked.strip())
        if found:
            return _startup_name(found.group(2))
    elif isinstance(picked, dict):
        return _startup_name(picked.get("rel_path") or picked.get("path"))
    return _startup_name(cfg.get(STARTUP_FILE_KEY.get(runner, "")))


def startup_label(cfg: dict) -> str:
    """The image half of the start line: the model this server was configured for, and the program that will draw it.

    The default name on the sd-cli backend is only true of the settings that setup wrote.  A config that picked a
    different runner - a python checkpoint, a ComfyUI workflow, the synthesis worker - draws something else entirely,
    so the runner and the file it names say the label, and only a sd-cli section may answer for "backend"."""
    cfg = cfg if isinstance(cfg, dict) else {}
    runner = cfg.get("runner") if cfg.get("runner") in ALL_RUNNERS else "sd-cli"
    name = _startup_model_name(cfg, runner) or MODEL_NAME
    quant = str(cfg.get("quant") or "")
    backend = str(cfg.get("backend") or "") if runner == "sd-cli" else runner
    return f"{name} {quant} on {backend or '?'}"


def image_request(options, prompt: str, negative_prompt=None, size=None, cfg=None) -> dict:
    """The /v1/images/generations request an auto_image verdict turns into.  What the client put in
    "image_options" wins over the verdict - model, backend, steps, cfg_scale, seed, n, background, response_format
    and a negative_prompt it set itself are the client's - and the verdict only fills the words and the shape the
    client left open.  Checked here as if it had come over the wire (parse_request), so the chat path cannot
    smuggle an unchecked request into the drawing pipeline."""
    opts = options if isinstance(options, dict) else {}
    body = {"prompt": prompt, "n": 1, "response_format": "url"}
    for key in ("model", "backend", "n", "steps", "cfg_scale", "seed", "background", "response_format"):
        if opts.get(key) is not None:
            body[key] = opts[key]
    negative = opts.get("negative_prompt")
    body["negative_prompt"] = negative if negative is not None else negative_prompt
    want = opts.get("size") or usable_size(size, cfg)     # a verdict may invent a size; a client may not
    if want:
        body["size"] = want
    # whose encoder draws is the client's too, and only the client can say it: unsaid, the key is absent and the
    # synthesis settings answer -- said, it rides on into the worker, where it decides whether the learned expert
    # or the model's own encoder answers (option_flag keeps "the client said no" apart from "the client said nothing").
    asked = option_flag(opts, "use_default_encoder")
    if asked is not None:
        body["use_default_encoder"] = asked
    # whether this chapter cycle walks continuously is the client's as well: unsaid, the key is absent and the
    # synthesis settings answer (and, past them, xmoe_rw's own default of off); said, it rides into every command
    # of the turn, where it decides whether each chapter ships from the expert alone and whether the chapters
    # already drawn ship again from the newer weights.
    progressive = option_flag(opts, "progressive_rerender")
    if progressive is not None:
        body["progressive_rerender"] = progressive
    return body


def _bool_field(req: dict, key: str, default: bool = False) -> bool:
    """A switch in the request json: a json boolean, or the words "true" / "false" (form-style and node clients
    keep sending switches as strings).  Anything else is a 400 rather than a silent false, so a client that
    believes it asked for a picture is never quietly answered without one."""
    value = req.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes", "on"):
            return True
        if low in ("false", "0", "no", "off", ""):
            return False
    raise ImageRequestError(f"{key}: true or false")


def _tri_field(req: dict, key: str):
    """A switch that may be left unsaid: `_bool_field`'s reading, plus `None` for absent.

    Needed where "the client did not say" is a different answer from "the client said no", because the thing it
    switches has a default further away than this server -- an xmoe_rw worker whose own default is the learned
    expert.  A junk value is still a 400 here, where the request is checked: a silently ignored switch is how a
    settings file ends up drawing something its owner believes it turned off.
    """
    if req.get(key) is None:
        return None
    return _bool_field(req, key)


def parse_request(req: dict, cfg: dict) -> dict:
    """The fields of one /v1/images/generations request, checked.  Unknown OpenAI fields (quality, style, user,
    moderation) are accepted and ignored; an output format other than PNG is refused.  OpenAI's background:
    "transparent" keeps the model's own alpha; "opaque", "auto" or none puts the picture on white (flatten_png).
    Strata's own fields next to OpenAI's: "model" (a file from an images.browse_roots folder, or an images.profiles
    name), "backend" (which program draws it: sd-cli / sdxl_python / comfy_api), "negative_prompt", "cfg_scale",
    "steps", "size" and "auto_translate" (true: the text engine already on the card turns the words into english
    tags before the drawing program sees them, and the original words are the fallback; translate_words).  All
    optional - an OpenAI client that knows nothing about them gets its picture."""
    prompt = req.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ImageRequestError("prompt: a non-empty string")
    if len(prompt) > 16000:
        raise ImageRequestError("prompt: at most 16000 characters")
    if "\0" in prompt:
        raise ImageRequestError("prompt: no NUL characters")
    fmt = req.get("response_format") or "b64_json"
    if fmt not in ("b64_json", "url"):
        raise ImageRequestError("response_format: b64_json or url")
    out_fmt = req.get("output_format")
    if out_fmt not in (None, "png"):
        raise ImageRequestError("output_format: only png")
    background = req.get("background") or "auto"
    if background not in BACKGROUNDS:
        raise ImageRequestError("background: transparent, opaque or auto")
    w, h = parse_size(req.get("size"), int(cfg.get("max_side") or 2048))
    n = _int_field(req, "n", 1, int(cfg.get("max_n") or 4), 1)
    steps = _int_field(req, "steps", 1, 100, int(cfg.get("steps") or TURBO_STEPS))
    seed = _int_field(req, "seed", 0, 2**62, None)
    if seed is None:
        seed = random.SystemRandom().randrange(0, 2**31)
    model = _model_field(req)
    backend = req.get("backend")
    if backend is not None and (not isinstance(backend, str) or backend not in ALL_RUNNERS):
        raise ImageRequestError(f"backend: one of {', '.join(ALL_RUNNERS)}")
    negative = req.get("negative_prompt")
    if negative is not None:
        if not isinstance(negative, str):
            raise ImageRequestError("negative_prompt: a string")
        if len(negative) > 16000:
            raise ImageRequestError("negative_prompt: at most 16000 characters")
        if "\0" in negative:
            raise ImageRequestError("negative_prompt: no NUL characters")
    cfg_scale = req.get("cfg_scale")
    if cfg_scale is not None:
        if isinstance(cfg_scale, bool) or not isinstance(cfg_scale, (int, float)):
            raise ImageRequestError("cfg_scale: a number")
        if not 0.0 <= float(cfg_scale) <= CFG_SCALE_MAX:
            raise ImageRequestError(f"cfg_scale: a number from 0 to {CFG_SCALE_MAX:g}")
        cfg_scale = float(cfg_scale)
    return {"prompt": prompt, "width": w, "height": h, "n": n, "steps": steps, "seed": seed, "response_format": fmt,
            "background": background, "model": model, "backend": backend, "negative_prompt": negative,
            "cfg_scale": cfg_scale, "auto_translate": _bool_field(req, "auto_translate"),
            "use_default_encoder": _tri_field(req, "use_default_encoder"),
            "progressive_rerender": _tri_field(req, "progressive_rerender")}


def write_prompt(work: Path, prompt: str) -> Path:
    """The job's prompt as a file for sd-cli's --prompt-file, readable by this user only (#4202).  Not on the command line:
    every local account can read a process's arguments (ps, /proc/<pid>/cmdline).  Written as UTF-8 without newline
    translation and read back by sd-cli as raw bytes, so the prompt is unchanged."""
    path = work / "prompt.txt"
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8", newline="") as f:
        f.write(prompt)
    return path


def sd_cli_args(cfg: dict, job: dict, out_pattern: str, prompt_file: str) -> list[str]:
    """The sd-cli command for one job: the model card's stable-diffusion.cpp command (8 steps, CFG 1, euler, Turbo's
    sigmas, --diffusion-fa from the config's args), the prompt from `prompt_file` (write_prompt), the size, seed and
    batch count, and the config's other args."""
    cmd = [str(cfg["exe"]),
           "--diffusion-model", str(cfg["diffusion_model"]), "--vae", str(cfg["vae"]), "--llm", str(cfg["llm"]),
           "--prompt-file", prompt_file,
           "--steps", str(job["steps"]), "--cfg-scale", "1.0", "--sampling-method", "euler",
           "-W", str(job["width"]), "-H", str(job["height"])]
    if job["steps"] == TURBO_STEPS:
        cmd += ["--sigmas", str(cfg.get("sigmas") or TURBO_SIGMAS)]
    cmd += ["-s", str(job["seed"])]
    if job["n"] > 1:
        cmd += ["-b", str(job["n"])]
    cmd += ["-o", out_pattern]
    cmd += [str(a) for a in (cfg.get("args") or [])]
    model_args = []
    if cfg.get("native") is True:                   # Strata's DiT runner inside sd-cli (CUDA / HIP builds)
        model_args.append("qwen_image_2_1_native=1")
    if cfg.get("noise") == "strata":                # Strata's noise generator inside sd-cli (tools/image/sdcpp_noise)
        model_args.append("strata_noise=1")
    if cfg.get("vae_decoder") == "strata":          # Strata's VAE decoder inside sd-cli (tools/image/sdcpp_vae)
        model_args.append("strata_vae=1")
    if model_args:
        cmd += ["--model-args", ",".join(model_args)]
    return cmd


def image_env(cfg: dict, base: dict | None = None) -> dict:
    """sd-cli's environment: the libraries its backend needs (ROCm's, setup's lib_dirs) first on the search path, the
    GPU to use when the config names one, and the config's own "env"."""
    env = quiet_crash_env(dict(os.environ if base is None else base))      # ggml's backtrace starts gdb: never on a user's machine
    dirs = [str(d) for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    gpu = cfg.get("gpu")
    if gpu is not None:
        var = {"cuda": "CUDA_VISIBLE_DEVICES", "hip": "HIP_VISIBLE_DEVICES",
               "vulkan": "GGML_VK_VISIBLE_DEVICES"}.get(cfg.get("backend"))
        if var:
            # one card is "1"; a list ([1, 0], "1,0") is every one of them, in order - str() of a list is not a device list
            env[var] = ",".join(str(x).strip() for x in gpu if str(x).strip() != "") if isinstance(gpu, (list, tuple)) else str(gpu)
            if var == "CUDA_VISIBLE_DEVICES":
                env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    for k, v in (cfg.get("env") or {}).items():
        env[str(k)] = str(v)
    return env


# ------------------------------------------------------------------------------- where the models live
# The web page picks a model out of a folder the config registered ("browse_roots"); it never hands the server a path
# to take on trust.  Every name that comes back out of such a folder is resolved again and checked to still be inside
# it, so "..", a bare absolute path, and a symlink that points elsewhere are all refused (ImageRequestError, which
# the HTTP layer answers with a 400).  A folder that is not there - a drive nobody mounted - is not an error either:
# it lists as available: false, and a server whose config names only that folder still starts.
SAFE_ID = re.compile(r"^[\w.\-]+$")


def _safe_rel(value, what: str) -> str:
    """A path inside a registered folder, as the page named it: relative, "/" separated, no "." or ".." element, no
    drive letter, no NUL.  (A symlink that walks out of the folder is caught afterwards by _inside, once resolved.)"""
    if not isinstance(value, str) or not value or len(value) > 1024 or "\0" in value:
        raise ImageRequestError(f"{what}: a path inside the folder, at most 1024 characters")
    if value.startswith("/") or "\\" in value or re.match(r"^[A-Za-z]:", value):
        raise ImageRequestError(f"{what}: relative to the folder - no absolute path, no backslashes")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ImageRequestError(f'{what}: no ".", ".." or empty path element')
    return "/".join(parts)


def _inside(target: Path, base: Path) -> bool:
    """Is `target` `base` itself or something under it?  Both are resolved already, which is what makes a symlink to
    anywhere outside answer false."""
    return target == base or base in target.parents


def write_job(work: Path, obj: dict) -> Path:
    """The job of a drawing helper as JSON in a file only this user can read (#4202): every local account can read a
    process's command line, and a prompt is somebody's words."""
    path = work / "job.json"
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8",
                   newline="") as f:
        json.dump(obj, f, ensure_ascii=False)
    return path


def worker_env(cfg: dict) -> dict:
    """The environment of a python drawing helper: the card the config picked, and an allocator that grows and
    shrinks with a pipeline instead of failing on the holes a previous step left (expandable_segments)."""
    env = image_env({**cfg, "backend": "cuda", "gpu": cfg.get("gpu_index", cfg.get("gpu"))})
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return env


def _http_json(url: str, payload=None, timeout: float = 30.0) -> tuple[int, object]:
    """One GET (payload None) or one POST of `payload` as JSON -> (status, the body parsed as JSON or None).  An
    error status is a status rather than an exception: a caller has to tell a 404 from a 500."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=timeout) as r:
            body, status = r.read(), r.status
    except urllib.error.HTTPError as e:
        with e:                                   # an error answer is still a socket: close it, no ResourceWarning
            body, status = e.read(), e.code
    except OSError as e:
        raise ImageJobFailed(f"{url.split('?')[0]} could not be reached: {e}") from e
    if not body:
        return status, None
    try:
        return status, json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return status, None


def _http_get(url: str, timeout: float = 60.0) -> tuple[int, bytes]:
    """One GET that answers with bytes (ComfyUI's /view).  As above: an error status is returned, not raised."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        with e:
            return e.code, e.read()
    except OSError as e:
        raise ImageJobFailed(f"{url.split('?')[0]} could not be reached: {e}") from e


# A ComfyUI workflow is plain JSON with holes left for the request: "{{prompt}}", "{{steps}}", ...  A string that is
# nothing but one placeholder takes the value itself, so a size stays a number (a node wants 1024, not "1024");
# a placeholder inside a longer string is replaced where it sits.
PLACEHOLDER_KEYS = ("prompt", "negative_prompt", "seed", "steps", "cfg_scale", "width", "height")
WHOLE_PLACEHOLDER = re.compile(r"^\{\{(\w+)\}\}$")


def fill_placeholders(obj, values: dict):
    """`obj` with every {{...}} placeholder of `values` filled in, recursively."""
    if isinstance(obj, str):
        whole = WHOLE_PLACEHOLDER.match(obj)
        if whole and whole.group(1) in values:
            return values[whole.group(1)]
        out = obj
        for key in PLACEHOLDER_KEYS:
            if "{{" + key + "}}" in out:
                out = out.replace("{{" + key + "}}", str(values.get(key, "")))
        return out
    if isinstance(obj, list):
        return [fill_placeholders(v, values) for v in obj]
    if isinstance(obj, dict):
        return {k: fill_placeholders(v, values) for k, v in obj.items()}
    return obj


def _scale_of(job: dict, cfg: dict) -> float:
    """CFG guidance for a job: what the request asked for, else the root/profile default, else 5.0.  One place, so
    the sd-cli, python and ComfyUI paths all read guidance the same way."""
    for raw in (job.get("cfg_scale"), cfg.get("cfg_scale")):
        if raw is not None:
            try:
                return float(raw)
            except (TypeError, ValueError):
                continue
    return 5.0


NESTED_PATH_KEYS = ("path", "python", "worker", "out_dir", "exe", "diffusion_model", "vae", "llm", "checkpoint",
                    "workflow")


def absolute_paths(cfg: dict, here: str = ".") -> dict:
    """Every folder and file a config names, made absolute against `here` (the run config's own folder), so a
    browser root works however the server was started.  Only browse_roots / profiles entries are touched below
    the top level; a URL ("base_url") and everything else are left exactly as written."""
    def one(value):
        return (os.path.abspath(os.path.join(here, value))
                if isinstance(value, str) and value and not os.path.isabs(value) else value)
    out = dict(cfg)
    for key in ("browse_roots", "profiles"):
        if out.get(key):
            def deep(e):
                return {k: (one(v) if k in NESTED_PATH_KEYS else v) for k, v in e.items()} if isinstance(e, dict) else e
            entries = out[key]
            # a profiles mapping keeps its shape (the key is the model's name); a bare "name": "<path>" is itself a path
            if key == "profiles" and isinstance(entries, dict):
                out[key] = {name: (deep(section) if isinstance(section, dict) else one(section))
                            for name, section in entries.items()}
            else:
                out[key] = [deep(e) for e in entries]
    return out


class ModelBrowser:
    """The model folders and named models one server offers, and the choice a request's "model" / "backend" makes.

    A request names its model in one of the shapes GET /v1/images/browse handed it: "browse:<root>:<path inside>",
    or {"root": <root>, "rel_path": <path>}; or a name from "images.profiles"; or nothing at all, which is this
    server's own model exactly as before.  Nothing is opened or scanned until somebody asks, and a folder on a
    drive that is not mounted simply lists as unavailable."""

    def __init__(self, roots=None, profiles=None, default_backend: str = "sd-cli",
                 defaults: dict | None = None, default_model: str | None = None, log=None):
        self.roots, self.profiles = {}, {}
        for raw in roots or []:
            node = self._node(raw, "images.browse_roots")
            if node["id"] in self.roots:
                raise ValueError(f'images.browse_roots: "{node["id"]}" registered twice')
            self.roots[node["id"]] = node
        for i, raw in enumerate(self._named(profiles)):
            node = self._node(raw, f"images.profiles[{i}]")
            self.profiles[node["id"]] = node
        if default_backend not in ALL_RUNNERS:
            raise ValueError(f'images "runner" must be one of {", ".join(ALL_RUNNERS)}, not {default_backend!r}')
        self.default_backend, self.defaults = default_backend, dict(defaults or {})
        self.default_model, self.log = default_model, log

    def __bool__(self) -> bool:
        """False when the config registered nothing: then a request's "model" is ignored, as it always was."""
        return bool(self.roots or self.profiles)

    @staticmethod
    def _named(profiles) -> list:
        """Named models, whichever way the config wrote them: a list of sections, or a mapping where the key is the
        name ("illustrious": "<path>", or "illustrious": {...})."""
        if isinstance(profiles, dict):
            return [{**raw, "id": name} if isinstance(raw, dict) else {"id": name, "path": raw}
                    for name, raw in profiles.items()]
        return list(profiles or [])

    @staticmethod
    def _node(raw, where: str) -> dict:
        """One browse_roots / profiles entry, checked while the server starts: a typo in the config is a startup
        message, not a 400 on every request.  "backend" names the runner only when it is one of RUNNERS (a plain
        sd-cli section uses that key for its ggml backend); "default_backend" always does."""
        if not isinstance(raw, dict):
            raise ValueError(f"{where}: a {{...}} section")
        ident = raw.get("id") or raw.get("name")
        if not isinstance(ident, str) or not SAFE_ID.match(ident):
            raise ValueError(f'{where}: an "id" of letters, digits, ".", "-", "_"')
        if not isinstance(raw.get("path"), str) or not raw["path"]:
            raise ValueError(f'{where} [{ident}]: needs a "path"')
        backend = raw.get("default_backend")
        if backend is None and raw.get("backend") in ALL_RUNNERS:
            backend = raw["backend"]
        if backend is not None and backend not in ALL_RUNNERS:
            raise ValueError(f'{where} [{ident}]: "default_backend" must be one of {", ".join(ALL_RUNNERS)}')
        exts = raw.get("extensions")
        if exts is not None and (not isinstance(exts, (list, tuple)) or not exts
                                 or not all(isinstance(e, str) and e.startswith(".") for e in exts)):
            raise ValueError(f'{where} [{ident}]: "extensions" is a list of extensions that start with "."')
        return {**raw, "id": ident, "path": Path(raw["path"]), "runner": backend,
                "extensions": tuple(str(e).lower() for e in (exts or DEFAULT_EXTENSIONS))}

    def _dir(self, entry: dict) -> Path | None:
        """A registered folder, resolved - or None when it is not there (a drive nobody mounted, a folder deleted
        since the config was written).  Never an exception: the server has to start either way."""
        try:
            base = entry["path"].expanduser().resolve()
        except OSError:
            return None
        return base if base.is_dir() else None

    def list_roots(self) -> list[dict]:
        """What the page may look through: an id, a label, whether it is there, and what it offers.  No path is in
        it - the page never needs to know where anything lives."""
        return [{"id": e["id"], "label": e.get("label") or e["id"], "available": self._dir(e) is not None,
                 "default_backend": e["runner"] or self.default_backend, "extensions": list(e["extensions"])}
                for e in self.roots.values()]

    @staticmethod
    def ref(model) -> tuple[str | None, str | None]:
        """(root, path inside it) for a request's "model", or (None, None) when it names no browsed file."""
        if isinstance(model, dict):
            return model.get("root"), model.get("rel_path")
        if isinstance(model, str):
            found = BROWSE_REF.match(model)
            if found:
                return found.group(1), found.group(2)
        return None, None

    def pick(self, model=None, backend: str | None = None) -> dict:
        """Which program draws this request and with which config: the request's own "backend" first, then the
        folder or profile it picked, then the picked file's extension, then this server's default.  A name that
        does not resolve is an ImageRequestError (a 400); with no folders and no profiles registered "model" is
        ignored and the server's own model draws, exactly as it always did."""
        root_id, rel = self.ref(model)
        entry = path = label = None
        if backend is not None and backend not in ALL_RUNNERS:
            raise ImageRequestError(f"backend: one of {', '.join(ALL_RUNNERS)}")
        if root_id is not None:
            entry = self.roots.get(root_id)
            if entry is None:
                raise ImageRequestError(f'model: "{root_id}" is not a folder this server offers')
            base = self._dir(entry)
            if base is None:
                raise ImageRequestError(f'model: the "{entry.get("label") or root_id}" folder is not available')
            target = (base / _safe_rel(rel, "model.rel_path")).resolve()
            if not _inside(target, base) or not target.is_file():
                raise ImageRequestError("model: that file is not inside the folder it was picked from")
            path, label = target, f'{entry.get("label") or root_id}/{rel}'
        elif isinstance(model, str) and self.profiles and model != self.default_model:
            entry = self.profiles.get(model)
            if entry is None:
                raise ImageRequestError(f'model: "{model}" is not a model this server offers')
            try:
                target = entry["path"].expanduser().resolve()
            except OSError:
                target = None
            if target is None or not target.is_file():
                raise ImageRequestError(f'model: "{model}" is not there at the moment')
            path, label = target, entry.get("label") or model
        cfg = {**self.defaults, **(entry or {})}
        guess = BACKEND_BY_EXT.get(path.suffix.lower()) if path is not None else None
        chosen = backend or (entry or {}).get("runner") or guess or self.default_backend
        cfg["runner"] = chosen                     # what a per-job GPU policy has to reason about
        if path is not None:
            cfg[{"sd-cli": "diffusion_model", "sdxl_python": "checkpoint",
                 "comfy_api": "workflow", JIT_RUNNER: "checkpoint"}[chosen]] = str(path)
        return {"backend": chosen, "path": str(path) if path is not None else None,
                "label": label or self.defaults.get("model_name") or MODEL_NAME, "root": root_id, "cfg": cfg}

    def browse(self, root_id: str | None = None, subpath: str = "") -> dict:
        """One directory of one registered folder: its sub-directories, the model files in it, the way back up and
        the crumbs to where we are.  ONE level (os.scandir, never recursive): a models folder can hold thousands of
        files, and the page filters the ones it was given."""
        if not self.roots:
            raise ImageRequestError("browse: this server has no images.browse_roots folders")
        if root_id is None:
            entry = next((e for e in self.roots.values() if self._dir(e) is not None), None)
            entry = entry or next(iter(self.roots.values()))
        else:
            entry = self.roots.get(root_id)
            if entry is None:
                raise ImageRequestError(f'browse: "{root_id}" is not a folder this server offers')
        base = self._dir(entry)
        out = {"roots": self.list_roots(), "root": entry["id"], "label": entry.get("label") or entry["id"],
               "available": base is not None, "subpath": "", "parent_subpath": None, "breadcrumbs": [],
               "dirs": [], "files": [], "extensions": list(entry["extensions"]), "truncated": False,
               "limit": BROWSE_LIMIT}
        if base is None:                                  # a drive nobody mounted: an empty listing, not an error
            return out
        rel, target = "", base
        if subpath not in (None, ""):
            rel = _safe_rel(subpath, "subpath")
            target = (base / rel).resolve()
            if not _inside(target, base) or not target.is_dir():
                raise ImageRequestError("browse: that folder is not inside the folder it was picked from")
        parts = rel.split("/") if rel else []
        out["subpath"] = rel
        out["parent_subpath"] = "/".join(parts[:-1]) if len(parts) > 1 else ("" if parts else None)
        out["breadcrumbs"] = [{"label": out["label"], "subpath": ""}] + \
            [{"label": parts[i], "subpath": "/".join(parts[:i + 1])} for i in range(len(parts))]
        dirs, files, truncated = [], [], False
        try:
            with os.scandir(target) as found:
                for e in found:
                    try:
                        if e.name.startswith("."):
                            continue
                        where = (rel + "/" + e.name) if rel else e.name
                        if e.is_dir():
                            dirs.append({"name": e.name, "rel_path": where,
                                         "mtime": round(e.stat(follow_symlinks=False).st_mtime, 3)})
                            continue
                        suffix = Path(e.name).suffix.lower()
                        if suffix not in entry["extensions"]:
                            continue
                        st = e.stat(follow_symlinks=False)
                        files.append({"name": e.name, "rel_path": where, "size_bytes": st.st_size,
                                      "mtime": round(st.st_mtime, 3),
                                      "suggested_backend": BACKEND_BY_EXT.get(suffix, self.default_backend)})
                    except OSError:                     # it vanished between the listing and its stat
                        continue
                    if len(dirs) + len(files) >= BROWSE_LIMIT:
                        truncated = True
                        break
        except OSError as err:
            raise ImageRequestError(f"browse: that folder could not be read ({err.strerror or err})") from err
        out["dirs"] = sorted(dirs, key=lambda d: d["name"].casefold())
        out["files"] = sorted(files, key=lambda f: f["name"].casefold())
        out["truncated"] = truncated
        return out


# ------------------------------------------------------------------------------- the model's transparency
# Qwen-Image-2.1's VAE decodes RGBA: the model leaves some backgrounds transparent, with a flat key colour (often
# purple) under alpha 0.  By default the picture is put on white and written as an 8-bit RGB PNG; every chunk other
# than IHDR / IDAT (sd-cli's "parameters" text above all) is copied byte for byte.  background: "transparent" keeps
# sd-cli's PNG unchanged.
BACKGROUNDS = ("auto", "opaque", "transparent")
PNG_SIG = b"\x89PNG\r\n\x1a\n"
FLATTEN_ZLIB_LEVEL = 6      # 1024x1024: 0.03 s, 1536x1024: 0.14 s to encode, the smallest file of levels 1/3/6


def _png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    """[(type, the whole chunk's bytes)] of a PNG; ValueError on anything malformed."""
    import struct
    import zlib
    if data[:8] != PNG_SIG:
        raise ValueError("not a PNG")
    out, i = [], 8
    while i < len(data):
        if i + 12 > len(data):
            raise ValueError("truncated chunk")
        n = struct.unpack(">I", data[i:i + 4])[0]
        end = i + 12 + n
        if end > len(data):
            raise ValueError("truncated chunk")
        t = data[i + 4:i + 8]
        if struct.unpack(">I", data[end - 4:end])[0] != zlib.crc32(data[i + 4:end - 4]) & 0xFFFFFFFF:
            raise ValueError(f"bad CRC in {t!r}")
        out.append((t, data[i:end]))
        i = end
        if t == b"IEND":
            break
    if not out or out[0][0] != b"IHDR" or out[-1][0] != b"IEND":
        raise ValueError("no IHDR / IEND")
    return out


def _rgba_pixels(data: bytes, w: int, h: int, cs):
    """The RGBA pixels as a uint8 array [h, w, 4]: Pillow when it imports, else zlib + numpy (PNG filters undone
    row by row; Average / Paeth rows go pixel by pixel, about 1-3 s for a large picture)."""
    import numpy as np
    try:
        import io
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            if im.mode == "RGBA":
                a = np.asarray(im)
                if a.shape == (h, w, 4):
                    return a
    except Exception:  # noqa: BLE001 - a missing or broken Pillow: the fallback below
        pass
    import zlib
    raw = zlib.decompress(b"".join(c[8:-4] for t, c in cs if t == b"IDAT"))
    stride = w * 4
    if len(raw) != h * (1 + stride):
        raise ValueError("IDAT size")
    rows = np.frombuffer(raw, np.uint8).reshape(h, 1 + stride)
    out = np.zeros((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    for y in range(h):
        f, line = int(rows[y, 0]), rows[y, 1:].astype(np.int32)
        if f == 0:
            cur = line
        elif f == 1:
            cur = np.cumsum(line.reshape(w, 4), axis=0).reshape(-1) & 255
        elif f == 2:
            cur = (line + prev) & 255
        elif f in (3, 4):
            ln, pv = line.tolist(), prev.tolist()
            cl = [0] * stride
            for x in range(stride):
                a = cl[x - 4] if x >= 4 else 0
                b = pv[x]
                if f == 3:
                    cl[x] = (ln[x] + ((a + b) >> 1)) & 255
                else:
                    c = pv[x - 4] if x >= 4 else 0
                    p = a + b - c
                    pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                    cl[x] = (ln[x] + (a if pa <= pb and pa <= pc else (b if pb <= pc else c))) & 255
            cur = np.array(cl, np.int32)
        else:
            raise ValueError(f"PNG filter {f}")
        out[y] = cur
        prev = cur
    return out.reshape(h, w, 4)


def png_has_alpha(data: bytes) -> bool:
    """An alpha channel by the IHDR's colour type (4 grey + alpha, 6 RGBA); False for anything unreadable."""
    return len(data) > 25 and data[:8] == PNG_SIG and data[12:16] == b"IHDR" and data[25] in (4, 6)


def flatten_png(data: bytes) -> bytes:
    """An 8-bit RGBA PNG -> the same picture on white as an 8-bit RGB PNG (round(rgb * a + 255 * (1 - a)), a in
    [0, 1]), every chunk other than IHDR / IDAT copied byte for byte.  Any other PNG comes back unchanged.
    Raises on a malformed PNG (the caller then keeps the original)."""
    import struct
    import zlib

    import numpy as np
    cs = _png_chunks(data)
    w, h, depth, ctype, comp, filt, inter = struct.unpack(">IIBBBBB", cs[0][1][8:21])
    if ctype != 6 or depth != 8:
        return data                                  # RGB (or anything else): nothing to flatten
    if comp or filt or inter:
        raise ValueError("unsupported PNG layout")
    rgba = _rgba_pixels(data, w, h, cs)
    a = rgba[..., 3:4].astype(np.float64) / 255.0
    rgb = np.floor(rgba[..., :3].astype(np.float64) * a + 255.0 * (1.0 - a) + 0.5)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    raw = np.concatenate([np.zeros((h, 1), np.uint8), rgb.reshape(h, w * 3)], axis=1).tobytes()   # filter 0 rows

    def chunk(t: bytes, d: bytes) -> bytes:
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    out, idat_done = [PNG_SIG], False
    for t, c in cs:
        if t == b"IHDR":
            out.append(chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)))
        elif t == b"IDAT":
            if not idat_done:
                out.append(chunk(b"IDAT", zlib.compress(raw, FLATTEN_ZLIB_LEVEL)))
                idat_done = True
        else:
            out.append(c)                            # tEXt "parameters", IEND, ...: byte for byte
    return b"".join(out)


TIMING = re.compile(r"(get_learned_condition|sampling|decode_first_stage) completed, taking ([0-9]+(?:\.[0-9]+)?) ?(ms|s)\b")


def log_figures(log: str) -> dict:
    """The job's stage times from sd-cli's log: text_encode_ms, sampling_s, vae_decode_s (the last of each line).
    stable-diffusion.cpp 2988060 (the pinned commit) prints seconds for all three ("taking 0.70s"); the "N ms" form is
    read as well."""
    out = {}
    for stage, num, unit in TIMING.findall(log):
        secs = float(num) / 1000 if unit == "ms" else float(num)
        key, val = {"get_learned_condition": ("text_encode_ms", secs * 1000), "sampling": ("sampling_s", secs),
                    "decode_first_stage": ("vae_decode_s", secs)}[stage]
        out[key] = round(val, 3)
    return out


def need_mib(cfg: dict, width: int, height: int) -> int:
    """The GPU memory an image job is planned with: the three model files plus the working buffers (about 2 GiB plus
    4 GiB per megapixel at Turbo's settings; the 780M baseline peaked 7.4 GB over the weights at 1024x1024 on HIP);
    the config's "need_mib" overrides it."""
    if cfg.get("need_mib"):
        return int(cfg["need_mib"])
    files = 0
    for k in ("diffusion_model", "vae", "llm", "model_path"):
        try:
            files += Path(cfg[k]).stat().st_size
        except (OSError, KeyError, TypeError):
            pass
    work = (2 << 30) + int(4 * (1 << 30) * width * height / (1024 * 1024))
    return (files + work) >> 20


class ImageGen:
    """One sd-cli process per request, one request at a time (the service's turn, gpu_turn)."""

    def __init__(self, cfg: dict, log=None):
        self.cfg = dict(cfg)
        policy = self.cfg.get("gpu_policy") or "auto"
        if policy not in POLICIES:
            raise ValueError(f'images "gpu_policy" must be one of {", ".join(POLICIES)}, not {policy!r}')
        reload = self.cfg.get("reload") or "lazy"
        if reload not in ("lazy", "eager"):
            raise ValueError(f'images "reload" must be lazy or eager, not {reload!r}')
        # which program draws by default; "browse_roots" / "profiles" (ModelBrowser) let one server offer sd-cli,
        # python checkpoints and ComfyUI workflows at the same time, so the four sd-cli keys below are only needed
        # by a plain config, which has nothing else to draw with
        self.runner = self.cfg.get("runner") or "sd-cli"
        if self.runner not in ALL_RUNNERS:
            raise ValueError(f'images "runner" must be one of {", ".join(ALL_RUNNERS)}, not {self.runner!r}')
        self.plain = not self.cfg.get("browse_roots") and not self.cfg.get("profiles")
        needed = {"sd-cli": ("exe", "diffusion_model", "vae", "llm"), "sdxl_python": ("checkpoint",),
                  "comfy_api": ("base_url", "workflow")}.get(self.runner, ()) if self.plain else ()
        for k in needed:
            if not isinstance(self.cfg.get(k), str) or not self.cfg[k]:
                raise ValueError(f'the config\'s "images" section needs "{k}" (run setup with --images again)')
        if self.cfg.get("noise", "sdcpp") not in NOISES:
            raise ValueError(f'images "noise" must be one of {", ".join(NOISES)}, not {self.cfg["noise"]!r}')
        if self.cfg.get("vae_decoder", "sdcpp") not in VAE_DECODERS:
            raise ValueError(f'images "vae_decoder" must be one of {", ".join(VAE_DECODERS)}, '
                             f'not {self.cfg["vae_decoder"]!r}')
        self.policy, self.reload = policy, reload
        self.model = self.cfg.get("model_name") or MODEL_NAME
        self.log = log
        out = self.cfg.get("out_dir")
        self.dir = Path(out) if out else Path(tempfile.mkdtemp(prefix="strata-images-"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_files = int(self.cfg.get("keep_files") or 64)
        # one drawer at a time even when the service's turn is not taken; reentrant because an l2_demote GPU turn
        # holds it across the whole job (the tier steps down, the child draws, the tier goes back)
        self.lock = threading.RLock()
        self.totals = {"images": 0, "jobs": 0, "seconds": 0.0, "failed": 0}
        self.last = None                           # the last job's figures (/v1/status)
        self.progress = None                       # (step, steps) of the running job
        # the folders the web page may look through and the named models it may pick (empty: nothing to browse,
        # every request draws with this config's own runner and model)
        self.browser = ModelBrowser(cfg.get("browse_roots"), cfg.get("profiles"), default_backend=self.runner,
                                    defaults=cfg, default_model=self.model, log=self.log)
        # the third kind of draw: xmoe_rw growing its own read-write slots out of this vessel's hidden states.
        # Off unless the config names a checkout that really holds the worker. The two callables below are not
        # methods of this class - they are what the server injects, because only the server can speak to the
        # engine: `tap_probe` runs one request whose only purpose is to leave a tap behind, `seed_ask` borrows
        # a sentence of the vessel's own vocabulary for the very first bootstrap.
        self.jit = jit_settings(self.cfg)
        self.jit_ready = jit_enabled(self.jit)
        self.tap_probe = None
        self.seed_ask = None
        # The one synthesis worker this server keeps standing between turns, when a background strategy asked for
        # one (jit_hatch / jit_park).  Under "inline" - the strategy every settings file has meant so far - nothing
        # is ever held here and a worker still ends with its turn.  The lock is what stops two requests that arrive
        # in the same moment from both planting one; no close() is ever called under it.
        self.jit_holder = None
        self.jit_holder_lock = threading.Lock()

    def missing(self) -> list[str]:
        """The sd-cli files this config points at but that are not on disk (a startup warning, nothing more).  Empty
        for a server that draws with python or ComfyUI, or that offers browsed models: it has no sd-cli defaults to
        be missing."""
        if self.runner != "sd-cli" or not self.plain:
            return []
        return [self.cfg[k] for k in ("exe", "diffusion_model", "vae", "llm") if not Path(self.cfg[k]).exists()]

    def noise_problem(self, cfg: dict | None = None) -> str | None:
        """NOISE_MISSING when the config says "noise": "strata" and the sd-cli it runs was not built with Strata's noise
        generator (its BUILD.json, written by setup, has no "noise" stamp); else None.  Without this the arg would be
        ignored and the picture would quietly get stable-diffusion.cpp's noise."""
        cfg = cfg or self.cfg
        if (cfg.get("runner") or "sd-cli") != "sd-cli" or cfg.get("noise") != "strata":
            return None
        if not cfg.get("exe"):
            return NOISE_MISSING
        try:
            meta = json.loads(Path(cfg["exe"]).with_name("BUILD.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return NOISE_MISSING
        return None if isinstance(meta, dict) and meta.get("noise") else NOISE_MISSING

    def vae_problem(self, cfg: dict | None = None) -> str | None:
        """VAE_BACKEND when the config says "vae_decoder": "strata" for a backend that has no such decoder (Vulkan,
        CPU), VAE_MISSING when the sd-cli it runs was not built with it (no "vae_decoder" stamp in its BUILD.json);
        else None.  Without this sd-cli would ignore the arg and decode with stable-diffusion.cpp's decoder."""
        cfg = cfg or self.cfg
        if (cfg.get("runner") or "sd-cli") != "sd-cli" or cfg.get("vae_decoder") != "strata":
            return None
        if cfg.get("backend") not in VAE_DECODER_BACKENDS:
            return VAE_BACKEND.format(backend=cfg.get("backend") or "another backend")
        if not cfg.get("exe"):
            return VAE_MISSING
        try:
            meta = json.loads(Path(cfg["exe"]).with_name("BUILD.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return VAE_MISSING
        return None if isinstance(meta, dict) and meta.get("vae_decoder") else VAE_MISSING

    def _say(self, text: str) -> None:
        print(f"[strata] {text}", flush=True)
        if self.log is not None:
            try:
                self.log.write(f"[images] {text}\n")
                self.log.flush()
            except (OSError, ValueError):
                pass

    def _prune(self) -> None:
        """Keep the newest keep_files PNGs of response_format url (the oldest go)."""
        files = sorted((p for p in self.dir.glob("*.png") if FILE_NAME.match(p.name)), key=lambda p: p.stat().st_mtime)
        for p in files[:max(0, len(files) - self.keep_files)]:
            with contextlib.suppress(OSError):
                p.unlink()

    def file(self, name: str) -> Path | None:
        """A stored image (response_format url) by its name, or None."""
        if not FILE_NAME.match(name or ""):
            return None
        p = self.dir / name
        return p if p.is_file() else None

    def run(self, job: dict, cancel: threading.Event | None = None) -> tuple[list[bytes], dict]:
        """Draw `job` (parse_request's dict) -> (the PNG bytes in order, figures).  The caller holds the turn.
        pick_model says which program draws: stable-diffusion.cpp's sd-cli, a python worker with a single-file
        checkpoint, or somebody's ComfyUI.  ImageJobFailed when it fails, times out or is cancelled."""
        runner, cfg = self.pick_model(job)
        if runner == JIT_RUNNER:
            return self._run_jit(job, cancel, cfg)
        if runner == "sdxl_python":
            return self._run_sdxl_python(job, cancel, cfg)
        if runner == "comfy_api":
            return self._run_comfy_api(job, cancel, cfg)
        return self._run_sd_cli(job, cancel, cfg)

    def pick_model(self, job: dict) -> tuple[str, dict]:
        """(runner, settings) for this job: the request's "model" / "backend" over the config's defaults, decided
        once and left on the job, so the GPU turn and the runner are never two different answers."""
        if job.get("runner"):
            return job["runner"], job["cfg"]
        picked = self.browser.pick(job.get("model"), job.get("backend"))
        job["runner"], job["cfg"] = picked["backend"], picked["cfg"]
        job["model_path"], job["model_label"], job["model_root"] = picked["path"], picked["label"], picked["root"]
        if job["runner"] == JIT_RUNNER and not job["cfg"].get("gpu_policy"):
            # A synthesis turn steps the 5070 down and back around itself, and it asks the engine for a tap while an
            # answer is still being decoded.  Every other runner takes the inference fifo for its whole draw, which
            # on a solo box is held by that very answer - so the ask could never be granted and the tap probe would
            # sit until it timed out.  The synthesis runner therefore always draws under "l2_demote".
            job["cfg"]["gpu_policy"] = "l2_demote"
        return job["runner"], job["cfg"]

    @staticmethod
    def _sweep(work: Path) -> None:
        """A finished job's scratch folder: its files and then the folder."""
        with contextlib.suppress(OSError):
            for p in work.iterdir():
                with contextlib.suppress(OSError):
                    p.unlink()
            work.rmdir()

    def _child(self, cmd: list[str], env: dict, work: Path, logf: Path, job: dict, cfg: dict, what: str,
               cancel: threading.Event | None = None) -> tuple[float, str, str | None, int]:
        """One drawing process in the job's folder, its output copied into `logf` and watched for the progress bar
        (STEP_LINE), so /v1/status can say how far along a picture is.  -> (seconds, the log, why it did not finish,
        the exit code); reading the pictures is the caller's, and so is tidying up."""
        timeout = float(cfg.get("timeout_s") or 3600)
        t0 = time.monotonic()
        self.progress = (0, job["steps"])
        proc = None
        try:
            with self.lock:
                with open(logf, "w", encoding="utf-8", errors="replace") as lf:
                    try:
                        from serve import lifeline
                        proc = lifeline.popen(cmd, "image", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                              stdin=subprocess.DEVNULL, env=env, cwd=str(work), text=True,
                                              errors="replace", bufsize=1)
                    except OSError as e:
                        raise ImageJobFailed(f"{what} did not start ({cmd[0]}): {e}") from e
                    why = None

                    def pump():
                        for line in proc.stdout:
                            lf.write(line)
                            m = STEP_LINE.search(line)
                            if m:
                                self.progress = (int(m.group(1)), int(m.group(2)))
                    reader = threading.Thread(target=pump, daemon=True)
                    reader.start()
                    while proc.poll() is None:
                        if cancel is not None and cancel.is_set():
                            why = "cancelled (the client left)"
                        elif time.monotonic() - t0 > timeout:
                            why = f"it ran past timeout_s ({timeout:g} s)"
                        if why:
                            proc.kill()
                            break
                        time.sleep(0.2)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=30)
                    reader.join(timeout=10)
        finally:
            self.progress = None
        secs = time.monotonic() - t0
        return secs, logf.read_text(encoding="utf-8", errors="replace"), why, proc.returncode

    def _finished(self, images: list[bytes], job: dict, cfg: dict, secs: float,
                  extra: dict | None = None) -> tuple[list[bytes], dict]:
        """What every runner reports about its job, then the put-it-on-white pass and the running totals."""
        figures = {"seconds": round(secs, 2), "steps": job["steps"], "n": job["n"],
                   "size": f"{job['width']}x{job['height']}", "seed": job["seed"],
                   "backend": cfg.get("backend"), "quant": cfg.get("quant"), "runner": job.get("runner")}
        if job.get("model_label"):
            figures["model"] = job["model_label"]
        if job.get("l2"):
            figures["l2"] = job["l2"]
        if extra:
            figures.update(extra)
        if job.get("background", "auto") != "transparent":
            t1 = time.monotonic()
            flat = [self._flatten(png) for png in images]
            images = [png for png, _ in flat]
            job["alpha_kept"] = any(kept for _, kept in flat)     # a picture went out with its alpha after all
            figures["flatten_s"] = round(time.monotonic() - t1, 3)
        self.totals["jobs"] += 1
        self.totals["images"] += job["n"]
        self.totals["seconds"] += secs
        self.last = figures
        return images, figures

    def _harvest(self, work: Path, outs: list[Path], secs: float, log: str, why: str | None, code: int,
                 job: dict, cfg: dict, what: str) -> list[bytes]:
        """The end of a child-process job: the pictures, or a failure that carries the end of its log.  The scratch
        folder goes either way."""
        try:
            if why or code != 0 or not all(p.is_file() for p in outs):
                self.totals["failed"] += 1
                tail = "\n".join(log.strip().splitlines()[-12:])
                note = why or (f"{what} exited with code {code}" if code else f"{what} wrote no image")
                self._say(f"image job failed: {note}\n{tail}")
                raise ImageJobFailed(f"{note}; the end of its log:\n{tail}")
            return [p.read_bytes() for p in outs]
        finally:
            self._sweep(work)

    def _run_sd_cli(self, job: dict, cancel: threading.Event | None, cfg: dict):
        work = Path(tempfile.mkdtemp(prefix="job-", dir=self.dir))
        problem = self.noise_problem(cfg) or self.vae_problem(cfg)
        if problem:
            self._sweep(work)
            self.totals["failed"] += 1
            raise ImageJobFailed(problem)
        pattern = str(work / "img_%d.png")
        try:
            cmd = sd_cli_args(cfg, job, pattern, str(write_prompt(work, job["prompt"])))
        except BaseException:                       # the prompt file was not made: nothing else is in the folder yet
            self._sweep(work)
            raise
        outs = [work / f"img_{i}.png" for i in range(job["n"])]
        secs, log, why, code = self._child(cmd, image_env(cfg), work, work / "sd-cli.log", job, cfg,
                                           "sd-cli", cancel)
        images = self._harvest(work, outs, secs, log, why, code, job, cfg, "sd-cli")
        return self._finished(images, job, cfg, secs, log_figures(log))

    def _run_sdxl_python(self, job: dict, cancel: threading.Event | None, cfg: dict):
        """A single-file checkpoint (`.safetensors` / `.ckpt`) through terminal/serve/sdxl_worker.py: diffusers
        reads the one file, draws on the card the root picked, and writes the PNGs into the job folder."""
        ck = job.get("model_path") or cfg.get("checkpoint")
        if not ck:
            self.totals["failed"] += 1
            raise ImageJobFailed('a python draw needs a checkpoint: pick a ".safetensors" or ".ckpt" file in the '
                                 'model browser, or give the "images" settings a "checkpoint"')
        work = Path(tempfile.mkdtemp(prefix="job-", dir=self.dir))
        payload = {"prompt": job["prompt"], "negative_prompt": job.get("negative_prompt") or "",
                   "width": job["width"], "height": job["height"], "steps": job["steps"],
                   "cfg_scale": _scale_of(job, cfg), "seed": job["seed"], "n": job["n"], "checkpoint": str(ck),
                   "dtype": cfg.get("dtype"), "scheduler": cfg.get("scheduler")}
        try:
            job_file = write_job(work, payload)
        except BaseException:
            self._sweep(work)
            raise
        cmd = [str(cfg.get("python") or sys.executable),
               str(cfg.get("worker") or Path(__file__).with_name("sdxl_worker.py")),
               "--job", str(job_file), "--out", str(work)]
        outs = [work / f"img_{i}.png" for i in range(job["n"])]
        secs, log, why, code = self._child(cmd, worker_env(cfg), work, work / "sdxl.log", job, cfg,
                                           "the SDXL worker", cancel)
        images = self._harvest(work, outs, secs, log, why, code, job, cfg, "the SDXL worker")
        return self._finished(images, job, cfg, secs, log_figures(log))

    def _run_jit(self, job: dict, cancel: threading.Event | None, cfg: dict):
        """xmoe_rw's own synthesis, the way it is actually grown: one standing worker, NDJSON from its first
        heartbeat to the finished picture.  Nothing was started early here, so the tap is taken first - one token of
        the picture's own words through the very same request line - and the worker is then asked in exactly the
        order a Think-parallel turn asks it: a status check, pre_evolve and the answer that it took the cold slots,
        then finalize_and_render.  This is what a synthesis turn falls back to when the prefill left no rows to catch,
        and what a plain POST /v1/images/generations with "backend": "xmoe_rw_jit" takes.  No "--request" child is
        spawned for it any more, and that is the whole point: the one-shot form answers a single oneshot command,
        so the grow it does inside itself is invisible - pre_evolve is never asked, the caller never hears that any
        of it happened, and the picture comes out of slots nobody can tell whether they grew."""
        s = self.jit
        if not jit_enabled(s):
            self.totals["failed"] += 1
            raise ImageJobFailed('backend "xmoe_rw_jit" needs an xmoe_rw checkout: give the "images" settings an '
                                 '"xmoe_rw_dir" (or XMOE_RW_DIR, or "auto" for the xmoe_rw bundled in this repo) '
                                 'that holds src/xmoe_rw/workers/jit_image_worker.py')
        ck = jit_checkpoint(cfg, job)
        if not ck:
            self.totals["failed"] += 1
            raise ImageJobFailed('a synthesis draw needs a checkpoint: pick a ".safetensors" in the model browser, '
                                 'or give the "images" settings an "xmoe_rw_checkpoint"')
        probe = self.tap_probe
        if not callable(probe):
            self.totals["failed"] += 1
            raise ImageJobFailed(TAP_NO_ENGINE)
        work = Path(tempfile.mkdtemp(prefix="job-", dir=self.dir))
        tap = jit_tap_dir(self)
        worker = None
        # Does this turn's strategy want its worker afterwards?  Only one that matures a fork between turns: "inline"
        # has nothing left to learn once the picture is out, and its per-turn worker - this folder, gone with the
        # harvest - is the shape every server has always had.
        keep = jit_resident(jit_config(cfg, s, job))
        out = work / "out.png"
        try:
            # (pre, post, why) from the server's probe; a probe that only ever answered (pre, post) - every harness
            # that predates the reason, and any third-party wiring - is still read correctly, and gets the cache
            # answer it always got.
            got = probe(str(ck), job["prompt"], str(tap), s["cold"], s["taplayer"])
            pre, post, why = (list(got) + [None, TAP_CACHE_HIT])[:3] if isinstance(got, (tuple, list)) else (
                got, None, TAP_CACHE_HIT)
            if not pre or not pre.get("path"):
                self.totals["failed"] += 1
                reason = str(why or "").strip() or TAP_CACHE_HIT
                # raise alone leaves nothing in the log: the job's error reaches the client's chat answer and stops
                # there, so the reason has to be written down where the person watching the card can grep it
                self._say(f"image job failed: {reason}")
                raise ImageJobFailed(reason)
            try:
                if keep:
                    # the picture lands in the worker's own folder, not this one: the turn that finally closes that
                    # worker is the one that deletes it, so the harvest reads the bytes and leaves the folder alone
                    worker, _ = jit_hatch(self, cfg, s)
                    out = worker.work / "out.png"
                else:
                    worker = JitWorker(self, cfg, s, work)
                    worker.start()
            except ImageJobFailed as e:
                # the one failure that never reaches the harvest: there is no log to read a reason out of, so the
                # counter and the line are what a status page and an operator get for it, like every other runner
                self.totals["failed"] += 1
                self._say(f"image job failed: {e}")
                raise
            secs, log, why = self._jit_dialogue(worker, job, cfg, s, pre, post, work, cancel, keep=keep, out=out)
            try:
                # the bytes first: the picture lives in the standing worker's own folder, and parking is what may
                # take that folder away (a private worker ends here, a stale holder goes with it).  The harvest
                # reads them before anything else gets the chance to leave.
                images = self._harvest(work, [out], secs, log, why, 0, job, cfg,
                                       "the xmoe_rw synthesis worker")
            finally:
                if keep and why is None and not worker.gone():
                    # the picture is in hand: the worker goes back to standing (and keeps learning while it
                    # stands), so this job's finally must not be the thing that hangs up on it
                    jit_park(self, worker)
                    worker = None
        except BaseException:
            self._sweep(work)
            raise
        finally:
            if worker is not None:
                worker.close()
            jit_sweep_tap(tap)
        return self._finished(images, job, cfg, secs, {"synthesis": jit_metrics(jit_last_row(log))})

    def _jit_dialogue(self, worker: JitWorker, job: dict, cfg: dict, s: dict, pre: dict, post: dict,
                      work: Path, cancel: threading.Event | None, keep: bool = False,
                      out: Path | None = None) -> tuple[float, str, str | None]:
        """Grow, then draw, the way xmoe_rw's worker wants them asked - and never raise for it.  A synthesis that
        could not grow may cost a picture and nothing else, so every way this ends comes back as (seconds, the
        worker's own log, why there is no picture) and the caller either reads the PNGs or reports the reason.
        With no Think to run beside, the grow is still opened the way a Think-parallel turn opens it: the worker's
        "accepted" answer is the proof it took the cold slots, and Stage A-1 is then left running while the draw
        command goes in behind it - xmoe_rw's own finalize stops that thread, lands Stage A-2 with whatever it
        accepted, frees CLIP and only then renders.  Waiting for "ready" here instead would be waiting for a word
        that only ever arrives from the worker's own watcher, and it would buy nothing: the same join happens
        inside finalize.  The worker is still standing when this returns - the caller's finally hangs up - and the
        log is read here, because the job folder it lives in is what the harvest deletes.

        `keep` says this worker outlives the turn - a background strategy - which changes two things and nothing
        else: the fired experts get booked in xmoe_rw's learning pool before the grow starts, and the draw command
        asks the worker to stay, so the idle window before the next request is spent maturing the fork instead of
        starting a fresh interpreter.  `out` is where the picture of this turn belongs."""
        t0 = time.monotonic()
        self.progress = (0, job["steps"])
        why = None
        try:
            if worker.healthy(cancel) is None:
                why = ("the xmoe_rw synthesis worker died before it answered its status check" if worker.gone()
                       else f"the xmoe_rw synthesis worker did not answer its status check within "
                            f"{float(s['startup_timeout_s']):g} s")
            if why is None and keep:
                # Whose experts are these growing into?  Told to the ledger once, before the grow, and never a reason
                # to lose a picture when the ledger says no
                jit_fork_l2(self, worker, cfg, s, job, jit_fork_rows(pre))
            # Which seats may a fork be grown on this turn?  Read off the tap line the moment the prefill fired it,
            # and carried on both commands: the grow books them, and a fresh turn opened by the draw command needs
            # the same names to book them with.  Empty means the tier could name nothing it can run - a promote in
            # "empty" mode leaves the fired rows parked in L3 until the refill lifts them - and then the row simply
            # carries nothing, which is what every run that fell back to cold slots has always sent.
            warm = jit_warm_note(self._say, pre) if why is None else []
            if why is None:
                got, alive = jit_send_once(worker, jit_row("pre_evolve", cfg, s, job,
                                                           hidden_pre_path=str(pre.get("path")),
                                                           cold_experts=pre.get("cold") or None,
                                                           warm_experts=warm or None,
                                                           bootstrap_prompts=jit_seeds(self, cfg, s) or None,
                                                           prompt=job["prompt"],
                                                           scene_tag=job.get("scene_tag"), threaded=True),
                                           ("pre_evolve_accepted", "pre_evolve_ready"),
                                           float(s["timeout_s"]), cancel)
                if not alive:
                    why = "the xmoe_rw synthesis worker died before it was asked to grow"
                else:
                    why = self._jit_settled(got, worker, s, cancel, "growing")
            if why is None:
                got, alive = jit_send_once(worker, jit_row("finalize_and_render", cfg, s, job,
                                                           hidden_pre_path=str(pre.get("path")),
                                                           h_post_path=(post or {}).get("path"),
                                                           prompt=job["prompt"],
                                                           negative_prompt=job.get("negative_prompt") or None,
                                                           warm_experts=warm or None,
                                                           width=job["width"], height=job["height"],
                                                           steps=job["steps"], cfg_scale=_scale_of(job, cfg),
                                                           seed=job["seed"],
                                                           keep_open=True if keep else None,
                                                           scene_tag=job.get("scene_tag"),
                                                           out_png=str(out if out is not None
                                                                       else work / "out.png")),
                                           ("done",), float(s["timeout_s"]), cancel)
                if not alive:
                    why = "the xmoe_rw synthesis worker died before it was asked to draw"
                else:
                    why = self._jit_settled(got, worker, s, cancel, "drawing")
        finally:
            if why:
                self._jit_hang_up(worker, cfg, s, why, job)
            self.progress = None
        return time.monotonic() - t0, worker.log(), why

    @staticmethod
    def _jit_settled(row, worker: JitWorker, s: dict, cancel: threading.Event | None, what: str) -> str | None:
        """What waiting for one answer of a standing worker means: None when the answer came, otherwise the reason.
        A bare None from wait_for is ambiguous, so it is taken apart here - a client that left is not a worker that
        died, and neither is a turn that ran out of its own time - and that difference is what the failure reports,
        because "timeout" would blame the clock for a checkout with no torch in it."""
        if isinstance(row, dict):
            if row.get("event") in _JIT_STOP_EVENTS:
                return (f"the synthesis worker gave up while {what}: "
                        f"{row.get('error') or row.get('reason') or row.get('event')}")
            return None
        if cancel is not None and cancel.is_set():
            return "cancelled (the client left)"
        if worker.gone():
            return f"the xmoe_rw synthesis worker died while {what}"
        return f"it ran past timeout_s ({float(s['timeout_s']):g} s) while {what}"

    @staticmethod
    def _jit_hang_up(worker: JitWorker, cfg: dict, s: dict, why: str, job: dict | None = None) -> None:
        """Tell a worker we are not waiting any more, and mean it.  A turn that failed while Stage A-1 was still
        running leaves a live thread and an open CLIP behind it, so asking politely first - and only then taking
        the process down, from the caller's finally - is what frees the card while somebody is still watching."""
        with contextlib.suppress(Exception):
            worker.send(jit_row("abort", cfg, s, job, reason=why))
            worker.wait_for(("aborted",), 5.0)

    def _run_comfy_api(self, job: dict, cancel: threading.Event | None, cfg: dict):
        """Somebody's ComfyUI: the workflow JSON the browser picked, with the request filled into its {{...}}
        holes, run by the ComfyUI server at "base_url".  Nothing here owns that server, so the job ends by asking
        it to hand the card back (POST /free) - whatever the draw did."""
        base = str(cfg.get("base_url") or "").rstrip("/")
        wf_path = job.get("model_path") or cfg.get("workflow")
        if not base or not wf_path:
            self.totals["failed"] += 1
            raise ImageJobFailed('a ComfyUI draw needs a workflow and a server: pick a ".json" workflow in the '
                                 'model browser and give the "images" settings the server\'s "base_url"')
        try:
            workflow = json.loads(Path(wf_path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            self.totals["failed"] += 1
            raise ImageJobFailed(f"the workflow {Path(wf_path).name} could not be read: {e}") from e
        timeout = float(cfg.get("timeout_s") or 3600)
        t0 = time.monotonic()
        images = []
        try:
            with self.lock:
                self.progress = (0, job["steps"])
                for i in range(job["n"]):
                    values = {"prompt": job["prompt"], "negative_prompt": job.get("negative_prompt") or "",
                              "seed": job["seed"] + i, "steps": job["steps"], "cfg_scale": _scale_of(job, cfg),
                              "width": job["width"], "height": job["height"]}
                    images.append(self._comfy_one(base, fill_placeholders(workflow, values), cancel, timeout))
        except ImageJobFailed as e:
            self.totals["failed"] += 1
            self._say(f"image job failed: {e}")
            raise
        finally:
            self.progress = None
            self._comfy_free(base, cfg)             # the card comes back before the L2 tier does
        return self._finished(images, job, cfg, time.monotonic() - t0)

    def _comfy_one(self, base: str, workflow, cancel: threading.Event | None, timeout: float) -> bytes:
        """One picture through ComfyUI: POST /prompt, wait for /history to carry it, fetch it from /view."""
        status, out = _http_json(f"{base}/prompt", {"prompt": workflow}, timeout=min(30.0, timeout))
        why, pid = "", None
        if isinstance(out, dict):
            pid = out.get("prompt_id")
            err = out.get("error") or out.get("detail")
            if isinstance(err, dict):
                why = f": {err.get('message') or err.get('type')}" if (err.get("message") or err.get("type")) else ""
            elif isinstance(err, str):
                why = f": {err}"
        if not pid:
            raise ImageJobFailed(f"ComfyUI refused the workflow (HTTP {status}{why})")
        hist_url = f"{base}/history/{urllib.parse.quote(str(pid))}"
        t0, entry = time.monotonic(), None
        while entry is None:
            if cancel is not None and cancel.is_set():
                raise ImageJobFailed("cancelled (the client left)")
            if time.monotonic() - t0 > timeout:
                raise ImageJobFailed(f"ComfyUI ran past timeout_s ({timeout:g} s)")
            status, hist = _http_json(hist_url, timeout=min(30.0, timeout))
            if status != 200:
                raise ImageJobFailed(f"ComfyUI's history answered HTTP {status}")
            if isinstance(hist, dict):
                entry = hist.get(pid)
            if entry is None:
                time.sleep(0.5)
        made = entry.get("outputs") or {}
        for node in (made.values() if isinstance(made, dict) else made):
            for pic in (node or {}).get("images") or []:
                query = urllib.parse.urlencode({"filename": pic.get("filename", ""),
                                                "subfolder": pic.get("subfolder", ""),
                                                "type": pic.get("type", "output")})
                status, png = _http_get(f"{base}/view?{query}", timeout=min(120.0, timeout))
                if status == 200 and png[:8] == b"\x89PNG\r\n\x1a\n":
                    return png
        raise ImageJobFailed("ComfyUI finished the workflow without a picture")

    def _comfy_free(self, base: str, cfg: dict) -> None:
        """Ask the ComfyUI server to unload its models and free the card (#4202's promise: a draw leaves nothing
        behind).  Best effort: an older server without /free still drew the picture."""
        try:
            _http_json(f"{base}/free", {"unload_models": True, "free_memory": True},
                       timeout=float(cfg.get("free_timeout_s") or 30.0))
        except Exception as e:                      # noqa: BLE001 - the picture is already in hand
            self._say(f"image job: ComfyUI was asked to free its models and could not ({e})")

    def _flatten(self, png: bytes) -> tuple[bytes, bool]:
        """flatten_png, never failing the request -> (the picture, whether it still has an alpha channel).  On any
        error the picture goes out as sd-cli wrote it."""
        try:
            out = flatten_png(png)
            return out, png_has_alpha(out)
        except Exception as e:  # noqa: BLE001 - numpy missing, a malformed PNG, ...: the original picture
            self._say(f"image: the picture keeps its transparency (it could not be put on white: {e})")
            return png, png_has_alpha(png)

    def store(self, data: bytes) -> str:
        """Keep one PNG for response_format url -> its file name (32 random hex digits: the name is the access)."""
        name = secrets.token_hex(16) + ".png"
        (self.dir / name).write_bytes(data)
        self._prune()
        return name

    def response(self, images: list[bytes], job: dict, figures: dict, base_url: str) -> dict:
        data = []
        for i, png in enumerate(images):
            item = {"revised_prompt": job["prompt"], "seed": job["seed"] + i}
            if job["response_format"] == "url":
                item["url"] = f"{base_url}/v1/images/files/{self.store(png)}"
            else:
                item["b64_json"] = base64.b64encode(png).decode("ascii")
            data.append(item)
        out = {"created": int(time.time()), "data": data,
               "model": job.get("model_label") or self.model,
               "output_format": "png", "size": f"{job['width']}x{job['height']}", "strata": figures,
               "background": "transparent" if job.get("background") == "transparent" or job.get("alpha_kept")
               else "opaque"}
        # auto_translate asked for on the request (1-1): what the words became, so a client can show or keep them.
        # OpenAI's own field for the same thing, data[i].revised_prompt, already carries the english prompt.
        for key in ("translated_prompt", "translated_negative_prompt"):
            if job.get(key):
                out[key] = job[key]
        return out

    def status(self) -> dict:
        out = {"enabled": True, "model": self.model, "backend": self.cfg.get("backend"),
               "quant": self.cfg.get("quant"), "gpu_policy": self.policy, "runner": self.runner,
               "backends": list(RUNNERS) + ([JIT_RUNNER] if self.jit_ready else []), **self.totals}
        if self.browser:
            out["roots"] = self.browser.list_roots()   # what the web page's file browser can offer
        if self.cfg.get("cfg_scale") is not None:
            out["cfg_scale"] = self.cfg["cfg_scale"]   # the page prefills its CFG box from this, else it ships 6
        if self.progress:
            out["step"], out["steps"] = self.progress
        if self.last:
            out["last"] = self.last
        return out


# ------------------------------------------------------------------------------------------- the GPU turn
def resolve_policy(svc, gen: ImageGen, need: int, policy: str | None = None, cfg: dict | None = None) -> str:
    """auto -> keep / shrink / unload for this job (see the module's docstring); a fixed policy is kept, except that
    an engine that is not running has nothing to give back (keep).  `policy` / `cfg` come from the job's own folder
    or profile when it has one, else from the server's settings."""
    eng = svc.engine
    policy, cfg = policy or gen.policy, cfg or gen.cfg
    running = not hasattr(eng, "alive") or eng.alive()
    if not running or not hasattr(eng, "unload"):
        return "keep"
    if policy != "auto":
        return policy
    if cfg.get("uma"):
        return "keep"                         # an APU: the image job and the engine share the RAM either way
    free = svc.free_vram_mib()
    if free is None or free >= need:
        return "keep"
    if engine_elastic(eng):
        return "shrink"
    return "unload"


def engine_elastic(eng) -> bool:
    """An engine that resizes its expert cache on request (--vram-elastic, #533)."""
    if not hasattr(eng, "vram"):
        return False
    if (getattr(eng, "info", None) or {}).get("vram_elastic"):
        return True
    spawn = getattr(eng, "spawn", None)
    args = spawn[1] if isinstance(spawn, (list, tuple)) and len(spawn) > 1 else []
    return "--vram-elastic" in (args or [])


def _client_gone(svc) -> Exception:
    """The server module's ClientGone (it may run as __main__, so not imported by name)."""
    import sys
    return getattr(sys.modules.get(type(svc).__module__), "ClientGone", RuntimeError)()


def _busy_class(svc):
    """The server module's ModelBusy, same way as _client_gone; None when it has no such thing (a stand-in
    service in a test), which every caller treats as 'nothing special, just a failure'."""
    return getattr(sys.modules.get(type(svc).__module__), "ModelBusy", None)


class _FirmRef:
    """A strong reference, for an owner a weakref cannot hold (a plain dict, for instance)."""

    __slots__ = ("obj",)

    def __init__(self, obj) -> None:
        self.obj = obj

    def __call__(self):
        return self.obj


class RoomToken:
    """The name a draw that stepped the tier down for itself is held under in the book."""

    # __weakref__ is the whole point of this class: a class with __slots__ that never mentions it cannot be weakly
    # referenced at all, and a name the book had to hold by force would outlive the draw that borrowed the room and
    # keep every promote away from the tier for the rest of the process.
    __slots__ = ("__weakref__",)


class L2Room:
    """Who is standing in the spare card's L2 room right now: a book of names, held weakly.

    The room is the space a draw asked the tier to make for it (POST /v1/l2/demote); the tier going home is what
    takes that space away again (POST /v1/l2/promote).  On the 8002 box the two were made by different hands:
    chapter two's picture had the card down to 2 banks of 43 (8,596 MiB free) when the synthesis worker's own
    tidy-up - a walk that had just yielded the card to that very picture - asked for the whole tier back, poured
    41 banks onto a card the draw was standing on, and pre_evolve died at 400 MiB beside the 7.46 GiB that was
    already there.

    So the book keeps the names of the draws standing in the room, and Service.l2_promote (serve/server.py) turns
    any other voice away while one of them is live: an active picture's VRAM is not something a thread that is
    finished drawing may take back.  The names are weak on purpose - a job or a lease that went away without a
    hand-back stops blocking the tier by itself, so a missed line of bookkeeping costs one late promote and never
    a tier that can no longer come home."""

    def __init__(self) -> None:
        self._held: list = []

    @staticmethod
    def _ref(owner):
        try:
            return weakref.ref(owner)
        except TypeError:                      # a plain dict, which is the shape a job always is
            return _FirmRef(owner)

    def holders(self) -> list:
        """The owners standing in the room right now, dropping the ones whose draw has gone away."""
        live = [ref for ref in self._held if ref() is not None]
        if len(live) != len(self._held):
            self._held = live
        return [ref() for ref in live]

    def holds(self, owner) -> bool:
        """Is `owner` one of the names in the book right now?"""
        return owner is not None and any(obj is owner for obj in self.holders())

    def borrow(self, owner) -> None:
        """Take the room under `owner`.  The same owner asking twice is one holding, not two."""
        if owner is None or self.holds(owner):
            return
        self._held.append(self._ref(owner))

    def give_back(self, owner) -> None:
        """Let `owner`'s holding go.  A name that never borrowed, or gave back already, changes nothing."""
        self._held = [ref for ref in self._held
                      if ref() is not None and (owner is None or ref() is not owner)]

    def __len__(self) -> int:
        return len(self.holders())


def l2_room(svc) -> L2Room:
    """The book for whichever object is standing in for the service (a stand-in in a test gets its own).

    Held weakly inside, so the worst a bookkeeping line can miss is one promote held until the draw that borrowed
    the room is garbage."""
    room = getattr(svc, "l2_room", None)
    if not isinstance(room, L2Room):
        room = L2Room()
        with contextlib.suppress(Exception):                # a service with no room for a new attribute
            svc.l2_room = room
    return room


def l2_room_owner(job: dict):
    """Whose name a draw holds the room under: the turn's lease when it is drawing under one, the job itself else.

    A lease is a plain object, so the book holds a weak reference to it and a turn that vanished without release()
    stops blocking the tier on its own.  A job dict cannot be weak-referenced, so it borrows under a token of its
    own, which the dict keeps alive for exactly as long as the dict does."""
    lease = job.get("l2_lease") if hasattr(job, "get") else None
    if lease is not None:
        return lease
    token = job.get("l2_room") if hasattr(job, "get") else None
    if token is None:
        token = RoomToken()
        with contextlib.suppress(Exception):
            job["l2_room"] = token
    return token


def l2_room_busy(svc, owner) -> str:
    """Why a promote asked by `owner` may not move the tier now; "" when it may.

    A draw that is standing in the room asks for itself - that is the hand-back this has always made, and two
    turns that each borrowed a room must not hold each other off, or neither of them could ever come home.  What
    is turned away is a voice from outside every live holding: the synthesis worker's tidy-up, an operator's curl,
    a thread that finished drawing somewhere else and remembers the tier is down.  Those are the hands that took
    the 8002 picture's card out from under it."""
    holders = l2_room(svc).holders()
    if not holders:
        return ""
    if any(obj is owner for obj in holders):
        return ""
    one, word = (1, "s") if len(holders) == 1 else (len(holders), "")
    return (f"{one} draw{' is' if one == 1 else 's are'} still standing in the room the tier was stepped down "
            f"for; that draw hands the tier home itself, on its own way out - ask POST /v1/l2/promote again once "
            f"the picture is in hand, or with \"force\": true to step the banks back up under it anyway")


def _l2_figures(out: dict, tries: int) -> dict:
    """The handful of numbers from one demote / promote that belong in a picture's report (figures["l2"], and
    through it the response's "strata" and /v1/status's "last")."""
    fig = {"tries": tries, "ok": bool(out.get("ok")), "state": out.get("state")}
    try:
        fig["took_ms"] = round(float(out.get("took_ms") or 0.0), 1)
    except (TypeError, ValueError):
        pass
    for k in ("met_target", "free_before_mib", "free_after_mib", "banks_demoted", "banks_active", "banks_total",
              "demoted_experts", "freed_vram_bytes"):
        if out.get(k) is not None:
            fig[k] = out[k]
    if out.get("why"):
        fig["why"] = str(out["why"])
    return fig


def _l2_window_room(svc, gen: ImageGen, job: dict, target: int, mode: str = "all") -> tuple[int, str]:
    """Opt-in (FNX_IMG_WINDOW=1, serve/l2_window.py): keep one tier ask inside the window's ceiling.

    This is the funnel every picture draw walks - _l2_plan's `target` is one estimate of one resident block, and
    2.8 GiB is 22.4 banks of 128 MiB (docs/step1_unified_128m_bank_design.md 1.8).  Capping the ask here, where the
    three callers (the demote turn, GpuLease.acquire and GpuLease.retake) all land, means a lease and a draw ask
    the same room: the number in the figures and the number the engine moved are one number.

    Returns the MiB to ask for and the name to ask under.  The name only goes out with the window, because a
    tenant column filled by an ordinary draw would say "the picture owns these banks" on a box that never decided
    that.  Off - how every box starts - both are exactly what they were, and no status poll is made at all.
    """
    try:
        from serve import l2_window
        if not l2_window.enabled():
            return int(target), ""
        ask_mib, banks, why = l2_window.bounded_room(l2_window.WindowDoor(svc), int(target))
    except Exception as e:                    # noqa: BLE001 - a window that cannot read the tier is no window
        gen._say(f"image job: the L2 window cannot read the tier ({e}); the room asked for is the room planned")
        return int(target), ""
    planned = str(mode or "all").strip().lower()
    job["l2"]["window"] = {"requested_mib": int(target), "asked_mib": int(ask_mib), "banks": int(banks),
                           "ceiling_banks": l2_window.max_banks(), "bank_mib": l2_window.BANK_MIB,
                           "tenant": l2_window.IMG_TENANT, "why": why,
                           # what _l2_step_down will actually put on the wire: a window never empties the tier, so
                           # an "all" plan goes out as a target-demote, and the figures say so
                           "mode_used": "target" if planned == "all" else planned}
    if int(ask_mib) != int(target):
        gen._say(f"image job: the L2 window keeps the ask at {ask_mib} MiB free - {banks} banks of "
                 f"{l2_window.BANK_MIB} MiB - instead of {target} MiB; the core walks the rest through the window")
    return int(ask_mib), l2_window.IMG_TENANT


def _l2_step_down(svc, gen: ImageGen, job: dict, cfg: dict, mode: str, target: int, wait: float,
                  cancel: threading.Event | None, tries: int = 3) -> None:
    """One half of gpu_policy "l2_demote": ask the spare card for room.  ModelBusy means an answer is still being
    decoded, so the ask waits for a quiet token boundary and tries again; an arena that is not banked at all is a
    warning, not a refusal.  A client that hangs up while waiting leaves here - the caller's finally hands the
    tier back either way, so no bank stays down by accident."""
    busy = _busy_class(svc)
    target, tenant = _l2_window_room(svc, gen, job, target, mode)
    named = {} if not tenant else {"tenant": tenant}
    # "all" is the draw taking the card to itself: 45 banks down, whatever the ceiling says.  A window never wants
    # that - its whole point is that the LLM keeps its hot experts while the core walks through - so with a name on
    # the ask the tier is stepped down to the window's target and not emptied.
    all_ = (str(mode or "").strip().lower() == "all") and not named
    attempts = max(1, int(tries))
    for attempt in range(1, attempts + 1):
        try:
            try:
                out = svc.l2_demote(target, None, all_, bool(cfg.get("allow_pf_bypass", True)), wait, **named)
            except TypeError:              # a serve or a test double with no word for a name: the ask it has always
                out = svc.l2_demote(target, None, all_, bool(cfg.get("allow_pf_bypass", True)), wait)
            job["l2"]["demote"] = _l2_figures(out, attempt)
            if out.get("ok"):
                # the room this made is this draw's: write its name in the book, so the tier cannot be stepped
                # back up under it by a voice that is finished drawing somewhere else (L2Room)
                l2_room(svc).borrow(l2_room_owner(job))
                gen._say(f"image job: the L2 tier stepped down, {out.get('free_after_mib')} MiB free on the "
                         f"spare card ({out.get('took_ms', 0):.0f} ms); the LLM keeps answering over L1 + L3")
            else:
                gen._say(f"image job: the L2 tier stepped down short of {target} MiB free "
                         f"({out.get('free_after_mib')} MiB); the job runs with what is free")
            return
        except ValueError as e:                  # nothing banked to hand back: no amount of trying changes it
            job["l2"]["demote"] = {"tries": attempt, "ok": False, "why": str(e)}
            gen._say(f"image job: this server has no L2 tier to hand back ({e}); the job runs as it is")
            return
        except Exception as e:                   # noqa: BLE001 - ModelBusy: an answer is still being decoded
            job["l2"]["demote"] = {"tries": attempt, "ok": False, "why": str(e)}
            if busy is not None and isinstance(e, busy):
                if cancel is not None and cancel.is_set():
                    raise _client_gone(svc) from e
                gen._say(f"image job: waiting for a quiet token boundary to step the L2 tier down "
                         f"(try {attempt} of {attempts})")
                time.sleep(0.5)
                continue
            gen._say(f"image job: the L2 tier could not step down ({e}); the job runs with what is free")
            return


def _l2_promote_move(svc, wait: float, want: str, owner=None, tenant: str = "") -> tuple[dict, str, bool]:
    """One POST /v1/l2/promote, in the mode the tier on this box understands.

    "empty" hands back the *slots* a draw was working in: the banks get their memory again but the cold weights are
    not copied back over them, and the engine's own scoring fills them from L3 with whatever is hot now.  A chapter
    that has just drawn wants exactly that - its next chapter writes new words, not the weights of the last scene.
    "restore" is the ordinary hand-back, the banks as they were.

    A service or engine that has no word for a mode is not an error: the plain call is what it has always answered,
    so a TypeError falls straight back to it, and a tier that refuses the word itself (ok=false naming the mode) is
    handed back the old way rather than left down.  `want` is what was asked, the returned pair is what landed.

    `owner` names the draw asking, so a service that leases its room (serve/server.py Service.l2_promote) knows the
    hand-back belongs to a draw that is standing in it.  A service with no word for an owner is taken the way an
    older serve takes it - the same call without the name - which is not a mode fallback: the mode asked for is
    still the mode used.

    `tenant` is the ledger name the banks went down under (serve/l2_window.py).  It is handed to the same column
    they were filed in, so a pass that borrowed as "img_core" closes that column instead of leaving it open and a
    tier that looks occupied while nothing is drawing.  Empty - every draw but a windowed one - sends the promote
    this has always sent."""
    named = {} if owner is None else {"owner": owner}
    if tenant:
        named["tenant"] = tenant
    if not want:
        try:
            return svc.l2_promote(None, True, wait, **named), "", False
        except TypeError:                      # ... and it has no word for an owner either: the call it knows
            return svc.l2_promote(None, True, wait), "", False
    try:
        out = svc.l2_promote(None, True, wait, mode=want, **named)
    except TypeError:                          # an older serve / a test double with no owner, or no mode argument
        try:
            out = svc.l2_promote(None, True, wait, mode=want)
        except TypeError:                      # no word for a mode either: the plain promote it has always sent
            return svc.l2_promote(None, True, wait), "", True
    if not out.get("ok") and want in str(out.get("why") or "").lower():
        return svc.l2_promote(None, True, wait), "", True
    return out, want, False


def _l2_step_up(svc, gen: ImageGen, job: dict, wait: float, tries: int = 3, mode: str = "") -> None:
    """The other half: the banks back on the card, three tries.  A promote that will not fit is not the picture's
    fault - the job still returns its images, and the LLM runs on L1 + L3 until POST /v1/l2/promote succeeds.

    One turn may be holding the card for its whole answer (GpuLease): its next scene still means to draw in that
    room, so a promote here would step the banks back up under it.  While such a lease is live this promote is
    left to the lease, which hands the tier home exactly once - in release(), from the request's own finally.

    The draw asks under its own name (l2_room_owner), which is what lets a leased room through Service.l2_promote
    and turns away a stranger; and its name comes off the book on every way out of here, including the way that
    leaves the tier to another turn's lease.  Nothing of this is visible to a draw that stands alone: while the
    book is empty every promote is the promote this has always made.

    `mode` asks for the empty-slot hand-back described in _l2_promote_move; empty (every draw but a chapter
    cycle's) is the byte-for-byte promote this has always sent."""
    owner = l2_room_owner(job)
    try:
        _l2_step_up_move(svc, gen, job, wait, tries, mode, owner)
    finally:
        # the room is never left in someone's name after their draw is over: a name left behind would hold every
        # other voice off the tier for as long as the job lives, and a tier that cannot come home is the bug
        l2_room(svc).give_back(owner)


def _l2_step_up_move(svc, gen: ImageGen, job: dict, wait: float, tries: int, mode: str, owner) -> None:
    """The promote itself, once the room has been put in someone's name."""
    held = getattr(svc, "gpu_lease", None)
    if held is not None and held is not job.get("l2_lease"):
        job["l2"]["promote"] = {"tries": 0, "ok": True, "why": "left to the turn holding the card"}
        return
    want = str(mode or "").strip().lower()
    if want not in JIT_PROMOTE_MODES:
        want = ""
    attempts = max(1, int(tries))
    window = (job.get("l2") or {}).get("window") or {}
    tenant = str(window.get("tenant") or "") if window else ""
    for attempt in range(1, attempts + 1):
        try:
            out, used, fell_back = _l2_promote_move(svc, wait, want, owner, tenant)
            job["l2"]["promote"] = _l2_figures(out, attempt)
            if want:
                job["l2"]["promote"]["mode_requested"] = want
                job["l2"]["promote"]["mode"] = used
                job["l2"]["promote"]["mode_fallback"] = fell_back
            if out.get("ok"):
                gen._say(f"image job: the L2 tier is back on the spare card ({out.get('banks_active')} of "
                         f"{out.get('banks_total')} banks, {out.get('took_ms', 0):.0f} ms)")
            else:
                gen._say(f"image job: the L2 tier did not fit back on the card "
                         f"({out.get('free_after_mib')} MiB free); the LLM runs on L1 + L3 until POST "
                         "/v1/l2/promote succeeds")
            break
        except ValueError as e:              # no tier to put back: retrying cannot help
            job["l2"]["promote"] = {"tries": attempt, "ok": False, "why": str(e)}
            break
        except Exception as e:               # noqa: BLE001
            job["l2"]["promote"] = {"tries": attempt, "ok": False, "why": str(e)}
            gen._say(f"image job: the L2 tier did not go back (try {attempt} of {attempts}): {e}; "
                     "POST /v1/l2/promote can retry it")
            if attempt < attempts:
                time.sleep(0.5)
    svc.last_request_at = time.time()


def _l2_plan(svc, gen: ImageGen, job: dict, cfg: dict) -> tuple[str, int, float, int]:
    """What both halves of gpu_policy "l2_demote" have to agree on: how the tier steps down ("all" hands the whole
    tier back, the draw gets the card to itself; "target" / "partial" hands back only the coldest banks that reach
    "target_free_mib", so the LLM keeps its hottest experts on the card while the draw runs next to them), how much
    room the draw wants, how long one ask waits for a quiet token boundary, and how often it may ask.

    job gets the "l2" skeleton either way, so the figures of both moves land in one place - including, for a turn
    that holds the card across its answer (GpuLease), a promote that happens long after the draw reported."""
    mode = str(cfg.get("demote_mode") or "all").strip().lower()
    if mode == "partial":
        mode = "target"
    if mode not in ("all", "target"):
        raise ImageJobFailed(f'images "demote_mode" must be "all" or "target", not {cfg.get("demote_mode")!r}')
    need = need_mib(cfg, job["width"], job["height"])
    target = int(cfg.get("target_free_mib") or 0) or need
    wait = float(cfg.get("timeout_s") or getattr(svc, "l2_wait_s", 30.0))
    # how often the tier may be asked.  A plain draw asks once and takes a ModelBusy for its answer; a synthesis
    # turn asks from inside an answer that is still being decoded, so for it ModelBusy is only the first word of a
    # queue: the tries are what turn "wait for a quiet token boundary" into "the tier stepped down".
    tries = max(1, int(cfg.get("tries") or 3))
    job["l2"] = {"mode": mode, "target_free_mib": target, "demote": {"tries": 0, "ok": False},
                 "promote": {"tries": 0, "ok": True}}
    return mode, target, wait, tries


@contextlib.contextmanager
def _l2_demote_turn(svc, gen: ImageGen, job: dict, cfg: dict, cancel: threading.Event | None = None,
                    promote_mode: str = ""):
    """gpu_policy "l2_demote": the text engine is asked for NOTHING - no FIFO turn, no shrink, no unload - and only
    the spare card's L2 expert tier steps down (POST /v1/l2/demote) for the length of the draw, then goes back
    (POST /v1/l2/promote, retried three times) once the pictures are in hand or the job fell over.  The LLM answers
    over its first tier plus L3 the whole time: a picture costs a chat nothing but a quiet token boundary.

    Either way the move is the engine's, taken between tokens (see _l2_plan); a tier that cannot be moved (no
    --l2-bank-mib, an engine that is not running) is a warning, not a refusal: the draw runs with what is free,
    exactly as it did before this policy existed.

    Yields the policy ("l2_demote").  job["l2"] carries both moves; the caller's figures share that dict, so the
    promote - which happens after the draw - is in the report too."""
    mode, target, wait, tries = _l2_plan(svc, gen, job, cfg)
    with gen.lock:                                   # one drawer at a time, tier included
        try:
            _l2_step_down(svc, gen, job, cfg, mode, target, wait, cancel, tries)
            yield "l2_demote"
        finally:
            # finished, failed, cancelled or killed - and even when the ask never landed: the tier goes back,
            # and the LLM is none the worse for either (a tier that is already whole simply says so)
            _l2_step_up(svc, gen, job, wait, tries, promote_mode)


LEASE_TAKE_S = 4.0        # how long a turn may wait for the drawer before it gives up on holding the card


class GpuLease:
    """One chat turn's standing hold on the spare card: its L2 expert tier stepped down once, before the answer was
    asked, and every picture that turn draws works in the room that made.

    Stepping the tier down is an engine command, and the engine only reads its stdin between token windows
    (serve/server.py _l2_cmd).  Asked from inside an answer, therefore, a demote cannot be granted until that
    answer has finished decoding: on the live box the first scene's draw waited 27 s for the story to end, which is
    the opposite of drawing beside it.  Asked before the answer starts - while nothing decodes - the same command
    lands at once, and the card is free the moment the first marker appears.  Several scenes under one lease also
    stop paying for several demote/promote round trips (measured 29.1 s of them for four pictures).

    A lease is a favour, not a promise: the tier moves are the ordinary _l2_step_down / _l2_step_up, nothing here
    decides whether a picture gets drawn, and any problem at all lands back on the path this had before - one
    demote and promote per picture.  The tier comes home exactly once, in release(), which the request calls.

    A chapter-cycled turn (serve/server.py) borrows and gives back inside one lease: hand_back() steps the tier up
    with the empty-slot mode as soon as a chapter's picture is in hand, so the writing of the next chapter runs
    with the L2 tier live and its scoring warm, and retake() asks for the same room again when that chapter is
    ready to draw.  The name on the service stays put across that; release() is still the only place the lease is
    taken off, and it only promotes when a room is actually still borrowed - so a turn that handed every chapter's
    room back never pays for a promote twice."""

    def __init__(self, svc, gen: ImageGen, job: dict, mode: str, target: int, wait: float, tries: int,
                 cfg: dict | None = None) -> None:
        self.svc, self.gen, self.job = svc, gen, job
        self.policy, self.wait, self.tries = "l2_demote", wait, tries
        self.cfg = dict(cfg or {})
        self.l2 = {"mode": mode, "target_free_mib": target, "demote": {"tries": 0, "ok": False},
                   "promote": {"tries": 0, "ok": True}}
        job["l2"] = self.l2
        job["l2_lease"] = self
        self.released = False
        self.held = False         # is the room borrowed right now?  hand_back() lifts it, retake() asks again
        self.handbacks, self.retakes = 0, 0

    def usable_for(self, policy) -> bool:
        """May a draw under `policy` ride on this lease?  Only under the policy it was taken for, and only while it
        is still held - a tier already handed back is not a room anybody can draw in, and a chapter that gave its
        room back is not an exception to that: its next picture asks for the room again (retake) first."""
        return not self.released and self.held and self.policy == str(policy)

    def hand_back(self, mode: str = "") -> bool:
        """The room this chapter was drawing in, given back the moment its frame is out.

        The banks come back with empty slots (POST /v1/l2/promote mode=empty): the weights of the scene that was
        just drawn are not copied back over them, and the engine's own scoring fills the slots from L3 with what the
        next chapter's words will actually fire.  That is the whole point of a chapter cycle - the writing of
        chapter k+1 runs on a warm tier instead of on a tier flat on L3.  Empty asks for exactly that."""
        mode = str(mode or JIT_PROMOTE_EMPTY)
        if self.released or not self.held:
            return False
        try:
            _l2_step_up(self.svc, self.gen, self.job, self.wait, self.tries, mode)
        finally:
            self.held = False
            self.handbacks += 1
            self.l2["held"] = False
            self.l2["handbacks"] = self.handbacks
        return True

    def retake(self, cancel: threading.Event | None = None) -> bool:
        """Ask the same room back for the chapter that is about to draw.  False means "draw this picture the
        ordinary way, taking and giving back per picture"; it is never a failed picture."""
        if self.released:
            return False
        if self.held:
            return True
        if not _card_idle(self.gen, LEASE_TAKE_S, cancel):
            self.gen._say("image job: the card is drawing for somebody else, so this chapter keeps the ordinary "
                          "picture path")
            return False
        try:
            _l2_step_down(self.svc, self.gen, self.job, self.cfg, str(self.l2.get("mode") or "all"),
                          int(self.l2.get("target_free_mib") or 0), self.wait, cancel, self.tries)
        except Exception:                                    # noqa: BLE001 - a client that hung up while asking
            return False
        self.held = True
        self.retakes += 1
        self.l2["held"] = True
        self.l2["retakes"] = self.retakes
        if getattr(self.svc, "gpu_lease", None) is None:
            self.svc.gpu_lease = self                        # the name goes back on: this turn still holds the card
        return True

    def release(self) -> None:
        """The banks back on the card: exactly once, whatever else the turn did on the way.

        The lease's name is taken off the service first, so the tier it borrowed is the one that goes home and an
        ordinary job's own promote is allowed to work again from the next picture on.

        A chapter-cycled turn is a special case of the same promise: its last picture already handed the room back
        (hand_back), so there is nothing left to carry home and a promote here would only step the tier down and up
        again behind a story that is over."""
        if self.released:
            return
        self.released = True
        if getattr(self.svc, "gpu_lease", None) is self:
            self.svc.gpu_lease = None
        try:
            if self.held:
                _l2_step_up(self.svc, self.gen, self.job, self.wait, self.tries)
            else:
                self.l2.setdefault("promote", {"tries": 0, "ok": True})
                self.l2["promote"]["why"] = "handed back by the last chapter"
        finally:
            self.l2["held"] = False


def _card_idle(gen: ImageGen, timeout: float, cancel: threading.Event | None = None) -> bool:
    """Is the spare card free to have its tier stepped down for?  ImageGen._child holds the drawer's lock for the
    whole length of a drawing process, so this only looks at the lock, it never keeps it: a lease that held the
    drawer would lock its own turn's pictures out of the card, because the turn asks and a worker thread draws.

    Somebody else's picture is not stolen from: it is waited out for at most `timeout`, after which the turn keeps
    the ordinary path it had before any lease existed.  A reader that hangs up while waiting stops the wait."""
    until = time.monotonic() + max(0.0, float(timeout))
    while True:
        if gen.lock.acquire(blocking=False):
            with contextlib.suppress(RuntimeError):
                gen.lock.release()
            return True
        if time.monotonic() >= until or (cancel is not None and cancel.is_set()):
            return False
        time.sleep(0.2)


def take_gpu_lease(svc, gen: ImageGen, job: dict, cancel: threading.Event | None = None,
                   timeout: float = LEASE_TAKE_S) -> GpuLease | None:
    """Try to hold the spare card for a whole turn, from the moment its answer is asked.  None is not a failure: it
    means "draw each picture as before, taking the tier and giving it back per picture", which is what happens to a
    turn whose lease could not be had.  Only worth asking of a turn that means to draw (serve/server.py
    InlinePictureTurn.arm_card), and only while the answer has not started.

    What is borrowed is the L2 tier, never the drawer: ImageGen._child holds that lock for the length of a drawing
    process, so a lease that held it would lock its own turn's pictures out of the card.  A card already drawing
    for somebody else is waited out for at most `timeout` (its picture would lose the room the tier step-down
    makes), and then this turn simply keeps the ordinary per-picture path.  The tier ask itself uses the config's
    own timeout, and the answer's first word is only late by whatever it waited."""
    try:
        _, mcfg = gen.pick_model(job)
        if str(mcfg.get("gpu_policy") or gen.policy) != "l2_demote":
            return None                # another policy owns this draw's room, not the spare card's tier
        mode, target, wait, tries = _l2_plan(svc, gen, job, mcfg)
    except Exception:                  # noqa: BLE001 - no lease is always a safe answer
        return None
    if not _card_idle(gen, timeout, cancel):
        gen._say("image job: the card is already drawing, so this turn keeps its ordinary picture path")
        return None
    lease = GpuLease(svc, gen, job, mode, target, wait, tries, mcfg)
    try:
        _l2_step_down(svc, gen, job, mcfg, mode, target, wait, cancel, tries)
    except Exception:                  # noqa: BLE001 - a client that hung up while it was being asked
        return None
    lease.held = True
    lease.l2["held"] = True
    svc.gpu_lease = lease
    return lease


@contextlib.contextmanager
def gpu_turn(svc, gen: ImageGen, job: dict, cancel: threading.Event | None = None,
             lease: GpuLease | None = None):
    """The image job's turn on the GPU: the service's FIFO (and, with parallel requests, the engine's control lines
    once no slot is generating), and the text engine made room for it per the policy.  Yields the policy used.

    `lease`: a card this turn is already holding (take_gpu_lease).  Under "l2_demote" such a draw asks for nothing -
    no demote, no promote, and no queue behind a picture already on the card - because the room was borrowed for the
    whole turn and goes home when its last frame is out."""
    with svc.status_lock:
        svc.status["queued"] += 1
    queued = True
    try:
        _, mcfg = gen.pick_model(job)              # which program draws, and the settings that go with it
        policy = str(mcfg.get("gpu_policy") or gen.policy)
        if policy not in POLICIES:
            raise ImageRequestError(f'images "gpu_policy" must be one of {", ".join(POLICIES)}, not {policy!r}')
        if policy == "l2_demote":
            if lease is not None and lease.usable_for(policy):
                # the room was borrowed for the whole turn: nothing to ask for and no drawer to line up behind, so
                # the picture simply draws.  Its report reads the lease's own figures, both tier moves included.
                job["l2"] = lease.l2
                yield "l2_demote"
                return
            # the text engine is not touched at all: no FIFO turn, nothing unloaded.  Only the spare card's L2
            # tier steps down for the length of the draw and back afterwards, so chat keeps answering
            with _l2_demote_turn(svc, gen, job, mcfg, cancel) as used:
                yield used
            return
        with svc._turn(cancel):
            with svc.status_lock:
                svc.status["queued"] -= 1
            queued = False
            ctl = getattr(svc.engine, "ctl", None) if getattr(svc.engine, "batch", 0) else None
            if ctl is not None:
                while not ctl.acquire(timeout=0.25):
                    if cancel is not None and cancel.is_set():
                        raise _client_gone(svc)
            try:
                if ctl is not None:                   # running parallel requests finish first
                    while getattr(svc, "live_reqs", None):
                        if cancel is not None and cancel.is_set():
                            raise _client_gone(svc)
                        time.sleep(0.25)
                need = need_mib(mcfg, job["width"], job["height"])
                policy = resolve_policy(svc, gen, need, policy, mcfg)
                with svc.status_lock:
                    svc.status.update(busy=True, phase="generating an image", started=time.time(),
                                      first_token=None, prompt_tokens=None, generated=None, max_tokens=None)
                restore = _make_room(svc, gen, policy, need)
                try:
                    yield policy
                finally:
                    _give_back(svc, gen, policy, restore)
                    with svc.status_lock:
                        svc.status["busy"] = False
                    svc.last_request_at = time.time()
            finally:
                if ctl is not None:
                    ctl.release()
    finally:
        if queued:
            with svc.status_lock:
                svc.status["queued"] -= 1


def _make_room(svc, gen: ImageGen, policy: str, need: int):
    """Do what `policy` says before the job; -> what _give_back needs."""
    eng = svc.engine
    if policy == "shrink":
        try:
            out = eng.vram(need)
            gen._say(f"image job: the engine's expert cache gave VRAM back ({out.get('vram_free_mib')} MiB free)")
            return "shrunk"
        except Exception as e:                       # noqa: BLE001 - the job still runs, with what is free
            gen._say(f"image job: the engine could not give VRAM back ({e}); the job runs with what is free")
            return None
    if policy == "unload":
        saved = None
        if hasattr(eng, "session_file") and not getattr(eng, "batch", 0):
            path = str(gen.dir / f"llm-session-{secrets.token_hex(6)}.bin")
            try:
                r = eng.session_file("save", path)
                saved = path
                gen._say(f"image job: the conversation ({r.get('tokens')} tokens) saved; unloading the model")
            except Exception as e:                   # noqa: BLE001 - unloading still frees the GPU
                gen._say(f"image job: the conversation could not be saved ({e}); unloading the model")
                with contextlib.suppress(OSError):
                    os.unlink(path)
        eng.unload()
        if svc.vision is not None and hasattr(svc.vision, "unload"):
            svc.vision.unload()
        return saved or "unloaded"
    return None


def _give_back(svc, gen: ImageGen, policy: str, restore) -> None:
    eng = svc.engine
    if restore == "shrunk":
        try:
            eng.vram(svc.vram_reserve)               # the reserve asked for last (None: the start's)
        except Exception as e:                       # noqa: BLE001
            gen._say(f"image job: the expert cache did not grow back ({e}); POST /v1/vram can retry")
    elif policy == "unload" and restore:
        if restore != "unloaded":
            svc.restore_after_load = restore         # Service.ensure_loaded restores it after the next start
        if gen.reload == "eager":
            try:
                svc.ensure_loaded()                  # the caller still holds the FIFO
            except Exception as e:                   # noqa: BLE001 - the next request tries again
                gen._say(f"image job: the model did not load again yet ({e}); the next request loads it")


def restore_session(svc) -> None:
    """After an engine start: restore the conversation an image job saved before it unloaded the engine."""
    path = getattr(svc, "restore_after_load", None)
    if not path:
        return
    svc.restore_after_load = None
    try:
        r = svc.engine.session_file("restore", path)
        print(f"[strata] the conversation from before the image job is back ({r.get('tokens')} tokens)", flush=True)
    except Exception as e:                           # noqa: BLE001 - the engine runs, without the old cache
        print(f"[strata] the conversation from before the image job was not restored ({e}); the next request "
              "reads its prompt again", flush=True)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(path)


# ------------------------------------------------------------------------------------- xmoe_rw's own synthesis
#
# A third kind of picture.  Everything above hands the words to a program that already knows how to draw; this one
# asks the vessel to teach one.  While the answer is still being decoded, the cold expert slots of the MoE are
# cloned and grown against CLIP (xmoe_rw's cold_clone_rw), and the draw that follows reads the UNet without ever
# loading CLIP again.  The worker is xmoe_rw's own (src/xmoe_rw/workers/jit_image_worker.py) and this server only
# ever speaks NDJSON to it, so nothing in here imports torch.
#
# None of it is on by default.  The backend appears only when the config (or XMOE_RW_DIR) names an xmoe_rw checkout
# that really holds the worker (jit_enabled); a request line grows a tap only for a turn that opted in (arm below);
# and the early start needs words that read like a request for a picture (should_pre_evolve).
#
# The tap is the whole trick.  h_pre (the rows the prompt pushed through a late layer - the very rows the 5070's
# prefill booster reads) and h_post (the row that ended the answer) are left on disk by the engine, and the L2
# tier's cold list arrives with them.  The engine writes both only for a line that names a directory, so an
# ordinary request pays nothing at all for the possibility of them.

# the three paths, each as (the name the code reads, the name the config spells, the name the environment spells).
# Both spellings stay the config's own ("xmoe_rw_dir"), because that is what a settings file and an error message
# talk about; the short name is what jit_worker_path / jit_python / jit_env read, so one place maps one to the other.
JIT_PATH_KEYS = (("dir", "xmoe_rw_dir", "XMOE_RW_DIR"), ("python", "xmoe_rw_python", "XMOE_RW_PYTHON"),
                 ("state_dir", "xmoe_rw_state_dir", "XMOE_RW_STATE_DIR"),
                 # Phase O3-A: two more places a synthesis turn may be pointed at, both optional.  "strata_tools_dir"
                 # is where this repo's own tools/ sits (the desk packer xmoe_rw calls to bake a revised expert row);
                 # "distill_lock_path" is the growth loop's lock, which a bake shares with the 30-minute loop so the
                 # two never write the tier at once.  Unset in both cases is the old turn: no path, no lock, no bake.
                 ("strata_tools_dir", "xmoe_rw_strata_tools_dir", "XMOE_RW_STRATA_TOOLS_DIR"),
                 # "cow_bake_ledger" is the packer's own ledger (packs/<kind>/native_experts.txt), the only source of
                 # each layer's real gu_type / dn_type.  Unnamed, the bake refuses to guess a codebook and skips --
                 # so a settings file that turns the bake on without naming a ledger gets an honest skip, not a row
                 # packed in a type the card does not have (xmoe_rw/cow_bake.py:native_row_types).
                 ("cow_bake_ledger", "xmoe_rw_cow_bake_ledger", "XMOE_RW_COW_BAKE_LEDGER"),
                 ("distill_lock_path", "xmoe_rw_distill_lock_path", "XMOE_RW_DISTILL_LOCK_PATH"))
# The xmoe_rw that ships inside this repo: a bundled install keeps the checkout next to terminal/, so one clone
# answers a synthesis turn with no path written anywhere.  "auto" - in the config or in XMOE_RW_DIR - is the only
# word that means this; silence and every other string are taken exactly as they were before.
JIT_BUNDLED_CHECKOUT = Path(__file__).resolve().parents[2] / "xmoe_rw"

# The worker as python sees it: a module inside xmoe_rw, not a file to be run.  It lives in the package and reaches
# its own siblings by relative import ("from ..jit_synthesis import ..."), which a file start cannot answer - it
# dies with "attempted relative import with no known parent package" before it reads a word.  jit_env puts
# <checkout>/src on PYTHONPATH so this spelling works from wherever the server happens to be running.
JIT_MODULE = "xmoe_rw.workers.jit_image_worker"
# how long each half of a synthesis turn may take, and what the spare card is asked to free.  Every one of these
# can be set from the config (xmoe_rw_<name>) or the environment (XMOE_RW_<NAME>); none of them is a path.  The
# first one is how long a worker may take to answer the status check that opens a turn: a checkout whose venv has
# no torch in it fails there, a second later, instead of after a whole timeout_s of waiting for a picture that was
# never going to arrive.
JIT_DEFAULTS = {"idle_exit_s": 120.0, "timeout_s": 900.0, "demote_wait_s": 120.0, "tap_wait_s": 45.0,
                "startup_timeout_s": 30.0, "cold": 8, "taplayer": None, "probe": True, "target_free_mib": 4000,
                "per_try_s": 8.0, "ask_seeds": True, "worker_memory_max_mib": 12288, "bg_grace_s": 0.0}
# how long a worker that is about to leave may spend maturing its fork before it goes: xmoe_rw starts the learner
# right after the picture is handed over, and pauses it at a chunk boundary when this window ends (the pause is what
# writes the newest weights and ledger to SSD).  The plain per-turn path has no learner to give a window to, so 0 -
# one chunk and done - is what it has always paid, and only a kept-open worker spends an idle window learning.
# The ceiling a synthesis worker may reach before the kernel kills it, in MiB; 0 turns the guard off.  A worker that
# fell back to the CPU once unfolded a 22 GiB FP32 UNet plus 13 GiB of swap and took the machine down with it - ssh,
# the vessel, and every other app.  The same mistake inside a transient scope with MemoryMax and MemorySwapMax=0
# costs one process: the kernel OOM-kills the worker, the turn reports a dead drawer, the L2 tier goes back, and the
# OS never notices.  jit_memory_wrap() adds it, and says nothing at all on a machine that cannot.
# The scope the guard runs in: --scope execs the worker as this very process (same pid, same stdin/stdout), so the
# NDJSON pipe and worker.close()/terminate() behave exactly as they did unwrapped, and killing systemd-run kills the
# worker with it.  OOMPolicy=kill is what makes the cgroup's own OOM a plain SIGKILL of that scope.
JIT_SCOPE_ARGS = ("--user", "--scope", "--quiet")
# whether this machine answered that probe (None until it has been asked once), and the lock that keeps two turns
# starting on separate threads from probing at the same time.
_jit_scope_ready: bool | None = None
_jit_scope_lock = threading.Lock()
# The fields xmoe_rw's own worker takes as configuration: jit_synthesis._CONFIG_KINDS minus the six a request
# always carries itself (out_png / seed / width / height / steps / cfg_scale).  A name outside this set is refused
# here rather than there - the worker refuses unknown keys on purpose ("bootstap_steps" quietly drawing 32 steps
# instead of 120 is nobody's idea of a feature), and a refusal that names the settings beats one that names it.
JIT_CONFIG_FIELDS = frozenset({
    "device", "dtype", "checkpoint", "rw_state_dir", "pool_mode", "teacher", "sampler", "anchor_dim", "rank",
    "n_prompt_tokens", "prompt_dim", "pooled_dim", "n_latents", "latent_dim", "heads", "bootstrap_steps",
    "evolve_steps", "finish_steps", "replay_capacity", "replay_batch", "teacher_latent_dim", "lora_rank",
    "max_pre_tap_tokens", "teacher_seed", "latent_side", "lr", "max_grad_norm", "skip_threshold",
    "quality_threshold", "blend_low", "blend_high", "clip_weight", "think_weight", "router_weight",
    "router_observe_rate", "decode_vae", "persist", "cold_experts", "teacher_kwargs",
    # the five xmoe_rw added with its quality gate: the remembered-CLIP share each draw aims for (1st..6th), how
    # long the post-answer finish may run at all, the cos it is aiming at, how many steps it may try for that cos,
    # and how many steps of no improvement before it stops giving up on it.  Left out, no settings file can reach
    # any of them - and the 6th-draw independence from CLIP is decided by exactly these numbers.
    "blend_curve", "stage_a2_budget_s", "stage_a2_target_cos", "stage_a2_max_steps",
    "stage_a2_quality_patience",
    # and the five xmoe_rw's learning pool added: how a fork is matured relative to the picture ("inline" grows it
    # inside the turn, which is what every settings file has meant so far; "background_after_clip" ships the first
    # picture on the teacher's own conditioning and grows the fork afterwards; "silent_maturation" grows it before
    # anybody asks), plus the four ceilings that later learner works under - its step count, its seconds, and the
    # two cosines both of which must clear before a fork may graduate and CLIP may be dropped.  Left out here, no
    # settings file and no environment name can reach any of them.
    "evolve_strategy", "bg_evolve_max_steps", "bg_evolve_budget_s", "bg_evolve_target_cos",
    "bg_evolve_target_pooled",
    # and the seven that decide who conditions a picture and how the card is promised back.  Left out here, no
    # settings file and no environment name can reach them: whether the model's own encoder or the learned expert
    # draws, whether a fork graduates on an absolute cosine or on the best it reached inside its time budget,
    # whether the very first picture may be drawn by that expert, how long the distiller may run before it must
    # answer, whether the borrowed banks come home full or as empty slots for the tier to refill, whether the
    # learner may ask for room at all, and which seats a fork may be grown on at all - the slots a prompt really
    # fired on, or the coldest ones the tier could find.  Left out, a settings file that asks the pool for fired
    # experts gets no names to ask about and silently matures on cold slots instead.
    "use_default_encoder", "graduation_mode", "apply_from_first", "time_budget_s", "promote_mode",
    "bg_l2_auto_demote", "fork_source_policy",
    # and the six that decide the progressive schedule: whether a chapter cycle walks continuously (each chapter
    # shipped at its deadline from the expert alone, every chapter already drawn shipped again from newer weights),
    # whether that walk keeps teaching after the last chapter, the four-cosine bar it teaches towards, and the two
    # caps that keep an unfinished walk from running the machine.  Left out here, no settings file and no
    # environment name can reach any of them - and the walk would then mean only what xmoe_rw's own default says it
    # means, which is off.
    "progressive_rerender", "post_chapter_continue", "final_target_score", "post_chapter_budget_s",
    "post_chapter_max_steps", "post_chapter_rel_mse_ceiling"})
# ... and the keys that steer one request rather than configure it (the worker's own REQUEST_ONLY_KEYS).
# "keep_open" is the one that changes what a finished turn means: on a closing command it retires the turn and
# leaves the process, so the idle window before the next request is spent maturing the fork instead of loading a
# fresh torch and a cold bank.  xmoe_rw's loop reads it and nothing else about it.  "warm_experts" is the other
# half of what the tier can say about a fork: the (layer, expert) rows this prompt's prefill actually fired on,
# each with its fire count and the tier that holds its weights right now.  Unlike "cold_experts" - a configuration
# field, because how many cold slots to clone is a decision about the machine - which rows fired is a fact about
# one prefill, so it belongs to the request and never to a settings file.
JIT_REQUEST_KEYS = frozenset({"cmd", "hidden_pre_path", "h_post_path", "hidden_post_path", "tap_key",
                              "h_post_key", "bootstrap_prompts", "prompt", "negative_prompt", "reason",
                              "threaded", "width", "height", "steps", "cfg_scale", "seed", "out_png",
                              "keep_open", "warm_experts",
                              # the progressive schedule's own request keys: which chapters to draw again, where each
                              # re-drawn frame goes, which revision the frames belong to, the tag a chapter is
                              # remembered under, and the caps of the walk that keeps teaching after chapter four.
                              # Each one steers one request, so none of them is ever configuration.
                              "renders", "tags", "revision", "scene_tag", "budget_s", "max_steps", "target_score",
                              "rel_mse_ceiling"})
# The keys of that set a worker may honestly not know yet, and the words its refusal arrives in.  A checkout of
# xmoe_rw older than the warm fork policy refuses the row outright rather than ignoring it - "unknown request
# key(s): warm_experts; valid keys: ..." - which is that worker telling us which version it is, and one refusal
# teaching every turn that follows.  The progressive schedule's keys negotiate for the same reason: a checkout that
# predates it answers an unknown-key line, and the turn that asked must still ship its picture rather than lose the
# chapter to a worker that simply has never heard of a re-draw.
# Only the names in here negotiate: a key misspelled in a settings file is not in JIT_REQUEST_KEYS at all, and
# still falls over loudly exactly as it did before any of this existed.
JIT_NEGOTIABLE_KEYS = frozenset({"warm_experts", "renders", "tags", "revision", "scene_tag", "budget_s",
                                 "max_steps", "target_score", "rel_mse_ceiling",
                                 "progressive_rerender", "post_chapter_continue", "final_target_score",
                                 "post_chapter_budget_s", "post_chapter_max_steps",
                                 "post_chapter_rel_mse_ceiling"})
_JIT_UNKNOWN_KEY_HINT = "unknown request key(s): "
# what the workers on this machine have refused so far.  Process-wide on purpose: every turn spawns its worker out
# of the same xmoe_rw checkout, so one refusal answers for all of them and a run never loses a picture to the same
# old worker twice.  Read without the lock from jit_row (one membership test, atomic under the GIL); written under
# it, because two turns can learn the same lesson from the same line and only the first of them may report it.
_jit_refused_keys: set = set()
_jit_refused_lock = threading.Lock()
# an answer that means "the worker is finished with us", whichever of the three ways it happened: it said no, its
# stdin closed, or its own idle timer went off.  wait_for takes one of these as soon as it sees it.
_JIT_STOP_EVENTS = frozenset({"error", "eof", "idle_timeout"})
# what a caller gets to see beside the picture.  The worker's report says "mode"; the response calls it
# "synthesis_mode", because a bare "mode" beside an image means nothing.
# The switch fields of the newer contract ride along for the same reason: a reader of one turn wants to see that
# the model's own encoder stayed off, which graduation decision drew the picture, and where the walk was cut short.
# Absent from a report is absent from the response - jit_metrics copies what is there and nothing else - so an
# older worker answers byte for byte as it did before these names existed.
JIT_METRICS = ("synthesis_mode", "clip_skipped", "teacher_blend", "eval_cos", "rw_version", "cold_slots_used",
               "stage_a1_sec", "stage_a2_sec", "stage_b_sec", "overlapped_with_think", "encoder_skipped",
               "graduation_mode", "applied_from_first", "cutoff_reason", "best_cos_at_cutoff",
               "best_pooled_at_cutoff", "train_elapsed_s")
JIT_ROUNDED = {"teacher_blend": 3, "eval_cos": 3, "stage_a1_sec": 2, "stage_a2_sec": 2, "stage_b_sec": 2,
               "best_cos_at_cutoff": 3, "best_pooled_at_cutoff": 3, "train_elapsed_s": 2}
# How a learning fork is matured relative to the picture that ships, in xmoe_rw's own three spellings.  "inline" is
# the historical one - the distilling happens inside the turn - and it stays the default, because a settings file
# that never names a strategy must keep sending exactly the NDJSON lines it sent before.  The other two never make
# draw one wait for a student: the first picture leaves on the teacher's conditioning and the fork grows afterwards,
# so "never worse than plain CLIP" stops being a hope and becomes the way the turn is built.
JIT_STRATEGY_INLINE, JIT_STRATEGY_BACKGROUND = "inline", "background_after_clip"
JIT_STRATEGY_SILENT = "silent_maturation"
JIT_STRATEGIES = (JIT_STRATEGY_INLINE, JIT_STRATEGY_BACKGROUND, JIT_STRATEGY_SILENT)
# How a graduated fork is handed back to the drawing tier, in xmoe_rw's own two spellings.  "restore" is the
# historical one - the banks come back with the weights that were standing on them - and stays the default,
# because an engine that has never heard the other word must keep being understood.  "empty" remaps the borrowed
# banks and leaves the slots ownerless, so the tier's own scoring fills them with whatever is hot right now
# instead of pasting back weights nobody asks for.
JIT_PROMOTE_RESTORE, JIT_PROMOTE_EMPTY = "restore", "empty"
JIT_PROMOTE_MODES = (JIT_PROMOTE_RESTORE, JIT_PROMOTE_EMPTY)
# When a fork is allowed to graduate: at an absolute cosine ("threshold", the way it has always been), or on the
# best weights it reached inside its time budget ("anytime"), which is what lets a picture be drawn from an
# unfinished student instead of never being drawn from a learned one.
JIT_GRADUATION_MODES = ("threshold", "anytime")
# The switches that decide who conditions a picture and how the card is promised back, in the order jit_config
# resolves them.  They are configuration fields on the worker's side and, bar "use_default_encoder", the
# operator's rather than the client's; a name belongs to the request that drew the picture.
JIT_SWITCH_FIELDS = ("use_default_encoder", "apply_from_first", "graduation_mode", "time_budget_s",
                     "promote_mode", "bg_l2_auto_demote")
# The six knobs of the progressive schedule, in the order jit_config resolves them.  Same rule as the switches
# above: what this request said beats what the settings say, and neither saying anything leaves the key out of the
# row entirely, so xmoe_rw answers with its own default - off, which is every byte of the old chapter cycle.
# Unlike JIT_SWITCH_FIELDS these are not all the operator's: a chat page that turned the toggle on names
# "progressive_rerender" on the request that drew the chapter.
JIT_PROGRESSIVE_FIELDS = ("progressive_rerender", "post_chapter_continue", "final_target_score",
                          "post_chapter_budget_s", "post_chapter_max_steps",
                          "post_chapter_rel_mse_ceiling")
# The pool-side commands xmoe_rw answers with "<cmd>_ok" and never ends a turn with.  Their own request keys are not
# configuration fields, and a draw command that carried one would reach JitSynthesisConfig and be refused as
# unknown - so this permission is per command rather than global, and a mistake stays a mistake.
JIT_POOL_COMMANDS = frozenset({"fork_l2", "meta_map", "pool_status", "bg_evolve_status", "linguistic_step"})
JIT_POOL_KEYS = frozenset({"origin_key", "prefill_weight", "l1_promoted", "track", "seed_key", "nearest_fork_id",
                           "top_k", "directives", "states", "fork_id", "train_steps"})
# which track this server's forks belong to: the drawing one.  The language track is booked the same way by a
# caller that has one, out of the same ledger.
JIT_TRACK_GEN = "modality_gen"
# how long one pool ask may take.  The ledger is a JSON file and one weight file per fork - no card, no torch - so
# two seconds is already slow, and a worker that cannot answer that is not worth standing a picture behind.
_JIT_POOL_ASK_S = 2.0
# the lock a server without its own ImageGen fields falls back to, so the standing worker is still one question.
_JIT_HOLDER_LOCK = threading.Lock()
# the bootstrap pairs a first turn invents: at most this many, each of them a plausible tag line
JIT_SEED_LIMIT, JIT_SEED_MIN, JIT_SEED_MAX = 6, 4, 200
# Words that read like somebody wants a picture.  An english one has to stand alone as a word - not inside one
# ("draw" inside "withdraw" is a spreadsheet) and not inside an identifier either ("image_processor" is code);
# a japanese one is a plain substring, because japanese has no word spaces.
JIT_TRIGGERS = ("イラスト", "絵", "描い", "描く", "描画", "画像", "挿絵", "写真", "似顔絵", "スケッチ",
                "draw", "drawing", "drawn", "image", "images", "illustration", "illustrations", "picture",
                "pictures", "paint", "painting", "paintings", "photo", "photos", "sketch", "sketches",
                "artwork", "wallpaper")
JIT_BOOTSTRAP_SYSTEM = ("Invent six short english drawing prompts for a text-to-image model: varied subjects, "
                        "each one line, comma separated tags only, no numbering, no commentary.")


def _int_or(value, default=None):
    """An int, or `default` when there is no int here.  The engine's numbers arrive as text on a line; a line that
    has something unexpected where a number should be is worth one lost figure, not a lost reply."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _jit_text(cfg: dict, key: str, env: str = "") -> str | None:
    """A path or a program name out of the config, or from the environment when the config is silent.  Never a path
    this file knows by heart: an xmoe_rw checkout lives wherever its owner put it, and a server without one simply
    has no synthesis backend."""
    v = cfg.get(key)
    if not (isinstance(v, str) and v.strip()) and env:
        v = os.environ.get(env)
    return v.strip() if isinstance(v, str) and v.strip() else None


def _jit_num(cfg: dict, key: str, default, env: str = ""):
    """A number (or a toggle) for the synthesis.  Its kind follows the default, so a config that says "yes" to a
    count, or 1 to a toggle, is refused rather than quietly drawing something else."""
    raw = cfg.get(key)
    if raw is None and env:
        raw = os.environ.get(env) or None
    if isinstance(raw, str) and not raw.strip():
        raw = None
    if raw is None:
        return default
    if isinstance(default, bool):
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
        raise ValueError(f'images "{key}" must be true or false, not {raw!r}')
    if isinstance(raw, bool):
        raise ValueError(f'images "{key}" must be a number, not {raw!r}')
    try:
        val = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f'images "{key}" must be a number, not {raw!r}') from None
    if isinstance(default, int) and float(int(val)) != val:
        raise ValueError(f'images "{key}" must be a whole number, not {raw!r}')
    return int(val) if isinstance(default, int) else val


def _jit_tri(cfg: dict, key: str, env: str = ""):
    """A synthesis switch that may be left unsaid: `None` when neither the config nor the environment named one.

    Silence is not "no".  The default that decides the picture lives over in xmoe_rw - the learned expert, once a
    fork has graduated - and a settings file that wants the model's own encoder back has to arrive there as a
    considered "no" rather than as an absent field the worker cannot tell apart from a settings file that never
    heard of the switch.
    """
    raw = cfg.get(key)
    if raw is None and env:
        raw = os.environ.get(env) or None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    raise ValueError(f'images "{key}" must be true or false, not {raw!r}')


def _jit_choice(cfg: dict, key: str, env: str, allowed) -> str | None:
    """A synthesis word out of the config or the environment, checked against the names on the far side.  Unnamed
    is None, which means the worker's own default answers - a guess made here would be a default this server
    invented and an operator would spend an afternoon looking for."""
    raw = _jit_text(cfg, key, env)
    if raw is None:
        return None
    low = raw.strip().lower()
    if low not in allowed:
        raise ValueError(f'images "{key}" must be one of {", ".join(allowed)}, not {raw!r}')
    return low


def _jit_strategy(cfg: dict) -> str:
    """How this server matures a learning fork, as xmoe_rw spells it.  Unnamed it is "inline", which is what every
    settings file written before the learning pool existed means, and what keeps the plain per-turn path byte for
    byte the same.  "background_after_clip" and "silent_maturation" both let a worker stay standing between requests
    and grow the fork there instead, so the first picture never waits for a student.  A name outside those three is
    refused here, where the mistake names the settings, rather than three seconds later inside a worker that has
    already loaded torch.  XMOE_RW_EVOLVE_STRATEGY sets it without a settings file at all."""
    raw = _jit_text(cfg, "xmoe_rw_evolve_strategy", "XMOE_RW_EVOLVE_STRATEGY") or JIT_STRATEGY_INLINE
    low = raw.strip().lower()
    if low not in JIT_STRATEGIES:
        raise ValueError(f'images "evolve_strategy" must be one of {", ".join(JIT_STRATEGIES)}, not {raw!r}')
    return low


def jit_settings(cfg: dict) -> dict:
    """What the synthesis backend of this server means: where the checkout is, which python runs it, where its RW
    state grows, how long each half of a turn may take, and how the spare card is asked to make room."""
    s = {name: _jit_text(cfg, key, env) for name, key, env in JIT_PATH_KEYS}
    # the one path this file may know by heart: "auto" asks for the xmoe_rw bundled inside this repo, so a single
    # clone runs a synthesis turn without anyone writing an absolute path into a settings file.  Silence stays
    # silence, and a checkout without a worker in it stays disabled - jit_enabled is the one that answers that.
    if (s["dir"] or "").strip().lower() == "auto":
        s["dir"] = str(JIT_BUNDLED_CHECKOUT)
    for key, default in JIT_DEFAULTS.items():
        s[key] = _jit_num(cfg, f"xmoe_rw_{key}", default, env=f"XMOE_RW_{key.upper()}")
    # the same two spellings gpu_policy "l2_demote" has always accepted: "all" hands the whole tier back,
    # "target" (which the web page and older configs call "partial") only the coldest banks that reach the target
    mode = _jit_text(cfg, "xmoe_rw_demote_mode", "XMOE_RW_DEMOTE_MODE") or _jit_text(cfg, "demote_mode") or "target"
    mode = mode.strip().lower()
    mode = "target" if mode == "partial" else mode
    if mode not in ("all", "target"):
        raise ValueError(f'images "demote_mode" must be "all" or "target", not {mode!r}')
    s["demote_mode"] = mode
    # whose encoder conditions the picture.  Said, it goes to the worker as a config field and under the
    # environment name xmoe_rw reads; unsaid, it is absent from both and the worker answers for itself - which,
    # from here on, means the learned expert once a fork has graduated.  "apply_from_first" is the same question
    # asked of the very first picture, and "time_budget_s" is how long the distiller may run before it must ship
    # the best student it has rather than wait for a cosine that may never arrive.
    s["use_default_encoder"] = _jit_tri(cfg, "xmoe_rw_use_default_encoder", "XMOE_RW_USE_DEFAULT_ENCODER")
    s["apply_from_first"] = _jit_tri(cfg, "xmoe_rw_apply_from_first", "XMOE_RW_APPLY_FROM_FIRST")
    s["bg_l2_auto_demote"] = _jit_tri(cfg, "xmoe_rw_bg_l2_auto_demote")
    s["graduation_mode"] = _jit_choice(cfg, "xmoe_rw_graduation_mode", "XMOE_RW_GRADUATION_MODE",
                                       JIT_GRADUATION_MODES)
    s["promote_mode"] = _jit_choice(cfg, "xmoe_rw_promote_mode", "XMOE_RW_L2_PROMOTE_MODE",
                                    JIT_PROMOTE_MODES) or JIT_PROMOTE_RESTORE
    s["time_budget_s"] = _jit_num(cfg, "xmoe_rw_time_budget_s", 0.0, env="XMOE_RW_TIME_BUDGET_S")
    # which self-synthesis may be attempted at all, carried through as written: the worker's own kind check is the
    # one that says no to a name it does not have, and it names the settings it was read from.
    s["adapter_mode"] = _jit_text(cfg, "xmoe_rw_adapter_mode", "XMOE_RW_ADAPTER_MODE")
    s["distill_mode"] = _jit_text(cfg, "xmoe_rw_distill_mode", "XMOE_RW_DISTILL_MODE")
    # how the learning fork is matured, decided once here rather than per turn: the config's
    # "xmoe_rw_evolve_strategy" beats XMOE_RW_EVOLVE_STRATEGY beats "inline", which is every older settings file.
    s["evolve_strategy"] = _jit_strategy(cfg)
    # the progressive schedule, read the same tri-state way as the encoder switch: unsaid it stays absent from the
    # request and xmoe_rw's own default answers, which is off - every byte of the chapter cycle that ran before the
    # walk existed, one blend decision per picture and no re-draw at all.
    s["progressive_rerender"] = _jit_tri(cfg, "xmoe_rw_progressive_rerender", "XMOE_RW_PROGRESSIVE_RERENDER")
    s["post_chapter_continue"] = _jit_tri(cfg, "xmoe_rw_post_chapter_continue",
                                          "XMOE_RW_POST_CHAPTER_CONTINUE")
    # The four numbers are read with no default of their own, on purpose.  xmoe_rw keeps the figures it documents -
    # final_target_score 0.90, post_chapter_budget_s 180.0, post_chapter_max_steps 800, and the 0.25 ceiling on the
    # relative cond error - and copying them out a second time here is one more set of numbers that can drift out of
    # step with the source that actually decides the walk.  Absent here means absent on the wire, which means the
    # worker's own answer, which is what a settings file that never named one is asking for.
    for key in ("final_target_score", "post_chapter_budget_s", "post_chapter_rel_mse_ceiling"):
        s[key] = _jit_num(cfg, f"xmoe_rw_{key}", None, env=f"XMOE_RW_{key.upper()}")
    # a whole number on the wire: it counts steps, so a settings file that typed 800.0 must not send a float where
    # an int belongs (the worker's own kind check would refuse it, and the refusal would name the worker).
    cap = _jit_num(cfg, "xmoe_rw_post_chapter_max_steps", None, env="XMOE_RW_POST_CHAPTER_MAX_STEPS")
    s["post_chapter_max_steps"] = int(cap) if cap is not None else None
    # Phase O3-A: the copy-on-write bake, off by every spelling.  "xmoe_rw_cow_bake" is the switch;
    # "xmoe_rw_cow_bake_max_seats" how many seats one turn may rewrite (a seat is a pinned host pair and a write on
    # the engine's quiet boundary, so a first live connection asks for the fewest that proves the path);
    # "xmoe_rw_cow_bake_cos_min" is the reconstruction floor a packed row has to clear before the tier is asked to
    # hold it.  Read with no default of their own, like the four progressive numbers above: absent here means absent
    # on the wire, which means xmoe_rw's documented answers (off, 1 seat, 0.90) - and an unset settings file never
    # reaches the shelf at all.
    s["cow_bake"] = _jit_tri(cfg, "xmoe_rw_cow_bake", "XMOE_RW_COW_BAKE")
    seats = _jit_num(cfg, "xmoe_rw_cow_bake_max_seats", None, env="XMOE_RW_COW_BAKE_MAX_SEATS")
    s["cow_bake_max_seats"] = int(seats) if seats is not None else None
    s["cow_bake_cos_min"] = _jit_num(cfg, "xmoe_rw_cow_bake_cos_min", None, env="XMOE_RW_COW_BAKE_COS_MIN")
    return s


def jit_worker_path(s: dict) -> Path:
    """The NDJSON worker inside the checkout the config named (xmoe_rw installs it at exactly this path)."""
    return Path(s["dir"]) / "src" / "xmoe_rw" / "workers" / "jit_image_worker.py"


def jit_enabled(s: dict) -> bool:
    """The backend exists when a checkout is named and the worker is really in it.  A server without xmoe_rw does
    not offer it and does not care that it is missing: every other backend runs exactly as it did before."""
    return bool(s.get("dir")) and jit_worker_path(s).is_file()


def jit_python(s: dict) -> list[str]:
    """The interpreter and the worker: a venv of its own when the config says so (xmoe_rw needs torch, this server
    does not), else the very python this server is running under."""
    return [str(s.get("python") or sys.executable), "-m", JIT_MODULE]


def jit_src(s: dict) -> str:
    """The import root of a checkout: what `-m` needs at the head of PYTHONPATH, and nothing else."""
    return str(Path(s["dir"]) / "src")


def jit_command(s: dict) -> list[str]:
    """The resident form of a turn: NDJSON on stdin, and a self-timeout, so a worker that lost its server frees the
    card by itself instead of sitting on it until somebody notices.  In front of it, when the machine can and the
    settings did not say otherwise, the cgroup that keeps a runaway worker from taking the machine with it."""
    cmd = jit_memory_wrap(s) + jit_python(s) + ["--ndjson", "--idle-exit-s", f"{float(s['idle_exit_s']):g}"]
    grace = float(s.get("bg_grace_s") or 0.0)
    if grace > 0:
        # only when a settings file asked for it: the line every server has always run stays that exact line
        cmd += ["--bg-grace-s", f"{grace:g}"]
    return cmd


def jit_scope_ready() -> bool:
    """Can this machine put a child into a transient cgroup, right now?  Asked once and remembered: the answer is a
    fact about the machine (systemd, a session with a user bus), not about a turn, and asking again every turn would
    pay a fork for it.  Anything but a clean exit 0 - no systemd-run, no user bus, a container that refuses it, a CI
    runner - means no guard, and the worker starts directly the way it always did, quietly.  The probe runs the same
    properties the real command will, against a process that exits at once, so a machine that accepts the probe
    accepts the worker."""
    global _jit_scope_ready
    if _jit_scope_ready is None:
        with _jit_scope_lock:
            if _jit_scope_ready is None:
                ok = False
                if sys.platform == "linux" and shutil.which("systemd-run"):
                    try:
                        probe = subprocess.run(["systemd-run", *JIT_SCOPE_ARGS, "-p", "MemoryMax=64M",
                                                "-p", "MemorySwapMax=0", "-p", "OOMPolicy=kill", "--",
                                                "/bin/sh", "-c", "exit 0"],
                                               capture_output=True, timeout=15)
                        ok = probe.returncode == 0
                    except (OSError, subprocess.SubprocessError):
                        ok = False
                _jit_scope_ready = ok
    return _jit_scope_ready


def jit_memory_wrap(s: dict, scoped: bool | None = None) -> list[str]:
    """The guard a synthesis worker is started inside, or [] when there is none.  A card that could not take the
    draw used to unfold the whole UNet on the CPU instead: 22 GiB of RSS and 13 GiB of swap, an OS that stopped
    answering, and a machine nobody could ssh into until the process was killed by hand.  With a cgroup the same
    mistake costs one process - the kernel kills the worker, this turn reports a dead drawer, the L2 tier goes back,
    and nothing else on the machine notices.  "xmoe_rw_worker_memory_max_mib" (XMOE_RW_WORKER_MEMORY_MAX_MIB) says
    how much; 0 says never mind, which is what a CI job or a machine that already guards its own processes wants."""
    try:
        limit = int(float(s.get("worker_memory_max_mib") or 0))
    except (TypeError, ValueError):
        limit = 0
    if limit <= 0 or sys.platform != "linux":
        return []
    if not (jit_scope_ready() if scoped is None else scoped):
        return []
    return ["systemd-run", *JIT_SCOPE_ARGS, "-p", f"MemoryMax={limit}M", "-p", "MemorySwapMax=0",
            "-p", "OOMPolicy=kill", "--"]


def jit_env(cfg: dict, s: dict) -> dict:
    """The worker's environment: the card the root picked (worker_env), plus xmoe_rw's own src on the import path,
    so a checkout that nobody pip-installed still starts."""
    env = worker_env(cfg)
    src = jit_src(s)
    kept = [p for p in str(env.get("PYTHONPATH") or "").split(os.pathsep) if p and p != src]
    env["PYTHONPATH"] = os.pathsep.join([src] + kept)
    # a single-file SDXL checkpoint carries weights and no vocabulary, so xmoe_rw's real CLIP teacher needs a
    # tokenizer directory of its own.  Where it lives is a fact about the machine, so it travels as an environment
    # name: the config's "xmoe_rw_clip_tokenizer_dir" wins, and otherwise the one the server was started with is
    # handed on as it stands (worker_env begins from os.environ) - a settings file never has to repeat it.
    tok = _jit_text(cfg, "xmoe_rw_clip_tokenizer_dir", "XMOE_RW_CLIP_TOKENIZER_DIR")
    if tok:
        env["XMOE_RW_CLIP_TOKENIZER_DIR"] = tok
    # the switches above, under the very names xmoe_rw reads when its own config says nothing.  Said once in the
    # images section they reach a worker started by hand and a worker started inside a cgroup alike; unset, they
    # are not written at all, so a machine that has never heard of them keeps the answer it always had.
    for name, key in (("XMOE_RW_USE_DEFAULT_ENCODER", "use_default_encoder"),
                      ("XMOE_RW_APPLY_FROM_FIRST", "apply_from_first")):
        flag = s.get(key)
        if flag is not None:
            env[name] = "1" if flag else "0"
    for name, key in (("XMOE_RW_GRADUATION_MODE", "graduation_mode"),
                      ("XMOE_RW_L2_PROMOTE_MODE", "promote_mode"),
                      ("XMOE_RW_ADAPTER_MODE", "adapter_mode"),
                      ("XMOE_RW_DISTILL_MODE", "distill_mode")):
        word = str(s.get(key) or "").strip()
        if word:
            env[name] = word
    budget = float(s.get("time_budget_s") or 0.0)
    if budget > 0:
        env["XMOE_RW_TIME_BUDGET_S"] = f"{budget:g}"
    # the progressive schedule, under the very names xmoe_rw reads when its own config says nothing.  Unset, not one
    # of them is written, so a machine that has never heard of the walk keeps the answer it always had - and the
    # chapter cycle ships exactly the pictures it shipped before.
    for name, key in (("XMOE_RW_PROGRESSIVE_RERENDER", "progressive_rerender"),
                      ("XMOE_RW_POST_CHAPTER_CONTINUE", "post_chapter_continue")):
        flag = s.get(key)
        if flag is not None:
            env[name] = "1" if flag else "0"
    for name, key in (("XMOE_RW_FINAL_TARGET_SCORE", "final_target_score"),
                      ("XMOE_RW_POST_CHAPTER_BUDGET_S", "post_chapter_budget_s"),
                      ("XMOE_RW_POST_CHAPTER_REL_MSE_CEILING", "post_chapter_rel_mse_ceiling")):
        number = s.get(key)
        if number is not None:
            env[name] = f"{float(number):g}"
    if s.get("post_chapter_max_steps") is not None:
        env["XMOE_RW_POST_CHAPTER_MAX_STEPS"] = "%d" % int(s["post_chapter_max_steps"])
    # Phase O3-A: the copy-on-write bake, under the very names xmoe_rw/cow_bake.py reads when its own config says
    # nothing.  Unset is not "off said out loud" -- it is the key never being written at all, so a worker started on
    # a box that has never heard of the shelf keeps its own answer (off) and every byte of the turn it ran before.
    # The two paths ride the same rule: named in the settings file they reach the worker as the environment names it
    # reads, unnamed the packer has no tools directory to look in and the growth loop's lock stays unshared.
    bake = s.get("cow_bake")
    if bake is not None:
        env["XMOE_RW_COW_BAKE"] = "1" if bake else "0"
    for name, key in (("XMOE_RW_STRATA_TOOLS_DIR", "strata_tools_dir"),
                      ("XMOE_RW_COW_BAKE_LEDGER", "cow_bake_ledger"),
                      ("XMOE_RW_DISTILL_LOCK_PATH", "distill_lock_path")):
        place = str(s.get(key) or "").strip()
        if place:
            env[name] = place
    seats = s.get("cow_bake_max_seats")
    if seats is not None:
        env["XMOE_RW_COW_BAKE_MAX_SEATS"] = "%d" % int(seats)
    floor = s.get("cow_bake_cos_min")
    if floor is not None:
        env["XMOE_RW_COW_BAKE_COS_MIN"] = f"{float(floor):g}"
    return env


def jit_checkpoint(cfg: dict, job: dict | None = None) -> str:
    """The checkpoint this turn draws from, or "" when nobody named one.  The order is the picker beating the
    settings: the model the browser chose (the request's own "model_path"), the request's "checkpoint", then the
    images section's "checkpoint" / "model_path", then the synthesis-only spellings ("xmoe_rw_checkpoint",
    "xmoe_rw_config.checkpoint").  "" is a real answer here, not a default: xmoe_rw reads an empty checkpoint as
    Path(""), which is wherever the process happens to be, and the turn died on "IsADirectoryError: [Errno 21] Is a
    directory: '.'" instead of saying that no checkpoint had been named.  A blank (spaces included) is no name
    either, which is what keeps a settings file that carried an empty "checkpoint": "" from doing the same thing."""
    nested = cfg.get("xmoe_rw_config")
    nested = nested if isinstance(nested, dict) else {}
    for where, key in ((job, "model_path"), (job, "checkpoint"), (cfg, "checkpoint"), (cfg, "model_path"),
                       (cfg, "xmoe_rw_checkpoint"), (nested, "checkpoint")):
        if not isinstance(where, dict):
            continue
        text = str(where.get(key) or "").strip()
        if text:
            return text
    return ""


def jit_intent(words: str = "", modality: str = "image", task: str = "") -> dict:
    """What this turn wants a model to be able to do, in the shape xmoe_rw's header catalogue answers to.

    Deliberately no product names and no architecture names: an intent is a modality, a task and whatever free
    words the caller has (a prompt's own nouns, a settings hint).  A new modality - a voice, a codec - is a new
    word here, not a new branch in this file, and the header of the file in front of it is what decides."""
    hints = [str(word).strip().lower() for word in str(words or "").replace(",", " ").split() if str(word).strip()]
    return {"modality": str(modality or "").strip().lower(), "task": str(task or "").strip().lower(),
            "hints": tuple(dict.fromkeys(hints))}


def jit_header_roots(s: dict, browser=None) -> list[str]:
    """The folders a header catalogue may walk for this server: exactly the roots GET /v1/images/browse lists, so a
    model picked from a header is a model a person could have picked by hand in the browser.  A folder nobody
    mounted costs one stat and nothing else; an empty list simply means this server has nothing to look at."""
    roots = [str(Path(node["path"])) for node in list((getattr(browser, "roots", {}) or {}).values())
             if isinstance(node, dict) and str(node.get("path") or "").strip()]
    extra = str(s.get("header_roots") or "").strip()
    for raw in extra.split(","):
        if raw.strip():
            roots.append(str(Path(raw.strip())))
    return list(dict.fromkeys(roots))


def jit_header_api(s: dict):
    """xmoe_rw's header catalogue, imported from the checkout these settings point at - lazily, because a server
    that never asks about an unknown model never pays for it.  The import is torch-free by design (the catalogue
    reads bytes at the front of a file, not tensors), and None is a normal answer here: no xmoe_rw checkout, no
    header reading, and the draw keeps the model the settings named."""
    try:
        src = jit_src(s)
    except Exception:                                          # noqa: BLE001 - no checkout means no catalogue
        return None
    if not src:
        return None
    if src not in sys.path:
        sys.path.insert(0, src)
    try:
        from xmoe_rw import header_catalog as api
    except Exception:                                          # noqa: BLE001 - an older checkout without it
        return None
    return getattr(api, "match_models_by_header", None) and api


def jit_header_match(s: dict, intent, roots=None, browser=None, limit: int = 5, llm_fn=None) -> dict:
    """Which of the models on this box can do what this turn asks - decided from their headers, on the host, with
    no weights loaded and no card touched.

    xmoe_rw's catalogue keeps one row per model file (tensor names, dtype mix, name-prefix groups, size) and
    re-reads only the files whose size or mtime moved, so a disk that has not changed is woken once per change and
    not once per turn.  Scoring is deterministic first; the reasoning model is only asked to order the shortlist,
    and only when a caller hands in `llm_fn` - and it sees base names and structure, never a path or a prompt.

    {} is the answer whenever nothing can be said: xmoe_rw is not importable, no roots were named, no header met
    the intent, or the walk itself failed.  That is never an error and never a refused turn."""
    api = jit_header_api(s)
    if api is None:
        return {}
    folders = [str(item) for item in (roots if roots is not None else jit_header_roots(s, browser))
               if str(item or "").strip()]
    if not folders:
        return {}
    wanted = intent if isinstance(intent, dict) else jit_intent(str(intent or ""))
    out: dict = {"ok": False, "roots": len(folders), "n_rows": 0, "n_scored": 0, "model": "", "name": "",
                 "score": 0, "candidates": [], "notes": []}
    try:
        catalog = api.build_catalog(folders, state_dir=str(s.get("state_dir") or ""))
        found = api.match_models_by_header(catalog, wanted, llm_fn=llm_fn, limit=max(1, int(limit)))
    except Exception as e:                                     # noqa: BLE001 - an unknown model is still a model
        out["notes"].append(f"header catalogue: {e}")
        return out
    out.update({"n_rows": int(found.get("n_rows") or 0), "n_scored": int(found.get("n_scored") or 0),
                "candidates": list(found.get("candidates") or []), "notes": list(found.get("notes") or []),
                "intent": dict(found.get("intent") or wanted), "ok": bool(found.get("ok"))})
    if out["candidates"]:
        best = out["candidates"][0]
        out.update({"model": str(best.get("path") or ""), "name": str(best.get("name") or ""),
                    "score": int(best.get("score") or 0)})
    return out


def jit_header_choice(gen, cfg: dict, s: dict, job: dict, words: str = "") -> dict:
    """The header match for a turn that named no model.  A named checkpoint always wins - jit_checkpoint is what
    every draw already resolves through - so this only ever speaks for a turn that would otherwise draw on whatever
    the settings happen to name, which is the case this exists for: an unknown file in a browse folder, described by
    its own header.  The line it prints carries base names and numbers only, never a path or the prompt."""
    if jit_checkpoint(cfg, job):
        return {}
    found = jit_header_match(s, jit_intent(words), browser=getattr(gen, "browser", None))
    if not found.get("ok"):
        why = "; ".join(str(note) for note in list(found.get("notes") or [])[:2])
        gen._say(f"jit: phase=header event=nomatch rows={found.get('n_rows', 0)} roots={found.get('roots', 0)}"
                 f"{'; ' + why if why else ''}")
        return {}
    gen._say(f"jit: phase=header event=match model_base={found['name']} score={found['score']} "
             f"rows={found['n_rows']} candidates={len(found['candidates'])}")
    return found


def jit_config(cfg: dict, s: dict, job: dict | None = None) -> dict:
    """The synthesis settings for one job: the config's "xmoe_rw_config" object, then the short "xmoe_rw_<field>"
    spellings on top of it, then the two things only the server knows - where the RW state grows, and which
    checkpoint the browser picked (or the config named).  The checkpoint of the job in hand beats all of them:
    a Think-parallel turn picks its model on the request, and only the request knows it."""
    out: dict = {}
    given = cfg.get("xmoe_rw_config")
    if given is not None:
        if not isinstance(given, dict):
            raise ImageRequestError('images "xmoe_rw_config" must be an object')
        for k, v in given.items():
            if str(k) not in JIT_CONFIG_FIELDS:
                raise ImageRequestError(f'images "xmoe_rw_config" has no field "{k}"')
            out[str(k)] = v
    for k in sorted(JIT_CONFIG_FIELDS):
        if cfg.get(f"xmoe_rw_{k}") is not None:
            out[k] = cfg[f"xmoe_rw_{k}"]
    if s.get("state_dir"):
        out["rw_state_dir"] = s["state_dir"]
    ck = jit_checkpoint(cfg, job)
    if ck:
        out["checkpoint"] = ck
    else:
        out.pop("checkpoint", None)        # a blank is worse than nothing: it means the folder the worker runs in
    # xmoe_rw's own defaults, said out loud rather than left to chance.  "device": "auto" is cuda with bf16 where a
    # card answered and cpu only where none did; the old cpu default unfolded a 10 GiB FP32 UNet into host RAM for
    # one 1024x1024 draw.  "teacher": "auto" reads the CLIP-L and OpenCLIP-G towers that really are inside the
    # chosen checkpoint - xmoe_rw's config default is the synthetic stand-in, which would keep every turn teaching
    # from a made-up CLIP while a real one sat unread in the same file.  A settings file that named either one
    # keeps it: these are defaults, not overrides.
    out.setdefault("device", "auto")
    out.setdefault("teacher", "auto")
    # and the strategy, said out loud for the same reason: xmoe_rw's own default is "inline", and a settings file
    # that turned the background strategy on by an environment name has to reach the worker to mean anything.  A
    # value that is not a name at all (a settings file that typed 0.5 where a strategy belongs) is passed through
    # untouched - this function is a carrier, and the worker's own kind check is the one that says no.
    out.setdefault("evolve_strategy", str(s.get("evolve_strategy") or JIT_STRATEGY_INLINE))
    # the switches, in the order of who knows best: what this request said (a chat page asking for the model's own
    # encoder is the client's business), then what the settings say, and if neither said a word the key stays
    # absent and xmoe_rw's own default answers.  A value already carried by "xmoe_rw_config" is left alone,
    # because that object is the operator naming the worker's field directly.
    for key in JIT_SWITCH_FIELDS:
        asked = job.get(key) if isinstance(job, dict) else None
        if asked is not None:
            out[key] = asked
        elif key not in out and s.get(key) is not None:
            out[key] = s[key]
    # the progressive schedule, resolved in exactly the same order and for the same reasons: the page that turned
    # the toggle on knows best, then the settings file, then - neither saying a word - the key stays out of the row
    # and xmoe_rw's own default answers.  A settings file that named one inside "xmoe_rw_config" is left alone.
    for key in JIT_PROGRESSIVE_FIELDS:
        asked = job.get(key) if isinstance(job, dict) else None
        if asked is not None:
            out[key] = asked
        elif key not in out and s.get(key) is not None:
            out[key] = s[key]
    return out


def jit_resident(row_cfg: dict) -> bool:
    """May a turn leave its worker standing between requests?  Only a background strategy.  "inline" does all of its
    growing inside the turn, so a kept-open worker would sit on the card learning nothing and the plain shape - one
    process per picture, gone when the picture is - is what it has always been and stays what it is."""
    return str((row_cfg or {}).get("evolve_strategy") or JIT_STRATEGY_INLINE) != JIT_STRATEGY_INLINE


def jit_reset_refusals() -> None:
    """Forget what the workers refused - what a fresh xmoe_rw checkout means, and what a test that wants to watch
    the first refusal happen needs to be able to ask for."""
    with _jit_refused_lock:
        _jit_refused_keys.clear()


def jit_note_refusal(row) -> bool:
    """Did that answer mean "I have no such key"?  If it did, remember which of the negotiating keys it named, and
    say whether anything new was learned.

    The worker's own words are the only contract there is: it refuses an unknown key on purpose, and the names come
    out in front ("unknown request key(s): warm_experts; valid keys: apply_from_first, ..."), so the part before
    the ";" is split on commas and kept only where it names something in JIT_NEGOTIABLE_KEYS.  A refusal that names
    none of them - a missing argument, a value that is not a number, a dead session - is handed straight back to
    the turn to report, because a command that failed for a real reason does not get better the second time.
    An answer that is not an error at all is not looked at."""
    if not isinstance(row, dict) or str(row.get("event") or "") != "error":
        return False
    text = " ".join(str(row.get(k) or "") for k in ("error", "reason", "message"))
    at = text.find(_JIT_UNKNOWN_KEY_HINT)
    if at < 0:
        return False
    named = text[at + len(_JIT_UNKNOWN_KEY_HINT):].split(";", 1)[0]
    learned = {name.strip() for name in named.split(",")} & JIT_NEGOTIABLE_KEYS
    if not learned:
        return False
    with _jit_refused_lock:
        fresh = bool(learned - _jit_refused_keys)
        _jit_refused_keys.update(learned)     # not "|=": that operator would make the module's set a local
    return fresh


def jit_send_once(worker, row: dict, events, timeout_s: float,
                  cancel: threading.Event | None = None) -> tuple[dict | None, bool]:
    """One command down and the answer back, with exactly one retry when the answer was "I have no such key".

    Returns (the answer row, whether the worker is still there).  Not-alive means the pipe closed - the worker died
    before taking the command - which is the one thing a synthesis turn is allowed to settle on, and the caller
    says so in its own words.  A refusal is the opposite: a healthy worker that simply predates part of this
    contract, so the same command goes down again with the refused keys taken out and the turn gets back exactly
    the request that used to work.  jit_note_refusal remembers the lesson for every later row, so that round trip
    is paid once per process and never again.

    The answer is read by the caller just as it always was: wait_for already returns the first row whose event it
    was waiting for or that says the worker is finished with us, so an "error" still reaches the turn's own check
    (or _jit_settled) holding whatever the worker said."""
    if not worker.send(row):
        return None, False
    got = worker.wait_for(events, timeout_s, cancel)
    if jit_note_refusal(got) and any(k in row for k in JIT_NEGOTIABLE_KEYS):
        again = {k: v for k, v in row.items() if k not in JIT_NEGOTIABLE_KEYS}
        if not worker.send(again):
            return None, False
        return worker.wait_for(events, timeout_s, cancel), True
    return got, True


def jit_row(cmd: str, cfg: dict, s: dict, job: dict | None = None, **over) -> dict:
    """One NDJSON request, carrying only keys xmoe_rw's worker accepts.  It refuses an unknown one loudly, and this
    refuses it before that, so the mistake names the settings rather than the worker.  `job` is the turn's own
    request: it is what tells the worker which checkpoint the browser picked, and a synthesis command sent without
    it asks xmoe_rw to draw from a folder."""
    row = {"cmd": str(cmd)}
    pooling = str(cmd) in JIT_POOL_COMMANDS
    for k, v in {**jit_config(cfg, s, job), **over}.items():
        if k == "cmd" or v is None:
            continue
        if k in JIT_NEGOTIABLE_KEYS and k in _jit_refused_keys:
            continue        # every worker here has refused it: send the request that used to work
        if k not in JIT_REQUEST_KEYS and k not in JIT_CONFIG_FIELDS and not (pooling and k in JIT_POOL_KEYS):
            raise ImageRequestError(f"the xmoe_rw synthesis worker has no {k!r} to be told")
        row[k] = v
    return row


def jit_metrics(rep) -> dict:
    """The self-evolution figures a caller wants beside the picture: which mode grew it, whether CLIP was skipped,
    how close the grown conditions came to CLIP's own, which slots fired, and where the seconds went."""
    if not isinstance(rep, dict):
        return {}
    out = {}
    for key in JIT_METRICS:
        src = "mode" if key == "synthesis_mode" else key
        if src not in rep:
            continue
        value = rep[src]
        if key in JIT_ROUNDED and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = round(float(value), JIT_ROUNDED[key])
        out[key] = value
    return out


def jit_last_row(log: str) -> dict:
    """The worker's last answer out of its own log - the done row, with every metric still on it.  The log is the
    only copy that survives a turn, so a report that wants the numbers reads them from there."""
    for line in reversed(str(log or "").strip().splitlines()):
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            row = json.loads(s)
        except ValueError:
            continue
        if isinstance(row, dict):
            return row
    return {}


def jit_tap_dir(gen: ImageGen) -> Path:
    """Where a turn's hidden states land: under the images folder, never /tmp.  The engine writes into it, and the
    thing that still names it is the thing that removes it - which for a chapter-cycled answer is the request, not
    the turn: every chapter ask re-sends the same tap= words off the request's own cancel event
    (serve/server.py tap_suffix), so a folder that went away with chapter one's turn left chapters two and three
    asking the engine to flush hidden states into a directory that had already been swept.  On the live box that
    read as "h_pre-10.npy.tmp-...: No such file or directory", twice per chapter."""
    return Path(tempfile.mkdtemp(prefix="jit-tap-", dir=str(gen.dir)))


def jit_sweep_tap(path) -> None:
    """The tap folder and the .npy files in it, gone - the way a job folder goes.  They are one turn's private
    scratch: up to 256 rows of the vessel's own activations, worth keeping for exactly as long as the turn is."""
    d = Path(path)
    for p in sorted(d.glob("h_*.npy"), reverse=True):
        with contextlib.suppress(OSError):
            p.unlink()
    with contextlib.suppress(OSError):
        d.rmdir()


def jit_tap_suffix(tap_dir, cold: int = 8, taplayer=None) -> str:
    """The words a request line grows when a turn wants its own hidden states: tap=, cold=, and taplayer= when the
    config named a layer.  The engine reads one word per argument, so a directory with a space in it asks for
    nothing at all - the tap is a favour, never a reason for a reply to fail."""
    d = str(tap_dir or "").strip()
    if not d or any(c.isspace() or ord(c) < 32 for c in d):
        return ""
    out = f" tap={d} cold={max(0, int(cold))}"
    if taplayer is not None:
        out += f" taplayer={max(0, int(taplayer))}"
    return out


def parse_cold(value) -> list:
    """The engine's cold list - "l:e,l:e" off a TAP line, or already a list of pairs - as [[layer, expert], ...].
    An unreadable entry is dropped rather than failed: one lost cold slot costs a clone, not the picture."""
    out: list = []
    if value is None:
        return out
    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = []
    for item in items:
        pair = item if isinstance(item, (list, tuple)) and len(item) == 2 else str(item).strip().split(":")
        if len(pair) != 2:
            continue
        try:
            out.append([int(pair[0]), int(pair[1])])
        except (TypeError, ValueError):
            continue
    return out


# the two tiers xmoe_rw's own ranking reads (l2_fork_pool.rank_warm_experts).  Anything else - a row the tier has
# let go, a tier of its own - is a seat no card can run this instant, and a fork grown on one is worse than no
# fork at all, so it never reaches the pool.
JIT_WARM_TIERS = frozenset({"L2", "L2-L1", "L1"})
# how many fired rows one request may name.  The engine already caps the word it prints (FNX_TAP_WARM, default 16);
# this is the same ceiling seen from this side, so a hand-written tap line cannot ask the pool to rank a thousand.
JIT_WARM_CAP = 16


def parse_warm(value) -> list:
    """The engine's warm list, read as gently as parse_cold reads the cold one.

    Three shapes are accepted: the one word off a TAP line ("l:e:fires:TIER,l:e:fires:TIER,..."), a list of such
    words, and a list of dicts that already names its fields.  The dict form is what a richer engine will send one
    day, so a fire count is read under each of the names it may honestly arrive as ("fire_count", "count",
    "fires").  An entry that cannot be read is dropped rather than failed - one lost warm row costs a fork, not the
    picture - and the tier is upper-cased so an engine that spells it lower still books it."""
    out: list = []
    if value is None:
        return out
    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = []
    for item in items:
        if isinstance(item, dict):
            fires = item.get("fire_count")
            if fires is None:
                fires = item.get("count", item.get("fires"))
            entry = {"layer": item.get("layer"), "expert": item.get("expert"), "fires": fires,
                     "tier": str(item.get("tier") or "").strip().upper()}
        else:
            parts = str(item).strip().split(":")
            if len(parts) != 4:
                continue
            entry = {"layer": parts[0], "expert": parts[1], "fires": parts[2], "tier": parts[3].strip().upper()}
        out.append(entry)
    return out


def jit_warm_experts(pre: dict) -> list:
    """The experts this turn's prefill fired, in the six-key shape xmoe_rw's learning pool books them
    (l2_fork_pool.warm_experts_from_rows): layer, expert, tier, fire_count, router_weight, score.

    Three things are dropped here rather than argued about downstream, because the pool's own ranking drops them
    the same way and the request is one JSON line on a pipe: a row that never fired, a row no tier can run right
    now, and a pair named twice.  What is left is ordered the way the engine ordered it - fires descending, then
    the lower layer, then the lower expert - and cut at JIT_WARM_CAP.  router_weight stays 0.0 on purpose: the
    engine's tally counts how often the router chose a row, not what one token of its weights said, and the pool
    reads the count.  score carries that same count, so a reader never has to work out which figure the ordering
    was decided on."""
    rows: list = []
    seen: set = set()
    for entry in parse_warm((pre or {}).get("warm")):
        try:
            layer = int(entry.get("layer"))
            expert = int(entry.get("expert"))
            fires = int(entry.get("fires") or 0)
        except (TypeError, ValueError):
            continue
        tier = str(entry.get("tier") or "")
        if fires <= 0 or tier not in JIT_WARM_TIERS:
            continue
        if (layer, expert) in seen:
            continue
        seen.add((layer, expert))
        rows.append({"layer": layer, "expert": expert, "tier": tier, "fire_count": fires,
                     "router_weight": 0.0, "score": float(fires)})
    rows.sort(key=lambda row: (-row["fire_count"], row["layer"], row["expert"]))
    return rows[:JIT_WARM_CAP]


def jit_warm_note(say, pre: dict) -> list:
    """The fired experts this turn may grow a fork on, with one line of server log saying how many there were.

    The count is the number worth logging: warm_experts=0 is what a run that fell back to cold slots looks like
    from the outside - it is the line that says whether the tier is answering at all - and 0 is a legitimate
    answer right after a promote in "empty" mode, while the parked rows are still coming back up from L3.  Only
    numbers and tier names leave here; no path, no prompt."""
    warm = jit_warm_experts(pre)
    if callable(say):
        if warm:
            top = warm[0]
            say(f"synthesis: warm_experts={len(warm)} (hottest layer={top['layer']} expert={top['expert']} "
                f"fire_count={top['fire_count']} tier={top['tier']})")
        else:
            say("synthesis: warm_experts=0 (the tier named nothing it can run this instant)")
    return warm


def last_words(messages) -> str:
    """The newest user turn of a conversation as one string ("" when there is none)."""
    for msg in reversed(list(messages) if isinstance(messages, list) else []):
        if not isinstance(msg, dict) or str(msg.get("role") or "") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):     # openai's multimodal shape: keep the words, drop the pictures
            return " ".join(str(part.get("text") or "") for part in content
                            if isinstance(part, dict) and part.get("type") in (None, "text"))
    return ""


def should_pre_evolve(messages) -> bool:
    """May this turn start growing the RW slots before its answer is in?  Only when the newest user turn reads like
    somebody wants a picture.  Chat that never mentions one never pays for a demote and never starts a worker; and
    the verdict of the side ask still decides whether anything is drawn at all, so a false positive here costs a
    turn's worth of waiting, not a wrong picture."""
    text = last_words(messages)
    if not text:
        return False
    low = text.lower()
    for word in JIT_TRIGGERS:
        if word.isascii():
            if re.search(rf"(?<![a-z0-9_]){re.escape(word)}(?![a-z0-9_])", low):
                return True
        elif word in text:
            return True
    return False


def tap_row(line, tap_dir=None) -> dict | None:
    """One "TAP ..." line from the engine -> what it announced, or None for a line that is not ours.

    pre= is the [rows, dim] block the prompt pushed through a late layer (the rows the 5070's prefill booster
    read), cold= the (layer, expert) pairs the routing tally fired least often; post= is the row of that layer's
    read that ended the answer.  warm= is the other end of the same tally: the pairs it fired most often that some
    tier can still run, each as l:e:fires:TIER, for the learner that grows a fork on the slots a prompt actually
    used instead of on the coldest ones it could find.  A word an older engine never prints, and read as gently as
    parse_cold reads the cold list - a tap line missing it means no warm rows, never a lost picture.  Both paths are
    the engine's, under the directory the turn handed it - so a turn only ever reads its own rows, even when two
    turns are alive at once."""
    s = str(line or "").strip()
    if not s.startswith("TAP "):
        return None
    f = s.split()
    if len(f) < 3:
        return None
    fields = {}
    for word in f[2:]:
        key, sep, val = word.partition("=")
        if sep:
            fields[key] = val
    kind = "pre" if "pre" in fields else "post" if "post" in fields else None
    if kind is None:
        return None
    path = str(fields[kind])
    if tap_dir:
        base = str(tap_dir).rstrip("/")
        if not path.startswith(base + "/"):
            return None
    out = {"kind": kind, "path": path, "seq": _int_or(f[1])}
    for key, name in (("pre_rows", "rows"), ("rows", "rows"), ("dim", "dim"), ("layer", "layer")):
        if key in fields:
            out[name] = _int_or(fields[key])
    if "cold" in fields:
        out["cold"] = parse_cold(fields["cold"])
    if "warm" in fields:
        out["warm"] = parse_warm(fields["warm"])
    return out


def jit_policy_cfg(cfg: dict, s: dict) -> dict:
    """The settings the L2 step-down uses for a synthesis turn.  This is the patient one: unlike a plain draw, the
    ask goes out while an answer is still being decoded, so ModelBusy is the expected first answer and the ask
    simply waits for a quiet token boundary - in per_try_s bites, for as long as demote_wait_s allows."""
    mode = str(cfg.get("demote_mode") or s["demote_mode"] or "all").strip().lower()
    if mode == "partial":
        mode = "target"
    if mode not in ("all", "target"):
        raise ImageJobFailed(f'images "demote_mode" must be "all" or "target", not {cfg.get("demote_mode")!r}')
    per = max(0.5, float(s["per_try_s"]))
    wait = max(per, float(s["demote_wait_s"]))
    return {"demote_mode": mode, "target_free_mib": int(cfg.get("target_free_mib") or s["target_free_mib"] or 0),
            "allow_pf_bypass": bool(cfg.get("allow_pf_bypass", True)), "timeout_s": per,
            "tries": max(3, int(-(-wait // (per + 0.5))))}


def jit_apply_verdict(job: dict, verdict: dict, cfg: dict) -> dict:
    """What the model decided becomes what the worker draws.  In place, so the job keeps the L2 figures it is
    already carrying and the report still lines up with the turn that made them."""
    job["prompt"] = str(verdict.get("prompt") or job.get("prompt") or "")
    if verdict.get("negative_prompt"):
        job["negative_prompt"] = str(verdict["negative_prompt"])
    shape = usable_size(verdict.get("size"), cfg)
    if shape:
        job["width"], job["height"] = parse_size(shape, int(cfg.get("max_side") or 2048))
    # which remembered scene this turn is: the chapter cycle names it, and the grow has to hear it on the same
    # command that carries the tap, because a first chapter's pair is booked at pre_evolve -- by then no picture
    # has been drawn, so a tag that only ever arrived with the render would leave chapter one out of the ledger a
    # re-draw reads.  Unnamed turns keep their tag off the row entirely (jit_row drops a None), which is the
    # request that ran before the walk existed.
    if verdict.get("scene_tag"):
        job["scene_tag"] = str(verdict["scene_tag"])
    return job


def _jit_seed_lead(row: str) -> str:
    """One bootstrap pair with the scaffolding of a list off it: a model that was asked for lines almost always
    numbers them, and the numbering is not part of the drawing prompt."""
    return re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", row, count=1)


def parse_seeds(text) -> list:
    """The bootstrap pairs out of the model's answer: at most JIT_SEED_LIMIT drawing prompts (a json array if it
    wrote one, else one per line).  Numbering, bullets, quotes and leftover punctuation go."""
    out: list = []
    s = str(text or "").strip()
    if not s:
        return out
    head, tail = s.find("["), s.rfind("]")
    rows = None
    if 0 <= head < tail:
        try:
            got = json.loads(s[head:tail + 1])
            rows = got if isinstance(got, list) else None
        except ValueError:
            rows = None
    if rows is None:
        rows = s.splitlines()
    for item in rows:
        one = _jit_seed_lead(str(item).strip())
        while True:
            # a quote outside a comma outside a quote: peel until the line stops shrinking, then it is the prompt
            trimmed = one.strip().strip("\"'").strip(" \t-,.;")
            if trimmed == one:
                break
            one = trimmed
        if JIT_SEED_MIN <= len(one) <= JIT_SEED_MAX:
            out.append(one)
        if len(out) >= JIT_SEED_LIMIT:
            break
    return out


def jit_seeds(gen: ImageGen, cfg: dict, s: dict) -> list:
    """The bootstrap pairs for a state directory that does not exist yet.  A config may simply own them
    ("xmoe_rw_bootstrap_prompts"); otherwise the vessel is asked, in one breath of its own - and only ever once the
    tier has been taken, never in the middle of a move: Service.fifo is not reentrant, and asking from inside one
    of its own moves is how a turn that never ends is born."""
    given = cfg.get("xmoe_rw_bootstrap_prompts")
    if isinstance(given, (list, tuple)):
        return [str(x).strip() for x in given if str(x).strip()][:JIT_SEED_LIMIT]
    if not s.get("ask_seeds") or not s.get("state_dir") or Path(s["state_dir"]).exists():
        return []
    ask = getattr(gen, "seed_ask", None)
    if not callable(ask):
        return []
    started = time.monotonic()
    # the vessel is about to be asked for the words a cold state directory learns from.  It is one breath of the
    # model's own, and on the live box it is the first thing a turn spends seconds on - so both halves of it are
    # said out loud, and a turn that never got past it can be read off the log without a stopwatch.
    gen._say("jit: phase=seed event=ask")
    try:
        seeds = parse_seeds(ask())
    except Exception:                                 # a missing vocabulary never costs the picture
        gen._say(f"jit: phase=seed event=failed elapsed_s={time.monotonic() - started:.3f}")
        return []
    gen._say(f"jit: phase=seed event=collected pairs={len(seeds)} "
             f"elapsed_s={time.monotonic() - started:.3f}")
    return seeds


def jit_probe_body(model, words: str, nonce: str = "") -> dict:
    """A chat request whose only purpose is to leave a tap behind: one token of answer, the picture's own words as
    the prompt.  The ask rides through the very same request line, so tap= goes with it and the rows are real.
    A nonce prepended to the words forces extra prefill rows when the prompt would otherwise reuse its whole cache."""
    content = str(words or "a picture")
    if nonce:
        content = nonce + " " + content
    return {"model": model or MODEL_NAME,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 1, "temperature": 0.0, "stream": False}


def jit_progress_note(row) -> str:
    """One learning event, as one line of this server's log: ``jit: phase=seed event=collected pairs=3 ...``.

    xmoe_rw speaks its progress on the very channel it answers on - ``{"event": "progress", "phase": ...,
    "kind": ...}`` - because a distiller that only reports at the end is a distiller nobody can watch.  Flattened
    to ``key=value`` and prefixed like every other ``[strata]`` line, it is greppable from the same place an
    operator already greps, and it carries only numbers, names and short words: the worker sanitized its own
    row, so there is no prompt text and no path in here to keep out.
    """
    given = row if isinstance(row, dict) else {}
    head = ("event", "phase", "kind", "elapsed_s")
    parts = ["jit:",
             f"phase={given.get('phase') or '-'}",
             f"event={given.get('kind') or given.get('event') or '-'}",
             f"elapsed_s={given.get('elapsed_s') if given.get('elapsed_s') is not None else '-'}"]
    for key, value in given.items():
        if str(key) in head or value is None:
            continue
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=True, separators=(",", ":"))
        parts.append(f"{key}={text}" if " " not in text else f'{key}="{text}"')
    return " ".join(str(x) for x in parts)[:400]


# ---------------------------------------------------------------------------------- the standing synthesis worker
class JitWorker:
    """One standing xmoe_rw synthesis worker: NDJSON commands down its stdin, NDJSON answers up from a reader
    thread that mirrors every line into this turn's log.

    The reader puts each json answer on a queue as well, so a turn can wait for "pre_evolve_ready" without holding
    anything, and keeps the log because that is the only copy of the numbers that outlives the turn.  Nothing here
    imports torch: the worker is a separate process on purpose.  It ends with the turn that made it, which is what
    every settings file has meant so far; a background strategy may instead ask it to stay standing between turns
    ("resident", below) and mature its fork in the idle window."""

    def __init__(self, gen: ImageGen, cfg: dict, s: dict, work: Path):
        self.gen, self.cfg, self.s, self.work = gen, cfg, s, work
        self.log_path = Path(work) / "jit.log"
        self.rows: queue.Queue = queue.Queue()
        self.seen: list = []
        self.last: dict = {}
        self.eof = False
        self.proc = None
        self._logf = None
        self._closed = False
        # A worker that outlives its turn (a background strategy asked for it, see jit_hatch) is the server's, not
        # the turn's: busy says a turn is speaking to it right now, and sweeps says this worker's own folder is the
        # one to delete when it finally goes away.  Both default to the per-turn shape, where the caller made the
        # folder, the caller's harvest deletes it, and close() ends everything this worker knows about.
        self.resident = False
        self.busy = False
        self.sweeps = False

    def start(self) -> None:
        try:
            self._logf = open(self.log_path, "w", encoding="utf-8", errors="replace")
        except OSError as e:
            raise ImageJobFailed(f"the xmoe_rw synthesis log could not be opened ({self.log_path}): {e}") from e
        try:
            from serve import lifeline
            # stderr goes to the log and never into the pipe: starting a module that the package already imported
            # answers with runpy's RuntimeWarning, and torch writes plenty of its own to stderr.  Merged into stdout
            # they would ride the NDJSON channel - parsed as nothing, echoed as noise, and in the way of the one
            # reader that decides whether this turn gets a picture.
            self.proc = lifeline.popen(jit_command(self.s), "image", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=self._logf, env=jit_env(self.cfg, self.s), cwd=str(self.work),
                                       text=True, errors="replace", bufsize=1)
        except OSError as e:
            with contextlib.suppress(OSError):
                self._logf.close()
            raise ImageJobFailed(f"the xmoe_rw synthesis worker did not start: {e}") from e
        threading.Thread(target=self._pump, daemon=True, name="xmoe-jit-worker").start()

    def _pump(self) -> None:
        try:
            for line in self.proc.stdout:
                self._note(line)
        except Exception:                                  # noqa: BLE001 - a card that goes away mid-answer
            pass
        finally:
            self.eof = True
            self.rows.put(None)

    def _note(self, line: str) -> None:
        """One line out of the worker: into the log always, into the queue only when it is a json answer."""
        with contextlib.suppress(OSError):
            self._logf.write(line)
            self._logf.flush()
        s = str(line or "").strip()
        if s.startswith("{"):
            try:
                row = json.loads(s)
            except ValueError:
                row = None
            if isinstance(row, dict):
                self.seen.append(row)
                self.last = row
                self.rows.put(row)
                if str(row.get("event") or "") == "progress":
                    # the learner telling us where it got to.  Relay it and keep listening: a progress row is not
                    # an answer anybody is waiting for, and wait_for throws it away exactly as it always did -
                    # what changed is only that the turn's waiting now leaves a trail in the server log behind it.
                    self.gen._say(jit_progress_note(row))
                    return
                self.gen._say(f"synthesis: {row.get('event') or row.get('error') or 'answer'}")
                return
        if s:
            self.gen._say(f"synthesis: {s[:400]}")

    def send(self, row: dict) -> bool:
        """One command down.  False means the worker is gone: the turn then settles on its own instead of raising,
        because a synthesis that cannot start is allowed to cost a picture and nothing else."""
        if self.proc is None or self.eof or self.proc.poll() is not None:
            return False
        try:
            self.proc.stdin.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def gone(self) -> bool:
        """Is this worker finished with us - its stdout closed, or its process gone?  wait_for answers None for
        three quite different things (it ran out of time, the client left, the worker died); this tells the dead
        one apart, so a turn reports what actually happened instead of blaming the clock for a crashed torch."""
        return bool(self.eof) or (self.proc is not None and self.proc.poll() is not None)

    def askable(self) -> bool:
        """May somebody other than a turn ask this worker a question - a status check, the ledger?  Only a standing
        worker that is idle and not being hung up on.  One reader thread owns its stdout and wait_for throws away
        every answer it was not waiting for, so a status question asked in the middle of a draw would quietly eat
        the turn's own "done" and leave that turn to time out holding a finished picture."""
        return bool(self.resident) and not self.busy and not self._closed and not self.gone()

    def healthy(self, cancel: threading.Event | None = None, timeout: float | None = None) -> dict | None:
        """Ask the worker whether it is alive before asking it for anything.  "status" is what xmoe_rw's own loop
        answers with {"event": "status"}, and it changes nothing about a turn - with no session yet it just reports
        state "new" - so it is the one question that may be asked at any moment, including the very first.  Note
        there is no bare "ready" to wait for: the worker's first word is its answer to the first command, and
        "pre_evolve_ready" means Stage A-1 stopped, which is a different thing entirely.  None means it never
        answered, and the caller settles the turn instead of drawing from a process that is not there."""
        if not self.send({"cmd": "status"}):
            return None
        row = self.wait_for(("status",), float(timeout or self.s.get("startup_timeout_s") or 30.0), cancel)
        return row if isinstance(row, dict) and row.get("event") == "status" else None

    def wait_for(self, events, timeout: float, cancel: threading.Event | None = None) -> dict | None:
        """The next answer whose event is in `events`, or one that says the worker is finished with us ("error",
        its stdin closed, its idle timer).  None means the wait ran out; the caller decides whether that was a
        timeout or a client that hung up."""
        wanted = {str(e) for e in events}
        until = time.monotonic() + max(0.0, float(timeout))
        while True:
            left = until - time.monotonic()
            if left <= 0:
                return None
            try:
                row = self.rows.get(timeout=min(left, 0.5))
            except queue.Empty:
                if self.eof or (cancel is not None and cancel.is_set()):
                    return None
                continue
            if row is None or row.get("event") in wanted or row.get("event") in _JIT_STOP_EVENTS:
                return row

    def close(self) -> None:
        """Hang up, and stop it if it is still thinking.  Never raises - this runs from a finally, on the way back
        from a picture, a failure and a client that closed the tab."""
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc is not None and self.proc.stdin is not None:
                self.proc.stdin.close()             # the worker's own loop ends on stdin eof (its "eof" event)
        except OSError:
            pass
        try:
            if self.proc is not None and self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
        except OSError:
            pass
        if self._logf is not None:
            with contextlib.suppress(OSError):
                self._logf.close()
        if self.sweeps:
            # a per-turn worker's folder belongs to the job that made it (its harvest deletes it); a worker that
            # outlived its turns owns this folder, and the turn that finally closes it is the one that tidies up
            ImageGen._sweep(self.work)

    def log(self) -> str:
        """Everything the worker said, which is where a report reads its numbers back from."""
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""


def jit_holder_lock(gen) -> threading.Lock:
    """The lock around the one worker a server keeps standing between turns.  An ImageGen makes its own; asking a
    bare object (a test double, a config that never built a generator) still gets a lock, so the helpers below never
    have to know which they were handed."""
    return getattr(gen, "jit_holder_lock", None) or _JIT_HOLDER_LOCK


def jit_retire(worker) -> None:
    """Take a worker down for good, folder and all.  Never under the holder lock: closing waits on the process, and
    no turn may queue behind a torch interpreter that is on its way out."""
    if worker is None:
        return
    with contextlib.suppress(Exception):
        worker.close()


def jit_hatch(gen, cfg: dict, s: dict) -> tuple:
    """A worker for one turn, and whether the server keeps it afterwards.

    A background strategy matures its fork between turns, so the process has to outlive the turn that started it:
    the server keeps exactly one such worker, and the next request that arrives finds it already warm - no fresh
    torch, no cold clone bank, and the idle window in between spent learning instead of loading.  A request that
    finds the standing one busy starts a private one rather than queueing behind a draw it cannot interrupt, and a
    request that finds it gone plants a new one in its place.  The picture lands in the worker's own folder, which
    only that worker's final close() deletes - the turn's scratch is never the folder a resident worker works in.
    -> (worker, adopted)"""
    lock = jit_holder_lock(gen)
    stale = None
    with lock:
        holder = getattr(gen, "jit_holder", None)
        if holder is not None and (holder.gone() or holder._closed):
            # it walked away between turns: its folder is still here, and it goes with it
            stale, gen.jit_holder = holder, None
        adopted = holder is not None and not holder.busy
        if adopted:
            holder.busy = True
            worker = holder
        else:
            work = Path(tempfile.mkdtemp(prefix="jit-resident-", dir=str(gen.dir)))
            fresh = JitWorker(gen, cfg, s, work)
            fresh.resident, fresh.sweeps = True, True
            try:
                # started here, inside the lock: a turn that adopts this worker must never see one that is still
                # coming into the world, and two turns asking at the same moment must not both plant one
                fresh.start()
            except BaseException:
                fresh.close()
                ImageGen._sweep(work)
                raise
            # The turn that planted this worker is speaking to it right now, and it is marked so before it ever
            # becomes the server's holder.  A holder that reads idle during its own first turn lets a status
            # page slip a bg_evolve_status into the same pipe, and wait_for throws away the "status" answer that
            # first turn was waiting for - which is how the very first picture timed out holding a finished png.
            fresh.busy = True
            if holder is None:
                gen.jit_holder = fresh        # nothing was standing: this one is the server's from now on
            worker = fresh
    jit_retire(stale)
    return worker, adopted


def jit_park(gen, worker) -> None:
    """The turn is over and the worker is still standing: hand it back idle.  Whoever finds it next takes it over at
    a step boundary (xmoe_rw's own yield_background), so a learner is never two writers into one manifest.  A worker
    whose process went away takes its folder with it; a private one - the second request of the same moment - simply
    ends, because the server already has somebody standing."""
    lock = jit_holder_lock(gen)
    with lock:
        holder = getattr(gen, "jit_holder", None)
        if worker.gone() or worker._closed:
            if holder is worker:
                gen.jit_holder = None
            theirs, own = None, worker
        elif holder is None or holder is worker:
            worker.busy = False
            gen.jit_holder = worker
            theirs = own = None
        elif holder.gone() or holder._closed:
            worker.busy = False
            gen.jit_holder = worker
            theirs, own = holder, None
        else:
            theirs, own = None, worker         # somebody else is standing, and this turn asked about itself
    jit_retire(theirs)
    jit_retire(own)


def jit_fork_rows(pre: dict) -> list:
    """Which host experts this turn's prefill fired, as the pool wants them.

    The engine's cold list is pairs ("layer:expert"), which is the row the pool calls an origin: L12/E88.  A future
    engine may already name the richer facts - how hard the expert fired during prefill, whether its parent went
    back to the 2080 Ti, which track it belongs to - and when it does they are carried through untouched.  With
    nothing but the cold list every child is booked as a fired L2 slot whose parent has been promoted, which is
    precisely what a cold slot is: the least-fired expert of a tier that is cycling."""
    rows: list = []
    seen: set = set()
    forks = (pre or {}).get("forks")
    if isinstance(forks, (list, tuple)):
        for item in forks:
            if not isinstance(item, dict):
                continue
            origin = str(item.get("origin_key") or "").strip()
            if not origin or origin in seen:
                continue
            seen.add(origin)
            rows.append({"origin_key": origin, "prefill_weight": item.get("prefill_weight", 0.0),
                         "l1_promoted": bool(item.get("l1_promoted", True)),
                         "track": str(item.get("track") or JIT_TRACK_GEN)})
    if rows:
        return rows
    for layer, expert in parse_cold((pre or {}).get("cold")):
        origin = f"L{layer}/E{expert}"
        if origin in seen:
            continue
        seen.add(origin)
        rows.append({"origin_key": origin, "prefill_weight": 0.0, "l1_promoted": True,
                     "track": JIT_TRACK_GEN})
    return rows


def jit_fork_l2(gen, worker, cfg: dict, s: dict, job: dict, rows: list) -> list:
    """Book this turn's fired experts in the learning pool, and never let it cost a picture.

    The pool is xmoe_rw's ledger, not the vessel's: recording a child here is what lets a later draw come out of a
    graduated fork with no CLIP at all.  It is also the least important part of a turn, so every way it can go wrong
    - a worker that died, a checkout too old to know the command, a ledger on a full SSD - ends the asking and gets
    one line in the log.  The draw goes on either way."""
    out: list = []
    for row in list(rows or []):
        try:
            if not worker.send(jit_row("fork_l2", cfg, s, job, **row)):
                break
            got = worker.wait_for(("fork_l2_ok",), _JIT_POOL_ASK_S)
            if not isinstance(got, dict) or not got.get("ok"):
                break
            if isinstance(got.get("fork"), dict):
                out.append(got["fork"])
        except Exception as e:                                    # noqa: BLE001 - the ledger never costs a picture
            gen._say(f"synthesis: the learning pool could not be told about this turn ({e})")
            break
    return out


def jit_progressive_on(cfg: dict, s: dict, options: dict | None = None) -> bool:
    """Is this turn walking continuously?  The same three-way answer as every other synthesis switch: what the
    request said, then what the settings say, then off.

    Resolved here rather than at each of the four places a re-draw could happen, so a chapter cycle asks once per
    chapter and every half of the schedule agrees with the half that shipped the picture.  Nothing here raises: a
    settings file that named the switch badly is caught when the request is checked, and a status walk that found a
    junk value gets "off" rather than an exception in the middle of a turn.
    """
    asked = (options or {}).get("progressive_rerender")
    try:
        return bool(jit_config(cfg, s, {"progressive_rerender": asked}).get("progressive_rerender"))
    except Exception:                                             # noqa: BLE001 - the walk never costs a chapter
        return False


def _jit_askable_worker(gen):
    """Claim the one standing worker for a question that is not a turn, or None when nobody may ask right now.

    Claimed inside the holder lock and only while the worker says it is askable: its reader thread owns stdout and
    wait_for throws away every answer it was not waiting for, so a question asked during somebody else's draw eats
    that draw's "done".  The caller hands it back with jit_park, which takes the same lock - so the lock is already
    released by the time the answer goes down."""
    lock = jit_holder_lock(gen)
    with lock:
        holder = getattr(gen, "jit_holder", None)
        if holder is None or not holder.askable():
            return None
        holder.busy = True
    return holder


def jit_progressive_rerender(gen, cfg: dict, s: dict, job: dict, revision: str, tags, base_url: str,
                             cancel: threading.Event | None = None, timeout_s: float | None = None) -> list:
    """Draw every chapter this worker's session remembers, again, from the weights it is standing on now.

    The walk's other half: chapter four has been shipped, the pages before it were shipped hours of distillation
    ago, and the picture a chapter shipped is only as good as the fork of that instant.  One command re-draws them
    all inside the same L2 demotion the chapter already borrowed, so the card is the one that is already empty and
    the answer is one frame per remembered chapter.

    A re-draw is a bonus on top of the chapter that already shipped, so it never costs anything: no worker standing,
    a worker mid-draw for another turn, an "error" answer, a checkout that has never heard of the command, and a
    client that hung up all mean no frames and a chapter cycle that goes on to hand the tier back.  The frames
    themselves carry the measured blend and cosines that justified re-drawing them, stored like any other picture so
    the page and the download link behave identically.
    """
    names = [str(tag).strip() for tag in (tags or ()) if str(tag or "").strip()]
    if not names:
        return []
    worker = _jit_askable_worker(gen)
    if worker is None:
        return []
    label = str(revision or "")
    work = Path(getattr(worker, "work", ".") or ".")
    renders = {tag: str(work / f"{tag}-{label}.png") for tag in names}
    frames: list = []
    try:
        row = jit_row("rerender_chapters", cfg, s, job, tags=names, revision=label, renders=renders)
        wait = float(timeout_s) if timeout_s is not None else max(
            120.0, len(names) * float(s.get("timeout_s") or 900.0))
        got, _alive = jit_send_once(worker, row, ("rerender_chapters_ok", "error"), wait, cancel)
        if not isinstance(got, dict) or got.get("event") != "rerender_chapters_ok":
            return []
        for position, image in enumerate(list(got.get("images") or [])):
            if not isinstance(image, dict):
                continue
            tag = str(image.get("tag") or "")
            # "slot" is the chapter's place in the answer, so the page can put a re-draw back into the sentence the
            # picture was drawn for instead of beside it.  The chapter cycle names its scenes ch1 / ch2 / ... in
            # exactly the order it handed out slot numbers (server.py InlinePictureTurn._report), and that is the
            # list these tags were asked for: the index in it is the slot.  A worker that answers a tag nobody asked
            # for keeps its position, and a page that finds no slot leaves the frame where it always went.
            frame = {"draw": False, "tag": tag, "slot": names.index(tag) if tag in names else position,
                     "revision": label, "revision_label": str(got.get("revision") or label), "backend": JIT_RUNNER}
            for key in ("seed", "teacher_blend", "prompt", "fork_id", "cold_slot_keys", "cos_cond", "cos_pooled",
                        "delta_cos_cond", "delta_cos_pooled", "delta_rel_mse_cond"):
                if image.get(key) is not None:
                    frame[key] = image[key]
            if not image.get("ok"):
                frame["error"] = str(image.get("error") or "the re-draw wrote no picture")
                frames.append(frame)
                continue
            try:
                name = gen.store(Path(str(image.get("path") or "")).read_bytes())
            except OSError as e:
                frame["error"] = f"the re-drawn picture could not be stored: {e}"
                frames.append(frame)
                continue
            frame["draw"] = True
            frame["url"] = f"{base_url}/v1/images/files/{name}"
            frames.append(frame)
        return frames
    except Exception:                                             # noqa: BLE001 - a re-draw never costs a chapter
        return frames
    finally:
        jit_park(gen, worker)


def jit_post_chapter_walk(gen, cfg: dict, s: dict, job: dict, cancel: threading.Event | None = None,
                          timeout_s: float | None = None) -> dict:
    """Keep teaching after the last chapter, on every scene the walk collected, until the bar is cleared.

    The four cosines and the relative cond error are what xmoe_rw measures; this only hands over the bar and the two
    caps that keep an unfinished walk from running the machine, and reports back the row the walk scored.  Nothing
    raises: a walk that never got a worker, or never got an answer, is the {} of a cycle that already shipped its
    chapters, and the tier still goes back the way it always did.
    """
    worker = _jit_askable_worker(gen)
    if worker is None:
        return {}
    over: dict = {}
    for key, wire in (("post_chapter_budget_s", "budget_s"), ("post_chapter_max_steps", "max_steps"),
                      ("final_target_score", "target_score"),
                      ("post_chapter_rel_mse_ceiling", "rel_mse_ceiling")):
        if s.get(key) is not None:
            over[wire] = s[key]
    try:
        wait = float(timeout_s) if timeout_s is not None else (
            float(s.get("post_chapter_budget_s") or 180.0) + float(s.get("timeout_s") or 900.0) + 30.0)
        got, _alive = jit_send_once(worker, jit_row("post_chapter_evolve", cfg, s, job, **over),
                                    ("post_chapter_evolve_ok", "error"), wait, cancel)
        if not isinstance(got, dict) or got.get("event") != "post_chapter_evolve_ok":
            return {}
        walk = got.get("post_chapter")
        return dict(walk) if isinstance(walk, dict) else {}
    except Exception:                                             # noqa: BLE001 - a walk never costs a chapter
        return {}
    finally:
        jit_park(gen, worker)


def jit_status(gen, ask: float = _JIT_POOL_ASK_S) -> dict:
    """Where the synthesis half of this server stands, for an operator's page or a log line - never for the browser.

    The strategy, whether a worker is keeping one alive between turns, what the post-draw learner got to, and the
    fork ledger as it stands.  A standing worker has one reader and wait_for throws away every answer it was not
    waiting for, so these questions are asked only while it is idle: ask it mid-draw and this page eats the turn's
    own "done".  Nothing here raises and nothing here draws."""
    s = dict(getattr(gen, "jit", None) or {})
    strategy = str(s.get("evolve_strategy") or JIT_STRATEGY_INLINE)
    out = {"ok": True, "enabled": bool(jit_enabled(s)), "strategy": strategy,
           "keep_open": strategy != JIT_STRATEGY_INLINE, "resident": False, "alive": False, "pid": None,
           "idle_exit_s": s.get("idle_exit_s"), "memory_max_mib": s.get("worker_memory_max_mib"),
           "use_default_encoder": s.get("use_default_encoder"),
           "apply_from_first": s.get("apply_from_first"),
           "graduation_mode": s.get("graduation_mode"),
           "time_budget_s": s.get("time_budget_s"),
           "promote_mode": str(s.get("promote_mode") or JIT_PROMOTE_RESTORE),
           "adapter_mode": s.get("adapter_mode"), "distill_mode": s.get("distill_mode"),
           # the progressive schedule as this server resolved it.  Said here as absent rather than guessed at: the
           # numbers belong to xmoe_rw, and a page that shows 0.90 while the worker answers with something else is
           # a page that lies.  The walk's own row - pinned fork, pinned slots, the scenes it can draw again - is
           # filled in below from whatever a standing worker was willing to say.
           "progressive_rerender": s.get("progressive_rerender"),
           "post_chapter_continue": s.get("post_chapter_continue"),
           "final_target_score": s.get("final_target_score"),
           "post_chapter_budget_s": s.get("post_chapter_budget_s"),
           "post_chapter_max_steps": s.get("post_chapter_max_steps"),
           "post_chapter_rel_mse_ceiling": s.get("post_chapter_rel_mse_ceiling"),
           "progressive": {"on": bool(s.get("progressive_rerender")), "scene_tags": []},
           "learner": None, "pool": None, "why": ""}
    worker = None
    with jit_holder_lock(gen):
        holder = getattr(gen, "jit_holder", None)
        if holder is not None and not (holder.gone() or holder._closed):
            out["resident"] = True
            out["alive"] = not holder.gone()
            out["pid"] = getattr(holder.proc, "pid", None)
            # Claimed here, inside the lock, and only while it is askable: the moment this page asks is the
            # moment no turn may speak to it.  Reading askable() after the lock and sending later is the same
            # race - a draw that hatches in between puts its own events into this one pipe, and wait_for throws
            # away every answer it was not waiting for, which is a lost picture seen from this side instead.
            if holder.askable():
                holder.busy = True
                worker = holder
    if worker is None:
        if out["resident"]:
            out["why"] = "a turn is speaking to it right now"
            return out
        out["why"] = ("no synthesis worker is standing" if out["keep_open"]
                      else f'evolve_strategy "{JIT_STRATEGY_INLINE}" ends its worker with the turn')
        if getattr(gen, "jit_holder", None) is not None:
            jit_park(gen, gen.jit_holder)     # it went away between two asks: take the folder with it
        return out
    try:
        for cmd, key in (("bg_evolve_status", "learner"), ("pool_status", "pool")):
            row = {"cmd": cmd}
            if cmd == "pool_status" and s.get("state_dir"):
                row["rw_state_dir"] = str(s["state_dir"])
            try:
                if not worker.send(row):
                    out["why"] = f"{cmd} found the worker gone"
                    break
                got = worker.wait_for((cmd + "_ok",), max(0.5, float(ask)))
                if isinstance(got, dict) and got.get("ok"):
                    out[key] = {k: v for k, v in got.items() if k != "event"}
                    # the walk speaks through the rows that already carry it: a worker that knows the schedule
                    # answers with its own progressive row, and that is the only honest source of which fork and
                    # which slots a re-draw is pinned to.  The scenes themselves are the heavy part and belong to
                    # the command that draws them, so they stay out of a status page.
                    walked = got.get("progressive")
                    if isinstance(walked, dict):
                        out["progressive"] = {k: v for k, v in walked.items() if k != "scenes"}
                else:
                    out["why"] = f"it never answered {cmd}"
                    break
            except Exception as e:                                # noqa: BLE001 - a status page never breaks a turn
                out["why"] = f"{cmd} could not be asked: {e}"
                break
    finally:
        # back to the turns, whatever this page managed or failed to manage in the meantime
        with jit_holder_lock(gen):
            worker.busy = False
    return out


# --------------------------------------------------------------------------------------- one synthesis turn
class JitTurn:
    """One synthesis turn: the tap the engine leaves, the L2 tier that steps down beside the answer, the worker
    that grows the cold expert slots while the answer is still being decoded - and the picture, or the reason
    there is none.

    The server arms a turn before the engine is asked (server.Handler._jit_arm) and hands `tap` to the engine's
    pump, so the moment the prompt's rows land the background half takes the tier and starts pre_evolve - while the
    main answer keeps streaming and pays nothing for any of it.  When the verdict is in, draw() or abandon() tells
    the background half which way the turn went, and finish() is the finally that hands the tier back.

    The tier is held inside one context manager that lives in a thread whose finally always runs, so no path -
    draw, no draw, cancel, exception, a worker that dies mid-grow - can leave the 5070 demoted."""

    def __init__(self, gen: ImageGen, svc, cfg: dict, s: dict, job: dict,
                 cancel: threading.Event | None = None, base_url: str = "",
                 claim: bool = False, promote_mode: str = "", tap_dir=None):
        self.gen, self.svc, self.cfg, self.s, self.job = gen, svc, cfg, s, job
        # Which file this turn draws from, resolved here, once.  The plain image path resolves it inside run(); a
        # Think-parallel turn never goes through run(), so its worker was handed no checkpoint at all - and xmoe_rw
        # reads an absent one as Path(""), which is the folder the process happens to start in, so Stage A-1 died
        # on "IsADirectoryError: [Errno 21] Is a directory: '.'" instead of drawing.  pick_model parks its answer on
        # the job and returns it, so the one caller that already resolved the model pays nothing for asking again.
        if not job.get("model_path"):
            gen.pick_model(job)
        self.cancel, self.base_url = cancel, base_url
        # Whose folder the hidden states land in.  Made here when nobody handed one over, and then this turn is the
        # only thing that ever names it, so this turn's finally sweeps it (below) exactly as it always did.  Handed
        # over - which only a request does, serve/server.py _jit_arm - means the request owns it: the request keeps
        # arming the engine with it, chapter after chapter, long after this turn's one picture is drawn, and only
        # the request's own finally may sweep it.  Sweeping it here anyway is what cost the live run chapters 2 and
        # 3: the turn ended with its picture, the folder went with it, and the tap words stayed on the cancel event.
        self.tap_dir = Path(tap_dir) if tap_dir else jit_tap_dir(gen)
        self._owns_tap = tap_dir is None
        self.work = Path(tempfile.mkdtemp(prefix="jit-", dir=str(gen.dir)))
        self.out = self.work / "out.png"
        self.ctrl: queue.Queue = queue.Queue()
        self.has_pre = threading.Event()
        self.done = threading.Event()
        self._decided = threading.Event()
        self._lock = threading.Lock()
        self.pre = None
        self.post = None
        self.result: dict | None = None
        self.state = "armed"
        self.reason = ""
        self.thread = None
        # A chapter turn asks for its room BEFORE its first chapter is written (serve/server.py chapter_chunks).
        # Asked from inside a running answer a demote cannot be granted before that answer ends - which is how the
        # live box spent 77 s on "waiting for a quiet token boundary" with no distillation beside chapter one - so
        # claim mode holds off until the quiet Step 0 boundary hands over the room, steps the tier down there, and
        # only then waits for the chapter's tap.  Every other turn (claim false) is the turn it always was: it
        # catches the tap as soon as the prefill lands.  `promote_mode` is how the room is handed back: "empty" for
        # a chapter, whose next chapter needs free slots rather than the weights of the scene just drawn.
        self._claim = bool(claim)
        self._promote_mode = str(promote_mode or "")
        self._room = threading.Event()
        self._room_taken = threading.Event()
        self._no_room = threading.Event()

    def tap(self, line: str) -> None:
        """The engine's pump hands over this request's "TAP ..." lines.  Called from that thread: never block, and
        never raise - a tap is a favour, it may not break the answer that carries it."""
        try:
            row = tap_row(line, self.tap_dir)
            if row is None:
                return
            with self._lock:
                if row["kind"] == "pre":
                    # the first block is the one this turn grows from: it is the rows the user's own prompt left
                    if self.pre is None:
                        self.pre = row
                        self.has_pre.set()
                else:
                    self.post = row            # newest row that ended the answer; a later tap only replaces it
        except Exception:                                  # noqa: BLE001
            pass

    def start(self) -> None:
        self.thread = threading.Thread(target=self._run, daemon=True, name="xmoe-jit-turn")
        self.thread.start()

    def claim_room(self) -> bool:
        """Hand this turn the room it asked for: step the spare card's tier down now, while nothing is decoding.

        Only a claim turn was built to wait for this, so every other turn answers False and keeps its old timing.
        Non-blocking: the caller waits on room_ready() for as long as it is willing to write its chapter on a tier
        that is still flat."""
        self._room.set()
        return self._claim

    def room_ready(self) -> bool:
        """Is the room this turn claimed actually in its hands (or was it never claimed at all)?"""
        return not self._claim or self._room_taken.is_set() or self.done.is_set()

    def holds_room(self) -> bool:
        """Is this turn the one standing in the room right now?  While it is, the request must not borrow the card
        a second time: a second lease would promote the tier under the picture being drawn."""
        return self._room_taken.is_set() and not self.done.is_set()

    def draw(self, verdict: dict) -> dict | None:
        """The verdict said draw: hand it to the background half and wait for the picture.

        None means "there was nothing to start early" - no rows landed, or the worker died before growing - so the
        caller draws the ordinary way, with the tier stepped down and back around one child process.  Anything else
        is this turn's answer, picture or reason."""
        if self.thread is None:
            return None
        self._decided.set()
        self.ctrl.put(("draw", dict(verdict or {})))
        deadline = time.monotonic() + float(self.s["timeout_s"]) + 30.0
        while not self.done.wait(0.5):
            if self.cancel is not None and self.cancel.is_set():
                self._ask_abort("the client left")
            elif time.monotonic() > deadline:
                self._ask_abort("the synthesis turn ran past its time")
        with self._lock:
            got = self.result
        return got if got is not None else None

    def abandon(self, reason: str = "") -> None:
        """The verdict said no: stop the growth and hand the tier back.  Non-blocking - the request must not wait
        for a CLIP load it no longer needs."""
        self._ask_abort(reason)

    def _ask_abort(self, reason: str = "") -> None:
        with self._lock:
            if self._decided.is_set():                 # draw() already spoke for this turn
                return
            self._decided.set()
            self.reason = str(reason or "")
        # A turn that never got its room must not sit in the room wait until its tap expires, and one that got it
        # must hand it back: both leave here now, and the finally below does the handing.
        self._no_room.set()
        self._room.set()
        self.ctrl.put(("abort", self.reason))

    def finish(self) -> None:
        """The request is over (its finally calls this).  Never hangs: the join is capped, and handing the tier
        back is the background half's own finally, not this one's problem."""
        with contextlib.suppress(Exception):
            self._ask_abort("the turn ended")
            th = self.thread
            if th is not None and th is not threading.current_thread():
                th.join(timeout=min(20.0, max(1.0, float(self.s["idle_exit_s"]))))

    def _command(self, timeout: float, cancel) -> tuple:
        """Wait for what the turn decides.  A client that hung up, and a turn that outlived its own time, are both
        a no - and a no is answered here, so the tier goes back instead of waiting for a verdict that is never
        coming."""
        until = time.monotonic() + max(0.0, float(timeout))
        while True:
            left = until - time.monotonic()
            if left <= 0:
                return ("abort", "the synthesis turn ran past its time")
            try:
                cmd, payload = self.ctrl.get(timeout=min(left, 0.5))
            except queue.Empty:
                if cancel is not None and cancel.is_set():
                    return ("abort", "the client left")
                continue
            if cmd == "draw":
                return ("draw", payload)
            return ("abort", str(payload or self.reason))

    def _run(self) -> None:
        """The background half, start to finish.  Its finally closes the worker, hands the L2 tier back and deletes
        this turn's tap and scratch, so a demote can never outlive the turn that asked for it."""
        step, worker, held = None, None, False
        try:
            if self._claim:
                # Chapter one of a chapter-cycled answer: the tier comes down at the quiet boundary Step 0 left
                # behind, before a single word of the chapter is decoded, and the distiller then grows while the
                # answer is still being written.  A room that never arrived - somebody else drawing, a turn called
                # off - is answered "no claim": the picture goes the ordinary way and nothing was stepped down.
                if not self._room.wait(max(1.0, float(self.s["tap_wait_s"]))) or self._no_room.is_set():
                    self.state = "no claim"
                    return
            elif not self.has_pre.wait(max(1.0, float(self.s["tap_wait_s"]))):
                self.state = "no tap"                  # the prefill left nothing to catch: draw the plain way
                self.gen._say("jit: phase=tap event=no_rows: the answer's prompt reused its whole cache, so this "
                              "turn has no rows of its own; the picture will ask the engine for a probe instead")
                return
            step = _l2_demote_turn(self.svc, self.gen, self.job, jit_policy_cfg(self.cfg, self.s), self.cancel,
                                   self._promote_mode)
            step.__enter__()
            held = True
            self._room_taken.set()                     # the room is ours: the chapter may write, and may draw
            if self._claim and not self.has_pre.wait(max(1.0, float(self.s["tap_wait_s"]))):
                self.state = "no tap"                  # the chapter left no rows to grow from: ordinary draw
                self.gen._say("jit: phase=tap event=no_rows: this chapter left no rows of its own; the picture will "
                              "ask the engine for a probe instead")
                return
            keep = jit_resident(jit_config(self.cfg, self.s, self.job))
            if keep:
                # A background strategy grows its fork after the picture, so this turn hands the worker to the
                # server instead of hanging up on it.  self.out moves into the worker's folder - self.work stays the
                # turn's own scratch, which its finally still sweeps, and a folder a standing worker is learning in
                # is never swept under it.
                worker, _ = jit_hatch(self.gen, self.cfg, self.s)
                self.out = worker.work / "out.png"
            else:
                worker = JitWorker(self.gen, self.cfg, self.s, self.work)
                worker.start()
            self.state = "growing"
            if keep:
                jit_fork_l2(self.gen, worker, self.cfg, self.s, self.job, jit_fork_rows(self.pre))
            # the same two lists the plain synthesis dialogue sends: cold for the clone that still works, warm for
            # the fork policy that would otherwise ask for fired experts and get none
            warm = jit_warm_note(self.gen._say, self.pre)
            got, alive = jit_send_once(worker, jit_row("pre_evolve", self.cfg, self.s, self.job,
                                                       hidden_pre_path=str((self.pre or {}).get("path")),
                                                       prompt=self.job.get("prompt"),
                                                       cold_experts=(self.pre or {}).get("cold") or None,
                                                       warm_experts=warm or None,
                                                       bootstrap_prompts=jit_seeds(self.gen, self.cfg, self.s)
                                                                       or None,
                                                       scene_tag=self.job.get("scene_tag"),
                                                       threaded=True),
                                       ("pre_evolve_accepted", "pre_evolve_ready", "error"),
                                       float(self.s["timeout_s"]), self.cancel)
            if not alive:
                self.state = "worker gone"
                return
            if got is None or got.get("event") == "error":
                self.state = "no pre_evolve"
                return
            cmd, payload = self._command(float(self.s["timeout_s"]), self.cancel)
            if cmd != "draw":
                worker.send(jit_row("abort", self.cfg, self.s, self.job, reason=str(payload or self.reason)))
                worker.wait_for(("aborted", "error", "eof"), 15.0)
                with self._lock:
                    self.state = "aborted"
                    self.result = {"draw": False, "prompt": "", "backend": JIT_RUNNER,
                                   "reason": self.reason or "the turn did not ask for a picture",
                                   "l2": self.job.get("l2")}
                return
            jit_apply_verdict(self.job, payload if isinstance(payload, dict) else {}, self.cfg)
            row, alive = jit_send_once(worker, jit_row("finalize_and_render", self.cfg, self.s, self.job,
                                                       hidden_pre_path=str((self.pre or {}).get("path")),
                                                       h_post_path=(self.post or {}).get("path"),
                                                       prompt=self.job["prompt"],
                                                       negative_prompt=self.job.get("negative_prompt") or None,
                                                       warm_experts=warm or None,
                                                       width=self.job["width"], height=self.job["height"],
                                                       steps=self.job["steps"],
                                                       cfg_scale=_scale_of(self.job, self.cfg),
                                                       seed=self.job["seed"], keep_open=True if keep else None,
                                                       scene_tag=self.job.get("scene_tag"),
                                                       out_png=str(self.out)),
                                       ("done", "error"), float(self.s["timeout_s"]), self.cancel)
            if not alive:
                self.state = "worker gone"
                return
            with self._lock:
                self.state = "settled"
                self.result = self._picture(row if isinstance(row, dict) else {})
            if keep and (self.result or {}).get("url") and not worker.gone():
                # The browser has its picture, so the worker goes back to standing - and the finally below hands the
                # tier to the vessel right away, while xmoe_rw keeps maturing the fork inside the worker's own
                # memory ceiling.  That is the whole trade: the answer and the card come back, the learning stays.
                jit_park(self.gen, worker)
                worker = None
        except Exception as e:                         # noqa: BLE001 - a broken turn still hands the tier back
            if worker is not None:
                with contextlib.suppress(Exception):
                    worker.send(jit_row("abort", self.cfg, self.s, self.job, reason=str(e)))
            with self._lock:
                self.state = "failed"
                self.result = {"draw": False, "backend": JIT_RUNNER, "error": str(e) or e.__class__.__name__,
                               "l2": self.job.get("l2")}
            self.gen._say(f"image job: the synthesis turn fell over ({e}); the L2 tier goes back now")
        finally:
            if worker is not None:
                worker.close()
            if held:
                # The room leaves our hands a moment before the tier does, so a request that comes asking for it
                # cannot be told "we are standing in here" while the promote is already on its way out.
                self._room_taken.clear()
                with contextlib.suppress(Exception):
                    step.__exit__(None, None, None)
            if self._owns_tap:
                # Ours: nothing else can ask the engine for it, so it leaves with us.  A folder the request handed
                # us stays where it is - the next chapter's words are still on their way to it.
                jit_sweep_tap(self.tap_dir)
            ImageGen._sweep(self.work)
            self.done.set()

    def _picture(self, row: dict) -> dict:
        """The worker's "done" row becomes the response's strata_image: the picture, stored like any other so the
        page and the download link behave identically, plus the self-evolution figures that say how it was grown."""
        base = {"prompt": self.job.get("prompt") or "", "negative_prompt": self.job.get("negative_prompt") or "",
                "size": f"{self.job.get('width')}x{self.job.get('height')}",
                "model": self.job.get("model_label") or self.gen.model, "seed": self.job.get("seed"),
                "steps": self.job.get("steps"), "backend": JIT_RUNNER, "l2": self.job.get("l2")}
        metrics = jit_metrics(row)
        if row.get("event") == "done" and self.out.is_file():
            try:
                name = self.gen.store(self.out.read_bytes())
            except OSError as e:
                return {"draw": True, "error": f"the picture could not be stored: {e}", **base, **metrics}
            return {"draw": True, "url": f"{self.base_url}/v1/images/files/{name}", **base, **metrics}
        return {"draw": True, "error": str(row.get("error") or "the synthesis worker wrote no picture"),
                **base, **metrics}
