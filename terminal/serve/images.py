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
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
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
    if backend is not None and (not isinstance(backend, str) or backend not in RUNNERS):
        raise ImageRequestError(f"backend: one of {', '.join(RUNNERS)}")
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
            "cfg_scale": cfg_scale, "auto_translate": _bool_field(req, "auto_translate")}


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
        if default_backend not in RUNNERS:
            raise ValueError(f'images "runner" must be one of {", ".join(RUNNERS)}, not {default_backend!r}')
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
        if backend is None and raw.get("backend") in RUNNERS:
            backend = raw["backend"]
        if backend is not None and backend not in RUNNERS:
            raise ValueError(f'{where} [{ident}]: "default_backend" must be one of {", ".join(RUNNERS)}')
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
        if backend is not None and backend not in RUNNERS:
            raise ImageRequestError(f"backend: one of {', '.join(RUNNERS)}")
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
                 "comfy_api": "workflow"}[chosen]] = str(path)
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
        if self.runner not in RUNNERS:
            raise ValueError(f'images "runner" must be one of {", ".join(RUNNERS)}, not {self.runner!r}')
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
               "backends": list(RUNNERS), **self.totals}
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


def _l2_step_down(svc, gen: ImageGen, job: dict, cfg: dict, mode: str, target: int, wait: float,
                  cancel: threading.Event | None) -> None:
    """One half of gpu_policy "l2_demote": ask the spare card for room.  ModelBusy means an answer is still being
    decoded, so the ask waits for a quiet token boundary and tries again; an arena that is not banked at all is a
    warning, not a refusal.  A client that hangs up while waiting leaves here - the caller's finally hands the
    tier back either way, so no bank stays down by accident."""
    busy = _busy_class(svc)
    for tries in range(1, 4):
        try:
            out = svc.l2_demote(target, None, mode == "all", bool(cfg.get("allow_pf_bypass", True)), wait)
            job["l2"]["demote"] = _l2_figures(out, tries)
            if out.get("ok"):
                gen._say(f"image job: the L2 tier stepped down, {out.get('free_after_mib')} MiB free on the "
                         f"spare card ({out.get('took_ms', 0):.0f} ms); the LLM keeps answering over L1 + L3")
            else:
                gen._say(f"image job: the L2 tier stepped down short of {target} MiB free "
                         f"({out.get('free_after_mib')} MiB); the job runs with what is free")
            return
        except ValueError as e:                  # nothing banked to hand back: no amount of trying changes it
            job["l2"]["demote"] = {"tries": tries, "ok": False, "why": str(e)}
            gen._say(f"image job: this server has no L2 tier to hand back ({e}); the job runs as it is")
            return
        except Exception as e:                   # noqa: BLE001 - ModelBusy: an answer is still being decoded
            job["l2"]["demote"] = {"tries": tries, "ok": False, "why": str(e)}
            if busy is not None and isinstance(e, busy):
                if cancel is not None and cancel.is_set():
                    raise _client_gone(svc) from e
                gen._say(f"image job: waiting for a quiet token boundary to step the L2 tier down "
                         f"(try {tries} of 3)")
                time.sleep(0.5)
                continue
            gen._say(f"image job: the L2 tier could not step down ({e}); the job runs with what is free")
            return


def _l2_step_up(svc, gen: ImageGen, job: dict, wait: float) -> None:
    """The other half: the banks back on the card, three tries.  A promote that will not fit is not the picture's
    fault - the job still returns its images, and the LLM runs on L1 + L3 until POST /v1/l2/promote succeeds."""
    for tries in range(1, 4):
        try:
            out = svc.l2_promote(None, True, wait)
            job["l2"]["promote"] = _l2_figures(out, tries)
            if out.get("ok"):
                gen._say(f"image job: the L2 tier is back on the spare card ({out.get('banks_active')} of "
                         f"{out.get('banks_total')} banks, {out.get('took_ms', 0):.0f} ms)")
            else:
                gen._say(f"image job: the L2 tier did not fit back on the card "
                         f"({out.get('free_after_mib')} MiB free); the LLM runs on L1 + L3 until POST "
                         "/v1/l2/promote succeeds")
            break
        except ValueError as e:              # no tier to put back: retrying cannot help
            job["l2"]["promote"] = {"tries": tries, "ok": False, "why": str(e)}
            break
        except Exception as e:               # noqa: BLE001
            job["l2"]["promote"] = {"tries": tries, "ok": False, "why": str(e)}
            gen._say(f"image job: the L2 tier did not go back (try {tries} of 3): {e}; "
                     "POST /v1/l2/promote can retry it")
            if tries < 3:
                time.sleep(0.5)
    svc.last_request_at = time.time()


@contextlib.contextmanager
def _l2_demote_turn(svc, gen: ImageGen, job: dict, cfg: dict, cancel: threading.Event | None = None):
    """gpu_policy "l2_demote": the text engine is asked for NOTHING - no FIFO turn, no shrink, no unload - and only
    the spare card's L2 expert tier steps down (POST /v1/l2/demote) for the length of the draw, then goes back
    (POST /v1/l2/promote, retried three times) once the pictures are in hand or the job fell over.  The LLM answers
    over its first tier plus L3 the whole time: a picture costs a chat nothing but a quiet token boundary.

    "demote_mode" "all" hands the whole tier back (the draw gets the card to itself); "target" / "partial" hands
    back only the coldest banks that reach "target_free_mib", so the LLM keeps its hottest experts on the card
    while the draw runs next to them.  Either way the move is the engine's, taken between tokens; a tier that
    cannot be moved (no --l2-bank-mib, an engine that is not running) is a warning, not a refusal: the draw runs
    with what is free, exactly as it did before this policy existed.

    Yields the policy ("l2_demote").  job["l2"] carries both moves; the caller's figures share that dict, so the
    promote - which happens after the draw - is in the report too."""
    mode = str(cfg.get("demote_mode") or "all").strip().lower()
    if mode == "partial":
        mode = "target"
    if mode not in ("all", "target"):
        raise ImageJobFailed(f'images "demote_mode" must be "all" or "target", not {cfg.get("demote_mode")!r}')
    need = need_mib(cfg, job["width"], job["height"])
    target = int(cfg.get("target_free_mib") or 0) or need
    wait = float(cfg.get("timeout_s") or getattr(svc, "l2_wait_s", 30.0))
    job["l2"] = {"mode": mode, "target_free_mib": target, "demote": {"tries": 0, "ok": False},
                 "promote": {"tries": 0, "ok": True}}
    with gen.lock:                                   # one drawer at a time, tier included
        try:
            _l2_step_down(svc, gen, job, cfg, mode, target, wait, cancel)
            yield "l2_demote"
        finally:
            # finished, failed, cancelled or killed - and even when the ask never landed: the tier goes back,
            # and the LLM is none the worse for either (a tier that is already whole simply says so)
            _l2_step_up(svc, gen, job, wait)


@contextlib.contextmanager
def gpu_turn(svc, gen: ImageGen, job: dict, cancel: threading.Event | None = None):
    """The image job's turn on the GPU: the service's FIFO (and, with parallel requests, the engine's control lines
    once no slot is generating), and the text engine made room for it per the policy.  Yields the policy used."""
    with svc.status_lock:
        svc.status["queued"] += 1
    queued = True
    try:
        _, mcfg = gen.pick_model(job)              # which program draws, and the settings that go with it
        policy = str(mcfg.get("gpu_policy") or gen.policy)
        if policy not in POLICIES:
            raise ImageRequestError(f'images "gpu_policy" must be one of {", ".join(POLICIES)}, not {policy!r}')
        if policy == "l2_demote":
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
