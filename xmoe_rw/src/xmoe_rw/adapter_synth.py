"""The runner writes its own checkpoint adapter, verifies it, then trusts it.

A diffusion checkpoint carries its own dialect: SDXL puts the ADM row in six
raw pixel numbers, SD1.5 has none, Flux hides its scale in a patch embedding,
and every one of them ships a different noise schedule.  Hand-writing a branch
per architecture is how the first picture of a new model ends up 7 dB away from
the reference, so this module closes the loop instead:

1. :func:`inspect_checkpoint_summary` reads the safetensors **header only** -- no
   payload bytes, no VRAM -- and answers with a bounded, JSON-safe map plus a
   fast fingerprint (file size + the SHA-256 of the header index).
2. :func:`synthesize_adapter` hands that map plus a fixed contract to the running
   LLM (an OpenAI-compatible ``/v1/chat/completions``, or an injected ``llm_fn``)
   and gets one Python file back.
3. :func:`lint_adapter` refuses anything that could reach outside the sandbox
   *before* a single line is executed, and :func:`run_isolated_checks` executes
   the survivor in a **separate interpreter** with a timeout, no CUDA and no
   shared memory, against synthetic inputs.  A failure is fed straight back to
   the LLM (:func:`solve_adapter` runs that repair loop).
4. Only a verified file is written into ``<state_dir>/adapters/<fingerprint>/``,
   and the second turn loads it by checksum with **zero** LLM calls.

Nothing unverified is ever imported into this process -- the contract of this
module is that a hallucinated adapter can waste an SSD slot, never the engine.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from . import llm_client
from . import reading_guide
from .loaders import sdxl_runtime as R
from .loaders.safetensors_slice import read_safetensors_header

#: The contract every generated file must declare.  Bumping this means the
#: runtime asks for new hooks; old caches simply stop matching and get rebuilt.
ADAPTER_API_VERSION = 1

#: What ``adapter_mode`` accepts.  ``off`` never calls an LLM, ``auto`` falls back
#: to the built-in contract when the loop cannot produce a verified file, and
#: ``require`` refuses to draw on a guess.
MODES = ("off", "auto", "require")
MODE_OFF = "off"
MODE_AUTO = "auto"
MODE_REQUIRE = "require"

#: Where the answer came from, as reported in ``render_row["adapter"]["source"]``.
SOURCE_BUILTIN = "builtin"
SOURCE_SYNTHESIZED = "synthesized"
SOURCE_CACHE = "cache"

ADAPTER_DIR_NAME = "adapters"
ADAPTER_FILE = "adapter.py"
META_FILE = "meta.json"
FINGERPRINT_HEX = 16
HEADER_LENGTH_BYTES = 8

#: ``make_schedule`` is asked for an alpha-bar table of this length.
DEFAULT_TOTAL_TIMESTEPS = 1000
DEFAULT_MAX_REPAIR_ROUNDS = 3
DEFAULT_VERIFY_TIMEOUT_S = 120.0
DEFAULT_LLM_TIMEOUT_S = 120.0
DEFAULT_LLM_MAX_TOKENS = 4096
DEFAULT_LLM_TEMPERATURE = 0.2

#: An alpha-bar table that stops near 1.0 never denoised anything.  On the real
#: 8002 box a 125B answer computed ``1 - beta`` for 20 steps and padded the
#: remaining 980 with ``0.988``: the table never fell towards zero, the picture
#: came back a pure mosaic, and the verifier still passed it because the head
#: sat above the tail and every value was in range.  What that gate was missing
#: is model-free -- the terminus, the decay, the level count, and the fact that
#: a cumulative table belongs to the diffusion rather than to ``num_steps``.
#: Nothing below names a checkpoint, a beta ramp or a reference constant: the
#: model that writes the table is the one that decided the numbers, so the
#: grader only asks whether the table could denoise *anything*.
TAIL_ABSOLUTE_CAP = 0.05
#: how long a table must be before its terminus is held to
#: ``TAIL_ABSOLUTE_CAP``; a short table cannot destroy the signal by definition,
#: so the bar walks up as the table gets shorter and stops being asked at all
#: below the last rung.
TAIL_LADDER: Tuple[Tuple[int, float], ...] = (
    (256, 0.05),
    (128, 0.15),
    (64, 0.35),
    (32, 0.60),
)
#: how many entries of the back half must still be moving, and how far
FLAT_TAIL_MIN_SAMPLES = 16
FLAT_TAIL_MIN_RATIO = 0.995
#: a table of N steps should not collapse into fewer levels than N / this
DISTINCT_MIN_DIVISOR = 100
DISTINCT_MIN_FLOOR = 8
DISTINCT_MIN_STEPS = 32
#: two calls with the same ``total_timesteps`` are the same table
STEP_INVARIANCE_TOLERANCE = 1e-6
#: the second ``num_steps`` the isolated check compares, to catch a table that
#: was built for the sampler instead of for the diffusion
SCHEDULE_ALT_NUM_STEPS = 50

#: --------------------------------------------------------------------------- #
#:  the noise floor: in range, monotone and long enough is still not reachable
#: --------------------------------------------------------------------------- #
#: A cumulative table only drives a sampler that can start where the table ends.
#: Reading one retention as a noise standard deviation --
#: ``sqrt((1 - alpha_bar) / alpha_bar)`` -- is arithmetic, and it is exactly the
#: question the two worst pictures on the real box were missing: one table clipped
#: its tail to a hair above zero and asked for noise in the tens of thousands, and
#: one beta ramp two orders of magnitude too hot asked for more than a hundred and
#: fifty.  Both sit far outside the amplitude a latent space lives at, and neither
#: number is a checkpoint fact: the terminus alone says it.
SIGMA_MAX_CEILING = 50.0
#: the other direction: a terminus that never walks far from 1 leaves the starting
#: picture inside the latents, so the sampler cannot destroy what it was handed
SIGMA_MAX_FLOOR = 3.0
#: the largest one-step fall a per-index product can show.  A table that is
#: accumulated moves a fraction of a percent at a time, so a cliff several orders
#: of magnitude deep is a tail that was clipped or pasted rather than multiplied.
STEP_DROP_RATIO_MAX = 12.0
#: a short table cannot promise a sampler a starting point at all, so the noise
#: floor is only asked of tables long enough to be a diffusion
NOISE_GATE_MIN_STEPS = 256
#: the retention the very first step of the walk must still be standing at.  A
#: variance-preserving diffusion starts at the picture and only then adds noise,
#: so entry 0 sits at or near 1; a table that starts at, say, 0.617 is already
#: sigma 0.79 into the noise before the sampler has taken a step, and every draw
#: comes back fried.  This is how a real box multiplied its whole table by
#: ``0.001 / final_alpha`` to "hit" a target endpoint: the tail looked right and
#: the head was gone.  Nothing about a model enters here -- the head alone says it.
ALPHA_BAR_START_FLOOR = 0.95
#: how many measured input widths the portrait may carry.  The backbone prefix
#: keeps this a handful in practice; the cap keeps a portrait bounded whatever the
#: checkpoint happens to look like.
CONTEXT_WIDTH_MAX = 12

#: How much of the answer the reasoning phase may spend.  On the real 8002 box
#: the 8-bit vessel spent 3,072 of its 4,096 tokens thinking and answered with
#: ``finish_reason: "length"`` and a python file cut in half -- every retry, both
#: synthesis loops.  A budget is therefore named here and the rest of the window
#: is left to the file; ``unset`` / ``off`` / ``none`` / a negative sends no
#: ``thinking_budget`` field at all, which is what a server without the feature
#: needs.
LLM_THINKING_BUDGET_ENV = "XMOE_RW_LLM_THINKING_BUDGET"
DEFAULT_LLM_THINKING_BUDGET = 512

#: Told to the model when its answer ran out of tokens, because the natural reply
#: to a half-written file is to write a longer one.
TRUNCATION_NOTE = (
    "your previous answer hit the output token limit and was cut off mid-file, "
    "so it was never valid python: think briefly, then write the COMPLETE file "
    "in one pass -- no prose, no markdown fence, no omitted or repeated body"
)

#: syntax-error wording that means "the source ran out here" rather than
#: "this line is wrong"; a file that fails one of these is almost certainly a
#: token-limit cut, and saying so is worth one repair round.
_TRUNCATION_HINTS = (
    "was never closed",
    "unexpected eof",
    "unexpected end of data",
    "unterminated string",
    "unterminated triple-quoted",
    "expected an indented block",
)

#: The generated file may only import these roots (plus anything under
#: ``xmoe_rw``), because an adapter that shells out is not an adapter.
ALLOWED_MODULES = ("__future__", "math", "typing", "torch", "numpy")
ALLOWED_MODULE_PREFIXES = ("xmoe_rw",)
FORBIDDEN_MODULES = (
    "os", "sys", "subprocess", "pathlib", "shutil", "socket", "urllib", "http",
    "ctypes", "builtins", "importlib", "pickle", "tempfile", "threading",
    "multiprocessing", "signal", "platform", "resource", "asyncio", "fcntl",
    "mmap", "site", "glob", "csv", "sqlite3", "webbrowser",
)
#: A call to one of these names is refused at lint time.
FORBIDDEN_CALLS = frozenset(
    {
        "open", "exec", "eval", "compile", "__import__", "globals", "locals",
        "vars", "breakpoint", "input", "exit", "quit", "memoryview", "getattr",
        "setattr", "delattr", "super", "type",
    }
)
#: Attribute access that walks out of the sandbox.
FORBIDDEN_ATTRIBUTES = frozenset(
    {
        "__class__", "__bases__", "__base__", "__mro__", "__subclasses__",
        "__globals__", "__dict__", "__code__", "__closure__", "__builtins__",
        "__reduce__", "__reduce_ex__", "__getattr__", "__setattr__", "__loader__",
        "__spec__", "__path__", "__file__", "__init__", "__call__", "__doc__",
    }
)
#: Statements a module body may consist of, so importing it does no work.
ALLOWED_TOP_LEVEL = (
    ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
    ast.Assign, ast.AnnAssign, ast.Expr, ast.If, ast.Try,
)

#: Keys :meth:`AdapterHandle.describe` insists on, with the type each must have.
REQUIRED_DESCRIBE_KEYS: Dict[str, str] = {
    "architecture": "str",
    "in_channels": "posint",
    "vae_down_factor": "posint",
    "vae_scaling_factor": "finite",
    "ctx_dim": "posint",
    "pooled_dim": "posint",
    "time_ids_dim": "posint",
    "value_range": "range",
}
#: Hooks a generated file must define, and how many arguments they must take.
REQUIRED_HOOKS: Dict[str, int] = {
    "describe_model": 1,
    "make_schedule": 1,
    "build_extra_cond": 3,
    "normalize_latent_for_vae": 2,
}
#: Optional hooks: allowed, and checked the same way when present.
OPTIONAL_HOOKS = ("load_unet", "load_vae")

VALUE_RANGES = ("tanh", "01")

#: The largest spatial downsample factor a self-written adapter may claim.  A
#: real autoencoder halves resolution a handful of times, so anything above this
#: is a misread rather than a discovery -- and the cap is a bound, not an answer.
VAE_DOWN_FACTOR_MAX = 64
#: The same bound for the number of planes handed to the backbone.
IN_CHANNELS_MAX = 64
#: A probe scaling factor that belongs to no checkpoint.  A portrait can leave
#: the factor ambiguous, and one probe at the factor the file itself answered
#: cannot tell "divide" from "ignore"; a second probe at a factor nobody could
#: have memorised can, and it names no model while doing it.
NORMALIZE_PROBE_SCALING = 0.25


class AdapterSynthError(RuntimeError):
    """The loop could not produce, verify or load an adapter."""


# --------------------------------------------------------------------------- #
# 1. inspecting the checkpoint (header bytes only)
# --------------------------------------------------------------------------- #
def _read_header_blob(path: str | Path, *, max_header_bytes: int = 64 * 1024 * 1024) -> bytes:
    """The raw JSON index of a safetensors file, without touching the weights."""
    source = Path(path)
    with open(source, "rb") as handle:
        raw_len = handle.read(HEADER_LENGTH_BYTES)
        if len(raw_len) < HEADER_LENGTH_BYTES:
            raise AdapterSynthError(f"{source.name}: too small for a safetensors header")
        header_len = int(struct.unpack("<Q", raw_len)[0])
        if header_len <= 0 or HEADER_LENGTH_BYTES + header_len > source.stat().st_size:
            raise AdapterSynthError(f"{source.name}: safetensors header length is not sane")
        if header_len > max_header_bytes:
            raise AdapterSynthError(
                f"{source.name}: header of {header_len} B exceeds cap {max_header_bytes} B"
            )
        return handle.read(header_len)


def checkpoint_fingerprint(path: str | Path) -> str:
    """A cheap, structure-only identity: ``<file size hex>-<header sha256[:16]>``.

    The size makes two different files with an identical index distinct, and the
    index digest makes a re-saved copy of the same architecture resolve to the
    same adapter.  Renaming a file therefore changes nothing, while moving one
    tensor re-solves it.
    """
    source = Path(path)
    blob = _read_header_blob(source)
    digest = hashlib.sha256(blob).hexdigest()
    return f"{int(source.stat().st_size):x}-{digest[:FINGERPRINT_HEX]}"


def _prefix_of(name: str, *, depth: int = 2) -> str:
    parts = [part for part in str(name).split(".") if part]
    if len(parts) <= depth:
        return ".".join(parts)
    return ".".join(parts[:depth])


def inspect_checkpoint_summary(
    path: str | Path,
    *,
    max_groups: int = 60,
    examples_per_group: int = 3,
    max_note_chars: int = 600,
) -> dict[str, Any]:
    """A bounded, JSON-safe portrait of a checkpoint, read from its header alone.

    The portrait is what the LLM sees, so it must be small enough to fit a prompt
    yet rich enough to name the diffusion trunk, the VAE and the two text towers.
    Only the basename is kept -- never a machine-local path.
    """
    source = Path(path)
    if not source.is_file():
        raise AdapterSynthError(f"{source.name}: no such checkpoint")
    fingerprint = checkpoint_fingerprint(source)
    header = read_safetensors_header(source)

    groups: Dict[str, Dict[str, Any]] = {}
    for entry in header.tensors:
        key = _prefix_of(entry.name)
        row = groups.setdefault(
            key, {"prefix": key, "count": 0, "bytes": 0, "examples": []}
        )
        row["count"] += 1
        row["bytes"] += int(entry.length)
        if len(row["examples"]) < int(examples_per_group):
            row["examples"].append(
                {
                    "name": entry.name,
                    "shape": [int(dim) for dim in entry.shape],
                    "dtype": entry.dtype,
                }
            )

    ordered = sorted(
        groups.values(), key=lambda row: (-int(row["count"]), str(row["prefix"]))
    )[: int(max_groups)]

    names = [entry.name for entry in header.tensors]
    rows = [
        {"name": entry.name, "shape": [int(dim) for dim in entry.shape]}
        for entry in header.tensors
    ]
    unet = R.unet_prefix(names)
    cross_widths, every_width = _context_width_rows(rows, unet)
    components: Dict[str, Any] = {}
    for name in sorted(set(R.classify_component(item) for item in names)):
        components[name] = sum(1 for item in names if R.classify_component(item) == name)

    metadata: Dict[str, str] = {}
    for key, value in dict(header.metadata or {}).items():
        text = str(value)
        metadata[str(key)] = text[:max_note_chars]

    return {
        "api_version": int(ADAPTER_API_VERSION),
        "checkpoint_name": source.name,
        "file_size_bytes": int(source.stat().st_size),
        "fingerprint": fingerprint,
        "n_tensors": int(header.n_tensors),
        "total_payload_bytes": int(header.total_payload_bytes()),
        "data_begin": int(header.data_begin),
        "dtypes": header.dtype_summary(),
        "prefixes": ordered,
        "components": components,
        "unet_prefix": unet,
        "cross_attention_widths": cross_widths,
        "projection_input_widths": every_width,
        "metadata": metadata,
    }


def summary_digest(summary: Mapping[str, Any]) -> str:
    """A short stable hash of the portrait, stored next to a cached adapter."""
    blob = json.dumps(summary, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:FINGERPRINT_HEX]


# --------------------------------------------------------------------------- #
# 2. asking the running model for one python file
# --------------------------------------------------------------------------- #
#: The contract, verbatim.  Keep it short and absolute: every clause here is
#: re-checked by the linter or the harness, so a model that ignores it fails loud.
CONTRACT = """\
Write ONE python file that adapts the checkpoint described above to this runtime.
The file must contain exactly these top-level names and no import side effects:

  ADAPTER_API_VERSION = 1

  def describe_model(header_summary):
      # header_summary is the JSON portrait above.
      # return a dict with keys: architecture (str), in_channels (int > 0),
      # vae_down_factor (int > 0), vae_scaling_factor (float, finite),
      # ctx_dim (int > 0), pooled_dim (int > 0), time_ids_dim (int > 0),
      # value_range ("tanh" or "01").
      # ctx_dim must be a width this checkpoint can actually hand the backbone:
      # the portrait names the input width of every key/value projection under the
      # backbone prefix, and cross-attention consumes exactly that. A width from
      # some other component -- one text tower's own vocabulary, say -- is not it.

  def make_schedule(num_steps, total_timesteps=1000):
      # return the diffusion's cumulative signal-retention table: a list of
      # exactly total_timesteps floats, every value finite with 0 < value <= 1,
      # non-increasing as the index grows.
      # It is a RUNNING PRODUCT over the whole diffusion, e.g.
      # alpha[t] = product of (1 - beta[i]) for every i <= t, with one beta for
      # every index from 0 to total_timesteps - 1. Never hand back one single
      # (1 - beta) per step, never hand back num_steps entries, and never fill
      # out the rest of the table by repeating one value: num_steps only says how
      # many entries a sampler will visit, so two calls differing only in
      # num_steps must return the identical list.
      # Which beta ramp belongs to this checkpoint is yours to read out of the
      # portrait above -- nothing here tells you its shape or its endpoints. The
      # deeper the table, the closer its last entry must come to zero, because a
      # terminus still sitting near 1 leaves the noise in the picture.
      # And the last entry is where a sampler has to begin, so it must stop at a
      # noise level a latent space can live at: read the terminus as
      # sqrt((1 - alpha_bar) / alpha_bar) and keep that number ordinary. A tail
      # clipped down to a rounding error asks for noise in the tens of thousands,
      # and a ramp of betas far too hot asks for more than a hundred; both leave
      # the latent space on the first step -- one as static, the other burned.
      # The other end of the table is entry 0, the least-corrupted end, and it
      # is graded the same way: read it as the same noise standard deviation and
      # ask that it be a rounding error. A table whose every entry has been
      # multiplied by one constant to land the tail can leave that end standing
      # in the noise, and then the diffusion never reaches the picture at all --
      # every draw comes back burned while the terminus still looks perfect.

  def build_extra_cond(width, height, pooled):
      # pooled is a torch.Tensor of shape [1, pooled_dim] on some device/dtype.
      # return dict[str, torch.Tensor]. The keys are handed to the model as its
      # extra conditioning, so name and shape them from the portrait: an
      # ADM / class-conditional model wants its pooled conditioning under
      # "text_embeds" and its size conditioning under "time_ids", and whether
      # time_ids holds raw pixel numbers, an already-projected row, or something
      # else is again your call, read off the tensor names and shapes.
      # Every tensor must be on pooled.device with pooled.dtype.

  def normalize_latent_for_vae(latents, scaling_factor):
      # return the latents the VAE decoder expects, same shape, finite.
      # The decoder consumes latents that are not in latent space yet, so with a
      # scaling factor between zero and one this walk goes upward: the answer is
      # larger than the input.  Which factor and which exact unscale belong to
      # this checkpoint are yours to read out of the portrait.

Rules: python 3 only; no string formatting of the answer; import at most
math, typing, torch, numpy and xmoe_rw helpers; never use open, exec, eval,
compile, __import__, getattr, setattr, type, super or any dunder attribute;
no prints; answer with the python file and nothing else.
The header portrait above is the only thing you know about this checkpoint: the
architecture, every dimension and every constant must be inferred from it, so
never copy a number in from a model you happen to have memorised.
"""


def build_messages(
    summary: Mapping[str, Any],
    *,
    prior_errors: Optional[Sequence[str]] = None,
    round_index: int = 0,
) -> List[Dict[str, str]]:
    """The chat request for one synthesis or repair round."""
    system = (
        "You write small, defensive python adapters for diffusion checkpoints. "
        "You answer with one complete python file and nothing else."
    )
    portrait = json.dumps(summary, sort_keys=True, separators=(",", ":"))
    blocks = [
        "Checkpoint portrait (from the safetensors header only):",
        portrait,
        "",
        CONTRACT,
        "",
        reading_guide.ADAPTER_READING_GUIDE,
    ]
    notes = [str(item).strip() for item in list(prior_errors or []) if str(item).strip()]
    if notes:
        blocks += [
            "",
            f"The previous attempt (round {int(round_index)}) was refused. Fix exactly this:",
            "\n".join(f"- {note[:500]}" for note in notes[:12]),
            "Return the whole corrected file again.",
        ]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(blocks)},
    ]


_FENCE_RX = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
_THINK_RX = re.compile(
    r"<\s*(?:think|thinking|reasoning|thought)\s*>.*?<\s*/\s*(?:think|thinking|reasoning|thought)\s*>",
    re.DOTALL | re.IGNORECASE,
)


def extract_python_code(text: str) -> str:
    """Pull the python file out of a completion: fences, think tags, prose."""
    body = _THINK_RX.sub("", str(text or ""))
    blocks = [(tag.strip().lower(), code) for tag, code in _FENCE_RX.findall(body)]
    if blocks:
        py = [code for tag, code in blocks if tag in ("python", "py", "python3")]
        chosen = max(py or [code for _, code in blocks], key=lambda item: len(item))
    else:
        chosen = body
    lines = [line.rstrip() for line in chosen.strip("\n").splitlines()]
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines).rstrip() + ("\n" if lines else "")


def resolve_thinking_budget(value: Optional[int] = None) -> Optional[int]:
    """The reasoning budget to ask for: argument, then env, then the default.

    ``None`` means "the caller has no opinion", not "no thinking": the
    environment decides, and only an explicit ``unset`` / ``off`` / ``none`` or a
    negative value turns the field off.
    """
    if value is not None:
        return llm_client._thinking_budget_value(value)
    raw = str(os.environ.get(LLM_THINKING_BUDGET_ENV, "")).strip().lower()
    if raw in ("", "default"):
        return int(DEFAULT_LLM_THINKING_BUDGET)
    if raw in ("unset", "off", "none", "no", "-"):
        return None
    try:
        number = int(raw)
    except ValueError:
        return int(DEFAULT_LLM_THINKING_BUDGET)
    return number if number >= 0 else None


def looks_truncated(code: str) -> bool:
    """True when ``code`` fails to compile in a way that means it ran out.

    A compile that succeeds is never "cut" as far as this loop cares: the linter
    and the child grade it on its merits.
    """
    text = str(code or "")
    if not text.strip():
        return True
    try:
        compile(text, "<generated>", "exec")
    except (SyntaxError, ValueError) as exc:
        message = str(getattr(exc, "msg", "") or exc).lower()
        return any(hint in message for hint in _TRUNCATION_HINTS)
    return False


def _accepts_stats(fn: Callable[..., Any]) -> bool:
    """Whether this ``llm_fn`` can carry a stats dict alongside the messages.

    The public ``llm_fn`` contract stays ``messages -> str``; a caller that also
    accepts ``stats`` learns why the answer came back the way it did.  Probing
    the signature once is what lets both shapes coexist, mocks included.
    """
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):  # pragma: no cover - builtins, C callables
        return False
    for param in params.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
    return "stats" in params


def _answer_was_cut(stats: Optional[Mapping[str, Any]], code: str) -> bool:
    """The two ways this loop learns an answer was cut: the flag, or the file."""
    if str(dict(stats or {}).get("finish_reason") or "") == "length":
        return True
    return looks_truncated(code)


def default_llm_fn(
    base_url: str,
    model: str,
    *,
    temperature: float = DEFAULT_LLM_TEMPERATURE,
    max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
    timeout: float = DEFAULT_LLM_TIMEOUT_S,
    thinking_budget: Optional[int] = None,
) -> Callable[..., str]:
    """An ``llm_fn`` that talks to an OpenAI-compatible endpoint.

    ``llm_client.chat`` never raises; this wrapper turns a dead endpoint into an
    :class:`AdapterSynthError`, because the caller has to be able to tell "the
    model answered badly" from "the model was not there".

    The reasoning budget is resolved when the model is actually asked, so an
    operator can set the environment after the callable was built.  A caller that
    accepts ``stats`` gets ``finish_reason`` and ``truncated`` back, which is how
    a token-limit cut turns into an instruction instead of a fourth retry.
    """
    base = llm_client.normalize_base_url(base_url)

    def call(
        messages: Sequence[Mapping[str, str]],
        stats: Optional[Dict[str, Any]] = None,
    ) -> str:
        system = ""
        prompt = ""
        for row in messages:
            role = str(row.get("role") or "")
            content = str(row.get("content") or "")
            if role == "system" and not system:
                system = content
            else:
                prompt = content
        budget = resolve_thinking_budget(thinking_budget)
        row = llm_client.chat(
            base,
            prompt,
            model=model,
            system=system,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking_budget=budget,
            timeout=timeout,
        )
        if isinstance(stats, dict):
            reason = str(row.get("finish_reason") or "")
            content = str(row.get("content") or "")
            stats.update(
                {
                    "finish_reason": reason,
                    "thinking_budget": budget,
                    "thinking_budget_dropped": bool(row.get("thinking_budget_dropped")),
                    "truncated": reason == "length" or looks_truncated(content),
                    "content_chars": len(content),
                }
            )
        if not row.get("ok"):
            raise AdapterSynthError(
                f"the model endpoint did not answer ({base or 'offline'}): {row.get('error')}"
            )
        return str(row.get("content") or "")

    return call


def synthesize_adapter(
    summary: Mapping[str, Any],
    *,
    llm_fn: Optional[Callable[[Sequence[Mapping[str, str]]], str]] = None,
    base_url: str = "",
    model: str = "",
    temperature: float = DEFAULT_LLM_TEMPERATURE,
    max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
    timeout: float = DEFAULT_LLM_TIMEOUT_S,
    prior_errors: Optional[Sequence[str]] = None,
    round_index: int = 0,
) -> str:
    """One synthesis round: the portrait in, candidate source out."""
    fn = llm_fn or default_llm_fn(
        base_url, model, temperature=temperature, max_tokens=max_tokens, timeout=timeout
    )
    raw = fn(build_messages(summary, prior_errors=prior_errors, round_index=round_index))
    code = extract_python_code(raw)
    if not code.strip():
        raise AdapterSynthError("the model returned no python code")
    return code


# --------------------------------------------------------------------------- #
# 3a. the static gate: nothing unverified may be executed
# --------------------------------------------------------------------------- #
def _import_roots(node: ast.Import | ast.ImportFrom) -> List[str]:
    if isinstance(node, ast.Import):
        return [str(alias.name).split(".")[0] for alias in node.names]
    if node.level:
        return ["<relative>"]
    return [str(node.module or "").split(".")[0]]


def _module_full_name(node: ast.ImportFrom) -> str:
    return str(node.module or "")


def _arg_count(fn: ast.FunctionDef) -> int:
    args = fn.args
    positional = list(args.posonlyargs) + list(args.args)
    given = len(positional)
    defaults = len(args.defaults)
    required = max(0, given - defaults)
    return required if not args.vararg else given + 99


def lint_source(
    source: str,
    *,
    version_const: str = "ADAPTER_API_VERSION",
    required_hooks: Optional[Mapping[str, int]] = None,
    optional_hooks: Sequence[str] = OPTIONAL_HOOKS,
    filename: str = ADAPTER_FILE,
    kind: str = "adapter",
) -> dict[str, Any]:
    """Refuse unsafe or non-conforming python *before* executing it.

    The gate is deliberately blunt: a generated shim is a maths file, so
    anything that looks like it wants a file handle, a subprocess or the
    interpreter's own bookkeeping is rejected on sight rather than sandboxed at
    runtime.  Only the module-level constants change between dialects: an
    adapter signs itself with ``ADAPTER_API_VERSION`` and a distill recipe with
    ``RECIPE_API_VERSION``, and each names its own required hooks.
    """
    wanted: Dict[str, int] = dict(
        required_hooks if required_hooks is not None else REQUIRED_HOOKS
    )
    errors: List[str] = []
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return {
            "ok": False,
            "errors": [f"syntax error at line {exc.lineno}: {exc.msg}"],
            "imports": [],
            "hooks": [],
        }

    imports: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for root in _import_roots(node):
                if root == "<relative>":
                    errors.append(
                        f"line {node.lineno}: relative import is not allowed in an {kind}"
                    )
                    continue
                full = _module_full_name(node) if isinstance(node, ast.ImportFrom) else root
                allowed = root in ALLOWED_MODULES or any(
                    full == prefix or full.startswith(prefix + ".")
                    for prefix in ALLOWED_MODULE_PREFIXES
                )
                if not allowed:
                    detail = f" ({root} is a forbidden module)" if root in FORBIDDEN_MODULES else ""
                    errors.append(
                        f"line {node.lineno}: import {full or root!r} is not allowed{detail}; "
                        "only " + ", ".join(ALLOWED_MODULES) + " and xmoe_rw helpers"
                    )
                imports.append(full or root)
            if isinstance(node, ast.ImportFrom) and any(
                alias.name == "*" for alias in node.names
            ):
                errors.append(f"line {node.lineno}: star import is not allowed")
        elif isinstance(node, ast.Call):
            func = node.func
            name = ""
            if isinstance(func, ast.Name):
                name = func.id
            elif isinstance(func, ast.Attribute):
                name = func.attr
            if name in FORBIDDEN_CALLS:
                errors.append(
                    f"line {node.lineno}: call to {name}() is not allowed in an {kind}"
                )
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRIBUTES:
                errors.append(
                    f"line {node.lineno}: attribute {node.attr} escapes the sandbox"
                )
        elif isinstance(node, ast.Name) and node.id == "__builtins__":
            errors.append(f"line {node.lineno}: __builtins__ is not reachable here")

    for node in tree.body:
        if not isinstance(node, ALLOWED_TOP_LEVEL):
            errors.append(
                f"line {node.lineno}: a module body may not run {type(node).__name__} "
                "at import time"
            )

    version = None
    hooks: Dict[str, int] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == version_const:
                    try:
                        version = ast.literal_eval(node.value)
                    except Exception:  # pragma: no cover - exotic expression
                        version = None
        elif isinstance(node, ast.FunctionDef):
            hooks[node.name] = _arg_count(node)
    if version != int(ADAPTER_API_VERSION):
        errors.append(
            f"the file must set {version_const} = {int(ADAPTER_API_VERSION)} at module "
            f"level, found {version!r}"
        )
    for hook, minimum in wanted.items():
        if hook not in hooks:
            errors.append(f"missing top-level def {hook}(...)")
        elif hooks[hook] > minimum:
            errors.append(
                f"{hook}() must accept {minimum} required argument(s), it demands {hooks[hook]}"
            )

    return {
        "ok": not errors,
        "errors": errors,
        "imports": sorted(set(imports)),
        "hooks": sorted(hooks),
        "optional": sorted(name for name in hooks if name in set(optional_hooks)),
        "code_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
    }


def lint_adapter(source: str) -> dict[str, Any]:
    """Lint one generated adapter against :data:`REQUIRED_HOOKS`.

    Kept as its own name because callers, cached metadata and the repair
    dialogue all speak it; the rules themselves live in :func:`lint_source`.
    """
    return lint_source(source, required_hooks=REQUIRED_HOOKS, optional_hooks=OPTIONAL_HOOKS)


# --------------------------------------------------------------------------- #
# 3a-bis. the alpha-bar gate: in range is not the same as denoised
# --------------------------------------------------------------------------- #
def tail_ceiling(total_timesteps: int) -> float:
    """The highest alpha-bar a table of this length may stop at.

    Only the depth of the table counts.  A diffusion long enough to be worth
    running has to end where the signal is gone, so from 256 entries up the
    terminus may sit no higher than :data:`TAIL_ABSOLUTE_CAP`.  A short table
    cannot destroy the signal by definition, so the bar walks up the ladder as
    the table shrinks and below its last rung no absolute terminus is asked for
    at all.  No checkpoint, beta ramp or reference number appears here: the
    model that wrote the table chose those, and the grader is not allowed to
    grade an answer it was not supposed to know.
    """
    steps = max(1, int(total_timesteps))
    for floor, ceiling in TAIL_LADDER:
        if steps >= floor:
            return ceiling
    return 1.0


def schedule_problems(values: Sequence[float],
                      total_timesteps: int = DEFAULT_TOTAL_TIMESTEPS) -> List[str]:
    """Grade an alpha-bar table beyond "in range and not rising".

    Empty means the table could actually drive a diffusion.  The four rules are
    the four ways the real box learned otherwise, and every one of them is
    model-free: the wrong length, a terminus far above zero (a padded tail), a
    back half that stopped decaying, and a table with a handful of distinct
    levels stretched over a thousand steps.
    """
    try:
        numbers = [float(item) for item in values]
    except (TypeError, ValueError):
        return ["the schedule is not a list of numbers"]
    if not numbers:
        return ["the schedule is empty"]

    steps = max(1, int(total_timesteps))
    problems: List[str] = []
    if len(numbers) != steps:
        problems.append(
            f"the table is {len(numbers)} entries long; it must be exactly "
            f"total_timesteps = {steps} entries, one cumulative value per step of "
            "the diffusion"
        )
    ceiling = tail_ceiling(steps)
    tail = numbers[-1]
    if tail > ceiling:
        problems.append(
            f"alphas_cumprod[-1] = {tail:.6f} leaves the noise in the picture: a "
            f"cumulative table {steps} entries long must keep falling to its very "
            f"last entry and may stop no higher than {ceiling:.6f}. Build one beta "
            "for every index up to total_timesteps and carry the running product -- "
            "do not compute num_steps values and pad the rest with a constant."
        )

    back = numbers[len(numbers) // 2:]
    if len(back) >= FLAT_TAIL_MIN_SAMPLES:
        back_levels = {round(item, 10) for item in back}
        if len(back_levels) < 2:
            problems.append(
                f"the back half of the table is frozen at {back[0]!r}: alpha-bar must "
                "keep falling to the last step, so the table cannot be topped up with "
                "one repeated value"
            )
        elif back[-1] >= back[0] * FLAT_TAIL_MIN_RATIO:
            problems.append(
                f"the back half barely decays ({back[0]!r} -> {back[-1]!r}): "
                "alphas_cumprod must fall the whole way down, not level off early"
            )

    if len(numbers) >= DISTINCT_MIN_STEPS:
        levels = {round(item, 10) for item in numbers}
        needed = max(DISTINCT_MIN_FLOOR, len(numbers) // DISTINCT_MIN_DIVISOR)
        if len(levels) < needed:
            problems.append(
                f"only {len(levels)} distinct values across {len(numbers)} steps: a "
                f"per-step table needs at least {needed} levels"
            )
    return problems


def schedule_invariance_problems(primary: Sequence[float],
                                 alt: Sequence[float]) -> List[str]:
    """Refuse a table that moves when only ``num_steps`` moved.

    ``alphas_cumprod`` is a property of the diffusion, not of the sampler:
    ``num_steps`` says how many of its entries will be visited.  The 8002 answer
    returned 20 real values padded one way for ``num_steps=20`` and 50 padded
    another way for ``num_steps=50``, which is the tail bug seen from the side.
    """
    try:
        left = [float(item) for item in primary]
        right = [float(item) for item in alt]
    except (TypeError, ValueError):
        return ["the schedule is not a list of numbers"]
    if len(left) != len(right):
        return [
            f"the table changed length with num_steps: {len(left)} against {len(right)}; "
            "it must always be total_timesteps long"
        ]
    for index, (first, second) in enumerate(zip(left, right)):
        if abs(first - second) > STEP_INVARIANCE_TOLERANCE:
            return [
                f"the table depends on num_steps: entry {index} is {first!r} in one call "
                f"and {second!r} in the other. alphas_cumprod is built over "
                "total_timesteps and must be identical whatever num_steps says."
            ]
    return []


def sigma_from_alpha_bar(alpha_bar: Any) -> float:
    """How much noise a cumulative table is standing at, at one retention.

    ``sqrt((1 - alpha_bar) / alpha_bar)`` is the walk a variance-preserving
    diffusion takes at that point, so the last entry of the table names the noise
    level a sampler would have to begin from.  Nothing about a model enters here:
    no ramp shape, no shift, no reference endpoint -- the terminus alone decides.
    A terminus at or below zero is ``inf``, which is the same failure by another
    name, and a terminus at exactly 1 is no diffusion at all.
    """
    try:
        retention = float(alpha_bar)
    except (TypeError, ValueError):
        return float("inf")
    if not math.isfinite(retention) or retention <= 0.0:
        return float("inf")
    if retention >= 1.0:
        return 0.0
    return math.sqrt((1.0 - retention) / retention)


def _steepest_step(numbers: Sequence[float]) -> Tuple[float, int]:
    """The biggest one-step fall in a falling table, and the entry it happened at."""
    steepest, where = 1.0, 0
    for index in range(1, len(numbers)):
        before, after = numbers[index - 1], numbers[index]
        if not (math.isfinite(before) and math.isfinite(after)):
            continue
        if before > 0.0 and after > 0.0 and before / after > steepest:
            steepest, where = before / after, index
    return steepest, where


def schedule_noise_problems(values: Sequence[float],
                            total_timesteps: int = DEFAULT_TOTAL_TIMESTEPS) -> List[str]:
    """Refuse a table whose end no sampler could start from.

    :func:`schedule_problems` already asks the length, the fall, the decay of the
    back half and the number of distinct levels.  Two real pictures passed every
    one of those and still came back ruined, because nobody asked *how much noise
    does this table end at*: a clipped cosine tail stopped a hair above zero and
    implied noise in the tens of thousands, and a beta ramp two orders of
    magnitude too hot implied more than a hundred and fifty.  A latent space sits
    at an amplitude of a few, so both walks left it on the very first step -- one
    drew blue static, the other a burned cyan field.

    Both bounds are general noise levels, not one checkpoint's endpoints: above
    :data:`SIGMA_MAX_CEILING` the walk starts where no encoder has ever been,
    below :data:`SIGMA_MAX_FLOOR` it never destroys the picture it was handed.  A
    table shorter than :data:`NOISE_GATE_MIN_STEPS` is a probe rather than a
    diffusion and is not asked, and a table the length gate already refused is
    left to that gate.
    """
    try:
        numbers = [float(item) for item in values]
    except (TypeError, ValueError):
        return []
    steps = max(1, int(total_timesteps))
    if steps < NOISE_GATE_MIN_STEPS or not numbers or len(numbers) != steps:
        return []
    terminus = numbers[-1]
    if not math.isfinite(terminus) or terminus <= 0.0:
        return []
    sigma = sigma_from_alpha_bar(terminus)
    problems: List[str] = []
    if sigma > SIGMA_MAX_CEILING:
        problems.append(
            f"alpha-bar ends at {terminus:.3g}, which means the walk reaches a noise "
            f"standard deviation of {sigma:.3g}: no sampler starts that far out, so "
            "the latents leave their own space on the first step and the picture "
            f"comes back as static. Stopping no lower than "
            f"{1.0 / (1.0 + SIGMA_MAX_CEILING ** 2):.3g} keeps the end of the "
            "schedule reachable, so let one beta per index decide where the product "
            "lands instead of clipping the tail down to a rounding error."
        )
    elif sigma < SIGMA_MAX_FLOOR:
        problems.append(
            f"alpha-bar ends at {terminus:.3g}, so the schedule never walks past "
            f"{sigma:.3g} of noise: the sampler cannot destroy the picture it was "
            "handed, and every draw keeps the blur it started with. Carrying the "
            "product well below "
            f"{1.0 / (1.0 + SIGMA_MAX_FLOOR ** 2):.3g} is what ends the diffusion "
            "in noise rather than in the input."
        )
    cliff, where = _steepest_step(numbers)
    if cliff > STEP_DROP_RATIO_MAX:
        problems.append(
            f"the table falls by a factor of {cliff:.3g} between entry {where - 1} "
            f"and entry {where}: a running product of one beta per index moves a "
            "little at every step, so a single cliff that deep is a tail that was "
            "clipped or pasted on rather than accumulated"
        )
    return problems


def schedule_onset_problems(values: Sequence[float],
                           total_timesteps: int = DEFAULT_TOTAL_TIMESTEPS) -> List[str]:
    """Refuse a table that is already noisy before the first step.

    :func:`schedule_noise_problems` grades where a walk *ends*, and that is the
    half a sampler starts from.  The other half is entry 0: a variance-preserving
    diffusion hands the model the picture at retention 1 and only then corrupts
    it, so a table whose head has been pulled down has already destroyed the
    input on step zero.  A real box scaled its whole cumulative product by
    ``0.001 / final_alpha`` to land the tail on a target, and the head fell to
    0.617 -- ``sigma_0`` about 0.79, an order of magnitude past what a first step
    may ask.  Six pictures came back deep-fried with 34% of their pixels clipped,
    and not one existing gate noticed, because every one of them looked at the
    tail.

    A constant retention is a scalar, not a schedule: the fix is always to build
    one beta per index and let the running product decide its own endpoints.  A
    probe table that cannot be read is no complaint, so anything short, ragged or
    non-finite answers with an empty list and is left to the gates that can grade
    it.
    """
    try:
        numbers = [float(item) for item in values]
    except (TypeError, ValueError):
        return []
    steps = max(1, int(total_timesteps))
    if not numbers or len(numbers) != steps:
        return []
    head = numbers[0]
    if not math.isfinite(head) or not 0.0 < head <= 1.0:
        return []
    if head >= ALPHA_BAR_START_FLOOR:
        return []
    return [
        f"the schedule starts too noisy: alphas_cumprod[0] = {head:.4f} is under "
        f"{ALPHA_BAR_START_FLOOR:.2f}, which means the first step of the walk is "
        f"already standing at a noise standard deviation of "
        f"{sigma_from_alpha_bar(head):.3g}. A cumulative table must begin at the "
        "picture, so keep alphas_cumprod[0] near 1.0. Never rescale the whole "
        "table by a constant factor to reach an endpoint -- build one beta per "
        "index and let the running product decide where it lands."
    ]


def _schedule_numbers(fn: Callable[..., Any], num_steps: int,
                      total_timesteps: int) -> List[float]:
    """Call ``make_schedule`` the way the runtime will, and flatten the answer."""
    try:
        table = fn(int(num_steps), int(total_timesteps))
    except TypeError:
        table = fn(int(num_steps))
    return [float(item) for item in table]


def cached_schedule_complaint(path: str | Path,
                              total_timesteps: int = DEFAULT_TOTAL_TIMESTEPS) -> str:
    """Re-grade a cached adapter's table, so old leniency does not live forever.

    A cached file was accepted by the rules that were current when it was
    written; a cached mosaic tail from before this gate existed would otherwise
    be replayed on every turn for free.  A probe that cannot run is no complaint
    -- losing a working cache to a hiccup is worse than keeping it.
    """
    try:
        hooks = load_adapter_module(path)
        make_schedule = hooks.get("make_schedule")
        if not callable(make_schedule):
            return ""
        primary = _schedule_numbers(make_schedule, 4, total_timesteps)
        problems = list(schedule_problems(primary, total_timesteps))
        problems += schedule_noise_problems(primary, total_timesteps)
        problems += schedule_onset_problems(primary, total_timesteps)
        problems += schedule_invariance_problems(
            primary, _schedule_numbers(make_schedule, SCHEDULE_ALT_NUM_STEPS, total_timesteps))
    except Exception:
        return ""
    return "; ".join(problem[:400] for problem in problems[:3])


def is_power_of_two(value: Any) -> bool:
    """True for 1, 2, 4 ... and nothing else.

    A spatial stage count can only be a whole power of two, because each stage
    halves (or doubles) a resolution grid.  A convolution span -- 1, 3, 5 -- is a
    filter's reach, and reading one as a spatial factor is how a real box ended up
    drawing ``skip resolution (171, 171) != hidden (172, 172)``.

    A fraction is refused as well: ``2 ** num_down_stages`` counts stages, so a
    value such as ``2.5`` is a misreading and not a power of two in disguise.
    """
    if isinstance(value, bool):
        return False
    try:
        number = int(value)
        whole = float(number) == float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(whole) and 1 <= number <= VAE_DOWN_FACTOR_MAX and (number & (number - 1)) == 0


def _whole_number(value: Any) -> bool:
    """A real integer above zero: no bool, no float, no string dressed up."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def describe_geometry_problems(describe: Mapping[str, Any]) -> List[str]:
    """Refuse a portrait read that cannot describe a tensor grid.

    Strictly model-free, like every other grader here: no architecture is named
    and no dimension of any one checkpoint is quoted, so a gate cannot quietly
    become a hint.  What it does insist on is the arithmetic a portrait has to
    land on:

    * a spatial downsample factor is ``2 ** num_down_stages``, so an odd value --
      the convolution kernel width a real adapter answered with -- is refused;
    * the plane count comes from the backbone's first input layer, so it is a
      small whole number, not a hidden width or a kernel axis;
    * both conditioning widths are widths, i.e. integers above zero.

    Empty means the numbers hang together.  It is not a claim that they are
    right, which in the end only the draw can make.
    """
    if not isinstance(describe, Mapping):
        return ["describe_model must return a dict"]
    problems: List[str] = []

    factor = describe.get("vae_down_factor")
    if not is_power_of_two(factor):
        problems.append(
            f"vae_down_factor = {factor!r} must be a power-of-two spatial "
            "downsampling factor, not a convolution kernel size: it has to be "
            f"2 ** num_down_stages for a whole number of halving stages, from 1 up "
            f"to {VAE_DOWN_FACTOR_MAX}. Count how often the autoencoder prefix "
            "halves resolution instead of reading a kernel axis."
        )

    planes = describe.get("in_channels")
    if not _whole_number(planes) or not 1 <= int(planes) <= IN_CHANNELS_MAX:
        problems.append(
            f"in_channels = {planes!r} must be a whole number of input planes from "
            f"1 up to {IN_CHANNELS_MAX}: read it from shape[1] of the backbone's "
            "first input conv or projection, never from a kernel axis or a width."
        )

    for key, where in (
        ("ctx_dim", "the width a cross-attention key/value projection consumes"),
        ("pooled_dim", "the width a pooled or auxiliary conditioning projection emits"),
    ):
        value = describe.get(key)
        if not _whole_number(value):
            problems.append(
                f"{key} = {value!r} must be a whole width greater than zero, read "
                f"from {where}."
            )
    return problems


#: the leaf every key/value projection ends with: the width such a projection
#: maps *in* from is the width cross-attention consumes, which is the reading the
#: portrait guide already teaches
CONTEXT_PROJECTION_LEAVES = (".to_k.weight", ".to_v.weight")


def _context_width_rows(entries: Iterable[Mapping[str, Any]],
                        prefix: str = "") -> Tuple[List[int], List[int]]:
    """``(cross-attention input widths, every key/value input width)`` of a header.

    A key projection that changes width -- ``shape[0] != shape[1]`` -- takes its
    input from somewhere other than the block it lives in, which is what
    cross-attention *is*: the width it maps in from is the conditioning width.  A
    square key projection only ever sees its own block, so on its own it proves
    nothing; it is kept as the wider fallback for a backbone whose context
    happens to be exactly as wide as itself.  Only a shape is read here, so a gate
    built on it cannot leak an architecture or a number.
    """
    cross: List[int] = []
    every: List[int] = []
    for row in entries:
        record = dict(row or {})
        name = str(record.get("name") or "")
        if not name.endswith(CONTEXT_PROJECTION_LEAVES):
            continue
        if prefix and not name.startswith(prefix):
            continue
        shape = list(record.get("shape") or [])
        if len(shape) != 2:
            continue
        try:
            width_out, width_in = int(shape[0]), int(shape[1])
        except (TypeError, ValueError):
            continue
        if width_in <= 0:
            continue
        if width_in not in every:
            every.append(width_in)
        if width_in != width_out and width_in not in cross:
            cross.append(width_in)
    return sorted(cross)[:CONTEXT_WIDTH_MAX], sorted(every)[:CONTEXT_WIDTH_MAX]


def measured_context_widths(header_summary: Optional[Mapping[str, Any]]) -> List[int]:
    """The conditioning widths a portrait can actually show, or an empty list.

    The widths are measured from the header while the portrait is built, because
    the portrait only carries a few example tensors per prefix and a backbone with
    thousands of weights would otherwise never show one.  Empty means nothing in
    the portrait settles the question -- a backbone with no key/value projection,
    or a context read out of a tower that lives in another file -- and a grader
    with no measurement has no claim to make.
    """
    if not isinstance(header_summary, Mapping):
        return []
    for key in ("cross_attention_widths", "projection_input_widths"):
        raw = header_summary.get(key)
        if isinstance(raw, (list, tuple)):
            widths = sorted({int(item) for item in raw if _whole_number(item)})
            if widths:
                return widths[:CONTEXT_WIDTH_MAX]
    rows: List[Mapping[str, Any]] = []
    for group in list(header_summary.get("prefixes") or []):
        for example in list(dict(group or {}).get("examples") or []):
            rows.append(example)
    cross, every = _context_width_rows(rows, str(header_summary.get("unet_prefix") or ""))
    return (cross or every)[:CONTEXT_WIDTH_MAX]


def describe_context_problems(describe: Mapping[str, Any],
                              header_summary: Optional[Mapping[str, Any]] = None) -> List[str]:
    """Refuse a conditioning width the checkpoint itself never shows.

    The geometry gate asks whether ``ctx_dim`` is *a* width; this one asks whether
    it is a width **this** file has.  The portrait now carries the input width of
    every key/value projection under the backbone prefix, which is the one number
    cross-attention cannot escape: a real box answered the vocabulary width of one
    text tower it could see in the portrait, the runtime pushed a narrow context
    through a wide projection, and every picture came back as blue static.

    Model-free by construction -- both numbers come out of the header being
    graded, no architecture is named, and no checkpoint's width is written into
    this file.  With nothing measurable in the portrait the gate stays quiet.
    """
    if not isinstance(describe, Mapping):
        return []
    widths = measured_context_widths(header_summary)
    if not widths:
        return []
    value = describe.get("ctx_dim")
    if not _whole_number(value):
        return []
    if int(value) in widths:
        return []
    listed = ", ".join(str(item) for item in widths)
    return [
        f"ctx_dim = {int(value)} is not a width this checkpoint can hand the "
        f"backbone: its own key/value projections measure their input at [{listed}], "
        "and cross-attention consumes exactly what those projections map in from. "
        "Read shape[1] of every to_k / to_v weight under the backbone prefix and "
        "answer with that width -- the width of some other component, such as one "
        "text tower's own vocabulary, is not the conditioning width."
    ]


#: What a normaliser that shrinks instead of grows is told -- in words that name
#: no model and quote no checkpoint's constant, so the repair round has to read
#: the portrait again instead of copying an answer out of the complaint.
NORMALIZE_DIRECTION_NOTE = (
    "normalize_latent_for_vae must unscale (divide by scaling_factor when "
    "0 < scaling_factor < 1), not multiply: the decoder is handed latents that "
    "are still scaled, so with a factor below one the result must come out "
    "larger than the input, never the same size or smaller"
)


def normalize_latent_direction_problems(scaling_factor: Any,
                                        in_rms: Any,
                                        out_rms: Any,
                                        *,
                                        strict: bool = True) -> List[str]:
    """Refuse a normaliser that hands the decoder a smaller picture than it got.

    Strictly model-free, like every other gate here: no architecture is named and
    no scaling constant of any one checkpoint is quoted.  What it insists on is
    the arithmetic a decoder is waiting at.  A latent produced by the backbone
    still has to be walked *out* of the scaled space, so a factor below one makes
    the answer larger -- a real adapter multiplied instead, kept every shape and
    finiteness honest, and drew a flat grey field at a thousand pixels square.

    ``strict`` marks the probe whose factor the file itself declared: there an
    answer that changes nothing is as wrong as one that shrinks, because the file
    just claimed a factor below one and then ignored it.  On a probe the file was
    never asked about, an untouched copy stays allowed -- a portrait may truly
    settle on a factor of one, and a gate must not invent a model to disagree.
    """
    try:
        factor = float(scaling_factor)
        before = float(in_rms)
        after = float(out_rms)
    except (TypeError, ValueError):
        return []
    if not (math.isfinite(factor) and math.isfinite(before) and math.isfinite(after)):
        return []
    if before <= 0.0 or not 0.0 < factor < 1.0:
        return []
    grown = (after > before) if strict else (after >= before)
    return [] if grown else [NORMALIZE_DIRECTION_NOTE]


def _rms_of(tensor: Any) -> float:
    """Root mean square of a tensor, as one plain float."""
    return float(torch.sqrt(torch.mean(tensor.to(torch.float32) ** 2)))


def _normalize_direction_problems(hooks: Mapping[str, Any],
                                  scaling_factor: float,
                                  in_channels: int,
                                  *,
                                  strict: bool) -> List[str]:
    """One unscale probe, measured the way the child measures it."""
    normalize = hooks.get("normalize_latent_for_vae")
    if not callable(normalize):
        return []
    latents = torch.randn(1, max(1, int(in_channels)), 4, 4, dtype=torch.float32)
    answer = normalize(latents, float(scaling_factor))
    if not hasattr(answer, "shape") or tuple(answer.shape) != tuple(latents.shape):
        return []
    plain = answer.to(torch.float32)
    if not bool(torch.isfinite(plain).all()):
        return []
    return normalize_latent_direction_problems(
        scaling_factor, _rms_of(latents), _rms_of(plain), strict=strict
    )


def cached_describe_complaint(path: str | Path,
                              header_summary: Optional[Mapping[str, Any]] = None) -> str:
    """Re-read a cached adapter's geometry, so an old misread is not immortal.

    The same bargain as :func:`cached_schedule_complaint`: a probe that cannot run
    is no complaint, but a cached file that now fails the gate loses its cache and
    costs one repair round instead of a 500 on every turn.
    """
    try:
        hooks = load_adapter_module(path)
        describe_model = hooks.get("describe_model")
        if not callable(describe_model):
            return ""
        answer = describe_model(dict(header_summary or {}))
    except Exception:
        return ""
    problems = describe_geometry_problems(answer) + describe_context_problems(
        answer, header_summary)
    return "; ".join(problem[:400] for problem in problems[:3])


def cached_normalize_complaint(path: str | Path,
                               header_summary: Optional[Mapping[str, Any]] = None) -> str:
    """Re-read a cached adapter's unscale, so an old multiply is not immortal.

    The same bargain as :func:`cached_describe_complaint`: a probe that cannot run
    raises no complaint, but a cached file that shrank the latents instead of
    growing them loses its cache and pays for one repair round -- rather than
    painting grey on every turn the fingerprint is alive.
    """
    try:
        hooks = load_adapter_module(path)
        describe_model = hooks.get("describe_model")
        declared, planes = 1.0, 4
        if callable(describe_model):
            answer = describe_model(dict(header_summary or {}))
            if isinstance(answer, Mapping):
                try:
                    declared = float(answer.get("vae_scaling_factor") or 1.0)
                except (TypeError, ValueError):
                    declared = 1.0
                try:
                    planes = int(answer.get("in_channels") or 4)
                except (TypeError, ValueError):
                    planes = 4
        problems = _normalize_direction_problems(hooks, declared, planes, strict=True)
        problems += _normalize_direction_problems(
            hooks, NORMALIZE_PROBE_SCALING, planes, strict=False
        )
    except Exception:
        return ""
    return "; ".join(problem[:400] for problem in problems[:3])


# --------------------------------------------------------------------------- #
# 3b. the dynamic gate: a separate interpreter, no CUDA, a timeout
# --------------------------------------------------------------------------- #

_HARNESS = r'''
import io
import json
import sys
import contextlib
import traceback

adapter_path = sys.argv[1]
spec_path = sys.argv[2]
with open(spec_path, "rb") as handle:
    spec = json.loads(handle.read().decode("utf-8"))

checks = []
notes = io.StringIO()


def check(name, ok, detail=""):
    checks.append({"name": str(name), "ok": bool(ok), "detail": str(detail)[:400]})


def call(fn, *args, **kwargs):
    with contextlib.redirect_stdout(notes):
        return fn(*args, **kwargs)


def rms(tensor):
    return float(torch.sqrt(torch.mean(tensor.to(torch.float32) ** 2)))


try:
    import torch
except Exception:
    check("torch", False, traceback.format_exc())
    torch = None

try:
    from xmoe_rw.adapter_synth import schedule_problems as grade_alpha_bar
    from xmoe_rw.adapter_synth import schedule_invariance_problems as grade_step_invariance
except Exception:
    grade_alpha_bar = None
    grade_step_invariance = None
    check("schedule_grader", False, traceback.format_exc())

try:
    from xmoe_rw.adapter_synth import describe_geometry_problems as grade_geometry
except Exception:
    grade_geometry = None
    check("geometry_grader", False, traceback.format_exc())

try:
    from xmoe_rw.adapter_synth import describe_context_problems as grade_context
except Exception:
    grade_context = None
    check("context_grader", False, traceback.format_exc())

try:
    from xmoe_rw.adapter_synth import schedule_noise_problems as grade_schedule_noise
except Exception:
    grade_schedule_noise = None
    check("noise_grader", False, traceback.format_exc())

try:
    from xmoe_rw.adapter_synth import schedule_onset_problems as grade_schedule_onset
except Exception:
    grade_schedule_onset = None
    check("onset_grader", False, traceback.format_exc())

try:
    from xmoe_rw.adapter_synth import (
        normalize_latent_direction_problems as grade_normalize,
    )
except Exception:
    grade_normalize = None
    check("normalize_grader", False, traceback.format_exc())

ns = {"__name__": "xmoe_generated_adapter", "__file__": adapter_path}
module = None
try:
    with open(adapter_path, "rb") as handle:
        source = handle.read().decode("utf-8")
    exec(compile(source, adapter_path, "exec"), ns)
    module = ns
except Exception:
    check("load", False, traceback.format_exc())

describe = {}
if module is not None:
    check("api_version", ns.get("ADAPTER_API_VERSION") == spec["api_version"],
          "found " + repr(ns.get("ADAPTER_API_VERSION")))
    missing = [name for name in spec["required"] if not callable(ns.get(name))]
    check("required_hooks", not missing, "missing " + ", ".join(missing))

    if not missing:
        try:
            describe = call(ns["describe_model"], spec["header_summary"])
        except Exception:
            check("describe_model", False, traceback.format_exc())
            describe = None
        if describe is None or not isinstance(describe, dict):
            check("describe_type", False, "returned " + repr(type(describe).__name__))
            describe = {}
        else:
            bad = []
            for key, kind in spec["describe_keys"].items():
                if key not in describe:
                    bad.append(key + " missing")
                    continue
                value = describe[key]
                if kind == "str":
                    if not isinstance(value, str) or not value.strip():
                        bad.append(key + " must be a non-empty string")
                elif kind == "range":
                    if value not in spec["value_ranges"]:
                        bad.append(key + " must be one of " + repr(spec["value_ranges"]))
                elif kind == "posint":
                    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                        bad.append(key + " must be a positive int, got " + repr(value))
                elif kind == "finite":
                    try:
                        number = float(value)
                    except Exception:
                        bad.append(key + " must be a real number, got " + repr(value))
                        continue
                    if number != number or number in (float("inf"), float("-inf")):
                        bad.append(key + " must be finite, got " + repr(value))
            check("describe_keys", not bad, "; ".join(bad))
            # a shape that cannot tile is not a style problem: it is a 500 on the
            # real box, so the child refuses the reading here instead.
            if grade_geometry is None:
                check("describe_geometry", False, "the geometry grader could not be imported")
            else:
                try:
                    misread = call(grade_geometry, describe)
                except Exception:
                    check("describe_geometry", False, traceback.format_exc())
                else:
                    check("describe_geometry", not misread,
                          "; ".join(str(item) for item in list(misread)))
            # a whole number is not the same thing as a width this checkpoint has:
            # the header the portrait came from measured the real one already
            if grade_context is None:
                check("describe_context", False, "the context grader could not be imported")
            else:
                try:
                    wrong_width = call(grade_context, describe, spec["header_summary"])
                except Exception:
                    check("describe_context", False, traceback.format_exc())
                else:
                    check("describe_context", not wrong_width,
                          "; ".join(str(item) for item in list(wrong_width)))

        try:
            try:
                table = call(ns["make_schedule"], spec["num_steps"],
                             spec["total_timesteps"])
            except TypeError:
                table = call(ns["make_schedule"], spec["num_steps"])
        except Exception:
            check("make_schedule", False, traceback.format_exc())
            table = None
        if table is None:
            check("schedule_type", False, "returned None")
        elif isinstance(table, (str, bytes)) or not hasattr(table, "__len__"):
            check("schedule_type", False, "returned " + repr(type(table).__name__))
        else:
            try:
                values = [float(item) for item in table]
            except Exception:
                check("schedule_values", False, traceback.format_exc())
                values = None
            if values is not None:
                problems = []
                if len(values) != int(spec["total_timesteps"]):
                    problems.append("length " + str(len(values)) + " != "
                                    + str(spec["total_timesteps"]))
                for index, value in enumerate(values):
                    if value != value or value in (float("inf"), float("-inf")):
                        problems.append("index " + str(index) + " is not finite")
                        break
                    if not (0.0 < value <= 1.0):
                        problems.append("index " + str(index) + " = " + repr(value)
                                        + " is outside (0, 1]")
                        break
                for index in range(1, len(values)):
                    if values[index] > values[index - 1] + 1e-12:
                        problems.append("index " + str(index) + " rises above the one before")
                        break
                check("schedule_values", not problems, "; ".join(problems))
                if values:
                    check("schedule_head_tail", values[0] > values[-1],
                          "head " + repr(values[0]) + " tail " + repr(values[-1]))
                    # in range and falling is not the same as denoising: the same
                    # grader the parent uses, run inside the child so a table that
                    # never reaches zero -- or that changes with num_steps -- costs a
                    # repair round instead of a mosaic picture on the real box.
                    try:
                        extra = grade_alpha_bar(values, int(spec["total_timesteps"]))
                    except Exception:
                        extra = ["the decay grader could not run: " + traceback.format_exc()]
                    check("schedule_tail", not extra, "; ".join(str(item) for item in extra))
                    try:
                        alt_steps = int(spec.get("alt_num_steps", 50))
                        try:
                            alt_table = call(ns["make_schedule"], alt_steps,
                                             spec["total_timesteps"])
                        except TypeError:
                            alt_table = call(ns["make_schedule"], alt_steps)
                        alt_values = [float(item) for item in alt_table]
                        drift = grade_step_invariance(values, alt_values)
                    except Exception:
                        drift = ["a second make_schedule call raised: "
                                 + traceback.format_exc()]
                    check("schedule_invariance", not drift,
                          "; ".join(str(item) for item in drift))
                    # in range, falling, long enough and still unreachable: the same
                    # noise gate the parent runs, so a terminus that asks for noise
                    # no latent space lives at pays here instead of in the picture
                    try:
                        unreachable = grade_schedule_noise(
                            values, int(spec["total_timesteps"]))
                    except Exception:
                        unreachable = ["the noise gate could not run: "
                                       + traceback.format_exc()]
                    check("schedule_sigma", not unreachable,
                          "; ".join(str(item) for item in list(unreachable)))
                    # the tail is only half the story: a table that scaled its whole
                    # body to land the tail starts the walk inside the noise and fries
                    # every picture, so the head is graded with the parent's own gate
                    try:
                        onset = grade_schedule_onset(values, int(spec["total_timesteps"]))
                    except Exception:
                        onset = ["the onset gate could not run: "
                                 + traceback.format_exc()]
                    check("schedule_onset", not onset,
                          "; ".join(str(item) for item in list(onset)))

        pooled_dim = int(describe.get("pooled_dim") or spec["pooled_dim"])
        time_ids_dim = int(describe.get("time_ids_dim") or 0)
        if torch is not None:
            try:
                pooled = torch.zeros(1, pooled_dim, dtype=torch.float32)
                extra = call(ns["build_extra_cond"], spec["width"], spec["height"], pooled)
            except Exception:
                check("build_extra_cond", False, traceback.format_exc())
                extra = None
            if not isinstance(extra, dict) or not extra:
                check("extra_type", False, "returned " + repr(type(extra).__name__))
            else:
                problems = []
                for key, value in extra.items():
                    if not isinstance(key, str) or not key.strip():
                        problems.append("a key must be a non-empty string")
                        continue
                    try:
                        tensor = torch.as_tensor(value, dtype=pooled.dtype)
                        tensor = tensor.to(device=pooled.device)
                    except Exception:
                        problems.append(key + " is not convertible to a tensor")
                        continue
                    if tensor.dim() == 0:
                        problems.append(key + " must have at least one dimension")
                        continue
                    if not bool(torch.isfinite(tensor).all()):
                        problems.append(key + " holds a NaN or an infinity")
                        continue
                    if tensor.dtype != pooled.dtype:
                        problems.append(key + " dtype " + str(tensor.dtype) + " != pooled")
                        continue
                    if str(tensor.device.type) != str(pooled.device.type):
                        problems.append(key + " device " + str(tensor.device) + " != pooled")
                        continue
                    if key == "time_ids" and time_ids_dim > 0:
                        last = int(tensor.shape[-1])
                        if last not in (6, time_ids_dim, 2 * time_ids_dim):
                            problems.append(key + " last dim " + str(last)
                                            + " is neither 6 nor time_ids_dim "
                                            + str(time_ids_dim))
                    if key == "text_embeds" and int(tensor.shape[-1]) != pooled_dim:
                        problems.append(key + " width " + str(int(tensor.shape[-1]))
                                        + " != pooled_dim " + str(pooled_dim))
                check("extra_cond", not problems, "; ".join(problems))

            in_channels = int(describe.get("in_channels") or 4)
            scaling = describe.get("vae_scaling_factor", 1.0)
            try:
                scaling = float(scaling)
            except Exception:
                scaling = 1.0
            latents = None
            try:
                latents = torch.randn(1, in_channels, 4, 4, dtype=torch.float32)
                normed = call(ns["normalize_latent_for_vae"], latents, scaling)
            except Exception:
                check("normalize_latent_for_vae", False, traceback.format_exc())
                normed = None
            if not hasattr(normed, "shape"):
                check("normalize_type", False, "returned " + repr(type(normed).__name__))
            else:
                problems = []
                if tuple(normed.shape) != tuple(latents.shape):
                    problems.append("shape " + str(tuple(normed.shape)) + " != "
                                    + str(tuple(latents.shape)))
                if not bool(torch.isfinite(normed).all()):
                    problems.append("the result holds a NaN or an infinity")
                elif float(normed.abs().max()) == 0.0:
                    problems.append("the result is all zeros")
                check("normalize_latents", not problems, "; ".join(problems))
            # A shape that hangs together says nothing about direction.  The real
            # box kept every shape honest here and still multiplied the latents
            # down into grey, so the size of the answer is graded too -- once at
            # the factor this file declared, once at a factor it never chose.
            if (latents is not None and grade_normalize is not None
                    and hasattr(normed, "shape")
                    and tuple(normed.shape) == tuple(latents.shape)):
                problems = []
                if bool(torch.isfinite(normed.to(torch.float32)).all()):
                    problems += list(grade_normalize(scaling, rms(latents), rms(normed)))
                probe = None
                try:
                    probe = call(ns["normalize_latent_for_vae"], latents,
                                 spec["normalize_probe_scaling"])
                except Exception:
                    check("normalize_latent_for_vae_probe", False, traceback.format_exc())
                if (probe is not None and hasattr(probe, "shape")
                        and tuple(probe.shape) == tuple(latents.shape)
                        and bool(torch.isfinite(probe.to(torch.float32)).all())):
                    problems += list(grade_normalize(spec["normalize_probe_scaling"],
                                                     rms(latents), rms(probe),
                                                     strict=False))
                check("normalize_direction", not problems, "; ".join(problems[:3]))

out = {
    "ok": bool(checks) and all(row["ok"] for row in checks),
    "checks": checks,
    "describe": {key: describe.get(key) for key in spec["describe_keys"]} if describe else {},
    "adapter_stdout": notes.getvalue()[:400],
}
sys.stdout.write(json.dumps(out, sort_keys=True))
'''


def _harness_python(python: Optional[str] = None) -> str:
    return str(python or sys.executable)


def _src_root() -> str:
    """The ``src`` directory this package lives in, so an adapter may import it."""
    return str(Path(__file__).resolve().parent.parent)


def run_isolated_checks(
    source: str,
    *,
    header_summary: Mapping[str, Any],
    total_timesteps: int = DEFAULT_TOTAL_TIMESTEPS,
    num_steps: int = 4,
    width: int = 64,
    height: int = 64,
    pooled_dim: int = R.POOLED_DIM,
    timeout: float = DEFAULT_VERIFY_TIMEOUT_S,
    python: Optional[str] = None,
) -> dict[str, Any]:
    """Execute a candidate adapter in a separate interpreter and grade it.

    The child gets no CUDA, no inherited file descriptors beyond the pipes, a
    timeout, and a synthetic input set; its stdout is reserved for the verdict so
    a chatty adapter cannot corrupt the answer.
    """
    workdir = Path(tempfile.mkdtemp(prefix="xmoe-adapter-verify-"))
    adapter_path = workdir / ADAPTER_FILE
    spec_path = workdir / "spec.json"
    harness_path = workdir / "harness.py"
    try:
        adapter_path.write_text(source, encoding="utf-8")
        harness_path.write_text(_HARNESS, encoding="utf-8")
        spec = {
            "api_version": int(ADAPTER_API_VERSION),
            "header_summary": json.loads(json.dumps(dict(header_summary))),
            "required": sorted(REQUIRED_HOOKS),
            "describe_keys": dict(REQUIRED_DESCRIBE_KEYS),
            "value_ranges": list(VALUE_RANGES),
            "total_timesteps": int(total_timesteps),
            "num_steps": int(num_steps),
            "alt_num_steps": int(SCHEDULE_ALT_NUM_STEPS)
            if int(num_steps) != int(SCHEDULE_ALT_NUM_STEPS) else 20,
            "width": int(width),
            "height": int(height),
            "pooled_dim": int(pooled_dim),
            "normalize_probe_scaling": float(NORMALIZE_PROBE_SCALING),
        }
        spec_path.write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["XMoeAdapterVerify"] = "1"
        root = _src_root()
        existing = str(env.get("PYTHONPATH") or "")
        parts = [root] + ([existing] if existing else [])
        env["PYTHONPATH"] = os.pathsep.join(parts)
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                [_harness_python(python), str(harness_path), str(adapter_path), str(spec_path)],
                capture_output=True,
                text=True,
                timeout=float(timeout),
                env=env,
                cwd=str(workdir),
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "errors": [f"the isolated check timed out after {float(timeout)} s"],
                "checks": [],
                "describe": {},
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "returncode": None,
            }
        except OSError as exc:
            return {
                "ok": False,
                "errors": [f"cannot start the isolated check: {exc}"],
                "checks": [],
                "describe": {},
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "returncode": None,
            }
        elapsed = round(time.perf_counter() - started, 3)
        stdout = completed.stdout or ""
        try:
            verdict = json.loads(stdout[stdout.index("{") : stdout.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            brief = (completed.stderr or stdout or "").strip().replace("\n", " | ")
            return {
                "ok": False,
                "errors": [
                    "the isolated check gave no verdict "
                    f"(returncode {completed.returncode}): {brief[:600]}"
                ],
                "checks": [],
                "describe": {},
                "elapsed_sec": elapsed,
                "returncode": completed.returncode,
            }
        checks = [row for row in list(verdict.get("checks") or []) if isinstance(row, dict)]
        errors = [
            f"{row.get('name')}: {row.get('detail')}"
            for row in checks
            if not row.get("ok")
        ]
        describe = dict(verdict.get("describe") or {})
        return {
            "ok": bool(verdict.get("ok")) and bool(checks),
            "errors": errors,
            "checks": checks,
            "describe": describe,
            "adapter_stdout": str(verdict.get("adapter_stdout") or ""),
            "elapsed_sec": elapsed,
            "returncode": completed.returncode,
            "stderr": (completed.stderr or "")[:800],
        }
    finally:
        for item in (adapter_path, spec_path, harness_path):
            try:
                item.unlink()
            except OSError:
                pass
        try:
            workdir.rmdir()
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# 4. the cache: verify once, then never pay for it again
# --------------------------------------------------------------------------- #
def cache_dir_for(state_dir: str | Path, fingerprint: str) -> Path:
    return Path(str(state_dir)) / ADAPTER_DIR_NAME / str(fingerprint)


def cache_paths(state_dir: str | Path, fingerprint: str) -> dict[str, Path]:
    root = cache_dir_for(state_dir, fingerprint)
    return {"dir": root, "code": root / ADAPTER_FILE, "meta": root / META_FILE}


def _atomic_write(target: Path, payload: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + f".tmp-{os.getpid()}")
    temp.write_text(payload, encoding="utf-8")
    os.replace(temp, target)


def commit_adapter(
    state_dir: str | Path,
    fingerprint: str,
    code: str,
    *,
    checkpoint_name: str = "",
    llm_model: str = "",
    repair_rounds: int = 0,
    summary_digest_value: str = "",
    checks: Optional[Sequence[Mapping[str, Any]]] = None,
) -> dict[str, Path]:
    """Publish a *verified* file plus the provenance a later reader can audit."""
    paths = cache_paths(state_dir, fingerprint)
    meta = {
        "fingerprint": str(fingerprint),
        "checkpoint_name": str(checkpoint_name),
        "llm_model": str(llm_model),
        "repair_rounds": int(repair_rounds),
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "summary_digest": str(summary_digest_value),
        "api_version": int(ADAPTER_API_VERSION),
        "checks": [
            {"name": str(row.get("name")), "ok": bool(row.get("ok"))}
            for row in list(checks or [])
            if isinstance(row, dict)
        ],
    }
    _atomic_write(paths["code"], code)
    _atomic_write(paths["meta"], json.dumps(meta, sort_keys=True, indent=2) + "\n")
    return paths


def read_cached_adapter(state_dir: str | Path, fingerprint: str) -> dict[str, Any]:
    """Load a cached adapter, but only if checksum **and** lint still vouch for it."""
    paths = cache_paths(state_dir, fingerprint)
    row: dict[str, Any] = {
        "ok": False,
        "code": "",
        "meta": {},
        "path": str(paths["code"]),
        "reason": "",
    }
    if not paths["code"].is_file():
        row["reason"] = "no cached adapter for this checkpoint"
        return row
    try:
        code = paths["code"].read_text(encoding="utf-8")
    except OSError as exc:
        row["reason"] = f"cached adapter unreadable: {exc}"
        return row
    meta: dict[str, Any] = {}
    if paths["meta"].is_file():
        try:
            loaded = json.loads(paths["meta"].read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except json.JSONDecodeError as exc:
            row["reason"] = f"cached meta.json is not valid JSON: {exc}"
            return row
    digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
    stored = str(meta.get("code_sha256") or "")
    if stored and stored != digest:
        row["reason"] = "the cached file no longer matches its recorded checksum"
        return row
    if not stored:
        row["reason"] = "the cached adapter has no recorded checksum"
        return row
    lint = lint_adapter(code)
    if not lint["ok"]:
        row["reason"] = "the cached file no longer passes the sandbox lint"
        row["errors"] = lint["errors"]
        return row
    if int(meta.get("api_version") or 0) != int(ADAPTER_API_VERSION):
        row["reason"] = (
            f"the cached adapter was written for API v{meta.get('api_version')}, this runtime "
            f"is v{ADAPTER_API_VERSION}"
        )
        return row
    row.update({"ok": True, "code": code, "meta": meta, "code_sha256": digest})
    return row


def load_adapter_module(path: str | Path, *, name_hint: str = "") -> Dict[str, Callable[..., Any]]:
    """Import a linted, verified file and hand back its callables."""
    source = Path(path)
    code = source.read_text(encoding="utf-8")
    lint = lint_adapter(code)
    if not lint["ok"]:
        raise AdapterSynthError(
            f"{source.name} no longer passes the lint: " + "; ".join(lint["errors"])
        )
    module_name = "xmoe_adapter_" + re.sub(r"[^0-9a-zA-Z]+", "_", str(name_hint or source.stem))
    spec = importlib.util.spec_from_loader(
        module_name, loader=None, origin=str(source)
    )
    if spec is None:
        raise AdapterSynthError(f"{source.name}: cannot build a module spec")
    module = importlib.util.module_from_spec(spec)
    namespace: Dict[str, Any] = {}
    try:
        exec(compile(code, str(source), "exec"), namespace)
    except Exception as exc:
        raise AdapterSynthError(f"{source.name}: importing it raised {exc!r}") from exc
    callables = {
        name: value
        for name, value in namespace.items()
        if callable(value) and not name.startswith("__")
    }
    for hook in REQUIRED_HOOKS:
        if not callable(callables.get(hook)):
            raise AdapterSynthError(f"{source.name}: {hook} is not callable")
    callables["ADAPTER_API_VERSION"] = namespace.get("ADAPTER_API_VERSION")
    return callables


# --------------------------------------------------------------------------- #
# the handle the renderer drives
# --------------------------------------------------------------------------- #
class AdapterHandle:
    """A verified adapter, plus the defensive shims the renderer needs.

    Every call out of here is re-validated: the file was graded once in a child
    process, but the tensors it now sees are real ones, so a schedule that stops
    being monotone or an added-cond on the wrong device raises here instead of
    drawing garbage.
    """

    def __init__(self, hooks: Mapping[str, Callable[..., Any]], row: Mapping[str, Any]) -> None:
        self._hooks = dict(hooks)
        self.row: dict[str, Any] = dict(row)
        self._describe: dict[str, Any] = {}

    # -- introspection ---------------------------------------------------- #
    def describe(self) -> dict[str, Any]:
        if not self._describe:
            try:
                answer = self._hooks["describe_model"](self.row.get("header_summary") or {})
            except Exception as exc:
                raise AdapterSynthError(f"describe_model raised {exc!r}") from exc
            if not isinstance(answer, dict):
                raise AdapterSynthError("describe_model must return a dict")
            problems = describe_geometry_problems(answer)
            if problems:
                raise AdapterSynthError(
                    "describe_model read the portrait wrong: "
                    + "; ".join(str(item)[:400] for item in problems[:3])
                )
            self._describe = answer
        return dict(self._describe)

    def value_range(self) -> str:
        value = str(self.describe().get("value_range") or "tanh")
        return value if value in VALUE_RANGES else "tanh"

    def vae_down_factor(self, default: int = 8) -> int:
        try:
            factor = int(self.describe().get("vae_down_factor") or default)
        except (TypeError, ValueError):
            return int(default)
        return factor if factor > 0 else int(default)

    def vae_scaling_factor(self, default: float = 1.0) -> float:
        try:
            value = float(self.describe().get("vae_scaling_factor") or default)
        except (TypeError, ValueError):
            return float(default)
        if value != value or value in (float("inf"), float("-inf")) or value == 0.0:
            return float(default)
        return value

    def time_ids_dim(self) -> int:
        try:
            value = int(self.describe().get("time_ids_dim") or 0)
        except (TypeError, ValueError):
            return 0
        return value if value > 0 else 0

    # -- the three driving hooks ----------------------------------------- #
    def schedule(
        self, num_steps: int, total_timesteps: int = DEFAULT_TOTAL_TIMESTEPS
    ) -> list[float]:
        try:
            try:
                table = self._hooks["make_schedule"](int(num_steps), int(total_timesteps))
            except TypeError:
                table = self._hooks["make_schedule"](int(num_steps))
        except Exception as exc:
            raise AdapterSynthError(f"make_schedule raised {exc!r}") from exc
        if isinstance(table, (str, bytes)):
            raise AdapterSynthError("make_schedule must return a list of numbers")
        try:
            values = [float(item) for item in table]
        except TypeError as exc:
            raise AdapterSynthError(f"make_schedule returned something odd: {exc}") from exc
        if len(values) != int(total_timesteps):
            raise AdapterSynthError(
                f"make_schedule returned {len(values)} entries, the contract says "
                f"{int(total_timesteps)}"
            )
        for index, value in enumerate(values):
            if value != value or value in (float("inf"), float("-inf")):
                raise AdapterSynthError(f"make_schedule entry {index} is not finite")
            if not 0.0 < value <= 1.0:
                raise AdapterSynthError(
                    f"make_schedule entry {index} = {value!r} is outside (0, 1]"
                )
        for index in range(1, len(values)):
            if values[index] > values[index - 1] + 1e-12:
                raise AdapterSynthError(
                    f"make_schedule rises at entry {index}: alpha-bar must not grow"
                )
        return values

    def extra_cond(
        self,
        width: int,
        height: int,
        pooled: torch.Tensor,
        *,
        time_ids_dim: Optional[int] = None,
    ) -> dict[str, torch.Tensor]:
        """Call ``build_extra_cond`` and put every answer on the pooled plane.

        A six-number ``time_ids`` row is accepted on purpose -- that is the honest
        SDXL spelling -- and projected here onto the width the loaded UNet wants.
        """
        try:
            raw = self._hooks["build_extra_cond"](int(width), int(height), pooled)
        except Exception as exc:
            raise AdapterSynthError(f"build_extra_cond raised {exc!r}") from exc
        if not isinstance(raw, dict) or not raw:
            raise AdapterSynthError("build_extra_cond must return a non-empty dict")
        target_dim = int(time_ids_dim if time_ids_dim is not None else self.time_ids_dim())
        out: dict[str, torch.Tensor] = {}
        for key, value in raw.items():
            name = str(key)
            try:
                tensor = torch.as_tensor(value)
            except Exception as exc:
                raise AdapterSynthError(f"{name} is not tensor-able: {exc!r}") from exc
            if tensor.dim() == 0:
                raise AdapterSynthError(f"{name} must have at least one dimension")
            if not bool(torch.isfinite(tensor).all()):
                raise AdapterSynthError(f"{name} holds a NaN or an infinity")
            if name == "time_ids" and int(tensor.shape[-1]) == R.SDXL_TIME_IDS_FIELDS:
                project_to = target_dim or int(R.TIME_IDS_DIM)
                if project_to != R.SDXL_TIME_IDS_FIELDS:
                    tensor = R.sdxl_time_ids(
                        tensor, dim=project_to, device=tensor.device, dtype=tensor.dtype
                    )
            out[name] = tensor.to(device=pooled.device, dtype=pooled.dtype)
        if "text_embeds" not in out:
            out["text_embeds"] = pooled
        return out

    def normalize_latents(self, latents: torch.Tensor) -> torch.Tensor:
        try:
            answer = self._hooks["normalize_latent_for_vae"](
                latents, self.vae_scaling_factor()
            )
        except Exception as exc:
            raise AdapterSynthError(f"normalize_latent_for_vae raised {exc!r}") from exc
        if not isinstance(answer, torch.Tensor):
            raise AdapterSynthError("normalize_latent_for_vae must return a tensor")
        if tuple(answer.shape) != tuple(latents.shape):
            raise AdapterSynthError(
                f"normalize_latent_for_vae changed the shape from {tuple(latents.shape)} "
                f"to {tuple(answer.shape)}"
            )
        if not bool(torch.isfinite(answer).all()):
            raise AdapterSynthError("normalize_latent_for_vae produced a NaN or an infinity")
        return answer


def _attempt_row(index: int, stage: str, errors: Sequence[str]) -> dict[str, Any]:
    return {
        "round": int(index),
        "stage": str(stage),
        "errors": [str(item)[:400] for item in list(errors)[:12]],
    }


def solve_adapter(
    checkpoint: str | Path,
    state_dir: str | Path,
    *,
    mode: str = MODE_AUTO,
    llm_fn: Optional[Callable[[Sequence[Mapping[str, str]]], str]] = None,
    base_url: str = "",
    model: str = "",
    temperature: float = DEFAULT_LLM_TEMPERATURE,
    max_tokens: int = DEFAULT_LLM_MAX_TOKENS,
    llm_timeout: float = DEFAULT_LLM_TIMEOUT_S,
    verify_timeout: float = DEFAULT_VERIFY_TIMEOUT_S,
    max_repair_rounds: int = DEFAULT_MAX_REPAIR_ROUNDS,
    total_timesteps: int = DEFAULT_TOTAL_TIMESTEPS,
    python: Optional[str] = None,
    header_summary: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """The whole closed loop, returning ``{"handle": ..., "row": {...}}``.

    ``row`` is what the renderer reports: ``used`` / ``source`` / ``fingerprint``
    / ``path`` / ``repair_rounds`` / ``architecture`` plus the ``attempts`` that
    explain a fallback.  A cache hit costs one checksum and no LLM call.
    """
    mode = str(mode or MODE_OFF).strip().lower()
    if mode not in MODES:
        raise AdapterSynthError(f"unknown adapter_mode {mode!r}, expected one of " + ", ".join(MODES))
    row: dict[str, Any] = {
        "used": False,
        "source": SOURCE_BUILTIN,
        "fingerprint": "",
        "path": "",
        "repair_rounds": 0,
        "architecture": "",
        "llm_model": str(model or ""),
        "llm_calls": 0,
        "error": "",
        "notes": [],
        "attempts": [],
    }
    if mode == MODE_OFF:
        return {"handle": None, "row": row}
    source = Path(str(checkpoint or ""))
    if not str(checkpoint or "").strip() or not source.is_file():
        reason = f"no checkpoint file to adapt ({source.name or 'unset'})"
        if mode == MODE_REQUIRE:
            raise AdapterSynthError(reason)
        row["error"] = reason
        return {"handle": None, "row": row}

    try:
        summary = dict(header_summary or inspect_checkpoint_summary(source))
    except AdapterSynthError as exc:
        if mode == MODE_REQUIRE:
            raise
        row["error"] = str(exc)
        return {"handle": None, "row": row}
    fingerprint = str(summary["fingerprint"])
    row["fingerprint"] = fingerprint

    cached = read_cached_adapter(state_dir, fingerprint)
    if cached["ok"]:
        # a cache was accepted by the rules of the day it was written.  The real
        # box still holds a mosaic table that passed the old lenient grade, so a
        # cached file is re-graded here and dropped -- at the cost of one LLM
        # round, not another ten turns of bad pictures.
        stale = cached_schedule_complaint(cached["path"], total_timesteps)
        misread = cached_describe_complaint(cached["path"], summary)
        unshrunk = cached_normalize_complaint(cached["path"], summary)
        complaint = "; ".join(
            part
            for part in (
                ("the cached schedule no longer passes the decay gate: " + stale)
                if stale
                else "",
                ("the cached describe_model no longer passes the geometry gate: " + misread)
                if misread
                else "",
                ("the cached normalize_latent_for_vae no longer passes the unscale "
                 "gate: " + unshrunk)
                if unshrunk
                else "",
            )
            if part
        )
        if complaint:
            cached = dict(cached)
            cached["ok"] = False
            cached["reason"] = complaint
    row["attempts"].append(
        _attempt_row(
            -1,
            "cache",
            [] if cached["ok"] else [str(cached.get("reason") or "cache miss")],
        )
    )
    if cached["ok"]:
        handle = AdapterHandle(
            load_adapter_module(cached["path"], name_hint=fingerprint),
            {
                "source": SOURCE_CACHE,
                "fingerprint": fingerprint,
                "path": cached["path"],
                "header_summary": summary,
                "checkpoint_name": str(summary.get("checkpoint_name") or ""),
                "llm_model": "",
                "repair_rounds": 0,
                "code_sha256": cached.get("code_sha256") or "",
            },
        )
        row.update(
            {
                "used": True,
                "source": SOURCE_CACHE,
                "path": cached["path"],
                "architecture": str((cached.get("meta") or {}).get("architecture") or ""),
                "code_sha256": cached.get("code_sha256") or "",
                "repair_rounds": 0,
            }
        )
        try:
            row["architecture"] = str(handle.describe().get("architecture") or "")
        except AdapterSynthError:
            pass
        return {"handle": handle, "row": row}

    fn = llm_fn or default_llm_fn(
        base_url,
        model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=llm_timeout,
    )
    limit = max(1, int(max_repair_rounds) + 1)
    errors: List[str] = [str(cached.get("reason") or "")]
    errors = [item for item in errors if item.strip()]
    wants_stats = _accepts_stats(fn)
    handle: Optional[AdapterHandle] = None
    for attempt in range(limit):
        stats: Dict[str, Any] = {}
        try:
            messages = build_messages(summary, prior_errors=errors, round_index=attempt)
            code = fn(messages, stats=stats) if wants_stats else fn(messages)
        except AdapterSynthError as exc:
            errors = [str(exc)]
            row["attempts"].append(_attempt_row(attempt, "llm", errors))
            if mode == MODE_REQUIRE:
                raise
            break
        row["llm_calls"] = int(row["llm_calls"]) + 1
        code = extract_python_code(code)
        cut = _answer_was_cut(stats, code)
        lint = lint_adapter(code)
        if not lint["ok"]:
            errors = list(lint["errors"])
            if cut:
                errors.insert(0, TRUNCATION_NOTE)
            row["attempts"].append(_attempt_row(attempt, "lint", errors))
            continue
        verdict = run_isolated_checks(
            code,
            header_summary=summary,
            total_timesteps=total_timesteps,
            timeout=verify_timeout,
            python=python,
        )
        if not verdict["ok"]:
            errors = list(verdict["errors"]) or ["the isolated check refused the adapter"]
            if cut:
                errors.insert(0, TRUNCATION_NOTE)
            row["attempts"].append(_attempt_row(attempt, "isolated", errors))
            continue
        paths = commit_adapter(
            state_dir,
            fingerprint,
            code,
            checkpoint_name=str(summary.get("checkpoint_name") or ""),
            llm_model=str(model or ""),
            repair_rounds=attempt,
            summary_digest_value=summary_digest(summary),
            checks=verdict.get("checks") or [],
        )
        handle = AdapterHandle(
            load_adapter_module(paths["code"], name_hint=fingerprint),
            {
                "source": SOURCE_SYNTHESIZED,
                "fingerprint": fingerprint,
                "path": str(paths["code"]),
                "header_summary": summary,
                "checkpoint_name": str(summary.get("checkpoint_name") or ""),
                "llm_model": str(model or ""),
                "repair_rounds": int(attempt),
                "code_sha256": lint.get("code_sha256") or "",
            },
        )
        row.update(
            {
                "used": True,
                "source": SOURCE_SYNTHESIZED,
                "path": str(paths["code"]),
                "repair_rounds": int(attempt),
                "code_sha256": lint.get("code_sha256") or "",
            }
        )
        try:
            row["architecture"] = str(handle.describe().get("architecture") or "")
        except AdapterSynthError as exc:
            row["notes"].append(f"describe_model is unreadable: {exc}")
        break

    if handle is None:
        row["error"] = (
            f"no verified adapter after {int(row['llm_calls'])} model attempt(s): "
            + "; ".join(str(item)[:120] for item in errors[:3])
        )
        if mode == MODE_REQUIRE:
            raise AdapterSynthError(row["error"])
    return {"handle": handle, "row": row}


__all__ = [
    "ADAPTER_API_VERSION",
    "ADAPTER_DIR_NAME",
    "ADAPTER_FILE",
    "ALLOWED_MODULES",
    "CONTEXT_PROJECTION_LEAVES",
    "CONTEXT_WIDTH_MAX",
    "AdapterHandle",
    "AdapterSynthError",
    "CONTRACT",
    "DEFAULT_MAX_REPAIR_ROUNDS",
    "DEFAULT_TOTAL_TIMESTEPS",
    "FORBIDDEN_CALLS",
    "META_FILE",
    "MODE_AUTO",
    "MODE_OFF",
    "MODE_REQUIRE",
    "LLM_THINKING_BUDGET_ENV",
    "MODES",
    "ALPHA_BAR_START_FLOOR",
    "NOISE_GATE_MIN_STEPS",
    "NORMALIZE_DIRECTION_NOTE",
    "NORMALIZE_PROBE_SCALING",
    "OPTIONAL_HOOKS",
    "REQUIRED_DESCRIBE_KEYS",
    "REQUIRED_HOOKS",
    "SCHEDULE_ALT_NUM_STEPS",
    "SIGMA_MAX_CEILING",
    "SIGMA_MAX_FLOOR",
    "STEP_DROP_RATIO_MAX",
    "SOURCE_BUILTIN",
    "SOURCE_CACHE",
    "SOURCE_SYNTHESIZED",
    "TAIL_ABSOLUTE_CAP",
    "TAIL_LADDER",
    "TRUNCATION_NOTE",
    "VALUE_RANGES",
    "build_messages",
    "cache_dir_for",
    "cache_paths",
    "checkpoint_fingerprint",
    "cached_describe_complaint",
    "cached_normalize_complaint",
    "cached_schedule_complaint",
    "commit_adapter",
    "default_llm_fn",
    "describe_context_problems",
    "describe_geometry_problems",
    "extract_python_code",
    "inspect_checkpoint_summary",
    "is_power_of_two",
    "lint_adapter",
    "lint_source",
    "looks_truncated",
    "load_adapter_module",
    "measured_context_widths",
    "normalize_latent_direction_problems",
    "read_cached_adapter",
    "resolve_thinking_budget",
    "run_isolated_checks",
    "schedule_invariance_problems",
    "schedule_problems",
    "schedule_noise_problems",
    "schedule_onset_problems",
    "sigma_from_alpha_bar",
    "solve_adapter",
    "summary_digest",
    "tail_ceiling",
    "synthesize_adapter",
]
