"""The vessel writes its own distillation lesson, verifies it, then trusts it.

A distilled conditioning bridge is not one loss function.  SDXL conditioning sits
at an amplitude of twenty to forty while a 125B pre-think tap sits near one, a
Perceiver attention stack tolerates a far smaller rate than the LoRA beside it,
and a rate that is a little too hot does not fail -- it oscillates, which is
worse, because the oscillation looks like progress until graduation refuses.
Hand-tuning those numbers per architecture is how ``cos_cond`` ended up pinned at
+0.55 then -0.37 on the real card, so this module asks the running model instead:

1. :func:`build_distill_snapshot` reads **two** things and costs no VRAM: the
   vessel's own fired experts plus the tap statistics of this turn
   (``self_expert``), and the outside model's header portrait plus measured
   teacher activations (``target_model``).  A re-diagnosis also carries
   ``training_telemetry`` -- the cosine trace, the gradient norms, the flags.
2. :func:`synthesize_recipe` hands that snapshot plus a fixed contract to the
   OpenAI-compatible endpoint that is already serving the vessel (or an injected
   ``llm_fn``) and gets one Python file back: a *partial optimisation* plan, a
   closed-form bridge initialiser, the distill loss, and a progress doctor.
3. :func:`lint_recipe` refuses anything that could reach outside the sandbox
   before a single line runs -- the same gate :func:`xmoe_rw.adapter_synth.lint_source`
   enforces -- and :func:`run_recipe_isolated_checks` grades the survivor in a
   **separate interpreter**, no CUDA, with a timeout, by actually running a
   small training loop and requiring the loss to fall rather than wander.
4. Only a lesson that passed gets written to ``<state_dir>/recipes/<fingerprint>/``.
   The next turn with the same shape loads it by checksum at zero LLM cost.

Nothing unverified is imported into this process.  The lesson may be wrong about
maths; it may not be wrong about the vessel's weights, because the weights it
touches belong to an isolated fork and the gate that opens them stays here.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch

from . import adapter_synth
from . import reading_guide

#: The contract every generated lesson must declare.  Bumping it means the
#: runtime asks for new hooks; an old cache simply stops matching and is re-solved.
RECIPE_API_VERSION = 1

#: What a lesson is being asked to score.  Version 1 accepted any objective that
#: descended; version 2 asks for the maths that survives a teacher whose rows all
#: carry the same big constant -- the encoder's own answer for an empty prompt,
#: per-position and per-feature-block balance.  A cache written against the old
#: spec stops matching the fingerprint and is re-solved on the next real run, so
#: nobody has to delete a directory to get the improved lesson.
#:
#: Version 3 is the same question with the two ways the real box answered it
#: wrongly now refused by the grader instead of by luck: an
#: ``init_bridge_from_pair`` that multiplied every parameter by 0.02 (a reset of
#: LayerNorm and of everything the vessel had learned, not an alignment), and a
#: ``compute_distill_loss`` that divided each sequence position by its own
#: empty-condition RMS plus 1e-6 -- at the anchor row that difference is exactly
#: zero, so the term ran to a million times its size, the gradient reversed and
#: ``cos_pooled`` walked from +0.948 to -0.893.  Both are now graded, so an old
#: cached recipe regenerates rather than burning another chapter.
LESSON_SPEC_VERSION = 3

#: ``adapter_synth`` owns the vocabulary of where an answer came from; a recipe
#: speaks it too so one report row can carry both loops without a translation.
MODES = adapter_synth.MODES
MODE_OFF = adapter_synth.MODE_OFF
MODE_AUTO = adapter_synth.MODE_AUTO
MODE_REQUIRE = adapter_synth.MODE_REQUIRE
SOURCE_BUILTIN = adapter_synth.SOURCE_BUILTIN
SOURCE_SYNTHESIZED = adapter_synth.SOURCE_SYNTHESIZED
SOURCE_CACHE = adapter_synth.SOURCE_CACHE

RECIPE_DIR_NAME = "recipes"
RECIPE_FILE = "distill_recipe.py"
META_FILE = adapter_synth.META_FILE
#: The write-off a walk leaves beside a lesson that measured badly.  A cache hit
#: is otherwise forever: the 22:13 box re-adopted a page whose first real chunk
#: came back at ``loss=1.58e10``, and only a re-diagnosis could break the loop.
QUARANTINE_FILE = "quarantine.json"
FINGERPRINT_HEX = 32

#: Hooks a generated lesson must define, and how many arguments they take.
REQUIRED_RECIPE_HOOKS: Dict[str, int] = {
    "plan_partial_opt": 1,
    "compute_distill_loss": 5,
    "diagnose_progress": 2,
}
#: Optional hooks: allowed, graded the same way when present.
OPTIONAL_RECIPE_HOOKS: Tuple[str, ...] = ("init_bridge_from_pair",)

#: The only answers :func:`RecipeHandle.diagnose` will believe.
DIAGNOSIS_STATUSES: Tuple[str, ...] = (
    "ok",
    "stalled",
    "oscillating",
    "diverged",
    "graduated",
)
#: a diagnosis that says "stop and think again" is what re-runs the LLM
REVISION_STATUSES: Tuple[str, ...] = ("stalled", "oscillating", "diverged")

DEFAULT_MAX_REPAIR_ROUNDS = int(adapter_synth.DEFAULT_MAX_REPAIR_ROUNDS)
#: steps the isolated child actually trains, so a lesson is graded on movement
#: rather than on how well it reads the contract
DEFAULT_PROBE_STEPS = 12
#: A second, shorter pass on a fixture whose first sequence position carries
#: ``target - baseline == 0`` exactly.  The real box lost a chapter to a loss
#: that divided every position by its own empty-condition RMS plus 1e-6: on the
#: tower's anchor row a sentence and an empty string mean the same thing, so the
#: divisor was its own epsilon, one term reached a million times its size, the
#: gradient flipped and ``cos_pooled`` walked from +0.948 to -0.893 inside a
#: single pass.  Nothing the grader already did can see that -- the scene above
#: has no dead row -- so the dead row is handed to the lesson and trained on.
DEFAULT_DELTA_PROBE_STEPS = 16
#: a cosine is bounded by 1, so a quarter of retreat from the first step is not
#: drift; the reversal above swung by 1.84 and is caught inside three steps
DELTA_PROBE_COS_REGRESS = 0.25
#: an init that leaves the RMS of the whole bridge under a tenth of the weights
#: it was handed has reset the bridge (the real box wrote ``p.mul_(0.02)``)
MIN_INIT_RMS_RATIO = 0.1
#: An init may retune one surface; it may not re-amplify the bridge.  The gate
#: is measured on the *forward answer*, not on the weights: the 22:13 box wrote
#: ``ratio = target_rms / param_rms`` clamped to 4.0 across every trainable, the
#: weight RMS moved exactly 4x (measured 0.116971 -> 0.467884 in the sandbox
#: probe, which accepted it), and through a multi-layer body the scene arrived at
#: ``loss=15816392704.0`` with ``cos_pooled=-0.094`` (server_8002.log:1147).
#: Two gains therefore have to stay bounded, and both numbers are ordinary: an
#: alignment that leaves the answer within 3x and the first loss within 10x can
#: still place a projection anywhere it likes.
MAX_INIT_RMS_GAIN = 3.0
MAX_INIT_LOSS_GAIN = 10.0
#: An init that retunes *one* surface and an init that multiplies *every* layer
#: are not the same act: through a stack the factors multiply.  The 11:41 box
#: clamped its per-parameter factor at 1.5 -- inside the single-surface cap above
#: -- moved five tensors at once, and its answer came out 1.50x to 1.60x louder
#: before a single step was taken; eight steps later it stood at
#: ``loss=26.676556`` on a bridge the closed form had parked at 0.147633.  The
#: clamp was never asked what the answer did.  So the moment more than one
#: parameter tensor moved, both caps drop to the numbers below: an alignment may
#: nudge a many-layer bridge by a quarter, it may not retune its whole volume.
MAX_INIT_RMS_GAIN_MULTI = 1.25
MAX_INIT_LOSS_GAIN_MULTI = 3.0
#: Making the bridge shout louder must not buy it a lower loss.  The 11:41
#: lesson wrote ``cond_rel = (pc - tc) ** 2 / (pc_rms ** 2 + eps)`` -- the
#: *prediction's* own RMS in the divisor -- so every step that inflated the
#: output made the term smaller, the walk ran the norm up instead of walking
#: toward the teacher, and the sandbox passed all twenty of its checks because
#: descent itself is exactly what a reward hack looks like.  The grader therefore
#: scales the answer up and requires the loss not to fall at any of the gains it
#: is offered.  The far gain is what makes the reading decisive: a bridge whose
#: answer is simply quieter than its teacher also improves at x5 and pays for it
#: by x1000, while a divisor found in the prediction plateaus and keeps getting
#: cheaper all the way out.
INFLATION_GAINS = (5.0, 10.0, 1000.0)
#: how far a scaled-up answer may still improve the loss before it counts as
#: reward hacking; a cosine-only lesson is scale invariant and lands at 0.0
MAX_INFLATION_LOSS_DROP = 0.05
#: a delta loss this many times the scene's own scale-free error means a
#: denominator found a zero somewhere, whatever the descent looks like after it
DELTA_PROBE_SCALE_CEIL = 1000.0
#: a probe is twelve tiny steps, but the child pays for interpreter + torch start
DEFAULT_VERIFY_TIMEOUT_S = 180.0
DEFAULT_LLM_TIMEOUT_S = adapter_synth.DEFAULT_LLM_TIMEOUT_S
#: The lesson is one python file: at 3,072 the 8-bit vessel spent most of the
#: window reasoning and answered with ``finish_reason: "length"`` and a half a
#: file, so the window now matches the adapter loop and leaves 3,500+ tokens for
#: the code itself (see ``adapter_synth.LLM_THINKING_BUDGET_ENV``).
DEFAULT_LLM_MAX_TOKENS = 4096
DEFAULT_LLM_TEMPERATURE = 0.2

#: a plan whose rate is above this is refused outright: an Adam step is bounded by
#: the rate itself, so 1.0 means "walk the whole weight space every step"
MAX_LEARNING_RATE = 1.0
#: and below this it is a lesson that will never move within a turn's budget
MIN_LEARNING_RATE = 1.0e-8

#: probe sizes, clamped so a grading child never needs a card.  ``target_cond``
#: keeps the real SDXL amplitude band so a lesson that leans on an absolute MSE
#: is graded against the amplitude it will really meet.
PROBE_TOKENS = 12
PROBE_DIM = 32
PROBE_RANK = 8
PROBE_LATENTS = 8
PROBE_CTX = 32
PROBE_POOLED = 16
PROBE_COND_RMS = 4.0
PROBE_POOLED_RMS = 2.0
#: measured amplitudes outside this band are a broken snapshot, not a scene
PROBE_RMS_FLOOR = 0.5
PROBE_RMS_CEIL = 64.0
#: a grading child must finish inside its timeout, so a caller-supplied probe
#: is only accepted while the whole scene stays inside this element budget
PROBE_MAX_ELEMENTS = 1200000
PROBE_SEED = 20261210


#: Sizing the card a lesson will need, before it asks the engine for room.
#: Nothing here is a fixed MiB figure for one model: the estimate comes from the
#: trainable element count the snapshot already carries, times what the optimizer
#: the *lesson itself* asked for really keeps per element (AdamW holds weights,
#: grads and two moments, about 4x; SGD with momentum about 3x; bare SGD about
#: 2x), plus the activations of the scene and a fragmentation margin.  The
#: headroom is a band, not a constant: a 12 GB card carrying a 125B resident has
#: no slack to spare, and a lesson that plans a 400 MiB request into 300 MiB of
#: room gets OOM-killed instead of learning.
BYTES_PER_ELEMENT = 4
OPTIMIZER_STATE_MULTIPLIERS: Dict[str, float] = {
    "adam": 4.0,
    "adamw": 4.0,
    "nadam": 4.0,
    "adamax": 4.0,
    "sgd_momentum": 3.0,
    "momentum": 3.0,
    "rmsprop": 3.0,
    "adagrad": 3.0,
    "sgd": 2.0,
}
DEFAULT_OPTIMIZER_MULTIPLIER = 4.0
#: how much free room to leave beside the estimate, and the band it may live in
VRAM_HEADROOM_MIB = 512.0
VRAM_HEADROOM_FLOOR_MIB = 384.0
VRAM_HEADROOM_CEIL_MIB = 8192.0
#: allocator slack, and the pass count used when sizing a scene's activations
VRAM_FRAGMENT_MARGIN = 0.10
ACTIVATION_PASSES = 2
ACTIVATION_FALLBACK_FRACTION = 0.25
#: what CUDA itself takes before a single tensor is allocated.  The real box
#: reported a process at 2.85 GiB of which torch owned 2.60 GiB, and an estimate
#: that counted only torch was 26 MiB short of a step it could not take.
VRAM_CUDA_CONTEXT_MIB = 320.0
#: activation planes one row of the scene leaves behind in a graded step: the
#: projections either side of the mixer, the mixer's own attention surfaces, and
#: the residuals and norms that carry them, counted once per pass.
ACTIVATION_PLANES_PER_ROW = 10.0
_BYTES_PER_MIB = 1024 * 1024


class DistillSynthError(RuntimeError):
    """The loop could not produce, verify or load a distill recipe."""


# --------------------------------------------------------------------------- #
# 1. reading the two sides: the vessel and the outside model
# --------------------------------------------------------------------------- #
def _finite_float(value: Any) -> Optional[float]:
    if isinstance(value, torch.Tensor):
        # a telemetry number never needs its history, and asking for one on a
        # tensor that still carries gradients is what torch warns about
        value = value.detach()
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def tensor_stats(value: Any) -> dict[str, Any]:
    """A JSON-safe, device-free portrait of one tensor.

    Everything here is a number the *vessel* can be reasoned about with: the
    amplitude of a 125B tap is why a shared learning rate is the wrong idea, and
    the split between the first 768 and the last 1280 channels of an SDXL
    embedding is why one projection gain is the wrong idea too.  A non-finite
    tensor is reported, not hidden, because a NaN in the snapshot means the tap
    itself is already broken.
    """
    if value is None:
        return {}
    try:
        flat = value.detach().to("cpu", torch.float32).reshape(-1)
    except Exception:
        return {}
    if int(flat.numel()) == 0:
        return {"shape": [int(n) for n in value.shape]}
    finite = bool(torch.isfinite(flat).all())
    row: dict[str, Any] = {
        "shape": [int(n) for n in value.shape],
    }
    if not finite:
        # A page full of "finite": true says nothing; the flag is here to shout
        # when the tap itself is already broken.
        row["finite"] = False
    if not finite:
        clean = torch.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
    else:
        clean = flat
    row.update(
        {
            "rms": round(float(clean.pow(2).mean().sqrt().item()), 6),
            "mean": round(float(clean.mean().item()), 6),
            "std": round(float(clean.std().item()) if int(clean.numel()) > 1 else 0.0, 6),
            "min": round(float(clean.min().item()), 6),
            "max": round(float(clean.max().item()), 6),
        }
    )
    return row


def top_singular_ratio(value: Any, *, iterations: int = 12) -> Optional[float]:
    """How much of a matrix one direction explains -- an effective-rank hint.

    ``sigma_1^2 / ||A||_F^2`` is the share of energy a single rank-one component
    can carry, which is what tells a planner whether the tap is a scene with a
    handful of informative directions or a bag of noise.  Power iteration is used
    instead of an SVD because the tap can be ``[1, 148, 2560]`` and this runs on
    the host beside a live engine: no LAPACK, no copy, and a deterministic start
    vector so two turns over the same tap agree.
    """
    if value is None:
        return None
    try:
        matrix = value.detach().to("cpu", torch.float32)
    except Exception:
        return None
    while matrix.dim() > 2:
        matrix = matrix.reshape(-1, matrix.shape[-1])
    if matrix.dim() < 2:
        matrix = matrix.reshape(1, -1)
    rows, cols = int(matrix.shape[0]), int(matrix.shape[1])
    frobenius = float(matrix.pow(2).sum().item())
    if rows == 0 or cols == 0 or frobenius <= 0.0 or not math.isfinite(frobenius):
        return None
    if min(rows, cols) <= 2:
        # Power iteration cannot separate two directions; the norm bound is the
        # honest answer, and it is an upper bound rather than a guess.
        return round(min(1.0, frobenius / frobenius), 6)
    vector = torch.empty(cols, dtype=torch.float32)
    for index in range(cols):
        # a cheap multiplicative hash: deterministic, no RNG, no global state
        mixed = (index + 1) * 2654435761
        mixed ^= mixed >> 13
        vector[index] = (((mixed % 2001) - 1000) / 1000.0)
    scale = float(vector.norm().item())
    if scale <= 0.0:
        return None
    vector = vector / scale
    sigma = 0.0
    for _ in range(max(1, int(iterations))):
        handed = matrix @ vector
        sigma = float(handed.norm().item())
        if sigma <= 0.0 or not math.isfinite(sigma):
            return None
        vector = (matrix.transpose(0, 1) @ handed) / sigma
        norm = float(vector.norm().item())
        if norm <= 0.0:
            return None
        vector = vector / norm
    return round(min(1.0, (sigma * sigma) / frobenius), 6)


def _sequence_row(value: Any) -> dict[str, Any]:
    """Tensor statistics plus the token count and the effective-rank hint."""
    row = tensor_stats(value)
    if not row:
        return {}
    try:
        matrix = value.detach().reshape(-1, value.shape[-1]) if value.dim() > 1 else value
        row["tokens"] = int(matrix.shape[0]) if value.dim() > 1 else 1
    except Exception:
        pass
    ratio = top_singular_ratio(value)
    if ratio is not None:
        row["top_singular_ratio"] = ratio
    return row


def _cond_channel_split(value: Any) -> dict[str, Any]:
    """The RMS of the CLIP-L half and the OpenCLIP-bigG half of an SDXL embed.

    A real SDXL ``prompt_embeds`` is ``[..., 2048]`` where the left 768 comes
    from CLIP-L and the right 1280 from bigG, and the two halves are *not* the
    same size: measured on waiIllustriousSDXL the bigG half sits several times
    hotter.  A bridge trained on an absolute loss therefore chases bigG and
    ignores CLIP unless the planner is told the split exists.
    """
    if value is None:
        return {}
    try:
        matrix = value.detach().to("cpu", torch.float32).reshape(-1, int(value.shape[-1]))
    except Exception:
        return {}
    width = int(matrix.shape[1])
    if width != 2048:
        return {}
    left = matrix[:, :768]
    right = matrix[:, 768:]
    return {
        "cut": 768,
        "left_rms": round(float(left.pow(2).mean().sqrt().item()), 6),
        "right_rms": round(float(right.pow(2).mean().sqrt().item()), 6),
    }


#: how many points of a telemetry series survive into the page.  The shape of a
#: trace is what a lesson needs to diagnose oscillation; 160 raw rows of it cost
#: 4,941 characters and taught the model nothing the first and last dozen did not.
#: Twenty-four evenly spaced points still show a rise, a plateau and a collapse.
TELEMETRY_POINTS = 24


def _fold_slot_indices(name: str) -> Tuple[str, str, str]:
    """Fold the per-slot part of a parameter name: ``(template, leaf, slot)``.

    A bank repeats the same eight LoRA / bridge surfaces once per clone slot, so
    listing all 267 planes spells one question eight times.  The first all-digit
    name segment is the slot axis: ``"anchor_rw.0.alpha"`` folds to
    ``("anchor_rw.{}", "alpha", "0")``, a name with no slot axis folds to its own
    prefix with an empty slot.
    """
    parts = [piece for piece in str(name or "").split(".") if piece]
    if not parts:
        return ("", "", "")
    for index, piece in enumerate(parts):
        if piece.isdigit():
            head = ".".join(parts[:index])
            template = f"{head}.{{}}" if head else "{}"
            return (template, ".".join(parts[index + 1:]), piece)
    return (".".join(parts[:-1]), parts[-1], "")


def _shape_text(shape: Sequence[Any]) -> str:
    """A compact, unambiguous ``"2560x8"`` for a parameter shape (``""`` for a scalar)."""
    dims = [str(int(n)) for n in (shape or ())]
    return "x".join(dims)


def _series(values: Sequence[Any], points: int = TELEMETRY_POINTS) -> List[float]:
    """Downsample a trace to ``points`` evenly spaced samples, keeping both ends.

    Even spacing (rather than a tail slice) is what keeps a rise, a plateau and a
    collapse all visible in the same forty-eight numbers.
    """
    clean: List[float] = []
    for item in values:
        number = _finite_float(item)
        if number is not None:
            clean.append(round(number, 4))
    limit = max(2, int(points))
    if len(clean) <= limit:
        return clean
    total = len(clean)
    picked: List[float] = []
    for index in range(limit):
        position = int(round(index * (total - 1) / float(limit - 1)))
        picked.append(clean[position])
    return picked


def _trainable_names(bank: Any) -> dict[str, Any]:
    """What the fork may move, as templates -- one entry per *surface*, not per slot.

    The planner cannot allocate a rate for a surface it cannot name, so the
    ledger is handed over as data rather than assumed in a prompt.  It used to be
    every plane spelled out: on a real 8-slot SDXL fork that was 267 entries and
    16,946 characters -- bigger than the rest of the page together, and eight
    copies of the same thirty-six names.  Folding the slot axis into ``{}`` keeps
    every name and every shape the planner can act on in about a tenth of it.
    """
    folded: dict[str, dict[str, Any]] = {}
    order: List[str] = []
    planes = 0
    named = getattr(bank, "named_parameters", None)
    if not callable(named):
        return {"groups": folded, "planes": 0}
    try:
        entries = list(named())
    except Exception:
        return {"groups": folded, "planes": 0}
    for name, param in entries:
        try:
            if not bool(getattr(param, "requires_grad", False)):
                continue
            shape = [int(n) for n in param.shape]
        except Exception:
            continue
        template, leaf, slot = _fold_slot_indices(name)
        group = folded.get(template)
        if group is None:
            group = {"slots": set(), "params": {}}
            folded[template] = group
            order.append(template)
        group["slots"].add(slot)
        text = _shape_text(shape)
        existing = group["params"].get(leaf)
        if existing not in (None, text):
            # Two slots of the same template that differ in shape: name it, or a
            # lesson would be shown one shape and meet another.
            text = f"{text}|{existing}"
        group["params"][leaf] = text
        planes += 1
    groups: dict[str, Any] = {}
    for template in order:
        group = folded[template]
        groups[template] = {
            "slots": len(group["slots"]),
            "params": dict(group["params"]),
        }
    return {"groups": groups, "planes": planes}


def _trainable_structure(raw: Any) -> List[str]:
    """The trainable ledger as sorted fingerprint material.

    Both shapes are accepted: the folded template dict this module writes now,
    and the flat ``[{"name", "shape"}]`` list an older page carried, so a cached
    page still keys to a stable identity.
    """
    if isinstance(raw, Mapping):
        planes = raw.get("groups")
        if isinstance(planes, Mapping):
            # ``_trainable_names`` wraps the ledger in a totals row; the identity
            # is the surfaces, not how many of them there were.
            raw = planes
        items: List[str] = []
        for template, row in raw.items():
            body = dict(row or {})
            try:
                slots = int(body.get("slots") or 1)
            except (TypeError, ValueError):
                slots = 1
            for leaf, shape_text in dict(body.get("params") or {}).items():
                full = f"{template}.{leaf}" if leaf else str(template)
                dims = [piece for piece in str(shape_text or "").split("x") if piece]
                items.append(f"{full}x{','.join(dims)}x{slots}")
        return sorted(items)
    return sorted(
        [
            f"{str(dict(row).get('name') or '')}x"
            f"{','.join(str(n) for n in (dict(row).get('shape') or []))}"
            for row in list(raw or [])
            if isinstance(row, Mapping)
        ]
    )


def _expert_rows(warm: Sequence[Any], bank: Any) -> Tuple[List[dict[str, Any]], str]:
    """The fired hosts first, else the clone slots this turn trained.

    ``expert_source`` is reported so a reader of the snapshot can tell a real
    router signal from the stand-in a CPU-only session uses.
    """
    if warm:
        rows: List[dict[str, Any]] = []
        for item in warm:
            try:
                raw = item.as_dict(with_fingerprint=False)
            except Exception:
                continue
            key = str(raw.get("key") or "")
            # ``slot`` repeats the same host in structured form and a python
            # float prints 0.30000000000000004 where 0.3 says the same thing:
            # the page keeps the host, the tier and the counts that ranked it.
            rows.append(
                {
                    "key": key,
                    "tier": str(raw.get("tier") or "unknown"),
                    "fire_count": int(raw.get("fire_count") or 0),
                    "router_weight": round(float(raw.get("router_weight") or 0.0), 4),
                    "score": round(float(raw.get("score") or 0.0), 4),
                }
            )
        return rows, "warm_l2_l1"
    slots = getattr(bank, "slots", None) or ()
    rows = []
    for slot in slots:
        try:
            rows.append({"key": str(slot.key)})
        except Exception:
            continue
    return rows, ("cold_slots" if rows else "none")


def _telemetry_row(telemetry: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    """Normalise the trace of a previous attempt, if there was one."""
    row: dict[str, Any] = {
        "steps": 0,
        "loss": [],
        "cos_cond": [],
        "cos_pooled": [],
        "grad_norm": {},
        "flags": {"oscillating": False, "stalled": False, "nan": False},
        "status": "",
        "reason": "",
    }
    if not telemetry:
        return row
    for key in ("loss", "cos_cond", "cos_pooled"):
        row[key] = _series(list(telemetry.get(key) or []))
    row["steps"] = int(telemetry.get("steps") or len(row["loss"]))
    norms: List[float] = []
    for item in list(telemetry.get("grad_norm") or []):
        number = _finite_float(item)
        if number is not None:
            norms.append(round(number, 4))
    if norms:
        row["grad_norm"] = {
            "n": len(norms),
            "min": min(norms),
            "max": max(norms),
            "mean": round(sum(norms) / len(norms), 6),
            "last": norms[-1],
        }
    flags = telemetry.get("flags")
    if isinstance(flags, Mapping):
        for name in row["flags"]:
            row["flags"][name] = bool(flags.get(name))
    for key in ("status", "reason"):
        row[key] = str(telemetry.get(key) or "")[:400]
    return row


def build_distill_snapshot(
    *,
    bank: Any = None,
    warm_experts: Iterable[Any] | None = None,
    h_pre: Any = None,
    h_post: Any = None,
    target_cond: Any = None,
    target_pooled: Any = None,
    checkpoint: str = "",
    header_summary: Optional[Mapping[str, Any]] = None,
    config: Any = None,
    telemetry: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """The one page both halves of the system are judged from.

    ``self_expert`` is the vessel: which of its experts actually fired this turn
    (with the counts that prove it), the shape and amplitude of the tap that
    caused it, and the names of the parameters the fork may move.
    ``target_model`` is the outside: the header portrait from
    :func:`xmoe_rw.adapter_synth.inspect_checkpoint_summary` plus the measured
    teacher activations.  ``training_telemetry`` is what last attempt did, and is
    empty on the first pass.

    No value here needs a card: every tensor is reduced on the host, and no
    machine-local path is kept -- only a checkpoint basename.
    """
    summary = dict(header_summary or {})
    experts, expert_source = _expert_rows(list(warm_experts or ()), bank)
    target: dict[str, Any] = {
        "checkpoint_name": Path(str(checkpoint or "")).name,
        "architecture": str(summary.get("architecture") or ""),
        "fingerprint": str(summary.get("fingerprint") or ""),
        "cond": tensor_stats(target_cond),
        "pooled": tensor_stats(target_pooled),
    }
    if summary:
        target["n_tensors"] = int(summary.get("n_tensors") or 0)
        target["total_payload_bytes"] = int(summary.get("total_payload_bytes") or 0)
        target["dtypes"] = dict(summary.get("dtypes") or {})
        target["unet_prefix"] = str(summary.get("unet_prefix") or "")
        # ``components`` (a tensor count per subsystem) is left out on purpose:
        # a recipe never touches the outside model, it only answers for the
        # bridge, and the counts cost 70 characters of prompt to say nothing the
        # architecture and the measured activations do not already say.
    split = _cond_channel_split(target_cond)
    if split:
        target["cond_halves"] = split

    anchor_dim = int(getattr(bank, "anchor_dim", 0) or 0)
    rank = int(getattr(bank, "rank", 0) or 0)
    if config is not None:
        anchor_dim = anchor_dim or int(getattr(config, "anchor_dim", 0) or 0)
        rank = rank or int(getattr(config, "rank", 0) or 0)
    self_row: dict[str, Any] = {
        "anchor_dim": anchor_dim,
        "rank": rank,
        "expert_source": expert_source,
        "experts": experts,
        "trainable": _trainable_names(bank),
        "h_pre": _sequence_row(h_pre),
        "h_post": _sequence_row(h_post),
    }
    if config is not None:
        for name in ("lr", "max_grad_norm", "clip_weight", "think_weight", "router_weight"):
            number = _finite_float(getattr(config, name, None))
            if number is not None:
                self_row.setdefault("built_in", {})[name] = number
        strategy = str(getattr(config, "evolve_strategy") or "")
        if strategy:
            self_row.setdefault("built_in", {})["evolve_strategy"] = strategy
    return {
        "api_version": int(RECIPE_API_VERSION),
        "self_expert": self_row,
        "target_model": target,
        "training_telemetry": _telemetry_row(telemetry),
    }


def _structure_of(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Only the parts of a snapshot that change the maths, not the numbers.

    A recipe is a *shape* answer: it plans rates for named tensors and a loss for
    named widths.  Its cache key is therefore the shapes, the trainable names and
    the checkpoint fingerprint -- never the RMS of one tap and never the telemetry
    of one attempt, or every turn would pay for a fresh LLM call.

    Which host experts happened to fire is not part of the maths either.  The
    router re-picks its top K every turn, so on the real box one slot swapping
    from ``L0/E88`` to ``L0/E311`` threw a verified 145-line lesson out of the
    cache and paid for a whole regeneration.  The key keeps how many hosts the
    lesson was written beside, never their ids.

    Two more runtime-only axes were dropped after the same accident was measured
    a second time on a single checkpoint.  A tap arrives as ``[1, 102, 2560]`` on
    one turn and as a flat ``[2560]`` row on the next (a turn that reused its
    whole conversation cache has no new sequence to hand over), and the post tap
    exists on 4 of the 13 turns of the 22:13 run: ranking either one split one
    piece of maths into four questions, each paying 355-535 s of regeneration and
    starving the maturation walk to ``step=0``.  The only axis a lesson writes
    against is the hidden width, so that is all a frame contributes now, and a
    teacher target keeps its shape with the leading batch axis removed.
    """
    self_row = dict(snapshot.get("self_expert") or {})
    target = dict(snapshot.get("target_model") or {})

    def _width_of(key: str) -> int:
        """The hidden axis of a scene tensor, nothing else about the turn.

        ``h_pre`` is prompt-shaped: the same model, the same bridge and the same
        slot count arrive at 102 tokens on one turn and 92 on the next, and a turn
        that reused its whole cache hands over one flat row instead of a sequence.
        Only the width a lesson writes maths along is fixed structure.
        """
        row = dict((self_row if key in self_row else target).get(key) or {})
        shape = [int(n) for n in (row.get("shape") or [])]
        return shape[-1] if shape else 0

    def _plain_shape(row: Mapping[str, Any]) -> List[int]:
        """A teacher target's shape with its batch axis taken out.

        The cond / pooled tensors arrive as ``[1, 77, 2048]`` on one turn and
        ``[77, 2048]`` on the next depending on which code path packed them; the
        maths a lesson writes for the two is the same.
        """
        shape = [int(n) for n in (row.get("shape") or [])]
        while len(shape) > 1 and shape[0] == 1:
            shape = shape[1:]
        return shape

    cond = dict(target.get("cond") or {})
    pooled = dict(target.get("pooled") or {})
    return {
        "api_version": int(snapshot.get("api_version") or RECIPE_API_VERSION),
        "anchor_dim": int(self_row.get("anchor_dim") or 0),
        "rank": int(self_row.get("rank") or 0),
        "expert_count": len(
            [row for row in list(self_row.get("experts") or []) if isinstance(row, Mapping)]
        ),
        "trainable": _trainable_structure(self_row.get("trainable")),
        "h_pre_width": _width_of("h_pre"),
        "architecture": str(target.get("architecture") or ""),
        "checkpoint_fingerprint": str(target.get("fingerprint") or ""),
        "cond_shape": _plain_shape(cond),
        "pooled_shape": _plain_shape(pooled),
        # part of the identity on purpose: the maths a lesson is expected to
        # write changed, so an old cached file must not answer a new question
        "lesson_spec": int(LESSON_SPEC_VERSION),
    }


def recipe_fingerprint(snapshot: Mapping[str, Any]) -> str:
    """A stable identity for the maths a recipe answers, not the data it saw."""
    blob = json.dumps(_structure_of(snapshot), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:FINGERPRINT_HEX]


# --------------------------------------------------------------------------- #
# 1b. sizing the card the lesson will run on
# --------------------------------------------------------------------------- #
def optimizer_state_multiplier(name: Any) -> float:
    """How many bytes an optimizer keeps per trainable byte.

    Adam and AdamW hold weights, grads and two moments -- about four times the
    weights.  SGD with momentum drops one moment, bare SGD drops both.  The name
    arrives from a self-written lesson, so it is folded to bare alphanumerics and
    matched loosely: ``"AdamW"``, ``"torch.optim.AdamW"`` and ``"adam_w"`` all
    read as the same four-byte-per-byte steward.
    """
    token = re.sub(r"[^a-z0-9]", "", str(name or "").strip().lower())
    if not token:
        return DEFAULT_OPTIMIZER_MULTIPLIER
    exact = OPTIMIZER_STATE_MULTIPLIERS.get(token)
    if exact is not None:
        return float(exact)
    for needle in ("rmsprop", "adagrad", "momentum"):
        if needle in token:
            return 3.0
    if token == "sgd" or token.endswith("sgd"):
        return 2.0
    return DEFAULT_OPTIMIZER_MULTIPLIER


def _element_count_of_shape(shape: Any) -> int:
    """Elements behind a shape, spelled either as a list or as ``"128x2560"``.

    A trainable template whose slots differ in shape spells every variant on one
    line (``"1280x2048|2048x2560"``), and each variant is a real plane a card has
    to hold -- so the alternatives are summed, never read as one broken number.
    """
    if isinstance(shape, str):
        spelled = shape.strip().split("|")
        if len(spelled) > 1:
            return sum(_element_count_of_shape(part) for part in spelled)
        pieces = [piece for piece in spelled[0].split("x") if piece]
    elif isinstance(shape, Sequence):
        pieces = list(shape)
    else:
        return 0
    total = 1
    for piece in pieces:
        try:
            side = int(piece)
        except (TypeError, ValueError):
            return 0
        if side <= 0:
            return 0
        total *= side
    return total


def _parameter_elements(params: Any) -> int:
    """Elements of live tensors, when the caller has them in hand."""
    rows = list(params.values()) if isinstance(params, Mapping) else list(params or [])
    total = 0
    for param in rows:
        numel = getattr(param, "numel", None)
        if callable(numel):
            try:
                total += int(numel())
                continue
            except Exception:
                pass
        total += _element_count_of_shape(getattr(param, "shape", None))
    return total


def _trainable_elements(snapshot: Optional[Mapping[str, Any]]) -> int:
    """Trainable elements the snapshot describes, with the slot axis counted in.

    ``self_expert.trainable`` folds the slot axis into ``{}`` and reports how
    many slots it folded, which is exactly the arithmetic a card needs: a surface
    of 16 M elements behind 8 slots costs 8 times the memory, not once.
    """
    self_row = dict((snapshot or {}).get("self_expert") or {})
    raw = self_row.get("trainable")
    if isinstance(raw, Mapping):
        groups = raw.get("groups")
        body = groups if isinstance(groups, Mapping) else raw
        total = 0
        for row in body.values():
            entry = dict(row or {})
            try:
                slots = max(1, int(entry.get("slots") or 1))
            except (TypeError, ValueError):
                slots = 1
            per = 0
            for shape_text in dict(entry.get("params") or {}).values():
                per += _element_count_of_shape(shape_text)
            total += slots * per
        return total
    if isinstance(raw, Sequence):
        total = 0
        for row in list(raw):
            total += _element_count_of_shape(dict(row or {}).get("shape") or [])
        return total
    return 0


def _activation_elements(snapshot: Optional[Mapping[str, Any]]) -> int:
    """The scene that must sit on the card beside the weights."""
    self_row = dict((snapshot or {}).get("self_expert") or {})
    target = dict((snapshot or {}).get("target_model") or {})
    total = 0
    for row, keys in ((self_row, ("h_pre", "h_post")), (target, ("cond", "pooled"))):
        for key in keys:
            total += _element_count_of_shape(dict(row.get(key) or {}).get("shape") or [])
    return total


def _row_count_of_shape(shape: Any) -> int:
    """Rows a scene tensor feeds -- every axis but the hidden one it ends on.

    A ``[1, 102, 2560]`` tap is 103 token rows the bridge has to paint, not one
    number times 2560: the memory an activation costs grows with the rows, and
    the hidden width is what each row is measured in.
    """
    if isinstance(shape, str):
        pieces = [piece for piece in shape.strip().split("|")[0].split("x") if piece]
    elif isinstance(shape, Sequence):
        pieces = list(shape)
    else:
        return 0
    if len(pieces) < 2:
        return 0
    rows = 1
    for piece in pieces[:-1]:
        try:
            side = int(piece)
        except (TypeError, ValueError):
            return 0
        if side <= 0:
            return 0
        rows *= side
    return rows


def _scene_rows(snapshot: Optional[Mapping[str, Any]]) -> int:
    """How many rows the lesson grades, across the tap and the outside model."""
    self_row = dict((snapshot or {}).get("self_expert") or {})
    target = dict((snapshot or {}).get("target_model") or {})
    total = 0
    for row, keys in ((self_row, ("h_pre", "h_post")), (target, ("cond", "pooled"))):
        for key in keys:
            total += _row_count_of_shape(dict(row.get(key) or {}).get("shape") or [])
    return total


def _scene_width(snapshot: Optional[Mapping[str, Any]]) -> int:
    """The hidden width the trainable surface is measured against.

    The bank names it first; a page that says nothing falls back to the width of
    the tap it was built from, because that is the axis a step writes along.
    """
    self_row = dict((snapshot or {}).get("self_expert") or {})
    width = int(self_row.get("anchor_dim") or 0)
    if width > 0:
        return width
    for key in ("h_pre", "h_post"):
        shape = list(dict(self_row.get(key) or {}).get("shape") or [])
        try:
            side = int(shape[-1])
        except (TypeError, ValueError, IndexError):
            continue
        if side > 0:
            return side
    return 0


def estimate_vram_mib(
    plan: Optional[Mapping[str, Any]] = None,
    *,
    snapshot: Optional[Mapping[str, Any]] = None,
    params: Any = None,
    headroom_mib: Optional[float] = None,
) -> dict[str, Any]:
    """Size the card a lesson needs, from the lesson's own plan -- and never raise.

    Three facts the engine already holds decide the number: which optimizer the
    lesson asked for, how many elements are trainable, and how large the scene it
    grades is.  ``estimated_vram_mib`` is that footprint, what CUDA takes before
    the first tensor, and allocator slack; ``target_free_mib`` is that plus the
    headroom the caller may pin (kept inside a band, because a card that already
    carries a 125B model has none).

    Two terms the first sizing left out are what the box ran out of.  A driver
    charges a context before torch allocates a byte, and a graded step keeps the
    scene live beside the weights: both scale with the scene's rows and with the
    surface the step writes, never with one architecture, so the estimate now
    carries them instead of trusting the weights alone.
    An empty snapshot still answers -- zero weights, headroom only -- because a
    sizing miss must never take a learning pass down with it.
    """
    try:
        plan_row = dict(plan or {})
        optimizer = str(plan_row.get("optimizer") or "").strip().lower()
        multiplier = optimizer_state_multiplier(optimizer)
        if params is not None:
            elements, basis = _parameter_elements(params), "params"
        elif snapshot:
            elements, basis = _trainable_elements(snapshot), "snapshot"
        else:
            elements, basis = 0, "unknown"
        weights = float(elements) * BYTES_PER_ELEMENT / _BYTES_PER_MIB
        state = max(0.0, multiplier - 1.0) * weights
        scene = _activation_elements(snapshot)
        rows = _scene_rows(snapshot)
        width = _scene_width(snapshot)
        if scene > 0 and rows > 0 and width > 0 and elements > 0:
            # one row of the scene is painted through ``elements / width`` of the
            # trainable surface, and a graded step keeps
            # ``ACTIVATION_PLANES_PER_ROW`` planes of every one of those rows
            # alive for ``ACTIVATION_PASSES`` passes -- forward and backward
            planes = max(1.0, float(ACTIVATION_PLANES_PER_ROW))
            passes = max(1, int(ACTIVATION_PASSES))
            live = planes * passes * float(rows) * (float(elements) / float(width))
            activations = live * BYTES_PER_ELEMENT / _BYTES_PER_MIB
        else:
            activations = ACTIVATION_FALLBACK_FRACTION * (weights + state)
        context = max(0.0, float(VRAM_CUDA_CONTEXT_MIB))
        core = weights + state + activations + context
        fragments = max(0.0, float(VRAM_FRAGMENT_MARGIN)) * core
        estimated = core + fragments
        asked = _finite_float(headroom_mib)
        headroom = VRAM_HEADROOM_MIB if asked is None else asked
        headroom = min(max(headroom, VRAM_HEADROOM_FLOOR_MIB), VRAM_HEADROOM_CEIL_MIB)
        return {
            "ok": True,
            "optimizer": optimizer or "adam",
            "state_multiplier": round(float(multiplier), 3),
            "element_size": int(BYTES_PER_ELEMENT),
            "trainable_elements": int(elements),
            "basis": basis,
            "weights_mib": round(weights, 3),
            "optimizer_state_mib": round(state, 3),
            "activations_mib": round(activations, 3),
            "cuda_context_mib": round(context, 3),
            "fragmentation_mib": round(fragments, 3),
            "estimated_vram_mib": round(estimated, 3),
            "headroom_mib": round(headroom, 3),
            "target_free_mib": round(estimated + headroom, 3),
        }
    except Exception:
        return {
            "ok": False,
            "optimizer": "adam",
            "state_multiplier": DEFAULT_OPTIMIZER_MULTIPLIER,
            "element_size": int(BYTES_PER_ELEMENT),
            "trainable_elements": 0,
            "basis": "unknown",
            "weights_mib": 0.0,
            "optimizer_state_mib": 0.0,
            "activations_mib": 0.0,
            "cuda_context_mib": 0.0,
            "fragmentation_mib": 0.0,
            "estimated_vram_mib": 0.0,
            "headroom_mib": float(VRAM_HEADROOM_MIB),
            "target_free_mib": float(VRAM_HEADROOM_MIB),
        }


# --------------------------------------------------------------------------- #
# 2. asking the running model for one python lesson
# --------------------------------------------------------------------------- #
#: The contract, verbatim.  Every clause is re-checked by the linter or the child,
#: so a model that ignores one fails loud instead of drawing badly.
RECIPE_CONTRACT = """\
Write ONE python file that distills the outside model's conditioning into the
vessel's own fork, with exactly these top-level names and no import side
effects:

  RECIPE_API_VERSION = 1

  def plan_partial_opt(snapshot):
      # Hyper-parameters for a PARTIAL optimisation over named fork surfaces only,
      # never a host expert. Keys you may set:
      #   learning_rate (float, 0 < lr <= 1, REQUIRED); max_grad_norm (float >= 0,
      #   0 disables); weight_decay (float >= 0); optimizer ("adam" or "adamw");
      #   schedule ("constant", "cosine" or "warmup_cosine"); warmup_steps (>= 0);
      #   keep_optimizer_across_chunks (bool); lr_scale (prefix -> positive float
      #   from snapshot.self_expert.trainable.groups, slot axis written "{}")

  def init_bridge_from_pair(bank, train_slots, tap, target_cond, target_pooled, snapshot):
      # OPTIONAL. bank is an nn.Module with trainable_parameters(); adjust it in
      # place so the first step starts aligned.
      # An empty dict is a complete and welcome answer -- if you do align a scale,
      # keep it under ten lines. Never scale or zero the whole parameter list: the
      # learned rows belong to the vessel, and an init that drops the RMS of every
      # weight under a tenth of what it was handed fails. So does one that leaves
      # the bridge's own answer louder than it arrived, or one that rewrites
      # weights in place outside torch.no_grad().

  def compute_distill_loss(pred_cond, target_cond, pred_pooled, target_pooled, extra):
      # REQUIRED. pred_* carry grad, target_* do not. Return a dict with:
      #   "loss"       a SCALAR torch.Tensor that still requires grad
      #   "cos_cond"   float in [-1, 1]
      #   "cos_pooled" float in [-1, 1]
      # A similarity that reaches "loss" as a python float (float(), .item(), or a
      # helper returning one) carries no gradient, and the grader refuses it.
      # extra carries "snapshot", "plan", "step", "history" plus, when the encoder
      # was ever asked, "baseline_cond" / "baseline_pooled": the teacher's answer
      # for an empty prompt, or None. Price what the prompt explains, not what
      # every prompt shares: pred - baseline against target - baseline, for cond
      # and pooled; with no baseline the plain terms are all. Derive every width
      # from the handed tensors, and charge each position and block by its own
      # floored energy. Where a sentence and nothing mean the same (anchor row,
      # padding) the difference is zero, so a per-position RMS may not divide nor
      # feed a log: it explodes and flips the gradient. Floor every such divisor
      # on a fraction of the GLOBAL RMS of target - baseline, or weight the
      # position by its energy; a fixture carrying one is graded.

  def diagnose_progress(history, snapshot):
      # history is {"step", "loss", "cos_cond", "cos_pooled", "grad_norm"} rows,
      # oldest first. Return a dict with "status" one of "ok", "stalled",
      # "oscillating", "diverged", "graduated", plus "action" and "reason".

Rules: python 3; import at most math, typing, torch, numpy, xmoe_rw helpers;
no open, exec, eval, compile, __import__, getattr, setattr, type, super, dunder
attributes, prints, files, sockets or subprocesses.

Size: the whole file must land between 80 and 140 lines. Write the four contract
functions and nothing else -- no docstrings, no long comments, no unused helpers.
"""

#: The lesson equivalent of the adapter truncation note.  On the real 8002 box
#: every 125B answer ran to 394-433 lines and stopped with
#: ``finish_reason: "length"``, four rounds in a row -- the natural reply to a
#: cut-off file is a longer one unless the repair says "shorter".
RECIPE_TRUNCATION_NOTE = (
    adapter_synth.TRUNCATION_NOTE
    + "; a distillation lesson is not an essay: finish it in at most 100 lines, "
    "so write the four contract functions as plainly and as briefly as you can"
)


#: The second question a lesson has to answer: does it still teach at step 0?
#:
#: A fresh bridge is zero-initialized, so the very first prediction really is
#: all zeros.  A root written ``pred.pow(2).mean().sqrt()`` -- the ``+ eps``
#: left outside, as the real box answered -- has an infinite slope exactly
#: there: the loss stays a perfectly finite number while every gradient coming
#: back is a NaN, so the referee refused all 40 steps of the pass
#: (``accepted = 0``) and the run ended stalled at cosine 0.0.  A probe built
#: from live bridge weights never sees that point, which is why the grader has
#: to ask about it directly.  Both the grading child and the cached re-grade
#: answer in these words: no model named, no constant quoted.
ZERO_PRED_GRAD_NOTE = (
    "compute_distill_loss produced non-finite gradients on zero-initialized "
    "predictions; place + eps inside sqrt() and norms"
)
#: and the other half of the same gate: a lesson that hands back nothing at all
#: at step 0 cannot start moving a fresh bridge either.
ZERO_PRED_SILENT_NOTE = (
    "compute_distill_loss handed back no gradient at all on zero-initialized "
    "predictions, so step 0 of a fresh bridge cannot move"
)


def build_recipe_messages(
    snapshot: Mapping[str, Any],
    *,
    prior_errors: Optional[Sequence[str]] = None,
    round_index: int = 0,
) -> List[Dict[str, str]]:
    """The chat request for one synthesis or repair round."""
    system = (
        "You write small, defensive python distillation recipes for neural "
        "bridges: LoRA, cross-attention, RMSNorm, cosine, Adam. You answer with "
        "one complete python file and nothing else -- 80 to 140 lines, paid for "
        "the maths, never for the length."
    )
    page = json.dumps(snapshot, sort_keys=True, separators=(",", ":"))
    blocks = [
        "Distillation snapshot (host statistics only, no VRAM was used):",
        page,
        "",
        RECIPE_CONTRACT,
        "",
        reading_guide.DISTILL_READING_GUIDE,
    ]
    notes = [str(item).strip() for item in list(prior_errors or []) if str(item).strip()]
    if notes:
        blocks += [
            "",
            f"The previous lesson (round {int(round_index)}) was refused. Fix exactly this:",
            "\n".join(f"- {_failure_tail(note, 700)}" for note in notes[:12]),
            "Return the whole corrected file again, in at most 140 lines.",
        ]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(blocks)},
    ]


def synthesize_recipe(
    snapshot: Mapping[str, Any],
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
    """One synthesis round: the snapshot in, candidate lesson out."""
    fn = llm_fn or adapter_synth.default_llm_fn(
        base_url, model, temperature=temperature, max_tokens=max_tokens, timeout=timeout
    )
    raw = fn(build_recipe_messages(snapshot, prior_errors=prior_errors, round_index=round_index))
    code = adapter_synth.extract_python_code(raw)
    if not code.strip():
        raise DistillSynthError("the model returned no python code")
    return code


# --------------------------------------------------------------------------- #
# 3a. the static gate, shared with the adapter loop
# --------------------------------------------------------------------------- #
# --------------------------------------------------------------------------- #
# 3a-bis. two shapes that silently kill a gradient
# --------------------------------------------------------------------------- #
#: Calls that fold two tensors into an agreement score.  Whatever arithmetic the
#: lesson wraps around one of these is the term the optimiser is supposed to steer.
_SIMILARITY_CALLS: Tuple[str, ...] = (
    "cosine_similarity",
    "cos",
    "dot",
    "vdot",
    "inner",
    "matmul",
    "mm",
    "bmm",
)
#: Reductions that can turn a product into a score.  A reduction over a *self*
#: product (``mean(x * x)``) is an energy and keeps its own gradient path, so only
#: a product of two different things counts as a similarity here.
_REDUCTION_CALLS: Tuple[str, ...] = ("sum", "mean", "prod", "norm", "vecdot")
#: How many complaints one lesson gets before the list is truncated.
_GRAPH_CUT_LIMIT = 3
#: The loss the optimiser actually differentiates, and the initialiser that is
#: allowed to touch weights.
_LOSS_HOOK = "compute_distill_loss"
_INIT_HOOK = "init_bridge_from_pair"


def _call_leaf(node: ast.AST) -> str:
    """The last name a call or attribute node names, or ``""`` for anything else."""
    if isinstance(node, ast.Attribute):
        return str(node.attr)
    if isinstance(node, ast.Name):
        return str(node.id)
    return ""


def _module_functions(tree: ast.AST) -> Dict[str, Any]:
    """The top-level functions of a lesson, by name."""
    return {
        str(node.name): node
        for node in getattr(tree, "body", [])
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _reduces_a_similarity(node: ast.AST) -> bool:
    """True when this subtree folds *two different things* into one number.

    ``sum(a * b)``, ``dot(a, b)``, ``cosine_similarity(a, b)`` -- that shape is how
    an agreement score is written, and it is exactly the term whose gradient a
    lesson keeps losing.  A self product such as ``mean(x * x)`` is an energy, so
    the two sides have to differ before this says anything.
    """
    for step in ast.walk(node):
        if not isinstance(step, ast.Call):
            continue
        leaf = _call_leaf(step.func)
        if leaf in _SIMILARITY_CALLS:
            return True
        if leaf not in _REDUCTION_CALLS:
            continue
        attached: List[ast.AST] = list(step.args)
        attached += [keyword.value for keyword in step.keywords]
        if isinstance(step.func, ast.Attribute):
            attached.append(step.func.value)
        for item in attached:
            if isinstance(item, ast.BinOp) and isinstance(item.op, ast.Mult):
                if ast.dump(item.left) != ast.dump(item.right):
                    return True
    return False


def _answers_in_float(fn: ast.AST) -> bool:
    """True when this helper hands its answer back as a python number.

    ``return float(...)`` and ``return <tensor>.item()`` both drop the tensor the
    maths was built on, so anything the caller adds to its loss afterwards is a
    python float standing outside the autograd graph: the term shows up in the
    telemetry and contributes nothing to the weights.
    """
    for node in ast.walk(fn):
        if not isinstance(node, ast.Return) or node.value is None:
            continue
        value = node.value
        if not isinstance(value, ast.Call):
            continue
        if _call_leaf(value.func) == "float":
            return True
        if isinstance(value.func, ast.Attribute) and value.func.attr == "item":
            return True
    return False


def _left_the_graph(
    node: ast.AST,
    shaped: frozenset,
    floated: frozenset,
) -> bool:
    """True when this expression is an agreement score that is no longer a tensor.

    Either a call to a helper that returns a float, or a ``float(...)`` / ``.item()``
    wrapper sitting around a similarity -- the two ways a lesson reads its own
    cosine out of the graph before adding it to the loss.
    """
    if not isinstance(node, ast.Call):
        return False
    leaf = _call_leaf(node.func)
    if leaf in floated:
        return True
    if leaf != "float" and not (
        isinstance(node.func, ast.Attribute) and node.func.attr == "item"
    ):
        return False
    for child in list(node.args) + [keyword.value for keyword in node.keywords]:
        if _similarity_inside(child, shaped):
            return True
    return False


def _similarity_inside(node: ast.AST, shaped: frozenset) -> bool:
    """True when this subtree computes an agreement score, by helper name or shape."""
    if _reduces_a_similarity(node):
        return True
    for step in ast.walk(node):
        if isinstance(step, ast.Call) and _call_leaf(step.func) in shaped:
            return True
    return False


def _dead_label(
    node: ast.AST,
    shaped: frozenset,
    floated: frozenset,
    dead: Mapping[str, int],
) -> str:
    """Name the operand of a BinOp that is not a tensor, or ``""`` when it is."""
    if isinstance(node, ast.Name):
        line = dead.get(str(node.id))
        if line:
            return f"{node.id}, which line {line} already read out as a python float"
        return ""
    if not isinstance(node, ast.Call):
        return ""
    leaf = _call_leaf(node.func)
    if leaf in floated:
        return f"{leaf}(), which hands back a python float"
    if _left_the_graph(node, shaped, floated):
        return f"{leaf or 'float'}(...), which reads a similarity out as a python float"
    return ""


def _gradient_cut_problems(tree: ast.AST) -> List[str]:
    """Refuse a lesson whose loss does arithmetic with an already-floated similarity.

    Both real lessons of the 22:13 box are built this way: one scores with
    ``_cosine`` returning ``float(sum(a * b) / denom)``, the other with ``_safe_cos``
    returning ``float(clamp(cos).mean().item())``, and each adds ``1.0 - cos_*`` to
    its loss.  The number in the log looked like a cosine, the optimiser never saw
    one, and the walk that followed sat at ``cos_pooled = -0.094`` while the mean
    squared error alone dragged it around.
    """
    functions = _module_functions(tree)
    loss = functions.get(_LOSS_HOOK)
    if loss is None:
        return []
    shaped = frozenset(
        name for name, fn in functions.items() if _reduces_a_similarity(fn)
    )
    floated = frozenset(
        name for name in shaped if _answers_in_float(functions[name])
    )
    dead: Dict[str, int] = {}
    for node in ast.walk(loss):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        if _left_the_graph(node.value, shaped, floated):
            dead[str(target.id)] = int(node.lineno)
    problems: List[str] = []
    for node in ast.walk(loss):
        if not isinstance(node, ast.BinOp):
            continue
        for side in (node.left, node.right):
            label = _dead_label(side, shaped, floated, dead)
            if not label:
                continue
            problems.append(
                f"line {node.lineno}: the loss does arithmetic with {label}, so that term "
                "carries no gradient at all.  Keep the similarity itself as a tensor inside "
                "the loss and let .item() appear only in the telemetry numbers the returned "
                "dict reports."
            )
            if len(problems) >= _GRAPH_CUT_LIMIT:
                return problems
    return problems


def _no_grad_shelter(fn: ast.AST) -> frozenset:
    """The lines of a helper that sit inside a ``no_grad()`` / ``inference_mode()`` block."""
    shelter: set = set()
    for node in ast.walk(fn):
        if not isinstance(node, ast.With):
            continue
        guarded = any(
            isinstance(item.context_expr, ast.Call)
            and _call_leaf(item.context_expr.func) in ("no_grad", "inference_mode")
            for item in node.items
        )
        if not guarded or not node.body:
            continue
        for child in node.body:
            for step in ast.walk(child):
                first = getattr(step, "lineno", None)
                last = getattr(step, "end_lineno", None) or first
                if first:
                    shelter.update(range(int(first), int(last) + 1))
    return frozenset(shelter)


def _unguarded_inplace_problems(tree: ast.AST) -> List[str]:
    """Refuse an initialiser that rewrites weights where autograd is still watching.

    The second real lesson of the 22:13 box multiplies every matrix parameter with
    a bare ``p.mul_(scale)``.  An in-place write is recorded as a version bump, so
    on a resumed or matured fork -- where those tensors may already carry a history
    -- the rewrite is either refused mid-run or quietly folded into the next
    backward pass, and neither is what an *initialiser* means to do.
    """
    init = _module_functions(tree).get(_INIT_HOOK)
    if init is None:
        return []
    shelter = _no_grad_shelter(init)
    problems: List[str] = []
    for node in ast.walk(init):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        name = str(node.func.attr)
        if not name.endswith("_") or name.startswith("__"):
            continue
        receiver = node.func.value
        if isinstance(receiver, ast.Attribute) and receiver.attr == "data":
            continue
        if int(node.lineno) in shelter:
            continue
        problems.append(
            f"line {node.lineno}: {name}() rewrites tensors in place with no "
            "torch.no_grad() around it.  Wrap the in-place pass in torch.no_grad() (or "
            "write through .data) so re-initialising a bridge cannot bump the version of "
            "weights a running optimiser still owns."
        )
        if len(problems) >= _GRAPH_CUT_LIMIT:
            break
    return problems


def lint_recipe(source: str) -> dict[str, Any]:
    """Refuse an unsafe or non-conforming lesson *before* executing it.

    The rules are :mod:`xmoe_rw.adapter_synth`'s, because the danger is the same:
    a lesson that wants ``os`` or ``open`` is not a lesson.  Only the dialect
    differs -- the version constant is ``RECIPE_API_VERSION`` and the required
    hooks are the four planning ones.  Two more rules are checked here because
    they are maths rules, not safety rules: a similarity term that has already been
    read out as a python float carries no gradient (:func:`_gradient_cut_problems`),
    and an initialiser that writes tensors in place outside ``torch.no_grad()`` puts
    a version bump on weights the optimiser may still own
    (:func:`_unguarded_inplace_problems`).
    """
    verdict = adapter_synth.lint_source(
        source,
        version_const="RECIPE_API_VERSION",
        required_hooks=REQUIRED_RECIPE_HOOKS,
        optional_hooks=OPTIONAL_RECIPE_HOOKS,
        filename=RECIPE_FILE,
        kind="distill recipe",
    )
    try:
        tree = ast.parse(source, filename=RECIPE_FILE)
    except SyntaxError:
        return verdict
    problems = _gradient_cut_problems(tree) + _unguarded_inplace_problems(tree)
    if not problems:
        return verdict
    merged = dict(verdict)
    merged["errors"] = list(verdict.get("errors") or []) + problems
    merged["ok"] = False
    return merged


# --------------------------------------------------------------------------- #
# 3b. the dynamic gate: teach a tiny scene in a child interpreter
# --------------------------------------------------------------------------- #
def _clamped(value: Any, low: int, high: int, fallback: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return int(fallback)
    return number if low <= number <= high else int(fallback)


def _probe_rms(row: Any, fallback: float) -> float:
    """The amplitude this lesson will really meet, or the safe default.

    Grading a loss at RMS 4 and then running it against SDXL conditioning at
    RMS ~25 is how an absolute-MSE lesson survives the child and then pins
    ``cos_cond`` at +0.55 on the real card, so the measured teacher amplitude
    is used whenever the snapshot carries a sane one.
    """
    measured = _finite_float(dict(row or {}).get("rms"))
    if measured is None or measured < PROBE_RMS_FLOOR or measured > PROBE_RMS_CEIL:
        return float(fallback)
    return measured


def probe_inputs(
    snapshot: Optional[Mapping[str, Any]] = None,
    *,
    seed: int = PROBE_SEED,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    """A shrunken but *learnable* scene, built the same way on both sides.

    The target is a fixed attention-plus-projection map of the tap, so the lesson
    is graded on a target that a bridge of this exact shape can actually reach --
    an unreachable target would blame the recipe for the fixture.  The amplitude
    keeps the real SDXL band (``PROBE_COND_RMS``), because a recipe that leans on
    an absolute MSE must be graded against an amplitude that punishes it.

    Every dimension comes from the snapshot when the snapshot has one, clamped to
    a size a timeout can survive, so a lesson written for a 2560-wide tap is
    still exercised on a 77-token SDXL conditioning row.
    """
    page = dict(snapshot or {})
    self_row = dict(page.get("self_expert") or {})
    target = dict(page.get("target_model") or {})
    h_pre = dict(self_row.get("h_pre") or {})
    cond_shape = [int(n) for n in (dict(target.get("cond") or {}).get("shape") or [])]
    pooled_shape = [int(n) for n in (dict(target.get("pooled") or {}).get("shape") or [])]

    tokens = _clamped(
        h_pre.get("tokens") if len(list(h_pre.get("shape") or [])) > 2 else None,
        4,
        32,
        PROBE_TOKENS,
    )
    dim = _clamped(self_row.get("anchor_dim"), 8, 64, PROBE_DIM)
    rank = _clamped(self_row.get("rank"), 1, 16, PROBE_RANK)
    latents = _clamped(
        cond_shape[1] if len(cond_shape) > 2 else None, 4, 16, PROBE_LATENTS
    )
    ctx = _clamped(cond_shape[-1] if cond_shape else None, 16, 64, PROBE_CTX)
    pooled_dim = _clamped(pooled_shape[-1] if pooled_shape else None, 8, 32, PROBE_POOLED)

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    tap = torch.randn(1, tokens, dim, generator=generator)
    # 125B taps are not unit-normal either; scale the probe by the measured RMS
    # when the snapshot carries one so the lesson sees a like-for-like input
    measured = _finite_float(h_pre.get("rms"))
    if measured is not None and 0.05 <= measured <= 20.0:
        current = float(tap.pow(2).mean().sqrt().item()) or 1.0
        tap = tap * (measured / current)

    queries = torch.randn(latents, dim, generator=generator)
    scores = torch.softmax(queries @ tap[0].transpose(0, 1) / math.sqrt(float(dim)), dim=-1)
    ctx_rows = scores @ tap[0]
    projector = torch.randn(ctx, dim, generator=generator)
    target_cond = ctx_rows @ projector.transpose(0, 1)
    head = torch.randn(pooled_dim, dim, generator=generator)
    target_pooled = (tap[0].mean(dim=0, keepdim=True)) @ head.transpose(0, 1)

    def rescale(tensor: torch.Tensor, rms: float) -> torch.Tensor:
        now = float(tensor.pow(2).mean().sqrt().item()) or 1.0
        return tensor * (float(rms) / now)

    target_cond = rescale(target_cond, _probe_rms(target.get("cond"), PROBE_COND_RMS)).unsqueeze(0)
    target_pooled = rescale(target_pooled, _probe_rms(target.get("pooled"), PROBE_POOLED_RMS))
    dims = {
        "tokens": int(tokens),
        "dim": int(dim),
        "rank": int(rank),
        "latents": int(latents),
        "ctx": int(ctx),
        "pooled": int(pooled_dim),
    }
    return tap, target_cond, target_pooled, dims


def delta_probe_inputs(
    target_cond: torch.Tensor, target_pooled: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """An empty-condition row whose difference from the target has a dead position.

    The grader's own scene has a live signal in every position, so a lesson that
    prices each position by its own amplitude can pass it and then blow up on the
    real card, where the anchor row of a CLIP row says nothing about the sentence.
    Here the baseline shares one row exactly with the target -- subtract them and
    the difference is zero, bit for bit -- while every other position keeps its
    spread.  The pooled side has a single row, so it gets the constant that keeps
    its difference alive instead of a second dead one.

    Everything is derived from the handed tensors: no width, no amplitude and no
    position index is written down, so the fixture follows a 77-wide CLIP row and
    a 2560-wide one with equal rights.
    """
    frames = []
    for tensor in (target_cond, target_pooled):
        rows = tensor.detach().to(torch.float32)
        dim = int(rows.dim())
        if dim >= 3:
            axis = dim - 2
            base = rows.mean(dim=axis, keepdim=True).expand_as(rows).clone()
            anchor = [slice(None)] * dim
            anchor[axis] = 0
            base[tuple(anchor)] = rows[tuple(anchor)]
        elif dim == 2:
            base = rows.mean(dim=-1, keepdim=True).expand_as(rows).clone()
        else:
            base = torch.zeros_like(rows)
        frames.append(base.to(tensor.dtype))
    return frames[0], frames[1]


def _probe_dims(
    tensors: Sequence[torch.Tensor], base: Mapping[str, int]
) -> dict[str, int]:
    """The sizes the child must build, read off the tensors it will really see.

    A lesson graded on a shape it will never meet is theatre; but a child asked
    to train the full 148x2560 tap plus 77x2048 conditioning would burn its
    timeout on memory traffic, so an oversized probe is refused with the fix
    spelled out instead of silently reshaped.
    """
    tap, cond, pooled = tensors
    elements = int(tap.numel()) + int(cond.numel()) + int(pooled.numel())
    if elements > PROBE_MAX_ELEMENTS:
        raise DistillSynthError(
            f"the probe is too large for the grading child ({elements} elements,"
            f" limit {PROBE_MAX_ELEMENTS}); pass no probe and let the snapshot"
            " shrink it"
        )
    row = dict(base)
    if int(tap.dim()) >= 2:
        row["dim"] = int(tap.shape[-1])
        row["tokens"] = int(tap.shape[-2])
    if int(cond.dim()) >= 2:
        row["latents"] = int(cond.shape[-2])
        row["ctx"] = int(cond.shape[-1])
    if int(pooled.dim()) >= 1:
        row["pooled"] = int(pooled.shape[-1])
    return row


def _tensor_row(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": [int(n) for n in tensor.shape],
        "data": [float(value) for value in tensor.detach().reshape(-1).tolist()],
    }


_RECIPE_HARNESS = r'''
import io
import json
import math
import sys
import contextlib
import traceback

recipe_path = sys.argv[1]
spec_path = sys.argv[2]
with open(spec_path, "rb") as handle:
    spec = json.loads(handle.read().decode("utf-8"))

checks = []
notes = io.StringIO()


def check(name, ok, detail=""):
    checks.append({"name": str(name), "ok": bool(ok), "detail": brief(detail, 500)})


emitted = []


def brief(text, limit=500):
    """Keep the *end* of a failure, because that is where the error signs itself.

    A traceback cut from the front leaves a repair prompt holding nothing but the
    ``Traceback (most recent call last):`` header -- which is what the real box
    handed back to the vessel after a lesson raised.  The last lines carry
    ``ErrorType: message``, and the frame above them points at the offending line
    of the generated page, so those are what a reader needs.
    """
    text = str(text)
    if "Traceback (most recent call last)" not in text:
        return text[: int(limit)]
    lines = [line for line in text.splitlines() if line.strip()]
    tail = lines[-4:]
    page = [line for line in lines if "distill_recipe.py" in line]
    if page and not any("distill_recipe.py" in line for line in tail):
        tail = [page[-1]] + tail
    head = "Traceback (most recent call last): (frames trimmed)"
    body = "\n".join(tail)
    room = max(0, int(limit) - len(head) - 1)
    if len(body) > room:
        body = body[-room:] if room else ""
    return head + (("\n" + body) if body else "")


def emit():
    """One verdict on stdout, however far this script got."""
    if emitted:
        return
    emitted.append(True)
    sys.stdout.write(json.dumps({
        "ok": all(bool(row["ok"]) for row in checks) and bool(checks),
        "checks": checks,
        "history": list(globals().get("history") or []),
        "plan": dict(globals().get("plan") or {}),
        "init_stats": dict(globals().get("init_stats") or {}),
        "recipe_stdout": notes.getvalue()[:400],
    }, sort_keys=True))


def crash(kind, value, tb):
    """The grader itself broke: answer as a grader, never as a bare rc=1."""
    check("harness", False, "".join(traceback.format_exception(kind, value, tb)))
    emit()


sys.excepthook = crash


def call(fn, *args, **kwargs):
    with contextlib.redirect_stdout(notes):
        return fn(*args, **kwargs)


def read_tensor(row):
    tensor = torch.tensor([float(v) for v in list(row["data"])], dtype=torch.float32)
    return tensor.reshape(list(row["shape"]))


try:
    import torch
except Exception:
    check("torch", False, traceback.format_exc())
    torch = None


class Adapter(torch.nn.Module):
    """The RW surface: h + alpha * up(down(h)), alpha open so step one moves."""

    def __init__(self, dim, rank):
        super().__init__()
        self.down = torch.nn.Linear(dim, rank, bias=False)
        self.up = torch.nn.Linear(rank, dim, bias=False)
        self.alpha = torch.nn.Parameter(torch.tensor(0.25))

    def forward(self, hidden):
        return hidden + self.alpha.to(hidden.dtype) * self.up(self.down(hidden))


class ProbeBank(torch.nn.Module):
    """The three surfaces a lesson may rewrite, shrunk to timeout size.

    ``anchor_rw`` is the vessel-side LoRA, ``latent_queries`` plus ``projection``
    is the Perceiver that resamples a variable tap into 77 conditioning rows,
    ``pooled_head`` is the ADM row.  A lesson cannot train anything else, so a
    plan that names a surface outside this list is simply ineffective.
    """

    def __init__(self, dim, rank, slots, latents, ctx):
        super().__init__()
        self.dim = int(dim)
        self.anchor_rw = torch.nn.ModuleList([Adapter(dim, rank) for _ in range(int(slots))])
        self.latent_queries = torch.nn.Parameter(
            torch.randn(int(latents), int(dim)) * 0.1
        )
        self.projection = torch.nn.Linear(int(dim), int(ctx), bias=False)
        self.pooled_head = torch.nn.Linear(int(dim), int(spec["probe"]["pooled"]), bias=False)

    def trainable_parameters(self, slots=None):
        params = []
        for adapter in self.anchor_rw:
            params.extend(adapter.parameters())
        params.append(self.latent_queries)
        params.extend(self.projection.parameters())
        params.extend(self.pooled_head.parameters())
        return params

    def forward(self, tap, slots=None):
        hidden = self.anchor_rw[0](tap)
        scores = torch.softmax(
            self.latent_queries.unsqueeze(0) @ hidden.transpose(1, 2)
            / math.sqrt(float(self.dim)),
            dim=-1,
        )
        ctx_rows = scores @ hidden
        return self.projection(ctx_rows), self.pooled_head(hidden.mean(dim=1))


def finite_number(value):
    try:
        number = float(value)
    except Exception:
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def global_rms(params):
    """One RMS across every weight, so an "init" cannot hide a reset inside it."""
    total = 0.0
    count = 0
    for value in params:
        flat = value.detach().reshape(-1).to(torch.float32)
        total += float((flat * flat).sum().item())
        count += int(flat.numel())
    if count <= 0:
        return None
    return math.sqrt(total / float(count))


def delta_frames(pred, baseline, target):
    """``pred - baseline`` and ``target - baseline``, both detached and widened.

    A cosine over a conditioning row is dominated by whatever a sentence and an
    empty string already share -- the anchor row, the constant bias a real
    encoder carries.  Subtracting that shared answer on both sides is the only
    way to see what a prompt *added*, which is the number this grader follows.
    """
    frames = []
    for leaf in (pred, target):
        piece = leaf.detach()
        if baseline is not None:
            piece = piece - baseline
        frames.append(piece.reshape(-1).to(torch.float32))
    return frames[0], frames[1]


def cosine_of(left, right):
    """Cosine of two flat frames; ``None`` when either of them has no direction."""
    if left is None or right is None or int(left.numel()) != int(right.numel()):
        return None
    left_norm = float(left.norm().item())
    right_norm = float(right.norm().item())
    if not left_norm > 0.0 or not right_norm > 0.0:
        return None
    number = float((left @ right).item()) / (left_norm * right_norm)
    if number != number:
        return None
    return number


def scene_answer(bank, tap, target_cond, target_pooled, snapshot, plan):
    """What the bridge answers at this moment: output RMS and the first loss.

    Weights are the wrong thing to grade an init on.  A body with a LayerNorm and
    two stacked linear maps can multiply its answer by orders of magnitude while
    its weight RMS moves by a tame factor, and that is exactly how the 22:13 box
    shipped a 4x init that arrived at ``loss=1.58e10``.  The answer is measured
    here so the gate can read it in the units the walk will actually train in.
    """
    try:
        pred_cond, pred_pooled = bank.forward(tap)
        joined = torch.cat([
            pred_cond.reshape(-1).to(torch.float32),
            pred_pooled.reshape(-1).to(torch.float32),
        ])
        if int(joined.numel()) == 0:
            return None, None
        out_rms = float(joined.pow(2).mean().sqrt().item())
        row = call(ns["compute_distill_loss"], pred_cond, target_cond, pred_pooled,
                   target_pooled,
                   {"snapshot": snapshot, "plan": plan, "step": 0, "history": [],
                    "baseline_cond": None, "baseline_pooled": None})
        loss = finite_number(row.get("loss")) if isinstance(row, dict) else None
        return out_rms, loss
    except Exception:
        return None, None


def tensor_rms(value):
    """One parameter tensor's own RMS, so "how many surfaces moved" is countable."""
    try:
        flat = value.detach().reshape(-1).to(torch.float32)
    except Exception:
        return None
    if int(flat.numel()) == 0:
        return None
    return math.sqrt(float((flat * flat).mean().item()))


def moved_surfaces(before_rows, after_rows):
    """How many separate parameter tensors an init actually rewrote.

    A per-parameter clamp reads like a tame act -- the 11:41 lesson capped each
    factor at 1.5 -- but through a stack of layers the factors multiply, and the
    clamp never once asked what the forward answer did.  Counting the surfaces is
    what lets the grader hold a many-layer init to a many-layer standard.
    """
    moved = 0
    for left, right in zip(list(before_rows or []), list(after_rows or [])):
        if left is None or right is None:
            continue
        if left <= 0.0:
            if right > 0.0:
                moved += 1
            continue
        if right <= 0.0 or abs(math.log(float(right) / float(left))) > 1.0e-6:
            moved += 1
    return moved


def answer_amplification(before, after):
    """(answer gain, first-loss gain) across an init; either one may be ``None``."""
    if before is None or after is None:
        return None, None
    pre_rms, pre_loss = before
    post_rms, post_loss = after
    gain_rms = None
    if pre_rms and post_rms is not None:
        gain_rms = float(post_rms) / float(pre_rms)
    gain_loss = None
    if pre_loss is not None and pre_loss > 0.0 and post_loss is not None:
        gain_loss = float(post_loss) / float(pre_loss)
    return gain_rms, gain_loss


def inflation_problems(bank, tap, target_cond, target_pooled, snapshot, plan, tag):
    """Would this lesson score better simply by shouting?

    The probe is one line: forward, note the loss, forward again with the answer
    multiplied by a gain, note that loss.  A lesson whose error is measured
    against the *teacher's* scale, or by a cosine, cannot gain anything from
    volume forever -- the cosine is scale invariant, and a target-side divisor
    only walks further away as the answer gets louder, so far out it explodes.  A
    lesson that divides by its own ``pc_rms`` instead plateaus: the numerator
    stops mattering once the norm has run away from the teacher, and the term
    settles on whatever a self-normalised error is worth (1.0 per head).  That is
    the shape being asked for -- the loss falling at EVERY gain, the way out as
    well as the way in -- because an answer simply quieter than its teacher also
    improves at a mild gain and pays for it at a far one, and a sandbox that
    judged one gain would sentence that lesson for arithmetic it never did.  The
    11:41 walk is the plateau: eight steps that spent ``loss`` 0.147633 on a
    bridge the closed form had already parked there, running the norm up because
    the norm was the only thing its denominator was scoring.
    """
    maker = ns.get("compute_distill_loss") if ns is not None else None
    if maker is None:
        return [], ""
    gains = [finite_number(value) for value in list(spec.get("inflation_gains") or [])]
    tolerance = finite_number(spec.get("max_inflation_loss_drop"))
    if tolerance is None or tolerance < 0.0:
        tolerance = 0.0
    extra = {"snapshot": snapshot, "plan": plan, "step": 0, "history": [],
             "baseline_cond": None, "baseline_pooled": None}
    try:
        pred_cond, pred_pooled = bank.forward(tap)
    except Exception:
        return [], ""
    if not isinstance(pred_cond, torch.Tensor) or not isinstance(pred_pooled, torch.Tensor):
        return [], ""
    loud = 0.0
    for leaf in (pred_cond, pred_pooled):
        loud += float(leaf.detach().abs().sum().item())
    if not loud > 0.0:
        # Nothing is on the answer yet, so every divisor in the lesson is reading
        # its own epsilon: an inflation reading here would grade the fixture.
        return [], ""
    try:
        row = call(maker, pred_cond, target_cond, pred_pooled, target_pooled, extra)
        base = finite_number(row.get("loss")) if isinstance(row, dict) else None
    except Exception:
        return [], ""
    if base is None or base <= 0.0:
        return [], ""
    problems = []
    reads = []
    measured = []
    for gain in gains:
        if gain is None or gain <= 1.0:
            continue
        try:
            row = call(maker, pred_cond * gain, target_cond, pred_pooled * gain,
                       target_pooled, extra)
            scored = finite_number(row.get("loss")) if isinstance(row, dict) else None
        except Exception as error:
            reads.append("x" + repr(round(gain, 1)) + " -> the lesson refused a scaled"
                         " answer: " + str(error)[:160])
            continue
        if scored is None:
            reads.append("x" + repr(round(gain, 1)) + " -> no finite loss came back")
            continue
        measured.append((float(gain), float(scored)))
        reads.append("x" + repr(round(gain, 1)) + " -> loss " + repr(round(scored, 6)))
    #: every gain, the nearest and the farthest, has to pay for its volume before
    #  the lesson is clean; one plateauing run is the denominator reading itself
    if measured and all(
        scored < base * (1.0 - tolerance) for _, scored in measured
    ):
        far_gain, far_loss = measured[-1]
        problems.append(
            tag + ": the loss fell at every gain it was offered -- "
            + repr(round(base, 6)) + " at the answer it has, then "
            + "; ".join(
                "x" + repr(round(gain, 1)) + " -> " + repr(round(scored, 6))
                for gain, scored in measured
            )
            + ", so a bridge that only shouts louder keeps being rewarded, and even"
              " at x" + repr(round(far_gain, 1)) + " (loss " + repr(round(far_loss, 6))
            + ", where an error measured against the teacher's own scale would have"
              " blown up) it never turned back. An inflated norm quietly cancels a"
              " denominator built from the prediction (pc_rms); divide by the"
              " target's own scale, or use a cosine")
    return problems, ("[" + tag + "] base loss " + repr(round(base, 6)) + " gains="
                      + repr(gains) + " tol " + repr(tolerance) + " | " + "; ".join(reads))


def amplification_problems(before, after, spec, limits=None):
    """How much louder the bridge got across an init, in its own units."""
    if before is None or after is None:
        return []
    pre_rms, pre_loss = before
    post_rms, post_loss = after
    problems = []
    limit_rms = finite_number(spec.get("max_init_rms_gain")) or 0.0
    limit_loss = finite_number(spec.get("max_init_loss_gain")) or 0.0
    tightened = ""
    if limits is not None:
        hard_rms = finite_number(limits[0]) or 0.0
        hard_loss = finite_number(limits[1]) or 0.0
        if hard_rms > 0.0:
            limit_rms = hard_rms if limit_rms <= 0.0 else min(limit_rms, hard_rms)
        if hard_loss > 0.0:
            limit_loss = hard_loss if limit_loss <= 0.0 else min(limit_loss, hard_loss)
        #: the repair round reads the diagnosis, not the source, so the message has
        #  to say which bar moved and what the looser one still allows: a lesson
        #  that retunes one projection keeps its headroom, only the many-layer one
        #  is being held down.
        tightened = (
            " (a many-layer init holds to the tighter bar; retuning one surface"
            " alone may still reach "
            + format(finite_number(spec.get("max_init_rms_gain")) or 0.0, ".6g")
            + " on the answer and "
            + format(finite_number(spec.get("max_init_loss_gain")) or 0.0, ".6g")
            + " on the first loss)"
        )
    if limit_rms > 0.0 and pre_rms and post_rms is not None:
        gain = float(post_rms) / float(pre_rms)
        if gain > limit_rms:
            problems.append(
                "the bridge's own answer grew " + repr(round(gain, 2)) + "x across it ("
                + repr(round(pre_rms, 6)) + " -> " + repr(round(post_rms, 6)) + " output RMS),"
                + " over the limit of " + repr(limit_rms) + tightened + "; an alignment may"
                " retune one surface, it may not re-amplify the whole bridge")
    if limit_loss > 0.0 and pre_loss is not None and pre_loss > 0.0 and post_loss is not None:
        gain = float(post_loss) / float(pre_loss)
        if gain > limit_loss:
            problems.append(
                "the first loss grew " + repr(round(gain, 1)) + "x across it ("
                + repr(round(pre_loss, 6)) + " -> " + repr(round(post_loss, 6)) + "), over the"
                + " limit of " + repr(limit_loss) + tightened + "; an init that lands the"
                " scene in a different room spends the walk un-winding itself")
    return problems


ns = None
try:
    with open(recipe_path, "rb") as handle:
        source = handle.read().decode("utf-8")
    ns = {"__name__": "xmoe_generated_recipe", "__file__": recipe_path}
    exec(compile(source, recipe_path, "exec"), ns)
except Exception:
    check("load", False, traceback.format_exc())
    ns = None

history = []
plan = {}
init_stats = {}
#: "shouting must not pay" is graded twice -- straight after an init, and again
#: on the weights the probe walk ended on -- and both readings feed one check.
inflation = []
inflation_reads = []

if ns is not None and torch is not None:
    check("api_version", ns.get("RECIPE_API_VERSION") == spec["api_version"],
          "found " + repr(ns.get("RECIPE_API_VERSION")))
    missing = [name for name in spec["required"] if not callable(ns.get(name))]
    check("required_hooks", not missing, "missing " + ", ".join(missing))

    tap = read_tensor(spec["probe"]["tap"])
    target_cond = read_tensor(spec["probe"]["target_cond"])
    target_pooled = read_tensor(spec["probe"]["target_pooled"])
    snapshot = spec["snapshot"]

    if not missing:
        try:
            plan = call(ns["plan_partial_opt"], snapshot)
        except Exception:
            check("plan_partial_opt", False, traceback.format_exc())
            plan = None
        if plan is None or not isinstance(plan, dict):
            check("plan_type", False, "returned " + repr(type(plan).__name__))
            plan = {}
        else:
            problems = []
            rate = finite_number(plan.get("learning_rate"))
            if rate is None:
                problems.append("learning_rate must be a real number")
            elif not (spec["min_lr"] < rate <= spec["max_lr"]):
                problems.append("learning_rate " + repr(rate) + " is outside ("
                                + repr(spec["min_lr"]) + ", " + repr(spec["max_lr"]) + "]")
            for name in ("max_grad_norm", "weight_decay"):
                if name in plan:
                    number = finite_number(plan[name])
                    if number is None or number < 0.0:
                        problems.append(name + " must be a real number >= 0, got "
                                        + repr(plan[name]))
            if "optimizer" in plan and str(plan["optimizer"]).strip().lower() not in ("adam", "adamw"):
                problems.append("optimizer must be adam or adamw, got " + repr(plan["optimizer"]))
            if "schedule" in plan and str(plan["schedule"]).strip().lower() not in (
                    "constant", "cosine", "warmup_cosine"):
                problems.append("schedule must be constant, cosine or warmup_cosine")
            if "lr_scale" in plan:
                scales = plan["lr_scale"]
                if not isinstance(scales, dict):
                    problems.append("lr_scale must be a dict of prefix -> positive float")
                else:
                    for prefix, gain in scales.items():
                        number = finite_number(gain)
                        if number is None or number <= 0.0:
                            problems.append("lr_scale[" + repr(prefix) + "] must be > 0")
            check("plan_partial_opt", not problems, "; ".join(problems))
            if not problems:
                plan["learning_rate"] = float(rate)

        bank = ProbeBank(spec["probe"]["dim"], spec["probe"]["rank"], spec["probe"]["slots"],
                         spec["probe"]["latents"], spec["probe"]["ctx"])
        before_rms = global_rms(list(bank.parameters()))
        before_rows = [tensor_rms(value) for value in bank.parameters()]
        pre_scene = scene_answer(bank, tap, target_cond, target_pooled, snapshot, plan)

        if callable(ns.get("init_bridge_from_pair")):
            try:
                init_out = call(ns["init_bridge_from_pair"], bank, list(range(spec["probe"]["slots"])),
                                tap, target_cond, target_pooled, snapshot)
            except Exception:
                check("init_bridge_from_pair", False, traceback.format_exc())
                init_out = None
            else:
                if not (init_out is None or isinstance(init_out, dict)):
                    check("init_bridge_from_pair", False,
                          "returned " + repr(type(init_out).__name__) + ", expected dict or None")
                else:
                    init_stats = dict(init_out or {})
                    broken = [str(index) for index, value in enumerate(bank.parameters())
                              if not bool(torch.isfinite(value).all())]
                    check("init_bridge_from_pair", not broken,
                          "it left a non-finite parameter at index " + ", ".join(broken[:6]))
                    after_rms = global_rms(list(bank.parameters()))
                    after_rows = [tensor_rms(value) for value in bank.parameters()]
                    post_scene = scene_answer(bank, tap, target_cond, target_pooled,
                                              snapshot, plan)
                    # a leaf written in-place outside no_grad arrives off its own
                    # gradient history, which is the other half of a fake alignment
                    welded = [str(index) for index, leaf in enumerate(bank.parameters())
                              if leaf.grad_fn is not None or not bool(leaf.is_leaf)]
                    ratio = float(spec.get("min_init_rms_ratio") or 0.0)
                    problems = []
                    surfaces = moved_surfaces(before_rows, after_rows)
                    limits = None
                    if surfaces > 1:
                        limits = (spec.get("max_init_rms_gain_multi"),
                                  spec.get("max_init_loss_gain_multi"))
                    if not (after_rms is not None and before_rms is not None
                            and after_rms >= before_rms * ratio):
                        problems.append(
                            "init_bridge_from_pair left the RMS of every weight at "
                            + (repr(round(after_rms, 6)) if after_rms is not None else "None")
                            + ", down from "
                            + (repr(round(before_rms, 6)) if before_rms is not None else "None")
                            + "; scaling the whole list of parameters is not an alignment, it"
                            " is a reset wearing an init's name -- LayerNorm and the rows the"
                            " vessel already learned belong to the vessel")
                    problems.extend(
                        amplification_problems(pre_scene, post_scene, spec, limits))
                    loud, read = inflation_problems(
                        bank, tap, target_cond, target_pooled, snapshot, plan,
                        "after init_bridge_from_pair")
                    inflation.extend(loud)
                    if read:
                        inflation_reads.append(read)
                    if welded:
                        problems.append(
                            "it rewrote parameter index " + ", ".join(welded[:6])
                            + " in-place outside torch.no_grad(), which takes those weights off"
                            " the gradient history the vessel built; do the write inside a"
                            " with torch.no_grad(): block")
                    gain_rms, gain_loss = answer_amplification(pre_scene, post_scene)
                    check("init_bridge_scale", not problems,
                          (" ".join(problems) if problems else
                           "measured: " + repr(int(surfaces)) + " parameter surfaces moved, "
                           "the answer grew "
                           + (repr(round(gain_rms, 4)) if gain_rms is not None else "unmeasured")
                           + "x, the first loss grew "
                           + (repr(round(gain_loss, 4)) if gain_loss is not None
                              else "unmeasured") + "x"))

        extra = {"snapshot": snapshot, "plan": plan, "step": 0, "history": [],
                 "baseline_cond": None, "baseline_pooled": None}
        first = None
        value = None
        try:
            pred_cond, pred_pooled = bank.forward(tap)
            first = call(ns["compute_distill_loss"], pred_cond, target_cond,
                         pred_pooled, target_pooled, extra)
        except Exception:
            check("compute_distill_loss", False, traceback.format_exc())
            first = None
        if first is None or not isinstance(first, dict):
            check("loss_type", False, "returned " + repr(type(first).__name__))
        else:
            loss = first.get("loss")
            good = isinstance(loss, torch.Tensor) and loss.dim() == 0
            check("loss_scalar", good, "loss must be a scalar tensor, got "
                  + (str(tuple(loss.shape)) if isinstance(loss, torch.Tensor)
                     else repr(type(loss).__name__)))
            if good:
                check("loss_requires_grad", bool(loss.requires_grad),
                      "loss was detached from the bridge, so nothing can train")
                value = finite_number(loss.detach().item())
                check("loss_finite", value is not None, "loss is " + repr(loss.detach()))
                if value is not None:
                    check("loss_amplitude", abs(value) < 1.0e7,
                          "loss " + repr(value) + " is off scale, an absolute MSE is the "
                          "usual cause")
            else:
                value = None
            for name in ("cos_cond", "cos_pooled"):
                number = finite_number(first.get(name))
                check(name, number is not None and -1.0 <= number <= 1.0,
                      repr(first.get(name)) + " must be a float in [-1, 1]")

            if good and bool(loss.requires_grad) and value is not None:
                for handle in bank.parameters():
                    handle.grad = None
                try:
                    call(loss.backward)
                except Exception:
                    check("backward", False, traceback.format_exc())
                else:
                    silent = []
                    dirty = []
                    for index, handle in enumerate(bank.parameters()):
                        if handle.grad is None:
                            silent.append(str(index))
                            continue
                        if not bool(torch.isfinite(handle.grad).all()):
                            dirty.append(str(index))
                    check("backward_grads", not dirty,
                          "a NaN or infinity gradient reached parameter index "
                          + ", ".join(dirty[:6]))
                    total = 0.0
                    for handle in bank.parameters():
                        if handle.grad is not None:
                            total += float(handle.grad.detach().norm().item())
                    check("backward_moves", total > 0.0,
                          "every gradient is exactly zero (" + str(len(silent))
                          + " parameters got none)")

            # A fresh bridge is zero-initialized, and a root written
            # ``pred.pow(2).mean().sqrt()`` -- the eps left outside -- has an
            # infinite slope at exactly that point: the loss stays a finite
            # number while every gradient coming back turns into a NaN, the
            # referee refuses each step, and the real box ended its pass
            # stalled at cosine 0.0 with accepted = 0.  A probe made of live
            # bridge weights never visits that point, so grade it directly.
            if good and bool(loss.requires_grad) and value is not None:
                zero_cond = torch.zeros_like(target_cond, requires_grad=True)
                zero_pooled = torch.zeros_like(target_pooled, requires_grad=True)
                zero_first = None
                try:
                    zero_first = call(ns["compute_distill_loss"], zero_cond, target_cond,
                                      zero_pooled, target_pooled, extra)
                except Exception:
                    check("zero_pred_backward", False, traceback.format_exc())
                else:
                    zero_loss = (zero_first.get("loss")
                                 if isinstance(zero_first, dict) else None)
                    if not (isinstance(zero_loss, torch.Tensor) and zero_loss.dim() == 0):
                        check("zero_pred_backward", False,
                              "with all-zero predictions the loss must still be a scalar "
                              "tensor, got " + repr(type(zero_first).__name__))
                    elif not bool(torch.isfinite(zero_loss.detach()).all()):
                        check("zero_pred_backward", False,
                              "with all-zero predictions the loss is "
                              + repr(zero_loss.detach()))
                    elif not bool(zero_loss.requires_grad):
                        check("zero_pred_backward", False,
                              "with all-zero predictions the loss was cut off the "
                              "predictions, so step 0 of a fresh bridge cannot move")
                    else:
                        try:
                            zero_loss.backward()
                        except Exception:
                            check("zero_pred_backward", False, traceback.format_exc())
                        else:
                            frozen = []
                            for label, leaf in (("pred_cond", zero_cond),
                                                ("pred_pooled", zero_pooled)):
                                grad = leaf.grad
                                if grad is not None and not bool(torch.isfinite(grad).all()):
                                    frozen.append(label)
                            check("zero_pred_backward", not frozen,
                                  "compute_distill_loss produced non-finite gradients on "
                                  "zero-initialized predictions; place + eps inside sqrt() "
                                  "and norms (they went non-finite on "
                                  + ", ".join(frozen) + ")")
                            if not frozen:
                                reached = 0.0
                                for leaf in (zero_cond, zero_pooled):
                                    if leaf.grad is not None:
                                        reached += float(leaf.grad.detach().norm().item())
                                check("zero_pred_grad_moves", reached > 0.0,
                                      "compute_distill_loss handed back no gradient at all "
                                      "on zero-initialized predictions, so step 0 of a "
                                      "fresh bridge cannot move")

        params = bank.trainable_parameters()
        rate = float(plan.get("learning_rate") or 0.0)
        clip = finite_number(plan.get("max_grad_norm"))
        decay = finite_number(plan.get("weight_decay")) or 0.0
        kind = str(plan.get("optimizer") or "adam").strip().lower()
        schedule = str(plan.get("schedule") or "constant").strip().lower()
        warmup = max(0, int(plan.get("warmup_steps") or 0))
        groups = [{"params": params, "lr": rate, "weight_decay": decay}]
        try:
            maker = torch.optim.AdamW if kind == "adamw" else torch.optim.Adam
            optim = maker(groups, lr=rate)
        except Exception:
            check("optimizer", False, traceback.format_exc())
            optim = None
        if optim is not None and value is not None:
            best = value
            worst = value
            initial = value
            for step in range(int(spec["probe_steps"])):
                if schedule == "cosine" or schedule == "warmup_cosine":
                    span = max(1, int(spec["probe_steps"]) - warmup)
                    done = max(0, step - warmup)
                    gain = 0.5 * (1.0 + math.cos(math.pi * min(1.0, done / span)))
                    if step < warmup:
                        gain = (step + 1) / float(max(1, warmup))
                    for group in optim.param_groups:
                        group["lr"] = rate * gain
                optim.zero_grad(set_to_none=False)
                try:
                    pred_cond, pred_pooled = bank.forward(tap)
                    row = call(ns["compute_distill_loss"], pred_cond, target_cond,
                               pred_pooled, target_pooled,
                               {"snapshot": snapshot, "plan": plan, "step": step,
                                "history": list(history)})
                    scalar = row["loss"] if isinstance(row, dict) else None
                    if not (isinstance(scalar, torch.Tensor) and scalar.dim() == 0):
                        raise RuntimeError("compute_distill_loss stopped returning a scalar")
                    if not bool(torch.isfinite(scalar.detach()).all()):
                        raise RuntimeError("the loss went non-finite at step " + str(step))
                    scalar.backward()
                except Exception:
                    check("probe_loop", False, traceback.format_exc())
                    break
                grad_total = 0.0
                for handle in bank.parameters():
                    if handle.grad is not None:
                        grad_total += float(handle.grad.detach().norm().item())
                score = finite_number(scalar.detach().item())
                history.append({
                    "step": int(step),
                    "loss": score,
                    "cos_cond": finite_number(row.get("cos_cond")) if isinstance(row, dict) else None,
                    "cos_pooled": finite_number(row.get("cos_pooled")) if isinstance(row, dict) else None,
                    "grad_norm": round(grad_total, 6),
                })
                if score is None:
                    check("probe_loop", False, "the loss went non-finite at step " + str(step))
                    break
                best = min(best, score)
                worst = max(worst, score)
                if clip and clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in bank.parameters() if p.grad is not None], clip)
                optim.step()
            if history and len(history) == int(spec["probe_steps"]):
                final = history[-1]["loss"]
                problems = []
                if final > initial * 1.25:
                    problems.append("the loss grew from " + repr(initial) + " to " + repr(final)
                                    + " (" + repr(plan.get("learning_rate")) + " is too hot)")
                if worst > initial * 4.0:
                    problems.append("the loss spiked to " + repr(worst)
                                    + " on the way down from " + repr(initial))
                cos_gain = 0.0
                for name in ("cos_cond", "cos_pooled"):
                    head = history[0].get(name)
                    tail = history[-1].get(name)
                    if head is not None and tail is not None:
                        cos_gain = max(cos_gain, tail - head)
                if final >= initial - 1.0e-9 and cos_gain <= 0.0:
                    problems.append("nothing moved: the loss held " + repr(initial)
                                    + " and neither cosine rose")
                check("probe_loop", not problems, "; ".join(problems))
                check("probe_descent", final <= best + 1.0e-6,
                      "the last step (" + repr(final) + ") is worse than the best ("
                      + repr(best) + "), so the rate overshot its own floor")
            elif history:
                check("probe_loop", False, "the probe stopped at step "
                      + str(len(history)) + " of " + str(int(spec["probe_steps"])))

        # The walk itself is where a rewarded-for-volume lesson shows its hand:
        # it has now had the rate it asked for, on the surface it chose, and its
        # answer is wherever its own denominator left it.  Re-asking "does
        # shouting pay?" here is what separates a lesson that found the teacher
        # from one that only got louder.
        loud, read = inflation_problems(bank, tap, target_cond, target_pooled,
                                        snapshot, plan, "after the probe walk")
        inflation.extend(loud)
        if read:
            inflation_reads.append(read)
        check("loss_norm_inflation", not inflation,
              (" ".join(inflation) if inflation else " ".join(inflation_reads)))

        # ------------------------------------------------ dead-position replay
        # The scene above is alive in every position.  This one carries a row
        # where the teacher adds nothing at all, which is exactly where the
        # real box's per-position divisor died, so the lesson is trained here
        # too: finite, on scale, and moving *toward* what the prompt adds.
        if (optim is not None and value is not None
                and int(spec.get("delta_probe_steps") or 0) > 0
                and "baseline_cond" in spec["probe"]):
            problems = []
            try:
                steps = int(spec["delta_probe_steps"])
                delta_bank = ProbeBank(spec["probe"]["dim"], spec["probe"]["rank"],
                                       spec["probe"]["slots"], spec["probe"]["latents"],
                                       spec["probe"]["ctx"])
                delta_optim = maker([{"params": delta_bank.trainable_parameters(),
                                      "lr": rate, "weight_decay": decay}], lr=rate)
                baseline_cond = read_tensor(spec["probe"]["baseline_cond"])
                baseline_pooled = read_tensor(spec["probe"]["baseline_pooled"])
                delta_extra = {"snapshot": snapshot, "plan": plan, "step": 0,
                               "stage": "delta_probe", "history": [],
                               "baseline_cond": baseline_cond,
                               "baseline_pooled": baseline_pooled}
                # The plan's schedule speaks of a few hundred steps; replayed
                # literally a warmup of 80 would hold the rate at zero for the
                # whole window and the child would grade a standstill.  Warm up
                # inside a quarter of the window, then decay over the steps that
                # really exist.
                warm_delta = min(warmup, max(1, steps // 4))
                span_delta = max(1, steps - warm_delta)
                ceiling = None
                reference = None
                first_loss = None
                last_loss = None
                worst_loss = None
                head_cos = []
                tail_cos = None
                floor_cos = abs(float(spec.get("delta_cos_regress") or 0.0))
                for step in range(steps):
                    gain = 1.0
                    if schedule in ("cosine", "warmup_cosine"):
                        done = max(0, step - warm_delta)
                        gain = 0.5 * (1.0 + math.cos(math.pi * min(1.0, done / span_delta)))
                        if step < warm_delta:
                            gain = (step + 1) / float(max(1, warm_delta))
                    for group in delta_optim.param_groups:
                        group["lr"] = rate * gain
                    delta_optim.zero_grad(set_to_none=False)
                    pred_cond, pred_pooled = delta_bank.forward(tap)
                    row = call(ns["compute_distill_loss"], pred_cond, target_cond,
                               pred_pooled, target_pooled, delta_extra)
                    scalar = row.get("loss") if isinstance(row, dict) else None
                    if not (isinstance(scalar, torch.Tensor) and scalar.dim() == 0):
                        raise RuntimeError("the dead-position probe got no scalar loss"
                                           " at step " + str(step))
                    score = finite_number(scalar.detach().item())
                    if score is None:
                        raise RuntimeError("the loss went non-finite at dead step"
                                           + " " + str(step))
                    delta_pred_cond, delta_target_cond = delta_frames(
                        pred_cond, baseline_cond, target_cond)
                    delta_pred_pooled, delta_target_pooled = delta_frames(
                        pred_pooled, baseline_pooled, target_pooled)
                    cos_now = [cosine_of(delta_pred_cond, delta_target_cond),
                               cosine_of(delta_pred_pooled, delta_target_pooled)]
                    if ceiling is None:
                        signal = max(float((delta_target_cond * delta_target_cond).mean().item()),
                                     1.0e-12)
                        reference = float((delta_pred_cond * delta_pred_cond).mean().item()) / signal
                        ceiling = max(1.0, float(spec.get("delta_loss_ceiling") or 0.0)) * (
                            reference + 1.0)
                        first_loss, last_loss, worst_loss = score, score, score
                        head_cos = [number for number in cos_now if number is not None]
                        if not head_cos:
                            raise RuntimeError("the empty-condition difference has no"
                                               " direction for this lesson to follow")
                    else:
                        last_loss = score
                        worst_loss = max(worst_loss, score)
                    if score > ceiling:
                        problems.append(
                            "at dead step " + str(step) + " the loss reached " + repr(score)
                            + " while the whole scene is only off by a relative error of "
                            + repr(round(reference, 6)) + "; a term that divides a position"
                            " by its own empty-condition RMS has found the row where the"
                            " teacher adds nothing -- floor it on a fraction of the GLOBAL"
                            " difference RMS instead")
                        break
                    retreat = None
                    for index, number in enumerate(cos_now):
                        if number is None or index >= len(head_cos):
                            continue
                        if number < head_cos[index] - floor_cos:
                            retreat = (("cond" if index == 0 else "pooled") + " cosine fell from "
                                       + repr(round(head_cos[index], 4)) + " to "
                                       + repr(round(number, 4)) + " by dead step " + str(step))
                            break
                    if retreat is not None:
                        problems.append(
                            "the difference against the empty condition walked backwards: "
                            + retreat + ", so this loss chases the constant a prompt shares"
                            " with nothing instead of what the prompt adds")
                        break
                    scalar.backward()
                    if clip and clip > 0.0:
                        torch.nn.utils.clip_grad_norm_(
                            [p for p in delta_bank.parameters() if p.grad is not None], clip)
                    delta_optim.step()
                    tail_cos = cos_now
                if not problems:
                    if worst_loss is not None and first_loss is not None and (
                            worst_loss > first_loss * 4.0):
                        problems.append("the loss spiked to " + repr(worst_loss)
                                        + " on its way from " + repr(first_loss)
                                        + " across the dead-position steps")
                    if last_loss is not None and first_loss is not None and (
                            last_loss > first_loss * 1.25):
                        problems.append("the loss grew from " + repr(first_loss) + " to "
                                        + repr(last_loss) + " across the dead-position steps ("
                                        + repr(plan.get("learning_rate")) + " is too hot)")
                    moved = False
                    for index, number in enumerate(tail_cos or []):
                        if number is None or index >= len(head_cos):
                            continue
                        if number > head_cos[index]:
                            moved = True
                    if not moved and last_loss is not None and first_loss is not None and (
                            last_loss >= first_loss - 1.0e-9):
                        problems.append("nothing moved on the empty-condition difference: the"
                                        " loss held " + repr(first_loss) + " and no delta"
                                        " cosine rose, so the lesson never learned what a"
                                        " prompt adds to nothing")
                check("probe_delta_loop", not problems, "; ".join(problems))
            except Exception:
                check("probe_delta_loop", False, traceback.format_exc())

        try:
            verdict_row = call(ns["diagnose_progress"], list(history), snapshot)
        except Exception:
            check("diagnose_progress", False, traceback.format_exc())
            verdict_row = None
        if not isinstance(verdict_row, dict):
            check("diagnose_type", False, "returned " + repr(type(verdict_row).__name__))
        else:
            status = str(verdict_row.get("status") or "")
            check("diagnose_progress", status in spec["statuses"],
                  "status " + repr(status) + " must be one of " + ", ".join(spec["statuses"]))

emit()
'''


def _harness_python(python: Optional[str] = None) -> str:
    return str(python or adapter_synth._harness_python(None))


def _src_root() -> str:
    """The ``src`` directory this package lives in, so a lesson may import it."""
    return str(Path(__file__).resolve().parent.parent)


def _failure_tail(text: Any, limit: int = 600) -> str:
    """One line out of a child's complaint, keeping the line that *names* the error.

    Cut from the front a child traceback degenerates into its own header, and the
    ``ErrorType: message`` pair the vessel has to repair against is the last thing
    the child wrote.  Frames are dropped, the page's own line is kept when the
    child can point at it.
    """
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    if not lines:
        return ""
    if any("Traceback (most recent call last)" in line for line in lines):
        tail = lines[-4:]
        page = [line for line in lines if RECIPE_FILE in line]
        if page and not any(RECIPE_FILE in line for line in tail):
            tail = [page[-1]] + tail
        lines = tail
    return " | ".join(lines)[: int(limit)]


def run_recipe_isolated_checks(
    source: str,
    snapshot: Mapping[str, Any],
    *,
    tap: Optional[torch.Tensor] = None,
    target_cond: Optional[torch.Tensor] = None,
    target_pooled: Optional[torch.Tensor] = None,
    probe_steps: int = DEFAULT_PROBE_STEPS,
    delta_probe_steps: int = DEFAULT_DELTA_PROBE_STEPS,
    slots: int = 1,
    timeout: float = DEFAULT_VERIFY_TIMEOUT_S,
    python: Optional[str] = None,
) -> dict[str, Any]:
    """Train a tiny scene on a *separate interpreter* and grade the lesson.

    A contract check alone would pass a loss that never moves: the real question
    is whether eight to sixteen Adam steps at the rate this lesson itself asked
    for make the loss fall.  So the child builds a :class:`ProbeBank` with the
    same three surfaces the real fork has, hands the lesson a shrunken real
    distribution, and requires descent -- no spike, no detached scalar, no
    gradient that skipped a parameter.

    The child gets no CUDA, no inherited descriptors beyond its pipes, and a
    timeout.  A hallucinated lesson can waste a core; it cannot touch the vessel.
    """
    if not str(source or "").strip():
        return {
            "ok": False,
            "errors": ["the lesson is empty"],
            "checks": [],
            "plan": {},
            "history": [],
            "elapsed_sec": 0.0,
            "returncode": None,
        }
    page = dict(snapshot or {})
    probe_tap, probe_cond, probe_pooled, dims = probe_inputs(page)
    tap = probe_tap if tap is None else tap
    target_cond = probe_cond if target_cond is None else target_cond
    target_pooled = probe_pooled if target_pooled is None else target_pooled
    dims = _probe_dims((tap, target_cond, target_pooled), dims)
    baseline_cond, baseline_pooled = delta_probe_inputs(target_cond, target_pooled)
    workdir = Path(tempfile.mkdtemp(prefix="xmoe-recipe-verify-"))
    recipe_path = workdir / RECIPE_FILE
    spec_path = workdir / "spec.json"
    harness_path = workdir / "harness.py"
    try:
        recipe_path.write_text(source, encoding="utf-8")
        harness_path.write_text(_RECIPE_HARNESS, encoding="utf-8")
        spec = {
            "api_version": int(RECIPE_API_VERSION),
            "snapshot": json.loads(json.dumps(page, sort_keys=True)),
            "required": sorted(REQUIRED_RECIPE_HOOKS),
            "statuses": list(DIAGNOSIS_STATUSES),
            "probe_steps": int(probe_steps),
            "min_lr": float(MIN_LEARNING_RATE),
            "max_lr": float(MAX_LEARNING_RATE),
            "min_init_rms_ratio": float(MIN_INIT_RMS_RATIO),
            "max_init_rms_gain": float(MAX_INIT_RMS_GAIN),
            "max_init_loss_gain": float(MAX_INIT_LOSS_GAIN),
            "max_init_rms_gain_multi": float(MAX_INIT_RMS_GAIN_MULTI),
            "max_init_loss_gain_multi": float(MAX_INIT_LOSS_GAIN_MULTI),
            "inflation_gains": [float(value) for value in INFLATION_GAINS],
            "max_inflation_loss_drop": float(MAX_INFLATION_LOSS_DROP),
            "delta_probe_steps": max(0, int(delta_probe_steps)),
            "delta_cos_regress": float(DELTA_PROBE_COS_REGRESS),
            "delta_loss_ceiling": float(DELTA_PROBE_SCALE_CEIL),
            "probe": {
                "slots": max(1, int(slots)),
                "tap": _tensor_row(tap),
                "target_cond": _tensor_row(target_cond),
                "target_pooled": _tensor_row(target_pooled),
                "baseline_cond": _tensor_row(baseline_cond),
                "baseline_pooled": _tensor_row(baseline_pooled),
                **{
                    key: int(dims[key])
                    for key in ("tokens", "dim", "rank", "latents", "ctx", "pooled")
                },
            },
        }
        spec_path.write_text(json.dumps(spec, sort_keys=True), encoding="utf-8")

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        existing = str(env.get("PYTHONPATH") or "")
        parts = [_src_root()] + ([existing] if existing else [])
        env["PYTHONPATH"] = os.pathsep.join(parts)
        started = time.perf_counter()
        try:
            completed = subprocess.run(
                [_harness_python(python), str(harness_path), str(recipe_path), str(spec_path)],
                capture_output=True,
                text=True,
                timeout=float(timeout),
                env=env,
                cwd=str(workdir),
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "errors": [f"the isolated lesson timed out after {float(timeout)} s"],
                "checks": [],
                "plan": {},
                "history": [],
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "returncode": None,
            }
        except OSError as exc:
            return {
                "ok": False,
                "errors": [f"cannot start the isolated lesson: {exc}"],
                "checks": [],
                "plan": {},
                "history": [],
                "elapsed_sec": round(time.perf_counter() - started, 3),
                "returncode": None,
            }
        elapsed = round(time.perf_counter() - started, 3)
        stdout = completed.stdout or ""
        try:
            verdict = json.loads(stdout[stdout.index("{") : stdout.rindex("}") + 1])
        except (ValueError, json.JSONDecodeError):
            brief = _failure_tail(completed.stderr or stdout or "")
            return {
                "ok": False,
                "errors": [
                    "the isolated lesson gave no verdict "
                    f"(returncode {completed.returncode}): {brief}"
                ],
                "checks": [],
                "plan": {},
                "history": [],
                "elapsed_sec": elapsed,
                "returncode": completed.returncode,
            }
        checks = [row for row in list(verdict.get("checks") or []) if isinstance(row, dict)]
        errors = [
            f"{row.get('name')}: {row.get('detail')}"
            for row in checks
            if not row.get("ok")
        ]
        return {
            "ok": bool(verdict.get("ok")) and bool(checks),
            "errors": errors,
            "checks": checks,
            "plan": dict(verdict.get("plan") or {}),
            "init_stats": dict(verdict.get("init_stats") or {}),
            "history": [
                dict(row) for row in list(verdict.get("history") or []) if isinstance(row, dict)
            ],
            "recipe_stdout": str(verdict.get("recipe_stdout") or ""),
            "elapsed_sec": elapsed,
            "returncode": completed.returncode,
            "stderr": _failure_tail(completed.stderr, 800),
        }
    finally:
        for item in (recipe_path, spec_path, harness_path):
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
    return Path(str(state_dir)) / RECIPE_DIR_NAME / str(fingerprint)


def cache_paths(state_dir: str | Path, fingerprint: str) -> dict[str, Path]:
    root = cache_dir_for(state_dir, fingerprint)
    return {
        "dir": root,
        "code": root / RECIPE_FILE,
        "meta": root / META_FILE,
        "quarantine": root / QUARANTINE_FILE,
    }


def _atomic_write(target: Path, payload: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + f".tmp-{os.getpid()}")
    temp.write_text(payload, encoding="utf-8")
    os.replace(temp, target)


def commit_recipe(
    state_dir: str | Path,
    fingerprint: str,
    code: str,
    *,
    checkpoint_name: str = "",
    llm_model: str = "",
    repair_rounds: int = 0,
    snapshot_digest_value: str = "",
    architecture: str = "",
    checks: Optional[Sequence[Mapping[str, Any]]] = None,
    vram: Optional[Mapping[str, Any]] = None,
) -> dict[str, Path]:
    """Publish a *verified* lesson plus the provenance a later reader can audit."""
    paths = cache_paths(state_dir, fingerprint)
    meta = {
        "fingerprint": str(fingerprint),
        "checkpoint_name": str(checkpoint_name),
        "architecture": str(architecture),
        "llm_model": str(llm_model),
        "repair_rounds": int(repair_rounds),
        "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
        "code_sha256": hashlib.sha256(code.encode("utf-8")).hexdigest(),
        "snapshot_digest": str(snapshot_digest_value),
        "self_target_fingerprint": str(fingerprint),
        "api_version": int(RECIPE_API_VERSION),
        "checks": [
            {"name": str(row.get("name")), "ok": bool(row.get("ok"))}
            for row in list(checks or [])
            if isinstance(row, dict)
        ],
        # how big the card has to be for the maths this page asked for
        "vram": dict(vram) if isinstance(vram, Mapping) else estimate_vram_mib(),
    }
    _atomic_write(paths["code"], code)
    _atomic_write(paths["meta"], json.dumps(meta, sort_keys=True, indent=2) + "\n")
    return paths


def read_cached_recipe(state_dir: str | Path, fingerprint: str) -> dict[str, Any]:
    """Load a cached lesson, but only if checksum **and** lint still vouch for it."""
    paths = cache_paths(state_dir, fingerprint)
    row: dict[str, Any] = {
        "ok": False,
        "code": "",
        "meta": {},
        "path": str(paths["code"]),
        "reason": "",
    }
    if not paths["code"].is_file():
        row["reason"] = "no cached lesson for this shape"
        return row
    try:
        code = paths["code"].read_text(encoding="utf-8")
    except OSError as exc:
        row["reason"] = f"cached lesson unreadable: {exc}"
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
        row["reason"] = "the cached lesson no longer matches its recorded checksum"
        return row
    if not stored:
        row["reason"] = "the cached lesson has no recorded checksum"
        return row
    lint = lint_recipe(code)
    if not lint["ok"]:
        row["reason"] = "the cached lesson no longer passes the sandbox lint"
        row["errors"] = lint["errors"]
        return row
    if int(meta.get("api_version") or 0) != int(RECIPE_API_VERSION):
        row["reason"] = (
            f"the cached lesson was written for API v{meta.get('api_version')}, this runtime "
            f"is v{RECIPE_API_VERSION}"
        )
        return row
    row.update({"ok": True, "code": code, "meta": meta, "code_sha256": digest})
    return row


def quarantine_recipe(
    state_dir: str | Path,
    fingerprint: str,
    reason: str,
) -> dict[str, Any]:
    """Write a lesson off, so the next turn does not re-adopt what just hurt.

    A lesson that survived the sandbox can still be wrong on live rows -- the
    22:13 page passed every gate and then exploded to ``loss=15816392704.0`` on
    its first real chunk.  The walk that measured it is the only witness, so it
    leaves a note here.  Sizing never raises: an unwritable state directory
    simply means the next turn re-reads the cache, which is the old behaviour.
    """
    paths = cache_paths(state_dir, fingerprint)
    row: dict[str, Any] = {
        "fingerprint": str(fingerprint),
        "reason": str(reason or ""),
        "quarantined_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
    }
    try:
        if paths["code"].is_file():
            row["code_sha256"] = hashlib.sha256(
                paths["code"].read_text(encoding="utf-8").encode("utf-8")
            ).hexdigest()
    except OSError:
        row["code_sha256"] = ""
    try:
        _atomic_write(paths["quarantine"], json.dumps(row, sort_keys=True, indent=2) + "\n")
    except OSError:
        return {}
    return row


def read_quarantine(state_dir: str | Path, fingerprint: str) -> dict[str, Any]:
    """The write-off for this shape, or ``{}`` when nothing sealed it."""
    paths = cache_paths(state_dir, fingerprint)
    marker = paths["quarantine"]
    if not marker.is_file():
        return {}
    try:
        loaded = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return dict(loaded) if isinstance(loaded, dict) else {}


def clear_quarantine(state_dir: str | Path, fingerprint: str) -> bool:
    """Lift the write-off.  Only a re-diagnosis asks for this, never a turn."""
    marker = cache_paths(state_dir, fingerprint)["quarantine"]
    try:
        marker.unlink()
    except OSError:
        return False
    return True


def load_recipe_module(path: str | Path, *, name_hint: str = "") -> Dict[str, Callable[..., Any]]:
    """Import a linted, verified lesson and hand back its callables."""
    source = Path(path)
    code = source.read_text(encoding="utf-8")
    lint = lint_recipe(code)
    if not lint["ok"]:
        raise DistillSynthError(
            f"{source.name} no longer passes the lint: " + "; ".join(lint["errors"])
        )
    namespace: Dict[str, Any] = {}
    try:
        exec(compile(code, str(source), "exec"), namespace)
    except Exception as exc:
        raise DistillSynthError(f"{source.name}: importing it raised {exc!r}") from exc
    callables = {
        name: value
        for name, value in namespace.items()
        if callable(value) and not name.startswith("__")
    }
    for hook in REQUIRED_RECIPE_HOOKS:
        if not callable(callables.get(hook)):
            raise DistillSynthError(f"{source.name}: {hook} is not callable")
    callables["RECIPE_API_VERSION"] = namespace.get("RECIPE_API_VERSION")
    return callables


def zero_prediction_gradient_problems(
    compute_loss: Callable[..., Any],
    target_cond: torch.Tensor,
    target_pooled: torch.Tensor,
    extra: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    """Grade a lesson at the point a fresh bridge actually starts from.

    The bridge a lesson really trains is zero-initialized, so its first answer
    is ``pred_cond == 0`` / ``pred_pooled == 0``.  A loss built as
    ``pred.pow(2).mean().sqrt()`` reports a perfectly finite number there and
    an *infinite* slope, so the backward pass fills every gradient with NaN --
    the guard refused all 40 steps of the real pass and the walk ended stalled
    at cosine 0.0.  Handing in zeros is the only way to see it before a learner
    does: an empty list means the page can teach step 0.
    """
    pred_cond = torch.zeros_like(target_cond, requires_grad=True)
    pred_pooled = torch.zeros_like(target_pooled, requires_grad=True)
    try:
        answer = compute_loss(pred_cond, target_cond, pred_pooled, target_pooled,
                              dict(extra or {}))
    except Exception as exc:
        return [f"compute_distill_loss raised on zero-initialized predictions: {exc!r}"]
    loss = answer.get("loss") if isinstance(answer, Mapping) else None
    if not isinstance(loss, torch.Tensor) or int(loss.dim()) != 0:
        return ["with all-zero predictions the loss must still be a scalar tensor"]
    if not bool(torch.isfinite(loss.detach()).all()):
        return ["with all-zero predictions the loss is not finite"]
    if not bool(loss.requires_grad):
        return ["with all-zero predictions the loss was cut off the predictions"]
    try:
        loss.backward()
    except Exception as exc:
        return [f"backward through a zero-initialized prediction raised: {exc!r}"]
    frozen = [
        label
        for label, leaf in (("pred_cond", pred_cond), ("pred_pooled", pred_pooled))
        if leaf.grad is not None and not bool(torch.isfinite(leaf.grad).all())
    ]
    if frozen:
        return [ZERO_PRED_GRAD_NOTE + " (they went non-finite on " + ", ".join(frozen) + ")"]
    reached = 0.0
    for leaf in (pred_cond, pred_pooled):
        if leaf.grad is not None:
            reached += float(leaf.grad.detach().norm().item())
    if not reached > 0.0:
        return [ZERO_PRED_SILENT_NOTE]
    return []


def cached_backward_complaint(
    path: str | Path,
    snapshot: Optional[Mapping[str, Any]] = None,
) -> str:
    """Re-run a cached lesson at a zero prediction, so a dead one stays dead.

    The same bargain as
    :func:`xmoe_rw.adapter_synth.cached_schedule_complaint`: a probe that cannot
    run raises no complaint -- losing a working cache to a hiccup is worse than
    keeping it -- but a cached page that NaNs its gradients on a fresh bridge
    loses the cache and pays for one LLM round, instead of refusing every step
    of every background pass for as long as the fingerprint lives.
    """
    try:
        hooks = load_recipe_module(path)
        compute_distill_loss = hooks.get("compute_distill_loss")
        if not callable(compute_distill_loss):
            return ""
        page = dict(snapshot or {})
        _tap, target_cond, target_pooled, _dims = probe_inputs(page)
        plan: dict[str, Any] = {}
        plan_partial_opt = hooks.get("plan_partial_opt")
        if callable(plan_partial_opt):
            try:
                answer = plan_partial_opt(page)
                plan = dict(answer) if isinstance(answer, Mapping) else {}
            except Exception:
                plan = {}
        problems = zero_prediction_gradient_problems(
            compute_distill_loss,
            target_cond,
            target_pooled,
            {"snapshot": page, "plan": plan, "stage": "background", "step": 0,
             "history": []},
        )
    except Exception:
        return ""
    return "; ".join(problem[:400] for problem in problems[:3])


def _scale_matcher(prefix: str) -> Callable[[str], bool]:
    """A predicate for one ``lr_scale`` key, folded-name aware.

    A plain prefix keeps its plain meaning (and its plain behaviour), so an old
    lesson is unaffected.  Only a key that carries ``{}`` becomes a pattern, and
    only the folded axis is turned into digits: the match stays anchored on a
    segment boundary so ``"interfaces.{}"`` cannot reach into
    ``"interfaces2.0"``.
    """
    text = str(prefix or "")
    if "{}" not in text:
        return lambda label: label.startswith(text)
    segments = [r"\d+" if piece == "{}" else re.escape(piece)
                for piece in text.split(".") if piece]
    if not segments:
        return lambda label: False
    return re.compile("^" + r"\.".join(segments) + r"(\.|$)").match


# --------------------------------------------------------------------------- #
# the handle the learner drives
# --------------------------------------------------------------------------- #
class RecipeHandle:
    """A verified lesson, plus the defensive shims the learner needs.

    The file was graded once in a child against a shrunken scene; the tensors it
    now sees are the real ones, so every answer is re-validated here.  A plan
    that stops making sense raises rather than quietly re-tuning the run, because
    a silent fallback inside a learning loop is how an oscillation gets blamed on
    the maths instead of the lesson.
    """

    def __init__(
        self,
        hooks: Mapping[str, Callable[..., Any]],
        row: Mapping[str, Any],
        snapshot: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self._hooks = dict(hooks)
        self.row: dict[str, Any] = dict(row)
        # the page this lesson was written and graded against.  A lesson reads
        # its snapshot, and the learner asks for a plan from inside an optimiser
        # setup where no page is in hand -- on the real box that empty dict was
        # read as a missing surface, and a whole background pass died at step 0.
        self._snapshot: dict[str, Any] = dict(snapshot or {})
        self._plan: dict[str, Any] | None = None
        self.notes: list[str] = []

    # ------------------------------------------------------------------- planning
    def plan(self, snapshot: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        """The hyper-parameter page, asked once and kept.

        A page passed here wins; otherwise the lesson falls back to the page it
        was graded against, which is the only page its answer was ever written
        for.  Asking a lesson to plan from an empty dict is asking it to guess.
        """
        if self._plan is not None:
            return self._plan
        try:
            answer = self._hooks["plan_partial_opt"](dict(snapshot or self._snapshot))
        except Exception as exc:
            raise DistillSynthError(f"plan_partial_opt raised {exc!r}") from exc
        if not isinstance(answer, dict):
            raise DistillSynthError(
                f"plan_partial_opt returned {type(answer).__name__}, the contract says dict"
            )
        rate = _finite_float(answer.get("learning_rate"))
        if rate is None or not (MIN_LEARNING_RATE < rate <= MAX_LEARNING_RATE):
            raise DistillSynthError(
                f"plan_partial_opt learning_rate {answer.get('learning_rate')!r} is outside "
                f"({MIN_LEARNING_RATE}, {MAX_LEARNING_RATE}]"
            )
        row = dict(answer)
        row["learning_rate"] = float(rate)
        for name in ("max_grad_norm", "weight_decay"):
            if name in row:
                number = _finite_float(row[name])
                if number is None or number < 0.0:
                    raise DistillSynthError(
                        f"plan_partial_opt {name} {row[name]!r} must be a real number >= 0"
                    )
                row[name] = float(number)
        scales = row.get("lr_scale")
        if scales is not None:
            if not isinstance(scales, Mapping):
                raise DistillSynthError("plan_partial_opt lr_scale must be a mapping")
            clean: dict[str, float] = {}
            for prefix, gain in scales.items():
                number = _finite_float(gain)
                if number is None or number <= 0.0:
                    raise DistillSynthError(
                        f"plan_partial_opt lr_scale[{prefix!r}] {gain!r} must be > 0"
                    )
                clean[str(prefix)] = float(number)
            row["lr_scale"] = clean
        # What the lesson's own page implies about the card: recorded here so a
        # reader of meta.json, of a solve row or of a turn's log can see the size
        # the code asked for *at the moment the code was written*, before any
        # learner decided where to run.  Sizing never raises.
        row["vram"] = estimate_vram_mib(row, snapshot=self._snapshot)
        self._plan = row
        return row

    def learn_rate(self, base_lr: float, *, ceiling: Optional[float] = None) -> float:
        """The plan's rate, never hotter than the caller's ceiling.

        The learner's ceiling is not decoration: a background run that heats the
        same Perceiver a turn only touched twice overshoots the graduation bar,
        and a lesson written before that was measured must not be able to undo it.
        """
        plan = self.plan()
        rate = float(plan["learning_rate"])
        if ceiling is not None and rate > float(ceiling):
            self.notes.append(
                f"the lesson asked lr {rate:g} above the learner ceiling {float(ceiling):g}"
            )
            rate = float(ceiling)
        return min(max(rate, MIN_LEARNING_RATE), MAX_LEARNING_RATE) if base_lr else rate

    def max_grad_norm(self, default: float) -> float:
        plan = self.plan()
        number = _finite_float(plan.get("max_grad_norm"))
        return default if number is None else max(0.0, number)

    def max_grad_norm_requested(self) -> "float | None":
        """The gradient ceiling this lesson named for itself, or ``None``.

        :meth:`max_grad_norm` is always called with the bridge's own budget as its
        default, and the walk has taken the *larger* of the two -- a lesson that
        copies the familiar flat 1.0 must not strangle a 53M-parameter bridge.  The
        cost of that floor was measured on the 07:20 box: the lesson asked for 1.0,
        ``guard_background.max_grad_norm`` reported 73.0879, and the walk stepped at
        850.399.  A ceiling nobody honoured is a ceiling that was never asked.  The
        caller reads this to tell "the lesson said nothing" from "the lesson said
        1.0", which the defaulted reading cannot.
        """
        plan = self.plan()
        number = _finite_float(plan.get("max_grad_norm"))
        return None if number is None else max(0.0, number)

    def weight_decay(self, default: float = 0.0) -> float:
        plan = self.plan()
        number = _finite_float(plan.get("weight_decay"))
        return default if number is None else max(0.0, number)

    def param_groups(
        self,
        named_params: Iterable[Tuple[str, Any]],
        base_lr: float,
        weight_decay: float = 0.0,
    ) -> List[dict[str, Any]]:
        """Split one parameter list into ``lr_scale`` groups, prefix-matched.

        A Perceiver attention stack and the LoRA beside it want different rates,
        and that is exactly what a hand-written loop never got right.  A prefix
        that matches nothing in the bank is harmless, so a lesson written for a
        wider bank still runs.  The page names a surface with the slot axis
        folded into ``{}`` ("anchor_rw.{}.alpha"), so such a key is matched as a
        pattern -- every real slot of that surface gets the scale, which is what
        the lesson meant and what spelling slot 0 by hand would not have done.
        """
        plan = self.plan()
        scales: Mapping[str, float] = dict(plan.get("lr_scale") or {})
        matchers = [(str(prefix), float(value), _scale_matcher(str(prefix)))
                    for prefix, value in scales.items() if str(prefix)]
        buckets: dict[str, list[Any]] = {}
        order: list[str] = []
        for name, param in named_params:
            label = str(name)
            gain = 1.0
            for prefix, value, matches in matchers:
                if matches(label):
                    gain = value
                    break
            key = f"{gain:g}"
            if key not in buckets:
                buckets[key] = []
                order.append(key)
            buckets[key].append(param)
        groups: List[dict[str, Any]] = []
        for key in order:
            groups.append(
                {
                    "params": buckets[key],
                    "lr": float(base_lr) * float(key),
                    "weight_decay": float(weight_decay),
                }
            )
        return groups

    # ------------------------------------------------------------------ one step
    def init_bridge(
        self,
        bank: Any,
        slots: Sequence[Any],
        tap: Any,
        target_cond: Any,
        target_pooled: Any,
        snapshot: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Run the lesson's closed-form alignment, if it wrote one.

        A failure here is *not* fatal: alignment is a head start, and a bridge
        that starts unaligned still trains.  The note is kept so the row says why
        a fast first chunk turned out to be a slow one.
        """
        hook = self._hooks.get("init_bridge_from_pair")
        if not callable(hook):
            return {}
        try:
            answer = hook(
                bank,
                list(slots),
                tap,
                target_cond,
                target_pooled,
                dict(snapshot or self._snapshot),
            )
        except Exception as exc:
            self.notes.append(f"init_bridge_from_pair raised {exc!r}, starting unaligned")
            self.row["init_error"] = str(exc)[:300]
            return {}
        if answer is None:
            return {}
        if not isinstance(answer, Mapping):
            self.notes.append(
                f"init_bridge_from_pair returned {type(answer).__name__}, ignoring it"
            )
            return {}
        return {str(key): value for key, value in answer.items()}

    def loss(
        self,
        pred_cond: Any,
        target_cond: Any,
        pred_pooled: Any,
        target_pooled: Any,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """One distill step, re-validated.  No silent fallback to the built-in loss."""
        try:
            row = self._hooks["compute_distill_loss"](
                pred_cond, target_cond, pred_pooled, target_pooled, dict(extra or {})
            )
        except Exception as exc:
            raise DistillSynthError(f"compute_distill_loss raised {exc!r}") from exc
        if not isinstance(row, dict):
            raise DistillSynthError(
                f"compute_distill_loss returned {type(row).__name__}, the contract says dict"
            )
        scalar = row.get("loss")
        if not isinstance(scalar, torch.Tensor) or int(scalar.dim()) != 0:
            raise DistillSynthError(
                "compute_distill_loss must return a scalar tensor under 'loss', got "
                + (
                    str(tuple(scalar.shape))
                    if isinstance(scalar, torch.Tensor)
                    else type(scalar).__name__
                )
            )
        if not bool(torch.isfinite(scalar.detach()).all()):
            raise DistillSynthError("compute_distill_loss returned a non-finite loss")
        cosines: dict[str, float] = {}
        for name in ("cos_cond", "cos_pooled"):
            number = _finite_float(row.get(name))
            if number is None or not -1.0 <= number <= 1.0:
                raise DistillSynthError(
                    f"compute_distill_loss {name} {row.get(name)!r} must be a float in [-1, 1]"
                )
            cosines[name] = number
        return {"loss": scalar, "cos_cond": cosines["cos_cond"], "cos_pooled": cosines["cos_pooled"]}

    def diagnose(
        self, history: Sequence[Mapping[str, Any]], snapshot: Optional[Mapping[str, Any]] = None
    ) -> dict[str, Any]:
        """Ask the lesson how the run is going; an unusable answer means ``ok``."""
        try:
            row = self._hooks["diagnose_progress"](
                [dict(entry) for entry in list(history)], dict(snapshot or self._snapshot)
            )
        except Exception as exc:
            self.notes.append(f"diagnose_progress raised {exc!r}, assuming ok")
            return {"status": "ok", "action": "", "reason": str(exc)[:200]}
        if not isinstance(row, dict):
            return {"status": "ok", "action": "", "reason": "the doctor returned no dict"}
        status = str(row.get("status") or "")
        if status not in DIAGNOSIS_STATUSES:
            self.notes.append(f"diagnose_progress returned unknown status {status!r}")
            status = "ok"
        answer = dict(row)
        answer["status"] = status
        return answer


def _attempt_row(index: int, stage: str, errors: Sequence[str]) -> dict[str, Any]:
    return {
        "round": int(index),
        "stage": str(stage),
        "errors": [str(item)[:500] for item in list(errors)[:12]],
    }


def _quiet_plan(handle: "RecipeHandle | None") -> dict[str, Any]:
    """The page a lesson carries, or nothing at all.

    A cache hit must stay cheap and safe; sizing the card reads the plan the
    lesson already wrote, so a lesson whose planner throws still resolves and
    simply reports a sizing it could not base on anything.
    """
    if handle is None:
        return {}
    try:
        return dict(handle.plan() or {})
    except Exception:
        return {}


def solve_recipe(
    snapshot: Mapping[str, Any],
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
    probe_steps: int = DEFAULT_PROBE_STEPS,
    ignore_cache: bool = False,
    wall_budget_s: float = 0.0,
    python: Optional[str] = None,
    tap: Optional[torch.Tensor] = None,
    target_cond: Optional[torch.Tensor] = None,
    target_pooled: Optional[torch.Tensor] = None,
) -> dict[str, Any]:
    """The whole closed loop, returning ``{"handle": ..., "row": {...}}``.

    ``row`` is what a turn reports: ``used`` / ``source`` / ``fingerprint`` /
    ``path`` / ``repair_rounds`` plus the ``attempts`` that explain a fallback.
    A cache hit costs one checksum and no LLM call.  ``off`` never reaches the
    LLM; ``auto`` falls back to the built-in losses and says so; ``require``
    raises rather than learn from a guess.

    ``wall_budget_s`` bounds how long a turn may wait for a lesson at all.  The
    22:13 run spent 355-535 s per chapter on synthesis and repair and then handed
    the maturation walk ``step=0``; a caller that has a render waiting names the
    seconds it can spare, and every round it cannot start inside them goes to the
    built-in loss instead.  Zero -- the default -- means no ceiling, exactly the
    old behaviour.  A round that has already started is always allowed to finish,
    so the ceiling is soft by at most one round.
    """
    mode = str(mode or MODE_OFF).strip().lower()
    if mode not in MODES:
        raise DistillSynthError(
            f"unknown distill_mode {mode!r}, expected one of " + ", ".join(MODES)
        )
    page = dict(snapshot or {})
    fingerprint = recipe_fingerprint(page)
    target = dict(page.get("target_model") or {})
    row: dict[str, Any] = {
        "used": False,
        "source": SOURCE_BUILTIN,
        "fingerprint": fingerprint,
        "path": "",
        "repair_rounds": 0,
        "architecture": str(target.get("architecture") or ""),
        "llm_model": str(model or ""),
        "llm_calls": 0,
        "error": "",
        "notes": [],
        "attempts": [],
    }
    if mode == MODE_OFF:
        return {"handle": None, "row": row}

    cached = read_cached_recipe(state_dir, fingerprint)
    if bool(ignore_cache):
        # A re-diagnosis is the vessel saying "that lesson is not working": the
        # fingerprint deliberately ignores telemetry, so the cache would hand the
        # same stalled lesson straight back and the loop would learn nothing.
        # It is also the only moment a write-off is lifted -- one bad chunk must
        # not ban a page for the rest of the night.
        clear_quarantine(state_dir, fingerprint)
        cached = {"ok": False, "reason": "a re-diagnosis asks for a fresh lesson"}
    sealed = read_quarantine(state_dir, fingerprint)
    if bool(cached["ok"]):
        # A cache was accepted by the rules of the day it was written, and the
        # real box still holds a lesson whose eps sits outside its root: it
        # passes a probe built from live bridge weights and NaNs every gradient
        # of a fresh one.  Re-grade it here -- one extra LLM round beats another
        # turn in which the guard accepts not a single step.
        dead = cached_backward_complaint(cached["path"], page)
        if dead:
            cached = dict(cached)
            cached["ok"] = False
            cached["reason"] = (
                "the cached lesson no longer passes the zero-prediction backward "
                "gate: " + dead
            )
    if sealed and bool(cached["ok"]):
        # The page on disk is the one a walk already measured and retired: its
        # checksum and lint are fine, which is exactly why only a marker kept
        # by the learner can stop the loop from adopting it again.
        cached = dict(cached)
        cached["ok"] = False
        cached["reason"] = (
            "the last walk quarantined this lesson: " + str(sealed.get("reason") or "")
        )
    if sealed:
        row["quarantined"] = dict(sealed)
    row["attempts"].append(
        _attempt_row(
            -1, "cache", [] if cached["ok"] else [str(cached.get("reason") or "cache miss")]
        )
    )
    if cached["ok"]:
        handle = RecipeHandle(
            load_recipe_module(cached["path"], name_hint=fingerprint),
            {
                "source": SOURCE_CACHE,
                "fingerprint": fingerprint,
                "path": cached["path"],
                "checkpoint_name": str(target.get("checkpoint_name") or ""),
                "architecture": str(target.get("architecture") or ""),
                "llm_model": "",
                "repair_rounds": 0,
                "code_sha256": cached.get("code_sha256") or "",
            },
            page,
        )
        row.update(
            {
                "used": True,
                "source": SOURCE_CACHE,
                "path": cached["path"],
                "code_sha256": cached.get("code_sha256") or "",
                "repair_rounds": 0,
                "vram": estimate_vram_mib(_quiet_plan(handle), snapshot=page),
            }
        )
        return {"handle": handle, "row": row}
    if sealed and mode != MODE_REQUIRE:
        # Re-synthesising the same shape is what cost the 22:13 box 355-535 s per
        # chapter and left the maturation walk ``step=0``.  The lesson a sealed
        # page would grow into is the one just written off, so the turn learns on
        # the built-in maths immediately.  ``require`` keeps its bargain and asks
        # the model anyway.
        return {"handle": None, "row": row}

    fn = llm_fn or adapter_synth.default_llm_fn(
        base_url,
        model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=llm_timeout,
    )
    limit = max(1, int(max_repair_rounds) + 1)
    errors: List[str] = [str(item) for item in [cached.get("reason") or ""] if str(item).strip()]
    wants_stats = adapter_synth._accepts_stats(fn)
    handle: Optional[RecipeHandle] = None
    budget = max(0.0, float(wall_budget_s or 0.0))
    started = time.monotonic()
    for attempt in range(limit):
        if budget > 0.0 and (time.monotonic() - started) >= budget:
            spent = time.monotonic() - started
            note = (
                f"the wall budget of {budget:.1f} s ran out after {spent:.1f} s, "
                f"before repair round {int(attempt) + 1} of {int(limit)} could start"
            )
            errors.append(note)
            row["notes"].append(note)
            row["attempts"].append(_attempt_row(int(attempt), "budget", [note]))
            break
        stats: dict[str, Any] = {}
        try:
            messages = build_recipe_messages(page, prior_errors=errors, round_index=attempt)
            code = fn(messages, stats=stats) if wants_stats else fn(messages)
        except (DistillSynthError, adapter_synth.AdapterSynthError) as exc:
            errors = [str(exc)]
            row["attempts"].append(_attempt_row(attempt, "llm", errors))
            if mode == MODE_REQUIRE:
                raise DistillSynthError(str(exc)) from exc
            break
        row["llm_calls"] = int(row["llm_calls"]) + 1
        code = adapter_synth.extract_python_code(code)
        cut = str(stats.get("finish_reason") or "") == "length" or \
            adapter_synth.looks_truncated(code)
        lint = lint_recipe(code)
        if not lint["ok"]:
            errors = list(lint["errors"])
            if cut:
                errors.insert(0, RECIPE_TRUNCATION_NOTE)
            row["attempts"].append(_attempt_row(attempt, "lint", errors))
            continue
        verdict = run_recipe_isolated_checks(
            code,
            page,
            tap=tap,
            target_cond=target_cond,
            target_pooled=target_pooled,
            probe_steps=probe_steps,
            timeout=verify_timeout,
            python=python,
        )
        if not verdict["ok"]:
            errors = list(verdict["errors"]) or ["the isolated lesson refused this recipe"]
            if cut:
                errors.insert(0, RECIPE_TRUNCATION_NOTE)
            row["attempts"].append(_attempt_row(attempt, "isolated", errors))
            continue
        sizing = estimate_vram_mib(dict(verdict.get("plan") or {}), snapshot=page)
        paths = commit_recipe(
            state_dir,
            fingerprint,
            code,
            checkpoint_name=str(target.get("checkpoint_name") or ""),
            llm_model=str(model or ""),
            repair_rounds=attempt,
            snapshot_digest_value=recipe_fingerprint(page),
            architecture=str(target.get("architecture") or ""),
            checks=verdict.get("checks") or [],
            vram=sizing,
        )
        handle = RecipeHandle(
            load_recipe_module(paths["code"], name_hint=fingerprint),
            {
                "source": SOURCE_SYNTHESIZED,
                "fingerprint": fingerprint,
                "path": str(paths["code"]),
                "checkpoint_name": str(target.get("checkpoint_name") or ""),
                "architecture": str(target.get("architecture") or ""),
                "llm_model": str(model or ""),
                "repair_rounds": int(attempt),
                "code_sha256": lint.get("code_sha256") or "",
                "checks": [
                    {"name": str(item.get("name")), "ok": bool(item.get("ok"))}
                    for item in list(verdict.get("checks") or [])
                    if isinstance(item, dict)
                ],
            },
            page,
        )
        row.update(
            {
                "used": True,
                "source": SOURCE_SYNTHESIZED,
                "path": str(paths["code"]),
                "repair_rounds": int(attempt),
                "code_sha256": lint.get("code_sha256") or "",
                "probe_history": verdict.get("history") or [],
                "plan": verdict.get("plan") or {},
                "vram": sizing,
            }
        )
        break

    if handle is None:
        row["error"] = (
            f"no verified distill recipe after {int(row['llm_calls'])} model attempt(s): "
            + "; ".join(str(item)[:160] for item in errors[:3])
        )
        if mode == MODE_REQUIRE:
            raise DistillSynthError(row["error"])
    return {"handle": handle, "row": row}


__all__ = [
    "ACTIVATION_FALLBACK_FRACTION",
    "ACTIVATION_PLANES_PER_ROW",
    "ACTIVATION_PASSES",
    "BYTES_PER_ELEMENT",
    "DEFAULT_DELTA_PROBE_STEPS",
    "DEFAULT_LLM_MAX_TOKENS",
    "DEFAULT_LLM_TEMPERATURE",
    "DEFAULT_LLM_TIMEOUT_S",
    "DEFAULT_MAX_REPAIR_ROUNDS",
    "DEFAULT_PROBE_STEPS",
    "DEFAULT_VERIFY_TIMEOUT_S",
    "DELTA_PROBE_COS_REGRESS",
    "DELTA_PROBE_SCALE_CEIL",
    "DIAGNOSIS_STATUSES",
    "DistillSynthError",
    "INFLATION_GAINS",
    "MAX_INFLATION_LOSS_DROP",
    "MAX_INIT_LOSS_GAIN_MULTI",
    "MAX_INIT_RMS_GAIN_MULTI",
    "MAX_LEARNING_RATE",
    "META_FILE",
    "MIN_INIT_RMS_RATIO",
    "MIN_LEARNING_RATE",
    "MODES",
    "MODE_AUTO",
    "MODE_OFF",
    "MODE_REQUIRE",
    "OPTIMIZER_STATE_MULTIPLIERS",
    "OPTIONAL_RECIPE_HOOKS",
    "PROBE_COND_RMS",
    "PROBE_CTX",
    "PROBE_DIM",
    "PROBE_LATENTS",
    "PROBE_MAX_ELEMENTS",
    "PROBE_POOLED",
    "PROBE_POOLED_RMS",
    "PROBE_RANK",
    "PROBE_RMS_CEIL",
    "PROBE_RMS_FLOOR",
    "PROBE_SEED",
    "PROBE_TOKENS",
    "QUARANTINE_FILE",
    "RECIPE_API_VERSION",
    "RECIPE_CONTRACT",
    "RECIPE_TRUNCATION_NOTE",
    "RECIPE_DIR_NAME",
    "RECIPE_FILE",
    "REQUIRED_RECIPE_HOOKS",
    "REVISION_STATUSES",
    "RecipeHandle",
    "SOURCE_BUILTIN",
    "SOURCE_CACHE",
    "SOURCE_SYNTHESIZED",
    "VRAM_CUDA_CONTEXT_MIB",
    "VRAM_FRAGMENT_MARGIN",
    "VRAM_HEADROOM_CEIL_MIB",
    "VRAM_HEADROOM_FLOOR_MIB",
    "VRAM_HEADROOM_MIB",
    "ZERO_PRED_GRAD_NOTE",
    "ZERO_PRED_SILENT_NOTE",
    "build_distill_snapshot",
    "build_recipe_messages",
    "cache_dir_for",
    "cache_paths",
    "cached_backward_complaint",
    "clear_quarantine",
    "commit_recipe",
    "delta_probe_inputs",
    "estimate_vram_mib",
    "lint_recipe",
    "load_recipe_module",
    "optimizer_state_multiplier",
    "probe_inputs",
    "quarantine_recipe",
    "read_cached_recipe",
    "read_quarantine",
    "recipe_fingerprint",
    "run_recipe_isolated_checks",
    "solve_recipe",
    "synthesize_recipe",
    "tensor_stats",
    "top_singular_ratio",
    "zero_prediction_gradient_problems",
]
