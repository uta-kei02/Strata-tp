"""Think-concurrent JIT self-evolution plus a CLIP-free UNet render.

The pipeline this module owns is the *model-level* synthesis path, not a
tool call: the vessel's own hidden state drives a drawing.  It is split into
three stages so one RTX 5070 (roughly 8 GiB free after a Strata
``l2_demote``) can hold CLIP *or* the UNet, never both at once:

* **Stage A-1 -- pre-evolve while the LLM thinks.**  ``start_pre_evolve``
  takes the ``h_pre`` tap (``[N]`` / ``[1, N]`` / ``[T, N]`` / ``[B, T, N]``,
  see :mod:`xmoe_rw.cold_clone_rw`) and runs the CLIP distillation in a
  background thread, so the worker trains while the mother-vessel LLM is
  still
  producing its answer.  It polls for a cancel / ``h_post``-arrived signal at
  every step boundary, so a short think cuts it off cleanly mid-loop.
  Skipped whole (0 s, no CLIP load at all) when the replay buffer decides the
  scene is already known: ``direct_clip_free``.
* **Stage A-2 -- finishing right after the think.**  ``finish_evolve`` takes
  the settled ``h_post`` and the final prompt, runs a light finishing pass
  under ``L_think + L_clip``, releases CLIP immediately, then persists the RW
  state (one ``cold_clone.safetensors`` + one ``jit_replay.safetensors``,
  temp -> ``os.replace``) and records the distill quality.
* **Stage B -- draw without CLIP.**  ``render`` loads only the CLIP-free UNet
  (:func:`xmoe_rw.loaders.sdxl_runtime.load_sdxl_unet_only`, which reads
  ``classify_component(name) == "unet"`` names, so the 587 CLIP tensors are
  never touched) plus the VAE, denoises from the RW slots' own conditioning
  and writes a PNG.

``teacher_blend`` is the first-draft safety valve: right after a fresh
distillation the RW conditioning may still be poor, so the render blends
toward the remembered CLIP target by an amount derived from
``cos(c_hat, c_clip)``.  Once that cosine clears ``blend_high`` (default
0.88) -- or the run is ``direct_clip_free`` -- the blend is exactly ``0.0``
and the drawing is 100 % CLIP-free.

Everything here inherits the Commit 6 write discipline: ``bfloat16`` auto
selection (``resolve_core_dtype``), an immediate refusal of any step whose
gradients hold a non-finite value, a global-norm clip before the write, and a
**full** rollback -- weights *and* Adam moments -- whenever a step regresses.
See :class:`JitGuard`, and
``src/xmoe_rw/loaders/sdxl_runtime.py:2269`` (``non_finite_grads``),
``src/xmoe_rw/loaders/sdxl_runtime.py:2285`` (``clip_grads_``),
``src/xmoe_rw/loaders/sdxl_runtime.py:2329`` (``guarded_adam_writes``).
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
import torch.nn.functional as F

from .cold_clone_rw import (
    DEFAULT_ANCHOR_DIM,
    DEFAULT_RANK,
    DEFAULT_SEED,
    R_STATE_FILENAME,
    ColdCloneError,
    ColdExpertCloneBank,
    ColdSlot,
    normalize_hidden,
    sequence_embedding,
    sequence_shapes,
)
from .jit_replay import (
    DEFAULT_CAPACITY,
    DEFAULT_QUALITY_THRESHOLD,
    DEFAULT_SKIP_THRESHOLD,
    MODE_BOOTSTRAP,
    MODE_DIRECT,
    MODE_EVOLVE,
    REPLAY_BATCH_MAX,
    REPLAY_BATCH_MIN,
    REPLAY_STATE_FILENAME,
    JitDecision,
    JitExperience,
    JitReplayBuffer,
    prompt_hash,
)
from .loaders import sdxl_runtime as R
from . import png_io
from . import sampler as sampler_mod

#: 5070 residency goals for the two stages, in GiB (reported, not enforced on CPU)
PHASE_A_BUDGET_GIB = 2.8
PHASE_B_BUDGET_GIB = 6.5

#: default step counts per stage
DEFAULT_BOOTSTRAP_STEPS = 120
DEFAULT_EVOLVE_STEPS = 32
DEFAULT_FINISH_STEPS = 16

#: defaults for the learning-rate / trust-region envelope
DEFAULT_LR = 1.0e-2
DEFAULT_MAX_GRAD_NORM = 1.0

#: loss weights
DEFAULT_CLIP_WEIGHT = 1.0
DEFAULT_THINK_WEIGHT = 1.0
DEFAULT_ROUTER_WEIGHT = 0.1
DEFAULT_ROUTER_OBSERVE_RATE = 0.25

#: cosine band that decides how much remembered CLIP conditioning to mix in
BLEND_LOW_COS = 0.75
BLEND_HIGH_COS = 0.88

TEACHER_SYNTHETIC = "synthetic"
TEACHER_CLIP_L = "clip_l"
TEACHER_OPEN_CLIP_G = "open_clip_g"
TEACHER_BACKENDS = (TEACHER_SYNTHETIC, TEACHER_CLIP_L, TEACHER_OPEN_CLIP_G)

STAGE_NEW = "new"
STAGE_PRE_RUNNING = "pre_running"
STAGE_PRE_DONE = "pre_done"
STAGE_FINISHED = "finished"
STAGE_RENDERED = "rendered"
STAGE_ABORTED = "aborted"

#: environment variables a default is read from (never a hardcoded path)
CHECKPOINT_ENV = "JFL_SUBMODEL_PATH"
STATE_DIR_ENV = "XMOE_RW_STATE_DIR"


class JitSynthesisError(RuntimeError):
    """Raised for an unusable stage request or a broken teacher backend."""


# --------------------------------------------------------------------------- #
# loss helpers
# --------------------------------------------------------------------------- #
def _mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mirror of ``src/xmoe_rw/evolution.py:542`` -- kept local so the JIT loss
    reads the same way as the arena loss it was modelled on."""
    return (pred - target).pow(2).mean()


def _cosine(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable ``(loss, cosine)``, flattened per row like ``_cos_loss``."""
    if pred.dim() <= 1:
        pred = pred.reshape(1, -1)
        target = target.reshape(1, -1)
    else:
        pred = pred.reshape(pred.shape[0], -1)
        target = target.reshape(target.shape[0], -1)
    sims = F.cosine_similarity(pred, target, dim=-1)
    return 1.0 - sims.mean(), sims


def align_pair(
    pred: torch.Tensor, target: torch.Tensor, *, name: str = "target"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Make ``pred`` / ``target`` comparable, pooling tokens when lengths differ.

    A ``[1, 77, 2048]`` prediction against a ``[1, 64, 2048]`` remembered target
    is a *token count* difference, not a width one, so both sides pool to one
    vector per row instead of raising.  A width difference has no sensible
    interpretation and is refused.
    """
    if tuple(pred.shape) == tuple(target.shape):
        return pred, target
    if int(pred.shape[0]) != int(target.shape[0]):
        raise JitSynthesisError(
            f"{name} has {int(target.shape[0])} rows, the prediction has "
            f"{int(pred.shape[0])}; shapes {tuple(pred.shape)} vs {tuple(target.shape)}"
        )
    if int(pred.shape[-1]) != int(target.shape[-1]):
        raise JitSynthesisError(
            f"{name} carries {int(target.shape[-1])} features, the prediction carries "
            f"{int(pred.shape[-1])}; shapes {tuple(pred.shape)} vs {tuple(target.shape)}"
        )
    return row_form(pred), row_form(target)


def row_form(tensor: torch.Tensor) -> torch.Tensor:
    """One row per batch item, mean-pooling every token axis away.

    Folding a token axis into the feature axis (``[1, 77, N]`` -> ``[1, 77*N]``)
    would make a 77-token prediction incomparable with a 64-token memory, so the
    axes are pooled, never flattened.  ``[T, N]`` and ``[N]`` both become one row.
    """
    if tensor.dim() <= 2:
        return tensor.reshape(1, -1) if tensor.dim() <= 1 else tensor
    pooled = tensor
    while pooled.dim() > 2:
        pooled = pooled.mean(dim=1)
    return pooled


def clip_distill_loss(
    pred_cond: torch.Tensor,
    target_cond: torch.Tensor,
    pred_pooled: torch.Tensor,
    target_pooled: torch.Tensor,
) -> dict[str, Any]:
    """``L_clip = MSE(c) + (1-cos(c)) + MSE(p) + (1-cos(p))``.

    Both SDXL conditioning outputs are distilled: ``prompt_embeds`` is what the
    UNet cross-attends to, ``pooled`` is what its ADM input consumes, and a
    bridge that nails one while ignoring the other still draws nothing.
    """
    cond_pred, cond_target = align_pair(pred_cond, target_cond, name="clip prompt_embeds")
    pooled_pred, pooled_target = align_pair(pred_pooled, target_pooled, name="clip pooled")
    cond_cos_loss, cond_sims = _cosine(cond_pred, cond_target)
    pooled_cos_loss, pooled_sims = _cosine(pooled_pred, pooled_target)
    loss_cond = _mse(cond_pred, cond_target) + cond_cos_loss
    loss_pooled = _mse(pooled_pred, pooled_target) + pooled_cos_loss
    return {
        "loss": loss_cond + loss_pooled,
        "loss_cond": loss_cond,
        "loss_pooled": loss_pooled,
        "cos_cond": float(cond_sims.mean().detach().item()),
        "cos_pooled": float(pooled_sims.mean().detach().item()),
    }


def think_distill_loss(
    hidden_tilde: torch.Tensor, hidden_post: torch.Tensor
) -> dict[str, Any]:
    """``L_think = MSE(h~, h_post) + (1 - cos(h~, h_post))``.

    Grows the RW slot in the direction of "what the vessel made of this scene
    after thinking", from the pre-think tap it was fed.
    """
    pred, target = align_pair(hidden_tilde, hidden_post, name="hidden_post")
    cos_loss, sims = _cosine(pred, target)
    loss_mse = _mse(pred, target)
    return {
        "loss": loss_mse + cos_loss,
        "loss_mse": loss_mse,
        "cos": float(sims.mean().detach().item()),
    }


def teacher_blend_for(
    eval_cos: float | None,
    mode: str,
    *,
    blend_low: float = BLEND_LOW_COS,
    blend_high: float = BLEND_HIGH_COS,
) -> float:
    """How much remembered CLIP conditioning stage B should still mix in.

    ``direct_clip_free`` and a cosine at or above ``blend_high`` give an exact
    ``0.0`` (pure RW conditioning); below ``blend_low`` the render is still
    mostly the teacher's.  Linear in between, so a run that improved by a few
    steps improves the picture smoothly rather than in one cliff.
    """
    if mode == MODE_DIRECT:
        return 0.0
    if eval_cos is None:
        return 1.0
    high, low = float(blend_high), float(blend_low)
    if not math.isfinite(float(eval_cos)):
        return 1.0
    if float(eval_cos) >= high:
        return 0.0
    span = max(high - low, 1e-6)
    return max(0.0, min(1.0, (high - float(eval_cos)) / span))


def non_finite_parameters(module: torch.nn.Module) -> dict[str, int]:
    """``{parameter: count}`` over live non-finite gradients.

    The same question ``Fp32MasterWeights.non_finite_grads`` asks, applied to a
    plain module: run it right after ``backward()`` and before any write.
    """
    bad: dict[str, int] = {}
    for name, param in module.named_parameters():
        grad = param.grad
        if grad is None:
            continue
        count = int((~torch.isfinite(grad.detach())).sum().item())
        if count:
            bad[name] = count
    return bad


def clip_grads_(params: Sequence[torch.Tensor], max_norm: float = 1.0) -> dict[str, Any]:
    """Global-norm clip in place, matching ``sdxl_runtime.py:2285``.

    A non-finite gradient is reported and left alone -- scaling NaN is
    pointless and the caller is expected to refuse the write instead.
    """
    row: dict[str, Any] = {"total_norm": 0.0, "coef": 1.0, "clipped": False, "n_non_finite": 0}
    limit = float(max_norm)
    grads = [param.grad for param in params if param.grad is not None]
    total_sq = 0.0
    non_finite = 0
    for grad in grads:
        detached = grad.detach().float()
        non_finite += int((~torch.isfinite(detached)).sum().item())
        total_sq += float(torch.linalg.vector_norm(detached).item()) ** 2
    total = float(total_sq**0.5)
    row["total_norm"] = total
    row["n_non_finite"] = non_finite
    if non_finite or not math.isfinite(total) or limit <= 0.0 or total <= limit:
        return row
    coef = limit / (total + 1e-6)
    for grad in grads:
        grad.detach().mul_(coef)
    row["coef"] = float(coef)
    row["clipped"] = True
    return row


# --------------------------------------------------------------------------- #
# write guard (Commit 6 inheritance)
# --------------------------------------------------------------------------- #
class JitGuard:
    """Adam writes that can never commit a broken plane -- weights *or* moments.

    One ``step()`` wraps a single ``backward()`` -> ``optimizer.step()``:

    1. snapshot the module state **and** ``optimizer.state_dict()`` (a moment
       poisoned by one NaN keeps poisoning every later write, so an accepted
       boundary must be restorable in full);
    2. refuse immediately if any live gradient holds a non-finite value;
    3. clip the global gradient norm to ``max_grad_norm``;
    4. step, then refuse if the loss or any weight went non-finite.

    A refusal restores the snapshot; nothing short of that counts as progress.
    """

    def __init__(
        self,
        module: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
    ) -> None:
        self.module = module
        self.optimizer = optimizer
        self.max_grad_norm = float(max_grad_norm)
        self.attempts = 0
        self.accepted = 0
        self.refused_non_finite_grads = 0
        self.rolled_back = 0
        self.clipped = 0
        self.peak_non_finite_grad_params = 0
        self.last_grad_norm = 0.0

    def snapshot(self) -> dict[str, Any]:
        model = {name: value.detach().clone() for name, value in self.module.state_dict().items()}
        optim = copy.deepcopy(self.optimizer.state_dict())
        return {"model": model, "optimizer": optim}

    def restore(self, state: Mapping[str, Any]) -> None:
        self.module.load_state_dict(state["model"])
        self.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))

    def non_finite_weights(self) -> list[str]:
        bad: list[str] = []
        for name, value in self.module.state_dict().items():
            if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                bad.append(name)
        return bad

    def step(self, loss: torch.Tensor, *, params: Sequence[torch.Tensor] | None = None) -> dict[str, Any]:
        """Backward, guard, step.  Returns a row for the run log."""
        self.attempts += 1
        wanted = list(params) if params is not None else [
            p for p in self.module.parameters() if p.requires_grad
        ]
        state = self.snapshot()
        value = float(loss.detach().reshape(-1)[0].item())
        row: dict[str, Any] = {
            "attempt": self.attempts,
            "loss": value,
            "refused": "",
            "clipped": False,
            "grad_norm": 0.0,
            "n_non_finite_grad_params": 0,
        }
        if not math.isfinite(value):
            self.rolled_back += 1
            self.restore(state)
            row["refused"] = "non_finite_loss"
            return row
        loss.backward()
        bad = non_finite_parameters(self.module)
        row["n_non_finite_grad_params"] = len(bad)
        if bad:
            self.refused_non_finite_grads += 1
            self.peak_non_finite_grad_params = max(self.peak_non_finite_grad_params, len(bad))
            self.optimizer.zero_grad(set_to_none=True)
            self.restore(state)
            row["refused"] = "non_finite_grads"
            row["non_finite_grad_params"] = sorted(bad)[:8]
            return row
        clip = clip_grads_(wanted, self.max_grad_norm)
        row["grad_norm"] = float(clip["total_norm"])
        row["clipped"] = bool(clip["clipped"])
        self.last_grad_norm = float(clip["total_norm"])
        if clip["clipped"]:
            self.clipped += 1
        self.optimizer.step()
        broken = self.non_finite_weights()
        if broken:
            self.rolled_back += 1
            self.restore(state)
            row["refused"] = "non_finite_weights"
            row["non_finite_weight_params"] = broken[:8]
            return row
        self.optimizer.zero_grad(set_to_none=True)
        self.accepted += 1
        return row

    def report(self) -> dict[str, Any]:
        return {
            "attempts": self.attempts,
            "accepted": self.accepted,
            "refused_non_finite_grads": self.refused_non_finite_grads,
            "rolled_back": self.rolled_back,
            "clipped": self.clipped,
            "peak_non_finite_grad_params": self.peak_non_finite_grad_params,
            "max_grad_norm": self.max_grad_norm,
            "last_grad_norm": self.last_grad_norm,
        }


# --------------------------------------------------------------------------- #
# teacher backends
# --------------------------------------------------------------------------- #
def _text_seed(text: str, *, salt: str = "") -> int:
    digest = hashlib.sha256(f"{salt}|{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


class SyntheticCondTeacher:
    """CLIP as a fixed linear readout of the scene code the anchor tapped.

    The teacher must be a *function of the same information* the RW slots get,
    otherwise "does the distillation loss fall" measures the fixture rather
    than the bridge.  So: pool the tap to a unit key, project it into a small
    latent code, and map that code into ``prompt_embeds`` / ``pooled`` with
    fixed random matrices -- one fixed per seed, exactly like frozen CLIP
    weights.  Zero checkpoint bytes are read, which is why ``tensors_read``
    stays ``0`` while ``loaded`` still flips to prove a CLIP window opened.

    ``text_gain`` adds a prompt-derived term the bridge cannot predict; it is
    ``0.0`` by default so a CPU run measures learnability, not noise.
    """

    def __init__(
        self,
        *,
        checkpoint: str = "",
        anchor_dim: int = DEFAULT_ANCHOR_DIM,
        n_prompt_tokens: int = 77,
        prompt_dim: int = 2048,
        pooled_dim: int = 1280,
        latent_dim: int = 16,
        seed: int = DEFAULT_SEED,
        target_scale: float = 0.25,
        text_gain: float = 0.0,
        n_clip_tensors: int = 0,
        pool_mode: str = "mean",
    ) -> None:
        if anchor_dim <= 0 or latent_dim <= 0 or prompt_dim <= 0:
            raise JitSynthesisError("teacher geometry must be positive")
        self.checkpoint = str(checkpoint)
        self.anchor_dim = int(anchor_dim)
        self.n_prompt_tokens = int(n_prompt_tokens)
        self.prompt_dim = int(prompt_dim)
        self.pooled_dim = int(pooled_dim)
        self.latent_dim = int(latent_dim)
        self.seed = int(seed)
        self.target_scale = float(target_scale)
        self.text_gain = float(text_gain)
        self.pool_mode = str(pool_mode)
        self.tensors_read = 0
        self.loaded = True
        self.encode_calls = 0
        self.backend = TEACHER_SYNTHETIC
        self.n_clip_tensors = int(n_clip_tensors)
        gain = 1.0 / math.sqrt(self.latent_dim)
        gen = torch.Generator()
        gen.manual_seed(self.seed)
        self.W_down = torch.randn(self.anchor_dim, self.latent_dim, generator=gen) * (
            1.0 / math.sqrt(self.anchor_dim)
        )
        self.W_pe = torch.randn(self.latent_dim, self.prompt_dim, generator=gen) * gain
        self.W_pool = torch.randn(self.latent_dim, self.pooled_dim, generator=gen) * gain
        slots = torch.arange(self.n_prompt_tokens, dtype=torch.float32)
        self.token_gain = (torch.exp(-slots / max(1.0, self.n_prompt_tokens / 3.0)) * 0.9 + 0.1) * (
            self.target_scale
        )
        self.token_bias = torch.randn(self.n_prompt_tokens, self.prompt_dim, generator=gen) * (
            gain * 0.25 * self.target_scale
        )

    def encode(self, text: str, hidden: Any) -> tuple[torch.Tensor, torch.Tensor]:
        self.encode_calls += 1
        key = sequence_embedding(hidden, mode=self.pool_mode, dim=self.anchor_dim)
        if key.dim() == 1:
            key = key.unsqueeze(0)
        z = key.to(self.W_down.dtype) @ self.W_down
        z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        cond = z @ self.W_pe
        pooled = (z @ self.W_pool) * self.target_scale
        # the per-token ramp rides the token axis, so it needs a trailing 1 to
        # broadcast across prompt_dim rather than collide with it
        cond = cond.unsqueeze(1) * self.token_gain.to(cond.dtype).view(1, -1, 1)
        cond = cond + self.token_bias.to(cond.dtype).unsqueeze(0)
        if self.text_gain and text:
            noise = torch.randn(
                self.n_prompt_tokens,
                self.prompt_dim,
                generator=torch.Generator().manual_seed(_text_seed(text, salt="teacher_text")),
            )
            cond = cond + self.text_gain * noise.to(cond.dtype).unsqueeze(0)
        return cond, pooled

    def close(self) -> None:
        self.loaded = False


class ExternalClipTeacher:
    """Real CLIP (``clip_l`` / ``open_clip_g``) behind an injected encoder.

    A single-file SDXL checkpoint holds 587 CLIP tensors, and pulling them onto
    the card is phase A's whole budget; the loader side is deliberately not
    reimplemented here.  What *is* checked here is the contract the rest of the
    pipeline depends on: the header is opened (bytes untouched) to count the
    CLIP tensors, and an encoder callable must be supplied or the backend
    refuses loudly instead of silently drawing on a placeholder.
    """

    def __init__(
        self,
        *,
        backend: str,
        checkpoint: str = "",
        encode_fn: Callable[[str], tuple[torch.Tensor, torch.Tensor]] | None = None,
        n_clip_tensors: int | None = None,
    ) -> None:
        if backend not in (TEACHER_CLIP_L, TEACHER_OPEN_CLIP_G):
            raise JitSynthesisError(f"{backend!r} is not a real CLIP backend")
        if encode_fn is None:
            raise JitSynthesisError(
                f"the {backend} teacher needs an encode_fn (a loaded clip_l / open_clip_g "
                "text encoder); pass one via teacher_kwargs, otherwise phase A would draw "
                "on a placeholder and the distill cosine would be meaningless"
            )
        self.backend = str(backend)
        self.checkpoint = str(checkpoint)
        self._encode = encode_fn
        self.tensors_read = 0
        self.loaded = True
        self.encode_calls = 0
        self.n_clip_tensors = (
            int(n_clip_tensors) if n_clip_tensors is not None else count_clip_tensors(checkpoint)
        )

    def encode(self, text: str, hidden: Any) -> tuple[torch.Tensor, torch.Tensor]:
        self.encode_calls += 1
        pair = self._encode(str(text))
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise JitSynthesisError(
                f"the {self.backend} encoder must return (prompt_embeds, pooled), got {pair!r}"
            )
        self.tensors_read += 1
        return pair[0], pair[1]

    def close(self) -> None:
        self.loaded = False


def count_clip_tensors(checkpoint: str | Path) -> int:
    """CLIP tensor count in a checkpoint, from the header alone (no weight bytes)."""
    source = Path(checkpoint) if str(checkpoint) else None
    if source is None or not source.exists():
        return 0
    try:
        header = R.open_header(source)
    except Exception:  # pragma: no cover - unreadable checkpoint is not fatal here
        return 0
    buckets = R.component_buckets(header)
    return len(buckets["clip_l"]) + len(buckets["clip_open_clip"])


def build_teacher(
    backend: str,
    *,
    checkpoint: str = "",
    config: "JitSynthesisConfig | None" = None,
    **kwargs: Any,
) -> Any:
    """Factory the session calls when phase A really needs a text encoder."""
    name = str(backend or TEACHER_SYNTHETIC)
    cfg = config or JitSynthesisConfig()
    # ``teacher_kwargs_resolved`` always carries a seed; the teacher that wants
    # it consumes it, the real CLIP wrappers do not and must not choke on it.
    seed = kwargs.pop("seed", None)
    n_clip = kwargs.pop("n_clip_tensors", None)
    if name == TEACHER_SYNTHETIC:
        if seed is None:
            seed = cfg.teacher_seed if cfg.teacher_seed is not None else cfg.seed
        return SyntheticCondTeacher(
            checkpoint=str(checkpoint),
            anchor_dim=cfg.anchor_dim,
            n_prompt_tokens=cfg.n_prompt_tokens,
            prompt_dim=cfg.prompt_dim,
            pooled_dim=cfg.pooled_dim,
            latent_dim=cfg.teacher_latent_dim,
            seed=int(seed),
            pool_mode=cfg.pool_mode,
            n_clip_tensors=int(n_clip) if n_clip is not None else count_clip_tensors(checkpoint),
            **kwargs,
        )
    if name in (TEACHER_CLIP_L, TEACHER_OPEN_CLIP_G):
        return ExternalClipTeacher(
            backend=name,
            checkpoint=str(checkpoint),
            n_clip_tensors=n_clip,
            **kwargs,
        )
    raise JitSynthesisError(
        f"unknown teacher backend {name!r}; expected one of " + ", ".join(TEACHER_BACKENDS)
    )


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
MIB = 1024 * 1024


def _int_field(value: Any, name: str) -> int:
    """Whole-number JSON tolerance: ``4500.0`` is a fine int, ``4500.5`` is not."""
    if isinstance(value, bool):
        raise JitSynthesisError(f"{name} must be a number, got a bool")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value) or float(int(value)) != value:
            raise JitSynthesisError(f"{name} must be a whole number, got {value!r}")
        return int(value)
    raise JitSynthesisError(f"{name} must be a number, got {value!r}")


def _float_field(value: Any, name: str) -> float:
    """Finite-only float: an ``inf`` step count silently means "never stop"."""
    if isinstance(value, bool):
        raise JitSynthesisError(f"{name} must be a number, got a bool")
    if isinstance(value, (int, float)):
        out = float(value)
        if not math.isfinite(out):
            raise JitSynthesisError(f"{name} must be finite, got {value!r}")
        return out
    raise JitSynthesisError(f"{name} must be a number, got {value!r}")


def _bool_field(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return True if value else False
    raise JitSynthesisError(f"{name} must be true or false, got {value!r}")


def _coerce(name: str, value: Any, kind: str) -> Any:
    """Apply one ``_CONFIG_KINDS`` entry to one JSON value."""
    if value is None:
        if kind.endswith("?"):
            return None
        raise JitSynthesisError(f"{name} may not be null")
    if kind.startswith("int"):
        return _int_field(value, name)
    if kind.startswith("float"):
        return _float_field(value, name)
    if kind.startswith("bool"):
        return _bool_field(value, name)
    if kind == "str":
        return str(value)
    if kind == "seq":
        if isinstance(value, (list, tuple)):
            return tuple(value)
        raise JitSynthesisError(f"{name} must be a list, got {value!r}")
    if kind == "map":
        if isinstance(value, Mapping):
            return dict(value)
        raise JitSynthesisError(f"{name} must be an object, got {value!r}")
    raise JitSynthesisError(f"no coercion table entry {kind!r} for {name}")  # pragma: no cover


#: how every config field is read out of a worker request
_CONFIG_KINDS: dict[str, str] = {
    "device": "str",
    "dtype": "str",
    "checkpoint": "str",
    "rw_state_dir": "str",
    "out_png": "str",
    "pool_mode": "str",
    "teacher": "str",
    "sampler": "str",
    "anchor_dim": "int",
    "rank": "int",
    "n_prompt_tokens": "int",
    "prompt_dim": "int",
    "pooled_dim": "int",
    "n_latents": "int",
    "latent_dim": "int",
    "heads": "int",
    "seed": "int",
    "bootstrap_steps": "int",
    "evolve_steps": "int",
    "finish_steps": "int",
    "replay_capacity": "int",
    "replay_batch": "int",
    "width": "int",
    "height": "int",
    "steps": "int",
    "teacher_latent_dim": "int",
    "lora_rank": "int?",
    "max_pre_tap_tokens": "int?",
    "teacher_seed": "int?",
    "latent_side": "int?",
    "lr": "float",
    "max_grad_norm": "float",
    "skip_threshold": "float",
    "quality_threshold": "float",
    "blend_low": "float",
    "blend_high": "float",
    "clip_weight": "float",
    "think_weight": "float",
    "router_weight": "float",
    "router_observe_rate": "float",
    "cfg_scale": "float",
    "decode_vae": "bool",
    "persist": "bool",
    "cold_experts": "seq",
    "teacher_kwargs": "map",
}


@dataclass
class JitSynthesisConfig:
    """One synthesis turn, end to end, as plain JSON-safe data.

    No default here is a local path: ``checkpoint`` and ``rw_state_dir`` fall
    back to ``JFL_SUBMODEL_PATH`` / ``XMOE_RW_STATE_DIR``, so a request written
    on one machine still means the same thing on another.
    """

    device: str = "cpu"
    dtype: str = "auto"
    anchor_dim: int = DEFAULT_ANCHOR_DIM
    rank: int = DEFAULT_RANK
    lora_rank: int | None = None
    n_prompt_tokens: int = 77
    prompt_dim: int = 2048
    pooled_dim: int = R.POOLED_DIM
    n_latents: int = 64
    latent_dim: int = 256
    heads: int = 4
    seed: int = DEFAULT_SEED
    checkpoint: str = ""
    rw_state_dir: str = ""
    out_png: str = "out.png"
    cold_experts: tuple[Any, ...] = ()
    bootstrap_steps: int = DEFAULT_BOOTSTRAP_STEPS
    evolve_steps: int = DEFAULT_EVOLVE_STEPS
    finish_steps: int = DEFAULT_FINISH_STEPS
    lr: float = DEFAULT_LR
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM
    skip_threshold: float = DEFAULT_SKIP_THRESHOLD
    quality_threshold: float = DEFAULT_QUALITY_THRESHOLD
    blend_low: float = BLEND_LOW_COS
    blend_high: float = BLEND_HIGH_COS
    replay_capacity: int = DEFAULT_CAPACITY
    replay_batch: int = 0
    pool_mode: str = "mean"
    max_pre_tap_tokens: int | None = None
    clip_weight: float = DEFAULT_CLIP_WEIGHT
    think_weight: float = DEFAULT_THINK_WEIGHT
    router_weight: float = DEFAULT_ROUTER_WEIGHT
    router_observe_rate: float = DEFAULT_ROUTER_OBSERVE_RATE
    teacher: str = TEACHER_SYNTHETIC
    teacher_seed: int | None = None
    teacher_latent_dim: int = 16
    teacher_kwargs: dict[str, Any] = field(default_factory=dict)
    width: int = 1024
    height: int = 1024
    steps: int = 20
    cfg_scale: float = 5.0
    sampler: str = "euler"
    latent_side: int | None = None
    decode_vae: bool = True
    persist: bool = True

    def __post_init__(self) -> None:
        if self.pooled_dim != int(R.POOLED_DIM):
            raise JitSynthesisError(
                f"pooled conditioning must be {R.POOLED_DIM} wide (the UNet ADM input is "
                f"{R.ADM_IN_CHANNELS if hasattr(R, 'ADM_IN_CHANNELS') else 'pooled+time'} "
                f"by construction), got {self.pooled_dim}"
            )
        if self.blend_low >= self.blend_high:
            raise JitSynthesisError(
                f"blend_low {self.blend_low} must sit below blend_high {self.blend_high}"
            )
        if self.teacher not in TEACHER_BACKENDS:
            raise JitSynthesisError(
                f"unknown teacher {self.teacher!r}; expected one of "
                + ", ".join(TEACHER_BACKENDS)
            )
        for name in ("bootstrap_steps", "evolve_steps", "finish_steps", "steps"):
            if getattr(self, name) < 0:
                raise JitSynthesisError(f"{name} may not be negative")
        if self.lr <= 0.0:
            raise JitSynthesisError(f"lr must be positive, got {self.lr}")
        if self.width <= 0 or self.height <= 0:
            raise JitSynthesisError(f"width/height must be positive, got {self.width}x{self.height}")

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any] | None) -> "JitSynthesisConfig":
        """Build from a request object, refusing an unknown key instead of ignoring it.

        A misspelled knob drawing at the wrong resolution is the worst possible
        failure mode for an unattended worker, so nothing here passes silently.
        """
        given = dict(row or {})
        known = set(cls.__dataclass_fields__)
        extra = sorted(set(given) - known)
        if extra:
            raise JitSynthesisError(
                "unknown request key(s): " + ", ".join(extra) + "; valid keys: "
                + ", ".join(sorted(known))
            )
        clean: dict[str, Any] = {}
        for key, value in given.items():
            kind = _CONFIG_KINDS.get(key)
            clean[key] = _coerce(key, value, kind) if kind else value
        return cls(**clean)

    def to_mapping(self) -> dict[str, Any]:
        row: dict[str, Any] = {}
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if isinstance(value, tuple):
                value = [list(v) if isinstance(v, tuple) else v for v in value]
            elif isinstance(value, dict):
                value = dict(value)
            row[name] = value
        return row

    def resolved(self) -> "JitSynthesisConfig":
        """Take the checkpoint / RW directory from the environment when unset."""
        row = self.to_mapping()
        for key, env in (("checkpoint", CHECKPOINT_ENV), ("rw_state_dir", STATE_DIR_ENV)):
            if not str(row.get(key) or "").strip():
                row[key] = str(os.environ.get(env, "")).strip()
        return type(self).from_mapping(row)

    def teacher_kwargs_resolved(self) -> dict[str, Any]:
        """Teacher kwargs with the seed defaulted from the turn seed."""
        kwargs = dict(self.teacher_kwargs or {})
        kwargs.setdefault("seed", int(self.teacher_seed if self.teacher_seed is not None
                                       else self.seed))
        return kwargs


# --------------------------------------------------------------------------- #
# small stage helpers
# --------------------------------------------------------------------------- #
def cuda_mem_mib() -> dict[str, float]:
    """CUDA allocator counters -- and never wakes the driver to read them."""
    if not torch.cuda.is_initialized():
        return {"allocated_mib": 0.0, "reserved_mib": 0.0, "cuda": False}
    return {
        "allocated_mib": round(float(torch.cuda.memory_allocated()) / MIB, 3),
        "reserved_mib": round(float(torch.cuda.memory_reserved()) / MIB, 3),
        "cuda": True,
    }


def synthetic_tap(prompt: str, *, dim: int, salt: str = "bootstrap") -> torch.Tensor:
    """A deterministic stand-in ``h_pre`` for a bootstrap seed prompt.

    A bootstrap pair has no prefill tap to read yet, so the scene code is drawn
    from the sentence itself -- one fixed draw per sentence, exactly like a
    remembered teacher row.  Unit norm keeps it in the same band as a real tap.
    """
    if dim <= 0:
        raise JitSynthesisError(f"tap dim must be positive, got {dim}")
    gen = torch.Generator()
    gen.manual_seed(_text_seed(str(prompt), salt=salt))
    row = torch.randn(int(dim), generator=gen)
    return row / row.norm().clamp_min(1e-9)


def router_distill_loss(
    bank: ColdExpertCloneBank,
    tap: Any,
    slots: Sequence[int],
    *,
    weight: float = DEFAULT_ROUTER_WEIGHT,
) -> torch.Tensor:
    """Open the gate of the clones that served this scene, keep the others shut.

    A one-hot BCE on the sigmoid gate -- not a softmax -- because "no clone
    should fire" is a legal answer for an unrelated topic.
    """
    if weight <= 0.0 or not slots:
        return torch.zeros(())
    gates = bank.router.scores(tap)["gates"][0]
    picked = torch.zeros_like(gates)
    for index in slots:
        picked[int(index)] = 1.0
    eps = 1e-6
    positive = -(torch.log(gates.clamp_min(eps)) * picked).sum() / max(1, len(slots))
    n_other = int(gates.numel()) - len(slots)
    if n_other > 0:
        negative = -(
            torch.log((1.0 - gates).clamp_min(eps)) * (1.0 - picked)
        ).sum() / n_other
    else:
        negative = torch.zeros(())
    return positive + negative


# --------------------------------------------------------------------------- #
# one training scene
# --------------------------------------------------------------------------- #
@dataclass
class ScenePair:
    """A tap and the conditioning it is asked to reproduce.

    ``tap`` keeps whatever layout it arrived in (``[N]`` / ``[1, N]`` /
    ``[T, N]``); the bridge resamples the whole token axis itself, so nothing
    is pooled here.
    """

    tap: torch.Tensor
    cond: torch.Tensor
    pooled: torch.Tensor
    h_post: torch.Tensor | None = None
    source: str = "current"


#: how long stage A-2 waits for a still-running stage A-1 thread
JOIN_TIMEOUT_S = 60.0


# --------------------------------------------------------------------------- #
# the session
# --------------------------------------------------------------------------- #
class JitSynthesisSession:
    """One drawing turn: pre-evolve during the think, finish, then draw.

    The stages are separate calls because the mother-vessel LLM drives them
    from its own timeline::

        s = JitSynthesisSession(cfg)
        s.start_pre_evolve(h_pre, user_prompt)   # returns at once, A-1 runs
        answer = llm.think(...)                  # the vessel is talking
        s.finish_evolve(h_post, final_prompt)    # lands A-2, drops CLIP
        s.render(out_png="scene.png")            # CLIP-free UNet + VAE

    ``start_pre_evolve`` decides the mode from the replay buffer first; a
    ``direct_clip_free`` verdict never opens the teacher at all, so phase A
    costs nothing.  Everything else is guarded by :class:`JitGuard`, which
    restores weights *and* Adam optimizer moments whenever a step regresses.
    """

    def __init__(
        self,
        config: JitSynthesisConfig | Mapping[str, Any] | None = None,
        *,
        bank: ColdExpertCloneBank | None = None,
        replay: JitReplayBuffer | None = None,
        teacher_factory: Callable[[], Any] | None = None,
        unet_loader: Callable[..., Any] | None = None,
        vae_loader: Callable[..., Any] | None = None,
    ) -> None:
        base = (
            config
            if isinstance(config, JitSynthesisConfig)
            else JitSynthesisConfig.from_mapping(config)
        )
        self.config = base.resolved()
        cfg = self.config
        self.notes: list[str] = []
        self.state_dir = Path(cfg.rw_state_dir) if str(cfg.rw_state_dir or "").strip() else None
        self.bank_path = self.state_dir / R_STATE_FILENAME if self.state_dir is not None else None
        self.replay_path = (
            self.state_dir / REPLAY_STATE_FILENAME if self.state_dir is not None else None
        )
        self.unet_loader = unet_loader
        self.vae_loader = vae_loader
        self._teacher_factory = teacher_factory or (
            lambda: build_teacher(
                cfg.teacher,
                checkpoint=cfg.checkpoint,
                config=cfg,
                **cfg.teacher_kwargs_resolved(),
            )
        )
        self.core_dtype, self.core_dtype_selection = R.resolve_core_dtype(cfg.device, cfg.dtype)
        self.bank = bank if bank is not None else self._open_bank().to(cfg.device, self.core_dtype)
        self.replay = replay if replay is not None else self._open_replay()

        self.stage = STAGE_NEW
        self.mode = ""
        self.decision: JitDecision | None = None
        self.h_pre: torch.Tensor | None = None
        self.h_post: torch.Tensor | None = None
        #: how the prefill tap arrived ([N] / [1,N] / [T,N] / [B,T,N]), before batching
        self.tap_provenance: dict[str, Any] = {}
        self.prompt = ""
        self.negative_prompt = ""
        self.train_slots: list[int] = []
        self.train_keys: list[str] = []
        self.primary = 0
        self.teacher: Any = None
        self.teacher_backend = ""
        self.teacher_target: tuple[torch.Tensor, torch.Tensor] | None = None
        self.loss_curve: list[dict[str, Any]] = []
        self.guard_a1: JitGuard | None = None
        self.guard_a2: JitGuard | None = None
        self.clip_loaded = False
        self.clip_skipped = False
        self.clip_tensors_read = 0
        self.n_clip_in_checkpoint = 0
        self.eval_cos: float | None = None
        self.eval_cos_pooled: float | None = None
        self.teacher_blend = 1.0
        self.stage_a1_steps = 0
        self.stage_a1_sec = 0.0
        self.stage_a2_steps = 0
        self.stage_a2_sec = 0.0
        self.stage_b_sec = 0.0
        self.think_window_sec = 0.0
        self.persisted: dict[str, Any] = {}
        self.png: dict[str, Any] | None = None
        self.render_row: dict[str, Any] | None = None
        self._pre_pairs: list[ScenePair] = []
        self._thread: threading.Thread | None = None
        self._threaded = False
        self._a1_open = 0.0
        self._a1_steps = 0
        self._a1_error = ""
        self._cancel = threading.Event()
        self._think_done = threading.Event()
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ plumbing
    def _note(self, text: str) -> None:
        if text and text not in self.notes:
            self.notes.append(text)

    def _open_bank(self) -> ColdExpertCloneBank:
        """Reuse the saved RW bank when it still fits this request."""
        cfg = self.config
        slots = tuple(cfg.cold_experts) or ((0, 0),)
        if self.bank_path is not None and Path(self.bank_path).exists():
            try:
                saved = ColdExpertCloneBank.load(
                    self.bank_path,
                    expect={"anchor_dim": cfg.anchor_dim, "rank": cfg.rank},
                )
            except (ColdCloneError, OSError) as exc:
                self._note(f"saved RW bank unreadable, rebuilding: {exc}")
                saved = None
            if saved is not None:
                missing = [
                    ColdSlot.from_any(slot).key
                    for slot in slots
                    if not saved.has_slot(slot)
                ]
                if missing:
                    self._note(
                        "saved RW bank lacks " + ", ".join(missing) + "; rebuilding it"
                    )
                else:
                    return saved
        return ColdExpertCloneBank(
            slots,
            anchor_dim=cfg.anchor_dim,
            rank=cfg.rank,
            lora_rank=cfg.lora_rank,
            n_prompt_tokens=cfg.n_prompt_tokens,
            prompt_dim=cfg.prompt_dim,
            pooled_dim=cfg.pooled_dim,
            n_latents=cfg.n_latents,
            latent_dim=cfg.latent_dim,
            heads=cfg.heads,
            seed=cfg.seed,
        )

    def _open_replay(self) -> JitReplayBuffer:
        """Load the experience buffer, or open an empty one in memory."""
        cfg = self.config
        if self.replay_path is not None and Path(self.replay_path).exists():
            try:
                buffer = JitReplayBuffer.load(self.replay_path, capacity=cfg.replay_capacity)
            except (ColdCloneError, OSError, RuntimeError) as exc:
                self._note(f"saved replay buffer unreadable, starting empty: {exc}")
                buffer = None
            if buffer is not None:
                buffer.skip_threshold = float(cfg.skip_threshold)
                buffer.quality_threshold = float(cfg.quality_threshold)
                buffer.pool_mode = str(cfg.pool_mode)
                return buffer
        return JitReplayBuffer(
            cfg.replay_capacity,
            seed=cfg.seed,
            skip_threshold=cfg.skip_threshold,
            quality_threshold=cfg.quality_threshold,
            pool_mode=cfg.pool_mode,
            path=self.replay_path,
        )

    def _plane(self) -> tuple[torch.device, torch.dtype]:
        return self.bank.plane_device, self.bank.plane_dtype

    def _cast(self, tensor: torch.Tensor) -> torch.Tensor:
        device, dtype = self._plane()
        return tensor.detach().to(device=device, dtype=dtype)

    def _target_for(
        self, text: str, tap: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ask the teacher what this scene should condition to, in bank plane."""
        if self.teacher is None:
            raise JitSynthesisError("no teacher is loaded, so there is nothing to distill toward")
        cond, pooled = self.teacher.encode(str(text), tap)
        return self._cast(cond), self._cast(pooled)

    def _build_pairs(
        self, bootstrap_prompts: Iterable[Any] | None = None
    ) -> list[ScenePair]:
        """Current scene first, then remembered rows (or bootstrap seed prompts)."""
        cfg = self.config
        assert self.h_pre is not None
        cond, pooled = self._target_for(self.prompt, self.h_pre)
        self.teacher_target = (cond, pooled)
        pairs = [ScenePair(tap=self.h_pre, cond=cond, pooled=pooled)]
        if self.mode == MODE_BOOTSTRAP:
            for raw in bootstrap_prompts or ():
                sentence = str(raw)
                seed_tap = synthetic_tap(sentence, dim=cfg.anchor_dim)
                seed_cond, seed_pooled = self._target_for(sentence, seed_tap)
                pairs.append(
                    ScenePair(
                        tap=seed_tap,
                        cond=seed_cond,
                        pooled=seed_pooled,
                        source="bootstrap",
                    )
                )
        elif self.mode == MODE_EVOLVE:
            for item in self.replay.replay_batch(cfg.replay_batch):
                tap = item.hidden_pre
                if (
                    isinstance(item.target_prompt_embeds, torch.Tensor)
                    and isinstance(item.target_pooled, torch.Tensor)
                ):
                    pair_cond, pair_pooled = self._cast(item.target_prompt_embeds), self._cast(
                        item.target_pooled
                    )
                else:
                    pair_cond, pair_pooled = self._target_for(item.prompt, tap)
                pairs.append(
                    ScenePair(
                        tap=tap,
                        cond=pair_cond,
                        pooled=pair_pooled,
                        h_post=item.hidden_post,
                        source="replay",
                    )
                )
        return pairs

    @staticmethod
    def _step_batch(pairs: Sequence[ScenePair], step: int) -> list[ScenePair]:
        """Current scene plus one rotating extra, so a step stays bounded."""
        head = pairs[0]
        if len(pairs) < 2:
            return [head]
        return [head, pairs[1 + (int(step) % (len(pairs) - 1))]]

    def _train(
        self,
        steps: int,
        pairs: Sequence[ScenePair],
        *,
        stage: str,
        h_post: torch.Tensor | None = None,
    ) -> list[dict[str, Any]]:
        """``L_clip`` + optional ``L_think`` + router distill, one guarded step N times."""
        cfg = self.config
        if int(steps) <= 0 or not pairs:
            return []
        # ``train_slots`` already holds clone indices; the bank re-resolves its
        # argument as a slot spec, so hand it the unambiguous slot keys instead.
        params = self.bank.trainable_parameters(self.train_keys)
        if not params:
            self._note(f"nothing trainable for stage {stage}")
            return []
        optimizer = torch.optim.Adam(params, lr=float(cfg.lr))
        guard = JitGuard(self.bank, optimizer, max_grad_norm=cfg.max_grad_norm)
        if stage == "stage_a1":
            self.guard_a1 = guard
        else:
            self.guard_a2 = guard
        rows: list[dict[str, Any]] = []
        for step in range(int(steps)):
            if stage == "stage_a1" and (
                self._cancel.is_set() or self._think_done.is_set()
            ):
                self._note(f"stage A-1 cut short at step {step} of {int(steps)}")
                break
            batch = self._step_batch(pairs, step)
            total: torch.Tensor | None = None
            terms = 0
            cos_cond = cos_pooled = think_sum = 0.0
            for index, pair in enumerate(batch):
                feed_post = h_post if (index == 0 and h_post is not None) else pair.h_post
                for clone in self.train_slots:
                    out = self.bank.condition(clone, pair.tap)
                    clip_row = clip_distill_loss(
                        out["prompt_embeds"], pair.cond, out["pooled"], pair.pooled
                    )
                    term = float(cfg.clip_weight) * clip_row["loss"]
                    cos_cond += clip_row["cos_cond"]
                    cos_pooled += clip_row["cos_pooled"]
                    if feed_post is not None and float(cfg.think_weight) > 0.0:
                        think_row = think_distill_loss(out["hidden_tilde_batched"], feed_post)
                        term = term + float(cfg.think_weight) * think_row["loss"]
                        think_sum += float(think_row["loss"].detach().item())
                    term = term + float(cfg.router_weight) * router_distill_loss(
                        self.bank, pair.tap, self.train_slots
                    )
                    total = term if total is None else total + term
                    terms += 1
            if total is None:
                break
            row = guard.step(total / max(1, terms))
            n = max(1, terms)
            row.update(
                {
                    "stage": stage,
                    "step": int(step),
                    "cos_cond": round(cos_cond / n, 6),
                    "cos_pooled": round(cos_pooled / n, 6),
                    "loss_think": round(think_sum / n, 6),
                    "n_slots": len(self.train_slots),
                }
            )
            rows.append(row)
            self.loss_curve.append(row)
            if stage == "stage_a1":
                # a worker polls this while the vessel is still thinking, so the
                # counter has to move with every accepted step, not at the end
                self.stage_a1_steps = len(rows)
        return rows

    # ------------------------------------------------------- stage A-1 (think)
    def _stage_a1(self) -> None:
        """Run the pre-think distill; a worker thread must never die silently."""
        started = time.perf_counter()
        try:
            self.stage_a1_steps = len(self._train(self._a1_steps, self._pre_pairs, stage="stage_a1"))
        except Exception as exc:  # pragma: no cover - only a real bug reaches here
            self._a1_error = f"{type(exc).__name__}: {exc}"
            self._note(f"stage A-1 stopped early: {self._a1_error}")
        finally:
            self.stage_a1_sec = round(time.perf_counter() - started, 6)

    def start_pre_evolve(
        self,
        h_pre: Any,
        user_prompt: str,
        cold_experts: Iterable[Any] | None = None,
        bootstrap_prompts: Iterable[Any] | None = None,
        *,
        threaded: bool = True,
        force_mode: str | None = None,
    ) -> dict[str, Any]:
        """Open phase A and start training while the LLM is still thinking.

        Returns as soon as the mode is decided and (for ``bootstrap`` /
        ``evolve``) the teacher is on the card; the distill itself then runs in
        a daemon thread that re-checks the cancel / ``h_post`` flags at every
        step boundary, so a short think trims it instead of killing it.
        """
        if self.stage != STAGE_NEW:
            raise JitSynthesisError(
                f"a session pre-evolves exactly once, it is already {self.stage!r}"
            )
        cfg = self.config
        batched, provenance = normalize_hidden(h_pre, dim=cfg.anchor_dim)
        limit = cfg.max_pre_tap_tokens
        if limit is not None and int(batched.shape[1]) > int(limit):
            batched = batched[:, -int(limit) :, :]
            self._note(f"prefill tap trimmed to its last {int(limit)} tokens")
        with self._lock:
            self.h_pre = batched
            self.tap_provenance = provenance
            self.prompt = str(user_prompt or "")
            self.train_slots = self.bank.slots_for(cold_experts)
            self.train_keys = [self.bank.slots[i].key for i in self.train_slots]
            self.decision = self.replay.decide(
                batched, skip_threshold=cfg.skip_threshold, force=force_mode
            )
            self.mode = str(self.decision.mode)
            self.primary = int(self.bank.route(batched)["primary"])
        if self.mode == MODE_DIRECT:
            self.clip_skipped = True
            self.stage = STAGE_PRE_DONE
            self.teacher_blend = teacher_blend_for(
                None, self.mode, blend_low=cfg.blend_low, blend_high=cfg.blend_high
            )
            self._note("scene already known and the last distill cleared the bar: phase A skipped")
            return self.report()
        steps = int(cfg.bootstrap_steps if self.mode == MODE_BOOTSTRAP else cfg.evolve_steps)
        self.teacher = self._teacher_factory()
        self.teacher_backend = str(getattr(self.teacher, "backend", cfg.teacher))
        self.clip_loaded = True
        self.clip_tensors_read = int(getattr(self.teacher, "tensors_read", 0) or 0)
        self.n_clip_in_checkpoint = int(getattr(self.teacher, "n_clip_tensors", 0) or 0)
        with self._lock:
            self._pre_pairs = self._build_pairs(bootstrap_prompts)
        self._a1_steps = steps
        self._a1_open = time.perf_counter()
        if steps <= 0:
            self.stage = STAGE_PRE_DONE
            self._note("stage A-1 asked for zero steps")
            return self.report()
        if threaded:
            self._threaded = True
            self._thread = threading.Thread(
                target=self._stage_a1, name="xmoe-jit-stage-a1", daemon=True
            )
            self.stage = STAGE_PRE_RUNNING
            self._thread.start()
        else:
            self._stage_a1()
            self.stage = STAGE_PRE_DONE
        return self.report()

    def pre_running(self) -> bool:
        """True while the stage A-1 thread is still distilling."""
        return self.stage == STAGE_PRE_RUNNING and bool(
            self._thread is not None and self._thread.is_alive()
        )

    def notify_think_done(self, h_post: Any = None) -> dict[str, Any]:
        """Tell a running stage A-1 that the vessel settled; it stops at the
        next step boundary."""
        if h_post is not None:
            self.h_post = normalize_hidden(h_post, dim=self.config.anchor_dim)[0]
        self._think_done.set()
        return {"stage": self.stage, "think_done": True, "stage_a1_steps": self.stage_a1_steps}

    # ------------------------------------------------------ stage A-2 (finish)
    def _release_teacher(self) -> float:
        """Drop CLIP right now -- phase B must never share the card with it."""
        started = time.perf_counter()
        if self.teacher is not None:
            try:
                self.teacher.close()
            except Exception as exc:  # pragma: no cover - close must not block
                self._note(f"teacher close() raised: {exc}")
            self.clip_tensors_read = int(getattr(self.teacher, "tensors_read", 0) or 0)
            self.teacher = None
        gc.collect()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        return round(time.perf_counter() - started, 6)

    def finish_evolve(
        self,
        h_post: Any = None,
        final_prompt: str = "",
        negative_prompt: str = "",
    ) -> dict[str, Any]:
        """Stop A-1, land the settled scene, free CLIP, persist the RW state."""
        if self.stage not in (STAGE_PRE_RUNNING, STAGE_PRE_DONE):
            raise JitSynthesisError(
                f"finish_evolve needs a pre-evolved session, it is {self.stage!r}"
            )
        cfg = self.config
        if self._thread is not None:
            self._cancel.set()
            self._thread.join(timeout=JOIN_TIMEOUT_S)
            if self._thread.is_alive():
                self._note("stage A-1 outlived the join timeout, its last accepted step stands")
            else:
                self.stage = STAGE_PRE_DONE
            if self._a1_open:
                self.think_window_sec = round(time.perf_counter() - self._a1_open, 6)
        a2_started = time.perf_counter()
        if self._a1_error:
            self._note(f"stage A-1 ended with an error: {self._a1_error}")
        if h_post is not None:
            self.h_post = normalize_hidden(h_post, dim=cfg.anchor_dim)[0]
        self._think_done.set()
        if self.negative_prompt or negative_prompt:
            self.negative_prompt = str(negative_prompt or self.negative_prompt)

        if self.teacher is None:
            self.stage_a2_steps = 0
            self._note("no teacher was ever loaded, so stage A-2 has nothing to finish")
        else:
            settled = str(final_prompt or "").strip()
            if settled and settled != self.prompt:
                self._note(f"prompt settled from {self.prompt!r} to {settled!r}")
                self.prompt = settled
            pairs = self._build_pairs(None)
            rows = self._train(
                cfg.finish_steps, pairs, stage="stage_a2", h_post=self.h_post
            )
            self.stage_a2_steps = len(rows)
            assert self.teacher_target is not None
            with torch.no_grad():
                out = self.bank.condition(self.primary, self.h_pre)
                measured = clip_distill_loss(
                    out["prompt_embeds"],
                    self.teacher_target[0],
                    out["pooled"],
                    self.teacher_target[1],
                )
            self.eval_cos = float(measured["cos_cond"])
            self.eval_cos_pooled = float(measured["cos_pooled"])
            self._release_teacher()
        self.teacher_blend = teacher_blend_for(
            self.eval_cos, self.mode, blend_low=cfg.blend_low, blend_high=cfg.blend_high
        )
        for clone in self.train_slots:
            self.bank.observe(clone, self.h_pre, rate=cfg.router_observe_rate)
        self.persisted = self._persist()
        self.stage = STAGE_FINISHED
        self.stage_a2_sec = round(time.perf_counter() - a2_started, 6)
        return self.report()

    def _persist(self) -> dict[str, Any]:
        """Save RW bank + replay buffer atomically; never a partial file."""
        cfg = self.config
        if not cfg.persist:
            return {"written": False, "reason": "persist is off"}
        if self.state_dir is None:
            return {"written": False, "reason": f"no {STATE_DIR_ENV} or rw_state_dir given"}
        assert self.h_pre is not None
        self.bank.bump_version()
        self.replay.record_quality(self.eval_cos)
        target_cond, target_pooled = (
            self.teacher_target if self.teacher_target is not None else (None, None)
        )
        self.replay.add(
            JitExperience(
                hidden_pre=self.h_pre,
                target_prompt_embeds=target_cond,
                target_pooled=target_pooled,
                hidden_post=self.h_post,
                prompt=self.prompt,
                cold_ids=list(self.train_keys),
                meta={
                    "mode": self.mode,
                    "eval_cos": self.eval_cos,
                    "rw_version": int(self.bank.rw_version),
                    "prompt_hash": prompt_hash(self.prompt),
                },
            )
        )
        bank_file = self.bank.save(self.bank_path)
        replay_file = self.replay.save(self.replay_path)
        return {
            "written": True,
            "rw_version": int(self.bank.rw_version),
            "bank_bytes": int(Path(bank_file).stat().st_size),
            "replay_bytes": int(Path(replay_file).stat().st_size),
            "bank": bank_file.name,
            "replay": replay_file.name,
        }

    # ---------------------------------------------------------------- abort
    def abort(self, *, reason: str = "") -> dict[str, Any]:
        """Drop everything the draw will not need; nothing is written back."""
        if self.stage in (STAGE_RENDERED, STAGE_FINISHED):
            raise JitSynthesisError(
                f"the turn already reached {self.stage!r}, there is nothing to abort"
            )
        self._cancel.set()
        if self._thread is not None:
            self._thread.join(timeout=JOIN_TIMEOUT_S)
        self._release_teacher()
        if reason:
            self._note(f"aborted: {reason}")
        else:
            self._note("aborted by the caller")
        self.stage = STAGE_ABORTED
        return self.report()

    # ------------------------------------------------------- stage B (the draw)
    def _vae_down_factor(self, vae: Any) -> int:
        config = getattr(vae, "config", None) or {}
        blocks = config.get("block_out_channels") if isinstance(config, Mapping) else None
        if blocks:
            return 2 ** (len(blocks) - 1)
        return 8

    def render(
        self,
        width: int | None = None,
        height: int | None = None,
        steps: int | None = None,
        cfg_scale: float | None = None,
        seed: int | None = None,
        out_png: str | None = None,
    ) -> dict[str, Any]:
        """Draw with the RW conditioning alone -- no CLIP tensor is read here."""
        if self.stage not in (STAGE_FINISHED, STAGE_RENDERED):
            raise JitSynthesisError(
                f"render needs a finished phase A, the session is {self.stage!r}"
            )
        cfg = self.config
        started = time.perf_counter()
        side_px = int(width if width is not None else cfg.width)
        side_h = int(height if height is not None else cfg.height)
        n_steps = int(steps if steps is not None else cfg.steps)
        guidance = float(cfg_scale if cfg_scale is not None else cfg.cfg_scale)
        turn_seed = int(seed if seed is not None else cfg.seed)
        target = Path(out_png if out_png else cfg.out_png)

        loader = self.unet_loader or R.load_sdxl_unet_only
        handle = loader(cfg.checkpoint, device=cfg.device, dtype=self.core_dtype)
        spec = handle.spec
        if int(spec.ctx_dim) != int(cfg.prompt_dim):
            raise JitSynthesisError(
                f"the RW bridge emits {cfg.prompt_dim}-wide conditioning but this UNet "
                f"cross-attends to {spec.ctx_dim}; set prompt_dim to match the checkpoint"
            )

        vae = None
        if cfg.decode_vae:
            try:
                vae_loader = self.vae_loader or R.load_sdxl_vae_only
                vae = vae_loader(cfg.checkpoint, device=cfg.device, dtype=self.core_dtype)
            except (R.RuntimeLoadError, OSError, RuntimeError) as exc:
                self._note(f"VAE unavailable, the PNG will be the latent plane: {exc}")
                vae = None
        down_factor = self._vae_down_factor(vae) if vae is not None else 8
        latent_side = int(cfg.latent_side) if cfg.latent_side else max(1, side_px // down_factor)

        assert self.h_pre is not None
        with torch.no_grad():
            out = self.bank.condition(self.primary, self.h_pre)
        cond = out["prompt_embeds"]
        pooled = out["pooled"]
        blend = float(self.teacher_blend)
        if blend > 0.0 and self.teacher_target is not None:
            keep = 1.0 - blend
            cond = keep * cond + blend * self.teacher_target[0].to(cond.dtype)
            pooled = keep * pooled + blend * self.teacher_target[1].to(pooled.dtype)
        uncond = (torch.zeros_like(cond), torch.zeros_like(pooled))

        gen = torch.Generator()
        gen.manual_seed(_text_seed(f"{side_px}x{side_h}", salt="time_ids"))
        time_ids = (torch.randn(1, int(R.TIME_IDS_DIM), generator=gen) * 0.1).to(
            device=pooled.device, dtype=pooled.dtype
        )
        added = {"text_embeds": pooled, "time_ids": time_ids}
        uncond_added = {"text_embeds": uncond[1], "time_ids": time_ids}

        def model_fn(sample: torch.Tensor, timestep: torch.Tensor, index: int) -> torch.Tensor:
            return handle.model(sample, timestep, cond, added)

        def uncond_fn(sample: torch.Tensor, timestep: torch.Tensor, index: int) -> torch.Tensor:
            return handle.model(sample, timestep, uncond[0], uncond_added)

        latents, trace = sampler_mod.run_sampler(
            model_fn,
            shape=(1, int(spec.in_channels), latent_side, latent_side),
            uncond_fn=uncond_fn if guidance != 1.0 else None,
            guidance_scale=guidance,
            num_steps=n_steps,
            sampler=cfg.sampler,
            seed=turn_seed,
            device=cfg.device,
            dtype=self.core_dtype,
        )
        if vae is not None:
            image = vae.decode(latents, rescale=True)
        else:
            image = latents
        row = png_io.write_png(target, image, value_range="tanh")
        self.png = row
        self.render_row = {
            "ok": bool(row.get("ok")),
            "path": str(target),
            "draw_size": [side_px, side_h],
            "latent_side": int(latent_side),
            "vae_down_factor": int(down_factor),
            "steps": n_steps,
            "cfg_scale": guidance,
            "sampler": cfg.sampler,
            "seed": turn_seed,
            "decode_vae": vae is not None,
            "teacher_blend": blend,
            "clip_tensors_read_in_stage_b": int(getattr(self.teacher, "tensors_read", 0) or 0)
            if self.teacher is not None
            else 0,
            "unet": {
                "n_tensors": int(handle.n_tensors),
                "weight_bytes": int(handle.weight_bytes),
                "in_channels": int(spec.in_channels),
                "ctx_dim": int(spec.ctx_dim),
            },
            "trace": {
                key: value
                for key, value in dict(trace).items()
                if isinstance(value, (int, float, str, bool))
            },
        }
        self.stage = STAGE_RENDERED
        self.stage_b_sec = round(time.perf_counter() - started, 6)
        return self.report()

    # ------------------------------------------------------------------ report
    def _loss_span(self) -> tuple[float | None, float | None, float | None]:
        """First / last accepted loss and how far it fell, in percent."""
        seen = [
            float(row["loss"])
            for row in self.loss_curve
            if row.get("refused", "") == "" and math.isfinite(float(row.get("loss", "nan")))
        ]
        if not seen:
            return None, None, None
        first, last = seen[0], seen[-1]
        drop = None
        if first > 0.0:
            drop = round(100.0 * (first - last) / first, 3)
        return round(first, 6), round(last, 6), drop

    def report(self) -> dict[str, Any]:
        """The whole turn as one JSON-ready row, metrics the caller must see."""
        cfg = self.config
        first, last, drop = self._loss_span()
        # A [T, N] tap is stored batched, so the shape summary is re-labelled with
        # the layout the vessel actually sent -- the caller wants to know its own
        # sequence survived, not what the bank padded it to.
        sequence = {}
        if self.h_pre is not None:
            sequence = sequence_shapes(self.h_pre, dim=cfg.anchor_dim)
            if self.tap_provenance:
                sequence["layout"] = str(self.tap_provenance.get("layout", sequence["layout"]))
                sequence["input_shape"] = list(
                    self.tap_provenance.get("input_shape", sequence["input_shape"])
                )
        router_now = {}
        if self.h_pre is not None:
            try:
                row = self.bank.route(self.h_pre)
                router_now = {
                    "primary": row["primary"],
                    "primary_slot": row["primary_slot"],
                    "active": row["active"],
                    "n_active": row["n_active"],
                    "max_gate": row["max_gate"],
                }
            except ColdCloneError as exc:  # pragma: no cover - report must not raise
                router_now = {"error": str(exc)}
        return {
            "mode": self.mode,
            "state": self.stage,
            "clip_loaded": bool(self.clip_loaded),
            "clip_skipped": bool(self.clip_skipped),
            "clip_tensors_read": int(self.clip_tensors_read),
            "n_clip_in_checkpoint": int(self.n_clip_in_checkpoint),
            "teacher_backend": self.teacher_backend or cfg.teacher,
            "teacher_open": self.teacher is not None,
            "teacher_blend": float(self.teacher_blend),
            "eval_cos": self.eval_cos,
            "eval_cos_pooled": self.eval_cos_pooled,
            "rw_version": int(self.bank.rw_version),
            "cold_slots_used": len(self.train_keys),
            "cold_slot_keys": list(self.train_keys),
            "primary_slot": self.bank.slots[self.primary].key if self.train_slots else "",
            "stage_a1_steps": int(self.stage_a1_steps),
            "stage_a1_sec": float(self.stage_a1_sec),
            "stage_a2_steps": int(self.stage_a2_steps),
            "stage_a2_sec": float(self.stage_a2_sec),
            "stage_b_sec": float(self.stage_b_sec),
            "phase_a_sec": round(float(self.stage_a1_sec) + float(self.stage_a2_sec), 6),
            "phase_b_sec": float(self.stage_b_sec),
            "think_window_sec": float(self.think_window_sec),
            "overlapped_with_think": bool(
                self._threaded and self.stage_a1_steps > 0 and self.think_window_sec > 0.0
            ),
            "sequence": sequence,
            "decision": self.decision.as_dict() if self.decision is not None else None,
            "replay": self.replay.stats(),
            "router": router_now,
            "guard_stage_a1": self.guard_a1.report() if self.guard_a1 else {},
            "guard_stage_a2": self.guard_a2.report() if self.guard_a2 else {},
            "loss_first": first,
            "loss_last": last,
            "loss_drop_pct": drop,
            "n_loss_rows": len(self.loss_curve),
            "stage_a1_error": self._a1_error,
            "png": self.png,
            "render": self.render_row,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "phase_a_budget_gib": PHASE_A_BUDGET_GIB,
            "phase_b_budget_gib": PHASE_B_BUDGET_GIB,
            "cuda_mem": cuda_mem_mib(),
            "core_dtype": str(self.core_dtype),
            "core_dtype_selection": self.core_dtype_selection,
            "persisted": dict(self.persisted),
            "bank_file": self.bank_path.name if self.bank_path is not None else "",
            "checkpoint": Path(cfg.checkpoint).name if str(cfg.checkpoint or "") else "",
            "notes": list(self.notes),
        }


__all__ = [
    "BLEND_HIGH_COS",
    "BLEND_LOW_COS",
    "CHECKPOINT_ENV",
    "DEFAULT_BOOTSTRAP_STEPS",
    "DEFAULT_CLIP_WEIGHT",
    "DEFAULT_EVOLVE_STEPS",
    "DEFAULT_FINISH_STEPS",
    "DEFAULT_LR",
    "DEFAULT_MAX_GRAD_NORM",
    "DEFAULT_ROUTER_OBSERVE_RATE",
    "DEFAULT_ROUTER_WEIGHT",
    "DEFAULT_THINK_WEIGHT",
    "JOIN_TIMEOUT_S",
    "JitGuard",
    "JitSynthesisConfig",
    "JitSynthesisError",
    "JitSynthesisSession",
    "MODE_BOOTSTRAP",
    "MODE_DIRECT",
    "MODE_EVOLVE",
    "PHASE_A_BUDGET_GIB",
    "PHASE_B_BUDGET_GIB",
    "R_STATE_FILENAME",
    "REPLAY_STATE_FILENAME",
    "STAGE_ABORTED",
    "STAGE_FINISHED",
    "STAGE_NEW",
    "STAGE_PRE_DONE",
    "STAGE_PRE_RUNNING",
    "STAGE_RENDERED",
    "STATE_DIR_ENV",
    "ScenePair",
    "TEACHER_BACKENDS",
    "TEACHER_CLIP_L",
    "TEACHER_OPEN_CLIP_G",
    "TEACHER_SYNTHETIC",
    "ExternalClipTeacher",
    "SyntheticCondTeacher",
    "align_pair",
    "build_teacher",
    "clip_distill_loss",
    "clip_grads_",
    "count_clip_tensors",
    "cuda_mem_mib",
    "non_finite_parameters",
    "normalize_hidden",
    "prompt_hash",
    "router_distill_loss",
    "row_form",
    "sequence_embedding",
    "sequence_shapes",
    "synthetic_tap",
    "teacher_blend_for",
    "think_distill_loss",
]
