"""Multi-step latent denoising samplers for the RW-VRAM cross-model engine.

The module is deliberately scheduler-math only: it knows nothing about SDXL,
Qwen or the RW arena.  A caller supplies ``model_fn`` (a callable returning an
epsilon estimate) and receives latents plus a per-step trace that the
verification pipeline can turn into a JSON report.

Two samplers are provided:

``euler``     DDIM-style exponential-integrator step (``eta`` noise term).
``euler_a``   DDPM posterior ("Euler Ancestral") step.

Both land exactly on the predicted ``x0`` on the final step because the
effective step noise ``beta`` is derived from the alpha-bar ratio
(``1 - ab_t / ab_prev``) rather than from the training beta table.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

__all__ = [
    "SamplerError",
    "DEFAULT_TOTAL_TIMESTEPS",
    "SAMPLERS",
    "betas_linear",
    "betas_scaled_linear",
    "alphas_cumprod",
    "default_schedule",
    "timestep_span",
    "alpha_bar_at",
    "beta_between",
    "x0_from_eps",
    "classifier_free_guidance",
    "euler_step",
    "euler_ancestral_step",
    "run_sampler",
]

DEFAULT_TOTAL_TIMESTEPS = 1000
SAMPLERS = ("euler", "euler_a")


class SamplerError(ValueError):
    """Raised for inconsistent sampler arguments or schedules."""


# ---------------------------------------------------------------------------
# noise schedule
# ---------------------------------------------------------------------------


def _beta_range(n: int, start: float, end: float) -> None:
    """Shared argument contract for every beta table in this module."""
    if n < 1:
        raise SamplerError(f"beta count must be >= 1, got {n}")
    if not 0.0 <= start < end <= 1.0:
        raise SamplerError(f"invalid beta range: {start!r} .. {end!r}")


def betas_linear(
    n: int = DEFAULT_TOTAL_TIMESTEPS,
    start: float = 0.00085,
    end: float = 0.012,
) -> List[float]:
    """Straight line from ``start`` to ``end`` (kept for existing callers).

    This is the shape the very first diffusers releases shipped, and a handful
    of tests and reports read it as a reference.  It is *not* what an SDXL
    checkpoint was trained with -- see :func:`betas_scaled_linear`.
    """
    _beta_range(n, start, end)
    step = (end - start) / (n - 1) if n > 1 else 0.0
    return [start + step * i for i in range(n)]


def betas_scaled_linear(
    n: int = DEFAULT_TOTAL_TIMESTEPS,
    start: float = 0.00085,
    end: float = 0.012,
) -> List[float]:
    """The SDXL/DDPM schedule: ``linspace(sqrt(start), sqrt(end), n) ** 2``.

    diffusers builds it in :meth:`DDPMScheduler.set_timesteps_from_scratch` as
    ``torch.linspace(beta_start**0.5, beta_end**0.5, num_train_timesteps) ** 2``
    and every SDXL training run -- the Illustrious / Pony family included -- used
    exactly that, so a drawn picture is only comparable to a reference render
    when the beta table matches it entry for entry.  The square bends the curve
    down at low t (``beta[0]`` is still ``start`` exactly, ``beta[999]`` is still
    ``end``) which is where a 30-step Euler walk spends most of its signal.
    """
    _beta_range(n, start, end)
    if n == 1:
        return [float(start)]
    lo, hi = start**0.5, end**0.5
    step = (hi - lo) / (n - 1)
    return [(lo + step * i) ** 2 for i in range(n)]


def alphas_cumprod(betas: Sequence[float]) -> List[float]:
    """Cumulative product of ``1 - beta`` for each entry of ``betas``."""
    out: List[float] = []
    acc = 1.0
    for beta in betas:
        if not 0.0 <= beta < 1.0:
            raise SamplerError(f"beta out of range: {beta!r}")
        acc *= 1.0 - beta
        out.append(acc)
    return out


def default_schedule(n: int = DEFAULT_TOTAL_TIMESTEPS) -> List[float]:
    """Ready to use alpha-bar table with the SDXL defaults.

    ``scaled_linear`` is the schedule the checkpoint was trained on, so this is
    the one every SDXL draw path (``jit_synthesis.render`` included) consumes.
    """
    return alphas_cumprod(betas_scaled_linear(n))


def timestep_span(
    num_steps: int,
    *,
    total_timesteps: int = DEFAULT_TOTAL_TIMESTEPS,
) -> List[int]:
    """Descending visited timesteps plus the terminating sentinel ``-1``.

    The returned list has ``num_steps + 1`` entries: the model is evaluated at
    ``span[i]`` and stepped onto ``span[i + 1]``.  ``-1`` means "clean latent"
    (alpha-bar of 1.0), so the last step denoises straight to ``x0``.
    """
    if num_steps < 1:
        raise SamplerError(f"num_steps must be >= 1, got {num_steps}")
    if total_timesteps < num_steps:
        raise SamplerError(
            f"total_timesteps ({total_timesteps}) must be >= num_steps ({num_steps})"
        )
    stride = total_timesteps // num_steps
    span = [total_timesteps - 1 - stride * i for i in range(num_steps)]
    span.append(-1)
    return span


def alpha_bar_at(schedule: Sequence[float], t: int) -> float:
    """Alpha-bar for grid index ``t``; ``t < 0`` is the fully clean latent."""
    if t < 0:
        return 1.0
    if t >= len(schedule):
        raise SamplerError(f"timestep {t} outside schedule of length {len(schedule)}")
    return float(schedule[t])


def beta_between(schedule: Sequence[float], t: int, prev: int) -> float:
    """Effective step noise ``1 - ab_t / ab_prev`` clipped to ``[0, 1]``."""
    ab_t = alpha_bar_at(schedule, t)
    ab_prev = alpha_bar_at(schedule, prev)
    if ab_prev <= 0.0:
        raise SamplerError(f"alpha-bar at prev ({prev}) is not positive")
    return min(1.0, max(0.0, 1.0 - ab_t / ab_prev))


# ---------------------------------------------------------------------------
# tensor helpers
# ---------------------------------------------------------------------------


def x0_from_eps(x: torch.Tensor, eps: torch.Tensor, ab_t: float) -> torch.Tensor:
    """Invert ``x_t = sqrt(ab) x0 + sqrt(1-ab) eps`` for ``x0``."""
    if not 0.0 < ab_t <= 1.0:
        raise SamplerError(f"alpha-bar must be in (0, 1], got {ab_t}")
    root = math.sqrt(ab_t)
    return (x - math.sqrt(1.0 - ab_t) * eps) / root


def classifier_free_guidance(
    eps_uncond: torch.Tensor,
    eps_cond: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """``eps_uncond + scale * (eps_cond - eps_uncond)``."""
    if eps_uncond.shape != eps_cond.shape:
        raise SamplerError(
            f"CFG shape mismatch: {tuple(eps_uncond.shape)} vs {tuple(eps_cond.shape)}"
        )
    if scale == 1.0:
        return eps_cond
    return eps_uncond + float(scale) * (eps_cond - eps_uncond)


def euler_step(
    x: torch.Tensor,
    eps: torch.Tensor,
    *,
    ab_t: float,
    ab_prev: float,
    eta: float = 0.0,
    noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """DDIM/exponential-integrator step (``eta = 0`` is deterministic)."""
    if not 0.0 < ab_prev <= 1.0:
        raise SamplerError(f"previous alpha-bar must be in (0, 1], got {ab_prev}")
    x0 = x0_from_eps(x, eps, ab_t)
    beta = min(1.0, max(0.0, 1.0 - ab_t / ab_prev))
    variance = max(0.0, (1.0 - ab_prev) / (1.0 - ab_t) * beta) if ab_t < 1.0 else 0.0
    sigma = float(eta) * math.sqrt(variance)
    direction = math.sqrt(max(0.0, 1.0 - ab_prev - sigma * sigma))
    prev = math.sqrt(ab_prev) * x0 + direction * eps
    if sigma > 0.0:
        if noise is None:
            raise SamplerError("noise required when eta > 0")
        prev = prev + sigma * noise
    return prev


def euler_ancestral_step(
    x: torch.Tensor,
    eps: torch.Tensor,
    *,
    ab_t: float,
    ab_prev: float,
    beta: float,
    noise: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """DDPM posterior step (``ab_prev == 1`` lands exactly on the ``x0`` estimate)."""
    if not 0.0 < ab_prev <= 1.0:
        raise SamplerError(f"previous alpha-bar must be in (0, 1], got {ab_prev}")
    if not 0.0 <= beta <= 1.0:
        raise SamplerError(f"beta must be in [0, 1], got {beta}")
    x0 = x0_from_eps(x, eps, ab_t)
    denom = 1.0 - ab_t
    if denom <= 0.0:
        sigma = 0.0
    else:
        sigma = math.sqrt(max(0.0, beta * (1.0 - ab_prev) / denom))
    coef_x0 = math.sqrt(ab_prev) * beta / denom if denom > 0.0 else 1.0
    coef_x = math.sqrt(max(0.0, 1.0 - ab_prev - sigma * sigma))
    prev = coef_x0 * x0 + coef_x * x
    if noise is not None and sigma > 0.0:
        prev = prev + sigma * noise
    return prev


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def _resolve_dtype(dtype: Optional[object]) -> torch.dtype:
    if dtype is None:
        return torch.float32
    if isinstance(dtype, torch.dtype):
        return dtype
    text = str(dtype).strip().lower()
    table = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
    }
    if text not in table:
        raise SamplerError(f"unsupported dtype: {dtype!r}")
    return table[text]


def _randn(
    shape: Sequence[int],
    generator: Optional[torch.Generator],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.randn(tuple(shape), generator=generator, dtype=torch.float32).to(
        device=device, dtype=dtype
    )


def _is_finite(tensor: torch.Tensor) -> bool:
    return bool(torch.isfinite(tensor).all())


def run_sampler(
    model_fn: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor],
    *,
    shape: Sequence[int],
    uncond_fn: Optional[Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]] = None,
    guidance_scale: float = 1.0,
    schedule: Optional[Sequence[float]] = None,
    num_steps: int = 20,
    sampler: str = "euler",
    seed: int = 0,
    device: str = "cpu",
    dtype: Optional[object] = None,
    initial_latent: Optional[torch.Tensor] = None,
    clip_x0: bool = False,
    clip_min: float = -1.0,
    clip_max: float = 1.0,
    generator: Optional[torch.Generator] = None,
    eta: float = 0.0,
    callback: Optional[Callable[[int, int, torch.Tensor, Dict[str, float]], None]] = None,
) -> Tuple[torch.Tensor, Dict[str, object]]:
    """Run the full denoise loop and return ``(latents, trace)``.

    ``model_fn(sample, timestep, index)`` must return an epsilon estimate with
    the same shape as ``sample``.  ``timestep`` is a ``(batch,)`` tensor on the
    sample device holding the grid index on the usual 0..999 scale.
    """
    if sampler not in SAMPLERS:
        raise SamplerError(f"unknown sampler {sampler!r}, expected one of {SAMPLERS}")
    if len(shape) != 4:
        raise SamplerError(f"latent shape must be (B, C, H, W), got {tuple(shape)}")

    sched = list(schedule) if schedule is not None else default_schedule()
    span = timestep_span(num_steps, total_timesteps=len(sched))
    target_dtype = _resolve_dtype(dtype)
    dev = torch.device(device)
    if generator is not None:
        gen = generator
    else:
        gen = torch.Generator(device="cpu")
        # The reported seed must be the seed that was actually used, otherwise a
        # caller passing --seed cannot reproduce a PNG run.
        gen.manual_seed(int(seed))

    if initial_latent is None:
        x = _randn(shape, gen, dev, target_dtype)
    else:
        x = initial_latent.to(device=dev, dtype=target_dtype)
        if tuple(x.shape) != tuple(int(s) for s in shape):
            raise SamplerError(
                f"initial_latent shape {tuple(x.shape)} != requested {tuple(int(s) for s in shape)}"
            )

    batch = int(x.shape[0])
    use_cfg = guidance_scale != 1.0 and uncond_fn is not None
    if guidance_scale != 1.0 and uncond_fn is None:
        raise SamplerError("guidance_scale != 1 requires uncond_fn")
    if sampler == "euler_a" and eta != 0.0:
        raise SamplerError("eta is fixed to 0 for the euler_a sampler")

    rows: List[Dict[str, object]] = []
    finite = True
    for index in range(len(span) - 1):
        t = span[index]
        prev = span[index + 1]
        ab_t = alpha_bar_at(sched, t)
        ab_prev = alpha_bar_at(sched, prev)

        timestep = torch.full((batch,), float(t), device=x.device, dtype=x.dtype)
        eps = model_fn(x, timestep, index)
        if use_cfg:
            eps_uncond = uncond_fn(x, timestep, index)
            eps = classifier_free_guidance(eps_uncond, eps, guidance_scale)
        if eps.shape != x.shape:
            raise SamplerError(
                f"model_fn returned shape {tuple(eps.shape)} != latent {tuple(x.shape)}"
            )
        eps = eps.to(device=x.device, dtype=x.dtype)

        if clip_x0:
            x0 = x0_from_eps(x, eps, ab_t).clamp(min=clip_min, max=clip_max)
            eps = (x - math.sqrt(ab_t) * x0) / math.sqrt(1.0 - ab_t)

        if sampler == "euler":
            x = euler_step(x, eps, ab_t=ab_t, ab_prev=ab_prev, eta=eta)
        else:
            beta = beta_between(sched, t, prev)
            noise = _randn(shape, gen, dev, target_dtype) if beta > 0.0 else None
            x = euler_ancestral_step(
                x, eps, ab_t=ab_t, ab_prev=ab_prev, beta=beta, noise=noise
            )

        step_finite = _is_finite(x)
        finite = finite and step_finite
        row = {
            "step": index,
            "t": int(t),
            "t_prev": int(prev),
            "alpha_bar": ab_t,
            "alpha_bar_prev": ab_prev,
            "beta": beta_between(sched, t, prev),
            "latent_max_abs": float(x.abs().max().item()),
            "latent_rms": float(x.pow(2).mean().sqrt().item()),
            "finite": step_finite,
        }
        rows.append(row)
        if callback is not None:
            callback(index, len(span) - 1, x, row)

    trace = {
        "sampler": sampler,
        "num_steps": int(num_steps),
        "total_timesteps": len(sched),
        "timesteps": [int(v) for v in span],
        "guidance_scale": float(guidance_scale),
        "cfg_active": bool(use_cfg),
        "seed": int(seed),
        "device": str(dev),
        "dtype": str(target_dtype),
        "rows": rows,
        "finite": bool(finite),
        "n_non_finite_steps": sum(1 for r in rows if not r["finite"]),
        "final_rms": float(x.pow(2).mean().sqrt().item()),
        "final_max_abs": float(x.abs().max().item()),
    }
    return x, trace
