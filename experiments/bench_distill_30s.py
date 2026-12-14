#!/usr/bin/env python3
"""Thirty seconds per method: which bridge idea is worth shipping into a turn.

The 8002 box proved *what* a distilled conditioning bridge has to reproduce and
left the choice of *how* open.  A live chapter has a clock, not a training run:
whatever teaches the most inside ten seconds is the method worth wiring in, and
"the most" can no longer mean the raw cosine -- a constant every prompt shares
pays that bill while the picture collapses.  So every row here is graded on the
production scorecard, ``delta_cos_*`` and the production gate, on the same pairs
and the same wall-clock budget.

Two modes:

``mode 1`` (default, host only, no card and no server)
    fit each method on a replay buffer -- or on a synthetic bias-heavy fixture --
    and print the comparison table.  Nothing in the output is a prompt or a path.

``mode 2`` (opt-in ``--render``, off by default)
    draw the same scene twice from one fixed adapter -- once from the remembered
    teacher (``blend=1.0``) and once from the distilled bridge (``blend=0.0``) --
    and report PSNR / MAE between the two PNGs.  No LLM synthesis happens here;
    the adapter is the one it was handed.

Run:

    python experiments/bench_distill_30s.py --replay jit_replay.safetensors \
        --baseline empty_baseline.safetensors --budget-s 10 --out-json bench.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import inspect
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(ROOT / "src"), str(ROOT / "experiments" / "comfy_bridge")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import torch  # noqa: E402

from xmoe_rw import distill_bench_methods as bench  # noqa: E402
from xmoe_rw.jit_replay import JitReplayBuffer  # noqa: E402
from xmoe_rw.jit_synthesis import ScenePair  # noqa: E402

#: the wall-clock one method is allowed, and the slice of it held back for scoring
DEFAULT_BUDGET_S = 10.0
DEFAULT_VAL_SPLIT = 0.25

#: the seed a render A/B is pinned to, so the two arms differ by conditioning only
DEFAULT_RENDER_SEED = 424242
DEFAULT_RENDER_STEPS = 20
DEFAULT_RENDER_SAMPLER = "euler"
DEFAULT_GUIDANCE_SCALE = 5.0

TABLE_COLUMNS: tuple[str, ...] = (
    "method",
    "fit_s",
    "train_delta_cos_cond",
    "val_delta_cos_cond",
    "train_delta_cos_pooled",
    "val_delta_cos_pooled",
    "val_delta_rel_mse_cond",
    "top1_retrieval_acc",
)


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_pairs(replay: str | Path) -> list[ScenePair]:
    """Every remembered scene that carries a teacher row, host-side."""
    buffer = JitReplayBuffer.load(replay)
    pairs: list[ScenePair] = []
    for experience in buffer.all():
        cond = experience.target_prompt_embeds
        pooled = experience.target_pooled
        if not isinstance(cond, torch.Tensor) or not isinstance(pooled, torch.Tensor):
            continue
        pairs.append(
            ScenePair(
                tap=experience.hidden_pre,
                cond=cond,
                pooled=pooled,
                h_post=experience.hidden_post,
                source="replay",
                prompt=str(experience.prompt or ""),
            )
        )
    if not pairs:
        raise ValueError("this replay buffer holds no pair with a teacher row")
    return pairs


def load_baseline(path: str | Path | None) -> bench.ConditionBaseline:
    """``T_empty`` from an ``empty_baseline`` file, or an absent baseline."""
    if path is None:
        return bench.ConditionBaseline()
    from safetensors.torch import load_file

    raw = load_file(str(path))
    cond = raw.get("cond")
    pooled = raw.get("pooled")
    return bench.ConditionBaseline(
        cond=cond.to(torch.float32) if isinstance(cond, torch.Tensor) else None,
        pooled=pooled.to(torch.float32) if isinstance(pooled, torch.Tensor) else None,
    )


def split_pairs(
    pairs: Sequence[ScenePair], val_split: float = DEFAULT_VAL_SPLIT
) -> tuple[list[ScenePair], list[ScenePair]]:
    """Deterministic interleaved split, so two runs grade the same scenes.

    A random split would make the val column of one run answer to a different
    set of questions than the val column of the next, which is exactly the
    comparison this table exists to make.
    """
    total = len(pairs)
    if total < 2:
        return list(pairs), []
    share = max(0.0, min(0.9, float(val_split)))
    held = max(0, min(int(round(total * share)), total - 1))
    if held == 0:
        return list(pairs), []
    stride = total / held
    wanted = {int(index * stride) for index in range(held)}
    train = [pair for index, pair in enumerate(pairs) if index not in wanted]
    val = [pair for index, pair in enumerate(pairs) if index in wanted]
    return train, val


# --------------------------------------------------------------------------- #
# mode 1: fit, score, compare
# --------------------------------------------------------------------------- #
def _round(value: Any, digits: int = 6) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, digits) if math.isfinite(number) else None


def _fit_kwargs(
    method: Any,
    val: Sequence[ScenePair],
    *,
    budget_s: float,
    device: str,
) -> dict[str, Any]:
    """Only the keywords a method's own ``fit`` accepts, so one loop drives all four.

    The anchored arms can name a held-out half and keep the best weights they saw
    there; the closed form and the shipped bridge have no such knob, and passing
    one they never asked for would be a crash dressed up as a feature.
    """
    kwargs: dict[str, Any] = {"budget_s": float(budget_s), "device": str(device)}
    if len(val) and "holdout" in inspect.signature(method.fit).parameters:
        kwargs["holdout"] = list(val)
    return kwargs


def fit_and_score(
    name: str,
    train: Sequence[ScenePair],
    val: Sequence[ScenePair],
    baseline: bench.ConditionBaseline,
    *,
    budget_s: float,
    device: str = "cpu",
) -> dict[str, Any]:
    """One row of the table: the fit, then the production scorecard on both halves."""
    method = bench.build_method(name)
    report = method.fit(train, baseline, **_fit_kwargs(method, val, budget_s=budget_s, device=device))
    seen = bench.evaluate(method, train, baseline=baseline)
    held = bench.evaluate(method, val, baseline=baseline) if val else {}
    verdict = bench.gate_for(held or seen, bench.distinct_prompts(train))
    return {
        "method": name,
        "fit_s": _round(report.get("fit_s"), 4),
        "steps": int(report.get("steps") or 0),
        "fit_detail": {
            key: (
                _round(value, 6)
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else value
            )
            for key, value in report.items()
            if key not in {"method"}
        },
        "train_delta_cos_cond": seen.get("delta_cos_cond"),
        "val_delta_cos_cond": held.get("delta_cos_cond"),
        "train_delta_cos_pooled": seen.get("delta_cos_pooled"),
        "val_delta_cos_pooled": held.get("delta_cos_pooled"),
        "train_cos_cond": seen.get("cos_cond"),
        "val_cos_cond": held.get("cos_cond"),
        "val_delta_rel_mse_cond": held.get("delta_rel_mse_cond", seen.get("delta_rel_mse_cond")),
        "top1_retrieval_acc": held.get("top1_retrieval_acc", seen.get("top1_retrieval_acc")),
        "gate_passed": bool(verdict.get("passed")),
        "gate_reason": str(verdict.get("reason") or ""),
    }


def format_table(rows: Sequence[dict[str, Any]]) -> str:
    """Fixed-width text table; every value is a number or a method name."""
    cells: list[list[str]] = [list(TABLE_COLUMNS)]
    for row in rows:
        cells.append(
            [str(row.get(column)) if row.get(column) is not None else "-" for column in TABLE_COLUMNS]
        )
    widths = [max(len(cell[column]) for cell in cells) for column in range(len(TABLE_COLUMNS))]
    lines = []
    for number, cell in enumerate(cells):
        lines.append("  ".join(value.ljust(widths[column]) for column, value in enumerate(cell)).rstrip())
        if number == 0:
            lines.append("  ".join("-" * width for width in widths))
    return "\n".join(lines)


def run_mode1(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Fit every requested method inside its budget and print the comparison."""
    if args.synthetic:
        pairs, baseline = bench.synthetic_bias_pairs(
            n_pairs=int(args.pairs),
            d_in=int(args.d_in),
            n_tokens=int(args.n_tokens),
            cond_dim=int(args.cond_dim),
            pooled_dim=int(args.pooled_dim),
            seed=int(args.seed),
        )
    else:
        if not args.replay:
            raise SystemExit("mode 1 needs --replay <file> or --synthetic")
        pairs = load_pairs(args.replay)
        baseline = load_baseline(args.baseline)
    train, val = split_pairs(pairs, float(args.val_split))
    names = list(bench.METHOD_NAMES)
    if args.methods:
        wanted = [name.strip() for name in str(args.methods).split(",") if name.strip()]
        unknown = [name for name in wanted if name not in bench.METHOD_NAMES]
        if unknown:
            raise SystemExit(f"unknown method(s): {', '.join(unknown)}; pick from {', '.join(bench.METHOD_NAMES)}")
        names = wanted

    diagnostics = bench.summarise_pairs(pairs, baseline)
    rows = [
        fit_and_score(name, train, val, baseline, budget_s=float(args.budget_s), device=str(args.device))
        for name in names
    ]
    report = {
        "budget_s": float(args.budget_s),
        "val_split": float(args.val_split),
        "n_train": len(train),
        "n_val": len(val),
        "source": "synthetic" if args.synthetic else str(Path(str(args.replay)).name),
        "baseline_present": bool(baseline.present),
        "diagnostics": diagnostics,
        "methods": rows,
    }
    print("== data diagnostics ==")
    for key, value in diagnostics.items():
        print(f"{key}: {value}")
    print()
    print(f"== method comparison (budget_s={float(args.budget_s):.3g}, train={len(train)}, val={len(val)}) ==")
    print(format_table(rows))
    print()
    print("== production gate (delta_cos on the held-out half) ==")
    for row in rows:
        print(f"{row['method']}: passed={row['gate_passed']} reason={row['gate_reason'] or 'none'}")
    if args.out_json:
        target = Path(str(args.out_json))
        if target.parent != Path("."):
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nwrote: {target.name}")
    return report, 0


# --------------------------------------------------------------------------- #
# mode 2: one fixed adapter, two arms, same seed
# --------------------------------------------------------------------------- #
def load_adapter(path: str | Path) -> Any:
    """The generated adapter, imported by path and never regenerated here."""
    target = Path(str(path))
    if not target.is_file():
        raise FileNotFoundError(f"adapter not found: {target.name}")
    spec = importlib.util.spec_from_file_location("bench_fixed_adapter", str(target))
    if spec is None or spec.loader is None:
        raise ImportError(f"adapter cannot be imported: {target.name}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for needed in ("make_schedule", "build_extra_cond", "normalize_latent_for_vae"):
        if not hasattr(module, needed):
            raise ImportError(f"{target.name} does not answer {needed}")
    return module


def _eps_fn(
    unet: Any,
    cond: torch.Tensor,
    pooled: torch.Tensor,
    extra: dict[str, Any],
    *,
    guidance_scale: float,
) -> Any:
    """``(cond_fn, uncond_fn)`` for one conditioning pair.

    The negative branch is an all-zero row, which is what the Stage B draw of a
    turn with an empty ``negative_prompt`` uses: the empty-condition baseline is a
    measuring stick for the loss, never a negative prompt.
    """

    def cond_fn(sample: torch.Tensor, timestep: torch.Tensor, _index: int) -> torch.Tensor:
        return unet(sample, timestep, cond, extra)

    if float(guidance_scale) == 1.0:
        return cond_fn, None

    blank = {
        key: (
            value.detach()
            if key == "time_ids"
            else torch.zeros_like(value.detach())
        )
        if isinstance(value, torch.Tensor)
        else value
        for key, value in extra.items()
    }

    def uncond_fn(sample: torch.Tensor, timestep: torch.Tensor, _index: int) -> torch.Tensor:
        return unet(sample, timestep, torch.zeros_like(cond), blank)

    return cond_fn, uncond_fn


def _projected_time_ids(extra: dict[str, Any], *, dtype: Any) -> dict[str, Any]:
    """A raw six-number size row becomes the projected row an SDXL UNet consumes."""
    from xmoe_rw.loaders import sdxl_runtime as runtime

    values = extra.get("time_ids")
    if not isinstance(values, torch.Tensor):
        return extra
    if int(values.shape[-1]) >= int(runtime.TIME_IDS_DIM):
        return extra
    out = dict(extra)
    out["time_ids"] = runtime.sdxl_time_ids(values, dim=int(runtime.TIME_IDS_DIM), dtype=dtype)
    return out


def _fit_pairs(
    pairs: Sequence[ScenePair],
    index: int,
    *,
    holdout_target: bool,
) -> list[ScenePair]:
    """The scenes a method may learn from; a held-out target is asked, never taught.

    The one question a fixed-adapter A/B can answer about the live box is whether
    a bridge drawn on some scenes still paints one it was never shown -- what the
    second chapter of a turn actually asks.  Dropping the target pair from the fit
    is the difference between "it memorised the buffer" and evidence.
    """
    if holdout_target and len(pairs) > 1:
        return [row for number, row in enumerate(pairs) if number != index]
    return list(pairs)


def _eval_single_delta(
    pred_cond: torch.Tensor,
    pred_pooled: torch.Tensor,
    pair: Any,
    baseline: Any,
) -> dict[str, Any]:
    """Score one answer the way the production scorecard does: prompt minus constant."""
    pc = pred_cond.detach().float().reshape(-1)
    tc = pair.cond.detach().float().reshape(-1)
    pp = pred_pooled.detach().float().reshape(-1)
    tp = pair.pooled.detach().float().reshape(-1)
    bc, bp = None, None
    if isinstance(baseline, (tuple, list)) and len(baseline) >= 2:
        bc, bp = baseline[0], baseline[1]
    elif isinstance(baseline, dict):
        bc = baseline.get("cond") if baseline.get("cond") is not None else baseline.get("prompt_embeds")
        bp = baseline.get("pooled") if baseline.get("pooled") is not None else baseline.get("pooled_embeds")
    elif baseline is not None:
        bc = getattr(baseline, "cond", None)
        bp = getattr(baseline, "pooled", None)
    if isinstance(bc, torch.Tensor):
        pc = pc - bc.detach().float().reshape(-1)
        tc = tc - bc.detach().float().reshape(-1)
    if isinstance(bp, torch.Tensor):
        pp = pp - bp.detach().float().reshape(-1)
        tp = tp - bp.detach().float().reshape(-1)
    cos_c = float(torch.nn.functional.cosine_similarity(pc.unsqueeze(0), tc.unsqueeze(0)).item())
    cos_p = float(torch.nn.functional.cosine_similarity(pp.unsqueeze(0), tp.unsqueeze(0)).item())
    return {"delta_cos_cond": round(cos_c, 6), "delta_cos_pooled": round(cos_p, 6)}


def _image_metrics(left: torch.Tensor, right: torch.Tensor) -> dict[str, Any]:
    """PSNR / MAE between two decoded arms, on the 0..1 scale."""
    a = left.detach().float().clamp(-1.0, 1.0).mul(0.5).add(0.5)
    b = right.detach().float().clamp(-1.0, 1.0).mul(0.5).add(0.5)
    if tuple(a.shape) != tuple(b.shape):
        raise ValueError(f"the two arms decoded to different shapes: {tuple(a.shape)} vs {tuple(b.shape)}")
    diff = a - b
    mse = float(diff.pow(2).mean().item())
    psnr = float("inf") if mse <= 0.0 else 10.0 * math.log10(1.0 / mse)
    return {
        "mae": _round(float(diff.abs().mean().item()), 6),
        "psnr_db": None if not math.isfinite(psnr) else round(psnr, 4),
        "mse": _round(mse),
    }


def run_mode2(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    """Draw teacher / distilled from one adapter at one seed, and compare the PNGs."""
    if not args.replay:
        raise SystemExit("--render needs --replay <file>")
    if not args.checkpoint:
        raise SystemExit("--render needs --checkpoint <file>")
    if not args.adapter:
        raise SystemExit("--render needs --adapter <file>")
    if not args.out_dir:
        raise SystemExit("--render needs --out-dir <dir>")

    from xmoe_rw import png_io, sampler
    from xmoe_rw.loaders import sdxl_runtime as runtime

    adapter = load_adapter(args.adapter)
    pairs = load_pairs(args.replay)
    baseline = load_baseline(args.baseline)
    index = int(args.pair_index) % len(pairs)
    pair = pairs[index]
    fit_pairs = _fit_pairs(
        pairs, index, holdout_target=bool(getattr(args, "holdout_target", False))
    )
    name = str(args.method or "residual_ridge")
    method = bench.build_method(name)
    report = method.fit(fit_pairs, baseline, budget_s=float(args.budget_s), device=str(args.fit_device))
    answer = method.predict(pair.tap, baseline)
    target_eval = _eval_single_delta(answer[0], answer[1], pair, baseline)
    # The fit is over: its activations and optimiser state have no business
    # holding a card down while the UNet and the VAE load on top of them.
    del method
    if str(args.fit_device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    arms = {
        "teacher_blend1": (pair.cond.to(torch.float32), pair.pooled.to(torch.float32)),
        "distilled_blend0": (answer[0].to(torch.float32), answer[1].to(torch.float32)),
    }

    checkpoint = Path(str(args.checkpoint))
    header = runtime.open_header(checkpoint)
    vae_config = runtime.derive_vae_config(header)
    core_dtype, _selection = runtime.resolve_core_dtype(str(args.device), str(args.dtype))
    out_dir = Path(str(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    handle = runtime.load_sdxl_unet_only(
        checkpoint, header=header, device=str(args.device), dtype=core_dtype,
        gradient_checkpointing=False,
    )
    unet = handle.model
    for param in unet.parameters():
        param.requires_grad_(False)
    in_channels = int(handle.spec.in_channels)
    down_factor = 2 ** (len(list(vae_config.get("block_out_channels") or [8])) - 1)
    latent_side = max(1, int(args.latent_side) or int(args.width) // down_factor)
    pixel_side = latent_side * down_factor

    total_timesteps = int(getattr(handle.spec, "total_timesteps", 0) or sampler.DEFAULT_TOTAL_TIMESTEPS)
    schedule = [float(value) for value in adapter.make_schedule(int(args.steps), total_timesteps)]
    latents: dict[str, torch.Tensor] = {}
    draws: dict[str, Any] = {}
    with torch.no_grad():
        for arm, (cond, pooled) in arms.items():
            cond = (cond.unsqueeze(0) if cond.ndim == 2 else cond).to(device=str(args.device), dtype=core_dtype)
            pooled = pooled.to(device=str(args.device), dtype=core_dtype)
            extra = adapter.build_extra_cond(pixel_side, pixel_side, pooled)
            moved = {
                key: value.to(device=str(args.device), dtype=core_dtype)
                for key, value in extra.items()
                if isinstance(value, torch.Tensor)
            }
            extra = {**extra, **moved}
            extra = _projected_time_ids(extra, dtype=core_dtype)
            cond_fn, uncond_fn = _eps_fn(unet, cond, pooled, extra, guidance_scale=float(args.guidance_scale))
            sampled, trace = sampler.run_sampler(
                cond_fn,
                shape=(1, in_channels, latent_side, latent_side),
                uncond_fn=uncond_fn,
                guidance_scale=float(args.guidance_scale),
                schedule=schedule or None,
                num_steps=int(args.steps),
                sampler=str(args.sampler),
                seed=int(args.seed),
                device=str(args.device),
                dtype=core_dtype,
            )
            latents[arm] = adapter.normalize_latent_for_vae(sampled, float(vae_config["scaling_factor"]))
            draws[arm] = {
                "latent_rms": _round(trace.get("final_rms"), 6),
                "latent_finite": bool(trace.get("finite")),
            }
    del unet
    handle.model = None
    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    vae = runtime.load_sdxl_vae_only(
        checkpoint, header=header, device=str(args.device), dtype=core_dtype
    )
    images: dict[str, torch.Tensor] = {}
    written: dict[str, Any] = {}
    with torch.no_grad():
        for arm, tensor in latents.items():
            image = vae.decode(tensor.to(device=str(args.device), dtype=core_dtype), rescale=False)
            images[arm] = image.detach().cpu()
            written[arm] = png_io.write_png(out_dir / f"{arm}.png", image, value_range="tanh")
    del vae

    metrics = _image_metrics(images["teacher_blend1"], images["distilled_blend0"])
    out = {
        "mode": "render",
        "method": name,
        "pair_index": index,
        "holdout_target": bool(getattr(args, "holdout_target", False)),
        "target_eval": target_eval,
        "fit": report,
        "seed": int(args.seed),
        "steps": int(args.steps),
        "sampler": str(args.sampler),
        "guidance_scale": float(args.guidance_scale),
        "latent_side": int(latent_side),
        "arms": {arm: draws[arm] for arm in draws},
        "png": {arm: {"ok": bool(row.get("ok"))} for arm, row in written.items()},
        "teacher_vs_distilled": metrics,
    }
    print(
        "== fixed adapter render A/B "
        f"(pair={index}, holdout={bool(getattr(args, 'holdout_target', False))}, "
        f"target_delta_cos_cond={target_eval.get('delta_cos_cond')}, "
        f"target_delta_cos_pooled={target_eval.get('delta_cos_pooled')}) =="
    )
    for arm in ("teacher_blend1", "distilled_blend0"):
        print(f"{arm}: latent_rms={draws[arm]['latent_rms']} png_ok={written[arm].get('ok')}")
    print(
        "psnr_db={psnr_db} mae={mae} mse={mse}".format(**metrics)
    )
    if args.out_json:
        target = Path(str(args.out_json))
        if target.parent != Path("."):
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"\nwrote: {target.name}")
    return out, 0


# --------------------------------------------------------------------------- #
# arguments
# --------------------------------------------------------------------------- #
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="bench_distill_30s",
        description="Fit four distillation ideas in one fixed budget and grade them on delta_cos.",
    )
    parser.add_argument("--replay", help="jit_replay.safetensors to fit on")
    parser.add_argument("--baseline", help="empty_baseline.safetensors (T_empty)")
    parser.add_argument("--synthetic", action="store_true", help="use the bias-heavy host fixture instead")
    parser.add_argument("--budget-s", type=float, default=DEFAULT_BUDGET_S, help="wall-clock per method")
    parser.add_argument("--val-split", type=float, default=DEFAULT_VAL_SPLIT, help="held-out share, interleaved")
    parser.add_argument(
        "--methods",
        default=",".join(bench.METHOD_NAMES),
        help=f"comma list from: {', '.join(bench.METHOD_NAMES)}",
    )
    parser.add_argument("--device", default="cpu", help="device the fit runs on")
    parser.add_argument("--seed", type=int, default=bench.DEFAULT_SEED, help="fixture / method seed")
    parser.add_argument("--pairs", type=int, default=bench.DEFAULT_FIXTURE_PAIRS, help="fixture pair count")
    parser.add_argument("--d-in", type=int, default=bench.DEFAULT_FIXTURE_D_IN, help="fixture tap width")
    parser.add_argument("--n-tokens", type=int, default=bench.DEFAULT_FIXTURE_TOKENS, help="fixture teacher slots")
    parser.add_argument(
        "--cond-dim", type=int, default=bench.DEFAULT_FIXTURE_COND_DIM, help="fixture conditioning width"
    )
    parser.add_argument(
        "--pooled-dim", type=int, default=bench.DEFAULT_FIXTURE_POOLED_DIM, help="fixture pooled width"
    )
    parser.add_argument("--out-json", help="write the whole comparison here")

    parser.add_argument("--render", action="store_true", help="opt into mode 2 (a real draw A/B)")
    parser.add_argument("--checkpoint", help="SDXL checkpoint for --render")
    parser.add_argument("--adapter", help="the fixed generated adapter.py for --render")
    parser.add_argument("--out-dir", help="where --render writes its two PNGs")
    parser.add_argument("--method", default="residual_ridge", help="which arm --render distills with")
    parser.add_argument("--pair-index", type=int, default=0, help="which remembered scene --render draws")
    parser.add_argument("--holdout-target", action="store_true", help="exclude --pair-index from fit")
    parser.add_argument("--steps", type=int, default=DEFAULT_RENDER_STEPS, help="denoise steps for --render")
    parser.add_argument("--sampler", default=DEFAULT_RENDER_SAMPLER, help="sampler name for --render")
    parser.add_argument("--guidance-scale", type=float, default=DEFAULT_GUIDANCE_SCALE, help="CFG for --render")
    parser.add_argument("--width", type=int, default=1024, help="pixel width for --render")
    parser.add_argument("--latent-side", type=int, default=0, help="latent side for --render (0 = derive)")
    parser.add_argument("--dtype", default="auto", help="core dtype for --render")
    parser.add_argument("--fit-device", default="cpu", help="device the --render fit runs on")
    args = parser.parse_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if getattr(args, "render", False):
        _out, code = run_mode2(args)
        return int(code)
    _out, code = run_mode1(args)
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
