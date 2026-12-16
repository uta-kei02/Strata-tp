#!/usr/bin/env python3
"""Commit 7: one sentence in, one PNG out -- the whole cross-model pipeline.

This is the pipeline the engine exists for, wired end to end in one command:

    sentence -> (8002 text service) -> conditioning -> RW interface
             -> multi-step denoise (Euler / Euler-a, CFG) -> real VAE -> PNG

Two conditioning modes, one switch:

``clip_baseline``
    the rebuilt UNet is driven by conditioning taken straight from a source
    (a teacher cache of real Illustrious CLIP vectors when ``--teacher-cache``
    is given, otherwise a deterministic placeholder conditioning).  Its only
    job is to answer "is the rebuilt core + the real VAE able to draw a clean
    picture at all?".  **CLIP itself is never loaded** -- the checkpoint's
    587 CLIP tensors stay on the SSD -- so this mode is a CLIP *substitute*,
    not a CLIP reference; the numbers it produces must not be quoted as a
    CLIP comparison until a real teacher cache is supplied.
``bridge_rw``
    CLIP stays out of the picture entirely: ``SdxlCondBridge`` plus the RW
    ``iface.safetensors`` (``anchor_lora`` / ``bridge`` / ``guest_lora``) turn
    anchor hidden states into ``prompt_embeds`` + ``pooled``.  The same seed
    draws the picture twice -- interface closed (OFF) and interface active
    (ON) -- so the RW contribution is visible as a pixel difference.

Device separation is deliberate: the 8002 text service lives on the 2080 Ti
pair and is reached over plain HTTP from the host, while the image core is
loaded only onto the auxiliary GPU.  Nothing here allocates both in one
device context, and every core is released before the next one is loaded.

Commit 8 adds the two tier knobs, both defaulting to the old behaviour:

``--l2-demote {off,partial,full}``
    ask the live text service to step the coldest L2 (5070) banks down to the
    regular L3 path, draw on the VRAM that frees up, and promote the banks back
    on the way out.  The LLM answers on L1 + L3 the whole time -- the chat turn
    sent *during* the demote is recorded under ``l2_lease.chat_during``.
``--block-streaming`` / ``--window-mib``
    run the core out of a sliding L2 window (the block under execution plus the
    ``--prefetch`` neighbours) instead of parking all 4.78 GiB on the card; the
    residency ledger lands under ``block_schedule`` and must show
    ``l1_intrusions == 0``.

Safety: ``--dry-run`` is pure CPU on a synthetic checkpoint and never queries a
driver.  A real draw needs ``--allow-full-gpu`` plus the free-VRAM gate, exactly
like ``verify_illustrious_integration.py``; with ``--l2-demote`` the same gate
re-runs *after* the demote, because the demote is what creates the room.

Exit codes: ``0`` pass, ``2`` arguments/refused, ``3`` low VRAM,
``4`` memory budget exceeded, ``5`` a check failed.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HERE = Path(__file__).resolve().parent
for _path in (str(_REPO_ROOT / "src"), str(_HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import torch  # noqa: E402

import verify_illustrious_integration as I  # noqa: E402
import verify_illustrious_unit as U  # noqa: E402
from xmoe_rw import llm_client, png_io, sampler  # noqa: E402
from xmoe_rw.evolution import ExperienceReplay  # noqa: E402
from xmoe_rw.interface_lora import (  # noqa: E402
    BidirectionalInterfaceLoRA,
    SlotKind,
    SourceFamily,
)
from xmoe_rw.loaders import sdxl_runtime as R  # noqa: E402
import l2_tier_cli as T  # noqa: E402

TOOL = "generate_e2e_image"
EXIT_OK = I.EXIT_OK
EXIT_ARGS = I.EXIT_ARGS
EXIT_LOW_VRAM = I.EXIT_LOW_VRAM
EXIT_BUDGET = I.EXIT_BUDGET
EXIT_VERIFY = I.EXIT_VERIFY

DEFAULT_ENV = "JFL_SUBMODEL_PATH"
#: an 8002-style text service base url; the CLI flag wins over this
LLM_URL_ENV = "XMOE_LLM_URL"
COND_MODES = ("clip_baseline", "bridge_rw")

#: the synthetic fixture only exists at its own tiny resolution
DRY_LATENT_SIDE = 8
#: deterministic conditioning scales; a real teacher cache replaces them
CONDITIONING_SCALE = 1.0
ADDED_COND_SCALE = 0.1


# --------------------------------------------------------------------------- #
# deterministic, prompt-derived tensors (so the same sentence draws the same
# picture, and a different sentence draws a different one, with no CLIP in sight)
# --------------------------------------------------------------------------- #
def text_seed(text: str, *, salt: str = "") -> int:
    digest = hashlib.sha256(f"{salt}|{text}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def randn_named(shape: Sequence[int], seed: int, *, scale: float = 1.0) -> torch.Tensor:
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return torch.randn(tuple(shape), generator=gen) * float(scale)


def token_count(text: str, *, low: int = 8, high: int = 48) -> int:
    """A variable anchor sequence length, so the Perceiver sees real variation."""
    words = [chunk for chunk in str(text).replace(",", " ").split() if chunk]
    return max(int(low), min(int(high), len(words) or int(low)))


# --------------------------------------------------------------------------- #
# teacher cache (real CLIP conditioning + real anchor hidden states)
# --------------------------------------------------------------------------- #
def pick_teacher(path: Path, prompt: str) -> tuple[Any, Dict[str, Any]]:
    """The cache row that matches ``prompt``, else the first row."""
    buffer = ExperienceReplay.load(path)
    rows = buffer.all()
    if not rows:
        raise ValueError(f"{path.name} holds no replay rows")
    wanted = str(prompt).strip()
    chosen = rows[0]
    for row in rows:
        meta = row.meta or {}
        blob = f"{meta.get('jp', '')} {meta.get('tags', '')} {meta.get('prompt', '')}"
        if wanted and wanted in blob:
            chosen = row
            break
    provenance = {
        "source": "teacher_cache",
        "file": path.name,
        "n_rows": len(rows),
        "matched": chosen is not rows[0] or wanted == "",
        "prompt_text": str((chosen.meta or {}).get("jp", "")),
        "tags": str((chosen.meta or {}).get("tags", "")),
        "anchor_backend": str((chosen.meta or {}).get("anchor_backend", "")),
        "teacher_backend": str((chosen.meta or {}).get("teacher_backend", "")),
    }
    return chosen, provenance


# --------------------------------------------------------------------------- #
# conditioning assembly
# --------------------------------------------------------------------------- #
def build_conditioning(
    *,
    cond_mode: str,
    prompt: str,
    negative: str,
    ctx_dim: int,
    prompt_tokens: int,
    anchor_dim: int,
    width: int,
    height: int,
    teacher: Any,
) -> Dict[str, Any]:
    """The ``(c, pooled)`` pair for both branches, plus the anchor stream.

    Everything here is fp32 on the host: ``LiteSdxlUnet.forward`` casts to the
    core dtype at its own boundary, so the conditioning never has to be
    hand-downcast and the ON/OFF comparison stays exact.
    """
    out: Dict[str, Any] = {}
    if teacher is not None:
        c_pos = teacher.target_prompt_embeds.reshape(1, -1, ctx_dim).to(torch.float32)
        pooled_pos = teacher.target_pooled.reshape(1, -1).to(torch.float32)
        if int(c_pos.shape[1]) != int(prompt_tokens):
            raise ValueError(
                f"teacher conditioning has {int(c_pos.shape[1])} tokens, the bridge "
                f"expects {int(prompt_tokens)}"
            )
        out["conditioning_source"] = "teacher_cache"
    else:
        c_pos = randn_named(
            (1, prompt_tokens, ctx_dim), text_seed(prompt, salt="cond"), scale=CONDITIONING_SCALE
        )
        pooled_pos = randn_named(
            (1, R.POOLED_DIM), text_seed(prompt, salt="pooled"), scale=CONDITIONING_SCALE
        )
        out["conditioning_source"] = "deterministic_placeholder"

    c_neg = randn_named(
        (1, prompt_tokens, ctx_dim), text_seed(negative, salt="cond"), scale=CONDITIONING_SCALE
    )
    pooled_neg = randn_named(
        (1, R.POOLED_DIM), text_seed(negative, salt="pooled"), scale=CONDITIONING_SCALE
    )
    # SDXL wants a 1536-wide *pre-embedded* time-ids vector: the six 256-wide
    # embedders that turn the raw (h, w, crop, ...) sextet into that live
    # outside ``model.diffusion_model.*``, so they are not in this checkpoint.
    # Until they are supplied, the placeholder is deterministic per resolution.
    time_ids = randn_named((1, R.TIME_IDS_DIM), text_seed(f"{width}x{height}", salt="time_ids"),
                           scale=ADDED_COND_SCALE)

    if teacher is not None:
        h_pos = teacher.hidden.to(torch.float32)
        if int(h_pos.shape[-1]) != int(anchor_dim):
            raise ValueError(
                f"teacher anchor width {int(h_pos.shape[-1])} != interface anchor_dim "
                f"{int(anchor_dim)}"
            )
    else:
        h_pos = randn_named(
            (1, token_count(prompt), anchor_dim),
            text_seed(prompt, salt="anchor"),
            scale=CONDITIONING_SCALE,
        )
    h_neg = randn_named(
        (1, token_count(negative), anchor_dim), text_seed(negative, salt="anchor"),
        scale=CONDITIONING_SCALE,
    )

    out.update(
        {
            "c_pos": c_pos,
            "pooled_pos": pooled_pos,
            "c_neg": c_neg,
            "pooled_neg": pooled_neg,
            "time_ids": time_ids,
            "h_anchor_pos": h_pos,
            "h_anchor_neg": h_neg,
            "anchor_source": "teacher_cache" if teacher is not None else "deterministic_placeholder",
            "shapes": {
                "prompt_embeds": list(c_pos.shape),
                "pooled": list(pooled_pos.shape),
                "time_ids": list(time_ids.shape),
                "h_anchor": list(h_pos.shape),
            },
            "clip_loaded": False,
            "cond_mode": cond_mode,
        }
    )
    return out


# --------------------------------------------------------------------------- #
# the RW interface
# --------------------------------------------------------------------------- #
def load_interface(
    args: argparse.Namespace, *, ctx_dim: int, anchor_dim: int, device: str
) -> Tuple[Optional[BidirectionalInterfaceLoRA], Dict[str, Any]]:
    """One ``.safetensors`` in, the whole bidirectional interface out."""
    provenance: Dict[str, Any] = {"loaded": False, "trained": False}
    if args.cond_mode != "bridge_rw":
        provenance["reason"] = "clip_baseline drives the core without the interface"
        return None, provenance

    expect = {
        "anchor_family": SourceFamily.QWEN.value,
        "anchor_dim": int(anchor_dim),
        "guest_family": SourceFamily.SDXL_CORE.value,
        "guest_kind": SlotKind.ITERATIVE_GEN.value,
        "guest_dim": int(ctx_dim),
        "lora_rank": int(args.lora_rank),
    }
    if args.iface:
        source = Path(args.iface)
        header_row = BidirectionalInterfaceLoRA.inspect(source)
        meta = dict(header_row.get("meta") or {})
        interface = BidirectionalInterfaceLoRA.load(source, expect=expect)
        provenance.update(
            {
                "loaded": True,
                "file": source.name,
                "trained": True,
                "format_version": meta.get("format_version", ""),
                "compat_hash": header_row["compat_hash"],
                "n_tensors": int(header_row["n_tensors"]),
                "evolution_step": int(meta.get("evolution_step", 0)),
                "regions": list(header_row.get("regions") or []),
            }
        )
    else:
        interface = U.build_interface(
            anchor_dim=anchor_dim, ctx_dim=ctx_dim, prompt_tokens=args.prompt_tokens,
            lora_rank=args.lora_rank, device="cpu", dtype=U.TRAIN_DTYPE,
            stage="commit7_e2e_image",
        )
        provenance["reason"] = (
            "no --iface given: an untrained interface is used, so its alpha/guest B are "
            "exactly 0 and the OFF and ON draws must be identical"
        )
    interface = interface.to(device=device, dtype=U.TRAIN_DTYPE)
    return interface, provenance


def bridge_conditioning(
    interface: BidirectionalInterfaceLoRA, h_anchor: torch.Tensor,
    base: Tuple[torch.Tensor, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    """Anchor stream -> ``(prompt_embeds, pooled)``, with ``guest_lora`` applied."""
    adapted, _delta = interface.apply_anchor(h_anchor)
    cond = interface.bridge(adapted, base=base)
    ctx, guest_delta = interface.apply_guest(cond["prompt_embeds"])
    return {
        "prompt_embeds": ctx,
        "pooled": cond["pooled"],
        "guest_delta_max_abs": float(guest_delta.abs().max().item())
        if guest_delta is not None
        else 0.0,
    }


#: conditioning tensors the core consumes, in the order ``build_conditioning`` emits them
_COND_TENSORS = (
    "c_pos", "pooled_pos", "c_neg", "pooled_neg", "time_ids",
    "h_anchor_pos", "h_anchor_neg",
)


def move_conditioning(cond: Dict[str, Any], device: str) -> Dict[str, Any]:
    """Put the conditioning on the core device.

    ``LiteSdxlUnet.forward`` casts to the *core dtype* at its boundary but never
    moves devices, so every tensor handed to it must already live where the core
    does.  fp32 is kept on purpose: that is the dtype the Phase 2b RW plane ran
    in, and it costs nothing at conditioning sizes.
    """
    for key in _COND_TENSORS:
        tensor = cond.get(key)
        if isinstance(tensor, torch.Tensor):
            cond[key] = tensor.to(device=device, dtype=U.TRAIN_DTYPE)
    return cond


# --------------------------------------------------------------------------- #
# one denoise draw
# --------------------------------------------------------------------------- #
ModelFn = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]


def make_model_fn(
    unet: torch.nn.Module,
    cond: torch.Tensor,
    pooled: torch.Tensor,
    time_ids: torch.Tensor,
    *,
    uncond: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    guidance_scale: float = 1.0,
    cfg_mode: str = "split",
) -> Tuple[ModelFn, Optional[ModelFn]]:
    """The eps estimator the sampler drives; ``fused`` doubles the batch instead."""
    added = {"text_embeds": pooled, "time_ids": time_ids}

    def cond_fn(sample: torch.Tensor, timestep: torch.Tensor, index: int) -> torch.Tensor:
        return unet(sample, timestep, cond, added)

    if uncond is None or float(guidance_scale) == 1.0:
        return cond_fn, None

    if cfg_mode == "split":
        def uncond_fn(sample: torch.Tensor, timestep: torch.Tensor, index: int) -> torch.Tensor:
            return unet(
                sample,
                timestep,
                uncond[0],
                {"text_embeds": uncond[1], "time_ids": time_ids},
            )

        return cond_fn, uncond_fn

    def fused_fn(sample: torch.Tensor, timestep: torch.Tensor, index: int) -> torch.Tensor:
        doubled = torch.cat([sample, sample], dim=0)
        ctx = torch.cat([cond, uncond[0]], dim=0)
        merged = {
            "text_embeds": torch.cat([pooled, uncond[1]], dim=0),
            "time_ids": torch.cat([time_ids, time_ids], dim=0),
        }
        out = unet(doubled, timestep.repeat(2), ctx, merged)
        eps_cond, eps_uncond = out.chunk(2, dim=0)
        return sampler.classifier_free_guidance(eps_uncond, eps_cond, float(guidance_scale))

    return fused_fn, None


def draw(
    unet: torch.nn.Module,
    *,
    in_channels: int,
    latent_side: int,
    cond: torch.Tensor,
    pooled: torch.Tensor,
    time_ids: torch.Tensor,
    uncond: Optional[Tuple[torch.Tensor, torch.Tensor]],
    guidance_scale: float,
    cfg_mode: str,
    args: argparse.Namespace,
    name: str,
    device: str,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    model_fn, uncond_fn = make_model_fn(
        unet, cond, pooled, time_ids, uncond=uncond, guidance_scale=guidance_scale,
        cfg_mode=cfg_mode,
    )
    latents, trace = sampler.run_sampler(
        model_fn,
        shape=(1, int(in_channels), int(latent_side), int(latent_side)),
        uncond_fn=uncond_fn,
        guidance_scale=float(guidance_scale) if uncond_fn is not None else 1.0,
        num_steps=int(args.steps),
        sampler=args.sampler,
        seed=int(args.seed),
        device=device,
        dtype=torch.float32,
    )
    row = {
        "name": name,
        "sampler": str(trace.get("sampler")),
        "steps": int(len(trace.get("timesteps", [])) - 1),
        "timesteps": [int(v) for v in list(trace.get("timesteps", []))[:6]],
        "cfg_mode": cfg_mode if uncond_fn is not None else "none",
        "guidance_scale": float(guidance_scale) if uncond_fn is not None else 1.0,
        "latent_shape": list(latents.shape),
        "latent_finite": bool(trace.get("finite", False)),
        "latent_rms": float(trace.get("final_rms", 0.0)),
        "latent_min": float(latents.min().item()),
        "latent_max": float(latents.max().item()),
    }
    return latents, row


# --------------------------------------------------------------------------- #
# arguments / driver
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="sentence -> conditioning -> multi-step denoise -> real VAE -> PNG",
    )
    parser.add_argument("--prompt", default="a quiet harbor at dawn, soft light",
                        help="the sentence to draw")
    parser.add_argument("--negative-prompt", dest="negative_prompt", default="blurry, low quality")
    parser.add_argument("--llm-url", default=os.environ.get(LLM_URL_ENV, ""),
                        help=f"text service base url (env {LLM_URL_ENV}); empty = offline")
    parser.add_argument("--llm-model", dest="llm_model", default="",
                        help="model id for the chat call; empty = ask the service")
    parser.add_argument("--cond-mode", dest="cond_mode", default="bridge_rw",
                        choices=COND_MODES)
    parser.add_argument("--checkpoint", default=os.environ.get(DEFAULT_ENV, ""),
                        help=f"SDXL checkpoint (env {DEFAULT_ENV})")
    parser.add_argument("--iface", default="",
                        help="single-file bidirectional interface .safetensors")
    parser.add_argument("--teacher-cache", dest="teacher_cache", default="",
                        help="replay buffer with real anchor hidden states + CLIP targets")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--sampler", default="euler", choices=list(sampler.SAMPLERS))
    parser.add_argument("--cfg-scale", dest="cfg_scale", type=float, default=6.0)
    parser.add_argument("--cfg-mode", dest="cfg_mode", default="split",
                        choices=("split", "fused"),
                        help="split = two forwards (lower peak); fused = one doubled batch")
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp16", "fp32"))
    parser.add_argument("--anchor-dim", dest="anchor_dim", type=int, default=2048)
    parser.add_argument("--prompt-tokens", dest="prompt_tokens", type=int, default=77)
    parser.add_argument("--lora-rank", dest="lora_rank", type=int, default=8)
    parser.add_argument("--allow-full-gpu", dest="allow_full_gpu", action="store_true",
                        help="required for any real draw: the whole 4.8 GiB UNet goes in")
    parser.add_argument("--min-free-mib", dest="min_free_mib", type=float, default=8000.0)
    parser.add_argument("--budget-gib", dest="budget_gib", type=float, default=8.5)
    parser.add_argument("--dry-run", dest="dry_run", action="store_true",
                        help="synthetic core on CPU; never queries a driver")
    parser.add_argument("--out-dir", dest="out_dir", default="",
                        help="where the PNGs go; a temporary directory when omitted")
    parser.add_argument("--keep-temp", dest="keep_temp", action="store_true",
                        help="with no --out-dir, keep the temporary directory instead of removing it")
    T.add_tier_args(parser)
    parser.add_argument("--json-out", dest="json_out", default="")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> Tuple[Dict[str, Any], int]:
    mode = "dry-run" if args.dry_run else "full"
    report: Dict[str, Any] = {
        "tool": TOOL,
        "mode": mode,
        "device": args.device,
        "cond_mode": args.cond_mode,
        "prompt": args.prompt,
        "negative_prompt": args.negative_prompt,
        "ok": False,
        "problems": [],
        "notes": [],
    }

    # an explicit --out-dir survives the run; without one the PNGs live in a
    # temporary directory that is removed again unless --keep-temp asks for it
    temp_root = None
    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        temp_root = tempfile.TemporaryDirectory(prefix="xmoe_e2e_")
        out_dir = Path(temp_root.name) / "png"
        out_dir.mkdir(parents=True, exist_ok=True)
    report["output_dir"] = str(out_dir)
    tier: Dict[str, Any] = {"lease": None, "scheduler": None, "controller": None}
    try:
        try:
            report, exit_code = _run(args, report, out_dir, mode, tier)
        finally:
            # whatever happened above, the L2 banks go back to the LLM: the hook
            # drops the torch allocations first, then the promote runs
            lease = tier.get("lease")
            if lease is not None:
                lease.release()
        # the tier sections can only be written once the lease has promoted, so
        # they land here -- and they may add problems, hence the re-verdict
        extra = T.finalize(
            report, args, lease, tier.get("scheduler"), tier.get("controller"),
            problems=list(report.get("problems") or []),
            lease_extra=tier.get("chat_during"),
        )
        if extra:
            report["problems"] = extra
            if exit_code == EXIT_OK:
                exit_code = EXIT_VERIFY
            report["ok"] = False
        return report, exit_code
    finally:
        if temp_root is not None and not args.keep_temp:
            temp_root.cleanup()
            report["output_dir"] = f"{out_dir} (removed; pass --keep-temp to keep it)"


def _run(
    args, report: Dict[str, Any], out_dir: Path, mode: str, tier: Dict[str, Any]
) -> Tuple[Dict[str, Any], int]:
    # a lease is an HTTP call, so it only exists when a text service is reachable;
    # the gates below must know that *before* they refuse a low-VRAM run, because
    # the demote is precisely what opens the VRAM this draw needs
    base_url = llm_client.normalize_base_url(args.llm_url)
    lease_wanted = T.lease_requested(args) and bool(base_url)

    # ---------------------------------------------------------------- gates
    if args.dry_run:
        fixture = R.write_synthetic_sdxl(out_dir / "synthetic.safetensors", seed=int(args.seed))
        if fixture["problems"]:
            report["problems"] = [f"synthetic fixture: {row}" for row in fixture["problems"]]
            return report, EXIT_VERIFY
        checkpoint = Path(fixture["path"])
        report["fixture"] = {k: v for k, v in fixture.items() if k != "path"}
    else:
        if not args.allow_full_gpu:
            reason = (
                "a real draw loads the whole 4.8 GiB UNet plus the VAE; pass --allow-full-gpu "
                "once the production service is stopped (or use --dry-run)"
            )
            report.update(refused=True, problems=[reason], reason=reason)
            return report, EXIT_ARGS
        if not args.device.startswith("cuda"):
            reason = "a real draw needs a CUDA device (or use --dry-run)"
            report.update(refused=True, problems=[reason], reason=reason)
            return report, EXIT_ARGS
        # the free-VRAM gate runs before any path is even looked at, so a live
        # service gets "is the service still live?" and no weight byte is opened
        free = U.free_vram_mib(args.device)
        if free is None:
            reason = f"no CUDA device visible as {args.device}"
            report.update(refused=True, problems=[reason], reason=reason,
                          free_vram_before_mib=None)
            return report, EXIT_ARGS
        report["free_vram_before_mib"] = free
        if free < float(args.min_free_mib) and lease_wanted:
            report["notes"].append(
                f"only {free:.0f} MiB free before the lease: --l2-demote {args.l2_demote} "
                f"is expected to open the {float(args.min_free_mib):.0f} MiB the draw needs, "
                "and the same gate re-runs immediately after the demote"
            )
        elif free < float(args.min_free_mib):
            reason = (
                f"only {free:.0f} MiB free on {args.device}; refusing below the "
                f"{args.min_free_mib} MiB guard (is the service still live?)"
            )
            report.update(refused=True, problems=[reason], reason=reason)
            return report, EXIT_LOW_VRAM
        if not args.checkpoint:
            reason = f"no checkpoint: pass --checkpoint or set {DEFAULT_ENV}"
            return report | {"problems": [reason]}, EXIT_ARGS
        checkpoint = Path(args.checkpoint)
        if not checkpoint.is_file():
            reason = f"checkpoint not found: {checkpoint.name}"
            return report | {"problems": [reason]}, EXIT_ARGS

    report["checkpoint"] = checkpoint.name
    try:
        core_dtype, selection = R.resolve_core_dtype(args.device, str(args.dtype))
    except R.RuntimeLoadError as exc:
        report["problems"] = [str(exc)]
        return report, EXIT_ARGS
    report["dtype"] = str(core_dtype)
    report["core_dtype_selection"] = selection

    # ------------------------------------------------------- resolution plan
    try:
        header = R.open_header(checkpoint)
        vae_config = R.derive_vae_config(header)
    except (R.RuntimeLoadError, ValueError) as exc:
        report["problems"] = [f"header: {exc}"]
        return report, EXIT_VERIFY
    down_factor = 2 ** (len(vae_config["block_out_channels"]) - 1)
    report["vae_down_factor"] = int(down_factor)
    if args.dry_run:
        latent_side = DRY_LATENT_SIDE
        if int(args.width) != latent_side * down_factor or int(args.height) != latent_side * down_factor:
            report["notes"].append(
                f"--dry-run ignores --width/--height: the synthetic core draws at "
                f"{latent_side * down_factor}x{latent_side * down_factor}"
            )
    else:
        latent_side = max(1, int(args.width) // down_factor)
        if int(args.height) % down_factor or int(args.width) % down_factor:
            report["problems"] = [
                f"--width/--height must both be a multiple of the VAE down factor {down_factor}"
            ]
            return report, EXIT_ARGS
        if latent_side != max(1, int(args.height) // down_factor):
            report["problems"] = ["--width and --height must share the same latent side"]
            return report, EXIT_ARGS
    report["latent_side"] = int(latent_side)
    report["draw_size"] = [int(latent_side) * down_factor, int(latent_side) * down_factor]

    # ---------------------------------------------------------------- 8002
    # reached over plain HTTP from the host: the text service owns the 2080 Ti
    # pair, this process owns the auxiliary GPU, and neither allocates the other
    llm_report: Dict[str, Any] = {"base_url": base_url or "(offline)", "requested": bool(base_url)}
    if base_url:
        llm_report["probe"] = llm_client.probe(base_url)
    expanded = llm_client.expand_prompt(base_url, args.prompt, model=args.llm_model)
    llm_report.update(
        {
            "source": expanded.get("source"),
            "positive": expanded.get("positive"),
            "tags": list(expanded.get("tags") or []),
            "log": list(expanded.get("log") or []),
        }
    )
    report["llm"] = llm_report
    positive_text = str(expanded.get("positive") or args.prompt)
    report["prompt_used"] = positive_text
    if base_url and expanded.get("source") != "llm":
        report["notes"].append(
            f"text service answered as {expanded.get('source')}; drawing proceeded with the "
            "expanded/fallback prompt, which is exactly the offline-safe contract"
        )

    # ------------------------------------------------------------- L2 lease
    # Cold L2 banks step down to L3, the LLM keeps answering from L1 + L3, and the
    # draw takes the VRAM that just came back.  ``release`` -- hand the device back,
    # then promote -- runs on the happy path, on an exception and on a signal.
    lease = T.make_lease(args, base_url, release_hook=lambda: U.release(args.device))
    tier["lease"] = lease
    if lease is None and T.lease_requested(args):
        report["notes"].append(
            f"--l2-demote {args.l2_demote} asked for without --llm-url: no lease was taken, "
            "so the draw runs against whatever VRAM the card already has free"
        )
    if lease is not None:
        lease.acquire()
        record = lease.record
        report["l2_lease"] = record.as_dict()
        if not record.acquired:
            reason = (
                f"L2 demote ({args.l2_demote}) never became usable: "
                f"{record.errors or f'state={record.state_during}'}"
            )
            report.update(problems=[reason], reason=reason)
            return report, EXIT_VERIFY
        # the no-stop proof, from the inside: one turn while the banks are parked
        answer = lease.chat_during(
            str(args.lease_chat_prompt or args.prompt), model=args.llm_model
        )
        tier["chat_during"] = {
            "chat_during": {
                "prompt": str(args.lease_chat_prompt or args.prompt),
                "ok": bool(answer.get("ok")),
                "model": answer.get("model"),
                "status": answer.get("status"),
                "state_when_sent": record.state_during,
                "reply_chars": len(str(answer.get("content") or "")),
                "elapsed_ms": answer.get("elapsed_ms"),
                "error": answer.get("error"),
            }
        }
        opened = U.free_vram_mib(args.device)
        report["free_vram_after_demote_mib"] = opened
        if opened is not None and opened < float(args.min_free_mib):
            reason = (
                f"the demote left only {opened:.0f} MiB free on {args.device}, under the "
                f"{float(args.min_free_mib):.0f} MiB guard: the core stays on the SSD and "
                "the lease hands the banks back on the way out"
            )
            report.update(problems=[reason], reason=reason)
            return report, EXIT_LOW_VRAM

    # ------------------------------------------------------- teacher + iface
    teacher = None
    teacher_row: Dict[str, Any] = {"source": "none"}
    if args.teacher_cache:
        cache_path = Path(args.teacher_cache)
        if not cache_path.is_file():
            report["problems"] = [f"teacher cache not found: {cache_path.name}"]
            return report, EXIT_ARGS
        try:
            teacher, teacher_row = pick_teacher(cache_path, positive_text)
        except Exception as exc:  # noqa: BLE001 - report it, never crash the CLI
            report["problems"] = [f"teacher cache unreadable: {exc}"]
            return report, EXIT_VERIFY
    report["teacher"] = teacher_row

    anchor_dim = int(teacher.hidden.shape[-1]) if teacher is not None else int(args.anchor_dim)
    report["anchor_dim"] = int(anchor_dim)

    if teacher is not None:
        cache_tokens = int(teacher.target_prompt_embeds.shape[-2])
        if cache_tokens != int(args.prompt_tokens):
            report["notes"].append(
                f"--prompt-tokens {args.prompt_tokens} overridden by the cache's "
                f"{cache_tokens} token conditioning"
            )
            args.prompt_tokens = cache_tokens

    # ------------------------------------------------------------- the core
    exit_code = EXIT_OK
    step_peaks: List[Dict[str, Any]] = []
    handle = None
    interface = None
    unet = None
    controller = None
    cond = None
    vae = None
    draws: List[Dict[str, Any]] = []
    images: Dict[str, torch.Tensor] = {}
    latents_by_name: Dict[str, torch.Tensor] = {}
    try:
        # --block-streaming must never see the whole core on the card, not even
        # for an instant: it arrives on the host and only the running window is
        # carried onto the device by the residency controller below
        build_device = T.core_build_device(args)
        if build_device != args.device:
            report["notes"].append(
                f"block-streaming: the core was built on {build_device}, so the {args.device} "
                "view of it never exceeds the sliding window"
            )
        handle = R.load_sdxl_unet_only(
            checkpoint, header=header, device=build_device, dtype=core_dtype,
            gradient_checkpointing=False,
        )
        unet = handle.model
        for param in unet.parameters():
            param.requires_grad_(False)
        ctx_dim = int(handle.spec.ctx_dim)
        in_channels = int(handle.spec.in_channels)
        report["core"] = handle.describe()

        # --block-streaming: the core arrives as tier-managed rendering blocks and
        # only the running block plus its prefetch window stay on the card
        # the header index is the L4 page table: a clean-dropped block re-fires
        # from these byte ranges, never from a stash or a swap file
        core_refs = T.source_refs(checkpoint, header=header)
        controller, scheduler, registration = T.open_residency(
            args, unet, device=args.device, refs=core_refs
        )
        tier["controller"], tier["scheduler"] = controller, scheduler
        if registration is not None:
            report["block_residency"] = registration

        try:
            interface, iface_report = load_interface(
                args, ctx_dim=ctx_dim, anchor_dim=anchor_dim, device=args.device
            )
        except Exception as exc:  # noqa: BLE001 - a header mismatch must be a clean refusal
            reason = f"interface refused: {exc}"
            report.update(problems=[reason], reason=reason, interface={"loaded": False})
            return report, EXIT_ARGS
        report["interface"] = iface_report

        cond = build_conditioning(
            cond_mode=args.cond_mode, prompt=positive_text, negative=args.negative_prompt,
            ctx_dim=ctx_dim, prompt_tokens=int(args.prompt_tokens), anchor_dim=anchor_dim,
            width=int(report["draw_size"][0]), height=int(report["draw_size"][1]),
            teacher=teacher,
        )
        cond = move_conditioning(cond, args.device)
        report["conditioning"] = {
            key: value
            for key, value in cond.items()
            if key not in ("c_pos", "pooled_pos", "c_neg", "pooled_neg", "time_ids",
                           "h_anchor_pos", "h_anchor_neg")
        }
        if args.cond_mode == "clip_baseline":
            report["notes"].append(
                "clip_baseline never loads the checkpoint's CLIP tensors; its conditioning is "
                + ("the supplied teacher cache" if teacher is not None
                   else "a deterministic placeholder")
                + ", so it proves the core + VAE draw path, not a CLIP comparison"
            )

        plan = [("rw_off", False)] if args.cond_mode == "bridge_rw" else [("clip_baseline", False)]
        if args.cond_mode == "bridge_rw":
            plan.append(("rw_on", True))

        with torch.no_grad():
            for name, use_interface in plan:
                if use_interface and interface is not None:
                    on_pos = bridge_conditioning(
                        interface, cond["h_anchor_pos"], (cond["c_pos"], cond["pooled_pos"])
                    )
                    on_neg = bridge_conditioning(
                        interface, cond["h_anchor_neg"], (cond["c_neg"], cond["pooled_neg"])
                    )
                    ctx = on_pos["prompt_embeds"]
                    pooled = on_pos["pooled"]
                    uncond_pair: Optional[Tuple[torch.Tensor, torch.Tensor]] = (
                        on_neg["prompt_embeds"], on_neg["pooled"]
                    )
                    report["guest_delta_on_max_abs"] = float(on_pos["guest_delta_max_abs"])
                else:
                    ctx = cond["c_pos"]
                    pooled = cond["pooled_pos"]
                    uncond_pair = (cond["c_neg"], cond["pooled_neg"])
                latents, row = draw(
                    unet,
                    in_channels=in_channels,
                    latent_side=int(latent_side),
                    cond=ctx,
                    pooled=pooled,
                    time_ids=cond["time_ids"],
                    uncond=uncond_pair,
                    guidance_scale=float(args.cfg_scale),
                    cfg_mode=args.cfg_mode,
                    args=args,
                    name=name,
                    device=args.device,
                )
                if not row["latent_finite"]:
                    report["problems"].append(f"{name}: non-finite latents after the denoise loop")
                latents_by_name[name] = latents
                draws.append(row)
            step_peaks.append(I.step_peak("denoise", I.memory_mib(args.device)))
            # the UNet has to be gone before the VAE arrives; the residency
            # controller holds the core too, so its blocks go back to L3 first
            if controller is not None:
                controller.evict_all()
            del unet
            handle.model = None
            U.release(args.device)
            handle = None

            vae = R.load_sdxl_vae_only(
                checkpoint, header=header, device=args.device, dtype=core_dtype
            )
            report["vae"] = vae.describe()
            with torch.no_grad():
                for row in draws:
                    image = vae.decode(latents_by_name[row["name"]], rescale=True)
                    row["image_shape"] = list(image.shape)
                    row["image_finite"] = bool(torch.isfinite(image).all().item())
                    if not row["image_finite"]:
                        report["problems"].append(f"{row['name']}: non-finite decoded image")
                    images[row["name"]] = image
                    png = png_io.write_png(out_dir / f"{row['name']}.png", image,
                                           value_range="tanh")
                    row["png"] = png
                    if not png["ok"]:
                        report["problems"].append(f"{row['name']}: PNG check failed: {png}")
            step_peaks.append(I.step_peak("decode", I.memory_mib(args.device)))
            del vae, images
            U.release(args.device)
    finally:
        # ``handle`` / ``vae`` are already dropped inside the try on the happy
        # path; what is left here matters when a step *raised*: the traceback of
        # that error keeps this frame alive, and with it the half-loaded core, so
        # the references go first and only then the allocator.  Without this the
        # lease would promote against a card still holding gigabytes.
        unet = vae = cond = interface = handle = None
        gc.collect()
        U.release(args.device)

    report["draws"] = draws
    report["files"] = sorted(path.name for path in out_dir.iterdir()) if out_dir.is_dir() else []
    for row in draws:
        if not bool(row.get("latent_finite")) or not bool(row.get("image_finite")):
            exit_code = EXIT_VERIFY

    # ------------------------------------------------------- RW comparison
    if args.cond_mode == "bridge_rw" and len(draws) == 2:
        off, on = draws[0], draws[1]
        latent_diff = float(
            (latents_by_name[off["name"]].float() - latents_by_name[on["name"]].float())
            .abs().max().item()
        )
        report["rw_compare"] = {
            "off_vs_on_latent_max_abs_diff": latent_diff,
            "off_vs_on_latent_rms_diff": float(
                (latents_by_name[off["name"]].float() - latents_by_name[on["name"]].float())
                .pow(2).mean().sqrt().item()
            ),
            "interface_trained": bool(report["interface"].get("trained")),
            "expect_identical_when_untrained": True,
        }
        if report["interface"].get("trained") and not latent_diff > 0.0:
            report["problems"].append("a trained interface changed nothing in the latents")
    else:
        report["rw_compare"] = None

    # --------------------------------------------------------------- memory
    peak_allocated = max([float(row["max_allocated_mib"]) for row in step_peaks] or [0.0])
    peak_reserved = max([float(row["max_reserved_mib"]) for row in step_peaks] or [0.0])
    peak_mib = max(peak_allocated, peak_reserved)
    budget_mib = float(args.budget_gib) * 1024.0
    report["memory"] = {
        "device": args.device,
        "step_peaks": step_peaks,
        "max_allocated_mib": round(peak_allocated, 1),
        "max_reserved_mib": round(peak_reserved, 1),
        "peak_mib": round(peak_mib, 1),
        "budget_gib": float(args.budget_gib),
        "within_budget": bool(peak_mib <= budget_mib),
        "peak_rss_mib": R.peak_rss_mib(),
        "free_vram_after_mib": (
            U.free_vram_mib(args.device) if args.device.startswith("cuda") else None
        ),
        "measured": bool(args.device.startswith("cuda")),
    }
    if not report["memory"]["within_budget"]:
        report["problems"].append(
            f"device memory peaked at {peak_mib:.1f} MiB > budget {budget_mib:.0f} MiB"
        )
        exit_code = EXIT_BUDGET if exit_code == EXIT_OK else exit_code
    report["ok"] = exit_code == EXIT_OK
    return report, exit_code


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    report, exit_code = run(args)
    text = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    print(text)
    if args.json_out:
        target = Path(args.json_out)
        if target.parent != Path("."):
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
