#!/usr/bin/env python3
"""Phase 2a: verify the real Illustrious core inside the live-production budget.

Four steps, one JSON report, and no image is ever drawn:

1. ``stream`` -- tensor-by-tensor mmap read of every UNet + VAE tensor with the CLIP
   keys *never read once* (``n_clip_read`` must be ``0``), cross-checked against the
   ``SdxlCoreSlot`` index plus an exact structural rebuild of the UNet key table;
2. ``attn2`` -- a few real cross-attention blocks resident on the auxiliary GPU in
   fp16, driven by the single-file bidirectional interface-LoRA.  The untrained
   interface must leave the block output **bit identical** to the bare block, then a
   micro Adam rewrite on fp32 masters has to train ``anchor_lora`` / ``bridge`` /
   ``guest_lora`` together and re-serialize to exactly one ``.safetensors`` file;
3. ``vae`` -- the real VAE alone decodes a tiny latent;
4. ``memory`` -- peak RSS, torch reserved/allocated and free VRAM before vs after,
   checked against the budget that keeps the production service untouched.

The service stays live, so the free-VRAM gate runs *before* any weight is loaded and
the host never holds the 4.8 GiB UNet: the full-core coupling test lives in
``verify_illustrious_integration.py`` and is meant for the stopped-service window.

Checkpoint path: ``--checkpoint`` or ``JFL_SUBMODEL_PATH`` (nothing host-specific is
baked in).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<aux idx> \
      JFL_SUBMODEL_PATH=/path/to/core.safetensors \
      python experiments/comfy_bridge/verify_illustrious_unit.py --device cuda --cleanup
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from xmoe_rw.interface_lora import (  # noqa: E402
    BidirectionalInterfaceLoRA,
    SdxlCondBridge,
    SourceFamily,
    SlotKind,
)
from xmoe_rw.loaders import sdxl_runtime as R  # noqa: E402

MIB = 1024 * 1024

#: The *trainable* plane (bridge / anchor_lora / guest_lora) is always fp32: the
#: RW rewrite keeps fp32 master weights, and fp16 gradients would underflow the
#: zero-initialised ``B`` / ``up`` matrices to exactly 0.  The frozen core keeps the
#: checkpoint dtype and every frozen module consumes its own parameter dtype.
TRAIN_DTYPE = torch.float32

EXIT_OK = 0
EXIT_ARGS = 2
EXIT_LOW_VRAM = 3
EXIT_BUDGET = 4
EXIT_VERIFY = 5

DEFAULT_ENV = "JFL_SUBMODEL_PATH"


# --------------------------------------------------------------------------- #
# memory guards
# --------------------------------------------------------------------------- #
def free_vram_mib(device: str) -> float | None:
    """Free VRAM on ``device``, or ``None`` when the device is not CUDA."""
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return None
    free, _total = torch.cuda.mem_get_info()
    return round(free / MIB, 1)


def torch_mem_mib() -> dict[str, float]:
    """Peak torch-owned device memory, in MiB.

    ``is_initialized`` (not ``is_available``) is the guard on purpose: a CPU-mode
    invocation must never wake the GPU just to read a counter, which would put
    several hundred MiB onto the auxiliary card next to the live service.
    """
    if not torch.cuda.is_initialized():
        return {"max_allocated_mib": 0.0, "max_reserved_mib": 0.0}
    return {
        "max_allocated_mib": round(torch.cuda.max_memory_allocated() / MIB, 1),
        "max_reserved_mib": round(torch.cuda.max_memory_reserved() / MIB, 1),
    }


def release(device: str) -> None:
    """Hand every cached block back so the next step starts from a clean arena."""
    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


# --------------------------------------------------------------------------- #
# step 1 -- mmap full read, CLIP never touched
# --------------------------------------------------------------------------- #
def step_stream(checkpoint: Path) -> dict[str, Any]:
    stream = R.stream_verify_sdxl_core(checkpoint)
    header = R.open_header(checkpoint)
    structural = R.structural_check_unet(checkpoint, header=header)
    problems: list[str] = []
    if not stream["ok"]:
        problems.append(f"stream not ok: nonfinite={stream['nonfinite']}")
    if int(stream["n_clip_read"]) != 0:
        problems.append(f"CLIP tensors were read: {stream['n_clip_read']}")
    if int(stream["n_nonfinite"]) != 0:
        problems.append(f"non-finite tensors: {stream['n_nonfinite']}")
    if int(stream["n_core"]) <= 0:
        problems.append("no UNet/VAE tensors found")
    if not structural["exact"]:
        problems.append(
            "UNet key table mismatch: "
            f"missing={structural['missing_in_module']} "
            f"unexpected={structural['unexpected_in_module']} "
            f"shape_mismatch={structural['shape_mismatch']}"
        )
    return {
        "step": "stream",
        "checkpoint": checkpoint.name,
        "n_unet": int(stream["n_unet"]),
        "n_vae": int(stream["n_vae"]),
        "n_core": int(stream["n_core"]),
        "n_clip_excluded": int(stream["n_clip_excluded"]),
        "n_clip_read": int(stream["n_clip_read"]),
        "n_other": int(stream["n_other"]),
        "tensor_reads": int(stream["reads"]),
        "payload_gib": float(stream["payload_gib"]),
        "largest_tensor": stream["largest_tensor"],
        "structural_exact": bool(structural["exact"]),
        "structural_n_built": int(structural["n_built"]),
        "peak_rss_mib": float(stream["peak_rss_mib"]),
        "ok": not problems,
        "problems": problems,
    }


# --------------------------------------------------------------------------- #
# step 2 -- real attn2 x single-file interface-LoRA
# --------------------------------------------------------------------------- #
def build_interface(
    *, anchor_dim: int, ctx_dim: int, prompt_tokens: int, lora_rank: int,
    device: str, dtype: torch.dtype, stage: str = "phase2a_unit",
) -> BidirectionalInterfaceLoRA:
    """The one artefact under test: anchor + bridge + guest in a single file.

    ``dtype`` is the *core* dtype (fp16 on GPU, fp32 on CPU); the trainable plane is
    normalised to :data:`TRAIN_DTYPE` here, so the same call works on both.
    """
    bridge = SdxlCondBridge(
        anchor_dim,
        n_prompt_tokens=prompt_tokens,
        prompt_dim=ctx_dim,
        pooled_dim=R.POOLED_DIM,
    )
    interface = BidirectionalInterfaceLoRA(
        anchor_dim,
        ctx_dim,
        lora_rank=lora_rank,
        anchor_family=SourceFamily.QWEN,
        guest_family=SourceFamily.SDXL_CORE,
        guest_kind=SlotKind.ITERATIVE_GEN,
        bridge=bridge,
        guest_target="unet_attn",
        extra_meta={"stage": stage, "guest_slot": "unet_cross_attention"},
    )
    return interface.to(device=device, dtype=TRAIN_DTYPE)


def _conditioning(
    interface: BidirectionalInterfaceLoRA, h_anchor: torch.Tensor,
    base: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Anchor stream -> conditioning tokens, with the anchor LoRA in the path."""
    adapted, _delta = interface.apply_anchor(h_anchor)
    bridge = interface.bridge
    if isinstance(bridge, SdxlCondBridge):
        cond = bridge(adapted, base=base)
    else:  # pragma: no cover - the generic bridge has no conditioning base
        cond = bridge(adapted)
    return cond["prompt_embeds"]


def _loss(out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    a = out.float()
    b = target.float()
    cos = 1.0 - F.cosine_similarity(a.flatten(2), b.flatten(2), dim=-1).mean()
    return F.mse_loss(a, b) + cos


def step_attn2(
    checkpoint: Path, header: R.StHeader, *, device: str, dtype: torch.dtype,
    args: argparse.Namespace, out_dir: Path,
) -> dict[str, Any]:
    bundle = R.load_sdxl_attn2_subset(
        checkpoint, header=header, max_blocks=args.max_attn_blocks,
        device=device, dtype=dtype,
    )
    ctx_dims = sorted({int(spec.ctx_dim) for spec in bundle.specs})
    if len(ctx_dims) != 1:
        return {"step": "attn2", "ok": False, "problems": [f"mixed context dims {ctx_dims}"]}
    ctx_dim = ctx_dims[0]

    for param in bundle.stack.parameters():
        param.requires_grad_(False)
    interface = build_interface(
        anchor_dim=args.anchor_dim, ctx_dim=ctx_dim, prompt_tokens=args.prompt_tokens,
        lora_rank=args.lora_rank, device=device, dtype=dtype,
    )

    gen = torch.Generator().manual_seed(args.seed)
    width = max(bundle.stack.dims)

    def noise(*shape: int, scale: float = 0.5) -> torch.Tensor:
        # fp32 activations: the frozen fp16 blocks cast internally, so the gradient
        # chain back into the interface never passes through half precision
        return (torch.randn(*shape, generator=gen) * scale).to(device=device, dtype=TRAIN_DTYPE)

    h_anchor = noise(1, 16, args.anchor_dim)
    tokens = noise(1, 40, width)
    c_base = noise(1, args.prompt_tokens, ctx_dim, scale=0.1)
    pooled_base = noise(1, R.POOLED_DIM, scale=0.1)
    # Phase 2a has no real teacher vectors yet, so the target conditioning is
    # expressed in the bridge's *own* delta basis: the micro rewrite then only
    # has to open the gate ``alpha`` (``extract_teacher.py`` / Stage A supplies
    # real Illustrious CLIP vectors on GPU, where the fit is learned properly).
    with torch.no_grad():
        adapted_init, _ = interface.apply_anchor(h_anchor)
        basis_delta = interface.bridge.deltas(adapted_init)[0]
        c_target = c_base + float(args.teacher_gain) * basis_delta

    with torch.no_grad():
        reference, delta_off = bundle.stack(tokens, c_base)
        target_out, _ = bundle.stack(tokens, c_target)

    context = _conditioning(interface, h_anchor, (c_base, pooled_base))
    with torch.no_grad():
        trained_out, delta_after = bundle.stack(tokens, context, interface=interface)

    exact_zero = bool(torch.equal(reference, trained_out)) and bool(
        delta_after is not None and torch.equal(delta_after, torch.zeros_like(delta_after))
    )
    zero_flags = interface.initial_output_is_zero()
    loss_initial = float(_loss(trained_out, target_out).detach().item())

    trainable = {
        name: param for name, param in interface.named_parameters() if param.requires_grad
    }
    def score() -> torch.Tensor:
        """Loss of the *current* weights: bridge conditioning -> real attn2."""
        context = _conditioning(interface, h_anchor, (c_base, pooled_base))
        out, _delta = bundle.stack(tokens, context, interface=interface)
        return _loss(out, target_out)

    master = R.Fp32MasterWeights(trainable, lr=args.lr)
    # the write is boundary-committed: a rate that overshoots the target on real
    # checkpoint weights is rolled back and halved instead of diverging
    rewrite = R.guarded_adam_writes(master, score, max(1, int(args.micro_steps)))
    losses = rewrite["loss_curve"]
    loss_initial = float(losses[0])
    peak_grad = rewrite["peak_grad"]

    grad_report = master.grad_report()
    context = _conditioning(interface, h_anchor, (c_base, pooled_base))
    with torch.no_grad():
        moved, delta_moved = bundle.stack(tokens, context, interface=interface)
    loss_final = float(_loss(moved, target_out).detach().item())

    finite = all(bool(torch.isfinite(param).all()) for param in interface.parameters())
    offset_after = float((moved.float() - reference.float()).abs().max().item())

    saved = interface.save(out_dir / "iface.safetensors")
    files = sorted(p.name for p in out_dir.iterdir())
    sidecars = [name for name in files if not name.endswith(".safetensors")]

    expect = {
        "anchor_family": SourceFamily.QWEN.value,
        "anchor_dim": args.anchor_dim,
        "guest_family": SourceFamily.SDXL_CORE.value,
        "guest_kind": SlotKind.ITERATIVE_GEN.value,
        "guest_dim": ctx_dim,
        "lora_rank": args.lora_rank,
    }
    reloaded = BidirectionalInterfaceLoRA.load(saved, expect=expect)
    roundtrip = bool(
        torch.equal(reloaded.flat_vector(), interface.flat_vector())
    )
    header_row = BidirectionalInterfaceLoRA.inspect(saved)

    problems: list[str] = []
    if not exact_zero:
        problems.append("untrained interface is not bit-identical to the bare attn2 stack")
    if not all(zero_flags.values()):
        problems.append(f"interface not zero at init: {zero_flags}")
    if delta_off is not None:
        problems.append("guest delta reported for an interface-less run")
    if loss_final >= loss_initial:
        problems.append(f"loss did not decrease: {loss_initial:.6f} -> {loss_final:.6f}")
    for region in ("bridge", "guest_lora"):
        row = grad_report.get(region) or {}
        reached = max(float(row.get("max_abs_grad", 0.0)), float(peak_grad.get(region, 0.0)))
        if not reached > 0.0:
            problems.append(f"no gradient ever reached {region}")
    if not finite:
        problems.append("interface holds non-finite weights after the micro rewrite")
    if not (delta_moved is not None and float(delta_moved.float().abs().max().item()) > 0.0):
        problems.append("guest delta stayed zero after training")
    if files != [saved.name] or sidecars:
        problems.append(f"output dir must hold one .safetensors, got {files}")
    if not roundtrip:
        problems.append("saved interface does not reload bit-identically")

    return {
        "step": "attn2",
        "device": device,
        "dtype": str(dtype),
        "core_dtype": str(dtype),
        "trainable_dtype": str(TRAIN_DTYPE),
        "blocks": [spec.block_path for spec in bundle.specs],
        "dims": list(bundle.stack.dims),
        "ctx_dim": ctx_dim,
        "attn2_weight_mib": bundle.weight_mib,
        "n_attn_tensors": int(bundle.n_tensors),
        "interface_params": len(trainable),
        "initial_bit_identical": exact_zero,
        "initial_zero_flags": {k: bool(v) for k, v in zero_flags.items()},
        "loss_initial": loss_initial,
        "loss_final": float(loss_final),
        "loss_curve": [float(v) for v in losses],
        "accepted_writes": int(rewrite["accepted_writes"]),
        "rolled_back_writes": int(rewrite["rolled_back_writes"]),
        "write_attempts": int(rewrite["write_attempts"]),
        "skipped_slots": int(rewrite["skipped_slots"]),
        "rollback_boundary_mib": float(rewrite["boundary_mib"]),
        "rejected_scores": [float(v) for v in rewrite["rejected_scores"]],
        "lr_start": float(rewrite["lr_start"]),
        "lr_final": float(rewrite["lr_final"]),
        "rw_version": int(master.version),
        "grad_report": grad_report,
        "grad_report_peak": peak_grad,
        "guest_delta_after_max_abs": float(
            delta_moved.float().abs().max().item() if delta_moved is not None else 0.0
        ),
        "attn2_output_offset_after_max_abs": offset_after,
        "weights_finite": finite,
        "interface_file": saved.name,
        "output_files": files,
        "n_sidecars": len(sidecars),
        "reload_roundtrip_exact": roundtrip,
        "saved_tensor_names": int(header_row["n_tensors"]),
        "saved_compat_hash": header_row["compat_hash"],
        "ok": not problems,
        "problems": problems,
    }


# --------------------------------------------------------------------------- #
# step 3 -- real VAE only
# --------------------------------------------------------------------------- #
def step_vae(
    checkpoint: Path, header: R.StHeader, *, device: str, dtype: torch.dtype,
    latent_side: int,
) -> dict[str, Any]:
    vae = R.load_sdxl_vae_only(checkpoint, header=header, device=device, dtype=dtype)
    factor = 2 ** (len(vae.config["block_out_channels"]) - 1)
    latent = torch.randn(1, int(vae.config["latent_channels"]), latent_side, latent_side)
    latent = latent.to(device=device, dtype=dtype)
    with torch.no_grad():
        image = vae.decode(latent)
    shape = tuple(int(d) for d in image.shape)
    expected = (1, 3, latent_side * factor, latent_side * factor)
    finite = bool(torch.isfinite(image).all())
    mapping = vae.mapping.as_dict()
    n_tensors = int(vae.n_tensors)
    weight_mib = float(vae.weight_mib)
    latent_channels = int(vae.config["latent_channels"])
    n_mapped = int(mapping["n_mapped"])
    n_unmapped = int(mapping["n_unmapped"])
    del image, latent, vae

    problems: list[str] = []
    if shape != expected:
        problems.append(f"decoded shape {shape} != expected {expected}")
    if not finite:
        problems.append("decoded image holds NaN / Inf")
    if n_tensors < 8:
        problems.append(f"suspiciously few VAE tensors: {n_tensors}")
    if n_unmapped:
        problems.append(f"unmapped VAE keys: {n_unmapped}")
    return {
        "step": "vae",
        "device": device,
        "dtype": str(dtype),
        "n_tensors": n_tensors,
        "weight_mib": weight_mib,
        "spatial_factor": int(factor),
        "latent_shape": [1, latent_channels, latent_side, latent_side],
        "image_shape": list(shape),
        "expected_image_shape": list(expected),
        "finite": finite,
        "mapping_n": n_mapped,
        "mapping_unmapped": n_unmapped,
        "ok": not problems,
        "problems": problems,
    }


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Phase 2a real-core verification inside the live-service memory budget.",
    )
    parser.add_argument("--checkpoint", default=os.environ.get(DEFAULT_ENV, ""),
                        help="SDXL checkpoint; defaults to $%s" % DEFAULT_ENV)
    parser.add_argument("--device", default="cpu", help="'cpu' or a CUDA device index/name")
    parser.add_argument("--min-free-mib", type=int, default=1400,
                        help="refuse to run on CUDA below this much free VRAM")
    parser.add_argument("--max-reserved-mib", type=int, default=600,
                        help="fail the run if torch reserves more than this")
    parser.add_argument("--output-iflora", default="",
                        help="directory for the verification interface-LoRA (temp dir if unset)")
    parser.add_argument("--cleanup", action="store_true",
                        help="delete the output directory before exiting")
    parser.add_argument("--anchor-dim", type=int, default=2048,
                        help="anchor hidden width (dummy tensor; no anchor model is loaded)")
    parser.add_argument("--prompt-tokens", type=int, default=77)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--max-attn-blocks", type=int, default=4)
    parser.add_argument("--micro-steps", type=int, default=3)
    parser.add_argument(
        "--lr", type=float, default=5e-3,
        help="Adam rate for the in-place micro rewrite (kept small so a few RW "
             "steps monotonically lower the loss instead of overshooting the gate)")
    parser.add_argument("--latent-side", type=int, default=32)
    parser.add_argument(
        "--teacher-gain", type=float, default=0.35,
        help="amplitude of the synthetic teacher delta the gate must open to")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--json-out", default="", help="also write the JSON report here")
    args = parser.parse_args(argv)
    device = str(args.device).strip().lower()
    if device in {"gpu", "cuda"}:
        device = "cuda"
    elif device.isdigit():
        device = f"cuda:{device}"
    args.device = device
    return args


def report_reason_free(free_mib: float, args: argparse.Namespace) -> str:
    """One-line free-VRAM refusal reason (kept in ``reason`` *and* ``problems``)."""
    return (
        f"only {free_mib:.0f} MiB free on {args.device}; refusing to load weights "
        f"below the {args.min_free_mib} MiB guard so the running service stays safe"
    )


def run(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    if not args.checkpoint:
        return {"ok": False, "problems": [f"no checkpoint: pass --checkpoint or set {DEFAULT_ENV}"]}, EXIT_ARGS
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        return {"ok": False, "problems": [f"checkpoint not found: {checkpoint.name}"]}, EXIT_ARGS

    # one seed drives every random draw (bridge init + synthetic feeds), so the
    # report is reproducible run to run
    torch.manual_seed(int(args.seed))

    out_dir = Path(args.output_iflora) if args.output_iflora else Path(tempfile.mkdtemp(prefix="xmoe_iflora_"))
    out_dir.mkdir(parents=True, exist_ok=True)

    free_before = free_vram_mib(args.device)
    if free_before is not None and free_before < float(args.min_free_mib):
        return {
            "ok": False,
            "refused": True,
            "reason": report_reason_free(free_before, args),
            "problems": [report_reason_free(free_before, args)],
            "free_vram_before_mib": free_before,
        }, EXIT_LOW_VRAM

    release(args.device)
    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    header = R.open_header(checkpoint)

    # MemAvailable is the number that says whether the live service is at risk:
    # unlike RSS it ignores reclaimable file pages, which is what an mmap scan of a
    # ~5 GiB checkpoint leaves behind (see ``R.drop_file_cache``)
    mem_before = R.mem_available_mib()
    report: dict[str, Any] = {
        "tool": "verify_illustrious_unit",
        "checkpoint": checkpoint.name,
        "device": args.device,
        "dtype": str(dtype),
        "core_dtype": str(dtype),
        "trainable_dtype": str(TRAIN_DTYPE),
        "free_vram_before_mib": free_before,
        "mem_available_before_mib": mem_before,
        "steps": [],
    }
    exit_code = EXIT_OK
    steps = report["steps"]

    steps.append(step_stream(checkpoint))
    dropped = R.drop_file_cache(checkpoint)
    release(args.device)

    attn2 = step_attn2(
        checkpoint, header, device=args.device, dtype=dtype, args=args, out_dir=out_dir
    )
    report["attn2_peak"] = torch_mem_mib()
    report["attn2_rss_mib"] = R.peak_rss_mib()
    steps.append(attn2)
    release(args.device)

    vae = step_vae(
        checkpoint, header, device=args.device, dtype=dtype, latent_side=args.latent_side
    )
    report["vae_peak"] = torch_mem_mib()
    steps.append(vae)
    release(args.device)

    peaks = [dict(row, **{"peak_rss_mib": R.peak_rss_mib()}) for row in (report["attn2_peak"], report["vae_peak"])]
    reserved = max([float(row["max_reserved_mib"]) for row in peaks] + [0.0])
    mem_after = R.mem_available_mib()
    report["memory"] = {
        "device": args.device,
        "max_reserved_mib": reserved,
        "max_allocated_mib": max([float(row["max_allocated_mib"]) for row in peaks] + [0.0]),
        "max_reserved_budget_mib": float(args.max_reserved_mib),
        "peak_rss_mib": R.peak_rss_mib(),
        "rss_mib": R.rss_mib(),
        "mem_available_before_mib": mem_before,
        "mem_available_after_mib": mem_after,
        "mem_available_used_mib": (
            round(mem_before - mem_after, 1)
            if mem_before is not None and mem_after is not None
            else None
        ),
        "page_cache_dropped": dropped,
        "free_vram_after_mib": free_vram_mib(args.device),
    }
    if not all(bool(step["ok"]) for step in steps):
        exit_code = EXIT_VERIFY
    if reserved > float(args.max_reserved_mib):
        report.setdefault("problems", []).append(
            f"torch reserved {reserved:.1f} MiB > budget {args.max_reserved_mib} MiB"
        )
        exit_code = EXIT_BUDGET
    report["ok"] = exit_code == EXIT_OK
    if args.cleanup and not args.output_iflora:
        shutil.rmtree(out_dir, ignore_errors=True)
        report["output_dir"] = "(temporary, removed)"
    else:
        report["output_dir"] = str(out_dir)
    return report, exit_code


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report, exit_code = run(args)
    text = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    print(text)
    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(text + "\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
