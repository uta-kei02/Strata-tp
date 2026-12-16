#!/usr/bin/env python3
"""Phase 2b: full CLIP-free Illustrious coupling test -- run it with 8010 stopped.

One single denoise *timestep* through the whole pipeline, no sampler loop and no
picture: the entire UNet (4.78 GiB fp16) plus the VAE (160 MiB) plus one
single-file bidirectional interface-LoRA live on the same device and the anchor
conditioning comes out of ``SdxlCondBridge`` instead of a text encoder.  What has
to hold is the coupling, not the aesthetics:

1. with CLIP gone the bridge output (``prompt_embeds [1, 77, ctx]`` and ``pooled
   [1, 1280]``, wrapped as ``added_cond_kwargs``) drives a 1-step UNet forward
   that stays finite;
2. an untrained interface leaves the UNet output **bit identical** (guest delta
   exactly zero), and after a few in-place micro rewrites the same forward moves
   by a controlled finite amount -- with gradient reaching ``bridge`` *and*
   ``guest_lora`` and the loss falling;
3. the trained interface round-trips through exactly one ``.safetensors`` file;
4. peak device memory is reported against ``--budget-gib`` and against the
   ``--peak-target-gib`` envelope (7.0-7.5 GiB of the 9.4 GiB free on the auxiliary
   GPU).  The UNet runs with **gradient checkpointing** on during the micro rewrite
   (``--gradient-checkpointing 1``, the default); the OFF/ON comparison stays under
   ``torch.no_grad()`` so it recomputes nothing, and only the writing step keeps a
   graph -- which is what dropped the 640 MiB-per-layer score matrices out of the
   critical path after the first real attempt OOMed inside ``attn1``.
5. the resident core dtype comes from ``--dtype {auto,bf16,fp16}`` (default
   ``auto``: ``bfloat16`` on a CUDA device that supports it, otherwise ``fp16``,
   ``fp32`` on CPU).  ``auto`` prefers bf16 because an fp16 *backward* through the
   real 4.8 GiB UNet overflows the 65504 ceiling and hands Adam a NaN gradient --
   14 attempts, 14 rollbacks, at every learning rate -- while bf16 costs the same
   2 bytes per element and carries the fp32 exponent;
6. ``memory.peak_mib`` is the **run-wide** maximum, i.e. ``max`` over the per-step
   peaks recorded in ``memory.step_peaks``.  Each step hands the arena back with
   ``reset_peak_memory_stats()``, so reading the counters once at the end only ever
   saw the last step and reported the 100 MiB VAE instead of the 6174 MiB UNet.

Misfire guards -- this is the script most likely to OOM a live service:

* ``--dry-run`` never touches a GPU: a synthetic mini checkpoint is written into a
  temp dir and ``torch.cuda.mem_get_info`` is never called at all;
* a real run needs ``--allow-full-gpu``, and the check happens *before* the first
  weight file is opened;
* even with the flag, free VRAM below ``--min-free-mib`` (8 GB) refuses the run
  with exit 3 -- which is precisely what happens while the service is live.

Checkpoint path: ``--checkpoint`` or ``JFL_SUBMODEL_PATH`` (no host path baked in).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<aux idx> \
      JFL_SUBMODEL_PATH=/path/to/core.safetensors \
      python experiments/comfy_bridge/verify_illustrious_integration.py \
        --allow-full-gpu --device cuda --latent-side 128

Exit codes: 0 ok, 2 bad invocation / refused, 3 not enough free VRAM,
4 over budget, 5 a verification step failed.

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<aux idx> \
      JFL_SUBMODEL_PATH=/path/to/core.safetensors \
      python experiments/comfy_bridge/verify_illustrious_integration.py \
        --allow-full-gpu --device cuda --latent-side 128 --dtype auto
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import torch  # noqa: E402

from xmoe_rw.interface_lora import (  # noqa: E402
    BidirectionalInterfaceLoRA,
    SourceFamily,
    SlotKind,
)
from xmoe_rw.loaders import sdxl_runtime as R  # noqa: E402
import verify_illustrious_unit as U  # noqa: E402

MIB = 1024 * 1024
GIB = 1024**3

EXIT_OK = 0
EXIT_ARGS = 2
EXIT_LOW_VRAM = 3
EXIT_BUDGET = 4
EXIT_VERIFY = 5

DEFAULT_ENV = "JFL_SUBMODEL_PATH"
#: the synthetic fixture only exists at its own resolution
DRY_SAMPLE_SIDE = 8
DRY_VAE_SIDE = 8


def memory_mib(device: str) -> dict[str, float]:
    """Device peak counters, without ever waking the GPU for a CPU run."""
    if not device.startswith("cuda"):
        return {"max_allocated_mib": 0.0, "max_reserved_mib": 0.0}
    return U.torch_mem_mib()


def step_peak(name: str, stats: dict[str, float]) -> dict[str, float]:
    """One step's peak, as it must be summed into the run-wide peak later."""
    allocated = float(stats.get("max_allocated_mib", 0.0))
    reserved = float(stats.get("max_reserved_mib", 0.0))
    return {
        "step": str(name),
        "max_allocated_mib": allocated,
        "max_reserved_mib": reserved,
        "peak_mib": round(max(allocated, reserved), 1),
    }


def _condition(
    interface: BidirectionalInterfaceLoRA,
    h_anchor: torch.Tensor,
    base: tuple[torch.Tensor, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Anchor stream -> the ``(prompt_embeds, pooled)`` pair, anchor LoRA included."""
    adapted, _delta = interface.apply_anchor(h_anchor)
    return interface.bridge(adapted, base=base)


def _added(pooled: torch.Tensor, time_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """SDXL's ``added_cond_kwargs``: pooled text embedding + the 6x256 time ids."""
    return {"text_embeds": pooled, "time_ids": time_ids}


# --------------------------------------------------------------------------- #
# step 1 -- one UNet timestep with the bridge in place of CLIP
# --------------------------------------------------------------------------- #
def step_coupling(
    checkpoint: Path,
    header: R.StHeader | None,
    *,
    device: str,
    dtype: torch.dtype,
    sample_side: int,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, Any]:
    # on by default: the micro rewrite is the only grad pass in this step, and
    # recomputing its activations is far cheaper than holding them (a 64x64 layer
    # alone used to cost 640 MiB of score matrix)
    checkpointing = bool(int(getattr(args, "gradient_checkpointing", 1)))
    handle = R.load_sdxl_unet_only(
        checkpoint, header=header, device=device, dtype=dtype,
        gradient_checkpointing=checkpointing,
    )
    unet = handle.model
    core_label = str(dtype)
    for param in unet.parameters():
        param.requires_grad_(False)
    ctx_dim = int(handle.spec.ctx_dim)
    interface = U.build_interface(
        anchor_dim=args.anchor_dim, ctx_dim=ctx_dim, prompt_tokens=args.prompt_tokens,
        lora_rank=args.lora_rank, device=device, dtype=dtype, stage="phase2b_integration",
    )

    gen = torch.Generator().manual_seed(int(args.seed) + 1)

    def noise(*shape: int, scale: float = 0.5) -> torch.Tensor:
        # fp32 drives the trainable plane; ``LiteSdxlUnet.forward`` casts every float
        # input to the core dtype at its boundary, so an fp16 UNet stays an fp16 UNet
        return (torch.randn(*shape, generator=gen) * scale).to(device=device, dtype=U.TRAIN_DTYPE)

    sample = noise(1, int(handle.spec.in_channels), int(sample_side), int(sample_side))
    timestep = torch.tensor([1.0], device=device, dtype=U.TRAIN_DTYPE)
    h_anchor = noise(1, 16, args.anchor_dim)
    c_base = noise(1, args.prompt_tokens, ctx_dim, scale=0.1)
    pooled_base = noise(1, R.POOLED_DIM, scale=0.1)
    time_ids = noise(1, R.TIME_IDS_DIM, scale=0.1)

    # Phase 2b still has no real teacher image, so (as in Phase 2a) the target
    # conditioning is expressed in the bridge's own delta basis: opening the gate
    # ``alpha`` is exactly what lowers the loss. ``extract_teacher.py`` + Stage A
    # replace this with Illustrious CLIP vectors on GPU.
    with torch.no_grad():
        adapted_init, _ = interface.apply_anchor(h_anchor)
        basis_pe, basis_pooled = interface.bridge.deltas(adapted_init)
        gain = float(args.teacher_gain)
        c_target = c_base + gain * basis_pe
        added_target = _added(pooled_base + gain * basis_pooled, time_ids)
        target_out = unet(sample, timestep, c_target, added_target)
        target_shape = tuple(int(d) for d in target_out.shape)

    with torch.no_grad():
        cond_init = _condition(interface, h_anchor, (c_base, pooled_base))
        ctx_init = cond_init["prompt_embeds"]
        ctx_guest, delta_off = interface.apply_guest(ctx_init)
        reference = unet(sample, timestep, ctx_init, _added(pooled_base, time_ids))
        trained_out = unet(sample, timestep, ctx_guest, _added(cond_init["pooled"], time_ids))
    base_exact = bool(
        torch.equal(ctx_init, c_base) and torch.equal(cond_init["pooled"], pooled_base)
    )
    delta_exact_zero = bool(
        delta_off is not None and torch.equal(delta_off, torch.zeros_like(delta_off))
    )
    bit_identical = bool(torch.equal(reference, trained_out)) and delta_exact_zero
    zero_flags = interface.initial_output_is_zero()
    loss_initial = float(U._loss(trained_out, target_out).detach().item())

    trainable = {
        name: param for name, param in interface.named_parameters() if param.requires_grad
    }
    def score() -> torch.Tensor:
        """Loss of the *current* weights: bridge -> guest_lora -> real UNet."""
        cond = _condition(interface, h_anchor, (c_base, pooled_base))
        ctx, _delta = interface.apply_guest(cond["prompt_embeds"])
        return U._loss(unet(sample, timestep, ctx, _added(cond["pooled"], time_ids)), target_out)

    master = R.Fp32MasterWeights(trainable, lr=args.lr)
    # boundary-committed writes only: an overshooting rate is rolled back and
    # halved, so a real UNet cannot be walked off the target by one hot step.  A
    # non-finite gradient is refused outright (and stops the loop): an Adam write
    # cannot average away a NaN, and the rate ladder below cannot fix it either
    rewrite = R.guarded_adam_writes(
        master,
        score,
        max(1, int(args.micro_steps)),
        max_grad_norm=float(args.max_grad_norm),
    )
    losses = rewrite["loss_curve"]
    loss_initial = float(losses[0])
    peak_grad = rewrite["peak_grad"]

    grad_report = master.grad_report()
    with torch.no_grad():
        cond_after = _condition(interface, h_anchor, (c_base, pooled_base))
        ctx_after, delta_after = interface.apply_guest(cond_after["prompt_embeds"])
        moved = unet(sample, timestep, ctx_after, _added(cond_after["pooled"], time_ids))
    loss_final = float(U._loss(moved, target_out).detach().item())
    offset_after = float((moved.float() - reference.float()).abs().max().item())
    out_finite = bool(torch.isfinite(moved).all()) and bool(torch.isfinite(reference).all())
    weights_finite = all(bool(torch.isfinite(p).all()) for p in interface.parameters())

    saved = interface.save(out_dir / "iface.safetensors")
    files = sorted(p.name for p in out_dir.iterdir())
    sidecars = [name for name in files if not name.endswith(".safetensors")]
    expect = {
        "anchor_family": SourceFamily.QWEN.value,
        "anchor_dim": int(args.anchor_dim),
        "guest_family": SourceFamily.SDXL_CORE.value,
        "guest_kind": SlotKind.ITERATIVE_GEN.value,
        "guest_dim": ctx_dim,
        "lora_rank": int(args.lora_rank),
    }
    reloaded = BidirectionalInterfaceLoRA.load(saved, expect=expect)
    roundtrip = bool(torch.equal(reloaded.flat_vector(), interface.flat_vector()))
    header_row = BidirectionalInterfaceLoRA.inspect(saved)
    delta_after_max = float(delta_after.float().abs().max().item()) if delta_after is not None else 0.0

    problems: list[str] = []
    if not base_exact:
        problems.append("untrained bridge conditioning is not the exact base tensor pair")
    if not bit_identical:
        problems.append("untrained interface does not leave the UNet output bit-identical")
    if not all(zero_flags.values()):
        problems.append(f"interface not zero at init: {zero_flags}")
    if loss_final >= loss_initial:
        problems.append(f"loss did not decrease: {loss_initial:.6f} -> {loss_final:.6f}")
    for region in ("bridge", "guest_lora"):
        row = grad_report.get(region) or {}
        reached = max(float(row.get("max_abs_grad", 0.0)), float(peak_grad.get(region, 0.0)))
        if not reached > 0.0:
            problems.append(f"no gradient ever reached {region}")
    if not out_finite:
        problems.append("UNet output holds non-finite values")
    if not weights_finite:
        problems.append("interface holds non-finite weights after the micro rewrite")
    if int(rewrite["refused_writes"]):
        # the one failure mode the rate ladder provably cannot cure
        problems.append(
            f"{int(rewrite['refused_writes'])} write(s) refused: the backward pass "
            f"produced a non-finite gradient "
            f"{[row['params'] for row in rewrite['grad_refusals']]}; a {core_label} "
            f"core overflows in backward, re-run with --dtype bf16 (or --dtype auto)"
        )
    if not delta_after_max > 0.0:
        problems.append("guest delta stayed zero after training")
    if not offset_after > 0.0:
        problems.append("UNet output did not move after training")
    if files != [saved.name] or sidecars:
        problems.append(f"output dir must hold one .safetensors, got {files}")
    if not roundtrip:
        problems.append("saved interface does not reload bit-identically")

    report = handle.describe()
    report.update(
        {
            "step": "unet",
            "device": device,
            "dtype": str(dtype),
            "sample_shape": [int(d) for d in sample.shape],
            "unet_output_shape": list(target_shape),
            "context_shape": list(ctx_init.shape),
            "pooled_shape": list(cond_init["pooled"].shape),
            "time_ids_dim": int(R.TIME_IDS_DIM),
            "adm_in_channels": int(handle.spec.adm_in_channels),
            "ctx_dim": ctx_dim,
            "core_dtype": str(dtype),
            "trainable_dtype": str(U.TRAIN_DTYPE),
            "interface_params": len(trainable),
            "initial_conditioning_is_base": base_exact,
            "initial_guest_delta_zero": delta_exact_zero,
            "initial_bit_identical": bit_identical,
            "initial_zero_flags": {key: bool(value) for key, value in zero_flags.items()},
            "loss_initial": loss_initial,
            "loss_final": loss_final,
            "loss_curve": [float(value) for value in losses],
            "accepted_writes": int(rewrite["accepted_writes"]),
            "rolled_back_writes": int(rewrite["rolled_back_writes"]),
            "write_attempts": int(rewrite["write_attempts"]),
            "skipped_slots": int(rewrite["skipped_slots"]),
            "rejected_scores": [float(value) for value in rewrite["rejected_scores"]],
            "refused_writes": int(rewrite["refused_writes"]),
            "clipped_writes": int(rewrite["clipped_writes"]),
            "grad_refusals": list(rewrite["grad_refusals"]),
            "lr_start": float(rewrite["lr_start"]),
            "lr_final": float(rewrite["lr_final"]),
            "max_grad_norm": float(rewrite["max_grad_norm"]),
            "peak_non_finite_grad_params": dict(rewrite["peak_non_finite_grad_params"]),
            "rw_version": int(master.version),
            "grad_report": grad_report,
            "grad_report_peak": peak_grad,
            "guest_delta_after_max_abs": delta_after_max,
            "unet_output_offset_after_max_abs": offset_after,
            "unet_output_finite": out_finite,
            "weights_finite": weights_finite,
            "interface_file": saved.name,
            "output_files": files,
            "n_sidecars": len(sidecars),
            "reload_roundtrip_exact": roundtrip,
            "saved_tensor_names": int(header_row["n_tensors"]),
            "saved_compat_hash": header_row["compat_hash"],
            "peak_after_unet": memory_mib(device),
            "gradient_checkpointing": checkpointing,
            "problems": problems,
        }
    )
    report["ok"] = not problems
    del unet, handle, sample, reference, trained_out, moved, target_out
    return report


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Phase 2b full-core coupling test (one UNet timestep, no image). "
            "Refuses to load anything unless --dry-run or --allow-full-gpu."
        ),
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="CPU only: build a synthetic mini checkpoint, never touch a GPU")
    parser.add_argument("--checkpoint", default=os.environ.get(DEFAULT_ENV, ""),
                        help="SDXL checkpoint; defaults to $%s" % DEFAULT_ENV)
    parser.add_argument("--allow-full-gpu", action="store_true",
                        help="required for any real (non --dry-run) run")
    parser.add_argument("--device", default="cuda", help="'cuda' or a CUDA device index")
    parser.add_argument("--min-free-mib", type=int, default=8000,
                        help="refuse a real run below this much free VRAM")
    parser.add_argument("--budget-gib", type=float, default=9.0,
                        help="peak torch device memory allowed for the coupling run")
    parser.add_argument("--peak-target-gib", type=float, default=7.5,
                        help="reported memory envelope (reported only; --budget-gib is fatal)")
    parser.add_argument("--gradient-checkpointing", type=int, choices=(0, 1), default=1,
                        help="recompute UNet activations during the micro rewrite (default: on)")
    parser.add_argument("--dtype", default="auto", choices=tuple(sorted(R.CORE_DTYPE_ALIASES)),
                        help=(
                            "resident core dtype; auto = bf16 on CUDA when supported "
                            "(no fp16 backward overflow), fp16 otherwise, fp32 on CPU"
                        ))
    parser.add_argument("--max-grad-norm", type=float, default=1.0,
                        help="clip the interface gradient to this global norm before each "
                        "Adam write (0 disables clipping)")
    parser.add_argument("--output-iflora", default="",
                        help="directory for the interface-LoRA (temp dir if unset)")
    parser.add_argument("--anchor-dim", type=int, default=2048,
                        help="anchor hidden width (dummy tensor; no anchor model is loaded)")
    parser.add_argument("--prompt-tokens", type=int, default=77)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--micro-steps", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-3,
                        help="Adam rate for the in-place micro rewrite")
    parser.add_argument("--teacher-gain", type=float, default=0.35,
                        help="amplitude of the synthetic teacher delta the gate must open to")
    parser.add_argument("--latent-side", type=int, default=128,
                        help="UNet latent side for the real run (the fixture clamps to %d)" % DRY_SAMPLE_SIDE)
    parser.add_argument("--vae-latent-side", type=int, default=32,
                        help="VAE decode latent side (kept small: no picture is drawn)")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--json-out", default="", help="also write the JSON report here")
    args = parser.parse_args(argv)
    device = str(args.device).strip().lower()
    if device in {"gpu", "cuda"}:
        device = "cuda"
    elif device.isdigit():
        device = f"cuda:{device}"
    if args.dry_run:
        device = "cpu"
    args.device = device
    return args


def run(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    # one seed drives every draw (bridge init + synthetic feeds) -> reproducible
    torch.manual_seed(int(args.seed))

    holder = tempfile.TemporaryDirectory(prefix="xmoe_p2b_")
    tmp = Path(holder.name)
    try:
        return _run(args, tmp)
    finally:
        holder.cleanup()


def _run(args: argparse.Namespace, tmp: Path) -> tuple[dict[str, Any], int]:
    out_dir = Path(args.output_iflora) if args.output_iflora else (tmp / "iflora")
    out_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "tool": "verify_illustrious_integration",
        "mode": "dry-run" if args.dry_run else "full",
        "device": args.device,
        "steps": [],
    }

    if args.dry_run:
        fixture = R.write_synthetic_sdxl(tmp / "synthetic.safetensors", seed=int(args.seed))
        if fixture["problems"]:
            return {
                "ok": False,
                "mode": "dry-run",
                "problems": [f"synthetic fixture: {row}" for row in fixture["problems"]],
            }, EXIT_VERIFY
        checkpoint = Path(fixture["path"])
        report["fixture"] = {key: value for key, value in fixture.items() if key != "path"}
        sample_side = min(int(args.latent_side), DRY_SAMPLE_SIDE)
        vae_side = min(int(args.vae_latent_side), DRY_VAE_SIDE)
    else:
        if not args.allow_full_gpu:
            reason = (
                "a real coupling run loads the whole 4.8 GiB UNet; pass --allow-full-gpu "
                "once the production service is stopped (or use --dry-run)"
            )
            return {
                "ok": False,
                "refused": True,
                "reason": reason,
                "problems": [reason],
            }, EXIT_ARGS
        if not args.device.startswith("cuda"):
            return {
                "ok": False,
                "problems": ["a real coupling run needs a CUDA device (or use --dry-run)"],
            }, EXIT_ARGS
        # the free-VRAM gate runs first: with the service live the operator gets
        # "is the service still live?" instead of a path complaint, and not one
        # weight byte is opened either way
        free = U.free_vram_mib(args.device)
        if free is None:
            reason = f"no CUDA device visible as {args.device}"
            return {
                "ok": False,
                "refused": True,
                "reason": reason,
                "problems": [reason],
            }, EXIT_ARGS
        report["free_vram_before_mib"] = free
        if free < float(args.min_free_mib):
            reason = (
                f"only {free:.0f} MiB free on {args.device}; refusing to load the full core "
                f"below the {args.min_free_mib} MiB guard (is the service still live?)"
            )
            return {
                "ok": False,
                "refused": True,
                "reason": reason,
                "problems": [reason],
                "free_vram_before_mib": free,
            }, EXIT_LOW_VRAM
        if not args.checkpoint:
            return {
                "ok": False,
                "problems": [f"no checkpoint: pass --checkpoint or set {DEFAULT_ENV}"],
            }, EXIT_ARGS
        checkpoint = Path(args.checkpoint)
        if not checkpoint.is_file():
            return {
                "ok": False,
                "problems": [f"checkpoint not found: {checkpoint.name}"],
            }, EXIT_ARGS
        sample_side = int(args.latent_side)
        vae_side = int(args.vae_latent_side)

    report["checkpoint"] = checkpoint.name
    report["sample_side"] = sample_side
    report["vae_latent_side"] = vae_side
    try:
        dtype, selection = R.resolve_core_dtype(args.device, str(args.dtype))
    except R.RuntimeLoadError as exc:
        return {
            "ok": False,
            "mode": report["mode"],
            "problems": [str(exc)],
        }, EXIT_ARGS
    report["dtype"] = str(dtype)
    report["core_dtype_selection"] = selection
    header = R.open_header(checkpoint)

    exit_code = EXIT_OK
    steps: list[dict[str, Any]] = report["steps"]
    # ``U.release`` hands the arena back *between* steps, and
    # ``reset_peak_memory_stats`` (inside it) puts the peak back at the live
    # baseline, so the run-wide peak is the max over the per-step peaks.  Reading
    # the counters once after the last step is what reported 100 MiB -- the VAE --
    # while the UNet had needed 6174 MiB.
    step_peaks: list[dict[str, float]] = []
    try:
        coupling = step_coupling(
            checkpoint, header, device=args.device, dtype=dtype,
            sample_side=sample_side, args=args, out_dir=out_dir,
        )
    except R.RuntimeLoadError as exc:
        return {
            "ok": False,
            "mode": report["mode"],
            "checkpoint": checkpoint.name,
            "problems": [f"UNet load/forward failed: {exc}"],
        }, EXIT_VERIFY
    steps.append(coupling)
    step_peaks.append(step_peak("unet", dict(coupling.get("peak_after_unet") or {})))
    U.release(args.device)

    vae = U.step_vae(checkpoint, header, device=args.device, dtype=dtype, latent_side=vae_side)
    vae_peak = step_peak("vae", memory_mib(args.device))
    vae["peak_after_vae"] = {
        "max_allocated_mib": vae_peak["max_allocated_mib"],
        "max_reserved_mib": vae_peak["max_reserved_mib"],
    }
    steps.append(vae)
    step_peaks.append(vae_peak)
    U.release(args.device)

    peak_allocated = max([float(row["max_allocated_mib"]) for row in step_peaks] or [0.0])
    peak_reserved = max([float(row["max_reserved_mib"]) for row in step_peaks] or [0.0])
    stats = {"max_allocated_mib": peak_allocated, "max_reserved_mib": peak_reserved}
    peak_mib = max(peak_allocated, peak_reserved)
    budget_mib = float(args.budget_gib) * 1024.0
    report["memory"] = {
        "device": args.device,
        "max_allocated_mib": float(stats["max_allocated_mib"]),
        "max_reserved_mib": float(stats["max_reserved_mib"]),
        # every step measured on its own, so the run-wide numbers can be audited
        "step_peaks": step_peaks,
        "peak_mib": round(peak_mib, 1),
        "budget_gib": float(args.budget_gib),
        "target_gib": float(args.peak_target_gib),
        "within_budget": bool(peak_mib <= budget_mib),
        "within_target": bool(peak_mib <= float(args.peak_target_gib) * 1024.0),
        "gradient_checkpointing": bool(int(args.gradient_checkpointing)),
        "peak_rss_mib": R.peak_rss_mib(),
        # a CPU run must not call a CUDA query at all, not even a read-only one
        "free_vram_after_mib": (
            U.free_vram_mib(args.device) if args.device.startswith("cuda") else None
        ),
        "measured": bool(args.device.startswith("cuda")),
    }
    if not all(bool(step.get("ok")) for step in steps):
        exit_code = EXIT_VERIFY
    if not report["memory"]["within_budget"]:
        report.setdefault("problems", []).append(
            f"device memory peaked at {peak_mib:.1f} MiB > budget {budget_mib:.0f} MiB"
        )
        exit_code = EXIT_BUDGET
    report["ok"] = exit_code == EXIT_OK
    report["output_dir"] = str(out_dir) if args.output_iflora else "(temporary, removed)"
    return report, exit_code


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    report, exit_code = run(args)
    text = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    print(text)
    if args.json_out:
        target = Path(args.json_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
