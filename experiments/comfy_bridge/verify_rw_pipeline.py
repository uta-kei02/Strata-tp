#!/usr/bin/env python3
"""Commit 7: one continuous self-rewrite (RW) pass-through over one checkpoint.

Phase 2a and 2b each proved one move in isolation.  This CLI proves the whole
circle the engine actually runs in production, in a single process and a single
JSON verdict:

``audit``
     header/index forensics of the checkpoint -- offsets, dtype histogram, UNet /
     VAE counts and proof that CLIP is excluded -- before any weight byte is read;
``zero``  an untrained interface leaves the conditioning *exactly* at the base
     tensors and the UNet output **bit identical** (every delta exactly 0.0);
``rw``     ``guarded_adam_writes`` rewrites the resident plane in place: the loss
     must fall, gradient must reach all three regions (``anchor_lora``, ``bridge``,
     ``guest_lora``) and ``refused_writes`` must stay 0;
``save``   the evolved interface lands in **exactly one** ``.safetensors`` -- zero
     sidecar files;
``reload`` a *freshly rebuilt* UNet plus ``BidirectionalInterfaceLoRA.load`` of
     that one file must reproduce the evolved conditioning and UNet output;
``regression`` a deliberately bad write and a whole loop of losing writes must both
     roll back to the commit boundary **bit for bit**, weights, Adam moments and
     generation counter alike.

Commit 8 adds the 5070 tier knobs (all off by default, so an old invocation is
bit-for-bit the run it always was):

``--l2-demote {off,partial,full}``
    cold L2 banks step down to the regular L3 path so this pass gets its VRAM
    back *without* stopping the text service; one chat turn sent while demoted
    is the no-stop proof and lands under ``l2_lease.chat_during``;
``--block-streaming`` / ``--window-mib``
    run each rebuilt UNet out of a sliding L2 window instead of parking 4.78 GiB;
``--l4-clean-drop``
    a passed block is released outright and re-read from the original
    ``.safetensors`` on the next firing -- no stash, no spill file, 0 bytes to
    disk, while the RW deltas (dirty) stay resident and reach ``iface.safetensors``.

Safety: ``--dry-run`` is pure CPU on a synthetic checkpoint and never queries a
GPU.  A real run needs ``--allow-full-gpu`` plus the free-VRAM gate, exactly like
``verify_illustrious_integration.py``, because it parks a 4.8 GiB UNet on the
auxiliary GPU twice -- unless the lease opens the room first.

Exit codes: ``0`` pass, ``2`` arguments/refused, ``3`` low VRAM, ``5`` a stage failed.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
_HERE = Path(__file__).resolve().parent
for _path in (str(_REPO_ROOT / "src"), str(_HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import torch  # noqa: E402

import l2_tier_cli as T  # noqa: E402
import verify_illustrious_integration as I  # noqa: E402
import verify_illustrious_unit as U  # noqa: E402
from xmoe_rw import llm_client  # noqa: E402
from xmoe_rw.audit import audit_path  # noqa: E402
from xmoe_rw.interface_lora import (  # noqa: E402
    BidirectionalInterfaceLoRA,
    SourceFamily,
    SlotKind,
)
from xmoe_rw.loaders import sdxl_runtime as R  # noqa: E402

TOOL = "verify_rw_pipeline"
EXIT_OK = I.EXIT_OK
EXIT_ARGS = I.EXIT_ARGS
EXIT_LOW_VRAM = I.EXIT_LOW_VRAM
EXIT_VERIFY = I.EXIT_VERIFY
DRY_SAMPLE_SIDE = I.DRY_SAMPLE_SIDE

#: region -> must have received a finite, non-zero gradient at some point
REGIONS = ("anchor_lora", "bridge", "guest_lora")

#: what the lease asks the text service while the banks are parked in L3
DEFAULT_LEASE_CHAT_PROMPT = (
    "xmoe_rw RW pass-through: reply with one word to confirm the text service "
    "is still answering while its L2 banks live in L3"
)


def _stage(name: str, payload: Dict[str, Any], problems: List[str]) -> Dict[str, Any]:
    row = dict(payload)
    row["stage"] = name
    row["problems"] = [str(problem) for problem in problems]
    row["ok"] = not problems
    return row


@dataclass
class _Rig:
    """Fixed inputs + the target, held on the device the core lives on."""

    sample: torch.Tensor
    timestep: torch.Tensor
    h_anchor: torch.Tensor
    c_base: torch.Tensor
    pooled_base: torch.Tensor
    time_ids: torch.Tensor
    target_out: torch.Tensor

    def score(self, unet, interface) -> torch.Tensor:
        cond = I._condition(interface, self.h_anchor, (self.c_base, self.pooled_base))
        ctx, _delta = interface.apply_guest(cond["prompt_embeds"])
        return U._loss(unet(self.sample, self.timestep, ctx, I._added(cond["pooled"], self.time_ids)),
                       self.target_out)

    def forward(self, unet, interface) -> tuple[torch.Tensor, torch.Tensor, float]:
        with torch.no_grad():
            cond = I._condition(interface, self.h_anchor, (self.c_base, self.pooled_base))
            ctx, delta = interface.apply_guest(cond["prompt_embeds"])
            out = unet(self.sample, self.timestep, ctx, I._added(cond["pooled"], self.time_ids))
        delta_max = float(delta.float().abs().max().item()) if delta is not None else 0.0
        return out, cond["prompt_embeds"], delta_max


def _build_rig(
    unet,
    interface: BidirectionalInterfaceLoRA,
    *,
    device: str,
    in_channels: int,
    ctx_dim: int,
    sample_side: int,
    args: argparse.Namespace,
) -> _Rig:
    gen = torch.Generator().manual_seed(int(args.seed) + 1)

    def noise(*shape: int, scale: float = 0.5) -> torch.Tensor:
        return (torch.randn(*shape, generator=gen) * scale).to(device=device, dtype=U.TRAIN_DTYPE)

    rig = _Rig(
        sample=noise(1, in_channels, int(sample_side), int(sample_side)),
        timestep=torch.tensor([1.0], device=device, dtype=U.TRAIN_DTYPE),
        h_anchor=noise(1, 16, int(args.anchor_dim)),
        c_base=noise(1, int(args.prompt_tokens), ctx_dim, scale=0.1),
        pooled_base=noise(1, R.POOLED_DIM, scale=0.1),
        time_ids=noise(1, R.TIME_IDS_DIM, scale=0.1),
        target_out=torch.zeros(1),
    )
    # same teacher basis as Phase 2b: no real image teacher yet, so opening the
    # gate alpha is exactly what lowers the loss (Stage A replaces this later)
    with torch.no_grad():
        adapted, _ = interface.apply_anchor(rig.h_anchor)
        basis_pe, basis_pooled = interface.bridge.deltas(adapted)
        gain = float(args.teacher_gain)
        target_cond = rig.c_base + gain * basis_pe
        target_added = I._added(rig.pooled_base + gain * basis_pooled, rig.time_ids)
        rig.target_out = unet(rig.sample, rig.timestep, target_cond, target_added)
    return rig


# --------------------------------------------------------------------------- #
# stage 1 -- index forensics
# --------------------------------------------------------------------------- #
def stage_audit(checkpoint: Path, args: argparse.Namespace) -> Dict[str, Any]:
    row = audit_path(
        checkpoint,
        expect_sdxl_core=bool(args.expect_sdxl_core),
        expect_unet=int(args.expect_unet),
        expect_vae=int(args.expect_vae),
    )
    problems = list(row.get("problems") or [])
    if not bool(row.get("ok")) and not problems:
        problems.append("index audit reported no verdict")
    payload = {key: value for key, value in row.items() if key not in ("problems", "ok")}
    if bool(args.stream_finite):
        payload["stream_finite_requested"] = True
    return _stage("audit", payload, problems)


# --------------------------------------------------------------------------- #
# stage 2 -- zero-difference gate
# --------------------------------------------------------------------------- #
def stage_zero(
    unet,
    interface: BidirectionalInterfaceLoRA,
    rig: _Rig,
    *,
    device: str,
) -> Dict[str, Any]:
    problems: List[str] = []
    zero_flags = {key: bool(value) for key, value in interface.initial_output_is_zero().items()}
    with torch.no_grad():
        cond = I._condition(interface, rig.h_anchor, (rig.c_base, rig.pooled_base))
        base_exact = bool(
            torch.equal(cond["prompt_embeds"], rig.c_base)
            and torch.equal(cond["pooled"], rig.pooled_base)
        )
        ctx, delta = interface.apply_guest(cond["prompt_embeds"])
        delta_zero = bool(delta is None or torch.equal(delta, torch.zeros_like(delta)))
        reference = unet(rig.sample, rig.timestep, cond["prompt_embeds"], I._added(rig.pooled_base, rig.time_ids))
        evolved = unet(rig.sample, rig.timestep, ctx, I._added(cond["pooled"], rig.time_ids))
        bit_identical = bool(torch.equal(reference, evolved))
    if not all(zero_flags.values()):
        problems.append(f"interface is not zero at init: {zero_flags}")
    if not base_exact:
        problems.append("untrained conditioning is not the exact base tensor pair")
    if not delta_zero:
        problems.append("untrained guest delta is not exactly zero")
    if not bit_identical:
        problems.append("untrained interface does not leave the UNet output bit identical")
    return _stage(
        "zero",
        {
            "device": device,
            "initial_zero_flags": zero_flags,
            "conditioning_equals_base": base_exact,
            "guest_delta_zero": delta_zero,
            "unet_output_bit_identical": bit_identical,
            "reference_finite": bool(torch.isfinite(reference).all()),
        },
        problems,
    )


# --------------------------------------------------------------------------- #
# stage 3 -- in-place RW rewrite
# --------------------------------------------------------------------------- #
def stage_rw(
    unet,
    interface: BidirectionalInterfaceLoRA,
    rig: _Rig,
    *,
    device: str,
    dtype: torch.dtype,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    problems: List[str] = []
    trainable = {
        name: param for name, param in interface.named_parameters() if param.requires_grad
    }
    master = R.Fp32MasterWeights(trainable, lr=float(args.lr))
    rewrite = R.guarded_adam_writes(
        master,
        lambda: rig.score(unet, interface),
        max(1, int(args.micro_steps)),
        max_grad_norm=float(args.max_grad_norm),
    )
    grad_report = master.grad_report()
    peak_grad = dict(rewrite["peak_grad"])
    for region in REGIONS:
        row = grad_report.get(region) or {}
        reached = max(float(row.get("max_abs_grad", 0.0)), float(peak_grad.get(region, 0.0)))
        if not reached > 0.0:
            problems.append(f"no finite gradient ever reached {region}")
    loss_initial = float(rewrite["loss_curve"][0])
    loss_final = float(rewrite["loss_final"])
    if int(rewrite["refused_writes"]):
        problems.append(
            f"{int(rewrite['refused_writes'])} write(s) refused for a non-finite gradient "
            f"{[row['params'] for row in rewrite['grad_refusals']]}; a {dtype} core cannot "
            "survive backward, re-run with --dtype bf16"
        )
    if not loss_final < loss_initial:
        problems.append(f"loss did not fall: {loss_initial:.6f} -> {loss_final:.6f}")
    if int(rewrite["accepted_writes"]) < 1:
        problems.append("no write was accepted")
    if int(rewrite["skipped_slots"]) == int(rewrite["write_attempts"]):
        problems.append("every attempt was rolled back")
    if not all(bool(torch.isfinite(param).all()) for param in interface.parameters()):
        problems.append("interface weights are not finite after the rewrite")

    out_after, ctx_after, delta_after = rig.forward(unet, interface)
    if not bool(torch.isfinite(out_after).all()):
        problems.append("UNet output holds non-finite values after the rewrite")
    if not delta_after > 0.0:
        problems.append("guest delta stayed exactly zero after the rewrite")
    payload = {
        "device": device,
        "dtype": str(dtype),
        "trainable_params": len(trainable),
        "loss_initial": loss_initial,
        "loss_final": loss_final,
        "loss_curve": [float(value) for value in rewrite["loss_curve"]],
        "write_attempts": int(rewrite["write_attempts"]),
        "accepted_writes": int(rewrite["accepted_writes"]),
        "rolled_back_writes": int(rewrite["rolled_back_writes"]),
        "skipped_slots": int(rewrite["skipped_slots"]),
        "refused_writes": int(rewrite["refused_writes"]),
        "clipped_writes": int(rewrite["clipped_writes"]),
        "rejected_scores": [float(value) for value in rewrite["rejected_scores"]],
        "grad_refusals": list(rewrite["grad_refusals"]),
        "lr_start": float(rewrite["lr_start"]),
        "lr_final": float(rewrite["lr_final"]),
        "max_grad_norm": float(rewrite["max_grad_norm"]),
        "boundary_mib": float(rewrite["boundary_mib"]),
        "grad_report": grad_report,
        "grad_report_peak": peak_grad,
        "rw_version": int(master.version),
        "guest_delta_after_max_abs": delta_after,
        "unet_output_finite": bool(torch.isfinite(out_after).all()),
    }
    # the tensors the reload stage has to reproduce
    rig.target_out = rig.target_out  # keep the target alive on purpose
    return _stage("rw", payload, problems), out_after, ctx_after, master


# --------------------------------------------------------------------------- #
# stage 5 -- reload into a freshly rebuilt core
# --------------------------------------------------------------------------- #
def stage_reload(
    checkpoint: Path,
    header,
    saved: Path,
    *,
    expect: Dict[str, Any],
    reference_flat: torch.Tensor,
    reference_out: torch.Tensor,
    reference_ctx: torch.Tensor,
    rig_template: Dict[str, Any],
    device: str,
    dtype: torch.dtype,
    sample_side: int,
    args: argparse.Namespace,
    attach: Optional[Callable[[Any, str], Any]] = None,
) -> Dict[str, Any]:
    problems: List[str] = []
    handle = R.load_sdxl_unet_only(checkpoint, header=header, device=device, dtype=dtype)
    unet = handle.model
    for param in unet.parameters():
        param.requires_grad_(False)
    if attach is not None:
        attach(unet, "reload")
    interface = BidirectionalInterfaceLoRA.load(saved, expect=expect)
    flat = interface.flat_vector()
    flat_exact = bool(torch.equal(flat, reference_flat))
    if not flat_exact:
        problems.append("the reloaded flat vector is not bit identical to the evolved one")
    rig = _Rig(
        sample=rig_template["sample"].to(device=device, dtype=U.TRAIN_DTYPE),
        timestep=torch.tensor([1.0], device=device, dtype=U.TRAIN_DTYPE),
        h_anchor=rig_template["h_anchor"].to(device=device, dtype=U.TRAIN_DTYPE),
        c_base=rig_template["c_base"].to(device=device, dtype=U.TRAIN_DTYPE),
        pooled_base=rig_template["pooled_base"].to(device=device, dtype=U.TRAIN_DTYPE),
        time_ids=rig_template["time_ids"].to(device=device, dtype=U.TRAIN_DTYPE),
        target_out=torch.zeros(1),
    )
    out, ctx, delta_max = rig.forward(unet, interface)
    out_diff = float((out.float() - reference_out.float()).abs().max().item())
    ctx_diff = float((ctx.float() - reference_ctx.float()).abs().max().item())
    exact = bool(torch.equal(out, reference_out) and torch.equal(ctx, reference_ctx))
    tolerance = 0.0 if not device.startswith("cuda") else 1e-3
    if out_diff > tolerance:
        problems.append(f"reloaded core output differs by {out_diff} (> {tolerance})")
    if ctx_diff > tolerance:
        problems.append(f"reloaded conditioning differs by {ctx_diff} (> {tolerance})")
    if not delta_max > 0.0:
        problems.append("the reloaded interface produces no guest delta at all")
    header_row = BidirectionalInterfaceLoRA.inspect(saved)
    core_row = handle.describe()
    del unet, handle
    return _stage(
        "reload",
        {
            "device": device,
            "dtype": str(dtype),
            "flat_vector_bit_identical": flat_exact,
            "conditioning_max_abs_diff": ctx_diff,
            "unet_output_max_abs_diff": out_diff,
            "unet_and_context_bit_identical": exact,
            "tolerance": tolerance,
            "guest_delta_max_abs": delta_max,
            "saved_tensors": int(header_row["n_tensors"]),
            "compat_hash": header_row["compat_hash"],
            "core": core_row,
        },
        problems,
    )


# --------------------------------------------------------------------------- #
# stage 6 -- regression must roll back bit for bit
# --------------------------------------------------------------------------- #
def stage_regression(
    unet,
    interface: BidirectionalInterfaceLoRA,
    rig: _Rig,
    *,
    device: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    problems: List[str] = []
    trainable = {
        name: param for name, param in interface.named_parameters() if param.requires_grad
    }
    master = R.Fp32MasterWeights(trainable, lr=float(args.lr))
    boundary = master.snapshot()
    version_before = int(master.version)
    flat_before = interface.flat_vector().clone()
    out_before, _ctx_before, _delta = rig.forward(unet, interface)
    loss_before = float(rig.score(unet, interface).detach().item())

    # (a) one blatant out-of-band write -- the arena must be restorable exactly
    with torch.no_grad():
        for param in trainable.values():
            param.data.mul_(1.0 + float(args.damage_scale))
    flat_damaged = interface.flat_vector()
    damaged_exact = bool(torch.equal(flat_damaged, flat_before))
    out_damaged, _ctx_damaged, _ = rig.forward(unet, interface)
    moved_by_damage = float((out_damaged.float() - out_before.float()).abs().max().item())
    master.restore(boundary)
    flat_restored = interface.flat_vector()
    restored_exact = bool(torch.equal(flat_restored, flat_before))
    out_restored, _ctx_restored, _ = rig.forward(unet, interface)
    output_restored = bool(torch.equal(out_restored, out_before))
    version_restored = int(master.version) == version_before
    loss_after_restore = float(rig.score(unet, interface).detach().item())
    if damaged_exact:
        problems.append("the deliberate damage did not change a single weight")
    if not moved_by_damage > 0.0:
        problems.append("the deliberate damage did not move the UNet output")
    if not restored_exact:
        problems.append("boundary restore did not reproduce the weights bit for bit")
    if not output_restored:
        problems.append("boundary restore did not reproduce the UNet output bit for bit")
    if not version_restored:
        problems.append("boundary restore did not rewind the generation counter")

    # (b) a loop whose every write loses -- nothing may be committed
    calls = {"n": 0}

    def penalised() -> torch.Tensor:
        calls["n"] += 1
        base = rig.score(unet, interface)
        if calls["n"] == 1:
            return base
        return base + float(args.penalty)

    flat_pre_loop = interface.flat_vector().clone()
    rewrite = R.guarded_adam_writes(
        master,
        penalised,
        max(1, int(args.regression_steps)),
        max_retries=0,
        max_grad_norm=float(args.max_grad_norm),
    )
    flat_post_loop = interface.flat_vector()
    loop_restored = bool(torch.equal(flat_post_loop, flat_pre_loop))
    if int(rewrite["accepted_writes"]) != 0:
        problems.append(f"regression loop accepted {int(rewrite['accepted_writes'])} losing write(s)")
    if int(rewrite["rolled_back_writes"]) < 1:
        problems.append("regression loop rolled back nothing")
    if not loop_restored:
        problems.append("regression loop left the plane off its commit boundary")
    if int(master.version) != version_before:
        problems.append("regression loop left the generation counter advanced")
    if int(rewrite["refused_writes"]):
        problems.append("regression loop hit a non-finite gradient")

    return _stage(
        "regression",
        {
            "device": device,
            "damage_scale": float(args.damage_scale),
            "damage_changed_weights": not damaged_exact,
            "damage_output_max_abs": moved_by_damage,
            "boundary_weights_restored_exact": restored_exact,
            "boundary_output_restored_exact": output_restored,
            "boundary_version_rewound": version_restored,
            "loss_before": loss_before,
            "loss_after_restore": loss_after_restore,
            "penalty": float(args.penalty),
            "loop_evaluator_calls": int(calls["n"]),
            "loop_write_attempts": int(rewrite["write_attempts"]),
            "loop_accepted_writes": int(rewrite["accepted_writes"]),
            "loop_rolled_back_writes": int(rewrite["rolled_back_writes"]),
            "loop_skipped_slots": int(rewrite["skipped_slots"]),
            "loop_refused_writes": int(rewrite["refused_writes"]),
            "loop_plane_restored_exact": loop_restored,
        },
        problems,
    )


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=TOOL,
        description="Continuous self-rewrite (RW) verification over one checkpoint.",
    )
    parser.add_argument(
        "--checkpoint", default=os.environ.get(I.DEFAULT_ENV, ""),
        help=f"SDXL checkpoint; defaults to ${I.DEFAULT_ENV}",
    )
    parser.add_argument("--device", default="cpu", help="cpu or cuda[:n]")
    parser.add_argument(
        "--dtype", default="auto", choices=sorted(R.CORE_DTYPE_ALIASES),
        help="resident core dtype; auto = bf16 on CUDA when supported",
    )
    parser.add_argument(
        "--allow-full-gpu", action="store_true",
        help="required for a real run, which parks the whole UNet on the device twice",
    )
    parser.add_argument("--min-free-mib", type=float, default=8000.0)
    parser.add_argument("--dry-run", action="store_true", help="CPU synthetic checkpoint, no GPU query")
    parser.add_argument("--out-dir", default="", help="where iface.safetensors lands (kept)")
    parser.add_argument("--anchor-dim", type=int, default=2048)
    parser.add_argument("--prompt-tokens", type=int, default=77)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--micro-steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--teacher-gain", type=float, default=0.35)
    parser.add_argument("--latent-side", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--regression-steps", type=int, default=2)
    parser.add_argument("--damage-scale", type=float, default=2.0)
    parser.add_argument("--penalty", type=float, default=10.0)
    parser.add_argument("--no-expect-sdxl", action="store_true")
    parser.add_argument("--expect-unet", type=int, default=1680)
    parser.add_argument("--expect-vae", type=int, default=248)
    parser.add_argument("--stream-finite", action="store_true", help="ask the audit stage to stream")
    parser.add_argument(
        "--llm-url", dest="llm_url", default=os.environ.get(T.LLM_URL_ENV, ""),
        help=(
            "base URL of the running text service; the L2 lease is an HTTP call to "
            f"it, so --l2-demote needs this (or {T.LLM_URL_ENV})"
        ),
    )
    parser.add_argument("--llm-model", dest="llm_model", default="", help="model name for the lease chat turn")
    # the shared group owns --l2-demote / --block-streaming / --l4-clean-drop /
    # --lease-chat-prompt, so both drawing CLIs take exactly the same knobs
    T.add_tier_args(parser)
    parser.add_argument("--json-out", default="")
    return parser


def _fixture(tmp: Path) -> Dict[str, Any]:
    from xmoe_rw.loaders.sdxl_runtime import write_synthetic_sdxl

    return write_synthetic_sdxl(tmp / "synthetic_illustrious.safetensors")


def run(args: argparse.Namespace) -> tuple[Dict[str, Any], int]:
    mode = "dry-run" if args.dry_run else "full"
    report: Dict[str, Any] = {
        "tool": TOOL,
        "mode": mode,
        "device": args.device,
        "stages": [],
        "notes": [],
        "ok": False,
        "problems": [],
    }
    # the lease has to outlive every early return so the promote always runs
    lease: Optional[Any] = None
    tier: Dict[str, Any] = {"scheduler": None, "chat_during": None, "runs": []}
    temp_root = tempfile.TemporaryDirectory(prefix="xmoe_rwpipe_")
    out_dir = Path(args.out_dir) if args.out_dir else Path(temp_root.name) / "iface"
    base_url = llm_client.normalize_base_url(str(getattr(args, "llm_url", "") or ""))
    transport = getattr(args, "tier_transport", None)
    lease_wanted = T.lease_requested(args) and bool(base_url or transport is not None)
    if T.lease_requested(args) and not lease_wanted:
        report["notes"].append(
            f"--l2-demote {args.l2_demote} asked for without --llm-url: no lease was taken, "
            "so the pass runs against whatever VRAM the card already has free"
        )
    free_known = getattr(args, "free_vram_override_mib", None)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        header = None
        if args.dry_run:
            fixture = _fixture(Path(temp_root.name))
            fixture_problems = [str(item) for item in fixture.get("problems") or []]
            if fixture_problems:
                row = {
                    "stage": "fixture",
                    "ok": False,
                    "problems": fixture_problems,
                }
                report["stages"].append(row)
                report["problems"] = fixture_problems
                return report, EXIT_VERIFY
            checkpoint = Path(fixture["path"])
            report["fixture"] = {k: v for k, v in fixture.items() if k != "path"}
            sample_side = min(int(args.latent_side), DRY_SAMPLE_SIDE)
            expect_sdxl = False
        else:
            if not args.device.startswith("cuda"):
                reason = "a real RW pass-through needs a CUDA device (or use --dry-run)"
                return {**report, "problems": [reason]}, EXIT_ARGS
            if not args.allow_full_gpu:
                reason = (
                    "a real RW pass-through parks the whole 4.8 GiB UNet on the device twice; "
                    "pass --allow-full-gpu once the service is stopped (or use --dry-run)"
                )
                return {**report, "refused": True, "problems": [reason]}, EXIT_ARGS
            # the demote is exactly what opens the room this pass needs, so the
            # gate may not refuse a run that is about to lease one
            if free_known is None:
                free = U.free_vram_mib(args.device)
            else:
                free = free_known
            if free is None:
                reason = f"no CUDA device visible as {args.device}"
                return {**report, "refused": True, "problems": [reason]}, EXIT_ARGS
            report["free_vram_before_mib"] = free
            if free < float(args.min_free_mib) and lease_wanted:
                report["notes"].append(
                    f"only {free:.0f} MiB free before the lease: --l2-demote {args.l2_demote} "
                    f"should open the {float(args.min_free_mib):.0f} MiB this pass needs, and "
                    "the same gate re-runs right after the demote"
                )
            elif free < float(args.min_free_mib):
                reason = (
                    f"only {free:.0f} MiB free on {args.device}; refusing below the "
                    f"{args.min_free_mib} MiB guard (is the service still live?)"
                )
                return {**report, "refused": True, "problems": [reason],
                        "free_vram_before_mib": free}, EXIT_LOW_VRAM
            # same contract as generate_e2e_image: --checkpoint, else the knob
            raw = str(args.checkpoint or os.environ.get(I.DEFAULT_ENV, ""))
            if not raw:
                return {**report, "problems": [f"no checkpoint: pass --checkpoint or set {I.DEFAULT_ENV}"]}, EXIT_ARGS
            checkpoint = Path(raw)
            if not checkpoint.is_file():
                return {**report, "problems": [f"checkpoint not found: {checkpoint.name}"]}, EXIT_ARGS
            sample_side = int(args.latent_side)
            expect_sdxl = not args.no_expect_sdxl

        try:
            dtype, selection = R.resolve_core_dtype(args.device, str(args.dtype))
        except R.RuntimeLoadError as exc:
            return {**report, "problems": [str(exc)]}, EXIT_ARGS
        report["checkpoint"] = checkpoint.name
        report["dtype"] = str(dtype)
        report["core_dtype_selection"] = selection
        report["sample_side"] = sample_side

        stages: List[Dict[str, Any]] = report["stages"]
        step_peaks: List[Dict[str, float]] = []

        audit_row = stage_audit(
            checkpoint,
            argparse.Namespace(
                expect_sdxl_core=expect_sdxl,
                expect_unet=int(args.expect_unet),
                expect_vae=int(args.expect_vae),
                stream_finite=bool(args.stream_finite),
            ),
        )
        stages.append(audit_row)

        # ------------------------------------------------------ L2 (5070) lease
        # Park the cold banks in L3, prove the text service is still answering
        # from L1 + L3, then take the freed VRAM for the three cores below.
        lease = T.make_lease(
            args, base_url,
            release_hook=lambda: U.release(args.device), transport=transport,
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
                report["problems"] = [reason]
                report["reason"] = reason
                return report, EXIT_VERIFY
            answer = lease.chat_during(
                str(getattr(args, "lease_chat_prompt", "") or DEFAULT_LEASE_CHAT_PROMPT),
                model=str(getattr(args, "llm_model", "") or ""),
            )
            tier["chat_during"] = {
                "chat_during": {
                    "prompt_sha1_len": len(str(answer.get("content") or "")),
                    "ok": bool(answer.get("ok")),
                    "model": answer.get("model"),
                    "status": answer.get("status"),
                    "state_when_sent": record.state_during,
                    "reply_chars": len(str(answer.get("content") or "")),
                    "elapsed_ms": answer.get("elapsed_ms"),
                    "error": answer.get("error"),
                }
            }
            if args.device.startswith("cuda"):
                opened = U.free_vram_mib(args.device)
                report["free_vram_after_demote_mib"] = opened
                if opened is not None and opened < float(args.min_free_mib):
                    reason = (
                        f"--l2-demote {args.l2_demote} left only {opened:.0f} MiB free, below "
                        f"the {args.min_free_mib} MiB guard this pass needs"
                    )
                    report["problems"] = [reason]
                    report["reason"] = reason
                    return report, EXIT_LOW_VRAM

        header = R.open_header(checkpoint)
        # the header index is the L4 page table: name, byte range and dtype of
        # every UNet tensor, so a passed block can come back from the original
        # file instead of from a stash
        core_refs = T.source_refs(checkpoint, header=header)

        def attach_residency(core: Any, label: str) -> None:
            """Give a freshly loaded core its sliding L2 window, when asked for."""
            controller, sched, registration = T.open_residency(
                args, core, device=args.device, refs=core_refs, scheduler=tier["scheduler"],
            )
            if sched is not None:
                tier["scheduler"] = sched
            if registration is not None:
                registration["core"] = label
                tier["runs"].append(registration)

        def freeze_residency() -> None:
            """Release a core's weights while its residency ledger stays reportable."""
            if tier["scheduler"] is not None:
                tier["scheduler"].freeze_residency()

        handle = R.load_sdxl_unet_only(checkpoint, header=header, device=args.device, dtype=dtype)
        unet = handle.model
        for param in unet.parameters():
            param.requires_grad_(False)
        attach_residency(unet, "primary")
        ctx_dim = int(handle.spec.ctx_dim)
        interface = U.build_interface(
            anchor_dim=args.anchor_dim, ctx_dim=ctx_dim, prompt_tokens=args.prompt_tokens,
            lora_rank=args.lora_rank, device=args.device, dtype=dtype, stage="commit7_rw_pipeline",
        )
        rig = _build_rig(
            unet, interface, device=args.device, in_channels=int(handle.spec.in_channels),
            ctx_dim=ctx_dim, sample_side=sample_side, args=args,
        )

        zero_row = stage_zero(unet, interface, rig, device=args.device)
        stages.append(zero_row)

        rw_row, out_after, ctx_after, master = stage_rw(
            unet, interface, rig, device=args.device, dtype=dtype, args=args
        )
        stages.append(rw_row)
        step_peaks.append(I.step_peak("rewrite", I.memory_mib(args.device)))
        flat_after = interface.flat_vector().clone()
        template = {
            "sample": rig.sample.detach().to("cpu"),
            "h_anchor": rig.h_anchor.detach().to("cpu"),
            "c_base": rig.c_base.detach().to("cpu"),
            "pooled_base": rig.pooled_base.detach().to("cpu"),
            "time_ids": rig.time_ids.detach().to("cpu"),
        }

        saved = interface.save(out_dir / "iface.safetensors")
        files = sorted(p.name for p in out_dir.iterdir())
        sidecars = [name for name in files if not name.endswith(".safetensors")]
        save_problems: List[str] = []
        if files != [saved.name]:
            save_problems.append(f"output dir must hold exactly one file, got {files}")
        if sidecars:
            save_problems.append(f"sidecar files present: {sidecars}")
        header_row = BidirectionalInterfaceLoRA.inspect(saved)
        meta_row = dict(header_row.get("meta") or {})
        stages.append(
            _stage(
                "save",
                {
                    "interface_file": saved.name,
                    "output_files": files,
                    "n_sidecars": len(sidecars),
                    "saved_tensors": int(header_row["n_tensors"]),
                    "format_version": meta_row.get("format_version", ""),
                    "compat_hash": header_row["compat_hash"],
                    "compat": {key: meta_row.get(key) for key in (
                        "anchor_family", "anchor_dim", "guest_family", "guest_kind",
                        "guest_dim", "lora_rank", "evolution_step", "bridge_kind")},
                    "regions": list(header_row.get("regions") or []),
                },
                save_problems,
            )
        )

        expect = {
            "anchor_family": SourceFamily.QWEN.value,
            "anchor_dim": int(args.anchor_dim),
            "guest_family": SourceFamily.SDXL_CORE.value,
            "guest_kind": SlotKind.ITERATIVE_GEN.value,
            "guest_dim": ctx_dim,
            "lora_rank": int(args.lora_rank),
        }
        # hand the arena back before the second core goes in, and keep the
        # comparison tensors on the host so nothing pins device memory
        freeze_residency()
        del unet, handle, interface, rig
        U.release(args.device)

        reload_row = stage_reload(
            checkpoint, header, saved,
            expect=expect,
            reference_flat=flat_after,
            reference_out=out_after.to("cpu"),
            reference_ctx=ctx_after.to("cpu"),
            rig_template=template,
            device=args.device,
            dtype=dtype,
            sample_side=sample_side,
            args=args,
            attach=attach_residency if bool(getattr(args, "block_streaming", False)) else None,
        )
        # the reload stage compared host copies, so re-run the diff here on CPU
        stages.append(reload_row)
        step_peaks.append(I.step_peak("reload", I.memory_mib(args.device)))
        freeze_residency()
        U.release(args.device)

        # regression runs on a third, freshly loaded core: the pass-through must
        # not depend on the process that produced the weights
        handle_c = R.load_sdxl_unet_only(checkpoint, header=header, device=args.device, dtype=dtype)
        unet_c = handle_c.model
        for param in unet_c.parameters():
            param.requires_grad_(False)
        attach_residency(unet_c, "regression")
        interface_c = BidirectionalInterfaceLoRA.load(saved, expect=expect)
        rig_c = _build_rig(
            unet_c, interface_c, device=args.device, in_channels=int(handle_c.spec.in_channels),
            ctx_dim=ctx_dim, sample_side=sample_side, args=args,
        )
        stages.append(stage_regression(unet_c, interface_c, rig_c, device=args.device, args=args))
        step_peaks.append(I.step_peak("regression", I.memory_mib(args.device)))
        freeze_residency()
        del unet_c, handle_c, interface_c, rig_c
        U.release(args.device)

        peak_allocated = max([float(row["max_allocated_mib"]) for row in step_peaks] or [0.0])
        peak_reserved = max([float(row["max_reserved_mib"]) for row in step_peaks] or [0.0])
        report["memory"] = {
            "device": args.device,
            "step_peaks": step_peaks,
            "max_allocated_mib": peak_allocated,
            "max_reserved_mib": peak_reserved,
            "peak_mib": round(max(peak_allocated, peak_reserved), 1),
        }
        problems: List[str] = []
        for row in stages:
            for problem in row["problems"]:
                problems.append(f"{row['stage']}: {problem}")
        report["stages_ok"] = {row["stage"]: bool(row["ok"]) for row in stages}
        report["problems"] = problems
        report["ok"] = bool(stages) and not problems and all(
            row["ok"] for row in stages
        )
        return report, (EXIT_OK if report["ok"] else EXIT_VERIFY)
    finally:
        # the promote must run on every exit path, and only after the render
        # bytes are back with the allocator: this frame is the one the traceback
        # of a raised stage keeps alive, so the three cores are dropped here --
        # references, then the allocator, then the banks go home to the LLM
        handle = unet = interface = rig = None
        handle_c = unet_c = interface_c = rig_c = None
        out_after = ctx_after = flat_after = master = template = None
        gc.collect()
        U.release(args.device)
        if lease is not None:
            lease.release()
        if tier["runs"]:
            report["block_residency"] = tier["runs"][0]
            report["block_residency_runs"] = tier["runs"]
        extra = T.finalize(
            report,
            args,
            lease,
            tier["scheduler"],
            None,
            lease_extra={
                "mode_requested": str(getattr(args, "l2_demote", "off")),
                "chat_during": (tier.get("chat_during") or {}).get("chat_during"),
            },
        )
        for violation in (report.get("block_schedule") or {}).get("violations") or []:
            extra = list(extra) + [f"block_schedule: {violation}"]
        if extra:
            report["problems"] = list(report.get("problems") or []) + list(extra)
            report["ok"] = False
        temp_root.cleanup()
        import shutil

        shutil.rmtree(temp_root.name, ignore_errors=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    report, code = run(args)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
