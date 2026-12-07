#!/usr/bin/env python3
"""Commit 8: the shared 5070 (L2) tier plumbing for the drawing CLIs.

Two knobs appear in ``generate_e2e_image.py`` and ``verify_rw_pipeline.py``:

``--l2-demote {off,partial,full}``
    ask the live text service to step cold L2 (5070) banks down to the regular
    L3 path so the render/RW pass gets its VRAM back *without* stopping the
    LLM.  ``off`` -- the default -- takes no lease at all, so every pre-Commit-8
    invocation behaves bit-for-bit as before.
``--block-streaming`` / ``--window-mib``
    run the rebuilt UNet out of a sliding L2 window (the block under execution
    plus ``--prefetch`` neighbours) instead of parking all 4.78 GiB on the card.

``--l4-clean-drop``
    how a passed block leaves the window.  Immutable weights are *dropped on the
    spot* -- ``cudaFree`` / ``madvise(MADV_DONTNEED)``, no stash, no spill file,
    **0 bytes written to disk** -- and re-read straight from the original
    checkpoint the next time the pass fires them.  RW deltas (dirty) are never
    dropped; they stay in L3 and must reach the single ``iface.safetensors``.
    Without the flag the pre-Commit-8 behaviour (park the block in L3 RAM) holds.

This module owns the plumbing only; the league score lives in
``xmoe_rw.league`` and the residency moves in ``xmoe_rw.loaders.sdxl_runtime``.
Everything here is device-agnostic, so the same code path runs on CPU in tests.
"""

from __future__ import annotations

import argparse
from typing import Any, Callable, Dict, List, Optional, Tuple

from xmoe_rw import llm_client
from xmoe_rw.league import (
    FireLeagueController,
    WavePolicyConfig,
    WaveScoredL2Policy,
)
from xmoe_rw.loaders import sdxl_runtime as R
from xmoe_rw.scheduler import J2CoProcessorScheduler
from xmoe_rw.l4_policy import refs_from_safetensors_header

MIB = R.MIB

L2_MODES = llm_client.L2_MODES
LLM_URL_ENV = "XMOE_LLM_URL"
DEFAULT_PREFETCH = 1

__all__ = [
    "DEFAULT_PREFETCH",
    "L2_MODES",
    "LLM_URL_ENV",
    "add_tier_args",
    "auto_window_bytes",
    "finalize",
    "lease_requested",
    "make_lease",
    "open_residency",
    "tier_of_report",
    "source_refs",
    "clean_drop_requested",
]


# --------------------------------------------------------------------------- #
# arguments
# --------------------------------------------------------------------------- #
def add_tier_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add the L2 lease + block-streaming flags (all default to old behaviour)."""
    group = parser.add_argument_group(
        "L2 (5070) tier control",
        "free the co-processor card while the LLM keeps serving, and run the "
        "rendering core out of a sliding window instead of full residency",
    )
    group.add_argument(
        "--l2-demote", dest="l2_demote", default="off", choices=L2_MODES,
        help=(
            "off = never touch the L2 tier (default, unchanged behaviour); "
            "partial = step down only the coldest banks; full = step the whole "
            "arena down to L3.  Needs --llm-url: the lease is an HTTP call to the "
            "text service, which keeps answering on L1 + L3 while it is demoted."
        ),
    )
    group.add_argument(
        "--target-free-mib", dest="target_free_mib", type=float, default=0.0,
        help=(
            "free VRAM the demote must leave behind; 0 = the per-mode default "
            f"({llm_client.DEFAULT_TARGET_FREE_MIB['partial']} MiB partial / "
            f"{llm_client.DEFAULT_TARGET_FREE_MIB['full']} MiB full)"
        ),
    )
    group.add_argument(
        "--no-pf-bypass", dest="allow_pf_bypass", action="store_false",
        help="refuse to release the prefill streaming slots while demoting",
    )
    group.set_defaults(allow_pf_bypass=True)
    group.add_argument(
        "--promote-attempts", dest="promote_attempts", type=int, default=3,
        help="how many times to retry the promote before giving up",
    )
    group.add_argument(
        "--lease-chat-prompt", dest="lease_chat_prompt", default="",
        help=(
            "chat turn to send *while* L2 is demoted, to prove the LLM kept "
            "serving; empty = reuse --prompt when a text service is reachable"
        ),
    )
    group.add_argument(
        "--block-streaming", dest="block_streaming", action="store_true",
        help=(
            "keep only the running block plus the prefetch window on the card; "
            "passed blocks go straight back to L3 (host RAM) and come back on the "
            "next step, so the forward is identical to full residency"
        ),
    )
    group.add_argument(
        "--no-block-streaming", dest="block_streaming", action="store_false",
        help="full residency (the pre-Commit-8 behaviour, the default)",
    )
    group.set_defaults(block_streaming=False)
    group.add_argument(
        "--window-mib", dest="window_mib", type=float, default=0.0,
        help="resident byte budget for the sliding window; 0 = smallest safe window",
    )
    group.add_argument(
        "--prefetch", type=int, default=DEFAULT_PREFETCH,
        help="how many upcoming blocks to promote ahead of the cursor",
    )
    group.add_argument(
        "--l4-clean-drop", dest="l4_clean_drop", action="store_true",
        help=(
            "with --block-streaming, a passed block is released outright instead of "
            "parked in host RAM: it comes back by reading its own byte range out of "
            "the original .safetensors / .gguf, so no anonymous swap and no spill "
            "file is ever written (RW deltas still stay resident in L3)"
        ),
    )
    group.add_argument(
        "--no-l4-clean-drop", dest="l4_clean_drop", action="store_false",
        help="stash passed blocks in L3 host RAM (the default)",
    )
    group.set_defaults(l4_clean_drop=False)
    return parser


def lease_requested(args: argparse.Namespace) -> bool:
    return str(getattr(args, "l2_demote", "off")) != "off"


def clean_drop_requested(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "l4_clean_drop", False))


def source_refs(
    checkpoint: Any,
    *,
    header: Optional[Any] = None,
    component: str = "unet",
) -> List[Any]:
    """L4 source refs for a rebuilt core, taken from its header (payload unread).

    This is what turns the audit index into the page table the residency
    controller fires from: name, byte range and dtype of every tensor of the
    chosen component, so a clean-dropped block can be re-read from the original
    file instead of from a stash.
    """
    if not checkpoint:
        return []
    st = header if header is not None else R.read_safetensors_header(str(checkpoint))
    names = {
        str(entry.name)
        for entry in st.tensors
        if component is None or R.classify_component(str(entry.name)) == component
    }
    if not names:
        return []
    return list(refs_from_safetensors_header(st, path=str(checkpoint), names=names))


# --------------------------------------------------------------------------- #
# the lease
# --------------------------------------------------------------------------- #
def make_lease(
    args: argparse.Namespace,
    base_url: str,
    *,
    release_hook: Optional[Callable[[], Any]] = None,
    transport: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Optional[llm_client.L2DemoteLease]:
    """Build (but do not take) the lease; ``None`` when ``--l2-demote off``."""
    mode = str(getattr(args, "l2_demote", "off"))
    if mode == "off":
        return None
    target = float(getattr(args, "target_free_mib", 0.0) or 0.0)
    return llm_client.L2DemoteLease(
        base_url,
        mode=mode,
        target_free_mib=target if target > 0.0 else None,
        allow_pf_bypass=bool(getattr(args, "allow_pf_bypass", True)),
        promote_attempts=int(getattr(args, "promote_attempts", 3)),
        release_hook=release_hook,
        transport=transport,
    )


# --------------------------------------------------------------------------- #
# block streaming
# --------------------------------------------------------------------------- #
def core_build_device(args: argparse.Namespace, device: Optional[str] = None) -> str:
    """The device a core may be placed on in one shot.

    ``--block-streaming`` owns the card at block granularity, so the core has to
    arrive on the host: handing it ``device="cuda"`` would put the whole 4.78 GiB
    UNet on the 5070 *before* the first window opens, which is the one moment the
    window is guaranteed to overflow.  Without the flag the caller's device is
    used unchanged, so the resident-core path keeps its old behaviour.
    """
    want = str(device if device is not None else getattr(args, "device", "cpu"))
    if bool(getattr(args, "block_streaming", False)) and want.startswith("cuda"):
        return "cpu"
    return want


def auto_window_bytes(descriptors: Any, prefetch: int) -> int:
    """Smallest window that can hold any contiguous ``prefetch + 1`` slice.

    A window this size can never overflow, so ``--window-mib 0`` (the default)
    still reports ``within_window: true``: the card holds at most the heaviest
    run of blocks the pass can ask for at one time, never the whole core.
    """
    order = sorted(descriptors, key=lambda item: int(item.order))
    width = max(1, int(prefetch) + 1)
    worst = 0
    for start in range(len(order)):
        total = sum(int(item.param_bytes) for item in order[start:start + width])
        worst = max(worst, total)
    return int(max(worst, 1))


def open_residency(
    args: argparse.Namespace,
    unet: Any,
    *,
    device: str,
    refs: Any = None,
    clean_drop: Optional[bool] = None,
    scheduler: Optional[J2CoProcessorScheduler] = None,
) -> Tuple[Optional[Any], Optional[J2CoProcessorScheduler], Optional[Dict[str, Any]]]:
    """Attach the sliding window, or return ``(None, None, None)``.

    Returns ``(controller, scheduler, registration)``.  The scheduler tracks the
    controller so ``block_schedule()`` can report the residency ledger, and the
    league holds every rendering block under its hard ``max_tier=L2`` cap.  Pass
    an existing ``scheduler`` to fold a second core into the same report -- a
    pass-through run loads the core more than once, and each load gets its own
    window and its own ledger row.
    """
    if not bool(getattr(args, "block_streaming", False)) or unet is None:
        return None, None, None
    prefetch = int(getattr(args, "prefetch", DEFAULT_PREFETCH))
    descriptors = R.vision_block_descriptors(unet, refs=refs)
    if not descriptors:  # pragma: no cover - an empty core is not drawable
        return None, None, None
    want_clean_drop = clean_drop_requested(args) if clean_drop is None else bool(clean_drop)
    if want_clean_drop and not any(desc.refs for desc in descriptors):
        # without provenance there is nothing to re-read, so a drop would be a
        # loss rather than a clean drop: refuse instead of silently stashing
        want_clean_drop = False
    window_mib = float(getattr(args, "window_mib", 0.0) or 0.0)
    window_bytes = (
        max(1, int(window_mib * MIB)) if window_mib > 0.0
        else auto_window_bytes(descriptors, prefetch)
    )
    league = FireLeagueController()
    policy = WaveScoredL2Policy(
        WavePolicyConfig(l2_budget_bytes=int(window_bytes), lookahead=max(0, prefetch))
    )
    controller = R.BlockResidencyController(
        unet,
        descriptors,
        device=device,
        window_bytes=int(window_bytes),
        prefetch=prefetch,
        offload_to="cpu",
        league=league,
        policy=policy,
        clean_drop=want_clean_drop,
    )
    R.register_vision_blocks(descriptors, league)
    for desc in descriptors:
        policy.register(desc.block_id, nbytes=int(desc.param_bytes), vision=True,
                        order=int(desc.order))
    unet.enable_block_streaming(controller)
    registered_drops = {"blocks": 0, "bytes": 0}
    if want_clean_drop:
        # a clean-droppable core has no reason to sit in RAM either: sweep the
        # blocks the window is not holding right now, so from this instant the
        # only copy of every weight is the original checkpoint plus whatever the
        # sliding window is running on the card
        registered_drops = controller.drop_inactive()
    if scheduler is None:
        scheduler = J2CoProcessorScheduler()
    scheduler.track_residency(controller)
    registration = {
        "blocks": len(descriptors),
        "blocks_total_bytes": int(controller.total_block_bytes),
        "blocks_total_mib": round(controller.total_block_bytes / MIB, 3),
        "window_bytes": int(controller.window_bytes),
        "window_mib": round(controller.window_bytes / MIB, 3),
        "window_source": "cli" if window_mib > 0.0 else "auto",
        "prefetch": int(controller.prefetch),
        "target_device": str(controller.target),
        "offload_device": str(controller.offload),
        "drop_mode": controller.stats()["drop_mode"],
        "n_refs": sum(len(desc.refs) for desc in descriptors),
        "ref_bytes": sum(int(desc.payload_bytes()) for desc in descriptors),
        "clean_drop_requested": bool(
            clean_drop_requested(args) if clean_drop is None else clean_drop
        ),
        "registered_drops": int(registered_drops["blocks"]),
        "registered_drop_bytes": int(registered_drops["bytes"]),
        "registered_drop_mib": round(int(registered_drops["bytes"]) / MIB, 3),
        "core_build_device": core_build_device(args),
    }
    return controller, scheduler, registration


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def finalize(
    report: Dict[str, Any],
    args: argparse.Namespace,
    lease: Optional[llm_client.L2DemoteLease],
    scheduler: Optional[J2CoProcessorScheduler],
    controller: Optional[Any],
    *,
    problems: Optional[List[str]] = None,
    lease_extra: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Fill the ``l2_lease`` / ``block_schedule`` sections; return *new* problems.

    ``lease_extra`` carries per-run observations the lease record cannot know
    (the body of the chat turn sent while demoted, for instance); it is merged
    into ``l2_lease`` as-is.
    """
    sink: List[str] = [] if problems is None else problems
    mark = len(sink)

    row = lease.as_dict() if lease is not None else llm_client.L2LeaseRecord(
        mode="off", requested=False, released=True,
    ).as_dict()
    if lease_extra:
        row.update({key: value for key, value in lease_extra.items() if value is not None})
    report["l2_lease"] = row
    if row.get("requested"):
        if not row.get("acquired"):
            sink.append("l2_lease: demote requested but never acquired: "
                        f"{row.get('errors') or 'no state reported'}")
        if not row.get("released"):
            sink.append("l2_lease: the lease was never released; the LLM is still parked in L3")
        elif row.get("errors"):
            for problem in row["errors"]:
                sink.append(f"l2_lease: {problem}")
        if row.get("acquired") and not row.get("chat_during_ok"):
            sink.append(
                "l2_lease: no successful chat turn was recorded while L2 was demoted, "
                "so the no-stop proof is incomplete"
            )

    schedule = (
        scheduler.block_schedule() if scheduler is not None
        else J2CoProcessorScheduler().block_schedule()
    )
    report["block_schedule"] = schedule
    if bool(getattr(args, "block_streaming", False)) and not schedule.get("block_streaming"):
        sink.append("block_schedule: --block-streaming was asked for but no window is active")
    if int(schedule.get("l1_intrusions") or 0) != 0:
        sink.append(
            f"block_schedule: hard invariant broken, {schedule['l1_intrusions']} rendering "
            "block(s) reached L1"
        )
    if controller is not None:
        for problem in controller.stats().get("violations") or []:
            sink.append(f"block_schedule: {problem}")

    # L4: the original checkpoint is the only backing store.  A clean drop may
    # release VRAM/RAM but must never write a byte, and a dirty (RW) block must
    # never have been released at all -- the page table proves both.
    if bool(getattr(args, "l4_clean_drop", False)):
        if schedule.get("drop_mode") != "l4_clean_drop":
            sink.append(
                "block_schedule: --l4-clean-drop was asked for but the window is not "
                "running in clean-drop mode, so no source provenance reached the blocks"
            )
        if int(schedule.get("l4_disk_write_bytes") or 0) != 0:
            sink.append(
                f"block_schedule: a clean drop wrote {schedule['l4_disk_write_bytes']} bytes "
                "to disk; L4 must be read-only"
            )
        if int(schedule.get("l4_spill_file_writes") or 0) != 0:
            sink.append(
                f"block_schedule: {schedule['l4_spill_file_writes']} spill-file write(s); "
                "anonymous swap and yield directories are not allowed"
            )
        if not bool(schedule.get("l4_invariants_ok", True)):
            sink.append("block_schedule: the L4 page table reports broken invariants")
        if int(schedule.get("clean_drops") or 0) == 0 and bool(schedule.get("block_streaming")):
            sink.append(
                "block_schedule: --l4-clean-drop requested but not one block was dropped: "
                "its bytes are not covered by source refs"
            )
    return sink[mark:]


def tier_of_report(report: Dict[str, Any]) -> Dict[str, Any]:
    """Read the two sections back out of a finished report (test helper)."""
    return {
        "l2_lease": report.get("l2_lease") or {},
        "block_schedule": report.get("block_schedule") or {},
    }
