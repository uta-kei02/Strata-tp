"""ComfyUI node that drives the xmoe_rw cross-model interface (Phase 1 skeleton).

One node, four outputs:

* ``CONDITIONING``      -> the usual ComfyUI ``(prompt_embeds, {"pooled_output": ...})``
                           pair, produced by the bridge straight from the anchor
                           hidden state instead of CLIP.
* ``IMAGE``             -> Phase 1 preview tensor (real UNet sampling lands in
                           Phase 2; the wiring and shape contract are live now).
* ``UPDATED_IF_LORA``   -> path of the single-file bidirectional interface-LoRA
                           after online self-evolution (unchanged path if the
                           confidence gate said "go direct").
* ``PROMOTION_LOG``     -> JSON transcript of the firing-coupled promotion pass.

Every model path arrives as a node input (or environment variable); nothing is
hardcoded.  Importing this module without ComfyUI installed must keep working, so
ComfyUI-only helpers are imported lazily and guarded.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from .bootstrap import ensure_paths

_BOOT = ensure_paths()

import torch  # noqa: E402  (after path bootstrap)

from extract_teacher import SyntheticTeacherSpace  # noqa: E402
from train_stage_a import anchor_fire_keys, anchor_firing  # noqa: E402

from xmoe_rw.coactivation import AnchorFireEvent, CoactivationIndex  # noqa: E402
from xmoe_rw.evolution import (  # noqa: E402
    CONFIDENCE_DIRECT,
    ConfidenceGate,
    ExperienceReplay,
    SelfEvolutionTrainer,
)
from xmoe_rw.interface_lora import (  # noqa: E402
    FORMAT_VERSION,
    BidirectionalInterfaceLoRA,
    IncompatibleInterfaceError,
    verify_compat,
)
from xmoe_rw.league import (  # noqa: E402
    FireLeagueController,
    LeagueConfig,
    Tier,
)
from xmoe_rw.rw_arena import TIER_J2, TIER_J3, TieredArena  # noqa: E402
from xmoe_rw.slot_abi import SlotKind, SourceFamily  # noqa: E402

NODE_NAME = "XmoeRwInterfaceBridge"
DISPLAY_NAME = "XMOE_RW Interface Bridge (Qwen -> image core)"
CATEGORY = "XMOE_RW/Bridge"

#: default RW-VRAM budget for the 5070 coprocessor (J2), in bytes
DEFAULT_J2_BYTES = 4 * 1024 * 1024
_MIN_TRAIN_STEPS = 1
_OUT_ENV = "XMOE_RW_IF_OUT"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def family_hint(name: Any) -> SourceFamily:
    """Guess the anchor / guest family from a model name, for the guard."""
    return SourceFamily.parse(str(name or ""))


def default_out_dir() -> Path:
    """Where an evolved interface file is written (single file, always)."""
    env = os.environ.get(_OUT_ENV)
    if env:
        return Path(env)
    try:  # ComfyUI only; absent in unit tests
        import folder_paths  # type: ignore

        return Path(str(folder_paths.get_output_directory())) / "xmoe_rw"
    except Exception:
        return Path.cwd() / "output" / "xmoe_rw"


def build_expect(llm_model: Any, image_core: Any, header: Mapping[str, Any]) -> dict[str, Any]:
    """Compatibility contract for this node invocation."""
    meta = header["meta"]
    expect: dict[str, Any] = {"format_version": FORMAT_VERSION}
    hint = family_hint(llm_model)
    expect["anchor_family"] = hint.value if hint is not SourceFamily.UNKNOWN else meta["anchor_family"]
    expect["guest_family"] = SourceFamily.SDXL_CORE.value
    expect["guest_kind"] = SlotKind.ITERATIVE_GEN.value
    expect["bridge_kind"] = "sdxl_cond"
    expect["anchor_dim"] = int(meta["anchor_dim"])
    return expect


def precheck(
    *, llm_model: Any, image_core: Any, if_lora: Any
) -> tuple[dict[str, Any], list[str]]:
    """Header-only compatibility check; returns (header, problems)."""
    source = Path(str(if_lora or ""))
    if not source.is_file():
        raise IncompatibleInterfaceError(
            f"if_lora not found: {source.name if str(source) else '(empty)'} "
            "- pass the single-file bidirectional interface-LoRA produced by train_stage_a.py"
        )
    header = BidirectionalInterfaceLoRA.inspect(source)
    problems = verify_compat(header["meta"], build_expect(llm_model, image_core, header))
    if "sdxl_cond" != header["meta"].get("bridge_kind"):
        problems.append(
            f"this node drives an image core, but the interface bridge_kind is "
            f"{header['meta'].get('bridge_kind')!r}"
        )
    return header, problems


def _teacher_space(meta: Mapping[str, Any], *, seed: int) -> SyntheticTeacherSpace:
    extra = meta.get("extra") or {}
    return SyntheticTeacherSpace(
        seed=int(extra.get("teacher_seed", seed)),
        anchor_dim=int(meta["anchor_dim"]),
        latent_dim=int(extra.get("latent_dim", 24)),
        n_prompt_tokens=int(extra.get("n_prompt_tokens", 77)),
        prompt_dim=int(extra.get("prompt_dim", meta.get("guest_dim", 2048))),
        pooled_dim=int(extra.get("pooled_dim", 1280)),
    )


def _preview_image(
    prompt_embeds: torch.Tensor, pooled: torch.Tensor, *, height: int, width: int
) -> torch.Tensor:
    """Deterministic Phase 1 preview: the picture is a read-out of the conditioning.

    Nothing is decoded yet, but the tensor is real, shape-correct and changes
    whenever the conditioning changes, which is enough to prove the graph edge.
    """
    stats = torch.stack(
        [
            pooled.mean(),
            pooled.std(),
            prompt_embeds.mean(),
            prompt_embeds.std(),
            prompt_embeds.abs().amax(),
            pooled.abs().amax(),
        ]
    ).clamp(-8.0, 8.0)
    gain = stats[:3] * 0.10 + 0.50
    slope_x = stats[3:6] * 0.08
    xs = torch.linspace(0.0, 1.0, int(width), dtype=torch.float32).view(1, 1, int(width), 1)
    ys = torch.linspace(1.0, 0.0, int(height), dtype=torch.float32).view(1, int(height), 1, 1)
    image = gain.view(1, 1, 1, 3) + xs * slope_x.view(1, 1, 1, 3) + ys * (1.0 - gain).view(1, 1, 1, 3)
    return image.detach().expand(1, int(height), int(width), 3).clamp(0.0, 1.0).contiguous()


def _promotion_pass(
    header: Mapping[str, Any],
    prompt: str,
    *,
    promote_threshold: float,
    j2_swap: bool,
    min_hit_score: float,
) -> dict[str, Any]:
    """Firing-coupled promotion for the guest this interface points at."""
    guests = (header.get("coactivation") or {}).get("guests") or []
    guest_id = str(guests[0]) if guests else str((header["meta"].get("extra") or {}).get("target_core", "guest"))
    index = CoactivationIndex()
    index.register_guest(
        guest_id,
        header["meta"]["guest_family"],
        header["meta"]["guest_kind"],
        hint=str((header["meta"].get("extra") or {}).get("target_core", "")),
    )
    events = anchor_firing(prompt)
    for i, event in enumerate(events):
        index.link(guest_id, event.key, weight=max(0.2, 1.0 - 0.15 * i))
    hits = index.hit_scores(events, limit=4, min_score=float(min_hit_score))
    cfg = LeagueConfig(t_j3=float(promote_threshold), t_j2=float(promote_threshold) * 2.0)
    league = FireLeagueController(cfg, anchor_family=header["meta"]["anchor_family"])
    league.register(
        guest_id,
        header["meta"]["guest_family"],
        header["meta"]["guest_kind"],
        score=0.0,
    )
    moves: list[dict[str, Any]] = []
    for hit in hits:
        for move in league.observe(hit.guest_id, assoc_score=hit.score, contribution=hit.score):
            moves.append(move.as_dict())
    if not j2_swap and league.tier_of(guest_id) is Tier.J2:
        moves.append(
            league.demote(guest_id, reason="j2_swap off: keep the guest in the J3 RAM trial slot").as_dict()
        )
    return {
        "guest_id": guest_id,
        "fired_anchor_keys": [event.key for event in events],
        "hit_scores": [
            {"guest_id": hit.guest_id, "score": round(float(hit.score), 6)} for hit in hits
        ],
        "commands": moves,
        "tier_after": league.tier_of(guest_id).value,
        "score_after": round(league.score_of(guest_id), 6),
        "j2_swap": bool(j2_swap),
    }


# --------------------------------------------------------------------------- #
# main entry
# --------------------------------------------------------------------------- #
def apply_bridge(
    *,
    llm_model: str,
    image_core: str,
    if_lora: str,
    prompt: str,
    train_if: bool = False,
    promote_threshold: float = 1.0,
    j2_swap: bool = True,
    min_hit_score: float = 0.05,
    confident_threshold: float = 0.6,
    evolve_steps: int = 8,
    image_height: int = 64,
    image_width: int = 64,
    seed: int = 20261206,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Pre-validate, build conditioning, optionally self-evolve, return 4 outputs."""
    header, problems = precheck(llm_model=llm_model, image_core=image_core, if_lora=if_lora)
    if problems:
        raise IncompatibleInterfaceError(
            f"model x interface-LoRA mismatch for {Path(str(if_lora)).name}: "
            + "; ".join(problems)
        )
    interface = BidirectionalInterfaceLoRA.load(if_lora, expect=build_expect(llm_model, image_core, header))

    space = _teacher_space(header["meta"], seed=seed)
    sample = space.sample({"jp": prompt, "tags": ""})
    hidden = sample.hidden

    gate = ConfidenceGate(threshold=float(confident_threshold))
    fired = anchor_firing(prompt)
    anchor_row = hidden.mean(dim=(0, 1))
    for known in (interface.meta.extra.get("known_prompts") or [])[:64]:
        gate.register(str(known), space.sample({"jp": str(known), "tags": ""}).hidden.mean(dim=(0, 1)))
    decision = gate.decide(anchor_row)

    with torch.no_grad():
        out = interface.cross(hidden)
    prompt_embeds = out["prompt_embeds"].float()
    pooled = out["pooled"].float()

    promotion = _promotion_pass(
        header,
        prompt,
        promote_threshold=promote_threshold,
        j2_swap=j2_swap,
        min_hit_score=min_hit_score,
    )

    updated_path = str(Path(str(if_lora)).resolve())
    evolution: dict[str, Any] = {"performed": False, "reason": decision["mode"]}
    if train_if and decision["mode"] != CONFIDENCE_DIRECT:
        steps = max(_MIN_TRAIN_STEPS, int(evolve_steps))
        replay = ExperienceReplay(capacity=32, seed=int(seed))
        arena = TieredArena(
            ram_bytes=max(DEFAULT_J2_BYTES, interface.param_bytes() * 4),
            vram_bytes=max(DEFAULT_J2_BYTES, interface.param_bytes() * 4),
        )
        # j2_swap on -> the interface lives in the 5070 RW-VRAM tier (J2); off -> RAM trial tier (J3)
        tier = TIER_J2 if bool(j2_swap) else TIER_J3
        trainer = SelfEvolutionTrainer(
            interface,
            arena=arena,
            slot_id="if_lora",
            arena_tier=tier,
            replay=replay,
            seed=int(seed),
        )
        trainer.set_feed([sample])
        reports = trainer.evolve(steps=steps, batch_size=1)
        if promotion["guest_id"] in interface.coactivation:
            trainer.reinforce_firing(fired, promotion["guest_id"], 1.2)
        target_dir = Path(out_dir) if out_dir else default_out_dir()
        target_dir.mkdir(parents=True, exist_ok=True)
        out_file = target_dir / f"{Path(str(if_lora)).stem}.step{interface.evolution_step}.safetensors"
        trainer.save_interface(out_file)
        sidecars = sorted(p.name for p in target_dir.iterdir() if p != out_file)
        if sidecars:
            raise IncompatibleInterfaceError(f"single-file rule broken, sidecars present: {sidecars}")
        with torch.no_grad():
            out = interface.cross(hidden)
        prompt_embeds = out["prompt_embeds"].float()
        pooled = out["pooled"].float()
        curve = trainer.loss_curve()
        updated_path = str(out_file.resolve())
        evolution = {
            "performed": True,
            "reason": decision["mode"],
            "steps": len(reports),
            "loss_first": round(curve[0], 6),
            "loss_last": round(curve[-1], 6),
            "arena_location": arena.location("if_lora"),
            "arena_generation": arena.generation("if_lora"),
            "arena_note": trainer.arena_note,
            "confidence": round(float(decision["confidence"]), 6),
        }

    image = _preview_image(prompt_embeds, pooled, height=int(image_height), width=int(image_width))
    conditioning = (prompt_embeds, {"pooled_output": pooled})
    log = {
        "node": NODE_NAME,
        "if_lora": Path(str(if_lora)).name,
        "compat_hash": header["compat_hash"],
        "header": header["meta"],
        "confidence": decision,
        "promotion": promotion,
        "evolution": evolution,
        "j2": {
            "role": "J2 coprocessor",
            "mode_hint": "DIRECT_MULTIMODAL_GEN" if decision["mode"] != CONFIDENCE_DIRECT else "CO_EVOLVE_IDLE",
            "anchor_pinned_note": "language experts stay resident on the anchor GPU",
        },
        "paths_are_inputs_only": {"llm_model": str(llm_model), "image_core": str(image_core)},
    }
    return {
        "conditioning": (conditioning,),
        "image": image,
        "updated_if_lora": updated_path,
        "promotion_log": json.dumps(log, ensure_ascii=False, sort_keys=True),
        "log": log,
    }


# --------------------------------------------------------------------------- #
# ComfyUI node wrapper
# --------------------------------------------------------------------------- #
class XmoeRwInterfaceBridge:
    """Text-prompt in, CLIP-free conditioning + preview out, self-evolving LoRA."""

    CATEGORY = CATEGORY
    FUNCTION = "apply"
    DESCRIPTION = (
        "Drives the xmoe_rw bidirectional interface-LoRA: the anchor hidden state is "
        "converted into SDXL conditioning without CLIP, firing-coupled promotion and "
        "online replay-mixed evolution run on the J2 coprocessor budget."
    )

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "llm_model": ("STRING", {"default": "qwen-anchor", "multiline": False}),
                "image_core": ("STRING", {"default": "", "multiline": False}),
                "if_lora": ("STRING", {"default": "", "multiline": False}),
                "prompt": ("STRING", {"default": "白いワンピースの少女", "multiline": True}),
            },
            "optional": {
                "train_if": ("BOOLEAN", {"default": False}),
                "promote_threshold": ("FLOAT", {"default": 1.0, "min": 0.0, "step": 0.1}),
                "j2_swap": ("BOOLEAN", {"default": True}),
                "min_hit_score": ("FLOAT", {"default": 0.05, "min": 0.0, "step": 0.01}),
                "confident_threshold": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05}),
                "evolve_steps": ("INT", {"default": 8, "min": 1, "max": 256}),
                "image_height": ("INT", {"default": 64, "min": 8, "max": 1024}),
                "image_width": ("INT", {"default": 64, "min": 8, "max": 1024}),
                "seed": ("INT", {"default": 20261206, "min": 0, "max": 0xFFFFFFFF}),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("conditioning", "image", "updated_if_lora", "promotion_log")

    def apply(
        self,
        llm_model: str,
        image_core: str,
        if_lora: str,
        prompt: str,
        **options: Any,
    ) -> tuple[Any, ...]:
        result = apply_bridge(
            llm_model=llm_model,
            image_core=image_core,
            if_lora=if_lora,
            prompt=prompt,
            **options,
        )
        return (
            result["conditioning"],
            result["image"],
            result["updated_if_lora"],
            result["promotion_log"],
        )


__all__ = [
    "NODE_NAME",
    "DISPLAY_NAME",
    "CATEGORY",
    "XmoeRwInterfaceBridge",
    "apply_bridge",
    "build_expect",
    "default_out_dir",
    "family_hint",
    "precheck",
]
