#!/usr/bin/env python3
"""Stage A: train the bidirectional interface-LoRA against the teacher cache.

Consumes the single ``.safetensors`` cache written by ``extract_teacher.py`` and
emits **exactly one** artefact: the unified interface file, carrying

* ``anchor_lora.*``  -- interference with the Qwen side,
* ``bridge.*``       -- the ``SdxlCondBridge`` transform + gates (P, Q, alpha),
* ``guest_lora.*``   -- interference with the Illustrious UNet cross-attention,
* ``coactivation.*`` -- the firing-association table (W_assoc / IDF),
* ``__metadata__``   -- compatibility header (anchor / core / dims / compat hash).

No sidecar JSON, no checkpoint directory: the training log goes to stdout, so the
output directory holds one file and nothing else (asserted below and in the tests).

Training is Cosine + MSE over the conditioning targets, with Experience Replay
mixing so the online rewrite on the RW arena does not burn down old knowledge.
Everything runs on CPU in Phase 1.

Run it:
    python experiments/comfy_bridge/train_stage_a.py \
        --cache cache/teacher.safetensors --out-dir out --steps 60
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from extract_teacher import pair_text  # noqa: E402
from xmoe_rw.coactivation import AnchorFireEvent, CoactivationIndex  # noqa: E402
from xmoe_rw.evolution import ExperienceReplay, SelfEvolutionTrainer  # noqa: E402
from xmoe_rw.interface_lora import (  # noqa: E402
    BidirectionalInterfaceLoRA,
    SdxlCondBridge,
)
from xmoe_rw.rw_arena import TieredArena  # noqa: E402
from xmoe_rw.slot_abi import SlotKind, SourceFamily  # noqa: E402

GIB = 1024**3
MIN_ARENA_BYTES = 64 * 1024


# --------------------------------------------------------------------------- #
# cache -> interface
# --------------------------------------------------------------------------- #
def cache_dims(buffer: ExperienceReplay) -> dict[str, int]:
    """Read every dimension the bridge needs straight out of the cached shapes."""
    samples = buffer.all()
    if not samples:
        raise SystemExit("cache is empty; run extract_teacher.py first")
    hidden = samples[0].hidden
    if hidden.dim() != 3:
        raise SystemExit(f"cache hidden must be [B, L, D_anchor], got {list(hidden.shape)}")
    if samples[0].target_prompt_embeds is None:
        raise SystemExit("cache holds no teacher conditioning (kind != sdxl_cond)")
    pe = samples[0].target_prompt_embeds
    pooled = samples[0].target_pooled
    return {
        "anchor_dim": int(hidden.shape[-1]),
        "n_prompt_tokens": int(pe.shape[-2]),
        "prompt_dim": int(pe.shape[-1]),
        "pooled_dim": int(pooled.shape[-1]) if pooled is not None else 1280,
        "n_samples": len(samples),
        "sequence_lengths": sorted({int(s.hidden.shape[1]) for s in samples}),
    }


def anchor_fire_keys(text: str, n: int = 4, *, top_layer: int = 12) -> list[str]:
    """Deterministic stand-in for the anchor trace a real decode would produce."""
    return [event.key for event in anchor_firing(text, n, top_layer=top_layer)]


def anchor_firing(text: str, n: int = 4, *, top_layer: int = 12) -> list[AnchorFireEvent]:
    """Same deterministic trace, as events the coactivation index can consume."""
    digest = hashlib.sha256(f"fire|{text}".encode("utf-8")).digest()
    picked: dict[str, AnchorFireEvent] = {}
    for i in range(n):
        layer = int.from_bytes(digest[(i * 3) % 24 : (i * 3) % 24 + 1], "big") % top_layer
        expert = int.from_bytes(digest[(i * 5 + 1) % 24 : (i * 5 + 1) % 24 + 3], "big") % 256
        picked[AnchorFireEvent.key_for(layer, expert)] = AnchorFireEvent(
            layer=layer, expert_id=expert, router_weight=1.0
        )
    return [picked[key] for key in sorted(picked)]


def sample_text(sample: Any) -> str:
    """Rebuild the exact prompt text a cached sample came from."""
    return pair_text({"jp": sample.meta.get("jp", ""), "tags": sample.meta.get("tags", "")})


def build_coactivation(samples: Sequence[Any], *, guest_id: str, target_core: str) -> CoactivationIndex:
    index = CoactivationIndex()
    index.register_guest(
        guest_id,
        SourceFamily.SDXL_CORE.value,
        SlotKind.ITERATIVE_GEN.value,
        hint=f"CLIP-free rendering core ({target_core})",
        bytes_estimate=int(sum(int(s.hidden.numel()) for s in samples) * 4),
    )
    weights: dict[str, float] = {}
    hits: dict[str, int] = {}
    for sample in samples:
        text = sample_text(sample)
        for key in anchor_fire_keys(text):
            hits[key] = hits.get(key, 0) + 1
            weights[key] = max(weights.get(key, 0.0), float(sample.reward))
    for key, weight in sorted(weights.items()):
        index.link(guest_id, key, weight=weight)
    return index


def build_interface(dims: Mapping[str, int], *, lora_rank: int, n_latents: int,
                    latent_dim: int, heads: int, anchor_model: str, target_core: str,
                    samples: Sequence[Any], guest_id: str, teacher_seed: int = 20261206,
                    known_prompts: Sequence[str] = ()) -> BidirectionalInterfaceLoRA:
    bridge = SdxlCondBridge(
        int(dims["anchor_dim"]),
        n_prompt_tokens=int(dims["n_prompt_tokens"]),
        prompt_dim=int(dims["prompt_dim"]),
        pooled_dim=int(dims["pooled_dim"]),
        n_latents=int(n_latents),
        latent_dim=int(latent_dim),
        heads=int(heads),
    )
    return BidirectionalInterfaceLoRA(
        int(dims["anchor_dim"]),
        int(dims["prompt_dim"]),
        lora_rank=int(lora_rank),
        anchor_family=SourceFamily.QWEN,
        guest_family=SourceFamily.SDXL_CORE,
        guest_kind=SlotKind.ITERATIVE_GEN,
        bridge=bridge,
        coactivation=build_coactivation(samples, guest_id=guest_id, target_core=target_core),
        extra_meta={
            "anchor_model": anchor_model,
            "target_core": target_core,
            "hidden_dim": int(dims["anchor_dim"]),
            "n_prompt_tokens": int(dims["n_prompt_tokens"]),
            "prompt_dim": int(dims["prompt_dim"]),
            "pooled_dim": int(dims["pooled_dim"]),
            "n_latents": int(n_latents),
            "latent_dim": int(latent_dim),
            "heads": int(heads),
            "stage": "A",
            "teacher_seed": int(teacher_seed),
            "known_prompts": [str(text) for text in known_prompts][:64],
        },
    )


# --------------------------------------------------------------------------- #
# optional closed-form pre-alignment
# --------------------------------------------------------------------------- #
def align_trainable_bridge(
    trainer: SelfEvolutionTrainer,
    samples: Sequence[Any],
) -> dict[str, Any]:
    """Seed the upstream deform block from a closed-form space alignment.

    The teacher target lives in the guest's conditioning space, so it is first
    projected back into anchor space by a least-squares fit; Procrustes then gives
    the rotation between that proxy and the real anchor features.  Feeding the
    result into the deform block is what "rough space matching without gradient
    training" means for a generative bridge (alpha stays 0, so the zero-delta
    guarantee survives).
    """
    mean_anchor, proxy_target = [], []
    for sample in samples:
        mean_anchor.append(sample.hidden.detach().to(torch.float32).mean(dim=(0, 1)))
        if sample.target_pooled is not None:
            proxy_target.append(sample.target_pooled.detach().to(torch.float32).reshape(-1))
    if not proxy_target:
        return {"skipped": "cache carries no pooled teacher vector"}
    anchor_feats = torch.stack(mean_anchor)
    pooled_feats = torch.stack(proxy_target)
    back = torch.linalg.lstsq(pooled_feats, anchor_feats).solution
    guest_feats = pooled_feats @ back
    result = trainer.align_bridge(anchor_feats, guest_feats, ridge=1e-3)
    result.pop("transform", None)
    result.pop("offset", None)
    return result


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def train(args: argparse.Namespace) -> dict[str, Any]:
    cache = ExperienceReplay.load(args.cache, capacity=max(8, args.replay_capacity))
    dims = cache_dims(cache)
    samples = cache.all()
    if args.max_samples > 0:
        samples = samples[: args.max_samples]

    interface = build_interface(
        dims,
        lora_rank=args.lora_rank,
        n_latents=args.n_latents,
        latent_dim=args.latent_dim,
        heads=args.heads,
        anchor_model=args.anchor_model,
        target_core=args.target_core,
        samples=samples,
        guest_id=args.guest_id,
        teacher_seed=args.teacher_seed,
        known_prompts=[sample_text(sample) for sample in samples],
    )
    zero_flags = interface.initial_output_is_zero()
    if not zero_flags.get("all_zero"):
        raise SystemExit(f"interface did not start at an exact identity: {zero_flags}")

    payload = interface.flat_vector().numpy().tobytes()
    arena_bytes = max(MIN_ARENA_BYTES, len(payload) * 4)
    arena = TieredArena(
        ram_bytes=arena_bytes,
        vram_bytes=arena_bytes,
        j3_write_budget_bytes=None if args.j3_write_budget <= 0 else int(args.j3_write_budget),
    )

    # Hold part of the cache back as old experience so replay mixing is real from
    # the very first step instead of only after the feed has been consumed.
    hold = int(round(len(samples) * float(args.replay_holdout)))
    hold = max(0, min(hold, len(samples)))
    feed = samples[hold:] or list(samples)
    replay = ExperienceReplay(capacity=max(8, args.replay_capacity), seed=args.seed)
    if hold:
        replay.add(samples[:hold])

    trainer = SelfEvolutionTrainer(
        interface,
        arena=arena,
        slot_id="if_lora",
        replay=replay,
        replay_ratio=args.replay_ratio,
        lr=args.lr,
        lam_cos=args.lam_cos,
        lam_mse=args.lam_mse,
        seed=args.seed,
    )
    trainer.set_feed(feed)

    align = align_trainable_bridge(trainer, feed) if args.align else {"skipped": "--align off"}
    reports = trainer.evolve(steps=args.steps, batch_size=args.batch_size)
    if not reports:
        raise SystemExit("--steps 0: nothing was trained")

    if args.arena_j2:
        # The interface itself can be fished up into RW-VRAM once it is warm.
        arena.promote_to_j2("if_lora")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / args.out_file
    trainer.save_interface(out_file)
    extras = sorted(p.name for p in out_dir.iterdir() if p != out_file)
    if extras:
        raise SystemExit(f"single-file rule broken, sidecars present: {extras}")

    header = BidirectionalInterfaceLoRA.inspect(out_file)
    curve = trainer.loss_curve()
    regions = sorted({name.split(".")[0] for name in header["tensor_names"]})
    return {
        "cache": {"file": Path(args.cache).name, **cache.stats()},
        "dims": dims,
        "feed_samples": len(feed),
        "replay_primed": hold,
        "initial_zero": zero_flags,
        "align": align,
        "steps": len(reports),
        "loss_first": round(curve[0], 6),
        "loss_last": round(curve[-1], 6),
        "loss_curve": [round(v, 6) for v in curve[:12]],
        "improved": bool(curve[-1] < curve[0]),
        "final_step": reports[-1].as_dict(),
        "replay_after": trainer.replay.stats(),
        "arena": arena.stats(),
        "arena_slot": {
            "slot_id": "if_lora",
            "location": arena.location("if_lora"),
            "generation": arena.generation("if_lora"),
        },
        "interface_file": str(out_file),
        "interface_bytes": out_file.stat().st_size,
        "regions": regions,
        "header": header["meta"],
        "compat_hash": header["compat_hash"],
        "n_tensors": header["n_tensors"],
        "coactivation_guests": header["coactivation"]["guests"],
        "sidecars": extras,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="train + emit the single-file bidirectional interface-LoRA (Stage A)",
    )
    parser.add_argument("--cache", required=True, help=".safetensors cache from extract_teacher.py")
    parser.add_argument("--out-dir", required=True, help="directory for the single interface file")
    parser.add_argument("--out-file", default="if_lora.safetensors")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-2)
    parser.add_argument("--lam-cos", type=float, default=1.0)
    parser.add_argument("--lam-mse", type=float, default=1.0)
    parser.add_argument("--replay-ratio", type=float, default=0.5)
    parser.add_argument("--replay-holdout", type=float, default=0.3,
                        help="fraction of the cache primed as old experience")
    parser.add_argument("--replay-capacity", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--teacher-seed", type=int, default=20261206,
                        help="seed of the synthetic teacher space recorded in the header")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--n-latents", type=int, default=32)
    parser.add_argument("--latent-dim", type=int, default=64)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--anchor-model", default="qwen-anchor")
    parser.add_argument("--target-core", default="illustrious-sdxl-core")
    parser.add_argument("--guest-id", default="illustrious_core")
    parser.add_argument("--align", action="store_true", help="Procrustes pre-alignment")
    parser.add_argument("--arena-j2", action="store_true",
                        help="promote the trained interface slot into the J2 RW-VRAM pool")
    parser.add_argument("--j3-write-budget", type=int, default=0,
                        help="cap J3 rewrite bytes (0 = unlimited)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if args.out_file.endswith("/") or Path(args.out_file).parent != Path("."):
        raise SystemExit("--out-file must be a bare filename")
    if not args.out_file.endswith(".safetensors"):
        raise SystemExit("--out-file must end in .safetensors")

    report = train(args)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    print("xmoe_rw :: Stage A interface-LoRA training (CPU, single-file output)")
    print("=" * 78)
    print(f"cache            : {report['cache']['file']} ({report['cache']['size']} samples, "
          f"evictions {report['cache']['evictions']})")
    print(f"dims             : anchor {report['dims']['anchor_dim']} -> "
          f"{report['dims']['n_prompt_tokens']}x{report['dims']['prompt_dim']} + "
          f"{report['dims']['pooled_dim']} pooled")
    print(f"initial zero     : {report['initial_zero']}")
    if report["align"].get("skipped"):
        print(f"align            : skipped ({report['align']['skipped']})")
    else:
        print(f"align            : {report['align']['method']} residual "
              f"{report['align']['residual_before']:.6f} -> {report['align']['residual_after']:.6f} "
              f"(seeded {report['align'].get('seeded')})")
    print(f"steps            : {report['steps']} (feed {report['feed_samples']}, "
          f"replay primed {report['replay_primed']})")
    print(f"loss             : {report['loss_first']} -> {report['loss_last']} "
          f"({'improved' if report['improved'] else 'NOT improved'})")
    final = report["final_step"]
    print(f"final parts      : cos={final['parts'].get('cos')} mse={final['parts'].get('mse')} "
          f"alpha={final['parts'].get('alpha')} gates={final['parts'].get('anchor_gate')}/"
          f"{final['parts'].get('guest_gate')}")
    print(f"arena slot       : {report['arena_slot']['location']} gen="
          f"{report['arena_slot']['generation']} (last patch {final['patched_bytes']} B)")
    print(f"replay after     : {report['replay_after']}")
    print("=" * 78)
    print(f"wrote            : {report['interface_file']} ({report['interface_bytes']} bytes)")
    print(f"regions          : {report['regions']}  tensors={report['n_tensors']}")
    print(f"sidecars         : {report['sidecars']} (must be empty)")
    print(f"compat header    : {report['header']}")
    print(f"compat hash      : {report['compat_hash']}")
    print(f"coactivation     : guests={report['coactivation_guests']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
