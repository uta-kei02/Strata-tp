#!/usr/bin/env python3
"""Teacher extraction for Experiment #1 (Qwen -> CLIP-free Illustrious core).

Reads a JSONL file of Japanese-instruction / English-tag pairs and writes the
training cache for Stage A as **one** ``.safetensors`` replay file:

* ``hidden``               -- anchor (Qwen) hidden states ``[1, L, D_anchor]``
* ``target_prompt_embeds`` -- teacher conditioning ``[1, 77, 2048]``
* ``target_pooled``        -- teacher pooled vector ``[1, 1280]``

Phase 1 never loads a checkpoint.  The default backend is a deterministic
*synthetic* anchor/teacher pair: a latent code is hashed out of the pair text and
pushed through two fixed random projections, which makes the teacher a genuine
function of the anchor activations (so Stage A loss really decreases) while
costing nothing but a seed.  The real backends (``--anchor-backend qwen`` /
``--teacher-backend clip``) need ``--allow-model-load`` and are stubs that fail
loudly instead of quietly pretending to have run.

The SDXL core itself is only ever read as a safetensors header (``JFL_SUBMODEL_PATH``),
so the report says exactly how much CLIP weight the teacher vectors replace.

Run it:
    python experiments/comfy_bridge/extract_teacher.py --out cache/teacher.safetensors
    python experiments/comfy_bridge/extract_teacher.py --pairs pairs.jsonl --dry-run --json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from xmoe_rw.evolution import ExperienceReplay, ReplaySample  # noqa: E402

GIB = 1024**3

#: Used when ``--pairs`` is omitted: same shape as a real pair file.
BUILTIN_PAIRS: tuple[dict[str, str], ...] = (
    {"jp": "夜桜の下で笑う少女", "tags": "1girl, night, cherry blossoms, smiling, lantern"},
    {"jp": "雨の街路に映るネオン", "tags": "city, rain, neon reflection, wet street, night"},
    {"jp": "図書館で居眠りする生徒", "tags": "school uniform, library, sleeping, books, sunlight"},
    {"jp": "機械仕掛けの白猫", "tags": "cat, mechanical, steampunk, gears, white fur"},
    {"jp": "荒れた海を越える帆船", "tags": "ship, stormy sea, waves, sails, dramatic sky"},
    {"jp": "雪原を歩く旅人と狼", "tags": "snow, traveler, wolf, winter, footprint"},
    {"jp": "空中庭園の噴水広場", "tags": "garden, floating, fountain, sky, flowers"},
    {"jp": "和傘を持つ巫女の横顔", "tags": "miko, japanese umbrella, profile, shrine, red"},
    {"jp": "工房で鍛冶をする職人", "tags": "forge, smith, hammer, sparks, workshop"},
    {"jp": "月明かりの廃墟と蔓草", "tags": "ruins, moonlight, vines, overgrown, quiet"},
)


# --------------------------------------------------------------------------- #
# pair input
# --------------------------------------------------------------------------- #
def load_pairs(path: str | Path | None, max_samples: int | None = None) -> list[dict[str, str]]:
    """Read ``{"jp": ..., "tags": ...}`` JSONL; no file means the built-in demo set."""
    if path is None:
        rows: Iterable[dict[str, str]] = BUILTIN_PAIRS
    else:
        source = Path(path)
        if not source.is_file():
            raise SystemExit(f"pairs: no such file: {source.name}")
        rows = _read_jsonl(source)
    out = [row for row in rows if str(row.get("jp") or row.get("prompt") or "").strip()]
    if not out:
        raise SystemExit("pairs: no usable rows (need a non-empty 'jp' field)")
    if max_samples is not None:
        out = out[: max(0, int(max_samples))]
    return out


def _read_jsonl(source: Path) -> Iterator[dict[str, str]]:
    with open(source, "r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"pairs: bad JSON on line {lineno}: {exc}") from exc
            if not isinstance(row, dict):
                raise SystemExit(f"pairs: line {lineno} is not an object")
            yield row


def pair_text(row: Mapping) -> str:
    jp = str(row.get("jp") or row.get("prompt") or "").strip()
    tags = str(row.get("tags") or "").strip()
    return f"{jp}\n{tags}" if tags else jp



# --------------------------------------------------------------------------- #
# deterministic synthetic anchor / teacher
# --------------------------------------------------------------------------- #
class SyntheticTeacherSpace:
    """Hash the pair text into a latent code, project it into both spaces.

    The anchor view is ``hidden = z @ A`` (repeated over a text-derived token
    count) and the teacher view is ``z @ W_pe`` / ``z @ W_pool``.  ``A``, ``W_pe``
    and ``W_pool`` are fixed once the seed is fixed, so the teacher stays a pure
    function of the anchor activations: exactly the property Stage A needs to
    demonstrate that a cross-model bridge can be learned.
    """

    def __init__(
        self,
        *,
        seed: int = 20261206,
        anchor_dim: int = 512,
        latent_dim: int = 24,
        n_prompt_tokens: int = 77,
        prompt_dim: int = 2048,
        pooled_dim: int = 1280,
        min_tokens: int = 3,
        max_tokens: int = 12,
    ) -> None:
        import torch

        if anchor_dim <= 0 or latent_dim <= 0:
            raise ValueError("anchor_dim and latent_dim must be positive")
        self.torch = torch
        self.seed = int(seed)
        self.anchor_dim = int(anchor_dim)
        self.latent_dim = int(latent_dim)
        self.n_prompt_tokens = int(n_prompt_tokens)
        self.prompt_dim = int(prompt_dim)
        self.pooled_dim = int(pooled_dim)
        self.min_tokens = int(min_tokens)
        self.max_tokens = max(self.min_tokens, int(max_tokens))
        gain = 1.0 / math.sqrt(self.latent_dim)
        gen = torch.Generator().manual_seed(self.seed)
        self.A = torch.randn(self.latent_dim, self.anchor_dim, generator=gen) * gain
        self.W_pe = torch.randn(self.latent_dim, self.prompt_dim, generator=gen) * gain
        self.W_pool = torch.randn(self.latent_dim, self.pooled_dim, generator=gen) * gain
        # Per-slot modulation: teacher token 0 differs from token 76, which keeps
        # the mapping non-degenerate without needing a trained text encoder.
        slots = torch.arange(self.n_prompt_tokens, dtype=torch.float32)
        self.token_gain = torch.exp(-slots / max(1.0, self.n_prompt_tokens / 3.0)) * 0.9 + 0.1
        self.token_bias = torch.randn(self.n_prompt_tokens, self.prompt_dim, generator=gen) * (gain * 0.25)

    def _latent(self, text: str) -> Any:
        digest = hashlib.sha256(f"{self.seed}|{text}".encode("utf-8")).digest()
        gen = self.torch.Generator()
        gen.manual_seed(int.from_bytes(digest[:8], "big"))
        z = self.torch.randn(self.latent_dim, generator=gen)
        return z / z.norm().clamp_min(1e-6) * math.sqrt(self.latent_dim)

    def n_tokens(self, text: str) -> int:
        words = max(1, len(text.split()) + len(text) // 24)
        return int(min(self.max_tokens, max(self.min_tokens, words)))

    def sample(self, row: Mapping) -> ReplaySample:
        torch = self.torch
        text = pair_text(row)
        z = self._latent(text)
        base = z @ self.A
        n_tokens = self.n_tokens(text)
        rows = base.unsqueeze(0).repeat(n_tokens, 1)
        # Small deterministic per-token jitter, so variable length is exercised
        # while every token still carries the same anchor information.
        digest = hashlib.sha256(f"tok|{text}".encode("utf-8")).digest()
        gen = torch.Generator()
        gen.manual_seed(int.from_bytes(digest[:8], "big"))
        jitter = torch.randn(rows.shape, generator=gen) * 0.01
        hidden = (rows + jitter).unsqueeze(0).contiguous()

        pe_core = z @ self.W_pe
        prompt_embeds = pe_core.unsqueeze(0) * self.token_gain.unsqueeze(1) + self.token_bias
        pooled = z @ self.W_pool
        return ReplaySample(
            hidden=hidden.float(),
            target_prompt_embeds=prompt_embeds.unsqueeze(0).contiguous().float(),
            target_pooled=pooled.unsqueeze(0).contiguous().float(),
            reward=float(row.get("reward", 1.0)),
            meta={
                "kind_src": "synthetic",
                "jp": str(row.get("jp") or row.get("prompt") or ""),
                "tags": str(row.get("tags") or ""),
                "n_tokens": int(n_tokens),
                "anchor_backend": "synthetic",
                "teacher_backend": "synthetic",
            },
        )

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "synthetic",
            "seed": self.seed,
            "anchor_dim": self.anchor_dim,
            "latent_dim": self.latent_dim,
            "n_prompt_tokens": self.n_prompt_tokens,
            "prompt_dim": self.prompt_dim,
            "pooled_dim": self.pooled_dim,
            "token_range": [self.min_tokens, self.max_tokens],
        }


# --------------------------------------------------------------------------- #
# real backends (Phase 2; never used by the default path)
# --------------------------------------------------------------------------- #
def real_anchor_hidden(text: str, *, model_path: str, layer: int, device: str = "cpu") -> Any:
    """Qwen hidden states for ``text``.  Needs an explicit model load opt-in."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer  # lazy: heavy

    resolved = Path(model_path)
    if not resolved.exists():
        raise RuntimeError(f"anchor model not found: {resolved.name}")
    tokenizer = AutoTokenizer.from_pretrained(str(resolved))
    model = AutoModelForCausalLM.from_pretrained(str(resolved), torch_dtype=torch.float16)
    if layer < 0 or layer > model.config.num_hidden_layers:
        raise RuntimeError(f"layer {layer} is outside the anchor stack")
    store: dict[str, Any] = {}

    def _capture(_module: Any, _inp: Any, out: Any) -> None:
        store["hidden"] = out[0] if isinstance(out, tuple) else out

    handle = model.model.layers[layer].register_forward_hook(_capture)
    try:
        ids = tokenizer(text, return_tensors="pt")
        model(**ids)
    finally:
        handle.remove()
    return store["hidden"].detach().to(torch.float32)


def teacher_core_report(path: str | Path | None) -> dict[str, Any]:
    """Header-only view of the SDXL core whose CLIP half the teacher replaces."""
    if not path:
        return {"present": False, "note": "JFL_SUBMODEL_PATH unset (teacher is synthetic)"}
    from xmoe_rw.loaders.sdxl_core import TEXT_ENCODER_COMPONENTS, inspect_sdxl_checkpoint

    row = inspect_sdxl_checkpoint(path, with_index=False)
    components = row["components"]
    clip = {
        name: {
            "tensors": components[name]["tensors"],
            "bytes": components[name]["bytes"],
            "gib": components[name]["gib"],
        }
        for name in TEXT_ENCODER_COMPONENTS
    }
    return {
        "present": True,
        "file": row.get("path") or Path(str(path)).name,
        "total_gib": row["file_size_gib"],
        "core_gib": {
            name: {"tensors": components[name]["tensors"], "gib": components[name]["gib"]}
            for name in ("unet", "vae")
        },
        "clip_dropped": clip,
        "clip_dropped_gib": row["clip_excluded_gib"],
        "vram_estimate": row["vram_estimate"],
        "note": "header only; no weight tensor was read",
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_samples(
    pairs: Sequence[Mapping],
    *,
    space: SyntheticTeacherSpace,
) -> list[ReplaySample]:
    return [space.sample(row) for row in pairs]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="extract anchor hidden states + SDXL teacher conditioning into one replay file",
    )
    parser.add_argument("--pairs", default=None, help="JSONL of {jp, tags}; built-in set if omitted")
    parser.add_argument("--out", default=None, help="output .safetensors cache path")
    parser.add_argument("--max-samples", type=int, default=0, help="cap the pair count (0 = all)")
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--anchor-dim", type=int, default=512, help="anchor hidden width")
    parser.add_argument("--latent-dim", type=int, default=24, help="synthetic latent width")
    parser.add_argument("--n-tokens", type=int, default=77, help="teacher prompt tokens")
    parser.add_argument("--prompt-dim", type=int, default=2048)
    parser.add_argument("--pooled-dim", type=int, default=1280)
    parser.add_argument("--min-tokens", type=int, default=3, help="min anchor sequence length")
    parser.add_argument("--max-tokens", type=int, default=12, help="max anchor sequence length")
    parser.add_argument("--anchor-backend", choices=("synthetic", "qwen"), default="synthetic")
    parser.add_argument("--teacher-backend", choices=("synthetic", "clip"), default="synthetic")
    parser.add_argument("--anchor-layer", type=int, default=-1, help="real anchor layer (qwen backend)")
    parser.add_argument("--allow-model-load", action="store_true",
                        help="permit loading a real anchor (Phase 2; off by default)")
    parser.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    parser.add_argument("--json", action="store_true", help="machine-readable report")
    args = parser.parse_args(argv)

    if args.anchor_backend != "synthetic" or args.teacher_backend != "synthetic":
        if not args.allow_model_load:
            raise SystemExit(
                "real backends load weights; pass --allow-model-load (Phase 1 stays GPU-free)"
            )
        raise SystemExit(
            "real anchor / teacher encoders are Phase 2 wiring: the loader exists, "
            "the extraction loop does not yet call it (see real_anchor_hidden)"
        )

    max_samples = args.max_samples if args.max_samples > 0 else None
    pairs = load_pairs(args.pairs, max_samples)
    space = SyntheticTeacherSpace(
        seed=args.seed,
        anchor_dim=args.anchor_dim,
        latent_dim=args.latent_dim,
        n_prompt_tokens=args.n_tokens,
        prompt_dim=args.prompt_dim,
        pooled_dim=args.pooled_dim,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
    )
    samples = build_samples(pairs, space=space)

    out_path = Path(args.out) if args.out else None
    written: dict[str, Any] = {"written": None, "bytes": 0}
    if out_path is not None and not args.dry_run:
        if out_path.suffix != ".safetensors":
            raise SystemExit(f"--out must end in .safetensors, got {out_path.name}")
        buffer = ExperienceReplay(capacity=max(len(samples), 1), seed=args.seed)
        buffer.add(samples)
        buffer.save(out_path)
        written = {"written": str(out_path), "bytes": out_path.stat().st_size}

    report = {
        "pairs": len(pairs),
        "samples": len(samples),
        "space": space.stats(),
        "shapes": {
            "hidden": list(samples[0].hidden.shape),
            "target_prompt_embeds": list(samples[0].target_prompt_embeds.shape),
            "target_pooled": list(samples[0].target_pooled.shape),
        },
        "sequence_lengths": sorted({int(s.meta["n_tokens"]) for s in samples}),
        "teacher_core": teacher_core_report(os.environ.get("JFL_SUBMODEL_PATH")),
        "replay": buffer.stats() if (out_path and not args.dry_run) else {
            "size": len(samples), "capacity": len(samples), "evictions": 0,
            "kinds": {"sdxl_cond": len(samples)},
        },
        "dry_run": bool(args.dry_run),
        **written,
    }
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    print("xmoe_rw :: teacher extraction (Stage A cache)")
    print("=" * 78)
    print(f"pairs            : {report['pairs']}")
    print(f"anchor backend   : {args.anchor_backend} (dim {space.anchor_dim})")
    print(f"teacher backend  : {args.teacher_backend} "
          f"({args.n_tokens}x{args.prompt_dim} + {args.pooled_dim})")
    print(f"sequence lengths : {report['sequence_lengths']}")
    print(f"sample shapes    : {report['shapes']}")
    core = report["teacher_core"]
    if core.get("present"):
        print(f"teacher core     : {core['file']} total {core['total_gib']} GiB")
        print(f"  kept (unet/vae): {core['core_gib']}")
        print(f"  CLIP dropped   : {core['clip_dropped_gib']} GiB "
              f"({sum(v['tensors'] for v in core['clip_dropped'].values())} tensors)")
    else:
        print("teacher core     : unset (JFL_SUBMODEL_PATH)")
    if report["written"]:
        print(f"wrote            : {report['written']} ({report['bytes']} bytes, one file)")
    else:
        print("wrote            : nothing (dry-run)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
