"""CLIP-free SDXL core index (Experiment #1 guest: Illustrious / SDXL).

A Stable-Diffusion XL checkpoint carries two text encoders (CLIP-L and an
OpenCLIP-bigG) that together weigh more than the UNet + VAE we actually want to
drive from the anchor model's hidden states.  This module reads only the
safetensors index, classifies every tensor into
``unet / vae / clip_l / clip_open_clip / other`` and reports the byte totals, so
the JFL warehouse can hold the rendering core without ever touching the CLIP half
and without loading a single weight tensor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..slot_abi import (
    CrossModelSlot,
    LayerMap,
    SlotKind,
    SlotMetadata,
    SourceFamily,
)
from .safetensors_slice import (
    DTYPE_BYTES,
    GIB,
    SafetensorsError,
    SafetensorsSlicer,
    StHeader,
    TensorEntry,
    read_safetensors_header,
)

COMPONENTS = ("unet", "vae", "clip_l", "clip_open_clip", "other")
TEXT_ENCODER_COMPONENTS = ("clip_l", "clip_open_clip")
FP16_BYTES = 2

#: Checked top-down; the first hit wins.
_KEY_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("unet", re.compile(r"^(model\.)?diffusion_model\.")),
    ("vae", re.compile(r"^(first_stage_model|vae|autoencoder_kl|decoder)\.")),
    # OpenCLIP first: SD2-style ``cond_stage_model.transformer.*`` is a bigG, not
    # the CLIP-L it would otherwise be lumped into.
    (
        "clip_open_clip",
        re.compile(
            r"cond_stage_model\.transformer\.|open_clip|bigG|clip_g|clip_vision|clipvision",
            re.IGNORECASE,
        ),
    ),
    # SDXL: ``conditioner.embedders.0`` = CLIP-L ViT-L, ``.1`` = OpenCLIP bigG
    # (including its projection layers).
    ("clip_l", re.compile(r"^conditioner\.embedders\.0\.")),
    # SD1.5 style single encoder.
    (
        "clip_l",
        re.compile(r"^(cond_stage_model|text_encoder|clip_text|clip_l|tokenizer)\."),
    ),
    ("clip_open_clip", re.compile(r"^conditioner\.embedders\.[1-9]\.")),
)

_loose_text = re.compile(
    r"embedder|text_model|text_encoder|cond_stage|clip|tokenizer|prompt_embeds",
    re.IGNORECASE,
)


def classify_component(name: str) -> str:
    """Return one of :data:`COMPONENTS` for a checkpoint tensor name."""
    for component, pattern in _KEY_RULES:
        if pattern.search(name):
            return component
    # Anything that smells like a text encoder but matched no rule is still cut:
    # the whole point of this loader is that CLIP never reaches the JFL part.
    if _loose_text.search(name):
        return "clip_open_clip"
    return "other"


def _fp16_bytes(entry: TensorEntry) -> int:
    """Payload bytes after casting to fp16 (the inference dtype we target)."""
    item = DTYPE_BYTES.get(entry.dtype)
    if item is None:
        return entry.length
    if item <= FP16_BYTES:
        return entry.length
    return entry.n_elements * FP16_BYTES


@dataclass
class ComponentRow:
    component: str
    count: int = 0
    bytes: int = 0
    fp16_bytes: int = 0
    dtypes: dict[str, int] = field(default_factory=dict)
    prefixes: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "tensors": self.count,
            "bytes": self.bytes,
            "gib": round(self.bytes / GIB, 4),
            "fp16_bytes": self.fp16_bytes,
            "fp16_gib": round(self.fp16_bytes / GIB, 4),
            "dtypes": dict(sorted(self.dtypes.items())),
            "prefixes": list(self.prefixes),
        }


def _prefixes(names: Sequence[str], limit: int = 3) -> tuple[str, ...]:
    seen: list[str] = []
    for name in sorted(names):
        head = name.split(".")[0]
        if head not in seen:
            seen.append(head)
        if len(seen) >= limit:
            break
    return tuple(seen)


def inspect_sdxl_checkpoint(
    path: str | Path,
    *,
    budget_gib: float = 9.0,
    pixels: int = 1024 * 1024,
    unet_activation_gib_per_mpx: float = 1.60,
    vae_activation_gib: float = 0.50,
    context_overhead_gib: float = 0.30,
    with_index: bool = False,
    header: StHeader | None = None,
) -> dict[str, Any]:
    """Header-only breakdown of an SDXL-family checkpoint (no weights loaded).

    ``budget_gib`` defaults to the RTX 5070's realistic free VRAM with the desktop
    compositor attached, so ``fits_budget`` answers the question the experiment
    actually asks: does the CLIP-free core leave room for conditioning + sampler?
    """
    index = header or read_safetensors_header(path)
    buckets: dict[str, ComponentRow] = {
        name: ComponentRow(name) for name in COMPONENTS
    }
    names: dict[str, list[str]] = {name: [] for name in COMPONENTS}
    for entry in index.tensors:
        component = classify_component(entry.name)
        row = buckets[component]
        row.count += 1
        row.bytes += entry.length
        row.fp16_bytes += _fp16_bytes(entry)
        row.dtypes[entry.dtype] = row.dtypes.get(entry.dtype, 0) + 1
        names[component].append(entry.name)

    core_bytes = sum(buckets[c].fp16_bytes for c in ("unet", "vae"))
    core_weights = sum(buckets[c].bytes for c in ("unet", "vae"))
    text_bytes = sum(buckets[c].bytes for c in TEXT_ENCODER_COMPONENTS)
    total = index.total_payload_bytes() or 1

    mpx = max(0.0625, pixels / (1024 * 1024))
    unet_act = unet_activation_gib_per_mpx * mpx
    resident_gib = core_bytes / GIB
    peak_gib = resident_gib + unet_act + vae_activation_gib + context_overhead_gib
    budget = float(budget_gib)

    out: dict[str, Any] = {
        "path": Path(index.path).name,
        "file_size_bytes": index.file_size,
        "file_size_gib": round(index.file_size / GIB, 4),
        "n_tensors": index.n_tensors,
        "payload_bytes": total,
        "components": {name: buckets[name].as_dict() for name in COMPONENTS},
        "clip_excluded_bytes": text_bytes,
        "clip_excluded_gib": round(text_bytes / GIB, 4),
        "clip_excluded_pct": round(100.0 * text_bytes / total, 2),
        "core_weights_bytes": core_weights,
        "core_weights_gib": round(core_weights / GIB, 4),
        "core_fp16_bytes": core_bytes,
        "core_fp16_gib": round(core_bytes / GIB, 4),
        "vram_estimate": {
            "pixels": int(pixels),
            "resident_weights_gib": round(resident_gib, 4),
            "unet_activation_gib": round(unet_act, 4),
            "vae_activation_gib": round(vae_activation_gib, 4),
            "context_overhead_gib": round(context_overhead_gib, 4),
            "peak_gib": round(peak_gib, 4),
            "budget_gib": round(budget, 4),
            "headroom_gib": round(budget - peak_gib, 4),
            "fits_budget": bool(peak_gib <= budget),
        },
    }
    if with_index:
        out["tensors"] = {
            name: sorted(
                entry.name
                for entry in index.tensors
                if classify_component(entry.name) == name
            )
            for name in COMPONENTS
        }
    return out


class SdxlCoreSlot(CrossModelSlot):
    """JFL slot for a CLIP-free SDXL rendering core (Phase 1: index only)."""

    j1_eligible = False

    def __init__(
        self,
        path: str | Path,
        *,
        slot_id: str | None = None,
        budget_gib: float = 9.0,
        pixels: int = 1024 * 1024,
        anchor_layers: int = 48,
        header: StHeader | None = None,
    ) -> None:
        self.path = Path(path)
        self.slicer = SafetensorsSlicer(self.path, header=header)
        self.report = inspect_sdxl_checkpoint(
            self.path, budget_gib=budget_gib, pixels=pixels, header=self.slicer.header
        )
        self._slot_id = slot_id or f"sdxl_core::{self.path.stem}"
        self._anchor_layers = int(anchor_layers)
        self._pixels = int(pixels)

    # ------------------------------------------------------------------ metadata
    @property
    def metadata(self) -> SlotMetadata:
        components = self.report["components"]
        unet = components["unet"]
        dtypes = sorted({dtype for row in components.values() for dtype in row["dtypes"]})
        return SlotMetadata(
            slot_id=self._slot_id,
            source_family=SourceFamily.SDXL_CORE,
            slot_kind=SlotKind.ITERATIVE_GEN,
            source_file=self.path.name,
            layer_map=LayerMap.strided(1, self._anchor_layers),
            hidden_dim=2048,
            ffn_dim=0,
            n_experts=0,
            dtype=",".join(dtypes),
            tags=("sdxl", "clip_free", "conditioning_target"),
            extra={
                "core_fp16_gib": self.report["core_fp16_gib"],
                "clip_excluded_gib": self.report["clip_excluded_gib"],
                "n_unet_tensors": unet["tensors"],
                "n_clip_tensors": (
                    components["clip_l"]["tensors"] + components["clip_open_clip"]["tensors"]
                ),
                "vram_estimate": self.report["vram_estimate"],
            },
        )

    def estimate_vram_bytes(self) -> int:
        return int(self.report["vram_estimate"]["peak_gib"] * GIB)

    # -------------------------------------------------------------------- slices
    def core_names(self) -> list[str]:
        """Tensor names of the JFL part: UNet + VAE, with CLIP removed 100 %."""
        out: list[str] = []
        for entry in self.slicer.header.tensors:
            if classify_component(entry.name) in ("unet", "vae"):
                out.append(entry.name)
        return sorted(out)

    def clip_names(self) -> list[str]:
        return sorted(
            entry.name
            for entry in self.slicer.header.tensors
            if classify_component(entry.name) in TEXT_ENCODER_COMPONENTS
        )

    def load_slice(self, names: Sequence[str] | None = None, *, limit: int | None = None) -> dict[str, Any]:
        """Random-access partial load of core tensors only (CLIP keys are refused).

        Phase 1 returns offsets plus the bytes actually fetched, so a caller can
        prove the SSD never served a CLIP tensor.
        """
        wanted = list(names) if names else self.core_names()
        if limit is not None:
            wanted = wanted[: int(limit)]
        clip_hits: list[str] = []
        payload: dict[str, bytes] = {}
        fetched = 0
        for name in wanted:
            component = classify_component(name)
            if component in TEXT_ENCODER_COMPONENTS:
                clip_hits.append(name)
                continue
            entry = self.slicer.tensor(name)
            payload[name] = self.slicer.read_range(entry.offset, entry.length)
            fetched += len(payload[name])
        return {
            "slot_id": self._slot_id,
            "requested": len(wanted),
            "loaded": len(payload),
            "clip_refused": clip_hits,
            "fetched_bytes": fetched,
            "payload": payload,
        }

    def stats(self) -> dict[str, Any]:
        return {
            "slot_id": self._slot_id,
            "metadata": self.metadata.as_dict(),
            "report": self.report,
            "io": self.slicer.stats()["io"],
        }

    def close(self) -> None:
        self.slicer.close()

    def __enter__(self) -> "SdxlCoreSlot":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


__all__ = [
    "COMPONENTS",
    "ComponentRow",
    "SdxlCoreSlot",
    "TEXT_ENCODER_COMPONENTS",
    "classify_component",
    "inspect_sdxl_checkpoint",
]
