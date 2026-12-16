"""Cross-model slot ABI.

One guest is one slot, no matter whether it is a Qwen MoE expert, a gpt-oss
expert block, a plain Dense FFN layer or an SDXL UNet+VAE rendering core.  The
engine only ever talks to this surface, which is what lets the same promotion /
RW-VRAM machinery drive language and image guests.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Sequence


class SourceFamily(str, Enum):
    QWEN = "qwen"
    GPT_OSS = "gpt_oss"
    DENSE = "dense"
    SDXL_CORE = "sdxl_core"
    UNKNOWN = "unknown"

    @classmethod
    def parse(cls, value: Any) -> "SourceFamily":
        if isinstance(value, cls):
            return value
        text = str(value or "").strip().lower().replace("-", "_")
        for member in cls:
            if member.value == text:
                return member
        return cls.UNKNOWN


class SlotKind(str, Enum):
    MOE_EXPERT = "moe_expert"
    DENSE_FFN = "dense_ffn"
    ITERATIVE_GEN = "iterative_gen"

    @classmethod
    def parse(cls, value: Any) -> "SlotKind":
        if isinstance(value, cls):
            return value
        text = str(value or "").strip().lower().replace("-", "_")
        for member in cls:
            if member.value == text:
                return member
        raise ValueError(f"unknown slot kind: {value!r}")


@dataclass(frozen=True)
class LayerPair:
    source_layer: int
    anchor_layer: int

    def __post_init__(self) -> None:
        if self.source_layer < 0 or self.anchor_layer < 0:
            raise ValueError("layer indices must be non-negative")


@dataclass(frozen=True)
class LayerMap:
    """Sparse layer-to-layer alignment between a guest and the anchor stack."""

    pairs: tuple[LayerPair, ...] = ()

    @classmethod
    def from_pairs(cls, pairs: Iterable[Sequence[int]]) -> "LayerMap":
        return cls(tuple(LayerPair(int(a), int(b)) for a, b in pairs))

    @classmethod
    def strided(cls, n_source: int, n_anchor: int) -> "LayerMap":
        if n_source <= 0 or n_anchor <= 0:
            raise ValueError("layer counts must be positive")
        out: list[LayerPair] = []
        for s in range(n_source):
            a = int(round((s + 0.5) * n_anchor / n_source - 0.5))
            out.append(LayerPair(s, max(0, min(n_anchor - 1, a))))
        return cls(tuple(out))

    def to_anchor(self, source_layer: int) -> int | None:
        for pair in self.pairs:
            if pair.source_layer == source_layer:
                return pair.anchor_layer
        return None

    def to_source(self, anchor_layer: int) -> list[int]:
        return [p.source_layer for p in self.pairs if p.anchor_layer == anchor_layer]

    def as_rows(self) -> list[list[int]]:
        return [[p.source_layer, p.anchor_layer] for p in self.pairs]


@dataclass
class SlotMetadata:
    slot_id: str
    source_family: SourceFamily
    slot_kind: SlotKind
    source_file: str = ""
    layer_map: LayerMap = field(default_factory=LayerMap)
    hidden_dim: int = 0
    ffn_dim: int = 0
    n_experts: int = 0
    dtype: str = ""
    tags: tuple[str, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "source_family": self.source_family.value,
            "slot_kind": self.slot_kind.value,
            "source_file": self.source_file,
            "layer_map": self.layer_map.as_rows(),
            "hidden_dim": self.hidden_dim,
            "ffn_dim": self.ffn_dim,
            "n_experts": self.n_experts,
            "dtype": self.dtype,
            "tags": list(self.tags),
            "extra": dict(self.extra),
        }


class MountState(str, Enum):
    UNMOUNTED = "unmounted"
    RAM = "ram"
    VRAM = "vram"


class CrossModelSlot(abc.ABC):
    """Interface every JFL (SSD warehouse) module must implement."""

    #: licence ceiling; cross-model guests are capped at J2 to keep J1 clean.
    j1_eligible: bool = False

    @property
    @abc.abstractmethod
    def metadata(self) -> SlotMetadata:
        ...

    @abc.abstractmethod
    def estimate_vram_bytes(self) -> int:
        ...

    @abc.abstractmethod
    def load_slice(self, **kw: Any) -> Any:
        """Random-access partial load; must never read the whole checkpoint."""

    def forward_delta(self, hidden: Any, ctx: Any = None) -> Any:
        raise NotImplementedError(
            f"{type(self).__name__} executes on device in Phase 2; Phase 1 stops at "
            "metadata + slice extraction"
        )

    def generate_iterative(self, cond: Any, params: Any = None) -> Any:
        if self.metadata.slot_kind is not SlotKind.ITERATIVE_GEN:
            raise NotImplementedError("only iterative generation cores expose generate_iterative")
        raise NotImplementedError(
            f"{type(self).__name__} generation runs in Phase 2 on device"
        )

    def mount(self, device: str = "cpu") -> MountState:
        self._mount = MountState.RAM if device == "cpu" else MountState.VRAM
        return self._mount

    def unmount(self) -> MountState:
        self._mount = MountState.UNMOUNTED
        return self._mount

    @property
    def mount_state(self) -> MountState:
        return getattr(self, "_mount", MountState.UNMOUNTED)
