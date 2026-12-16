"""The vessel (``SeedCoreProfile``) vs. the intelligence grown inside it.

The engine must never hard-code a mother ship.  A *seed* is nothing but data:
how wide the hidden space is, how many experts a layer owns, how much VRAM its
stack pins, which guest kinds it is willing to talk to, and which promotion
thresholds it plays by.  Swapping ``qwen_125b_anchor`` for a future
``active_6b_ja_cs_seed`` is a registry lookup, not a code change.

Everything a seed *acquires* while it evolves lives in a separate object,
:class:`PersonalEvolutionState`: which foreign models were ingested, which slots
were naturalised into anchor format, which single ``.safetensors`` IF-LoRA
carries the coupling, and how sharply the anchor's firing pattern localises onto
those slots.  That split is what makes "many active 6 B seeds, each individually
evolved" possible: the vessel is replaceable, the personal asset is portable.

No absolute paths are ever stored here -- an IF-LoRA is referenced by an opaque
name plus a content digest, so the state stays shareable between machines.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from .coactivation import AnchorFireEvent
from .slot_abi import SlotKind

__all__ = [
    "SEED_PROFILES",
    "IngestedModelRecord",
    "IfLoraRef",
    "NaturalizedSlot",
    "PersonalEvolutionState",
    "SeedCoreProfile",
    "SeedProfileError",
    "get_seed_profile",
    "list_seed_profiles",
    "register_seed_profile",
]

_GIB = 1024**3
_HEX = re.compile(r"^[0-9a-fA-F]{0,128}$")
_DRIVE = re.compile(r"^[A-Za-z]:[\\/]")
# Path shapes spelled from segments, so no machine-specific literal leaks into the tree.
_PATH_SEGMENTS = (("home",), ("run", "media"), ("mnt",), ("media",), ("Volumes",))
_PATH_MARKERS = tuple("/" + "/".join(parts) + "/" for parts in _PATH_SEGMENTS)


class SeedProfileError(ValueError):
    """A seed profile or evolution state is malformed (or leaked a local path)."""


def _reject_pathlike(value: Any, what: str = "value") -> str:
    text = str(value)
    if text.startswith("/") or _DRIVE.match(text) or any(mark in text for mark in _PATH_MARKERS):
        raise SeedProfileError(
            f"{what} must be an opaque identifier, not a local absolute path: {text!r}"
        )
    return text


def _require_int(value: Any, *, what: str, minimum: int = 0) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise SeedProfileError(f"{what} must be an integer, got {value!r}") from exc
    if number < minimum:
        raise SeedProfileError(f"{what} must be >= {minimum}, got {number}")
    return number


# --------------------------------------------------------------------------- #
# the vessel
# --------------------------------------------------------------------------- #
@dataclass
class SeedCoreProfile:
    """A replaceable mother ship, described as pure data.

    ``l1_slots`` is how many foreign experts may be naturalised into the anchor's
    own resident (J1 / L1) expert pool, and ``j2_resident_cap_bytes`` is the L2
    protection line the scheduler enforces for compressed foreign fragments plus
    the single-file IF-LoRA.
    """

    seed_id: str
    anchor_family: str = "qwen"
    display_name: str = ""
    hidden_dim: int = 0
    n_layers: int = 0
    n_experts: int = 0
    ffn_dim: int = 0
    vocab_size: int = 0
    context_len: int = 8192
    dtype: str = "auto"
    quantization: str = "auto"
    weight_bytes: int = 0
    language_bias: str = "ja"
    l1_slots: int = 4
    j2_resident_cap_bytes: int = int(1.5 * _GIB)
    vram_bytes: int = 12 * _GIB
    anchor_pinned_bytes: int = int(9.5 * _GIB)
    j3_bytes: int = 24 * _GIB
    guest_kinds: tuple[str, ...] = (
        SlotKind.MOE_EXPERT.value,
        SlotKind.DENSE_FFN.value,
        SlotKind.ITERATIVE_GEN.value,
    )
    promotion: dict[str, Any] = field(default_factory=dict)
    #: ``promotion`` carries league thresholds; the reserved key ``scheduler``
    #: may hold a mapping of :class:`~xmoe_rw.scheduler.SchedulerConfig` overrides.

    def __post_init__(self) -> None:
        self.validate()

    # -- integrity ---------------------------------------------------------- #
    def validate(self) -> None:
        _reject_pathlike(self.seed_id, "seed_id")
        if not str(self.seed_id).strip():
            raise SeedProfileError("seed_id must not be empty")
        _reject_pathlike(self.anchor_family, "anchor_family")
        _reject_pathlike(self.dtype, "dtype")
        _reject_pathlike(self.quantization, "quantization")
        _reject_pathlike(self.language_bias, "language_bias")
        if self.display_name:
            _reject_pathlike(self.display_name, "display_name")
        for name in ("hidden_dim", "n_layers", "ffn_dim"):
            _require_int(getattr(self, name), what=name, minimum=1)
        for name in ("n_experts", "vocab_size", "weight_bytes", "l1_slots"):
            _require_int(getattr(self, name), what=name, minimum=0)
        _require_int(self.context_len, what="context_len", minimum=1)
        for name in ("vram_bytes", "j2_resident_cap_bytes", "j3_bytes"):
            _require_int(getattr(self, name), what=name, minimum=1)
        _require_int(self.anchor_pinned_bytes, what="anchor_pinned_bytes", minimum=0)
        if self.anchor_pinned_bytes > self.vram_bytes:
            raise SeedProfileError(
                f"anchor_pinned_bytes {self.anchor_pinned_bytes} exceeds vram_bytes "
                f"{self.vram_bytes}"
            )
        if self.j2_resident_cap_bytes > self.vram_bytes:
            raise SeedProfileError(
                f"j2_resident_cap_bytes {self.j2_resident_cap_bytes} exceeds vram_bytes "
                f"{self.vram_bytes}"
            )
        kinds = tuple(str(kind).strip().lower() for kind in self.guest_kinds)
        if not kinds:
            raise SeedProfileError("guest_kinds must list at least one slot kind")
        known = {kind.value for kind in SlotKind}
        unknown = [kind for kind in kinds if kind not in known]
        if unknown:
            raise SeedProfileError(f"guest_kinds {unknown} are not valid SlotKind values")
        self.guest_kinds = kinds
        for key, value in self.promotion.items():
            if key == "scheduler":
                if not isinstance(value, Mapping):
                    raise SeedProfileError("promotion['scheduler'] must be a mapping")
                continue
            if not isinstance(value, (int, float)):
                raise SeedProfileError(f"promotion[{key!r}] must be numeric")

    # -- derived sizing ----------------------------------------------------- #
    def estimate_anchor_params(self) -> int:
        """Order-of-magnitude parameter count of the vessel itself.

        Attention is costed as four ``d x d`` matrices per layer; the MoE FFN as
        ``gate`` / ``up`` / ``down`` per expert.  ``n_experts == 0`` means a dense
        backbone, which is modelled as a single shared expert.
        """
        experts = max(1, int(self.n_experts))
        attention = int(self.n_layers) * 4 * int(self.hidden_dim) ** 2
        ffn = int(self.n_layers) * experts * 3 * int(self.ffn_dim) * int(self.hidden_dim)
        embedding = 2 * int(self.vocab_size) * int(self.hidden_dim)
        return int(attention + ffn + embedding)

    def anchor_expert_slot_dim(self) -> int:
        """The ``d_ff`` a foreign expert must be folded down to in order to fit."""
        return int(self.ffn_dim)

    def accepts_kind(self, slot_kind: Any) -> bool:
        return str(getattr(slot_kind, "value", slot_kind)).strip().lower() in set(self.guest_kinds)

    # -- control-plane wiring ----------------------------------------------- #
    def league_config(self) -> Any:
        """A :class:`~xmoe_rw.league.LeagueConfig` tuned to this vessel."""
        from .league import LeagueConfig

        kwargs: dict[str, Any] = {
            "capacity_j1": max(1, int(self.l1_slots)),
            "capacity_j3": max(4, int(self.capacity_j3_defaults())),
        }
        allowed = {name for name in LeagueConfig.__dataclass_fields__}
        for key, value in self.promotion.items():
            if key == "scheduler":
                continue
            if key not in allowed:
                raise SeedProfileError(f"promotion key {key!r} is not a LeagueConfig field")
            kwargs[key] = value
        return LeagueConfig(**kwargs)

    def capacity_j3_defaults(self) -> int:
        """Trial slots affordable out of the J3 RAM budget."""
        per_trial = max(1, self.estimate_guest_trial_bytes())
        return max(4, min(256, int(self.j3_bytes) // per_trial))

    def estimate_guest_trial_bytes(self) -> int:
        """Bytes one foreign expert costs in RAM while trialled (fp16 estimate)."""
        return max(1, 3 * int(self.ffn_dim) * int(self.hidden_dim) * 2)

    def scheduler_config(self) -> Any:
        """A :class:`~xmoe_rw.scheduler.SchedulerConfig` for this vessel's coprocessor."""
        from .scheduler import SchedulerConfig

        overrides: dict[str, Any] = dict(self.promotion.get("scheduler", {}) or {})
        kwargs: dict[str, Any] = {
            "vram_bytes": int(self.vram_bytes),
            "anchor_pinned_bytes": int(self.anchor_pinned_bytes),
            "resident_workspace_cap_bytes": int(self.j2_resident_cap_bytes),
        }
        kwargs.update(overrides)
        return SchedulerConfig(**kwargs)

    # -- (de)serialisation -------------------------------------------------- #
    def as_dict(self) -> dict[str, Any]:
        return {
            "seed_id": self.seed_id,
            "anchor_family": self.anchor_family,
            "display_name": self.display_name or self.seed_id,
            "hidden_dim": int(self.hidden_dim),
            "n_layers": int(self.n_layers),
            "n_experts": int(self.n_experts),
            "ffn_dim": int(self.ffn_dim),
            "vocab_size": int(self.vocab_size),
            "context_len": int(self.context_len),
            "dtype": self.dtype,
            "quantization": self.quantization,
            "weight_bytes": int(self.weight_bytes),
            "language_bias": self.language_bias,
            "l1_slots": int(self.l1_slots),
            "j2_resident_cap_bytes": int(self.j2_resident_cap_bytes),
            "vram_bytes": int(self.vram_bytes),
            "anchor_pinned_bytes": int(self.anchor_pinned_bytes),
            "j3_bytes": int(self.j3_bytes),
            "guest_kinds": list(self.guest_kinds),
            "promotion": dict(self.promotion),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SeedCoreProfile":
        known = set(cls.__dataclass_fields__)
        unknown = [key for key in data if key not in known]
        if unknown:
            raise SeedProfileError(f"unknown seed profile keys: {unknown}")
        return cls(
            seed_id=str(data["seed_id"]),
            anchor_family=str(data.get("anchor_family", "qwen")),
            display_name=str(data.get("display_name", "")),
            hidden_dim=int(data.get("hidden_dim", 0)),
            n_layers=int(data.get("n_layers", 0)),
            n_experts=int(data.get("n_experts", 0)),
            ffn_dim=int(data.get("ffn_dim", 0)),
            vocab_size=int(data.get("vocab_size", 0)),
            context_len=int(data.get("context_len", 8192)),
            dtype=str(data.get("dtype", "auto")),
            quantization=str(data.get("quantization", "auto")),
            weight_bytes=int(data.get("weight_bytes", 0)),
            language_bias=str(data.get("language_bias", "ja")),
            l1_slots=int(data.get("l1_slots", 4)),
            j2_resident_cap_bytes=int(data.get("j2_resident_cap_bytes", int(1.5 * _GIB))),
            vram_bytes=int(data.get("vram_bytes", 12 * _GIB)),
            anchor_pinned_bytes=int(data.get("anchor_pinned_bytes", int(9.5 * _GIB))),
            j3_bytes=int(data.get("j3_bytes", 24 * _GIB)),
            guest_kinds=_kinds_or_default(data.get("guest_kinds")),
            promotion=dict(data.get("promotion", {}) or {}),
        )


def _kinds_or_default(raw: Any) -> tuple[str, ...]:
    kinds = tuple(str(item) for item in (raw or ()))
    if kinds:
        return kinds
    return (
        SlotKind.MOE_EXPERT.value,
        SlotKind.DENSE_FFN.value,
        SlotKind.ITERATIVE_GEN.value,
    )


#: Two vessel definitions, identical in schema, wildly different in size.  The
#: 6 B one is the planned "actively trained small seed" of a later phase; both
#: run through exactly the same code path.
SEED_PROFILES: dict[str, SeedCoreProfile] = {
    "qwen_125b_anchor": SeedCoreProfile(
        seed_id="qwen_125b_anchor",
        anchor_family="qwen",
        display_name="Qwen 125B MoE anchor (Int4)",
        hidden_dim=5120,
        n_layers=48,
        n_experts=64,
        ffn_dim=1408,
        vocab_size=151936,
        context_len=131072,
        dtype="auto",
        quantization="int4",
        weight_bytes=int(70 * _GIB),
        language_bias="ja",
        l1_slots=4,
        j2_resident_cap_bytes=int(1.5 * _GIB),
        vram_bytes=12 * _GIB,
        anchor_pinned_bytes=int(9.5 * _GIB),
        j3_bytes=24 * _GIB,
        promotion={"t_j3": 1.0, "t_j2": 4.0, "t_j1": 6.0, "j1_swap_margin": 0.5},
    ),
    "active_6b_ja_cs_seed": SeedCoreProfile(
        seed_id="active_6b_ja_cs_seed",
        anchor_family="qwen",
        display_name="Active 6B Japanese seed (foreign backbone)",
        hidden_dim=3584,
        n_layers=28,
        n_experts=128,
        ffn_dim=768,
        vocab_size=151936,
        context_len=32768,
        dtype="auto",
        quantization="int8",
        weight_bytes=int(6 * _GIB),
        language_bias="ja",
        l1_slots=8,
        j2_resident_cap_bytes=int(1.0 * _GIB),
        vram_bytes=12 * _GIB,
        anchor_pinned_bytes=int(6.5 * _GIB),
        j3_bytes=48 * _GIB,
        promotion={"t_j3": 0.8, "t_j2": 3.2, "t_j1": 5.0, "j1_swap_margin": 0.25},
    ),
}


def register_seed_profile(profile: SeedCoreProfile, *, overwrite: bool = False) -> SeedCoreProfile:
    if not isinstance(profile, SeedCoreProfile):
        raise SeedProfileError(f"expected a SeedCoreProfile, got {profile!r}")
    profile.validate()
    if not overwrite and profile.seed_id in SEED_PROFILES:
        raise SeedProfileError(f"seed {profile.seed_id!r} already registered")
    SEED_PROFILES[profile.seed_id] = profile
    return profile


def get_seed_profile(seed_id: Any) -> SeedCoreProfile:
    if isinstance(seed_id, SeedCoreProfile):
        return seed_id
    key = str(seed_id)
    try:
        return SEED_PROFILES[key]
    except KeyError:
        known = ", ".join(sorted(SEED_PROFILES))
        raise SeedProfileError(f"unknown seed {key!r}; known: {known}") from None


def list_seed_profiles() -> list[dict[str, Any]]:
    return [SEED_PROFILES[key].as_dict() for key in sorted(SEED_PROFILES)]


# --------------------------------------------------------------------------- #
# the grown intelligence
# --------------------------------------------------------------------------- #
@dataclass
class IngestedModelRecord:
    """One foreign model (or fragment thereof) the seed has taken in."""

    guest_id: str
    source_family: str
    slot_kind: str
    ingested_step: int = 0
    params_estimate: int = 0
    bytes_estimate: int = 0
    fused: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        _reject_pathlike(self.guest_id, "guest_id")
        _reject_pathlike(self.source_family, "source_family")
        kind = str(self.slot_kind).strip().lower()
        known = {slot.value for slot in SlotKind}
        if kind not in known:
            raise SeedProfileError(f"slot_kind {kind!r} is not a valid SlotKind value")
        self.slot_kind = kind
        if self.notes:
            _reject_pathlike(self.notes, "notes")
        self.params_estimate = _require_int(self.params_estimate, what="params_estimate")
        self.bytes_estimate = _require_int(self.bytes_estimate, what="bytes_estimate")
        self.ingested_step = _require_int(self.ingested_step, what="ingested_step")

    def as_dict(self) -> dict[str, Any]:
        return {
            "guest_id": self.guest_id,
            "source_family": self.source_family,
            "slot_kind": self.slot_kind,
            "ingested_step": int(self.ingested_step),
            "params_estimate": int(self.params_estimate),
            "bytes_estimate": int(self.bytes_estimate),
            "fused": bool(self.fused),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "IngestedModelRecord":
        return cls(
            guest_id=str(data["guest_id"]),
            source_family=str(data.get("source_family", "unknown")),
            slot_kind=str(data.get("slot_kind", SlotKind.MOE_EXPERT.value)),
            ingested_step=int(data.get("ingested_step", 0)),
            params_estimate=int(data.get("params_estimate", 0)),
            bytes_estimate=int(data.get("bytes_estimate", 0)),
            fused=bool(data.get("fused", False)),
            notes=str(data.get("notes", "")),
        )


@dataclass
class NaturalizedSlot:
    """A guest that now speaks the anchor's own format and holds a tier seat."""

    guest_id: str
    tier: str = "J2"
    anchor_layer: int = -1
    fused: bool = True
    j1_licensed: bool = False
    battle_score: float = 0.0

    def __post_init__(self) -> None:
        _reject_pathlike(self.guest_id, "guest_id")
        tier = str(self.tier).strip().upper()
        if tier not in ("J1", "J2", "J3", "JFL"):
            raise SeedProfileError(f"tier {tier!r} must be one of J1/J2/J3/JFL")
        self.tier = tier
        if self.j1_licensed and not self.fused:
            raise SeedProfileError("a J1 licence requires an anchor-format (fused) slot")

    def as_dict(self) -> dict[str, Any]:
        return {
            "guest_id": self.guest_id,
            "tier": self.tier,
            "anchor_layer": int(self.anchor_layer),
            "fused": bool(self.fused),
            "j1_licensed": bool(self.j1_licensed),
            "battle_score": float(self.battle_score),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "NaturalizedSlot":
        return cls(
            guest_id=str(data["guest_id"]),
            tier=str(data.get("tier", "J2")),
            anchor_layer=int(data.get("anchor_layer", -1)),
            fused=bool(data.get("fused", True)),
            j1_licensed=bool(data.get("j1_licensed", False)),
            battle_score=float(data.get("battle_score", 0.0)),
        )


@dataclass
class IfLoraRef:
    """Pointer to the *single* bidirectional IF-LoRA file (never a sidecar set)."""

    ref: str = ""
    digest: str = ""
    params_estimate: int = 0
    meta: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.ref:
            _reject_pathlike(self.ref, "if_lora.ref")
        if self.digest and not _HEX.match(str(self.digest)):
            raise SeedProfileError(
                f"if_lora.digest must be a hex digest, got {self.digest!r}"
            )
        self.params_estimate = _require_int(self.params_estimate, what="if_lora.params_estimate")
        self.meta = {str(k): str(v) for k, v in (self.meta or {}).items()}
        for key, value in self.meta.items():
            _reject_pathlike(value, f"if_lora.meta[{key!r}]")


# --------------------------------------------------------------------------- #
# personal evolution state
# --------------------------------------------------------------------------- #
class PersonalEvolutionState:
    """Everything a seed has learned, independent of which seed it is.

    Keep exactly one :class:`IfLoraRef` per state: the interface contract is a
    single ``.safetensors`` file, so a state that points at two of them is a bug,
    not a feature.
    """

    schema_version = 1

    def __init__(
        self,
        seed_id: str = "qwen_125b_anchor",
        *,
        evolution_step: int = 0,
        if_lora: IfLoraRef | None = None,
    ) -> None:
        self.seed_id = _reject_pathlike(seed_id, "seed_id")
        self.evolution_step = _require_int(evolution_step, what="evolution_step")
        self.if_lora: IfLoraRef = if_lora or IfLoraRef()
        self.ingested: list[IngestedModelRecord] = []
        self.slots: list[NaturalizedSlot] = []
        self._slot_hits: dict[str, float] = defaultdict(float)
        self._layer_hits: dict[int, float] = defaultdict(float)
        self._firing_samples = 0

    # -- ledger ------------------------------------------------------------- #
    def record_ingestion(
        self,
        guest_id: str,
        source_family: str,
        slot_kind: str,
        *,
        params_estimate: int = 0,
        bytes_estimate: int = 0,
        fused: bool = False,
        notes: str = "",
    ) -> IngestedModelRecord:
        record = IngestedModelRecord(
            guest_id=guest_id,
            source_family=source_family,
            slot_kind=slot_kind,
            ingested_step=self.evolution_step,
            params_estimate=params_estimate,
            bytes_estimate=bytes_estimate,
            fused=fused,
            notes=notes,
        )
        existing = self.find_ingested(guest_id)
        if existing is None:
            self.ingested.append(record)
        else:
            existing.params_estimate = record.params_estimate
            existing.bytes_estimate = record.bytes_estimate
            existing.fused = existing.fused or record.fused
            existing.notes = record.notes or existing.notes
            existing.source_family = record.source_family
            existing.slot_kind = record.slot_kind
        return record

    def find_ingested(self, guest_id: str) -> IngestedModelRecord | None:
        for record in self.ingested:
            if record.guest_id == str(guest_id):
                return record
        return None

    def record_naturalization(
        self,
        guest_id: str,
        *,
        tier: str = "J2",
        anchor_layer: int = -1,
        fused: bool = True,
        j1_licensed: bool = False,
        battle_score: float = 0.0,
    ) -> NaturalizedSlot:
        slot = NaturalizedSlot(
            guest_id=guest_id,
            tier=tier,
            anchor_layer=anchor_layer,
            fused=fused,
            j1_licensed=j1_licensed,
            battle_score=battle_score,
        )
        for index, current in enumerate(self.slots):
            if current.guest_id == guest_id:
                self.slots[index] = slot
                break
        else:
            self.slots.append(slot)
        record = self.find_ingested(guest_id)
        if record is not None and fused:
            record.fused = True
        return slot

    def set_if_lora(
        self,
        ref: str,
        *,
        digest: str = "",
        params_estimate: int = 0,
        meta: Mapping[str, str] | None = None,
    ) -> IfLoraRef:
        self.if_lora = IfLoraRef(
            ref=str(ref), digest=str(digest), params_estimate=params_estimate, meta=dict(meta or {})
        )
        return self.if_lora

    def advance(self, steps: int = 1) -> int:
        self.evolution_step += _require_int(steps, what="steps", minimum=1)
        return self.evolution_step

    # -- firing locality ---------------------------------------------------- #
    def record_anchor_firing(self, events: Iterable[Any]) -> int:
        """Log one anchor routing trace; drives the locality metrics."""
        accepted = 0
        for raw in events:
            event = raw if isinstance(raw, AnchorFireEvent) else _coerce_event(raw)
            if event is None:
                continue
            key = event.key
            weight = max(0.0, float(event.router_weight))
            if weight <= 0.0:
                continue
            self._slot_hits[key] += weight
            self._layer_hits[int(event.layer)] += weight
            accepted += 1
        if accepted:
            self._firing_samples += 1
        return accepted

    def hit_locality_metrics(self, *, top_k: int = 5) -> dict[str, Any]:
        """How sharply the anchor's firing concentrates on naturalised slots.

        A sharp (low-entropy) distribution means the associative graph really is
        a lookup, not noise: the anchor reliably asks for the same few guests.
        """
        counts = {key: float(value) for key, value in self._slot_hits.items() if value > 0}
        total = sum(counts.values())
        empty = {
            "samples": 0,
            "distinct_slots": 0,
            "entropy": 0.0,
            "normalized_entropy": 0.0,
            "top1_share": 0.0,
            "topk_share": 0.0,
            "top_k": max(1, int(top_k)),
            "gini": 0.0,
            "dominant_slots": [],
            "dominant_layers": [],
        }
        if total <= 0:
            return empty
        probs = [value / total for value in counts.values()]
        entropy = -sum(p * math.log2(p) for p in probs if p > 0)
        spread = math.log2(len(counts)) if len(counts) > 1 else 0.0
        ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        k = max(1, int(top_k))
        return {
            "samples": int(self._firing_samples),
            "distinct_slots": len(counts),
            "entropy": entropy,
            "normalized_entropy": (entropy / spread) if spread > 0 else 1.0,
            "top1_share": ordered[0][1] / total,
            "topk_share": sum(value for _, value in ordered[:k]) / total,
            "top_k": k,
            "gini": _gini(sorted(counts.values())),
            "dominant_slots": [
                {"slot": key, "share": value / total} for key, value in ordered[:k]
            ],
            "dominant_layers": [
                {"layer": int(layer), "share": value / sum(self._layer_hits.values())}
                for layer, value in sorted(
                    self._layer_hits.items(), key=lambda item: (-item[1], item[0])
                )[:k]
                if value > 0
            ],
        }

    # -- knowledge accounting ------------------------------------------------ #
    def effective_knowledge_params(self, seed: Any = None) -> dict[str, Any]:
        """Anchor + ingested + interface parameters = the seed's real knowledge.

        Reported as estimates (the anchor count is derived from the profile shape,
        the ingested count from what was recorded at ingestion time) because the
        point is the *ratio*: how much of the running model is personally grown.
        """
        profile = get_seed_profile(seed) if seed is not None else None
        anchor = profile.estimate_anchor_params() if profile is not None else 0
        ingested = sum(record.params_estimate for record in self.ingested)
        naturalized = sum(record.params_estimate for record in self.ingested if record.fused)
        interface = int(self.if_lora.params_estimate)
        total = anchor + ingested + interface
        return {
            "anchor_params": int(anchor),
            "ingested_params": int(ingested),
            "naturalized_params": int(naturalized),
            "interface_params": int(interface),
            "total_params": int(total),
            "personal_share": ((ingested + interface) / total) if total > 0 else 0.0,
            "seed_known": profile is not None,
        }

    # -- (de)serialisation --------------------------------------------------- #
    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "seed_id": self.seed_id,
            "evolution_step": int(self.evolution_step),
            "if_lora": {
                "ref": self.if_lora.ref,
                "digest": self.if_lora.digest,
                "params_estimate": int(self.if_lora.params_estimate),
                "meta": dict(self.if_lora.meta),
            },
            "ingested": [record.as_dict() for record in self.ingested],
            "slots": [slot.as_dict() for slot in self.slots],
            "firing": {
                "samples": int(self._firing_samples),
                "slot_hits": {key: float(value) for key, value in sorted(self._slot_hits.items())},
                "layer_hits": {
                    str(layer): float(value) for layer, value in sorted(self._layer_hits.items())
                },
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PersonalEvolutionState":
        version = int(data.get("schema_version", cls.schema_version))
        if version > cls.schema_version:
            raise SeedProfileError(
                f"evolution state schema {version} is newer than {cls.schema_version}"
            )
        lora = data.get("if_lora") or {}
        state = cls(
            str(data.get("seed_id", "qwen_125b_anchor")),
            evolution_step=int(data.get("evolution_step", 0)),
            if_lora=IfLoraRef(
                ref=str(lora.get("ref", "")),
                digest=str(lora.get("digest", "")),
                params_estimate=int(lora.get("params_estimate", 0)),
                meta=dict(lora.get("meta", {}) or {}),
            ),
        )
        state.ingested = [IngestedModelRecord.from_dict(row) for row in data.get("ingested", [])]
        state.slots = [NaturalizedSlot.from_dict(row) for row in data.get("slots", [])]
        firing = data.get("firing") or {}
        state._firing_samples = int(firing.get("samples", 0))
        for key, value in (firing.get("slot_hits") or {}).items():
            state._slot_hits[str(key)] = float(value)
        for key, value in (firing.get("layer_hits") or {}).items():
            state._layer_hits[int(key)] = float(value)
        return state

    def save(self, path: Any) -> int:
        text = json.dumps(self.as_dict(), ensure_ascii=True, sort_keys=True, indent=2) + "\n"
        with open(str(path), "w", encoding="utf-8") as handle:
            handle.write(text)
        return len(text)

    @classmethod
    def load(cls, path: Any) -> "PersonalEvolutionState":
        with open(str(path), "r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def __len__(self) -> int:
        return len(self.ingested)

    def __repr__(self) -> str:
        return (
            f"PersonalEvolutionState(seed_id={self.seed_id!r}, step={self.evolution_step}, "
            f"ingested={len(self.ingested)}, slots={len(self.slots)}, "
            f"if_lora={self.if_lora.ref!r})"
        )


def _coerce_event(raw: Any) -> AnchorFireEvent | None:
    if isinstance(raw, Mapping):
        return AnchorFireEvent(
            layer=int(raw.get("layer", 0)),
            expert_id=int(raw.get("expert_id", -1)),
            router_weight=float(raw.get("router_weight", 1.0)),
        )
    if isinstance(raw, (tuple, list)) and len(raw) >= 2:
        weight = float(raw[2]) if len(raw) >= 3 else 1.0
        return AnchorFireEvent(layer=int(raw[0]), expert_id=int(raw[1]), router_weight=weight)
    return None


def _gini(values: list[float]) -> float:
    """Gini coefficient of a sorted-ascending hit distribution (0 = even)."""
    n = len(values)
    if n == 0:
        return 0.0
    total = float(sum(values))
    if total <= 0:
        return 0.0
    weighted = sum(index * value for index, value in enumerate(values, start=1))
    return (2.0 * weighted) / (n * total) - (n + 1.0) / n
