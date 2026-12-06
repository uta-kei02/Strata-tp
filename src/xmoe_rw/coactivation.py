"""Firing-coupling (co-activation) trigger and associative graph.

While Qwen (J1 / L1) runs, its router emits ``[(layer, expert_id, weight), ...]``.
Those events are the *query* against an IDF-weighted sparse table W_assoc whose
rows are JFL (SSD) modules.  A guest that keeps firing next to the same Qwen
experts scores high, so it gets "pulled up" (fished up) out of the SSD warehouse.
Rewards feed back into the same table: hits strengthen the link, swings decay it.

The table is exposed as plain tensor records (:class:`TensorRecord`) so a single
``.safetensors`` file can carry the whole interface -- see
:mod:`xmoe_rw.interface_lora`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .slot_abi import SlotKind, SourceFamily


@dataclass(frozen=True)
class AnchorFireEvent:
    """One Qwen routing hit: expert ``expert_id`` of ``layer`` with ``router_weight``."""

    layer: int
    expert_id: int
    router_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.layer < 0:
            raise ValueError("layer must be non-negative")
        if self.expert_id < -1:
            raise ValueError("expert_id must be >= -1 (-1 means dense/shared slot)")

    @property
    def key(self) -> str:
        return f"L{self.layer}E{self.expert_id}"

    @staticmethod
    def key_for(layer: int, expert_id: int) -> str:
        return f"L{layer}E{expert_id}"

    def as_row(self) -> list[float]:
        return [float(self.layer), float(self.expert_id), float(self.router_weight)]


@dataclass
class GuestCandidate:
    guest_id: str
    source_family: SourceFamily
    slot_kind: SlotKind
    hint: str = ""
    tags: tuple[str, ...] = ()
    bytes_estimate: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "guest_id": self.guest_id,
            "source_family": self.source_family.value,
            "slot_kind": self.slot_kind.value,
            "hint": self.hint,
            "tags": list(self.tags),
            "bytes_estimate": self.bytes_estimate,
        }


@dataclass
class Hit:
    guest_id: str
    score: float
    evidence: tuple[tuple[str, float], ...] = ()


@dataclass
class TensorRecord:
    """Flat, dependency-free tensor description (feeds safetensors or JSON)."""

    name: str
    dtype: str
    shape: list[int]
    values: list[float] | list[int]


def _idf(n_guests: int, doc_freq: int) -> float:
    """Inverse document frequency for an anchor signature.

    An anchor expert that is associated with many guests carries little
    discriminative power, so its contribution is damped.
    """
    if n_guests <= 0:
        return 1.0
    return math.log1p(n_guests / (1.0 + doc_freq)) + 1.0


def _normalize_key(vector: Sequence[float]) -> list[float]:
    """L2-normalise a semantic key so similarity is a plain dot product."""
    values = [float(item) for item in vector]
    if not values:
        raise ValueError("a guest key vector must not be empty")
    for value in values:
        if not math.isfinite(value):
            raise ValueError("a guest key vector must be finite")
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 0.0:
        raise ValueError("a guest key vector must have non-zero length")
    return [value / norm for value in values]


class CoactivationIndex:
    """Sparse W_assoc: anchor firing signature -> guest module score."""

    def __init__(
        self,
        *,
        reinforce_lr: float = 0.30,
        miss_decay: float = 0.55,
        weight_floor: float = 1e-4,
        weight_cap: float = 8.0,
    ) -> None:
        self.reinforce_lr = float(reinforce_lr)
        self.miss_decay = float(miss_decay)
        self.weight_floor = float(weight_floor)
        self.weight_cap = float(weight_cap)
        self._guests: dict[str, GuestCandidate] = {}
        self._rows: dict[str, dict[str, float]] = defaultdict(dict)
        self._anchor_df: dict[str, int] = defaultdict(int)
        self._linked: dict[str, set[str]] = defaultdict(set)
        self._guest_strength: dict[str, float] = defaultdict(float)
        self._stats: dict[str, int] = {"queries": 0, "reinforce": 0, "miss": 0}
        self._key_vectors: dict[str, list[float]] = {}
        self._key_dim: int = 0

    def register_guest(
        self,
        guest_id: str,
        source_family: Any,
        slot_kind: Any,
        anchor_keys: Iterable[str] = (),
        *,
        hint: str = "",
        tags: Iterable[str] = (),
        bytes_estimate: int = 0,
        seed_weight: float = 0.25,
        key: Sequence[float] | None = None,
    ) -> GuestCandidate:
        guest = GuestCandidate(
            guest_id=guest_id,
            source_family=SourceFamily.parse(source_family),
            slot_kind=SlotKind.parse(slot_kind),
            hint=hint,
            tags=tuple(tags),
            bytes_estimate=int(bytes_estimate),
        )
        self._guests[guest_id] = guest
        for anchor_key in anchor_keys:
            self.link(guest_id, anchor_key, weight=seed_weight)
        if key is not None:
            self.set_guest_key(guest_id, key)
        return guest

    def link(self, guest_id: str, anchor_key: str, *, weight: float = 0.0) -> None:
        if guest_id not in self._guests:
            raise KeyError(f"guest {guest_id!r} is not registered")
        row = self._rows[guest_id]
        if anchor_key not in row:
            row[anchor_key] = max(0.0, float(weight))
            self._linked[anchor_key].add(guest_id)
            self._anchor_df[anchor_key] = len(self._linked[anchor_key])
        else:
            self._anchor_df[anchor_key] = max(1, len(self._linked[anchor_key]))

    @property
    def guest_ids(self) -> list[str]:
        return sorted(self._guests)

    def anchor_keys(self) -> list[str]:
        seen: set[str] = set()
        for row in self._rows.values():
            seen.update(row)
        return sorted(seen)

    def guest(self, guest_id: str) -> GuestCandidate:
        try:
            return self._guests[guest_id]
        except KeyError as exc:
            raise KeyError(f"guest {guest_id!r} is not registered") from exc

    def has_guest(self, guest_id: str) -> bool:
        return guest_id in self._guests

    def idf(self, anchor_key: str) -> float:
        return _idf(len(self._guests), int(self._anchor_df.get(anchor_key, 0)))

    def weights_for(self, guest_id: str) -> dict[str, float]:
        return dict(self._rows.get(guest_id, {}))

    def hit_scores(
        self,
        events: Sequence[AnchorFireEvent] | Iterable[tuple[int, int, float]],
        *,
        limit: int | None = None,
        min_score: float = 0.0,
    ) -> list[Hit]:
        """Propagate a Qwen firing trace into guest scores."""
        self._stats["queries"] += 1
        norm: list[AnchorFireEvent] = []
        for item in events:
            norm.append(item if isinstance(item, AnchorFireEvent) else AnchorFireEvent(*item))
        if not norm:
            return []
        scores: dict[str, float] = defaultdict(float)
        evidence: dict[str, dict[str, float]] = defaultdict(dict)
        for guest_id, row in self._rows.items():
            for ev in norm:
                w = row.get(ev.key)
                if w is None:
                    continue
                contrib = float(w) * float(ev.router_weight) * self.idf(ev.key)
                if contrib <= 0.0:
                    continue
                scores[guest_id] += contrib
                evidence[guest_id][ev.key] = evidence[guest_id].get(ev.key, 0.0) + contrib
        ordered = sorted(
            (h for h in scores.items() if h[1] >= min_score),
            key=lambda kv: (-kv[1], kv[0]),
        )
        if limit is not None:
            ordered = ordered[:limit]
        return [
            Hit(
                guest_id=g,
                score=float(s),
                evidence=tuple(sorted(evidence[g].items(), key=lambda kv: (-kv[1], kv[0]))),
            )
            for g, s in ordered
        ]

    def reinforce(
        self,
        fired_anchors: Sequence[AnchorFireEvent] | Iterable[tuple[int, int, float]],
        guest_id: str,
        reward: float,
    ) -> float:
        """Reinforce a hit (``reward > 0``) or decay a swing-and-miss."""
        if guest_id not in self._guests:
            raise KeyError(f"guest {guest_id!r} is not registered")
        row = self._rows[guest_id]
        keys: list[str] = []
        for item in fired_anchors:
            ev = item if isinstance(item, AnchorFireEvent) else AnchorFireEvent(*item)
            keys.append(ev.key)
        if not keys:
            return 0.0
        delta_total = 0.0
        reward = float(reward)
        if reward > 0.0:
            self._stats["reinforce"] += 1
            for key in keys:
                old = row.get(key, 0.0)
                self.link(guest_id, key)
                new = min(self.weight_cap, old + self.reinforce_lr * reward * self.idf(key))
                row[key] = new
                delta_total += new - old
        else:
            self._stats["miss"] += 1
            for key in keys:
                old = row.get(key, 0.0)
                new = max(self.weight_floor, old * self.miss_decay)
                row[key] = new
                delta_total += new - old
        self._guest_strength[guest_id] += delta_total
        return delta_total

    def guest_strength(self, guest_id: str) -> float:
        return float(self._guest_strength.get(guest_id, 0.0))

    # ------------------------------------------------- lightweight semantic keys
    #
    # W_assoc only ever knows anchor signatures it has already seen together with
    # a guest.  A brand new (+infinity) guest therefore cannot be reached until it
    # has fired.  Normalised semantic keys close that gap: an unpromoted guest can
    # be *scouted* by meaning (label / tag / embedding centroid) instead of by
    # firing history alone.  They stay inside the same single .safetensors file.

    @property
    def key_dim(self) -> int:
        return int(self._key_dim)

    @property
    def key_guests(self) -> list[str]:
        return sorted(self._key_vectors)

    def set_guest_key(self, guest_id: str, vector: Sequence[float]) -> list[float]:
        """Attach (or replace) the normalised semantic key of ``guest_id``."""
        if guest_id not in self._guests:
            raise KeyError(f"guest {guest_id!r} is not registered")
        values = _normalize_key(vector)
        if self._key_dim and len(values) != self._key_dim:
            raise ValueError(
                f"guest key dim {len(values)} does not match key dim {self._key_dim}"
            )
        self._key_dim = len(values)
        self._key_vectors[guest_id] = values
        return list(values)

    def guest_key(self, guest_id: str) -> list[float] | None:
        values = self._key_vectors.get(guest_id)
        return list(values) if values is not None else None

    def forget_guest_key(self, guest_id: str) -> bool:
        if self._key_vectors.pop(guest_id, None) is None:
            return False
        if not self._key_vectors:
            self._key_dim = 0
        return True

    def _resolve_key(self, item: Any) -> list[float]:
        if isinstance(item, str):
            values = self._key_vectors.get(item)
            if values is None:
                raise KeyError(f"guest {item!r} has no semantic key")
            return values
        return _normalize_key(item)

    def key_similarity(self, left: Any, right: Any) -> float:
        """Cosine similarity between two keys (guest ids or raw vectors)."""
        a = self._resolve_key(left)
        b = self._resolve_key(right)
        if len(a) != len(b):
            raise ValueError(f"key dims differ: {len(a)} vs {len(b)}")
        return sum(x * y for x, y in zip(a, b))

    def key_neighbors(
        self,
        query: Any,
        *,
        limit: int | None = None,
        min_score: float = -1.0,
    ) -> list[tuple[str, float]]:
        """Rank keyed guests by cosine similarity to ``query``."""
        target = self._resolve_key(query)
        if len(target) != self._key_dim:
            raise ValueError(f"query dim {len(target)} does not match key dim {self._key_dim}")
        scored = [
            (guest_id, sum(x * y for x, y in zip(target, values)))
            for guest_id, values in self._key_vectors.items()
            if not (isinstance(query, str) and guest_id == query)
        ]
        ordered = sorted(
            (item for item in scored if item[1] >= min_score),
            key=lambda item: (-item[1], item[0]),
        )
        return ordered[:limit] if limit is not None else ordered

    def export_meta(self) -> dict[str, Any]:
        return {
            "guest_ids": self.guest_ids,
            "anchor_keys": self.anchor_keys(),
            "guests": [self._guests[g].as_dict() for g in self.guest_ids],
            "key_dim": int(self._key_dim),
        }

    def to_tensor_dict(self, prefix: str = "coactivation") -> list[TensorRecord]:
        """Serialise W_assoc as sparse records plus the IDF vector."""
        guests = self.guest_ids
        anchors = self.anchor_keys()
        g_idx = {g: i for i, g in enumerate(guests)}
        a_idx = {a: i for i, a in enumerate(anchors)}
        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for g in guests:
            for a, w in sorted(self._rows.get(g, {}).items()):
                rows.append(g_idx[g])
                cols.append(a_idx[a])
                vals.append(float(w))
        records = [
            TensorRecord(f"{prefix}.rows", "i64", [len(rows)], rows),
            TensorRecord(f"{prefix}.cols", "i64", [len(cols)], cols),
            TensorRecord(f"{prefix}.values", "f32", [len(vals)], vals),
            TensorRecord(
                f"{prefix}.anchor_idf", "f32", [len(anchors)], [self.idf(a) for a in anchors]
            ),
            TensorRecord(
                f"{prefix}.guest_strength",
                "f32",
                [len(guests)],
                [self.guest_strength(g) for g in guests],
            ),
        ]
        if self._key_vectors:
            dim = self._key_dim
            flat: list[float] = []
            for guest_id in guests:
                values = self._key_vectors.get(guest_id)
                flat.extend(values if values is not None else [0.0] * dim)
            records.append(TensorRecord(f"{prefix}.key_dim", "i64", [1], [int(dim)]))
            records.append(
                TensorRecord(f"{prefix}.key_vectors", "f32", [len(guests) * dim], flat)
            )
        return records

    @classmethod
    def from_tensor_dict(
        cls,
        records: Mapping[str, Sequence[Any]],
        index_meta: Mapping[str, Any],
        *,
        prefix: str = "coactivation",
        **kw: Any,
    ) -> "CoactivationIndex":
        guests = [str(g) for g in index_meta.get("guest_ids", [])]
        index = cls(**kw)
        for spec in index_meta.get("guests", []):
            index.register_guest(
                str(spec["guest_id"]),
                spec.get("source_family", "unknown"),
                spec.get("slot_kind", "moe_expert"),
                hint=str(spec.get("hint", "")),
                tags=tuple(spec.get("tags", ())),
                bytes_estimate=int(spec.get("bytes_estimate", 0) or 0),
            )
        rows = list(records.get(f"{prefix}.rows", []))
        cols = list(records.get(f"{prefix}.cols", []))
        vals = list(records.get(f"{prefix}.values", []))
        strength = list(records.get(f"{prefix}.guest_strength", []))
        anchors = [str(a) for a in index_meta.get("anchor_keys", [])]
        for r, c, v in zip(rows, cols, vals):
            gi, ai, weight = int(r), int(c), float(v)
            if 0 <= gi < len(guests) and 0 <= ai < len(anchors):
                index.link(guests[gi], anchors[ai], weight=weight)
        for gi, s in enumerate(strength):
            if 0 <= gi < len(guests):
                index._guest_strength[guests[gi]] = float(s)
        dim_records = list(records.get(f"{prefix}.key_dim", []))
        vectors = list(records.get(f"{prefix}.key_vectors", []))
        dim = int(dim_records[0]) if dim_records else int(index_meta.get("key_dim", 0) or 0)
        if dim > 0 and vectors:
            for gi, guest_id in enumerate(guests):
                chunk = vectors[gi * dim : (gi + 1) * dim]
                if len(chunk) < dim or not any(abs(float(v)) > 0.0 for v in chunk):
                    continue
                if guest_id not in index._guests:
                    continue
                index._key_vectors[guest_id] = _normalize_key(chunk)
                index._key_dim = dim
        return index

    def stats(self) -> dict[str, Any]:
        return {
            **self._stats,
            "guests": len(self._guests),
            "anchors": len(self._anchor_df),
            "nnz": sum(len(row) for row in self._rows.values()),
        }

    def __contains__(self, guest_id: str) -> bool:
        return guest_id in self._guests


__all__ = [
    "AnchorFireEvent",
    "CoactivationIndex",
    "GuestCandidate",
    "Hit",
    "TensorRecord",
]
