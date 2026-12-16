"""The model-learning pool an L2 fork is grown in, kept apart from the cache.

The idea is deliberately asymmetric.  When an expert fires on the 5070 during a
prefill pass it gets **forked**: the parent (``origin_key``) carries on with its
own life -- with ``l1_promoted=True`` it has already been handed back to the
2080 Ti and rides the ordinary L1/L2 swap cycle -- while the child moves out of
the inference cache entirely and lands here, in a small persistent pool of RW
slots that only the trainer ever touches.

Two consequences the rest of the engine depends on:

* the pool never evicts, promotes or resurrects a *host* expert.  It only ever
  writes about children, so ``l1_promoted=True`` cannot disturb the L1/L2 cycle
  the vessel decodes with;
* growth is scored, not assumed.  A child walks ``forked -> maturing ->
  gated_active`` and is only called CLIP-graduated once an *objective* gate
  cleared; immature or long-unused forks are pruned first and a gated one is
  only ever evicted when the pool holds nothing else.

One fork is stored as three pieces, all written temp -> ``os.replace``:

* ``pool_manifest.json``  -- the ledger: metadata only, no numbers;
* ``fork_keys.safetensors`` -- one unit-norm search key per fork, so ``nearest``
  answers without touching a single weight byte;
* ``fork_<id>.safetensors`` -- that fork's weight delta, read only when the fork
  is actually activated or warm-branching from it.

Both tracks share one ledger: ``modality_gen`` (the drawing side) and
``linguistic_rw`` (the read-back side) are the same lifecycle and the same
capacity, because "a mature fork" must mean the same thing to both.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .cold_clone_rw import ColdSlot, sequence_embedding

POOL_FORMAT = "xmoe.l2_fork_pool.1"
POOL_MANIFEST_FILENAME = "pool_manifest.json"
POOL_KEY_FILENAME = "fork_keys.safetensors"
_META_KEY = "xmoe_rw.l2_fork_pool"

#: what a fork is being grown *for*; one ledger, two purposes
TRACK_MODALITY_GEN = "modality_gen"
TRACK_LINGUISTIC_RW = "linguistic_rw"
TRACKS: tuple[str, ...] = (TRACK_MODALITY_GEN, TRACK_LINGUISTIC_RW)

STATE_FORKED = "forked"
STATE_MATURING = "maturing"
STATE_GATED_ACTIVE = "gated_active"
STATE_ARCHIVED = "archived"
STATE_PRUNED = "pruned"
STATES: tuple[str, ...] = (
    STATE_FORKED,
    STATE_MATURING,
    STATE_GATED_ACTIVE,
    STATE_ARCHIVED,
    STATE_PRUNED,
)

#: states that still hold a pool slot
LIVE_STATES: tuple[str, ...] = (STATE_FORKED, STATE_MATURING, STATE_GATED_ACTIVE)
#: a fork that has passed the objective gate and may draw without a teacher
ACTIVE_STATES: tuple[str, ...] = (STATE_GATED_ACTIVE,)

#: eviction preference: a lower rank dies first, and a gated fork is last
_EVICT_RANK: dict[str, int] = {
    STATE_FORKED: 0,
    STATE_MATURING: 1,
    STATE_ARCHIVED: 2,
    STATE_GATED_ACTIVE: 3,
}

#: a lifecycle is a road, not a suggestion box: these are the legal moves
_TRANSITIONS: dict[str, tuple[str, ...]] = {
    STATE_FORKED: (STATE_MATURING, STATE_ARCHIVED, STATE_PRUNED),
    STATE_MATURING: (STATE_GATED_ACTIVE, STATE_FORKED, STATE_ARCHIVED, STATE_PRUNED),
    STATE_GATED_ACTIVE: (STATE_MATURING, STATE_ARCHIVED, STATE_PRUNED),
    STATE_ARCHIVED: (STATE_MATURING, STATE_GATED_ACTIVE, STATE_PRUNED),
    STATE_PRUNED: (),
}

#: where a fork was grown from.  ``warm_l2_l1`` names a host that *actually
#: fired* on the 5070 during prefill and rode back to the 2080 Ti; the older
#: cold-slot ledger stays under ``cold_legacy`` so an existing caller keeps the
#: answer it always got.
FORK_POLICY_WARM_L2_L1 = "warm_l2_l1"
FORK_POLICY_COLD_LEGACY = "cold_legacy"
FORK_POLICIES: tuple[str, ...] = (FORK_POLICY_WARM_L2_L1, FORK_POLICY_COLD_LEGACY)

#: the tier the host expert held when it fired.  ``L2-L1`` is the promotion
#: band: an expert that left the 5070 for the 2080 Ti in this very window.
TIER_L1 = "L1"
TIER_L2 = "L2"
TIER_L2_L1 = "L2-L1"
TIER_UNKNOWN = "unknown"
ORIGIN_TIERS: tuple[str, ...] = (TIER_L1, TIER_L2, TIER_L2_L1, TIER_UNKNOWN)
#: which tier a tie is broken in favour of, and which tiers count as fired
_TIER_RANK: dict[str, int] = {TIER_L2: 0, TIER_L2_L1: 1, TIER_L1: 2, TIER_UNKNOWN: 3}
FIRED_TIERS: tuple[str, ...] = (TIER_L2, TIER_L2_L1, TIER_L1)

#: the most warm hosts one turn may fork from
WARM_FORK_TOP_K = 4

DEFAULT_MAX_SLOTS = 16
#: how many pruned forks stay in the manifest for forensics
PRUNED_HISTORY = 32
#: per-fork lifecycle entries kept for forensics
STATE_HISTORY = 12


class L2ForkPoolError(RuntimeError):
    """Raised for an unusable fork record, ledger file, or lifecycle move."""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def normalize_track(value: Any) -> str:
    track = str(value or "").strip()
    if track not in TRACKS:
        raise L2ForkPoolError(f"unknown fork track {str(value)!r}; expected one of " + ", ".join(TRACKS))
    return track


def normalize_state(value: Any) -> str:
    state = str(value or "").strip()
    if state not in STATES:
        raise L2ForkPoolError(f"unknown fork state {str(value)!r}; expected one of " + ", ".join(STATES))
    return state


def normalize_fork_policy(value: Any) -> str:
    """The fork-source policy: an empty value is the legacy ledger."""
    policy = str(value or "").strip().lower()
    if not policy:
        return FORK_POLICY_COLD_LEGACY
    if policy not in FORK_POLICIES:
        raise L2ForkPoolError(
            f"unknown fork policy {str(value)!r}; expected one of " + ", ".join(FORK_POLICIES)
        )
    return policy


def normalize_origin_tier(value: Any) -> str:
    """Which tier a host held; anything unreadable is ``unknown``, never a guess."""
    tier = str(value or "").strip().lower().replace("_", "-").replace("/", "-")
    if tier in ("", "none", "unknown"):
        return TIER_UNKNOWN
    if tier in ("l2-1", "l2-2", "l2-1-promoted", "promoted", "l2-to-l1"):
        return TIER_L2_L1
    if tier == "l2-l1":
        return TIER_L2_L1
    if tier == "l1":
        return TIER_L1
    if tier == "l2":
        return TIER_L2
    return TIER_UNKNOWN


def canonical_origin(raw: Any) -> tuple[str, dict[str, int] | None]:
    """A host expert's name, canonical when it is slot-shaped.

    ``"L12/E88"``, ``(12, 88)`` and ``{"layer": 12, "expert_id": 88}`` all name
    the same host, so children of one host must group under one key.  A name
    that is *not* slot-shaped (a linguistic region tag) is kept verbatim rather
    than guessed at.
    """
    if raw is None or isinstance(raw, str) and not raw.strip():
        raise L2ForkPoolError("a fork needs the host expert it came from")
    try:
        slot = ColdSlot.from_any(raw)
        return slot.key, slot.as_dict()
    except Exception:
        return str(raw).strip(), None


def unit_norm_key(value: Any, *, name: str = "fork key") -> torch.Tensor:
    """One float32 unit-norm vector, whatever shape the caller carried."""
    if isinstance(value, torch.Tensor):
        if not bool(torch.isfinite(value).all()):
            raise L2ForkPoolError(f"{name} holds a non-finite value")
        flat = value.detach().to(torch.float32).reshape(-1).contiguous()
    elif isinstance(value, (str, bytes, bytearray)):
        raise L2ForkPoolError(f"{name} must be a tensor or a number sequence, got {value!r}")
    elif isinstance(value, (Sequence, list, tuple)):
        flat = torch.tensor([float(row) for row in value], dtype=torch.float32)
    else:
        raise L2ForkPoolError(f"{name} must be a tensor or a number sequence, got {value!r}")
    if int(flat.numel()) == 0:
        raise L2ForkPoolError(f"{name} is empty")
    norm = float(flat.norm().item())
    if norm <= 0.0:
        raise L2ForkPoolError(f"{name} has zero length, so no cosine against it exists")
    return (flat / norm).contiguous()


def key_from_tap(tap: Any) -> torch.Tensor:
    """Pooled, unit-norm search key for a raw ``[T, N]`` / ``[N]`` hidden tap."""
    return unit_norm_key(sequence_embedding(tap))


def search_key(value: Any, *, name: str = "fork key") -> torch.Tensor:
    """The one way a fork key is built -- on both sides of a lookup.

    A ``[T, N]`` prefill tap is *remembered* as its pooled ``[N]`` row, so a
    probe that hands over the raw sequence has to pool the same way.  Doing it
    on only one side is not a wrong answer, it is no answer: the widths differ
    and :meth:`L2ForkPool.nearest` skips every row, so a graduated fork looks
    unknown and the CLIP the pool already made optional gets loaded again.
    """
    if isinstance(value, torch.Tensor) and int(value.ndim) >= 2:
        try:
            return key_from_tap(value)
        except Exception as exc:  # a bad tap is a bad key, not a new exception type
            raise L2ForkPoolError(f"{name} is not a usable sequence tap: {exc}") from exc
    return unit_norm_key(value, name=name)


def _atomic_write_bytes(target: Path, payload: bytes) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".{target.stem}.{os.getpid()}.tmp"
    try:
        staging.write_bytes(payload)
        os.replace(str(staging), str(target))
    finally:
        if staging.exists():
            staging.unlink(missing_ok=True)
    return target


# --------------------------------------------------------------------------- #
# warm experts: the hosts that actually fired
# --------------------------------------------------------------------------- #
@dataclass
class WarmExpert:
    """One host expert that fired, with the numbers that prove it fired.

    ``weight`` is a borrowed reference.  Only reads happen against it -- shape,
    statistics and a content fingerprint -- and no code in this module ever
    writes into it, attaches a gradient to it, or binds a trainable parameter
    to it, so a fork grown from a warm host cannot dent the weights the vessel
    is decoding with.  The child owns a delta file of its own.
    """

    slot: ColdSlot
    tier: str = TIER_UNKNOWN
    fire_count: int = 0
    router_weight: float = 0.0
    score: float = 0.0
    weight: Any = None

    @property
    def key(self) -> str:
        """``"L12/E88"`` -- the name the router and the ledger already use."""
        return self.slot.key

    @property
    def fingerprint(self) -> str:
        """sha256 over the origin weight bytes, or "" when no tensor came with it.

        Asked for, not carried: hashing a multi-megabyte expert on every row
        would tax a turn that never looks at it.
        """
        if self.weight is None:
            return ""
        try:
            flat = self.weight.detach().to("cpu", torch.float32).contiguous()
        except Exception:
            return ""
        return hashlib.sha256(bytes(flat.numpy().tobytes())).hexdigest()

    def weight_stats(self) -> dict[str, Any]:
        """Read-only shape / RMS of the referenced weight (empty when absent)."""
        if self.weight is None:
            return {}
        try:
            flat = self.weight.detach().to("cpu", torch.float32).reshape(-1)
            return {
                "shape": [int(n) for n in self.weight.shape],
                "rms": float(flat.pow(2).mean().sqrt().item()) if int(flat.numel()) else 0.0,
                "min": float(flat.min().item()) if int(flat.numel()) else 0.0,
                "max": float(flat.max().item()) if int(flat.numel()) else 0.0,
            }
        except Exception:
            return {}

    def as_dict(self, *, with_fingerprint: bool = False) -> dict[str, Any]:
        row: dict[str, Any] = {
            "slot": self.slot.as_dict(),
            "key": self.key,
            "tier": normalize_origin_tier(self.tier),
            "fire_count": int(self.fire_count),
            "router_weight": float(self.router_weight),
            "score": float(self.score),
        }
        if with_fingerprint:
            row["fingerprint"] = self.fingerprint
            row["weight_stats"] = self.weight_stats()
        return row


def warm_experts_from_rows(rows: Iterable[Any] | None) -> list[WarmExpert]:
    """Read a ``warm_experts`` / ``fired_experts`` list into :class:`WarmExpert`.

    One row may be a :class:`WarmExpert`, a mapping with ``layer`` + ``expert``
    (or ``expert_id``) and optional ``tier`` / ``fire_count` /
    ``router_weight`` / ``score`` / ``weight``, a slot name such as
    ``"L0/E18"`` carried as the row itself or under ``origin_key`` / ``slot`` /
    ``key``, or a bare ``(layer, expert)`` pair.  A row that names no slot is
    dropped rather than guessed at: a fork whose parent is invented cannot be
    audited afterwards.
    """
    out: list[WarmExpert] = []
    seen: set[str] = set()
    for raw in rows or ():
        if isinstance(raw, WarmExpert):
            expert = WarmExpert(
                slot=raw.slot,
                tier=normalize_origin_tier(raw.tier),
                fire_count=int(raw.fire_count or 0),
                router_weight=float(raw.router_weight or 0.0),
                score=float(raw.score or 0.0),
                weight=raw.weight,
            )
        else:
            payload: Any = raw
            if isinstance(payload, str):
                payload = {"origin_key": payload}
            elif isinstance(payload, (tuple, list)) and len(payload) == 2:
                payload = {"layer": payload[0], "expert": payload[1]}
            if not isinstance(payload, Mapping):
                continue
            try:
                slot = ColdSlot.from_any(payload)
            except Exception:
                slot = None
            if slot is None:
                for field_name in ("origin_key", "slot", "key"):
                    named = payload.get(field_name)
                    if named is None or not str(named).strip():
                        continue
                    try:
                        slot = ColdSlot.from_any(named)
                    except Exception:
                        slot = None
                        continue
                    break
            if slot is None:
                continue
            expert = WarmExpert(
                slot=slot,
                tier=normalize_origin_tier(payload.get("tier")),
                fire_count=int(payload.get("fire_count", payload.get("count", 0)) or 0),
                router_weight=float(
                    payload.get("router_weight", payload.get("router", 0.0)) or 0.0
                ),
                score=float(payload.get("score", 0.0) or 0.0),
                weight=payload.get("weight"),
            )
        if expert.key in seen:
            continue
        seen.add(expert.key)
        out.append(expert)
    return out


def rank_warm_experts(
    rows: Iterable[Any] | None,
    *,
    top_k: int = WARM_FORK_TOP_K,
) -> list[WarmExpert]:
    """The hosts a fork should be grown from, best first.

    Only a host that actually fired counts (``fire_count > 0``) and only on a
    tier the vessel can hand back -- ``L2``, the ``L2-L1`` promotion band, or
    ``L1``.  A cold never-fired slot is excluded on purpose: it carries no
    evidence about this turn.  The order is fire frequency, then router weight,
    then score; the tier the promotion path prefers breaks the first tie and
    the slot key breaks the last one, so two runs of one log agree.
    """
    experts = [
        replace(
            row,
            tier=normalize_origin_tier(row.tier),
        )
        for row in warm_experts_from_rows(rows)
    ]
    fired = [
        row
        for row in experts
        if int(row.fire_count) > 0 and normalize_origin_tier(row.tier) in FIRED_TIERS
    ]
    fired.sort(
        key=lambda row: (
            -int(row.fire_count),
            -float(row.router_weight),
            -float(row.score),
            _TIER_RANK.get(normalize_origin_tier(row.tier), 3),
            row.key,
        )
    )
    limit = int(top_k) if int(top_k) > 0 else int(WARM_FORK_TOP_K)
    return fired[:limit]


# --------------------------------------------------------------------------- #
# one fork
# --------------------------------------------------------------------------- #
@dataclass
class ForkRecord:
    """One child slot: who it came from, how good it has proven, and where its weights are."""

    fork_id: str
    origin_key: str
    track: str
    state: str = STATE_FORKED
    prefill_weight: float = 0.0
    l1_promoted: bool = True
    origin_slot: dict[str, int] | None = None
    seed_key: str = ""
    nearest_fork_id: str = ""
    created_turn: int = 0
    last_used_turn: int = 0
    score: float = 0.0
    score_pooled: float = 0.0
    steps: int = 0
    gate_note: str = ""
    #: ``warm_l2_l1`` when a fired host was the parent, ``cold_legacy`` otherwise
    fork_policy: str = FORK_POLICY_COLD_LEGACY
    origin_tier: str = TIER_UNKNOWN
    fire_count: int = 0
    router_weight: float = 0.0
    weights: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def occupies_slot(self) -> bool:
        return self.state in LIVE_STATES

    @property
    def has_weights(self) -> bool:
        return bool(self.weights.get("file"))

    def as_dict(self) -> dict[str, Any]:
        return {
            "fork_id": self.fork_id,
            "origin_key": self.origin_key,
            "origin_slot": dict(self.origin_slot) if self.origin_slot else None,
            "track": self.track,
            "state": self.state,
            "prefill_weight": float(self.prefill_weight),
            "l1_promoted": bool(self.l1_promoted),
            "seed_key": str(self.seed_key),
            "nearest_fork_id": str(self.nearest_fork_id),
            "created_turn": int(self.created_turn),
            "last_used_turn": int(self.last_used_turn),
            "score": float(self.score),
            "score_pooled": float(self.score_pooled),
            "steps": int(self.steps),
            "gate_note": str(self.gate_note),
            "fork_policy": normalize_fork_policy(self.fork_policy),
            "origin_tier": normalize_origin_tier(self.origin_tier),
            "fire_count": int(self.fire_count),
            "router_weight": float(self.router_weight),
            "weights": dict(self.weights),
            "history": [dict(row) for row in self.history],
            "meta": dict(self.meta),
        }

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "ForkRecord":
        fork_id = str(row.get("fork_id") or "").strip()
        if not fork_id:
            raise L2ForkPoolError(f"a fork ledger row has no fork_id: {row!r}")
        return cls(
            fork_id=fork_id,
            origin_key=str(row.get("origin_key") or ""),
            track=normalize_track(row.get("track")),
            state=normalize_state(row.get("state", STATE_FORKED)),
            prefill_weight=float(row.get("prefill_weight", 0.0) or 0.0),
            l1_promoted=bool(row.get("l1_promoted", True)),
            origin_slot=(
                {str(k): int(v) for k, v in row["origin_slot"].items()}
                if isinstance(row.get("origin_slot"), Mapping)
                else None
            ),
            seed_key=str(row.get("seed_key") or ""),
            nearest_fork_id=str(row.get("nearest_fork_id") or ""),
            created_turn=int(row.get("created_turn", 0) or 0),
            last_used_turn=int(row.get("last_used_turn", 0) or 0),
            score=float(row.get("score", 0.0) or 0.0),
            score_pooled=float(row.get("score_pooled", 0.0) or 0.0),
            steps=int(row.get("steps", 0) or 0),
            gate_note=str(row.get("gate_note") or ""),
            fork_policy=normalize_fork_policy(row.get("fork_policy")),
            origin_tier=normalize_origin_tier(row.get("origin_tier")),
            fire_count=int(row.get("fire_count", 0) or 0),
            router_weight=float(row.get("router_weight", 0.0) or 0.0),
            weights=dict(row.get("weights") or {}),
            history=[dict(entry) for entry in (row.get("history") or [])],
            meta=dict(row.get("meta") or {}),
        )


# --------------------------------------------------------------------------- #
# the pool
# --------------------------------------------------------------------------- #
class L2ForkPool:
    """Persistent, capacity-bounded ledger of learning forks (never of hosts)."""

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        max_slots: int = DEFAULT_MAX_SLOTS,
        key_dim: int | None = None,
    ) -> None:
        if int(max_slots) <= 0:
            raise L2ForkPoolError(f"max_slots must be positive, got {max_slots!r}")
        where = Path(str(path)) if path is not None else None
        self.dir = where.parent if where is not None and where.suffix == ".json" else (where or None)
        self.manifest_path = (
            (self.dir / POOL_MANIFEST_FILENAME) if self.dir is not None else None
        )
        if where is not None and where.suffix == ".json":
            self.manifest_path = where
        self.max_slots = int(max_slots)
        self.key_dim = int(key_dim) if key_dim else None
        self._records: dict[str, ForkRecord] = {}
        self._keys: dict[str, torch.Tensor] = {}
        self._pruned: list[dict[str, Any]] = []
        self._seq = 0
        self._turn = 0
        self._evictions = 0
        self._reuses = 0
        self._lock = threading.RLock()

    # ---------------------------------------------------------------- counters
    @property
    def turn(self) -> int:
        return int(self._turn)

    def bump_turn(self, *, step: int = 1) -> int:
        """One more completed drawing turn, the clock long-unused forks age by."""
        with self._lock:
            self._turn += max(1, int(step))
            return int(self._turn)

    def __len__(self) -> int:
        return sum(1 for row in self._records.values() if row.occupies_slot)

    @property
    def evictions(self) -> int:
        return int(self._evictions)

    @property
    def reuses(self) -> int:
        """How many re-asks for the same host found a child already waiting."""
        return int(self._reuses)

    # -------------------------------------------------------------------- fork
    def fork_from_l2(
        self,
        origin_key: Any,
        *,
        prefill_weight: Any = 0.0,
        l1_promoted: bool = True,
        track: Any = TRACK_MODALITY_GEN,
        seed_key: Any = None,
        nearest_fork_id: Any = None,
        fork_policy: Any = None,
        origin_tier: Any = None,
        fire_count: Any = 0,
        router_weight: Any = 0.0,
        reuse_unstarted: bool = False,
    ) -> ForkRecord:
        """Register a child of host ``origin_key`` as a learning fork.

        ``l1_promoted`` is recorded and believed: it says the *parent* has gone
        back to the 2080 Ti.  Nothing in this class reads or writes a host slot,
        so promoting the parent and maturing the child cannot interfere.

        ``reuse_unstarted=True`` makes the same request idempotent while the
        child it books has still earned nothing: the second ask renews that
        standing child instead of issuing a fresh id.  Callers that genuinely
        want one child per turn (a drawing session books a fork per scene)
        leave it false and keep one id per call, whatever the host.
        """
        key, slot = canonical_origin(origin_key)
        which = normalize_track(track)
        with self._lock:
            standing = self._unstarted_child(key, which) if reuse_unstarted else None
            if standing is not None:
                standing.prefill_weight = float(prefill_weight or standing.prefill_weight)
                standing.l1_promoted = bool(l1_promoted)
                if seed_key:
                    standing.seed_key = str(seed_key)
                if nearest_fork_id:
                    standing.nearest_fork_id = str(nearest_fork_id)
                if fork_policy is not None and str(fork_policy).strip():
                    standing.fork_policy = normalize_fork_policy(fork_policy)
                if origin_tier is not None and str(origin_tier).strip():
                    standing.origin_tier = normalize_origin_tier(origin_tier)
                standing.fire_count = int(fire_count or standing.fire_count)
                standing.router_weight = float(router_weight or standing.router_weight)
                standing.last_used_turn = int(self._turn)
                self._reuses += 1
                return standing
            self._seq += 1
            fork_id = f"F{self._seq:05d}"
            while fork_id in self._records:
                self._seq += 1
                fork_id = f"F{self._seq:05d}"
            record = ForkRecord(
                fork_id=fork_id,
                origin_key=key,
                origin_slot=slot,
                track=which,
                state=STATE_FORKED,
                prefill_weight=float(prefill_weight or 0.0),
                l1_promoted=bool(l1_promoted),
                seed_key=str(seed_key or ""),
                nearest_fork_id=str(nearest_fork_id or ""),
                created_turn=int(self._turn),
                last_used_turn=int(self._turn),
                fork_policy=normalize_fork_policy(fork_policy),
                origin_tier=normalize_origin_tier(origin_tier),
                fire_count=int(fire_count or 0),
                router_weight=float(router_weight or 0.0),
            )
            record.history.append(
                {"state": STATE_FORKED, "turn": int(self._turn), "why": "forked from " + key}
            )
            self._records[fork_id] = record
            self._enforce_capacity()
            return record

    def _unstarted_child(self, key: str, which: str) -> ForkRecord | None:
        """The standing child of ``key`` on track ``which`` that has earned nothing.

        The vessel repeats its cold list, so the chapter cycle asks for the same
        eight hosts every turn.  A twin booked for the second ask has no weights,
        no score and no steps of its own, yet it holds a pool slot and evicts its
        siblings: the 07:20 run bred 37 records out of 11 hosts and evicted 21.
        A record is only reusable while it is alive, unweighted, unstepped,
        unscored and carries no seed lineage.  Once a session has grown or
        claimed it, it is its own fork again.
        """
        found: ForkRecord | None = None
        for row in self._records.values():
            if row.origin_key != key or row.track != which:
                continue
            if row.state not in (STATE_FORKED, STATE_MATURING):
                continue
            if row.has_weights or int(row.steps) or float(row.score) or float(row.score_pooled):
                continue
            if str(row.seed_key or "") or str(row.nearest_fork_id or ""):
                continue
            if found is None or row.fork_id < found.fork_id:
                found = row
        return found

    # ------------------------------------------------------------------- reads
    def get(self, fork_id: Any) -> ForkRecord | None:
        return self._records.get(str(fork_id or ""))

    def list_track(
        self,
        track: Any,
        *,
        states: Iterable[Any] | None = None,
    ) -> list[ForkRecord]:
        which = normalize_track(track)
        wanted = None
        if states is not None:
            wanted = {normalize_state(row) for row in states}
        with self._lock:
            rows = [
                row
                for row in self._records.values()
                if row.track == which and (wanted is None or row.state in wanted)
            ]
        return sorted(rows, key=lambda row: (row.created_turn, row.fork_id))

    def children_of(self, origin_key: Any) -> list[ForkRecord]:
        key, _slot = canonical_origin(origin_key)
        with self._lock:
            rows = [row for row in self._records.values() if row.origin_key == key]
        return sorted(rows, key=lambda row: row.fork_id)

    def set_key(self, fork_id: Any, key: Any) -> ForkRecord:
        """Remember the unit-norm search key that identifies this fork's domain."""
        with self._lock:
            record = self._require(fork_id)
            vector = search_key(key)
            if self.key_dim and int(vector.numel()) != self.key_dim:
                raise L2ForkPoolError(
                    f"fork key is {int(vector.numel())} wide, this pool expects {self.key_dim}"
                )
            self._keys[record.fork_id] = vector
            return record

    def key_for(self, fork_id: Any) -> torch.Tensor | None:
        return self._keys.get(str(fork_id or ""))

    def nearest(
        self,
        probe: Any,
        *,
        track: Any = None,
        states: Iterable[Any] | None = None,
    ) -> tuple[float, ForkRecord | None]:
        """Closest remembered fork domain: ``(cosine, record)`` or ``(0.0, None)``."""
        which = None if track is None else normalize_track(track)
        wanted = None if states is None else {normalize_state(row) for row in states}
        vector = search_key(probe)
        with self._lock:
            best_sim, best = -2.0, None
            for fork_id, stored in self._keys.items():
                record = self._records.get(fork_id)
                if record is None:
                    continue
                if which is not None and record.track != which:
                    continue
                if wanted is not None and record.state not in wanted:
                    continue
                if int(stored.numel()) != int(vector.numel()):
                    continue
                sim = float(torch.dot(stored, vector).item())
                if sim > best_sim:
                    best_sim, best = sim, record
        if best is None:
            return 0.0, None
        return best_sim, best

    def find_active(
        self,
        probe: Any,
        *,
        track: Any = TRACK_MODALITY_GEN,
        threshold: float,
    ) -> tuple[float, ForkRecord | None]:
        """A gate-open fork similar enough to draw from without a teacher."""
        sim, record = self.nearest(probe, track=track, states=ACTIVE_STATES)
        if record is None or sim < float(threshold):
            return float(sim), None
        return float(sim), record

    # ----------------------------------------------------------------- changes
    def mark(
        self,
        fork_id: Any,
        state: Any,
        *,
        score: Any = None,
        score_pooled: Any = None,
        steps: Any = None,
        note: str = "",
        force: bool = False,
    ) -> ForkRecord:
        """Move one fork along its lifecycle, scoring it as it goes.

        A lifecycle move is checked rather than waved through: a pruned fork
        cannot come back, and re-opening a gated fork with no note is allowed
        only when the caller says why (the trainer always does).
        """
        target = normalize_state(state)
        with self._lock:
            record = self._require(fork_id)
            if target != record.state:
                if target not in _TRANSITIONS[record.state] and not force:
                    raise L2ForkPoolError(
                        f"fork {record.fork_id} cannot go {record.state} -> {target}; "
                        f"legal from {record.state}: "
                        + (", ".join(_TRANSITIONS[record.state]) or "nothing, it is terminal")
                    )
                record.state = target
                record.history.append(
                    {
                        "state": target,
                        "turn": int(self._turn),
                        "why": str(note or "marked"),
                    }
                )
                del record.history[:-STATE_HISTORY]
            if score is not None:
                record.score = float(score)
            if score_pooled is not None:
                record.score_pooled = float(score_pooled)
            if steps is not None:
                record.steps = int(steps)
            if note:
                record.gate_note = str(note)
            record.last_used_turn = int(self._turn)
            return record

    def touch(self, fork_id: Any, *, score: Any = None, steps: Any = None) -> ForkRecord:
        """Record activity without changing the lifecycle state."""
        with self._lock:
            record = self._require(fork_id)
            record.last_used_turn = int(self._turn)
            if score is not None:
                record.score = float(score)
            if steps is not None:
                record.steps = int(record.steps) + int(steps)
            return record

    def _require(self, fork_id: Any) -> ForkRecord:
        record = self._records.get(str(fork_id or ""))
        if record is None:
            known = ", ".join(sorted(self._records)) or "the pool is empty"
            raise L2ForkPoolError(f"no such fork {str(fork_id)!r}; known forks: {known}")
        return record

    # ---------------------------------------------------------------- weights
    def weights_path(self, fork_id: Any) -> Path:
        if self.dir is None:
            raise L2ForkPoolError("this pool has no state directory, so it stores no weights")
        return self.dir / f"fork_{str(fork_id)}.safetensors"

    def put_weights(self, fork_id: Any, tensors: Mapping[str, torch.Tensor]) -> ForkRecord:
        """Write one fork's weight delta (temp -> rename) and index it in the ledger."""
        with self._lock:
            record = self._require(fork_id)
            payload = {
                str(name): value.detach().to("cpu").contiguous()
                for name, value in tensors.items()
            }
            if not payload:
                raise L2ForkPoolError(f"fork {record.fork_id}: no weight tensors to store")
            target = self.weights_path(record.fork_id)
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(
                json.dumps(
                    {name: [int(v) for v in value.shape] for name, value in sorted(payload.items())},
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()[:16]
            staging = target.parent / f".{target.stem}.{os.getpid()}.tmp"
            try:
                save_file(payload, str(staging))
                os.replace(str(staging), str(target))
            finally:
                if staging.exists():
                    staging.unlink(missing_ok=True)
            record.weights = {
                "file": target.name,
                "n_tensors": len(payload),
                "bytes": int(target.stat().st_size),
                "dtype": str(next(iter(payload.values())).dtype),
                "shape_hash": digest,
                "turn": int(self._turn),
            }
            return record

    def get_weights(self, fork_id: Any) -> dict[str, torch.Tensor]:
        """A fork's weight delta, read only when this fork is really used."""
        record = self._require(fork_id)
        if not record.has_weights:
            return {}
        target = self.weights_path(record.fork_id)
        if not target.is_file():
            raise L2ForkPoolError(
                f"fork {record.fork_id} is indexed as {target.name}, but that file is gone"
            )
        with safe_open(str(target), framework="pt") as handle:
            return {name: handle.get_tensor(name) for name in sorted(handle.keys())}

    # --------------------------------------------------------------- capacity
    def _victim(self) -> ForkRecord | None:
        """The safest fork to lose: immature, then low score, then long unused."""
        live = [row for row in self._records.values() if row.occupies_slot]
        if not live:
            return None
        return min(
            live,
            key=lambda row: (
                _EVICT_RANK.get(row.state, 0),
                float(row.score),
                int(row.last_used_turn),
                row.fork_id,
            ),
        )

    def _enforce_capacity(self, *, protect_gated: bool = True) -> list[str]:
        """Trim to ``max_slots``, dropping a gated fork only if nothing else is left."""
        dropped: list[str] = []
        while len(self) > self.max_slots:
            victim = self._victim()
            if victim is None:
                break
            if (
                protect_gated
                and victim.state == STATE_GATED_ACTIVE
                and any(row.state != STATE_GATED_ACTIVE for row in self._records.values() if row.occupies_slot)
            ):
                victim = min(
                    (row for row in self._records.values() if row.occupies_slot and row.state != STATE_GATED_ACTIVE),
                    key=lambda row: (float(row.score), int(row.last_used_turn), row.fork_id),
                )
            self._drop(victim, why="over capacity")
            dropped.append(victim.fork_id)
        return dropped

    def archive(self, fork_id: Any, *, note: str = "") -> ForkRecord:
        """Park a fork out of the live set; its weights stay on disk."""
        with self._lock:
            return self.mark(fork_id, STATE_ARCHIVED, note=note or "archived")

    def prune(self, fork_id: Any, *, note: str = "") -> dict[str, Any]:
        """Delete a fork outright: weight file, key, and ledger row."""
        with self._lock:
            record = self._require(fork_id)
            return self._drop(record, why=str(note or "pruned"))

    def _drop(self, record: ForkRecord, *, why: str) -> dict[str, Any]:
        summary = record.as_dict()
        summary["state"] = STATE_PRUNED
        summary["pruned_turn"] = int(self._turn)
        summary["pruned_reason"] = str(why)
        target = None
        if record.has_weights:
            target = self.weights_path(record.fork_id)
        self._records.pop(record.fork_id, None)
        self._keys.pop(record.fork_id, None)
        if target is not None:
            try:
                target.unlink()
            except FileNotFoundError:
                pass
        self._pruned.append(summary)
        del self._pruned[:-PRUNED_HISTORY]
        self._evictions += 1
        return summary

    # ----------------------------------------------------------- persistence
    def _manifest_blob(self) -> dict[str, Any]:
        return {
            "format": POOL_FORMAT,
            "max_slots": int(self.max_slots),
            "key_dim": int(self.key_dim) if self.key_dim else 0,
            "turn": int(self._turn),
            "seq": int(self._seq),
            "evictions": int(self._evictions),
            "reuses": int(self._reuses),
            "forks": [row.as_dict() for _, row in sorted(self._records.items())],
            "pruned": [dict(row) for row in self._pruned],
        }

    def save(self, path: str | Path | None = None) -> Path | None:
        """Write ledger + key file, both temp -> ``os.replace``."""
        with self._lock:
            if path is not None:
                where = Path(str(path))
                self.dir = where.parent if where.suffix == ".json" else where
                self.manifest_path = (
                    where if where.suffix == ".json" else self.dir / POOL_MANIFEST_FILENAME
                )
            if self.manifest_path is None:
                return None
            _atomic_write_bytes(
                self.manifest_path,
                json.dumps(self._manifest_blob(), sort_keys=True, indent=1).encode("utf-8"),
            )
            if self._keys:
                payload = {
                    fork_id: self._keys[fork_id]
                    for fork_id in sorted(self._keys)
                    if fork_id in self._records
                }
                if payload:
                    target = (self.dir or Path(".")) / POOL_KEY_FILENAME
                    target.parent.mkdir(parents=True, exist_ok=True)
                    staging = target.parent / f".{target.stem}.{os.getpid()}.tmp"
                    try:
                        save_file(
                            payload,
                            str(staging),
                            metadata={
                                _META_KEY: json.dumps(
                                    {"format": POOL_FORMAT, "n_keys": len(payload)}, sort_keys=True
                                )
                            },
                        )
                        os.replace(str(staging), str(target))
                    finally:
                        if staging.exists():
                            staging.unlink(missing_ok=True)
            return self.manifest_path

    @classmethod
    def load(cls, path: str | Path, *, max_slots: int | None = None) -> "L2ForkPool":
        where = Path(str(path))
        directory = where.parent if where.suffix == ".json" else where
        manifest = where if where.suffix == ".json" else directory / POOL_MANIFEST_FILENAME
        pool = cls(directory, max_slots=int(max_slots) if max_slots else DEFAULT_MAX_SLOTS)
        if not manifest.is_file():
            return pool
        try:
            blob = json.loads(manifest.read_text(encoding="utf-8"))
        except Exception as exc:
            raise L2ForkPoolError(f"{manifest.name} is not readable JSON: {exc}") from exc
        if blob.get("format") != POOL_FORMAT:
            raise L2ForkPoolError(
                f"{manifest.name} is format {blob.get('format')!r}, this engine writes {POOL_FORMAT!r}"
            )
        if not max_slots and blob.get("max_slots"):
            pool.max_slots = int(blob["max_slots"])
        pool.key_dim = int(blob.get("key_dim") or 0) or None
        pool._turn = int(blob.get("turn", 0) or 0)
        pool._seq = int(blob.get("seq", 0) or 0)
        pool._evictions = int(blob.get("evictions", 0) or 0)
        pool._reuses = int(blob.get("reuses", 0) or 0)
        pool._pruned = [dict(row) for row in (blob.get("pruned") or [])][-PRUNED_HISTORY:]
        for row in blob.get("forks") or []:
            record = ForkRecord.from_row(row)
            pool._records[record.fork_id] = record
        keys = directory / POOL_KEY_FILENAME
        if keys.is_file():
            with safe_open(str(keys), framework="pt") as handle:
                for name in handle.keys():
                    if name in pool._records:
                        pool._keys[name] = handle.get_tensor(name).to(torch.float32).reshape(-1)
        # a ledger that outgrew its cap (someone lowered max_slots) trims itself
        pool._enforce_capacity()
        return pool

    def stats(self) -> dict[str, Any]:
        with self._lock:
            per_track: dict[str, dict[str, int]] = {
                track: {state: 0 for state in STATES} for track in TRACKS
            }
            for record in self._records.values():
                per_track.setdefault(record.track, {})[record.state] = (
                    per_track.get(record.track, {}).get(record.state, 0) + 1
                )
            return {
                "format": POOL_FORMAT,
                "dir": str(self.dir) if self.dir is not None else "",
                "turn": int(self._turn),
                "seq": int(self._seq),
                "max_slots": int(self.max_slots),
                "live": len(self),
                "ledger": len(self._records),
                "keys": len(self._keys),
                "evictions": int(self._evictions),
                "reuses": int(self._reuses),
                "tracks": per_track,
                "forks": [
                    {
                        "fork_id": row.fork_id,
                        "origin_key": row.origin_key,
                        "track": row.track,
                        "state": row.state,
                        "score": float(row.score),
                        "score_pooled": float(row.score_pooled),
                        "steps": int(row.steps),
                        "l1_promoted": bool(row.l1_promoted),
                        "has_weights": bool(row.has_weights),
                        "idle_turns": int(self._turn) - int(row.last_used_turn),
                        "seeded_from": str(row.nearest_fork_id),
                        "fork_policy": normalize_fork_policy(row.fork_policy),
                        "origin_tier": normalize_origin_tier(row.origin_tier),
                        "fire_count": int(row.fire_count),
                        "router_weight": float(row.router_weight),
                    }
                    for _, row in sorted(self._records.items())
                ],
                "pruned": [
                    {
                        "fork_id": row.get("fork_id"),
                        "origin_key": row.get("origin_key"),
                        "track": row.get("track"),
                        "reason": row.get("pruned_reason"),
                        "turn": row.get("pruned_turn"),
                        "fork_policy": normalize_fork_policy(row.get("fork_policy")),
                        "origin_tier": normalize_origin_tier(row.get("origin_tier")),
                        "fire_count": int(row.get("fire_count", 0) or 0),
                        "router_weight": float(row.get("router_weight", 0.0) or 0.0),
                    }
                    for row in self._pruned
                ],
            }


__all__ = [
    "ACTIVE_STATES",
    "DEFAULT_MAX_SLOTS",
    "FIRED_TIERS",
    "FORK_POLICIES",
    "FORK_POLICY_COLD_LEGACY",
    "FORK_POLICY_WARM_L2_L1",
    "ForkRecord",
    "L2ForkPool",
    "L2ForkPoolError",
    "LIVE_STATES",
    "POOL_FORMAT",
    "POOL_KEY_FILENAME",
    "POOL_MANIFEST_FILENAME",
    "PRUNED_HISTORY",
    "ORIGIN_TIERS",
    "STATE_ARCHIVED",
    "STATE_FORKED",
    "STATE_GATED_ACTIVE",
    "STATE_MATURING",
    "STATE_PRUNED",
    "STATES",
    "TIER_L1",
    "TIER_L2",
    "TIER_L2_L1",
    "TIER_UNKNOWN",
    "TRACKS",
    "TRACK_LINGUISTIC_RW",
    "TRACK_MODALITY_GEN",
    "WARM_FORK_TOP_K",
    "WarmExpert",
    "canonical_origin",
    "key_from_tap",
    "normalize_fork_policy",
    "normalize_origin_tier",
    "normalize_state",
    "rank_warm_experts",
    "search_key",
    "normalize_track",
    "unit_norm_key",
    "warm_experts_from_rows",
]
