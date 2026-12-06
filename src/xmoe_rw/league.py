"""Four-tier dynamic promotion controller (J1 / J2 / J3 / JFL).

J1 is the anchor stack itself (Qwen 125B resident on L1).  J2 is the RW-VRAM of
the co-processor GPU, J3 is a host-RAM trial slot, JFL is the NVMe warehouse.  A
guest module climbs purely on evidence: associative hits from Qwen firing, plus
real contribution measured after it was allowed to run.

Two safety properties are structural, not aspirational:

* licence ceiling -- cross-model guests can never enter J1, so the anchor stack
  cannot be polluted by a lucky streak from a foreign module;
* demotion afterglow (cooldown + reheat margin) -- a module that just fell cannot
  immediately bounce back, which kills tier ping-pong.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable

from .slot_abi import SlotKind, SourceFamily


class Tier(str, Enum):
    J1 = "J1"
    J2 = "J2"
    J3 = "J3"
    JFL = "JFL"

    @property
    def rank(self) -> int:
        return {"J1": 1, "J2": 2, "J3": 3, "JFL": 4}[self.value]

    def colder(self) -> "Tier":
        if self is Tier.J1:
            return Tier.J1
        return {Tier.J2: Tier.J3, Tier.J3: Tier.JFL}[self]

    def hotter(self) -> "Tier":
        if self is Tier.JFL:
            return Tier.J3
        return {Tier.J3: Tier.J2, Tier.J2: Tier.J1}[self]


class LeagueCommand(str, Enum):
    PROMOTE_JFL_TO_J3 = "PROMOTE_JFL_TO_J3"
    PROMOTE_J3_TO_J2 = "PROMOTE_J3_TO_J2"
    PROMOTE_JFL_TO_J2 = "PROMOTE_JFL_TO_J2"
    DEMOTE_TO_J3 = "DEMOTE_TO_J3"
    EVICT_TO_JFL = "EVICT_TO_JFL"
    HOLD = "HOLD"


class LicenseError(RuntimeError):
    """The requested tier exceeds the module's licence ceiling."""


@dataclass
class LeagueConfig:
    t_j3: float = 1.0
    t_j2: float = 4.0
    jump_gain: float | None = None
    decay: float = 7.0 / 8.0
    contribution_gain: float = 1.5
    assoc_gain: float = 1.0
    protect_ticks: int = 3
    cooldown_ticks: int = 4
    reheat_margin: float = 0.5
    demote_floor_ratio: float = 0.45
    capacity_j1: int = 1
    capacity_j2: int = 4
    capacity_j3: int = 16

    @property
    def jump_bar(self) -> float:
        return float(self.jump_gain) if self.jump_gain is not None else self.t_j2


@dataclass
class LeagueEntry:
    guest_id: str
    source_family: SourceFamily
    slot_kind: SlotKind
    tier: Tier = Tier.JFL
    score: float = 0.0
    ceiling: Tier = Tier.J2
    ticks_in_tier: int = 0
    age: int = 0
    last_promote: int = -10**6
    last_demote: int = -10**6
    contributions: float = 0.0
    bytes_estimate: int = 0
    history: list[str] = field(default_factory=list)

    @property
    def protected(self) -> bool:
        return self.age - self.last_promote < 0  # replaced by controller clock

    def as_dict(self) -> dict[str, Any]:
        return {
            "guest_id": self.guest_id,
            "tier": self.tier.value,
            "score": round(float(self.score), 6),
            "ceiling": self.ceiling.value,
            "source_family": self.source_family.value,
            "slot_kind": self.slot_kind.value,
            "contributions": round(float(self.contributions), 6),
            "ticks_in_tier": self.ticks_in_tier,
        }


@dataclass
class Transition:
    guest_id: str
    command: LeagueCommand
    from_tier: Tier
    to_tier: Tier
    score: float
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "guest_id": self.guest_id,
            "command": self.command.value,
            "from": self.from_tier.value,
            "to": self.to_tier.value,
            "score": round(float(self.score), 6),
            "reason": self.reason,
        }


class FireLeagueController:
    """Score-driven tier climbing with explicit league commands."""

    def __init__(
        self,
        config: LeagueConfig | None = None,
        *,
        anchor_family: Any = SourceFamily.QWEN,
    ) -> None:
        self.config = config or LeagueConfig()
        self.anchor_family = SourceFamily.parse(anchor_family)
        self._entries: dict[str, LeagueEntry] = {}
        self._clock = 0
        self._log: list[Transition] = []

    def register_anchor(self, guest_id: str = "anchor", *, score: float = 8.0) -> LeagueEntry:
        entry = self._make_entry(guest_id, self.anchor_family, SlotKind.MOE_EXPERT, score=score)
        entry.ceiling = Tier.J1
        entry.tier = Tier.J1
        entry.history.append("anchor_resident")
        return entry

    def _make_entry(
        self,
        guest_id: str,
        source_family: Any,
        slot_kind: Any,
        *,
        score: float = 0.0,
    ) -> LeagueEntry:
        family = SourceFamily.parse(source_family)
        ceiling = Tier.J1 if family is self.anchor_family else Tier.J2
        entry = LeagueEntry(
            guest_id=guest_id,
            source_family=family,
            slot_kind=SlotKind.parse(slot_kind),
            score=float(score),
            ceiling=ceiling,
        )
        self._entries[guest_id] = entry
        return entry

    def register(
        self,
        guest_id: str,
        source_family: Any,
        slot_kind: Any,
        *,
        score: float = 0.0,
        bytes_estimate: int = 0,
    ) -> LeagueEntry:
        entry = self._make_entry(guest_id, source_family, slot_kind, score=score)
        entry.bytes_estimate = int(bytes_estimate)
        entry.history.append(f"register@{entry.tier.value}")
        return entry

    def entry(self, guest_id: str) -> LeagueEntry:
        try:
            return self._entries[guest_id]
        except KeyError as exc:
            raise KeyError(f"unknown guest {guest_id!r}") from exc

    def tier_of(self, guest_id: str) -> Tier:
        return self.entry(guest_id).tier

    def score_of(self, guest_id: str) -> float:
        return float(self.entry(guest_id).score)

    def entries(self, tier: Tier | None = None) -> list[LeagueEntry]:
        out = [e for e in self._entries.values() if tier is None or e.tier is tier]
        return sorted(out, key=lambda e: (-e.score, e.guest_id))

    def observe(
        self,
        guest_id: str,
        *,
        assoc_score: float = 0.0,
        contribution: float = 0.0,
    ) -> list[Transition]:
        """Add associative hit / battle-contribution evidence and re-evaluate."""
        entry = self.entry(guest_id)
        cfg = self.config
        entry.score += cfg.assoc_gain * float(assoc_score)
        if contribution:
            entry.contributions += float(contribution)
            entry.score += cfg.contribution_gain * float(contribution)
        return self.evaluate(guest_id)

    def evaluate(self, guest_id: str) -> list[Transition]:
        entry = self.entry(guest_id)
        cfg = self.config
        out: list[Transition] = []
        if entry.tier is Tier.J1:
            return out
        reheat = self._in_cooldown(entry)
        if entry.tier is Tier.JFL:
            if entry.score >= cfg.jump_bar and entry.ceiling.rank <= Tier.J2.rank:
                if not reheat or entry.score >= cfg.jump_bar + cfg.reheat_margin:
                    out.append(self._move(entry, LeagueCommand.PROMOTE_JFL_TO_J2, Tier.J2,
                                           "one-shot jump over J3"))
                else:
                    out.append(self._move(entry, LeagueCommand.PROMOTE_JFL_TO_J3, Tier.J3,
                                          "jump blocked by demotion afterglow"))
            elif entry.score >= cfg.t_j3:
                need = cfg.t_j3 + (cfg.reheat_margin if reheat else 0.0)
                if entry.score >= need:
                    out.append(self._move(entry, LeagueCommand.PROMOTE_JFL_TO_J3, Tier.J3,
                                          "association bar reached"))
        elif entry.tier is Tier.J3:
            if entry.score >= cfg.t_j2 and entry.ceiling.rank <= Tier.J2.rank:
                need = cfg.t_j2 + (cfg.reheat_margin if reheat else 0.0)
                if entry.score >= need:
                    out.append(self._move(entry, LeagueCommand.PROMOTE_J3_TO_J2, Tier.J2,
                                          "association bar reached"))
        self._enforce_capacity()
        return out

    def _in_cooldown(self, entry: LeagueEntry) -> bool:
        return self._clock - entry.last_demote < self.config.cooldown_ticks

    def promote(self, guest_id: str, tier: Tier, *, reason: str = "manual") -> Transition:
        entry = self.entry(guest_id)
        if tier.rank < entry.ceiling.rank:
            raise LicenseError(
                f"guest {guest_id!r} (family={entry.source_family.value}) may not enter "
                f"{tier.value}; licence ceiling is {entry.ceiling.value}"
            )
        if tier.rank >= entry.tier.rank:
            raise ValueError(f"{tier.value} is not hotter than {entry.tier.value}")
        cmd = {
            (Tier.JFL, Tier.J3): LeagueCommand.PROMOTE_JFL_TO_J3,
            (Tier.JFL, Tier.J2): LeagueCommand.PROMOTE_JFL_TO_J2,
            (Tier.J3, Tier.J2): LeagueCommand.PROMOTE_J3_TO_J2,
            (Tier.J3, Tier.J1): LeagueCommand.PROMOTE_J3_TO_J2,
        }.get((entry.tier, tier), LeagueCommand.HOLD)
        return self._move(entry, cmd, tier, reason)

    def demote(self, guest_id: str, *, reason: str = "manual") -> Transition:
        entry = self.entry(guest_id)
        if entry.tier in (Tier.J1, Tier.JFL):
            raise ValueError(f"{entry.tier.value} cannot demote further")
        cmd = LeagueCommand.DEMOTE_TO_J3 if entry.tier is Tier.J2 else LeagueCommand.EVICT_TO_JFL
        return self._move(entry, cmd, entry.tier.colder(), reason)

    def _move(self, entry: LeagueEntry, cmd: LeagueCommand, dst: Tier, reason: str) -> Transition:
        src = entry.tier
        entry.tier = dst
        entry.ticks_in_tier = 0
        if dst.rank < src.rank:
            entry.last_promote = self._clock
        else:
            entry.last_demote = self._clock
        tr = Transition(entry.guest_id, cmd, src, dst, entry.score, reason)
        entry.history.append(f"{cmd.value}@{self._clock}:{reason}")
        self._log.append(tr)
        return tr

    def tick(self, ticks: int = 1, *, decay: bool = True) -> list[Transition]:
        """Advance the league clock: natural decay, demotion, capacity pressure."""
        out: list[Transition] = []
        cfg = self.config
        for _ in range(max(0, int(ticks))):
            self._clock += 1
            for entry in list(self._entries.values()):
                entry.age += 1
                entry.ticks_in_tier += 1
                if decay and entry.tier is not Tier.J1:
                    entry.score *= cfg.decay
            out.extend(self._decay_demotions())
            self._enforce_capacity(out)
        return out

    def _decay_demotions(self) -> list[Transition]:
        cfg = self.config
        out: list[Transition] = []
        for entry in list(self._entries.values()):
            if entry.tier is Tier.J1:
                continue
            if entry.age - entry.last_promote < cfg.protect_ticks:
                continue
            if entry.tier is Tier.J2:
                floor = cfg.t_j3 * cfg.demote_floor_ratio
                if entry.score < floor:
                    out.append(
                        self._move(entry, LeagueCommand.DEMOTE_TO_J3, Tier.J3,
                                   "score below J2 afterglow floor")
                    )
            elif entry.tier is Tier.J3:
                floor = cfg.t_j3 * cfg.demote_floor_ratio
                if entry.score < floor:
                    out.append(
                        self._move(entry, LeagueCommand.EVICT_TO_JFL, Tier.JFL,
                                   "score below J3 afterglow floor")
                    )
        return out

    def _enforce_capacity(self, sink: list[Transition] | None = None) -> None:
        cfg = self.config
        caps = {Tier.J1: cfg.capacity_j1, Tier.J2: cfg.capacity_j2, Tier.J3: cfg.capacity_j3}
        for tier, cap in caps.items():
            if cap <= 0:
                continue
            members = self.entries(tier)
            while len(members) > cap:
                candidates = [
                    e for e in members
                    if e.age - e.last_promote >= cfg.protect_ticks and e.tier is not Tier.J1
                ]
                if not candidates:
                    break
                victim = min(candidates, key=lambda e: (e.score, e.guest_id))
                tr = self._move(
                    victim,
                    LeagueCommand.DEMOTE_TO_J3 if tier is Tier.J2 else LeagueCommand.EVICT_TO_JFL,
                    tier.colder(),
                    "capacity pressure",
                )
                if sink is not None:
                    sink.append(tr)
                members = self.entries(tier)

    @property
    def clock(self) -> int:
        return self._clock

    @property
    def log(self) -> list[Transition]:
        return list(self._log)

    def promotion_log(self, commands: Iterable[LeagueCommand] | None = None) -> list[Transition]:
        allowed = set(commands) if commands else None
        return [
            tr for tr in self._log
            if allowed is None or tr.command in allowed
        ]

    def stats(self) -> dict[str, Any]:
        by_tier = {t.value: len(self.entries(t)) for t in Tier}
        return {
            "clock": self._clock,
            "guests": len(self._entries),
            "by_tier": by_tier,
            "transitions": len(self._log),
            "config": {
                "t_j3": self.config.t_j3,
                "t_j2": self.config.t_j2,
                "decay": self.config.decay,
                "capacity_j2": self.config.capacity_j2,
                "capacity_j3": self.config.capacity_j3,
            },
        }
