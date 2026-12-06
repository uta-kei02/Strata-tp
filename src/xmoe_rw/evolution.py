"""Online self-evolution: replay-mixed updates written straight into RW slots.

The engine never "saves a checkpoint and restarts".  Every step rewrites the
bridge / anchor-LoRA / guest-LoRA parameters *in place* inside the arena slot,
bumps the slot generation, and only then re-emits the single ``.safetensors``
interface file.  Experience replay is mixed into each minibatch so that a new
task cannot bulldoze the coupling learned for an old one.

Confidence is decided by nearest-neighbour distance in anchor space: a known
neighbour means "trust the interface, go direct", an unseen point means "go ask
the teacher and turn the answer into new experience".
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .interface_lora import (
    BidirectionalInterfaceLoRA,
    SdxlCondBridge,
    procrustes_initialize,
)
from .rw_arena import ArenaError, TIER_J2, TIER_J3, TieredArena

REPLAY_FORMAT = "xmoe.replay.1"
CONFIDENCE_DIRECT = "interface_direct"
CONFIDENCE_SEARCH = "teacher_search"


# --------------------------------------------------------------------------- #
# experience replay
# --------------------------------------------------------------------------- #
@dataclass
class ReplaySample:
    """One remembered experience: anchor activations plus what they should map to.

    ``target_prompt_embeds`` / ``target_pooled`` are used by a generative guest
    (SDXL conditioning), ``target_guest`` by a MoE / Dense guest.
    """

    hidden: torch.Tensor
    target_prompt_embeds: torch.Tensor | None = None
    target_pooled: torch.Tensor | None = None
    target_guest: torch.Tensor | None = None
    reward: float = 1.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def kind(self) -> str:
        if self.target_prompt_embeds is not None:
            return "sdxl_cond"
        return "cross_bridge"

    def tensors(self) -> dict[str, torch.Tensor]:
        out = {"hidden": self.hidden.detach().to(torch.float32)}
        if self.target_prompt_embeds is not None:
            out["target_prompt_embeds"] = self.target_prompt_embeds.detach().to(torch.float32)
        if self.target_pooled is not None:
            out["target_pooled"] = self.target_pooled.detach().to(torch.float32)
        if self.target_guest is not None:
            out["target_guest"] = self.target_guest.detach().to(torch.float32)
        return out

    def row(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "reward": float(self.reward),
            "meta": dict(self.meta),
            "shapes": {name: list(t.shape) for name, t in self.tensors().items()},
        }

    @staticmethod
    def from_row(row: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> "ReplaySample":
        if "hidden" not in tensors:
            raise ValueError(f"replay row is missing its anchor activations, found {sorted(tensors)}")
        return ReplaySample(
            hidden=tensors["hidden"],
            target_prompt_embeds=tensors.get("target_prompt_embeds"),
            target_pooled=tensors.get("target_pooled"),
            target_guest=tensors.get("target_guest"),
            reward=float(row.get("reward", 1.0)),
            meta=dict(row.get("meta") or {}),
        )


class ExperienceReplay:
    """Fixed-capacity ring of experience, persisted as one file."""

    def __init__(self, capacity: int = 256, *, seed: int = 0) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self._items: list[ReplaySample] = []
        self._cursor = 0
        self._rng = torch.Generator()
        self._rng.manual_seed(int(seed))
        self._evictions = 0

    def __len__(self) -> int:
        return len(self._items)

    @property
    def evictions(self) -> int:
        return int(self._evictions)

    def add(self, sample: ReplaySample | Iterable[ReplaySample]) -> None:
        items = [sample] if isinstance(sample, ReplaySample) else list(sample)
        for item in items:
            if len(self._items) < self.capacity:
                self._items.append(item)
            else:
                self._items[self._cursor] = item
                self._evictions += 1
            self._cursor = (self._cursor + 1) % self.capacity

    def all(self) -> list[ReplaySample]:
        return list(self._items)

    def sample(self, n: int) -> list[ReplaySample]:
        if n <= 0 or not self._items:
            return []
        n = min(int(n), len(self._items))
        idx = torch.randperm(len(self._items), generator=self._rng)[:n].tolist()
        return [self._items[i] for i in idx]

    def mix(self, fresh: Sequence[ReplaySample], ratio: float = 0.5) -> list[ReplaySample]:
        """Blend past experience into the fresh minibatch (anti-catastrophic-forget)."""
        if ratio <= 0.0:
            return list(fresh)
        want = int(round(len(fresh) * float(ratio))) if fresh else int(round(ratio))
        return list(fresh) + self.sample(want)

    def stats(self) -> dict[str, Any]:
        kinds: dict[str, int] = {}
        for item in self._items:
            kinds[item.kind] = kinds.get(item.kind, 0) + 1
        return {
            "size": len(self._items),
            "capacity": self.capacity,
            "evictions": self._evictions,
            "kinds": kinds,
        }

    # ---------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> Path:
        target = Path(path)
        if target.suffix != ".safetensors":
            raise ValueError("replay buffer must be saved as .safetensors")
        payload: dict[str, torch.Tensor] = {}
        rows: list[dict[str, Any]] = []
        for i, item in enumerate(self._items):
            row = item.row()
            rows.append(row)
            for name, tensor in item.tensors().items():
                payload[f"s{i:05d}.{name}"] = tensor.contiguous()
        target.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            payload,
            str(target),
            metadata={
                "xmoe_rw.replay": json.dumps({"format": REPLAY_FORMAT, "rows": rows}, sort_keys=True)
            },
        )
        return target

    @classmethod
    def load(cls, path: str | Path, *, capacity: int | None = None) -> "ExperienceReplay":
        source = Path(path)
        with safe_open(str(source), framework="pt") as handle:
            blob = json.loads((handle.metadata() or {}).get("xmoe_rw.replay") or "{}")
            names = sorted(handle.keys())
            tensors = {name: handle.get_tensor(name) for name in names}
        if blob.get("format") != REPLAY_FORMAT:
            raise ValueError(f"{source.name} is not a {REPLAY_FORMAT} replay buffer")
        buffer = cls(capacity or max(1, len(blob.get("rows", []))))
        for i, row in enumerate(blob.get("rows", [])):
            prefix = f"s{i:05d}."
            sub = {name[len(prefix):]: tensor for name, tensor in tensors.items()
                   if name.startswith(prefix)}
            for tensor_name, shape in (row.get("shapes") or {}).items():
                got = list(sub[tensor_name].shape) if tensor_name in sub else None
                if got != list(shape):
                    raise ValueError(f"replay row {i} tensor {tensor_name}: expected {shape}, got {got}")
            buffer.add(ReplaySample.from_row(row, sub))
        return buffer


# --------------------------------------------------------------------------- #
# confidence: known neighbour -> interface direct, unknown -> teacher search
# --------------------------------------------------------------------------- #
class ConfidenceGate:
    """Nearest-neighbour confidence over anchor-space memories.

    ``tau`` is the distance at which confidence decays to ``1/e``.  Left at
    ``None`` it is calibrated from the bank itself (a fraction of the median
    prototype-to-prototype distance) so the known / unknown split stays stable
    whatever the hidden width or prompt distribution happens to be.
    """

    #: decay constant, as a fraction of the median bank spread (auto mode only)
    AUTO_TAU_SCALE = 0.2
    #: guard so a degenerate (all-identical) bank cannot make confidence explode
    MIN_TAU = 1e-3

    def __init__(
        self,
        *,
        tau: float | None = None,
        threshold: float = 0.6,
        auto_scale: float | None = None,
    ) -> None:
        self.tau = None if tau is None else float(tau)
        self.auto_scale = self.AUTO_TAU_SCALE if auto_scale is None else float(auto_scale)
        self.threshold = float(threshold)
        self._keys: list[str] = []
        self._vectors: list[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self._keys)

    def register(self, key: str, embedding: Any) -> None:
        vec = torch.as_tensor(embedding, dtype=torch.float32).reshape(-1)
        norm = float(torch.linalg.vector_norm(vec))
        self._keys.append(str(key))
        self._vectors.append(vec / norm if norm > 0 else vec)

    def calibrated_tau(self) -> float:
        """Decay constant in use: the explicit one, else a bank-derived one."""
        if self.tau is not None:
            return max(self.MIN_TAU, self.tau)
        if len(self._vectors) < 2:
            return max(self.MIN_TAU, self.auto_scale)
        bank = torch.stack(self._vectors)
        sims = bank @ bank.T
        n = int(sims.shape[0])
        pairs = sims[torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)]
        median = float(torch.quantile((1.0 - pairs).float(), 0.5))
        return max(self.MIN_TAU, self.auto_scale * max(0.0, median))

    def nearest(self, embedding: Any) -> tuple[str | None, float]:
        if not self._vectors:
            return None, float("inf")
        vec = torch.as_tensor(embedding, dtype=torch.float32).reshape(-1)
        norm = float(torch.linalg.vector_norm(vec))
        if norm > 0:
            vec = vec / norm
        bank = torch.stack(self._vectors)
        sims = bank @ vec
        best = int(torch.argmax(sims))
        return self._keys[best], float(1.0 - float(sims[best]))

    def score(self, embedding: Any) -> dict[str, Any]:
        key, distance = self.nearest(embedding)
        tau = self.calibrated_tau()
        confidence = 1.0 if key is None else math.exp(-max(0.0, distance) / tau)
        return {
            "confidence": float(confidence),
            "distance": float(distance),
            "tau": float(tau),
            "nearest": key,
            "known": bool(key is not None and confidence >= self.threshold),
        }

    def decide(self, embedding: Any) -> dict[str, Any]:
        row = self.score(embedding)
        row["mode"] = CONFIDENCE_DIRECT if row["known"] else CONFIDENCE_SEARCH
        return row


# --------------------------------------------------------------------------- #
# trainer
# --------------------------------------------------------------------------- #
@dataclass
class StepReport:
    step: int
    loss: float
    parts: dict[str, float]
    n_samples: int
    replay_size: int
    arena_tier: str
    arena_generation: int
    patched_bytes: int
    patched_offset: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "loss": round(self.loss, 8),
            "parts": {k: round(v, 8) for k, v in self.parts.items()},
            "n_samples": self.n_samples,
            "replay_size": self.replay_size,
            "arena_tier": self.arena_tier,
            "arena_generation": self.arena_generation,
            "patched_bytes": self.patched_bytes,
            "patched_offset": self.patched_offset,
        }


class SelfEvolutionTrainer:
    """Rewrite ``(P, Q, alpha)`` + both LoRAs in place, guided by replay."""

    def __init__(
        self,
        interface: BidirectionalInterfaceLoRA,
        *,
        arena: TieredArena | None = None,
        slot_id: str = "if_lora",
        arena_tier: str = TIER_J3,
        replay: ExperienceReplay | None = None,
        replay_ratio: float = 0.5,
        lr: float = 2e-2,
        lam_cos: float = 1.0,
        lam_mse: float = 1.0,
        seed: int = 0,
        arena_sync: bool = True,
    ) -> None:
        self.interface = interface
        self.arena = arena
        self.slot_id = str(slot_id)
        self.arena_tier = arena_tier
        self.replay = replay if replay is not None else ExperienceReplay(seed=seed)
        self.replay_ratio = float(replay_ratio)
        self.lam_cos = float(lam_cos)
        self.lam_mse = float(lam_mse)
        self.arena_sync = bool(arena_sync)
        self.history: list[StepReport] = []
        self._flat_prev: torch.Tensor | None = None
        self._opt = torch.optim.Adam(interface.parameters(), lr=float(lr))
        self._generator = torch.Generator()
        self._generator.manual_seed(int(seed))
        self._feed: list[ReplaySample] = []
        self._feed_cursor = 0
        #: set when a requested J2 residency could not be honoured (J2 full)
        self.arena_note: str | None = None

    # ------------------------------------------------------------------ plumbing
    def set_feed(self, samples: Sequence[ReplaySample]) -> None:
        self._feed = list(samples)
        self._feed_cursor = 0

    def _next_batch(self, size: int) -> list[ReplaySample]:
        if not self._feed:
            raise RuntimeError("no training samples; call set_feed() or pass batch_fn")
        size = max(1, min(int(size), len(self._feed)))
        idx = torch.randperm(len(self._feed), generator=self._generator)[:size].tolist()
        return [self._feed[i] for i in idx]

    def _ensure_slot(self, payload: bytes) -> None:
        if self.arena is None:
            return
        if self.arena.location(self.slot_id) == "JFL":
            self.arena.admit_j3(
                self.slot_id,
                payload,
                kind="interface_lora",
                family=self.interface.meta.anchor_family,
                meta={"guest_family": self.interface.meta.guest_family},
            )
        if self.arena_tier != TIER_J2 or self.arena.location(self.slot_id) == TIER_J2:
            return
        try:
            self.arena.promote_to_j2(self.slot_id)
            self.arena_note = None
        except ArenaError as exc:  # RW-VRAM tier too small / busy: keep it in RAM
            self.arena_note = f"J2 residency refused, staying in {self.arena.location(self.slot_id)}: {exc}"

    def _sync_arena(self) -> tuple[str, int, int, int]:
        """Patch only the bytes that actually moved, then commit (generation++)."""
        if self.arena is None or not self.arena_sync:
            return ("none", -1, 0, -1)
        flat = self.interface.flat_vector()
        prev = self._flat_prev
        self._flat_prev = flat.clone()
        payload = flat.numpy().tobytes()
        self._ensure_slot(payload)
        tier = self.arena.location(self.slot_id)
        if prev is None:
            gen = self.arena.patch(self.slot_id, 0, payload)
            return (tier, gen, len(payload), 0)
        same = prev == flat
        if bool(torch.all(same)):
            return (tier, self.arena.generation(self.slot_id), 0, -1)
        flags = (~same).nonzero().flatten()
        first, last = int(flags[0]), int(flags[-1]) + 1
        chunk = flat[first:last].contiguous().numpy().tobytes()
        gen = self.arena.patch(self.slot_id, first * 4, chunk)
        return (tier, gen, len(chunk), first * 4)

    # --------------------------------------------------------------------- loss
    def _loss_over(self, samples: Sequence[ReplaySample]) -> tuple[torch.Tensor, dict[str, float]]:
        cos_terms: list[torch.Tensor] = []
        mse_terms: list[torch.Tensor] = []
        detail: dict[str, float] = {}
        for sample in samples:
            hidden = sample.hidden.to(torch.float32)
            adapted, _anchor_delta = self.interface.apply_anchor(hidden)
            if sample.kind == "sdxl_cond":
                cond = self.interface.cross(adapted)
                pred_pe, _ = self.interface.apply_guest(cond["prompt_embeds"])
                pred_pooled = cond["pooled"]
                cos_terms.append(_cos_loss(pred_pe, sample.target_prompt_embeds))
                mse_terms.append(_mse(pred_pe, sample.target_prompt_embeds))
                if sample.target_pooled is not None:
                    mse_terms.append(_mse(pred_pooled, sample.target_pooled))
            else:
                if sample.target_guest is None:
                    raise ValueError("cross_bridge samples need target_guest")
                bridge = self.interface.bridge
                projected = bridge.to_guest(adapted)
                pred, _delta = self.interface.apply_guest(projected)
                cos_terms.append(_cos_loss(pred, sample.target_guest))
                mse_terms.append(_mse(pred, sample.target_guest))
        cos = torch.stack(cos_terms).mean()
        mse = torch.stack(mse_terms).mean()
        loss = self.lam_cos * cos + self.lam_mse * mse
        detail["cos"] = float(cos.detach())
        detail["mse"] = float(mse.detach())
        detail["alpha"] = float(_scalar(getattr(self.interface.bridge, "alpha", None)))
        detail["anchor_gate"] = float(self.interface.anchor_lora.gate.detach())
        detail["guest_gate"] = float(self.interface.guest_lora.gate.detach())
        return loss, detail

    # ---------------------------------------------------------------- one step
    def train_step(
        self,
        batch: Sequence[ReplaySample] | None = None,
        *,
        batch_size: int = 4,
        use_replay: bool = True,
    ) -> StepReport:
        fresh = list(batch) if batch is not None else self._next_batch(batch_size)
        if not fresh:
            raise RuntimeError("empty training batch")
        mixed = self.replay.mix(fresh, self.replay_ratio) if use_replay else fresh
        loss, detail = self._loss_over(mixed)
        self._opt.zero_grad(set_to_none=True)
        loss.backward()
        self._opt.step()
        self.replay.add(fresh)
        self.interface.set_evolution_step(self.interface.evolution_step + 1)
        tier, gen, patched, offset = self._sync_arena()
        report = StepReport(
            step=int(self.interface.evolution_step),
            loss=float(loss.detach()),
            parts=detail,
            n_samples=len(mixed),
            replay_size=len(self.replay),
            arena_tier=tier,
            arena_generation=gen,
            patched_bytes=patched,
            patched_offset=offset,
        )
        self.history.append(report)
        return report

    def evolve(
        self,
        steps: int = 8,
        *,
        batch_fn: Callable[[int], Sequence[ReplaySample]] | None = None,
        batch_size: int = 4,
    ) -> list[StepReport]:
        out: list[StepReport] = []
        for _ in range(max(0, int(steps))):
            batch = batch_fn(batch_size) if batch_fn is not None else None
            out.append(self.train_step(batch, batch_size=batch_size))
        return out

    # ------------------------------------------------------- firing reinforcement
    def reinforce_firing(
        self,
        fired_anchors: Sequence[Any],
        guest_id: str,
        reward: float,
    ) -> float:
        """Online W_assoc update; the same file carries the new association table."""
        return float(
            self.interface.coactivation.reinforce(fired_anchors, guest_id, float(reward))
        )

    # --------------------------------------------------------- procrustes seeding
    def align_bridge(
        self,
        anchor_feats: Any,
        guest_feats: Any,
        **kw: Any,
    ) -> dict[str, Any]:
        """Seed the bridge projections from a closed-form space alignment."""
        result = procrustes_initialize(anchor_feats, guest_feats, **kw)
        rot = result["transform"]
        bridge = self.interface.bridge
        with torch.no_grad():
            if isinstance(bridge, SdxlCondBridge):
                # A generative bridge has no anchor<->guest projection pair; seed only
                # its upstream deform so the aligned map survives without breaking the
                # alpha = 0 zero-delta guarantee.
                if bridge.dim_anchor == rot.shape[0] == rot.shape[1]:
                    eye = torch.eye(bridge.dim_anchor, dtype=rot.dtype)
                    bridge.deform.weight.data.copy_(
                        (rot - eye).to(bridge.deform.weight.dtype)
                    )
                    bridge.deform_gain.data.fill_(1.0)
                    result["seeded"] = ["deform"]
                else:
                    result["seeded"] = []
            else:
                # rot maps guest coords onto anchor coords (``guest @ rot ~= anchor``),
                # so it is exactly proj_in's [guest, anchor] weight and proj_out's
                # transpose.
                bridge.proj_in.weight.copy_(rot.to(bridge.proj_in.weight.dtype))
                bridge.proj_out.weight.copy_(rot.T.to(bridge.proj_out.weight.dtype))
                result["seeded"] = ["proj_in", "proj_out"]
        self._flat_prev = self.interface.flat_vector().clone()
        return result

    # ------------------------------------------------------------------ outputs
    def loss_curve(self) -> list[float]:
        return [report.loss for report in self.history]

    def save_interface(self, path: str | Path) -> Path:
        return self.interface.save(path)

    def snapshot(self) -> dict[str, Any]:
        return {
            "steps": len(self.history),
            "evolution_step": self.interface.evolution_step,
            "loss_first": self.history[0].loss if self.history else None,
            "loss_last": self.history[-1].loss if self.history else None,
            "replay": self.replay.stats(),
            "arena": None if self.arena is None else self.arena.stats(),
        }


def _mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return (pred - target).pow(2).mean()


def _scalar(value: Any) -> float:
    if value is None:
        return 0.0
    return float(value.detach().reshape(-1)[0])


def _cos_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - mean cosine, flattened per sample so token order cannot be shuffled off."""
    if pred.dim() <= 1:
        pred = pred.reshape(1, -1)
        target = target.reshape(1, -1)
    else:
        pred = pred.reshape(pred.shape[0], -1)
        target = target.reshape(target.shape[0], -1)
    sims = torch.nn.functional.cosine_similarity(pred, target, dim=-1)
    return 1.0 - sims.mean()


__all__ = [
    "CONFIDENCE_DIRECT",
    "CONFIDENCE_SEARCH",
    "ConfidenceGate",
    "ExperienceReplay",
    "ReplaySample",
    "REPLAY_FORMAT",
    "SelfEvolutionTrainer",
    "StepReport",
    "TIER_J2",
    "TIER_J3",
]
