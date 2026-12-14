"""JIT experience replay and the known / unknown decision.

One remembered drawing experience is the tuple

    (h_pre, h_post, c_CLIP, p_CLIP, prompt_hash, cold_ids)

kept in a fixed-capacity ring and persisted as **one** ``.safetensors`` file in
an RW state directory, written through a temp name and ``os.replace`` so a
killed process can never leave a half-written memory behind.

``h_pre`` is a *sequence tap*: ``[N]``, ``[1, N]``, ``[T, N]`` or ``[B, T, N]``
all land here, and the nearest-neighbour key is the L2-normalised mean over
tokens (or an attention-weighted pool) of the whole sequence -- never a
single-token slice, which is what makes a prefill booster tap comparable.

``decide()`` turns that nearest neighbour into one of three modes:

* ``bootstrap`` -- the buffer is empty (first run on this vessel): train hard on
  the current turn plus whatever bootstrap seeds the caller supplies;
* ``evolve`` -- ``nearest_sim < skip_threshold`` (default 0.92): the scene is new
  enough to be worth learning, so mix 16..32 remembered experiences in with it;
* ``direct_clip_free`` -- a known scene *and* the last distill quality cleared
  the bar: skip phase A entirely (0 s, no CLIP load at all) and draw straight
  from the trained RW slots.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .cold_clone_rw import ColdSlot, normalize_hidden, sequence_embedding

JIT_REPLAY_FORMAT = "xmoe.jit_replay.1"
REPLAY_STATE_FILENAME = "jit_replay.safetensors"

#: default cosine above which a scene counts as "already known"
DEFAULT_SKIP_THRESHOLD = 0.92
#: default distill quality a ``direct_clip_free`` shortcut demands
DEFAULT_QUALITY_THRESHOLD = 0.88
DEFAULT_CAPACITY = 256
#: how many remembered experiences one ``evolve`` step mixes in
REPLAY_BATCH_MIN = 16
REPLAY_BATCH_MAX = 32

MODE_BOOTSTRAP = "bootstrap"
MODE_EVOLVE = "evolve"
MODE_DIRECT = "direct_clip_free"


class JitReplayError(RuntimeError):
    """Raised for a malformed replay file or an unusable experience row."""


def prompt_hash(text: str) -> str:
    """Stable short hash of a prompt, so two runs can tell "same ask" apart."""
    return hashlib.sha256(str(text).strip().encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# one experience
# --------------------------------------------------------------------------- #
@dataclass
class JitExperience:
    """One drawing experience: what the anchor saw and what it should map to."""

    hidden_pre: torch.Tensor
    target_prompt_embeds: torch.Tensor | None = None
    target_pooled: torch.Tensor | None = None
    hidden_post: torch.Tensor | None = None
    prompt: str = ""
    cold_ids: list[str] = field(default_factory=list)
    reward: float = 1.0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def hash(self) -> str:
        return str(self.meta.get("prompt_hash") or prompt_hash(self.prompt))

    @staticmethod
    def cold_keys(cold_ids: Iterable[Any] | None) -> list[str]:
        return [ColdSlot.from_any(raw).key for raw in (cold_ids or ())]

    def tensors(self) -> dict[str, torch.Tensor]:
        rows = {"hidden_pre": self.hidden_pre.contiguous()}
        for name in ("hidden_post", "target_prompt_embeds", "target_pooled"):
            value = getattr(self, name)
            if isinstance(value, torch.Tensor):
                rows[name] = value.contiguous()
        return rows

    def row(self) -> dict[str, Any]:
        shapes = {
            name: [int(v) for v in tensor.shape]
            for name, tensor in self.tensors().items()
        }
        return {
            "shapes": shapes,
            "prompt": self.prompt,
            "prompt_hash": self.hash,
            "cold_ids": self.cold_keys(self.cold_ids),
            "reward": float(self.reward),
            "meta": dict(self.meta),
        }

    @classmethod
    def from_row(cls, row: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> "JitExperience":
        if "hidden_pre" not in tensors:
            raise JitReplayError("a replay row needs hidden_pre")
        return cls(
            hidden_pre=tensors["hidden_pre"],
            target_prompt_embeds=tensors.get("target_prompt_embeds"),
            target_pooled=tensors.get("target_pooled"),
            hidden_post=tensors.get("hidden_post"),
            prompt=str(row.get("prompt", "")),
            cold_ids=[str(v) for v in (row.get("cold_ids") or [])],
            reward=float(row.get("reward", 1.0) or 0.0),
            meta=dict(row.get("meta") or {}),
        )


# --------------------------------------------------------------------------- #
# the decision
# --------------------------------------------------------------------------- #
@dataclass
class JitDecision:
    """What phase A should do -- and the numbers that justify it."""

    mode: str
    nearest_sim: float
    nearest_index: int | None
    threshold: float
    quality_ok: bool
    reasons: list[str] = field(default_factory=list)
    replay_batch: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "nearest_sim": float(self.nearest_sim),
            "nearest_index": self.nearest_index,
            "threshold": float(self.threshold),
            "quality_ok": bool(self.quality_ok),
            "reasons": list(self.reasons),
            "replay_batch": int(self.replay_batch),
        }


# --------------------------------------------------------------------------- #
# the buffer
# --------------------------------------------------------------------------- #
class JitReplayBuffer:
    """Fixed-capacity experience ring with a cosine nearest-neighbour index."""

    def __init__(
        self,
        capacity: int = DEFAULT_CAPACITY,
        *,
        seed: int = 0,
        skip_threshold: float = DEFAULT_SKIP_THRESHOLD,
        quality_threshold: float = DEFAULT_QUALITY_THRESHOLD,
        key_dim: int | None = None,
        pool_mode: str = "mean",
        path: str | Path | None = None,
    ) -> None:
        if capacity <= 0:
            raise JitReplayError("capacity must be positive")
        self.capacity = int(capacity)
        self.skip_threshold = float(skip_threshold)
        self.quality_threshold = float(quality_threshold)
        self.key_dim = int(key_dim) if key_dim is not None else None
        self.pool_mode = str(pool_mode)
        self.path = Path(path) if path is not None else None
        self._items: list[JitExperience] = []
        self._keys: list[torch.Tensor] = []
        self._cursor = 0
        self._evictions = 0
        self._rng = torch.Generator()
        self._rng.manual_seed(int(seed))
        self._last_eval_cos: float | None = None
        #: the same measurement with the encoder's own ``""`` subtracted, which is
        #: the score a turn that never opens the teacher has to draw on
        self._last_delta_cos: float | None = None
        self._last_delta_cos_pooled: float | None = None
        self._last_delta_rel_mse: float | None = None
        self._quality_streak = 0
        #: completed drawing turns, the counter the CLIP-decay curve walks down
        self._turns = 0

    # ---------------------------------------------------------------- collection
    def __len__(self) -> int:
        return len(self._items)

    @property
    def evictions(self) -> int:
        return int(self._evictions)

    @property
    def turns(self) -> int:
        """How many drawing turns this memory has already lived through."""
        return int(self._turns)

    def bump_turn(self) -> int:
        """Record one finished turn, so the next one starts a step down the curve."""
        self._turns += 1
        return int(self._turns)

    def key_for(self, hidden: Any) -> torch.Tensor:
        """Unit-norm pooled key for any accepted tap layout (``[T, N]`` included)."""
        key = sequence_embedding(hidden, mode=self.pool_mode, dim=self.key_dim)
        # Retrieval keys are a *host* artefact: they are stacked against rows read
        # back from the replay file, and safetensors hands those over on the CPU.
        # A card-resident tap therefore has to be brought home first, or ``nearest``
        # multiplies a CUDA probe against a CPU matrix.  Training tensors stay on
        # the card; only the search key is parked host-side.
        return key.detach().to(device="cpu", dtype=torch.float32).reshape(-1)

    def add(self, experience: JitExperience | Iterable[JitExperience]) -> int:
        rows = [experience] if isinstance(experience, JitExperience) else list(experience)
        added = 0
        for item in rows:
            key = self.key_for(item.hidden_pre)
            if self.key_dim is None:
                self.key_dim = int(key.numel())
            elif int(key.numel()) != self.key_dim:
                raise JitReplayError(
                    f"replay key width changed: {int(key.numel())} vs {self.key_dim}"
                )
            if len(self._items) < self.capacity:
                self._items.append(item)
                self._keys.append(key)
            else:
                self._items[self._cursor] = item
                self._keys[self._cursor] = key
                self._evictions += 1
            self._cursor = (self._cursor + 1) % self.capacity
            added += 1
        return added

    def all(self) -> list[JitExperience]:
        return list(self._items)

    def sample(self, n: int) -> list[JitExperience]:
        if n <= 0 or not self._items:
            return []
        n = min(int(n), len(self._items))
        order = torch.randperm(len(self._items), generator=self._rng)[:n].tolist()
        return [self._items[i] for i in order]

    def replay_batch(self, n: int | None = None) -> list[JitExperience]:
        """Remembered experiences for one ``evolve`` minibatch.

        ``None`` draws the stock 16..32; an explicit count is honoured **exactly**
        rather than clamped back up, because a caller that budgets four memories
        for a light finish step means four -- inflating it to sixteen would
        silently undo the memory decision that budget was made of.  ``sample``
        already trims to whatever the ring actually holds.
        """
        if n is None:
            want = min(REPLAY_BATCH_MAX, max(REPLAY_BATCH_MIN, self.capacity // 8))
            return self.sample(want)
        want = int(n)
        if want <= 0:
            return []
        return self.sample(want)

    # ------------------------------------------------------------------ quality
    def record_quality(self, eval_cos: float | None) -> dict[str, Any]:
        """Remember the last distill cosine; the shortcut keys off it."""
        value = None if eval_cos is None else float(eval_cos)
        self._last_eval_cos = value
        if value is not None and value >= self.quality_threshold:
            self._quality_streak += 1
        else:
            self._quality_streak = 0
        return self.quality()

    def record_delta(
        self,
        delta_cos: float | None,
        delta_cos_pooled: float | None = None,
        delta_rel_mse: float | None = None,
    ) -> dict[str, float | None]:
        """Remember the newest empty-condition difference, whatever taught it.

        The raw cosine gets a streak and a shortcut; the difference gets kept
        flat, because it is the number a ``direct_clip_free`` turn re-reads after
        a background walk graduated the bridge.  A learner that measured it and
        wrote only the bank left the next turn quoting the number from before
        that walk, which refused a graduation it had already earned.
        """
        for name, value in (
            ("delta_cos", delta_cos),
            ("delta_cos_pooled", delta_cos_pooled),
            ("delta_rel_mse", delta_rel_mse),
        ):
            if value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise JitReplayError(f"{name} is not a number") from exc
            if not math.isfinite(number):
                raise JitReplayError(f"{name} is not finite")
        if delta_cos is not None:
            self._last_delta_cos = float(delta_cos)
        if delta_cos_pooled is not None:
            self._last_delta_cos_pooled = float(delta_cos_pooled)
        if delta_rel_mse is not None:
            self._last_delta_rel_mse = float(delta_rel_mse)
        return self.delta()

    def delta(self) -> dict[str, float | None]:
        """The last difference the ledger was told about, newest first."""
        return {
            "delta_cos_cond": self._last_delta_cos,
            "delta_cos_pooled": self._last_delta_cos_pooled,
            "delta_rel_mse_cond": self._last_delta_rel_mse,
        }

    @property
    def last_delta_cos(self) -> float | None:
        return self._last_delta_cos

    @property
    def last_delta_cos_pooled(self) -> float | None:
        return self._last_delta_cos_pooled

    @property
    def last_delta_rel_mse(self) -> float | None:
        return self._last_delta_rel_mse

    def quality(self) -> dict[str, Any]:
        return {
            "last_eval_cos": self._last_eval_cos,
            "quality_ok": bool(
                self._last_eval_cos is not None and self._last_eval_cos >= self.quality_threshold
            ),
            "streak_ok": int(self._quality_streak),
            "threshold": float(self.quality_threshold),
        }

    # ------------------------------------------------------------------ nearest
    def nearest(self, hidden: Any) -> tuple[float, int | None]:
        """Max cosine between a fresh tap and every remembered one."""
        if not self._keys:
            return 0.0, None
        probe = self.key_for(hidden)
        matrix = torch.stack(self._keys, dim=0)
        sims = matrix @ probe
        best = int(torch.argmax(sims).item())
        return float(sims[best].item()), best

    def decide(
        self,
        hidden: Any,
        *,
        skip_threshold: float | None = None,
        force: str | None = None,
        quality_ok: bool | None = None,
    ) -> JitDecision:
        """``bootstrap`` / ``evolve`` / ``direct_clip_free`` for one fresh tap.

        The shortcut needs **both** a near-duplicate scene and a recent distill
        that cleared the quality bar; a stale or bad ``eval_cos`` demotes the
        decision back to ``evolve`` so the RW slots keep improving.
        """
        threshold = float(skip_threshold) if skip_threshold is not None else self.skip_threshold
        sim, index = self.nearest(hidden)
        quality = self.quality()["quality_ok"] if quality_ok is None else bool(quality_ok)
        reasons: list[str] = []
        if not self._items:
            mode, batch, reasons = MODE_BOOTSTRAP, 0, ["replay buffer is empty"]
        elif index is not None and sim >= threshold and quality:
            mode, batch, reasons = (
                MODE_DIRECT,
                0,
                [f"nearest_sim {sim:.4f} >= {threshold:.4f}", "last distill quality ok"],
            )
        elif index is not None and sim >= threshold:
            mode = MODE_EVOLVE
            batch = len(self.replay_batch())
            reasons = [
                f"nearest_sim {sim:.4f} >= {threshold:.4f} but distill quality not ok",
                "re-running phase A light",
            ]
        else:
            mode = MODE_EVOLVE
            batch = len(self.replay_batch())
            reasons = [f"nearest_sim {sim:.4f} < {threshold:.4f}", "new scene, learn the delta"]
        if force:
            if force not in (MODE_BOOTSTRAP, MODE_EVOLVE, MODE_DIRECT):
                raise JitReplayError(f"unknown forced mode {force!r}")
            reasons.append(f"forced to {force} by the caller")
            mode = force
            batch = 0 if mode == MODE_DIRECT else (batch or len(self.replay_batch()))
        return JitDecision(
            mode=mode,
            nearest_sim=sim,
            nearest_index=index,
            threshold=threshold,
            quality_ok=quality,
            reasons=reasons,
            replay_batch=int(batch),
        )

    def stats(self) -> dict[str, Any]:
        return {
            "size": len(self._items),
            "capacity": self.capacity,
            "evictions": self._evictions,
            "turns": self._turns,
            "key_dim": self.key_dim,
            "pool_mode": self.pool_mode,
            "skip_threshold": self.skip_threshold,
            "quality": self.quality(),
        }

    # ------------------------------------------------------------- persistence
    def _payload(self) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
        payload: dict[str, torch.Tensor] = {}
        rows: list[dict[str, Any]] = []
        for i, item in enumerate(self._items):
            rows.append(item.row())
            for name, tensor in item.tensors().items():
                payload[f"e{i:05d}.{name}"] = tensor.to(torch.float32).cpu().clone()
            payload[f"e{i:05d}.key"] = self._keys[i].cpu().clone()
        return payload, {
            "format": JIT_REPLAY_FORMAT,
            "capacity": self.capacity,
            "key_dim": self.key_dim,
            "pool_mode": self.pool_mode,
            "skip_threshold": self.skip_threshold,
            "quality_threshold": self.quality_threshold,
            "last_eval_cos": self._last_eval_cos,
            "last_delta_cos": self._last_delta_cos,
            "last_delta_cos_pooled": self._last_delta_cos_pooled,
            "last_delta_rel_mse": self._last_delta_rel_mse,
            "quality_streak": self._quality_streak,
            "turns": self._turns,
            "rows": rows,
        }

    def save(self, path: str | Path | None = None, *, atomic: bool = True) -> Path:
        """One file, written temp -> ``os.replace`` (never truncate-in-place)."""
        target = Path(path) if path is not None else (self.path or Path(REPLAY_STATE_FILENAME))
        if target.suffix != ".safetensors":
            raise JitReplayError(f"replay buffer must be .safetensors, got {target.name!r}")
        payload, blob = self._payload()
        target.parent.mkdir(parents=True, exist_ok=True)
        if not atomic:
            save_file(payload, str(target), metadata={_K_REPLAY: json.dumps(blob, sort_keys=True)})
            self.path = target
            return target
        staging = target.parent / f".{target.stem}.{os.getpid()}.tmp"
        try:
            save_file(payload, str(staging), metadata={_K_REPLAY: json.dumps(blob, sort_keys=True)})
            os.replace(str(staging), str(target))
        finally:
            if staging.exists():
                staging.unlink()
        self.path = target
        return target

    @classmethod
    def header(cls, path: str | Path) -> dict[str, Any]:
        source = Path(path)
        with safe_open(str(source), framework="pt") as handle:
            metadata = dict(handle.metadata() or {})
            names = sorted(handle.keys())
        blob = json.loads(metadata.get(_K_REPLAY) or "{}")
        if blob.get("format") != JIT_REPLAY_FORMAT:
            raise JitReplayError(
                f"{source.name} is not a {JIT_REPLAY_FORMAT} jit replay buffer"
            )
        return {"file": source.name, "meta": blob, "n_tensors": len(names)}

    @classmethod
    def load(cls, path: str | Path, *, capacity: int | None = None) -> "JitReplayBuffer":
        source = Path(path)
        with safe_open(str(source), framework="pt") as handle:
            metadata = dict(handle.metadata() or {})
            names = sorted(handle.keys())
            tensors = {name: handle.get_tensor(name) for name in names}
        blob = json.loads(metadata.get(_K_REPLAY) or "{}")
        if blob.get("format") != JIT_REPLAY_FORMAT:
            raise JitReplayError(
                f"{source.name} is format {blob.get('format')!r}, expected {JIT_REPLAY_FORMAT}"
            )
        rows = list(blob.get("rows") or [])
        #: the ring size belongs to the state, not to the row count: restoring a
        #: 6-slot ring that happens to hold 3 rows must not evict on the next add
        saved_capacity = int(blob.get("capacity") or 0)
        buffer = cls(
            int(capacity) if capacity else max(saved_capacity, len(rows), 1),
            skip_threshold=float(blob.get("skip_threshold", DEFAULT_SKIP_THRESHOLD)),
            quality_threshold=float(blob.get("quality_threshold", DEFAULT_QUALITY_THRESHOLD)),
            key_dim=(int(blob["key_dim"]) if blob.get("key_dim") else None),
            pool_mode=str(blob.get("pool_mode", "mean")),
            path=source,
        )
        buffer._last_eval_cos = blob.get("last_eval_cos")
        buffer._last_delta_cos = blob.get("last_delta_cos")
        buffer._last_delta_cos_pooled = blob.get("last_delta_cos_pooled")
        buffer._last_delta_rel_mse = blob.get("last_delta_rel_mse")
        buffer._quality_streak = int(blob.get("quality_streak", 0) or 0)
        buffer._turns = int(blob.get("turns", 0) or 0)
        for i, row in enumerate(rows):
            head = f"e{i:05d}."
            sub = {name[len(head):]: tensor for name, tensor in tensors.items()
                   if name.startswith(head)}
            for tensor_name, shape in (row.get("shapes") or {}).items():
                got = list(sub[tensor_name].shape) if tensor_name in sub else None
                if got != list(shape):
                    raise JitReplayError(
                        f"replay row {i} tensor {tensor_name}: expected {shape}, got {got}"
                    )
            buffer.add(JitExperience.from_row(row, sub))
        # ``add`` re-derives each key from the stored tap; the key written at save
        # time wins whenever it is present, so a buffer restored from disk decides
        # exactly as it did when it was saved.
        for i in range(len(rows)):
            stored = tensors.get(f"e{i:05d}.key")
            if stored is not None and int(stored.numel()) == (buffer.key_dim or int(stored.numel())):
                buffer._keys[i] = stored.to(torch.float32).reshape(-1)
        return buffer

    def verify_against(self, other: Mapping[str, Any]) -> list[str]:
        problems: list[str] = []
        want_dim = other.get("key_dim")
        if want_dim and self.key_dim and int(want_dim) != int(self.key_dim):
            problems.append(f"replay key_dim={self.key_dim} but the bank needs {want_dim}")
        return problems


_K_REPLAY = "xmoe_rw.jit_replay"

__all__ = [
    "DEFAULT_QUALITY_THRESHOLD",
    "DEFAULT_SKIP_THRESHOLD",
    "JIT_REPLAY_FORMAT",
    "JitDecision",
    "JitExperience",
    "JitReplayBuffer",
    "JitReplayError",
    "MODE_BOOTSTRAP",
    "MODE_DIRECT",
    "MODE_EVOLVE",
    "REPLAY_BATCH_MAX",
    "REPLAY_BATCH_MIN",
    "REPLAY_STATE_FILENAME",
    "prompt_hash",
]
