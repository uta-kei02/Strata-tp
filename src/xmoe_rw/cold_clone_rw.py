"""Cold-expert clone RW bank: a writable twin of a cold MoE slot.

The base vessel keeps its IQ3_S quantised experts **read-only forever** -- this
bank never touches them.  What it owns instead is a small set of *virtual
clones* of the slots that fire rarely (the cold list, ``(layer, expert_id)``
pairs), each clone holding a trainable BF16 / FP16 delta plus the two
adapters that make the delta useful for drawing:

1. ``AnchorRwAdapter`` -- a low-rank residual on the anchor hidden stream:
   ``h~ = h_pre + alpha * up(down(h_pre))``.  ``alpha`` starts at ``0``, so an
   untrained clone multiplies by a literal zero and is the **strict identity**
   (measured, not assumed -- see ``initial_identity``).  ``up`` is drawn from
   its own generator, because zero on *both* sides freezes the module -- see
   the class docstring;
2. ``RouterBiasAdapter`` -- a cosine router bias over one semantic key per
   clone.  A router never sees these clones (they are not real experts), so
   firing is driven here: unrelated topics keep every gate near zero, and the
   key of a clone moves toward the activations it was actually trained on;
3. the condition projection -- the trained ``SdxlCondBridge`` inside a
   ``BidirectionalInterfaceLoRA`` per clone, which resamples the *whole*
   corrected sequence into SDXL conditioning
   ``prompt_embeds [B, 77, 2048]`` + ``pooled [B, 1280]``.

Sequence taps.  ``h_pre`` is not restricted to one pooled vector: a prefill
booster tap hands over the full token sequence ``[T, N]`` (``T`` up to a few
hundred, ``N`` = the vessel hidden width, default 2560 and never hardcoded).
Every entry point normalises ``[N]`` / ````[1, N]`` / ``[T, N]`` / ``[B, T, N]``
to ``[B, T, N]``, hands the **entire sequence** to the bridge (its latent
queries are what resample ``T -> 77``), and pools to a unit key only for the
router and the replay nearest-neighbour lookup.

Whole bank in one file.  ``save`` writes exactly one ``.safetensors`` -- clones,
interfaces, coactivation indices and the router keys -- through a temp file and
``os.replace``, so an interrupted write can never truncate a trained state.  A
half-precision plane is written as ``float32`` (bf16 -> f32 is exact) plus a
dtype tag, and restored to the tagged dtype on ``load``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .coactivation import CoactivationIndex
from .fork_swiglu_bridge import BRIDGE_KIND as FORK_BRIDGE_KIND, ForkSwigluCondBridge
from .interface_lora import (
    BidirectionalInterfaceLoRA,
    SDXL_COND_BRIDGE,
    SdxlCondBridge,
    _build_bridge,
    verify_compat,
)
from .slot_abi import SlotKind, SourceFamily

#: on-disk format tag for one whole bank
COLD_CLONE_FORMAT = "xmoe.cold_clone.1"
#: default file name inside an RW state directory
R_STATE_FILENAME = "cold_clone.safetensors"

#: default anchor (vessel) hidden width; always overridable, never assumed
DEFAULT_ANCHOR_DIM = 2560
DEFAULT_RANK = 8
DEFAULT_SEED = 20240607
#: router sharpness / centre of the sigmoid gate (cosine space)
DEFAULT_ROUTER_GAIN = 8.0
DEFAULT_ROUTER_THRESHOLD = 0.55
#: reference depth of a prefill booster tap; not a hard limit, just what the
#: upstream tap currently hands over and what the tests pin down
MAX_PRE_TAP_TOKENS = 256

DTYPE_BY_TAG: dict[str, torch.dtype] = {
    "F32": torch.float32,
    "BF16": torch.bfloat16,
    "F16": torch.float16,
}
TAG_BY_DTYPE: dict[torch.dtype, str] = {value: key for key, value in DTYPE_BY_TAG.items()}


class ColdCloneError(RuntimeError):
    """Raised for a malformed bank file, slot or hidden-state tap."""


# --------------------------------------------------------------------------- #
# hidden-state taps: [N] / [1, N] / [T, N] / [B, T, N] are all one thing
# --------------------------------------------------------------------------- #
def _as_float_tensor(hidden: Any, *, name: str = "hidden") -> torch.Tensor:
    if isinstance(hidden, torch.Tensor):
        tensor = hidden
    else:
        tensor = torch.as_tensor(hidden)
    if tensor.dim() == 0:
        raise ColdCloneError(f"{name} must be at least 1-D, got a scalar")
    if not tensor.is_floating_point():
        tensor = tensor.to(torch.float32)
    return tensor


def on_plane(hidden: Any, plane: torch.Tensor) -> torch.Tensor:
    """Move ``hidden`` onto the device/dtype ``plane`` (a module parameter) lives on.

    A bank parked on the card and a tap read straight off a ``.npy`` are the two
    halves of the same turn, and torch refuses to multiply across them: the real
    5070 failure was ``mat2 is on cuda:0, different from other tensors on cpu``
    inside :meth:`RouterBiasAdapter.scores`.  ``Tensor.to`` is a no-op when both
    already match, so this costs nothing on the all-CPU path and it stays inside
    the autograd graph (a device cast is differentiable).
    """
    source = hidden if isinstance(hidden, torch.Tensor) else torch.as_tensor(hidden)
    if source.device == plane.device and source.dtype == plane.dtype:
        return source
    return source.to(device=plane.device, dtype=plane.dtype)


def normalize_hidden(
    hidden: Any,
    *,
    dim: int | None = None,
    max_tokens: int | None = None,
    name: str = "hidden",
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Accept ``[N]`` / ``[1, N]`` / ``[T, N]`` / ``[B, T, N]`` as ``[B, T, N]``.

    A bare ``[N]`` vector and a ``[1, N]`` row are the *same* one-token tap; a
    ``[T, N]`` block is a prefill booster tap over ``T`` tokens.  ``dim`` (the
    vessel hidden width) is checked when supplied, ``max_tokens`` only when a
    caller wants a cap -- a longer sequence is legal by default.
    """
    tensor = _as_float_tensor(hidden, name=name)
    layout = "batch"
    if tensor.dim() == 1:
        batched = tensor.reshape(1, 1, -1)
        layout = "vector"
    elif tensor.dim() == 2:
        batched = tensor.unsqueeze(0)
        layout = "sequence" if int(tensor.shape[0]) != 1 else "row"
    elif tensor.dim() == 3:
        batched = tensor
    else:
        raise ColdCloneError(
            f"{name} must be [N], [1, N], [T, N] or [B, T, N], got {tuple(tensor.shape)}"
        )
    if int(batched.shape[-1]) <= 0 or int(batched.shape[1]) <= 0:
        raise ColdCloneError(f"{name} has an empty axis: {tuple(tensor.shape)}")
    if dim is not None and int(batched.shape[-1]) != int(dim):
        raise ColdCloneError(
            f"{name} carries {int(batched.shape[-1])} hidden features, "
            f"this bank was built for {int(dim)}"
        )
    n_tokens = int(batched.shape[1])
    if max_tokens is not None and n_tokens > int(max_tokens):
        raise ColdCloneError(
            f"{name} has {n_tokens} tokens, above the cap of {int(max_tokens)}"
        )
    provenance = {
        "layout": layout,
        "input_shape": [int(v) for v in tensor.shape],
        "batch": int(batched.shape[0]),
        "n_tokens": n_tokens,
        "dim": int(batched.shape[-1]),
        "dtype": str(tensor.dtype),
    }
    return batched, provenance


def sequence_embedding(
    hidden: Any,
    *,
    mode: str = "mean",
    dim: int | None = None,
) -> torch.Tensor:
    """Pool a tap to one unit-norm key: ``[N]`` for a single sequence.

    ``mean`` is the L2-normalised mean over tokens; ``attention`` re-weights the
    tokens by their cosine to that mean before pooling (a soft "look at the
    informative tokens" pass that needs no trained parameters).  Batched taps
    return ``[B, N]``.
    """
    batched, _prov = normalize_hidden(hidden, dim=dim)
    if mode == "mean":
        pooled = batched.mean(dim=1)
    elif mode == "attention":
        centre = batched.mean(dim=1, keepdim=True)
        sims = torch.nn.functional.cosine_similarity(batched, centre, dim=-1)
        weights = torch.softmax(sims.to(torch.float32), dim=1).unsqueeze(-1)
        pooled = (weights.to(batched.dtype) * batched).sum(dim=1)
    else:
        raise ColdCloneError(f"unknown pooling mode {mode!r}, expected mean or attention")
    norm = pooled.norm(dim=-1, keepdim=True)
    pooled = torch.where(norm > 0, pooled / norm.clamp_min(1e-12), pooled)
    if int(pooled.shape[0]) == 1:
        return pooled[0]
    return pooled


def sequence_shapes(hidden: Any, *, dim: int | None = None) -> dict[str, Any]:
    """Shape summary for a tap, used verbatim in reports and test assertions."""
    _batched, provenance = normalize_hidden(hidden, dim=dim)
    return provenance


# --------------------------------------------------------------------------- #
# one cold slot
# --------------------------------------------------------------------------- #
def _coerce_int(value: Any, *, name: str) -> int:
    """Read a slot index out of whatever the caller's JSON carried.

    A prefill booster tap arrives over HTTP, so ``("L1", 3)`` and ``"1/3"`` are
    as common as ``(1, 3)``.  Accept those; refuse a bool and anything that is
    not a whole number, so a typo fails loudly instead of aliasing a slot.
    """
    if isinstance(value, bool) or value is None:
        raise ColdCloneError(f"{name} must be an integer, got {value!r}")
    if isinstance(value, int):
        return int(value)
    if isinstance(value, str):
        text = value.strip().lstrip("LlEe").strip()
        try:
            return int(text, 10)
        except ValueError as exc:
            raise ColdCloneError(f"{name} must be an integer, got {value!r}") from exc
    if isinstance(value, float) and float(value).is_integer():
        return int(value)
    raise ColdCloneError(f"{name} must be an integer, got {value!r}")


#: ``L1/E3``, ``L1E3`` and ``1/3`` all name layer 1 / expert 3 -- a browser or a
#: hand written config hands over any of them.  The grammar is "exactly two
#: numbers, with at least one non-digit between them", so a lone ``17`` stays
#: refused instead of silently aliasing a slot.
_SLOT_SPLIT = re.compile(r"\D+")


@dataclass(frozen=True)
class ColdSlot:
    """The base-vessel slot a clone stands in for."""

    layer: int
    expert_id: int

    @property
    def key(self) -> str:
        return f"L{int(self.layer)}/E{int(self.expert_id)}"

    def as_dict(self) -> dict[str, int]:
        return {"layer": int(self.layer), "expert_id": int(self.expert_id)}

    @classmethod
    def from_any(cls, raw: Any) -> "ColdSlot":
        """Take ``(layer, expert)``, ``[l, e]``, ``{"layer":..,"expert_id":..}``.

        Text forms are read as well: ``"L1/E3"``, ``"L1E3"``, ``"1/3"``.
        """
        if isinstance(raw, ColdSlot):
            return raw
        if isinstance(raw, Mapping):
            layer = raw.get("layer", raw.get("l"))
            expert = raw.get("expert_id", raw.get("expert", raw.get("e")))
            if layer is None or expert is None:
                raise ColdCloneError(f"cold slot mapping needs layer + expert_id, got {raw!r}")
            return cls(_coerce_int(layer, name="layer"), _coerce_int(expert, name="expert_id"))
        if isinstance(raw, (tuple, list)) and len(raw) == 2:
            return cls(
                _coerce_int(raw[0], name="layer"), _coerce_int(raw[1], name="expert_id")
            )
        if isinstance(raw, str) and "/" in raw:
            left, right = raw.split("/", 1)
            return cls(
                _coerce_int(left, name="layer"), _coerce_int(right, name="expert_id")
            )
        if isinstance(raw, str):
            parts = [row for row in _SLOT_SPLIT.split(raw.strip()) if row]
            if len(parts) == 2:
                return cls(int(parts[0]), int(parts[1]))
        raise ColdCloneError(f"cannot read a cold slot from {raw!r}")

    @staticmethod
    def normalize_list(rows: Iterable[Any] | None) -> list["ColdSlot"]:
        slots: list[ColdSlot] = []
        seen: set[str] = set()
        for raw in rows or ():
            slot = ColdSlot.from_any(raw)
            if slot.key in seen:
                continue
            seen.add(slot.key)
            slots.append(slot)
        return slots


# --------------------------------------------------------------------------- #
# region 1: the RW delta on the anchor hidden stream
# --------------------------------------------------------------------------- #
class AnchorRwAdapter(torch.nn.Module):
    """``h~ = h + alpha * up(down(h))`` -- strict identity while ``alpha == 0``.

    Identity is carried by the gate alone, and that is deliberate.  Zeroing
    ``up`` as well looks like belt-and-braces but silences both gradients at
    once::

        dL/dalpha = up(down(h)) . g   -> 0, because up is zero
        dL/dup    = alpha * (g kron down(h)) -> 0, because alpha is zero

    so a distilled clone never moves: measured on a finish step, ``loss_think``
    sat on the *same* 3.1441 for every step and the RW delta stayed at exactly
    zero, which is the quiet half of why a real 125B turn saw ``eval_cos`` walk
    down from -0.55 to -0.73 instead of up.  A LoRA gate works the other way
    round -- the scalar opens first, the matrices sharpen behind it -- which is
    what ``SdxlCondBridge`` does and why *it* trains.  So ``up`` is drawn from
    its own generator: the delta is still strictly zero while ``alpha == 0``,
    and the first step already has something to grow.
    """

    def __init__(
        self,
        dim: int,
        rank: int = DEFAULT_RANK,
        *,
        alpha: float = 0.0,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if dim <= 0 or rank <= 0:
            raise ValueError("dim and rank must be positive")
        self.dim = int(dim)
        self.rank = int(rank)
        self.seed = int(seed)
        self.down = torch.nn.Linear(self.dim, self.rank, bias=False)
        self.up = torch.nn.Linear(self.rank, self.dim, bias=False)
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        # ``nn.Linear``'s own spread, so the delta is a normal-sized residual
        # rather than a knife-edge; a local generator keeps the draw identical
        # whatever the global RNG was doing before this bank was built.
        torch.nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5), generator=generator)
        torch.nn.init.kaiming_uniform_(self.up.weight, a=math.sqrt(5), generator=generator)
        self.alpha = torch.nn.Parameter(torch.tensor(float(alpha)))

    def delta(self, hidden: torch.Tensor) -> torch.Tensor:
        feed = on_plane(hidden, self.down.weight)
        return self.alpha.to(feed.dtype) * self.up(self.down(feed))

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feed = on_plane(hidden, self.down.weight)
        d = self.delta(feed)
        # ``feed`` and not the caller's tensor: adding a delta that lives on the
        # module's plane to an activation that arrived on another one is exactly
        # the cross-device add torch refuses, and here it is the *sum* that has
        # to leave the adapter on the module plane.
        return feed + d, d

    def off(self) -> None:
        self.alpha.data.fill_(0.0)


# --------------------------------------------------------------------------- #
# region 2: the router-bias adapter
# --------------------------------------------------------------------------- #
class RouterBiasAdapter(torch.nn.Module):
    """Cosine router bias: fire clone ``i`` when ``cos(h, key_i)`` clears a gate.

    The base router is frozen and does not know these clones exist, so "which
    clone should answer this prompt" is decided here, cheaply, from one pooled
    key per clone.  ``sigmoid(gain * (cos - threshold))`` is used rather than a
    softmax: a softmax would always put *someone* near 1.0, which is exactly
    wrong for the "unrelated topic" case the gate exists for.
    """

    def __init__(
        self,
        n_slots: int,
        dim: int,
        *,
        gain: float = DEFAULT_ROUTER_GAIN,
        threshold: float = DEFAULT_ROUTER_THRESHOLD,
        seed: int = DEFAULT_SEED,
    ) -> None:
        super().__init__()
        if n_slots <= 0 or dim <= 0:
            raise ValueError("n_slots and dim must be positive")
        self.n_slots = int(n_slots)
        self.dim = int(dim)
        generator = torch.Generator()
        generator.manual_seed(int(seed))
        with torch.no_grad():
            random = torch.randn(self.n_slots, self.dim, generator=generator)
            self.keys = torch.nn.Parameter(random / random.norm(dim=-1, keepdim=True))
        self.gain = torch.nn.Parameter(torch.tensor(float(gain)))
        self.threshold = torch.nn.Parameter(torch.tensor(float(threshold)))

    def query(self, hidden: Any) -> torch.Tensor:
        batched, _prov = normalize_hidden(hidden, dim=self.dim)
        batched = batched.to(self.keys)
        pooled = batched.mean(dim=1)
        norm = pooled.norm(dim=-1, keepdim=True)
        return torch.where(norm > 0, pooled / norm.clamp_min(1e-12), pooled)

    def scores(self, hidden: Any) -> dict[str, torch.Tensor]:
        probe = self.query(hidden).to(self.keys.dtype)
        cos = probe @ self.keys.transpose(0, 1)
        gate = torch.sigmoid(self.gain.to(cos.dtype) * (cos - self.threshold.to(cos.dtype)))
        return {"cos": cos, "gates": gate}

    @torch.no_grad()
    def observe(self, index: int, hidden: Any, *, rate: float = 0.2) -> None:
        """Walk key ``index`` toward the activations this clone actually served."""
        row = int(index)
        if not 0 <= row < self.n_slots:
            raise ColdCloneError(f"router slot {row} outside 0..{self.n_slots - 1}")
        probe = self.query(hidden)[0].to(self.keys.dtype)
        mixed = (1.0 - float(rate)) * self.keys.data[row] + float(rate) * probe
        norm = mixed.norm()
        if float(norm) > 0:
            self.keys.data[row] = mixed / norm

    @torch.no_grad()
    def set_keys(self, rows: Sequence[Sequence[float]]) -> None:
        given = torch.as_tensor(rows, dtype=self.keys.dtype, device=self.keys.device).reshape(
            self.n_slots, self.dim
        )
        norm = given.norm(dim=-1, keepdim=True)
        self.keys.data = torch.where(norm > 0, given / norm.clamp_min(1e-12), given)


# --------------------------------------------------------------------------- #
# the bank
# --------------------------------------------------------------------------- #
class ColdExpertCloneBank(torch.nn.Module):
    """All cold clones, their condition projections and the router, as one object."""

    def __init__(
        self,
        cold_experts: Iterable[Any],
        *,
        anchor_dim: int = DEFAULT_ANCHOR_DIM,
        rank: int = DEFAULT_RANK,
        lora_rank: int | None = None,
        n_prompt_tokens: int = 77,
        prompt_dim: int = 2048,
        pooled_dim: int = 1280,
        n_latents: int = 64,
        latent_dim: int = 256,
        heads: int = 4,
        router_gain: float = DEFAULT_ROUTER_GAIN,
        router_threshold: float = DEFAULT_ROUTER_THRESHOLD,
        seed: int = DEFAULT_SEED,
        evolution_step: int = 0,
        guest_target: str = "unet_attn",
        bridge_alpha: float = 0.0,
        cond_bridge: str = SDXL_COND_BRIDGE,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        slots = ColdSlot.normalize_list(cold_experts)
        if not slots:
            raise ColdCloneError("a cold clone bank needs at least one (layer, expert) slot")
        self.anchor_dim = int(anchor_dim)
        self.rank = int(rank)
        self.lora_rank = int(lora_rank) if lora_rank is not None else int(rank)
        self.geometry = {
            "n_prompt_tokens": int(n_prompt_tokens),
            "prompt_dim": int(prompt_dim),
            "pooled_dim": int(pooled_dim),
            "n_latents": int(n_latents),
            "latent_dim": int(latent_dim),
            "heads": int(heads),
        }
        #: which conditioning projection each clone owns.  ``sdxl_cond`` is the
        #: Perceiver the bank has always built; the fork bridge of
        #: :mod:`xmoe_rw.fork_swiglu_bridge` is the other answer.  The name is
        #: written into every interface header, so a saved bank asks for the
        #: bridge it left behind instead of being rebuilt as something else.
        self.cond_bridge = str(cond_bridge or SDXL_COND_BRIDGE).strip()
        self.seed = int(seed)
        self.slots: list[ColdSlot] = slots
        self._index = {slot.key: i for i, slot in enumerate(slots)}
        self._rw_version = 0
        self._extra_meta = dict(extra_meta or {})

        self.anchor_rw = torch.nn.ModuleList(
            AnchorRwAdapter(
                self.anchor_dim, self.rank, alpha=bridge_alpha, seed=int(seed) + index
            )
            for index in range(len(slots))
        )
        self.interfaces = torch.nn.ModuleList(
            BidirectionalInterfaceLoRA(
                self.anchor_dim,
                int(prompt_dim),
                lora_rank=self.lora_rank,
                anchor_family=SourceFamily.QWEN,
                guest_family=SourceFamily.GPT_OSS,
                guest_kind=SlotKind.ITERATIVE_GEN,
                bridge=self._new_cond_bridge(bridge_alpha),
                guest_target=guest_target,
                evolution_step=int(evolution_step),
                extra_meta={"cold_slot": slot.key, **self._extra_meta},
            )
            for slot in slots
        )
        self.router = RouterBiasAdapter(
            len(slots),
            self.anchor_dim,
            gain=router_gain,
            threshold=router_threshold,
            seed=seed,
        )

    def _new_cond_bridge(self, alpha: float) -> torch.nn.Module:
        """The conditioning projection this bank was asked for.

        Both answers are built from the same ``geometry`` the bank already
        carries, so switching the backend never invents a width.  The Perceiver
        is the default and stays the default for every caller that does not ask;
        the fork bridge trades its cross-attention stages for a closed-form
        ridge on the empty-condition difference, and answers the face
        :class:`~xmoe_rw.interface_lora.SdxlCondBridge` already has.
        """
        if self.cond_bridge == FORK_BRIDGE_KIND:
            return ForkSwigluCondBridge(self.anchor_dim, alpha=float(alpha), **self.geometry)
        return SdxlCondBridge(self.anchor_dim, alpha=float(alpha), **self.geometry)

    # ------------------------------------------------------------------ identity
    @property
    def n_clones(self) -> int:
        return len(self.slots)

    @property
    def guest_dim(self) -> int:
        return int(self.geometry["prompt_dim"])

    @property
    def rw_version(self) -> int:
        return int(self._rw_version)

    def bump_version(self, *, step: int = 1) -> int:
        self._rw_version += int(step)
        return self.rw_version

    def slot_index(self, slot: Any) -> int:
        key = ColdSlot.from_any(slot).key
        try:
            return self._index[key]
        except KeyError as exc:
            raise ColdCloneError(
                f"slot {key} is not cloned by this bank (clones: "
                + ", ".join(s.key for s in self.slots)
                + ")"
            ) from exc

    def has_slot(self, slot: Any) -> bool:
        try:
            self.slot_index(slot)
            return True
        except ColdCloneError:
            return False

    def slots_for(self, slots: Iterable[Any] | None) -> list[int]:
        """Map a request down to clone indices; empty / ``None`` means all of them."""
        rows = list(slots or ())
        if not rows:
            return list(range(self.n_clones))
        return [self.slot_index(row) for row in rows]

    @property
    def plane_dtype(self) -> torch.dtype:
        for param in self.parameters():
            return param.dtype
        return torch.float32

    @property
    def plane_device(self) -> torch.device:
        for param in self.parameters():
            return param.device
        return torch.device("cpu")

    def param_bytes(self) -> int:
        return sum(int(p.numel()) * int(p.element_size()) for p in self.parameters())

    def trainable_parameters(self, slots: Iterable[Any] | None = None) -> list[torch.nn.Parameter]:
        """Every parameter a JIT step may write, for the given clones."""
        wanted = self.slots_for(slots)
        params: list[torch.nn.Parameter] = []
        for index in wanted:
            params.extend(self.anchor_rw[index].parameters())
            params.extend(self.interfaces[index].parameters())
        params.extend(self.router.parameters())
        return params

    def off(self, slots: Iterable[Any] | None = None) -> None:
        wanted = self.slots_for(slots)
        for index in wanted:
            self.anchor_rw[index].off()
            self.interfaces[index].off()

    # -------------------------------------------------------------------- forwards
    def route(self, hidden: Any) -> dict[str, Any]:
        """Router gates for one tap: which clones should fire, and how strongly."""
        scores = self.router.scores(hidden)
        gates = scores["gates"]
        active = [
            self.slots[i].key
            for i in range(self.n_clones)
            if float(gates[0, i].detach().item()) > 0.5
        ]
        primary = int(torch.argmax(gates[0], dim=-1).item())
        return {
            "gates": [float(v) for v in gates[0].detach().reshape(-1).tolist()],
            "cos": [float(v) for v in scores["cos"][0].detach().reshape(-1).tolist()],
            "primary": primary,
            "primary_slot": self.slots[primary].key,
            "active": active,
            "n_active": len(active),
            "max_gate": float(gates[0].detach().max().item()),
        }

    def condition(
        self,
        index: Any,
        hidden: Any,
        *,
        base: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_anchor_lora: bool = True,
        apply_guest_lora: bool = True,
    ) -> dict[str, Any]:
        """``h_pre`` (any layout) -> ``(hidden_tilde, prompt_embeds, pooled)``.

        The whole sequence goes to the bridge -- its learnable latent queries
        are what resample ``T -> 77`` tokens, so pooling first would throw the
        per-token structure away before the projection could use it.
        """
        clone = self.slot_index(index) if not isinstance(index, int) else int(index)
        if not 0 <= clone < self.n_clones:
            raise ColdCloneError(f"clone {clone} outside 0..{self.n_clones - 1}")
        batched, provenance = normalize_hidden(hidden, dim=self.anchor_dim)
        batched = batched.to(self.anchor_rw[clone].down.weight)
        hidden_tilde, rw_delta = self.anchor_rw[clone](batched)
        feed = hidden_tilde
        anchor_delta = torch.zeros(())
        if use_anchor_lora:
            feed, anchor_delta = self.interfaces[clone].apply_anchor(hidden_tilde)
        if base is not None:
            # A remembered teacher row is a *host* tensor as soon as it came off
            # disk, while the bridge that adds it lives on the card.
            base = (on_plane(base[0], feed), on_plane(base[1], feed))
        cond = self.interfaces[clone].bridge(feed, base=base)
        prompt_embeds = cond["prompt_embeds"]
        guest_delta = torch.zeros(())
        if apply_guest_lora:
            prompt_embeds, guest_delta = self.interfaces[clone].apply_guest(prompt_embeds)
        back = hidden_tilde
        if provenance["layout"] == "vector":
            back = hidden_tilde[0, 0]
        elif provenance["layout"] in ("sequence", "row"):
            back = hidden_tilde[0]
        return {
            "clone": clone,
            "slot": self.slots[clone].key,
            "hidden_tilde": back,
            "hidden_tilde_batched": hidden_tilde,
            "prompt_embeds": prompt_embeds,
            "pooled": cond["pooled"],
            "rw_delta_max_abs": float(rw_delta.detach().abs().max().item()),
            "anchor_delta_max_abs": float(anchor_delta.detach().abs().max().item())
            if anchor_delta.numel()
            else 0.0,
            "guest_delta_max_abs": float(guest_delta.detach().abs().max().item())
            if guest_delta.numel()
            else 0.0,
            "sequence": provenance,
            "cond_shape": [int(v) for v in prompt_embeds.shape],
            "pooled_shape": [int(v) for v in cond["pooled"].shape],
        }

    def initial_identity(self, hidden: Any, slots: Iterable[Any] | None = None) -> dict[str, Any]:
        """Prove an untrained clone changes *nothing*: deltas strictly zero.

        ``max_abs_delta`` is compared against ``0.0`` exactly, not against a
        tolerance -- an untrained pass multiplies by a literal zero, so anything
        else would be a real bug.
        """
        wanted = self.slots_for(slots)
        rows: list[dict[str, Any]] = []
        worst_delta = 0.0
        worst_cond = 0.0
        worst_pooled = 0.0
        for index in wanted:
            out = self.condition(index, hidden)
            given = on_plane(_as_float_tensor(hidden), out["hidden_tilde"])
            delta = float((out["hidden_tilde"] - given).abs().max().item())
            cond_max = float(out["prompt_embeds"].detach().abs().max().item())
            pooled_max = float(out["pooled"].detach().abs().max().item())
            worst_delta = max(worst_delta, delta)
            worst_cond = max(worst_cond, cond_max)
            worst_pooled = max(worst_pooled, pooled_max)
            rows.append(
                {
                    "clone": index,
                    "slot": self.slots[index].key,
                    "max_abs_delta": delta,
                    "cond_max_abs": cond_max,
                    "pooled_max_abs": pooled_max,
                    "cond_shape": out["cond_shape"],
                    "pooled_shape": out["pooled_shape"],
                }
            )
        return {
            "max_abs_delta": worst_delta,
            "cond_max_abs": worst_cond,
            "pooled_max_abs": worst_pooled,
            "exact_identity": worst_delta == 0.0 and worst_cond == 0.0 and worst_pooled == 0.0,
            "sequence": sequence_shapes(hidden, dim=self.anchor_dim),
            "clones": rows,
        }

    def observe(self, index: Any, hidden: Any, *, rate: float = 0.2) -> None:
        clone = self.slot_index(index) if not isinstance(index, int) else int(index)
        self.router.observe(clone, hidden, rate=rate)

    def report(self) -> dict[str, Any]:
        return {
            "format": COLD_CLONE_FORMAT,
            "n_clones": self.n_clones,
            "slots": [slot.as_dict() for slot in self.slots],
            "slot_keys": [slot.key for slot in self.slots],
            "anchor_dim": self.anchor_dim,
            "rank": self.rank,
            "lora_rank": self.lora_rank,
            "geometry": dict(self.geometry),
            "cond_bridge": self.cond_bridge,
            "rw_version": self.rw_version,
            "dtype": TAG_BY_DTYPE.get(self.plane_dtype, str(self.plane_dtype)),
            "param_bytes": self.param_bytes(),
            "router": {
                "gain": float(self.router.gain.detach().item()),
                "threshold": float(self.router.threshold.detach().item()),
                "n_keys": int(self.router.n_slots),
            },
            "alpha": [float(a.alpha.detach().item()) for a in self.anchor_rw],
            "bridge_alpha": [
                float(i.bridge.alpha.detach().item()) for i in self.interfaces
            ],
        }

    # ------------------------------------------------------------- serialization
    @staticmethod
    def _prefix(clone: int) -> str:
        return f"clone.{clone:02d}."

    def compat_hash(self) -> str:
        blob = json.dumps(
            {
                "format": COLD_CLONE_FORMAT,
                "anchor_dim": self.anchor_dim,
                "rank": self.rank,
                "lora_rank": self.lora_rank,
                "geometry": self.geometry,
                "slots": [slot.as_dict() for slot in self.slots],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def _tensor_payload(self) -> dict[str, torch.Tensor]:
        payload: dict[str, torch.Tensor] = {}
        for clone in range(self.n_clones):
            head = self._prefix(clone)
            for name, value in self.anchor_rw[clone].state_dict().items():
                payload[f"{head}anchor_rw.{name}"] = _host_copy(value)
            for name, value in self.interfaces[clone]._tensor_payload().items():
                payload[f"{head}iface.{name}"] = value
        for name, value in self.router.state_dict().items():
            payload[f"router.{name}"] = _host_copy(value)
        return payload

    def tensor_payload(self) -> dict[str, torch.Tensor]:
        """The same table :meth:`save` writes, handed back as a plain dict.

        A pool slot stores exactly these tensors, so
        ``pool.put_weights(bank.tensor_payload())`` and
        ``bank.apply_tensor_payload(pool.get_weights(...))`` are one round trip
        with no third format in between.
        """
        return dict(self._tensor_payload())

    def apply_tensor_payload(
        self, tensors: Mapping[str, Any], *, strict: bool = False
    ) -> dict[str, int]:
        """Copy a saved tensor table into *this* bank, in place.

        :meth:`load` builds a whole new bank from a file, which is the right
        thing when the geometry may differ and the wrong thing when a warm fork
        wants to start tonight's clone from a remembered one: rebuilding would
        throw away the slot set, the optimizer state and the plane this bank is
        already sitting on.  Here the tensors are copied through
        ``load_state_dict`` instead, so the device and dtype of the live
        parameters never move and only the names the caller handed over change.
        """
        given = {str(name): value for name, value in dict(tensors or {}).items()}
        if not given:
            return {"anchor_rw": 0, "iface": 0, "router": 0, "ignored": 0}
        mine = set(self._tensor_payload())
        unknown = sorted(set(given) - mine)
        if strict and unknown:
            raise ColdCloneError(
                "tensor table does not belong to this bank: unexpected="
                + ", ".join(unknown[:8])
            )
        counts = {"anchor_rw": 0, "iface": 0, "router": 0, "ignored": len(unknown)}
        for clone in range(self.n_clones):
            head = self._prefix(clone)
            anchor_state = {
                name[len(f"{head}anchor_rw.") :]: value
                for name, value in given.items()
                if name.startswith(f"{head}anchor_rw.")
            }
            if anchor_state:
                self.anchor_rw[clone].load_state_dict(anchor_state, strict=False)
                counts["anchor_rw"] += len(anchor_state)
            iface_tensors = {
                name[len(f"{head}iface.") :]: value
                for name, value in given.items()
                if name.startswith(f"{head}iface.")
            }
            if not iface_tensors:
                continue
            # The coactivation rows are not parameters, so ``load_state_dict``
            # alone would drop them; ``load`` rebuilds the index from those rows
            # plus the interface's own header, and so does this.
            #
            # A name is not enough to be the same tensor.  ``load_state_dict``
            # raises on a size mismatch even under ``strict=False``, and a warm
            # fork inherits across whatever the remembered bank happened to be
            # built with -- a different conditioning bridge, a different ridge
            # capacity -- so rows that do not fit are left where they are.
            mine = dict(self.interfaces[clone].state_dict())
            own = {
                name: value
                for name, value in iface_tensors.items()
                if name in mine
                and tuple(mine[name].shape) == tuple(getattr(value, "shape", ()))
            }
            self.interfaces[clone].coactivation = CoactivationIndex.from_tensor_dict(
                iface_tensors, self.interfaces[clone].coactivation.export_meta()
            )
            self.interfaces[clone].load_state_dict(own, strict=False)
            counts["iface"] += len(iface_tensors)
        router_state = {
            name[len("router.") :]: value
            for name, value in given.items()
            if name.startswith("router.")
        }
        if router_state:
            self.router.load_state_dict(router_state, strict=False)
            counts["router"] += len(router_state)
        return counts

    def _metadata_blob(self) -> dict[str, str]:
        return {
            "xmoe_rw.cold_clone": json.dumps(
                {
                    "format": COLD_CLONE_FORMAT,
                    "anchor_dim": self.anchor_dim,
                    "rank": self.rank,
                    "lora_rank": self.lora_rank,
                    "geometry": dict(self.geometry),
                    "slots": [slot.as_dict() for slot in self.slots],
                    "rw_version": self.rw_version,
                    "dtype": TAG_BY_DTYPE.get(self.plane_dtype, "F32"),
                    "seed": self.seed,
                    "cond_bridge": self.cond_bridge,
                    "router": {
                        "gain": float(self.router.gain.detach().item()),
                        "threshold": float(self.router.threshold.detach().item()),
                    },
                    "interfaces": [iface.meta.as_dict() for iface in self.interfaces],
                    "coactivation": [
                        iface.coactivation.export_meta() for iface in self.interfaces
                    ],
                    "extra": dict(self._extra_meta),
                },
                sort_keys=True,
            ),
            "xmoe_rw.compat_hash": self.compat_hash(),
            "xmoe_rw.regions": json.dumps(
                sorted({name.split(".")[0] for name in self._tensor_payload()}), sort_keys=True
            ),
        }

    def save(self, path: str | Path | None = None, *, atomic: bool = True) -> Path:
        """Write the whole bank to exactly one ``.safetensors`` (temp -> rename)."""
        target = Path(path) if path is not None else Path(R_STATE_FILENAME)
        if target.suffix != ".safetensors":
            raise ColdCloneError(f"bank file must end in .safetensors, got {target.name!r}")
        payload = self._tensor_payload()
        metadata = self._metadata_blob()
        target.parent.mkdir(parents=True, exist_ok=True)
        if not atomic:
            save_file(payload, str(target), metadata=metadata)
            return target
        staging = target.parent / f".{target.stem}.{os.getpid()}.tmp"
        try:
            save_file(payload, str(staging), metadata=metadata)
            os.replace(str(staging), str(target))
        finally:
            if staging.exists():
                staging.unlink()
        return target

    @classmethod
    def header(cls, path: str | Path) -> dict[str, Any]:
        """Read only the header (metadata + tensor table), never the weight bytes."""
        source = Path(path)
        with safe_open(str(source), framework="pt") as handle:
            metadata = dict(handle.metadata() or {})
            names = sorted(handle.keys())
            shapes = {name: list(handle.get_slice(name).get_shape()) for name in names}
        blob = metadata.get("xmoe_rw.cold_clone")
        if not blob:
            raise ColdCloneError(
                f"{source.name} carries no xmoe_rw.cold_clone header; it is not a cold clone bank"
            )
        row = json.loads(blob)
        if row.get("format") != COLD_CLONE_FORMAT:
            raise ColdCloneError(
                f"{source.name} is format {row.get('format')!r}, this engine writes {COLD_CLONE_FORMAT!r}"
            )
        return {"file": source.name, "meta": row, "tensor_names": names, "shapes": shapes,
                "n_tensors": len(names), "compat_hash": metadata.get("xmoe_rw.compat_hash", "")}

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expect: Mapping[str, Any] | None = None,
        strict: bool = True,
        dtype: str | torch.dtype | None = None,
    ) -> "ColdExpertCloneBank":
        """Rebuild a bank from one file: header check first, then the tensors."""
        source = Path(path)
        with safe_open(str(source), framework="pt") as handle:
            metadata = dict(handle.metadata() or {})
            names = sorted(handle.keys())
            tensors = {name: handle.get_tensor(name) for name in names}
        blob = metadata.get("xmoe_rw.cold_clone")
        if not blob:
            raise ColdCloneError(f"{source.name} has no cold clone header")
        row = json.loads(blob)
        if row.get("format") != COLD_CLONE_FORMAT:
            raise ColdCloneError(f"{source.name} is format {row.get('format')!r}")
        geometry = dict(row.get("geometry") or {})
        # A file says which conditioning projection it was written from, and the
        # bridge is part of the shape: rebuild a fork bank with a Perceiver and
        # every solved ridge row in it would simply be dropped as unknown.
        stored_ifaces = row.get("interfaces") or []
        bridge_kind = row.get("cond_bridge") or (
            str((stored_ifaces[0] or {}).get("bridge_kind", "")) if stored_ifaces else ""
        )
        bank = cls(
            row.get("slots") or [],
            anchor_dim=int(row.get("anchor_dim", DEFAULT_ANCHOR_DIM)),
            rank=int(row.get("rank", DEFAULT_RANK)),
            lora_rank=int(row["lora_rank"]) if row.get("lora_rank") is not None else None,
            n_prompt_tokens=int(geometry.get("n_prompt_tokens", 77)),
            prompt_dim=int(geometry.get("prompt_dim", 2048)),
            pooled_dim=int(geometry.get("pooled_dim", 1280)),
            n_latents=int(geometry.get("n_latents", 64)),
            latent_dim=int(geometry.get("latent_dim", 256)),
            heads=int(geometry.get("heads", 4)),
            router_gain=float((row.get("router") or {}).get("gain", DEFAULT_ROUTER_GAIN)),
            router_threshold=float(
                (row.get("router") or {}).get("threshold", DEFAULT_ROUTER_THRESHOLD)
            ),
            seed=int(row.get("seed", DEFAULT_SEED)),
            cond_bridge=str(bridge_kind or SDXL_COND_BRIDGE),
            extra_meta=row.get("extra"),
        )
        expected = {"anchor_dim": bank.anchor_dim, "rank": bank.rank}
        for key, want in (expect or {}).items():
            expected[key] = want
        for clone, iface_row in enumerate(row.get("interfaces") or []):
            problems = verify_compat(iface_row, None)
            if problems and strict:
                raise ColdCloneError(
                    f"clone {clone} interface header is not loadable: " + "; ".join(problems)
                )
        wanted = {k for k in bank._tensor_payload()}
        if strict:
            missing = sorted(wanted - set(tensors))
            unexpected = sorted(set(tensors) - wanted)
            if missing or unexpected:
                raise ColdCloneError(
                    f"{source.name} tensor table mismatch: missing={missing[:8]} "
                    f"unexpected={unexpected[:8]}"
                )
        for clone in range(bank.n_clones):
            head = bank._prefix(clone)
            anchor_state = {
                name[len(f"{head}anchor_rw."):]: tensors[name]
                for name in tensors
                if name.startswith(f"{head}anchor_rw.")
            }
            bank.anchor_rw[clone].load_state_dict(anchor_state, strict=strict)
            iface_tensors = {
                name[len(f"{head}iface."):]: tensors[name]
                for name in tensors
                if name.startswith(f"{head}iface.")
            }
            coact_meta = row.get("coactivation") or []
            try:
                coact = coact_meta[clone] if clone < len(coact_meta) else {}
            except TypeError:  # pragma: no cover - defensive
                coact = {}
            if not isinstance(coact, dict):
                coact = {}
            bank.interfaces[clone].coactivation = CoactivationIndex.from_tensor_dict(
                iface_tensors, coact
            )
            own = {
                name: value
                for name, value in iface_tensors.items()
                if name in bank.interfaces[clone].state_dict()
            }
            bank.interfaces[clone].load_state_dict(own, strict=strict)
            stored = row.get("interfaces") or []
            if clone < len(stored):
                bank.interfaces[clone].meta.bridge_kind = stored[clone].get(
                    "bridge_kind", bank.interfaces[clone].bridge_kind
                )
        router_state = {
            name[len("router."):]: tensors[name]
            for name in tensors
            if name.startswith("router.")
        }
        bank.router.load_state_dict(router_state, strict=strict)
        bank._rw_version = int(row.get("rw_version", 0))
        tag = dtype if dtype is not None else row.get("dtype", "F32")
        bank.to(DTYPE_BY_TAG.get(str(tag).upper(), torch.float32))
        return bank

    def verify_against(self, other: Mapping[str, Any]) -> list[str]:
        problems: list[str] = []
        for key in ("anchor_dim", "rank", "lora_rank"):
            want = other.get(key)
            if want is not None and int(want) != int(getattr(self, key)):
                problems.append(f"{key}={getattr(self, key)} but the caller needs {want}")
        for key, want in (other.get("geometry") or {}).items():
            got = self.geometry.get(key)
            if got is not None and int(want) != int(got):
                problems.append(f"geometry.{key}={got} but the caller needs {want}")
        want_slots = other.get("slot_keys") or other.get("slots")
        if want_slots:
            got_keys = [slot.key for slot in self.slots]
            mine = sorted(got_keys)
            theirs = sorted(
                slot.key if isinstance(slot, ColdSlot) else ColdSlot.from_any(slot).key
                for slot in want_slots
            )
            if mine != theirs:
                problems.append(f"slots={got_keys} but the caller needs {theirs}")
        return problems


def _host_copy(value: torch.Tensor) -> torch.Tensor:
    """``save_file`` only takes host tensors; floats widen to f32 (exact)."""
    tensor = value.detach()
    if tensor.is_floating_point():
        tensor = tensor.to(torch.float32)
    return tensor.cpu().clone().contiguous()


__all__ = [
    "AnchorRwAdapter",
    "COLD_CLONE_FORMAT",
    "ColdCloneError",
    "ColdExpertCloneBank",
    "ColdSlot",
    "DEFAULT_ANCHOR_DIM",
    "DEFAULT_RANK",
    "DEFAULT_ROUTER_GAIN",
    "DEFAULT_ROUTER_THRESHOLD",
    "MAX_PRE_TAP_TOKENS",
    "R_STATE_FILENAME",
    "RouterBiasAdapter",
    "normalize_hidden",
    "on_plane",
    "sequence_embedding",
    "sequence_shapes",
]
