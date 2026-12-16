"""Single-file bidirectional interface LoRA.

An interface model here is not "a LoRA file" in the upstream sense.  It is one
``.safetensors`` container that carries *every* piece of the coupling between the
anchor (Qwen) and a guest module:

* ``anchor_lora.*``  -- interference with the anchor's own hidden stream;
* ``bridge.*``       -- the cross-space transform plus its residual gate;
* ``guest_lora.*``   -- interference with the *other* model (Dense FFN, MoE
  expert, SDXL UNet cross-attention ...);
* ``coactivation.*`` -- the sparse ``W_assoc`` firing-association table.

Hard rule: those four regions and the compatibility ``__metadata__`` always live
in exactly one file.  Sidecar ``.json`` dumps are forbidden, because a partially
upgraded interface (weights evolved, association table stale) is worse than no
interface at all -- the evolution loop rewrites the file as a unit.

Every region starts at the exact identity: ``anchor_lora`` / ``guest_lora`` have a
zeroed B matrix, the bridge gate ``alpha`` starts at zero, so before any training
neither the anchor nor the guest sees a single bit of difference.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn as nn
from safetensors.torch import save_file
from safetensors import safe_open

from .coactivation import CoactivationIndex
from .fork_swiglu_bridge import BRIDGE_KIND as FORK_BRIDGE_KIND
from .fork_swiglu_bridge import ForkSwigluCondBridge, bridge_from_row
from .slot_abi import SlotKind, SourceFamily

FORMAT_VERSION = "xmoe.if_lora.1"
DTYPE_BY_NAME = {"f32": torch.float32, "i64": torch.int64, "f64": torch.float64}
NAME_BY_DTYPE = {torch.float32: "F32", torch.int64: "I64", torch.float64: "F64"}

GUEST_TARGETS = ("dense_ffn", "moe_expert", "unet_attn", "iterative_gen")

#: What ``bridge_kind`` says about the conditioning projection a header carries.
#: ``sdxl_cond`` is the Perceiver that resamples a hidden stream into token
#: slots; ``zero_init`` means there is no conditioning projection at all, only
#: the anchor<->guest pair.  A third answer -- the closed-form fork bridge --
#: names itself in :mod:`xmoe_rw.fork_swiglu_bridge`, so this file never has to
#: learn it: ``cond_bridge_kind`` reads the name straight off the module.
SDXL_COND_BRIDGE = "sdxl_cond"
ZERO_INIT_BRIDGE = "zero_init"


class InterfaceError(RuntimeError):
    """Base class for interface-LoRA failures."""


class IncompatibleInterfaceError(InterfaceError):
    """Raised before loading when a file does not match the model pair."""


# --------------------------------------------------------------------------- #
# region modules
# --------------------------------------------------------------------------- #
class AnchorLoRAAdapter(nn.Module):
    """Low-rank interference with the anchor (Qwen) hidden stream.

    ``B`` is zero-initialised, so ``forward`` returns the input unchanged and the
    delta is exactly ``0.0`` until training touches it.
    """

    def __init__(self, dim: int, rank: int = 8, *, scale: float = 1.0) -> None:
        super().__init__()
        if dim <= 0 or rank <= 0:
            raise ValueError("dim and rank must be positive")
        self.dim = int(dim)
        self.rank = int(rank)
        self.down = nn.Linear(self.dim, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.dim, bias=False)
        nn.init.zeros_(self.up.weight)
        self.gate = nn.Parameter(torch.tensor(float(scale)))

    def delta(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.gate * self.up(self.down(hidden))

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.delta(hidden)
        return hidden + d, d

    def off(self) -> None:
        self.gate.data.fill_(0.0)


class GuestLoRAAdapter(nn.Module):
    """Interference with the *guest* side, so the coupling is bidirectional.

    ``target`` records which kind of guest tensor the adapter was fitted onto;
    the zero-init ``up`` matrix keeps the guest bit-identical until trained.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int | None = None,
        rank: int = 8,
        *,
        target: str = "dense_ffn",
        scale: float = 1.0,
    ) -> None:
        super().__init__()
        if in_dim <= 0:
            raise ValueError("in_dim must be positive")
        target = str(target).strip().lower()
        if target not in GUEST_TARGETS:
            raise ValueError(f"target must be one of {GUEST_TARGETS}, got {target!r}")
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim) if out_dim is not None else int(in_dim)
        self.rank = int(rank)
        self.target = target
        self.down = nn.Linear(self.in_dim, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.out_dim, bias=False)
        nn.init.zeros_(self.up.weight)
        self.gate = nn.Parameter(torch.tensor(float(scale)))

    def delta(self, guest_act: torch.Tensor) -> torch.Tensor:
        return self.gate * self.up(self.down(guest_act))

    def forward(self, guest_act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.delta(guest_act)
        return guest_act + d, d

    def off(self) -> None:
        self.gate.data.fill_(0.0)


class ZeroInitCrossBridge(nn.Module):
    """Anchor-space <-> guest-space projections behind an ``alpha = 0`` gate.

    ``P`` maps anchor hidden states into the guest space, ``Q`` maps a guest
    activation back into the anchor space.  Both are randomly initialised (they
    are meant to be *refined* by :func:`procrustes_initialize`, not learned from
    scratch), but the residual gate ``alpha`` starts at exactly zero so the
    anchor output is untouched before training.
    """

    def __init__(self, dim_anchor: int, dim_guest: int, *, alpha: float = 0.0) -> None:
        super().__init__()
        if dim_anchor <= 0 or dim_guest <= 0:
            raise ValueError("bridge dims must be positive")
        self.dim_anchor = int(dim_anchor)
        self.dim_guest = int(dim_guest)
        self.proj_in = nn.Linear(self.dim_anchor, self.dim_guest, bias=False)
        self.proj_out = nn.Linear(self.dim_guest, self.dim_anchor, bias=False)
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))

    def to_guest(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.proj_in(hidden)

    def to_anchor(self, guest_act: torch.Tensor) -> torch.Tensor:
        return self.proj_out(guest_act)

    def forward(
        self, hidden: torch.Tensor, guest_act: torch.Tensor | None = None
    ) -> dict[str, Any]:
        projected = self.to_guest(hidden)
        source = projected if guest_act is None else guest_act
        delta = self.alpha * self.to_anchor(source)
        return {"hidden_out": hidden + delta, "delta": delta, "guest_input": projected}

    def off(self) -> None:
        self.alpha.data.fill_(0.0)


class PerceiverCondCrossAttention(nn.Module):
    """Latent-query cross attention: ``n_queries`` learnable slots read ``context``."""

    def __init__(self, query_dim: int, context_dim: int, out_dim: int, heads: int = 4) -> None:
        super().__init__()
        if query_dim % heads or out_dim % heads:
            raise ValueError("query_dim and out_dim must be divisible by heads")
        self.head_dim_q = query_dim // heads
        self.head_dim_o = out_dim // heads
        self.heads = heads
        self.norm_query = nn.LayerNorm(query_dim)
        self.norm_context = nn.LayerNorm(context_dim)
        self.to_q = nn.Linear(query_dim, query_dim, bias=False)
        self.to_k = nn.Linear(context_dim, query_dim, bias=False)
        self.to_v = nn.Linear(context_dim, out_dim, bias=False)
        self.to_out = nn.Linear(out_dim, out_dim, bias=False)

    def forward(self, queries: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q = self.to_q(self.norm_query(queries))
        k = self.to_k(self.norm_context(context))
        v = self.to_v(self.norm_context(context))
        b, nq, hd = q.shape[0], q.shape[1], self.head_dim_q
        q = q.view(b, nq, self.heads, hd).transpose(1, 2)
        k = k.view(b, k.shape[1], self.heads, self.head_dim_q).transpose(1, 2)
        v = v.view(b, v.shape[1], self.heads, self.head_dim_o).transpose(1, 2)
        ctx = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(hd), dim=-1)
        out = (ctx @ v).transpose(1, 2).reshape(b, nq, -1)
        return self.to_out(out)


class SdxlCondBridge(nn.Module):
    """Qwen hidden states -> SDXL Cross-Attention conditioning.

    Variable length ``h`` of shape ``[B, L, D_anchor]`` becomes the pair
    ``prompt_embeds [B, 77, 2048]`` plus ``pooled [B, 1280]`` through two
    Perceiver stages (hidden -> latents -> 77 token slots) and a pooled head.

    Two gates control the coupling:

    * ``alpha`` -- the residual gate on the *generated* conditioning; at ``0`` the
      outputs are strictly zero tensors, which is what "CLIP removed, interface
      not yet trained" looks like downstream;
    * ``deform_gain`` -- scales an upstream residual deformation block that lets
      training re-shape the frozen anchor features without touching the anchor
      weights themselves.
    """

    def __init__(
        self,
        dim_anchor: int,
        *,
        n_prompt_tokens: int = 77,
        prompt_dim: int = 2048,
        pooled_dim: int = 1280,
        n_latents: int = 64,
        latent_dim: int = 256,
        heads: int = 4,
        alpha: float = 0.0,
    ) -> None:
        super().__init__()
        if dim_anchor <= 0:
            raise ValueError("dim_anchor must be positive")
        self.dim_anchor = int(dim_anchor)
        self.n_prompt_tokens = int(n_prompt_tokens)
        self.prompt_dim = int(prompt_dim)
        self.pooled_dim = int(pooled_dim)
        self.n_latents = int(n_latents)
        self.latent_dim = int(latent_dim)
        self.latent_queries = nn.Parameter(torch.randn(self.n_latents, self.latent_dim) * 0.02)
        self.stage1 = PerceiverCondCrossAttention(self.latent_dim, self.dim_anchor, self.latent_dim, heads)
        self.stage2 = PerceiverCondCrossAttention(self.latent_dim, self.latent_dim, self.prompt_dim, heads)
        self.token_queries = nn.Parameter(
            torch.randn(self.n_prompt_tokens, self.latent_dim) * 0.02
        )
        self.pooled_norm = nn.LayerNorm(self.dim_anchor)
        self.pooled_head = nn.Linear(self.dim_anchor, self.pooled_dim, bias=False)
        self.deform = nn.Linear(self.dim_anchor, self.dim_anchor, bias=False)
        nn.init.zeros_(self.deform.weight)
        self.deform_gain = nn.Parameter(torch.tensor(0.0))
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))

    def deform_context(self, hidden: torch.Tensor) -> torch.Tensor:
        """Upstream residual deformation; identity while ``deform_gain == 0``."""
        return hidden + torch.tanh(self.deform_gain) * self.deform(hidden)

    def deltas(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = self.deform_context(hidden)
        lat = self.latent_queries.unsqueeze(0).expand(ctx.shape[0], -1, -1)
        lat = self.stage1(lat, ctx)
        tokens = self.token_queries.unsqueeze(0).expand(ctx.shape[0], -1, -1)
        pe_delta = self.stage2(tokens, lat)
        pooled_in = self.pooled_norm(ctx).mean(dim=1)
        pooled_delta = self.pooled_head(pooled_in)
        return pe_delta, pooled_delta

    def forward(
        self,
        hidden: torch.Tensor,
        base: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        pe_delta, pooled_delta = self.deltas(hidden)
        gate = self.alpha
        pe = gate * pe_delta
        pooled = gate * pooled_delta
        if base is not None:
            pe = base[0] + pe
            pooled = base[1] + pooled
        return {
            "prompt_embeds": pe,
            "pooled": pooled,
            "prompt_embeds_delta": gate * pe_delta,
            "pooled_delta": gate * pooled_delta,
        }

    def off(self) -> None:
        self.alpha.data.fill_(0.0)


def is_cond_bridge(module: Any) -> bool:
    """True for any module that answers ``forward(hidden) -> cond pair``.

    The Perceiver bridge and the closed-form fork bridge have the same face --
    a gate on top of a ``prompt_embeds`` / ``pooled`` pair -- so the sites below
    ask what a module *answers* rather than which class it was built from.  A
    new bridge opts in with one class attribute; nothing here has to learn its
    name, and a bridge that opts out stays on the ``guest_act`` path unchanged.
    """
    return isinstance(module, SdxlCondBridge) or bool(
        getattr(module, "cond_bridge_marker", False)
    )


def cond_bridge_kind(module: Any) -> str:
    """The ``bridge_kind`` a header must carry so ``load`` rebuilds this module.

    A header that names the bridge is the only reason a file can come back as
    the same object it left: the geometry alone cannot tell a Perceiver from a
    ridge, and guessing wrong would silently drop a solved closed form.
    """
    if module is None:
        return ZERO_INIT_BRIDGE
    if isinstance(module, SdxlCondBridge):
        return SDXL_COND_BRIDGE
    if bool(getattr(module, "cond_bridge_marker", False)):
        return str(getattr(module, "BRIDGE_KIND", "") or FORK_BRIDGE_KIND)
    return ZERO_INIT_BRIDGE


# --------------------------------------------------------------------------- #
# Procrustes / least-squares space alignment
# --------------------------------------------------------------------------- #
def _as_2d(feats: Any) -> torch.Tensor:
    tensor = feats if isinstance(feats, torch.Tensor) else torch.as_tensor(feats)
    tensor = tensor.detach().to(torch.float32)
    if tensor.dim() == 3:
        tensor = tensor.reshape(-1, tensor.shape[-1])
    elif tensor.dim() != 2:
        raise ValueError("features must be [N, D] or [B, L, D]")
    return tensor


def procrustes_initialize(
    anchor_feats: Any,
    guest_feats: Any,
    *,
    scale: bool = True,
    ridge: float = 0.0,
    center: bool = False,
    reflect: bool = False,
) -> dict[str, Any]:
    """Rough cross-space alignment without any gradient training.

    Equal dimensions use the orthogonal Procrustes closed form ``R = U V^T`` from
    the SVD of ``X^T Y``; the sign of ``det R`` is left free by default because a
    bridge projection gains nothing from forbidding an improper rotation (pass
    ``reflect=True`` for the strict Kabsch-Umeyama proper-rotation variant).  The
    gain is always the exact least-squares scale for the chosen rotation.  Different
    dimensions fall back to a ridge least-squares map, which is what a rectangular
    bridge projection needs.  The result carries the residual *before* and *after*
    so a caller can verify the bridge really started closer instead of trusting a
    magic number; ``baseline`` names the reference used for "before" (identity
    alignment when the two spaces already share a dimension, otherwise the
    per-feature mean).
    """
    anchor = _as_2d(anchor_feats)
    guest = _as_2d(guest_feats)
    if anchor.shape[0] != guest.shape[0]:
        raise ValueError("anchor and guest features need the same sample count")
    n = anchor.shape[0]

    offset = torch.zeros(anchor.shape[1], device=anchor.device, dtype=anchor.dtype)
    x = guest - guest.mean(dim=0) if center else guest
    y = anchor - anchor.mean(dim=0) if center else anchor
    # The ridge / rectangular branch solves for a map that already folds the
    # scale in, so its reported gain is 1.0; pre-setting it here keeps the key
    # defined for every path instead of only the square-Procrustes one.
    gain = 1.0

    if x.shape[1] == y.shape[1] and not ridge:
        u, s, vh = torch.linalg.svd(x.T @ y)
        # H = U S V^T  =>  unconstrained orthogonal optimum is R = U V^T.
        rot = u @ vh
        if reflect:
            reflection = float(torch.sign(torch.linalg.det(rot)))
            if reflection < 0.0:
                u = u.clone()
                u[:, -1] = u[:, -1] * reflection
                rot = u @ vh
        probe = x @ rot
        denom = float((probe * probe).sum())
        gain = (float((y * probe).sum()) / denom) if (scale and denom) else 1.0
        rot = rot * gain
        mapped = x @ rot
        baseline = "identity_alignment"
        method = "procrustes_kabsch" if reflect else "procrustes_free"
    else:
        gram = x.transpose(0, 1) @ x
        eye = torch.eye(x.shape[1], device=x.device, dtype=x.dtype) * float(ridge or 0.0)
        rot = torch.linalg.solve(gram + eye, x.transpose(0, 1) @ y)
        mapped = x @ rot
        baseline = "identity_alignment" if x.shape[1] == y.shape[1] else "feature_mean"
        method = "ridge_lstsq"

    if center:
        mapped = mapped + anchor.mean(dim=0)
        offset = anchor.mean(dim=0) - guest.mean(dim=0) @ rot

    if baseline == "identity_alignment":
        before = float((anchor - guest).pow(2).mean())
    else:
        before = float((anchor - anchor.mean(dim=0)).pow(2).mean())
    after = float((anchor - mapped).pow(2).mean())
    return {
        "transform": rot,
        "offset": offset,
        "gain": float(gain),
        "method": method,
        "residual_before": before,
        "residual_after": after,
        "baseline": baseline,
        "dim_guest": int(guest.shape[1]),
        "dim_anchor": int(anchor.shape[1]),
        "n_samples": int(n),
    }


# --------------------------------------------------------------------------- #
# the unified interface model
# --------------------------------------------------------------------------- #
@dataclass
class InterfaceMeta:
    format_version: str = FORMAT_VERSION
    anchor_family: str = "qwen"
    anchor_dim: int = 0
    guest_family: str = "unknown"
    guest_kind: str = "moe_expert"
    guest_dim: int = 0
    lora_rank: int = 8
    bridge_kind: str = ZERO_INIT_BRIDGE
    evolution_step: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def compat_rows(self) -> dict[str, Any]:
        """The subset of fields that must match for a file to be loadable."""
        return {
            "format_version": self.format_version,
            "anchor_family": self.anchor_family,
            "anchor_dim": int(self.anchor_dim),
            "guest_family": self.guest_family,
            "guest_kind": self.guest_kind,
            "guest_dim": int(self.guest_dim),
            "lora_rank": int(self.lora_rank),
            "bridge_kind": self.bridge_kind,
        }

    def as_dict(self) -> dict[str, Any]:
        row = dict(self.compat_rows())
        row["evolution_step"] = int(self.evolution_step)
        row["extra"] = dict(self.extra)
        return row

    def compat_hash(self) -> str:
        rows = self.compat_rows()
        blob = json.dumps(rows, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class BidirectionalInterfaceLoRA(nn.Module):
    """The four regions as one addressable object with one file behind it."""

    def __init__(
        self,
        anchor_dim: int,
        guest_dim: int,
        *,
        lora_rank: int = 8,
        anchor_family: Any = SourceFamily.QWEN,
        guest_family: Any = SourceFamily.GPT_OSS,
        guest_kind: Any = SlotKind.MOE_EXPERT,
        bridge: nn.Module | None = None,
        guest_target: str | None = None,
        coactivation: CoactivationIndex | None = None,
        evolution_step: int = 0,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.meta = InterfaceMeta(
            anchor_family=SourceFamily.parse(anchor_family).value,
            anchor_dim=int(anchor_dim),
            guest_family=SourceFamily.parse(guest_family).value,
            guest_kind=SlotKind.parse(guest_kind).value,
            guest_dim=int(guest_dim),
            lora_rank=int(lora_rank),
            evolution_step=int(evolution_step),
            extra=dict(extra_meta or {}),
        )
        self.anchor_lora = AnchorLoRAAdapter(self.meta.anchor_dim, self.meta.lora_rank)
        if bridge is not None:
            self.bridge = bridge
        else:
            self.bridge = ZeroInitCrossBridge(self.meta.anchor_dim, self.meta.guest_dim)
        self.bridge_kind = cond_bridge_kind(self.bridge)
        self.meta.bridge_kind = self.bridge_kind
        self.meta.extra.update(self._bridge_geometry())
        target = guest_target or self._default_guest_target()
        self.guest_lora = GuestLoRAAdapter(
            self._guest_act_dim(), self._guest_out_dim(), self.meta.lora_rank, target=target
        )
        self.coactivation = coactivation if coactivation is not None else CoactivationIndex()

    # ------------------------------------------------------------------ helpers
    def _bridge_geometry(self) -> dict[str, Any]:
        """Dims ``load`` needs to rebuild the *same* bridge without guessing.

        ``ZeroInitCrossBridge`` is fully described by ``anchor_dim``/``guest_dim``
        in the compat header, so it contributes nothing here.

        A bridge that can describe itself is asked, which is how a solved
        closed form survives: its ridge capacity and residual width are part of
        its shape, and a header that left them out would rebuild an empty shell.
        """
        bridge = self.bridge
        if hasattr(bridge, "bridge_geometry"):
            geometry: dict[str, Any] = dict(bridge.bridge_geometry())
            if kind := str(getattr(bridge, "residual_kind", "") or ""):
                geometry["residual_kind"] = kind
            return geometry
        if not isinstance(bridge, SdxlCondBridge):
            return {}
        return {
            "n_prompt_tokens": int(bridge.n_prompt_tokens),
            "prompt_dim": int(bridge.prompt_dim),
            "pooled_dim": int(bridge.pooled_dim),
            "n_latents": int(bridge.n_latents),
            "latent_dim": int(bridge.latent_dim),
            "heads": int(bridge.stage1.heads),
        }

    def _default_guest_target(self) -> str:
        kind = self.meta.guest_kind
        if kind == SlotKind.ITERATIVE_GEN.value:
            return "unet_attn"
        if kind == SlotKind.DENSE_FFN.value:
            return "dense_ffn"
        return "moe_expert"

    def _guest_act_dim(self) -> int:
        if is_cond_bridge(self.bridge):
            return int(self.bridge.prompt_dim)
        return int(self.meta.guest_dim)

    def _guest_out_dim(self) -> int:
        return self._guest_act_dim()

    # -------------------------------------------------------------------- gates
    @property
    def evolution_step(self) -> int:
        return int(self.meta.evolution_step)

    @property
    def compat_hash(self) -> str:
        return self.meta.compat_hash()

    def set_evolution_step(self, step: int) -> None:
        self.meta.evolution_step = int(step)

    def off(self) -> None:
        """Force every region back to the exact identity (used by A/B checks)."""
        self.anchor_lora.off()
        self.guest_lora.off()
        if hasattr(self.bridge, "off"):
            self.bridge.off()

    # ------------------------------------------------------------------ forwards
    def apply_anchor(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.anchor_lora(hidden)

    def cross(self, hidden: torch.Tensor, guest_act: torch.Tensor | None = None) -> dict[str, Any]:
        if is_cond_bridge(self.bridge):
            return self.bridge(hidden)
        return self.bridge(hidden, guest_act)

    def apply_guest(self, guest_act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.guest_lora(guest_act)

    @staticmethod
    def _plane(ref: nn.Module) -> tuple[torch.device, torch.dtype]:
        """Device/dtype a region lives on, so probes never straddle devices."""
        for param in ref.parameters():
            return param.device, param.dtype
        return torch.device("cpu"), torch.float32

    def initial_output_is_zero(self, probe: torch.Tensor | None = None) -> dict[str, bool]:
        """Strict zero-delta check across all three trainable regions.

        A caller-supplied ``probe`` is used as-is; every tensor this helper
        builds itself follows the device and dtype of the region it is fed to,
        so the same check works on a CPU-resident *and* a GPU-resident
        interface (Phase 2a loads the trainable plane onto the 5070).
        """
        with torch.no_grad():
            if probe is None:
                dev, dt = self._plane(self.anchor_lora)
                probe = torch.ones(2, 3, self.meta.anchor_dim, device=dev, dtype=dt)
            _, anchor_delta = self.apply_anchor(probe)
            if is_cond_bridge(self.bridge):
                bdev, bdt = self._plane(self.bridge)
                bridge_probe = probe.to(device=bdev, dtype=bdt)
            else:
                bridge_probe = probe
            out = self.cross(bridge_probe)
            if is_cond_bridge(self.bridge):
                bridge_flags = {
                    "sdxl_prompt_embeds": bool((out["prompt_embeds"] == 0).all()),
                    "sdxl_pooled": bool((out["pooled"] == 0).all()),
                }
                bridge_delta = out["prompt_embeds"]
            else:
                bridge_delta = out["delta"]
                bridge_flags = {"bridge_delta": bool((out["delta"] == 0).all())}
            gdev, gdt = self._plane(self.guest_lora)
            guest_in = torch.ones(2, self._guest_act_dim(), device=gdev, dtype=gdt)
            _, guest_delta = self.apply_guest(guest_in)
            flags = dict(bridge_flags)
            flags["anchor_lora"] = bool((anchor_delta == 0).all())
            flags["guest_lora"] = bool((guest_delta == 0).all())
            flags["all_zero"] = all(flags.values())
            return flags

    # ------------------------------------------------------------ flat RW vector
    def flat_layout(self) -> list[tuple[str, int, int]]:
        layout: list[tuple[str, int, int]] = []
        cursor = 0
        for name, param in sorted(self.named_parameters()):
            numel = int(param.numel())
            layout.append((name, cursor, numel))
            cursor += numel
        return layout

    def flat_vector(self) -> torch.Tensor:
        """Host-side fp32 view of every trainable parameter, in layout order.

        It is the RW-arena serialization vector, so it is always returned on the
        host even when the trainable plane lives on a GPU (Phase 2a); that keeps
        compare / ``.numpy()`` / save paths device-agnostic.  ``set_flat_vector``
        copies back into the parameters on their own device.
        """
        parts = [
            param.detach().reshape(-1).to(torch.float32).cpu()
            for _, param in sorted(self.named_parameters())
        ]
        return torch.cat(parts) if parts else torch.zeros(0, dtype=torch.float32)

    def set_flat_vector(self, vector: torch.Tensor) -> None:
        vec = vector.detach().reshape(-1).to(torch.float32)
        cursor = 0
        for _, param in sorted(self.named_parameters()):
            numel = int(param.numel())
            if cursor + numel > vec.numel():
                raise InterfaceError("flat vector is shorter than the interface layout")
            with torch.no_grad():
                param.copy_(vec[cursor : cursor + numel].reshape_as(param))
            cursor += numel

    def param_bytes(self) -> int:
        return 4 * sum(int(p.numel()) for p in self.parameters())

    # ------------------------------------------------------------- serialization
    def _tensor_payload(self) -> dict[str, torch.Tensor]:
        payload: dict[str, torch.Tensor] = {}
        for name, value in self.state_dict().items():
            # ``save_file`` only accepts host tensors, so a GPU-resident
            # trainable plane is staged back to CPU here (Phase 2a).
            tensor = value.detach().to(torch.float32).cpu().clone().contiguous()
            payload[name] = tensor
        for record in self.coactivation.to_tensor_dict():
            dtype = DTYPE_BY_NAME.get(record.dtype)
            if dtype is None:
                raise InterfaceError(f"unsupported coactivation dtype {record.dtype!r}")
            payload[record.name] = torch.tensor(record.values, dtype=dtype).contiguous()
        return payload

    def _metadata_blob(self) -> dict[str, str]:
        coact = self.coactivation.export_meta()
        return {
            "xmoe_rw.interface": json.dumps(self.meta.as_dict(), sort_keys=True),
            "xmoe_rw.compat_hash": self.compat_hash,
            "xmoe_rw.coactivation": json.dumps(coact, sort_keys=True),
            "xmoe_rw.regions": json.dumps(
                sorted({name.split(".")[0] for name in self._tensor_payload()}), sort_keys=True
            ),
        }

    def save(self, path: str | Path) -> Path:
        """Write the whole interface to exactly one ``.safetensors`` file."""
        target = Path(path)
        if target.suffix != ".safetensors":
            raise InterfaceError(f"interface file must end in .safetensors, got {target.name!r}")
        payload = self._tensor_payload()
        target.parent.mkdir(parents=True, exist_ok=True)
        save_file(payload, str(target), metadata=self._metadata_blob())
        return target

    @classmethod
    def inspect(cls, path: str | Path) -> dict[str, Any]:
        """Read only the header: metadata + tensor table, never the weight bytes."""
        source = Path(path)
        with safe_open(str(source), framework="pt") as handle:
            metadata = dict(handle.metadata() or {})
            keys = sorted(handle.keys())
            shapes = {key: list(handle.get_slice(key).get_shape()) for key in keys}
        blob = metadata.get("xmoe_rw.interface")
        if not blob:
            raise IncompatibleInterfaceError(
                f"{source.name} carries no xmoe_rw.interface header; it is not an "
                "interface-LoRA file produced by this engine"
            )
        meta = json.loads(blob)
        coact = json.loads(metadata.get("xmoe_rw.coactivation") or "{}")
        return {
            "file": source.name,
            "meta": meta,
            "compat_hash": metadata.get("xmoe_rw.compat_hash", ""),
            "regions": json.loads(metadata.get("xmoe_rw.regions") or "[]"),
            "tensor_names": keys,
            "shapes": shapes,
            "n_tensors": len(keys),
            "coactivation": {"guests": [g.get("guest_id") for g in coact.get("guests", [])]},
        }

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        expect: Mapping[str, Any] | None = None,
        strict: bool = True,
    ) -> "BidirectionalInterfaceLoRA":
        """Validate the header first, then rebuild all four regions."""
        source = Path(path)
        with safe_open(str(source), framework="pt") as handle:
            metadata = dict(handle.metadata() or {})
            names = sorted(handle.keys())
            tensors = {name: handle.get_tensor(name) for name in names}
        blob = metadata.get("xmoe_rw.interface")
        if not blob:
            raise IncompatibleInterfaceError(f"{source.name} has no interface header")
        row = json.loads(blob)
        problems = verify_compat(row, expect)
        if problems:
            raise IncompatibleInterfaceError(
                f"{source.name} is not compatible: " + "; ".join(problems)
            )
        bridge = _build_bridge(row, tensors)
        coact = json.loads(metadata.get("xmoe_rw.coactivation") or "{}")
        index = CoactivationIndex.from_tensor_dict(tensors, coact)
        interface = cls(
            int(row["anchor_dim"]),
            int(row["guest_dim"]),
            lora_rank=int(row["lora_rank"]),
            anchor_family=row["anchor_family"],
            guest_family=row["guest_family"],
            guest_kind=row["guest_kind"],
            bridge=bridge,
            coactivation=index,
            evolution_step=int(row.get("evolution_step", 0)),
            extra_meta=row.get("extra"),
        )
        missing = [name for name in interface.state_dict() if name not in tensors]
        unexpected = [
            name for name in tensors if name not in interface.state_dict()
            and not name.startswith("coactivation.")
        ]
        if strict and (missing or unexpected):
            raise IncompatibleInterfaceError(
                f"{source.name} tensor table mismatch: missing={missing} "
                f"unexpected={unexpected}"
            )
        interface.load_state_dict(
            {k: v for k, v in tensors.items() if k in interface.state_dict()}, strict=strict
        )
        interface.meta.bridge_kind = row.get("bridge_kind", interface.bridge_kind)
        return interface

    def verify_against(self, other: Mapping[str, Any]) -> list[str]:
        return verify_compat(self.meta.as_dict(), other)


BRIDGE_GEOMETRY_KEYS = (
    "n_prompt_tokens",
    "prompt_dim",
    "pooled_dim",
    "n_latents",
    "latent_dim",
    "heads",
)

BRIDGE_GEOMETRY_DEFAULTS = {
    "n_prompt_tokens": 77,
    "prompt_dim": 2048,
    "pooled_dim": 1280,
    "n_latents": 64,
    "latent_dim": 256,
    "heads": 4,
}


def _bridge_geometry_from_tensors(tensors: Mapping[str, torch.Tensor]) -> dict[str, int]:
    """Recover the cond-bridge dims from its own weight shapes.

    Older or hand-written files may carry no geometry in ``extra``; the tensors
    describe the module exactly, so use them before falling back to defaults.
    """
    found: dict[str, int] = {}

    def shape_of(name: str) -> tuple[int, ...] | None:
        tensor = tensors.get(name)
        return tuple(int(d) for d in tensor.shape) if tensor is not None else None

    if (sh := shape_of("bridge.token_queries")) and len(sh) == 2:
        found["n_prompt_tokens"], found["latent_dim"] = sh[0], sh[1]
    if (sh := shape_of("bridge.latent_queries")) and len(sh) == 2:
        found["n_latents"] = sh[0]
        found.setdefault("latent_dim", sh[1])
    if (sh := shape_of("bridge.stage2.to_v.weight")) and len(sh) == 2:
        found["prompt_dim"] = sh[0]
    if (sh := shape_of("bridge.pooled_head.weight")) and len(sh) == 2:
        found["pooled_dim"] = sh[0]
    if (sh := shape_of("bridge.stage1.to_out.weight")) and len(sh) == 2:
        heads = BRIDGE_GEOMETRY_DEFAULTS["heads"]
        if found.get("latent_dim") and found["latent_dim"] % heads:
            heads = 1
        found["heads"] = heads
    return found


def _build_bridge(row: Mapping[str, Any], tensors: Mapping[str, torch.Tensor]) -> nn.Module:
    if row.get("bridge_kind") == FORK_BRIDGE_KIND:
        return bridge_from_row(row, tensors)
    if row.get("bridge_kind") == SDXL_COND_BRIDGE:
        extra = row.get("extra") or {}
        inferred = _bridge_geometry_from_tensors(tensors)
        dims = {}
        for key in BRIDGE_GEOMETRY_KEYS:
            raw = extra.get(key)
            if raw is None:
                raw = inferred.get(key, BRIDGE_GEOMETRY_DEFAULTS[key])
            dims[key] = int(raw)
        return SdxlCondBridge(int(row["anchor_dim"]), **dims)
    return ZeroInitCrossBridge(int(row["anchor_dim"]), int(row["guest_dim"]))


def verify_compat(
    row: Mapping[str, Any], expect: Mapping[str, Any] | None = None
) -> list[str]:
    """Compare a stored header against the model pair that wants to use it."""
    if not expect:
        return []
    problems: list[str] = []
    for key in (
        "format_version",
        "anchor_family",
        "anchor_dim",
        "guest_family",
        "guest_kind",
        "guest_dim",
        "lora_rank",
        "bridge_kind",
    ):
        if key not in expect:
            continue
        want, got = expect[key], row.get(key)
        if isinstance(want, (int, float)) and isinstance(got, (int, float)):
            same = int(want) == int(got)
        else:
            same = str(want) == str(got)
        if not same:
            problems.append(f"{key}={got!r} but the running pair needs {want!r}")
    if row.get("format_version") != FORMAT_VERSION:
        problems.append(f"unsupported format_version={row.get('format_version')!r}")
    return problems


__all__ = [
    "AnchorLoRAAdapter",
    "BidirectionalInterfaceLoRA",
    "ForkSwigluCondBridge",
    "FORMAT_VERSION",
    "GuestLoRAAdapter",
    "IncompatibleInterfaceError",
    "InterfaceError",
    "InterfaceMeta",
    "PerceiverCondCrossAttention",
    "SdxlCondBridge",
    "SDXL_COND_BRIDGE",
    "ZeroInitCrossBridge",
    "ZERO_INIT_BRIDGE",
    "cond_bridge_kind",
    "procrustes_initialize",
    "verify_compat",
]
