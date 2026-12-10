"""Random-access runtime loader for a real SDXL-family rendering core.

Phase 1 (``sdxl_core``) only *indexes* a checkpoint.  This module turns that
index into something that can actually run, while keeping the two properties the
experiment depends on:

1. **Never a bulk load.**  Weights come through ``safetensors.safe_open`` one
   tensor at a time (mmap-backed random read), so peak host RAM stays at the
   size of the tensors that are really resident -- not the 6.4 GiB file.
2. **CLIP is never touched.**  ``classify_component`` decides, and the read log
   proves that not one CLIP byte was served.

Why this module ships its own ``nn.Module`` tree
------------------------------------------------
The reference checkpoint is *not* a vanilla SDXL UNet.  Measured from the header
of the Illustrious-SDXL file used by Experiment #1:

* ``model.diffusion_model.*`` holds **1680 tensors / 2,567,457,920 params**, while
  ``diffusers.UNet2DConditionModel`` with the SDXL block layout produces
  **865,763,232 params** (690 keys with no per-level transformer depth, 1090 with
  ``transformer_layers_per_block=[1, 1, 2, 2, 4, 4]``, 810 with
  ``reverse_transformer_layers_per_block``).  No combination reaches 1680 keys.
* The flat ``input_blocks`` / ``output_blocks`` layout carries an *explicit*
  per-block sub-index (``input_blocks.7.1.transformer_blocks.9.attn2.to_k``), the
  zero-block projections are **2-D ``[d, d]``** (not ``[d, d, 1, 1]`` convs), q/k/v
  carry **no bias**, ``ff`` is GEGLU, and the per-level transformer depth is
  ``[0, 0, 0, 2, 2, 10, 10]``-shaped rather than SDXL's uniform depth 1.

So the UNet is rebuilt **from the header**: every module's shape is read from the
tensor table, which is why ``load_state_dict(strict=True)`` is the acceptance
test rather than a hand-written config guess.  The VAE, in contrast, *is* the
stock SDXL VAE and loads into ``diffusers.AutoencoderKL`` with an exact 248/248
key match (see ``vae_key_mapping``); diffusers is optional and a local decoder
fallback keeps the CPU tests diffusers-free.

Two numbers cannot be recovered from a tensor table and are therefore explicit,
documented choices (see ``norm_groups`` / ``resolve_head_layout``):

* ``norm_groups`` -- GroupNorm splits are metadata, not shape.  Default 32, which
  is what every SDXL-family release uses and divides 320 / 640 / 1280 exactly.
  It reaches only the *convolutional* path (resnet blocks, zero-block entry norm,
  the output norm); the transformer blocks normalise per token with ``nn.LayerNorm``
  exactly like ``diffusers.BasicTransformerBlock``, because a GroupNorm there would
  mix the spatial axis and destroy the picture at large latents.
* the head split -- the checkpoint stores one fused ``[d, d]`` projection, so
  ``resolve_head_layout`` applies the SDXL rule ``head_dim = 64`` (640 -> 10 heads,
  1280 -> 20) and only falls back for the sub-64 widths of test fixtures.
"""

from __future__ import annotations

import math
import os
import re
import resource
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from safetensors.torch import safe_open, save_file

from .safetensors_slice import GIB, SafetensorsSlicer, StHeader, TensorEntry, read_safetensors_header
from .sdxl_core import COMPONENTS, TEXT_ENCODER_COMPONENTS, classify_component
from ..l4_policy import L4PageTable, Tier, relabel_block_id

MIB = 1024**2

#: Component pair that survives the CLIP cut.
CORE_COMPONENTS = ("unet", "vae")

#: SDXL conditioning constants (pooled 1280 + 6 x 256 time-ids = 2816).
POOLED_DIM = 1280
TIME_IDS_DIM = 6 * 256
ADM_IN_DIM = POOLED_DIM + TIME_IDS_DIM

_UNET_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "")
_BLOCK_RX = re.compile(r"^(input_blocks|middle_block|output_blocks)(?:\.(\d+))?(?:\.(\d+))?\.(.+)$")


class RuntimeLoadError(RuntimeError):
    """Raised when a checkpoint cannot be rebuilt from its own header."""


# --------------------------------------------------------------------------- #
# small shared helpers
# --------------------------------------------------------------------------- #
def open_header(path: str | Path, *, header: StHeader | None = None) -> StHeader:
    """Header-only read (no payload bytes)."""
    return header or read_safetensors_header(path)


def unet_prefix(names: Iterable[str]) -> str:
    """The ``diffusion_model`` prefix actually used by this checkpoint."""
    for candidate in _UNET_PREFIXES:
        if any(name.startswith(candidate + "input_blocks.") for name in names):
            return candidate
    return ""


def peak_rss_mib() -> float:
    """Peak resident set size of this process, in MiB (Linux: KiB units)."""
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(raw) / 1024.0, 1)


#: Linux ``posix_fadvise`` advice code (the constant is only exported on newer
#: CPython builds, the value is stable across Linux).
_FADV_DONTNEED = int(getattr(os, "POSIX_FADV_DONTNEED", 4))


def drop_file_cache(path: str | Path) -> bool:
    """Ask the kernel to drop ``path`` from the page cache (Linux ``fadvise``).

    Streaming a ~5 GiB checkpoint through the mmap fills the page cache with clean
    pages that then show up as host RSS the caller never asked for.  This is only a
    hint -- never a correctness dependency -- but it keeps the host-RAM footprint
    of a verification run honest next to a live service.
    """
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return False
    try:
        os.posix_fadvise(fd, 0, 0, _FADV_DONTNEED)
    except (OSError, AttributeError):  # pragma: no cover - non-Linux / EINTR
        os.close(fd)
        return False
    os.close(fd)
    return True


def mem_available_mib() -> float | None:
    """``MemAvailable`` from ``/proc/meminfo`` in MiB (``None`` off Linux).

    ``MemAvailable`` is the number that says whether a running service is at risk:
    unlike RSS it does not count reclaimable file pages, which is exactly what an
    mmap tensor scan leaves behind.
    """
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:  # pragma: no cover - non-Linux
        return None
    for line in text.splitlines():
        if line.startswith("MemAvailable:"):
            return round(int(line.split()[1]) / 1024.0, 1)
    return None


def rss_mib() -> float:
    """Current resident set size, in MiB (Linux ``/proc/self/statm``).

    Next to :func:`peak_rss_mib` on purpose: the *peak* of an mmap tensor scan is
    mostly clean file pages the kernel may reclaim, so the live number is what a
    co-located service actually feels.
    """
    try:
        fields = Path("/proc/self/statm").read_text(encoding="utf-8", errors="ignore").split()
        return round(int(fields[1]) * resource.getpagesize() / MIB, 1)
    except (OSError, IndexError, ValueError):  # pragma: no cover - non-Linux
        return peak_rss_mib()


def is_finite_tensor(tensor: torch.Tensor) -> bool:
    if not torch.is_floating_point(tensor):
        return True
    return bool(torch.isfinite(tensor).all().item())


def _sinusoidal_embedding(dim: int, timesteps: torch.Tensor) -> torch.Tensor:
    """OpenAI/ldm timestep embedding; ``dim`` must be even."""
    half = dim // 2
    exponent = torch.arange(half, dtype=torch.float32, device=timesteps.device)
    freqs = torch.exp(-math.log(10000.0) * (exponent / half))
    args = timesteps.reshape(-1, 1).to(torch.float32) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


#: SDXL feeds its ADM conditioning six raw numbers, each expanded to 256 dims:
#: ``[orig_h, orig_w, crop_top, crop_left, target_h, target_w]`` in pixels.
SDXL_TIME_IDS_FIELDS = 6


def sdxl_time_ids(
    values: Sequence[float] | torch.Tensor,
    *,
    dim: int = TIME_IDS_DIM,
    device: Any = None,
    dtype: Any = None,
) -> torch.Tensor:
    """The ``time_ids`` row an SDXL UNet with ``adm_in_channels`` actually wants.

    ``values`` are the six pixel-space numbers -- ``[orig_h, orig_w, crop_top,
    crop_left, target_h, target_w]`` -- flattened row-major and pushed through the
    same sinusoidal projector the timestep uses, which is what ``add_time_proj``
    does inside diffusers: ``Timesteps(256, flip_sin_to_cos=True)``, so one row
    comes out ``dim`` wide.  A random row is not a substitute; the six numbers say
    how big the picture is, and a wrong one is a conditioning drift on every step.

    Rows shorter than six are zero-padded (crop offsets default to nothing) and a
    ``dim`` that is not six whole fields -- a tiny test UNet -- is sliced or padded
    instead of refused.
    """
    if isinstance(values, torch.Tensor):
        rows = values.to(torch.float32)
        rows = rows.reshape(int(rows.shape[0]), -1) if rows.dim() > 1 else rows.reshape(1, -1)
    else:
        rows = torch.tensor([[float(v) for v in values]], dtype=torch.float32)
    fields = max(1, int(dim) // SDXL_TIME_IDS_FIELDS)
    have = int(rows.shape[1])
    if have < SDXL_TIME_IDS_FIELDS:
        rows = torch.cat(
            [rows, torch.zeros(rows.shape[0], SDXL_TIME_IDS_FIELDS - have)], dim=1
        )
    elif have > SDXL_TIME_IDS_FIELDS:
        rows = rows[:, : SDXL_TIME_IDS_FIELDS]
    emb = _sinusoidal_embedding(fields, rows.reshape(-1)).reshape(
        int(rows.shape[0]), fields * SDXL_TIME_IDS_FIELDS
    )
    want = int(dim)
    if int(emb.shape[1]) > want:
        emb = emb[:, :want]
    elif int(emb.shape[1]) < want:
        emb = torch.cat([emb, torch.zeros(int(emb.shape[0]), want - int(emb.shape[1]))], dim=1)
    if device is not None or dtype is not None:
        emb = emb.to(device=device, dtype=dtype)
    return emb


def _module_from_weight(weight: Sequence[int], *, bias: bool | None = None) -> nn.Module:
    """Build the ``nn.Linear`` / ``nn.Conv2d`` that owns this weight shape."""
    dims = [int(d) for d in weight]
    if len(dims) == 2:
        layer = nn.Linear(dims[1], dims[0], bias=bool(bias))
    elif len(dims) == 4:
        kh, kw = dims[2], dims[3]
        layer = nn.Conv2d(dims[1], dims[0], (kh, kw), padding=(kh // 2, kw // 2))
        if bias is False:
            layer.bias = None
    else:  # pragma: no cover - defensive, every ldm tensor is 2-D or 4-D
        raise RuntimeLoadError(f"unsupported weight rank {len(dims)}: {dims}")
    return layer


# --------------------------------------------------------------------------- #
# header -> structural spec
# --------------------------------------------------------------------------- #
KIND_RESNET = "resnet"
KIND_ZERO = "zero_block"
KIND_DOWN = "downsample"
KIND_UP = "upsample"
KIND_CONV_IN = "conv_in"


@dataclass
class BlockSpec:
    """One entry of the flat ldm block list, as read from the tensor table."""

    path: str
    kind: str
    in_channels: int = 0
    out_channels: int = 0
    dim: int = 0
    ctx_dim: int = 0
    depth: int = 0
    ff_inner: int = 0
    geglu: bool = False
    has_skip: bool = False
    tensor_names: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "kind": self.kind,
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "dim": self.dim,
            "ctx_dim": self.ctx_dim,
            "depth": self.depth,
            "ff_inner": self.ff_inner,
            "geglu": self.geglu,
            "has_skip": self.has_skip,
            "n_tensors": len(self.tensor_names),
        }


@dataclass
class GroupSpec:
    """A group of blocks that produces exactly one skip connection."""

    stage: str
    index: int
    blocks: list[BlockSpec] = field(default_factory=list)

    @property
    def out_channels(self) -> int:
        for block in reversed(self.blocks):
            if block.out_channels:
                return block.out_channels
            if block.dim:
                return block.dim
        return 0

    @property
    def has_upsample(self) -> bool:
        return any(block.kind == KIND_UP for block in self.blocks)

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "index": self.index,
            "n_blocks": len(self.blocks),
            "out_channels": self.out_channels,
            "has_upsample": self.has_upsample,
            "kinds": [block.kind for block in self.blocks],
            "depths": [block.depth for block in self.blocks if block.depth],
        }


@dataclass
class UnetSpec:
    """Everything needed to rebuild the UNet, derived from the header alone."""

    prefix: str
    groups_in: list[GroupSpec]
    groups_mid: list[GroupSpec]
    groups_out: list[GroupSpec]
    in_channels: int
    out_channels: int
    model_channels: int
    emb_dim: int
    adm_in_channels: int
    ctx_dim: int
    n_tensors: int
    n_params: int
    dtypes: dict[str, int] = field(default_factory=dict)

    @property
    def n_input_groups(self) -> int:
        return len(self.groups_in)

    @property
    def n_output_groups(self) -> int:
        return len(self.groups_out)

    @property
    def transformer_depths(self) -> list[int]:
        out: list[int] = []
        for group in self.groups_in[1:]:
            depth = max((block.depth for block in group.blocks), default=0)
            out.append(depth)
        return out

    def skip_channels(self) -> list[int]:
        """Channels each input group hands to the output side, LIFO order."""
        return [group.out_channels for group in self.groups_in][::-1]

    def as_dict(self) -> dict[str, Any]:
        return {
            "prefix": self.prefix or "(none)",
            "n_tensors": self.n_tensors,
            "n_params": self.n_params,
            "dtypes": dict(self.dtypes),
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "model_channels": self.model_channels,
            "context_dim": self.ctx_dim,
            "emb_dim": self.emb_dim,
            "adm_in_channels": self.adm_in_channels,
            "n_input_groups": self.n_input_groups,
            "n_output_groups": self.n_output_groups,
            "transformer_depths": self.transformer_depths,
            "skip_channels_lifo": self.skip_channels(),
            "fp16_bytes": 2 * self.n_params,
            "fp16_gib": round(2 * self.n_params / GIB, 4),
            "input_groups": [group.as_dict() for group in self.groups_in],
            "middle_groups": [group.as_dict() for group in self.groups_mid],
            "output_groups": [group.as_dict() for group in self.groups_out],
        }


def _classify_block(keys: Mapping[str, Any]) -> str:
    if "in_layers.2.weight" in keys:
        return KIND_RESNET
    if "op.weight" in keys:
        return KIND_DOWN
    if "transformer_blocks.0.attn1.to_q.weight" in keys:
        return KIND_ZERO
    if "conv.weight" in keys:
        return KIND_UP
    return KIND_CONV_IN


def _block_spec(path: str, keys: Mapping[str, Sequence[int]]) -> BlockSpec:
    kind = _classify_block(keys)
    spec = BlockSpec(path=path, kind=kind, tensor_names=tuple(sorted(keys)))
    if kind == KIND_RESNET:
        conv = keys["in_layers.2.weight"]
        spec.in_channels, spec.out_channels = int(conv[1]), int(conv[0])
        spec.has_skip = "skip_connection.weight" in keys
    elif kind in (KIND_DOWN, KIND_UP):
        conv = keys["op.weight"] if kind == KIND_DOWN else keys["conv.weight"]
        spec.in_channels, spec.out_channels = int(conv[1]), int(conv[0])
    elif kind == KIND_CONV_IN:
        conv = keys["weight"]
        spec.in_channels, spec.out_channels = int(conv[1]), int(conv[0])
    else:
        proj = keys.get("proj_in.weight") or keys.get("transformer_blocks.0.attn1.to_q.weight")
        spec.dim = spec.in_channels = spec.out_channels = int(proj[0])
        ctx = keys.get("transformer_blocks.0.attn2.to_k.weight")
        spec.ctx_dim = int(ctx[1]) if ctx else 0
        spec.depth = len({name.split(".")[1] for name in keys if name.startswith("transformer_blocks.")})
        inner_w = keys.get("transformer_blocks.0.ff.net.2.weight")
        proj_w = keys.get("transformer_blocks.0.ff.net.0.proj.weight")
        if inner_w is not None:
            spec.ff_inner = int(inner_w[1])
            spec.geglu = proj_w is not None and int(proj_w[0]) == 2 * spec.ff_inner
    return spec


def derive_unet_spec(header: StHeader | Mapping[str, Any]) -> UnetSpec:
    """Read the flat ldm block list out of a safetensors header."""
    tensors: Sequence[TensorEntry] = list(header.tensors) if isinstance(header, StHeader) else []
    if not tensors:
        raise RuntimeLoadError("derive_unet_spec needs a StHeader, got an empty table")
    by_name = {entry.name: entry for entry in tensors}
    prefix = unet_prefix(by_name)
    if not prefix and not any(e.name.startswith("input_blocks.") for e in tensors):
        raise RuntimeLoadError("no input_blocks.* tensors: this is not an ldm UNet checkpoint")

    blocks: dict[tuple[str, int, int], dict[str, Sequence[int]]] = {}
    top: dict[str, Sequence[int]] = {}
    unet_names: list[str] = []
    dtypes: dict[str, int] = {}
    n_params = 0
    for entry in tensors:
        if classify_component(entry.name) != "unet":
            continue
        unet_names.append(entry.name)
        dtypes[entry.dtype] = dtypes.get(entry.dtype, 0) + 1
        n_params += entry.n_elements
        name = entry.name[len(prefix):] if prefix else entry.name
        match = _BLOCK_RX.match(name)
        if not match:
            head, _, leaf = name.rpartition(".")
            top.setdefault(head, {})[leaf] = entry.shape
            continue
        stage, a, b, rest = match.group(1), match.group(2), match.group(3), match.group(4)
        if stage == "middle_block":
            key, sub = ("middle_block", int(a), 0), rest
        else:
            key, sub = (stage, int(a), int(b)), rest
        blocks.setdefault(key, {})[sub] = entry.shape

    grouped: dict[tuple[str, int], list[BlockSpec]] = {}
    for (stage, a, b), keys in blocks.items():
        index = a if stage == "middle_block" else a
        path = f"{prefix}{stage}.{a}" if stage == "middle_block" else f"{prefix}{stage}.{a}.{b}"
        grouped.setdefault((stage, index), []).append(_block_spec(path, keys))

    def _stage(want_stage: str) -> list[GroupSpec]:
        # ``want_stage`` must not shadow the ``(stage, a, b)`` loop variable above:
        # the comprehension would otherwise leave ``stage`` stale for the lookup.
        out = []
        for index in sorted(i for (grp_stage, i) in grouped if grp_stage == want_stage):
            group = GroupSpec(stage=want_stage, index=index, blocks=grouped[(want_stage, index)])
            group.blocks.sort(key=lambda spec: _sub_index(spec.path, want_stage))
            out.append(group)
        return out

    groups_in, groups_mid, groups_out = _stage("input_blocks"), _stage("middle_block"), _stage("output_blocks")
    if not groups_in or not groups_out:
        raise RuntimeLoadError(f"empty block stage: input={len(groups_in)} output={len(groups_out)}")

    conv_in = groups_in[0].blocks[0]
    if conv_in.kind != KIND_CONV_IN:
        raise RuntimeLoadError(f"{conv_in.path} is {conv_in.kind}, expected the input convolution")
    emb_dim = int(top.get("time_embed.2", {}).get("weight", (0, 0))[0])
    adm = int(top.get("label_emb.0.0", {}).get("weight", (0, 0))[1])
    ctx_dim = max((block.ctx_dim for group in groups_in for block in group.blocks), default=0)
    return UnetSpec(
        prefix=prefix,
        groups_in=groups_in,
        groups_mid=groups_mid,
        groups_out=groups_out,
        in_channels=int(conv_in.in_channels),
        out_channels=int(top.get("out.2", {}).get("weight", (0,))[0]),
        model_channels=int(conv_in.out_channels),
        emb_dim=emb_dim,
        adm_in_channels=adm,
        ctx_dim=ctx_dim,
        n_tensors=len(unet_names),
        n_params=int(n_params),
        dtypes=dtypes,
    )


def _sub_index(path: str, stage: str) -> int:
    """Sub-index inside a group (``input_blocks.4.1`` -> 1); middle blocks keep order."""
    tail = path.rsplit(".", 1)[-1]
    if stage == "middle_block" or not tail.isdigit():
        return 0
    return int(tail)


def validate_unet_spec(spec: UnetSpec) -> list[str]:
    """Check the skip-connection arithmetic that the forward pass relies on."""
    problems: list[str] = []
    if spec.n_input_groups != spec.n_output_groups:
        problems.append(
            f"input groups {spec.n_input_groups} != output groups {spec.n_output_groups}: "
            "the LIFO skip stack cannot balance"
        )
    if spec.groups_in[0].blocks[0].kind != KIND_CONV_IN:
        problems.append("input group 0 must be the input convolution")
    channels = spec.model_channels
    for group in spec.groups_in[1:]:
        for block in group.blocks:
            if block.kind == KIND_RESNET and block.in_channels != channels:
                problems.append(
                    f"{block.path}: in_channels {block.in_channels} != running channels {channels}"
                )
            channels = block.out_channels or block.dim or channels
    for group in spec.groups_out:
        first = group.blocks[0]
        if first.kind != KIND_RESNET:
            problems.append(f"output group {group.index} must start with a resnet, got {first.kind}")
            continue
    return problems


# --------------------------------------------------------------------------- #
# ldm-named lite modules (parameter names are the checkpoint key names)
# --------------------------------------------------------------------------- #
def _group_norm(dim: int, groups: int) -> nn.GroupNorm:
    """GroupNorm with a divisor-safe group count (metadata, not shape)."""
    while groups > 1 and dim % groups:
        groups //= 2
    return nn.GroupNorm(max(1, min(groups, dim)), dim)


#: Reference eps.  SDXL ships ``norm_eps = 1e-5`` for both the resnet GroupNorms and
#: the transformer LayerNorms, which is also the ``nn.GroupNorm`` / ``nn.LayerNorm``
#: default -- so no epsilon is overridden anywhere and stays bit-compatible with
#: ``diffusers`` (``attention.py`` builds ``nn.LayerNorm(dim, eps=norm_eps)``).
TRANSFORMER_NORM_EPS = 1e-5


def _token_norm(dim: int, eps: float = TRANSFORMER_NORM_EPS) -> nn.LayerNorm:
    """Per-token norm for a ``[B, L, C]`` stream, as the reference transformer uses.

    ``diffusers.BasicTransformerBlock`` puts ``nn.LayerNorm(dim)`` in front of
    self-attention, cross-attention and the GEGLU feed forward.  A GroupNorm here
    would normalise across the spatial axis (``_channel_norm`` transposes to
    ``[B, C, L]``), so at a 64x64 latent every token would see 4096 positions and
    the picture degrades into noise -- the exact failure seen on the real card.
    """
    return nn.LayerNorm(dim, eps=float(eps))


def _channel_norm(norm: nn.Module, tokens: torch.Tensor) -> torch.Tensor:
    """Apply a channel-wise norm to a ``[B, L, C]`` token stream.

    Activations travel on the trainable plane dtype (fp32) while a frozen core norm
    keeps the checkpoint dtype (fp16), and ``F.group_norm`` rejects mixed dtypes --
    so every frozen module consumes its own parameter dtype.
    """
    param = getattr(norm, "weight", None)
    if param is not None and tokens.dtype != param.dtype:
        tokens = tokens.to(param.dtype)
    if isinstance(norm, nn.GroupNorm):
        return norm(tokens.transpose(1, 2)).transpose(1, 2)
    return norm(tokens)


class LdmGEGLU(nn.Module):
    """``ff.net.0`` -- gate half goes through GELU, matching the stored ``[2*inner, d]``.

    The gate is the exact ``erf`` GELU the SDXL / diffusers reference ships
    (``approximate="none"``); the ``tanh`` form stays opt-in for callers that want it.
    """

    def __init__(self, dim: int, inner: int, *, approximate: str = "none") -> None:
        super().__init__()
        self.proj = nn.Linear(dim, 2 * inner)
        self.approximate = approximate

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - via parent
        projected = self.proj(x)
        value, gate = projected.chunk(2, dim=-1)
        return value * F.gelu(gate, approximate=self.approximate)


class LdmFeedForward(nn.Module):
    """``ff`` = ``Sequential(GEGLU, Identity, Linear)`` so keys land on ``net.0`` / ``net.2``."""

    def __init__(self, dim: int, inner: int, *, approximate: str = "none") -> None:
        super().__init__()
        self.net = nn.Sequential(
            LdmGEGLU(dim, inner, approximate=approximate), nn.Identity(), nn.Linear(inner, dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


#: SDXL-family attention widths are all multiples of 64 and every release splits
#: them at ``head_dim = 64`` (320 -> 5 heads, 640 -> 10, 1280 -> 20).  A tensor table
#: carries no head count, so this constant is what recovers the split.
CANONICAL_HEAD_DIM = 64
#: Reachable only for sub-canonical widths (synthetic fixtures), never for a real core.
LEGACY_HEADS = 8


def resolve_head_layout(
    dim: int,
    *,
    heads: int | None = None,
    head_dim: int | None = None,
) -> tuple[int, int]:
    """Decide ``(heads, head_dim)`` for an attention width, identically everywhere.

    Precedence: an explicit ``head_dim`` that divides the width, then the SDXL rule
    (a width that is a multiple of 64 splits at ``head_dim = 64``), then an explicit
    ``heads``, then the largest divisor the width can carry.  So every real 640 /
    1280 block -- ``attn1``, ``attn2``, the ``attn2`` subset and the full rebuild --
    resolves to 10 / 20 heads of 64, while a tiny fixture width still builds instead
    of collapsing onto a single head.
    """
    width = int(dim)
    if width < 1:
        raise RuntimeLoadError(f"attention width must be positive, got {dim}")
    if head_dim is not None and int(head_dim) >= 1 and width % int(head_dim) == 0:
        return width // int(head_dim), int(head_dim)
    if width >= CANONICAL_HEAD_DIM and width % CANONICAL_HEAD_DIM == 0:
        return width // CANONICAL_HEAD_DIM, CANONICAL_HEAD_DIM
    if heads is not None and int(heads) >= 1 and width % int(heads) == 0:
        return int(heads), width // int(heads)
    for candidate in range(min(width, LEGACY_HEADS), 0, -1):
        if width % candidate == 0:
            return candidate, width // candidate
    return 1, width  # pragma: no cover - every width >= 1 divides by 1


class LdmAttention(nn.Module):
    """Single fused projection attention: ``to_q/to_k/to_v`` (no bias) + ``to_out.0``."""

    def __init__(
        self,
        dim: int,
        context_dim: int | None = None,
        heads: int | None = None,
        *,
        head_dim: int | None = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        in_dim = int(context_dim or dim)
        self.dim = int(dim)
        self.heads, self.dim_head = resolve_head_layout(dim, heads=heads, head_dim=head_dim)
        self.scale = self.dim_head**-0.5
        self.to_q = nn.Linear(dim, dim, bias=bias)
        self.to_k = nn.Linear(in_dim, dim, bias=bias)
        self.to_v = nn.Linear(in_dim, dim, bias=bias)
        self.to_out = nn.Sequential(nn.Linear(dim, dim), nn.Identity())

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.reshape(batch, length, self.heads, self.dim_head).transpose(1, 2)

    def forward(self, hidden: torch.Tensor, context: torch.Tensor | None = None) -> torch.Tensor:
        source = hidden if context is None else context
        # the projections are frozen core weights: they consume their own dtype, so an
        # fp32 activation stream can drive an fp16 block (the Phase 2a / 2b shape)
        core = self.to_q.weight.dtype
        query = self._split(self.to_q(hidden.to(core)))
        key = self._split(self.to_k(source.to(core)))
        value = self._split(self.to_v(source.to(core)))
        # the attention maths itself stays fp32 when the core is half precision
        compute = torch.float32 if core in (torch.float16, torch.bfloat16) else core
        query, key, value = query.to(compute), key.to(compute), value.to(compute)
        # fused SDPA, never the score matrix: materialising ``query @ key.T`` costs
        # O(N^2) and at a 64x64 latent (N=4096, 10 heads, fp32 upcast) that is
        # 640.00 MiB *per layer* -- the exact allocation that OOMed the real
        # Phase 2b coupling step.  SDPA folds softmax into the kernel.
        merged = F.scaled_dot_product_attention(query, key, value, scale=self.scale)
        merged = merged.transpose(1, 2).reshape(hidden.shape[0], hidden.shape[1], self.dim)
        return self.to_out[0](merged.to(core))


class LdmTransformerBlock(nn.Module):
    """self-attn -> cross-attn -> GEGLU FF, each behind a per-token LayerNorm."""

    def __init__(
        self,
        dim: int,
        context_dim: int,
        heads: int | None = None,
        ff_inner: int = 0,
        norm_groups: int = 32,
        *,
        head_dim: int | None = None,
        approximate: str = "none",
    ) -> None:
        super().__init__()
        inner = int(ff_inner or 4 * dim)
        # ``norm_groups`` is deliberately not used here: the reference normalises
        # tokens, not channels (see ``_token_norm``), and the keyword stays in the
        # signature so the ldm-named builders keep one single norm dial.
        self.norm1 = _token_norm(dim)
        self.attn1 = LdmAttention(dim, None, heads, head_dim=head_dim)
        self.norm2 = _token_norm(dim)
        self.attn2 = LdmAttention(dim, context_dim, heads, head_dim=head_dim)
        self.norm3 = _token_norm(dim)
        self.ff = LdmFeedForward(dim, inner, approximate=approximate)

    def forward(self, tokens: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        tokens = tokens + self.attn1(_channel_norm(self.norm1, tokens))
        tokens = tokens + self.attn2(_channel_norm(self.norm2, tokens), context)
        return tokens + self.ff(_channel_norm(self.norm3, tokens))


class LdmZeroBlock(nn.Module):
    """Zero-init cross-block: ``norm`` / ``proj_in`` / ``transformer_blocks`` / ``proj_out``.

    The checkpoint stores the projections as 2-D ``[d, d]`` matrices, so they become
    ``nn.Linear``; 4-D entries would become ``1x1`` convolutions instead.
    """

    def __init__(
        self,
        dim: int,
        context_dim: int,
        depth: int = 1,
        heads: int | None = None,
        ff_inner: int = 0,
        norm_groups: int = 32,
        *,
        head_dim: int | None = None,
        geglu: bool = True,
        proj_weight_shape: Sequence[int] | None = None,
        approximate: str = "none",
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        shape = tuple(proj_weight_shape or (dim, dim))
        self.norm = _group_norm(dim, norm_groups)
        self.proj_in = _module_from_weight(shape, bias=True)
        self.linear_proj = isinstance(self.proj_in, nn.Linear)
        self.transformer_blocks = nn.ModuleList(
            [
                LdmTransformerBlock(
                    dim,
                    context_dim,
                    heads,
                    ff_inner if geglu else 4 * dim,
                    norm_groups,
                    head_dim=head_dim,
                    approximate=approximate,
                )
                for _ in range(max(1, int(depth)))
            ]
        )
        self.proj_out = _module_from_weight(shape, bias=True)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        skip = x
        batch, channels, height, width = x.shape
        hidden = self.norm(x)
        if self.linear_proj:
            # reference layout: rearrange to tokens *before* the Linear projections
            tokens = hidden.flatten(2).transpose(1, 2)
            tokens = _module_apply(self.proj_in, tokens)
            for block in self.transformer_blocks:
                tokens = block(tokens, context)
            tokens = _module_apply(self.proj_out, tokens)
            out = tokens.transpose(1, 2).reshape(batch, channels, height, width)
        else:  # pragma: no cover - conv-shaped projection variant
            hidden = _module_apply(self.proj_in, hidden)
            channels = hidden.shape[1]
            tokens = hidden.flatten(2).transpose(1, 2)
            for block in self.transformer_blocks:
                tokens = block(tokens, context)
            out = tokens.transpose(1, 2).reshape(batch, channels, height, width)
            out = _module_apply(self.proj_out, out)
        return out + skip


def _module_apply(module: nn.Module, tensor: torch.Tensor) -> torch.Tensor:
    """Run a Linear / Conv2d in reduced precision without upcasting weights."""
    weight = getattr(module, "weight", None)
    if weight is not None and tensor.dtype != weight.dtype:
        tensor = tensor.to(weight.dtype)
    return module(tensor)


class LdmResnetBlock(nn.Module):
    """``in_layers.0/2`` + ``emb_layers.1`` + ``out_layers.0/3`` (+ ``skip_connection``)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        emb_dim: int,
        norm_groups: int = 32,
        *,
        has_skip: bool = False,
    ) -> None:
        super().__init__()
        self.in_layers = nn.Sequential(
            _group_norm(in_channels, norm_groups),
            nn.SiLU(),
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
        )
        self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, out_channels))
        self.out_layers = nn.Sequential(
            _group_norm(out_channels, norm_groups),
            nn.SiLU(),
            nn.Identity(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
        )
        self.skip_connection = (
            nn.Conv2d(in_channels, out_channels, 1) if has_skip else nn.Identity()
        )

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        hidden = self.in_layers(x)
        hidden = hidden + self.emb_layers(emb)[:, :, None, None]
        hidden = self.out_layers(hidden)
        return self.skip_connection(x) + hidden


class LdmDownsample(nn.Module):
    """``op`` -- strided 3x3 convolution."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.op = nn.Conv2d(in_channels, out_channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class LdmUpsample(nn.Module):
    """``conv`` -- nearest 2x upsample followed by a 3x3 convolution."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


# --------------------------------------------------------------------------- #
# the UNet itself, assembled from the spec
# --------------------------------------------------------------------------- #
def _zero_proj_shape(block: BlockSpec, shapes: Mapping[str, Sequence[int]] | None) -> tuple[int, ...]:
    if shapes:
        shape = shapes.get(f"{block.path}.proj_in.weight")
        if shape:
            return tuple(int(d) for d in shape)
    return (block.dim, block.dim)


def build_block(
    block: BlockSpec,
    *,
    emb_dim: int,
    norm_groups: int = 32,
    heads: int | None = None,
    shapes: Mapping[str, Sequence[int]] | None = None,
    head_dim: int | None = None,
    approximate: str = "none",
) -> nn.Module:
    """Instantiate the one module whose parameter names are this block's keys."""
    if block.kind == KIND_RESNET:
        return LdmResnetBlock(
            block.in_channels,
            block.out_channels,
            emb_dim,
            norm_groups,
            has_skip=block.has_skip,
        )
    if block.kind == KIND_DOWN:
        return LdmDownsample(block.in_channels, block.out_channels)
    if block.kind == KIND_UP:
        return LdmUpsample(block.in_channels, block.out_channels)
    if block.kind == KIND_CONV_IN:
        layer = nn.Conv2d(block.in_channels, block.out_channels, 3, padding=1)
        return layer
    return LdmZeroBlock(
        block.dim,
        block.ctx_dim,
        depth=block.depth,
        heads=heads,
        head_dim=head_dim,
        ff_inner=block.ff_inner,
        norm_groups=norm_groups,
        geglu=block.geglu,
        proj_weight_shape=_zero_proj_shape(block, shapes),
        approximate=approximate,
    )


class LiteSdxlUnet(nn.Module):
    """l-d-m layout UNet rebuilt from a tensor table (no ``diffusers`` dependency).

    ``forward`` mirrors the reference layout that ``validate_unet_spec`` proves:
    each input group contributes one skip, and every output group concatenates the
    popped skip *before* its first resnet (that is why the first resnet of a group
    sees ``hidden + skip`` input channels).
    """

    def __init__(
        self,
        spec: UnetSpec,
        *,
        shapes: Mapping[str, Sequence[int]] | None = None,
        norm_groups: int = 32,
        heads: int | None = None,
        approximate: str = "none",
        head_dim: int | None = None,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        problems = validate_unet_spec(spec)
        if problems:
            raise RuntimeLoadError("; ".join(problems))
        self.spec = spec
        # activation recomputation: only ever on while a graph is actually being
        # built, so pure inference (the OFF/ON comparison) pays nothing for it
        self.gradient_checkpointing = bool(gradient_checkpointing)
        # L2 sliding-window residency (None => today's fully resident behaviour)
        self.residency = None
        self.model_channels = int(spec.model_channels)
        self.emb_dim = int(spec.emb_dim)
        self.adm_in_channels = int(spec.adm_in_channels)
        self.context_dim = int(spec.ctx_dim)
        self.time_embed = nn.Sequential(
            nn.Linear(self.model_channels, self.emb_dim),
            nn.SiLU(),
            nn.Linear(self.emb_dim, self.emb_dim),
        )
        self.label_emb = nn.ModuleList()
        if self.adm_in_channels:
            self.label_emb.append(
                nn.Sequential(
                    nn.Linear(self.adm_in_channels, self.emb_dim),
                    nn.SiLU(),
                    nn.Linear(self.emb_dim, self.emb_dim),
                )
            )
        kwargs = {
            "emb_dim": self.emb_dim,
            "norm_groups": norm_groups,
            "heads": heads,
            "head_dim": head_dim,
            "shapes": shapes,
            "approximate": approximate,
        }
        self.input_blocks = nn.ModuleList(
            nn.ModuleList(build_block(block, **kwargs) for block in group.blocks)
            for group in spec.groups_in
        )
        self.middle_block = nn.ModuleList(
            build_block(block, **kwargs) for group in spec.groups_mid for block in group.blocks
        )
        self.output_blocks = nn.ModuleList(
            nn.ModuleList(build_block(block, **kwargs) for block in group.blocks)
            for group in spec.groups_out
        )
        final = int(spec.groups_out[-1].out_channels or self.model_channels)
        self.final_channels = final
        self.out = nn.Sequential(
            _group_norm(final, norm_groups),
            nn.SiLU(),
            nn.Conv2d(final, int(spec.out_channels), 3, padding=1),
        )

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Turn activation recomputation on/off for the block loops."""
        self.gradient_checkpointing = bool(enabled)

    def _run(self, block: nn.Module, hidden: torch.Tensor, emb: torch.Tensor, ctx: torch.Tensor):
        if isinstance(block, LdmResnetBlock):
            return block(hidden, emb)
        if isinstance(block, LdmZeroBlock):
            return block(hidden, ctx)
        return block(hidden)

    def _block_id(self, stage: str, group: int = -1, index: int = -1) -> str:
        """Block id in *module-tree* form, so ids match the checkpoint keys."""
        if stage in ("time_embed", "label_emb", "out"):
            return stage
        if group < 0:
            return f"{stage}_block.{index}"
        return f"{stage}_blocks.{group}.{index}"

    def enable_block_streaming(
        self,
        controller: Any,
    ) -> None:
        """Attach an L2 sliding-window residency controller (None detaches)."""
        self.residency = controller

    def _run_block(
        self,
        block: nn.Module,
        hidden: torch.Tensor,
        emb: torch.Tensor,
        ctx: torch.Tensor,
        block_id: str | None = None,
    ) -> torch.Tensor:
        """One block, wrapped in non-reentrant checkpointing while a graph is live.

        ``use_reentrant=False`` is required: the reentrant path warns loudly and
        detaches whenever *no* block input is a differentiable leaf, which is the
        normal shape here (the whole UNet is frozen and only the conditioning
        ``ctx`` trains).  The non-reentrant path is exact and silent, and under
        ``torch.no_grad()`` there is no graph to trade, so the flag is inert.
        """
        resident = self.residency
        if resident is not None and block_id:
            resident.acquire(block_id)
        try:
            if not (self.gradient_checkpointing and torch.is_grad_enabled()):
                out = self._run(block, hidden, emb, ctx)
            else:
                out = activation_checkpoint(
                    self._run, block, hidden, emb, ctx, use_reentrant=False
                )
        finally:
            if resident is not None and block_id:
                resident.release(block_id)
        return out

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        added_cond_kwargs: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        # Which plane do these weights actually compute on?  ``dtype`` was the
        # old answer and it sufficed while a whole UNet lived on one device, but
        # the render path hands this module tensors that were built somewhere
        # else (a bank on the card, a remembered conditioning row off disk) and a
        # dtype-only match still raises ``mat1 and mat2 must be on the same
        # device``.  Device therefore comes from a parameter that really has
        # bytes -- never a meta placeholder -- and every tensor the forward reads
        # is asked to follow it.
        device, dtype = module_plane(self)
        plane: tuple[Any, Any] = (device, dtype)
        sample = on_plane(sample, plane)
        resident = self.residency
        if resident is not None:
            resident.acquire("time_embed")
        # device only: the sinusoidal table already upcasts to fp32 and pinning
        # the timestep to bf16 here would quantise 999 to a coarser grid.
        emb = self.time_embed(
            _sinusoidal_embedding(
                self.model_channels, on_plane(timestep, (device, None))
            ).to(dtype)
        )
        if resident is not None:
            resident.release("time_embed")
        if len(self.label_emb):
            if resident is not None:
                resident.acquire("label_emb.0")
            try:
                pooled = added_cond_kwargs["text_embeds"]
                time_ids = added_cond_kwargs["time_ids"]
            except (KeyError, TypeError) as exc:
                raise RuntimeLoadError(
                    "this UNet has adm_in_channels and needs added_cond_kwargs with "
                    "'text_embeds' and 'time_ids'"
                ) from exc
            adm = self.label_emb[0](
                torch.cat(
                    [on_plane(pooled, plane), on_plane(time_ids, plane)], dim=-1
                )
            )
            emb = emb + adm
            if resident is not None:
                resident.release("label_emb.0")
        ctx = on_plane(encoder_hidden_states, plane)
        skips: list[torch.Tensor] = []
        hidden = sample
        for gi, group in enumerate(self.input_blocks):
            for bi, block in enumerate(group):
                hidden = self._run_block(block, hidden, emb, ctx, self._block_id("input", gi, bi))
            skips.append(hidden)
        for bi, block in enumerate(self.middle_block):
            hidden = self._run_block(block, hidden, emb, ctx, self._block_id("middle", -1, bi))
        for gi, group in enumerate(self.output_blocks):
            skip = skips.pop()
            if skip.shape[2:] != hidden.shape[2:]:  # pragma: no cover - resolution guard
                raise RuntimeLoadError(
                    f"skip resolution {tuple(skip.shape[2:])} != hidden {tuple(hidden.shape[2:])}"
                )
            hidden = torch.cat([hidden, skip], dim=1)
            for bi, block in enumerate(group):
                hidden = self._run_block(block, hidden, emb, ctx, self._block_id("output", gi, bi))
        if skips:  # pragma: no cover - balanced by validate_unet_spec
            raise RuntimeLoadError(f"{len(skips)} skips left unconsumed")
        if resident is not None:
            resident.acquire("out")
        result = self.out(hidden)
        if resident is not None:
            resident.release("out")
            resident.end_pass()
        return result

    def describe(self) -> dict[str, Any]:
        return self.spec.as_dict()

    def streaming_stats(self) -> dict[str, Any] | None:
        """Residency bookkeeping of the attached controller, if any."""
        return None if self.residency is None else self.residency.stats()


def build_unet_from_spec(
    spec: UnetSpec,
    *,
    shapes: Mapping[str, Sequence[int]] | None = None,
    norm_groups: int = 32,
    heads: int | None = None,
    approximate: str = "none",
    head_dim: int | None = None,
    gradient_checkpointing: bool = False,
) -> LiteSdxlUnet:
    return LiteSdxlUnet(
        spec,
        shapes=shapes,
        norm_groups=norm_groups,
        heads=heads,
        approximate=approximate,
        head_dim=head_dim,
        gradient_checkpointing=gradient_checkpointing,
    )


def header_shape_table(tensors: Sequence[TensorEntry] | Mapping[str, Any]) -> dict[str, tuple[int, ...]]:
    if isinstance(tensors, Mapping):
        return {str(k): tuple(int(d) for d in v) for k, v in tensors.items()}
    return {entry.name: tuple(int(d) for d in entry.shape) for entry in tensors}


def match_unet_state_to_header(
    model: LiteSdxlUnet, *, prefix: str = "", header: StHeader | None = None,
    shapes: Mapping[str, Sequence[int]] | None = None,
) -> dict[str, Any]:
    """Compare the built module tree against the checkpoint key table, byte-free."""
    table: dict[str, tuple[int, ...]]
    if header is not None:
        table = {
            entry.name[len(prefix):]: tuple(int(d) for d in entry.shape)
            for entry in header.tensors
            if classify_component(entry.name) == "unet" and entry.name.startswith(prefix)
        }
    else:
        table = {str(k): tuple(int(d) for d in v) for k, v in (shapes or {}).items()}
    built = {name: tuple(int(d) for d in value.shape) for name, value in model.state_dict().items()}
    missing = sorted(set(table) - set(built))
    unexpected = sorted(set(built) - set(table))
    mismatched = sorted(name for name in set(built) & set(table) if built[name] != table[name])
    return {
        "n_header": len(table),
        "n_built": len(built),
        "missing_in_module": missing[:12],
        "unexpected_in_module": unexpected[:12],
        "shape_mismatch": mismatched[:12],
        "exact": not (missing or unexpected or mismatched),
    }


def structural_check_unet(
    path: str | Path,
    *,
    header: StHeader | None = None,
    norm_groups: int = 32,
    heads: int | None = None,
    head_dim: int | None = None,
) -> dict[str, Any]:
    """Build the whole UNet on the ``meta`` device: key/shape proof, zero allocation."""
    st = open_header(path, header=header)
    spec = derive_unet_spec(st)
    table = header_shape_table([e for e in st.tensors if classify_component(e.name) == "unet"])
    with torch.device("meta"):
        model = build_unet_from_spec(
            spec, shapes=table, norm_groups=norm_groups, heads=heads, head_dim=head_dim
        )
    report = match_unet_state_to_header(model, prefix=spec.prefix, header=st)
    report["spec"] = spec.as_dict()
    report["validate_problems"] = validate_unet_spec(spec)
    return report


# --------------------------------------------------------------------------- #
# VAE: header -> diffusers config, and ldm <-> diffusers key mapping
# --------------------------------------------------------------------------- #
#: Not recoverable from a tensor table; SDXL-family defaults, documented as assumptions.
VAE_ACT_FN = "silu"
VAE_SCALING_FACTOR = 0.13025

_ATTN_VAE_LEAVES = {
    "norm": "group_norm",
    "q": "to_q",
    "k": "to_k",
    "v": "to_v",
    "proj_out": "to_out.0",
}


#: ldm VAE keys that are legitimately identical on the diffusers side.
_VAE_IDENTITY = (
    "quant_conv",
    "post_quant_conv",
    "encoder.conv_in",
    "encoder.conv_out",
    "decoder.conv_in",
    "decoder.conv_out",
)


def _vae_identity_key_ok(name: str) -> bool:
    """True when an unchanged ldm key is expected to be unchanged in diffusers."""
    return any(name == head or name.startswith(head + ".") for head in _VAE_IDENTITY)


@dataclass
class VaeKeyMap:
    """ldm key -> diffusers key, plus the entries that need a ``1x1`` squeeze."""

    mapped: dict[str, str] = field(default_factory=dict)
    reshapes: tuple[str, ...] = ()
    unmapped: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_mapped": len(self.mapped),
            "n_reshape": len(self.reshapes),
            "n_unmapped": len(self.unmapped),
            "unmapped_sample": list(self.unmapped)[:12],
            "reshape_sample": list(self.reshapes)[:12],
        }


def _vae_names(header: StHeader) -> list[str]:
    """VAE tensor names, container prefix removed."""
    _, table = _vae_shape_table(header)
    return sorted(table)


#: Container prefix in front of the ldm VAE keys (``first_stage_model.`` for SDXL).
_VAE_PREFIXES = ("first_stage_model.", "autoencoder_kl.", "vae.", "")


def vae_prefix(names: Iterable[str]) -> str:
    """The VAE container prefix actually used by this checkpoint."""
    for candidate in _VAE_PREFIXES:
        if any(name.startswith(candidate + "encoder.conv_in.") for name in names):
            return candidate
    return ""


def _vae_shape_table(header: StHeader) -> tuple[str, dict[str, tuple[int, ...]]]:
    """(prefix, shape table keyed by bare ldm names)."""
    full = {
        entry.name: tuple(int(d) for d in entry.shape)
        for entry in header.tensors
        if classify_component(entry.name) == "vae"
    }
    prefix = vae_prefix(full)
    return prefix, {name[len(prefix):]: shape for name, shape in full.items()}


def _vae_levels(names: Sequence[str], part: str, sub: str) -> list[int]:
    rx = re.compile(rf"^{part}\.{sub}\.(\d+)\.")
    return sorted({int(match.group(1)) for name in names if (match := rx.match(name))})


def derive_vae_config(
    header: StHeader, *, norm_groups: int = 32, scaling_factor: float | None = None
) -> dict[str, Any]:
    """Recover the SDXL ``AutoencoderKL`` config from the tensor shapes alone."""
    shapes = _vae_shape_table(header)[1]
    if "encoder.conv_in.weight" not in shapes or "decoder.conv_out.weight" not in shapes:
        raise RuntimeLoadError("not an ldm VAE: encoder.conv_in / decoder.conv_out missing")
    enc_levels = _vae_levels(list(shapes), "encoder", "down")
    dec_levels = _vae_levels(list(shapes), "decoder", "up")
    if not enc_levels or not dec_levels:
        raise RuntimeLoadError("VAE levels missing from the tensor table")
    channels: list[int] = []
    layers_per_block = 0
    for level in enc_levels:
        # The ldm VAE resnet naming is conv1/norm1/conv2/norm2 (not the UNet's
        # in_layers/out_layers), so the block channel comes from conv1.
        blocks = sorted(
            int(match.group(1))
            for name in shapes
            if (match := re.match(rf"^encoder\.down\.{level}\.block\.(\d+)\.conv1\.weight$", name))
        )
        if not blocks:
            raise RuntimeLoadError(f"encoder.down.{level} has no resnet blocks")
        last = blocks[-1]
        channels.append(int(shapes[f"encoder.down.{level}.block.{last}.conv1.weight"][0]))
        layers_per_block = max(layers_per_block, len(blocks))
    latent_channels = int(shapes.get("post_quant_conv.weight", (0, 0, 0, 0))[1]) or 4
    for dim in (int(shapes["encoder.conv_in.weight"][0]), *channels):
        if dim % norm_groups:
            raise RuntimeLoadError(f"norm_groups {norm_groups} does not divide {dim}")
    return {
        "in_channels": int(shapes["encoder.conv_in.weight"][1]),
        # diffusers wants one down/up block entry *per* ``block_out_channels``
        # level (the SDXL VAE config ships 4 + 4), hence the full length here.
        "out_channels": int(shapes["decoder.conv_out.weight"][0]),
        "down_block_types": tuple("DownEncoderBlock2D" for _ in channels),
        "up_block_types": tuple("UpDecoderBlock2D" for _ in channels),
        "block_out_channels": tuple(channels),
        "layers_per_block": int(layers_per_block),
        "latent_channels": int(latent_channels),
        "norm_num_groups": int(norm_groups),
        "act_fn": VAE_ACT_FN,
        "mid_block_add_attention": any(
            f"{part}.mid.attn_1.q.weight" in shapes for part in ("encoder", "decoder")
        ),
        "scaling_factor": float(VAE_SCALING_FACTOR if scaling_factor is None else scaling_factor),
        "n_enc_levels": len(enc_levels),
        "n_dec_levels": len(dec_levels),
    }


def ldm_to_diffusers_vae_key(name: str, *, n_dec_levels: int = 4) -> str:
    """One ldm VAE key -> its ``diffusers`` name (``1x1`` convs become matrices)."""
    if ".nin_shortcut." in name:
        name = name.replace(".nin_shortcut.", ".conv_shortcut.")
    if match := re.match(r"^encoder\.down\.(\d+)\.block\.(\d+)\.(.+)$", name):
        return f"encoder.down_blocks.{match.group(1)}.resnets.{match.group(2)}.{match.group(3)}"
    if match := re.match(r"^encoder\.down\.(\d+)\.downsample\.conv\.(.+)$", name):
        return f"encoder.down_blocks.{match.group(1)}.downsamplers.0.conv.{match.group(2)}"
    if match := re.match(r"^decoder\.up\.(\d+)\.block\.(\d+)\.(.+)$", name):
        level = int(n_dec_levels) - 1 - int(match.group(1))
        return f"decoder.up_blocks.{level}.resnets.{match.group(2)}.{match.group(3)}"
    if match := re.match(r"^decoder\.up\.(\d+)\.upsample\.conv\.(.+)$", name):
        level = int(n_dec_levels) - 1 - int(match.group(1))
        return f"decoder.up_blocks.{level}.upsamplers.0.conv.{match.group(2)}"
    if match := re.match(r"^(encoder|decoder)\.mid\.block_(\d+)\.(.+)$", name):
        return f"{match.group(1)}.mid_block.resnets.{int(match.group(2)) - 1}.{match.group(3)}"
    if match := re.match(r"^(encoder|decoder)\.mid\.attn_(\d+)\.(\w+)\.(.+)$", name):
        leaf = _ATTN_VAE_LEAVES.get(match.group(3))
        if leaf is None:  # pragma: no cover - unknown attention leaf
            return name
        return (
            f"{match.group(1)}.mid_block.attentions.{int(match.group(2)) - 1}.{leaf}.{match.group(4)}"
        )
    if match := re.match(r"^(encoder|decoder)\.norm_out\.(.+)$", name):
        return f"{match.group(1)}.conv_norm_out.{match.group(2)}"
    return name


def diffusers_to_ldm_vae_key(name: str, *, n_dec_levels: int = 4) -> str:
    """Inverse of :func:`ldm_to_diffusers_vae_key` (used to build synthetic fixtures)."""
    if ".conv_shortcut." in name:
        name = name.replace(".conv_shortcut.", ".nin_shortcut.")
    if match := re.match(r"^encoder\.down_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$", name):
        return f"encoder.down.{match.group(1)}.block.{match.group(2)}.{match.group(3)}"
    if match := re.match(r"^encoder\.down_blocks\.(\d+)\.downsamplers\.0\.conv\.(.+)$", name):
        return f"encoder.down.{match.group(1)}.downsample.conv.{match.group(2)}"
    if match := re.match(r"^decoder\.up_blocks\.(\d+)\.resnets\.(\d+)\.(.+)$", name):
        level = int(n_dec_levels) - 1 - int(match.group(1))
        return f"decoder.up.{level}.block.{match.group(2)}.{match.group(3)}"
    if match := re.match(r"^decoder\.up_blocks\.(\d+)\.upsamplers\.0\.conv\.(.+)$", name):
        level = int(n_dec_levels) - 1 - int(match.group(1))
        return f"decoder.up.{level}.upsample.conv.{match.group(2)}"
    if match := re.match(r"^(encoder|decoder)\.mid_block\.resnets\.(\d+)\.(.+)$", name):
        return f"{match.group(1)}.mid.block_{int(match.group(2)) + 1}.{match.group(3)}"
    if match := re.match(
        r"^(encoder|decoder)\.mid_block\.attentions\.(\d+)\.(group_norm|to_q|to_k|to_v|to_out\.0)\.(.+)$",
        name,
    ):
        leaf = next(key for key, value in _ATTN_VAE_LEAVES.items() if value == match.group(3))
        return f"{match.group(1)}.mid.attn_{int(match.group(2)) + 1}.{leaf}.{match.group(4)}"
    if match := re.match(r"^(encoder|decoder)\.conv_norm_out\.(.+)$", name):
        return f"{match.group(1)}.norm_out.{match.group(2)}"
    return name


def vae_key_mapping(header: StHeader) -> tuple[VaeKeyMap, dict[str, Any]]:
    """Map every VAE tensor to its diffusers name and report coverage."""
    prefix, shapes = _vae_shape_table(header)
    bare = sorted(shapes)
    dec_levels = _vae_levels(bare, "decoder", "up")
    n_dec = (max(dec_levels) + 1) if dec_levels else 4
    mapped: dict[str, str] = {}
    reshapes: list[str] = []
    unmapped: list[str] = []
    for name in bare:
        target = ldm_to_diffusers_vae_key(name, n_dec_levels=n_dec)
        if target == name and not _vae_identity_key_ok(name):
            unmapped.append(f"{prefix}{name}")
        mapped[f"{prefix}{name}"] = target
        shape = shapes[name]
        if len(shape) == 4 and shape[2] == shape[3] == 1 and ".attn_" in name:
            reshapes.append(f"{prefix}{name}")
    config = derive_vae_config(header)
    config["n_dec_levels"] = n_dec
    return VaeKeyMap(mapped=mapped, reshapes=tuple(reshapes), unmapped=tuple(unmapped)), config


# --------------------------------------------------------------------------- #
# Step 1 -- stream-verify the core: one tensor at a time, CLIP never read
# --------------------------------------------------------------------------- #
#: safetensors dtype tag -> torch dtype (and back).
_TORCH_DTYPE: dict[str, torch.dtype] = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
_DTYPE_TAG = {value: key for key, value in _TORCH_DTYPE.items()}


#: ``--dtype`` spellings understood by :func:`resolve_core_dtype` (``auto`` -> no
#: fixed dtype, the device decides).
CORE_DTYPE_ALIASES: dict[str, torch.dtype | None] = {
    "auto": None,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp16": torch.float16,
    "float16": torch.float16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def resolve_core_dtype(
    device: str, requested: str | torch.dtype = "auto"
) -> tuple[torch.dtype, dict[str, Any]]:
    """Pick the resident core dtype; on CUDA ``auto`` means ``bfloat16``.

    Why the default changed: the Phase 2b run on the real Illustrious UNet had a
    *finite* fp16 forward (every norm upcasts to fp32 internally) and a backward
    that is not, because a frozen fp16 weight path has to hold its own gradient in
    fp16 -- and 65504 is the ceiling there.  One NaN gradient reaches an Adam moment
    (``v = 0.999*v + nan``) and stays there until the boundary is restored, so every
    accept/reject score came back NaN at any learning rate: exactly the
    "14 attempts, 14 rollbacks, lr 5e-3 down to 1e-6 changes nothing" signature.
    ``bfloat16`` costs the same 2 bytes per element but carries the fp32 exponent,
    which removes the overflow instead of papering over it.

    ``auto`` on a **CPU** device resolves to ``float32``, not ``fp16``: the offline
    test suite proves exactness at ``atol=1e-5``, and a CPU fp16 core would both
    slow that down and change every number in it.  Callers that really want a
    half-precision core ask for ``fp16`` explicitly.

    ``torch.cuda.is_bf16_supported()`` is only ever asked for a CUDA device, so a
    ``--dry-run`` never touches the driver at all.
    """
    auto = False
    if isinstance(requested, torch.dtype):
        resolved = requested
        label = str(requested)
    else:
        label = str(requested).strip().lower()
        if label not in CORE_DTYPE_ALIASES:
            raise RuntimeLoadError(
                f"unknown core dtype {requested!r}; expected one of "
                + ", ".join(sorted(CORE_DTYPE_ALIASES))
            )
        resolved = CORE_DTYPE_ALIASES[label]
        auto = resolved is None
        if resolved is None:
            resolved = torch.float32

    cuda = str(device).startswith("cuda")
    if not auto:
        reason = "explicit request"
    elif cuda:
        supported = False
        if bool(torch.cuda.is_available()):
            supported = bool(torch.cuda.is_bf16_supported())
        resolved = torch.bfloat16 if supported else torch.float16
        reason = (
            "cuda with bf16 support: fp32-width exponent, so the UNet backward "
            "cannot overflow the way fp16 does"
            if supported
            else "cuda without bf16 support: fp16 fallback"
        )
    else:
        resolved = torch.float32
        reason = "cpu: fp16 compute would degrade every offline exactness assertion"
    return resolved, {
        "requested": label,
        "device": str(device),
        "auto": bool(auto),
        "resolved": str(resolved),
        "reason": reason,
    }


def module_plane(
    module: nn.Module, *, device: Any = None, dtype: Any = None
) -> tuple[Any, Any]:
    """Where ``module`` really computes, with placeholders ignored.

    ``next(module.parameters())`` is not a safe answer.  A block-streamed UNet
    parks every block that is not currently resident on the ``meta`` device
    (:meth:`BlockResidencyController._clean_drop`, which calls ``module.to(
    "meta")`` at this file's line 3158), and a meta placeholder describes a
    dtype perfectly while its device does not exist -- moving a live tensor onto
    it raises instead of being a no-op.

    So the two halves are looked for separately: the dtype from any parameter,
    the device only from one that really has bytes.  When nothing backs the
    module the caller's own value is handed back, and ``None`` there means
    "leave the input tensor exactly where it is".
    """
    seen_dtype: Any = None
    seen_device: Any = None
    for parameter in module.parameters():
        if seen_dtype is None:
            seen_dtype = parameter.dtype
        if not parameter.is_meta:
            seen_device = parameter.device
            break
    return (
        seen_device if seen_device is not None else device,
        seen_dtype if seen_dtype is not None else dtype,
    )


def on_plane(tensor: Any, plane: tuple[Any, Any]) -> Any:
    """``tensor`` restated on a :func:`module_plane` result.

    A ``None`` half of the plane means "do not move that half", which is what a
    fully meta module needs: its inputs have to stay on whatever device the
    streamed block will meet them on.
    """
    device, dtype = plane
    if (dtype is not None and tensor.dtype != dtype) or (
        device is not None and tensor.device != device
    ):
        return tensor.to(device=device, dtype=dtype)
    return tensor


def component_buckets(header: StHeader) -> dict[str, list[str]]:
    """Every tensor name grouped by :func:`classify_component`, sorted."""
    buckets: dict[str, list[str]] = {name: [] for name in COMPONENTS}
    for entry in header.tensors:
        buckets[classify_component(entry.name)].append(entry.name)
    for names in buckets.values():
        names.sort()
    return buckets


def stream_verify_sdxl_core(
    path: str | Path, *, header: StHeader | None = None
) -> dict[str, Any]:
    """Prove the core index by reading *only* UNet+VAE tensors, one at a time.

    ``safe_open`` serves each tensor from the mmap, it is checked and dropped
    before the next one, so host RAM never approaches the file size.  The CLIP
    counters are read from the header only -- ``n_clip_read`` is always 0.
    """
    st = open_header(path, header=header)
    buckets = component_buckets(st)
    table = st.by_name()
    core = sorted(buckets["unet"] + buckets["vae"])
    excluded = sorted(
        buckets["clip_l"] + buckets["clip_open_clip"] + buckets["other"]
    )
    shape_mismatch: list[str] = []
    dtype_mismatch: list[str] = []
    nonfinite: list[str] = []
    reads = 0
    payload = 0
    largest_bytes = 0
    largest_name = ""
    with safe_open(str(path), framework="pt") as handle:
        for name in core:
            tensor = handle.get_tensor(name)
            reads += 1
            entry = table[name]
            if tuple(tensor.shape) != tuple(entry.shape):
                shape_mismatch.append(name)
            if _DTYPE_TAG.get(tensor.dtype) != entry.dtype:
                dtype_mismatch.append(name)
            nbytes = int(tensor.numel()) * int(tensor.element_size())
            payload += nbytes
            if nbytes > largest_bytes:
                largest_bytes, largest_name = nbytes, name
            if not is_finite_tensor(tensor):
                nonfinite.append(name)
            del tensor
    return {
        "checkpoint": Path(st.path).name,
        "n_tensors_file": st.n_tensors,
        "n_unet": len(buckets["unet"]),
        "n_vae": len(buckets["vae"]),
        "n_core": len(core),
        "n_clip_excluded": len(excluded),
        "n_clip_read": 0,
        "n_other": len(buckets["other"]),
        "reads": reads,
        "payload_bytes": payload,
        "payload_gib": round(payload / GIB, 6),
        "largest_tensor": {"name": largest_name, "bytes": largest_bytes},
        "shape_mismatch": shape_mismatch[:12],
        "dtype_mismatch": dtype_mismatch[:12],
        "nonfinite": nonfinite[:12],
        "n_nonfinite": len(nonfinite),
        "peak_rss_mib": peak_rss_mib(),
        "ok": not (
            shape_mismatch
            or dtype_mismatch
            or nonfinite
            or reads != len(core)
            or len(excluded) == 0
        ),
    }


# --------------------------------------------------------------------------- #
# Step 2 -- representative cross-attention (attn2) subset, real weights
# --------------------------------------------------------------------------- #
_ATTN2_LEAF = ".attn2.to_k.weight"
_ATTN2_OWNERS = ("norm2.weight", "norm2.bias")


@dataclass
class Attn2Spec:
    """One real ``transformer_blocks.N`` cross-attention unit, from the header."""

    head: str
    dim: int
    ctx_dim: int
    tensors: tuple[str, ...]
    weight_bytes: int = 0

    @property
    def block_path(self) -> str:
        """The ``input_blocks.7.1`` style path this attn2 lives at."""
        head = self.head.split("transformer_blocks.")[0]
        return head.rstrip(".")

    def as_dict(self) -> dict[str, Any]:
        return {
            "block": self.block_path,
            "dim": self.dim,
            "context_dim": self.ctx_dim,
            "n_tensors": len(self.tensors),
            "weight_bytes": self.weight_bytes,
            "weight_mib": round(self.weight_bytes / MIB, 3),
        }


def attn2_specs(header: StHeader, *, max_blocks: int | None = 4) -> tuple[Attn2Spec, ...]:
    """Every ``attn2`` in the UNet, optionally thinned to a spread of blocks.

    Blocks are ordered by channel width and then sampled evenly, so a small
    ``max_blocks`` still covers the narrow *and* the wide cross-attention.
    """
    by_head: dict[str, list[TensorEntry]] = {}
    for entry in header.tensors:
        if not entry.name.endswith(_ATTN2_LEAF):
            continue
        if classify_component(entry.name) != "unet":
            continue
        by_head.setdefault(entry.name[: -len("attn2.to_k.weight")], []).append(entry)
    prefix_heads = sorted(by_head)
    if max_blocks is not None and 0 < max_blocks < len(prefix_heads):
        n = len(prefix_heads)
        picked = sorted(
            {round(index * (n - 1) / (max_blocks - 1)) for index in range(max_blocks)}
        )
        prefix_heads = [prefix_heads[index] for index in picked]
    by_entry = header.by_name()
    specs: list[Attn2Spec] = []
    for head in prefix_heads:
        entry = by_head[head][0]
        dim, ctx_dim = int(entry.shape[0]), int(entry.shape[1])
        names = sorted(
            name
            for name in by_entry
            if name.startswith(head)
            and (name[len(head):].startswith("attn2.") or name[len(head):] in _ATTN2_OWNERS)
        )
        specs.append(
            Attn2Spec(
                head=head,
                dim=dim,
                ctx_dim=ctx_dim,
                tensors=tuple(names),
                weight_bytes=sum(by_entry[name].length for name in names),
            )
        )
    return tuple(specs)


class Attn2Layer(nn.Module):
    """``norm2`` + ``attn2`` of one real transformer block (checkpoint key names)."""

    def __init__(
        self,
        spec: Attn2Spec,
        *,
        norm_groups: int = 32,
        heads: int | None = None,
        head_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.head = spec.head
        self.norm2 = _token_norm(spec.dim)
        self.attn2 = LdmAttention(spec.dim, spec.ctx_dim, heads, head_dim=head_dim)

    def forward(self, tokens: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return tokens + self.attn2(_channel_norm(self.norm2, tokens), context)


def _channel_window(tokens: torch.Tensor, dim: int) -> torch.Tensor:
    """Parameter-free width match for blocks sampled from different levels.

    A real SDXL selection spans 640 and 1280 channels, and the width normally
    changes inside the resnet blocks we deliberately did not load.  So each block
    sees the leading ``dim`` channels of the feature axis (``[B, L, C]``, the
    layout :meth:`LdmAttention.forward` consumes), zero-padded when it is wider.
    This is
    weight-free and deterministic, which is exactly what keeps the "``guest_lora``
    OFF is bit-identical" check exact: the same window applies with and without
    the interface.
    """
    channels = int(tokens.shape[-1])
    if channels == dim:
        return tokens
    if channels > dim:
        return tokens[..., :dim]
    return F.pad(tokens, (0, dim - channels))


class Attn2Stack(nn.Module):
    """The loaded cross-attention blocks, sharing one optional ``guest_lora``.

    :meth:`forward` computes the ``guest_lora`` delta *once* for the shared
    conditioning tensor: the single-file interface stores one guest adapter, so
    applying it per block would multiply the same trainable delta.
    """

    def __init__(self, layers: Sequence[Attn2Layer]) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)

    @property
    def dims(self) -> tuple[int, ...]:
        return tuple(int(layer.attn2.dim) for layer in self.layers)

    def forward(
        self,
        tokens: torch.Tensor,
        context: torch.Tensor,
        interface: nn.Module | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        delta = None
        if interface is not None:
            # the trainable plane may be fp32 while the core is fp16; fold in fp32 so a
            # strictly zero delta stays bit-identical to the bare stack
            plane = next((param.dtype for param in interface.parameters()), context.dtype)
            _, delta = interface.apply_guest(context.to(plane))
            context = (context.float() + delta.float()).to(context.dtype)
        hidden = tokens
        for layer in self.layers:
            hidden = layer(_channel_window(hidden, int(layer.attn2.dim)), context)
        return hidden, delta


@dataclass
class Attn2Bundle:
    """A resident subset of real cross-attention blocks."""

    stack: Attn2Stack
    specs: tuple[Attn2Spec, ...]
    n_tensors: int
    weight_bytes: int
    device: str
    dtype: torch.dtype

    @property
    def weight_mib(self) -> float:
        return round(self.weight_bytes / MIB, 3)

    def describe(self) -> dict[str, Any]:
        return {
            "n_blocks": len(self.specs),
            "dims": list(self.stack.dims),
            "n_tensors": self.n_tensors,
            "weight_bytes": self.weight_bytes,
            "weight_mib": self.weight_mib,
            "device": self.device,
            "dtype": str(self.dtype),
            "blocks": [spec.as_dict() for spec in self.specs],
        }


def load_sdxl_attn2_subset(
    path: str | Path,
    *,
    header: StHeader | None = None,
    max_blocks: int | None = 4,
    device: str = "cpu",
    dtype: torch.dtype = torch.float16,
    norm_groups: int = 32,
    heads: int | None = None,
    head_dim: int | None = None,
) -> Attn2Bundle:
    """Load only the ``attn2`` (+ ``norm2``) tensors of a few real blocks."""
    st = open_header(path, header=header)
    specs = attn2_specs(st, max_blocks=max_blocks)
    if not specs:
        raise RuntimeLoadError("no attn2 tensors found -- is this an SDXL UNet?")
    layers: list[Attn2Layer] = []
    n_tensors = 0
    weight_bytes = 0
    with safe_open(str(path), framework="pt") as handle:
        for spec in specs:
            layer = Attn2Layer(
                spec, norm_groups=norm_groups, heads=heads, head_dim=head_dim
            )
            rows: dict[str, torch.Tensor] = {}
            for name in spec.tensors:
                tensor = handle.get_tensor(name)
                rows[name[len(spec.head):]] = tensor.to(device=device, dtype=dtype)
                n_tensors += 1
                weight_bytes += tensor.numel() * tensor.element_size()
                del tensor
            want = set(layer.state_dict())
            if set(rows) != want:
                raise RuntimeLoadError(
                    f"{spec.block_path}: loaded {sorted(set(rows) - want)} unexpected / "
                    f"{sorted(want - set(rows))} missing"
                )
            layer.load_state_dict(rows, strict=True, assign=True)
            del rows
            layers.append(layer)
    return Attn2Bundle(
        stack=Attn2Stack(layers),
        specs=specs,
        n_tensors=n_tensors,
        weight_bytes=weight_bytes,
        device=str(device),
        dtype=dtype,
    )


# --------------------------------------------------------------------------- #
# Step 3 / Phase 2b -- real VAE and full UNet onto a device
# --------------------------------------------------------------------------- #
@dataclass
class VaeHandle:
    """A loaded (or only mapped) SDXL VAE, plus the mapping proof."""

    backend: str
    config: dict[str, Any]
    mapping: VaeKeyMap
    n_tensors: int
    weight_bytes: int
    device: str
    dtype: torch.dtype
    model: nn.Module | None = None
    rows: dict[str, torch.Tensor] | None = None

    @property
    def scaling_factor(self) -> float:
        return float(self.config.get("scaling_factor", VAE_SCALING_FACTOR))

    @property
    def weight_mib(self) -> float:
        return round(self.weight_bytes / MIB, 3)

    def decode(self, latent: torch.Tensor, *, rescale: bool = True) -> torch.Tensor:
        """``z -> image``; ``rescale`` undoes the SDXL latent scaling factor."""
        if self.model is None:
            raise RuntimeLoadError("this VaeHandle has no model (backend='mapping')")
        if rescale:
            latent = latent / self.scaling_factor
        core = next(self.model.parameters())
        if latent.dtype != core.dtype or latent.device != core.device:
            latent = latent.to(device=core.device, dtype=core.dtype)
        return self.model.decode(latent).sample

    def describe(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "n_tensors": self.n_tensors,
            "weight_bytes": self.weight_bytes,
            "weight_mib": self.weight_mib,
            "device": self.device,
            "dtype": str(self.dtype),
            "config": {
                key: value
                for key, value in self.config.items()
                if key not in ("down_block_types", "up_block_types")
            },
            "mapping": self.mapping.as_dict(),
            "scaling_factor": self.scaling_factor,
        }


def _vae_kwargs(config: Mapping[str, Any]) -> dict[str, Any]:
    """Config entries that ``AutoencoderKL.__init__`` actually accepts."""
    return {
        key: (list(value) if isinstance(value, tuple) else value)
        for key, value in config.items()
        if key not in ("n_enc_levels", "n_dec_levels")
    }


def load_sdxl_vae_only(
    path: str | Path,
    *,
    header: StHeader | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float16,
    backend: str = "diffusers",
    config: Mapping[str, Any] | None = None,
    norm_groups: int = 32,
) -> VaeHandle:
    """Load the 248 VAE tensors into ``diffusers.AutoencoderKL``, never the UNet.

    The eight ``1x1`` ``mid.attn_*`` convolutions become ``nn.Linear`` weights on
    the diffusers side, so they are squeezed here (see ``VaeKeyMap.reshapes``).
    ``backend="mapping"`` returns the mapped rows without importing diffusers.
    """
    st = open_header(path, header=header)
    mapping, derived = vae_key_mapping(st)
    if mapping.unmapped:
        raise RuntimeLoadError(
            f"unmapped VAE keys: {list(mapping.unmapped)[:6]}"
        )
    cfg = dict(config or derived)
    reshapes = set(mapping.reshapes)
    rows: dict[str, torch.Tensor] = {}
    weight_bytes = 0
    try:
        with safe_open(str(path), framework="pt") as handle:
            for source, target in sorted(mapping.mapped.items()):
                tensor = handle.get_tensor(source)
                weight_bytes += tensor.numel() * tensor.element_size()
                if source in reshapes:
                    rows[target] = tensor.reshape(int(tensor.shape[0]), int(tensor.shape[1])).to(
                        device=device, dtype=dtype
                    )
                else:
                    rows[target] = tensor.to(device=device, dtype=dtype)
                del tensor
    except BaseException:
        # same rule as the UNet: a half-read core may not stay on the card just
        # because the reader raised
        rows.clear()
        raise
    if backend == "mapping":
        return VaeHandle(
            backend="mapping",
            config=cfg,
            mapping=mapping,
            n_tensors=len(rows),
            weight_bytes=weight_bytes,
            device=str(device),
            dtype=dtype,
            rows=rows,
        )
    try:
        from diffusers import AutoencoderKL
    except Exception as exc:  # pragma: no cover - environment without diffusers
        raise RuntimeLoadError(
            "load_sdxl_vae_only(backend='diffusers') needs diffusers; "
            "use backend='mapping' for a diffusers-free check"
        ) from exc
    with torch.device("meta"):
        model = AutoencoderKL(**_vae_kwargs(cfg))
    want = set(model.state_dict())
    if want != set(rows):
        raise RuntimeLoadError(
            f"VAE key mismatch: missing={sorted(want - set(rows))[:6]} "
            f"unexpected={sorted(set(rows) - want)[:6]}"
        )
    model.load_state_dict(rows, strict=True, assign=True)
    del rows
    if any(parameter.is_meta for parameter in model.parameters()):  # pragma: no cover
        raise RuntimeLoadError("VAE still holds meta parameters after loading")
    return VaeHandle(
        backend="diffusers",
        config=cfg,
        mapping=mapping,
        n_tensors=len(mapping.mapped),
        weight_bytes=weight_bytes,
        device=str(device),
        dtype=dtype,
        model=model,
    )


@dataclass
class UnetHandle:
    """The full CLIP-free UNet as a ``LiteSdxlUnet`` on one device."""

    model: LiteSdxlUnet
    spec: UnetSpec
    n_tensors: int
    weight_bytes: int
    device: str
    dtype: torch.dtype

    @property
    def weight_gib(self) -> float:
        return round(self.weight_bytes / GIB, 4)

    def describe(self) -> dict[str, Any]:
        report = self.spec.as_dict()
        report.update(
            {
                "n_tensors": self.n_tensors,
                "weight_bytes": self.weight_bytes,
                "weight_gib": self.weight_gib,
                "device": self.device,
                "dtype": str(self.dtype),
            }
        )
        for key in ("input_groups", "middle_groups", "output_groups"):
            report.pop(key, None)
        return report


def load_sdxl_unet_only(
    path: str | Path,
    *,
    header: StHeader | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float16,
    norm_groups: int = 32,
    heads: int | None = None,
    head_dim: int | None = None,
    gradient_checkpointing: bool = False,
) -> UnetHandle:
    """Rebuild the whole UNet from its header -- for the 8010-stopped run.

    Tensor by tensor, so the host stays small; but on ``device="cpu"`` the real
    checkpoint still needs ~4.8 GiB of RAM, which is why the 8010-live unit test
    only loads the ``attn2`` subset.
    """
    st = open_header(path, header=header)
    spec = derive_unet_spec(st)
    unet_names = sorted(
        entry.name
        for entry in st.tensors
        if classify_component(entry.name) == "unet" and entry.name.startswith(spec.prefix)
    )
    keep = set(unet_names)
    table = {
        entry.name[len(spec.prefix):]: tuple(int(d) for d in entry.shape)
        for entry in st.tensors
        if entry.name in keep
    }
    with torch.device("meta"):
        model = build_unet_from_spec(
            spec,
            shapes=table,
            norm_groups=norm_groups,
            heads=heads,
            head_dim=head_dim,
            gradient_checkpointing=gradient_checkpointing,
        )
    match = match_unet_state_to_header(model, prefix=spec.prefix, header=st)
    if not match["exact"]:
        raise RuntimeLoadError(
            "UNet does not match its own header: "
            f"missing={match['missing_in_module']} unexpected={match['unexpected_in_module']} "
            f"shape_mismatch={match['shape_mismatch']}"
        )
    del table
    prefix = spec.prefix
    rows: dict[str, torch.Tensor] = {}
    weight_bytes = 0
    try:
        with safe_open(str(path), framework="pt") as handle:
            for name in unet_names:
                tensor = handle.get_tensor(name)
                weight_bytes += tensor.numel() * tensor.element_size()
                rows[name[len(prefix):]] = tensor.to(device=device, dtype=dtype)
                del tensor
        model.load_state_dict(rows, strict=True, assign=True)
    except BaseException:
        # half a core is the largest thing on the card at this point (measured:
        # 4.36 GiB of 4.78 GiB when the load ran out of room), and the traceback
        # of the error about to travel keeps this frame -- ``rows`` included --
        # alive, so the bytes only go back to the allocator if they are let go
        # here, before the caller's lease starts promoting the L2 banks
        rows.clear()
        raise
    del rows
    if any(parameter.is_meta for parameter in model.parameters()):  # pragma: no cover
        raise RuntimeLoadError("UNet still holds meta parameters after loading")
    return UnetHandle(
        model=model,
        spec=spec,
        n_tensors=len(unet_names),
        weight_bytes=weight_bytes,
        device=str(device),
        dtype=dtype,
    )


# --------------------------------------------------------------------------- #
# fp32 master weights over fp16 residents (the RW-arena micro-update path)
# --------------------------------------------------------------------------- #
def _copy_into_flat(flat: torch.Tensor, tensors: Sequence[torch.Tensor]) -> None:
    """State group -> an existing flat buffer, in place (``flat`` is written)."""
    pos = 0
    for tensor in tensors:
        width = int(tensor.numel())
        # ``view(-1)`` and not ``reshape``: a non-contiguous buffer has to raise
        # loudly instead of quietly writing into a temporary copy
        flat[pos : pos + width].copy_(tensor.view(-1))
        pos += width


def _copy_from_flat(flat: torch.Tensor, tensors: Sequence[torch.Tensor]) -> None:
    """A flat buffer -> state group, in place (every resident buffer is written)."""
    pos = 0
    for tensor in tensors:
        width = int(tensor.numel())
        tensor.view(-1).copy_(flat[pos : pos + width])
        pos += width


def _read_flat(tensors: Sequence[torch.Tensor], *, device: str | None = None) -> torch.Tensor:
    """One contiguous buffer holding a whole state group, end to end.

    A per-tensor copy costs the allocator one block per tensor (150 fragments for
    this interface-LoRA plane); one flat buffer is a single block.  Filling it
    slice-by-slice with ``copy_`` crosses devices without any temporary, so a
    GPU -> host mirror costs exactly its own bytes.
    """
    if not tensors:
        return torch.empty(0)
    first = tensors[0]
    target = first.device if device is None else torch.device(device)
    total = sum(int(tensor.numel()) for tensor in tensors)
    flat = torch.empty(total, dtype=first.dtype, device=target)
    _copy_into_flat(flat, tensors)
    return flat


@dataclass
class CommitBoundary:
    """A :class:`Fp32MasterWeights` rollback point -- the RW commit boundary.

    ``groups`` keeps one flat buffer per state group and ``device`` records where
    the mirror lives (host RAM by default, i.e. the ``J3`` tier that the ``J2``
    arena is allowed to spill a rollback onto).
    """

    groups: dict[str, torch.Tensor]
    version: int = 0
    device: str = "cpu"

    @property
    def nbytes(self) -> int:
        return sum(
            int(tensor.numel()) * int(tensor.element_size()) for tensor in self.groups.values()
        )

    @property
    def mib(self) -> float:
        """Size of the mirror, in MiB."""
        return round(self.nbytes / MIB, 3)


class Fp32MasterWeights:
    """Adam on fp32 masters while the resident weights stay fp16.

    Every :meth:`step` bumps ``version``, mirroring the RW-arena generation
    counter: the resident tensor is overwritten in place, never reallocated.
    """

    #: buffers that a :meth:`snapshot` boundary mirrors, in flat-copy order
    STATE_NAMES = ("master", "moment_one", "moment_two", "last_write")

    def __init__(
        self,
        named_params: Mapping[str, nn.Parameter] | Iterable[tuple[str, nn.Parameter]],
        *,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        if isinstance(named_params, Mapping):
            pairs = list(named_params.items())
        else:
            pairs = list(named_params)
        self.entries: list[tuple[str, nn.Parameter]] = [
            (str(name), param) for name, param in pairs if param.requires_grad
        ]
        if not self.entries:
            raise RuntimeLoadError("Fp32MasterWeights needs at least one trainable parameter")
        #: state groups, in :attr:`STATE_NAMES` order; all contiguous fp32
        self.master = [param.detach().float().clone() for _, param in self.entries]
        self.moment_one = [torch.zeros_like(tensor) for tensor in self.master]
        self.moment_two = [torch.zeros_like(tensor) for tensor in self.master]
        #: the in-place write applied by the most recent :meth:`step`
        self.last_write = [torch.zeros_like(tensor) for tensor in self.master]
        self.lr = float(lr)
        self.betas = tuple(float(beta) for beta in betas)
        self.eps = float(eps)
        self.version = 0

    @property
    def n_params(self) -> int:
        return len(self.entries)

    def zero_grad(self) -> None:
        for _, param in self.entries:
            if param.grad is not None:
                param.grad.detach_().zero_()

    def step(self, lr: float | None = None) -> int:
        """One in-place Adam write into every resident tensor.

        Every intermediate lands in an already-allocated buffer (the moments, and
        ``last_write`` as scratch): the RW-arena contract is *write, never
        reallocate*, and out-of-place Adam also churns the device allocator --
        measured on the auxiliary GPU, one out-of-place step pushed
        ``reserved`` 68 MiB above ``allocated`` with nothing live behind it.
        """
        rate = self.lr if lr is None else float(lr)
        self.version += 1
        beta_one, beta_two = self.betas
        correction_one = 1.0 - beta_one**self.version
        # ``(m2 / c2).sqrt()`` == ``sqrt(m2) / sqrt(c2)``, which is what the
        # scratch-buffer form below computes
        sqrt_correction_two = (1.0 - beta_two**self.version) ** 0.5
        for index, (_, param) in enumerate(self.entries):
            grad = param.grad
            if grad is None:
                continue
            gradient = grad.detach().float()
            if not bool(torch.isfinite(gradient).all()):
                # Never let a non-finite gradient into the moments: ``v`` keeps the
                # NaN forever (0.999*v + nan = nan) and every later accept/reject
                # score is NaN even after the rate drops.  Skipping the parameter
                # leaves master, both moments and the resident tensor untouched;
                # :func:`guarded_adam_writes` refuses the whole write one level up,
                # so this is the second line of defence.
                continue
            master = self.master[index]
            moment_one = self.moment_one[index]
            moment_two = self.moment_two[index]
            moment_one.mul_(beta_one).add_(gradient, alpha=1.0 - beta_one)
            moment_two.mul_(beta_two).addcmul_(gradient, gradient, value=1.0 - beta_two)
            write = self.last_write[index]
            torch.sqrt(moment_two, out=write)
            write.div_(sqrt_correction_two).add_(self.eps).reciprocal_()
            write.mul_(moment_one).div_(correction_one).mul_(rate)
            master.sub_(write)
            with torch.no_grad():
                param.data.copy_(master.to(param.dtype))
        return self.version

    def sync(self) -> None:
        """Push every fp32 master back into its resident tensor."""
        for index, (_, param) in enumerate(self.entries):
            with torch.no_grad():
                param.data.copy_(self.master[index].to(param.dtype))

    def _flat_boundary(self, device: str | None) -> dict[str, torch.Tensor]:
        groups: dict[str, torch.Tensor] = {}
        for name in self.STATE_NAMES:
            groups[name] = _read_flat(getattr(self, name), device=device)
        return groups

    def snapshot(self, *, device: str | None = "cpu") -> CommitBoundary:
        """Copy of masters + Adam moments + generation: an RW commit boundary.

        The mirror is **one flat buffer per state group**, and by default it lives
        in host RAM: kept per-tensor on the device it cost 198.7 MiB of live VRAM
        in 150 fragments on top of the 49.4 MiB trainable plane, which alone blew
        the 600 MiB live-service budget.  Host RAM is exactly the ``J3`` tier the
        ``J2`` arena may spill a rollback onto; the price is one PCIe round trip
        (~20 ms) per rejected write.  ``device=None`` mirrors on-device instead.
        """
        return CommitBoundary(
            groups=self._flat_boundary(device),
            version=int(self.version),
            device=str(self.master[0].device if device is None else device),
        )

    def advance(self, boundary: CommitBoundary) -> int:
        """Move an existing boundary up to the current state, in place.

        An accepted write needs no new allocation: the boundary buffer is simply
        overwritten with the state that was just committed.
        """
        for name in self.STATE_NAMES:
            _copy_into_flat(boundary.groups[name], getattr(self, name))
        boundary.version = int(self.version)
        return boundary.version

    def restore(self, boundary: CommitBoundary | Mapping[str, Any]) -> int:
        """Roll the arena back to a :meth:`snapshot` boundary, in place.

        Nothing is reallocated -- every resident buffer keeps its address, the
        boundary is copied back into it.  The generation counter goes back with
        the weights, so a rejected write leaves no trace: Adam's bias correction
        re-derives from the same state.
        """
        groups = boundary.groups if isinstance(boundary, CommitBoundary) else None
        if groups is None:
            if any(name not in boundary for name in self.STATE_NAMES):
                raise RuntimeLoadError("restore needs a snapshot() boundary")
            groups = {
                name: (
                    boundary[name]
                    if isinstance(boundary[name], torch.Tensor)
                    else _read_flat(boundary[name])
                )
                for name in self.STATE_NAMES
            }
        for name in self.STATE_NAMES:
            _copy_from_flat(groups[name], getattr(self, name))
        version = boundary.version if isinstance(boundary, CommitBoundary) else boundary.get("version")
        self.version = int(self.version if version is None else version)
        self.sync()
        return self.version

    def grad_report(self) -> dict[str, dict[str, Any]]:
        """Max |grad| per top-level region, over **finite** gradients only.

        The Phase 2b report claimed ``bridge: max_abs_grad = 0.0`` for a plane that
        was in fact full of NaN.  ``max`` is the reason, not the optimiser: in
        Python ``max(0.0, float("nan"))`` is ``0.0`` because NaN never compares
        greater, so a region whose first entry is NaN reads back as a flat zero --
        and a NaN behind a large finite value (``guest_lora`` at ~1.7e2) hides just
        as well.  Non-finite gradients are therefore counted in their own keys
        (``n_grad_params_non_finite`` / ``n_grad_elements_non_finite``) instead of
        being folded into the max, so "gradient never arrived" and "gradient was
        not a number" can never be confused again.
        """
        regions: dict[str, dict[str, Any]] = {}
        for name, param in self.entries:
            region = name.split(".")[0]
            row = regions.setdefault(
                region,
                {
                    "n_params": 0,
                    "n_with_grad": 0,
                    "max_abs_grad": 0.0,
                    "max_abs_update": 0.0,
                    "n_grad_params_non_finite": 0,
                    "n_grad_elements_non_finite": 0,
                    "n_update_params_non_finite": 0,
                },
            )
            row["n_params"] += 1
            grad = param.grad
            if grad is None:
                continue
            row["n_with_grad"] += 1
            detached = grad.detach()
            bad = int((~torch.isfinite(detached)).sum().item())
            if bad:
                row["n_grad_params_non_finite"] += 1
                row["n_grad_elements_non_finite"] += bad
            # NaN / Inf collapse to zero, so the max is a max over finite entries
            row["max_abs_grad"] = max(
                row["max_abs_grad"],
                float(torch.nan_to_num(detached.abs(), nan=0.0, posinf=0.0, neginf=0.0).max()),
            )
        # ``param`` is synced from the fp32 master inside ``step``, so the
        # resident-vs-master difference is always zero; report the write that was
        # actually applied in place (the RW-arena write magnitude) instead.
        for index, (name, _) in enumerate(self.entries):
            region = name.split(".")[0]
            write = self.last_write[index]
            row = regions[region]
            if bool((~torch.isfinite(write)).any()):
                row["n_update_params_non_finite"] += 1
            if write.numel():
                row["max_abs_update"] = max(
                    row["max_abs_update"],
                    float(
                        torch.nan_to_num(write.abs(), nan=0.0, posinf=0.0, neginf=0.0).max()
                    ),
                )
        return regions

    def non_finite_grads(self) -> dict[str, int]:
        """``{parameter: count}`` for every live gradient that holds NaN / Inf.

        Call it right after ``backward()`` and *before* any Adam write.  An empty
        dict means the plane is safe to step on.
        """
        bad: dict[str, int] = {}
        for name, param in self.entries:
            grad = param.grad
            if grad is None:
                continue
            count = int((~torch.isfinite(grad.detach())).sum().item())
            if count:
                bad[name] = count
        return bad

    def clip_grads_(self, max_norm: float = 1.0) -> dict[str, Any]:
        """Scale every live gradient so the global norm fits ``max_norm``.

        In place -- the grad buffers keep their addresses, the same arena contract
        as the weights.  Adam is invariant to a *constant* rescale of the gradient
        but not to a *spike*: ``v`` lags one step behind, so the first gradient
        through a freshly opened gate (measured ~1.7e2 on the real Illustrious
        stack) buys a full-rate write and walks straight off the trust region.
        A non-finite gradient is reported and left alone: scaling NaN is pointless,
        and the caller is expected to refuse the write instead.
        """
        row: dict[str, Any] = {"total_norm": 0.0, "coef": 1.0, "clipped": False, "n_non_finite": 0}
        limit = float(max_norm)
        total_sq = 0.0
        non_finite = 0
        pairs = [
            (param.grad) for _, param in self.entries if param.grad is not None
        ]
        for grad in pairs:
            detached = grad.detach().float()
            non_finite += int((~torch.isfinite(detached)).sum().item())
            total_sq += float(torch.linalg.vector_norm(detached).item()) ** 2
        total = float(total_sq**0.5)
        row["total_norm"] = total
        row["n_non_finite"] = non_finite
        if non_finite or not math.isfinite(total) or limit <= 0.0 or total <= limit:
            return row
        # same convention as ``torch.nn.utils.clip_grad_norm_``
        coef = limit / (total + 1e-6)
        for grad in pairs:
            grad.detach().mul_(coef)
        row["coef"] = float(coef)
        row["clipped"] = True
        return row

    def report(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "n_params": self.n_params,
            "lr": self.lr,
            "regions": self.grad_report(),
        }


def guarded_adam_writes(
    master: Fp32MasterWeights,
    evaluate: Callable[[], torch.Tensor],
    steps: int,
    *,
    shrink: float = 0.5,
    lr_floor: float = 1e-6,
    max_retries: int = 5,
    max_grad_norm: float = 1.0,
) -> dict[str, Any]:
    """In-place Adam writes that never commit a regression (RW trust region).

    ``evaluate()`` runs the forward at the *current* weights and returns a scalar
    loss.  Each of the ``steps`` slots **commits** one write: the write lands, is
    scored, and -- if it did not lower the loss -- is rolled back to the previous
    commit boundary and retried at half the rate, up to ``max_retries`` times.  A
    slot that fails even at ``lr_floor`` is skipped, so the loop degrades into
    "made no progress" rather than diverging.

    Only the call that actually needs a gradient gets one.  The three scoring
    calls -- the opening loss, the accept/reject probe and (by construction) every
    recomputation of the boundary -- run under ``torch.no_grad()``, so they build
    no graph at all; on a real 128x128 UNet a scored-only forward that *did* build
    a graph pinned several GiB of activations for nothing and was the second half
    of the Phase 2b OOM.  The writing call runs under ``torch.enable_grad()`` and
    drops its graph immediately after ``backward()``.

    That safeguard matters: with **real** checkpoint weights the conditioning
    path is orders of magnitude steeper than with a synthetic fixture (measured
    on the real Illustrious ``attn2`` stack: ``|grad|`` peak ~1e2..1e4), so a
    plain Adam write at the nominal rate overshoots the target and the loss grows
    by ~400x over three steps.  A random-access write into live weights must be
    bounded exactly like a write-budgeted arena commit, hence reject-and-shrink.

    Two more gates sit between ``backward()`` and the write, both added after the
    Phase 2b run burned 14 attempts on NaN:

    * **clipping** -- :meth:`Fp32MasterWeights.clip_grads_` before ``step``, so a
      first-step spike is scaled to ``max_grad_norm`` instead of buying a
      full-rate write (``clipped_writes`` counts how often that fired);
    * **refusal** -- if *any* live gradient holds NaN / Inf the write is dropped
      whole and the loop stops: the master, both moments and the resident plane
      are left exactly at the last commit boundary, ``refused_writes`` records it
      and ``grad_refusals`` names the parameters.  Halving the rate cannot fix a
      NaN (Adam normalises the magnitude away, which is why 5e-3 and 1e-6 behaved
      identically), so retrying six times per slot only spends another UNet
      forward + backward for nothing.  A refusal means the *core dtype* is the
      problem -- on an fp16 core that is a backward exponent overflow, and the
      answer is ``bfloat16`` (see :func:`resolve_core_dtype`), not a smaller lr.

    Scoring follows the same rule as before: only the writing call builds a graph,
    so the per-attempt call pattern is ``(write, score)`` -- except for a refused
    attempt, which never scores at all because it never wrote anything to score.

    Exactly one boundary buffer is allocated for the whole loop (host RAM, see
    :meth:`Fp32MasterWeights.snapshot`): an accepted write moves it forward with
    :meth:`Fp32MasterWeights.advance`, a rejected one is copied back out of it.

    Returns ``loss_curve`` (one entry per commit boundary, so monotonically
    non-increasing), ``loss_final``, ``accepted_writes``, ``rolled_back_writes``,
    ``write_attempts``, ``skipped_slots``, ``refused_writes``, ``clipped_writes``,
    ``grad_refusals``, ``rejected_scores``, ``boundary_mib``, ``lr_start`` /
    ``lr_final``, ``max_grad_norm``, ``peak_grad`` and
    ``peak_non_finite_grad_params`` per region.  Every attempt lands in exactly
    one bucket: ``write_attempts == accepted_writes + rolled_back_writes +
    refused_writes``.
    """
    rate = float(master.lr)
    floor = float(lr_floor)
    attempts = accepted = rollbacks = skipped = refused = clipped = 0
    with torch.no_grad():
        loss_now = float(evaluate().item())
    accepted_curve = [loss_now]
    rejected: list[float] = []
    refusals: list[dict[str, Any]] = []
    peak_grad: dict[str, float] = {}
    peak_bad: dict[str, int] = {}
    boundary = master.snapshot()
    stop = False
    for _slot in range(max(1, int(steps))):
        committed = False
        for _retry in range(1 + max(0, int(max_retries))):
            attempts += 1
            master.zero_grad()
            with torch.enable_grad():
                loss = evaluate()
                loss.backward()
            # release the graph before the score pass allocates again
            del loss
            for region, row in master.grad_report().items():
                peak_grad[region] = max(peak_grad.get(region, 0.0), float(row["max_abs_grad"]))
                peak_bad[region] = max(
                    peak_bad.get(region, 0), int(row["n_grad_params_non_finite"])
                )
            bad = master.non_finite_grads()
            if bad:
                # nothing is written, so nothing is scored: the plane is still the
                # last commit boundary, byte for byte
                refused += 1
                refusals.append(
                    {
                        "attempt": int(attempts),
                        "lr": float(rate),
                        "n_params": int(len(bad)),
                        "n_elements": int(sum(bad.values())),
                        "params": {name: int(count) for name, count in list(bad.items())[:8]},
                    }
                )
                master.zero_grad()
                stop = True
                break
            if float(max_grad_norm) > 0.0 and master.clip_grads_(max_grad_norm)["clipped"]:
                clipped += 1
            master.step(rate)
            with torch.no_grad():
                scored = float(evaluate().item())
            if math.isfinite(scored) and scored <= loss_now:
                master.advance(boundary)
                loss_now = scored
                accepted_curve.append(scored)
                accepted += 1
                committed = True
                break
            master.restore(boundary)
            rejected.append(scored)
            rollbacks += 1
            slower = max(floor, rate * float(shrink))
            if slower == rate:
                # already at the floor: re-running the identical write is pointless
                break
            rate = slower
        if not committed:
            skipped += 1
            if rate <= floor or stop:
                break
    return {
        "loss_curve": [float(value) for value in accepted_curve],
        "loss_final": loss_now,
        "accepted_writes": accepted,
        "rolled_back_writes": rollbacks,
        "write_attempts": attempts,
        "skipped_slots": skipped,
        "rejected_scores": rejected,
        "refused_writes": refused,
        "clipped_writes": clipped,
        "grad_refusals": refusals,
        "boundary_mib": float(boundary.mib),
        "lr_start": float(master.lr),
        "lr_final": rate,
        "max_grad_norm": float(max_grad_norm),
        "peak_grad": peak_grad,
        "peak_non_finite_grad_params": peak_bad,
    }


# --------------------------------------------------------------------------- #
# synthetic fixtures -- CPU tests and ``--dry-run`` with no download
# --------------------------------------------------------------------------- #:
#: Container prefixes a synthetic checkpoint mimics (real ComfyUI / SDXL layout).
UNET_CONTAINER = "model.diffusion_model."
VAE_CONTAINER = "first_stage_model."

#: ``(32, 64)`` keeps every VAE dimension divisible by the assumed ``norm_groups``.
TINY_VAE_CHANNELS = (32, 64)


def tiny_unet_spec(
    *,
    channels: Sequence[int] = (8, 16),
    context_dim: int = 24,
    depth: int = 1,
    sample_channels: int = 4,
    emb_dim: int = 0,
    adm_in_channels: int = ADM_IN_DIM,
) -> UnetSpec:
    """A tiny UNet in the *ldm* layout, hand-built so tests need no download.

    Topology (one downsample, four skip levels, one upsample) -- the same skip
    arithmetic as the real checkpoint, at ~1/2000 the size::

        input  0: conv_in 4 -> n                       skip 0: n  @ R
        input  1: res n -> n, zero(n)                  skip 1: n  @ R
        input  2: res n -> n, down n -> w              skip 2: w  @ R/2
        input  3: res w -> w                           skip 3: w  @ R/2
        middle    : res w -> w, zero(w), res w -> w
        output 0: res 2w -> w, res w -> w
        output 1: res 2w -> n, zero(n), up  n -> n     -> R
        output 2: res 2n -> n, zero(n)
        output 3: res 2n -> n

    ``tensor_names`` stays empty on purpose: the acceptance test is
    ``match_unet_state_to_header`` against the module tree, never a hand-written
    key list.
    """
    narrow, wide = int(channels[0]), int(channels[1])
    emb = int(emb_dim or 2 * wide)

    def res(path: str, in_ch: int, out_ch: int) -> BlockSpec:
        return BlockSpec(
            path=path,
            kind=KIND_RESNET,
            in_channels=in_ch,
            out_channels=out_ch,
            has_skip=in_ch != out_ch,
        )

    def zero(path: str, dim: int) -> BlockSpec:
        return BlockSpec(
            path=path,
            kind=KIND_ZERO,
            dim=dim,
            in_channels=dim,
            out_channels=dim,
            ctx_dim=int(context_dim),
            depth=int(depth),
            ff_inner=2 * dim,
            geglu=True,
        )

    conv_in = BlockSpec(
        path="input_blocks.0.0",
        kind=KIND_CONV_IN,
        in_channels=int(sample_channels),
        out_channels=narrow,
    )
    return UnetSpec(
        prefix="",
        groups_in=[
            GroupSpec("input_blocks", 0, [conv_in]),
            GroupSpec("input_blocks", 1, [res("input_blocks.1.0", narrow, narrow),
                                          zero("input_blocks.1.1", narrow)]),
            GroupSpec("input_blocks", 2, [res("input_blocks.2.0", narrow, narrow),
                                          BlockSpec("input_blocks.2.1", KIND_DOWN,
                                                    in_channels=narrow, out_channels=wide)]),
            GroupSpec("input_blocks", 3, [res("input_blocks.3.0", wide, wide)]),
        ],
        groups_mid=[
            GroupSpec("middle_block", 0, [res("middle_block.0", wide, wide),
                                          zero("middle_block.1", wide),
                                          res("middle_block.2", wide, wide)])
        ],
        groups_out=[
            GroupSpec("output_blocks", 0, [res("output_blocks.0.0", 2 * wide, wide),
                                           res("output_blocks.0.1", wide, wide)]),
            GroupSpec("output_blocks", 1, [res("output_blocks.1.0", 2 * wide, narrow),
                                           zero("output_blocks.1.1", narrow),
                                           BlockSpec("output_blocks.1.2", KIND_UP,
                                                     in_channels=narrow, out_channels=narrow)]),
            GroupSpec("output_blocks", 2, [res("output_blocks.2.0", 2 * narrow, narrow),
                                           zero("output_blocks.2.1", narrow)]),
            GroupSpec("output_blocks", 3, [res("output_blocks.3.0", 2 * narrow, narrow)]),
        ],
        in_channels=int(sample_channels),
        out_channels=int(sample_channels),
        model_channels=narrow,
        emb_dim=emb,
        adm_in_channels=int(adm_in_channels),
        ctx_dim=int(context_dim),
        n_tensors=0,
        n_params=0,
    )


def tiny_vae_config(*, levels: int = 2, latent_channels: int = 4) -> dict[str, Any]:
    """``AutoencoderKL`` kwargs for a synthetic VAE (diffusers, no download)."""
    return {
        "in_channels": 3,
        "out_channels": 3,
        "down_block_types": ["DownEncoderBlock2D"] * int(levels),
        "up_block_types": ["UpDecoderBlock2D"] * int(levels),
        "block_out_channels": list(TINY_VAE_CHANNELS[: int(levels)]),
        "layers_per_block": 1,
        "latent_channels": int(latent_channels),
        "norm_num_groups": 32,
        "act_fn": VAE_ACT_FN,
        "mid_block_add_attention": True,
        "scaling_factor": VAE_SCALING_FACTOR,
    }


def _synthetic_value(
    shape: Sequence[int], *, ones: bool, gen: torch.Generator, scale: float = 0.05
) -> torch.Tensor:
    """Deterministic payload: identity for 1-D norm gains, small noise elsewhere."""
    dims = tuple(int(d) for d in shape)
    if ones:
        return torch.ones(dims)
    return torch.randn(dims, generator=gen, dtype=torch.float32) * float(scale)


def _synthetic_norm_ones(name: str, shape: Sequence[int]) -> bool:
    return len(shape) == 1 and name.endswith(".weight")


#: A handful of CLIP tensors: the exclusion test needs them present but never read.
_TINY_CLIP_ROWS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("conditioner.embedders.0.transformer.text_model.encoder.layers.0.self_attn.q_proj.weight", (768, 768)),
    ("conditioner.embedders.0.transformer.text_model.encoder.layers.0.self_attn.q_proj.bias", (768,)),
    ("conditioner.embedders.0.transformer.text_model.pooler.dense.weight", (768, 768)),
    ("conditioner.embedders.1.model.text_projection", (1280, 1280)),
    ("conditioner.embedders.1.model.visual.transformer.resblocks.0.attn.qkv.weight", (3840, 1280)),
    ("conditioner.embedders.1.model.vision_encoder.class_embedding", (1024,)),
)


def write_synthetic_sdxl(
    path: str | Path,
    *,
    channels: Sequence[int] = (8, 16),
    context_dim: int = 24,
    depth: int = 1,
    dtype: str = "F16",
    with_clip: bool = True,
    poison: bool = False,
    seed: int = 1234,
) -> dict[str, Any]:
    """Write a small, complete SDXL-family checkpoint and self-verify it.

    Every UNet key comes out of ``LiteSdxlUnet.state_dict()`` and every VAE key
    out of ``AutoencoderKL.state_dict()`` reversed through
    :func:`diffusers_to_ldm_vae_key`, so the fixture proves the loader instead of
    freezing a hand-typed key list.  The returned dict already contains the
    ``structural_check_unet`` / ``vae_key_mapping`` / ``stream_verify_sdxl_core``
    reports; a broken fixture raises instead of silently returning.
    """
    target = Path(path)
    element = _TORCH_DTYPE.get(str(dtype))
    if element is None:
        raise RuntimeLoadError(f"unsupported synthetic dtype {dtype!r}")
    gen = torch.Generator().manual_seed(int(seed))
    spec = tiny_unet_spec(channels=channels, context_dim=context_dim, depth=depth)
    with torch.device("meta"):
        model = build_unet_from_spec(spec)
    rows: dict[str, torch.Tensor] = {}
    for name, value in model.state_dict().items():
        shape = tuple(int(d) for d in value.shape)
        rows[f"{UNET_CONTAINER}{name}"] = _synthetic_value(
            shape, ones=_synthetic_norm_ones(name, shape), gen=gen
        )
    del model

    try:
        from diffusers import AutoencoderKL
    except Exception as exc:  # pragma: no cover - environment without diffusers
        raise RuntimeLoadError("the synthetic VAE needs diffusers") from exc
    cfg = tiny_vae_config()
    n_dec = len(cfg["block_out_channels"])
    with torch.device("meta"):
        vae = AutoencoderKL(**cfg)
    for name, value in vae.state_dict().items():
        shape = [int(d) for d in value.shape]
        ldm = diffusers_to_ldm_vae_key(name, n_dec_levels=n_dec)
        if len(shape) == 2 and ".mid_block.attentions." in name:
            # The reference stores mid-attention projections as 1x1 convolutions;
            # ``vae_key_mapping`` detects them through the trailing (1, 1).
            shape = [*shape, 1, 1]
        rows[f"{VAE_CONTAINER}{ldm}"] = _synthetic_value(
            shape, ones=_synthetic_norm_ones(name, shape), gen=gen
        )
    del vae

    if with_clip:
        for name, shape in _TINY_CLIP_ROWS:
            rows[name] = _synthetic_value(shape, ones=False, gen=gen, scale=0.02)

    payload = {name: tensor.to(element).contiguous() for name, tensor in rows.items()}
    del rows
    poisoned = ""
    if poison:
        core = sorted(
            name for name in payload if classify_component(name) in CORE_COMPONENTS
        )
        poisoned = core[len(core) // 2]
        flat = payload[poisoned].reshape(-1)
        flat[0] = float("nan")
    save_file(payload, str(target), metadata={"format": "xmoe_rw.synthetic.1"})
    del payload

    st = read_safetensors_header(target)
    buckets = component_buckets(st)
    n_params = sum(entry.n_elements for entry in st.tensors)
    structural = structural_check_unet(target, header=st)
    mapping, derived = vae_key_mapping(st)
    stream = stream_verify_sdxl_core(target, header=st)
    problems: list[str] = []
    if not structural["exact"]:
        problems.append(f"synthetic UNet is not header-exact: {structural}")
    if mapping.unmapped:
        problems.append(f"synthetic VAE has unmapped keys: {list(mapping.unmapped)[:6]}")
    if not stream["ok"]:
        if not poison:
            problems.append(f"synthetic stream verify failed: {stream['nonfinite']}")
        elif not stream["nonfinite"]:
            problems.append("poisoned tensor was not detected as non-finite")
    return {
        "path": str(target),
        "dtype": str(dtype),
        "n_tensors": st.n_tensors,
        "n_params": int(n_params),
        "n_unet": len(buckets["unet"]),
        "n_vae": len(buckets["vae"]),
        "n_clip": len(buckets["clip_l"]) + len(buckets["clip_open_clip"]),
        "n_other": len(buckets["other"]),
        "poisoned": poisoned,
        "structural_unet": structural,
        "vae_mapping": mapping.as_dict(),
        "vae_config": {
            key: value
            for key, value in derived.items()
            if key not in ("down_block_types", "up_block_types")
        },
        "stream": stream,
        "problems": problems,
    }


# --------------------------------------------------------------------------- #
# vision blocks as first-class tier-managed members
# --------------------------------------------------------------------------- #

#: shorthand for the memory pyramid used by the 5070 lease (L1 = anchor stack)
L1, L2, L3, L4 = "L1", "L2", "L3", "L4"

#: rendering blocks are structurally capped: they may hold J2 banks, spill to
#: L3 host RAM, and be re-read from L4 -- but they never enter the anchor stack
VISION_ROLE = "vision_block"
VISION_ALLOWED_TIERS = (L2, L3, L4)

#: source dtypes a resident block may be re-materialised from; a dtype we
#: cannot size from bytes would make the demand read unprovable, so such a
#: block keeps the L3 stash instead of risking a clean drop
_L4_READABLE_DTYPES = frozenset(tag for tag in _TORCH_DTYPE if tag != "BOOL")


@dataclass(frozen=True)
class VisionBlockDescriptor:
    """One rendering block as the tier system sees it.

    The UNet is normally one opaque 4.78 GiB blob, which is exactly why it has
    to evict *all* of the 5070's L2 experts to run.  Describing every resnet /
    transformer group separately (bytes, execution order, provenance) is what
    lets a *few* cold LLM experts step down to L3 instead.
    """

    block_id: str
    stage: str
    order: int
    param_bytes: int
    n_tensors: int
    group: int = -1
    index: int = -1
    role: str = VISION_ROLE
    max_tier: str = L2
    allowed_tiers: tuple[str, ...] = VISION_ALLOWED_TIERS
    #: original-file provenance; a clean block re-reads from here, never a stash
    refs: tuple[Any, ...] = ()
    #: an RW delta written into this block forbids the clean drop (L4 policy)
    dirty: bool = False

    def __post_init__(self) -> None:
        if self.max_tier not in self.allowed_tiers:
            raise ValueError(
                f"block {self.block_id!r}: max_tier {self.max_tier} must be allowed"
            )
        if L1 in self.allowed_tiers:
            raise ValueError(f"vision block {self.block_id!r} may not be allowed into L1")

    @property
    def is_vision(self) -> bool:
        return self.role == VISION_ROLE

    def payload_bytes(self) -> int:
        return int(sum(int(getattr(ref, "nbytes", 0)) for ref in self.refs))

    def as_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "stage": self.stage,
            "group": self.group,
            "index": self.index,
            "order": self.order,
            "param_bytes": int(self.param_bytes),
            "param_mib": round(int(self.param_bytes) / MIB, 6),
            "n_tensors": int(self.n_tensors),
            "role": self.role,
            "max_tier": self.max_tier,
            "allowed_tiers": list(self.allowed_tiers),
            "n_refs": len(self.refs),
            "ref_bytes": self.payload_bytes(),
            "dirty": bool(self.dirty),
        }


def _module_footprint(module: nn.Module | None) -> tuple[int, int]:
    if module is None:
        return 0, 0
    total, count = 0, 0
    for tensor in list(module.parameters(recurse=True)) + list(module.buffers(recurse=True)):
        total += int(tensor.numel()) * int(tensor.element_size())
        count += 1
    return total, count


def _strip_unet_key(key: str) -> str:
    text = str(key)
    for prefix in ("model.diffusion_model.", "diffusion_model.", "first_stage_model."):
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


def block_id_for_key(key: str) -> str:
    """Map a checkpoint tensor name onto the block that owns it."""
    stripped = _strip_unet_key(key)
    match = _BLOCK_RX.match(stripped)
    if match is None:
        head = stripped.split(".", 1)[0]
        if head == "out":
            return "out"
        # ``label_emb`` is a Sequence: the run order names its single entry
        return "label_emb.0" if head == "label_emb" else head
    stage, group, index = match.group(1), match.group(2), match.group(3)
    if stage == "middle_block":
        # a middle block has no group: its index is the *first* number, so
        # reading the second one silently left middle_block.1 / .2 with zero
        # source refs (and handed middle_block.0 every foreign key beside it)
        return f"middle_block.{int(group or 0)}"
    return f"{stage}.{int(group or 0)}.{int(index or 0)}"


def vision_execution_order(unet: "LiteSdxlUnet") -> list[tuple[str, str, int, int]]:
    """``(block_id, stage, group, index)`` in the exact order ``forward`` runs them."""
    out: list[tuple[str, str, int, int]] = [("time_embed", "time_embed", -1, -1)]
    if len(unet.label_emb):
        out.append(("label_emb.0", "label_emb", -1, 0))
    for gi, group in enumerate(unet.input_blocks):
        for bi in range(len(group)):
            out.append((f"input_blocks.{gi}.{bi}", "input_blocks", gi, bi))
    for bi in range(len(unet.middle_block)):
        out.append((f"middle_block.{bi}", "middle_block", -1, bi))
    for gi, group in enumerate(unet.output_blocks):
        for bi in range(len(group)):
            out.append((f"output_blocks.{gi}.{bi}", "output_blocks", gi, bi))
    out.append(("out", "out", -1, -1))
    return out


def vision_block_descriptors(
    unet: "LiteSdxlUnet",
    *,
    refs: Sequence[Any] | Mapping[str, Sequence[Any]] | None = None,
) -> list[VisionBlockDescriptor]:
    """Split a rebuilt UNet into tier-managed rendering blocks.

    ``refs`` is optional provenance: either a flat list of :class:`L4SourceRef`
    (grouped by the tensor each one names) or a ``block_id -> refs`` mapping.
    """
    grouped: dict[str, list[Any]] = {}
    if refs:
        if isinstance(refs, Mapping):
            grouped = {str(k): list(v) for k, v in refs.items()}
        else:
            for ref in refs:
                key = str(getattr(ref, "key", "") or "")
                owner = block_id_for_key(key)
                # a descriptor's refs always name the descriptor: the page table
                # it feeds must never see a foreign tag
                grouped.setdefault(owner, []).append(relabel_block_id([ref], owner)[0])
    out: list[VisionBlockDescriptor] = []
    for order, (block_id, stage, group, index) in enumerate(vision_execution_order(unet)):
        try:
            module = unet.get_submodule(block_id)
        except AttributeError:
            module = None
        nbytes, count = _module_footprint(module)
        if not count and stage in ("time_embed", "label_emb"):
            continue
        out.append(
            VisionBlockDescriptor(
                block_id=block_id,
                stage=stage,
                group=group,
                index=index,
                order=order,
                param_bytes=nbytes,
                n_tensors=count,
                refs=tuple(grouped.get(block_id, ())),
            )
        )
    return out


def register_vision_blocks(
    descriptors: Sequence[VisionBlockDescriptor],
    controller: Any,
) -> list[Any]:
    """Register every rendering block in a league controller under its J2 cap."""
    out = []
    for desc in descriptors:
        out.append(
            controller.register_vision_block(
                desc.block_id,
                bytes_estimate=int(desc.param_bytes),
            )
        )
    return out


def _same_device(have: torch.device, want: torch.device) -> bool:
    if have.type != want.type:
        return False
    if want.index is None:
        return True
    return have.index == want.index


class BlockResidencyController:
    """L2 sliding-window residency for a rebuilt UNet.

    Instead of parking 4.78 GiB on the 5070, only the block under execution plus
    a small prefetch window stay resident; a block that has been passed goes
    straight back to L3 (host RAM), from where the *next* denoising step promotes
    it again.  Weights are never thrown away in this mode -- they alternate
    between L2 and L3 -- so the forward is bit-identical to the fully resident
    one (same tensors, same device, same order), which the acceptance test
    proves.

    Eviction is inference-only by default.  Under ``grad`` the blocks stay put
    until the step ends, because moving a leaf parameter that is live in a graph
    would trade VRAM for a device-mismatched ``.grad``; the 20-step sampler that
    this mode exists for runs entirely under ``no_grad``.
    """

    def __init__(
        self,
        unet: "LiteSdxlUnet",
        descriptors: Sequence[VisionBlockDescriptor],
        *,
        device: Any = "cpu",
        window_bytes: int | None = None,
        window_mib: float | None = None,
        prefetch: int = 1,
        offload_to: Any = "cpu",
        league: Any = None,
        policy: Any = None,
        evict_under_grad: bool = False,
        clean_drop: bool = False,
        l4_table: Any = None,
    ) -> None:
        if window_bytes is None and window_mib is None:
            raise ValueError("either window_bytes or window_mib is required")
        self.unet = unet
        self.descriptors = {d.block_id: d for d in descriptors}
        self.by_order = sorted(descriptors, key=lambda d: d.order)
        self.order_of = {d.block_id: d.order for d in descriptors}
        self.footprint = {d.block_id: int(d.param_bytes) for d in descriptors}
        self.window_bytes = (
            int(window_bytes)
            if window_bytes is not None
            else max(1, int(float(window_mib) * MIB))
        )
        self.prefetch = max(0, int(prefetch))
        self.evict_under_grad = bool(evict_under_grad)
        self.target = torch.device(device)
        self.offload = torch.device(offload_to)
        self.league = league
        self.policy = policy
        #: L4 is the original checkpoint, never a scratch area: one page table
        #: over its tensor index drives both the drop and the firing read
        self.clean_drop = bool(clean_drop)
        self.l4 = l4_table
        if self.l4 is None and self.clean_drop:
            self.l4 = L4PageTable()
        self._l4_tier = Tier.J2 if self.target.type == "cuda" else Tier.J3
        self.clean_drops = 0
        self.l3_stash_moves = 0
        self.demand_loads = 0
        self.demand_load_bytes = 0
        self._dirty_ids: set[str] = set()
        if self.l4 is not None:
            self._register_l4()
        self._modules: dict[str, nn.Module | None] = {}
        self._resident: list[str] = []
        self._cursor: int | None = None
        self._pass = 0
        self._total_bytes = sum(self.footprint.values())
        # bookkeeping
        self.resident_bytes = 0
        self.peak_resident_bytes = 0
        self.inference_peak_bytes = 0
        self.grad_peak_bytes = 0
        self.max_resident_blocks = 0
        self.h2d_moves = 0
        self.d2h_moves = 0
        self.passes = 0
        self._violations: list[str] = []

    # -------------------------------------------------------------------- lookup
    def _module(self, block_id: str) -> nn.Module | None:
        if block_id not in self._modules:
            try:
                self._modules[block_id] = self.unet.get_submodule(block_id)
            except AttributeError:  # pragma: no cover - unknown block id
                self._modules[block_id] = None
        return self._modules[block_id]

    @property
    def resident(self) -> list[str]:
        return list(self._resident)

    @property
    def total_block_bytes(self) -> int:
        return int(self._total_bytes)

    @property
    def cursor(self) -> int | None:
        return self._cursor

    @property
    def eviction_in_force(self) -> bool:
        """True when a passed block can actually be handed back right now.

        A live autograd graph still needs the activations' weights, so a RW
        micro-update deliberately keeps every block it touched resident.  The
        sliding window is only *enforceable* in the passes that may evict, so
        the residency budget is judged on those passes alone.
        """
        return self.evict_under_grad or not torch.is_grad_enabled()

    # --------------------------------------------------------------- L4 provenance
    def _register_l4(self) -> None:
        """Hand every described block its original-file byte ranges."""
        for desc in self.descriptors.values():
            self.l4.register(
                desc.block_id,
                list(desc.refs),
                role=desc.role,
                dirty=bool(desc.dirty),
                tier=self._l4_tier,
            )

    def mark_dirty(self, block_id: str, *, reason: str = "rw_update") -> None:
        """Declare that a block's resident bytes differ from its source refs.

        Anything that rewrites weights in place (an RW micro-update merged into
        a rendering block) must say so: a dirty block may never be clean-dropped.
        """
        self._dirty_ids.add(block_id)
        if self.l4 is not None and block_id in {row.block_id for row in self.l4.blocks()}:
            self.l4.mark_dirty(block_id, reason=reason)

    def mark_clean(self, block_id: str, *, reason: str = "flushed") -> None:
        """A dirty block whose deltas were flushed may clean-drop again."""
        self._dirty_ids.discard(block_id)
        if self.l4 is not None and block_id in {row.block_id for row in self.l4.blocks()}:
            self.l4.mark_clean(block_id, reason=reason)

    def _flat_tensors(self, block_id: str) -> dict[str, tuple[nn.Module, str]]:
        """``block-relative tensor name -> (owning module, attribute name)``."""
        module = self._module(block_id)
        if module is None:
            return {}
        out: dict[str, tuple[nn.Module, str]] = {}
        pairs = list(module.named_parameters(recurse=True)) + list(
            module.named_buffers(recurse=True)
        )
        for name, _tensor in pairs:
            head, _, attr = name.rpartition(".")
            holder = module.get_submodule(head) if head else module
            out[f"{block_id}.{name}"] = (holder, attr)
        return out

    def _droppable(self, block_id: str) -> bool:
        """Can this block's bytes be thrown away and re-read from the source?

        Every one of its tensors must be described by a source ref: an
        un-describeable tensor (an adapter attached inside the block, a buffer
        the checkpoint does not carry) would come back uninitialised, so such a
        block falls back to the L3 stash instead.
        """
        if not self.clean_drop or self.l4 is None:
            return False
        if torch.is_grad_enabled():
            # a live graph owns the resident copy; releasing it mid-step would
            # strand the gradient, so the stash path keeps the bytes in RAM
            return False
        desc = self.descriptors.get(block_id)
        if desc is None or not desc.refs or desc.dirty:
            return False
        if block_id in self._dirty_ids:
            return False
        row = self.l4.block(block_id)
        if not row.clean_droppable:
            return False
        if any(str(ref.dtype).upper() not in _L4_READABLE_DTYPES for ref in desc.refs):
            return False
        flat = self._flat_tensors(block_id)
        if not flat:
            return False
        return {_strip_unet_key(str(ref.key)) for ref in desc.refs} == set(flat)

    def _is_meta(self, block_id: str) -> bool:
        module = self._module(block_id)
        if module is None:
            return False
        tensors = list(module.parameters(recurse=True)) + list(module.buffers(recurse=True))
        return any(tensor.is_meta for tensor in tensors)

    def _on_target(self, block_id: str) -> bool:
        """Do this block's bytes sit on the card right now?"""
        module = self._module(block_id)
        if module is None:
            return False
        return any(
            _same_device(tensor.device, self.target)
            for tensor in list(module.parameters(recurse=True)) + list(module.buffers(recurse=True))
        )

    def _clean_drop(self, block_id: str) -> int:
        """Release the resident copy: no stash, no spill file, 0 bytes to disk."""
        module = self._module(block_id)
        size = int(self.footprint.get(block_id, 0))
        # which pool actually gets the bytes back: a block parked in host RAM
        # frees RAM, not VRAM, even when the window's target is the card
        from_card = self.target.type == "cuda" and self._on_target(block_id)

        def release(_row: Any) -> tuple[int, int]:
            if module is not None:
                with torch.no_grad():
                    module.to("meta")
            if not from_card:
                return 0, size
            return size, 0

        self.l4.drop_to_l4(block_id, from_tier=self._l4_tier, release_callback=release)
        self.clean_drops += 1
        return size

    def _demand_load(self, block_id: str) -> int:
        """Refire: read the refs straight out of the original checkpoint."""
        module = self._module(block_id)
        if module is None:
            return 0
        row = self.l4.block(block_id)
        flat = self._flat_tensors(block_id)
        with torch.no_grad():
            module.to_empty(device=self.target)
            views, nbytes, _took = self.l4.demand_read(block_id, into=self._l4_tier)
            for ref, view in zip(row.refs, views):
                slot = flat.get(_strip_unet_key(str(ref.key)))
                if slot is None:  # pragma: no cover - guarded by _droppable
                    continue
                holder, attr = slot
                dst = getattr(holder, attr)
                tag = str(ref.dtype).upper()
                src = torch.frombuffer(bytearray(bytes(view)), dtype=_TORCH_DTYPE[tag])
                dst.copy_(src.reshape(tuple(dst.shape)).to(device=dst.device, dtype=dst.dtype))
        self.demand_loads += 1
        self.demand_load_bytes += int(nbytes)
        return int(nbytes)

    # -------------------------------------------------------------------- moving
    def _move(self, block_id: str, want: torch.device) -> bool:
        module = self._module(block_id)
        if module is None:
            return False
        if self._is_meta(block_id):
            # a clean-dropped block has no resident copy to move: fire it from L4
            return self._demand_load(block_id) > 0 if want.type == self.target.type else False
        if want.type == self.target.type and self.target.type == self.offload.type:
            # L2 and L3 live on the same physical device (the CPU test bed): the
            # bookkeeping is what matters, so skip the pointless copy
            return True
        need = any(
            not _same_device(t.device, want)
            for t in list(module.parameters(recurse=True)) + list(module.buffers(recurse=True))
        )
        if not need:
            return False
        with torch.no_grad():
            module.to(want)
        if want.type == self.target.type:
            self.h2d_moves += 1
        else:
            self.d2h_moves += 1
        return True

    def _admit(self, block_id: str) -> None:
        if block_id in self._resident:
            return
        size = int(self.footprint.get(block_id, 0))
        self._move(block_id, self.target)
        self._resident.append(block_id)
        self.resident_bytes += size
        self.peak_resident_bytes = max(self.peak_resident_bytes, self.resident_bytes)
        enforced = self.eviction_in_force
        if enforced:
            self.inference_peak_bytes = max(self.inference_peak_bytes, self.resident_bytes)
        else:
            self.grad_peak_bytes = max(self.grad_peak_bytes, self.resident_bytes)
        self.max_resident_blocks = max(self.max_resident_blocks, len(self._resident))

    def _check_window(self, block_id: str) -> None:
        """Judge the window on the steady state, once the passed blocks have left.

        The next block is admitted before the old one is handed back -- that
        transient is real and belongs in ``peak_resident_bytes`` -- but the window
        is a budget for what *stays* resident while a block runs.  Judging it
        inside :meth:`_admit` flagged every pass for bytes that left again a few
        instructions later, which is not an eviction failure.
        """
        if not self.eviction_in_force:
            return
        if self.resident_bytes > self.window_bytes:
            self._violations.append(
                f"{block_id}: resident {self.resident_bytes} > window {self.window_bytes}"
            )

    def _retire(self, block_id: str) -> None:
        if block_id not in self._resident:
            return
        size = int(self.footprint.get(block_id, 0))
        if self._droppable(block_id):
            # immutable weights: hand the bytes straight back, disk write 0
            self._clean_drop(block_id)
        else:
            if self._move(block_id, self.offload):
                self.l3_stash_moves += 1
        self._resident = [b for b in self._resident if b != block_id]
        self.resident_bytes = max(0, self.resident_bytes - size)

    def _window_ids(self, order: int) -> list[str]:
        want = {order + step for step in range(0, self.prefetch + 1)}
        return [d.block_id for d in self.by_order if d.order in want]

    # ---------------------------------------------------------------- interface
    def acquire(self, block_id: str) -> None:
        """Make ``block_id`` (and the prefetch window) resident on L2."""
        desc = self.descriptors.get(block_id)
        if desc is None:
            return
        if self.league is not None:
            self.league.observe(block_id, assoc_score=1.0)
        if self.policy is not None:
            if self.policy.beta_active <= 0:
                self.policy.begin_pass(cursor=desc.order)
            else:
                self.policy.advance(desc.order)
            self.policy.note_fire(block_id)
        self._cursor = int(desc.order)
        self._admit(block_id)
        for nxt in self._window_ids(desc.order):
            if nxt != block_id:
                self._admit(nxt)
        if self.evict_under_grad or not torch.is_grad_enabled():
            keep = set(self._window_ids(desc.order))
            for resident_id in list(self._resident):
                if resident_id not in keep:
                    self._retire(resident_id)
        self._check_window(block_id)

    def release(self, block_id: str) -> None:
        """Mark a block as passed (its weights stay put while a graph is live)."""
        if self.evict_under_grad or not torch.is_grad_enabled():
            desc = self.descriptors.get(block_id)
            if desc is not None:
                keep = set(self._window_ids(desc.order))
                for resident_id in list(self._resident):
                    if resident_id not in keep:
                        self._retire(resident_id)

    def end_pass(self) -> None:
        """One denoising step finished: let the LLM banks back in."""
        self.passes += 1
        self._cursor = None
        if self.policy is not None:
            self.policy.end_pass()

    def evict_all(self) -> int:
        """Hand every rendering block back to L3 (used when the lease is released)."""
        moved = 0
        for resident_id in list(self._resident):
            self._retire(resident_id)
            moved += 1
        return moved

    def drop_inactive(self) -> dict[str, int]:
        """Clean-drop every block the window is not holding, in one sweep.

        Called right after registration when the core arrived from the original
        checkpoint: every byte is described by an :class:`L4SourceRef`, so the
        host has no reason to keep a copy either -- the next firing re-reads it
        from the file.  Blocks the page table cannot prove are immutable stay
        put (they would have to be stashed, which is exactly what a clean drop
        must never do).

        The sweep runs under ``no_grad`` on purpose.  ``_droppable`` refuses
        while a graph is live because an in-flight block's activations point at
        its own weights; here nothing has run yet, so there is no graph to
        strand -- and without this the registration sweep would silently drop
        nothing and leave the whole core in host RAM.
        """
        blocks = 0
        nbytes = 0
        with torch.no_grad():
            for desc in self.by_order:
                block_id = desc.block_id
                if block_id in self._resident or self._is_meta(block_id):
                    continue
                if not self._droppable(block_id):
                    continue
                nbytes += self._clean_drop(block_id)
                blocks += 1
        return {"blocks": blocks, "bytes": int(nbytes)}

    # -------------------------------------------------------------------- report
    def l1_intrusions(self) -> int:
        """How many rendering blocks ended up in the anchor stack (must stay 0)."""
        if self.league is None:
            return 0
        stats = self.league.stats()
        if "l1_intrusions" in stats:
            return int(stats["l1_intrusions"])
        return sum(  # pragma: no cover - older controller without the counter
            1
            for entry in self.league.entries()
            if entry.guest_id in self.descriptors and entry.tier.value == "J1"
        )

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "mode": "block_streaming",
            "target_device": str(self.target),
            "offload_device": str(self.offload),
            "window_bytes": int(self.window_bytes),
            "window_mib": round(self.window_bytes / MIB, 6),
            "prefetch": int(self.prefetch),
            "blocks_total": len(self.descriptors),
            "blocks_total_bytes": int(self._total_bytes),
            "blocks_total_mib": round(self._total_bytes / MIB, 6),
            "resident_blocks": len(self._resident),
            "max_resident_blocks": int(self.max_resident_blocks),
            "resident_bytes": int(self.resident_bytes),
            "peak_resident_bytes": int(self.peak_resident_bytes),
            "peak_resident_mib": round(self.peak_resident_bytes / MIB, 6),
            "inference_peak_bytes": int(self.inference_peak_bytes),
            "inference_peak_mib": round(self.inference_peak_bytes / MIB, 6),
            "grad_peak_bytes": int(self.grad_peak_bytes),
            "grad_peak_mib": round(self.grad_peak_bytes / MIB, 6),
            "window_enforced": bool(self.eviction_in_force),
            "within_window": bool(not self._violations),
            "promotes_to_l2": int(self.h2d_moves + self.demand_loads),
            "demotes_to_l3": int(self.d2h_moves),
            "swaps": int(self.h2d_moves + self.d2h_moves + self.clean_drops + self.demand_loads),
            "passes": int(self.passes),
            "l1_intrusions": int(self.l1_intrusions()),
            "violations": list(self._violations),
            "drop_mode": "l4_clean_drop" if self.clean_drop else "l3_stash",
            "clean_drops": int(self.clean_drops),
            "l3_stash_moves": int(self.l3_stash_moves),
            "demand_loads": int(self.demand_loads),
            "demand_load_bytes": int(self.demand_load_bytes),
            "l4": None if self.l4 is None else self.l4.stats(),
            "l4_invariants_ok": bool(self.l4 is not None and not self.l4.invariants()),
            "policy": None if self.policy is None else self.policy.as_dict(),
        }


def enable_block_streaming(
    unet: "LiteSdxlUnet",
    *,
    device: Any = "cpu",
    window_mib: float | None = None,
    window_bytes: int | None = None,
    prefetch: int = 1,
    offload_to: Any = "cpu",
    refs: Sequence[Any] | Mapping[str, Sequence[Any]] | None = None,
    league: Any = None,
    policy: Any = None,
    evict_under_grad: bool = False,
    clean_drop: bool = False,
    l4_table: Any = None,
) -> BlockResidencyController:
    """Attach sliding-window residency to ``unet`` and return the controller.

    ``clean_drop`` selects how a passed block leaves L2: with it, immutable
    weights are dropped on the spot (no stash, no spill file, 0 bytes written)
    and re-read from the original checkpoint when the next step fires them;
    without it the block is parked in L3 host RAM, as before.
    """
    descriptors = vision_block_descriptors(unet, refs=refs)
    controller = BlockResidencyController(
        unet,
        descriptors,
        device=device,
        window_bytes=window_bytes,
        window_mib=window_mib,
        prefetch=prefetch,
        offload_to=offload_to,
        league=league,
        policy=policy,
        evict_under_grad=evict_under_grad,
        clean_drop=clean_drop,
        l4_table=l4_table,
    )
    unet.enable_block_streaming(controller)
    return controller


__all__ = [
    "ADM_IN_DIM",
    "Attn2Bundle",
    "BlockResidencyController",
    "L1",
    "L2",
    "L3",
    "L4",
    "Attn2Layer",
    "Attn2Spec",
    "Attn2Stack",
    "BlockSpec",
    "CORE_COMPONENTS",
    "VISION_ALLOWED_TIERS",
    "VISION_ROLE",
    "VisionBlockDescriptor",
    "CANONICAL_HEAD_DIM",
    "CommitBoundary",
    "Fp32MasterWeights",
    "GIB",
    "GroupSpec",
    "KIND_CONV_IN",
    "KIND_DOWN",
    "KIND_RESNET",
    "KIND_UP",
    "KIND_ZERO",
    "LdmAttention",
    "LdmDownsample",
    "LdmFeedForward",
    "LdmGEGLU",
    "LdmResnetBlock",
    "LdmTransformerBlock",
    "LdmUpsample",
    "LdmZeroBlock",
    "LiteSdxlUnet",
    "MIB",
    "POOLED_DIM",
    "RuntimeLoadError",
    "TIME_IDS_DIM",
    "TINY_VAE_CHANNELS",
    "UNET_CONTAINER",
    "UnetHandle",
    "UnetSpec",
    "VAE_CONTAINER",
    "VAE_ACT_FN",
    "VAE_SCALING_FACTOR",
    "VaeHandle",
    "VaeKeyMap",
    "SDXL_TIME_IDS_FIELDS",
    "attn2_specs",
    "build_block",
    "build_unet_from_spec",
    "component_buckets",
    "derive_unet_spec",
    "derive_vae_config",
    "drop_file_cache",
    "diffusers_to_ldm_vae_key",
    "guarded_adam_writes",
    "header_shape_table",
    "is_finite_tensor",
    "ldm_to_diffusers_vae_key",
    "load_sdxl_attn2_subset",
    "load_sdxl_unet_only",
    "load_sdxl_vae_only",
    "match_unet_state_to_header",
    "mem_available_mib",
    "module_plane",
    "on_plane",
    "open_header",
    "peak_rss_mib",
    "resolve_head_layout",
    "rss_mib",
    "sdxl_time_ids",
    "stream_verify_sdxl_core",
    "structural_check_unet",
    "tiny_unet_spec",
    "tiny_vae_config",
    "register_vision_blocks",
    "block_id_for_key",
    "enable_block_streaming",
    "unet_prefix",
    "vision_block_descriptors",
    "vision_execution_order",
    "vae_key_mapping",
    "vae_prefix",
    "validate_unet_spec",
    "write_synthetic_sdxl",
]
