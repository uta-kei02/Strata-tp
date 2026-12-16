"""Re-training-free folding of a foreign fragment into an anchor expert.

When a guest module (a ``gpt-oss`` MoE expert, a Dense FFN from another family)
climbs from the J3 RAM trial slot into J2, we do *not* want to keep paying for
the bridge round-trip ``anchor -> guest -> anchor`` on every token.  Instead the
IF matrices (``P``, ``Q``, ``alpha`` and the ``guest_lora`` interference) are
absorbed into the guest weights by pure matrix multiplication, which yields one
expert expressed in the anchor's own format.

Row-vector convention (the usual ``y = x @ W.T`` of an ``nn.Linear``):

    guest expert   W_gate [d_ff, d_g], W_up [d_ff, d_g], W_down [d_g, d_ff]
    bridge         P = proj_in.weight  [d_g, d_a]      (anchor -> guest)
                   Q = proj_out.weight [d_a, d_g]      (guest -> anchor)
                   alpha               residual gate

    separated:  alpha * Q ( FFN_guest( P x ) )
    fused   :   FusedFFN(x)  with

        W'_gate = (W_gate + dW_gate) @ P          [d_ff, d_g] @ [d_g, d_a]
        W'_up   = (W_up   + dW_up)   @ P          [d_ff, d_g] @ [d_g, d_a]
        W'_down = (alpha * Q) @ (W_down + dW_down) [d_a, d_g] @ [d_g, d_ff]

For ``d_ff <= d_ff_anchor`` the two are mathematically identical; the only
difference is floating-point associativity, which :class:`FusedExpertCompressor`
proves numerically (default ``atol=1e-5`` in ``float64``).

When the guest intermediate dim is *wider* than the anchor slot, the channels
are pruned by the activity statistics recorded while the guest ran in J3
(:class:`NeuronImportance`) -- no gradient step is involved anywhere.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch

from .coactivation import TensorRecord

__all__ = [
    "ACTIVATIONS",
    "BridgeAbsorption",
    "CompressorError",
    "FusionReport",
    "FusedExpert",
    "FusedExpertCompressor",
    "GuestDeltaSet",
    "ImportanceError",
    "LowRankDelta",
    "NeuronImportance",
    "SwiGLUExpert",
    "WorkspaceBudgetError",
]

ACTIVATIONS = ("silu", "gelu", "relu", "tanh", "identity")


class CompressorError(RuntimeError):
    """The fragment cannot be folded into the anchor format as asked."""


class WorkspaceBudgetError(CompressorError):
    """The fused expert would not fit the resident J2 workspace cap."""


class ImportanceError(CompressorError):
    """Channel pruning was asked for but no J3 activity statistics exist."""


def _apply_activation(name: str, x: torch.Tensor) -> torch.Tensor:
    name = str(name).strip().lower()
    if name not in ACTIVATIONS:
        raise CompressorError(f"unknown activation {name!r}, expected one of {ACTIVATIONS}")
    if name == "silu":
        return torch.nn.functional.silu(x)
    if name == "gelu":
        return torch.nn.functional.gelu(x)
    if name == "relu":
        return torch.relu(x)
    if name == "tanh":
        return torch.tanh(x)
    return x


def _as_float_tensor(value: Any, *, dtype: torch.dtype, name: str) -> torch.Tensor:
    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if tensor.dim() != 2:
        raise CompressorError(f"{name} must be 2-D, got shape {tuple(tensor.shape)}")
    return tensor.detach().to(dtype=dtype).contiguous()


# --------------------------------------------------------------------------- #
# guest fragment
# --------------------------------------------------------------------------- #
@dataclass
class SwiGLUExpert:
    """One feed-forward fragment in the guest model's own space.

    ``w_gate`` / ``w_up`` are ``[d_ff, d_in]`` and ``w_down`` is ``[d_out, d_ff]``
    (``nn.Linear`` row orientation), so a SwiGLU FFN is
    ``((silu(x @ W_gate.T) * (x @ W_up.T)) @ W_down.T)``.
    """

    w_gate: torch.Tensor
    w_up: torch.Tensor
    w_down: torch.Tensor
    activation: str = "silu"
    guest_id: str = ""
    source_family: str = "gpt_oss"

    def __post_init__(self) -> None:
        self.w_gate = _as_float_tensor(self.w_gate, dtype=self.w_gate.dtype, name="w_gate")
        self.w_up = _as_float_tensor(self.w_up, dtype=self.w_up.dtype, name="w_up")
        self.w_down = _as_float_tensor(self.w_down, dtype=self.w_down.dtype, name="w_down")
        if self.w_gate.shape != self.w_up.shape:
            raise CompressorError(
                f"w_gate {tuple(self.w_gate.shape)} and w_up {tuple(self.w_up.shape)} "
                "must share a shape"
            )
        d_ff, d_in = self.w_gate.shape
        d_out, d_ff_down = self.w_down.shape
        if d_ff_down != d_ff:
            raise CompressorError(
                f"w_down expects d_ff={d_ff_down}, got w_gate/w_up with d_ff={d_ff}"
            )
        if int(d_in) <= 0 or int(d_ff) <= 0 or int(d_out) <= 0:
            raise CompressorError("expert dims must be positive")
        self.activation = str(self.activation).strip().lower()
        _apply_activation(self.activation, torch.zeros(1, dtype=self.w_gate.dtype))

    # -- shapes
    @property
    def d_in(self) -> int:
        return int(self.w_gate.shape[1])

    @property
    def d_ff(self) -> int:
        return int(self.w_gate.shape[0])

    @property
    def d_out(self) -> int:
        return int(self.w_down.shape[0])

    @property
    def dtype(self) -> torch.dtype:
        return self.w_gate.dtype

    def params(self) -> int:
        return int(self.w_gate.numel() + self.w_up.numel() + self.w_down.numel())

    def estimate_bytes(self, dtype: torch.dtype | None = None) -> int:
        dtype = dtype or self.dtype
        return self.params() * int(torch.tensor(0, dtype=dtype).element_size())

    def ffn(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(dtype=self.dtype)
        gate = x @ self.w_gate.transpose(0, 1)
        up = x @ self.w_up.transpose(0, 1)
        act = _apply_activation(self.activation, gate) * up
        return act @ self.w_down.transpose(0, 1)

    def separated(self, x: torch.Tensor, absorption: "BridgeAbsorption") -> torch.Tensor:
        """``alpha * Q ( FFN( P x ) )`` -- the un-folded two-hop path."""
        guest_in = absorption.to_guest(x)
        return absorption.to_anchor(self.ffn(guest_in))

    def to(self, dtype: torch.dtype) -> "SwiGLUExpert":
        return SwiGLUExpert(
            self.w_gate.to(dtype),
            self.w_up.to(dtype),
            self.w_down.to(dtype),
            activation=self.activation,
            guest_id=self.guest_id,
            source_family=self.source_family,
        )


# --------------------------------------------------------------------------- #
# interference deltas (guest_lora)
# --------------------------------------------------------------------------- #
@dataclass
class LowRankDelta:
    """``dW = scale * (B @ A)`` with ``A`` the down projection ``[r, in]``."""

    a: torch.Tensor
    b: torch.Tensor
    scale: float = 1.0

    def __post_init__(self) -> None:
        self.a = _as_float_tensor(self.a, dtype=self.a.dtype, name="delta.a")
        self.b = _as_float_tensor(self.b, dtype=self.b.dtype, name="delta.b")
        if self.a.shape[0] != self.b.shape[1]:
            raise CompressorError(
                f"low-rank mismatch: a {tuple(self.a.shape)} vs b {tuple(self.b.shape)}"
            )
        self.scale = float(self.scale)

    @classmethod
    def from_adapter(cls, adapter: Any) -> "LowRankDelta":
        """Snapshot a ``GuestLoRAAdapter`` / ``AnchorLoRAAdapter`` into a dense delta."""
        if not (hasattr(adapter, "down") and hasattr(adapter, "up")):
            raise CompressorError(f"{adapter!r} is not a LoRA adapter")
        gate = getattr(adapter, "gate", None)
        return cls(
            adapter.down.weight.detach(),
            adapter.up.weight.detach(),
            1.0 if gate is None else float(gate),
        )

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.b.shape[0]), int(self.a.shape[1]))

    def dense(self) -> torch.Tensor:
        if self.scale == 0.0:
            return torch.zeros(self.shape, dtype=self.b.dtype, device=self.b.device)
        out = self.b @ self.a
        return out if self.scale == 1.0 else self.scale * out

    def to(self, dtype: torch.dtype) -> "LowRankDelta":
        return LowRankDelta(self.a.to(dtype), self.b.to(dtype), self.scale)


@dataclass
class GuestDeltaSet:
    """``guest_lora`` interference for the three FFN projections."""

    gate: LowRankDelta | None = None
    up: LowRankDelta | None = None
    down: LowRankDelta | None = None

    @classmethod
    def from_adapters(
        cls,
        gate: Any = None,
        up: Any = None,
        down: Any = None,
    ) -> "GuestDeltaSet":
        return cls(
            gate=None if gate is None else LowRankDelta.from_adapter(gate),
            up=None if up is None else LowRankDelta.from_adapter(up),
            down=None if down is None else LowRankDelta.from_adapter(down),
        )

    def targets(self) -> tuple[str, ...]:
        return tuple(
            name
            for name, delta in (("gate", self.gate), ("up", self.up), ("down", self.down))
            if delta is not None
        )

    def _dense(self, delta: LowRankDelta | None, like: torch.Tensor, name: str) -> torch.Tensor:
        if delta is None:
            return torch.zeros_like(like)
        if delta.shape != tuple(like.shape):
            raise CompressorError(
                f"guest_lora.{name} is {delta.shape} but the expert projection is "
                f"{tuple(like.shape)}"
            )
        return delta.dense().to(dtype=like.dtype)

    def dense_gate(self, like: torch.Tensor) -> torch.Tensor:
        return self._dense(self.gate, like, "gate")

    def dense_up(self, like: torch.Tensor) -> torch.Tensor:
        return self._dense(self.up, like, "up")

    def dense_down(self, like: torch.Tensor) -> torch.Tensor:
        return self._dense(self.down, like, "down")

    def to(self, dtype: torch.dtype) -> "GuestDeltaSet":
        return GuestDeltaSet(
            None if self.gate is None else self.gate.to(dtype),
            None if self.up is None else self.up.to(dtype),
            None if self.down is None else self.down.to(dtype),
        )


# --------------------------------------------------------------------------- #
# bridge absorption
# --------------------------------------------------------------------------- #
@dataclass
class BridgeAbsorption:
    """The ``P`` / ``Q`` / ``alpha`` triple lifted out of a bridge module."""

    p: torch.Tensor
    q: torch.Tensor
    alpha: float = 0.0

    def __post_init__(self) -> None:
        self.p = _as_float_tensor(self.p, dtype=self.p.dtype, name="bridge.P")
        self.q = _as_float_tensor(self.q, dtype=self.q.dtype, name="bridge.Q")
        if self.p.shape[0] != self.q.shape[1]:
            raise CompressorError(
                f"P {tuple(self.p.shape)} and Q {tuple(self.q.shape)} disagree on d_guest"
            )
        self.alpha = float(self.alpha)

    @classmethod
    def from_bridge(cls, bridge: Any) -> "BridgeAbsorption":
        if isinstance(bridge, BridgeAbsorption):
            return bridge
        if isinstance(bridge, dict):
            return cls(bridge["P"], bridge["Q"], float(bridge.get("alpha", 0.0)))
        if not (hasattr(bridge, "proj_in") and hasattr(bridge, "proj_out")):
            raise CompressorError(f"{bridge!r} is not a cross bridge")
        alpha = getattr(bridge, "alpha", None)
        if alpha is not None and torch.is_tensor(alpha):
            alpha = alpha.detach().reshape(())
        return cls(
            bridge.proj_in.weight.detach(),
            bridge.proj_out.weight.detach(),
            0.0 if alpha is None else float(alpha),
        )

    @property
    def d_guest(self) -> int:
        return int(self.p.shape[0])

    @property
    def d_anchor(self) -> int:
        return int(self.p.shape[1])

    @property
    def dtype(self) -> torch.dtype:
        return self.p.dtype

    def to_guest(self, x: torch.Tensor) -> torch.Tensor:
        return x.to(dtype=self.dtype) @ self.p.transpose(0, 1)

    def to_anchor(self, y: torch.Tensor) -> torch.Tensor:
        projected = y @ self.q.transpose(0, 1)
        return projected if self.alpha == 1.0 else self.alpha * projected

    def to(self, dtype: torch.dtype) -> "BridgeAbsorption":
        return BridgeAbsorption(self.p.to(dtype), self.q.to(dtype), self.alpha)


# --------------------------------------------------------------------------- #
# J3 activity statistics -> channel importance
# --------------------------------------------------------------------------- #
class NeuronImportance:
    """Mean ``|activation|`` per guest channel, logged while the guest runs in J3.

    These statistics drive the *lossy* half of compression: when a guest ``d_ff``
    is wider than the anchor slot, only the most active channels survive.  No
    gradient step is involved -- it is a running mean over forward passes, so it
    can be collected for free during a J3 trial.
    """

    def __init__(self, *, guest_id: str = "") -> None:
        self.guest_id = str(guest_id)
        self._scores: dict[str, list[float]] = {}
        self._count: dict[str, int] = {}

    def record(self, activation: Any, *, guest_id: str = "") -> None:
        """Accumulate one forward pass of guest activations.

        ``activation`` is any tensor whose *last* dim is the guest ``d_ff``; the
        mean absolute value over every other axis becomes the channel score.
        """
        tensor = activation if isinstance(activation, torch.Tensor) else torch.as_tensor(activation)
        if tensor.dim() < 1:
            raise ImportanceError("activation must have at least one dimension")
        width = int(tensor.shape[-1])
        if width <= 0:
            raise ImportanceError("activation width must be positive")
        gid = str(guest_id) or self.guest_id
        flat = tensor.detach().to(dtype=torch.float64).reshape(-1, width)
        means = flat.abs().mean(dim=0).tolist()
        prev = self._scores.get(gid)
        seen = self._count.get(gid, 0)
        if prev is None or len(prev) != width:
            self._scores[gid] = means
            self._count[gid] = 1
            return
        total = seen + 1
        self._scores[gid] = [(prev[i] * seen + means[i]) / total for i in range(width)]
        self._count[gid] = total

    def _resolve(self, guest_id: str) -> str:
        gid = str(guest_id)
        if gid:
            if gid not in self._scores:
                raise ImportanceError(f"no J3 activity statistics for guest {gid!r}")
            return gid
        if len(self._scores) == 1:
            return next(iter(self._scores))
        if self.guest_id in self._scores:
            return self.guest_id
        if not self._scores:
            raise ImportanceError("no J3 activity statistics recorded yet")
        raise ImportanceError(
            f"statistics cover {len(self._scores)} guests, pass guest_id explicitly"
        )

    def scores(self, guest_id: str = "") -> list[float]:
        return list(self._scores[self._resolve(guest_id)])

    def samples(self, guest_id: str = "") -> int:
        return int(self._count.get(self._resolve(guest_id), 0))

    def topk(self, k: int, guest_id: str = "") -> list[int]:
        """Channel indices ordered by importance, best first (truncated to ``k``)."""
        k = int(k)
        if k <= 0:
            raise ImportanceError(f"k must be positive, got {k}")
        values = self.scores(guest_id)
        order = sorted(range(len(values)), key=lambda i: (-values[i], i))
        return order[: min(k, len(values))]

    def __len__(self) -> int:
        return len(self._scores)

    def __contains__(self, guest_id: str) -> bool:
        return str(guest_id) in self._scores

    def guests(self) -> tuple[str, ...]:
        return tuple(sorted(self._scores))

    def to_tensor_dict(
        self, prefix: str = "importance", *, guest_id: str | None = None
    ) -> list[TensorRecord]:
        guest = self._resolve("" if guest_id is None else guest_id)
        return [
            TensorRecord(f"{prefix}.scores", "f64", [len(self._scores[guest])], list(self._scores[guest])),
            TensorRecord(f"{prefix}.count", "i64", [1], [int(self._count[guest])]),
        ]

    @classmethod
    def from_tensor_dict(
        cls,
        records: Mapping[str, Sequence[Any]],
        *,
        guest_id: str = "",
        prefix: str = "importance",
    ) -> "NeuronImportance":
        stats = cls(guest_id=guest_id)
        scores = [float(v) for v in records.get(f"{prefix}.scores", [])]
        counts = [int(v) for v in records.get(f"{prefix}.count", [])]
        if scores:
            stats._scores[guest_id] = scores
            stats._count[guest_id] = counts[0] if counts else 1
        return stats


# --------------------------------------------------------------------------- #
# the fused (anchor-format) expert
# --------------------------------------------------------------------------- #
@dataclass
class FusedExpert:
    """One expert expressed entirely in the anchor's own weight format.

    ``w_gate`` / ``w_up`` are ``[k, d_anchor]`` and ``w_down`` is
    ``[d_anchor, k]``, i.e. directly droppable into an anchor FFN slot; ``k``
    equals the guest ``d_ff`` unless channels were pruned.
    """

    w_gate: torch.Tensor
    w_up: torch.Tensor
    w_down: torch.Tensor
    activation: str = "silu"
    channel_keep: tuple[int, ...] | None = None
    guest_id: str = ""
    source_family: str = "gpt_oss"
    guest_ffn_dim: int = 0

    def __post_init__(self) -> None:
        self.w_gate = _as_float_tensor(self.w_gate, dtype=self.w_gate.dtype, name="fused.w_gate")
        self.w_up = _as_float_tensor(self.w_up, dtype=self.w_up.dtype, name="fused.w_up")
        self.w_down = _as_float_tensor(self.w_down, dtype=self.w_down.dtype, name="fused.w_down")
        if self.w_gate.shape != self.w_up.shape:
            raise CompressorError("fused w_gate and w_up must share a shape")
        k, d_in = self.w_gate.shape
        d_out, k_down = self.w_down.shape
        if int(k) != int(k_down):
            raise CompressorError(
                f"fused w_down expects k={k_down}, got w_gate/w_up with k={k}"
            )
        if int(d_in) != int(d_out):
            raise CompressorError(
                f"a fused expert must be square in the anchor space, got {d_in} -> {d_out}"
            )
        self.guest_ffn_dim = int(self.guest_ffn_dim)
        if self.guest_ffn_dim < 0:
            raise CompressorError("guest_ffn_dim must not be negative")
        if self.channel_keep is not None:
            keep = tuple(sorted(int(i) for i in self.channel_keep))
            if len(set(keep)) != len(keep):
                raise CompressorError("channel_keep contains duplicates")
            if keep and keep[0] < 0:
                raise CompressorError("channel_keep indices must be non-negative")
            if keep and self.guest_ffn_dim and keep[-1] >= self.guest_ffn_dim:
                raise CompressorError(
                    f"channel_keep indexes the guest d_ff={self.guest_ffn_dim}, "
                    f"got channel {keep[-1]}"
                )
            self.channel_keep = keep
        self.activation = str(self.activation).strip().lower()
        _apply_activation(self.activation, torch.zeros(1, dtype=self.w_gate.dtype))

    @property
    def d_in(self) -> int:
        return int(self.w_gate.shape[1])

    @property
    def d_ff(self) -> int:
        return int(self.w_gate.shape[0])

    @property
    def d_out(self) -> int:
        return int(self.w_down.shape[0])

    @property
    def dtype(self) -> torch.dtype:
        return self.w_gate.dtype

    def params(self) -> int:
        return int(self.w_gate.numel() + self.w_up.numel() + self.w_down.numel())

    def estimate_bytes(self, dtype: torch.dtype | None = None) -> int:
        dtype = dtype or self.dtype
        return self.params() * int(torch.tensor(0, dtype=dtype).element_size())

    def ffn(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(dtype=self.dtype)
        gate = x @ self.w_gate.transpose(0, 1)
        up = x @ self.w_up.transpose(0, 1)
        act = _apply_activation(self.activation, gate) * up
        return act @ self.w_down.transpose(0, 1)

    # -- serialisation ------------------------------------------------------ #
    def to_tensors(self, prefix: str = "fused") -> dict[str, torch.Tensor]:
        return {
            f"{prefix}.w_gate": self.w_gate.clone().contiguous(),
            f"{prefix}.w_up": self.w_up.clone().contiguous(),
            f"{prefix}.w_down": self.w_down.clone().contiguous(),
        }

    def meta(self) -> dict[str, str]:
        return {
            "format_version": "1",
            "activation": self.activation,
            "guest_id": self.guest_id,
            "source_family": self.source_family,
            "channel_keep": json.dumps(list(self.channel_keep) if self.channel_keep else []),
            "guest_ffn_dim": str(int(self.guest_ffn_dim)),
        }

    def to_payload(self, prefix: str = "fused") -> bytes:
        from safetensors.torch import save

        return save(self.to_tensors(prefix), metadata=self.meta())

    @classmethod
    def from_payload(cls, blob: bytes, prefix: str = "fused") -> "FusedExpert":
        from safetensors.torch import load

        tensors = load(blob)
        meta = _payload_metadata(blob)
        return cls.from_tensors(tensors, meta, prefix=prefix)

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, torch.Tensor],
        meta: Mapping[str, str] | None = None,
        prefix: str = "fused",
    ) -> "FusedExpert":
        missing = [key for key in (f"{prefix}.w_gate", f"{prefix}.w_up", f"{prefix}.w_down") if key not in tensors]
        if missing:
            raise CompressorError(f"fused payload is missing {missing}")
        meta = meta or {}
        keep = json.loads(str(meta.get("channel_keep", "[]")) or "[]")
        return cls(
            tensors[f"{prefix}.w_gate"],
            tensors[f"{prefix}.w_up"],
            tensors[f"{prefix}.w_down"],
            activation=str(meta.get("activation", "silu")),
            channel_keep=tuple(int(i) for i in keep) if keep else None,
            guest_id=str(meta.get("guest_id", "")),
            source_family=str(meta.get("source_family", "gpt_oss")),
            guest_ffn_dim=int(str(meta.get("guest_ffn_dim", "0")) or 0),
        )


def _payload_metadata(blob: bytes) -> dict[str, str]:
    """Pull ``__metadata__`` straight out of an in-memory safetensors header."""
    if len(blob) < 8:
        raise CompressorError("payload is too short to be a safetensors buffer")
    header_len = int.from_bytes(blob[:8], "little")
    if header_len < 1 or 8 + header_len > len(blob):
        raise CompressorError("safetensors header length is out of range")
    header = json.loads(blob[8 : 8 + header_len].decode("utf-8"))
    meta = header.get("__metadata__") or {}
    if not isinstance(meta, dict):
        raise CompressorError("safetensors __metadata__ must be a mapping")
    return {str(k): str(v) for k, v in meta.items()}


# --------------------------------------------------------------------------- #
# fusion report
# --------------------------------------------------------------------------- #
@dataclass
class FusionReport:
    """Everything a human (or the league) needs to judge one folding step."""

    guest_id: str = ""
    source_family: str = ""
    activation: str = "silu"
    anchor_dim: int = 0
    guest_ffn_dim: int = 0
    anchor_ffn_dim: int = 0
    kept_channels: int = 0
    dropped_channels: int = 0
    pruned: bool = False
    alpha: float = 0.0
    lora_absorbed: tuple[str, ...] = ()
    max_abs_error: float = 0.0
    exact: bool = False
    payload_bytes: int = 0
    workspace_cap_bytes: int = 0
    fits_workspace: bool = True
    j1_eligible: bool = False
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "guest_id": self.guest_id,
            "source_family": self.source_family,
            "activation": self.activation,
            "anchor_dim": self.anchor_dim,
            "guest_ffn_dim": self.guest_ffn_dim,
            "anchor_ffn_dim": self.anchor_ffn_dim,
            "kept_channels": self.kept_channels,
            "dropped_channels": self.dropped_channels,
            "pruned": self.pruned,
            "alpha": self.alpha,
            "lora_absorbed": list(self.lora_absorbed),
            "max_abs_error": self.max_abs_error,
            "exact": self.exact,
            "payload_bytes": self.payload_bytes,
            "workspace_cap_bytes": self.workspace_cap_bytes,
            "fits_workspace": self.fits_workspace,
            "j1_eligible": self.j1_eligible,
            "notes": list(self.notes),
        }


# --------------------------------------------------------------------------- #
# the folding compressor
# --------------------------------------------------------------------------- #
class FusedExpertCompressor:
    """Fold ``P`` / ``Q`` / ``alpha`` / ``guest_lora`` into a guest fragment.

    The compressor is deliberately gradient-free: it is the mechanical half of a
    ``PROMOTE_J3_TO_J2`` (and, once licensed, ``PROMOTE_J2_TO_J1``) transition.
    ``target_ffn_dim`` is the anchor slot width; a wider guest is pruned down to
    it with the J3 activity statistics handed in through ``importance``.
    """

    def __init__(
        self,
        *,
        dtype: torch.dtype = torch.float64,
        target_ffn_dim: int | None = None,
        importance: NeuronImportance | None = None,
        workspace_cap_bytes: int | None = None,
        atol: float = 1e-5,
        strict: bool = True,
    ) -> None:
        if target_ffn_dim is not None and int(target_ffn_dim) <= 0:
            raise CompressorError("target_ffn_dim must be positive when given")
        self.dtype = dtype
        self.target_ffn_dim = None if target_ffn_dim is None else int(target_ffn_dim)
        self.importance = importance
        self.workspace_cap_bytes = (
            None if workspace_cap_bytes is None else int(workspace_cap_bytes)
        )
        self.atol = float(atol)
        self.strict = bool(strict)

    # -- verification ------------------------------------------------------- #
    def verify(
        self,
        guest: SwiGLUExpert,
        bridge: Any,
        fused: FusedExpert,
        x: torch.Tensor,
        *,
        guest_deltas: GuestDeltaSet | None = None,
    ) -> float:
        """Max absolute difference between the separated and the folded path.

        The reference is the *un-folded* two-hop path with the same ``guest_lora``
        interference applied on the guest side, so a correct fold must reproduce
        it bit-for-bit up to floating-point associativity.
        """
        absorption = BridgeAbsorption.from_bridge(bridge).to(self.dtype)
        guest = guest.to(self.dtype)
        deltas = (guest_deltas if guest_deltas is not None else GuestDeltaSet()).to(self.dtype)
        augmented = SwiGLUExpert(
            guest.w_gate + deltas.dense_gate(guest.w_gate),
            guest.w_up + deltas.dense_up(guest.w_up),
            guest.w_down + deltas.dense_down(guest.w_down),
            activation=guest.activation,
            guest_id=guest.guest_id,
            source_family=guest.source_family,
        )
        reference = augmented.separated(x, absorption)
        got = fused.ffn(x)
        if reference.shape != got.shape:
            raise CompressorError(
                f"shape drift: separated {tuple(reference.shape)} vs fused {tuple(got.shape)}"
            )
        return float((reference - got).abs().max().item())

    # -- main entry --------------------------------------------------------- #
    def fuse(
        self,
        guest: SwiGLUExpert,
        bridge: Any,
        *,
        guest_deltas: GuestDeltaSet | None = None,
        keep: Sequence[int] | None = None,
        x: torch.Tensor | None = None,
        importance: NeuronImportance | None = None,
    ) -> tuple[FusedExpert, FusionReport]:
        if not isinstance(guest, SwiGLUExpert):
            raise CompressorError(f"expected a SwiGLUExpert, got {guest!r}")
        absorption = BridgeAbsorption.from_bridge(bridge)
        if guest.d_in != absorption.d_guest or guest.d_out != absorption.d_guest:
            raise CompressorError(
                f"the expert spans ({guest.d_in} -> {guest.d_out}) but the bridge guest "
                f"space is d_guest={absorption.d_guest}"
            )
        dtype = self.dtype
        guest = SwiGLUExpert(
            guest.w_gate.to(dtype),
            guest.w_up.to(dtype),
            guest.w_down.to(dtype),
            activation=guest.activation,
            guest_id=guest.guest_id,
            source_family=guest.source_family,
        )
        absorption = absorption.to(dtype)
        deltas = (guest_deltas if guest_deltas is not None else GuestDeltaSet()).to(dtype)

        w_gate = (guest.w_gate + deltas.dense_gate(guest.w_gate)) @ absorption.p
        w_up = (guest.w_up + deltas.dense_up(guest.w_up)) @ absorption.p
        w_down = (absorption.alpha * absorption.q) @ (
            guest.w_down + deltas.dense_down(guest.w_down)
        )

        stats = self.importance if importance is None else importance
        channel_keep, pruned, dropped, prune_note = self._resolve_keep(guest, keep, stats)
        if channel_keep is not None:
            index = torch.tensor(list(channel_keep), dtype=torch.long)
            w_gate = w_gate.index_select(0, index)
            w_up = w_up.index_select(0, index)
            w_down = w_down.index_select(1, index)

        fused = FusedExpert(
            w_gate,
            w_up,
            w_down,
            activation=guest.activation,
            channel_keep=channel_keep,
            guest_id=guest.guest_id,
            source_family=guest.source_family,
            guest_ffn_dim=guest.d_ff,
        )
        payload = fused.to_payload()
        cap = self.workspace_cap_bytes or 0
        fits = cap <= 0 or len(payload) <= cap
        if not fits and self.strict:
            raise WorkspaceBudgetError(
                f"fused expert needs {len(payload)} B but the resident J2 workspace cap is "
                f"{cap} B; keep it in J3 or raise resident_workspace_cap_bytes"
            )

        probe = x
        if probe is None:
            generator = torch.Generator().manual_seed(0)
            probe = torch.randn(1, absorption.d_anchor, dtype=dtype, generator=generator)
        max_abs_error = self.verify(guest, absorption, fused, probe, guest_deltas=deltas)
        exact = max_abs_error <= self.atol
        if self.strict and not exact and not pruned:
            raise CompressorError(
                f"folded expert drifts from the separated path by {max_abs_error:g} "
                f"(atol={self.atol:g}) while d_ff={fused.d_ff} fits the anchor slot; "
                "the absorption algebra is wrong"
            )

        j1_eligible = bool(
            (self.target_ffn_dim is None or fused.d_ff <= self.target_ffn_dim)
            and (exact or pruned)
        )
        notes: list[str] = []
        if prune_note:
            notes.append(prune_note)
        absorbed = deltas.targets()
        notes.append(
            "absorbed guest_lora: " + (", ".join(absorbed) if absorbed else "none")
        )
        notes.append(
            "exact fold (no retraining)" if exact else f"lossy fold, max_abs_error={max_abs_error:g}"
        )
        if channel_keep is None:
            notes.append(f"d_ff {guest.d_ff} fits the anchor slot, no channel pruning")
        if not fits:
            notes.append(f"over resident workspace cap ({len(payload)} B > {cap} B)")
        if j1_eligible:
            notes.append("anchor-format fuse -> eligible for a J1 licence")
        return fused, FusionReport(
            guest_id=guest.guest_id,
            source_family=guest.source_family,
            activation=guest.activation,
            anchor_dim=absorption.d_anchor,
            guest_ffn_dim=guest.d_ff,
            anchor_ffn_dim=(self.target_ffn_dim or fused.d_ff),
            kept_channels=fused.d_ff,
            dropped_channels=dropped,
            pruned=pruned,
            alpha=absorption.alpha,
            lora_absorbed=absorbed,
            max_abs_error=max_abs_error,
            exact=exact,
            payload_bytes=len(payload),
            workspace_cap_bytes=cap,
            fits_workspace=fits,
            j1_eligible=j1_eligible,
            notes=notes,
        )

    # -- channel selection -------------------------------------------------- #
    def _resolve_keep(
        self,
        guest: SwiGLUExpert,
        keep: Sequence[int] | None,
        stats: NeuronImportance | None = None,
    ) -> tuple[tuple[int, ...] | None, bool, int, str]:
        d_ff = guest.d_ff
        if keep is not None:
            chosen = sorted({int(i) for i in keep})
            if not chosen:
                raise CompressorError("keep must name at least one channel")
            if chosen[0] < 0 or chosen[-1] >= d_ff:
                raise CompressorError(
                    f"keep indices must stay within d_ff={d_ff}, got {chosen[0]}..{chosen[-1]}"
                )
            if len(chosen) == d_ff:
                return None, False, 0, ""
            return (
                tuple(chosen),
                True,
                d_ff - len(chosen),
                f"explicit keep: {len(chosen)} of {d_ff} channels",
            )
        if self.target_ffn_dim is None or d_ff <= self.target_ffn_dim:
            return None, False, 0, ""
        if stats is None:
            raise ImportanceError(
                f"guest d_ff={d_ff} exceeds the anchor slot {self.target_ffn_dim} but no J3 "
                "activity statistics were recorded (pass importance=)"
            )
        chosen = sorted(stats.topk(self.target_ffn_dim, guest.guest_id))
        if len(chosen) < self.target_ffn_dim:
            raise ImportanceError(
                f"J3 statistics cover only {len(chosen)} channels, fewer than the anchor slot "
                f"{self.target_ffn_dim}"
            )
        return (
            tuple(chosen),
            True,
            d_ff - len(chosen),
            f"pruned by J3 activity: kept {len(chosen)} of {d_ff} channels",
        )
