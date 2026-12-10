"""The two text towers that really live inside a single-file SDXL checkpoint.

Stage A distils *something*, and until now that something was only ever
:data:`xmoe_rw.jit_synthesis.TEACHER_SYNTHETIC` -- a fixed linear readout of the
tap, which proves learnability but can never be better than the tap itself.
A real SDXL ``.safetensors`` carries both encoders (``conditioner.embedders.0``
= CLIP-L ViT-L, ``conditioner.embedders.1`` = OpenCLIP bigG), and reading only
those two subtrees is what phase A's ~2.8 GiB budget buys.

Why this module hand-rolls the transformer instead of using ``transformers`` /
``open_clip``: the deployment venv has neither ``open_clip`` nor a CLIP text
model class that matches the *nested* ``conditioner.embedders.*`` names a
single-file checkpoint uses, and pulling a framework model in means building a
full-sized module on the host before loading it -- exactly the multi-GiB host
RAM spike this pipeline is trying to avoid.  A tower is an embedding plus N
pre-LN residual blocks, so it is rebuilt here directly from the tensor dict,
in the requested dtype, on the requested device.

Contract the rest of the pipeline relies on:

* **Only the embedders are read.**  ``read_names`` lists every tensor that came
  out of the file, and none of them classifies as ``unet`` / ``vae``.  That also
  means a ``direct_clip_free`` turn -- which never builds this object -- reads
  **zero** CLIP bytes.
* ``encode(text)`` returns SDXL's own conditioning layout:
  ``prompt_embeds`` ``[1, 77, 2048]`` = ``cat(clip_l, bigG)`` taken at
  ``hidden_states[-2]`` (the penultimate block, which is what diffusers feeds
  cross-attention), and ``pooled`` ``[1, 1280]`` = bigG's last block through
  ``ln_final``, at the end-of-text token, times ``text_projection``.
* :meth:`SdxlClipTeacher.close` releases both towers so stage B can have the
  card.  Nothing here is implicit: call it, or leak.

The tokenizer is the one part a single-file SDXL checkpoint does **not**
contain, so it is injected (:paramref:`tokenize_fn`) or resolved from
:data:`TOKENIZER_DIR_ENV`.
"""

from __future__ import annotations

import gc
import math
import os
import re
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors.torch import safe_open

from .loaders import sdxl_runtime as R

#: single-file SDXL namespaces for the two encoders
CLIP_L_PREFIXES: tuple[str, ...] = ("conditioner.embedders.0.", "text_encoder.")
CLIP_G_PREFIXES: tuple[str, ...] = (
    "conditioner.embedders.1.",
    "conditioner.embedders.2.",
    "text_encoder_2.",
)

#: CLIP-L ViT-L / OpenCLIP-bigG widths; cat'ing them is SDXL's 2048 context dim
CLIP_L_WIDTH = 768
OPEN_CLIP_G_WIDTH = 1280
SDXL_COND_DIM = 2048
SDXL_PROMPT_TOKENS = 77
#: both official SDXL towers run 64-wide attention heads
CLIP_HEAD_DIM = 64
#: the end-of-text id both SDXL tokenizers use; the ADM pooled row lives there
CLIP_EOT_TOKEN_ID = 49407

#: where a HuggingFace CLIP tokenizer directory lives when the caller has one
TOKENIZER_DIR_ENV = "XMOE_RW_CLIP_TOKENIZER_DIR"

#: every activation a CLIP text tower is known to ship
ACTIVATIONS = ("quick_gelu", "gelu", "gelu_tanh")

#: The two SDXL towers do not share a nonlinearity.  CLIP-L ships CLIP's
#: ``quick_gelu``; the OpenCLIP-bigG half of ``text_encoder_2`` ships the plain
#: erf ``gelu`` -- its own HuggingFace config says ``hidden_act: gelu``.  Running
#: bigG through ``quick_gelu`` is not a rounding error either: against the
#: pipeline's conditioning it lands at a 0.60 cosine, and the pooled ADM input
#: drifts with it.  So the choice is resolved per tower, from the width the tower
#: was actually built at, instead of once for the pair.
GELU_TOWER_MIN_WIDTH = 1280


def resolve_tower_activation(width: int, *, requested: str = "auto") -> str:
    """Which nonlinearity a CLIP text tower of this width really ships.

    ``requested`` is the caller's word and wins whenever it is anything but
    ``auto``, so a synthetic test can name a cheap activation and a caller that
    was pinned to the old single default keeps exactly what it asked for.
    """
    name = str(requested or "auto").strip()
    if name and name != "auto":
        return name
    return "gelu" if int(width) >= GELU_TOWER_MIN_WIDTH else "quick_gelu"

_TOKENIZER_MISSING = (
    "no CLIP tokenizer: a single-file SDXL checkpoint stores weights only, so "
    f"pass tokenize_fn or point {TOKENIZER_DIR_ENV} at a CLIP tokenizer directory"
)


class ClipTeacherError(RuntimeError):
    """Raised when a checkpoint cannot serve as a real CLIP teacher."""


# --------------------------------------------------------------------------- #
# the naming dialects a single-file SDXL really ships
# --------------------------------------------------------------------------- #
#: word embedding tables, every packer's spelling.  ``token_embedding.weight``
#: is what OpenCLIP calls it, ``word_embeddings`` what transformers calls it,
#: and a ComfyUI-renamed file can park either one under ``transformer.``.
WORD_EMBEDDING_SUFFIXES: tuple[str, ...] = (
    "embeddings.word_embeddings.weight",
    "embeddings.token_embedding.weight",
    "token_embedding.weight",
    "transformer.token_embedding.weight",
    "text_model.embeddings.token_embedding.weight",
)

#: position embeddings.  Order is load-bearing: OpenCLIP stores the table as a
#: **bare 2-D parameter called ``positional_embedding``**, with no ``.weight``
#: behind it, and a real ``...embedders.1.model`` subtree has nothing else that
#: could stand in for it.  The HF spellings stay first because they carry the
#: same tensor under a longer name; ``position_ids`` is last and only survives
#: the width check when it really is an embedding-shaped row set.
POSITION_EMBEDDING_SUFFIXES: tuple[str, ...] = (
    "embeddings.position_embedding.weight",
    "embeddings.position_embeddings.weight",
    "position_embedding.weight",
    "positional_embedding",
    "positional_embedding.weight",
    "embeddings.position_ids",
)

#: fused q/k/v, dialect by dialect.  ``attn.in_proj_weight`` /
#: ``attn.in_proj_bias`` is the nn.ModuleMultiHeadAttention spelling OpenCLIP
#: and every ComfyUI-converted SDXL (Illustrious, Pony) actually write;
#: ``attn.qkv.*`` is only what the older open_clip checkpoints use.  Both are
#: one ``[3 * width, width]`` tensor, so the existing three-way split serves.
FUSED_QKV_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("attn.qkv.weight", "attn.qkv.bias"),
    ("attn.in_proj_weight", "attn.in_proj_bias"),
    ("attn.c_attn.weight", "attn.c_attn.bias"),
    ("self_attn.qkv.weight", "self_attn.qkv.bias"),
    ("attn.qkv_proj.weight", "attn.qkv_proj.bias"),
)

#: split q/k/v stems for the dialects that keep the three projections apart.
SPLIT_ATTENTION_SUFFIXES: dict[str, tuple[str, ...]] = {
    "hf": ("self_attn.{part}_proj", "attention.self.{part}_proj"),
    "open_clip": ("attn.{part}_proj", "self_attn.{part}_proj"),
}

#: attention output projection, dialect-first with the other as a fallback.
ATTENTION_OUT_SUFFIXES: dict[str, tuple[tuple[str, str], ...]] = {
    "open_clip": (
        ("attn.out_proj.weight", "attn.out_proj.bias"),
        ("attn_projection.c_proj.weight", "attn_projection.c_proj.bias"),
        ("attn.out.weight", "attn.out.bias"),
    ),
    "hf": (
        ("self_attn.out_proj.weight", "self_attn.out_proj.bias"),
        ("attention.output.dense.weight", "attention.output.dense.bias"),
    ),
}

#: the two per-block layer norms.  The names are disjoint across dialects, so
#: trying this dialect first and the other second can never pick the wrong slot.
BLOCK_NORM_SUFFIXES: tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]] = (
    (
        ("layer_norm1.weight", "layer_norm1.bias"),
        ("ln_1.weight", "ln_1.bias"),
    ),
    (
        ("layer_norm2.weight", "layer_norm2.bias"),
        ("ln_2.weight", "ln_2.bias"),
    ),
)

#: the two feed-forward slots, same story: ``fc1``/``fc2`` are HF, ``c_fc``/
#: ``c_proj`` are OpenCLIP, ``fc``/``proj`` is what newer open_clip builds use.
MLP_SLOT_SUFFIXES: tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]] = (
    (
        ("mlp.fc1.weight", "mlp.fc1.bias"),
        ("mlp.c_fc.weight", "mlp.c_fc.bias"),
        ("mlp.fc.weight", "mlp.fc.bias"),
    ),
    (
        ("mlp.fc2.weight", "mlp.fc2.bias"),
        ("mlp.c_proj.weight", "mlp.c_proj.bias"),
        ("mlp.proj.weight", "mlp.proj.bias"),
    ),
)

#: ``text_projection``, both packings.  The leaf name is what tells the two
#: layouts apart, and a bigG projection is square (1280 x 1280), so a shape
#: guess alone cannot: diffusers stores the original CLIP parameter, which is
#: applied as ``row @ P``, while an ``nn.Linear`` export is ``P @ row``.
PROJECTION_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("text_projection.weight", "linear"),
    ("text_projection", "matmul"),
)

#: final layer norm, both dialects.
FINAL_NORM_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("final_layer_norm.weight", "ln_final_weight"),
    ("final_layer_norm.bias", "ln_final_bias"),
    ("ln_final.weight", "ln_final_weight"),
    ("ln_final.bias", "ln_final_bias"),
)


def _other_dialect(dialect: str) -> str:
    return "hf" if str(dialect) == "open_clip" else "open_clip"


def _key_samples(names: Iterable[str], *, prefix: str = "", n: int = 4) -> str:
    """First and last few real key names, so a failure names the actual layout.

    A checkpoint this library has never seen fails with "no such key"; the only
    thing that makes the next attempt short is showing which keys the file does
    hold.  Head plus tail covers both the embedding row and the projection row
    without dumping 390 names into the log.
    """
    rows = sorted(str(row) for row in names if str(row).startswith(str(prefix)))
    how_many = max(1, int(n))
    if not rows:
        return f"nothing at all starts with {str(prefix)!r}"
    head = rows[:how_many]
    if len(rows) <= 2 * how_many:
        shown = ", ".join(head if len(rows) == how_many else rows)
    else:
        shown = ", ".join(head) + ", ... , " + ", ".join(rows[-how_many:])
    return f"{len(rows)} keys under {str(prefix)!r}, for example: {shown}"


# --------------------------------------------------------------------------- #
# key normalisation
# --------------------------------------------------------------------------- #
def _strip_prefix(name: str, prefixes: Sequence[str]) -> str | None:
    """The part of ``name`` after one of ``prefixes``, or ``None``."""
    for prefix in prefixes:
        if name.startswith(prefix):
            return name[len(prefix) :]
    return None


def _find_layer_keys(names: Iterable[str]) -> dict[int, str]:
    """``{layer index: the common key prefix}`` for a transformer stack.

    HF nests under ``[text_model.]encoder.layers.N.`` (v4 also prefixes the
    whole thing with ``transformer.text_model.``), OpenCLIP under
    ``transformer.resblocks.N.``.  Anchor on the two tensors every dialect has
    a norm for, so the dialect is detected instead of assumed.
    """
    patterns = (
        re.compile(r"(?:^|\.)encoder\.layers\.(\d+)\.layer_norm1\.weight$"),
        re.compile(r"(?:^|\.)transformer\.resblocks\.(\d+)\.ln_1\.weight$"),
    )
    for pattern in patterns:
        found: dict[int, str] = {}
        for name in names:
            match = pattern.search(name)
            if match:
                found[int(match.group(1))] = name[: match.start()]
        if found:
            return found
    return {}


def _tower_kind(layer_root: str, keys: Iterable[str] = ()) -> str:
    """``"hf"`` or ``"open_clip"`` for the block layout under ``layer_root``.

    The root alone cannot tell the two apart: in a single-file SDXL checkpoint
    both encoders hang off ``conditioner.embedders.<i>``, so a fused-qkv
    OpenCLIP stack is only visible in the keys *below* that root.  Read the
    layout from the keys and fall back to the root.
    """
    if "resblocks" in str(layer_root):
        return "open_clip"
    for row in keys:
        if "resblocks." in str(row):
            return "open_clip"
    return "hf"


def _find_leaf(names: Iterable[str], leaves: Sequence[str]) -> str | None:
    """The first name in ``names`` that ends with one of ``leaves``.

    ``text_projection`` and ``ln_final`` do not live inside the transformer
    stack: a diffusers SDXL embedder keeps them as siblings of ``transformer``
    (``conditioner.embedders.0.text_projection``), and a transformers
    ``...WithProjection`` keeps the projection one level above ``text_model``.
    Matching on the leaf is what finds both without guessing the packer.
    """
    for name in names:
        for leaf in leaves:
            if name == leaf or name.endswith(f".{leaf}"):
                return name
    return None


class _KeyTable:
    """Suffix lookup for one tower, tolerant of every SDXL packing style."""

    def __init__(self, names: Sequence[str], layer_root: str) -> None:
        self.root = str(layer_root)
        base = self.root + "." if self.root else ""
        self.full = {
            name[len(base) :]: name for name in names if name.startswith(base)
        }
        self.dialect = _tower_kind(layer_root, self.full)
        # HF v4 keeps the tower under ``text_model.``; v5 put it on the root.
        self.text_root = "text_model." if any(
            row.startswith("text_model.encoder.layers.") for row in self.full
        ) and not any(row.startswith("encoder.layers.") for row in self.full) else ""
        self._index = {
            (self.text_root + row[len("text_model.") :] if row.startswith("text_model.") else row):
            row
            for row in self.full
        }

    def tensor_name(self, suffix: str) -> str | None:
        return self.full.get(self._index.get(suffix, suffix))

    def block_prefix(self, layer: int) -> str:
        """Where block ``layer`` lives, spelled the way this table spells it."""
        if self.dialect == "open_clip":
            return f"{self.text_root}transformer.resblocks.{int(layer)}."
        return f"{self.text_root}encoder.layers.{int(layer)}."

    def block_name(self, layer: int, suffix: str) -> str | None:
        return self.full.get(self.block_prefix(layer) + suffix)

    def has(self, suffix: str) -> bool:
        return self.tensor_name(suffix) is not None

    def sample(self, prefix: str = "", *, n: int = 4) -> str:
        """What this subtree is really called, for a message a human can act on."""
        return _key_samples(self.full, prefix=prefix, n=n)

    def block_keys(self) -> list[str]:
        prefix = f"{self.text_root}encoder.layers." if self.dialect == "hf" else (
            f"{self.text_root}transformer.resblocks."
        )
        rows = [row for row in self.full if row.startswith(prefix)]
        return sorted({row[len(prefix) :].split(".")[0] for row in rows})


def _shape_of(handle: Any, name: str) -> tuple[int, ...] | None:
    """A tensor's shape without reading its bytes, when the file allows that."""
    try:
        return tuple(int(row) for row in handle.get_slice(name).get_shape())
    except Exception:
        pass
    try:
        return tuple(int(row) for row in handle.get_tensor(name).shape)
    except Exception:
        return None


def _pick_embeddings(handle: Any, table: _KeyTable) -> tuple[str, str]:
    """(word embedding, position embedding) for one tower, by name *and* shape.

    Naming alone is not enough.  A real ``conditioner.embedders.1.model`` holds
    a bare ``positional_embedding`` beside a ``logit_scale`` scalar, while a
    real HF ``text_model`` holds ``embeddings.position_ids`` shaped ``[1, 77]``
    -- a name that used to look like a fine fallback and is no embedding at all.
    Asking the file for widths settles it: a position table must end at the same
    width as the word table it feeds, which drops ``position_ids`` by itself.
    """
    word_name, width = None, 0
    for suffix in WORD_EMBEDDING_SUFFIXES:
        name = table.tensor_name(suffix)
        if name is None:
            continue
        shape = _shape_of(handle, name)
        if shape is None or len(shape) != 2:
            continue
        word_name, width = name, int(shape[-1])
        break
    if word_name is None:
        raise ClipTeacherError(
            f"no word embedding under {table.root!r} (dialect {table.dialect}, "
            f"{len(table.full)} keys); {_key_samples(table.full)}"
        )
    position_name = None
    for suffix in POSITION_EMBEDDING_SUFFIXES:
        name = table.tensor_name(suffix)
        if name is None:
            continue
        shape = _shape_of(handle, name)
        if shape is None or len(shape) not in (2, 3) or int(shape[-1]) != width:
            continue
        position_name = name
        break
    if position_name is None:
        raise ClipTeacherError(
            f"no position embedding for a {width}-wide word embedding under "
            f"{table.root!r} (dialect {table.dialect}, {len(table.full)} keys); "
            f"{_key_samples(table.full)}"
        )
    return word_name, position_name


# --------------------------------------------------------------------------- #
# the tower itself
# --------------------------------------------------------------------------- #
def _split_fused_qkv(fused: torch.Tensor, width: int, label: str) -> list[torch.Tensor]:
    """Three ``[width, width]`` projections out of one fused q/k/v tensor.

    ``[3 * width, width]`` is the nn.Linear layout every SDXL file ships.  A
    Conv1D export packs the same weights as ``[width, 3 * width]`` and applies
    them on the right, so the pieces are transposed here to keep the tower's
    ``F.linear`` convention.  Anything else is a mis-read waiting to happen.
    """
    three = 3 * int(width)
    rows, cols = int(fused.shape[0]), int(fused.shape[-1])
    if rows == three:
        step = width
        return [fused[offset : offset + step] for offset in (0, step, 2 * step)]
    if cols == three:
        step = width
        return [
            fused[:, offset : offset + step].transpose(0, 1).contiguous()
            for offset in (0, step, 2 * step)
        ]
    raise ClipTeacherError(
        f"{label}: fused q/k/v is {tuple(fused.shape)}, which is not 3 x {width} wide"
    )


def _quick_gelu(tensor: torch.Tensor) -> torch.Tensor:
    return tensor * torch.sigmoid(1.702 * tensor)


def _activation(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if name == "quick_gelu":
        return _quick_gelu(tensor)
    if name == "gelu_tanh":
        return F.gelu(tensor, approximate="tanh")
    if name == "gelu":
        return F.gelu(tensor)
    raise ClipTeacherError(f"unknown activation {name!r}; expected one of " + ", ".join(ACTIVATIONS))


def _multi_head_attention(
    query: torch.Tensor,
    head_dim: int,
    q_weight: torch.Tensor,
    q_bias: torch.Tensor | None,
    k_weight: torch.Tensor,
    k_bias: torch.Tensor | None,
    v_weight: torch.Tensor,
    v_bias: torch.Tensor | None,
    out_weight: torch.Tensor,
    out_bias: torch.Tensor | None,
    *,
    allow_causal: bool = True,
) -> torch.Tensor:
    """Causal multi-head attention, computed the way both SDXL towers do."""
    batch, tokens, _ = query.shape
    heads = max(1, int(query.shape[-1]) // int(head_dim))

    def split(weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        projected = F.linear(query, weight, bias)
        projected = projected.view(batch, tokens, heads, int(head_dim)).transpose(1, 2)
        return projected

    keys = split(k_weight, k_bias)
    values = split(v_weight, v_bias)
    scores = torch.matmul(split(q_weight, q_bias), keys.transpose(-1, -2)) / math.sqrt(int(head_dim))
    if allow_causal:
        causal = torch.ones(tokens, tokens, dtype=torch.bool, device=query.device).tril()
        scores = scores.masked_fill(~causal, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    merged = torch.matmul(weights, values).transpose(1, 2).reshape(batch, tokens, -1)
    return F.linear(merged, out_weight, out_bias)


class NativeClipTower(torch.nn.Module):
    """One CLIP text tower, rebuilt from checkpoint tensors.

    Forward returns ``(penultimate, last)``: ``penultimate`` is the output of
    block ``n_layers - 2`` -- exactly ``hidden_states[-2]``, which is what
    diffusers feeds SDXL cross-attention -- and ``last`` is the output of the
    final block, from which ``pooled`` is taken after the tower's own final
    layer norm.
    """

    def __init__(
        self,
        *,
        name: str,
        width: int,
        n_layers: int,
        vocab_size: int,
        n_positions: int,
        head_dim: int = CLIP_HEAD_DIM,
        activation: str = "quick_gelu",
        dtype: torch.dtype = torch.float32,
        eot_token_id: int = CLIP_EOT_TOKEN_ID,
    ) -> None:
        super().__init__()
        if width <= 0 or n_layers < 2 or vocab_size <= 0 or n_positions <= 0:
            raise ClipTeacherError(
                f"{name}: width/n_layers/vocab/positions must be positive and n_layers >= 2, "
                f"got {width}/{n_layers}/{vocab_size}/{n_positions}"
            )
        if activation not in ACTIVATIONS:
            raise ClipTeacherError(f"unknown activation {activation!r}")
        self.tower_name = str(name)
        self.width = int(width)
        self.n_layers = int(n_layers)
        self.vocab_size = int(vocab_size)
        self.n_positions = int(n_positions)
        self.head_dim = int(head_dim)
        self.activation = str(activation)
        self.eot_token_id = int(eot_token_id)
        # How ``text_projection`` must be applied.  ``auto`` means the caller
        # assembled this tower by hand and only the shape is known; the loader
        # names the layout outright, because a bigG projection is square.
        self.projection_layout = "auto"
        empty = torch.empty(0, dtype=dtype)
        self.token_embedding = torch.nn.Parameter(empty, requires_grad=False)
        self.position_embedding = torch.nn.Parameter(empty, requires_grad=False)
        self.ln_final_weight = torch.nn.Parameter(empty, requires_grad=False)
        self.ln_final_bias = torch.nn.Parameter(empty, requires_grad=False)
        self.text_projection = torch.nn.Parameter(empty, requires_grad=False)
        self.block_ln1_weight = torch.nn.Parameter(
            torch.zeros(n_layers, width, dtype=dtype), requires_grad=False
        )
        self.block_ln1_bias = torch.nn.Parameter(
            torch.zeros(n_layers, width, dtype=dtype), requires_grad=False
        )
        self.block_attn_q_weight = torch.nn.Parameter(
            torch.zeros(n_layers, width, width, dtype=dtype), requires_grad=False
        )
        self.block_attn_q_bias = torch.nn.Parameter(
            torch.zeros(n_layers, width, dtype=dtype), requires_grad=False
        )
        self.block_attn_k_weight = torch.nn.Parameter(
            torch.zeros(n_layers, width, width, dtype=dtype), requires_grad=False
        )
        self.block_attn_k_bias = torch.nn.Parameter(
            torch.zeros(n_layers, width, dtype=dtype), requires_grad=False
        )
        self.block_attn_v_weight = torch.nn.Parameter(
            torch.zeros(n_layers, width, width, dtype=dtype), requires_grad=False
        )
        self.block_attn_v_bias = torch.nn.Parameter(
            torch.zeros(n_layers, width, dtype=dtype), requires_grad=False
        )
        self.block_attn_out_weight = torch.nn.Parameter(
            torch.zeros(n_layers, width, width, dtype=dtype), requires_grad=False
        )
        self.block_attn_out_bias = torch.nn.Parameter(
            torch.zeros(n_layers, width, dtype=dtype), requires_grad=False
        )
        self.block_ln2_weight = torch.nn.Parameter(
            torch.zeros(n_layers, width, dtype=dtype), requires_grad=False
        )
        self.block_ln2_bias = torch.nn.Parameter(
            torch.zeros(n_layers, width, dtype=dtype), requires_grad=False
        )
        self.block_fc1_weight = torch.nn.Parameter(
            torch.zeros(n_layers, 4 * width, width, dtype=dtype), requires_grad=False
        )
        self.block_fc1_bias = torch.nn.Parameter(
            torch.zeros(n_layers, 4 * width, dtype=dtype), requires_grad=False
        )
        self.block_fc2_weight = torch.nn.Parameter(
            torch.zeros(n_layers, width, 4 * width, dtype=dtype), requires_grad=False
        )
        self.block_fc2_bias = torch.nn.Parameter(
            torch.zeros(n_layers, width, dtype=dtype), requires_grad=False
        )

    @property
    def has_projection(self) -> bool:
        return int(self.text_projection.numel()) > 0

    def forward(self, input_ids: torch.Tensor, *, stop_after_penultimate: bool = False):
        tokens = int(input_ids.shape[-1])
        if tokens > self.n_positions:
            raise ClipTeacherError(
                f"{self.tower_name}: {tokens} tokens exceeds {self.n_positions} positions"
            )
        # Ask the embedding table where it lives instead of trusting the caller:
        # the id row is built by the teacher's tokenizer, which has no idea which
        # card this tower was parked on, and a cuda-resident tower meeting a
        # host-resident id row is the whole ``wrapper_CUDA_mm`` crash.
        home = self.token_embedding.device
        ids = input_ids.long().clamp(0, self.vocab_size - 1).to(home)
        positions = torch.arange(tokens, device=home)
        hidden = self.token_embedding[ids] + self.position_embedding[positions][None, :, :]
        penultimate = hidden
        for index in range(self.n_layers):
            if stop_after_penultimate and index == self.n_layers - 1:
                break
            normed = F.layer_norm(hidden, (self.width,), self.block_ln1_weight[index], self.block_ln1_bias[index])
            attended = _multi_head_attention(
                normed,
                self.head_dim,
                self.block_attn_q_weight[index],
                self.block_attn_q_bias[index],
                self.block_attn_k_weight[index],
                self.block_attn_k_bias[index],
                self.block_attn_v_weight[index],
                self.block_attn_v_bias[index],
                self.block_attn_out_weight[index],
                self.block_attn_out_bias[index],
            )
            hidden = hidden + attended
            normed = F.layer_norm(hidden, (self.width,), self.block_ln2_weight[index], self.block_ln2_bias[index])
            feed = _activation(F.linear(normed, self.block_fc1_weight[index], self.block_fc1_bias[index]),
                               self.activation)
            hidden = hidden + F.linear(feed, self.block_fc2_weight[index], self.block_fc2_bias[index])
            if index == self.n_layers - 2:
                penultimate = hidden
        return penultimate, hidden

    def pooled(self, last: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        """The ADM input: end-of-text row after ``ln_final``, projected."""
        if not self.has_projection:
            raise ClipTeacherError(f"{self.tower_name}: no text_projection in the checkpoint")
        normed = F.layer_norm(
            last, (self.width,), self.ln_final_weight, self.ln_final_bias
        )
        rows = torch.arange(normed.shape[0], device=normed.device)
        ids = input_ids.long().to(normed.device)
        # CLIP's end-of-text token is the largest id in the row, but a caller
        # whose padding id collides can name it instead (transformers does).
        hits = ids == self.eot_token_id
        pick = torch.where(hits.any(dim=-1), hits.int().argmax(dim=-1), ids.argmax(dim=-1))
        row = normed[rows, pick]
        projection = self.text_projection.to(row.dtype)
        layout = str(getattr(self, "projection_layout", "auto") or "auto")
        if layout == "linear":
            # An ``nn.Linear`` export: [out_features, in_features]
            return F.linear(row, projection)
        if layout == "matmul":
            # The original CLIP parameter, bare: applied from the right
            if int(projection.shape[0]) != self.width:
                raise ClipTeacherError(
                    f"{self.tower_name}: text_projection is {tuple(projection.shape)}, which "
                    f"a {self.width}-wide row cannot multiply from the right"
                )
            return row @ projection
        if int(projection.shape[-1]) == self.width:
            # nn.Linear layout: [out_features, in_features]
            return F.linear(row, projection)
        if int(projection.shape[0]) == self.width:
            # OpenCLIP stores a bare [in_features, out_features] parameter
            return row @ projection
        raise ClipTeacherError(
            f"{self.tower_name}: text_projection is {tuple(projection.shape)}, which fits "
            f"neither layout for a {self.width}-wide tower"
        )


def _resolve_projection(table: _KeyTable, names: Sequence[str]) -> tuple[str | None, str]:
    """(projection tensor name, layout) -- and the name, not the shape, decides.

    OpenCLIP's bigG projection is square: ``[1280, 1280]`` read as ``row @ P``.
    An ``nn.Linear`` export of the same width is ``[1280, 1280]`` read as
    ``P @ row``.  Only the leaf name separates them, so the lookup is by name
    first -- scoped to this tower, so clip_l's projection can never answer for
    bigG's -- and the layout follows the spelling that was found.
    """
    for suffix, layout in PROJECTION_SUFFIXES:
        key = table.tensor_name(suffix)
        if key is not None:
            return key, layout
    for suffix, layout in PROJECTION_SUFFIXES:
        key = _find_leaf(names, (suffix,))
        if key is not None:
            return key, layout
    return None, ""


def _load_tower(
    handle: Any,
    *,
    name: str,
    table: _KeyTable,
    names: Sequence[str],
    dtype: torch.dtype,
    activation: str,
    head_dim: int,
    read_names: list[str],
    expect_width: int | None = None,
    eot_token_id: int = CLIP_EOT_TOKEN_ID,
) -> NativeClipTower:
    """Read exactly one tower's tensors and build it; nothing else is touched."""
    layers = sorted(int(row) for row in table.block_keys())
    if len(layers) < 2 or layers != list(range(layers[0], layers[-1] + 1)):
        raise ClipTeacherError(
            f"{name}: transformer blocks are not a contiguous run from 0: {layers[:4]}..."
        )
    if layers[0] != 0:
        raise ClipTeacherError(f"{name}: transformer blocks must start at 0, got {layers[0]}")
    n_layers = len(layers)
    word_name, position_name = _pick_embeddings(handle, table)
    words = handle.get_tensor(word_name).to(dtype)
    positions = handle.get_tensor(position_name).to(dtype)
    if int(positions.dim()) == 3:
        # a couple of exports ship the table as ``[1, n_positions, width]``
        positions = positions.reshape(-1, int(positions.shape[-1]))
    read_names.extend((word_name, position_name))
    vocab_size, width = int(words.shape[0]), int(words.shape[-1])
    if expect_width and width != int(expect_width):
        raise ClipTeacherError(
            f"{name}: embedding is {width} wide, expected {int(expect_width)}"
        )
    # The width is only known once the embedding table is in hand, which is why
    # the activation is settled here and not by the caller above.
    activation = resolve_tower_activation(width, requested=activation)
    tower = NativeClipTower(
        name=name,
        width=width,
        n_layers=n_layers,
        vocab_size=vocab_size,
        n_positions=int(positions.shape[0]),
        head_dim=head_dim,
        activation=activation,
        dtype=dtype,
        eot_token_id=int(eot_token_id),
    )
    tower.token_embedding.data = words
    tower.position_embedding.data = positions
    for index, layer in enumerate(layers):
        def grab_any(candidates, _layer: int = layer):
            """The first ``(weight, bias)`` pair this block really carries.

            Every dialect renames the same slot: ``layer_norm1`` is ``ln_1``,
            ``attn.qkv`` is ``attn.in_proj``, ``mlp.fc1`` is ``mlp.c_fc``.  One
            list per slot keeps a single loader across all of them, and a miss
            quotes the block's real key names instead of one guessed spelling.
            """
            for weight_suffix, bias_suffix in candidates:
                key = table.block_name(_layer, weight_suffix)
                if key is None:
                    continue
                read_names.append(key)
                weight = handle.get_tensor(key).to(dtype)
                bias_key = table.block_name(_layer, bias_suffix)
                bias = None
                if bias_key is not None:
                    read_names.append(bias_key)
                    bias = handle.get_tensor(bias_key).to(dtype)
                return weight, bias
            wanted = ", ".join(str(row[0]) for row in candidates)
            raise ClipTeacherError(
                f"{name}: block {_layer} holds none of [{wanted}]; "
                f"{table.sample(table.block_prefix(_layer))}"
            )

        norm1, norm2 = BLOCK_NORM_SUFFIXES
        weight, bias = grab_any(norm1)
        tower.block_ln1_weight.data[index], tower.block_ln1_bias.data[index] = weight, bias
        weight, bias = grab_any(norm2)
        tower.block_ln2_weight.data[index], tower.block_ln2_bias.data[index] = weight, bias
        fused_label = f"{name}: block {layer}"
        for weight_suffix, bias_suffix in FUSED_QKV_SUFFIXES:
            key = table.block_name(layer, weight_suffix)
            if key is None:
                continue
            read_names.append(key)
            pieces = _split_fused_qkv(handle.get_tensor(key).to(dtype), width, fused_label)
            for slot, piece in zip("qkv", pieces):
                getattr(tower, f"block_attn_{slot}_weight").data[index] = piece
            bias_key = table.block_name(layer, bias_suffix)
            if bias_key is not None:
                read_names.append(bias_key)
                pieces = _split_fused_qkv(
                    handle.get_tensor(bias_key).to(dtype), width, fused_label
                )
                for slot, piece in zip("qkv", pieces):
                    getattr(tower, f"block_attn_{slot}_bias").data[index] = piece
            break
        else:
            stems = SPLIT_ATTENTION_SUFFIXES[table.dialect]
            for part in ("q", "k", "v"):
                weight, bias = grab_any(
                    [
                        (f"{row.format(part=part)}.weight", f"{row.format(part=part)}.bias")
                        for row in stems
                    ]
                )
                getattr(tower, f"block_attn_{part}_weight").data[index] = weight
                getattr(tower, f"block_attn_{part}_bias").data[index] = bias
        weight, bias = grab_any(ATTENTION_OUT_SUFFIXES[table.dialect])
        tower.block_attn_out_weight.data[index] = weight
        if bias is not None:
            tower.block_attn_out_bias.data[index] = bias
        fc1_slots, fc2_slots = MLP_SLOT_SUFFIXES
        weight, bias = grab_any(fc1_slots)
        tower.block_fc1_weight.data[index], tower.block_fc1_bias.data[index] = weight, bias
        weight, bias = grab_any(fc2_slots)
        tower.block_fc2_weight.data[index], tower.block_fc2_bias.data[index] = weight, bias
    for suffix, field_name in FINAL_NORM_SUFFIXES:
        key = table.tensor_name(suffix)
        if key is not None:
            read_names.append(key)
            getattr(tower, field_name).data = handle.get_tensor(key).to(dtype)
    if int(tower.ln_final_weight.numel()) == 0:
        # the norm can sit outside the stack's own root; find it by its leaf
        for leaf, field_name in (("ln_final.weight", "ln_final_weight"),
                                 ("final_layer_norm.weight", "ln_final_weight"),
                                 ("ln_final.bias", "ln_final_bias"),
                                 ("final_layer_norm.bias", "ln_final_bias")):
            key = _find_leaf(names, (leaf,))
            if key is not None:
                read_names.append(key)
                getattr(tower, field_name).data = handle.get_tensor(key).to(dtype)
    projection_name, layout = _resolve_projection(table, names)
    if projection_name is not None:
        read_names.append(projection_name)
        tower.text_projection.data = handle.get_tensor(projection_name).to(dtype)
        tower.projection_layout = layout
    return tower


# --------------------------------------------------------------------------- #
# tokenizer plumbing
# --------------------------------------------------------------------------- #
#: what a HuggingFace CLIP tokenizer directory is made of; any one of these is
#: enough to call a directory a tokenizer, because a ``tokenizer.json`` alone is
#: how a converted export usually arrives
_TOKENIZER_FILES = ("vocab.json", "merges.txt", "tokenizer.json")

#: a HuggingFace **SDXL snapshot** ships two tokenizers, one per text encoder,
#: each in its own sub-directory beside the weights
TOKENIZER_SUBDIR_L = "tokenizer"
TOKENIZER_SUBDIR_G = "tokenizer_2"

#: SDXL's own pad ids: CLIP-L pads with its end-of-text token (id 1) while
#: OpenCLIP-bigG pads with 0, and a single shared pad choice silently rewrites
#: how many tokens each tower really sees as content
CLIP_L_PAD_TOKEN_ID = 1
OPEN_CLIP_G_PAD_TOKEN_ID = 0

#: how a caller names the tower it wants a row for; SDXL has two encoders and
#: the snapshot carries two tokenizers, so ``which`` is spelled many ways
_TOWER_L_ALIASES = ("l", "clip", "clip_l", "1")
_TOWER_G_ALIASES = ("g", "clip_g", "open_clip", "open_clip_g", "bigg", "2")


def _holds_tokenizer(target: Path) -> bool:
    """Does this directory carry one of the :data:`_TOKENIZER_FILES` shapes?"""
    return any((target / name).is_file() for name in _TOKENIZER_FILES)


def resolve_tokenizer_dir(value: Any = None) -> tuple[Path | None, str]:
    """``(directory, reason)`` for the CLIP tokenizer, env-var driven.

    Two shapes are accepted, because both are what is actually on disk: a bare
    tokenizer directory (``vocab.json`` + ``merges.txt`` lying in it) and the
    **root of a HuggingFace SDXL snapshot**, whose tokenizer sits one level down
    under :data:`TOKENIZER_SUBDIR_L`.  A directory that serves neither is
    refused with the names it looked for, so :func:`usable_checkpoint` answers
    "no" and the turn falls back to another teacher instead of dying three
    frames deeper inside ``from_pretrained``.
    """
    raw = str(value if value is not None else os.environ.get(TOKENIZER_DIR_ENV, "")).strip()
    if not raw:
        return None, _TOKENIZER_MISSING
    target = Path(raw).expanduser()
    if not target.is_dir():
        return None, f"{TOKENIZER_DIR_ENV} points at {target.name!r}, which is not a directory"
    if _holds_tokenizer(target):
        return target, ""
    nested = target / TOKENIZER_SUBDIR_L
    if _holds_tokenizer(nested):
        return nested, ""
    return None, (
        f"{TOKENIZER_DIR_ENV} points at {target.name!r}, which holds none of "
        + ", ".join(_TOKENIZER_FILES)
        + f" nor a {TOKENIZER_SUBDIR_L}/ sub-directory"
    )


def _clip_token_row(
    ids: Sequence[int],
    n_prompt_tokens: int,
    *,
    eos_token_id: int = CLIP_EOT_TOKEN_ID,
    pad_token_id: int = 0,
) -> list[int]:
    """One SDXL row: exactly ``n_prompt_tokens`` ids, terminated, then padded.

    SDXL feeds both text encoders ``padding="max_length"`` rows of 77, and the
    ADM pooled vector is read from the end-of-text token -- so a row whose
    terminator was lost to a truncation has to get one back rather than arrive as
    77 content tokens with nothing for ``pooled()`` to land on.  A row that
    already carries its terminator, which is every well-behaved CLIP tokenizer,
    comes out of here unchanged.
    """
    width = max(0, int(n_prompt_tokens))
    content = [int(value) for value in list(ids)][:width]
    row = content + [int(pad_token_id)] * (width - len(content))
    eos = int(eos_token_id)
    if eos >= 0 and width > 0 and eos not in row:
        row[max(0, len(content) - 1)] = eos
    return row


def _load_tokenizer(target: Path, *, label: str) -> Any:
    """One HuggingFace CLIP tokenizer, read offline -- or nothing.

    ``local_files_only=True`` is not decoration: the whole point of naming a
    directory is that the draw never reaches for the network, and a tokenizer
    config that carries a hub id will happily try.  A bare ``tokenizer.json`` is
    the fallback for a converted export, and both being absent is reported with
    the reason rather than a ``NoneType`` deep inside ``encode``.
    """
    tokenizer: Any = None
    notes: list[str] = []
    try:  # the naming SDXL ships with (vocab.json + merges.txt)
        from transformers import CLIPTokenizer as HFTokenizer  # type: ignore

        tokenizer = HFTokenizer.from_pretrained(str(target), local_files_only=True)
    except Exception as exc:  # pragma: no cover - depends on the venv
        notes.append(f"transformers.CLIPTokenizer: {type(exc).__name__}: {exc}")
    if tokenizer is None:  # pragma: no cover - depends on the venv
        try:
            from tokenizers import Tokenizer  # type: ignore

            tokenizer = Tokenizer.from_file(str(target / "tokenizer.json"))
        except Exception as exc:
            notes.append(f"tokenizers.Tokenizer: {type(exc).__name__}: {exc}")
            raise ClipTeacherError(
                f"{TOKENIZER_DIR_ENV}: {target.name!r} holds no loadable {label} tokenizer "
                f"({' | '.join(notes)})"
            ) from exc
    return tokenizer


def _tokenizer_ids(tokenizer: Any, *, pad_id: int, eos_id: int) -> tuple[int, int]:
    """The pad / end-of-text ids a tokenizer declares, with the caller's defaults."""
    declared_pad = getattr(tokenizer, "pad_token_id", None)
    declared_eos = getattr(tokenizer, "eos_token_id", None)
    return (
        int(declared_pad) if declared_pad is not None else int(pad_id),
        int(declared_eos) if declared_eos is not None else int(eos_id),
    )


def _row_fn(
    tokenizer: Any, *, n_prompt_tokens: int, pad_token_id: int, eos_token_id: int
) -> Callable[[str], list[int]]:
    """Freeze one tokenizer into the ``text -> 77 ids`` contract."""

    def encode(text: str) -> list[int]:
        row = tokenizer.encode(str(text))
        ids = list(getattr(row, "ids", row) or [])
        return _clip_token_row(
            ids, n_prompt_tokens, eos_token_id=eos_token_id, pad_token_id=pad_token_id
        )

    return encode


def build_tokenizer(
    directory: Path | str,
    *,
    n_prompt_tokens: int = SDXL_PROMPT_TOKENS,
    eos_token_id: int = CLIP_EOT_TOKEN_ID,
    pad_token_id: int = CLIP_L_PAD_TOKEN_ID,
) -> Callable[[str], list[int]]:
    """A ``text -> ids`` callable from one CLIP tokenizer directory.

    SDXL pads both encoders to 77 tokens with ``padding="max_length"``; the same
    is done here so the conditioning rows line up with what the UNet was trained
    on.  A HuggingFace SDXL **snapshot** root is accepted as well and resolved
    into its :data:`TOKENIZER_SUBDIR_L` sub-directory, which is the shape the
    official ``stabilityai/stable-diffusion-xl-base-1.0`` tree really has.
    """
    target = Path(str(directory)).expanduser()
    if not target.is_dir():
        raise ClipTeacherError(f"{TOKENIZER_DIR_ENV}: {target.name!r} is not a directory")
    if not _holds_tokenizer(target):
        nested = target / TOKENIZER_SUBDIR_L
        if _holds_tokenizer(nested):
            target = nested
    tokenizer = _load_tokenizer(target, label="CLIP")
    pad, eos = _tokenizer_ids(
        tokenizer, pad_id=int(pad_token_id), eos_id=int(eos_token_id)
    )
    return _row_fn(
        tokenizer,
        n_prompt_tokens=int(n_prompt_tokens),
        pad_token_id=pad,
        eos_token_id=eos,
    )


def build_tokenizers(
    directory: Path | str,
    *,
    n_prompt_tokens: int = SDXL_PROMPT_TOKENS,
    eos_token_id: int = CLIP_EOT_TOKEN_ID,
    clip_l_pad_token_id: int = CLIP_L_PAD_TOKEN_ID,
    open_clip_g_pad_token_id: int = OPEN_CLIP_G_PAD_TOKEN_ID,
) -> tuple[Callable[[str], list[int]], Callable[[str], list[int]], dict[str, Any]]:
    """``(encode_l, encode_g, info)`` for both SDXL text encoders at once.

    SDXL encodes the same prompt twice and does **not** use one tokenizer twice:
    CLIP-L reads ``tokenizer/`` and pads with its end-of-text token, OpenCLIP-bigG
    reads ``tokenizer_2/`` and pads with 0, and it is the bigG row that the ADM
    pooled vector is pooled from.  Handing both towers one tokenizer is what the
    pipeline did before a snapshot was ever named, so it stays the fallback when
    only one tokenizer is present -- sharing is better than refusing to draw.

    ``info`` is a small reportable row (directory *names*, never a path) so a
    turn log can say which tokenizer fed which tower.
    """
    root = Path(str(directory)).expanduser()
    if not root.is_dir():
        raise ClipTeacherError(f"{TOKENIZER_DIR_ENV}: {root.name!r} is not a directory")
    dir_l = root
    if not _holds_tokenizer(dir_l):
        nested = root / TOKENIZER_SUBDIR_L
        if _holds_tokenizer(nested):
            dir_l = nested
    nested_g = root / TOKENIZER_SUBDIR_G
    dir_g = nested_g if _holds_tokenizer(nested_g) else dir_l
    tokenizer_l = _load_tokenizer(dir_l, label="CLIP-L")
    shares = dir_g == dir_l
    tokenizer_g = tokenizer_l if shares else _load_tokenizer(dir_g, label="OpenCLIP-bigG")
    pad_l, eos_l = _tokenizer_ids(
        tokenizer_l, pad_id=int(clip_l_pad_token_id), eos_id=int(eos_token_id)
    )
    pad_g, eos_g = (
        (pad_l, eos_l)
        if shares
        else _tokenizer_ids(
            tokenizer_g,
            pad_id=int(open_clip_g_pad_token_id),
            eos_id=int(eos_token_id),
        )
    )
    encode_l = _row_fn(
        tokenizer_l,
        n_prompt_tokens=int(n_prompt_tokens),
        pad_token_id=pad_l,
        eos_token_id=eos_l,
    )
    encode_g = _row_fn(
        tokenizer_g,
        n_prompt_tokens=int(n_prompt_tokens),
        pad_token_id=pad_g,
        eos_token_id=eos_g,
    )
    info: dict[str, Any] = {
        "root": root.name,
        "clip_l_dir": dir_l.name,
        "open_clip_g_dir": dir_g.name,
        "shared": bool(shares),
        "clip_l_pad_token_id": int(pad_l),
        "open_clip_g_pad_token_id": int(pad_g),
        "n_prompt_tokens": int(n_prompt_tokens),
    }
    return encode_l, encode_g, info


# --------------------------------------------------------------------------- #
# the teacher
# --------------------------------------------------------------------------- #
class SdxlClipTeacher:
    """CLIP-L + OpenCLIP-bigG read straight out of one SDXL file.

    Same duck-typed contract as the other teacher backends
    (:class:`xmoe_rw.jit_synthesis.SyntheticCondTeacher` /
    :class:`xmoe_rw.jit_synthesis.ExternalClipTeacher`): ``backend``,
    ``loaded``, ``tensors_read``, ``encode_calls``, ``n_clip_tensors``,
    ``encode(text, hidden) -> (prompt_embeds, pooled)`` and ``close()``.
    ``hidden`` is accepted and ignored -- real CLIP never sees the vessel tap,
    which is precisely why it is worth distilling.

    Tokenisation follows the file it came from: pass ``tokenizer_dir`` (or name
    it in :data:`TOKENIZER_DIR_ENV`) with a bare tokenizer directory or a
    HuggingFace SDXL **snapshot** root, and CLIP-L gets ``tokenizer/`` while
    OpenCLIP-bigG gets ``tokenizer_2/``.  ``tokenize_fn`` / ``tokenize_fn_g``
    override one or both towers directly, which is what the tests do.
    """

    def __init__(
        self,
        *,
        checkpoint: str = "",
        backend: str = "clip_dual",
        device: str = "cpu",
        dtype: Any = "auto",
        tokenize_fn: Callable[[str], Sequence[int]] | None = None,
        tokenize_fn_g: Callable[[str], Sequence[int]] | None = None,
        tokenizer_dir: Any = None,
        n_prompt_tokens: int = SDXL_PROMPT_TOKENS,
        prompt_dim: int = SDXL_COND_DIM,
        pooled_dim: int = R.POOLED_DIM,
        activation: str = "auto",
        head_dim: int = CLIP_HEAD_DIM,
        clip_l_width: int = CLIP_L_WIDTH,
        clip_g_width: int = OPEN_CLIP_G_WIDTH,
        eot_token_id: int = CLIP_EOT_TOKEN_ID,
    ) -> None:
        source = Path(str(checkpoint))
        if not str(checkpoint) or not source.is_file():
            raise ClipTeacherError(
                f"the {backend} teacher needs a real checkpoint file, got {str(checkpoint)!r}"
            )
        self.backend = str(backend)
        self.checkpoint = str(source)
        self.n_prompt_tokens = int(n_prompt_tokens)
        self.prompt_dim = int(prompt_dim)
        self.pooled_dim = int(pooled_dim)
        self.device = torch.device(str(device))
        self.dtype = _teacher_dtype(self.device, dtype)
        self.eot_token_id = int(eot_token_id)
        if tokenize_fn is not None:
            self.tokenize = tokenize_fn
            self.tokenize_g = tokenize_fn
            self.tokenizer_info: dict[str, Any] = {"source": "caller", "shared": True}
        else:
            resolved, why = resolve_tokenizer_dir(tokenizer_dir)
            if why:
                raise ClipTeacherError(why)
            # ``resolve_tokenizer_dir`` answers with the one directory a single
            # tower needs, but a pair needs the level above it: on a HuggingFace
            # SDXL snapshot ``tokenizer_2/`` is a *sibling* of ``tokenizer/``, so
            # handing the inner directory down is how bigG silently inherited
            # clip_l's padding.  Go up only when that sibling really is there.
            root = resolved
            sibling = Path(resolved).parent / TOKENIZER_SUBDIR_G
            if Path(resolved).name == TOKENIZER_SUBDIR_L and _holds_tokenizer(sibling):
                root = Path(resolved).parent
            self.tokenize, self.tokenize_g, self.tokenizer_info = build_tokenizers(
                root,
                n_prompt_tokens=self.n_prompt_tokens,
                eos_token_id=self.eot_token_id,
            )
        if tokenize_fn_g is not None:
            self.tokenize_g = tokenize_fn_g
            self.tokenizer_info = dict(self.tokenizer_info, open_clip_g_source="caller")
        self.tensors_read = 0
        self.encode_calls = 0
        self.loaded = True
        self.read_names: list[str] = []
        self.load_sec = 0.0
        self.last_ids: list[int] = []
        self.last_ids_g: list[int] = []

        header = R.open_header(source)
        names = [entry.name for entry in header.tensors]
        l_prefix = next((prefix for prefix in CLIP_L_PREFIXES if any(n.startswith(prefix) for n in names)), "")
        g_prefix = next((prefix for prefix in CLIP_G_PREFIXES if any(n.startswith(prefix) for n in names)), "")
        if not l_prefix or not g_prefix:
            raise ClipTeacherError(
                f"{source.name} holds no SDXL encoder pair "
                f"(clip_l under {'/'.join(CLIP_L_PREFIXES)}, bigG under {'/'.join(CLIP_G_PREFIXES)})"
            )
        self.clip_l_prefix, self.clip_g_prefix = l_prefix, g_prefix
        l_names = [name for name in names if name.startswith(l_prefix)]
        g_names = [name for name in names if name.startswith(g_prefix)]
        l_layers = _find_layer_keys(l_names)
        g_layers = _find_layer_keys(g_names)
        if not l_layers or not g_layers:
            raise ClipTeacherError(
                "no transformer stack found in the encoder subtrees; this file is not a "
                "diffusers-layout SDXL single file"
            )
        read = time.perf_counter()
        with safe_open(str(source), framework="pt") as handle:
            l_root = sorted(l_layers.values())[0]
            g_root = sorted(g_layers.values())[0]
            self.clip_l = _load_tower(
                handle,
                name="clip_l",
                table=_KeyTable(l_names, l_root),
                names=l_names,
                dtype=self.dtype,
                activation=activation,
                head_dim=head_dim,
                read_names=self.read_names,
                expect_width=clip_l_width,
                eot_token_id=self.eot_token_id,
            )
            self.clip_g = _load_tower(
                handle,
                name="open_clip_g",
                table=_KeyTable(g_names, g_root),
                names=g_names,
                dtype=self.dtype,
                activation=activation,
                head_dim=head_dim,
                read_names=self.read_names,
                expect_width=clip_g_width,
                eot_token_id=self.eot_token_id,
            )
        self.clip_l = self.clip_l.to(device=self.device, dtype=self.dtype)
        self.clip_g = self.clip_g.to(device=self.device, dtype=self.dtype)
        if not self.clip_g.has_projection:
            raise ClipTeacherError(
                "open_clip_g has no text_projection, so no pooled conditioning can be built"
            )
        self.load_sec = round(float(time.perf_counter() - read), 6)
        self.tensors_read = len(self.read_names)
        self.n_clip_tensors = len(R.component_buckets(header)["clip_l"]) + len(
            R.component_buckets(header)["clip_open_clip"]
        )
        self.n_text_encoder_tensors = len(l_names) + len(g_names)

    # ------------------------------------------------------------------ encode
    def ids_for(self, text: str, which: str = "l") -> torch.Tensor:
        """One padded row of ids, cut with the tokenizer of the named tower.

        SDXL does not use one tokenizer twice: CLIP-L and OpenCLIP-bigG pad with
        different ids, and it is bigG's row that the ADM pooled vector is read
        from.  ``which`` defaults to the L side, which is the only row any
        earlier caller ever asked for.
        """
        key = str(which or "l").strip().lower()
        if key in _TOWER_L_ALIASES:
            encode, tower = self.tokenize, "l"
        elif key in _TOWER_G_ALIASES:
            encode, tower = self.tokenize_g, "g"
        else:
            raise ClipTeacherError(
                f"unknown text tower {str(which)!r}; want one of "
                + ", ".join(list(_TOWER_L_ALIASES) + list(_TOWER_G_ALIASES))
            )
        ids = list(encode(str(text)))
        if not ids:
            raise ClipTeacherError(f"the tokenizer returned nothing for {str(text)!r}")
        if len(ids) > self.n_prompt_tokens:
            ids = ids[: self.n_prompt_tokens]
        row = [int(value) for value in ids]
        if tower == "g":
            self.last_ids_g = row
        else:
            self.last_ids = row
        return torch.tensor([row], dtype=torch.long, device=self.device)

    @torch.no_grad()
    def encode(self, text: str = "", hidden: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        """SDXL conditioning for one prompt, as ``([1,77,2048], [1,1280])``."""
        self.encode_calls += 1
        ids_l = self.ids_for(text, "l")
        cond_l, _ = self.clip_l(ids_l, stop_after_penultimate=True)
        ids_g = self.ids_for(text, "g")
        cond_g, last_g = self.clip_g(ids_g)
        cond = torch.cat([cond_l, cond_g], dim=-1)
        if int(cond.shape[-1]) != self.prompt_dim:
            raise ClipTeacherError(
                f"concatenated conditioning is {int(cond.shape[-1])} wide, this UNet wants "
                f"{self.prompt_dim}; set prompt_dim to match the checkpoint"
            )
        if int(cond.shape[1]) != self.n_prompt_tokens:
            raise ClipTeacherError(
                f"conditioning holds {int(cond.shape[1])} tokens, SDXL wants "
                f"{self.n_prompt_tokens}"
            )
        pooled = self.clip_g.pooled(last_g, ids_g)
        if int(pooled.shape[-1]) != self.pooled_dim:
            raise ClipTeacherError(
                f"pooled conditioning is {int(pooled.shape[-1])} wide, the UNet ADM input "
                f"wants {self.pooled_dim}"
            )
        return cond.to(self.dtype), pooled.to(self.dtype)

    def encode_negative(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        """The unconditional branch, tokenised the same way (SDXL has no empty special)."""
        return self.encode(text)

    # ------------------------------------------------------------------- close
    def close(self) -> None:
        """Hand both towers back; stage B needs the whole card."""
        for name in ("clip_l", "clip_g"):
            tower = getattr(self, name, None)
            if tower is not None:
                for _, parameter in list(tower.named_parameters()):
                    parameter.data = torch.empty(0)
                setattr(self, name, None)
        self.loaded = False
        gc.collect()
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.empty_cache()

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "checkpoint": Path(self.checkpoint).name if self.checkpoint else "",
            "loaded": bool(self.loaded),
            "tensors_read": int(self.tensors_read),
            "n_clip_tensors": int(self.n_clip_tensors),
            "encode_calls": int(self.encode_calls),
            "device": str(self.device),
            "dtype": str(self.dtype),
            "clip_l_layers": int(getattr(self.clip_l, "n_layers", 0) or 0),
            "open_clip_g_layers": int(getattr(self.clip_g, "n_layers", 0) or 0),
            "clip_l_width": int(getattr(self.clip_l, "width", 0) or 0),
            "open_clip_g_width": int(getattr(self.clip_g, "width", 0) or 0),
            "clip_l_activation": str(getattr(self.clip_l, "activation", "") or ""),
            "open_clip_g_activation": str(getattr(self.clip_g, "activation", "") or ""),
            "load_sec": float(self.load_sec),
            "tokenizer": dict(self.tokenizer_info),
        }


def _teacher_dtype(device: torch.device, requested: Any) -> torch.dtype:
    """Resolve ``auto`` the way the core does: bf16 on CUDA, fp32 on CPU."""
    if isinstance(requested, torch.dtype):
        return requested
    if str(requested or "auto").strip().lower() in ("", "auto"):
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    resolved, _ = R.resolve_core_dtype(str(device), str(requested))
    return resolved


def encoder_pair_in_header(path: str | Path) -> dict[str, Any]:
    """Header-only probe of the two encoder subtrees (no weight bytes read)."""
    source = Path(str(path))
    row: dict[str, Any] = {
        "checkpoint": source.name if str(path) else "",
        "file": bool(source.is_file()),
        "clip_l_prefix": "",
        "clip_g_prefix": "",
        "clip_l_layers": 0,
        "clip_g_layers": 0,
        "reason": "",
    }
    if not row["file"]:
        row["reason"] = f"no checkpoint file at {source.name!r}"
        return row
    try:
        header = R.open_header(source)
    except Exception as exc:  # pragma: no cover - unreadable file, not fatal here
        row["reason"] = f"header unreadable: {type(exc).__name__}: {exc}"
        return row
    names = [entry.name for entry in header.tensors]
    l_prefix = next((p for p in CLIP_L_PREFIXES if any(n.startswith(p) for n in names)), "")
    g_prefix = next((p for p in CLIP_G_PREFIXES if any(n.startswith(p) for n in names)), "")
    row["clip_l_prefix"] = l_prefix
    row["clip_g_prefix"] = g_prefix
    if not l_prefix or not g_prefix:
        row["reason"] = (
            "the checkpoint holds no SDXL encoder pair; a CLIP-free core file cannot "
            "be a teacher"
        )
        return row
    l_layers = _find_layer_keys([n for n in names if n.startswith(l_prefix)])
    g_layers = _find_layer_keys([n for n in names if n.startswith(g_prefix)])
    row["clip_l_layers"] = len(l_layers)
    row["clip_g_layers"] = len(g_layers)
    if not l_layers or not g_layers:
        row["reason"] = "no transformer stack under the encoder prefixes"
    return row


def usable_checkpoint(
    path: str | Path,
    *,
    tokenize_fn: Callable[[str], Sequence[int]] | None = None,
    tokenizer_dir: Any = None,
) -> tuple[bool, str | None]:
    """Can this file really teach?  Header only, so the caller pays ~0."""
    row = encoder_pair_in_header(path)
    if not row["reason"]:
        if tokenize_fn is None:
            _, why = resolve_tokenizer_dir(tokenizer_dir)
            if why:
                return False, why
        return True, None
    return False, str(row["reason"])


__all__ = [
    "ACTIVATIONS",
    "GELU_TOWER_MIN_WIDTH",
    "CLIP_L_PAD_TOKEN_ID",
    "CLIP_G_PREFIXES",
    "CLIP_HEAD_DIM",
    "CLIP_L_PREFIXES",
    "CLIP_L_WIDTH",
    "CLIP_EOT_TOKEN_ID",
    "ClipTeacherError",
    "NativeClipTower",
    "OPEN_CLIP_G_WIDTH",
    "SDXL_COND_DIM",
    "SDXL_PROMPT_TOKENS",
    "SdxlClipTeacher",
    "TOKENIZER_DIR_ENV",
    "OPEN_CLIP_G_PAD_TOKEN_ID",
    "TOKENIZER_SUBDIR_G",
    "TOKENIZER_SUBDIR_L",
    "build_tokenizer",
    "build_tokenizers",
    "encoder_pair_in_header",
    "resolve_tokenizer_dir",
    "resolve_tower_activation",
    "usable_checkpoint",
]
