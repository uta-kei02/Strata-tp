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

#: activation both SDXL towers ship (CLIP's ``quick_gelu``, not the erf gelu)
ACTIVATIONS = ("quick_gelu", "gelu", "gelu_tanh")

_TOKENIZER_MISSING = (
    "no CLIP tokenizer: a single-file SDXL checkpoint stores weights only, so "
    f"pass tokenize_fn or point {TOKENIZER_DIR_ENV} at a CLIP tokenizer directory"
)


class ClipTeacherError(RuntimeError):
    """Raised when a checkpoint cannot serve as a real CLIP teacher."""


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

    def block_name(self, layer: int, suffix: str) -> str | None:
        base = f"{self.text_root}encoder.layers.{int(layer)}."
        if self.dialect == "open_clip":
            base = f"{self.text_root}transformer.resblocks.{int(layer)}."
        return self.full.get(base + suffix)

    def has(self, suffix: str) -> bool:
        return self.tensor_name(suffix) is not None

    def block_keys(self) -> list[str]:
        prefix = f"{self.text_root}encoder.layers." if self.dialect == "hf" else (
            f"{self.text_root}transformer.resblocks."
        )
        rows = [row for row in self.full if row.startswith(prefix)]
        return sorted({row[len(prefix) :].split(".")[0] for row in rows})


def _embedding_names(table: _KeyTable) -> tuple[str | None, str | None]:
    """(word embedding, position embedding) tensor names, either naming style."""
    words = None
    for suffix in (
        "embeddings.word_embeddings.weight",
        "embeddings.token_embedding.weight",
        "token_embedding.weight",
    ):
        words = table.tensor_name(suffix)
        if words:
            break
    positions = None
    for suffix in (
        "embeddings.position_embedding.weight",
        "embeddings.position_ids.weight",
        "positional_embedding.weight",
        "embeddings.position_embeddings.weight",
        "position_embedding.weight",
    ):
        positions = table.tensor_name(suffix)
        if positions:
            break
    return words, positions


# --------------------------------------------------------------------------- #
# the tower itself
# --------------------------------------------------------------------------- #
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
        ids = input_ids.long().clamp(0, self.vocab_size - 1)
        positions = torch.arange(tokens, device=ids.device)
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
        ids = input_ids.long()
        # CLIP's end-of-text token is the largest id in the row, but a caller
        # whose padding id collides can name it instead (transformers does).
        hits = ids == self.eot_token_id
        pick = torch.where(hits.any(dim=-1), hits.int().argmax(dim=-1), ids.argmax(dim=-1))
        row = normed[rows, pick]
        projection = self.text_projection.to(row.dtype)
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
    word_name, position_name = _embedding_names(table)
    if not word_name or not position_name:
        raise ClipTeacherError(
            f"{name}: no word/position embedding under {table.root!r} "
            f"(dialect {table.dialect}, {len(table.full)} keys)"
        )
    words = handle.get_tensor(word_name).to(dtype)
    positions = handle.get_tensor(position_name).to(dtype)
    read_names.extend((word_name, position_name))
    vocab_size, width = int(words.shape[0]), int(words.shape[-1])
    if expect_width and width != int(expect_width):
        raise ClipTeacherError(
            f"{name}: embedding is {width} wide, expected {int(expect_width)}"
        )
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
        def grab(suffix: str, _layer: int = layer):
            key = table.block_name(_layer, suffix)
            if key is None:
                raise ClipTeacherError(f"{name}: block {_layer} has no {suffix!r}")
            read_names.append(key)
            return handle.get_tensor(key).to(dtype)

        tower.block_ln1_weight.data[index] = grab("layer_norm1.weight" if table.dialect == "hf" else "ln_1.weight")
        tower.block_ln1_bias.data[index] = grab("layer_norm1.bias" if table.dialect == "hf" else "ln_1.bias")
        if table.dialect == "open_clip":
            qkv_weight_name = table.block_name(layer, "attn.qkv.weight")
            qkv_bias_name = table.block_name(layer, "attn.qkv.bias")
            if qkv_weight_name is None:
                raise ClipTeacherError(f"{name}: block {layer} has no fused attn.qkv.weight")
            read_names.append(qkv_weight_name)
            fused = handle.get_tensor(qkv_weight_name).to(dtype)
            third = int(fused.shape[0]) // 3
            for slot, offset in enumerate((0, third, 2 * third)):
                getattr(tower, f"block_attn_{'qkv'[slot]}_weight").data[index] = fused[offset: offset + third]
            if qkv_bias_name is not None:
                read_names.append(qkv_bias_name)
                fused_bias = handle.get_tensor(qkv_bias_name).to(dtype)
                for slot, offset in enumerate((0, third, 2 * third)):
                    getattr(tower, f"block_attn_{'qkv'[slot]}_bias").data[index] = fused_bias[offset: offset + third]
            out_suffix = "attn.out_proj.weight"
            out_bias_suffix = "attn.out_proj.bias"
            if table.block_name(layer, out_suffix) is None:
                out_suffix = "attn_projection.c_proj.weight"
                out_bias_suffix = "attn_projection.c_proj.bias"
        else:
            out_suffix = "self_attn.out_proj.weight"
            out_bias_suffix = "self_attn.out_proj.bias"
            for part in ("q", "k", "v"):
                getattr(tower, f"block_attn_{part}_weight").data[index] = grab(f"self_attn.{part}_proj.weight")
                getattr(tower, f"block_attn_{part}_bias").data[index] = grab(f"self_attn.{part}_proj.bias")
        getattr(tower, "block_attn_out_weight").data[index] = grab(out_suffix)
        if table.block_name(layer, out_bias_suffix) is not None:
            getattr(tower, "block_attn_out_bias").data[index] = grab(out_bias_suffix)
        tower.block_ln2_weight.data[index] = grab(
            "layer_norm2.weight" if table.dialect == "hf" else "ln_2.weight"
        )
        tower.block_ln2_bias.data[index] = grab(
            "layer_norm2.bias" if table.dialect == "hf" else "ln_2.bias"
        )
        fc1 = "mlp.fc1." if table.dialect == "hf" else "mlp.c_fc."
        fc2 = "mlp.fc2." if table.dialect == "hf" else "mlp.c_proj."
        tower.block_fc1_weight.data[index] = grab(fc1 + "weight")
        tower.block_fc1_bias.data[index] = grab(fc1 + "bias")
        tower.block_fc2_weight.data[index] = grab(fc2 + "weight")
        tower.block_fc2_bias.data[index] = grab(fc2 + "bias")
    for suffix, field_name in (
        ("final_layer_norm.weight", "ln_final_weight"),
        ("final_layer_norm.bias", "ln_final_bias"),
        ("ln_final.weight", "ln_final_weight"),
        ("ln_final.bias", "ln_final_bias"),
    ):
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
    projection_name = _find_leaf(names, ("text_projection", "text_projection.weight"))
    if projection_name is not None:
        read_names.append(projection_name)
        tower.text_projection.data = handle.get_tensor(projection_name).to(dtype)
    return tower


# --------------------------------------------------------------------------- #
# tokenizer plumbing
# --------------------------------------------------------------------------- #
def resolve_tokenizer_dir(value: Any = None) -> tuple[Path | None, str]:
    """``(directory, reason)`` for the CLIP tokenizer, env-var driven."""
    raw = str(value if value is not None else os.environ.get(TOKENIZER_DIR_ENV, "")).strip()
    if not raw:
        return None, _TOKENIZER_MISSING
    target = Path(raw).expanduser()
    if not target.is_dir():
        return None, f"{TOKENIZER_DIR_ENV} points at {target.name!r}, which is not a directory"
    return target, ""


def build_tokenizer(
    directory: Path | str, *, n_prompt_tokens: int = SDXL_PROMPT_TOKENS
) -> Callable[[str], list[int]]:
    """A ``text -> ids`` callable from a HuggingFace CLIP tokenizer directory.

    SDXL pads both encoders to 77 tokens with ``padding="max_length"``; the
    same is done here so the conditioning rows line up with what the UNet was
    trained on.  ``tokenizers`` has no ``CLIPTokenizer`` of its own, so the
    HuggingFace one is tried first and a bare ``tokenizer.json`` is the
    fallback; both are optional, and a directory that serves neither fails
    loudly with the reason instead of a ``NoneType`` deep in ``encode``.
    """
    target = Path(str(directory)).expanduser()
    if not target.is_dir():
        raise ClipTeacherError(f"{TOKENIZER_DIR_ENV}: {target.name!r} is not a directory")
    tokenizer: Any = None
    notes: list[str] = []
    try:  # the naming SDXL ships with (vocab.json + merges.txt)
        from transformers import CLIPTokenizer as HFTokenizer  # type: ignore

        tokenizer = HFTokenizer.from_pretrained(str(target))
    except Exception as exc:  # pragma: no cover - depends on the venv
        notes.append(f"transformers.CLIPTokenizer: {type(exc).__name__}: {exc}")
    if tokenizer is None:  # pragma: no cover - depends on the venv
        try:
            from tokenizers import Tokenizer  # type: ignore

            tokenizer = Tokenizer.from_file(str(target / "tokenizer.json"))
        except Exception as exc:
            notes.append(f"tokenizers.Tokenizer: {type(exc).__name__}: {exc}")
            raise ClipTeacherError(
                f"{TOKENIZER_DIR_ENV}: {target.name!r} holds no loadable CLIP tokenizer "
                f"({' | '.join(notes)})"
            ) from exc

    def encode(text: str) -> list[int]:
        row = tokenizer.encode(str(text))
        ids = list(getattr(row, "ids", row) or [])
        if len(ids) > int(n_prompt_tokens):
            ids = ids[: int(n_prompt_tokens)]
        while len(ids) < int(n_prompt_tokens):
            ids.append(int(getattr(tokenizer, "pad_token_id", 0) or 0))
        return ids

    return encode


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
    """

    def __init__(
        self,
        *,
        checkpoint: str = "",
        backend: str = "clip_dual",
        device: str = "cpu",
        dtype: Any = "auto",
        tokenize_fn: Callable[[str], Sequence[int]] | None = None,
        tokenizer_dir: Any = None,
        n_prompt_tokens: int = SDXL_PROMPT_TOKENS,
        prompt_dim: int = SDXL_COND_DIM,
        pooled_dim: int = R.POOLED_DIM,
        activation: str = "quick_gelu",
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
        else:
            resolved, why = resolve_tokenizer_dir(tokenizer_dir)
            if why:
                raise ClipTeacherError(why)
            self.tokenize = build_tokenizer(resolved, n_prompt_tokens=self.n_prompt_tokens)
        self.tensors_read = 0
        self.encode_calls = 0
        self.loaded = True
        self.read_names: list[str] = []
        self.load_sec = 0.0
        self.last_ids: list[int] = []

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
    def ids_for(self, text: str) -> torch.Tensor:
        ids = list(self.tokenize(str(text)))
        if not ids:
            raise ClipTeacherError(f"the tokenizer returned nothing for {str(text)!r}")
        if len(ids) > self.n_prompt_tokens:
            ids = ids[: self.n_prompt_tokens]
        self.last_ids = [int(row) for row in ids]
        return torch.tensor([self.last_ids], dtype=torch.long, device=self.device)

    @torch.no_grad()
    def encode(self, text: str = "", hidden: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        """SDXL conditioning for one prompt, as ``([1,77,2048], [1,1280])``."""
        self.encode_calls += 1
        ids = self.ids_for(text)
        cond_l, _ = self.clip_l(ids, stop_after_penultimate=True)
        cond_g, last_g = self.clip_g(ids)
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
        pooled = self.clip_g.pooled(last_g, ids)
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
            "load_sec": float(self.load_sec),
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
    "build_tokenizer",
    "encoder_pair_in_header",
    "resolve_tokenizer_dir",
    "usable_checkpoint",
]
