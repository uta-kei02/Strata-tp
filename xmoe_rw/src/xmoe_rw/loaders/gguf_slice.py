"""Random-access GGUF slicing: read one expert's bytes, never the whole model.

A GGUF file is header + KV metadata + tensor index + blob.  Parsing only the head
costs a few hundred KB even for a 78 GiB checkpoint, so the anchor engine can ask
"give me ``(layer=17, expert=43)`` of the guest MoE" and pay exactly one ``pread``
of that expert's bytes.

Expert payloads are addressed *analytically*: the tensor index plus the quantised
type table give the byte length of an element block, so the byte range for one
expert is computed instead of scanned.  Naming is resolved through a per-family
pattern table so ``qwen`` packed ``*_exps`` tensors and per-expert ``gpt-oss``
style tensors share one entry point.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 32

# ---------------------------------------------------------------- KV value types
#: GGUF spec type ids: 0 UINT8, 1 INT8, 2 UINT16, 3 INT16, 4 UINT32, 5 INT32,
#: 6 FLOAT32, 7 BOOL, 8 STRING, 9 ARRAY, 10 UINT64, 11 INT64, 12 FLOAT64.
KV_UINT8, KV_INT8, KV_UINT16, KV_INT16, KV_UINT32, KV_INT32 = 0, 1, 2, 3, 4, 5
KV_FLOAT32, KV_BOOL, KV_STRING, KV_ARRAY = 6, 7, 8, 9
KV_UINT64, KV_INT64, KV_FLOAT64 = 10, 11, 12
_KV_SIMPLE = {
    KV_UINT8: "<B",
    KV_INT8: "<b",
    KV_UINT16: "<H",
    KV_INT16: "<h",
    KV_UINT32: "<I",
    KV_INT32: "<i",
    KV_FLOAT32: "<f",
    KV_UINT64: "<Q",
    KV_INT64: "<q",
    KV_FLOAT64: "<d",
}
_KV_SIZE = {KV_UINT8: 1, KV_INT8: 1, KV_UINT16: 2, KV_INT16: 2, KV_UINT32: 4,
            KV_INT32: 4, KV_FLOAT32: 4, KV_BOOL: 1, KV_UINT64: 8, KV_INT64: 8,
            KV_FLOAT64: 8}

# ------------------------------------------------------------- ggml weight types
#: ``ggml type id -> (name, elements per block, bytes per block)``.
#:
#: Ids follow the upstream ``enum ggml_type`` (``ggml/include/ggml.h``) and the
#: block sizes follow the ``static_assert`` size equations in
#: ``ggml/src/ggml-common.h`` (``QK_K = 256``).  Byte ranges for one expert are
#: derived analytically from this table, so an incorrect entry silently
#: mis-estimates payload sizes -- values below were re-confirmed against real
#: tensor-index offset deltas of a large multi-quant checkpoint.
GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}


class GgufError(RuntimeError):
    """Raised when a GGUF stream cannot be parsed or addressed."""


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    dtype: int
    offset: int  # absolute file offset of the payload

    @property
    def n_elements(self) -> int:
        out = 1
        for dim in self.dims:
            out *= int(dim)
        return out

    @property
    def type_name(self) -> str:
        entry = GGML_TYPES.get(self.dtype)
        return entry[0] if entry else f"UNKNOWN_{self.dtype}"

    def bytes_per_element(self) -> float | None:
        entry = GGML_TYPES.get(self.dtype)
        if entry is None:
            return None
        _name, ne, nbytes = entry
        return nbytes / ne

    def payload_bytes(self) -> int | None:
        entry = GGML_TYPES.get(self.dtype)
        if entry is None:
            return None
        _name, ne, nbytes = entry
        total = self.n_elements
        if total % ne:
            return None
        return total // ne * nbytes


@dataclass
class GgufHeader:
    path: str
    version: int
    n_tensors: int
    metadata: dict[str, Any]
    tensors: list[TensorInfo]
    data_start: int
    file_size: int
    index_bytes: int

    def tensor(self, name: str) -> TensorInfo:
        for info in self.tensors:
            if info.name == name:
                return info
        raise GgufError(f"tensor {name!r} not present in {Path(self.path).name}")

    def by_prefix(self, prefix: str) -> list[TensorInfo]:
        return [info for info in self.tensors if info.name.startswith(prefix)]

    def weights_bytes(self) -> tuple[int | None, bool]:
        """Exact payload total when every dtype is known, else a size-based estimate."""
        total = 0
        exact = True
        for info in self.tensors:
            size = info.payload_bytes()
            if size is None:
                exact = False
                continue
            total += size
        if not exact:
            return (max(0, self.file_size - self.data_start), False)
        return (total, True)

    def architecture(self) -> dict[str, Any]:
        arch = str(self.metadata.get("general.architecture") or "unknown")
        keys = [k for k in self.metadata if k.startswith(f"{arch}.")]
        interesting = ("block_count", "length", "embedding_length", "expert_width",
                       "expert_count", "feed_length", "head_count", "layer_count")
        rows = {}
        for key in keys:
            tail = key.split(".", 1)[1]
            if tail in interesting or "expert" in tail or "moe" in tail:
                rows[tail] = self.metadata[key]
        return {"architecture": arch, "name": self.metadata.get("general.name"),
                "params": self.metadata.get("general.parameter_count"), "facts": rows}


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return ((value + alignment - 1) // alignment) * alignment


def _read_string(handle, read) -> str:
    (length,) = struct.unpack("<Q", read(8))
    if length > (1 << 27):
        raise GgufError(f"implausible string length {length}")
    return read(length).decode("utf-8", "replace")


def _read_value(handle, read, vtype: int, depth: int = 0) -> Any:
    if vtype in _KV_SIMPLE:
        fmt = _KV_SIMPLE[vtype]
        return struct.unpack(fmt, read(struct.calcsize(fmt)))[0]
    if vtype == KV_BOOL:
        return read(1)[0] != 0
    if vtype == KV_STRING:
        return _read_string(handle, read)
    if vtype == KV_ARRAY:
        if depth > 2:
            raise GgufError("array nesting too deep")
        (elem_type,) = struct.unpack("<I", read(4))
        (count,) = struct.unpack("<Q", read(8))
        if count > (1 << 24):
            raise GgufError(f"implausible array length {count}")
        return [_read_value(handle, read, elem_type, depth + 1) for _ in range(count)]
    raise GgufError(f"unknown GGUF KV type {vtype}")


def read_header(path: str | Path, *, max_index_bytes: int = 64 * 1024 * 1024) -> GgufHeader:
    """Parse magic / KV metadata / tensor index only -- never the weight blob."""
    source = Path(path)
    file_size = source.stat().st_size
    meta: dict[str, Any] = {}
    infos: list[TensorInfo] = []
    with open(source, "rb") as handle:
        read = lambda n: _must_read(handle, n)  # noqa: E731
        if read(4) != GGUF_MAGIC:
            raise GgufError(f"{source.name} is not a GGUF file")
        (version,) = struct.unpack("<I", read(4))
        if version not in SUPPORTED_VERSIONS:
            raise GgufError(f"unsupported GGUF version {version} in {source.name}")
        (n_tensors,) = struct.unpack("<Q", read(8))
        (n_kv,) = struct.unpack("<Q", read(8))
        for _ in range(n_kv):
            key = _read_string(handle, read)
            (vtype,) = struct.unpack("<I", read(4))
            meta[key] = _read_value(handle, read, vtype)
        for _ in range(n_tensors):
            name = _read_string(handle, read)
            (n_dims,) = struct.unpack("<I", read(4))
            dims = tuple(struct.unpack("<Q", read(8))[0] for _ in range(n_dims))
            (dtype,) = struct.unpack("<I", read(4))
            (offset,) = struct.unpack("<Q", read(8))
            infos.append(TensorInfo(name=name, dims=dims, dtype=dtype, offset=int(offset)))
        header_end = handle.tell()
        if header_end > max_index_bytes:
            raise GgufError(f"GGUF index larger than {max_index_bytes} bytes")
        alignment = int(meta.get("general.alignment") or DEFAULT_ALIGNMENT)
        data_start = _align_up(header_end, alignment)
    # rebuild with absolute offsets (frozen dataclass -> replace)
    fixed = [TensorInfo(i.name, i.dims, i.dtype, data_start + i.offset) for i in infos]
    return GgufHeader(
        path=str(source),
        version=int(version),
        n_tensors=int(n_tensors),
        metadata=meta,
        tensors=fixed,
        data_start=int(data_start),
        file_size=int(file_size),
        index_bytes=int(header_end),
    )


def _must_read(handle, count: int) -> bytes:
    data = handle.read(count)
    if len(data) != count:
        raise GgufError(f"unexpected end of GGUF header (wanted {count}, got {len(data)})")
    return data


# --------------------------------------------------------------------------- #
# naming: (family, layer, expert) <-> tensor name
# --------------------------------------------------------------------------- #:
PATTERN_TABLE: list[dict[str, Any]] = [
    {
        "family": "qwen",
        "packed": re.compile(r"^blk\.(?P<layer>\d+)\.ffn_(?P<proj>gate|up|down)_exps\.weight$"),
        "shared": re.compile(r"^blk\.(?P<layer>\d+)\.ffn_(?P<proj>gate|up|down)\.weight$"),
        "expert": re.compile(r"^blk\.(?P<layer>\d+)\.ffn\.(?P<expert>\d+)\.(?P<proj>gate|up|down)"
                             r"(?:_exps)?\.weight$"),
        "build_packed": lambda layer, proj: f"blk.{layer}.ffn_{proj}_exps.weight",
        "build_shared": lambda layer, proj: f"blk.{layer}.ffn_{proj}.weight",
    },
    {
        "family": "gpt_oss",
        "packed": re.compile(
            r"^(?:model\.)?layers\.(?P<layer>\d+)\.(?:mlp|ffn)\.experts\.(?P<proj>gate_up|down)"
            r"(?:_proj)?\.weight$"
        ),
        "expert": re.compile(
            r"^(?:model\.)?layers\.(?P<layer>\d+)\.(?:mlp|ffn)\.experts\.(?P<expert>\d+)\."
            r"(?P<proj>gate|up|down|gate_up|down)(?:_proj)?\.weight$"
        ),
        "shared": re.compile(r"^(?:model\.)?layers\.(?P<layer>\d+)\.(?:mlp|ffn)\.shared\.(?P<proj>"
                             r"gate|up|down)(?:_proj)?\.weight$"),
        "build_packed": lambda layer, proj: f"model.layers.{layer}.mlp.experts.{proj}_proj.weight",
        "build_shared": lambda layer, proj: f"model.layers.{layer}.mlp.shared.{proj}_proj.weight",
    },
]


@dataclass
class ResolvedTensor:
    info: TensorInfo
    family: str
    layer: int
    expert: int | None
    proj: str
    per_expert_tensor: bool


def classify(info: TensorInfo) -> ResolvedTensor | None:
    """Map one tensor name onto ``(family, layer, expert, proj)`` if it is FFN weight."""
    for entry in PATTERN_TABLE:
        match = entry["expert"].match(info.name)
        if match:
            return ResolvedTensor(
                info=info,
                family=entry["family"],
                layer=int(match.group("layer")),
                expert=int(match.group("expert")),
                proj=str(match.group("proj")),
                per_expert_tensor=True,
            )
        match = entry["packed"].match(info.name)
        if match:
            return ResolvedTensor(
                info=info,
                family=entry["family"],
                layer=int(match.group("layer")),
                expert=None,
                proj=str(match.group("proj")),
                per_expert_tensor=False,
            )
        match = entry["shared"].match(info.name)
        if match:
            return ResolvedTensor(
                info=info,
                family=entry["family"],
                layer=int(match.group("layer")),
                expert=-1,
                proj=str(match.group("proj")),
                per_expert_tensor=False,
            )
    return None


def expert_axis(info: TensorInfo, n_experts: int | None) -> int | None:
    """Which ``dims`` axis enumerates experts in a packed tensor."""
    dims = list(info.dims)
    if len(dims) < 3:
        return None
    candidates = [axis for axis, size in enumerate(dims)
                  if (n_experts is None or size == int(n_experts)) and size > 1]
    if not candidates:
        return None
    # the expert axis is the *slowest* varying axis that matches the expert count
    return max(candidates)


@dataclass
class ByteRange:
    name: str
    offset: int
    length: int
    layer: int
    expert: int | None
    proj: str
    family: str
    shape: tuple[int, ...] = ()
    dtype: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "offset": int(self.offset),
            "length": int(self.length),
            "layer": self.layer,
            "expert": self.expert,
            "proj": self.proj,
            "family": self.family,
            "shape": list(self.shape),
            "dtype": self.dtype,
        }


def slice_ranges(info: TensorInfo, *, axis: int | None = None, expert: int | None = None,
                 n_experts: int | None = None) -> list[tuple[int, int]]:
    """Byte ranges of one expert inside a packed tensor, in flat element order."""
    entry = GGML_TYPES.get(info.dtype)
    if entry is None:
        raise GgufError(f"{info.name}: unknown ggml dtype id {info.dtype}")
    _name, blk_ne, blk_bytes = entry
    if expert is None or expert < 0 or axis is None:
        size = info.payload_bytes()
        if size is None:
            raise GgufError(f"{info.name}: element count is not block aligned")
        return [(info.offset, size)]
    dims = list(info.dims)
    if axis >= len(dims) or dims[axis] <= expert:
        raise GgufError(f"{info.name}: expert {expert} outside axis {axis} size {dims[axis]}")
    outer = 1
    for size in dims[:axis]:
        outer *= size
    inner = 1
    for size in dims[axis + 1:]:
        inner *= size
    if (outer * inner) % blk_ne:
        raise GgufError(f"{info.name}: expert payload is not block aligned")
    chunk_blocks = (outer * inner) // blk_ne
    chunk_bytes = chunk_blocks * blk_bytes
    stride_elems = outer * inner
    stride_blocks = stride_elems // blk_ne
    base_blocks = 0
    for index in range(expert):
        base_blocks += stride_blocks
    if inner == 1:
        return [(info.offset + base_blocks * blk_bytes, chunk_bytes)]
    # expert axis is not the slowest one: the expert data arrives as ``outer`` runs
    run_blocks = inner // blk_ne if inner % blk_ne == 0 else 0
    if run_blocks == 0:
        raise GgufError(f"{info.name}: inner run {inner} smaller than one quant block")
    run_bytes = run_blocks * blk_bytes
    row_stride_blocks = stride_blocks
    return [
        (info.offset + (base_blocks + row * row_stride_blocks) * blk_bytes, run_bytes)
        for row in range(outer)
    ]


class GgufSlicer:
    """Random-access reader for one GGUF checkpoint (header parsed once)."""

    def __init__(self, path: str | Path, *, header: GgufHeader | None = None) -> None:
        self.header = header or read_header(path)
        self.path = Path(self.header.path)
        self._fd: int | None = None
        self._reads = 0
        self._bytes_read = 0
        self.n_experts = self._guess_expert_count()
        self._names_by_layer: dict[tuple[int, str, int | None], TensorInfo] = {}
        for info in self.header.tensors:
            resolved = classify(info)
            if resolved is None:
                continue
            self._names_by_layer[(resolved.layer, resolved.proj, resolved.expert)] = info
            if resolved.expert is None:
                self._names_by_layer[(resolved.layer, resolved.proj, "packed")] = info

    # ------------------------------------------------------------------ helpers
    def _guess_expert_count(self) -> int | None:
        for key, value in self.header.metadata.items():
            tail = key.split(".")[-1]
            if tail in ("expert_count", "experts", "n_experts", "moe.expert_count"):
                try:
                    return int(value)
                except (TypeError, ValueError):
                    continue
        for info in self.header.tensors:
            resolved = classify(info)
            if resolved and not resolved.per_expert_tensor:
                axis = expert_axis(info, None)
                if axis is not None:
                    return int(info.dims[axis])
        return None

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "GgufSlicer":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # -------------------------------------------------------------------- lookup
    def ffn_tensors(self, layer: int, expert_id: int | None = None,
                    projs: Sequence[str] = ("gate", "up", "down")) -> list[TensorInfo]:
        out: list[TensorInfo] = []
        for proj in projs:
            if expert_id is not None:
                info = self._names_by_layer.get((layer, proj, expert_id))
                if info is not None:
                    out.append(info)
                    continue
                info = self._names_by_layer.get((layer, proj, "packed"))
            else:
                info = self._names_by_layer.get((layer, proj, "packed"))
            if info is not None:
                out.append(info)
        return out

    def expert_byte_ranges(self, layer: int, expert_id: int = 0,
                           projs: Sequence[str] = ("gate", "up", "down")) -> list[ByteRange]:
        ranges: list[ByteRange] = []
        for info in self.ffn_tensors(layer, expert_id, projs):
            resolved = classify(info)
            assert resolved is not None
            if resolved.per_expert_tensor:
                sub = slice_ranges(info)
                axis, expert = None, None
            else:
                axis = expert_axis(info, self.n_experts)
                expert = None if expert_id < 0 else expert_id
                sub = slice_ranges(info, axis=axis, expert=expert, n_experts=self.n_experts)
            for offset, length in sub:
                ranges.append(
                    ByteRange(
                        name=info.name,
                        offset=int(offset),
                        length=int(length),
                        layer=int(layer),
                        expert=None if expert_id is None else int(expert_id),
                        proj=resolved.proj,
                        family=resolved.family,
                        shape=tuple(info.dims),
                        dtype=info.type_name,
                    )
                )
        return ranges

    def expert_plan(self, layer: int, expert_id: int = 0,
                    projs: Sequence[str] = ("gate", "up", "down")) -> dict[str, Any]:
        ranges = self.expert_byte_ranges(layer, expert_id, projs)
        total = sum(item.length for item in ranges)
        return {
            "path": self.path.name,
            "layer": int(layer),
            "expert_id": int(expert_id),
            "family": ranges[0].family if ranges else "unknown",
            "n_ranges": len(ranges),
            "bytes": int(total),
            "MiB": round(total / (1024 * 1024), 4),
            "ranges": [item.as_dict() for item in ranges],
        }

    # --------------------------------------------------------------------- reads
    def _fileno(self) -> int:
        if self._fd is None:
            self._fd = os.open(self.path, os.O_RDONLY)
        return self._fd

    def read_range(self, item: ByteRange | Mapping[str, Any]) -> bytes:
        offset = int(item["offset"] if not isinstance(item, ByteRange) else item.offset)
        length = int(item["length"] if not isinstance(item, ByteRange) else item.length)
        handle = self._fileno()
        chunks = bytearray()
        cursor = offset
        while len(chunks) < length:
            piece = os.pread(handle, length - len(chunks), cursor)
            if not piece:
                raise GgufError(f"short pread at {cursor} of {self.path.name}")
            chunks.extend(piece)
            cursor += len(piece)
        self._reads += 1
        self._bytes_read += len(chunks)
        return bytes(chunks)

    def read_expert(self, layer: int, expert_id: int = 0,
                    projs: Sequence[str] = ("gate", "up", "down")) -> dict[str, bytes]:
        """Pull just this expert's FFN bytes off the SSD."""
        out: dict[str, bytes] = {}
        for item in self.expert_byte_ranges(layer, expert_id, projs):
            out[f"{item.proj}@{item.offset}+{item.length}"] = self.read_range(item)
        return out

    # ------------------------------------------------------------------- reports
    def stats(self) -> dict[str, Any]:
        weights, exact = self.header.weights_bytes()
        families: dict[str, int] = {}
        for info in self.header.tensors:
            resolved = classify(info)
            if resolved:
                families[resolved.family] = families.get(resolved.family, 0) + 1
        return {
            "path": self.path.name,
            "version": self.header.version,
            "n_tensors": self.header.n_tensors,
            "index_bytes": self.header.index_bytes,
            "data_start": self.header.data_start,
            "file_size": self.header.file_size,
            "weights_bytes": weights,
            "weights_exact": exact,
            "n_experts": self.n_experts,
            "ffn_families": families,
            "reads": self._reads,
            "bytes_read": self._bytes_read,
            "architecture": self.header.architecture(),
        }


def resolve_shards(path: str | Path) -> list[Path]:
    """Resolve ``*-00001-of-00005.*`` style GGUF shards next to ``path``."""
    source = Path(path)
    match = re.search(r"(\d{5})-of-(\d{5})", source.name)
    if not match:
        return [source]
    stem = source.name[: match.start()]
    tail = source.name[match.end():]
    total = int(match.group(2))
    out: list[Path] = []
    for index in range(1, total + 1):
        candidate = source.with_name(f"{stem}{index:05d}-of-{total:05d}{tail}")
        if candidate.exists():
            out.append(candidate)
    return out or [source]


# --------------------------------------------------------------------------- #
# minimal writer (tooling + tests): build a small-but-spec-valid GGUF
# --------------------------------------------------------------------------- #:
def _kv_encode(value: Any) -> tuple[int, bytes]:
    """Encode one Python value as a GGUF KV value pair."""
    if isinstance(value, bool):
        return KV_BOOL, struct.pack("<B", 1 if value else 0)
    if isinstance(value, int):
        if -(2 ** 31) <= value < 2 ** 31:
            return KV_INT32, struct.pack("<i", value)
        return KV_INT64, struct.pack("<q", value)
    if isinstance(value, float):
        return KV_FLOAT32, struct.pack("<f", value)
    if isinstance(value, str):
        blob = value.encode("utf-8")
        return KV_STRING, struct.pack("<Q", len(blob)) + blob
    if isinstance(value, (list, tuple)):
        if not value:
            elem_type, payload = KV_UINT8, b""
        else:
            parts = [_kv_encode(item) for item in value]
            elem_type = parts[0][0]
            if any(item_type != elem_type for item_type, _ in parts[1:]):
                raise GgufError("GGUF arrays must be homogeneous")
            payload = b"".join(chunk for _, chunk in parts)
        return (
            KV_ARRAY,
            struct.pack("<I", elem_type) + struct.pack("<Q", len(value)) + payload,
        )
    raise GgufError(f"cannot encode GGUF KV value of type {type(value).__name__}")


def write_gguf(
    path: str | Path,
    metadata: Mapping[str, Any],
    tensors: Sequence[tuple[str, Sequence[int], int, bytes]],
    *,
    version: int = 3,
    alignment: int = DEFAULT_ALIGNMENT,
) -> Path:
    """Write a minimal GGUF v2/v3 file: KV metadata, tensor index, aligned blob.

    ``tensors`` items are ``(name, dims, ggml_type_id, payload)``; every payload
    must already hold exactly the bytes its quantised type implies, so a wrong
    size is rejected instead of silently producing an unaddressable index.
    """
    if version not in SUPPORTED_VERSIONS:
        raise GgufError(f"unsupported GGUF version {version}")
    target = Path(path)
    meta_items = list((metadata or {}).items())
    index = bytearray()
    blob = bytearray()
    cursor = 0
    for name, dims, dtype, payload in tensors:
        entry = GGML_TYPES.get(int(dtype))
        if entry is None:
            raise GgufError(f"unknown ggml dtype id {dtype} for {name!r}")
        _type_name, blk_ne, blk_bytes = entry
        n_elems = 1
        for dim in dims:
            n_elems *= int(dim)
        if n_elems % blk_ne:
            raise GgufError(f"{name}: {n_elems} elements is not block aligned")
        want = n_elems // blk_ne * blk_bytes
        if want != len(payload):
            raise GgufError(f"{name}: payload is {len(payload)} B, expected {want} B")
        encoded = name.encode("utf-8")
        index += struct.pack("<Q", len(encoded)) + encoded
        index += struct.pack("<I", len(dims))
        for dim in dims:
            index += struct.pack("<Q", int(dim))
        index += struct.pack("<I", int(dtype))
        index += struct.pack("<Q", cursor)
        blob.extend(payload)
        cursor += len(payload)
        pad = (-cursor) % alignment
        blob.extend(b"\x00" * pad)
        cursor += pad

    head = bytearray()
    head += GGUF_MAGIC + struct.pack("<I", int(version))
    head += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(meta_items))
    for key, value in meta_items:
        encoded_key = key.encode("utf-8")
        head += struct.pack("<Q", len(encoded_key)) + encoded_key
        vtype, payload = _kv_encode(value)
        head += struct.pack("<I", vtype) + payload
    head += bytes(index)
    data_start = _align_up(len(head), alignment)
    pre = b"\x00" * (data_start - len(head))
    with open(target, "wb") as handle:
        handle.write(bytes(head) + pre + bytes(blob))
    return target


__all__ = [
    "ByteRange",
    "GGML_TYPES",
    "GgufError",
    "GgufHeader",
    "GgufSlicer",
    "PATTERN_TABLE",
    "ResolvedTensor",
    "TensorInfo",
    "classify",
    "expert_axis",
    "read_header",
    "resolve_shards",
    "slice_ranges",
    "write_gguf",
]
