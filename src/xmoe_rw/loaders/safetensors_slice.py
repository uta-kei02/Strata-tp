"""Random-access safetensors slicing.

Only the 8-byte length prefix plus the JSON header (the tensor index) is read up
front, so a 78 GB HuggingFace checkpoint costs a few hundred kilobytes to open.
``read_range`` then ``pread``s exactly the bytes of one FFN / one expert, which is
what the JFL -> J3 -> J2 promotion path needs.

Naming patterns are covered for HF Dense (``model.layers.N.mlp.*_proj``), Qwen MoE
(``...mlp.experts.E.*_proj`` / ``shared_expert``), packed MoE such as gpt-oss
(``...mlp.experts.gate_up_proj`` with an expert axis) and NeMo-style
``...ffn.w/w1/w2``, so the same reader drives every cross-model guest.
"""

from __future__ import annotations

import json
import os
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

HEADER_LENGTH_BYTES = 8
DEFAULT_MAX_HEADER_BYTES = 64 * 1024 * 1024
GIB = 1024**3

DTYPE_BYTES: dict[str, int] = {
    "F64": 8,
    "F32": 4,
    "BF16": 2,
    "F16": 2,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "F16_E4M3": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U64": 8,
    "U32": 4,
    "U16": 2,
    "U8": 1,
    "BOOL": 1,
}


class SafetensorsError(RuntimeError):
    """Raised for a malformed / unreadable safetensors index."""


@dataclass(frozen=True)
class TensorEntry:
    """One row of the safetensors tensor index."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    begin: int
    end: int

    @property
    def offset(self) -> int:
        return self.begin

    @property
    def length(self) -> int:
        return self.end - self.begin

    @property
    def item_bytes(self) -> int | None:
        return DTYPE_BYTES.get(self.dtype)

    @property
    def n_elements(self) -> int:
        total = 1
        for dim in self.shape:
            total *= int(dim)
        return total

    def payload_bytes(self) -> int | None:
        """Declared byte count; ``None`` when the dtype is unknown to us."""
        item = self.item_bytes
        if item is None:
            return None
        return item * self.n_elements

    def is_ffn(self) -> bool:
        return classify(self) is not None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "offset": self.begin,
            "length": self.length,
            "gib": round(self.length / GIB, 6),
        }


@dataclass
class StHeader:
    """Parsed safetensors index (never the payload itself)."""

    path: str
    file_size: int
    data_begin: int
    metadata: dict[str, Any]
    tensors: list[TensorEntry] = field(default_factory=list)

    def by_name(self) -> dict[str, TensorEntry]:
        return {entry.name: entry for entry in self.tensors}

    @property
    def n_tensors(self) -> int:
        return len(self.tensors)

    def dtype_summary(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for entry in self.tensors:
            row = out.setdefault(entry.dtype, {"count": 0, "bytes": 0})
            row["count"] += 1
            row["bytes"] += entry.length
        return out

    def total_payload_bytes(self) -> int:
        return sum(entry.length for entry in self.tensors)

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": Path(self.path).name,
            "file_size_bytes": self.file_size,
            "file_size_gib": round(self.file_size / GIB, 6),
            "data_begin": self.data_begin,
            "n_tensors": self.n_tensors,
            "payload_bytes": self.total_payload_bytes(),
            "payload_gib": round(self.total_payload_bytes() / GIB, 6),
            "dtypes": self.dtype_summary(),
            "metadata_keys": sorted(str(key) for key in self.metadata),
        }


def read_safetensors_header(
    path: str | Path,
    *,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
) -> StHeader:
    """Read magic-length + JSON index only; the weight blob stays on the SSD."""
    source = Path(path)
    file_size = source.stat().st_size
    with open(source, "rb") as handle:
        raw_len = handle.read(HEADER_LENGTH_BYTES)
        if len(raw_len) < HEADER_LENGTH_BYTES:
            raise SafetensorsError(f"{source.name}: too small for a safetensors header")
        header_len = int(struct.unpack("<Q", raw_len)[0])
        if header_len == 0:
            raise SafetensorsError(f"{source.name}: zero-length safetensors header")
        if header_len > max_header_bytes:
            raise SafetensorsError(
                f"{source.name}: header of {header_len} B exceeds cap {max_header_bytes} B"
            )
        if HEADER_LENGTH_BYTES + header_len > file_size:
            raise SafetensorsError(f"{source.name}: header runs past end of file")
        blob = handle.read(header_len)

    try:
        # The trailing pad byte(s) are allowed to be NUL, so trim before parsing.
        index = json.loads(blob.rstrip(b"\x00").decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:  # pragma: no cover
        raise SafetensorsError(f"{source.name}: header is not valid JSON: {exc}") from exc
    if not isinstance(index, dict):
        raise SafetensorsError(f"{source.name}: header JSON must be an object")

    metadata = index.get("__metadata__") or {}
    if not isinstance(metadata, dict):
        metadata = {"raw": str(metadata)}

    data_begin = HEADER_LENGTH_BYTES + header_len
    # The data section starts on the next 8-byte aligned address after the header.
    if data_begin % 8:
        data_begin += 8 - (data_begin % 8)

    entries: list[TensorEntry] = []
    for name, spec in index.items():
        if name == "__metadata__":
            continue
        if not isinstance(spec, dict):
            raise SafetensorsError(f"{source.name}: tensor {name!r} is not an object")
        offsets = spec.get("data_offsets") or [0, 0]
        begin, end = int(offsets[0]), int(offsets[1])
        if end < begin:
            raise SafetensorsError(f"{source.name}: tensor {name!r} has reversed offsets")
        if data_begin + end > file_size:
            raise SafetensorsError(
                f"{source.name}: tensor {name!r} range "
                f"[{data_begin + begin}, {data_begin + end}) exceeds file size {file_size}"
            )
        entries.append(
            TensorEntry(
                name=str(name),
                dtype=str(spec.get("dtype", "")),
                shape=tuple(int(dim) for dim in spec.get("shape", ())),
                begin=data_begin + begin,
                end=data_begin + end,
            )
        )
    entries.sort(key=lambda item: (item.begin, item.name))
    return StHeader(
        path=str(source),
        file_size=file_size,
        data_begin=data_begin,
        metadata=dict(metadata),
        tensors=entries,
    )


# --------------------------------------------------------------------------- #
# FFN / expert naming
# --------------------------------------------------------------------------- #
_PROJ_ALIASES = {
    "gate_proj": "gate",
    "up_proj": "up",
    "down_proj": "down",
    "gate": "gate",
    "up": "up",
    "down": "down",
    "w": "gate",
    "w1": "up",
    "w2": "down",
    "gate_up_proj": "gate_up",
    "gate_up": "gate_up",
    "c_fc": "gate",
    "c_proj": "down",
}

#: ``(family, regexes)`` -- expert-shaped names are tried before dense ones.
PATTERN_TABLE: list[dict[str, Any]] = [
    {
        "family": "qwen",
        "packed": False,
        "expert": re.compile(
            r"^(?:.*\.)?model\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\."
            r"(?P<proj>gate_proj|up_proj|down_proj)\.weight$"
        ),
        "dense": None,
    },
    {
        "family": "gpt_oss",
        "packed": True,
        "expert": re.compile(
            r"^(?:.*\.)?model\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<expert>\d+)\."
            r"(?P<proj>gate_up_proj|down_proj|gate_proj|up_proj)\.weight$"
        ),
        "dense": re.compile(
            r"^(?:.*\.)?model\.layers\.(?P<layer>\d+)\.mlp\.experts\."
            r"(?P<proj>gate_up_proj|down_proj)$"
        ),
    },
    {
        "family": "dense",
        "packed": False,
        "expert": None,
        "dense": re.compile(
            r"^(?:.*\.)?(?:model|transformer|decoder)\.layers\.(?P<layer>\d+)\."
            r"(?:mlp|ffn|feed_forward)\.(?P<proj>gate_proj|up_proj|down_proj|w|w1|w2|c_fc|c_proj)"
            r"(?:\.weight|\.weight\.\d+)?$"
        ),
    },
]


@dataclass(frozen=True)
class ResolvedTensor:
    entry: TensorEntry
    family: str
    layer: int
    expert: int | None
    proj: str
    packed: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.entry.name,
            "family": self.family,
            "layer": self.layer,
            "expert": self.expert,
            "proj": self.proj,
            "packed": self.packed,
            "dtype": self.entry.dtype,
            "shape": list(self.entry.shape),
            "offset": self.entry.offset,
            "length": self.entry.length,
        }


def classify(entry: TensorEntry) -> ResolvedTensor | None:
    """Map a tensor name onto ``(family, layer, expert, proj)`` if it is FFN weight."""
    for recipe in PATTERN_TABLE:
        for key in ("expert", "dense"):
            pattern = recipe[key]
            if pattern is None:
                continue
            match = pattern.match(entry.name)
            if match is None:
                continue
            groups = match.groupdict()
            proj = _PROJ_ALIASES.get(groups.get("proj", ""), groups.get("proj", ""))
            expert_raw = groups.get("expert")
            if expert_raw is not None:
                return ResolvedTensor(
                    entry=entry,
                    family=recipe["family"],
                    layer=int(groups["layer"]),
                    expert=int(expert_raw),
                    proj=proj,
                    packed=False,
                )
            if recipe["packed"]:
                # ``experts.gate_up_proj`` packs every expert into one tensor; a
                # row-aligned axis is what makes per-expert pread possible.
                return ResolvedTensor(
                    entry=entry,
                    family=recipe["family"],
                    layer=int(groups["layer"]),
                    expert=None,
                    proj=proj,
                    packed=bool(len(entry.shape) >= 3),
                )
            return ResolvedTensor(
                entry=entry,
                family=recipe["family"],
                layer=int(groups["layer"]),
                expert=None,
                proj=proj,
                packed=False,
            )
    return None


def expert_axis(entry: TensorEntry, n_experts: int | None = None) -> int | None:
    """Which axis of a packed tensor enumerates experts (row-major order)."""
    dims = list(entry.shape)
    if len(dims) < 3:
        return None
    candidates = [
        axis
        for axis, size in enumerate(dims)
        if (n_experts is None or size == int(n_experts)) and size > 1
    ]
    if not candidates:
        return None
    return candidates[0]


@dataclass(frozen=True)
class ByteRange:
    """One contiguous byte range to fetch for an expert."""

    name: str
    offset: int
    length: int
    layer: int
    expert: int | None
    proj: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "offset": self.offset,
            "length": self.length,
            "layer": self.layer,
            "expert": self.expert,
            "proj": self.proj,
        }


def slice_ranges(
    entry: TensorEntry,
    *,
    axis: int | None = None,
    expert: int | None = None,
    n_experts: int | None = None,
) -> list[tuple[int, int]]:
    """Byte ranges of one expert slice inside a packed tensor, row-major."""
    if expert is None or axis is None:
        return [(entry.offset, entry.length)]
    dims = [int(dim) for dim in entry.shape]
    if axis >= len(dims):
        raise SafetensorsError(f"{entry.name}: axis {axis} out of range for {dims}")
    if not (0 <= int(expert) < dims[axis]):
        raise SafetensorsError(
            f"{entry.name}: expert {expert} outside axis {axis} of size {dims[axis]}"
        )
    n_experts_on_axis = dims[axis]
    if entry.length % n_experts_on_axis:
        raise SafetensorsError(
            f"{entry.name}: length {entry.length} B is not divisible by the expert axis "
            f"size {n_experts_on_axis}; packed slicing needs a row-aligned dtype"
        )
    per_expert = entry.length // n_experts_on_axis
    outer = 1
    for dim in dims[:axis]:
        outer *= dim
    blocks: list[tuple[int, int]] = []
    if outer <= 1:
        blocks.append((entry.offset + int(expert) * per_expert, per_expert))
        return blocks
    for outer_index in range(outer):
        base = entry.offset + outer_index * n_experts_on_axis * per_expert
        blocks.append((base + int(expert) * per_expert, per_expert))
    return blocks


class SafetensorsSlicer:
    """Random-access reader over one safetensors checkpoint."""

    def __init__(self, path: str | Path, *, header: StHeader | None = None) -> None:
        self.header = header or read_safetensors_header(path)
        self.path = Path(self.header.path)
        self._index = self.header.by_name()
        self._fd: int | None = None
        self._stats = {"header_reads": 1, "range_reads": 0, "range_bytes": 0}

    # ------------------------------------------------------------------ lookup
    def __contains__(self, name: str) -> bool:
        return name in self._index

    def tensor(self, name: str) -> TensorEntry:
        try:
            return self._index[name]
        except KeyError:
            raise SafetensorsError(f"{self.path.name}: no tensor {name!r}") from None

    def names(self, prefix: str = "", *, ffn_only: bool = False) -> list[str]:
        out: list[str] = []
        for entry in self.header.tensors:
            if prefix and not entry.name.startswith(prefix):
                continue
            if ffn_only and classify(entry) is None:
                continue
            out.append(entry.name)
        return sorted(out)

    def ffn_tensors(self, layer: int, projs: Sequence[str] = ("gate", "up", "down")) -> list[ResolvedTensor]:
        """All FFN tensors belonging to ``layer`` (dense or per-expert)."""
        wanted = {_PROJ_ALIASES.get(str(p), str(p)) for p in projs}
        out: list[ResolvedTensor] = []
        for entry in self.header.tensors:
            resolved = classify(entry)
            if resolved is None or resolved.layer != int(layer):
                continue
            if resolved.proj in wanted:
                out.append(resolved)
        out.sort(key=lambda item: (item.expert if item.expert is not None else -1, item.proj))
        return out

    def n_experts(self, layer: int) -> int:
        """Expert count for ``layer``: enumerated ids, or a packed axis size."""
        enumerated = {
            resolved.expert
            for resolved in self.ffn_tensors(layer)
            if resolved.expert is not None
        }
        if enumerated:
            return len(enumerated)
        for resolved in self.ffn_tensors(layer):
            axis = expert_axis(resolved.entry)
            if axis is not None:
                return int(resolved.entry.shape[axis])
        return 0

    def ffn_byte_ranges(
        self,
        layer: int,
        expert_id: int = 0,
        projs: Sequence[str] = ("gate", "up", "down"),
    ) -> list[ByteRange]:
        ranges: list[ByteRange] = []
        for resolved in self.ffn_tensors(layer, projs):
            if resolved.expert is not None:
                if int(resolved.expert) != int(expert_id):
                    continue
                ranges.append(
                    ByteRange(
                        name=resolved.entry.name,
                        offset=resolved.entry.offset,
                        length=resolved.entry.length,
                        layer=resolved.layer,
                        expert=resolved.expert,
                        proj=resolved.proj,
                    )
                )
                continue
            axis = expert_axis(resolved.entry, None)
            if axis is None:
                ranges.append(
                    ByteRange(
                        name=resolved.entry.name,
                        offset=resolved.entry.offset,
                        length=resolved.entry.length,
                        layer=resolved.layer,
                        expert=None,
                        proj=resolved.proj,
                    )
                )
                continue
            for offset, length in slice_ranges(resolved.entry, axis=axis, expert=expert_id):
                ranges.append(
                    ByteRange(
                        name=resolved.entry.name,
                        offset=offset,
                        length=length,
                        layer=resolved.layer,
                        expert=int(expert_id),
                        proj=resolved.proj,
                    )
                )
        return ranges

    def ffn_plan(
        self,
        layer: int,
        expert_id: int = 0,
        projs: Sequence[str] = ("gate", "up", "down"),
    ) -> dict[str, Any]:
        ranges = self.ffn_byte_ranges(layer, expert_id, projs)
        total = sum(item.length for item in ranges)
        return {
            "path": self.path.name,
            "layer": int(layer),
            "expert_id": int(expert_id),
            "n_tensors": len(ranges),
            "bytes": total,
            "kib": round(total / 1024, 3),
            "contiguous": len(ranges) == 1 and ranges[0].length == total,
            "ranges": [item.as_dict() for item in ranges],
        }

    # ------------------------------------------------------------------- reads
    def _fileno(self) -> int:
        if self._fd is None:
            self._fd = os.open(self.path, os.O_RDONLY)
        return self._fd

    def read_range(self, offset: int, length: int) -> bytes:
        handle = self._fileno()
        chunks = bytearray()
        cursor = int(offset)
        remaining = int(length)
        while remaining > 0:
            piece = os.pread(handle, min(remaining, 1 << 22), cursor)
            if not piece:
                break
            chunks.extend(piece)
            cursor += len(piece)
            remaining -= len(piece)
        self._stats["range_reads"] += 1
        self._stats["range_bytes"] += len(chunks)
        if remaining:
            raise SafetensorsError(
                f"{self.path.name}: short read at {offset}+{length} (got {len(chunks)})"
            )
        return bytes(chunks)

    def read_tensor(self, name: str) -> bytes:
        entry = self.tensor(name)
        return self.read_range(entry.offset, entry.length)

    def read_ffn(
        self,
        layer: int,
        expert_id: int = 0,
        projs: Sequence[str] = ("gate", "up", "down"),
    ) -> dict[str, bytes]:
        """Pull just this layer/expert's FFN bytes off the SSD."""
        out: dict[str, bytes] = {}
        for item in self.ffn_byte_ranges(layer, expert_id, projs):
            out[f"{item.proj}@{item.offset}+{item.length}"] = self.read_range(
                item.offset, item.length
            )
        return out

    def close(self) -> None:
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> "SafetensorsSlicer":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    # ------------------------------------------------------------------- stats
    def stats(self) -> dict[str, Any]:
        families: dict[str, int] = {}
        for entry in self.header.tensors:
            resolved = classify(entry)
            if resolved:
                families[resolved.family] = families.get(resolved.family, 0) + 1
        return {
            **self.header.as_dict(),
            "ffn_families": families,
            "io": dict(self._stats),
        }


def write_safetensors(
    path: str | Path,
    rows: Mapping[str, tuple[str, Sequence[int], bytes]],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Minimal writer (used by tooling + tests); ``rows`` = name -> (dtype, shape, bytes).

    Byte payloads must already be in the declared dtype / element order, and each
    tensor is padded to 8 bytes so the result is a spec-valid safetensors file.
    """
    target = Path(path)
    index: dict[str, Any] = {}
    blob = bytearray()
    cursor = 0
    for name in sorted(rows):
        dtype, shape, data = rows[name]
        item = DTYPE_BYTES.get(str(dtype))
        if item is None:
            raise SafetensorsError(f"unknown dtype {dtype!r} for tensor {name!r}")
        n_elems = 1
        for dim in shape:
            n_elems *= int(dim)
        if n_elems * item != len(data):
            raise SafetensorsError(
                f"{name}: payload is {len(data)} B, expected {n_elems * item} B "
                f"for {dtype} {list(shape)}"
            )
        index[name] = {
            "dtype": str(dtype),
            "shape": [int(dim) for dim in shape],
            "data_offsets": [cursor, cursor + len(data)],
        }
        blob.extend(data)
        cursor += len(data)
        while cursor % 8:
            blob.append(0)
            cursor += 1
    if metadata:
        index["__metadata__"] = dict(metadata)
    encoded = json.dumps(index, separators=(",", ":")).encode("utf-8")
    while (HEADER_LENGTH_BYTES + len(encoded)) % 8:
        encoded += b" "
    with open(target, "wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        handle.write(bytes(blob))
    return target


__all__ = [
    "ByteRange",
    "DTYPE_BYTES",
    "PATTERN_TABLE",
    "ResolvedTensor",
    "SafetensorsError",
    "SafetensorsSlicer",
    "StHeader",
    "TensorEntry",
    "classify",
    "expert_axis",
    "read_safetensors_header",
    "slice_ranges",
    "write_safetensors",
]
