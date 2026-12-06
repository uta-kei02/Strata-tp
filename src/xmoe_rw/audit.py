"""Read-only index forensics for the SSD warehouse (JFL).

Two questions have to be answered before a file is allowed into a random-access
slot, and neither of them may load the model:

1. **Is the index trustworthy?**  A slot read is a bare ``pread`` at an offset
   taken from the header, so a single wrong ``data_offsets`` row turns into
   garbage weights that only show up as a NaN several seconds into a draw.  The
   audit therefore re-derives the byte map itself -- duplicate JSON keys, raw
   (unsorted) offset order, overlapping ranges, out-of-range tails, declared
   dtype length versus the range length, holes and trailing bytes -- and only
   then compares with the strict reader.
2. **Is the part we want actually there?**  For an SDXL-family core that means
   the reference shape of Experiment #1: 1680 UNet + 248 VAE tensors, with the
   587 CLIP-L / OpenCLIP-bigG tensors present in the file but *never* part of
   the core.  For a GGUF it means the architecture facts (``embedding_length``,
   ``block_count``, ``expert_count``) that a cross-model slot needs before it
   can map a firing onto a byte range.

Nothing here touches a GPU and nothing loads a payload: the only payload walk is
the explicit, opt-in finite scan, which delegates to the streaming verifier that
serves one tensor at a time from the mmap.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
import os
from typing import Any, Callable, Iterable, Mapping, Sequence

from .loaders.gguf_slice import (
    DEFAULT_ALIGNMENT,
    GGML_TYPES,
    GgufError,
    GgufHeader,
    classify as classify_gguf_tensor,
    expert_axis as gguf_expert_axis,
    read_header as read_gguf_header,
)
from .loaders.safetensors_slice import (
    DTYPE_BYTES,
    GIB,
    SafetensorsError,
    StHeader,
    TensorEntry,
    read_safetensors_header,
)
from .loaders.sdxl_core import COMPONENTS, TEXT_ENCODER_COMPONENTS, classify_component
from .l4_policy import (
    PATH_KNOB_ENV,
    refs_from_gguf_header,
    refs_from_safetensors_header,
)

MIB = 1024**2
HEADER_LENGTH_BYTES = 8
DEFAULT_MAX_HEADER_BYTES = 64 * 1024 * 1024

#: The Experiment #1 layout (measured on the real Illustrious checkpoint):
#: 1680 UNet + 248 VAE tensors, 587 CLIP tensors present but excluded.
REFERENCE_SDXL_CORE = {"unet": 1680, "vae": 248, "clip": 587}

#: GGUF metadata tails worth reporting for a cross-model slot.
FACT_KEYS = (
    "embedding_length",
    "block_count",
    "layer_count",
    "expert_count",
    "expert_length",
    "expert_width",
    "feed_length",
    "head_count",
    "head_length",
    "length",
)


def _env_knob() -> str:
    """The report-side knob name that stands in for a real file path."""
    return str(os.environ.get(PATH_KNOB_ENV, "") or "")


def _gib(value: int | float) -> float:
    return round(float(value) / GIB, 6)


def _name_only(path: str | Path) -> str:
    """Report a basename -- a host absolute path must never reach the report."""
    return Path(str(path)).name


def _rows_from_pairs(pairs: Sequence[tuple[str, Any]]) -> list[tuple[str, Any]]:
    """Top-level index rows (``__metadata__`` removed), in document order."""
    return [row for row in pairs if row[0] != "__metadata__"]


def _load_index(text: str) -> tuple[dict[str, Any], list[tuple[str, Any]], list[str]]:
    """Parse the index keeping *raw* order and every duplicate key.

    ``json.loads`` alone loses both: a repeated key is silently overwritten and
    the object hook is called bottom-up, so the *last* hook call is the
    outermost object -- that is the one whose pair order we need.
    """
    captured: dict[str, Any] = {}
    duplicates: list[str] = []

    def hook(items: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        local: list[str] = []
        for key, value in items:
            if key in out:
                local.append(str(key))
            out[key] = value
        if len(items) > 1:
            captured["pairs"] = list(items)
            captured["duplicates"] = local
        return out

    index = json.loads(text, object_pairs_hook=hook)
    duplicates = list(captured.get("duplicates") or [])
    return index, list(captured.get("pairs") or []), duplicates


def _byte_map(rows: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    """Re-derive the byte map from the raw index; collect every structural defect."""
    problems: list[str] = []
    entries: list[TensorEntry] = []
    unknown_dtypes: dict[str, int] = {}
    length_mismatch: list[dict[str, Any]] = []
    out_of_range: list[dict[str, Any]] = []
    negatives = 0

    for name, spec in rows:
        if not isinstance(spec, dict):
            problems.append(f"tensor {name!r} is not a JSON object")
            continue
        offsets = spec.get("data_offsets")
        if not isinstance(offsets, (list, tuple)) or len(offsets) != 2:
            problems.append(f"tensor {name!r} has no usable data_offsets")
            continue
        try:
            begin, end = int(offsets[0]), int(offsets[1])
        except (TypeError, ValueError):
            problems.append(f"tensor {name!r} has non-integer data_offsets")
            continue
        dtype = str(spec.get("dtype", ""))
        shape = [int(dim) for dim in (spec.get("shape") or [])]
        if begin < 0 or end < 0:
            negatives += 1
            continue
        if end < begin:
            problems.append(f"tensor {name!r} has reversed offsets {begin} > {end}")
            continue
        entry = TensorEntry(
            name=str(name), dtype=dtype, shape=tuple(shape), begin=begin, end=end
        )
        declared = entry.payload_bytes()
        if declared is None:
            unknown_dtypes[dtype] = unknown_dtypes.get(dtype, 0) + 1
        elif declared != entry.length:
            length_mismatch.append(
                {
                    "name": str(name),
                    "dtype": dtype,
                    "shape": shape,
                    "declared_bytes": declared,
                    "range_bytes": entry.length,
                }
            )
        entries.append(entry)

    # raw (document) order: a writer that emits an unsorted table makes a
    # "read the tail then seek back" plan silently quadratic
    unsorted_at = -1
    previous = -1
    for position, entry in enumerate(entries):
        if entry.begin < previous:
            unsorted_at = position
            break
        previous = entry.begin
    offset_order_sorted = unsorted_at < 0

    ordered = sorted(entries, key=lambda item: (item.begin, item.name))
    overlaps: list[dict[str, Any]] = []
    for left, right in zip(ordered, ordered[1:]):
        if right.begin < left.end:
            overlaps.append(
                {
                    "a": left.name,
                    "a_range": [left.begin, left.end],
                    "b": right.name,
                    "b_range": [right.begin, right.end],
                }
            )
    if overlaps:
        problems.append(f"{len(overlaps)} overlapping tensor range(s)")
    if length_mismatch:
        problems.append(
            f"{len(length_mismatch)} tensor(s) whose dtype x shape byte count does not "
            "match their range"
        )
    if negatives:
        problems.append(f"{negatives} tensor(s) with a negative offset")
    return {
        "problems": problems,
        "entries": entries,
        "ordered": ordered,
        "unknown_dtypes": unknown_dtypes,
        "length_mismatch": length_mismatch[:8],
        "out_of_range": out_of_range[:8],
        "offset_order_sorted": offset_order_sorted,
        "first_unsorted_index": unsorted_at,
        "overlaps": overlaps[:8],
    }


def _component_summary(header: StHeader) -> dict[str, dict[str, Any]]:
    """Per-component tensor / byte counts, straight from the index."""
    out: dict[str, dict[str, Any]] = {
        name: {"tensors": 0, "bytes": 0, "params": 0} for name in COMPONENTS
    }
    for entry in header.tensors:
        bucket = out[classify_component(entry.name)]
        bucket["tensors"] += 1
        bucket["bytes"] += entry.length
        bucket["params"] += entry.n_elements
    for row in out.values():
        row["gib"] = _gib(row["bytes"])
    return out


def stream_finite_scan(
    path: str | Path,
    *,
    header: StHeader | None = None,
    limit_gib: float | None = None,
) -> dict[str, Any]:
    """Finite-value walk of the UNet + VAE tensors only, one tensor at a time.

    Deliberately imported lazily: the index audit itself must stay usable on a
    machine without torch, and a big file can be skipped with ``limit_gib``.
    """
    st = header if header is not None else read_safetensors_header(path)
    core_bytes = sum(
        entry.length
        for entry in st.tensors
        if classify_component(entry.name) in ("unet", "vae")
    )
    if limit_gib is not None and core_bytes > float(limit_gib) * GIB:
        return {
            "scanned": False,
            "reason": (
                f"core payload {_gib(core_bytes)} GiB exceeds --stream-finite-limit-gib "
                f"{float(limit_gib):g}"
            ),
            "core_bytes": core_bytes,
        }
    try:
        from .loaders.sdxl_runtime import stream_verify_sdxl_core
    except Exception as exc:  # pragma: no cover - environment without torch
        return {"scanned": False, "reason": f"torch plane unavailable: {exc}"}
    report = stream_verify_sdxl_core(path, header=header)
    return {
        "scanned": True,
        "ok": bool(report["ok"]),
        "reads": int(report["reads"]),
        "n_clip_read": int(report["n_clip_read"]),
        "n_nonfinite": int(report["n_nonfinite"]),
        "nonfinite": list(report["nonfinite"][:8]),
        "shape_mismatch": list(report["shape_mismatch"][:8]),
        "dtype_mismatch": list(report["dtype_mismatch"][:8]),
        "payload_gib": float(report["payload_gib"]),
        "peak_rss_mib": float(report["peak_rss_mib"]),
    }


def audit_safetensors_index(
    path: str | Path,
    *,
    expect_sdxl_core: bool = True,
    expect_unet: int = REFERENCE_SDXL_CORE["unet"],
    expect_vae: int = REFERENCE_SDXL_CORE["vae"],
    stream_finite: bool = False,
    stream_finite_limit_gib: float | None = None,
    max_header_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    include_refs: bool = False,
    refs_knob: str | None = None,
    refs_block_id_of: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Audit one ``.safetensors`` index without loading a single weight.

    ``expect_sdxl_core`` checks the tensor counts against the Experiment #1
    layout; a synthetic fixture passes with ``expect_unet`` / ``expect_vae`` set
    to its own numbers, and a non-SDXL file is audited with
    ``expect_sdxl_core=False``.
    """
    source = Path(path)
    report: dict[str, Any] = {
        "format": "safetensors",
        "path": _name_only(source),
        "problems": [],
        "checks": {},
    }
    problems: list[str] = report["problems"]
    if not source.is_file():
        problems.append(f"not a file: {source.name}")
        report["ok"] = False
        return report
    file_size = source.stat().st_size
    report["file_size_bytes"] = int(file_size)
    report["file_size_gib"] = _gib(file_size)

    with open(source, "rb") as handle:
        raw_len = handle.read(HEADER_LENGTH_BYTES)
        if len(raw_len) < HEADER_LENGTH_BYTES:
            problems.append("file too small to hold a safetensors length prefix")
            report["ok"] = False
            return report
        header_len = int(struct.unpack("<Q", raw_len)[0])
        if header_len == 0:
            problems.append("zero-length header")
        if header_len > int(max_header_bytes):
            problems.append(
                f"header of {header_len} B exceeds the {int(max_header_bytes)} B cap"
            )
        if HEADER_LENGTH_BYTES + header_len > file_size:
            problems.append("header runs past the end of the file")
        if problems:
            report["ok"] = False
            return report
        handle.seek(HEADER_LENGTH_BYTES)
        blob = handle.read(header_len)

    report["header_bytes"] = int(header_len)
    data_begin = HEADER_LENGTH_BYTES + header_len
    if data_begin % 8:
        data_begin += 8 - (data_begin % 8)
    report["data_begin"] = int(data_begin)

    try:
        text = blob.rstrip(b"\x00").decode("utf-8")
    except UnicodeDecodeError as exc:
        problems.append(f"header is not valid UTF-8 JSON: {exc}")
        report["ok"] = False
        return report
    try:
        index, pairs, duplicates = _load_index(text)
    except json.JSONDecodeError as exc:
        problems.append(f"header is not valid JSON: {exc}")
        report["ok"] = False
        return report
    if not isinstance(index, dict):
        problems.append("header JSON is not an object")
        report["ok"] = False
        return report
    if duplicates:
        problems.append(f"duplicate index keys: {sorted(set(duplicates))[:6]}")

    metadata = index.get("__metadata__")
    if isinstance(metadata, dict):
        report["metadata_keys"] = sorted(str(key) for key in metadata)
    elif metadata is not None:
        problems.append("__metadata__ is present but is not an object")

    rows = _rows_from_pairs(pairs)
    derived = _byte_map(rows)
    problems.extend(derived["problems"])
    entries: list[TensorEntry] = derived["entries"]
    ordered: list[TensorEntry] = derived["ordered"]

    out_of_range = [
        entry for entry in entries if data_begin + entry.end > file_size
    ]
    for entry in out_of_range[:6]:
        problems.append(
            f"tensor {entry.name!r} ends at {data_begin + entry.end}, past "
            f"the file size {file_size}"
        )
    derived["out_of_range"] = [
        {"name": entry.name, "begin": data_begin + entry.begin, "end": data_begin + entry.end}
        for entry in out_of_range[:8]
    ]

    data_region_bytes = max(0, file_size - data_begin)
    covered = sum(entry.length for entry in entries)
    highest_end = max((data_begin + entry.end for entry in entries), default=data_begin)
    trailing_bytes = max(0, file_size - highest_end)
    holes_bytes = max(0, data_region_bytes - covered)
    report["n_tensors"] = len(entries)
    report["payload_bytes"] = int(covered)
    report["payload_gib"] = _gib(covered)
    report["data_region_bytes"] = int(data_region_bytes)
    report["data_region_gib"] = _gib(data_region_bytes)
    report["checks"] = {
        "json_valid": True,
        "duplicate_keys": sorted(set(duplicates)),
        "offset_order_sorted": bool(derived["offset_order_sorted"]),
        "first_unsorted_index": int(derived["first_unsorted_index"]),
        "n_overlaps": len(derived["overlaps"]),
        "overlaps": derived["overlaps"],
        "n_out_of_range": len(out_of_range),
        "out_of_range": derived["out_of_range"],
        "n_length_mismatch": len(derived["length_mismatch"]),
        "length_mismatch": derived["length_mismatch"],
        "unknown_dtypes": derived["unknown_dtypes"],
        # a writer that pads the last tensor to the file end is normal; a gap is
        # only suspicious when it is large (an unindexed blob)
        "holes_bytes": int(holes_bytes),
        "trailing_bytes": int(trailing_bytes),
        "coverage_ratio": round(covered / data_region_bytes, 6) if data_region_bytes else 1.0,
        "data_region_matches_payload": bool(holes_bytes == 0 and trailing_bytes == 0),
    }
    if holes_bytes > (64 * MIB):
        problems.append(
            f"{holes_bytes} B of the data region is not covered by the index "
            "(an unindexed blob?)"
        )

    dtypes: dict[str, dict[str, Any]] = {}
    for entry in entries:
        row = dtypes.setdefault(entry.dtype, {"tensors": 0, "bytes": 0})
        row["tensors"] += 1
        row["bytes"] += entry.length
    for row in dtypes.values():
        row["gib"] = _gib(row["bytes"])
    report["dtypes"] = dtypes

    # the strict reader must agree with our own map, otherwise a real loader and
    # this audit disagree about which bytes belong to which tensor
    try:
        header = read_safetensors_header(source, max_header_bytes=int(max_header_bytes))
    except SafetensorsError as exc:
        problems.append(f"strict index reader rejected the file: {exc}")
        report["ok"] = not problems
        return report
    if header.n_tensors != len(entries):
        problems.append(
            f"strict reader saw {header.n_tensors} tensors, raw index has {len(entries)}"
        )
    if header.data_begin != data_begin:
        problems.append(
            f"strict reader data_begin {header.data_begin} != derived {data_begin}"
        )
    if header.total_payload_bytes() != covered:
        problems.append(
            f"strict reader payload {header.total_payload_bytes()} != derived {covered}"
        )

    summary = _component_summary(header)
    report["components"] = summary
    core = summary["unet"]["tensors"] + summary["vae"]["tensors"]
    clip = sum(summary[name]["tensors"] for name in TEXT_ENCODER_COMPONENTS)
    report["core"] = {
        "n_unet": summary["unet"]["tensors"],
        "n_vae": summary["vae"]["tensors"],
        "n_core": int(core),
        "core_bytes": summary["unet"]["bytes"] + summary["vae"]["bytes"],
        "core_gib": _gib(summary["unet"]["bytes"] + summary["vae"]["bytes"]),
        "n_clip": int(clip),
        # CLIP lives in the file but must never reach the core slot
        "clip_excluded_from_core": True,
        "n_other": summary["other"]["tensors"],
    }
    if expect_sdxl_core:
        matched_unet = summary["unet"]["tensors"] == int(expect_unet)
        matched_vae = summary["vae"]["tensors"] == int(expect_vae)
        report["core"]["expected_unet"] = int(expect_unet)
        report["core"]["expected_vae"] = int(expect_vae)
        report["core"]["matches_reference"] = bool(matched_unet and matched_vae)
        if not matched_unet:
            problems.append(
                f"UNet tensor count {summary['unet']['tensors']} != expected {int(expect_unet)}"
            )
        if not matched_vae:
            problems.append(
                f"VAE tensor count {summary['vae']['tensors']} != expected {int(expect_vae)}"
            )
    if core == 0:
        problems.append("no UNet / VAE tensors at all: nothing can run from this file")

    if include_refs:
        refs = refs_from_safetensors_header(
            header, path=source, block_id_of=refs_block_id_of
        )
        report["l4_refs"] = [ref.as_dict(knob=refs_knob) for ref in refs]
        report["l4_refs_meta"] = {
            "n_refs": len(refs),
            "total_bytes": sum(int(ref.nbytes) for ref in refs),
            "format": "safetensors",
            "path_rendered_as": _name_only(source)
            if not (refs_knob or _env_knob())
            else f"${{{refs_knob or _env_knob()}}}",
        }
    else:
        report["l4_refs_meta"] = {"n_refs": 0, "reason": "not requested"}

    if stream_finite:
        scan = stream_finite_scan(
            source, header=header, limit_gib=stream_finite_limit_gib
        )
        report["stream_finite"] = scan
        if scan.get("scanned") and not scan.get("ok"):
            problems.append(
                "finite scan failed: "
                f"nonfinite={scan.get('n_nonfinite')} shape={scan.get('shape_mismatch')} "
                f"dtype={scan.get('dtype_mismatch')}"
            )
    else:
        report["stream_finite"] = {"scanned": False, "reason": "not requested"}

    report["ok"] = not problems
    return report


def _gguf_quant_histogram(header: GgufHeader) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for info in header.tensors:
        known = GGML_TYPES.get(int(info.dtype))
        label = known[0] if known else f"unknown_{int(info.dtype)}"
        row = out.setdefault(label, {"tensors": 0, "bytes": 0, "known": bool(known)})
        row["tensors"] += 1
        size = info.payload_bytes()
        if size is not None:
            row["bytes"] += int(size)
    for row in out.values():
        row["gib"] = _gib(row["bytes"])
    return out


def _gguf_moe_shape(header: GgufHeader) -> dict[str, Any]:
    """How many tensors map onto MoE experts, and which naming family matched."""
    families: dict[str, int] = {}
    expert_tensors = 0
    layers: set[int] = set()
    expert_ids: set[int] = set()
    for info in header.tensors:
        resolved = classify_gguf_tensor(info)
        if resolved is None:
            continue
        families[resolved.family] = families.get(resolved.family, 0) + 1
        layers.add(int(resolved.layer))
        if resolved.expert is not None:
            expert_tensors += 1
            expert_ids.add(int(resolved.expert))
    return {
        "families": families,
        "n_resolved": sum(families.values()),
        "n_expert_tensors": int(expert_tensors),
        "n_layers_seen": len(layers),
        "n_expert_ids_seen": len(expert_ids),
    }


def audit_gguf_header(
    path: str | Path,
    *,
    max_index_bytes: int = DEFAULT_MAX_HEADER_BYTES,
    include_refs: bool = False,
    refs_knob: str | None = None,
    refs_block_id_of: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Audit a GGUF file from its header only: magic, KV, tensor table, bounds."""
    source = Path(path)
    report: dict[str, Any] = {
        "format": "gguf",
        "path": _name_only(source),
        "problems": [],
    }
    problems: list[str] = report["problems"]
    if not source.is_file():
        problems.append(f"not a file: {source.name}")
        report["ok"] = False
        return report

    try:
        header = read_gguf_header(source, max_index_bytes=int(max_index_bytes))
    except GgufError as exc:
        problems.append(f"header unreadable: {exc}")
        report["ok"] = False
        return report

    metadata = header.metadata
    alignment = int(metadata.get("general.alignment") or DEFAULT_ALIGNMENT)
    arch = header.architecture()
    facts = {
        str(key): value
        for key, value in sorted((arch.get("facts") or {}).items())
        if str(key) in FACT_KEYS or "expert" in str(key) or "moe" in str(key)
    }

    weights_total, exact = header.weights_bytes()
    declared_total = metadata.get("general.tensor_data_size")
    data_region_bytes = max(0, int(header.file_size) - int(header.data_start))

    names: dict[str, int] = {}
    unknown_types: dict[str, int] = {}
    offsets = sorted(
        (int(info.offset) - int(header.data_start), info) for info in header.tensors
    )
    overlaps: list[dict[str, Any]] = []
    misaligned: list[dict[str, Any]] = []
    out_of_range: list[dict[str, Any]] = []
    previous_end = 0
    for rel, info in offsets:
        if info.name in names:
            names[info.name] += 1
        else:
            names[info.name] = 1
        if int(info.dtype) not in GGML_TYPES:
            label = f"unknown_{int(info.dtype)}"
            unknown_types[label] = unknown_types.get(label, 0) + 1
        if alignment > 1 and rel % alignment:
            misaligned.append({"name": info.name, "offset": rel, "alignment": alignment})
        size = info.payload_bytes()
        if size is None:
            continue
        if rel + int(size) > data_region_bytes:
            out_of_range.append(
                {"name": info.name, "offset": rel, "bytes": int(size),
                 "data_region_bytes": data_region_bytes}
            )
        if rel < previous_end:
            overlaps.append({"name": info.name, "offset": rel, "previous_end": previous_end})
        previous_end = max(previous_end, rel + int(size))

    duplicate_names = sorted(name for name, count in names.items() if count > 1)
    if header.n_tensors != len(header.tensors):
        problems.append(
            f"declared {header.n_tensors} tensors, table holds {len(header.tensors)}"
        )
    if duplicate_names:
        problems.append(f"duplicate tensor names: {duplicate_names[:6]}")
    if unknown_types:
        problems.append(f"unknown ggml type ids: {sorted(unknown_types)}")
    if misaligned:
        problems.append(
            f"{len(misaligned)} tensor offset(s) not aligned to general.alignment={alignment}"
        )
    if out_of_range:
        problems.append(
            f"{len(out_of_range)} tensor range(s) run past the data region"
        )
    if overlaps:
        problems.append(f"{len(overlaps)} overlapping tensor range(s)")
    if declared_total is not None and int(declared_total) > data_region_bytes:
        problems.append(
            f"general.tensor_data_size {int(declared_total)} exceeds the "
            f"{data_region_bytes} B data region"
        )
    if not header.tensors:
        problems.append("no tensor table entries")

    report.update(
        {
            "version": int(header.version),
            "n_tensors": int(len(header.tensors)),
            "n_metadata_keys": int(len(metadata)),
            "index_bytes": int(header.index_bytes),
            "file_size_bytes": int(header.file_size),
            "file_size_gib": _gib(header.file_size),
            "data_start": int(header.data_start),
            "data_region_bytes": int(data_region_bytes),
            "alignment": int(alignment),
            "architecture": {
                "name": arch.get("architecture"),
                "model_name": arch.get("name"),
                "parameter_count": arch.get("params"),
            },
            "facts": facts,
            "key_dims": {
                "embedding_length": facts.get("embedding_length"),
                "block_count": facts.get("block_count"),
                "layer_count": facts.get("layer_count"),
                "expert_count": facts.get("expert_count"),
            },
            "quant_types": _gguf_quant_histogram(header),
            "moe_shape": _gguf_moe_shape(header),
            "weights_bytes": int(weights_total or 0),
            "weights_bytes_exact": bool(exact),
            "declared_tensor_data_size": (
                int(declared_total) if declared_total is not None else None
            ),
            "metadata_keys": sorted(str(key) for key in metadata)[:64],
            "checks": {
                "magic_ok": True,
                "version_supported": int(header.version) in (2, 3),
                "n_overlaps": len(overlaps),
                "n_misaligned": len(misaligned),
                "n_out_of_range": len(out_of_range),
                "duplicate_names": duplicate_names[:8],
            },
        }
    )
    if include_refs:
        refs = refs_from_gguf_header(header, path=source, block_id_of=refs_block_id_of)
        report["l4_refs"] = [ref.as_dict(knob=refs_knob) for ref in refs]
        report["l4_refs_meta"] = {
            "n_refs": len(refs),
            "total_bytes": sum(int(ref.nbytes) for ref in refs),
            "format": "gguf",
            "path_rendered_as": _name_only(source)
            if not (refs_knob or _env_knob())
            else f"${{{refs_knob or _env_knob()}}}",
        }
    else:
        report["l4_refs_meta"] = {"n_refs": 0, "reason": "not requested"}
    report["ok"] = not problems
    return report


def audit_path(
    path: str | Path,
    *,
    expect_sdxl_core: bool = True,
    expect_unet: int = REFERENCE_SDXL_CORE["unet"],
    expect_vae: int = REFERENCE_SDXL_CORE["vae"],
    stream_finite: bool = False,
    stream_finite_limit_gib: float | None = None,
    include_refs: bool = False,
    refs_knob: str | None = None,
    refs_block_id_of: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Dispatch on the extension; an unknown container is itself a finding."""
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".safetensors":
        return audit_safetensors_index(
            source,
            expect_sdxl_core=expect_sdxl_core,
            expect_unet=expect_unet,
            expect_vae=expect_vae,
            stream_finite=stream_finite,
            stream_finite_limit_gib=stream_finite_limit_gib,
            include_refs=include_refs,
            refs_knob=refs_knob,
            refs_block_id_of=refs_block_id_of,
        )
    if suffix == ".gguf":
        return audit_gguf_header(
            source,
            include_refs=include_refs,
            refs_knob=refs_knob,
            refs_block_id_of=refs_block_id_of,
        )
    return {
        "format": "unknown",
        "path": _name_only(source),
        "ok": False,
        "problems": [f"unsupported container extension {suffix or '(none)'!r}"],
    }


def audit_many(
    paths: Iterable[str | Path],
    *,
    expect_sdxl_core: bool = True,
    expect_unet: int = REFERENCE_SDXL_CORE["unet"],
    expect_vae: int = REFERENCE_SDXL_CORE["vae"],
    stream_finite: bool = False,
    stream_finite_limit_gib: float | None = None,
    include_refs: bool = False,
    refs_knob: str | None = None,
) -> dict[str, Any]:
    """Audit a whole warehouse list and roll the verdicts up."""
    rows = [
        audit_path(
            item,
            expect_sdxl_core=expect_sdxl_core,
            expect_unet=expect_unet,
            expect_vae=expect_vae,
            stream_finite=stream_finite,
            stream_finite_limit_gib=stream_finite_limit_gib,
            include_refs=include_refs,
            refs_knob=refs_knob,
        )
        for item in paths
    ]
    ok_rows = [row for row in rows if row.get("ok")]
    by_format: dict[str, int] = {}
    for row in rows:
        label = str(row.get("format"))
        by_format[label] = by_format.get(label, 0) + 1
    return {
        "n_audited": len(rows),
        "n_ok": len(ok_rows),
        "n_failed": len(rows) - len(ok_rows),
        "by_format": by_format,
        "total_gib": _gib(sum(int(row.get("file_size_bytes") or 0) for row in rows)),
        "core_gib": _gib(
            sum(int((row.get("core") or {}).get("core_bytes") or 0) for row in rows)
        ),
        "n_l4_refs": sum(len(row.get("l4_refs") or []) for row in rows),
        "ok": bool(rows) and len(ok_rows) == len(rows),
        "entries": rows,
    }


__all__ = [
    "DEFAULT_MAX_HEADER_BYTES",
    "FACT_KEYS",
    "REFERENCE_SDXL_CORE",
    "audit_gguf_header",
    "audit_many",
    "audit_path",
    "audit_safetensors_index",
    "stream_finite_scan",
]
