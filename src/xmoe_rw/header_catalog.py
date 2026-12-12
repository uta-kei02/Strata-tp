"""Read the cover of every model file, then let the context pick one.

A catalogue that has to load weights to know what it holds is a catalogue that
cannot answer a question before it has spent the VRAM.  This module reads the
**header only** -- the safetensors index, or the GGUF key/value block plus its
tensor table -- and records what a file *is* rather than what it weighs:
tensor counts, dtype mixtures, name-prefix groups, declared payload bytes, the
file's own size and modification time.  Nothing here opens a payload, so the
answer costs a few kilobytes of I/O and zero bytes of VRAM.

Two properties matter for a machine with spinning disks and one busy card:

* :func:`build_catalog` re-reads only the files whose ``size + mtime`` moved.
  A stat is unavoidable -- it is how we know a file did not change -- but the
  index read, which is the part that can cost seconds on a cold platter, is
  skipped for every file the previous catalogue already described.
* :func:`match_models_by_header` scores candidates from structure alone, so a
  file nobody has ever seen is a *candidate*, never a failure.  The reasoning
  model is asked afterwards, and only to order rows the structural pass
  already found; no reasoning model is required to answer at all.

Nothing in here names an architecture, a tokenizer, a modality or a vendor:
the vocabulary is tensor names, dtypes and shapes, which every file format in
the trade carries.  An image model and a speech codec are the same row shape.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .loaders.gguf_slice import GgufError, read_header as read_gguf_header
from .loaders.safetensors_slice import SafetensorsError, read_safetensors_header

#: The catalogue layout.  A reader that was written for another layout refuses
#: the file instead of trusting half of it.
CATALOG_API_VERSION = 1

#: Where a catalogue lives when the caller only named a state directory.
CATALOG_FILE_NAME = "header_catalog.json"

FORMAT_SAFETENSORS = "safetensors"
FORMAT_GGUF = "gguf"
HEADER_FORMATS = (FORMAT_SAFETENSORS, FORMAT_GGUF)

#: Suffixes a scan will look at.  A new container is one entry here, never a
#: change to the matcher.
DEFAULT_PATTERNS = (".safetensors", ".gguf")

#: Bounds, all of them generous for a real model file and small enough that a
#: pathological index cannot make one catalogue line a megabyte.
MAX_SCAN_DEPTH = 6
MAX_ROWS = 4096
MAX_NAMES_SCANNED = 20000
PREFIX_DEPTH = 2
MAX_PREFIX_ROWS = 64
MAX_NAME_TOKENS = 512
MAX_METADATA_KEYS = 64
MIN_TOKEN_LEN = 2
TOKEN_SPLIT = re.compile(r"[^0-9a-z]+")

#: A requirement key the scorer understands.  Anything else is reported as
#: ignored rather than guessed at, because a silently-dropped constraint is a
#: candidate that looked filtered and was not.
KNOWN_REQUIREMENTS = (
    "tokens_all",
    "tokens_any",
    "tokens_none",
    "formats",
    "min_tensors",
    "max_tensors",
    "min_payload_bytes",
    "max_payload_bytes",
    "dtypes_any",
    "architecture_contains",
)

#: Points, deliberately coarse: the structural pass orders a shortlist, it does
#: not pretend to measure quality.
TOKEN_MATCH_POINTS = 6
TOKEN_MATCH_CAP = 60
REQUIREMENT_POINTS = 20
ARCHITECTURE_POINTS = 10


class HeaderCatalogError(RuntimeError):
    """A catalogue could not be read, written or understood."""


# --------------------------------------------------------------------------- #
# 1. what the context is asking for
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CapabilityIntent:
    """The ability a turn wants, stated without naming a product.

    ``modality`` and ``task`` are free words, not an enum: ``"speech"`` and
    ``"waveform_synthesis"`` are as valid as ``"image"``.  They are only ever
    compared against what a file says about itself, so adding a modality does
    not mean adding a branch.  ``hints`` and ``requirements`` carry the detail
    the header can actually answer to -- a token that should appear in a tensor
    name, a dtype that must be present, a payload ceiling.
    """

    modality: str = ""
    task: str = ""
    hints: Tuple[str, ...] = ()
    requirements: Mapping[str, Any] = field(default_factory=dict)

    def tokens(self) -> Tuple[str, ...]:
        """Every word this intent can vouch for, lowercased and deduplicated."""
        words: List[str] = []
        for value in (self.modality, self.task, *self.hints):
            words.extend(part for part in TOKEN_SPLIT.split(str(value).lower()) if part)
        for key, value in dict(self.requirements or {}).items():
            words.extend(part for part in TOKEN_SPLIT.split(str(key).lower()) if part)
            if isinstance(value, (list, tuple, set)):
                for item in value:
                    words.extend(
                        part for part in TOKEN_SPLIT.split(str(item).lower()) if part
                    )
            elif isinstance(value, str):
                words.extend(
                    part for part in TOKEN_SPLIT.split(value.lower()) if part
                )
        seen: Dict[str, None] = {}
        for word in words:
            if len(word) >= MIN_TOKEN_LEN:
                seen.setdefault(word, None)
        return tuple(sorted(seen))

    def as_dict(self) -> dict[str, Any]:
        return {
            "modality": str(self.modality or ""),
            "task": str(self.task or ""),
            "hints": [str(row) for row in self.hints],
            "requirements": dict(self.requirements or {}),
        }

    @classmethod
    def from_mapping(cls, row: Optional[Mapping[str, Any]]) -> "CapabilityIntent":
        given = dict(row or {})
        hints = given.get("hints") or ()
        if isinstance(hints, str):
            hints = (hints,)
        requirements = given.get("requirements") or {}
        if not isinstance(requirements, Mapping):
            raise HeaderCatalogError(
                "intent requirements must be an object, got "
                f"{type(requirements).__name__}"
            )
        return cls(
            modality=str(given.get("modality") or ""),
            task=str(given.get("task") or ""),
            hints=tuple(str(item) for item in hints),
            requirements=dict(requirements),
        )


# --------------------------------------------------------------------------- #
# 2. one file, one row, header bytes only
# --------------------------------------------------------------------------- #
def _name_tokens(names: Iterable[str]) -> List[str]:
    """The vocabulary a file uses for itself, taken from tensor and key names."""
    seen: Dict[str, None] = {}
    for index, name in enumerate(names):
        if index >= MAX_NAMES_SCANNED:
            break
        for part in TOKEN_SPLIT.split(str(name).lower()):
            if len(part) >= MIN_TOKEN_LEN:
                seen.setdefault(part, None)
                if len(seen) >= MAX_NAME_TOKENS:
                    return sorted(seen)
    return sorted(seen)


def _prefix_groups(
    entries: Sequence[Tuple[str, int, Sequence[int]]]
) -> Dict[str, Dict[str, Any]]:
    """Group tensors by their first ``PREFIX_DEPTH`` name components.

    A prefix group is the smallest thing that survives a rename of one layer,
    so it is what a matcher can compare across two releases of one family
    without ever having been told that family exists.
    """
    groups: Dict[str, Dict[str, Any]] = {}
    for name, dtype_id, dims in entries:
        parts = [part for part in str(name).split(".") if part]
        head = ".".join(parts[: min(PREFIX_DEPTH, len(parts))]) or "<root>"
        row = groups.setdefault(
            head, {"count": 0, "elements": 0, "dtypes": {}, "max_rank": 0}
        )
        row["count"] += 1
        total = 1
        for dim in dims:
            total *= int(dim)
        row["elements"] += total
        row["dtypes"][str(dtype_id)] = row["dtypes"].get(str(dtype_id), 0) + 1
        row["max_rank"] = max(int(row["max_rank"]), len(dims))
    ranked = sorted(
        groups.items(), key=lambda item: (-int(item[1]["elements"],), str(item[0]))
    )
    return {
        head: dict(row) for head, row in ranked[:MAX_PREFIX_ROWS]
    }


def read_header_row(path: str | Path) -> dict[str, Any]:
    """Describe one file from its header, and never fail the caller.

    An unreadable file is a row with an ``error`` field, not an exception: a
    catalogue of 400 files should not be lost because one download was cut
    short, and the matcher simply ranks such a row last.
    """
    source = Path(str(path))
    row: dict[str, Any] = {
        "path": str(source),
        "name": source.name,
        "format": "",
        "size_bytes": 0,
        "mtime_ns": 0,
        "n_tensors": 0,
        "payload_bytes": 0,
        "dtypes": {},
        "prefixes": {},
        "architecture": "",
        "metadata_keys": [],
        "name_tokens": [],
        "error": "",
    }
    try:
        stat = source.stat()
        row["size_bytes"] = int(stat.st_size)
        row["mtime_ns"] = int(getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9)))
    except OSError as exc:
        row["error"] = f"stat failed: {type(exc).__name__}: {exc}"
        return row
    suffix = source.suffix.lower()
    try:
        if suffix == ".safetensors":
            header = read_safetensors_header(source)
            row["format"] = FORMAT_SAFETENSORS
            row["n_tensors"] = int(header.n_tensors)
            row["payload_bytes"] = int(header.total_payload_bytes())
            row["dtypes"] = {
                str(dtype): {
                    "count": int(facts["count"]),
                    "bytes": int(facts["bytes"]),
                }
                for dtype, facts in sorted(header.dtype_summary().items())
            }
            row["prefixes"] = _prefix_groups(
                [
                    (entry.name, entry.dtype, entry.shape)
                    for entry in header.tensors
                ]
            )
            row["metadata_keys"] = sorted(
                str(key) for key in header.metadata
            )[:MAX_METADATA_KEYS]
            row["name_tokens"] = _name_tokens(
                [entry.name for entry in header.tensors] + list(header.metadata)
            )
        elif suffix == ".gguf":
            header = read_gguf_header(source)
            row["format"] = FORMAT_GGUF
            row["n_tensors"] = int(header.n_tensors)
            weights, _exact = header.weights_bytes()
            row["payload_bytes"] = int(weights or 0)
            counts: Dict[str, Dict[str, int]] = {}
            for info in header.tensors:
                bucket = counts.setdefault(info.type_name, {"count": 0, "bytes": 0})
                bucket["count"] += 1
                bucket["bytes"] += int(info.payload_bytes() or 0)
            row["dtypes"] = {
                str(dtype): dict(facts) for dtype, facts in sorted(counts.items())
            }
            row["prefixes"] = _prefix_groups(
                [(info.name, int(info.dtype), info.dims) for info in header.tensors]
            )
            facts = header.architecture()
            row["architecture"] = str(facts.get("architecture") or "")
            row["metadata_keys"] = sorted(str(key) for key in header.metadata)[
                :MAX_METADATA_KEYS
            ]
            row["name_tokens"] = _name_tokens(
                [info.name for info in header.tensors] + list(header.metadata)
            )
        else:
            row["error"] = f"{suffix or 'suffixless'} is not one of " + ", ".join(
                DEFAULT_PATTERNS
            )
    except (SafetensorsError, GgufError, OSError, ValueError) as exc:
        row["error"] = f"header read failed: {type(exc).__name__}: {exc}"
    return row


def scan_candidate_paths(
    roots: Iterable[str | Path],
    *,
    patterns: Sequence[str] = DEFAULT_PATTERNS,
    max_rows: int = MAX_ROWS,
) -> List[str]:
    """Walk the registered roots and list every file this catalogue can read."""
    suffixes = tuple(str(row).lower() for row in patterns if str(row).strip())
    found: List[str] = []
    seen: set[str] = set()
    for root in roots:
        base = Path(str(root))
        if not base.exists():
            continue
        if base.is_file():
            if base.suffix.lower() in suffixes:
                key = str(base)
                if key not in seen:
                    seen.add(key)
                    found.append(key)
            continue
        base_resolved = base.resolve()
        for dirpath, dirnames, filenames in os.walk(base_resolved, followlinks=False):
            here = Path(dirpath)
            depth = len(here.relative_to(base_resolved).parts) if here != base_resolved else 0
            if depth >= MAX_SCAN_DEPTH:
                dirnames[:] = []
            dirnames[:] = sorted(name for name in dirnames if not name.startswith("."))
            for name in sorted(filenames):
                if not name.lower().endswith(suffixes) or name.startswith("."):
                    continue
                key = str(here / name)
                if key in seen:
                    continue
                seen.add(key)
                found.append(key)
                if len(found) >= int(max_rows):
                    return found
    return found


# --------------------------------------------------------------------------- #
# 3. the catalogue on disk: pay for a header once per file, not once per turn
# --------------------------------------------------------------------------- #
def default_catalog_path(state_dir: str | Path) -> str:
    """``<state_dir>/header_catalog.json``, or ``""`` when no state dir was given."""
    root = str(state_dir or "").strip()
    if not root:
        return ""
    return str(Path(root) / CATALOG_FILE_NAME)


def load_catalog(path: str | Path) -> dict[str, Any]:
    """A usable catalogue, or an empty one.  A stale or broken file is not an error."""
    target = Path(str(path or ""))
    if not str(path or "").strip() or not target.is_file():
        return {}
    try:
        row = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(row, dict) or int(row.get("api_version") or 0) != int(
        CATALOG_API_VERSION
    ):
        return {}
    if not isinstance(row.get("rows"), list):
        return {}
    return row


def save_catalog(catalog: Mapping[str, Any], path: str | Path) -> str:
    """Write atomically: a reader mid-boot must never see half an index."""
    target = Path(str(path or ""))
    if not str(path or "").strip():
        return ""
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + f".tmp-{os.getpid()}")
    temp.write_text(
        json.dumps(dict(catalog), sort_keys=True, ensure_ascii=True), encoding="utf-8"
    )
    os.replace(temp, target)
    return str(target)


def build_catalog(
    roots: Iterable[str | Path],
    *,
    state_dir: str | Path = "",
    catalog_path: str | Path = "",
    reuse: bool = True,
    patterns: Sequence[str] = DEFAULT_PATTERNS,
    max_rows: int = MAX_ROWS,
) -> dict[str, Any]:
    """Describe every model file under ``roots``, reusing what has not moved.

    ``reuse`` is the whole point of this function.  The previous catalogue is
    keyed by path and a row is only re-read when its ``size_bytes`` or
    ``mtime_ns`` disagrees, so a steady tree costs one stat per file and no
    index read at all.  ``counts`` reports the split honestly so a caller can
    see whether the cache actually did anything this turn.
    """
    target = str(catalog_path or default_catalog_path(state_dir))
    previous = load_catalog(target) if reuse else {}
    known: Dict[str, Mapping[str, Any]] = {}
    for row in list(previous.get("rows") or []):
        if isinstance(row, Mapping) and str(row.get("path") or ""):
            known[str(row["path"])] = row

    root_list = [str(Path(str(item))) for item in roots if str(item or "").strip()]
    rows: List[dict[str, Any]] = []
    reread = 0
    reused = 0
    unreadable = 0
    for path in scan_candidate_paths(roots, patterns=patterns, max_rows=max_rows):
        old = known.get(path)
        if old is not None:
            try:
                stat = Path(path).stat()
                unchanged = (
                    int(old.get("size_bytes") or -1) == int(stat.st_size)
                    and int(old.get("mtime_ns") or -1)
                    == int(getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1e9)))
                )
            except OSError:
                unchanged = False
            if unchanged:
                rows.append(dict(old))
                reused += 1
                if str(old.get("error") or ""):
                    unreadable += 1
                continue
        fresh = read_header_row(path)
        reread += 1
        if str(fresh.get("error") or ""):
            unreadable += 1
        rows.append(fresh)

    catalog = {
        "api_version": int(CATALOG_API_VERSION),
        "roots": root_list,
        "formats": list(HEADER_FORMATS),
        "counts": {
            "files": len(rows),
            "reread": int(reread),
            "reused": int(reused),
            "unreadable": int(unreadable),
        },
        "rows": rows,
    }
    if target:
        try:
            save_catalog(catalog, target)
        except OSError as exc:  # pragma: no cover - a read-only state dir still answers
            catalog["counts"]["saved"] = 0
            catalog["note"] = f"catalogue not cached: {type(exc).__name__}: {exc}"
        else:
            catalog["counts"]["saved"] = 1
    return catalog


# --------------------------------------------------------------------------- #
# 4. identity: what must be true before a connection file may be reused
# --------------------------------------------------------------------------- #
def structural_fingerprint(row: Mapping[str, Any]) -> str:
    """A structure-only identity, so a re-saved file keeps its connection file.

    Path, name, size and mtime are deliberately absent: the glue this key
    guards is chosen by the tensor tree and the dtype mixture, not by the
    bytes a re-export happened to add.  Two files with the same tree and
    dtypes therefore share one verified connection, and renaming or repacking
    one of them costs nothing.
    """
    given = dict(row or {})
    facts = {
        "format": str(given.get("format") or ""),
        "n_tensors": int(given.get("n_tensors") or 0),
        "payload_bytes": int(given.get("payload_bytes") or 0),
        "dtypes": {
            str(dtype): {
                "count": int(dict(facts).get("count") or 0),
                "bytes": int(dict(facts).get("bytes") or 0),
            }
            for dtype, facts in sorted(dict(given.get("dtypes") or {}).items())
        },
        "prefixes": {
            str(head): {
                "count": int(dict(facts).get("count") or 0),
                "elements": int(dict(facts).get("elements") or 0),
                "dtypes": {
                    str(dtype): int(count)
                    for dtype, count in sorted(
                        dict(dict(facts).get("dtypes") or {}).items()
                    )
                },
                "max_rank": int(dict(facts).get("max_rank") or 0),
            }
            for head, facts in sorted(dict(given.get("prefixes") or {}).items())
        },
        "architecture": str(given.get("architecture") or ""),
        "metadata_keys": sorted(str(key) for key in list(given.get("metadata_keys") or [])),
    }
    blob = json.dumps(facts, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[: 2 * 8]


# --------------------------------------------------------------------------- #
# 5. matching: structure first, reasoning only to order what structure found
# --------------------------------------------------------------------------- #
def _requirement_row(
    row: Mapping[str, Any], intent: CapabilityIntent
) -> tuple[bool, List[str], int]:
    """Apply every understood requirement; an unknown key says so out loud."""
    tokens = set(str(item) for item in list(row.get("name_tokens") or []))
    architecture = str(row.get("architecture") or "").lower()
    formats = str(row.get("format") or "")
    n_tensors = int(row.get("n_tensors") or 0)
    payload = int(row.get("payload_bytes") or 0)
    dtypes = {str(key).upper() for key in dict(row.get("dtypes") or {})}
    points = 0
    reasons: List[str] = []
    for key, value in sorted(dict(intent.requirements or {}).items()):
        name = str(key)
        if name not in KNOWN_REQUIREMENTS:
            reasons.append(f"requirement {name!r} is not understood and was ignored")
            continue
        if name in ("tokens_all", "tokens_any", "tokens_none"):
            wanted = {
                part
                for item in (value if isinstance(value, (list, tuple, set)) else (value,))
                for part in TOKEN_SPLIT.split(str(item).lower())
                if len(part) >= MIN_TOKEN_LEN
            }
            if not wanted:
                continue
            if name == "tokens_all" and not wanted.issubset(tokens):
                reasons.append(
                    "no tensor name carries " + ", ".join(sorted(wanted - tokens))
                )
                return (False, reasons, points)
            if name == "tokens_any" and not (wanted & tokens):
                reasons.append(
                    "no tensor name carries any of " + ", ".join(sorted(wanted))
                )
                return (False, reasons, points)
            if name == "tokens_none" and (wanted & tokens):
                reasons.append(
                    "tensor name carries " + ", ".join(sorted(wanted & tokens))
                )
                return (False, reasons, points)
            points += REQUIREMENT_POINTS
            reasons.append(f"{name} satisfied")
        elif name == "formats":
            allowed = {str(item).lower() for item in (value if isinstance(value, (list, tuple, set)) else (value,))}
            if allowed and formats not in allowed:
                reasons.append(f"its container is {formats or 'unknown'}")
                return (False, reasons, points)
            points += REQUIREMENT_POINTS
            reasons.append("container allowed")
        elif name == "min_tensors":
            if n_tensors < int(value or 0):
                reasons.append(f"only {n_tensors} tensors, at least {int(value or 0)} asked")
                return (False, reasons, points)
            points += REQUIREMENT_POINTS
            reasons.append("tensor floor met")
        elif name == "max_tensors":
            if n_tensors > int(value):
                reasons.append(f"{n_tensors} tensors, at most {int(value)} allowed")
                return (False, reasons, points)
            points += REQUIREMENT_POINTS
            reasons.append("tensor ceiling met")
        elif name == "min_payload_bytes":
            if payload < int(value or 0):
                reasons.append(
                    f"{payload} B of weights, at least {int(value or 0)} asked"
                )
                return (False, reasons, points)
            points += REQUIREMENT_POINTS
            reasons.append("payload floor met")
        elif name == "max_payload_bytes":
            if payload > int(value):
                reasons.append(
                    f"{payload} B of weights, at most {int(value)} allowed"
                )
                return (False, reasons, points)
            points += REQUIREMENT_POINTS
            reasons.append("payload ceiling met")
        elif name == "dtypes_any":
            wanted_types = {
                str(item).upper()
                for item in (value if isinstance(value, (list, tuple, set)) else (value,))
            }
            if wanted_types and not (wanted_types & dtypes):
                reasons.append(
                    "no weight of " + ", ".join(sorted(wanted_types))
                )
                return (False, reasons, points)
            points += REQUIREMENT_POINTS
            reasons.append("dtype present")
        elif name == "architecture_contains":
            needles = [str(item).lower() for item in (value if isinstance(value, (list, tuple, set)) else (value,))]
            if not any(needle and needle in architecture for needle in needles):
                reasons.append(
                    "its own architecture tag is " + (architecture or "unstated")
                )
                return (False, reasons, points)
            points += REQUIREMENT_POINTS
            reasons.append("architecture tag matches")
    return (True, reasons, points)


def score_header_row(
    row: Mapping[str, Any], intent: CapabilityIntent
) -> tuple[int, List[str]]:
    """Order one row against one intent, from the file's own words only.

    Points are coarse on purpose: 6 per shared word, 20 per requirement the
    file actually met.  The structural pass exists to build a shortlist the
    reasoning model may then rank, so a score that pretended to know quality
    would only give the model a number to disagree with.
    """
    reasons: List[str] = []
    if str(row.get("error") or ""):
        return (0, [f"unreadable: {row.get('error')}"])
    ok, why, points = _requirement_row(row, intent)
    reasons.extend(why)
    if not ok:
        return (0, reasons)
    tokens = set(str(item) for item in list(row.get("name_tokens") or []))
    wanted = set(intent.tokens())
    overlap = sorted(wanted & tokens)
    gained = min(TOKEN_MATCH_CAP, TOKEN_MATCH_POINTS * len(overlap))
    points += gained
    if overlap:
        reasons.append("shares " + ", ".join(overlap[:12]))
    architecture = str(row.get("architecture") or "").lower()
    if architecture and wanted & set(TOKEN_SPLIT.split(architecture)):
        points += ARCHITECTURE_POINTS
        reasons.append(f"its architecture tag says {architecture}")
    if int(row.get("n_tensors") or 0) > 0:
        points += 1
    return (int(points), reasons)


def _candidate_row(row: Mapping[str, Any], score: int, reasons: Sequence[str]) -> dict[str, Any]:
    return {
        "name": str(row.get("name") or ""),
        "path": str(row.get("path") or ""),
        "format": str(row.get("format") or ""),
        "fingerprint": structural_fingerprint(row),
        "size_bytes": int(row.get("size_bytes") or 0),
        "mtime_ns": int(row.get("mtime_ns") or 0),
        "score": int(score),
        "reasons": [str(item) for item in reasons][:12],
        "structure": {
            "n_tensors": int(row.get("n_tensors") or 0),
            "payload_bytes": int(row.get("payload_bytes") or 0),
            "dtypes": sorted(dict(row.get("dtypes") or {})),
            "prefixes": sorted(dict(row.get("prefixes") or {}))[:16],
            "architecture": str(row.get("architecture") or ""),
            "metadata_keys": list(row.get("metadata_keys") or [])[:16],
        },
    }


def match_models_by_header(
    catalog: Mapping[str, Any],
    intent: CapabilityIntent | Mapping[str, Any],
    *,
    llm_fn: Optional[Callable[[Sequence[Mapping[str, str]]], str]] = None,
    limit: int = 5,
    min_score: int = 1,
) -> dict[str, Any]:
    """Which of these files can do what this turn wants?

    Deterministic first: every row is scored against the header and any row
    that fails a stated requirement is dropped rather than ranked low.  Only
    then, and only when an ``llm_fn`` was handed in, is the reasoning model
    asked to order the shortlist -- it sees the base name and the structure,
    never a path or a prompt.  A model that answers badly, late or not at all
    costs nothing: the structural order stands.
    """
    wanted = (
        intent if isinstance(intent, CapabilityIntent) else CapabilityIntent.from_mapping(intent)
    )
    rows = [row for row in list(dict(catalog or {}).get("rows") or []) if isinstance(row, Mapping)]
    scored: List[tuple[int, dict[str, Any]]] = []
    for row in rows:
        points, reasons = score_header_row(row, wanted)
        if points >= max(1, int(min_score)):
            scored.append((points, _candidate_row(row, points, reasons)))
    scored.sort(key=lambda item: (-int(item[0]), str(item[1]["name"])))
    ranked = [row for _points, row in scored[: max(1, int(limit))]]

    out: dict[str, Any] = {
        "ok": bool(ranked),
        "intent": wanted.as_dict(),
        "candidates": ranked,
        "n_rows": len(rows),
        "n_scored": len(scored),
        "llm_calls": 0,
        "llm_used": False,
        "notes": [],
    }
    if not ranked:
        out["notes"].append("no header in this catalogue met the intent")
        return out
    if llm_fn is None:
        out["notes"].append("structural order only, no reasoning model was asked")
        return out

    brief = [
        {
            "i": index,
            "name": str(row["name"]),
            "format": str(row["format"]),
            "structure": row["structure"],
        }
        for index, row in enumerate(ranked)
    ]
    messages = [
        {
            "role": "system",
            "content": (
                "You order candidate weight files for a capability.  You are "
                "given each file's own tensor names, dtype mixture, name-prefix "
                "groups and size -- never its contents.  Answer exactly one "
                'JSON object: {"order": [<candidate index>, ...], "reason": '
                "\"<one short sentence>\"}.  List every index exactly once, "
                "best first.  Judge only whether the structure could carry the "
                "asked capability."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(
                {"intent": wanted.as_dict(), "candidates": brief},
                sort_keys=True,
                ensure_ascii=True,
            ),
        },
    ]
    out["llm_calls"] = 1
    try:
        answer = str(llm_fn(messages) or "")
    except Exception as exc:  # pragma: no cover - an offline model is the normal case
        out["notes"].append(
            f"the reasoning model did not answer, keeping the structural order "
            f"({type(exc).__name__})"
        )
        return out
    order = _parse_order(answer, len(ranked))
    if order is None:
        out["notes"].append(
            "the reasoning model gave no usable order, keeping the structural order"
        )
        return out
    out["candidates"] = [ranked[index] for index in order]
    out["llm_used"] = True
    out["notes"].append("ordered by the reasoning model from header facts")
    return out


def _parse_order(answer: str, count: int) -> Optional[List[int]]:
    """Read ``{"order": [...]}`` out of an answer that may be wrapped in prose."""
    start = answer.find("{")
    end = answer.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        body = json.loads(answer[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(body, Mapping):
        return None
    rows = body.get("order")
    if not isinstance(rows, (list, tuple)) or not rows:
        return None
    picked: List[int] = []
    for item in rows:
        try:
            index = int(item)
        except (TypeError, ValueError):
            continue
        if 0 <= index < count and index not in picked:
            picked.append(index)
    if not picked:
        return None
    picked.extend(index for index in range(count) if index not in picked)
    return picked
