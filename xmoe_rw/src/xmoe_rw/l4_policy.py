"""Unified L4 (JFL / NVMe) demand-load and clean-drop policy.

One mechanism answers both questions the engine keeps hitting:

* how a *base-vessel* weight comes back after its L2 bank was freed, and
* how a *foreign* part (an SDXL block in a ``.safetensors``, a future GGUF of
  another MoE) is pulled in the moment an associative hit names it.

Both are described by one immutable ``L4SourceRef`` -- file, format, absolute
payload offset, byte count, dtype / quantization -- so L4 is a page table over
original checkpoints, never a scratch area.  Two rules are structural:

* ``dirty=False`` (immutable weights: anchor MoE experts, SDXL UNet / VAE
  blocks, foreign parts): falling to L4 is a **clean drop** -- no stash copy is
  made at all, ``cudaFree`` / ``madvise(MADV_DONTNEED)`` release the bytes and
  **zero bytes are written to disk**.  Firing reads straight back from the
  original file, at page-cache speed while its pages survive;
* ``dirty=True`` (self-rewritten RW deltas: the bridge, the bidirectional
  LoRA): clean drop is refused.  Such a block stays resident in L3 and must be
  flushable to its single ``iface.safetensors`` before anything releases it.

No anonymous swap and no spill file (an earlier ``*_YIELD_DIR`` idea) is used
anywhere: the original checkpoint *is* the backing store.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import re
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from .league import Tier

KIB = 1024
MIB = 1024 * KIB
GIB = 1024 * MIB

#: how a page table reports the file it points at when a report is written
#: (the local directory never lands in a report; only the knob does)
PATH_KNOB_ENV = "XMOE_L4_PATH_KNOB"

MADV_DONTNEED = 4

#: ``${NAME}`` stands in for a real file path inside a report, so nothing local
#: is ever written down; the reader resolves it from the environment.
_KNOB_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")


def expand_path_knob(path: str | Path) -> str:
    """Resolve ``${NAME}`` to ``os.environ[NAME]``; anything else passes through."""
    text = str(path or "")
    match = _KNOB_RE.match(text.strip())
    if not match:
        return text
    named = str(os.environ.get(match.group(1), "") or "")
    if not named:
        raise L4SourceMissingError(
            f"path knob ${{{match.group(1)}}} is not set: pass the checkpoint "
            "path in the environment instead of baking it into a report"
        )
    return named


def display_path(path: str | Path) -> str:
    """A report-safe name: the file name, never the directory it lives in."""
    try:
        return Path(expand_path_knob(path)).name
    except L4SourceMissingError:
        return Path(str(path)).name


class L4Format(str, Enum):
    GGUF = "gguf"
    SAFETENSORS = "safetensors"

    @classmethod
    def parse(cls, value: Any) -> "L4Format":
        if isinstance(value, cls):
            return value
        text = str(value or "").strip().lower().replace("-", "_")
        if text in ("safetensors", "st", "pt_st", "ckpt"):
            return cls.SAFETENSORS
        if text in ("gguf",):
            return cls.GGUF
        raise ValueError(f"unknown L4 source format: {value!r}")

    @classmethod
    def for_path(cls, path: str | Path) -> "L4Format":
        suffix = Path(str(path)).suffix.lower()
        if suffix in (".safetensors", ".st"):
            return cls.SAFETENSORS
        if suffix in (".gguf", ".split"):
            return cls.GGUF
        raise ValueError(f"cannot tell the L4 format from the name of {Path(str(path)).name!r}")


class L4Role(str, Enum):
    #: the anchor's own MoE expert (immutable: GGUF rows of the base vessel)
    ANCHOR_EXPERT = "anchor_expert"
    #: a foreign text MoE expert (gpt-oss ...)
    TEXT_MOE = "text_moe"
    #: a foreign dense FFN layer
    DENSE_FFN = "dense_ffn"
    #: one SDXL UNet / VAE rendering block
    VISION_BLOCK = "vision_block"
    #: the RW deltas themselves (the single bidirectional interface LoRA)
    IF_LORA = "if_lora"

    @classmethod
    def parse(cls, value: Any) -> "L4Role":
        if isinstance(value, cls):
            return value
        text = str(value or "").strip().lower().replace("-", "_")
        for member in cls:
            if member.value == text:
                return member
        raise ValueError(f"unknown L4 role: {value!r}")


#: roles whose bytes are immutable and therefore clean-droppable
IMMUTABLE_ROLES = frozenset(
    {L4Role.ANCHOR_EXPERT, L4Role.TEXT_MOE, L4Role.DENSE_FFN, L4Role.VISION_BLOCK}
)


class L4PolicyError(RuntimeError):
    """Base class for every L4 policy failure."""


class CleanDropRefusedError(L4PolicyError):
    """A dirty block may not be clean-dropped; it must be flushed first."""


class L4SourceMissingError(L4PolicyError):
    """The original checkpoint a ref points at is not readable."""


# --------------------------------------------------------------------------- madvise
_madvise = None
_madvise_failed = False


def _libc_madvise() -> Any:
    global _madvise, _madvise_failed
    if _madvise is None and not _madvise_failed:
        try:
            lib = ctypes.CDLL(None)
            fn = lib.madvise
            fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            fn.restype = ctypes.c_int
            _madvise = fn
        except Exception:  # pragma: no cover - platform without madvise
            _madvise_failed = True
            _madvise = False
    return _madvise or None


def madvise_dont_need(view: memoryview | bytearray | bytes, *, nbytes: int | None = None) -> bool:
    """Ask the kernel to drop the pages behind ``view``; best effort, never fatal.

    Only a page-aligned mapping (an ``mmap`` of a file, or a fresh allocation)
    can actually be reclaimed; a small heap object simply becomes garbage, and
    the accounting still reports the bytes as released.
    """
    fn = _libc_madvise()
    if fn is None:
        return False
    try:
        want = len(view) if nbytes is None else min(int(nbytes), len(view))
        if want <= 0:
            return False
        buf = (ctypes.c_char * want).from_buffer(view) if isinstance(view, bytearray) else None
        if buf is None:
            return False
        return fn(ctypes.addressof(buf), want, MADV_DONTNEED) == 0
    except Exception:
        return False


# --------------------------------------------------------------------------- source ref
@dataclass(frozen=True)
class L4SourceRef:
    """Where one block's bytes live in an original checkpoint (read-only)."""

    block_id: str
    key: str
    path: str
    fmt: L4Format
    offset: int
    nbytes: int
    dtype: str = ""
    dims: tuple[int, ...] = ()
    quant: str = ""

    def __post_init__(self) -> None:
        if not self.block_id:
            raise L4PolicyError("an L4 source ref needs a block_id")
        if not self.key:
            raise L4PolicyError("an L4 source ref needs a key")
        if not self.path:
            raise L4PolicyError(
                f"block {self.block_id!r} has no source path: pass it as a CLI argument "
                "or an environment knob, never bake a local path in"
            )
        if int(self.offset) < 0 or int(self.nbytes) < 0:
            raise L4PolicyError(f"block {self.block_id!r} has a negative byte range")
        object.__setattr__(self, "fmt", L4Format.parse(self.fmt))
        object.__setattr__(self, "offset", int(self.offset))
        object.__setattr__(self, "nbytes", int(self.nbytes))

    @property
    def end(self) -> int:
        return int(self.offset) + int(self.nbytes)

    @property
    def quantization(self) -> str:
        return self.quant or self.dtype

    def as_dict(self, *, knob: str | None = None) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "key": self.key,
            "path": self.redacted_path(knob=knob),
            "format": self.fmt.value,
            "offset": int(self.offset),
            "nbytes": int(self.nbytes),
            "dtype": self.dtype,
            "dims": [int(d) for d in self.dims],
            "quant": self.quantization,
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> "L4SourceRef":
        return cls(
            block_id=str(row["block_id"]),
            key=str(row["key"]),
            path=str(row["path"]),
            fmt=L4Format.parse(row.get("format")),
            offset=int(row.get("offset", 0)),
            nbytes=int(row.get("nbytes", 0)),
            dtype=str(row.get("dtype", "") or ""),
            dims=tuple(int(d) for d in (row.get("dims") or ())),
            quant=str(row.get("quant", "") or ""),
        )

    def redacted_path(self, *, knob: str | None = None) -> str:
        """The file name only, or ``$KNOB`` when a knob name is available."""
        named = knob or os.environ.get(PATH_KNOB_ENV, "") or ""
        if named:
            return f"${{{named}}}"
        return Path(self.path).name


class MmapSource:
    """Cached read-only mappings: reads stay in the page cache, RAM stays free."""

    def __init__(self) -> None:
        self._maps: dict[str, tuple[Any, int]] = {}
        self.read_bytes = 0
        self.opens = 0

    def read(self, ref: L4SourceRef) -> bytes:
        view = self.view(ref)
        self.read_bytes += int(ref.nbytes)
        return bytes(view)

    def view(self, ref: L4SourceRef) -> memoryview:
        handle, size = self._handle(ref.path)
        end = ref.end
        if end > size:
            raise L4SourceMissingError(
                f"block {ref.block_id!r} reads [{ref.offset}, {end}) of "
                f"{display_path(ref.path)}, which is only {size} bytes"
            )
        base = handle[ref.offset:end]
        return memoryview(base)

    def _handle(self, path: str) -> tuple[Any, int]:
        resolved = expand_path_knob(path)
        row = self._maps.get(resolved)
        if row is not None:
            return row
        try:
            size = os.path.getsize(resolved)
        except OSError as exc:
            raise L4SourceMissingError(f"cannot stat {display_path(path)}: {exc}") from exc
        try:
            fd = os.open(resolved, os.O_RDONLY)
        except OSError as exc:
            raise L4SourceMissingError(f"cannot open {display_path(path)}: {exc}") from exc
        try:
            mapping = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        except (OSError, ValueError) as exc:
            os.close(fd)
            raise L4SourceMissingError(f"cannot map {Path(path).name}: {exc}") from exc
        self.opens += 1
        self._maps[resolved] = (mapping, size)
        return self._maps[resolved]

    def close(self) -> None:
        for mapping, _size in self._maps.values():
            try:
                mapping.close()
            except Exception:  # pragma: no cover - best effort
                pass
        self._maps.clear()

    def __enter__(self) -> "MmapSource":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def relabel_block_id(
    refs: Iterable[L4SourceRef],
    block_id: str,
) -> list[L4SourceRef]:
    """Re-tag source refs with the tier-managed block that owns them.

    A tensor index names tensors; the league manages blocks, and one block may
    own many tensors.  Regrouping therefore has to rewrite the tag, otherwise
    the same bytes would be claimed by two different owners and the invariant
    checker would report a foreign ref on every re-registration.
    """
    want = str(block_id)
    out: list[L4SourceRef] = []
    for ref in refs:
        out.append(ref if ref.block_id == want else replace(ref, block_id=want))
    return out


def read_ref_payload(ref: L4SourceRef, source: MmapSource | None = None) -> bytes:
    """Unified L4 demand read: the ref's own byte range, nothing else."""
    own = source is None
    src = source or MmapSource()
    try:
        return src.read(ref)
    finally:
        if own:
            src.close()


# --------------------------------------------------------------------------- block record
@dataclass
class L4BlockRecord:
    """One tier-managed block seen from L4: its origin, and whether it is dirty."""

    block_id: str
    role: L4Role
    refs: tuple[L4SourceRef, ...] = ()
    #: RW deltas (bridge / bidirectional LoRA) may never be clean-dropped
    dirty: bool = False
    #: where the block lives right now (J1 / J2 / J3 / JFL)
    tier: Tier = Tier.JFL
    #: RW deltas that are not byte-identical to any ref live in host RAM
    l3_resident: bool = False
    resident_bytes_override: int | None = None
    drop_count: int = 0
    load_count: int = 0
    history: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.role = L4Role.parse(self.role)
        self.refs = tuple(self.refs)
        for ref in self.refs:
            if ref.block_id != self.block_id:
                raise L4PolicyError(
                    f"ref {ref.key!r} belongs to block {ref.block_id!r}, not {self.block_id!r}"
                )

    @property
    def clean_droppable(self) -> bool:
        return not self.dirty and self.role in IMMUTABLE_ROLES and bool(self.refs)

    @property
    def resident_bytes(self) -> int:
        if self.resident_bytes_override is not None:
            return int(self.resident_bytes_override)
        return sum(int(ref.nbytes) for ref in self.refs)

    @property
    def source_format(self) -> str:
        formats = {ref.fmt.value for ref in self.refs}
        if len(formats) == 1:
            return formats.pop()
        return "+".join(sorted(formats)) if formats else ""

    def as_dict(self, *, knob: str | None = None) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "role": self.role.value,
            "dirty": bool(self.dirty),
            "tier": self.tier.value,
            "clean_droppable": bool(self.clean_droppable),
            "resident_bytes": int(self.resident_bytes),
            "l3_resident": bool(self.l3_resident),
            "format": self.source_format,
            "refs": [ref.as_dict(knob=knob) for ref in self.refs],
            "drops": int(self.drop_count),
            "loads": int(self.load_count),
        }


# --------------------------------------------------------------------------- page table
class L4PageTable:
    """L4 as a page table over original checkpoints: fire = read, fall = drop."""

    def __init__(
        self,
        *,
        source: MmapSource | None = None,
        path_knob: str | None = None,
        flush_hook: Callable[[str, "L4BlockRecord"], int] | None = None,
    ) -> None:
        self.source = source or MmapSource()
        self.path_knob = path_knob
        self._blocks: dict[str, L4BlockRecord] = {}
        self._flush_hook = flush_hook
        #: clean drops never write; only an explicit interface flush may
        self.disk_write_bytes = 0
        self.vram_release_bytes = 0
        self.ram_release_bytes = 0
        self.load_bytes = 0
        self.loads = 0
        self.drops = 0
        self.spill_file_writes = 0
        self._clock = 0

    # ------------------------------------------------------------------ registration
    def register(
        self,
        block_id: str,
        refs: Iterable[L4SourceRef] | L4SourceRef | None,
        *,
        role: Any = L4Role.TEXT_MOE,
        dirty: bool = False,
        tier: Tier = Tier.JFL,
        resident_bytes: int | None = None,
    ) -> L4BlockRecord:
        row = self._blocks.get(block_id)
        if row is None:
            row = L4BlockRecord(
                block_id=block_id,
                role=L4Role.parse(role),
                refs=tuple(refs if isinstance(refs, Iterable) else ()),
                dirty=bool(dirty),
                tier=tier,
            )
            self._blocks[block_id] = row
        else:
            row.refs = tuple(refs if isinstance(refs, Iterable) else ())
            row.role = L4Role.parse(role)
        if resident_bytes is not None:
            row.resident_bytes_override = int(resident_bytes)
        if row.dirty:
            row.l3_resident = True
        row.history.append(f"register@{self._clock}:{row.tier.value}")
        return row

    def block(self, block_id: str) -> L4BlockRecord:
        try:
            return self._blocks[block_id]
        except KeyError as exc:
            raise L4PolicyError(f"unknown L4 block {block_id!r}") from exc

    def blocks(self, *, role: Any = None, dirty: bool | None = None) -> list[L4BlockRecord]:
        want_role = None if role is None else L4Role.parse(role)
        return [
            row
            for row in self._blocks.values()
            if (want_role is None or row.role is want_role)
            and (dirty is None or bool(row.dirty) is bool(dirty))
        ]

    def refs(self, *, role: Any = None) -> list[L4SourceRef]:
        out: list[L4SourceRef] = []
        for row in self.blocks(role=role):
            out.extend(row.refs)
        return out

    def set_flush_hook(self, hook: Callable[[str, "L4BlockRecord"], int] | None) -> None:
        """``hook(target_path, record) -> bytes_written``; one file, no sidecars."""
        self._flush_hook = hook

    def mark_dirty(self, block_id: str, *, reason: str = "rw_update") -> L4BlockRecord:
        row = self.block(block_id)
        row.dirty = True
        row.l3_resident = True
        row.history.append(f"dirty@{self._clock}:{reason}")
        return row

    def mark_clean(self, block_id: str, *, reason: str = "flushed") -> L4BlockRecord:
        row = self.block(block_id)
        row.dirty = False
        row.l3_resident = False
        row.history.append(f"clean@{self._clock}:{reason}")
        return row

    def note_tier(self, block_id: str, tier: Tier) -> L4BlockRecord:
        row = self.block(block_id)
        row.tier = tier
        return row

    # ------------------------------------------------------------------------ firing
    def demand_read(
        self,
        block_id: str,
        *,
        into: Tier = Tier.J2,
        clock: Callable[[], float] = time.perf_counter,
    ) -> tuple[list[memoryview], int, float]:
        """Read a block's refs straight out of the original checkpoint.

        This is the single read path for both "the base vessel expert whose L2
        bank was freed comes back" and "a foreign part is named by an
        associative hit": one ``L4SourceRef`` list, one mmap-backed view per
        ref, no staging file.  Returns the views plus the byte count and the
        elapsed seconds so the caller can place them into an L2 bank or L3.
        """
        row = self.block(block_id)
        if into.rank > Tier.J3.rank:
            raise L4PolicyError(f"{into.value} is not a place to run a fired block")
        began = clock()
        views = [self.source.view(ref) for ref in row.refs]
        nbytes = sum(len(view) for view in views)
        took = max(0.0, float(clock() - began))
        row.load_count += 1
        row.tier = into
        row.l3_resident = bool(row.dirty)
        self.load_bytes += nbytes
        self.loads += 1
        return views, int(nbytes), took

    def fire(
        self,
        block_id: str,
        *,
        into: Tier = Tier.J2,
        page_cache_hint_bytes: int = 4 * GIB,
        clock: Callable[[], float] = time.perf_counter,
    ) -> dict[str, Any]:
        """Demand-load: read the refs straight into ``into`` (L2 bank or L3)."""
        row = self.block(block_id)
        _views, nbytes, took = self.demand_read(block_id, into=into, clock=clock)
        return {
            "action": "demand_load",
            "block_id": block_id,
            "role": row.role.value,
            "into": into.value,
            "format": row.source_format,
            "bytes_read": int(nbytes),
            "read_ms": round(took * 1000.0, 6),
            "effective_gib_per_s": round(nbytes / GIB / took, 3) if took > 0 else None,
            "page_cache_hint_bytes": int(page_cache_hint_bytes),
            "disk_write_bytes": 0,
            "refs": len(row.refs),
        }

    # ------------------------------------------------------------------- falling down
    def drop_to_l4(
        self,
        block_id: str,
        *,
        from_tier: Tier | None = None,
        release_callback: Callable[[L4BlockRecord], tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        """Clean drop: free the resident copy without writing a single byte.

        ``release_callback`` is where the caller does the real ``cudaFree`` /
        buffer release and reports ``(vram_bytes, ram_bytes)``; the table only
        ever records the arithmetic, so a dirty block that would need a stash
        raises before anything is released.
        """
        row = self.block(block_id)
        if row.dirty:
            raise CleanDropRefusedError(
                f"block {block_id!r} holds RW deltas (dirty): clean drop is forbidden, "
                "flush it to its single .safetensors first"
            )
        if not row.refs:
            raise CleanDropRefusedError(
                f"block {block_id!r} has no L4SourceRef: nothing can read it back, "
                "so its bytes may not be dropped"
            )
        if row.role not in IMMUTABLE_ROLES:
            raise CleanDropRefusedError(
                f"block {block_id!r} has role {row.role.value}: only immutable "
                "source-backed weights may be clean-dropped"
            )
        origin = from_tier or row.tier
        vram = ram = 0
        if release_callback is not None:
            vram, ram = (int(v) for v in release_callback(row))
        else:
            vram, ram = (row.resident_bytes, 0) if row.tier is Tier.J2 else (0, row.resident_bytes)
        self.vram_release_bytes += vram
        self.ram_release_bytes += ram
        row.drop_count += 1
        row.tier = Tier.JFL
        row.l3_resident = False
        self.drops += 1
        self._clock += 1
        return {
            "action": "clean_drop",
            "block_id": block_id,
            "role": row.role.value,
            "from": origin.value,
            "to": Tier.JFL.value,
            "vram_release_bytes": int(vram),
            "ram_release_bytes": int(ram),
            "disk_write_bytes": 0,
            "stash_bytes": 0,
            "refill": "from_source_on_next_fire",
        }

    def flush_dirty(self, block_id: str, *, target: str) -> dict[str, Any]:
        """Write the RW deltas out as one ``.safetensors`` (no sidecar files)."""
        row = self.block(block_id)
        if not row.dirty:
            return {"action": "flush", "block_id": block_id, "skipped": True, "bytes": 0}
        if not str(target).endswith(".safetensors"):
            raise L4PolicyError(f"the interface model must be one .safetensors file, got {Path(str(target)).name!r}")
        if self._flush_hook is None:
            raise CleanDropRefusedError(
                f"block {block_id!r} is dirty but the table has no flush hook: "
                "refusing to lose the RW deltas"
            )
        wrote = int(self._flush_hook(str(target), row))
        self.disk_write_bytes += wrote
        row.dirty = False
        row.l3_resident = False
        row.history.append(f"flush@{self._clock}:{Path(str(target)).name}")
        return {
            "action": "flush",
            "block_id": block_id,
            "target": Path(str(target)).name,
            "bytes": int(wrote),
            "single_file": True,
        }

    # -------------------------------------------------------------------- accounting
    def invariants(self) -> list[str]:
        problems: list[str] = []
        for row in self._blocks.values():
            if row.dirty and not row.l3_resident:
                problems.append(
                    f"block {row.block_id!r} is dirty but not resident in L3: "
                    "the RW deltas would be lost"
                )
            if row.dirty and row.refs and self._flush_hook is None:
                problems.append(
                    f"block {row.block_id!r} is dirty with no flush hook registered"
                )
            for ref in row.refs:
                if ref.block_id != row.block_id:
                    problems.append(f"block {row.block_id!r} carries a ref of {ref.block_id!r}")
        if self.spill_file_writes:
            problems.append(
                f"{self.spill_file_writes} spill-file writes: L4 must page from original "
                "checkpoints only, never from anonymous swap"
            )
        return problems

    def assert_invariants(self) -> None:
        problems = self.invariants()
        if problems:
            raise L4PolicyError("; ".join(problems))

    def stats(self) -> dict[str, Any]:
        return {
            "blocks": len(self._blocks),
            "dirty_blocks": sum(1 for row in self._blocks.values() if row.dirty),
            "loads": int(self.loads),
            "load_bytes": int(self.load_bytes),
            "drops": int(self.drops),
            "vram_release_bytes": int(self.vram_release_bytes),
            "ram_release_bytes": int(self.ram_release_bytes),
            "disk_write_bytes": int(self.disk_write_bytes),
            "spill_file_writes": int(self.spill_file_writes),
            "mmap_opens": int(self.source.opens),
            "clean": not self.invariants(),
        }

    def as_dict(self, *, knob: str | None = None) -> dict[str, Any]:
        named = knob or self.path_knob
        return {
            "stats": self.stats(),
            "blocks": [
                row.as_dict(knob=named) for row in sorted(self._blocks.values(), key=lambda r: r.block_id)
            ],
        }


# --------------------------------------------------------------------- audit -> table
def refs_from_safetensors_header(
    header: Any,
    *,
    path: str | Path,
    block_id_of: Callable[[str], str] | None = None,
    names: Iterable[str] | None = None,
    fmt: L4Format = L4Format.SAFETENSORS,
) -> list[L4SourceRef]:
    """Turn a parsed ``.safetensors`` index into L4 source refs."""
    entries = getattr(header, "tensors", None)
    if entries is None:
        entries = getattr(header, "entries", None)
    if entries is None:
        raise L4PolicyError("expected a parsed safetensors header with .tensors")
    wanted = None if names is None else {str(n) for n in names}
    out: list[L4SourceRef] = []
    for entry in entries:
        name = str(entry.name)
        if wanted is not None and name not in wanted:
            continue
        # the index-declared range is authoritative even for a dtype we cannot size
        declared = int(getattr(entry, "length", 0) or 0) or (
            int(entry.end) - int(entry.begin)
        )
        nbytes = int(entry.payload_bytes() or declared or 0)
        block_id = block_id_of(name) if block_id_of is not None else name
        out.append(
            L4SourceRef(
                block_id=block_id,
                key=name,
                path=str(path),
                fmt=fmt,
                offset=int(entry.begin),
                nbytes=nbytes,
                dtype=str(entry.dtype),
                dims=tuple(int(d) for d in (getattr(entry, "shape", ()) or ())),
            )
        )
    return out


def refs_from_gguf_header(
    header: Any,
    *,
    path: str | Path,
    block_id_of: Callable[[str], str] | None = None,
    names: Iterable[str] | None = None,
) -> list[L4SourceRef]:
    """Turn a parsed GGUF tensor table into L4 source refs."""
    infos = getattr(header, "tensors", None)
    if infos is None:
        raise L4PolicyError("expected a parsed GGUF header with .tensors")
    wanted = None if names is None else {str(n) for n in names}
    out: list[L4SourceRef] = []
    for info in infos:
        name = str(info.name)
        if wanted is not None and name not in wanted:
            continue
        block_id = block_id_of(name) if block_id_of is not None else name
        out.append(
            L4SourceRef(
                block_id=block_id,
                key=name,
                path=str(path),
                fmt=L4Format.GGUF,
                offset=int(info.offset),
                nbytes=int(info.payload_bytes() or getattr(info, "nbytes", 0) or 0),
                dtype=str(getattr(info, "type_name", "") or ""),
                dims=tuple(int(d) for d in (getattr(info, "dims", ()) or ())),
                quant=str(getattr(info, "type_name", "") or ""),
            )
        )
    return out


def l4_refs_from_audit_report(
    report: Mapping[str, Any],
    *,
    path: str | Path | None = None,
) -> list[L4SourceRef]:
    """Convert an ``audit_ssd_index`` row (with ``l4_refs``) into source refs.

    The audit tool's index and this page table are the same information seen
    from two sides: ``--include-refs`` makes the audit emit the byte ranges, and
    this function feeds them straight to :class:`L4PageTable`.
    """
    rows = report.get("l4_refs") or []
    fallback = str(path or "") or str(report.get("source_path") or report.get("path") or "")
    out: list[L4SourceRef] = []
    for row in rows:
        item = dict(row)
        if path:
            item["path"] = str(path)
        elif "path" not in item or not item["path"]:
            item["path"] = fallback
        if "block_id" not in item:
            item["block_id"] = str(item.get("key", ""))
        item.setdefault("format", report.get("format", ""))
        out.append(L4SourceRef.from_dict(item))
    return out


def page_table_from_refs(
    refs: Sequence[L4SourceRef],
    *,
    role: Any = L4Role.TEXT_MOE,
    dirty: bool = False,
    tier: Tier = Tier.JFL,
    source: MmapSource | None = None,
    path_knob: str | None = None,
    group_by_key: Callable[[L4SourceRef], str] | None = None,
) -> L4PageTable:
    """Group refs into one page table: by tensor by default, per block otherwise."""
    table = L4PageTable(source=source, path_knob=path_knob)
    grouped: dict[str, list[L4SourceRef]] = {}
    for ref in refs:
        key = group_by_key(ref) if group_by_key is not None else ref.block_id
        grouped.setdefault(key, []).append(ref)
    for block_id, rows in grouped.items():
        table.register(block_id, relabel_block_id(rows, block_id), role=role, dirty=dirty, tier=tier)
    return table


__all__ = [
    "CleanDropRefusedError",
    "GIB",
    "IMMUTABLE_ROLES",
    "L4BlockRecord",
    "L4Format",
    "L4PageTable",
    "L4PolicyError",
    "L4Role",
    "L4SourceMissingError",
    "PATH_KNOB_ENV",
    "display_path",
    "expand_path_knob",
    "L4SourceRef",
    "MIB",
    "MmapSource",
    "madvise_dont_need",
    "page_table_from_refs",
    "read_ref_payload",
    "relabel_block_id",
    "refs_from_gguf_header",
    "refs_from_safetensors_header",
    "l4_refs_from_audit_report",
]
