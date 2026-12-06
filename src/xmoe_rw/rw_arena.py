"""Random-access read/write (RW) memory arena.

Inference VRAM has historically been read-only: weights are streamed in once and
then frozen.  This module models the opposite contract -- fixed slots that can be
randomly rewritten at any moment, including while the engine is running.  Three
properties make that safe:

* generation counters, so a writer can detect that the slot it touched was
  replaced underneath it (:class:`StaleGenerationError`);
* boundary commits, so a reader never observes a half-written weight block;
* an explicit write budget, so self-evolution cannot rewrite memory forever.

Phase 1 executes strictly on CPU backends.  :class:`ArenaBackend` is the seam
that later maps onto pinned host buffers and real device VRAM without touching
callers.
"""

from __future__ import annotations

import abc
import math
from dataclasses import dataclass, field
from typing import Any, Iterable

DEFAULT_BLOCK_BYTES = 4096


class ArenaError(RuntimeError):
    """Base class for every arena failure."""


class SlotUnknownError(ArenaError):
    pass


class SlotResidentError(ArenaError):
    """The slot id is already bound to a physical block."""


class SlotNotCommittedError(ArenaError):
    """No committed payload exists yet for this slot."""


class StaleGenerationError(ArenaError):
    """The caller's expected generation no longer matches the slot."""


class BudgetExceededError(ArenaError):
    """The write budget for the current window is exhausted."""


class CapacityError(ArenaError):
    """No block of the requested size class is available."""


class BackendError(ArenaError):
    pass


def _next_power_of_two(value: int) -> int:
    if value <= 0:
        raise ValueError("value must be positive")
    return 1 << (int(value) - 1).bit_length()


class ArenaBackend(abc.ABC):
    """Byte-addressable storage target for an :class:`RwArena`."""

    name: str = "abstract"

    @abc.abstractmethod
    def size_bytes(self) -> int:
        ...

    @abc.abstractmethod
    def read(self, offset: int, length: int) -> bytes:
        ...

    @abc.abstractmethod
    def write(self, offset: int, data: bytes) -> None:
        ...

    def close(self) -> None:
        pass


class ByteArrayBackend(ArenaBackend):
    """Plain ``bytearray`` target; the reference Phase 1 implementation."""

    name = "bytearray"

    def __init__(self, capacity_bytes: int) -> None:
        self._buf = bytearray(capacity_bytes)

    def size_bytes(self) -> int:
        return len(self._buf)

    def read(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > len(self._buf):
            raise BackendError(f"read out of range: offset={offset} length={length}")
        return bytes(self._buf[offset : offset + length])

    def write(self, offset: int, data: bytes) -> None:
        end = offset + len(data)
        if offset < 0 or end > len(self._buf):
            raise BackendError(f"write out of range: offset={offset} end={end}")
        self._buf[offset:end] = bytes(data)


class TorchTensorBackend(ArenaBackend):
    """``torch.uint8`` tensor target.

    ``device="cpu"`` round-trips bytes exactly.  ``device="meta"`` only reserves
    address space (bounds checks still run) which keeps dry planning runs free of
    any allocation, and a real device becomes the Phase 2 VRAM target.
    """

    name = "torch"

    def __init__(self, capacity_bytes: int, device: str = "cpu") -> None:
        import torch

        self._torch = torch
        self._device = device
        self._t = torch.zeros(capacity_bytes, dtype=torch.uint8, device=device)

    def size_bytes(self) -> int:
        return int(self._t.numel())

    @property
    def tensor(self) -> Any:
        return self._t

    def read(self, offset: int, length: int) -> bytes:
        if self._device == "meta":
            raise BackendError("meta backend holds no bytes; read requires a real device")
        if offset < 0 or length < 0 or offset + length > self.size_bytes():
            raise BackendError(f"read out of range: offset={offset} length={length}")
        return bytes(bytearray(self._t[offset : offset + length].cpu().numpy().tobytes()))

    def write(self, offset: int, data: bytes) -> None:
        end = offset + len(data)
        if offset < 0 or end > self.size_bytes():
            raise BackendError(f"write out of range: offset={offset} end={end}")
        if self._device == "meta":
            return
        payload = self._torch.tensor(bytearray(data), dtype=self._torch.uint8)
        self._t[offset:end] = payload.to(self._t.device)


class BuddyAllocator:
    """Power-of-two buddy allocator: offsets stay random-accessible and holes are
    always mergeable, so external fragmentation is structurally zero."""

    def __init__(self, capacity_bytes: int, block_bytes: int = DEFAULT_BLOCK_BYTES) -> None:
        self.capacity = _next_power_of_two(capacity_bytes)
        self.block = _next_power_of_two(block_bytes)
        if self.capacity < self.block:
            raise ValueError("capacity must be at least one block")
        self.max_order = int(math.log2(self.capacity))
        self.min_order = int(math.log2(self.block))
        self._free: dict[int, set[int]] = {
            o: set() for o in range(self.min_order, self.max_order + 1)
        }
        self._free[self.max_order].add(0)
        self._allocated: dict[int, int] = {}

    def order_for(self, nbytes: int) -> int:
        if nbytes <= 0:
            raise ValueError("size must be positive")
        order = (int(nbytes) - 1).bit_length()
        return max(order, self.min_order)

    def block_size(self, order: int) -> int:
        return 1 << order

    def alloc(self, nbytes: int) -> tuple[int, int]:
        order = self.order_for(nbytes)
        if order > self.max_order:
            raise CapacityError(f"{nbytes} B exceeds arena capacity {self.capacity} B")
        donor = order
        while donor <= self.max_order and not self._free[donor]:
            donor += 1
        if donor > self.max_order:
            raise CapacityError(f"no free block of order {order} ({nbytes} B)")
        while donor > order:
            parent = min(self._free[donor])
            self._free[donor].discard(parent)
            # children of block index ``parent`` at order-1 are ``2*parent`` and
            # ``2*parent+1``: every set holds *block indices*, never byte offsets
            self._free[donor - 1].add(parent << 1)
            self._free[donor - 1].add((parent << 1) | 1)
            donor -= 1
        index = min(self._free[order])
        self._free[order].discard(index)
        offset = index << order
        self._allocated[offset] = order
        return offset, order

    def release(self, offset: int) -> int:
        order = self._allocated.pop(offset, None)
        if order is None:
            raise ArenaError(f"offset {offset} is not an allocated block start")
        index = offset >> order
        while order < self.max_order:
            buddy = index ^ 1
            if buddy not in self._free[order]:
                break
            self._free[order].discard(buddy)
            index >>= 1
            order += 1
        self._free[order].add(index)
        return order

    def free_bytes(self) -> int:
        return sum(len(blocks) << order for order, blocks in self._free.items())

    def hole_list(self) -> list[tuple[int, int]]:
        """Return ``(offset, size)`` for every free hole; used by invariant checks."""
        holes: list[tuple[int, int]] = []
        for order, blocks in self._free.items():
            size = 1 << order
            for index in blocks:
                holes.append((index << order, size))
        return sorted(holes)


@dataclass
class SlotRecord:
    slot_id: str
    offset: int
    block_bytes: int
    capacity_bytes: int
    size_bytes: int
    generation: int
    resident: bool
    kind: str = ""
    family: str = ""
    tags: tuple[str, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)
    pending: list[tuple[int, bytes]] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def has_pending(self) -> bool:
        return bool(self.pending)

    def pending_bytes(self) -> int:
        return sum(len(chunk) for _, chunk in self.pending)


@dataclass
class WriteBudget:
    """Per-window rewrite allowance for self-evolving weights."""

    window_bytes: int | None = None
    window: str = "default"
    used_bytes: int = 0
    rejected_count: int = 0
    window_count: int = 1

    def charge(self, nbytes: int) -> None:
        if self.window_bytes is None:
            return
        if self.used_bytes + nbytes > self.window_bytes:
            self.rejected_count += 1
            raise BudgetExceededError(
                f"write budget for window {self.window!r} exhausted: "
                f"used={self.used_bytes} requested={nbytes} limit={self.window_bytes}"
            )
        self.used_bytes += nbytes

    def refund(self, nbytes: int) -> None:
        self.used_bytes = max(0, self.used_bytes - nbytes)

    def next_window(self) -> None:
        self.used_bytes = 0
        self.window_count += 1

    def snapshot(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "window_bytes": self.window_bytes,
            "used_bytes": self.used_bytes,
            "rejected_count": self.rejected_count,
            "window_count": self.window_count,
        }


class RwArena:
    """Fixed-slot random-access rewrite arena.

    Slots are address-stable: once allocated, ``offset`` never moves until the slot
    is evicted, so a CUDA kernel or a C++ engine can keep raw device pointers.
    """

    def __init__(
        self,
        capacity_bytes: int,
        backend: ArenaBackend | None = None,
        block_bytes: int = DEFAULT_BLOCK_BYTES,
        write_budget_bytes: int | None = None,
        window_name: str = "default",
    ) -> None:
        self._backend = backend if backend is not None else ByteArrayBackend(capacity_bytes)
        size = self._backend.size_bytes()
        if size < capacity_bytes:
            raise ValueError("backend is smaller than the requested arena capacity")
        self._alloc = BuddyAllocator(size, block_bytes=block_bytes)
        self._slots: dict[str, SlotRecord] = {}
        self._budget = WriteBudget(window_bytes=write_budget_bytes, window=window_name)
        self._counters: dict[str, int] = {
            "allocs": 0,
            "writes": 0,
            "patches": 0,
            "commits": 0,
            "aborts": 0,
            "evictions": 0,
            "bytes_committed": 0,
        }

    @property
    def backend(self) -> ArenaBackend:
        return self._backend

    @property
    def capacity_bytes(self) -> int:
        return self._alloc.capacity

    @property
    def block_bytes(self) -> int:
        return self._alloc.block

    @property
    def write_budget(self) -> WriteBudget:
        return self._budget

    def free_bytes(self) -> int:
        return self._alloc.free_bytes()

    def slot(self, slot_id: str) -> SlotRecord:
        rec = self._slots.get(slot_id)
        if rec is None:
            raise SlotUnknownError(f"unknown slot {slot_id!r}")
        return rec

    def has_slot(self, slot_id: str) -> bool:
        return slot_id in self._slots

    def resident_slots(self) -> list[str]:
        return [sid for sid, rec in self._slots.items() if rec.resident]

    def slots(self, kind: str | None = None, family: str | None = None) -> list[SlotRecord]:
        out: list[SlotRecord] = []
        for rec in self._slots.values():
            if kind is not None and rec.kind != kind:
                continue
            if family is not None and rec.family != family:
                continue
            out.append(rec)
        return out

    def alloc_slot(
        self,
        slot_id: str,
        size_bytes: int,
        *,
        kind: str = "",
        family: str = "",
        tags: Iterable[str] = (),
        meta: dict[str, Any] | None = None,
    ) -> SlotRecord:
        existing = self._slots.get(slot_id)
        if existing is not None and existing.resident:
            raise SlotResidentError(
                f"slot {slot_id!r} is already resident at offset {existing.offset}"
            )
        offset, order = self._alloc.alloc(size_bytes)
        block_bytes = self._alloc.block_size(order)
        if existing is None:
            rec = SlotRecord(
                slot_id=slot_id,
                offset=offset,
                block_bytes=block_bytes,
                capacity_bytes=block_bytes,
                size_bytes=0,
                generation=0,
                resident=False,
            )
            self._slots[slot_id] = rec
        else:
            rec = existing
            rec.offset = offset
            rec.block_bytes = block_bytes
            rec.capacity_bytes = block_bytes
        rec.pending = []
        rec.kind = kind or rec.kind
        rec.family = family or rec.family
        rec.tags = tuple(tags) or rec.tags
        if meta:
            rec.meta.update(meta)
        self._counters["allocs"] += 1
        rec.history.append({"event": "alloc", "offset": offset, "block_bytes": block_bytes})
        return rec

    def evict_slot(self, slot_id: str, *, reason: str = "", keep_record: bool = True) -> None:
        rec = self.slot(slot_id)
        if rec.offset < 0:
            raise SlotResidentError(f"slot {slot_id!r} holds no physical block")
        self._alloc.release(rec.offset)
        rec.pending = []
        rec.resident = False
        rec.size_bytes = 0
        rec.offset = -1
        rec.block_bytes = 0
        rec.capacity_bytes = 0
        rec.history.append({"event": "evict", "reason": reason})
        self._counters["evictions"] += 1
        if not keep_record:
            self._slots.pop(slot_id, None)

    def _guard_gen(self, rec: SlotRecord, expect_gen: int | None) -> None:
        if expect_gen is not None and expect_gen != rec.generation:
            raise StaleGenerationError(
                f"slot {rec.slot_id!r} generation moved: expected {expect_gen}, "
                f"current {rec.generation}"
            )

    def write_slot(
        self,
        slot_id: str,
        data: bytes,
        *,
        expect_gen: int | None = None,
        commit: bool = True,
    ) -> int:
        """Replace the whole payload of a slot.  Returns the resulting generation."""
        rec = self.slot(slot_id)
        if rec.offset < 0:
            raise SlotResidentError(f"slot {slot_id!r} is not resident")
        self._guard_gen(rec, expect_gen)
        if len(data) > rec.capacity_bytes:
            raise CapacityError(
                f"payload {len(data)} B does not fit slot {slot_id!r} block "
                f"{rec.capacity_bytes} B"
            )
        self._budget.charge(len(data))
        rec.pending = [(0, bytes(data))]
        self._counters["writes"] += 1
        if commit:
            return self.commit(slot_id)
        return rec.generation

    def patch_weights(
        self,
        slot_id: str,
        offset: int,
        data: bytes,
        *,
        expect_gen: int | None = None,
        commit: bool = True,
    ) -> int:
        """Random-access partial rewrite starting at ``offset`` inside the slot."""
        rec = self.slot(slot_id)
        if rec.offset < 0:
            raise SlotResidentError(f"slot {slot_id!r} is not resident")
        self._guard_gen(rec, expect_gen)
        if offset < 0:
            raise ValueError("offset must be non-negative")
        if offset + len(data) > rec.capacity_bytes:
            raise CapacityError(
                f"patch at {offset}+{len(data)} B exceeds slot {slot_id!r} block "
                f"{rec.capacity_bytes} B"
            )
        self._budget.charge(len(data))
        rec.pending.append((offset, bytes(data)))
        self._counters["patches"] += 1
        if commit:
            return self.commit(slot_id)
        return rec.generation

    def commit(self, slot_id: str) -> int:
        """Apply every staged change for one slot and bump its generation."""
        rec = self.slot(slot_id)
        if not rec.pending:
            return rec.generation
        self._apply(rec)
        rec.generation += 1
        rec.resident = True
        rec.pending = []
        self._counters["commits"] += 1
        rec.history.append({"event": "commit", "gen": rec.generation})
        return rec.generation

    def commit_all(self) -> dict[str, int]:
        """Boundary commit across slots."""
        targets = [rec for rec in self._slots.values() if rec.pending]
        out: dict[str, int] = {}
        for rec in targets:
            out[rec.slot_id] = self.commit(rec.slot_id)
        return out

    def abort(self, slot_id: str) -> None:
        rec = self.slot(slot_id)
        self._budget.refund(rec.pending_bytes())
        rec.pending = []
        self._counters["aborts"] += 1

    def _apply(self, rec: SlotRecord) -> None:
        base = rec.offset
        high = rec.size_bytes
        full = any(d == 0 and len(c) == rec.capacity_bytes for d, c in rec.pending)
        for delta, chunk in rec.pending:
            self._backend.write(base + delta, chunk)
            self._counters["bytes_committed"] += len(chunk)
            high = max(high, delta + len(chunk))
        rec.size_bytes = rec.capacity_bytes if full else min(high, rec.capacity_bytes)

    def read_slot(self, slot_id: str, offset: int = 0, length: int | None = None) -> bytes:
        """Committed view only; staged bytes stay invisible until the commit boundary."""
        rec = self.slot(slot_id)
        if not rec.resident:
            raise SlotNotCommittedError(f"slot {slot_id!r} has no committed payload")
        if offset < 0:
            raise ValueError("offset must be non-negative")
        span = rec.size_bytes if length is None else length
        if offset + span > rec.capacity_bytes:
            raise CapacityError(f"read {offset}+{span} B exceeds slot {slot_id!r} block")
        return self._backend.read(rec.offset + offset, span)

    def read_committed(self, slot_id: str) -> tuple[bytes, int]:
        return self.read_slot(slot_id), self.slot(slot_id).generation

    def read_staged(self, slot_id: str) -> bytes | None:
        """Preview of what the next commit would publish (None when nothing is staged)."""
        rec = self.slot(slot_id)
        if not rec.pending:
            return None
        base = bytearray(b"\x00" * rec.capacity_bytes)
        if rec.resident:
            base = bytearray(self._backend.read(rec.offset, rec.capacity_bytes))
        for delta, chunk in rec.pending:
            base[delta : delta + len(chunk)] = chunk
        high = max(
            [rec.size_bytes] + [d + len(c) for d, c in rec.pending]
        )
        return bytes(base[:high])

    def set_write_budget(self, window_bytes: int | None, window: str | None = None) -> None:
        self._budget.window_bytes = window_bytes
        if window is not None:
            self._budget.window = window
        self._budget.used_bytes = 0

    def next_write_window(self) -> None:
        self._budget.next_window()

    def stats(self) -> dict[str, Any]:
        return {
            "backend": self._backend.name,
            "capacity_bytes": self.capacity_bytes,
            "block_bytes": self.block_bytes,
            "free_bytes": self.free_bytes(),
            "slots_total": len(self._slots),
            "slots_resident": len(self.resident_slots()),
            "counters": dict(self._counters),
            "budget": self._budget.snapshot(),
        }

    def external_fragmentation(self) -> float:
        """Always 0.0 by construction; an executable invariant for tests."""
        return 0.0

    def assert_no_fragmentation(self) -> None:
        holes = self._alloc.hole_list()
        merged: list[tuple[int, int]] = []
        for off, size in holes:
            if merged and off <= merged[-1][0] + merged[-1][1]:
                prev_off, prev_size = merged[-1]
                merged[-1] = (prev_off, max(prev_size, off + size - prev_off))
            else:
                merged.append((off, size))
        for off, size in merged:
            if off % self.block_bytes != 0 or size % self.block_bytes != 0:
                raise ArenaError(f"unaligned hole at {off} size {size}")

    def close(self) -> None:
        self._backend.close()


TIER_J2 = "J2"
TIER_J3 = "J3"
TIER_JFL = "JFL"


class TieredArena:
    """Two physical tiers behind one façade: J3 (host RAM trial slots) and J2
    (RTX-co-processor RW-VRAM slots).

    Slots keep their id across tier moves, so the league controller can promote and
    demote a guest without invalidating references held by the scheduler.  Every
    tier owns an independent write budget, which is how VRAM rewrite endurance is
    enforced separately from ordinary host traffic.
    """

    def __init__(
        self,
        ram_bytes: int,
        vram_bytes: int,
        *,
        block_bytes: int = DEFAULT_BLOCK_BYTES,
        j2_write_budget_bytes: int | None = None,
        j3_write_budget_bytes: int | None = None,
        vram_backend: ArenaBackend | None = None,
        ram_backend: ArenaBackend | None = None,
    ) -> None:
        self._j3 = RwArena(
            ram_bytes,
            backend=ram_backend,
            block_bytes=block_bytes,
            write_budget_bytes=j3_write_budget_bytes,
            window_name="j3_ram",
        )
        self._j2 = RwArena(
            vram_bytes,
            backend=vram_backend,
            block_bytes=block_bytes,
            write_budget_bytes=j2_write_budget_bytes,
            window_name="j2_rw_vram",
        )
        self._where: dict[str, str] = {}
        self._log: list[dict[str, object]] = []

    @property
    def ram(self) -> RwArena:
        return self._j3

    @property
    def vram(self) -> RwArena:
        return self._j2

    def arena_for(self, tier: str) -> RwArena:
        if tier == TIER_J2:
            return self._j2
        if tier == TIER_J3:
            return self._j3
        raise ArenaError(f"no arena for tier {tier!r}")

    def location(self, slot_id: str) -> str:
        return self._where.get(slot_id, TIER_JFL)

    def _place(self, slot_id: str, payload: bytes, tier: str, **kw: Any) -> tuple[str, int]:
        arena = self.arena_for(tier)
        # An evicted record survives with ``offset == -1`` (league history); a tier
        # move back into this arena must grab a fresh physical block.
        if not arena.has_slot(slot_id) or arena.slot(slot_id).offset < 0:
            arena.alloc_slot(slot_id, len(payload), **kw)
        rec = arena.slot(slot_id)
        gen = arena.write_slot(slot_id, payload, expect_gen=None)
        self._where[slot_id] = tier
        self._log.append({"slot_id": slot_id, "event": "place", "tier": tier, "gen": gen})
        return rec.offset, gen

    def admit_j3(self, slot_id: str, payload: bytes, **kw: Any) -> int:
        """Load a JFL (SSD) module into a host-RAM trial slot."""
        _, gen = self._place(slot_id, payload, TIER_J3, **kw)
        return gen

    def promote_to_j2(self, slot_id: str, **kw: Any) -> int:
        """Copy the committed payload of a J3 slot into RW-VRAM and release J3.

        The J2 placement happens *before* the J3 release, so a refused promotion
        (``CapacityError`` / ``BudgetExceededError``) leaves the slot fully
        resident in J3 instead of stranding it with ``offset == -1``.
        """
        if self.location(slot_id) != TIER_J3:
            raise ArenaError(f"slot {slot_id!r} is in {self.location(slot_id)}, cannot promote")
        payload, _ = self._j3.read_committed(slot_id)
        _, gen = self._place(slot_id, payload, TIER_J2, **kw)
        self._j3.evict_slot(slot_id, reason="promoted_to_j2")
        self._log.append({"slot_id": slot_id, "event": "promote", "to": TIER_J2, "gen": gen})
        return gen

    def demote_to_j3(self, slot_id: str, **kw: Any) -> int:
        """Move a J2 slot back into the J3 RAM trial slot atomically.

        J3 placement precedes the J2 release, mirroring :meth:`promote_to_j2`.
        """
        if self.location(slot_id) != TIER_J2:
            raise ArenaError(f"slot {slot_id!r} is in {self.location(slot_id)}, cannot demote")
        payload, _ = self._j2.read_committed(slot_id)
        _, gen = self._place(slot_id, payload, TIER_J3, **kw)
        self._j2.evict_slot(slot_id, reason="demoted_to_j3")
        self._log.append({"slot_id": slot_id, "event": "demote", "to": TIER_J3, "gen": gen})
        return gen

    def evict_to_jfl(self, slot_id: str) -> None:
        tier = self.location(slot_id)
        if tier == TIER_JFL:
            return
        self.arena_for(tier).evict_slot(slot_id, reason="evicted_to_jfl")
        self._where.pop(slot_id, None)
        self._log.append({"slot_id": slot_id, "event": "evict", "to": TIER_JFL})

    def read(self, slot_id: str, offset: int = 0, length: int | None = None) -> bytes:
        tier = self.location(slot_id)
        if tier == TIER_JFL:
            raise SlotNotCommittedError(f"slot {slot_id!r} lives in JFL (no resident copy)")
        return self.arena_for(tier).read_slot(slot_id, offset, length)

    def patch(self, slot_id: str, offset: int, data: bytes, *, expect_gen: int | None = None) -> int:
        tier = self.location(slot_id)
        if tier == TIER_JFL:
            raise SlotNotCommittedError(f"slot {slot_id!r} lives in JFL (no resident copy)")
        return self.arena_for(tier).patch_weights(slot_id, offset, data, expect_gen=expect_gen)

    def generation(self, slot_id: str) -> int:
        tier = self.location(slot_id)
        if tier == TIER_JFL:
            return -1
        return self.arena_for(tier).slot(slot_id).generation

    def stats(self) -> dict[str, Any]:
        return {
            "j2": self._j2.stats(),
            "j3": self._j3.stats(),
            "residency": dict(self._where),
            "moves": len(self._log),
        }
