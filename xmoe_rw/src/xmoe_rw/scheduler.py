"""RTX co-processor arbitration for the J2 tier.

The helper GPU in this rig sits beside the Qwen anchor stack and is roughly 95 %
idle during an ordinary conversation.  Instead of letting that idle time rot, the
scheduler gives it exactly three jobs and one arbiter:

* ``CO_EVOLVE_IDLE``        -- background self-evolution inside the idle slice;
* ``CROSS_MOE_EXEC``        -- run a guest MoE / Dense fragment that got fished up
  out of the JFL warehouse by an anchor firing trace;
* ``DIRECT_MULTIMODAL_GEN`` -- render an image while the anchor keeps its language
  experts resident, then hand the GPU straight back.

Two invariants are enforced structurally rather than by convention:

1. anchor-resident bytes are *pinned*: no job may expand into them, so language
   quality never pays for an image render;
2. preemption only happens on step boundaries, so a weight payload is never read
   while another writer is mid-block.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable

GIB = 1024**3


class SchedulerError(RuntimeError):
    """Base class for co-processor arbitration failures."""


class PinConflictError(SchedulerError):
    """A job asked for more room than is free once the anchor pin is respected."""


class ZeroStallViolationError(SchedulerError):
    """A JFL (SSD) access tried to block the decode critical path.

    Zero-Stall is a hard design constraint: an L1 miss must never turn into a
    synchronous SSD read in front of a decoding token.  Foreign fragments are
    pulled into J2 by the asynchronous promotion queue instead, so anything that
    asks to wait for SSD traffic on the token path is refused here.
    """


class CoprocessorMode(str, Enum):
    CO_EVOLVE_IDLE = "CO_EVOLVE_IDLE"
    CROSS_MOE_EXEC = "CROSS_MOE_EXEC"
    DIRECT_MULTIMODAL_GEN = "DIRECT_MULTIMODAL_GEN"


class JobKind(str, Enum):
    EVOLVE = "evolve"
    CROSS_MOE = "cross_moe"
    GEN = "gen"

    @classmethod
    def parse(cls, value: Any) -> "JobKind":
        if isinstance(value, cls):
            return value
        text = str(value or "").strip().lower()
        for member in cls:
            if member.value == text:
                return member
        raise ValueError(f"unknown job kind: {value!r}")


#: Higher rank wins the GPU at the next step boundary.
MODE_PRIORITY: dict[CoprocessorMode, int] = {
    CoprocessorMode.DIRECT_MULTIMODAL_GEN: 3,
    CoprocessorMode.CROSS_MOE_EXEC: 2,
    CoprocessorMode.CO_EVOLVE_IDLE: 1,
}

KIND_MODE: dict[JobKind, CoprocessorMode] = {
    JobKind.GEN: CoprocessorMode.DIRECT_MULTIMODAL_GEN,
    JobKind.CROSS_MOE: CoprocessorMode.CROSS_MOE_EXEC,
    JobKind.EVOLVE: CoprocessorMode.CO_EVOLVE_IDLE,
}


@dataclass
class SchedulerConfig:
    """Arbitration knobs; defaults model one 12 GiB card beside a big anchor stack."""

    vram_bytes: int = 12 * GIB
    #: bytes the anchor stack (or anything else) refuses to give up while resident
    anchor_pinned_bytes: int = int(9.5 * GIB)
    #: share of an otherwise idle step that background evolution may use
    idle_share: float = 0.95
    #: write bytes per idle step charged against the J2 write budget
    idle_step_bytes: int = 64 * 1024 * 1024
    #: a background evolution job may never take the whole idle slice
    max_evolve_bytes: int = 4 * GIB
    #: hard ceiling on one cross-MoE payload, independent of current freespace
    max_cross_moe_bytes: int = 3 * GIB
    #: how long a gen job may stay resident before it is asked to yield
    gen_slice_limit: int = 3
    allow_preemption: bool = True
    #: hard ceiling on the *resident* J2 workspace: compressed foreign text
    #: fragments plus the single-file bidirectional IF-LoRA.  Capping it keeps
    #: guest traffic from squeezing the anchor's own L2 decode room.
    resident_workspace_cap_bytes: int = int(1.5 * GIB)
    #: background weight updates / compression may only run between turns, or
    #: inside a decode gap when the microstep fits under this many milliseconds
    microstep_budget_ms: float = 2.0
    #: a gen payload at or above this size (a 4.9 GiB class ITERATIVE_GEN core)
    #: may briefly take over the whole J2 workspace instead of queueing behind it
    gen_exclusive_threshold_bytes: int = int(1.5 * GIB)
    #: JFL -> J2 promotion traffic may never stall a decoding token
    zero_stall: bool = True

    def __post_init__(self) -> None:
        if self.vram_bytes <= 0:
            raise ValueError("vram_bytes must be positive")
        if not 0.0 < self.idle_share <= 1.0:
            raise ValueError("idle_share must be in (0, 1]")
        if self.anchor_pinned_bytes < 0:
            raise ValueError("anchor_pinned_bytes must be non-negative")
        if self.anchor_pinned_bytes > self.vram_bytes:
            raise ValueError("anchor_pinned_bytes exceeds vram_bytes")
        if self.resident_workspace_cap_bytes < 0:
            raise ValueError("resident_workspace_cap_bytes must be non-negative")
        if self.microstep_budget_ms <= 0:
            raise ValueError("microstep_budget_ms must be positive")
        if self.gen_exclusive_threshold_bytes < 0:
            raise ValueError("gen_exclusive_threshold_bytes must be non-negative")


@dataclass
class JobRequest:
    """One unit of work submitted to the co-processor."""

    job_id: str
    kind: JobKind | str
    payload_bytes: int = 0
    write_bytes: int = 0
    priority: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    #: request the exclusive multimodal swap (set by the arbiter for big cores)
    exclusive: bool | None = None

    def __post_init__(self) -> None:
        self.kind = JobKind.parse(self.kind)
        self.payload_bytes = max(0, int(self.payload_bytes))
        self.write_bytes = max(0, int(self.write_bytes))
        if not self.job_id:
            raise ValueError("job_id must be non-empty")

    @property
    def mode(self) -> CoprocessorMode:
        return KIND_MODE[self.kind]

    @property
    def rank(self) -> int:
        if self.priority is not None:
            return int(self.priority)
        return MODE_PRIORITY[self.mode]

    def as_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind.value,
            "mode": self.mode.value,
            "payload_bytes": self.payload_bytes,
            "write_bytes": self.write_bytes,
            "priority": self.rank,
            "meta": dict(self.meta),
            "exclusive": bool(self.exclusive),
        }


@dataclass
class JobRecord:
    request: JobRequest
    accepted: bool = False
    started_step: int | None = None
    finished_step: int | None = None
    resident_bytes: int = 0
    blocked_reason: str = ""
    result: dict[str, Any] = field(default_factory=dict)
    exclusive: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.request.as_dict(),
            "accepted": self.accepted,
            "started_step": self.started_step,
            "finished_step": self.finished_step,
            "resident_bytes": self.resident_bytes,
            "blocked_reason": self.blocked_reason,
            "result": dict(self.result),
            "exclusive": self.exclusive,
        }


@dataclass
class StepDecision:
    """What the arbiter decided for one step boundary."""

    step: int
    mode: CoprocessorMode
    job_id: str | None
    accepted: bool
    notes: tuple[str, ...] = ()
    free_bytes_after: int = 0
    preempted: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "mode": self.mode.value,
            "job_id": self.job_id,
            "accepted": self.accepted,
            "notes": list(self.notes),
            "free_bytes_after": self.free_bytes_after,
            "preempted": self.preempted,
        }


@dataclass
class PromotionRequest:
    """One asynchronous JFL -> J2 (or J3 -> J2) pull request.

    Submission returns immediately: the payload is copied in by
    :meth:`J2CoProcessorScheduler.drain_promotions`, which runs off the token
    critical path.
    """

    request_id: str
    guest_id: str
    payload_bytes: int
    tier_from: str = "JFL"
    tier_to: str = "J2"
    state: str = "queued"
    submitted_step: int = 0
    drained_step: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.payload_bytes = max(0, int(self.payload_bytes))
        if not self.request_id:
            raise ValueError("request_id must be non-empty")
        if not self.guest_id:
            raise ValueError("guest_id must be non-empty")

    @property
    def resident(self) -> bool:
        return self.state == "resident"

    def as_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "guest_id": self.guest_id,
            "payload_bytes": self.payload_bytes,
            "tier_from": self.tier_from,
            "tier_to": self.tier_to,
            "state": self.state,
            "submitted_step": self.submitted_step,
            "drained_step": self.drained_step,
            "meta": dict(self.meta),
        }


@dataclass
class L2WindowPlan:
    """Who keeps a 5070 bank this instant, and who is handed back to L3.

    The wave policy ranks; the scheduler adds the two guards the league cannot
    know about -- the decode priority (a token in flight must never be made to
    wait for a rendering block) and the residency window itself.
    """

    keep: tuple[str, ...] = ()
    evict_to_l3: tuple[str, ...] = ()
    deferred: tuple[str, ...] = ()
    resident_bytes: int = 0
    budget_bytes: int = 0
    free_bytes: int = 0
    cursor: int | None = None
    beta_active: float = 0.0
    scores: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "keep": list(self.keep),
            "evict_to_l3": list(self.evict_to_l3),
            "deferred": list(self.deferred),
            "resident_bytes": int(self.resident_bytes),
            "budget_bytes": int(self.budget_bytes),
            "free_bytes": int(self.free_bytes),
            "cursor": self.cursor,
            "beta_active": round(float(self.beta_active), 6),
            "scores": {str(k): float(v) for k, v in self.scores.items()},
            "notes": list(self.notes),
        }


@dataclass
class ResidencyLedger:
    """A frozen ``block_schedule`` row that no longer pins the core it measured.

    A pipeline loads the same 4.78 GiB core several times in a row; the ledger
    lets it hand the previous core back to the allocator while the residency
    bookkeeping -- clean drops, demand loads, the L1-intrusion invariant --
    stays reportable.
    """

    row: dict[str, Any] = field(default_factory=dict)

    def stats(self) -> dict[str, Any]:
        return dict(self.row)


class J2CoProcessorScheduler:
    """Three-mode arbiter for the RW-VRAM co-processor."""

    def __init__(self, config: SchedulerConfig | None = None, **kw: Any) -> None:
        self.config = config or SchedulerConfig(**kw)
        self._mode = CoprocessorMode.CO_EVOLVE_IDLE
        self._step = 0
        self._queue: list[JobRecord] = []
        self._running: JobRecord | None = None
        self._pinned_bytes = int(self.config.anchor_pinned_bytes)
        self._pinned_labels: list[str] = []
        self._resident_extra = 0
        self._evolve_used_bytes = 0
        self._workspace_used = 0
        self._workspace_swapped = 0
        self._workspace_labels: dict[str, int] = {}
        self._decode_depth = 0
        self._critical_read_bytes = 0
        self._promotion_write_bytes = 0
        self._promotions: dict[str, PromotionRequest] = {}
        self._promotion_order: list[str] = []
        self._log: list[dict[str, Any]] = []
        self._residency: list[Any] = []
        self._counters: dict[str, int] = {
            "steps": 0,
            "started": 0,
            "completed": 0,
            "rejected_pin": 0,
            "preemptions": 0,
            "idle_slices": 0,
            "budget_defers": 0,
            "evolve_defers": 0,
            "exclusive_swaps": 0,
            "promotion_requests": 0,
            "promotion_drains": 0,
            "promotion_defers": 0,
            "critical_reads": 0,
            "zero_stall_refusals": 0,
            "l2_window_plans": 0,
            "l2_window_evictions": 0,
            "l2_window_deferrals": 0,
            "l2_window_swap_bytes": 0,
        }

    # ------------------------------------------------------------------ pinning
    def pin_anchor_bytes(self, nbytes: int, *, reason: str = "anchor_experts") -> int:
        """Grow the untouchable reservation that backs the anchor's own experts."""
        if nbytes < 0:
            raise ValueError("pinned bytes must be non-negative")
        if nbytes > self.config.vram_bytes:
            raise PinConflictError(
                f"cannot pin {nbytes} B on a {self.config.vram_bytes} B card"
            )
        self._pinned_bytes = max(self._pinned_bytes, int(nbytes))
        self._pinned_labels.append(f"{reason}:{nbytes}")
        self._emit("pin", bytes=nbytes, reason=reason)
        return self._pinned_bytes

    def release_anchor_bytes(self, nbytes: int | None = None, *, reason: str = "") -> int:
        """Shrink the pin when the anchor genuinely drops experts."""
        if nbytes is None:
            self._pinned_bytes = 0
        else:
            self._pinned_bytes = max(0, self._pinned_bytes - int(nbytes))
        self._emit("unpin", bytes=int(nbytes or 0), reason=reason)
        return self._pinned_bytes

    @property
    def pinned_bytes(self) -> int:
        return self._pinned_bytes

    # ---------------------------------------------------------------- workspace
    def reserve_workspace(self, nbytes: int, *, guest_id: str = "") -> int:
        """Make ``nbytes`` of J2 resident workspace theirs, or fail closed.

        Resident workspace is what a promoted foreign fragment keeps in the
        co-processor: compressed guest weights plus the single-file IF-LoRA.
        It is capped by ``resident_workspace_cap_bytes`` so that guest traffic
        can never grow into the anchor's own L2 decode room.
        """
        if nbytes < 0:
            raise ValueError("workspace bytes must be non-negative")
        if self._workspace_swapped:
            raise PinConflictError(
                "J2 workspace is swapped out for an exclusive multimodal render"
            )
        if self._workspace_used + nbytes > self.config.resident_workspace_cap_bytes:
            raise PinConflictError(
                f"resident workspace full: {self._workspace_used} B in use, "
                f"{nbytes} B asked, cap {self.config.resident_workspace_cap_bytes} B"
            )
        self._workspace_used += int(nbytes)
        if guest_id:
            self._workspace_labels[guest_id] = (
                self._workspace_labels.get(guest_id, 0) + int(nbytes)
            )
        self._emit("workspace_reserve", bytes=int(nbytes), guest_id=guest_id)
        return self._workspace_used

    def release_workspace(self, nbytes: int | None = None, *, guest_id: str = "") -> int:
        """Give resident workspace back (guest demoted, evicted or replaced)."""
        if guest_id:
            held = int(self._workspace_labels.get(guest_id, 0))
            if nbytes is None:
                nbytes = held
            nbytes = min(int(nbytes), held)
            left = held - int(nbytes)
            if left > 0:
                self._workspace_labels[guest_id] = left
            else:
                self._workspace_labels.pop(guest_id, None)
        nbytes = int(nbytes or 0)
        self._workspace_used = max(0, self._workspace_used - nbytes)
        self._emit("workspace_release", bytes=nbytes, guest_id=guest_id)
        return self._workspace_used

    def workspace_used_bytes(self) -> int:
        return self._workspace_used

    def workspace_headroom(self) -> int:
        return max(
            0, int(self.config.resident_workspace_cap_bytes) - self._workspace_used
        )

    @property
    def workspace_swapped_bytes(self) -> int:
        return self._workspace_swapped

    # -------------------------------------------------------------------- decode
    def begin_decode(self) -> int:
        """Open a decode window: L2 decode inference owns the GPU from here."""
        self._decode_depth += 1
        self._emit("decode_begin", depth=self._decode_depth)
        return self._decode_depth

    def end_decode(self) -> int:
        """Close a decode window; between turns background evolution is free again."""
        self._decode_depth = max(0, self._decode_depth - 1)
        self._emit("decode_end", depth=self._decode_depth)
        return self._decode_depth

    def decode_active(self) -> bool:
        return self._decode_depth > 0

    @contextlib.contextmanager
    def decode_window(self):
        """``with sched.decode_window(): ...`` around one decoding burst."""
        self.begin_decode()
        try:
            yield self
        finally:
            self.end_decode()

    # ------------------------------------------------------------------ queries
    @property
    def mode(self) -> CoprocessorMode:
        return self._mode

    @property
    def steps(self) -> int:
        """Arbitration boundaries executed so far (``step()`` is the boundary itself)."""
        return self._step

    @property
    def current_job(self) -> JobRecord | None:
        return self._running

    @property
    def queued(self) -> list[JobRecord]:
        return list(self._queue)

    def free_bytes(self) -> int:
        return max(
            0,
            self.config.vram_bytes
            - self._pinned_bytes
            - self._resident_extra
            - self._workspace_used,
        )

    def headroom_for(self, kind: JobKind | str) -> int:
        """Usable room for ``kind`` right now, honouring the pin and job caps."""
        kind = JobKind.parse(kind)
        free = self.free_bytes()
        if kind is JobKind.EVOLVE:
            free = min(free, int(self.config.idle_share * self.config.vram_bytes))
            free = min(free, self.config.max_evolve_bytes)
        elif kind is JobKind.CROSS_MOE:
            free = min(free, self.config.max_cross_moe_bytes)
            # a resident foreign fragment may never outgrow the J2 workspace cap
            free = min(free, self.workspace_headroom())
        return max(0, free)

    def _gen_exclusive_room(self) -> int:
        """Room a big multimodal core gets by briefly taking over the workspace."""
        return self.free_bytes() + self._workspace_used

    def _exclusive_ok(self, request: JobRequest) -> bool:
        if request.kind is not JobKind.GEN:
            return False
        if request.exclusive is False:
            return False
        if request.payload_bytes < int(self.config.gen_exclusive_threshold_bytes):
            return False
        return request.payload_bytes <= self._gen_exclusive_room()

    def can_admit(self, request: JobRequest) -> bool:
        if request.payload_bytes <= self.headroom_for(request.kind):
            return True
        return self._exclusive_ok(request)

    # ------------------------------------------------------------------ intake
    def submit(self, request: JobRequest) -> JobRecord:
        """Queue a job; oversized requests stay queued with a pin-conflict reason."""
        record = JobRecord(request=request)
        if request.kind is JobKind.GEN and request.exclusive is None:
            record.exclusive = self._exclusive_ok(request)
            request.exclusive = record.exclusive
        if request.kind is not JobKind.EVOLVE and not self.can_admit(request):
            record.blocked_reason = (
                f"needs {request.payload_bytes} B, headroom "
                f"{self.headroom_for(request.kind)} B (pinned {self._pinned_bytes} B, "
                f"workspace {self._workspace_used} B of "
                f"{self.config.resident_workspace_cap_bytes} B cap)"
            )
            self._counters["rejected_pin"] += 1
        else:
            record.accepted = True
            if record.exclusive:
                self._emit(
                    "exclusive_armed",
                    job_id=request.job_id,
                    payload_bytes=request.payload_bytes,
                )
        self._queue.append(record)
        self._emit(
            "submit",
            job_id=request.job_id,
            kind=request.kind.value,
            accepted=record.accepted,
            payload_bytes=request.payload_bytes,
        )
        if self.config.allow_preemption and request.kind is JobKind.GEN and record.accepted:
            self._emit("preempt_armed", job_id=request.job_id)
        return record

    def submit_many(self, requests: Iterable[JobRequest]) -> list[JobRecord]:
        return [self.submit(req) for req in requests]

    # ------------------------------------------------------------- arbitration
    def step(self, *, force_idle: bool = False) -> StepDecision:
        """Run one arbitration boundary and return what got the GPU."""
        self._step += 1
        self._counters["steps"] += 1
        notes: list[str] = []
        preempted: str | None = None

        if self._running is not None:
            if not self.config.allow_preemption:
                notes.append(f"occupied:{self._running.request.job_id}")
                return self._decision(self._mode, self._running.request.job_id, True, notes)
            running_rank = self._running.request.rank
            best = self._best_admissible()
            if best is not None and best.request.rank > running_rank:
                preempted = self._running.request.job_id
                self._running.result["preempted_at_step"] = self._step
                self._running.resident_bytes = 0
                self._resident_extra = max(
                    0, self._resident_extra - self._queue_head_resident(preempted)
                )
                self._running = None
                self._counters["preemptions"] += 1
                notes.append(f"preempted:{preempted}")
                self._restore_swapped_workspace(notes=notes)

        if self._running is None:
            if self._gen_slice_exceeded():
                notes.append("gen_slice_limit")
            pick = None if force_idle else self._best_admissible()
            if pick is not None:
                preempt_note = preempted
                self._start(pick, notes)
                return self._decision(
                    self._mode, pick.request.job_id, True, notes, preempted=preempt_note
                )
            # nothing queued: background evolution inside the idle slice
            charge = None if self.decode_active() else self._idle_charge()
            if charge is None:
                if self.decode_active():
                    self._counters["evolve_defers"] += 1
                    notes.append("decode_priority_guard")
                else:
                    self._counters["budget_defers"] += 1
                    notes.append("write_budget_exhausted")
                self._mode = CoprocessorMode.CO_EVOLVE_IDLE
                return self._decision(self._mode, None, False, notes)
            self._evolve_used_bytes += charge
            self._counters["idle_slices"] += 1
            notes.append(f"idle_slice_bytes:{charge}")
            self._mode = CoprocessorMode.CO_EVOLVE_IDLE
            return self._decision(self._mode, None, True, notes)

        return self._decision(self._mode, self._running.request.job_id, True, notes)

    def _best_admissible(self) -> JobRecord | None:
        ready = [
            rec
            for rec in self._queue
            if rec.accepted
            and not rec.blocked_reason
            and not (self.decode_active() and rec.request.kind is JobKind.EVOLVE)
        ]
        if not ready:
            return None
        # rank first, then FIFO inside a rank
        return min(ready, key=lambda r: (-r.request.rank, self._queue.index(r)))

    def _start(self, record: JobRecord, notes: list[str]) -> None:
        self._queue.remove(record)
        record.started_step = self._step
        record.resident_bytes = record.request.payload_bytes
        if record.exclusive and self._workspace_used:
            # the big core borrows the workspace it needs, then gives it straight back
            self._workspace_swapped = self._workspace_used
            self._workspace_used = 0
            self._counters["exclusive_swaps"] += 1
            notes.append(f"workspace_swapped_out:{self._workspace_swapped}")
        self._resident_extra += record.resident_bytes
        self._running = record
        self._mode = record.request.mode
        self._counters["started"] += 1
        self._emit(
            "start",
            job_id=record.request.job_id,
            mode=self._mode.value,
            resident_bytes=record.resident_bytes,
        )
        notes.append(f"start:{record.request.job_id}")
        if record.request.kind is not JobKind.EVOLVE and record.request.write_bytes:
            self._emit(
                "rw_write",
                job_id=record.request.job_id,
                write_bytes=record.request.write_bytes,
            )

    def _gen_slice_exceeded(self) -> bool:
        return (
            self._running is not None
            and self._running.request.kind is JobKind.GEN
            and self._step - int(self._running.started_step or self._step)
            >= self.config.gen_slice_limit
        )

    def _queue_head_resident(self, job_id: str) -> int:
        return self._resident_extra  # single runner: releasing clears everything

    def _idle_charge(self) -> int | None:
        slice_bytes = int(self.config.idle_share * self.config.idle_step_bytes)
        if slice_bytes <= 0:
            return 0
        cap = self.headroom_for(JobKind.EVOLVE)
        if cap <= 0:
            return None
        return min(slice_bytes, cap)

    def complete(self, job_id: str, *, result: dict[str, Any] | None = None) -> StepDecision:
        """Retire a job; a finished gen job hands the GPU straight back to idle."""
        if self._running is None or self._running.request.job_id != job_id:
            raise SchedulerError(f"job {job_id!r} is not running")
        record = self._running
        record.finished_step = self._step
        record.result.update(result or {})
        self._resident_extra = max(0, self._resident_extra - record.resident_bytes)
        record.resident_bytes = 0
        self._running = None
        self._counters["completed"] += 1
        hand_back = record.request.kind is JobKind.GEN
        if hand_back:
            self._mode = CoprocessorMode.CO_EVOLVE_IDLE
        self._emit(
            "complete",
            job_id=job_id,
            kind=record.request.kind.value,
            hand_back=hand_back,
        )
        notes = [f"complete:{job_id}"]
        self._restore_swapped_workspace(notes=notes)
        if hand_back:
            notes.append("hand_back_to_idle")
        return self._decision(self._mode, None, True, notes)

    def _restore_swapped_workspace(self, *, notes: list[str] | None = None) -> int:
        """Hand the resident workspace straight back after an exclusive render."""
        if not self._workspace_swapped:
            return self._workspace_used
        want = int(self._workspace_swapped)
        self._workspace_swapped = 0
        give = min(want, self.workspace_headroom())
        self._workspace_used += give
        note = (
            f"workspace_restored:{give}"
            if give >= want
            else f"workspace_restore_short:{want - give}"
        )
        if notes is not None:
            notes.append(note)
        self._emit("workspace_restore", wanted=want, restored=give)
        return self._workspace_used

    # -------------------------------------------------- zero-stall micro-stepping
    def evolve_microstep(self, duration_ms: float, *, write_bytes: int = 0) -> dict[str, Any]:
        """Ask for one bounded background slice while a turn is decoding.

        Self-evolution is allowed inside a turn only when it fits under
        ``microstep_budget_ms``; otherwise the token stream pays for it and the
        request is deferred to the between-turn idle window.
        """
        duration = float(duration_ms)
        if duration < 0:
            raise ValueError("duration_ms must be non-negative")
        budget = float(self.config.microstep_budget_ms)
        if duration > budget:
            self._counters["evolve_defers"] += 1
            note = f"microstep_over_budget:{duration}ms>{budget}ms"
            self._emit("evolve_defer", reason=note)
            return {"allowed": False, "charge_bytes": 0, "note": note}
        if self._running is not None:
            note = f"microstep_gpu_busy:{self._running.request.job_id}"
            self._counters["evolve_defers"] += 1
            self._emit("evolve_defer", reason=note)
            return {"allowed": False, "charge_bytes": 0, "note": note}
        charge = self._idle_charge()
        if not charge:
            self._counters["budget_defers"] += 1
            note = "write_budget_exhausted"
            self._emit("evolve_defer", reason=note)
            return {"allowed": False, "charge_bytes": 0, "note": note}
        self._mode = CoprocessorMode.CO_EVOLVE_IDLE
        self._evolve_used_bytes += charge
        self._counters["idle_slices"] += 1
        if int(write_bytes) > 0:
            self._emit("rw_write", job_id="microstep", write_bytes=int(write_bytes))
        self._emit("microstep", duration_ms=duration, charge_bytes=charge)
        return {
            "allowed": True,
            "charge_bytes": int(charge),
            "note": f"microstep_bytes:{charge}",
            "duration_ms": duration,
        }

    # ------------------------------------------------- asynchronous JFL promotion
    def request_async_promotion(
        self,
        guest_id: str,
        payload_bytes: int,
        *,
        request_id: str | None = None,
        tier_from: str = "JFL",
        tier_to: str = "J2",
        **meta: Any,
    ) -> PromotionRequest:
        """Queue an SSD -> J2 pull and return immediately (never stalls a token)."""
        rid = str(request_id or f"promo{self._step}-{len(self._promotions) + 1}")
        if rid in self._promotions:
            raise SchedulerError(f"duplicate promotion request id: {rid!r}")
        promo = PromotionRequest(
            request_id=rid,
            guest_id=guest_id,
            payload_bytes=payload_bytes,
            tier_from=str(tier_from),
            tier_to=str(tier_to),
            submitted_step=self._step,
            meta=dict(meta),
        )
        self._promotions[rid] = promo
        self._promotion_order.append(rid)
        self._counters["promotion_requests"] += 1
        self._emit(
            "promotion_request",
            request_id=rid,
            guest_id=guest_id,
            payload_bytes=promo.payload_bytes,
            tier_from=promo.tier_from,
            tier_to=promo.tier_to,
        )
        return promo

    def promotion(self, request_id: str) -> PromotionRequest | None:
        return self._promotions.get(str(request_id))

    def promotion_queue(self) -> list[PromotionRequest]:
        return [self._promotions[rid] for rid in self._promotion_order]

    def _try_drain(self, promo: PromotionRequest, *, room: int | None = None) -> bool:
        if promo.state != "queued":
            return promo.resident
        if self._workspace_swapped:
            promo.meta["defer"] = "workspace_swapped"
            self._counters["promotion_defers"] += 1
            return False
        avail = self.workspace_headroom()
        if room is not None:
            avail = min(avail, max(0, int(room)))
        if promo.payload_bytes > avail:
            promo.meta["defer"] = (
                f"needs {promo.payload_bytes} B, workspace headroom {avail} B"
            )
            self._counters["promotion_defers"] += 1
            return False
        self.reserve_workspace(promo.payload_bytes, guest_id=promo.guest_id)
        promo.state = "resident"
        promo.drained_step = self._step
        promo.meta.pop("defer", None)
        self._promotion_write_bytes += promo.payload_bytes
        self._counters["promotion_drains"] += 1
        self._emit(
            "promotion_drain",
            request_id=promo.request_id,
            guest_id=promo.guest_id,
            payload_bytes=promo.payload_bytes,
            workspace_used=self._workspace_used,
        )
        return True

    def drain_promotions(
        self, *, max_bytes: int | None = None, max_items: int | None = None
    ) -> list[PromotionRequest]:
        """Copy queued JFL payloads into resident workspace, off the token path."""
        drained: list[PromotionRequest] = []
        budget = None if max_bytes is None else max(0, int(max_bytes))
        items = (
            len(self._promotion_order) if max_items is None else max(0, int(max_items))
        )
        for rid in list(self._promotion_order):
            if len(drained) >= items:
                break
            promo = self._promotions[rid]
            if promo.resident:
                continue
            if self._try_drain(promo, room=budget):
                if budget is not None:
                    budget -= promo.payload_bytes
                drained.append(promo)
        return drained

    def await_promotion(
        self,
        request_id: str,
        *,
        blocking: bool = False,
        on_critical_path: bool | None = None,
    ) -> bool:
        """Poll a promotion.  Waiting for it on the token path is refused."""
        promo = self._promotions.get(str(request_id))
        if promo is None:
            raise SchedulerError(f"unknown promotion request: {request_id!r}")
        if promo.resident:
            return True
        critical = self.decode_active() if on_critical_path is None else bool(on_critical_path)
        if blocking and critical and self.config.zero_stall:
            self._counters["zero_stall_refusals"] += 1
            self._emit(
                "zero_stall_refusal",
                request_id=promo.request_id,
                guest_id=promo.guest_id,
                reason="await_promotion",
            )
            raise ZeroStallViolationError(
                f"refusing to block a decoding token on JFL payload {promo.request_id!r} "
                f"({promo.payload_bytes} B from {promo.tier_from}); drain it between steps"
            )
        if blocking:
            return self._try_drain(promo)
        return False

    def note_critical_read(
        self,
        nbytes: int,
        *,
        blocking: bool = True,
        source: str = "JFL",
        request_id: str = "",
    ) -> int:
        """Register a read on the token critical path; sync SSD reads are refused."""
        nbytes = max(0, int(nbytes))
        self._counters["critical_reads"] += 1
        if blocking and self.config.zero_stall and str(source).upper() != "J2":
            self._counters["zero_stall_refusals"] += 1
            self._emit(
                "zero_stall_refusal",
                request_id=request_id,
                reason="blocking_critical_read",
                bytes=nbytes,
                source=source,
            )
            raise ZeroStallViolationError(
                f"blocking critical-path read of {nbytes} B from {source} violates "
                "the zero-stall rule; serve it from resident J2 workspace or drain first"
            )
        self._critical_read_bytes += nbytes
        self._emit("critical_read", bytes=nbytes, source=source, request_id=request_id)
        return self._critical_read_bytes

    def tick(self, steps: int = 1) -> list[StepDecision]:
        return [self.step() for _ in range(max(0, int(steps)))]

    # ------------------------------------------------------------------- report
    def _decision(
        self,
        mode: CoprocessorMode,
        job_id: str | None,
        accepted: bool,
        notes: Iterable[str],
        *,
        preempted: str | None = None,
    ) -> StepDecision:
        decision = StepDecision(
            step=self._step,
            mode=mode,
            job_id=job_id,
            accepted=accepted,
            notes=tuple(notes),
            free_bytes_after=self.free_bytes(),
            preempted=preempted,
        )
        self._log.append({"event": "step", **decision.as_dict()})
        return decision

    def _emit(self, event: str, **fields: Any) -> None:
        self._log.append({"event": event, "step": self._step, "ts": time.time(), **fields})

    def snapshot(self) -> dict[str, Any]:
        return {
            "mode": self._mode.value,
            "step": self._step,
            "current_job": self._running.as_dict() if self._running else None,
            "queued": [rec.as_dict() for rec in self._queue],
            "pinned_bytes": self._pinned_bytes,
            "free_bytes": self.free_bytes(),
            "evolve_bytes_used": self._evolve_used_bytes,
            "workspace_used_bytes": self._workspace_used,
            "workspace_cap_bytes": int(self.config.resident_workspace_cap_bytes),
            "workspace_swapped_bytes": self._workspace_swapped,
            "decode_active": self.decode_active(),
            "promotion_queue": [p.as_dict() for p in self.promotion_queue()],
            "microstep_budget_ms": float(self.config.microstep_budget_ms),
            "zero_stall": bool(self.config.zero_stall),
        }

    def stats(self) -> dict[str, Any]:
        return {
            **self._counters,
            "mode": self._mode.value,
            "step": self._step,
            "pinned_bytes": self._pinned_bytes,
            "free_bytes": self.free_bytes(),
            "evolve_bytes_used": self._evolve_used_bytes,
            "queued": len(self._queue),
            "workspace_used_bytes": self._workspace_used,
            "workspace_cap_bytes": int(self.config.resident_workspace_cap_bytes),
            "workspace_headroom_bytes": self.workspace_headroom(),
            "workspace_swapped_bytes": self._workspace_swapped,
            "promotion_backlog": sum(1 for p in self._promotions.values() if not p.resident),
            "promotion_write_bytes": self._promotion_write_bytes,
            "critical_read_bytes": self._critical_read_bytes,
            "decode_depth": self._decode_depth,
        }

    # ---------------------------------------------------- L2 window / residency
    def track_residency(self, controller: Any) -> Any:
        """Remember a block-residency controller so ``block_schedule`` can report it.

        ``controller`` is duck-typed (anything with ``stats()``); the scheduler
        never imports the rendering stack.
        """
        if controller is not None:
            self._residency.append(controller)
        return controller

    def residency_controllers(self) -> list[Any]:
        return list(self._residency)

    def freeze_residency(self) -> list[dict[str, Any]]:
        """Snapshot every tracked controller so its core can actually be freed.

        A controller holds the module tree it manages, so keeping one alive to
        report on it would keep 4.78 GiB of weights alive too.  Replacing it
        with a :class:`ResidencyLedger` keeps ``block_schedule()`` complete and
        lets the allocator take the device bytes back.
        """
        rows: list[dict[str, Any]] = []
        frozen: list[Any] = []
        for index, ctrl in enumerate(self._residency):
            row = ctrl.stats()
            row.setdefault("controller_index", index)
            rows.append(row)
            frozen.append(ResidencyLedger(row))
        self._residency[:] = frozen
        return rows

    def plan_l2_window(
        self,
        policy: Any,
        candidates: Iterable[str],
        *,
        cursor: int | None = None,
        budget_bytes: int | None = None,
        resident: Iterable[str] = (),
    ) -> L2WindowPlan:
        """Admit the hottest of ``candidates`` into the remaining 5070 banks.

        Two guards sit on top of the wave score:

        * ``decode_priority_guard`` -- while a token is in flight a *language*
          block is never evicted to make room for a rendering block, so the plan
          defers it instead of stalling decode;
        * zero-stall -- the plan is advisory only; nothing here reads JFL
          synchronously, so a token path never blocks on it.
        """
        budget = int(
            self.config.resident_workspace_cap_bytes if budget_bytes is None else budget_bytes
        )
        raw = policy.admit(
            candidates,
            cursor=cursor,
            budget_bytes=budget,
            resident=resident,
        )
        keep = [str(b) for b in raw.get("keep", [])]
        evict = [str(b) for b in raw.get("evict_to_l3", [])]
        deferred: list[str] = []
        notes: list[str] = []
        if self.decode_active():
            held: list[str] = []
            for block_id in evict:
                member = None
                try:
                    member = policy.member(block_id)
                except KeyError:
                    member = None
                if member is not None and not getattr(member, "vision", False):
                    deferred.append(block_id)
                    notes.append(f"{block_id}: decode priority, language block stays on L2")
                else:
                    held.append(block_id)
            evict = held
        self._counters["l2_window_plans"] += 1
        self._counters["l2_window_evictions"] += len(evict)
        self._counters["l2_window_deferrals"] += len(deferred)
        for block_id in evict:
            try:
                member = policy.member(block_id)
            except KeyError:
                continue
            self._counters["l2_window_swap_bytes"] += int(getattr(member, "nbytes", 0))
        self._emit(
            "l2_window",
            cursor=cursor,
            keep=len(keep),
            evict_to_l3=len(evict),
            deferred=len(deferred),
            budget_bytes=budget,
        )
        return L2WindowPlan(
            keep=tuple(keep),
            evict_to_l3=tuple(evict),
            deferred=tuple(deferred),
            resident_bytes=int(raw.get("resident_bytes", 0)),
            budget_bytes=int(raw.get("budget_bytes", budget)),
            free_bytes=int(raw.get("free_bytes", 0)),
            cursor=cursor,
            beta_active=float(getattr(policy, "beta_active", 0.0)),
            scores={str(k): float(v) for k, v in (raw.get("scores") or {}).items()},
            notes=notes,
        )

    def block_schedule(self) -> dict[str, Any]:
        """Aggregate every tracked residency controller into one JSON section.

        ``l1_intrusions`` is the hard invariant the rendering side must never
        break: no vision block may enter the anchor stack.
        """
        rows = [ctrl.stats() for ctrl in self._residency]
        enabled = [row for row in rows if row.get("enabled")]
        if not enabled:
            return {
                "block_streaming": False,
                "controllers": 0,
                "max_resident_blocks": 0,
                "peak_resident_bytes": 0,
                "peak_resident_mib": 0.0,
                "inference_peak_bytes": 0,
                "inference_peak_mib": 0.0,
                "window_bytes": 0,
                "window_mib": 0.0,
                "within_window": True,
                "promotes_to_l2": 0,
                "demotes_to_l3": 0,
                "swaps": 0,
                "passes": 0,
                "l1_intrusions": 0,
                "violations": [],
                "drop_mode": "l3_stash",
                "clean_drops": 0,
                "l3_stash_moves": 0,
                "demand_loads": 0,
                "demand_load_bytes": 0,
                "l4_disk_write_bytes": 0,
                "l4_spill_file_writes": 0,
                "l4_invariants_ok": True,
                "l2_window_plans": int(self._counters["l2_window_plans"]),
                "l2_window_evictions": int(self._counters["l2_window_evictions"]),
                "l2_window_deferrals": int(self._counters["l2_window_deferrals"]),
                "l2_window_swap_bytes": int(self._counters["l2_window_swap_bytes"]),
            }
        peak = max(int(row["peak_resident_bytes"]) for row in enabled)
        steady = max(int(row.get("inference_peak_bytes", 0)) for row in enabled)
        window = min(int(row["window_bytes"]) for row in enabled)
        out = {
            "block_streaming": True,
            "controllers": len(enabled),
            "max_resident_blocks": max(int(row["max_resident_blocks"]) for row in enabled),
            "peak_resident_bytes": peak,
            "peak_resident_mib": round(peak / (1024 * 1024), 6),
            # ``peak_resident_bytes`` includes the admit-before-retire transient;
            # the steady peak is what actually has to fit inside the window
            "inference_peak_bytes": steady,
            "inference_peak_mib": round(steady / (1024 * 1024), 6),
            "window_bytes": window,
            "window_mib": round(window / (1024 * 1024), 6),
            "within_window": all(bool(row["within_window"]) for row in enabled),
            "promotes_to_l2": sum(int(row["promotes_to_l2"]) for row in enabled),
            "demotes_to_l3": sum(int(row["demotes_to_l3"]) for row in enabled),
            "swaps": sum(int(row["swaps"]) for row in enabled),
            "passes": sum(int(row["passes"]) for row in enabled),
            "l1_intrusions": sum(int(row["l1_intrusions"]) for row in enabled),
            "violations": [v for row in enabled for v in row.get("violations", ())],
            # L4 accounting: a clean drop writes nothing to disk, an interface
            # flush is the only writer allowed (the single iface.safetensors)
            "drop_mode": (
                "l4_clean_drop"
                if any(row.get("drop_mode") == "l4_clean_drop" for row in enabled)
                else "l3_stash"
            ),
            "clean_drops": sum(int(row.get("clean_drops", 0)) for row in enabled),
            "l3_stash_moves": sum(int(row.get("l3_stash_moves", 0)) for row in enabled),
            "demand_loads": sum(int(row.get("demand_loads", 0)) for row in enabled),
            "demand_load_bytes": sum(int(row.get("demand_load_bytes", 0)) for row in enabled),
            "l4_disk_write_bytes": sum(
                int((row.get("l4") or {}).get("disk_write_bytes", 0)) for row in enabled
            ),
            "l4_spill_file_writes": sum(
                int((row.get("l4") or {}).get("spill_file_writes", 0)) for row in enabled
            ),
            "l4_invariants_ok": all(bool(row.get("l4_invariants_ok", True)) for row in enabled),
            "l2_window_plans": int(self._counters["l2_window_plans"]),
            "l2_window_evictions": int(self._counters["l2_window_evictions"]),
            "l2_window_deferrals": int(self._counters["l2_window_deferrals"]),
            "l2_window_swap_bytes": int(self._counters["l2_window_swap_bytes"]),
        }
        return out

    @property
    def log(self) -> list[dict[str, Any]]:
        return list(self._log)

    def mode_histogram(self) -> dict[str, int]:
        out: dict[str, int] = {m.value: 0 for m in CoprocessorMode}
        for entry in self._log:
            if entry.get("event") == "step":
                out[str(entry["mode"])] += 1
        return out


__all__ = [
    "J2CoProcessorScheduler",
    "ResidencyLedger",
    "L2WindowPlan",
    "JobKind",
    "JobRecord",
    "JobRequest",
    "KIND_MODE",
    "MODE_PRIORITY",
    "CoprocessorMode",
    "PromotionRequest",
    "PinConflictError",
    "SchedulerConfig",
    "SchedulerError",
    "StepDecision",
    "ZeroStallViolationError",
]
