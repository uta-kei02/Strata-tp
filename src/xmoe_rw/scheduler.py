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

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable

GIB = 1024**3


class SchedulerError(RuntimeError):
    """Base class for co-processor arbitration failures."""


class PinConflictError(SchedulerError):
    """A job asked for more room than is free once the anchor pin is respected."""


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

    def __post_init__(self) -> None:
        if self.vram_bytes <= 0:
            raise ValueError("vram_bytes must be positive")
        if not 0.0 < self.idle_share <= 1.0:
            raise ValueError("idle_share must be in (0, 1]")
        if self.anchor_pinned_bytes < 0:
            raise ValueError("anchor_pinned_bytes must be non-negative")
        if self.anchor_pinned_bytes > self.vram_bytes:
            raise ValueError("anchor_pinned_bytes exceeds vram_bytes")


@dataclass
class JobRequest:
    """One unit of work submitted to the co-processor."""

    job_id: str
    kind: JobKind | str
    payload_bytes: int = 0
    write_bytes: int = 0
    priority: int | None = None
    meta: dict[str, Any] = field(default_factory=dict)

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

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.request.as_dict(),
            "accepted": self.accepted,
            "started_step": self.started_step,
            "finished_step": self.finished_step,
            "resident_bytes": self.resident_bytes,
            "blocked_reason": self.blocked_reason,
            "result": dict(self.result),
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
        self._log: list[dict[str, Any]] = []
        self._counters: dict[str, int] = {
            "steps": 0,
            "started": 0,
            "completed": 0,
            "rejected_pin": 0,
            "preemptions": 0,
            "idle_slices": 0,
            "budget_defers": 0,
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
            0, self.config.vram_bytes - self._pinned_bytes - self._resident_extra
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
        return max(0, free)

    def can_admit(self, request: JobRequest) -> bool:
        return request.payload_bytes <= self.headroom_for(request.kind)

    # ------------------------------------------------------------------ intake
    def submit(self, request: JobRequest) -> JobRecord:
        """Queue a job; oversized requests stay queued with a pin-conflict reason."""
        record = JobRecord(request=request)
        if request.kind is not JobKind.EVOLVE and not self.can_admit(request):
            record.blocked_reason = (
                f"needs {request.payload_bytes} B, headroom "
                f"{self.headroom_for(request.kind)} B (pinned {self._pinned_bytes} B)"
            )
            self._counters["rejected_pin"] += 1
        else:
            record.accepted = True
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
            charge = self._idle_charge()
            if charge is None:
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
        ready = [rec for rec in self._queue if rec.accepted and not rec.blocked_reason]
        if not ready:
            return None
        # rank first, then FIFO inside a rank
        return min(ready, key=lambda r: (-r.request.rank, self._queue.index(r)))

    def _start(self, record: JobRecord, notes: list[str]) -> None:
        self._queue.remove(record)
        record.started_step = self._step
        record.resident_bytes = record.request.payload_bytes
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
        if hand_back:
            notes.append("hand_back_to_idle")
        return self._decision(self._mode, None, True, notes)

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
        }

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
    "JobKind",
    "JobRecord",
    "JobRequest",
    "KIND_MODE",
    "MODE_PRIORITY",
    "CoprocessorMode",
    "PinConflictError",
    "SchedulerConfig",
    "SchedulerError",
    "StepDecision",
]
