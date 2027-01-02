#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 8b-6 / Phase B: an idle loop that distils while the inference server keeps answering.

Everything up to 8b-5 was a cycle a desk started by hand: ask, distil in the gap, hot-swap, grade, roll back, stop.
A live server does not want a desk. It wants somebody awake at the gaps -- so this is that somebody:

    watch the gaps -> distil one difference in a free slot of the 5070 -> hot-swap it into the *same* process
    -> grade it -> keep it (adopt) if it is better, take it back (rollback) if it is not -> wait longer, or shorter

The cycle itself is `tools/l8b2_online_idle.py`, called in this process with the seat list, the guards and the
interpreter this loop was started with; the loop adds the four things a cycle cannot have on its own:

  * **the idle proof** -- six checks, cheap first (`/health`, `L2FOLD status`, `L8TAP status`, the card's free
    memory, the cooldown, and whether the server is serving anybody).  The last one reads `GET /metrics`, and it
    reads the answer production actually gives: `live.state` / `live.queued` (server.py:6412-6420), because
    `GET /metrics` carries no `activity` block at all -- `activity.in_flight` (server.py:6551-6553) is a different
    view.  Both shapes are read, in that order, so a server that has one or the other is understood.  A cycle only
    starts when every check says yes, `--idle-settle-s` of *continuous* quiet is verified by re-reading them, and a
    check that says no is named in the JSON rather than slept off.
  * **a cycle that can be handed back** -- the running cycle is asked at every question boundary (one question per
    window, one solver call per seat, before and after the swap) whether it still owns the slot: a signal,
    `--max-cycle-s` or a request that came back interrupts it, and it lands the engine on the ledger it trusted
    before the cycle in one `L2FOLD reload`.  `--stop-grace-s` is what makes that a promise: a cycle stuck somewhere
    with no boundary is interrupted by an alarm instead of waiting for the launcher's 90-second SIGKILL.
  * **memory of what is loaded** -- `state.json` names the generation the engine is standing on and its ledger, so a
    rejected cycle goes back to the last *adopted* difference instead of to the mother.  Written atomically
    (temp -> fsync -> os.replace), because a loop that dies mid-write should not forget what it adopted.
  * **generations** -- `<live>/adopted/gen_0001/`, `gen_0002/`, ...; `--keep-generations` prunes the oldest ones that
    are not active, and the active one is never deleted under a live delta.
  * **restraint** -- a rejected cycle backs off exponentially, three dead cycles in a row trip a breaker and the loop
    stops by itself rather than spending the machine's idle time on a broken pipeline, and a SIGTERM lands on the
    known-good ledger instead of a half-measured one.

Production's 8010 is never the default target: the loop points at 8002 until a desk tells it otherwise.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import inspect
import json
import os
import shutil
import signal
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import l8_contract as kc              # noqa: E402  (dump_json / load_json, the same books every tool keeps)
import l8_teacher as lt               # noqa: E402  (the two online sets, by the names l8_teacher ships them under)
import l8b2_distill as b2             # noqa: E402  (the card's UUID, its free-memory counter, the fork's cut rules)
import l8b2_pilot as pilot            # noqa: E402  (http_json / health / the tier budget arithmetic)
import l8b2_online_idle as oi         # noqa: E402  (the cycle this loop repeats)

WORK = oi.WORK
STATE_NAME = "state.json"
LOCK_NAME = "loop.lock"
# A second, shorter lock, shared with the online distillers (tools/online_distill_deepseek.py, and xmoe_rw's
# XMOE_RW_DISTILL_LOCK_PATH).  `loop.lock` above is a process guard: `main` takes it at start-up and holds it through
# every sleep and cooldown (`main` at the bottom of this file), so an online turn that asked for it would be refused
# for as long as the loop was alive.  A distiller's turn is a *cycle* long, so what both sides need is a lock that
# exists only across the write half of a cycle -- and the default is off, which is exactly this file's behaviour
# before Phase O3-B.
DISTILL_LOCK_NAME = "distill.lock"
DISTILL_LOCK_ENV = "L8B2_DISTILL_LOCK_PATH"
ADOPTED_LEAF = "adopted"
LEDGER_NAME = "fold_source_adopted.txt"
DEFAULT_STATE_DIR = os.path.join(WORK, "logs", "tmp", "s8b16_state")
DEFAULT_BASE_URL = "http://127.0.0.1:8002"


def _document(answer):
    """`l8_contract.load_json` answers (document, error); a list of documents and a bare document also happen.

    Reading it wrong is not a crash: it is a state file that reads as empty, a cycle that reads as broken and a loop
    that forgets, on every restart, which generation it adopted.  So the shape is unwritten here, once."""
    if isinstance(answer, tuple):
        if len(answer) >= 2 and str(answer[1] or "").strip():
            log("the JSON answered with an error of its own: %s" % str(answer[1])[:200])
        answer = answer[0] if answer else {}
    if isinstance(answer, list):
        answer = answer[0] if answer else {}
    return answer if isinstance(answer, dict) else {}


def log(line):
    sys.stderr.write("l8b2loop: %s\n" % line)
    sys.stderr.flush()


# ------------------------------------------------------------------------------ the loop's memory
def now_s():
    return float(time.time())


def stamp(ts):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(float(ts or 0)))


def blank_state(state_dir, live_dir):
    """A loop that has never run: nothing adopted, nothing waiting, nothing broken."""
    return {"schema": 1, "state_dir": state_dir, "live_dir": live_dir,
            "active_generation": 0, "active_ledger": "", "history": [],
            "streak_no_promote": 0, "streak_errors": 0, "next_eligible_at": 0.0, "halted": "",
            "cycles": 0, "promotes": 0, "updates": 0, "updated_at": 0.0}


def read_state(state_dir, live_dir):
    path = os.path.join(state_dir, STATE_NAME)
    if not os.path.exists(path):
        return blank_state(state_dir, live_dir)
    try:
        doc = _document(kc.load_json(path))
    except Exception as exc:                                      # noqa: BLE001 - a torn file is a fresh memory
        log("%s is unreadable (%s), starting from an empty ledger" % (path, exc))
        return blank_state(state_dir, live_dir)
    base = blank_state(state_dir, live_dir)
    base.update({k: v for k, v in doc.items() if k in base})
    for key in ("active_generation", "cycles", "promotes", "updates", "streak_no_promote", "streak_errors"):
        try:
            base[key] = int(base.get(key) or 0)
        except (TypeError, ValueError):
            base[key] = 0
    if not isinstance(base.get("history"), list):
        base["history"] = []
    try:
        base["next_eligible_at"] = float(base.get("next_eligible_at") or 0.0)
    except (TypeError, ValueError):
        base["next_eligible_at"] = 0.0
    return base


def write_state(state_dir, state, now=None):
    """temp -> fsync -> os.replace.  A loop that is killed mid-write must not lose the generation it adopted."""
    os.makedirs(state_dir, exist_ok=True)
    path = os.path.join(state_dir, STATE_NAME)
    when = now_s() if now is None else float(now)
    state["updated_at"] = when
    state["updated_iso"] = stamp(when)
    state["updates"] = int(state.get("updates") or 0) + 1
    tmp = "%s.tmp%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, ensure_ascii=False, indent=1, sort_keys=True)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


class LoopLock:
    """One loop per state directory, or two of them would hot-swap over each other's shoulders."""

    def __init__(self, state_dir):
        self.state_dir = state_dir
        self.path = os.path.join(state_dir, LOCK_NAME)
        self.fd = None

    def acquire(self):
        """Fail-closed: an held lock is an answer, not a retry, and the answer says who holds the directory."""
        try:
            os.makedirs(self.state_dir, exist_ok=True)
        except OSError as exc:
            return {"ok": False, "path": self.path, "why": "the state directory could not be made: %s" % exc}
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        except OSError as exc:
            return {"ok": False, "path": self.path, "why": "the lock could not be opened: %s" % exc}
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            return {"ok": False, "path": self.path,
                    "why": "another loop holds %s (%s), so this one refuses to start beside it"
                           % (self.path, exc)}
        try:
            os.write(fd, ("%d %s\n" % (os.getpid(), stamp(now_s()))).encode())
        except OSError:
            pass
        self.fd = fd
        return {"ok": True, "path": self.path, "pid": os.getpid()}

    def release(self):
        if self.fd is not None:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None


class DistillLock:
    """One cycle's hold on the shared write window, or a busy skip that moves no counter.

    The same `flock(LOCK_EX | LOCK_NB)` contract as `LoopLock` above and as both distillers, on a path the operator
    names (`--distill-lock` / `L8B2_DISTILL_LOCK_PATH`).  An empty path means the feature is off and nothing is asked
    for -- the pre-O3-B behaviour, kept as the default.  Contention is not an error: the loop stands aside until the
    next poll, writes the skip into its record, and neither `streak_errors` nor `streak_no_promote` moves, because a
    neighbour holding the window is the two tools taking turns rather than a fault.  The file is never unlinked:
    unlinking a lock somebody else is waiting on moves the inode underneath them and leaves two holders.
    """

    def __init__(self, path):
        self.path = str(path or "").strip()
        self.fd = None

    @property
    def asked(self):
        return bool(self.path)

    def acquire(self):
        if not self.asked:
            return {"ok": True, "path": "", "asked": False, "why": ""}
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
        except OSError as exc:
            return {"ok": False, "path": self.path, "asked": True, "contended": False,
                    "why": "the distill lock's directory could not be made: %s" % exc}
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        except OSError as exc:
            return {"ok": False, "path": self.path, "asked": True, "contended": False,
                    "why": "the distill lock could not be opened: %s" % exc}
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            contended = int(getattr(exc, "errno", 0)) in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES)
            return {"ok": False, "path": self.path, "asked": True, "contended": contended,
                    "why": ("%s is held by an online distiller, so this cycle waits for the next gap"
                            % self.path) if contended else "the distill lock could not be taken: %s" % exc}
        try:
            os.ftruncate(fd, 0)
            os.write(fd, ("%d cycle %s\n" % (os.getpid(), stamp(now_s()))).encode())
        except OSError:
            pass
        self.fd = fd
        return {"ok": True, "path": self.path, "asked": True, "pid": os.getpid(), "why": ""}

    def release(self):
        if self.fd is None:
            return
        try:
            fcntl.flock(self.fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(self.fd)
        except OSError:
            pass
        self.fd = None


# ------------------------------------------------------------------------------ the six idle checks
class ServerProbe:
    """What the loop asks the running server and the card, through four functions a test can replace."""

    def __init__(self, base_url, free_floor=b2.VRAM_FLOOR_MIB):
        self.base = str(base_url).rstrip("/")
        self.port = oi.port_of(base_url)
        self.free_floor = int(free_floor)

    def health(self):
        return pilot.health(self.port)

    def fold_status(self):
        code, answer, _ms = pilot.http_json("%s/v1/l2/fold" % self.base, {"action": "status"}, timeout=15.0)
        return _door(code, answer, "POST /v1/l2/fold {action:status}")

    def tap_status(self):
        code, answer, _ms = pilot.http_json("%s/v1/l8/tap" % self.base, {"action": "status"}, timeout=15.0)
        return _door(code, answer, "POST /v1/l8/tap {action:status}")

    def in_flight(self):
        """Is anybody being served right now?  ``(count, what_says_so)``, or ``(None, why)`` when the server cannot say.

        Two shapes are read, and the order is the order the two views exist in.  The status-page view carries
        ``activity.in_flight`` (server.py:6551-6553), which is the counter this loop used to trust.  ``GET
        /metrics`` -- the endpoint production answers -- has ten blocks and none of them is ``activity``
        (server.py:6401-6462, and the live run of 2026-12-30 found an idle loop treating that as "cannot prove");
        what it does carry is ``live.state`` (idle / generating / reading / unloaded) and ``live.queued``
        (server.py:6412-6420), and the same fact is sitting in both: any state that is not ``idle``, or a queue
        with anything in it, means somebody is being served."""
        code, answer, _ms = pilot.http_json("%s/metrics" % self.base, timeout=10.0)
        if code != 200 or not isinstance(answer, dict):
            return None, "GET /metrics answered %s, so the loop cannot prove nobody is being served" % code
        activity = answer.get("activity")
        if isinstance(activity, dict):
            try:
                count = int(activity.get("in_flight") or 0)
            except (TypeError, ValueError):
                return None, "GET /metrics answered activity.in_flight=%r, which is not a number" % (
                    activity.get("in_flight"),)
            return count, "activity.in_flight=%d" % count
        live = answer.get("live")
        if not isinstance(live, dict):
            return None, ("GET /metrics answered neither an `activity` block nor a `live` block, so an active "
                          "request cannot be seen here (the fold door's answer is still the quiet-boundary proof)")
        state = str(live.get("state") or "").strip().lower()
        if not state:
            return None, "GET /metrics answered live.state=%r, which names no state at all" % (live.get("state"),)
        try:
            queued = int(live.get("queued") or 0)
        except (TypeError, ValueError):
            return None, "GET /metrics answered live.queued=%r, which is not a number" % (live.get("queued"),)
        if state != "idle":
            return max(1, queued), "live.state=%s, queued=%d" % (state, queued)
        if queued > 0:
            return queued, "live.queued=%d" % queued
        return 0, "live.state=idle, live.queued=0"

    def free_mib(self):
        return b2.free_vram_mib()

    def reload(self, ledger=""):
        """The one write this loop ever makes to a running engine: a no-stop L2FOLD reload."""
        return oi.answer_at(self.base, "/v1/l2/fold", oi.fold_ask("reload", ledger or ""), timeout=90.0)


def _door(code, answer, label):
    got = {"http": code, "ok": False, "armed": 0, "why": "", "problems": []}
    if isinstance(answer, dict):
        got["ok"] = bool(answer.get("ok"))
        try:
            got["armed"] = int(answer.get("armed") or 0)
        except (TypeError, ValueError):
            got["armed"] = 0
        got["why"] = str(answer.get("why") or "")[:200]
    else:
        got["why"] = str(answer)[:200]
    if not got["ok"]:
        got["problems"].append("%s answered %s%s" % (label, code, (": " + got["why"]) if got["why"] else ""))
    return got


def idle_checks(probe, state, floor_mib=b2.VRAM_FLOOR_MIB, settle_s=0.0, sleeper=time.sleep, now=None,
                stop=None):
    """Every door that has to be open before a cycle may start, checked in the cheap order and all of them named.

    1. the server answers 200 (it is never restarted here), 2. the fold door is armed (a reload onto a tier that is
    not folding is refused by engine.cu:2362), 3. the tap is armed (an unarmed tap hands the solver a 64-byte header),
    4. the 5070 holds the solver's floor free (guard 2 of l8b2_distill.py:262-283, fail-closed), 5. the cooldown from
    the last cycle has run out, 6. the server is serving nobody right now.  The fold door answering *is* a quiet
    boundary -- the exchange waits on the same FIFO a reload waits on -- so `in_flight` is the belt beside it: when
    the counter says busy the loop waits, and when the server has no such counter the loop settles by re-reading the
    doors `--idle-settle-s` apart and requiring them to say the same thing twice.  `stop` is the loop asking for
    its own slot back: a stop that arrives during the settle wait ends the wait, because waiting 600 s for a gap and
    then starting a 40-minute cycle into a desk that came back is exactly the accident this gate exists to stop."""
    started = now_s() if now is None else float(now)
    out = {"now": started, "health": 0, "fold_armed": 0, "tap_armed": 0, "free_mib": None,
           "floor_mib": int(floor_mib), "in_flight": None, "settled": "", "cooldown_left_s": 0.0,
           "ready": False, "problems": []}
    out["health"] = int(probe.health())
    if out["health"] != 200:
        out["problems"].append("/health answered %s: the server is not answering, and this loop may not restart it"
                               % out["health"])
        return out
    fold = probe.fold_status()
    out["fold_armed"] = int(fold.get("armed") or 0)
    out["problems"].extend(fold.get("problems") or [])
    if fold.get("ok") and not out["fold_armed"]:
        out["problems"].append("L2FOLD status answers armed=0: this process booted without the fold knobs, so there "
                               "is no difference for a reload to add")
    tap = probe.tap_status()
    out["tap_armed"] = int(tap.get("armed") or 0)
    out["problems"].extend(tap.get("problems") or [])
    if tap.get("ok") and not out["tap_armed"]:
        out["problems"].append("L8TAP status answers armed=0: this process booted without FNX_TAP_SPEC, so a window "
                               "would be handed over empty")
    free = probe.free_mib()
    out["free_mib"] = free
    if free is None:
        out["problems"].append("nvidia-smi --id=%s did not answer for free memory, so guard 2 cannot be checked"
                               % b2.GPU_UUID)
    elif int(free) < int(floor_mib):
        out["problems"].append("%s holds %s MiB free and the floor is %s: the idle window is not big enough to "
                               "distil in" % (b2.GPU_UUID, free, int(floor_mib)))
    left = float((state or {}).get("next_eligible_at") or 0.0) - started
    if left > 0:
        out["cooldown_left_s"] = round(left, 1)
        out["problems"].append("the cooldown has %s s left (last cycle %s), so nothing is distilled yet"
                               % (round(left, 1), stamp((state or {}).get("updated_at") or 0)))
    busy, why = probe.in_flight()
    out["in_flight"] = busy
    if busy is None and why:
        out["settled"] = "unproven: %s" % why
    elif busy:
        out["problems"].append("the server is serving right now (%s)" % (why or "activity.in_flight=%s" % busy))
    else:
        out["settled"] = "in_flight=0"
    # The settle pass is a *continuous* quiet gate, not a two-read sanity check: --idle-settle-s is the length of the
    # gap a human actually left, so the pass waits it out and then re-reads the counter (a `live.state` that flipped
    # to "generating" mid-wait means somebody is back) and the two doors (an unarmed door mid-wait is an engine that
    # was restarted under the loop).
    if not out["problems"] and busy in (0, None) and float(settle_s or 0) > 0:
        sleeper(float(settle_s))
        asked = str(stop() or "") if stop is not None else ""
        if asked:
            out["problems"].append("the slot was asked back while the loop waited %s s for a quiet boundary: %s"
                                   % (float(settle_s), asked))
            out["settled"] = "stopped"
        again_busy, again_why = probe.in_flight()
        if not out["problems"] and again_busy:
            out["problems"].append("the server started serving again inside the %s s wait (%s), so the gap moved and "
                                   "nothing is distilled" % (float(settle_s), again_why or "in_flight"))
            out["settled"] = "unstable"
        elif not out["problems"]:
            again_fold = probe.fold_status()
            again_tap = probe.tap_status()
            if not (again_fold.get("ok") and again_tap.get("ok") and int(again_fold.get("armed") or 0)
                    and int(again_tap.get("armed") or 0)):
                out["problems"].append("the doors did not answer the same way twice %s s apart, so the boundary was "
                                       "not quiet after all" % float(settle_s))
                out["settled"] = "unstable"
            else:
                out["settled"] = "settled twice, %s s apart%s" % (
                    float(settle_s), "" if again_busy == 0 else " (the request counter itself stayed unproven)")
    out["ready"] = not out["problems"]
    return out


# ------------------------------------------------------------------------------ the generations
def generation_leaf(number):
    return "gen_%04d" % int(number)


def next_generation(adopt_root):
    """The next free generation number under `<live>/adopted` (8b-5's own leaf rule, so both tools agree)."""
    return int(oi.next_generation_leaf(adopt_root)[4:])


def generation_dir(adopt_root, number):
    return os.path.join(adopt_root, generation_leaf(number))


def generation_ledger(adopt_root, number):
    return os.path.join(generation_dir(adopt_root, number), LEDGER_NAME)


def prune_generations(adopt_root, active_generation, keep):
    """Throw away the oldest adopted generations -- never the one the engine is standing on.

    An adopted directory is not a cache: its ledger is what a later rollback reloads, and deleting the active one
    under a live delta turns a certified difference into a reload nobody can satisfy."""
    keep = max(1, int(keep or 1))
    try:
        names = sorted(one for one in os.listdir(adopt_root)
                       if one.startswith("gen_") and one[4:].isdigit())
    except OSError:
        return {"kept": [], "removed": [], "active": generation_leaf(active_generation or 0)}
    active = generation_leaf(active_generation) if int(active_generation or 0) else ""
    behind = [one for one in names if one != active]
    gone = behind[:max(0, len(behind) - keep)]
    removed = []
    for one in gone:
        try:
            shutil.rmtree(os.path.join(adopt_root, one))
            removed.append(one)
        except OSError as exc:
            log("generation %s could not be pruned: %s" % (one, exc))
    return {"kept": [one for one in names if one not in gone], "removed": removed, "active": active}


def cycle_record(doc, rc, generation, argv):
    """What one cycle did, in the handful of figures the loop has to remember across a restart."""
    doc = doc or {}
    shift = doc.get("shift") or {}
    decision = doc.get("decision") or {}
    fired = doc.get("fired") or {}

    def side(row):
        if not isinstance(row, dict) or row.get("skipped"):
            return {}
        return {"before": row.get("before_pass_at_1"), "after": row.get("after_pass_at_1"),
                "delta": row.get("delta"), "regressed": bool(row.get("regressed"))}
    return {"generation": generation, "rc": int(rc or 0), "cycle_ok": bool(doc.get("ok")),
            "cycle_problems": list(doc.get("problems") or [])[:8], "aborted": str(doc.get("aborted") or ""),
            "interrupted": str(doc.get("interrupted") or ""),
            "took_s": doc.get("took_s"), "seats": list(doc.get("seats") or []), "rank": doc.get("rank"),
            # A cycle that aborted never reached its own decision, so its reason lives in `aborted` / `interrupted`.
            # Reading ONLY `decision.reason` is how the live grow run wrote `"reason": ""` into state.json for the
            # TypeError it had printed one line earlier (`grow_state_8010/grow_loop.log:3130-:3131`).
            "decision": str(decision.get("action") or ""),
            "reason": str(decision.get("reason") or doc.get("aborted") or doc.get("interrupted") or "")[:400],
            "experience": side(shift.get("experience")), "held_out": side(shift.get("held_out")),
            "fired": {"prefill": fired.get("delta"), "decode": fired.get("dec_delta")},
            "ledger": str(decision.get("promoted_ledger") or ""),
            "dir": str((decision.get("promoted") or {}).get("dir") or ""),
            "argv": list(argv or [])[:4] + ["..."] + list(argv or [])[-4:]}


def default_cycle(argv, json_out, guard=None):
    """One 8b-3/8b-5 cycle, in this process.  `guard` is the loop's answer to "may this cycle keep the slot".

    In-process on purpose: the cycle owns a stage it may have booted, a card it guarded three times and a stop it
    owes on every path, and a subprocess would hide all of that behind an exit code.  Its whole document is written
    to --json-out and read back, so the loop never has to parse a printed page."""
    import io as _io
    import contextlib
    captured = _io.StringIO()
    try:
        with contextlib.redirect_stdout(captured):
            rc = oi.main(argv, abort=guard)
    except Exception as exc:                                      # noqa: BLE001 - the loop has to survive its cycle
        return {"rc": 1, "doc": {}, "raised": "%s: %s" % (type(exc).__name__, exc)}
    doc = {}
    try:
        doc = _document(kc.load_json(json_out))
    except Exception:                                             # noqa: BLE001 - rc and the tail are still news
        doc = {}
    return {"rc": int(rc or 0), "doc": doc if isinstance(doc, dict) else {},
            "tail": captured.getvalue().strip().splitlines()[-3:]}


def accepts_abort_callback(cycle):
    """Was this cycle written to be handed the loop's guard?  Cycles written before 8b-6.1 answer (argv, json_out)
    only, and a desk or a test that hands one of those must keep working -- so the arity is asked, never assumed."""
    try:
        parameters = inspect.signature(cycle).parameters.values()
    except (TypeError, ValueError):
        return False
    positional = 0
    for one in parameters:
        if one.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            positional += 1
        elif one.kind is inspect.Parameter.VAR_POSITIONAL:
            return True
    return positional >= 3


# ------------------------------------------------------------------------------ the loop
class IdleLoop:
    def __init__(self, args, probe=None, cycle=None, now=now_s, sleeper=time.sleep):
        self.args = args
        self.state_dir = os.path.abspath(str(args.state_dir))
        self.live_dir = os.path.abspath(str(args.out_dir or os.path.join(self.state_dir, "live")))
        self.adopt_root = os.path.join(self.live_dir, ADOPTED_LEAF)
        self.probe = probe or ServerProbe(args.base_url, args.free_mib_floor)
        self.cycle = cycle or default_cycle
        self.now = now
        self.sleeper = sleeper
        self.stop_requested = ""
        self.in_cycle = False
        self.cycle_started = 0.0
        self.stop_grace_s = float(getattr(args, "stop_grace_s", 8.0) or 0.0)
        self._old_sigalrm = None
        self.cycle_takes_guard = accepts_abort_callback(self.cycle)
        self.state = read_state(self.state_dir, self.live_dir)
        self.base_url = str(args.base_url).rstrip("/")
        # `--distill-lock` / L8B2_DISTILL_LOCK_PATH: empty (the default) keeps this loop exactly as it was, holding
        # nothing but its own `loop.lock` and never asking an online distiller for a window
        self.distill = DistillLock(getattr(args, "distill_lock", "") or "")

    # ------------------------------------------------------------------ handing the slot back
    def guard(self):
        """Why the cycle running right now should stop where it stands, or "" to let it finish.

        Three things can ask for the slot back: a signal (`stop_requested`), `--max-cycle-s` (a cycle that has been
        chewing the inference slot longer than anybody is willing to wait -- the live grow run of 2026-12-30 spent 41
        minutes in one), and the server starting to serve again.  The cycle is asked at its question boundaries, which
        are a whole prefill apart, so one cheap `GET /metrics` per boundary is not a hot path and is not cached: an
        answer that is 15 s old would be exactly the wrong answer for a desk that just came back."""
        if self.stop_requested:
            return "%s asked this loop to stop" % self.stop_requested
        limit = float(getattr(self.args, "max_cycle_s", 0.0) or 0.0)
        if limit > 0 and self.cycle_started > 0:
            spent = self.now() - self.cycle_started
            if spent >= limit:
                return "--max-cycle-s %s s ran out after %s s in the slot" % (int(limit), int(spent))
        busy, why = self.probe.in_flight()
        if busy:
            return "the server has a request to serve again (%s)" % (why or "in_flight=%s" % busy)
        return ""

    def _arm_escalation(self):
        """A stop that cannot reach a question boundary still has to reach the process.

        The launcher gives this loop 90 s before SIGKILL, and a cycle in the middle of a long prompt would take all
        of it and leave the engine on an uncertified ledger.  So once a stop has been asked *while a cycle owns the
        slot*, an alarm is set for --stop-grace-s; when it fires it raises the cycle's own CycleAbort where the cycle
        stands, which walks into l8b2_online_idle.py's way-back reload and lands the engine in one `L2FOLD reload`.
        The alarm is only ever armed inside a cycle, and cleared the moment the cycle is over."""
        if not hasattr(signal, "setitimer") or self.stop_grace_s <= 0:
            return False

        def fired(_signum, _frame):
            raise oi.CycleAbort("no question boundary was reached within %s s of %s"
                                % (int(self.stop_grace_s), self.stop_requested or "the stop"))

        try:
            self._old_sigalrm = signal.signal(signal.SIGALRM, fired)
            signal.setitimer(signal.ITIMER_REAL, self.stop_grace_s)
        except (ValueError, OSError, RuntimeError, AttributeError):
            self._old_sigalrm = None
            return False
        return True

    def _disarm_escalation(self):
        """The alarm outlives nothing: an interrupt between cycles would land in the loop's own reload."""
        if not hasattr(signal, "setitimer"):
            return
        try:
            signal.setitimer(signal.ITIMER_REAL, 0)
            if self._old_sigalrm is not None:
                signal.signal(signal.SIGALRM, self._old_sigalrm)
                self._old_sigalrm = None
        except (ValueError, OSError, RuntimeError, AttributeError):
            pass

    # ------------------------------------------------------------------ bookkeeping
    def save(self):
        return write_state(self.state_dir, self.state, self.now())

    def cooldown_s(self, streak):
        """Rejects cost more each time: base * 2**(streak-1), capped, so a stuck cycle stops eating the idle time."""
        base = float(self.args.base_cooldown_s)
        cap = float(self.args.max_cooldown_s)
        steps = max(0, int(streak) - 1)
        return min(cap, base * float(2 ** min(steps, 20)))

    def arm_cooldown(self, streak, reason=""):
        when = self.now() + self.cooldown_s(streak)
        self.state["next_eligible_at"] = when
        return {"cooldown_s": round(self.cooldown_s(streak), 1), "eligible_at": stamp(when), "why": reason}

    # ------------------------------------------------------------------ what a cycle would be asked
    def cycle_argv(self, generation):
        args = self.args
        promote_dir = generation_dir(self.adopt_root, generation)
        json_out = os.path.join(self.live_dir, "run_%s.json" % generation_leaf(generation))
        argv = ["--base-url", self.base_url, "--seat", args.seat, "--rank", str(args.rank),
                "--rows", str(args.rows), "--tap-cap", str(args.tap_cap),
                "--coding-set", args.coding_set, "--confirm-set", args.confirm_set,
                "--mother-gguf", args.mother_gguf, "--out-dir", self.live_dir, "--json-out", json_out,
                "--temperature", str(args.temperature)]
        if args.eval_set:
            argv += ["--eval-set", args.eval_set]
        if args.max_tokens:
            argv += ["--max-tokens", str(args.max_tokens)]
        if int(args.coding_max_tokens or 0) > 0:
            argv += ["--coding-max-tokens", str(args.coding_max_tokens)]
        if args.solver_python:
            argv += ["--solver-python", args.solver_python]
        for flag, on in (("--distill-code-tokens", args.code_tokens), ("--use-reference-teacher", args.reference_teacher),
                         ("--focus-failed", args.focus_failed), ("--boot", args.boot)):
            if on:
                argv.append(flag)
        # the two doors 8b-6 exists for: adopt when it is better, and come back to what was adopted when it is not
        argv += ["--keep-on-pass", "--min-gain", str(args.min_gain), "--promote-dir", promote_dir]
        active = str(self.state.get("active_ledger") or "")
        if active:
            argv += ["--rollback-ledger", active]
        return argv

    # ------------------------------------------------------------------ one cycle
    def run_once(self):
        """The idle proof, then at most one cycle.  A cycle that did not start costs nothing and is still written down."""
        checked = idle_checks(self.probe, self.state, self.args.free_mib_floor, self.args.idle_settle_s,
                              self.sleeper, self.now(), self.guard)
        record = {"at": self.now(), "at_iso": stamp(self.now()), "checks": checked}
        if not checked["ready"]:
            record["action"] = "skipped"
            log("skipped: %s" % " | ".join(checked["problems"][:3]))
            return record
        return self._in_shared_window(record)

    def _in_shared_window(self, record):
        """Take the distillers' lock for the write half of a cycle, and hand it back before the sleep.

        The idle proof above is read-only -- `GET /metrics`, the two doors, one `nvidia-smi` -- so it never needs the
        window and never takes it.  What does need it is the cycle: it distils, and an online distiller reading an HDD
        slice and offering a copy-on-write row is doing the same thing in the same inference gap.  A contention here
        is the two tools taking turns: `action="skipped"`, no streak moves, no cooldown is armed, and the next poll is
        `--poll-s` away.
        """
        if not self.distill.asked:
            return self._run_cycle(record)
        held = self.distill.acquire()
        record["distill_lock"] = held
        if not held["ok"]:
            record["action"] = "skipped"
            record.setdefault("checks", {}).setdefault("problems", []).append(held["why"])
            log("skipped: %s" % held["why"])
            return record
        try:
            return self._run_cycle(record)
        finally:
            self.distill.release()

    def _run_cycle(self, record):
        """The cycle itself: the pipeline, its gate, the state it leaves behind, and the known-good landing."""
        generation = next_generation(self.adopt_root)
        # the cycle writes its run document, its banks and its staging GGUF under live_dir, so the directory is the
        # loop's to make -- a first cycle on a fresh state directory would otherwise die on its first open
        try:
            os.makedirs(self.live_dir, exist_ok=True)
        except OSError as exc:
            record["action"] = "skipped"
            record["checks"]["problems"].append("the loop's working directory %s could not be made: %s"
                                                % (self.live_dir, exc))
            return record
        argv = self.cycle_argv(generation)
        self.in_cycle = True
        self.cycle_started = self.now()
        try:
            json_out = argv[argv.index("--json-out") + 1]
            if self.cycle_takes_guard:
                got = self.cycle(argv, json_out, self.guard) or {}
            else:                                     # a cycle that never learned to be interrupted (pre-8b-6.1)
                got = self.cycle(argv, json_out) or {}
        except Exception as exc:                                  # noqa: BLE001 - a cycle that explodes is a result
            got = {"rc": 1, "doc": {}, "raised": "%s: %s" % (type(exc).__name__, exc)}
        finally:
            self.in_cycle = False
            self.cycle_started = 0.0
            self._disarm_escalation()
        doc, rc = got.get("doc") or {}, int(got.get("rc") or 0)
        row = cycle_record(doc, rc, generation, argv)
        row["raised"] = str(got.get("raised") or "")
        record["cycle"] = row
        self.state["cycles"] = int(self.state.get("cycles") or 0) + 1
        errored = bool(row["raised"]) or not doc or bool(row["aborted"]) or \
            (rc != 0 and not row["decision"]) or bool((doc.get("decision") or {}).get("problems"))
        interrupted = str(row["interrupted"] or "")
        if not interrupted and row["raised"].startswith("CycleAbort"):
            interrupted = row["raised"]      # a fake cycle (or the alarm between boundaries) that never caught it
        if interrupted:
            # The measurement is unfinished, which is not the same fact as "the difference is flat" and not a broken
            # pipeline either: the operator, the clock or a request came back, which is the whole point of an idle
            # loop.  So neither streak moves, the cooldown is a normal gap, and the engine goes to the ledger the
            # loop trusted before the cycle -- which the cycle itself has usually already done, in 1 ms.
            record["action"] = "interrupted"
            record["reason"] = interrupted[:400]
            record["cooldown"] = self.arm_cooldown(1, "interrupted: %s" % interrupted)
            already = doc.get("rollback") or {}
            if already.get("ok") or already.get("skipped"):
                record["cycle_landed"] = {"ledger": str(already.get("ledger") or ""), "gen": already.get("gen"),
                                          "restored": already.get("restored")}
            else:
                record["landed"] = self._land_on_known_good("the cycle gave the slot back: %s" % interrupted)
            log("gen_%04d interrupted: %s" % (generation, interrupted[:160]))
        elif row["decision"] == "promote" and row["ledger"] and os.path.exists(row["ledger"]):
            self.state["active_generation"] = generation
            self.state["active_ledger"] = row["ledger"]
            self.state["promotes"] = int(self.state.get("promotes") or 0) + 1
            self.state["streak_no_promote"] = 0
            self.state["streak_errors"] = 0
            self.state["halted"] = ""
            record["action"] = "promote"
            record["cooldown"] = self.arm_cooldown(1, "promoted: the next gap is a normal gap")
            log("gen_%04d adopted: %s" % (generation, row["ledger"]))
        else:
            self.state["streak_no_promote"] = int(self.state.get("streak_no_promote") or 0) + 1
            if errored:
                self.state["streak_errors"] = int(self.state.get("streak_errors") or 0) + 1
            else:
                self.state["streak_errors"] = 0
            record["action"] = "error" if errored else "rollback"
            # Whatever the cycle called it -- its own decision, an abort, an exception the cycle could not catch, or
            # the first problem it printed -- a rejected generation has to SAY why, in the record and in the log
            # line.  The live grow run's gen_0006 was logged as `rejected (error): ` with nothing after the colon.
            why = str(row["reason"] or row["raised"] or "; ".join(row["cycle_problems"][:2]) or "no move")
            record["reason"] = why[:400]
            record["cooldown"] = self.arm_cooldown(self.state["streak_no_promote"], "rejected: %s" % why[:200])
            # a rejected generation keeps nothing: its adopted directory was never written, and anything the cycle
            # left behind there would look like a generation a later rollback could load
            stale = generation_dir(self.adopt_root, generation)
            if os.path.isdir(stale) and generation_leaf(generation) not in [one for one in
                                                                            (os.path.basename(self.state.get("active_ledger")
                                                                                             or "").split(os.sep))]:
                if os.path.isdir(stale) and not os.path.exists(generation_ledger(self.adopt_root, generation)):
                    try:
                        shutil.rmtree(stale)
                        record["discarded"] = os.path.basename(stale)
                    except OSError:
                        pass
            log("gen_%04d rejected (%s): %s" % (generation, record["action"], why[:200]))
            if errored and (row["aborted"] or not doc):
                # A cycle that died on the way out cannot hand the engine back either: the live run of 2026-12-30
                # raised inside its own adoption and left the *temporary* ledger loaded at gen 1 in a server nobody
                # restarted.  Land it on whatever this loop trusted before the cycle -- for a loop that has never
                # adopted anything, the boot's own empty ledger, which is the mother -- exactly as a signal would.
                record["landed"] = self._land_on_known_good(
                    "the cycle came back broken: %s" % (row["raised"] or row["aborted"] or "no document at all"))
            if int(self.state["streak_errors"]) >= int(self.args.max_consecutive_errors):
                self.state["halted"] = ("%d cycles in a row came back broken (last: %s), so the loop stops rather "
                                        "than spending every idle gap on a pipeline that does not work"
                                        % (self.state["streak_errors"], row["raised"] or row["reason"]
                                           or "; ".join(row["cycle_problems"][:2])))
                log("halted: %s" % self.state["halted"])
        self.state["history"] = (self.state.get("history") or [])[-int(self.args.history_keep):]
        self.state["history"].append({"generation": generation, "at": row.get("at_iso") or stamp(self.now()),
                                      "action": record.get("action"), "decision": row["decision"],
                                      "reason": record.get("reason") or row["reason"], "ledger": row["ledger"],
                                      "seats": row["seats"],
                                      "rank": row["rank"], "experience": row["experience"],
                                      "held_out": row["held_out"], "fired": row["fired"], "rc": row["rc"]})
        pruned = prune_generations(self.adopt_root, self.state["active_generation"], self.args.keep_generations)
        if pruned["removed"]:
            record["pruned"] = pruned["removed"]
        self.save()
        return record

    # ------------------------------------------------------------------ the way back, by hand
    def reload(self, ledger, reason=""):
        """One no-stop L2FOLD reload, answered and never thrown.  The probe owns the door: a dry desk, a test and a
        loop pointed at a different server all answer it the same way."""
        door = getattr(self.probe, "reload", None)
        if not callable(door):
            return {"ok": False, "problems": ["the probe cannot reload: it answers no `reload(ledger)`"]}
        try:
            answer = door(ledger or "")
        except Exception as exc:                                  # noqa: BLE001 - a refused write is a report
            return {"ok": False, "problems": ["the reload raised %s: %s" % (type(exc).__name__, exc)]}
        if not isinstance(answer, dict):
            return {"ok": False, "problems": ["the reload answered %r" % (answer,)]}
        answer["problems"] = list(answer.get("problems") or [])
        return answer

    def rollback_to(self, target, reason=""):
        """Put a named adopted generation -- or the mother -- into the running engine, and remember it."""
        out = {"target": str(target or ""), "ledger": "", "ok": False, "problems": [], "state": {}}
        text = str(target or "").strip().lower()
        number = 0
        if text in ("", "empty", "mother", "boot", "0"):
            out["ledger"] = ""
        else:
            digits = "".join(ch for ch in text if ch.isdigit())
            if not digits:
                out["problems"].append("%r names neither a generation (gen_0002 / 2) nor `empty`" % target)
                return out
            number = int(digits)
            leaf = generation_ledger(self.adopt_root, number)
            if not os.path.exists(leaf):
                out["problems"].append("there is no adopted generation %s (%s is not on the drive), so there is "
                                       "nothing to reload" % (generation_leaf(number), leaf))
                return out
            out["ledger"] = leaf
        answer = self.reload(out["ledger"], "rollback_to")
        out["reload"] = answer
        out["problems"] = list(answer.get("problems") or [])
        out["ok"] = bool(answer.get("ok"))
        if out["ok"]:
            self.state["active_ledger"] = out["ledger"]
            self.state["active_generation"] = int(number or 0)
            self.state["streak_no_promote"] = 0
            self.state["streak_errors"] = 0
            self.state["halted"] = ""
            self.state["history"] = (self.state.get("history") or []) + [
                {"at": stamp(self.now()), "action": "rollback_to", "ledger": out["ledger"],
                 "generation": self.state["active_generation"], "reason": str(reason or "asked by hand"),
                 "took_ms": answer.get("took_ms"), "gen": answer.get("gen")}]
            self.save()
        return out

    # ------------------------------------------------------------------ running
    def status(self):
        state = self.state
        adopted = []
        try:
            adopted = sorted(one for one in os.listdir(self.adopt_root) if one.startswith("gen_"))
        except OSError:
            pass
        return {"state_dir": self.state_dir, "live_dir": self.live_dir, "adopted": adopted,
                "active_generation": state.get("active_generation"), "active_ledger": state.get("active_ledger"),
                "cycles": state.get("cycles"), "promotes": state.get("promotes"),
                "streak_no_promote": state.get("streak_no_promote"), "streak_errors": state.get("streak_errors"),
                "halted": state.get("halted"),
                "eligible_at": stamp(state.get("next_eligible_at") or 0),
                "updated_at": state.get("updated_iso") or "", "history": (state.get("history") or [])[-10:]}

    def install_signals(self):
        def caught(signum, _frame):
            name = {int(signal.SIGTERM): "SIGTERM", int(signal.SIGINT): "SIGINT"}.get(int(signum), str(signum))
            self.stop_requested = name
            log("%s received%s" % (name, " during a cycle" if self.in_cycle else ""))
            if self.in_cycle and self._arm_escalation():
                log("the cycle gets %s s to reach a question boundary before it is interrupted where it stands"
                    % int(self.stop_grace_s))
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, caught)
            except (ValueError, OSError):
                pass

    def run_forever(self):
        self.install_signals()
        stop_after = int(self.args.max_cycles or 0)
        done = 0
        while not self.stop_requested:
            record = self.run_once()
            if record.get("action") in ("promote", "rollback", "error"):
                done += 1
            if str(self.state.get("halted") or ""):
                return 3
            if stop_after and done >= stop_after:
                break
            self.sleeper(float(self.args.poll_s))
        if self.stop_requested:
            self._land_on_known_good("asked to stop on %s" % self.stop_requested)
        return 0

    def _land_on_known_good(self, reason=""):
        """A stop must leave the engine on the ledger the loop trusted before the cycle, not on a half-measured one."""
        active = str(self.state.get("active_ledger") or "")
        answer = self.reload(active, reason)
        out = {"asked_for": active or "(the boot's own fold source: the mother)", "reload": answer,
               "problems": list(answer.get("problems") or [])}
        self.save()
        return out


# ------------------------------------------------------------------------------ the plan a dry run answers
def dry_plan(args):
    """The whole loop, without asking the server, the card or the cycle for anything.

    Everything a dry run answers is on the drive or in the arguments: the seat list against the mother's cut rules
    (l8_fork.py:418 refuses the nine `Q2_0` layers outright), the tier budget the boot will carry, the state the loop
    woke up to, the argv the next cycle would be handed, and which generation directories would be pruned.  No
    network call, no nvidia-smi -- the desk that is checking whether a loop *could* run does not disturb the one
    that is running."""
    out = {"step": "8b-6.idle_loop", "mode": "dry-run", "ok": True, "problems": [],
           "network_calls": 0, "card_calls": 0, "base_url": str(args.base_url).rstrip("/"),
           "state_dir": os.path.abspath(str(args.state_dir)),
           "live_dir": os.path.abspath(str(args.out_dir or os.path.join(args.state_dir, "live")))}
    seats = [one.strip() for one in str(args.seat).split(",") if one.strip()]
    out["seats"], out["rank"], out["rows"] = seats, int(args.rank), int(args.rows)
    state_dir = os.path.abspath(str(args.state_dir))
    live_dir = os.path.abspath(str(args.out_dir or os.path.join(state_dir, "live")))
    state = read_state(state_dir, live_dir)
    out["state"] = {"active_generation": state.get("active_generation"), "active_ledger": state.get("active_ledger"),
                    "cycles": state.get("cycles"), "promotes": state.get("promotes"),
                    "streak_no_promote": state.get("streak_no_promote"), "streak_errors": state.get("streak_errors"),
                    "halted": state.get("halted"), "eligible_at": stamp(state.get("next_eligible_at") or 0),
                    "would_reset_halt": bool(state.get("halted"))}
    for label, path in (("coding set", args.coding_set), ("confirm set", args.confirm_set),
                        ("mother shard", args.mother_gguf)):
        if not os.path.exists(path):
            out["problems"].append("%s is not on the drive: %s" % (label, path))
    if args.eval_set and not os.path.exists(args.eval_set):
        out["problems"].append("eval set is not on the drive: %s" % args.eval_set)
    # the mother answers the Q2_0 question from its header alone -- file reads, no card, no engine
    pairs = []
    for one in seats:
        try:
            layer, expert = str(one).split(":")
            pairs.append((int(layer), int(expert)))
        except ValueError:
            out["problems"].append("seat %r is not a layer:expert pair" % one)
    cut = b2.cut_rules_or_none(args.mother_gguf, pairs) if pairs else None
    out["cut_rules"] = cut
    if cut is None:
        out["notes"] = out.get("notes", []) + ["the mother's header could not be read, so the cut-rule check is the "
                                               "solver's to answer (l8_fork.py:418) when the cycle runs"]
    else:
        uncuted = [int(one["layer"]) for one in (cut.get("layers") or []) if not one.get("cut_ok")]
        if uncuted:
            out["problems"].append("layer(s) %s cannot be crystallized by this mother (%s), so a seat there is a "
                                   "cycle the solver will refuse"
                                   % (sorted(set(uncuted)),
                                      "; ".join(sorted({str(one.get("why")) for one in (cut.get("layers") or [])
                                                        if not one.get("cut_ok")}))[:300]))
    bundled = bool(len(seats) > 1 and int(args.rank) > 1)
    choice = pilot.fold_mib_choice(pilot.fold_rank_terms(seats, int(args.rank), bundled))
    out["fold_mib"] = int(choice["mib"])
    out["fold_mib_plan"] = choice
    out["idle_settle_s"] = float(args.idle_settle_s or 0.0)
    out["max_cycle_s"] = float(getattr(args, "max_cycle_s", 0.0) or 0.0)
    out["stop_grace_s"] = float(getattr(args, "stop_grace_s", 0.0) or 0.0)
    loop = IdleLoop(args, probe=_QuietProbe(), cycle=lambda argv, json_out: {"rc": 0, "doc": {}})
    generation = next_generation(loop.adopt_root)
    out["next_generation"] = generation_leaf(generation)
    out["next_cycle_argv"] = loop.cycle_argv(generation)
    leaves = sorted(one for one in (os.listdir(loop.adopt_root) if os.path.isdir(loop.adopt_root) else [])
                    if one.startswith("gen_"))
    out["adopted_on_drive"] = leaves
    active_leaf = generation_leaf(state["active_generation"]) if int(state.get("active_generation") or 0) else ""
    out["prune_plan"] = {"keep": int(args.keep_generations), "active": active_leaf,
                         "would_keep": [], "would_remove": []}
    out["idle_checks_that_would_run"] = ["GET /health", "POST /v1/l2/fold {action:status}",
                                         "POST /v1/l8/tap {action:status}",
                                         "nvidia-smi --id=%s --query-gpu=memory.free (floor %d MiB)"
                                         % (b2.GPU_UUID, int(args.free_mib_floor)),
                                         "the cooldown from state.json",
                                         "GET /metrics live.state / live.queued (activity.in_flight when the "
                                         "server's view carries one)",
                                         "the same counter and the two doors again after %s s of unbroken quiet"
                                         % float(args.idle_settle_s or 0.0),
                                         "the same guard again at every question boundary inside the cycle "
                                         "(a signal, --max-cycle-s %s s, or a request that came back)"
                                         % int(float(getattr(args, "max_cycle_s", 0.0) or 0.0))]
    out["ok"] = not out["problems"]
    return out


class _QuietProbe:
    """The probe a dry run carries: it answers nothing, because a dry run asks the drive and not the machine."""

    def __init__(self):
        self.calls = 0

    def health(self):
        self.calls += 1
        return 0

    def fold_status(self):
        self.calls += 1
        return _door(0, None, "dry")

    def tap_status(self):
        self.calls += 1
        return _door(0, None, "dry")

    def in_flight(self):
        self.calls += 1
        return None, "dry-run: the server was not asked"

    def free_mib(self):
        self.calls += 1
        return None


def build_parser():
    ap = argparse.ArgumentParser(description="Step 8b-6: distil in the gaps of a live inference server, adopt what "
                                             "helps and take back what does not, without ever restarting it.")
    ap.add_argument("--base-url", dest="base_url", default=DEFAULT_BASE_URL,
                    help="the inference server to watch (default 8002: production's 8010 is never the default)")
    ap.add_argument("--seat", default=oi.DEFAULT_SEATS, help="the seat list a cycle taps and distils")
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--tap-cap", dest="tap_cap", type=int, default=2048)
    ap.add_argument("--coding-set", dest="coding_set", default=lt.ONLINE_EXP_SET,
                    help="the experience set a cycle asks, fails and is taught through (default the 12 online "
                         "questions l8_teacher.py:44 ships)")
    ap.add_argument("--eval-set", dest="eval_set", default=lt.ONLINE_HELDOUT_SET,
                    help="the held-out set that decides whether a difference generalised (default the other 12; "
                         "an empty value drops the held-out side of the gate)")
    ap.add_argument("--confirm-set", dest="confirm_set", default=oi.CONFIRM_SET)
    ap.add_argument("--mother-gguf", dest="mother_gguf", default=pilot.MOTHER_DEFAULT)
    ap.add_argument("--solver-python", dest="solver_python", default=os.environ.get(pilot.SOLVER_ENV, ""))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", dest="max_tokens", type=int, default=0,
                    help="0 keeps the cycle's own default; see --coding-max-tokens for a floor")
    ap.add_argument("--coding-max-tokens", dest="coding_max_tokens", type=int, default=0,
                    help="a floor for the question sets' max_tokens, handed to every cycle")
    ap.add_argument("--distill-code-tokens", dest="code_tokens", action="store_true")
    ap.add_argument("--use-reference-teacher", dest="reference_teacher", action="store_true")
    ap.add_argument("--focus-failed", dest="focus_failed", action="store_true")
    ap.add_argument("--boot", action="store_true", help="let a cycle start the stage itself, and stop it at the end")
    ap.add_argument("--min-gain", dest="min_gain", type=float, default=0.0)
    ap.add_argument("--state-dir", dest="state_dir", default=DEFAULT_STATE_DIR)
    ap.add_argument("--distill-lock", dest="distill_lock", default=os.environ.get(DISTILL_LOCK_ENV, ""),
                    help="a lock file shared with the online distillers (env %s): held only across a cycle's write "
                         "half and released before the sleep, so a 30-minute loop that is idle is not a loop that is "
                         "busy.  Empty (the default) asks for nothing, which is this loop's behaviour before the "
                         "online bakes existed; point it at the same path as xmoe_rw's XMOE_RW_DISTILL_LOCK_PATH and "
                         "tools/online_distill_deepseek.py --lock-path to make all three take turns"
                         % DISTILL_LOCK_ENV)
    ap.add_argument("--out-dir", dest="out_dir", default="", help="where a cycle works (default <state-dir>/live)")
    ap.add_argument("--free-mib-floor", dest="free_mib_floor", type=int, default=b2.VRAM_FLOOR_MIB,
                    help="guard 2: the 5070 has to hold at least this much free before a cycle may distil")
    ap.add_argument("--idle-settle-s", dest="idle_settle_s", type=float, default=2.0,
                    help="how long the gap has to stay quiet before a cycle starts: the request counter and the two "
                         "doors are re-read after the wait, and anything that moved (or a stop that arrived) skips "
                         "the cycle.  Production runs this at 600 -- a cycle is longer than a coffee break")
    ap.add_argument("--poll-s", dest="poll_s", type=float, default=30.0)
    ap.add_argument("--base-cooldown-s", dest="base_cooldown_s", type=float, default=600.0)
    ap.add_argument("--max-cooldown-s", dest="max_cooldown_s", type=float, default=21600.0)
    ap.add_argument("--max-consecutive-errors", dest="max_consecutive_errors", type=int, default=3)
    ap.add_argument("--keep-generations", dest="keep_generations", type=int, default=3)
    ap.add_argument("--history-keep", dest="history_keep", type=int, default=64)
    ap.add_argument("--max-cycles", dest="max_cycles", type=int, default=0,
                    help="with no --once: stop after this many cycles ran (0 = run until stopped)")
    ap.add_argument("--max-cycle-s", dest="max_cycle_s", type=float, default=1800.0,
                    help="give the inference slot back this many seconds into a cycle, at the next question boundary "
                         "(0 = no limit).  An interrupted cycle is landed on the known-good ledger and is counted "
                         "neither as a rejection nor as an error: the grow run of 2026-12-30 held the slot 41 minutes")
    ap.add_argument("--stop-grace-s", dest="stop_grace_s", type=float, default=8.0,
                    help="how long a cycle gets to reach a question boundary after SIGTERM/SIGINT before the alarm "
                         "interrupts it where it stands and the way-back reload runs (0 = wait for the boundary)")
    ap.add_argument("--once", action="store_true", help="check the gap, run one cycle if it is open, and exit")
    ap.add_argument("--status", action="store_true", help="print what the loop remembers and exit")
    ap.add_argument("--rollback-to", dest="rollback_to", default="",
                    help="reload this adopted generation (`gen_0002` / `2`) or `empty` for the mother, and exit")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true",
                    help="answer the plan without asking the server, the card or the cycle anything")
    ap.add_argument("--json-out", dest="json_out", default="")
    return ap


def main(argv=None, probe=None, cycle=None):
    args = build_parser().parse_args(argv)
    rc = 0
    if args.dry_run:
        doc = dry_plan(args)
    elif args.status:
        loop = IdleLoop(args, probe=probe or _QuietProbe(), cycle=cycle)
        doc = {"step": "8b-6.idle_loop", "mode": "status", "ok": True, "problems": [],
               "status": loop.status()}
        log("adopted generations: %s" % (", ".join(doc["status"]["adopted"]) or "none"))
        log("active: gen_%04d at %s" % (int(doc["status"]["active_generation"] or 0),
                                        doc["status"]["active_ledger"] or "the mother (an empty ledger)"))
    elif args.rollback_to:
        loop = IdleLoop(args, probe=probe, cycle=cycle)
        got = loop.rollback_to(args.rollback_to)
        doc = {"step": "8b-6.idle_loop", "mode": "rollback-to", "ok": bool(got["ok"]) and not got["problems"],
               "problems": list(got["problems"]), "rollback": got, "status": loop.status()}
    else:
        loop = IdleLoop(args, probe=probe, cycle=cycle)
        lock = LoopLock(args.state_dir)
        held = lock.acquire()
        doc = {"step": "8b-6.idle_loop", "mode": "once" if args.once else "resident", "ok": True, "problems": [],
               "lock": held, "base_url": str(args.base_url).rstrip("/"), "state_dir": loop.state_dir,
               "live_dir": loop.live_dir}
        if not held["ok"]:
            doc["ok"] = False
            doc["problems"].append(held["why"])
            rc = 1
        else:
            try:
                if args.once:
                    record = loop.run_once()
                    doc["record"] = record
                    doc["status"] = loop.status()
                    rc = 0
                else:
                    rc = loop.run_forever()
                    doc["status"] = loop.status()
                if str(loop.state.get("halted") or ""):
                    doc["halted"] = loop.state["halted"]
                    doc["problems"].append(loop.state["halted"])
                    rc = 3 if rc != 3 else rc
            finally:
                lock.release()
        doc["ok"] = not doc["problems"]
    if args.json_out:
        kc.dump_json(args.json_out, doc)
    print(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True))
    if doc["ok"]:
        return 0
    return rc if "rc" in locals() and int(rc or 0) else 1


if __name__ == "__main__":
    sys.exit(main())
