#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 8b-6 / Phase B: the idle loop's own contract, with only the outside world faked.

Nothing here touches a card, an engine or a socket: the probe and the cycle are handed in, and the loop is judged on
what it decides, what it writes into `state.json`, and what it refuses to do.  The arithmetic the loop borrows
(`fold_mib_choice`, the generation leaves, the cut rules) is checked against the tools that own it.
"""
from __future__ import annotations

import io
import json
import os
import signal
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import l8b2_distill as b2              # noqa: E402
import l8b2_idle_loop as ll            # noqa: E402
import l8b2_pilot as pilot             # noqa: E402
import l8b2_online_idle as oi          # noqa: E402

SIX = "24:370,40:449,27:311,44:402,3:78,15:494"


class Clock:
    """A test's clock.  A rejected cycle puts its successor away by design, so a test that wants three cycles in a
    row has to be the one that says time passed -- advancing the clock is what waiting for a gap means here."""

    def __init__(self, start=1798500000.0):
        self.t = float(start)

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += float(seconds)
        return self.t


def _tmp(tag):
    root = tempfile.mkdtemp(prefix="l8b2loop-%s-" % tag)
    return root


class _Capture:
    def __init__(self):
        self.buffer = []

    def write(self, text):
        self.buffer.append(str(text))
        return len(str(text))

    def flush(self):
        pass

    def text(self):
        return "".join(self.buffer)


def run_cli(*argv):
    """The loop as a command line, with its JSON document handed back."""
    stream = _Capture()
    old = sys.stdout
    sys.stdout = stream
    try:
        rc = ll.main(list(argv))
    finally:
        sys.stdout = old
    text = stream.text()
    at = text.find("{")
    doc = json.loads(text[at:]) if at >= 0 else {}
    return rc, doc


class Probe:
    """The six idle doors, answerable one at a time.  Every answer a test did not set is a wide-open one."""

    def __init__(self, health=200, fold_armed=1, tap_armed=1, free_mib=4096, in_flight=0):
        self.health_value = health
        self.fold_armed = fold_armed
        self.tap_armed = tap_armed
        self.free_mib_value = free_mib
        self.in_flight_value = in_flight
        self.calls = []

    def health(self):
        self.calls.append("health")
        return self.health_value

    def fold_status(self):
        self.calls.append("fold")
        return {"http": 200, "ok": True, "armed": self.fold_armed, "why": "", "problems": []}

    def tap_status(self):
        self.calls.append("tap")
        return {"http": 200, "ok": True, "armed": self.tap_armed, "why": "", "problems": []}

    def in_flight(self):
        self.calls.append("metrics")
        if self.in_flight_value is None:
            return None, "this fake server has no activity block"
        return self.in_flight_value, ""

    def free_mib(self):
        self.calls.append("nvidia-smi")
        return self.free_mib_value

    def reload(self, ledger=""):
        """The loop's one write, recorded instead of sent."""
        self.calls.append("reload")
        self.reloads = getattr(self, "reloads", []) + [str(ledger or "")]
        return {"http": 200, "ok": True, "problems": [], "gen": len(self.reloads) + 3, "took_ms": 1.0}


class Cycle:
    """`l8b2_online_idle` answered: the argv it was handed, and the document it would have written.

    A promote also writes the ledger the loop will come back to, because the real cycle does -- the loop checks the
    ledger exists on the drive before it adopts, and a fake that only said "promote" would let that check go untested.
    """

    def __init__(self, decisions=None, mother=""):
        self.decisions = list(decisions or [])
        self.argvs = []
        self.calls = 0
        self.raise_after = 0

    def __call__(self, argv, json_out):
        self.calls += 1
        self.argvs.append(list(argv))
        index = self.calls - 1
        wanted = self.decisions[index] if index < len(self.decisions) else \
            (self.decisions[-1] if self.decisions else "rollback")
        promote_dir = ""
        if "--promote-dir" in argv:
            promote_dir = argv[argv.index("--promote-dir") + 1]
        if wanted == "boom":
            raise ValueError("the solver walked into a card that was not there")
        if wanted == "crash":
            return {"rc": 1, "doc": {"ok": False, "problems": ["the cycle aborted"], "aborted": "RuntimeError: x"}}
        if wanted == "lost":
            # The grow box of 2027-01-01: one window hand-over answered nothing, the cycle printed its own
            # `aborted:` line and came back with NO decision at all -- which is how its reason reached state.json as
            # an empty string (`grow_state_8010/grow_loop.log:3130-:3131`).
            return {"rc": 1, "doc": {"ok": False, "problems": ["the cycle aborted"],
                                     "aborted": "HandoverLost: the hinted window for norm-path-hands: POST "
                                                "/v1/l8/tap answered 0: http://127.0.0.1:8010/v1/l8/tap: timed out"}}
        ledger = ""
        if wanted == "promote":
            os.makedirs(promote_dir, exist_ok=True)
            ledger = os.path.join(promote_dir, ll.LEDGER_NAME)
            with io.open(ledger, "w", encoding="utf-8") as fh:
                fh.write("layer=24 expert=370 row=1 tag=LOWRANK_DELTA rank=1 "
                         "bank=${L8B2_OUT}/adopted/x.bank128 base=${ZB128_L8_OUT}/adopted/y.bank128 "
                         "digest=0123456789abcdef\n")
        doc = {"ok": wanted == "promote", "problems": ([] if wanted == "promote" else
                                                       ["the held-out set went down"]),
               "aborted": "", "took_s": 12.3, "seats": ["24:370"], "rank": 1,
               "shift": {"experience": {"before_pass_at_1": 0.5, "after_pass_at_1": 0.5 + (0.1 if wanted == "promote"
                                                                                          else 0.0),
                                        "delta": (0.1 if wanted == "promote" else 0.0), "regressed": False},
                         "held_out": {"before_pass_at_1": 0.5, "after_pass_at_1": 0.5 + (0.0 if wanted == "promote"
                                                                                        else -0.1),
                                      "delta": (0.0 if wanted == "promote" else -0.1),
                                      "regressed": wanted != "promote", "broke_ids": [] if wanted == "promote"
                                      else ["paren-depth-score"]}},
               "fired": {"delta": 720, "dec_delta": 18332},
               "decision": {"action": wanted, "reason": "promoted" if wanted == "promote" else "no move",
                            "promoted_ledger": ledger, "promoted": {"dir": promote_dir} if ledger else {},
                            "problems": []}}
        with io.open(json_out, "w", encoding="utf-8") as fh:
            json.dump([doc], fh, ensure_ascii=False)
        return {"rc": 0 if wanted == "promote" else 1, "doc": doc}


class GuardCycle:
    """A cycle that behaves like the real one at a question boundary: it asks the loop's guard, and if the guard
    wants the slot back it raises the very `CycleAbort` `l8b2_online_idle.main` raises -- no mock of the abort.

    `mode` says what takes the time before the boundary is asked.  `"signal"` sends this process a real SIGTERM the
    way the launcher stops a resident loop; a number like `"3600"` advances the test's clock by that many seconds the
    way the live grow cycle spent 41 minutes holding one slot (logs/tmp/s8b16_loop_r2/grow_loop.log).  Once the slot
    has been handed back, the next call is an ordinary promote so a test can watch what the loop does afterwards."""

    def __init__(self, loop=None, mode="", clock=None, then=None):
        self.loop = loop
        self.mode = mode
        self.clock = clock
        self.then = then or Cycle(["promote"])
        self.reasons = []
        self.calls = 0

    def __call__(self, argv, json_out, guard=None):
        self.calls += 1
        if self.mode == "signal":
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.05)              # the handler runs at the interpreter's next bytecode, not before
        elif str(self.mode).replace(".", "", 1).isdigit():
            self.clock.advance(float(self.mode))
        reason = str(guard() if guard is not None else "")
        self.reasons.append(reason)
        if reason:
            raise oi.CycleAbort(reason)
        return self.then(argv, json_out)      # an ordinary cycle, asked the ordinary (pre-guard) way


class FlippingProbe(Probe):
    """A request counter that answers differently each time it is asked -- a desk that came back mid-wait."""

    def __init__(self, answers=(0,), **over):
        Probe.__init__(self, **over)
        self.answers = list(answers)

    def in_flight(self):
        self.calls.append("metrics")
        if self.answers:
            value = self.answers.pop(0)
            if value is None:
                return None, "this fake server has no activity block"
            return value, ("live.state=generating, queued=%d" % value) if value else (
                "live.state=idle, live.queued=0")
        return 0, "live.state=idle, live.queued=0"


def args_of(root, **over):
    """A loop pointed at a throwaway state directory and files that exist."""
    stub = os.path.join(root, "stub")
    os.makedirs(os.path.join(root, "stub"), exist_ok=True)
    for name in ("coding.jsonl", "confirm.jsonl", "heldout.jsonl", "mother.gguf"):
        path = os.path.join(stub, name)
        if not os.path.exists(path):
            with io.open(path, "wb") as fh:
                fh.write(b"\0" * 8)
    over.setdefault("state_dir", os.path.join(root, "state"))
    over.setdefault("coding_set", os.path.join(stub, "coding.jsonl"))
    over.setdefault("confirm_set", os.path.join(stub, "confirm.jsonl"))
    over.setdefault("eval_set", os.path.join(stub, "heldout.jsonl"))
    over.setdefault("mother_gguf", os.path.join(stub, "mother.gguf"))
    argv = ["--state-dir", over["state_dir"], "--coding-set", over["coding_set"],
            "--confirm-set", over["confirm_set"], "--eval-set", over["eval_set"],
            "--mother-gguf", over["mother_gguf"], "--seat", over.get("seat", "24:370"),
            "--rank", str(over.get("rank", 1)), "--solver-python", sys.executable]
    if over.get("boot"):
        argv.append("--boot")
    if "base_cooldown_s" in over:
        argv += ["--base-cooldown-s", str(over["base_cooldown_s"])]
    if "max_cooldown_s" in over:
        argv += ["--max-cooldown-s", str(over["max_cooldown_s"])]
    if over.get("keep_generations"):
        argv += ["--keep-generations", str(over["keep_generations"])]
    for flag, key in (("--idle-settle-s", "idle_settle_s"), ("--max-cycle-s", "max_cycle_s"),
                      ("--stop-grace-s", "stop_grace_s")):
        if key in over:
            argv += [flag, str(over[key])]
    if "distill_lock" in over:
        argv += ["--distill-lock", str(over["distill_lock"])]
    return argv


def make_loop(root, probe=None, cycle=None, **over):
    parser = ll.build_parser()
    ns = parser.parse_args(args_of(root, **over))
    slept = []
    clock = over.get("clock") or Clock()
    loop = ll.IdleLoop(ns, probe=probe or Probe(), cycle=cycle or Cycle(),
                       now=(clock if callable(clock) else ll.now_s), sleeper=slept.append)
    loop.clock = clock if callable(clock) else None
    loop.slept = slept
    return loop


def run_cycles(loop, times):
    """`times` cycles with the gap the loop asked for put between them."""
    out = []
    for _ in range(int(times)):
        out.append(loop.run_once())
        if loop.clock is not None:
            loop.clock.advance(90000.0)          # past any cooldown this test could have armed
    return out


class SharingTheWriteWindow(unittest.TestCase):
    """Phase O3-B: the 30-minute loop and an online distiller take TURNS on one lock, not turns over each other.

    Two locks, on purpose.  `loop.lock` (the `LoopLock` above) is a PROCESS guard: `main` takes it once and holds it
    for the whole life of the loop, so a distiller that asked for it would be shut out for 30 minutes at a time.
    `distill.lock` is a CYCLE guard: it is held across the write half of one cycle -- the distil, the gate, the
    adopt -- and handed back before the sleep, which is exactly the window an HDD slice bake wants.  The tests below
    are the four things that design promises: off by default, released across a cycle, released when the cycle dies,
    and a contention that moves no counter."""

    def test_the_default_asks_for_nothing_and_writes_no_new_file(self):
        root = _tmp("window-off")
        loop = make_loop(root, cycle=Cycle(["promote"]))
        self.assertFalse(loop.distill.asked, "an operator who exported nothing must get the old loop")
        record = loop.run_once()
        self.assertEqual(record["action"], "promote")
        self.assertNotIn("distill_lock", record, "an off window must not even claim a lock")
        self.assertFalse(os.path.exists(os.path.join(loop.state_dir, ll.DISTILL_LOCK_NAME)),
                         "an off window must not leave a lock file behind")

    def test_a_cycle_holds_the_window_and_hands_it_back_before_the_sleep(self):
        root = _tmp("window-held")
        path = os.path.join(root, "distill.lock")
        loop = make_loop(root, cycle=Cycle(["promote"]), distill_lock=path)
        records = run_cycles(loop, 2)                     # one cycle, the cooldown the loop armed, then another
        self.assertEqual([one["action"] for one in records], ["promote", "promote"],
                         "a released window must not cost the next cycle")
        record = records[0]
        self.assertTrue(record["distill_lock"]["ok"], record["distill_lock"])
        self.assertEqual(record["distill_lock"]["path"], path)
        # the cycle is over, so the window belongs to whoever asks next -- a distiller, in particular
        neighbour = ll.DistillLock(path)
        self.assertTrue(neighbour.acquire()["ok"], "the loop slept holding the window")
        self.assertTrue(os.path.exists(path), "a lock file that was unlinked moves the inode under a waiter")
        neighbour.release()

    def test_a_distiller_holding_the_window_makes_the_cycle_stand_aside_without_a_streak(self):
        root = _tmp("window-busy")
        path = os.path.join(root, "distill.lock")
        loop = make_loop(root, cycle=Cycle(["promote"]), distill_lock=path)
        held = ll.DistillLock(path)
        self.assertTrue(held.acquire()["ok"])
        record = loop.run_once()
        self.assertEqual(record["action"], "skipped", "a contended window is a polite no, not a broken loop")
        self.assertIn("online distiller", record["distill_lock"]["why"])
        self.assertTrue(record["distill_lock"]["contended"])
        self.assertEqual(loop.cycle.calls, 0, "a cycle that never got the window must not distil anyway")
        self.assertEqual(loop.state["streak_errors"], 0, "a neighbour's turn is not this loop's error")
        self.assertEqual(loop.state["streak_no_promote"], 0, "nor is it a wasted attempt worth a cooldown")
        self.assertFalse(any("skipped" in str(one).lower() and "distill" in str(one).lower()
                             for one in (loop.state.get("breaker") or [])))
        held.release()
        self.assertEqual(loop.run_once()["action"], "promote",
                         "the next poll has to run once the distiller is done")

    def test_the_read_only_idle_proof_costs_the_window_nothing(self):
        root = _tmp("window-proof")
        path = os.path.join(root, "distill.lock")
        probe = Probe(in_flight=1)                         # the server is answering somebody: no gap, no cycle
        loop = make_loop(root, probe=probe, cycle=Cycle(["promote"]), distill_lock=path)
        record = loop.run_once()
        self.assertEqual(record["action"], "skipped")
        self.assertNotIn("distill_lock", record,
                         "the proof is a GET and an nvidia-smi: it must not lock anybody out")
        self.assertEqual(loop.cycle.calls, 0)
        # ... and a window held by a distiller does not stop the proof from being answered
        held = ll.DistillLock(path)
        self.assertTrue(held.acquire()["ok"])
        self.assertEqual(loop.run_once()["action"], "skipped")
        held.release()

    def test_a_cycle_that_died_still_handed_the_window_back(self):
        root = _tmp("window-died")
        path = os.path.join(root, "distill.lock")
        loop = make_loop(root, cycle=Cycle(["boom"]), distill_lock=path)
        loop.run_once()
        neighbour = ll.DistillLock(path)
        self.assertTrue(neighbour.acquire()["ok"],
                        "a cycle that raised while holding the window left a distiller locked out forever")
        neighbour.release()

    def test_the_cli_knob_defaults_to_the_environment_it_shares_with_the_distillers(self):
        root = _tmp("window-env")
        path = os.path.join(root, "from-env.lock")
        os.environ[ll.DISTILL_LOCK_ENV] = path
        try:
            ns = ll.build_parser().parse_args(args_of(root))
            self.assertEqual(ns.distill_lock, path)
            self.assertTrue(ll.DistillLock(ns.distill_lock).asked)
        finally:
            del os.environ[ll.DISTILL_LOCK_ENV]
        self.assertEqual(ll.build_parser().parse_args(args_of(root)).distill_lock, "",
                         "with the environment cleared the knob is off again")


class TierBudget(unittest.TestCase):
    """① the tier's basis budget, counted from the seats and not guessed from the rank."""

    def test_six_scattered_seats_at_rank_1_need_the_same_budget_as_a_rank_4_bundle(self):
        """128 MiB halves to 64 of basis: three terms at 18.75 MiB a term (delta_fold.hpp:103-110)."""
        self.assertEqual(pilot.fold_terms_capacity(128), 3)
        self.assertEqual(pilot.fold_terms_capacity(256), 6)
        scattered = pilot.fold_rank_terms(SIX.split(","), 1, False)
        self.assertEqual(scattered, 6, "one bank per seat: six seats cost six terms even at rank 1")
        self.assertEqual(pilot.fold_mib_for_terms(scattered), 256)
        self.assertEqual(pilot.fold_mib_choice(scattered)["source"], "count")
        self.assertEqual(pilot.fold_rank_terms(["24:370", "40:449"], 4, True), 4,
                         "a bundle is one bank and costs its rank")
        self.assertEqual(pilot.fold_mib_for_terms(3), 0, "three terms fit the default: say nothing")
        self.assertEqual(pilot.fold_mib_for_terms(1), 0)

    def test_the_boot_carries_256_for_six_seats_and_nothing_for_two(self):
        env = pilot.boot_env(8002, "/conf", "/r.json", "/tap", SIX, 2048, "/out", fold_src="/out/fold.txt")
        self.assertEqual(env.get(pilot.FOLD_MIB_ENV), "256",
                         "logs/tmp/s8b15_hot6 ran six scattered seats on the 128 that fits three")
        quiet = pilot.boot_env(8002, "/conf", "/r.json", "/tap", "24:370,40:449", 2048, "/out",
                               fold_src="/out/fold.txt")
        self.assertNotIn(pilot.FOLD_MIB_ENV, quiet, "two terms fit the default, and a default is not a knob")
        untapped = pilot.boot_env(8002, "/conf", "/r.json", "/tap", SIX, 2048, "/out")
        self.assertNotIn(pilot.FOLD_MIB_ENV, untapped, "no fold armed, no fold budget asked for")

    def test_a_knob_the_operator_exported_outranks_the_count_and_an_illegal_one_is_refused_loudly(self):
        self.assertEqual(pilot.fold_mib_choice(6, {pilot.FOLD_MIB_ENV: "64"})["mib"], 64,
                         "the knob is the one place a desk can shrink a tier budget without touching the seats")
        self.assertEqual(pilot.fold_mib_choice(6, {pilot.FOLD_MIB_ENV: "64"})["source"], "env")
        for bad in ("999", "-1", "not a number", "4096"):
            got = pilot.fold_mib_choice(6, {pilot.FOLD_MIB_ENV: bad})
            self.assertEqual(got["mib"], 256, "%r is not something the engine would take" % bad)
            self.assertEqual(got["source"], "count")
            self.assertIn(bad, got.get("env_rejected", ""), "the refusal has to name the value it refused")

    def test_the_loop_dry_run_names_the_budget_without_asking_anything(self):
        root = _tmp("loop-bud")
        rc, doc = run_cli(*(args_of(root, seat=SIX, rank=1) + ["--distill-code-tokens", "--dry-run"]))
        self.assertEqual(rc, 0, doc.get("problems"))
        self.assertTrue(doc["ok"], doc.get("problems"))
        self.assertEqual(doc["fold_mib"], 256, "the plan has to say what the boot will carry")
        self.assertEqual(doc["network_calls"], 0)


class IdleDoor(unittest.TestCase):
    """③ the gap has to be a gap: every door that says no is named, and nothing distils."""

    def test_a_wide_open_gap_runs_one_cycle(self):
        root = _tmp("loop-go")
        cycle = Cycle(["promote"])
        loop = make_loop(root, cycle=cycle)
        record = loop.run_once()
        self.assertEqual(record["action"], "promote", record["checks"]["problems"])
        self.assertEqual(cycle.calls, 1)
        self.assertTrue(record["checks"]["ready"], record["checks"]["problems"])

    def test_a_card_below_the_floor_is_not_an_idle_window(self):
        root = _tmp("loop-vram")
        cycle = Cycle(["promote"])
        loop = make_loop(root, probe=Probe(free_mib=b2.VRAM_FLOOR_MIB - 1), cycle=cycle)
        record = loop.run_once()
        self.assertEqual(record["action"], "skipped")
        self.assertEqual(cycle.calls, 0, "a cycle that starts on a full card dies three minutes later in torch")
        self.assertTrue(any(str(b2.VRAM_FLOOR_MIB) in one for one in record["checks"]["problems"]),
                        record["checks"]["problems"])
        self.assertEqual(loop.state["cycles"], 0, "a skipped gap is not a cycle and must not age the loop")

    def test_an_unarmed_fold_or_tap_refuses_before_the_solver_is_paid_for(self):
        root = _tmp("loop-arm")
        for probe, needle in ((Probe(fold_armed=0), "armed=0"), (Probe(tap_armed=0), "L8TAP")):
            cycle = Cycle(["promote"])
            loop = make_loop(root, probe=probe, cycle=cycle)
            record = loop.run_once()
            self.assertEqual(record["action"], "skipped")
            self.assertEqual(cycle.calls, 0)
            self.assertTrue(any(needle in one for one in record["checks"]["problems"]), record["checks"]["problems"])

    def test_a_cooldown_that_has_not_run_out_holds_the_cycle_back(self):
        root = _tmp("loop-cool")
        loop = make_loop(root, cycle=Cycle(["rollback"]))
        loop.run_once()
        held = float(loop.state["next_eligible_at"])
        self.assertGreater(held, loop.clock(), "a rejected cycle has to put the next one away, not next door")
        later = make_loop(root, cycle=Cycle(["promote"]), clock=loop.clock)
        record = later.run_once()
        self.assertEqual(record["action"], "skipped", "the loop woke up inside its own cooldown and should have said "
                                                      "so: %s" % record["checks"]["problems"])
        self.assertTrue(any("cooldown" in one for one in record["checks"]["problems"]), record["checks"]["problems"])
        loop.clock.advance(90000.0)
        self.assertEqual(make_loop(root, cycle=Cycle(["promote"]), clock=loop.clock).run_once()["action"], "promote",
                         "and once the gap has passed the loop is awake again on its own")

    def test_a_server_answering_somebody_else_waits(self):
        root = _tmp("loop-busy")
        cycle = Cycle(["promote"])
        loop = make_loop(root, probe=Probe(in_flight=1), cycle=cycle)
        record = loop.run_once()
        self.assertEqual(record["action"], "skipped")
        self.assertTrue(any("in_flight" in one for one in record["checks"]["problems"]), record["checks"]["problems"])

    def test_a_server_with_no_request_counter_is_settled_by_reading_the_doors_twice(self):
        root = _tmp("loop-settle")
        probe = Probe(in_flight=None)
        loop = make_loop(root, probe=probe, cycle=Cycle(["promote"]))
        record = loop.run_once()
        self.assertEqual(record["action"], "promote")
        self.assertIn("settled twice", record["checks"]["settled"], record["checks"]["settled"])
        self.assertTrue(loop.slept, "the settle pass has to wait --idle-settle-s and not pretend")


class Adopt(unittest.TestCase):
    """④ / ⑤ what a better cycle keeps, and what a worse one gives back."""

    def test_a_better_cycle_is_adopted_and_becomes_the_way_back(self):
        root = _tmp("loop-promote")
        cycle = Cycle(["promote", "promote"])
        loop = make_loop(root, cycle=cycle)
        record = loop.run_once()
        self.assertEqual(record["action"], "promote")
        self.assertEqual(loop.state["active_generation"], 1)
        ledger = loop.state["active_ledger"]
        self.assertTrue(ledger and os.path.exists(ledger), "an adopted ledger has to be a file: %r" % ledger)
        self.assertEqual(os.path.dirname(ledger), os.path.join(loop.live_dir, "adopted", "gen_0001"))
        self.assertEqual(loop.state["streak_no_promote"], 0)
        self.assertEqual(loop.state["promotes"], 1)
        self.assertTrue(any(one["action"] == "promote" for one in loop.state["history"]), loop.state["history"])
        self.assertEqual(record["cooldown"]["cooldown_s"], 600.0,
                         "a promote is still a cycle: the next gap is the normal one, not the next second")
        second_try = loop.run_once()
        self.assertEqual(second_try["action"], "skipped",
                         "the loop will not spend two gaps in a row on the same adopted answer")
        self.assertEqual(cycle.calls, 1, "a skipped check never starts a cycle")
        loop.clock.advance(90000.0)
        loop.run_once()
        second = cycle.argvs[1]
        self.assertIn("--rollback-ledger", second,
                      "the next cycle goes back to what was adopted, not to the mother")
        self.assertEqual(second[second.index("--rollback-ledger") + 1], ledger)
        self.assertEqual(second[second.index("--promote-dir") + 1],
                         os.path.join(loop.live_dir, "adopted", "gen_0002"),
                         "and its own adopt goes to a generation that does not exist yet")

    def test_a_worse_cycle_rejects_and_backs_off_exponentially(self):
        root = _tmp("loop-reject")
        loop = make_loop(root, cycle=Cycle(["rollback"]), base_cooldown_s=100.0)
        first = loop.run_once()
        loop.clock.advance(1000.0)
        self.assertEqual(first["action"], "rollback")
        self.assertEqual(loop.state["streak_no_promote"], 1)
        self.assertEqual(loop.state["streak_errors"], 0, "a measured regression is a result, not a broken pipeline")
        self.assertEqual(first["cooldown"]["cooldown_s"], 100.0, first["cooldown"])
        second = loop.run_once()
        self.assertEqual(second["cooldown"]["cooldown_s"], 200.0, "the gap doubles: %s" % second["cooldown"])
        loop.clock.advance(1000.0)
        third = loop.run_once()
        self.assertEqual(third["cooldown"]["cooldown_s"], 400.0)
        self.assertEqual(loop.state["active_ledger"], "", "nothing was adopted, so the mother is still what runs")

    def test_a_rejected_generation_leaves_no_directory_behind_to_be_mistaken_for_an_option(self):
        root = _tmp("loop-discard")
        loop = make_loop(root, cycle=Cycle(["rollback"]))
        loop.run_once()
        stale = os.path.join(loop.live_dir, "adopted", "gen_0001")
        self.assertFalse(os.path.isdir(stale), "a rejected gen_0001 reads like a rollback target and is not one")

    def test_the_first_cycle_is_asked_without_a_rollback_ledger(self):
        """Nothing adopted yet means the boot's own empty ledger, which is the mother: 8b-3's behaviour."""
        root = _tmp("loop-first")
        cycle = Cycle(["rollback"])
        loop = make_loop(root, cycle=cycle)
        loop.run_once()
        self.assertNotIn("--rollback-ledger", cycle.argvs[0])
        self.assertIn("--keep-on-pass", cycle.argvs[0], "the loop always asks for the door to be open")

    def test_an_adopted_generation_survives_the_prune_and_the_oldest_does_not(self):
        root = _tmp("loop-prune")
        loop = make_loop(root, cycle=Cycle(["promote"]), keep_generations=2)
        run_cycles(loop, 4)
        adopted = sorted(one for one in os.listdir(os.path.join(loop.live_dir, "adopted")) if one.startswith("gen_"))
        self.assertEqual(loop.state["active_generation"], 4)
        self.assertEqual(adopted, ["gen_0002", "gen_0003", "gen_0004"],
                         "keep 2 behind the active one, and never delete the one the engine is standing on")
        self.assertTrue(os.path.exists(os.path.join(loop.live_dir, "adopted", "gen_0004", ll.LEDGER_NAME)))


class RealAdoptCycle:
    """A cycle that adopts the way `l8b2_online_idle` really adopts: real banks, the real copy, the real ledger.

    `Cycle` above writes an adopted ledger by hand, which is enough to check the loop's bookkeeping and not enough to
    check the copy at all -- and the live run of 2026-12-30 failed *inside* the copy (`NameError: name 'io' is not
    defined`, logs/tmp/s8b16_loop_r2/loop_once.json), which is precisely the step a hand-written ledger cannot see.
    This fake runs `oi.promote_place` and `oi.promote_cycle` themselves, so the generation the loop adopts is the one
    the tool would have written, with the same `${L8B2_OUT}` / `${ZB128_L8_OUT}` shape the engine has to resolve."""

    LEAF = "l8b2-24-370-0000.bank128"
    BASE_LEAF = "l8b2-24-370-id.bank128"

    def __init__(self, outcomes=("promote",)):
        self.outcomes = list(outcomes)
        self.calls = 0
        self.promotions = []

    def __call__(self, argv, json_out):
        self.calls += 1
        wanted = self.outcomes[min(self.calls - 1, len(self.outcomes) - 1)]
        out_dir = argv[argv.index("--out-dir") + 1]
        for folder, name in ((out_dir, self.LEAF), (out_dir, self.LEAF + ".idx"),
                             (os.path.join(out_dir, "base"), self.BASE_LEAF),
                             (os.path.join(out_dir, "base"), self.BASE_LEAF + ".idx")):
            os.makedirs(folder, exist_ok=True)
            with io.open(os.path.join(folder, name), "wb") as fh:
                fh.write(("%s|" % name).encode("utf-8") * 64)
        temp = os.path.join(out_dir, "fold_source_online.txt")
        with io.open(temp, "w", encoding="utf-8") as fh:
            fh.write("layer=24 expert=370 row=1 tag=LOWRANK_DELTA bank=${L8B2_OUT}/%s "
                     "base=${ZB128_L8_OUT}/%s digest=0123456789abcdef\n" % (self.LEAF, self.BASE_LEAF))
        promoted = {"problems": ["not asked"], "ledger": "", "dir": ""}
        if wanted == "promote":
            place = oi.promote_place(out_dir, argv[argv.index("--promote-dir") + 1])
            promoted = oi.promote_cycle(out_dir, place, temp)
        self.promotions.append(promoted)
        ledger = str(promoted.get("ledger") or "") if not promoted["problems"] else ""
        ok = wanted == "promote" and not promoted["problems"]
        doc = {"ok": ok, "problems": list(promoted["problems"]), "aborted": "", "took_s": 12.3,
               "seats": ["24:370"], "rank": 1,
               "shift": {"experience": {"before_pass_at_1": 0.5, "after_pass_at_1": 0.6 if ok else 0.5,
                                        "delta": (0.1 if ok else 0.0), "regressed": False},
                         "held_out": {"before_pass_at_1": 0.5, "after_pass_at_1": 0.5, "delta": 0.0,
                                      "regressed": False, "broke_ids": []}},
               "fired": {"delta": 536, "dec_delta": 15670},
               "decision": {"action": "promote" if ok else "rollback",
                            "reason": "promoted through the real copy" if ok else "the adopt did not write",
                            "promoted_ledger": ledger, "promoted": promoted, "problems": list(promoted["problems"])}}
        with io.open(json_out, "w", encoding="utf-8") as fh:
            json.dump([doc], fh, ensure_ascii=False)
        return {"rc": 0 if ok else 1, "doc": doc}


class AdoptionOnTheRealDrive(unittest.TestCase):
    """④ what the loop adopts has to be readable by the engine -- through the copy the cycle tool itself makes."""

    def test_an_adopted_generation_resolves_against_the_loop_own_live_dir(self):
        root = _tmp("adopt-real")
        loop = make_loop(root, cycle=RealAdoptCycle(["promote"]))
        record = loop.run_once()
        self.assertEqual(record["action"], "promote", record.get("cycle"))
        self.assertEqual(self._promoted(loop).get("problems"), [],
                         "the real copy itself failed, so nothing below this line is proven")
        ledger = loop.state["active_ledger"]
        self.assertEqual(ledger, ll.generation_ledger(loop.adopt_root, 1),
                         "the loop points at a ledger it did not itself name")
        self.assertTrue(os.path.exists(ledger))

        row = self._row(ledger)
        self.assertEqual(row["bank"], "${L8B2_OUT}/adopted/gen_0001/%s" % RealAdoptCycle.LEAF)
        # the DELTA moved into the generation; the identity base keeps naming the leaf its digest was folded from
        # (delta_decode.hpp:185-195), which is the row the next rollback has to find again
        self.assertEqual(row["base"], "${ZB128_L8_OUT}/%s" % RealAdoptCycle.BASE_LEAF,
                         "a rebased base= re-folds a digest the bytes never moved: every adopted row comes back "
                         "refused, which is what the grow run of 2026-12-31 lost gen_0001/gen_0002 to")
        for key in ("bank", "base"):
            copied = oi.resolve_ledger_ref(row[key], loop.live_dir)
            self.assertTrue(copied and os.path.exists(copied),
                            "%s=%s is not a file this loop's server could open" % (key, row[key]))
            self.assertTrue(os.path.exists(copied + ".idx"), "%s went out without its index" % key)

        # the next cycle works in the same directory and sweeps the same names: the adopt has to outlive that
        swept = oi.sweep(loop.live_dir, os.path.join(loop.live_dir, "tap"))
        self.assertIn(RealAdoptCycle.LEAF, swept["removed"],
                      "the sweep did not reach the temporary bank, so it proved nothing about the adopt")
        for key in ("bank", "base"):
            self.assertTrue(os.path.exists(oi.resolve_ledger_ref(row[key], loop.live_dir)),
                            "%s went out with the temporary files: the loaded difference is a missing file now" % key)

        # and the way back the next cycle is handed is that same generation, not the mother
        asked = loop.cycle_argv(ll.next_generation(loop.adopt_root))
        self.assertEqual(asked[asked.index("--rollback-ledger") + 1], ledger)

    def test_pruning_older_generations_and_the_next_sweep_keep_the_way_back_readable(self):
        """`--keep-generations` and a sweep must not be able to make the ACTIVE difference unreadable.

        Two cleaners run on the same drive the adopted rows live on: `prune_generations` throws the oldest adopted
        leaves away behind `--keep-generations`, and every cycle's `sweep` globs `<live>/*.bank128` and
        `<live>/base/*.bank128`. The delta is safe inside its own `adopted/gen_NNNN/`, but the identity leaf a
        delta folds its digest against sits in `<live>/base/` -- and it is exactly what a `rollback-delta`, or a
        plain engine restart reading `fold_source_boot.txt`'s successor, has to open again. The active generation
        is never pruned (l8b2_idle_loop.py:377-398) and `adopted_protected` keeps its base leaf off the sweep
        (l8b2_online_idle.py), which is what this pins end to end."""
        root = _tmp("adopt-prune")
        loop = make_loop(root, cycle=RealAdoptCycle(["promote", "promote", "promote"]), keep_generations=1)
        run_cycles(loop, 3)
        self.assertEqual(loop.state["active_generation"], 3, loop.state)
        ledger = loop.state["active_ledger"]
        base_leaf = os.path.join(loop.live_dir, "base", RealAdoptCycle.BASE_LEAF)
        self.assertTrue(os.path.exists(base_leaf), "the cycle's own sweep took the identity leaf the row folds on")

        kept = ll.prune_generations(loop.adopt_root, loop.state["active_generation"], 1)
        self.assertNotIn("gen_0003", kept["removed"], "pruning deleted the generation the engine is standing on")
        self.assertTrue(os.path.exists(ledger), "the active ledger is the way back; it cannot be pruned away")

        swept = oi.sweep(loop.live_dir, os.path.join(loop.live_dir, "tap"))
        self.assertNotIn(RealAdoptCycle.BASE_LEAF, swept["removed"],
                         "the sweep took the identity leaf of an adopted generation: %s" % swept["removed"])
        row = self._row(ledger)
        for key in ("bank", "base"):
            path = oi.resolve_ledger_ref(row[key], loop.live_dir)
            self.assertTrue(path and os.path.exists(path),
                            "%s=%s is the row a rollback reloads, and after a prune plus a sweep it is gone"
                            % (key, row[key]))
            self.assertTrue(os.path.exists(path + ".idx"), "%s lost its index" % key)
        # the mother door stays open too: the boot's own empty ledger names no row, so it can never dangle
        boot = os.path.join(loop.live_dir, "fold_source_boot.txt")
        self.assertEqual([one for one in oi.ledger_rows(boot) if one.get("base")], [],
                         "a boot ledger that named a base would be a rollback target that cannot be answered")

    @staticmethod
    def _promoted(loop):
        return (loop.cycle.promotions or [{}])[-1]

    @staticmethod
    def _row(path):
        with io.open(path, encoding="utf-8") as fh:
            rows = [one.strip() for one in fh.read().splitlines() if one.strip() and not one.startswith("#")]
        assert len(rows) == 1, "one cycle adopts one row, and %r said otherwise" % rows
        return dict(one.split("=", 1) for one in rows[0].split())

    def test_a_cycle_that_died_hands_the_engine_back_to_the_mother(self):
        """The live run left gen 1 -- the temporary ledger -- inside 8002.  A dead cycle owes the way back."""
        root = _tmp("land-mother")
        probe = Probe()
        loop = make_loop(root, probe=probe, cycle=Cycle(["boom"]))
        record = loop.run_once()
        self.assertEqual(record["action"], "error", record)
        self.assertIn("landed", record, "a cycle that raised handed nothing back: %s" % record)
        self.assertEqual(record["landed"]["asked_for"], "(the boot's own fold source: the mother)")
        self.assertEqual(record["landed"]["problems"], [])
        self.assertEqual(probe.reloads[-1], "",
                         "the loop's last word to the server was the broken difference, not the mother")

    def test_a_cycle_that_died_after_a_promote_falls_back_to_the_adopted_generation(self):
        root = _tmp("land-adopted")
        probe = Probe()
        loop = make_loop(root, probe=probe, cycle=Cycle(["promote", "boom"]))
        first = loop.run_once()
        self.assertEqual(first["action"], "promote", first)
        adopted = loop.state["active_ledger"]
        loop.clock.advance(90000.0)
        second = loop.run_once()
        self.assertEqual(second["action"], "error", second)
        self.assertEqual(second["landed"]["asked_for"], adopted,
                         "a broken cycle dropped the difference that had already been certified")
        self.assertEqual(probe.reloads[-1], adopted)
        self.assertEqual(loop.state["active_ledger"], adopted, "a dead cycle does not de-adopt a certified one")


class Restraint(unittest.TestCase):
    """⑥ / ⑦ a broken pipeline stops itself, and two loops do not share a state directory."""

    def test_three_broken_cycles_trip_the_breaker_and_the_loop_stops_by_itself(self):
        root = _tmp("loop-break")
        loop = make_loop(root, cycle=Cycle(["boom"]))
        run_cycles(loop, 2)
        self.assertFalse(str(loop.state.get("halted") or ""), "two is not three yet")
        loop.run_once()
        self.assertTrue(str(loop.state.get("halted") or ""), "the breaker has to name what it tripped on")
        self.assertEqual(loop.state["streak_errors"], 3)
        rc, doc = run_cli(*(args_of(root) + ["--once"]))
        self.assertEqual(rc, 3, "a halted loop does not answer 0: nobody asked it to keep failing quietly")
        self.assertFalse(doc["ok"])
        self.assertEqual(doc.get("halted"), loop.state["halted"])

    def test_a_promote_clears_the_breaker(self):
        root = _tmp("loop-clear")
        loop = make_loop(root, cycle=Cycle(["boom", "boom", "promote"]))
        run_cycles(loop, 3)
        self.assertEqual(loop.state["streak_errors"], 0)
        self.assertEqual(str(loop.state.get("halted") or ""), "")

    def test_a_second_loop_refuses_the_same_state_directory(self):
        root = _tmp("loop-lock")
        state_dir = os.path.join(root, "state")
        first = ll.LoopLock(state_dir)
        self.assertTrue(first.acquire()["ok"], first.acquire())
        second = ll.LoopLock(state_dir)
        refused = second.acquire()
        self.assertFalse(refused["ok"], "two loops would hot-swap over each other's shoulders")
        self.assertIn(ll.LOCK_NAME, refused["why"])
        first.release()
        self.assertTrue(ll.LoopLock(state_dir).acquire()["ok"], "the lock has to be handed back, not left behind")

    def test_state_is_rewritten_atomically_and_survives_a_restart(self):
        root = _tmp("loop-state")
        loop = make_loop(root, cycle=Cycle(["promote"]))
        loop.run_once()
        state_dir = loop.state_dir
        self.assertFalse([one for one in os.listdir(state_dir) if one.endswith(".tmp%d" % os.getpid())],
                         "a temp file left next to state.json means the replace never happened")
        again = make_loop(root, cycle=Cycle(["rollback"]))
        self.assertEqual(again.state["active_generation"], 1, "a loop that restarts must remember what is loaded")
        self.assertEqual(again.state["active_ledger"], loop.state["active_ledger"])

    def test_rollback_to_a_generation_and_back_to_the_mother(self):
        root = _tmp("loop-back")
        door = Probe()
        loop = make_loop(root, probe=door, cycle=Cycle(["promote", "promote"]))
        run_cycles(loop, 2)
        ledger_two = os.path.join(loop.live_dir, "adopted", "gen_0002", ll.LEDGER_NAME)
        back = loop.rollback_to("gen_0002")
        self.assertTrue(back["ok"], back["problems"])
        self.assertEqual(loop.state["active_ledger"], ledger_two)
        self.assertEqual(loop.state["active_generation"], 2)
        self.assertEqual(door.reloads[-1], ledger_two)
        empty = loop.rollback_to("empty")
        self.assertTrue(empty["ok"], empty["problems"])
        self.assertEqual(loop.state["active_ledger"], "", "the mother is an empty ledger, not a missing one")
        self.assertEqual(loop.state["active_generation"], 0)
        self.assertEqual(door.reloads[-1], "")
        missing = loop.rollback_to("gen_0009")
        self.assertFalse(missing["ok"], "a generation that was never adopted is not a way back")
        self.assertTrue(any("gen_0009" in one for one in missing["problems"]), missing["problems"])

    def test_status_answers_what_is_loaded_without_touching_the_server(self):
        root = _tmp("loop-status")
        loop = make_loop(root, cycle=Cycle(["promote"]))
        loop.run_once()
        probe = Probe()
        again = make_loop(root, probe=probe, cycle=Cycle(["promote"]))
        doc = again.status()
        self.assertEqual(doc["active_generation"], 1)
        self.assertEqual(doc["adopted"], ["gen_0001"])
        self.assertEqual(probe.calls, [], "a status read is a read of the drive, not a poll of the engine")

    def test_a_dry_run_never_reaches_for_the_server_the_card_or_the_cycle(self):
        root = _tmp("loop-dry")

        def no_way(*_a, **_k):
            raise AssertionError("a dry run asked the machine something")

        real = (pilot.http_json, pilot.health, b2.free_vram_mib, b2.cut_rules_or_none)
        try:
            pilot.http_json = no_way
            pilot.health = no_way
            b2.free_vram_mib = no_way
            rc, doc = run_cli(*(args_of(root, seat=SIX, rank=1) + ["--dry-run"]))
        finally:
            pilot.http_json, pilot.health, b2.free_vram_mib, b2.cut_rules_or_none = real
        self.assertEqual(rc, 0, doc.get("problems"))
        self.assertTrue(doc["ok"], doc.get("problems"))
        self.assertEqual(doc["network_calls"], 0)
        self.assertEqual(doc["fold_mib"], 256)
        self.assertEqual(doc["next_generation"], "gen_0001")
        self.assertIn("--seat", doc["next_cycle_argv"])
        self.assertIn("the cut-rule check is the solver's", " ".join(doc.get("notes") or []),
                      "a mother that cannot be read is a note, not a refusal")


class CycleHandoff(unittest.TestCase):
    """The argv the loop hands 8b-5 has to be the argv 8b-5 accepts."""

    def test_the_cycle_gets_the_guards_the_sets_and_the_two_doors(self):
        root = _tmp("loop-argv")
        loop = make_loop(root, seat=SIX, rank=1)
        argv = loop.cycle_argv(3)
        for flag in ("--coding-set", "--eval-set", "--confirm-set", "--mother-gguf", "--rows", "--tap-cap",
                     "--json-out", "--keep-on-pass", "--min-gain", "--promote-dir"):
            self.assertIn(flag, argv, "%s never reached the cycle" % flag)
        self.assertEqual(argv[argv.index("--seat") + 1], SIX)
        self.assertEqual(argv[argv.index("--promote-dir") + 1],
                         os.path.join(loop.live_dir, "adopted", "gen_0003"))
        self.assertTrue(argv[argv.index("--json-out") + 1].endswith("run_gen_0003.json"))
        self.assertEqual(argv[argv.index("--base-url") + 1], "http://127.0.0.1:8002",
                         "the loop never points at production by default")

    def test_every_flag_the_cycle_accepts_is_a_flag_the_cycle_parser_knows(self):
        """A typo in the loop's argv would otherwise surface on a live engine, three minutes and one boot later.

        `l8b2_online_idle.build_parser()` is the same parser its `main()` parses with, so this is the real contract
        and not a copy of the flag list."""
        root = _tmp("loop-parse")
        loop = make_loop(root, seat=SIX)
        argv = loop.cycle_argv(1)
        made = oi.build_parser().parse_args(argv)
        self.assertEqual(made.seat, SIX)
        self.assertTrue(made.keep_on_pass, "the loop asks for the adopt door every single cycle")
        self.assertTrue(made.eval_set)
        self.assertEqual(made.json_out, argv[argv.index("--json-out") + 1])
        self.assertNotIn("", [str(one) for one in argv], "an empty argv entry is a flag nobody can read")


class ADyingCycleStillCarriesItsReason(unittest.TestCase):
    """The grow run's gen_0006 was logged as `gen_0006 rejected (error): ` with nothing after the colon, and its
    `state.json` entry said `"reason": ""`: `cycle_record` read only `decision.reason`, and a cycle that died before
    its decision HAS its reason somewhere else (`grow_state_8010/grow_loop.log:3130-:3131`)."""

    def test_the_record_of_an_aborted_cycle_names_the_abort(self):
        row = ll.cycle_record({"ok": False, "problems": ["the cycle aborted"],
                               "aborted": "HandoverLost: the hinted window for b: POST /v1/l8/tap answered 0: "
                                          "http://127.0.0.1:8010/v1/l8/tap: timed out"},
                              1, 6, ["--seat", SIX])
        self.assertIn("HandoverLost", row["reason"], "the type the cycle stopped with IS the reason")
        self.assertIn("/v1/l8/tap", row["reason"], "and the door it stopped at, so nobody has to guess")

    def test_the_loop_writes_that_reason_where_a_person_can_read_it(self):
        root = _tmp("loop-reason")
        loop = make_loop(root, cycle=Cycle(["lost"]))
        stream = _Capture()
        old = sys.stderr                      # `log()` writes to stderr (l8b2_idle_loop.py:82-84)
        sys.stderr = stream
        try:
            got = loop.run_once()
        finally:
            sys.stderr = old
        self.assertEqual(got["action"], "error", "a cycle that never answered is still a broken pipeline")
        self.assertIn("timed out", str(got.get("reason") or ""), "the record itself has to say why")
        self.assertIn("HandoverLost", str((loop.state.get("history") or [{}])[-1].get("reason") or ""),
                      "the history entry a person reads back days later carries it too")
        self.assertIn("rejected (error)", stream.text())
        self.assertIn("timed out", stream.text(),
                      "the log line is the only place most operators ever look, so it carries the reason")


class HandingTheSlotBack(unittest.TestCase):
    """8b-6.1: the loop reads the answer production gives, waits for a gap that stays quiet, and takes its slot back.

    The live grow run of 2026-12-30 is the bug these six tests are written against: `GET /metrics` has no `activity`
    block (server.py:6401-6462), so `in_flight` answered "cannot prove", the settle gate at 15 s was the only door,
    a 41-minute cycle started in a conversation pause and a SIGTERM could not enter it (grow_state_8010/grow_loop.log
    says `SIGTERM received during a cycle` and then nothing until the cycle ended)."""

    def test_the_counter_is_read_from_live_state_and_queued_when_there_is_no_activity_block(self):
        """`live.state` / `live.queued` (server.py:6412-6420) say the same fact; `activity` stays supported."""
        saved = pilot.http_json

        def stub(doc):
            pilot.http_json = lambda url, body=None, timeout=15.0: (200, doc, 1.0)

        try:
            probe = ll.ServerProbe("http://127.0.0.1:9", 1536)
            stub({"live": {"state": "generating", "queued": 0}})
            self.assertEqual(probe.in_flight()[0], 1, "a generating request is a busy server")
            stub({"live": {"state": "reading", "queued": 0}})
            self.assertEqual(probe.in_flight()[0], 1, "a prompt still being read is a busy server")
            stub({"live": {"state": "idle", "queued": 3}})
            self.assertEqual(probe.in_flight()[0], 3, "a queue with anything in it is a busy server")
            stub({"live": {"state": "idle", "queued": 0}})
            self.assertEqual(probe.in_flight(), (0, "live.state=idle, live.queued=0"))
            stub({"activity": {"in_flight": 2}})
            self.assertEqual(probe.in_flight()[0], 2, "the view that does carry activity must keep working")
            stub({"activity": {"in_flight": 0}})
            self.assertEqual(probe.in_flight()[0], 0)
            stub({"live": {"state": "unloaded"}})
            self.assertEqual(probe.in_flight()[0], 1, "an unloaded engine is not an idle one")
            stub({"requests": {}, "totals": {}})
            self.assertIsNone(probe.in_flight()[0], "with neither block the loop still has to say it cannot prove")
            stub({"live": {"state": "", "queued": 0}})
            self.assertIsNone(probe.in_flight()[0])
        finally:
            pilot.http_json = saved

    def test_a_request_that_arrives_inside_the_quiet_wait_skips_the_cycle(self):
        """--idle-settle-s is a continuous gap, not a two-read sanity check: a flip inside it means somebody is back."""
        root = _tmp("loop-flip")
        probe = FlippingProbe(answers=(0, 0, 1))            # idle, the guard idle again, busy on the settle re-read
        cycle = Cycle(["promote"])
        loop = make_loop(root, probe=probe, cycle=cycle)
        record = loop.run_once()
        self.assertEqual(record["action"], "skipped", record["checks"]["problems"])
        self.assertEqual(record["checks"]["settled"], "unstable", record["checks"])
        self.assertTrue(any("started serving again inside" in one for one in record["checks"]["problems"]),
                        record["checks"]["problems"])
        self.assertEqual(cycle.calls, 0, "a gap that moved cannot start a cycle")
        self.assertEqual(loop.slept, [2.0], "the gate really waits --idle-settle-s before it re-reads")

    def test_a_signal_at_a_question_boundary_lands_on_the_ledger_the_loop_trusted(self):
        root = _tmp("loop-sigterm")
        clock = Clock()
        probe = Probe()
        cycle = GuardCycle(mode="signal", clock=clock)
        loop = make_loop(root, probe=probe, cycle=cycle, clock=clock)
        loop.install_signals()                       # the very handler run_forever installs, so SIGTERM is caught
        old_term = signal.getsignal(signal.SIGTERM)
        try:
            record = loop.run_once()
            self.assertEqual(record["action"], "interrupted", record)
            self.assertIn("SIGTERM", record["reason"], record)
            self.assertEqual(probe.reloads, [""], "the mother is the known good until something is adopted")
            self.assertIn("landed", record, record)
            self.assertEqual(loop.state["streak_errors"], 0, "an interrupted measurement is not a broken pipeline")
            self.assertEqual(loop.state["streak_no_promote"], 0, "an interrupted measurement is not a rejection either")
            self.assertEqual(str(loop.state.get("halted") or ""), "")
            self.assertEqual(loop.state["cycles"], 1)
            # and the loop is still usable: the next gap adopts, and after that the rollback target is the adopted ledger
            self.assertEqual(probe.reloads, [""], "one landing, asked once")
        finally:
            signal.signal(signal.SIGTERM, old_term)
        # A signalled loop stops: `stop_requested` is not un-asked.  So the next gap belongs to the next process --
        # a fresh loop over the same state directory -- and what it adopts becomes the way back after that.
        clock.advance(90000.0)
        later = make_loop(root, probe=probe, cycle=Cycle(["promote"]), clock=clock)
        after = later.run_once()
        self.assertEqual(after["action"], "promote", after)
        adopted = str(later.state["active_ledger"] or "")
        self.assertTrue(adopted, "the adopted ledger is what a later interrupt goes back to")
        clock.advance(90000.0)
        again_loop = make_loop(root, probe=probe, cycle=GuardCycle(mode="signal", clock=clock), clock=clock)
        again_loop.install_signals()
        try:
            again = again_loop.run_once()
        finally:
            signal.signal(signal.SIGTERM, old_term)
        self.assertEqual(again["action"], "interrupted", again)
        self.assertEqual(probe.reloads[-1], adopted, "the way back from an interrupt is the last adopted difference")

    def test_max_cycle_s_gives_the_slot_back_when_a_cycle_eats_it(self):
        root = _tmp("loop-maxcycle")
        clock = Clock()
        probe = Probe()
        cycle = GuardCycle(mode="3600", clock=clock)         # an hour in the slot, asked at one boundary
        loop = make_loop(root, probe=probe, cycle=cycle, clock=clock, max_cycle_s=60,
                         base_cooldown_s=900.0)
        record = loop.run_once()
        self.assertEqual(record["action"], "interrupted", record)
        self.assertIn("--max-cycle-s 60", record["reason"], record)
        self.assertEqual(probe.reloads, [""], "a cycle that ran out lands on the mother it stood on")
        self.assertEqual(record["cooldown"]["cooldown_s"], 900.0,
                         "an interrupted cycle waits a normal gap, not the reject back-off")
        self.assertEqual(loop.state["streak_errors"], 0)
        self.assertEqual(str(loop.state.get("halted") or ""), "", "the breaker is for a pipeline that is broken")
        no_limit = make_loop(_tmp("loop-nolimit"), cycle=GuardCycle(mode="999999", clock=Clock()),
                             clock=Clock(), max_cycle_s=0)
        self.assertEqual(no_limit.run_once()["action"], "promote", "0 means no limit")

    def test_a_cycle_that_never_learned_the_guard_still_runs_untouched(self):
        """The arity is asked, never assumed: pre-8b-6.1 cycles answer (argv, json_out) and must keep working."""
        self.assertFalse(ll.accepts_abort_callback(lambda argv, json_out: {}))
        self.assertFalse(ll.accepts_abort_callback(Cycle()))
        self.assertTrue(ll.accepts_abort_callback(GuardCycle()))
        self.assertTrue(ll.accepts_abort_callback(lambda *a: {}))
        root = _tmp("loop-arity")
        loop = make_loop(root, cycle=Cycle(["promote"]))
        self.assertFalse(loop.cycle_takes_guard)
        self.assertEqual(loop.run_once()["action"], "promote")

    def test_the_dry_plan_names_the_counter_it_reads_and_the_boundary_it_waits_for(self):
        root = _tmp("loop-dry-plan")
        doc = ll.dry_plan(ll.build_parser().parse_args(args_of(root, idle_settle_s=600.0, max_cycle_s=1800.0)))
        self.assertTrue(doc["ok"], doc["problems"])
        joined = " ".join(doc["idle_checks_that_would_run"])
        self.assertIn("live.state", joined, doc["idle_checks_that_would_run"])
        self.assertIn("activity.in_flight", joined, "the other shape has to stay named")
        self.assertIn("--max-cycle-s 1800", joined, doc["idle_checks_that_would_run"])
        self.assertIn("600.0", joined, "the continuous-quiet wait is part of the plan an operator reads")
        self.assertEqual(doc["max_cycle_s"], 1800.0)
        self.assertEqual(doc["network_calls"], 0, "answering the plan still asks the machine nothing")


if __name__ == "__main__":
    unittest.main()
