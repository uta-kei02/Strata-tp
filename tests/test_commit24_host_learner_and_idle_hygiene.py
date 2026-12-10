"""The learner goes home before the card does, and the idle clock stops lying.

Both failures this file exists for were measured on the real 5070, and both are
"something kept holding what it had already finished with".

* ``background_after_clip`` ships the first picture, and a heartbeat later
  ``l2_promote`` asks for ~5.5 GiB back.  The worker was still standing on the
  card with its clone bank, so the after-hours learner died of CUDA OOM in
  0.14 s -- ``steps=0``, so it never graduated -- and the promote itself
  occasionally fell back to ``partial_l3``.  The fix is an ordering: the render
  walks the bank and every remembered teacher row onto the host *inside* the
  stage-B guard, before the line that hands the card back.  From then on the
  learner matures on ``cpu``/``float32``, which is the layout a CPU does both
  correctly and quickly, where half precision is neither.  As in
  ``test_jit_device_plumbing.py``, a ``float16`` bank on a CPU box is the same
  mismatch in miniature: moving the module proves the move without needing the
  machine.
* ``--idle-exit-s`` meant nothing.  The clock was restarted before the line was
  even parsed, so a caller polling ``GET /v1/jit/status`` -- three reads, over
  and over -- kept a resident worker alive forever.  A read is not a request.
  Only real work restarts the clock, and when the clock does run out the
  learner gets its ``bg_grace_s`` window and is paused at a step boundary, so
  leaving loses maths but never a graduation and never hangs.

Covered:

* ``render`` retires the learner in the order ``unet_load -> retire ->
  release_card``, with ``release=False`` because the very next line gives the
  card back -- the UNet half first, the VAE half below it, exactly as before, so
  the count never grows; and the reply row keeps its old shape on the wire;
* an ``inline`` turn keeps its plane byte for byte as it was and gains no
  extra release;
* retirement moves the bank, both pair lists, both taps and both teacher rows
  onto the host in ``float32`` and says nothing about it when it worked;
* a bank that refuses to move is a note, never a raise, and the card still
  comes back;
* a fork that graduates after the draw graduates with the learner at home:
  every step runs on the host plane, the weights and the ledger land on SSD,
  and the next same-family turn still draws with no CLIP loaded at all;
* the read-only set is exactly ``status`` / ``pool_status`` /
  ``bg_evolve_status``, those polls never hold a worker open, and one real
  command does reset the window it is measured from;
* a resident worker with a live learner exits on the idle clock instead of
  teaching forever, and what it flushed is already on SSD;
* ``_quiet_learner`` never raises and always stops at a boundary.
"""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_jit_background_evolve import UNGRADUATED, BackgroundTestCase, bg_config
from test_jit_image_worker import (
    PoolPipeTestCase,
    by_name,
    cmd_row,
    npy_file,
    pool_forks,
    tiny_unet_loader,
)
from test_jit_synthesis_session import PNG_MAGIC, config, tap
from xmoe_rw import jit_synthesis as J
from xmoe_rw.jit_synthesis import (
    LEARNER_HOST_DTYPE,
    R_STATE_FILENAME,
    JitSynthesisSession,
    ScenePair,
)
from xmoe_rw.l2_fork_pool import (
    POOL_MANIFEST_FILENAME,
    STATE_GATED_ACTIVE,
    TRACK_MODALITY_GEN,
)
from xmoe_rw.workers import jit_image_worker as W

IDLE_EVENT = "idle_timeout"


def park_on_the_card(session: JitSynthesisSession) -> None:
    """Stand the learner up on a card-shaped plane, on a box with no card.

    A real turn leaves phase A with the bank on ``cuda``/``float16`` and the
    remembered teacher rows beside it.  On a CPU-only runner a device move is
    invisible, so the dtype stands in for it: ``float16`` means "still on the
    card", and anything that fails to bring it home is the bug.
    """
    session.bank.to(dtype=torch.float16)

    def cast(pair: ScenePair) -> ScenePair:
        return ScenePair(
            tap=pair.tap.to(dtype=torch.float16),
            cond=pair.cond.to(dtype=torch.float16),
            pooled=pair.pooled.to(dtype=torch.float16),
            h_post=None if pair.h_post is None else pair.h_post.to(dtype=torch.float16),
            source=str(pair.source),
        )

    session._pre_pairs = [cast(pair) for pair in session._pre_pairs]
    session._bg_pairs = [cast(pair) for pair in session._bg_pairs]
    if session.h_pre is not None:
        session.h_pre = session.h_pre.to(dtype=torch.float16)
    if session.h_post is not None:
        session.h_post = session.h_post.to(dtype=torch.float16)
    if session.teacher_target is not None:
        session.teacher_target = (
            session.teacher_target[0].to(dtype=torch.float16),
            session.teacher_target[1].to(dtype=torch.float16),
        )


def think_then_finish(
    session: JitSynthesisSession, *, threaded: bool = True
) -> Dict[str, Any]:
    """The pre-think and finish halves of a turn, stopping short of the draw."""
    session.start_pre_evolve(
        tap(16),
        "a red fox at dusk",
        bootstrap_prompts=["snow on a tin roof", "a lighthouse in the rain"],
        threaded=threaded,
    )
    session.finish_evolve(tap(1, seed=9), "a red fox at dusk", "blurry, low detail")
    return session.report()


class HandoverOrderingTest(BackgroundTestCase):
    """What ``render`` must have already put down before it frees the card."""

    def setUp(self) -> None:
        self.events: List[str] = []
        self.calls: List[Dict[str, Any]] = []

    def _loader(self) -> Any:
        events = self.events
        real = tiny_unet_loader

        def load(checkpoint: str, *, device: str, dtype: Any) -> Any:
            self.events.append("unet_load")
            return real(checkpoint, device=device, dtype=dtype)

        return load

    def draw(self, session: JitSynthesisSession, *, png: Path) -> Dict[str, Any]:
        """Render with the two handover points watched, in the order they fire."""
        real_retire = J.JitSynthesisSession._retire_to_host
        real_release = J.release_card

        def spy_retire(self_: Any, *, reason: str = "", release: bool = True) -> Any:
            row = real_retire(self_, reason=reason, release=release)
            self.calls.append(
                {
                    "row": row,
                    "reason": str(reason),
                    "release": bool(release),
                    "moved": bool(row.get("retired")),
                }
            )
            # an inline turn is asked the very same question and answers "no
            # moves"; recording the answer rather than the call is what keeps
            # the two strategies comparable on one timeline
            self.events.append("retire" if row.get("retired") else "retire_skipped")
            return row

        def spy_release() -> None:
            self.events.append("release_card")
            real_release()

        with (
            mock.patch.object(J.JitSynthesisSession, "_retire_to_host", spy_retire),
            mock.patch.object(J, "release_card", spy_release),
        ):
            session.unet_loader = self._loader()
            return session.render(out_png=str(png))

    def test_stage_b_lays_the_learner_down_before_the_card_goes_back(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(
            bg_config(tmp, **UNGRADUATED, bg_evolve_max_steps=4),
            unet_loader=tiny_unet_loader,
        )
        think_then_finish(session)
        park_on_the_card(session)
        png = tmp / "one.png"
        row = self.draw(session, png=png)

        # retire *inside* the guard: releasing first would only make the blocks
        # unreachable, which is not the same as handing them to the allocator.
        # The card goes back twice on purpose -- the UNet half, then the VAE half
        # (Commit 23) -- so the claim is about the order, not the count.
        self.assertEqual(["unet_load", "retire", "release_card"], self.events[:3])
        self.assertEqual(2, self.events.count("release_card"), msg=str(self.events))
        self.assertEqual(1, len(self.calls), msg=str(self.calls))
        self.assertIs(False, self.calls[0]["release"],
                      msg="the next line already releases, so retire must not")
        self.assertIn("stage B", self.calls[0]["reason"])
        self.assertEqual("cpu", str(session.bank.plane_device))
        self.assertIs(LEARNER_HOST_DTYPE, session.bank.plane_dtype)

        self.assertTrue(bool(row["png"]["ok"]), msg=str(row["png"]))
        self.assertEqual("rendered", str(row["state"]))
        self.assertEqual(PNG_MAGIC, png.read_bytes()[: len(PNG_MAGIC)])
        # the row the caller parses -- and therefore the whole NDJSON contract --
        # is the shape it always was: the retirement is not a new field
        self.assertNotIn("retired", row)
        self.assertNotIn("retired", row.get("render", {}))

    def test_an_inline_turn_keeps_its_plane_and_its_release_count(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(config(tmp), unet_loader=tiny_unet_loader)
        think_then_finish(session, threaded=False)
        park_on_the_card(session)
        row = self.draw(session, png=tmp / "two.png")

        self.assertEqual(
            ["unet_load", "retire_skipped", "release_card", "release_card"],
            self.events,
            msg="the default strategy may not move the plane or release more",
        )
        self.assertEqual(1, len(self.calls))
        self.assertIs(False, self.calls[0]["row"]["retired"])
        self.assertIn("inline", str(self.calls[0]["row"]["reason"]))
        self.assertIs(torch.float16, session.bank.plane_dtype,
                      msg="an inline turn may not move anything anywhere")
        self.assertEqual("rendered", str(row["state"]))


class LearnerHomeTest(BackgroundTestCase):
    """Everything the after-hours learner reads has to live where it reads it."""

    def _session(self) -> JitSynthesisSession:
        tmp = self.state_dir()
        cfg = bg_config(tmp, **UNGRADUATED, bg_evolve_max_steps=8)
        session = JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)
        think_then_finish(session)
        return session

    @staticmethod
    def _all_home(session: JitSynthesisSession) -> None:
        planes = [str(session.bank.plane_device)]
        for rows in (session._pre_pairs, session._bg_pairs):
            for pair in rows:
                planes += [str(pair.tap.device), str(pair.cond.device),
                           str(pair.pooled.device)]
                if pair.h_post is not None:
                    planes.append(str(pair.h_post.device))
        for value in (session.h_pre, session.h_post):
            if value is not None:
                planes.append(str(value.device))
        if session.teacher_target is not None:
            planes += [str(session.teacher_target[0].device),
                       str(session.teacher_target[1].device)]
        if session.neg_target is not None:
            planes += [str(session.neg_target[0].device),
                       str(session.neg_target[1].device)]
        assert set(planes) == {"cpu"}, f"left behind on the card: {sorted(set(planes))}"

    def test_retirement_moves_the_learner_and_everything_it_reads(self) -> None:
        session = self._session()
        park_on_the_card(session)
        self.assertIs(torch.float16, session.bank.plane_dtype)

        moved = session._retire_to_host(reason="the vessel wants its card back")
        self.assertTrue(bool(moved["bank"]))
        self.assertGreaterEqual(int(moved["pairs"]), 1,
                                msg="the cached teacher rows come home too")
        # stage A deliberately trained nothing here (draw one ships on the
        # teacher), so there is no stage-A ledger standing on the card yet
        self.assertEqual(0, int(moved["guards"]))
        self._all_home(session)
        self.assertIs(LEARNER_HOST_DTYPE, session.bank.plane_dtype)
        self.assertIs(LEARNER_HOST_DTYPE, session.h_pre.dtype)
        self.assertIs(LEARNER_HOST_DTYPE, session.teacher_target[0].dtype)
        # a clean retirement is not an incident: the ledger stays quiet
        self.assertFalse(any("host retirement" in str(note) for note in
                             session.report()["notes"]),
                         msg=str(session.report()["notes"]))

        status = session.start_background_evolve(threaded=False)
        self.assertGreater(int(status["steps"]), 0,
                           msg="a learner at home still teaches")
        self.assertIsNotNone(session.guard_bg)
        assert session.guard_bg is not None
        self.assertGreater(int(session.guard_bg.attempts), 0)
        self.assertGreater(len(session.guard_bg.optimizer.state), 0,
                           msg="the fresh Adam moments live on the host now")
        attempts = int(session.guard_bg.attempts)
        session.guard_bg.prime_quality(None)
        self.assertIsNotNone(session.guard_bg.best_state)

        # the guard ledgers, not just the weights: a snapshot plus two Adam
        # moments is the second copy of the bank the promote is asking for
        again = session._retire_to_host(reason="a second look")
        self.assertIs(False, again["bank"], "already home: nothing to move")
        self.assertEqual(1, int(again["guards"]), msg=str(again))
        self.assertIsNone(session.guard_bg.best_state)
        self.assertEqual(0, len(session.guard_bg.optimizer.state))
        self.assertEqual(attempts, int(session.guard_bg.attempts),
                         msg="retiring a ledger must not lose what it recorded")
        probe = session._bg_probe()
        self.assertIsNotNone(probe["cos_cond"])
        self.assertIsNotNone(probe["cos_pooled"])

    def test_a_bank_that_refuses_to_move_is_a_note_and_still_frees_the_card(self) -> None:
        session = self._session()
        park_on_the_card(session)
        released = mock.Mock(name="release_card")
        with (
            mock.patch.object(session.bank, "to",
                              side_effect=RuntimeError("CUDA out of memory")),
            mock.patch.object(J, "release_card", released),
        ):
            row = session._retire_to_host(reason="l2_promote is waiting")
        self.assertEqual(1, released.call_count,
                         msg="a stuck learner must never strand the card")
        self.assertIs(False, bool(row["bank"]))
        self.assertIn("l2_promote", str(row["reason"]))
        notes = [str(note) for note in session.report()["notes"]]
        self.assertTrue(any("host retirement incomplete" in note for note in notes),
                        msg=str(notes))
        self.assertEqual("finished", str(session.stage),
                         msg="a stuck learner changes nothing about the turn")


class LearnerAtHomeGraduationTest(BackgroundTestCase):
    """The graduation the operator waits for happens with the bank off the card."""

    def test_the_fork_graduates_at_home_and_the_next_turn_is_clip_free(self) -> None:
        tmp = self.state_dir()
        first = JitSynthesisSession(bg_config(tmp), unet_loader=tiny_unet_loader)
        think_then_finish(first)
        park_on_the_card(first)
        row = first.render(out_png=str(tmp / "one.png"))
        self.assertTrue(bool(row["png"]["ok"]), msg=str(row["png"]))
        self.assertEqual("cpu", str(first.bank.plane_device))
        self.assertIs(LEARNER_HOST_DTYPE, first.bank.plane_dtype)
        fork_id = str(first.fork_id)

        planes: List[str] = []
        retired: List[str] = []
        real_train = J.JitSynthesisSession._train
        real_retire = J.JitSynthesisSession._retire_to_host

        def spy_train(self_: Any, steps: int, pairs: Any, **kw: Any) -> Any:
            planes.append(f"{self_.bank.plane_device}:{self_.bank.plane_dtype}")
            return real_train(self_, steps, pairs, **kw)

        def spy_retire(self_: Any, *, reason: str = "", release: bool = True) -> Any:
            retired.append(str(reason))
            return real_retire(self_, reason=reason, release=release)

        with (
            mock.patch.object(J.JitSynthesisSession, "_train", spy_train),
            mock.patch.object(J.JitSynthesisSession, "_retire_to_host", spy_retire),
        ):
            started = first.start_background_evolve()
            self.assertTrue(bool(started["running"]), msg=str(started))
            stop = time.time() + 240.0
            status: Dict[str, Any] = {}
            while time.time() < stop:
                status = first.bg_evolve_status()
                self.assertEqual("cpu", str(first.bank.plane_device),
                                 msg="the learner left the host between chunks")
                self.assertIs(LEARNER_HOST_DTYPE, first.bank.plane_dtype)
                if not status.get("running"):
                    break
                time.sleep(0.2)

        self.assertTrue(retired, msg="the learner must put itself at home first")
        self.assertIn("L2", retired[0])
        self.assertTrue(planes, msg="no learning step ever ran")
        self.assertEqual([f"cpu:{LEARNER_HOST_DTYPE}"] * len(planes), planes,
                         msg="every step must train on the host plane")
        self.assertIs(True, status.get("gated"), msg=str(status))
        self.assertGreater(int(status["steps"]), 0, msg=str(status))
        self.assertTrue((tmp / R_STATE_FILENAME).is_file())

        record = first.pool.get(fork_id)
        assert record is not None
        self.assertEqual(STATE_GATED_ACTIVE, record.state)
        self.assertTrue(record.has_weights)
        manifest = json.loads((tmp / POOL_MANIFEST_FILENAME).read_text("utf-8"))
        self.assertEqual(
            STATE_GATED_ACTIVE,
            {row["fork_id"]: row["state"] for row in manifest["forks"]}[fork_id],
        )

        # the graduation has to be worth something: the next same-family turn
        # draws with no teacher at all, from a bank that was trained at home
        assert first.replay_path is not None
        Path(first.replay_path).unlink()
        calls: List[int] = []

        def no_teacher() -> Any:
            calls.append(1)
            raise AssertionError("a gated fork must not wake the teacher")

        second = JitSynthesisSession(
            bg_config(tmp), teacher_factory=no_teacher, unet_loader=tiny_unet_loader
        )
        pre = second.start_pre_evolve(tap(16), "a red fox at dusk")
        self.assertFalse(bool(pre["clip_loaded"]))
        self.assertTrue(bool(pre["clip_skipped"]))
        self.assertEqual(fork_id, str(pre["fork_id"]))
        fin = second.finish_evolve(tap(1, seed=9), "a red fox at dusk", "blurry")
        self.assertEqual(0.0, float(fin["teacher_blend"]))
        again = second.render(out_png=str(tmp / "two.png"))
        self.assertEqual(PNG_MAGIC, (tmp / "two.png").read_bytes()[: len(PNG_MAGIC)])
        self.assertEqual([], calls, "stage B drew with the clone alone")
        self.assertEqual("cpu", str(second.bank.plane_device))
        self.assertTrue(bool(again["png"]["ok"]), msg=str(again["png"]))


class IdleClockTest(PoolPipeTestCase):
    """A read is not a visit: only real work restarts the idle window."""

    PROBES = (W.STATUS, W.POOL_STATUS, W.BG_EVOLVE_STATUS)
    REPLY = {
        W.STATUS: W.STATUS_EVENT,
        W.POOL_STATUS: W.POOL_STATUS + W.OK_SUFFIX,
        W.BG_EVOLVE_STATUS: W.BG_EVOLVE_STATUS + W.OK_SUFFIX,
    }

    def probe(self, worker: Any, tmp: Path, cmd: str) -> Dict[str, Any]:
        """One read-only poll, answered before the worker can possibly leave."""
        want = self.REPLY[cmd]
        target = len(by_name(worker.events, want)) + 1
        worker.send(cmd_row(tmp, cmd))
        stop = time.time() + 60.0
        while time.time() < stop:
            worker.pump(0.2)
            rows = by_name(worker.events, want)
            if len(rows) >= target:
                row = rows[-1]
                if cmd == W.STATUS:
                    # ``status`` rides on session.report(): a live answer, no ok
                    self.assertIn("state", row, msg=str(row))
                else:
                    self.assertTrue(bool(row["ok"]), msg=str(row))
                return row
        raise AssertionError(f"no {want} reply for {cmd!r}: {worker.events!r}")

    def poll(self, worker: Any, tmp: Path) -> None:
        """The monitoring loop a real caller runs, without waiting on a reply."""
        for cmd in self.PROBES:
            try:
                worker.send(cmd_row(tmp, cmd))
            except OSError:  # the worker already walked away
                return
        worker.pump(0.2)

    def test_the_read_only_set_is_exactly_the_three_status_reads(self) -> None:
        self.assertEqual(
            (W.STATUS, W.POOL_STATUS, W.BG_EVOLVE_STATUS), tuple(W.READ_ONLY_COMMANDS)
        )
        self.assertEqual(
            {W.PRE_EVOLVE, W.FINALIZE_AND_RENDER, W.ONESHOT, W.ABORT, W.FORK_L2,
             W.META_MAP, W.LINGUISTIC_STEP},
            set(W.KNOWN_COMMANDS) - set(W.READ_ONLY_COMMANDS),
        )

    def test_a_monitor_that_polls_forever_still_gets_an_exit(self) -> None:
        tmp = self.state_dir()
        worker = self.resident(poll_s=0.02, idle_exit_s=2.0)
        for cmd in self.PROBES:
            out = self.probe(worker, tmp, cmd)
            # every read answers on its own channel; only the two pool reads
            # carry an ``ok``, ``status`` rides on the session report
            self.assertEqual(
                cmd if cmd == W.STATUS else cmd + W.OK_SUFFIX,
                str(out.get("event")),
                msg=str(out),
            )
        # keep polling: with the clock reset before the parse this never ends,
        # so the cap below is the failure a regression would hit
        stop = time.time() + 30.0
        while time.time() < stop and not by_name(worker.events, IDLE_EVENT):
            self.poll(worker, tmp)
        rows = by_name(worker.events, IDLE_EVENT)
        self.assertEqual(1, len(rows), msg=str(worker.events))
        idle = rows[0]
        self.assertEqual("new", str(idle["state"]))
        self.assertIn("idle for more than", str(idle["reason"]))
        self.assertEqual("unknown", str(idle["bg_evolve_state"]))
        self.assertEqual(0, int(idle["bg_evolve_steps"]))
        self.assertIs(False, idle["bg_evolve_gated"])
        self.assertEqual([], by_name(worker.events, W.ERROR_EVENT), msg=str(rows))
        self.assertGreaterEqual(len(by_name(worker.events, W.STATUS_EVENT)), 1)
        self.assertGreaterEqual(len(by_name(worker.events, "pool_status_ok")), 1)
        self.assertGreaterEqual(len(by_name(worker.events, "bg_evolve_status_ok")), 1)
        worker.close_write()
        self.assertTrue(worker.join(), msg="an idle worker must reap cleanly")
        self.assertEqual([0], worker.codes)

    def test_real_work_restarts_the_window_and_reads_do_not(self) -> None:
        tmp = self.state_dir()
        idle_exit_s = 3.0
        worker = self.resident(poll_s=0.02, idle_exit_s=idle_exit_s)
        self.probe(worker, tmp, W.POOL_STATUS)
        booked = self.ask(
            worker,
            cmd_row(tmp, W.FORK_L2, origin_key="L12/E88", prefill_weight=2.0),
            W.FORK_L2,
        )
        self.assertEqual("L12/E88", booked["fork"]["origin_key"])
        marked = time.monotonic()
        # three quarters of the window, spent reading: a read that restarted the
        # clock would leave this loop with no idle event at all
        while time.monotonic() - marked < idle_exit_s * 0.7:
            self.poll(worker, tmp)
            self.assertEqual([], by_name(worker.events, IDLE_EVENT),
                             msg=f"a read restarted the idle clock: {worker.events}")
        self.assertTrue(worker.await_event(IDLE_EVENT, timeout=idle_exit_s + 12.0),
                        msg=str(worker.events))
        waited = time.monotonic() - marked
        self.assertGreaterEqual(waited, idle_exit_s - 0.5,
                                msg="the window must run from the last real command")
        idle = by_name(worker.events, IDLE_EVENT)[0]
        self.assertEqual(1, len(by_name(worker.events, IDLE_EVENT)))
        self.assertIn(f"idle for more than {idle_exit_s} s", str(idle["reason"]))
        self.assertEqual([], by_name(worker.events, W.ERROR_EVENT), msg=str(idle))
        self.assertEqual(1, len(pool_forks(tmp)),
                         msg="the booked fork survives the walk-away")
        worker.close_write()
        self.assertTrue(worker.join())
        self.assertEqual([0], worker.codes)


class LiveLearnerIdleTest(PoolPipeTestCase):
    """The worker a monitor is watching must still be stoppable."""

    GROWING = {
        "evolve_strategy": "background_after_clip",
        "bg_evolve_target_cos": 0.55,
        "bg_evolve_target_pooled": 0.90,
        "bg_evolve_max_steps": 32,
        "bg_evolve_budget_s": 90.0,
    }

    def test_the_idle_window_stops_a_learner_that_would_teach_forever(self) -> None:
        tmp = self.state_dir()
        tap_path = npy_file(tmp, rows=16, seed=4)
        worker = self.resident(
            unet_loader=tiny_unet_loader, poll_s=0.02, idle_exit_s=30.0, bg_grace_s=0.0
        )
        worker.send(cmd_row(tmp, W.PRE_EVOLVE, hidden_pre_path=str(tap_path),
                            prompt="a red fox at dusk",
                            bootstrap_prompts=["snow on a tin roof"], **self.GROWING))
        self.assertTrue(worker.await_event(W.ACCEPTED_EVENT, timeout=120.0),
                        msg=str(worker.events))
        worker.send(cmd_row(tmp, W.FINALIZE_AND_RENDER, prompt="a red fox at dusk",
                            h_post_path=str(npy_file(tmp, rows=6, seed=9)),
                            out_png=str(tmp / "one.png"), keep_open=True,
                            **self.GROWING))
        self.assertTrue(worker.await_event(W.DONE_EVENT, timeout=240.0),
                        msg=str(worker.events))
        self.assertTrue(worker.thread.is_alive(), "keep_open must not close the worker")
        self.assertEqual(PNG_MAGIC, (tmp / "one.png").read_bytes()[: len(PNG_MAGIC)])

        # the learner is alive and the polls answer it -- and change nothing
        live: Dict[str, Any] = {}
        stop = time.time() + 20.0
        while time.time() < stop:
            live = self.ask(worker, cmd_row(tmp, W.BG_EVOLVE_STATUS),
                            W.BG_EVOLVE_STATUS)
            if live.get("running"):
                break
        self.assertIs(True, bool(live.get("running")), msg=str(live))
        ledger = self.ask(worker, cmd_row(tmp, W.POOL_STATUS), W.POOL_STATUS)
        self.assertEqual(1, len(ledger["forks_by_track"][TRACK_MODALITY_GEN]),
                         msg=str(ledger["pool"]))

        self.assertTrue(worker.await_event(IDLE_EVENT, timeout=90.0),
                        msg=str(worker.events))
        idle = by_name(worker.events, IDLE_EVENT)[0]
        self.assertEqual("rendered", str(idle["state"]))
        self.assertIn("idle for more than", str(idle["reason"]))
        # the learner was paused at a step boundary, never left mid-maths
        self.assertNotEqual("running", str(idle["bg_evolve_state"]))
        self.assertIn(str(idle["bg_evolve_state"]),
                      ("yielded", "gated", "max_steps", "budget", "stopped",
                       "idle", "gate_refused", "error"))
        self.assertGreaterEqual(int(idle["bg_evolve_steps"]), 1,
                                msg="it must have taught before it was put down")
        self.assertIsInstance(idle["bg_evolve_gated"], bool)
        names = [str(row.get("event")) for row in worker.events]
        self.assertLess(names.index("pool_status_ok"), names.index(IDLE_EVENT))
        self.assertEqual([], by_name(worker.events, W.ERROR_EVENT), msg=str(names))

        worker.close_write()
        self.assertTrue(worker.join(), msg="an idle worker must reap cleanly")
        self.assertEqual([0], worker.codes)
        forks = pool_forks(tmp)
        self.assertEqual(1, len(forks), msg=str(sorted(tmp.glob("*"))))
        self.assertGreater(int(forks[0]["steps"]), 0,
                           msg="what the learner flushed belongs on SSD")
        self.assertTrue(bool(forks[0]["weights"].get("file")))


class QuietLearnerTest(unittest.TestCase):
    """``_quiet_learner`` is called on the way out, so it may never raise."""

    class Stub:
        def __init__(self, states: List[Dict[str, Any]], *, boom: bool = False) -> None:
            self.states = list(states)
            self.yields = 0
            self.boom = boom

        def bg_evolve_status(self) -> Dict[str, Any]:
            row = self.states.pop(0) if len(self.states) > 1 else self.states[0]
            return dict(row)

        def yield_background(self) -> Dict[str, Any]:
            self.yields += 1
            if self.boom:
                raise RuntimeError("the learner died mid-chunk")
            return {"state": "yielded", "steps": 4, "gated": False}

    def test_no_session_no_words(self) -> None:
        self.assertEqual({}, W._quiet_learner(None, bg_grace_s=1.0))

    def test_a_settled_learner_is_reported_and_never_touched(self) -> None:
        stub = self.Stub([{"state": "gated", "running": False, "steps": 40}])
        row = W._quiet_learner(stub, bg_grace_s=1.0, poll_s=0.02)
        self.assertEqual("gated", str(row["state"]))
        self.assertEqual(0, stub.yields)

    def test_the_grace_window_is_honoured_before_the_boundary(self) -> None:
        stub = self.Stub([{"state": "running", "running": True, "steps": 8},
                          {"state": "max_steps", "running": False, "steps": 12}])
        opened = time.monotonic()
        row = W._quiet_learner(stub, bg_grace_s=2.0, poll_s=0.05)
        self.assertEqual("max_steps", str(row["state"]))
        self.assertEqual(0, stub.yields)
        self.assertLess(time.monotonic() - opened, 2.0)

    def test_a_learner_that_outstays_its_grace_is_paused_once(self) -> None:
        stub = self.Stub([{"state": "running", "running": True, "steps": 8}])
        opened = time.monotonic()
        row = W._quiet_learner(stub, bg_grace_s=0.1, poll_s=0.02)
        self.assertEqual("yielded", str(row["state"]))
        self.assertEqual(1, stub.yields)
        self.assertLess(time.monotonic() - opened, 2.0)

    def test_a_broken_learner_costs_nothing_but_a_reason(self) -> None:
        stub = self.Stub([{"state": "running", "running": True}], boom=True)
        row = W._quiet_learner(stub, bg_grace_s=0.0, poll_s=0.02)
        self.assertEqual("error", str(row["state"]))
        self.assertIn("died mid-chunk", str(row["reason"]))

    def test_the_watch_row_never_collides_with_the_event_it_rides_on(self) -> None:
        row = W._bg_watch_row({"state": "gated", "steps": 9, "gated": True})
        self.assertEqual(
            {"bg_evolve_state": "gated", "bg_evolve_steps": 9, "bg_evolve_gated": True},
            row,
        )
        blank = W._bg_watch_row({})
        self.assertEqual(
            {"bg_evolve_state": "unknown", "bg_evolve_steps": 0,
             "bg_evolve_gated": False},
            blank,
        )
        self.assertEqual(3, int(W._bg_watch_row({"steps": "3"})["bg_evolve_steps"]))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
