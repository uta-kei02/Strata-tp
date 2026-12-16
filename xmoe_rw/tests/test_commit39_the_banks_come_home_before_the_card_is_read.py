"""Look at the card only once the tier is home, and count only the walk's own peak.

Commit 38 taught the learner to read the card and to lease room from the tier,
but it read the card at the wrong moment and it read it with a stale odometer.
Both failures are in the 8002 rerun bundle, and neither is a maths bug:

* Turn 1 ran the built-in lesson, so the wait in front of the learner's first
  chat call skipped itself with ``outcome="distill_off"``.  Nothing was about to
  be *asked* of the vessel -- but the pass was about to sit on its card.  The
  engine had stepped its banks down for the draw (``banks 0/43 active, 7226 MiB
  free``) and was queueing the promote for when the draw ended; the learner read
  ``gpu_free_before_mib=7033.938`` in that window, decided ``room_decision=run``
  with zero banks moved, and mounted a 5 GiB walk beside the queued promote.  The
  card spiked to 94.59% and the engine's own promote was answered
  ``ok=False ... banks 25/43 active, 243 MiB free`` -- the last anyone said about
  those banks, because the only party still holding the card never owed them
  back: it had borrowed nothing.
* Turn 2 walked 64 steps inside ``gpu_free_after_mib=4385.875`` with no refusal
  at all, and still reported ``gpu_peak_mib=5392.446``.  That is the draw's
  high-water mark, not the walk's: ``max_memory_allocated`` counts from process
  start until somebody resets the counter, and nobody did.  The self-correction
  built from that peak inflates the next ask for room the pass never used.

So the patience comes first and the driver second -- and it is paid whether the
lesson is self-written or built-in, because a built-in lesson occupies the card
exactly as much.  A pass that takes the card while the ledger still says
``demoted_l3`` / ``partial_l3`` now carries that park as a debt and invites the
whole tier home when the walk ends (an unsized ask, since a park it never asked
for is not its to size).  And the high-water mark is cleared on the way onto the
card, so what is reported is what this pass held.
"""

from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tools", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from test_commit37_the_card_it_asks_for import on_a_card
from test_jit_background_evolve import BackgroundTestCase, bg_config
from test_jit_synthesis_session import tiny_unet_loader
from xmoe_rw import jit_synthesis as J
from xmoe_rw.jit_synthesis import (
    BG_DEVICE_CUDA,
    BG_DEVICE_CPU,
    JitSynthesisSession,
    MIB,
)

#: the room the 8002 rerun believed it had, read mid-promote
PHANTOM_FREE_MIB = 7033.938
#: the tier as the engine had left it for the draw, before its own promote
PARKED = "demoted_l3"
PARKED_PARTIAL = "partial_l3"
#: the draw's high-water mark, which the rerun charged to a learner step
DRAW_PEAK_MIB = 5392.446
#: the band Turn 2's walk really fitted inside, refusals included
WALK_FIT_MIB = 4385.875
#: what this fixture's walk holds once it is on the card, in MiB
WALK_PEAK_MIB = 2662.0
#: bytes the draw still had on the card when the learner arrived
DRAW_LEFTOVER_MIB = 300.0

#: the telemetry surface, frozen so an operator's reader never moves under them
CARD_FIELDS = {
    "device",
    "estimated_vram_mib",
    "target_free_mib",
    "gpu_free_before_mib",
    "gpu_free_after_mib",
    "gpu_peak_mib",
    "l2_demote_requested",
    "l2_banks_demoted",
    "l2_promoted_after",
    "device_fallback_reason",
    "k_demote",
    "room_decision",
    # commit 40 added how the banks were promised back, and whether the tier
    # understood the word -- an operator's reader still sees one flat row
    "l2_promote_mode",
    "l2_promote_fallback",
    # commit 46 added why a walk left the banks where they were; a row that gave
    # the card to a draw names the reason, every other row leaves it empty
    "l2_promote_skipped",
}


class LedgerReads:
    """``/v1/l2/status`` as a test answers it: a scripted trail of states, timed."""

    def __init__(self, order: List[str], *states: str) -> None:
        self.order = order
        self.states = [str(state) for state in states] or ["active"]
        self.calls = 0

    def l2_status(self, base_url: str, **kwargs: Any) -> Dict[str, Any]:
        self.order.append("l2_status")
        at = min(self.calls, len(self.states) - 1)
        self.calls += 1
        state = self.states[at]
        if state == "gone":
            return {"ok": False, "status": 404, "body": None, "error": "no ledger"}
        parked = 0 if state == "active" else 43
        return {
            "ok": True,
            "status": 200,
            "body": {
                "state": state,
                "tier_free_mib": PHANTOM_FREE_MIB,
                "bank_mib": 128.0,
                "banks_total": 43,
                "banks_active": 43 - parked,
                "banks_demoted": parked,
            },
        }


class DriverReads:
    """The allocator as a test pretends it is, with the odometer under inspection."""

    def __init__(self, order: List[str], *free_values: float) -> None:
        self.order = order
        self.values = [float(value) for value in free_values] or [6000.0]
        self.calls = 0
        # ``peak`` is a high-water mark: it only ever falls when somebody resets it
        self.allocated = DRAW_LEFTOVER_MIB
        self.peak = DRAW_PEAK_MIB
        self.resets = 0

    def is_available(self) -> bool:
        return True

    def is_initialized(self) -> bool:
        return True

    def mem_get_info(self) -> Any:
        self.order.append("mem_get_info")
        at = min(self.calls, len(self.values) - 1)
        self.calls += 1
        return (int(self.values[at] * MIB), int(11776.0 * MIB))

    def reset_peak_memory_stats(self, *args: Any, **kwargs: Any) -> None:
        self.order.append("reset_peak_memory_stats")
        self.resets += 1
        self.peak = self.allocated

    def max_memory_allocated(self, *args: Any, **kwargs: Any) -> float:
        return float(self.peak) * MIB

    def empty_cache(self, *args: Any, **kwargs: Any) -> None:
        return None

    def synchronize(self, *args: Any, **kwargs: Any) -> None:
        return None

    def take_a_step(self, mib: float = WALK_PEAK_MIB) -> None:
        """Emulate the walk allocating more than the draw left behind."""
        self.allocated = float(mib)
        self.peak = max(self.peak, self.allocated)


class TheTierIsAskedFirstTest(BackgroundTestCase):
    """A built-in lesson still stands on the card, so it still pays the wait."""

    def open_card(
        self,
        session: JitSynthesisSession,
        reads: DriverReads,
        ledger: LedgerReads,
        promote: Any,
    ) -> Dict[str, Any]:
        """Open the card with the driver, the tier and the odometer under test."""
        real_mount = JitSynthesisSession._bg_mount_card
        patches = [
            mock.patch.object(J.torch.cuda, "is_available", reads.is_available),
            mock.patch.object(J.torch.cuda, "mem_get_info", reads.mem_get_info),
            mock.patch.object(J.llm_client, "l2_status", ledger.l2_status),
            mock.patch.object(J.llm_client, "l2_promote", promote),
        ]
        with context_patches(patches), mock.patch.object(
            JitSynthesisSession,
            "_bg_mount_card",
            new=lambda self_, device: real_mount(self_, "cpu"),
        ):
            return dict(session._bg_open_card(plan_row={"optimizer": "adamw"}))

    def test_a_lesson_on_builtin_maths_waits_for_its_own_banks(self) -> None:
        order: List[str] = []
        ledger = LedgerReads(order, PARKED, "active")
        reads = DriverReads(order, 1576.938)
        asked: List[Dict[str, Any]] = []

        def promote(base: str, **kw: Any) -> Dict[str, Any]:
            order.append("promote")
            asked.append(dict(kw))
            return {"ok": True, "body": {"ok": True}}

        session = on_a_card(self, distill_mode="off", llm_base_url="http://127.0.0.1:9")
        # the whole point of the bug: no lesson call is coming, and the tier still
        # has to be let home before the card means anything
        self.assertEqual(J.DISTILL_MODE_OFF, session.config.distill_mode_choice())
        row = self.open_card(session, reads, ledger, promote)

        self.assertLess(
            order.index("l2_status"),
            order.index("mem_get_info"),
            msg=f"the card was read before the tier answered: {order}",
        )
        self.assertGreaterEqual(ledger.calls, 2, msg="one glance was not a wait")
        held = session._bg_card["l2_wait"]
        self.assertEqual([PARKED, "active"], list(held["states"]))
        self.assertEqual("active", str(held["outcome"]))
        self.assertGreater(float(held["waited_ms"]), 0.0)
        # the free number is the one measured after the banks landed, not the
        # phantom room that existed while the promote was still queued
        self.assertEqual(1576.938, float(row["gpu_free_before_mib"]), msg=json.dumps(row))
        self.assertEqual(BG_DEVICE_CUDA, row["device"], msg=json.dumps(row))
        self.assertFalse(bool(row["l2_demote_requested"]))
        self.assertFalse(bool(session._bg_card["owe_back"]),
                         msg="the banks came home, so nothing was owed back")
        self.assertEqual(set(CARD_FIELDS), set(row),
                         msg="the progress-row surface must not move under an operator")

        close = [
            mock.patch.object(J.torch.cuda, "is_available", reads.is_available),
            mock.patch.object(J.torch.cuda, "is_initialized", reads.is_initialized),
            mock.patch.object(J.torch.cuda, "mem_get_info", reads.mem_get_info),
            mock.patch.object(J.torch.cuda, "synchronize", reads.synchronize),
            mock.patch.object(J.torch.cuda, "empty_cache", reads.empty_cache),
            mock.patch.object(J.llm_client, "l2_promote", promote),
        ]
        with context_patches(close):
            session._bg_close_card()
        settled = session.bg_evolve_status()
        self.assertEqual([], asked,
                         msg="a tier that was home owes no promote at all")
        self.assertNotIn("l2_wait", settled)
        self.assertFalse(bool(settled["l2_promoted_after"]))

    def test_a_host_only_box_never_bargains_with_the_tier(self) -> None:
        """No card to take means no patience spent, exactly as before."""
        order: List[str] = []
        ledger = LedgerReads(order, PARKED)
        session = on_a_card(self, distill_mode="off", llm_base_url="http://127.0.0.1:9")
        with mock.patch.object(J.torch.cuda, "is_available", lambda: False), \
                mock.patch.object(J.llm_client, "l2_status", ledger.l2_status):
            row = dict(session._bg_open_card(plan_row={"optimizer": "adamw"}))
        self.assertEqual(0, ledger.calls,
                         msg="a pass that teaches at home has nothing to de-conflict")
        self.assertEqual(BG_DEVICE_CPU, row["device"], msg=json.dumps(row))

    def test_a_tier_that_never_had_a_ledger_is_no_reason_to_hold_still(self) -> None:
        order: List[str] = []
        ledger = LedgerReads(order, "gone")
        reads = DriverReads(order, PHANTOM_FREE_MIB)
        asked: List[Dict[str, Any]] = []

        def promote(base: str, **kw: Any) -> Dict[str, Any]:
            asked.append(dict(kw))
            return {"ok": True, "body": {"ok": True}}

        session = on_a_card(self, distill_mode="off", llm_base_url="http://127.0.0.1:9")
        row = self.open_card(session, reads, ledger, promote)
        self.assertEqual(1, ledger.calls, msg="a 404 is answered once, not waited out")
        self.assertEqual("not_waiting", str(session._bg_card["l2_wait"]["outcome"]))
        self.assertEqual(PHANTOM_FREE_MIB, float(row["gpu_free_before_mib"]))
        self.assertFalse(bool(session._bg_card["owe_back"]),
                         msg="a tier that parks nothing is owed nothing")
        self.assertEqual([], asked)


class AWalkThatTookAParkedCardPaysItBackTest(BackgroundTestCase):
    """A park the pass waited out and then stood on is a debt, not a free ride."""

    def test_a_tier_still_parked_at_the_ceiling_asks_for_the_whole_tier_back(self) -> None:
        order: List[str] = []
        ledger = LedgerReads(order, PARKED_PARTIAL)
        reads = DriverReads(order, PHANTOM_FREE_MIB)
        asked: List[Dict[str, Any]] = []

        def promote(base: str, **kw: Any) -> Dict[str, Any]:
            order.append("promote")
            asked.append(dict(kw))
            return {"ok": True, "body": {"ok": True}}

        real_mount = JitSynthesisSession._bg_mount_card
        session = on_a_card(self, distill_mode="off", llm_base_url="http://127.0.0.1:9")
        with mock.patch.dict(
            os.environ, {J.BG_L2_WAIT_MAX_ENV: "0.05", J.BG_L2_WAIT_POLL_ENV: "0.05"}
        ), mock.patch.object(J.torch.cuda, "is_available", reads.is_available), \
            mock.patch.object(J.torch.cuda, "mem_get_info", reads.mem_get_info), \
            mock.patch.object(J.llm_client, "l2_status", ledger.l2_status), \
            mock.patch.object(JitSynthesisSession, "_bg_mount_card",
                              new=lambda self_, device: real_mount(self_, "cpu")):
            row = dict(session._bg_open_card(plan_row={"optimizer": "adamw"}))
        card = session._bg_card
        self.assertEqual("timeout", str(card["l2_wait"]["outcome"]))
        # the ceiling is paid in polls, so a patient wait may read the same park
        # twice on its way out; what matters is that every reading was a park
        states = list(card["l2_wait"]["states"])
        self.assertGreaterEqual(len(states), 1)
        self.assertTrue(all(state == PARKED_PARTIAL for state in states), msg=str(states))
        self.assertEqual(PARKED_PARTIAL, states[-1])
        self.assertEqual(BG_DEVICE_CUDA, row["device"], msg=json.dumps(row))
        self.assertFalse(bool(card["borrowed"]),
                         msg="the room was already there; the banks still were not")
        self.assertTrue(bool(card["owe_back"]),
                        msg="the engine's promote cannot land while we stand here")

        close = [
            mock.patch.object(J.torch.cuda, "is_available", reads.is_available),
            mock.patch.object(J.torch.cuda, "is_initialized", reads.is_initialized),
            mock.patch.object(J.torch.cuda, "synchronize", reads.synchronize),
            mock.patch.object(J.torch.cuda, "empty_cache", reads.empty_cache),
            mock.patch.object(J.llm_client, "l2_promote", promote),
        ]
        with context_patches(close):
            session._bg_close_card()
        self.assertEqual(1, len(asked), msg="one ask, however it was sized")
        # a park this pass never asked for is not its to size: name no amount and
        # let the whole tier come home.  ``llm_client.l2_promote`` drops a None
        # amount from the body, so this is the ask that carries no number.
        self.assertIs(True, bool(asked[0]["all"]))
        self.assertIsNone(asked[0]["restore_mib"])
        settled = session.bg_evolve_status()
        self.assertIs(True, bool(settled["l2_promoted_after"]))
        self.assertTrue(
            any("still parked" in str(line) for line in session.notes),
            msg=str([str(line) for line in session.notes]),
        )

    def test_the_stranded_park_is_asked_for_exactly_once(self) -> None:
        order: List[str] = []
        ledger = LedgerReads(order, PARKED)
        reads = DriverReads(order, PHANTOM_FREE_MIB)
        asked: List[Dict[str, Any]] = []

        def promote(base: str, **kw: Any) -> Dict[str, Any]:
            asked.append(dict(kw))
            return {"ok": True, "body": {"ok": True}}

        session = on_a_card(self, distill_mode="off", llm_base_url="http://127.0.0.1:9")
        session._bg_card = J._blank_card()
        session._bg_card.update({
            "device": BG_DEVICE_CUDA,
            "mounted": False,
            "borrowed": False,
            "owe_back": True,
            "target_free_mib": 4263.141,
        })
        with mock.patch.object(J.llm_client, "l2_promote", promote):
            session._bg_give_room_back()
            session._bg_give_room_back()
        self.assertEqual(1, len(asked), msg="a double promote strands the tier again")


class ThePeakStartsAtTheStepTest(BackgroundTestCase):
    """What the walk reported is what the walk held, not what the draw held."""

    def test_the_draws_high_water_mark_is_not_charged_to_the_walk(self) -> None:
        order: List[str] = []
        reads = DriverReads(order, PHANTOM_FREE_MIB)
        ledger = LedgerReads(order, "active")
        asked: List[Dict[str, Any]] = []

        def promote(base: str, **kw: Any) -> Dict[str, Any]:
            asked.append(dict(kw))
            return {"ok": True, "body": {"ok": True}}

        session = on_a_card(self, distill_mode="off", llm_base_url="http://127.0.0.1:9")
        real_to = session.bank.to

        def step_onto_card(*args: Any, **kwargs: Any) -> Any:
            order.append("bank_to")
            return real_to(*args, **kwargs)

        session.bank.to = step_onto_card  # type: ignore[method-assign]
        real_mount = JitSynthesisSession._bg_mount_card
        patches = [
            mock.patch.object(J.torch.cuda, "is_available", reads.is_available),
            mock.patch.object(J.torch.cuda, "mem_get_info", reads.mem_get_info),
            mock.patch.object(J.torch.cuda, "is_initialized", reads.is_initialized),
            mock.patch.object(J.torch.cuda, "reset_peak_memory_stats",
                              reads.reset_peak_memory_stats),
            mock.patch.object(J.torch.cuda, "max_memory_allocated",
                              reads.max_memory_allocated),
            mock.patch.object(J.torch.cuda, "synchronize", reads.synchronize),
            mock.patch.object(J.torch.cuda, "empty_cache", reads.empty_cache),
            mock.patch.object(J.llm_client, "l2_status", ledger.l2_status),
            mock.patch.object(J.llm_client, "l2_promote", promote),
        ]
        with context_patches(patches), mock.patch.object(
            JitSynthesisSession,
            "_bg_mount_card",
            new=lambda self_, device: real_mount(self_, "cpu"),
        ):
            row = dict(session._bg_open_card(plan_row={"optimizer": "adamw"}))
            self.assertLess(
                order.index("reset_peak_memory_stats"),
                order.index("bank_to"),
                msg=f"the odometer was still counting the draw: {order}",
            )
            self.assertEqual(1, reads.resets)
            # the walk takes the card: 2.6 GiB of bank, steward state and rows
            reads.take_a_step()
            settled = dict(session._bg_close_card() or {})
            card = session._bg_card
        peak = float(card["gpu_peak_mib"])
        self.assertAlmostEqual(WALK_PEAK_MIB, peak, places=3, msg=json.dumps(card))
        self.assertLess(peak, WALK_FIT_MIB,
                        msg="a walk that fitted must not report the draw's mark")
        self.assertLess(peak, DRAW_PEAK_MIB)
        self.assertEqual(BG_DEVICE_CUDA, row["device"], msg=json.dumps(row))
        self.assertEqual([], asked, msg="a card that was roomy and home owes nothing")


class StillParkedTruthTableTest(unittest.TestCase):
    """Only a real reading of a demoted tier is a park somebody owes back."""

    def test_the_row_shapes_that_mean_the_tier_never_came_home(self) -> None:
        for held in (
            {"states": [PARKED], "outcome": "timeout"},
            {"states": [PARKED_PARTIAL], "outcome": "timeout", "blips": 2},
            {"states": ["active", PARKED], "outcome": "timeout"},
            {"states": [PARKED], "outcome": "probe_failed"},
        ):
            self.assertTrue(J._l2_still_parked(held), msg=str(held))

    def test_the_row_shapes_that_mean_nothing_was_parked(self) -> None:
        for held in (
            {},
            {"states": [], "outcome": "not_waiting"},
            {"states": [], "outcome": "probe_failed"},
            {"states": ["active"], "outcome": "already_active"},
            {"states": [PARKED, "active"], "outcome": "active"},
            {"states": [PARKED, "active"], "outcome": "timeout"},
        ):
            self.assertFalse(J._l2_still_parked(held), msg=str(held))


def context_patches(items: List[Any]) -> Any:
    """Enter a list of patches as one unnested block (they are process-shared)."""
    from contextlib import ExitStack

    stack = ExitStack()
    for item in items:
        stack.enter_context(item)
    return stack


if __name__ == "__main__":
    unittest.main()
