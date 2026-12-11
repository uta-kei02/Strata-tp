"""Teach on the card it borrows, and hand the room back before anyone asks.

The 125B owns the 5070: with its L2 cache full there is no room left for the
after-hours learner, which is how Commit 36 walked 112 steps on the host in
124 s and ran out of budget at cos 0.517.  Six things change here, and every
one of them stays model-free -- no architecture name, no hand-tuned constant,
no fixed MiB baked into the engine:

* sizing (:func:`xmoe_rw.distill_synth.estimate_vram_mib`) reads the optimizer
  a self-written lesson asked for, the element count it will step, and the
  scene it grades, and turns those three facts into ``estimated_vram_mib`` /
  ``target_free_mib``.  AdamW keeps weights, grads and two moments -- about
  four bytes per trainable byte -- where bare SGD keeps two; that arithmetic is
  a property of the optimizer, not of one checkpoint;
* opening the card asks the driver what is already free *before* troubling the
  engine.  Room already there means the learner teaches on ``cuda`` and calls
  ``demote`` zero times, which is the common case a few seconds after a draw;
* room that is not there is borrowed rather than seized: exactly the sized
  ``target_free_mib`` with ``all=false``, so the engine parks only as many cold
  banks as this fork needs and the vessel keeps every bank it can;
* every way out of a pass -- ``gated``, ``budget``, ``stalled``, ``stopped``,
  ``error`` -- ends by writing the trained weights home, releasing the
  allocator, and promoting what was borrowed exactly once.  A second promote
  would pull back onto the card banks some other job claimed in the meantime;
* a single ``OutOfMemoryError`` mid-chunk steps off the card, hands the room
  back, and runs the same chunk again on the host with the maths intact instead
  of ending the turn, because the lesson still has to graduate;
* and the walk itself stopped replaying every clone on every step.  Eight
  slots over 112 steps is the 896 graded combos the box reported for a cosine
  that had barely left 0.38; a rotating window of four laps every clone within
  a lap of it, at half the cost, and keeps the graded primary inside the window
  so the cosine it reports is the cosine it is improving.
"""

from __future__ import annotations

import json
import math
import os
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch
from safetensors import safe_open

from test_commit35_the_last_line_of_a_crash_and_the_patience_of_a_walk import (
    BRIDGE_SEED,
    TARGET_COS,
    TARGET_POOLED,
    learn,
    plant,
    wide_spectrum,
)
from test_jit_background_evolve import BackgroundTestCase, UNGRADUATED, bg_config
from test_jit_synthesis_session import config as session_config, tap, tiny_unet_loader
from test_warm_fork_and_distill_synth import snapshot_page
from xmoe_rw import distill_synth as DS
from xmoe_rw import jit_synthesis as J
from xmoe_rw.jit_synthesis import (
    BG_CHUNK_STEPS,
    BG_DEVICE_CPU,
    BG_DEVICE_CUDA,
    DEFAULT_BG_SLOT_WINDOW,
    JitSynthesisSession,
    MIB,
    ScenePair,
)

#: six clones, so the rotating window has something to rotate over
SLOTS6: Tuple[Tuple[int, int], ...] = ((0, 0), (1, 3), (2, 5), (3, 7), (4, 9), (5, 11))
#: one bridge drawn twice walks two different races; pin the draw like Commit 35
EXPERTS6 = tuple((12 + at, 88 + at) for at in range(6))


class CardReads:
    """The driver as the tests pretend it is: free MiB on demand, counted."""

    def __init__(self, *free_values: float) -> None:
        self.values = [float(value) for value in free_values] or [6000.0]
        self.calls = 0

    def mem_get_info(self) -> Tuple[int, int]:
        at = min(self.calls, len(self.values) - 1)
        self.calls += 1
        return (int(self.values[at] * MIB), int(12.0 * 1024.0 * MIB))


def make_room_handler(ledger: "RoomLedger") -> type:
    """A Strata tier that answers the three lease routes and nothing else."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _answer(self, payload: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/v1/l2/status":
                self._answer(ledger.status_row())
            else:
                self._answer({"error": "no such view"}, 404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                sent = json.loads(raw.decode("utf-8")) if raw else {}
            except ValueError:
                sent = {}
            if self.path == "/v1/l2/demote":
                ledger.demote_calls.append(sent)
                self._answer(ledger.demote_answer(sent), ledger.demote_status)
            elif self.path == "/v1/l2/promote":
                ledger.promote_calls.append(sent)
                self._answer(ledger.promote_answer(sent))
            else:
                self._answer({"error": "no such verb"}, 404)

    return Handler


class RoomLedger:
    """A tier with a bank count, so a lease can be proven taken *and* returned."""

    def __init__(
        self,
        *,
        free_mib: float = 40.0,
        demote_ok: bool = True,
        demote_status: int = 200,
        why: str = "",
        banks_moved: int = 2,
    ) -> None:
        self.free_mib = float(free_mib)
        self.demote_ok = bool(demote_ok)
        self.demote_status = int(demote_status)
        self.why = str(why)
        self.banks_moved = int(banks_moved)
        self.banks_demoted = 0
        self.demote_calls: List[Dict[str, Any]] = []
        self.promote_calls: List[Dict[str, Any]] = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_room_handler(self))
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = "http://127.0.0.1:%d" % int(self.server.server_address[1])

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5.0)

    def status_row(self) -> Dict[str, Any]:
        return {
            "state": "active" if self.demote_ok else "demoted_l3",
            "tier_free_mib": self.free_mib,
            "bank_mib": 128.0,
            "banks_total": 56,
            "banks_demoted": int(self.banks_demoted),
        }

    def demote_answer(self, sent: Dict[str, Any]) -> Dict[str, Any]:
        if not self.demote_ok:
            return {
                "ok": False,
                "met_target": False,
                "status": "refused",
                "why": self.why,
            }
        self.banks_demoted += self.banks_moved
        asked = float(sent.get("target_free_mib") or 0.0)
        return {
            "ok": True,
            "met_target": True,
            "status": "ok",
            "free_before_mib": self.free_mib,
            "free_after_mib": asked,
            "banks_demoted": int(self.banks_demoted),
        }

    def promote_answer(self, sent: Dict[str, Any]) -> Dict[str, Any]:
        self.banks_demoted = max(0, self.banks_demoted - self.banks_moved)
        return {
            "ok": True,
            "met_target": True,
            "status": "ok",
            "banks_demoted": int(self.banks_demoted),
        }


def on_a_card(test: BackgroundTestCase, **kw: Any) -> JitSynthesisSession:
    """A planted turn whose learner owns real trainable parameters."""
    session = JitSynthesisSession(bg_config(test.state_dir(), **kw), unet_loader=tiny_unet_loader)
    session.start_pre_evolve(
        tap(16),
        "a red fox at dusk",
        bootstrap_prompts=["snow on a tin roof", "a lighthouse in the rain"],
    )
    session.finish_evolve(tap(1, seed=9), "a red fox at dusk", "blurry, low detail")
    return session


# --------------------------------------------------------------------------- #
# 1. what the lesson costs, read off the lesson
# --------------------------------------------------------------------------- #
class VramSizingTest(unittest.TestCase):
    """The card is sized from the optimizer and the bridge, never from a hunch."""

    @staticmethod
    def params(rows: int, columns: int) -> List[torch.Tensor]:
        return [torch.zeros(rows, columns)]

    def test_an_adam_steward_costs_more_than_bare_sgd(self) -> None:
        for name, wanted in (
            ("adamw", 4.0),
            ("Adam", 4.0),
            ("torch.optim.AdamW", 4.0),
            ("adam_w", 4.0),
            ("nadam", 4.0),
            ("sgd", 2.0),
            ("SGD", 2.0),
            ("adagrad", 3.0),
            ("rmsprop", 3.0),
            ("sgd with momentum", 3.0),
            ("", 4.0),
            ("something-unheard-of", 4.0),
        ):
            self.assertEqual(wanted, DS.optimizer_state_multiplier(name), msg=name)

    def test_a_bigger_bridge_and_a_heavier_steward_both_show_up(self) -> None:
        small_adam = DS.estimate_vram_mib({"optimizer": "adamw"}, params=self.params(128, 2560))
        small_sgd = DS.estimate_vram_mib({"optimizer": "sgd"}, params=self.params(128, 2560))
        big_adam = DS.estimate_vram_mib({"optimizer": "adamw"}, params=self.params(256, 2560))
        self.assertEqual(4.0, float(small_adam["state_multiplier"]))
        self.assertEqual(2.0, float(small_sgd["state_multiplier"]))
        self.assertEqual("params", small_adam["basis"])
        self.assertEqual(128 * 2560, int(small_adam["trainable_elements"]))
        def bridge(row: dict) -> float:
            """What a step costs: weights, the steward's state, the scene kept alive."""
            return (float(row["weights_mib"])
                    + float(row["optimizer_state_mib"])
                    + float(row["activations_mib"]))

        # three spare moments' worth of state is the whole difference, and it is
        # the difference a 12 GiB card cares about
        self.assertGreater(float(small_adam["estimated_vram_mib"]),
                           float(small_sgd["estimated_vram_mib"]))
        self.assertAlmostEqual(bridge(small_adam), 6.25, places=3)
        self.assertAlmostEqual(bridge(small_sgd), 3.125, places=3)
        self.assertAlmostEqual(bridge(small_adam) / bridge(small_sgd), 2.0, places=3)
        # double the trainable elements, double the bridge.  The ask itself is not
        # doubled, because the context a driver charges before the first tensor is
        # a floor -- charging it is what the old sizing forgot, and a floor that
        # scales with the bridge would be no floor at all.
        self.assertAlmostEqual(bridge(big_adam), 2.0 * bridge(small_adam), places=3)
        self.assertLess(float(big_adam["estimated_vram_mib"]) - float(small_adam["estimated_vram_mib"]),
                        bridge(big_adam))

    def test_the_ask_is_the_footprint_plus_a_band_of_headroom(self) -> None:
        row = DS.estimate_vram_mib({"optimizer": "adamw"}, params=self.params(128, 2560))
        core = (
            float(row["weights_mib"])
            + float(row["optimizer_state_mib"])
            + float(row["activations_mib"])
            + float(row["cuda_context_mib"])
        )
        self.assertAlmostEqual(core + float(row["fragmentation_mib"]),
                               float(row["estimated_vram_mib"]), places=3)
        self.assertGreater(float(row["cuda_context_mib"]), 0.0,
                           msg="a driver charges a context before torch allocates a byte")
        self.assertAlmostEqual(float(row["estimated_vram_mib"]) + float(row["headroom_mib"]),
                               float(row["target_free_mib"]), places=3)
        self.assertGreater(float(row["target_free_mib"]), float(row["estimated_vram_mib"]))
        # an operator may pin the margin, but never below what the vessel needs
        # to keep serving nor above what a 12 GiB card can ever offer
        self.assertAlmostEqual(384.0, float(DS.estimate_vram_mib(
            {}, params=self.params(8, 8), headroom_mib=10.0)["headroom_mib"]), places=3)
        self.assertAlmostEqual(8192.0, float(DS.estimate_vram_mib(
            {}, params=self.params(8, 8), headroom_mib=99999.0)["headroom_mib"]), places=3)

    def test_a_lesson_that_describes_itself_is_sized_from_the_snapshot(self) -> None:
        # the page production hands over names a fork it may move; the snapshot
        # fallback sizes from those names, not from the scene alone
        gen = torch.Generator().manual_seed(11)
        page = DS.build_distill_snapshot(
            bank=torch.nn.Linear(2560, 2048),
            h_pre=torch.randn(1, 110, 2560, generator=gen) * 1.1,
            h_post=torch.randn(1, 1, 2560, generator=gen) * 20.0,
            target_cond=torch.randn(1, 77, 2048, generator=gen) * 25.0,
            target_pooled=torch.randn(1, 1280, generator=gen) * 3.0,
            checkpoint="wai.safetensors",
        )
        row = DS.estimate_vram_mib({"optimizer": "adamw"}, snapshot=page)
        self.assertTrue(bool(row["ok"]))
        self.assertEqual("snapshot", row["basis"])
        self.assertGreater(int(row["trainable_elements"]), 0)
        self.assertGreater(float(row["activations_mib"]), 0.0)
        self.assertGreater(float(row["weights_mib"]), 0.0)

    def test_a_sizing_miss_never_takes_the_lesson_down(self) -> None:
        for bad in (None, {}, "not a mapping", {"optimizer": None}):
            row = DS.estimate_vram_mib(bad)  # type: ignore[arg-type]
            self.assertIsInstance(row, dict)
            # no weights to size from is not an excuse for a zero ask: the card
            # still owes the headroom band, plus the context it already holds
            self.assertGreaterEqual(float(row["target_free_mib"]), 512.0)
            self.assertAlmostEqual(
                float(row["estimated_vram_mib"]) + float(row["headroom_mib"]),
                float(row["target_free_mib"]),
                places=3,
            )
        self.assertEqual(
            DS.estimate_vram_mib({"optimizer": "adamw"}, params=self.params(3, 7)),
            J.estimate_bg_vram_mib({"optimizer": "adamw"}, params=self.params(3, 7)),
            msg="the learner must size exactly what the lesson sizes",
        )


class RateCurveTest(unittest.TestCase):
    """A lesson may name a rate curve; a short walk still has to leave the gate."""

    def test_a_curve_that_was_not_named_changes_nothing(self) -> None:
        for schedule in ("", None, "constant", "polynomial", "COSINE!"):
            self.assertIsNone(J._bg_lr_shape(3.0e-4, schedule, 20, 120), msg=str(schedule))
        self.assertIsNone(J._bg_lr_shape(0.0, "cosine", 20, 120))

    def test_a_ramp_sized_for_a_thousand_steps_is_capped_for_a_hundred(self) -> None:
        shape = J._bg_lr_shape(1.0e-2, "warmup_cosine", 1000, 120)
        assert shape is not None
        self.assertLessEqual(J.BG_WARMUP_MAX_STEPS, 24)
        # capped at an eighth of the horizon: fifteen steps, then the glide
        # the curve hands back a rate, not a multiplier: the ramp climbs from a
        # fifteenth of the rate and reaches it whole at step fourteen
        self.assertAlmostEqual(1.0e-2 / 15.0, shape(0), places=9)
        self.assertAlmostEqual(1.0e-2, shape(14), places=9)
        # and it ends at half the rate, not at zero: a walk that reaches the
        # horizon without graduating must still be taking real steps
        self.assertAlmostEqual(0.5 * 1.0e-2, shape(120), places=9)
        self.assertAlmostEqual(1.0e-2 * 0.98097, shape(15), places=7)
        seen = [shape(step) for step in range(14, 241)]
        for earlier, later in zip(seen, seen[1:]):
            self.assertLessEqual(later, earlier + 1e-12)

    def test_an_unreadable_warmup_is_no_ramp_at_all(self) -> None:
        shape = J._bg_lr_shape(1.0e-2, "warmup_cosine", "soon", 120)
        assert shape is not None
        self.assertAlmostEqual(1.0e-2, shape(0), places=9)


# --------------------------------------------------------------------------- #
# 2. the card already had the room: ask for nothing
# --------------------------------------------------------------------------- #
class EnoughRoomTest(BackgroundTestCase):
    """An empty card is taken, not negotiated for."""

    def setUp(self) -> None:
        self.ledger = RoomLedger(free_mib=6000.0)
        self.addCleanup(self.ledger.stop)

    def test_a_free_card_is_mounted_without_a_single_demote(self) -> None:
        session = on_a_card(self, llm_base_url=self.ledger.base)
        reads = CardReads(6000.0)
        real_mount = JitSynthesisSession._bg_mount_card
        with mock.patch.object(J.torch.cuda, "is_available", return_value=True), \
                mock.patch.object(J.torch.cuda, "mem_get_info", new=reads.mem_get_info), \
                mock.patch.object(JitSynthesisSession, "_bg_ask_room",
                                  autospec=True) as asked, \
                mock.patch.object(JitSynthesisSession, "_bg_mount_card",
                                  new=lambda self_, device: real_mount(self_, "cpu")):
            row = session._bg_open_card(plan_row={"optimizer": "adamw"})
        self.assertEqual(BG_DEVICE_CUDA, row["device"], msg=json.dumps(row))
        self.assertFalse(bool(row["l2_demote_requested"]))
        self.assertEqual(0, asked.call_count, msg="a free card was still negotiated for")
        self.assertEqual(0, len(self.ledger.demote_calls))
        self.assertEqual(6000.0, float(row["gpu_free_before_mib"]))
        self.assertGreater(float(row["estimated_vram_mib"] or 0.0), 0.0)
        self.assertGreater(float(row["target_free_mib"] or 0.0),
                           float(row["estimated_vram_mib"] or 0.0))
        self.assertTrue(bool(session._bg_card["mounted"]))
        self.assertFalse(bool(session._bg_card["borrowed"]))

        session._bg_close_card()
        settled = session.bg_evolve_status()
        self.assertEqual(BG_DEVICE_CUDA, settled["device"])
        self.assertFalse(bool(settled["l2_promoted_after"]))
        self.assertEqual([], self.ledger.promote_calls,
                         msg="nothing was borrowed, so nothing was owed back")
        self.assertTrue(any("taught on cuda" in str(line) for line in session.notes))
        self.assertTrue(all(str(param.device) == "cpu"
                            for param in session.bank.parameters()))

    def test_an_operator_who_pinned_the_host_never_reads_the_driver(self) -> None:
        session = on_a_card(self, llm_base_url=self.ledger.base, bg_evolve_device="cpu")
        reads = CardReads(6000.0)
        with mock.patch.object(J.torch.cuda, "is_available", return_value=True), \
                mock.patch.object(J.torch.cuda, "mem_get_info", new=reads.mem_get_info):
            row = session._bg_open_card(plan_row={"optimizer": "adamw"})
        self.assertEqual(BG_DEVICE_CPU, row["device"])
        self.assertIn("bg_evolve_device", str(row["device_fallback_reason"]))
        self.assertEqual(0, reads.calls, msg="a pinned pass should not touch the card")

    def test_no_card_at_all_is_a_host_pass_not_an_error(self) -> None:
        session = on_a_card(self, llm_base_url=self.ledger.base)
        with mock.patch.object(J.torch.cuda, "is_available", return_value=False):
            row = session._bg_open_card(plan_row={"optimizer": "adamw"})
        self.assertEqual(BG_DEVICE_CPU, row["device"])
        self.assertIn("no cuda card", str(row["device_fallback_reason"]))


# --------------------------------------------------------------------------- #
# 3. the room is borrowed, and borrowed exactly once
# --------------------------------------------------------------------------- #
class BorrowedRoomTest(BackgroundTestCase):
    """A full L2 cache lends cold banks, and gets every one of them back."""

    def setUp(self) -> None:
        self.ledger = RoomLedger(free_mib=40.0, banks_moved=2)
        self.addCleanup(self.ledger.stop)

    def test_the_engine_is_asked_for_the_sized_room_and_no_more(self) -> None:
        session = on_a_card(self, llm_base_url=self.ledger.base)
        reads = CardReads(40.0, 6000.0)
        real_mount = JitSynthesisSession._bg_mount_card
        with mock.patch.object(J.torch.cuda, "is_available", return_value=True), \
                mock.patch.object(J.torch.cuda, "mem_get_info", new=reads.mem_get_info), \
                mock.patch.object(JitSynthesisSession, "_bg_mount_card",
                                  new=lambda self_, device: real_mount(self_, "cpu")):
            row = session._bg_open_card(plan_row={"optimizer": "adamw"})
            self.assertEqual(BG_DEVICE_CUDA, row["device"], msg=json.dumps(row))
            self.assertTrue(bool(row["l2_demote_requested"]))
            self.assertEqual(2, int(row["l2_banks_demoted"]),
                             msg="the lease was measured from the ledger, not the reply")
            self.assertEqual(6000.0, float(row["gpu_free_after_mib"]))
            self.assertEqual(1, len(self.ledger.demote_calls))
            sent = self.ledger.demote_calls[0]
            target = float(session._bg_card["target_free_mib"])
            self.assertIsInstance(sent["target_free_mib"], int)
            self.assertEqual(int(math.ceil(target)), int(sent["target_free_mib"]))
            self.assertGreater(int(sent["target_free_mib"]),
                               int(math.ceil(float(session._bg_card["estimated_vram_mib"]))))
            self.assertFalse(bool(sent["all"]),
                             msg="a whole-tier eviction parks banks this fork never needed")
            self.assertTrue(bool(sent["allow_pf_bypass"]))
            self.assertEqual(float(J.BG_L2_LEASE_TIMEOUT_S), float(sent["timeout_s"]))
            self.assertEqual(2, self.ledger.banks_demoted)

            session._bg_close_card()
        settled = session.bg_evolve_status()
        self.assertEqual(BG_DEVICE_CUDA, settled["device"])
        self.assertTrue(bool(settled["l2_promoted_after"]))
        self.assertEqual(1, len(self.ledger.promote_calls),
                         msg="a lease that is handed back twice is worse than one never given")
        back = self.ledger.promote_calls[0]
        self.assertFalse(bool(back["all"]))
        self.assertEqual(int(math.ceil(target)), int(back["restore_mib"]))
        self.assertEqual(0, self.ledger.banks_demoted)
        self.assertEqual("", str(session._bg_card["promote_error"]))
        self.assertTrue(all(str(param.device) == "cpu"
                            for param in session.bank.parameters()))
        self.assertTrue(any("returned=True" in str(line) for line in session.notes))

    def test_a_card_that_will_not_take_the_bank_gives_the_room_straight_back(self) -> None:
        session = on_a_card(self, llm_base_url=self.ledger.base)
        reads = CardReads(40.0, 6000.0)
        with mock.patch.object(J.torch.cuda, "is_available", return_value=True), \
                mock.patch.object(J.torch.cuda, "mem_get_info", new=reads.mem_get_info), \
                mock.patch.object(JitSynthesisSession, "_bg_mount_card",
                                  new=lambda self_, device: "allocator said no"):
            row = session._bg_open_card(plan_row={"optimizer": "adamw"})
        self.assertEqual(BG_DEVICE_CPU, row["device"], msg=json.dumps(row))
        self.assertIn("the card refused the bank", str(row["device_fallback_reason"]))
        session._bg_close_card()
        self.assertEqual(1, len(self.ledger.promote_calls),
                         msg="a borrowed lease is owed back even when it was never used")
        self.assertTrue(bool(session.bg_evolve_status()["l2_promoted_after"]),
                        msg="the lease was handed back and the status says so")

    def test_auto_demote_off_leaves_the_tier_alone(self) -> None:
        session = on_a_card(self, llm_base_url=self.ledger.base, bg_l2_auto_demote=False)
        reads = CardReads(40.0)
        with mock.patch.object(J.torch.cuda, "is_available", return_value=True), \
                mock.patch.object(J.torch.cuda, "mem_get_info", new=reads.mem_get_info):
            row = session._bg_open_card(plan_row={"optimizer": "adamw"})
        self.assertEqual(BG_DEVICE_CPU, row["device"])
        self.assertIn("bg_l2_auto_demote", str(row["device_fallback_reason"]))
        self.assertEqual([], self.ledger.demote_calls)
        session._bg_close_card()
        self.assertEqual([], self.ledger.promote_calls)


class RefusedRoomTest(BackgroundTestCase):
    """A tier that cannot lend is a host pass, not a failed turn."""

    def test_a_refused_lease_falls_back_and_says_why(self) -> None:
        ledger = RoomLedger(free_mib=40.0, demote_ok=False, demote_status=503,
                            why="the host floor is already spent")
        self.addCleanup(ledger.stop)
        session = on_a_card(self, llm_base_url=ledger.base)
        reads = CardReads(40.0, 40.0)
        with mock.patch.object(J.torch.cuda, "is_available", return_value=True), \
                mock.patch.object(J.torch.cuda, "mem_get_info", new=reads.mem_get_info):
            row = session._bg_open_card(plan_row={"optimizer": "adamw"})
        self.assertEqual(BG_DEVICE_CPU, row["device"], msg=json.dumps(row))
        self.assertIn("the host floor is already spent", str(row["device_fallback_reason"]))
        self.assertTrue(bool(row["l2_demote_requested"]))
        self.assertEqual(0, int(row["l2_banks_demoted"]))
        self.assertEqual(503, int(session._bg_card["demote_status"]))
        session._bg_close_card()
        self.assertEqual([], ledger.promote_calls,
                         msg="a lease that was refused owes nothing back")
        self.assertFalse(bool(session.bg_evolve_status()["l2_promoted_after"]))

    def test_nobody_to_ask_is_a_host_pass_with_no_request_at_all(self) -> None:
        with mock.patch.dict(os.environ, {J.LLM_BASE_URL_ENV: ""}):
            session = on_a_card(self, llm_base_url="")
            reads = CardReads(40.0)
            with mock.patch.object(J.torch.cuda, "is_available", return_value=True), \
                    mock.patch.object(J.torch.cuda, "mem_get_info", new=reads.mem_get_info):
                row = session._bg_open_card(plan_row={"optimizer": "adamw"})
        self.assertEqual(BG_DEVICE_CPU, row["device"])
        self.assertIn("no llm endpoint", str(row["device_fallback_reason"]))
        self.assertFalse(bool(row["l2_demote_requested"]))


# --------------------------------------------------------------------------- #
# 4. the card says no halfway through a chunk
# --------------------------------------------------------------------------- #
class OutOfMemoryRescueTest(BackgroundTestCase):
    """One allocator refusal costs a step off the card, never the turn."""

    def setUp(self) -> None:
        self.ledger = RoomLedger(free_mib=40.0, banks_moved=2)
        self.addCleanup(self.ledger.stop)

    def learner(self) -> JitSynthesisSession:
        session = JitSynthesisSession(
            bg_config(
                self.state_dir(),
                **UNGRADUATED,
                bg_evolve_max_steps=3 * BG_CHUNK_STEPS,
                llm_base_url=self.ledger.base,
            ),
            unet_loader=tiny_unet_loader,
        )
        self.draw_one(session)
        return session

    @staticmethod
    def pretend_the_card_is_mounted(target_free_mib: float = 640.0) -> Any:
        def open_card(self_: JitSynthesisSession, **kwargs: Any) -> Dict[str, Any]:
            card = J._blank_card()
            card.update({
                "device": BG_DEVICE_CUDA,
                "mounted": True,
                "borrowed": True,
                "target_free_mib": float(target_free_mib),
                "estimated_vram_mib": 128.0,
                "gpu_free_before_mib": 40.0,
                "demote_requested": True,
                "banks_demoted": 2,
            })
            self_._bg_card = card
            return J._card_telemetry(card)

        return open_card

    def wrap_train(self, session: JitSynthesisSession, first_error: BaseException) -> Dict[str, int]:
        real = session._train
        counter = {"calls": 0}

        def flaky(*args: Any, **kwargs: Any) -> Any:
            counter["calls"] += 1
            if counter["calls"] == 1:
                raise first_error
            return real(*args, **kwargs)

        session._train = flaky  # type: ignore[method-assign]
        return counter

    def test_the_card_refusing_a_step_lets_the_walk_finish_at_home(self) -> None:
        session = self.learner()
        counter = self.wrap_train(
            session,
            torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 MiB"),
        )
        with mock.patch.object(JitSynthesisSession, "_bg_open_card",
                               new=self.pretend_the_card_is_mounted()):
            status = session.start_background_evolve(threaded=False)
        wanted = (3 * BG_CHUNK_STEPS) // BG_CHUNK_STEPS + 1
        self.assertEqual(wanted, counter["calls"], msg="the chunk was not retried exactly once")
        self.assertNotEqual("error", status["state"], msg=json.dumps(status))
        self.assertEqual(3 * BG_CHUNK_STEPS, int(status["steps"]))
        self.assertEqual(BG_DEVICE_CPU, session._bg_row["device"])
        self.assertIn("refused a step", str(session._bg_row["device_fallback_reason"]))
        self.assertIn("CUDA out of memory", str(session._bg_card["oom_error"]))
        self.assertEqual(1, len(self.ledger.promote_calls),
                         msg="the rescue and the finally both release: only one may promote")
        back = self.ledger.promote_calls[0]
        self.assertFalse(bool(back["all"]))
        self.assertEqual(640, int(back["restore_mib"]))
        self.assertEqual(0, self.ledger.banks_demoted)
        self.assertFalse(bool(session._bg_card["mounted"]))
        self.assertEqual(BG_DEVICE_CPU, status["device"])
        self.assertTrue(any("taught on cpu" in str(line) for line in session.notes))

        # the trained weights must be the ones on SSD, and back where the next
        # turn will read them from: the host, finite, and not all zeroes
        payload = session.bank.tensor_payload()
        self.assertTrue(len(payload) > 0)
        path = str(session.pool.weights_path(session.fork_id))
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name, tensor in payload.items():
                self.assertTrue(str(tensor.device) == "cpu")
                stored = handle.get_tensor(name)
                self.assertTrue(bool(torch.isfinite(tensor).all()), msg=name)
                self.assertEqual(str(stored.dtype), str(tensor.detach().dtype), msg=name)
                self.assertTrue(torch.allclose(stored.detach(), tensor.detach()), msg=name)
        self.assertTrue(any(float(t.abs().sum()) > 0.0 for t in payload.values()),
                        msg="a rescue that trained nothing trained nothing")

    def test_an_ordinary_step_failure_is_not_mistaken_for_the_card(self) -> None:
        session = self.learner()
        counter = self.wrap_train(session, RuntimeError("the router term blew up"))
        with mock.patch.object(JitSynthesisSession, "_bg_open_card",
                               new=self.pretend_the_card_is_mounted()):
            status = session.start_background_evolve(threaded=False)
        self.assertEqual(1, counter["calls"], msg="a blown step is not retried")
        self.assertEqual("error", status["state"], msg=json.dumps(status))
        self.assertIn("RuntimeError", str(status["reason"]))
        self.assertEqual("", str(session._bg_card["oom_error"]))
        self.assertEqual(1, len(self.ledger.promote_calls),
                         msg="a dead pass still owes the tier its banks")


# --------------------------------------------------------------------------- #
# 5. fewer clones per step, every clone per lap
# --------------------------------------------------------------------------- #
class SlotWindowTest(BackgroundTestCase):
    """Eight slots at 112 steps is 896 graded combos for one fork surface."""

    def learner(self) -> JitSynthesisSession:
        session = JitSynthesisSession(
            bg_config(self.state_dir(), cold_experts=SLOTS6),
            unet_loader=tiny_unet_loader,
        )
        session.start_pre_evolve(
            tap(16),
            "a red fox at dusk",
            bootstrap_prompts=["snow on a tin roof", "a lighthouse in the rain"],
        )
        session.finish_evolve(tap(1, seed=9), "a red fox at dusk", "blurry, low detail")
        return session

    def test_the_window_rotates_over_every_clone_and_keeps_the_primary(self) -> None:
        self.assertEqual(6, len(SLOTS6))
        session = self.learner()
        self.assertEqual(6, len(session.train_slots))
        seen: List[int] = []
        for step in range(12):
            window = session._slot_window("background", step)
            self.assertEqual(DEFAULT_BG_SLOT_WINDOW, len(window), msg=str(step))
            self.assertEqual(len(set(window)), len(window), msg="a window with a repeat")
            self.assertIn(int(session.primary), window,
                          msg="the graded surface stepped out of its own window")
            self.assertTrue(set(window).issubset(set(session.train_slots)))
            seen.extend(window)
        self.assertEqual(set(session.train_slots), set(seen),
                         msg="a lap of six steps left a clone untouched")
        self.assertEqual(6, len(session._slot_window("stage_a1", 0)),
                         msg="the think stage still distills every clone every step")
        self.assertEqual(6, len(session._slot_window("stage_a2", 3)))

    def test_a_step_costs_its_window_not_the_whole_fork(self) -> None:
        gen = torch.Generator().manual_seed(5)
        pair = ScenePair(
            tap=tap(110),
            cond=torch.randn(1, 77, 24, generator=gen),
            pooled=torch.randn(1, 1280, generator=gen),
            source="fixture",
        )
        for window, expected in ((4, 16 * 4), (6, 16 * 6)):
            session = self.learner()
            original = session.bank.condition
            calls = {"n": 0}

            def counted(*args: Any, **kwargs: Any) -> Any:
                calls["n"] += 1
                return original(*args, **kwargs)

            session.bank.condition = counted  # type: ignore[assignment]
            with mock.patch.object(J, "DEFAULT_BG_SLOT_WINDOW", window):
                rows = session._train(16, [pair], stage="background")
            self.assertEqual(16, len(rows))
            self.assertEqual(expected, calls["n"], msg=f"window={window}")
            self.assertEqual(6, int(rows[0]["n_slots"]),
                             msg="the report still says how many clones this fork owns")


# --------------------------------------------------------------------------- #
# 6. the cheaper walk still reaches both bars
# --------------------------------------------------------------------------- #
def wide_bridge(tmp: Path, **kw: Any) -> JitSynthesisSession:
    """The card's geometry with six clones instead of one."""
    cfg = session_config(
        tmp,
        anchor_dim=2560,
        prompt_dim=2048,
        pooled_dim=1280,
        n_latents=64,
        latent_dim=256,
        heads=4,
        cold_experts=EXPERTS6,
        lr=1.0e-2,
        evolve_strategy=J.STRATEGY_BACKGROUND,
        bg_evolve_max_steps=200,
        bg_evolve_budget_s=0.0,
        bg_evolve_target_cos=TARGET_COS,
        bg_evolve_target_pooled=TARGET_POOLED,
        **kw,
    )
    torch.manual_seed(BRIDGE_SEED)
    return JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)


class BothBarsAfterTheWindowTest(BackgroundTestCase):
    """Six clones, two thirds of the terms per step, and both cosines still clear."""

    def test_a_six_clone_bridge_graduates_on_the_host(self) -> None:
        session = plant(wide_bridge(self.state_dir()))
        self.assertEqual(6, len(session.train_slots))
        status, trace, bites = learn(session, wide_spectrum())
        self.assertTrue(bool(status["gated"]), msg=json.dumps(status))
        self.assertIsNotNone(status["eval_cos"])
        self.assertIsNotNone(status["eval_cos_pooled"])
        assert status["eval_cos"] is not None and status["eval_cos_pooled"] is not None
        self.assertGreaterEqual(float(status["eval_cos"]), TARGET_COS)
        self.assertGreaterEqual(float(status["eval_cos_pooled"]), TARGET_POOLED)
        # measured 128 steps on this exact draw, on the host in about 94 s; the
        # ceiling is slack, and it is the proof the rotating window did not cost
        # the convergence
        self.assertLessEqual(int(status["steps"]), 160, msg=json.dumps(trace[-4:]))
        self.assertLess(int(bites["clipped"]), 8, msg=json.dumps(bites))


if __name__ == "__main__":
    unittest.main()
