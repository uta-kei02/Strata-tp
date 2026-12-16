"""Ask the card for nine tenths of itself, and never ask twice for a lesson.

Commit 37 taught the learner to rent room from the tier, but it rented with a
number read off the weights alone.  On the real box that number was 2,190 MiB
while the pass actually held 2,950 -- the autograd workspace and the CUDA
context were never counted -- so nine banks moved, 26 MiB were still missing,
and the promote that followed was answered ``banks 38/44 active`` because the
engine was asked before the last CUDA reference had been dropped.  Four things
change here, all of them model-free:

* the sizing now prices a step the way the allocator spends one: weights, the
  steward's state, the forward/backward workspace the scene keeps alive, the
  non-Python CUDA context, and a tenth on top for fragmentation;
* the ask is no longer "what will I hold" but "may I hold it beside what is
  already held": the target is the estimate plus a band that is a fixed fraction
  of the device, so current use plus planned use never crosses nine tenths of
  the card, and the plan also answers the tier's question in the tier's own
  units -- how many banks must park, how many stay warm, how many land in host
  RAM and how many would simply be dropped;
* the room goes back only after the exception frames, the optimizer state, the
  bank and the cached rows have all let go, with ``gc`` and the allocator in
  between and one patient retry after that;
* a lesson stopped being a cost the turn pays in series: it is drafted and
  graded behind the draw, on its own thread, and the learner adopts that draft
  instead of asking the vessel the same question twice.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tools", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import l1_l3_tier_sim as SIM
from test_commit29_llm_patience_and_compact_lessons import pinned_env
from test_commit31_clock_after_the_lesson_and_a_key_by_shape import NO_HOLD
from test_commit37_the_card_it_asks_for import CardReads, on_a_card
from test_jit_background_evolve import BackgroundTestCase, UNGRADUATED, bg_config
from test_jit_synthesis_session import config as session_config, tiny_unet_loader
from test_warm_fork_and_distill_synth import GOOD_RECIPE, neutral_env
from xmoe_rw import distill_synth as DS
from xmoe_rw import jit_synthesis as J
from xmoe_rw import reading_guide as G

#: the box as the 8002 smoke read it: a card nearly full of the vessel
CARD_TOTAL_MIB = 11776.0
CARD_FREE_MIB = 1647.0
BANK_MIB = 128.0
BANKS = 44
#: the walk Commit 37 actually parked, before the cap existed
BANKS_OLD = 9
HOST_RAM_MIB = 14052.0
#: the footprint a self-described lesson sizes to once the workspace is priced
SIZED_MIB = 2980.0

BASE_ROOM: Dict[str, Any] = {
    "total_mib": CARD_TOTAL_MIB,
    "free_mib": CARD_FREE_MIB,
    "bank_mib": BANK_MIB,
    "banks_active": BANKS,
    "banks_total": BANKS,
    "ram_available_mib": HOST_RAM_MIB,
}

#: a lesson that describes itself: two trained hosts, one wide anchor, a token
#: scene and a pooled row
LESSON_PAGE: Dict[str, Any] = {
    "self_expert": {
        "anchor_dim": 2560,
        "trainable": {
            "groups": {
                "attn": {"params": {"q": "65147925", "v": "65147925"}, "slots": 1},
            },
        },
        "h_pre": {"shape": [1, 102, 2560]},
        "h_post": {"shape": [1, 102, 2560]},
    },
    "target_model": {"cond": {"shape": [1, 77, 2048]}, "pooled": {"shape": [1, 1280]}},
}


def room(**over: Any) -> Dict[str, Any]:
    """The plan for a near-full card, with named fields replaced."""
    return J.plan_bg_room_mib(SIZED_MIB, **{**BASE_ROOM, **over})


def a_lesson(rate_row: Dict[str, Any]) -> DS.RecipeHandle:
    """A graded-looking lesson carrying only the hooks the walk reads."""
    return DS.RecipeHandle(
        {
            "plan_partial_opt": lambda snapshot: dict(rate_row),
            "init_bridge_from_pair": lambda bank, slots, tap_, cond, pooled, snapshot: {},
            "diagnose_progress": lambda history, snapshot: {
                "status": "stalled", "action": "", "reason": "scripted",
            },
        },
        {"used": True, "source": "handed in", "fingerprint": "c38-scripted"},
    )


# --------------------------------------------------------------------------- #
# 1. nine tenths of the device, in the tier's own units
# --------------------------------------------------------------------------- #
class NineTenthsOfTheCardTest(unittest.TestCase):
    """The ask is what fits beside what is already held, never a hunch."""

    def test_the_cap_is_a_fraction_of_the_device_not_a_number_from_a_model(self) -> None:
        self.assertEqual(0.90, float(J.BG_ROOM_CAP_RATIO))
        self.assertEqual(3200.0, float(J.BG_STRAND_CAP_DEFAULT_MIB))
        self.assertEqual(2048.0, float(J.BG_RAM_FLOOR_DEFAULT_MIB))

    def test_a_short_card_asks_for_the_estimate_plus_a_band_of_the_total(self) -> None:
        row = room()
        self.assertEqual("cap", row["basis"])
        # the margin is ten percent of *this* card: 1,177.6 MiB on 11,776
        self.assertEqual(1177.6, float(row["safety_margin_mib"]))
        self.assertEqual(4157.6, float(row["target_free_mib"]))
        self.assertEqual(10129.0, float(row["used_mib"]))
        self.assertEqual(2510.6, float(row["shortfall_mib"]))
        self.assertTrue(bool(row["needs_room"]))
        self.assertEqual("ask", row["decision"])
        self.assertEqual("20 cold bank(s) cover the 2510.6 MiB gap", row["reason"])
        self.assertEqual(SIZED_MIB, float(row["estimated_vram_mib"]))

    def test_the_banks_it_asks_for_close_the_gap_and_stay_inside_the_cap(self) -> None:
        row = room()
        counts = (int(row["k_demote"]), int(row["k_retain"]),
                  int(row["k_park"]), int(row["k_clean"]))
        self.assertEqual((20, 24, 20, 0), counts)
        self.assertEqual(BANKS, counts[0] + counts[1])
        self.assertEqual(counts[0], counts[2] + counts[3])
        self.assertGreaterEqual(counts[0] * BANK_MIB, float(row["shortfall_mib"]))
        # the whole point of the cap: what the card holds afterwards, plus what
        # this pass plans to hold, still fits inside nine tenths of the device
        held_after = float(row["used_mib"]) - counts[0] * BANK_MIB
        self.assertLessEqual(held_after + SIZED_MIB, J.BG_ROOM_CAP_RATIO * CARD_TOTAL_MIB)
        self.assertGreater(float(row["used_mib"]) + SIZED_MIB,
                           J.BG_ROOM_CAP_RATIO * CARD_TOTAL_MIB,
                           msg="without the lease the cap would have been crossed")
        self.assertEqual(11492.0, float(row["ram_after_mib"]))
        self.assertEqual(3200.0, float(row["strand_cap_mib"]))
        self.assertEqual(2048.0, float(row["ram_floor_mib"]))

    def test_a_roomy_card_is_taken_as_it_is_and_no_bank_is_troubled(self) -> None:
        row = room(free_mib=6000.0)
        self.assertFalse(bool(row["needs_room"]))
        self.assertEqual("run", row["decision"])
        self.assertEqual("", row["reason"])
        self.assertEqual(0, int(row["k_demote"]))
        self.assertEqual(BANKS, int(row["k_retain"]))
        self.assertEqual(0.0, float(row["shortfall_mib"]))
        self.assertEqual(5776.0, float(row["used_mib"]))

    def test_a_toll_the_vessel_cannot_pay_is_refused_not_squeezed(self) -> None:
        row = room(strand_cap_mib=1000.0)
        self.assertEqual("refuse", row["decision"])
        self.assertEqual(20, int(row["k_demote"]))
        self.assertEqual(1000.0, float(row["strand_cap_mib"]))
        self.assertEqual(
            "parking 20 bank(s) costs 2560.0 MiB of the tier at once, past the "
            "1000.0 MiB of decode headroom this lesson is worth",
            row["reason"],
        )

    def test_banks_with_nowhere_to_land_are_dropped_not_lent(self) -> None:
        row = room(ram_available_mib=2200.0)
        self.assertEqual(1, int(row["k_park"]))
        self.assertEqual(19, int(row["k_clean"]))
        self.assertEqual(20, int(row["k_demote"]))
        self.assertEqual(2072.0, float(row["ram_after_mib"]))
        self.assertEqual("refuse", row["decision"])
        self.assertEqual(
            "19 bank(s) have nowhere to land in host RAM, so they would be dropped "
            "rather than lent (2200.0 MiB available, 2048.0 MiB must stay standing)",
            row["reason"],
        )

    def test_a_tier_already_parked_cannot_be_asked_twice(self) -> None:
        row = room(banks_active=0)
        self.assertEqual((0, 0, 0, 0), (row["k_demote"], row["k_retain"],
                                        row["k_park"], row["k_clean"]))
        self.assertEqual("refuse", row["decision"])
        self.assertEqual("every bank is already parked and the card is still short",
                         row["reason"])

    def test_a_driver_that_will_not_give_totals_falls_back_to_the_sizing(self) -> None:
        row = J.plan_bg_room_mib(SIZED_MIB, free_mib=CARD_FREE_MIB,
                                 fallback_target_mib=2702.52)
        self.assertEqual("sizing", row["basis"])
        self.assertEqual(0.0, float(row["safety_margin_mib"]))
        self.assertEqual(2702.52, float(row["target_free_mib"]))
        self.assertEqual(1055.52, float(row["shortfall_mib"]))
        self.assertTrue(bool(row["needs_room"]))
        self.assertEqual("ask", row["decision"])
        # nothing is invented when the driver will not say: unknown, never zero
        for name in ("k_demote", "k_retain", "k_park", "k_clean", "ram_after_mib",
                     "total_mib", "used_mib"):
            self.assertIsNone(row[name], msg=name)

    def test_an_operator_may_move_the_guards_and_the_argument_wins(self) -> None:
        with pinned_env(**{J.BG_STRAND_CAP_MIB_ENV: "512"}):
            tight = room()
            self.assertEqual(512.0, float(tight["strand_cap_mib"]))
            self.assertEqual("refuse", tight["decision"])
            over = room(strand_cap_mib=9000.0)
            self.assertEqual(9000.0, float(over["strand_cap_mib"]))
            self.assertEqual("ask", over["decision"])
        with pinned_env(**{J.BG_RAM_FLOOR_MIB_ENV: "3072"}):
            self.assertEqual(3072.0, float(room()["ram_floor_mib"]))

    def test_the_plan_answers_in_bank_units_never_in_a_checkpoint_name(self) -> None:
        row = room()
        self.assertEqual(25, len(row))
        joined = " ".join(str(item) for item in row.values())
        for banned in ("sdxl", "SDXL", "0.00085", "0.012", "0.99915", "0.00466"):
            self.assertNotIn(banned, joined, msg=banned)

    def test_a_step_is_priced_with_the_workspace_and_context_it_really_needs(self) -> None:
        sized = DS.estimate_vram_mib({"optimizer": "adamw"}, snapshot=LESSON_PAGE)
        self.assertEqual("snapshot", sized["basis"])
        self.assertEqual(4.0, float(sized["state_multiplier"]))
        self.assertEqual(130295850, int(sized["trainable_elements"]))
        # the two bands Commit 37 left out of the ledger
        self.assertEqual(320.0, float(sized["cuda_context_mib"]))
        self.assertGreaterEqual(float(sized["activations_mib"]), 300.0)
        self.assertAlmostEqual(
            0.10 * (float(sized["weights_mib"]) + float(sized["optimizer_state_mib"])
                    + float(sized["activations_mib"]) + float(sized["cuda_context_mib"])),
            float(sized["fragmentation_mib"]), places=3,
        )
        self.assertAlmostEqual(
            float(sized["estimated_vram_mib"]) + float(sized["headroom_mib"]),
            float(sized["target_free_mib"]), places=3,
        )
        # the real box peaked near 2,950 MiB: an estimate below that is a lie
        self.assertGreaterEqual(float(sized["estimated_vram_mib"]), 2950.0)
        self.assertGreaterEqual(float(sized["target_free_mib"]), 3200.0)

    def test_a_lighter_steward_asks_for_less_of_the_same_card(self) -> None:
        heavy = DS.estimate_vram_mib({"optimizer": "adamw"}, snapshot=LESSON_PAGE)
        light = DS.estimate_vram_mib({"optimizer": "sgd"}, snapshot=LESSON_PAGE)
        middle = DS.estimate_vram_mib({"optimizer": "sgd_momentum"}, snapshot=LESSON_PAGE)
        self.assertLess(float(light["estimated_vram_mib"]), float(middle["estimated_vram_mib"]))
        self.assertLess(float(middle["estimated_vram_mib"]), float(heavy["estimated_vram_mib"]))
        self.assertEqual(2.0, float(light["state_multiplier"]))
        self.assertEqual(3.0, float(middle["state_multiplier"]))
        # every one of them still clears the measured peak; the cap does the rest
        self.assertGreaterEqual(float(light["target_free_mib"]), 2950.0)


# --------------------------------------------------------------------------- #
# 2. the room goes back only once the card is genuinely empty
# --------------------------------------------------------------------------- #
class StateSheet(dict):
    """An optimizer's state dict that says so when it is emptied."""

    def __init__(self, order: List[str], *args: Any) -> None:
        super().__init__(*args)
        self._order = order

    def clear(self) -> None:
        self._order.append("optimizer_state")
        dict.clear(self)


class RoomHandedBackInOrderTest(BackgroundTestCase):
    """The promote must be the last thing said, not the first thing hoped."""

    def setUp(self) -> None:
        self.order: List[str] = []

    def marks(self, name: str) -> Any:
        def spy(*args: Any, **kw: Any) -> None:
            self.order.append(name)

        return spy

    def a_pass_holding_the_card(self, *, base: str = "http://127.0.0.1:9") -> Any:
        session = on_a_card(self, llm_base_url=base)
        card = J._blank_card()
        card.update({
            "device": J.BG_DEVICE_CUDA,
            "mounted": True,
            "borrowed": True,
            "target_free_mib": 4157.6,
            "estimated_vram_mib": 3312.102,
        })
        session._bg_card = card
        session._bg_optimizer = SimpleNamespace(state=StateSheet(self.order, {"step": 3}))
        session._bg_give_card_back = lambda: self.order.append("bank_written_home")
        return session

    def release_everything(self, promote: Any, sleeper: Optional[Any] = None) -> Any:
        """Patch the driver away for one short, unnested block."""
        patches = [
            mock.patch.object(J.gc, "collect", self.marks("gc_collect")),
            mock.patch.object(J.torch.cuda, "is_available", lambda: True),
            mock.patch.object(J.torch.cuda, "is_initialized", lambda: True),
            mock.patch.object(J.torch.cuda, "synchronize", self.marks("synchronize")),
            mock.patch.object(J.torch.cuda, "empty_cache", self.marks("empty_cache")),
            mock.patch.object(J.torch.cuda, "mem_get_info", CardReads(3000.0).mem_get_info),
            mock.patch.object(J.llm_client, "l2_promote", promote),
        ]
        if sleeper is not None:
            patches.append(mock.patch.object(J.time, "sleep", sleeper))
        return patches

    @staticmethod
    def enter(patches: List[Any]) -> Any:
        stack = ExitStack()
        for item in patches:
            stack.enter_context(item)
        return stack

    def test_the_promote_waits_for_every_release_before_it_speaks(self) -> None:
        session = self.a_pass_holding_the_card()
        seen: List[Tuple[str, Dict[str, Any]]] = []

        def promote(base: str, **kw: Any) -> Dict[str, Any]:
            self.order.append("promote")
            seen.append((base, dict(kw)))
            return {"ok": True, "body": {"ok": True}}

        patches = self.release_everything(promote)
        with self.enter(patches):
            session._bg_give_room_back()
        for name in ("optimizer_state", "bank_written_home", "gc_collect", "synchronize",
                     "empty_cache", "promote"):
            self.assertIn(name, self.order, msg=str(self.order))
        at = {name: self.order.index(name) for name in set(self.order)}
        self.assertLess(at["optimizer_state"], at["bank_written_home"])
        self.assertLess(at["bank_written_home"], at["gc_collect"])
        self.assertLess(at["gc_collect"], at["synchronize"])
        self.assertLess(at["synchronize"], at["empty_cache"])
        self.assertLess(at["empty_cache"], at["promote"])
        self.assertEqual(1, len(seen), msg="a double promote strands the tier")
        base, kw = seen[0]
        self.assertEqual("http://127.0.0.1:9", base)
        self.assertIs(False, kw["all"])
        self.assertEqual(4157.6, float(kw["restore_mib"]))
        card = session._bg_card
        self.assertIs(True, card["promoted_after"])
        self.assertEqual(1, int(card["promote_attempts"]))
        self.assertEqual("", str(card["promote_error"]))

    def test_an_allocator_refusal_drops_its_own_frames_before_the_ask(self) -> None:
        session = self.a_pass_holding_the_card()
        held: List[Any] = []
        box: Dict[str, Any] = {}

        def promote(base: str, **kw: Any) -> Dict[str, Any]:
            self.order.append("promote")
            held.append(getattr(box["exc"], "__traceback__", "gone"))
            return {"ok": True, "body": {"ok": True}}

        patches = self.release_everything(promote)
        exc = RuntimeError("CUDA out of memory. Tried to allocate 26.00 MiB")
        box["exc"] = exc
        with self.enter(patches):
            try:
                raise exc
            except RuntimeError as caught:
                self.assertTrue(bool(session._is_cuda_memory_error(caught)))
                self.assertIsNotNone(caught.__traceback__)
                rescued = bool(session._bg_oom_rescue(caught))
        self.assertTrue(rescued)
        self.assertEqual([None], held,
                         msg="the ask went out while the frames still held the card")
        card = session._bg_card
        self.assertEqual(J.BG_DEVICE_CPU, str(card["device"]))
        self.assertEqual(3000.0, float(card["gpu_free_after_mib"]))
        self.assertIn("RuntimeError", str(card["oom_error"]))
        self.assertIn("the card refused a step", str(card["fallback_reason"]))
        self.assertLess(self.order.index("optimizer_state"), self.order.index("promote"))
        self.assertEqual(1, self.order.count("promote"))

    def test_a_refused_return_waits_a_beat_and_asks_only_once_more(self) -> None:
        session = self.a_pass_holding_the_card()
        why = "banks 38/44 active, 220 MiB free"
        calls: List[int] = []

        def stubborn(base: str, **kw: Any) -> Dict[str, Any]:
            calls.append(1)
            return {"ok": False, "body": {"ok": False, "why": why}}

        slept: List[float] = []

        def sleeper(seconds: float) -> None:
            slept.append(float(seconds))

        patches = self.release_everything(stubborn, sleeper=sleeper)
        with self.enter(patches):
            session._bg_give_room_back()
        self.assertEqual(2, len(calls))
        self.assertEqual([float(J.BG_PROMOTE_RETRY_WAIT_S)], slept)
        card = session._bg_card
        self.assertEqual(2, int(card["promote_attempts"]))
        self.assertIs(False, card["promoted_after"])
        self.assertEqual(why, str(card["promote_error"]))


# --------------------------------------------------------------------------- #
# 3. a ramp sized for a thousand steps must not stall a walk of a few dozen
# --------------------------------------------------------------------------- #
class RampClampAndPatienceTest(BackgroundTestCase):
    """A lesson's own warmup is capped by the walk it was handed."""

    #: the page the box reported: a ramp sized for a far longer run
    SCRIPTED_PLAN = {"learning_rate": 2.0e-3, "schedule": "warmup_cosine", "warmup_steps": 80}

    @staticmethod
    def frozen() -> Dict[str, Any]:
        return {"loss": 1.0, "cos_cond": 0.44, "cos_pooled": 0.44, "quality": 0.44}

    def walk(self, **over: Any) -> Tuple[Dict[str, Any], List[Tuple[int, bool]], Dict[str, Any]]:
        attempts: List[Tuple[int, bool]] = []
        handle = a_lesson(self.SCRIPTED_PLAN)

        def lesson(*, ignore_cache: bool = False, telemetry: Any = None) -> Any:
            attempts.append((int((session._bg_row or {}).get("steps", 0)), bool(ignore_cache)))
            session._recipe_row = {"source": "cache", "used": True}
            return handle, {}

        cfg = bg_config(
            self.state_dir(),
            distill_mode="auto",
            bg_evolve_budget_s=600.0,
            **{**UNGRADUATED, **over},
        )
        session = J.JitSynthesisSession(cfg, unet_loader=tiny_unet_loader)
        with mock.patch.object(session, "_start_recipe_presynth", lambda: None):
            self.draw_one(session)
        with neutral_env(**{J.DISTILL_MODE_ENV: "auto", J.ADAPTER_MODE_ENV: "off",
                            J.FORK_POLICY_ENV: "warm_l2_l1"}), \
            mock.patch.object(session, "_wait_for_l2_active", return_value=dict(NO_HOLD)), \
            mock.patch.object(session, "_bg_probe", side_effect=self.frozen), \
            mock.patch.object(session, "resolve_recipe_pair", side_effect=lesson):
            status = session.start_background_evolve(threaded=False)
        return dict(status), attempts, dict(session.report()["distill_recipe"])

    def test_a_ramp_written_for_a_thousand_steps_is_capped_at_sixteen(self) -> None:
        self.assertEqual(16, int(J._bg_warmup_span("warmup_cosine", 80, 4096)))
        self.assertEqual(0, int(J._bg_warmup_span("constant", 80, 4096)))
        self.assertEqual(3, int(J._bg_warmup_span("warmup_cosine", 80, 24)))
        self.assertEqual(0, int(J._bg_warmup_span(None, 80, 4096)))
        self.assertEqual(16, int(J.BG_WARMUP_MAX_STEPS))
        self.assertEqual(32, int(J.BG_REVISION_MIN_STEPS))

    def test_a_walk_inside_its_ramp_is_never_blamed_for_being_slow(self) -> None:
        curve = J._bg_lr_shape(1.0e-2, "warmup_cosine", 80, 4096)
        at_step_24 = float(curve(24))
        # uncapped, step 24 of an 80-step ramp runs at a third of the named rate
        self.assertLess(1.0e-2 * 25.0 / 80.0, at_step_24)
        self.assertGreater(at_step_24, 0.9 * 1.0e-2)

    def test_a_short_walk_that_used_its_steps_owes_no_rewrite(self) -> None:
        status, attempts, _row = self.walk(bg_evolve_max_steps=24)
        self.assertEqual("max_steps", str(status.get("state")), msg=str(status))
        self.assertEqual(24, int(status["steps"]), msg=str(status))
        self.assertEqual([(0, False)], attempts,
                         msg="a walk still inside its ramp owes the vessel no rewrite")

    def test_trouble_is_only_reported_once_the_walk_reached_its_rate(self) -> None:
        status, attempts, row = self.walk(bg_evolve_max_steps=4096)
        self.assertEqual("stalled", str(status.get("state")), msg=str(status))
        self.assertEqual(40, int(status["steps"]), msg=str(status))
        # the ask lands on the first chunk past both the capped ramp and the
        # floor -- never on the step 24 the box lost two hundred seconds to
        self.assertEqual([(0, False), (32, True)], attempts, msg=str(attempts))
        revision = dict(row.get("revision") or {})
        self.assertEqual("stalled", str(revision.get("trigger")), msg=str(row))
        self.assertIs(False, bool(revision.get("rewritten")),
                      msg="the one rewrite was spent, on a lesson it could not beat")


# --------------------------------------------------------------------------- #
# 4. the lesson is written while the picture is still drying
# --------------------------------------------------------------------------- #
class LessonWrittenBehindTheDrawTest(BackgroundTestCase):
    """Stage B draws while the vessel drafts; the learner pays for one of them."""

    def test_the_draft_behind_the_draw_is_adopted_instead_of_asked_again(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="xmoe-c38-presynth-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        cfg = session_config(
            tmp,
            evolve_strategy="background_after_clip",
            bg_evolve_max_steps=int(J.BG_CHUNK_STEPS),
            bg_evolve_budget_s=120.0,
            distill_mode="auto",
            **UNGRADUATED,
        )
        calls = {"n": 0}
        gate = threading.Event()
        self.addCleanup(gate.set)

        def vessel(messages: Any) -> str:
            calls["n"] += 1
            self.assertTrue(gate.wait(120.0), msg="the drafted lesson never got its answer")
            return GOOD_RECIPE

        session = J.JitSynthesisSession(cfg, unet_loader=tiny_unet_loader, distill_llm_fn=vessel)
        self.draw_one(session)

        deadline = time.perf_counter() + 30.0
        while calls["n"] < 1 and time.perf_counter() < deadline:
            time.sleep(0.05)
        self.assertGreaterEqual(calls["n"], 1, msg="no lesson was drafted behind the draw")
        box = session._recipe_pre
        self.assertIsNotNone(box, msg="the draft should still be in flight")
        self.assertTrue(bool(box["thread"].is_alive()),
                        msg="the drafting thread must not have finished inside the draw")
        self.assertEqual(J.STAGE_RENDERED, str(session.report()["state"]))

        gate.set()
        status = session.start_background_evolve(threaded=False)
        self.assertEqual(1, calls["n"],
                         msg="the learner re-asked what the vessel had already answered")
        self.assertNotEqual("error", str(status.get("state")), msg=str(status))
        self.assertGreaterEqual(int(status["steps"]), 1, msg=str(status))
        row = dict(session.report()["distill_recipe"])
        self.assertIs(True, bool(row.get("solved_behind_the_draw")), msg=str(row))
        self.assertIsNone(session._recipe_pre, msg="an adopted draft leaves nothing flying")
        notes = [str(item) for item in session.report()["notes"]]
        self.assertTrue(any("already drafted and graded behind the draw" in line
                            for line in notes), msg=str(notes))


# --------------------------------------------------------------------------- #
# 5. the ladder simulation, kept honest by a test
# --------------------------------------------------------------------------- #
class LadderSimulationRegressionTest(unittest.TestCase):
    """The policy the ladder was chosen on is re-run here, not only in a report."""

    result: Dict[str, Any] = {}

    @classmethod
    def setUpClass(cls) -> None:
        trace = ROOT.parent / "out" / "_work" / "l2_sim" / "trace_bench.bin"
        cls.result = SIM.evaluate(str(trace), gpu_speedup=10.0)

    def rows(self, policy: str) -> List[Dict[str, Any]]:
        return [row for row in self.result["rows"] if str(row["policy"]) == policy]

    def key(self, row: Dict[str, Any]) -> str:
        return "%s|%s" % (row["scale"], row["pricing_leg"])

    def test_the_candidate_clears_every_safety_invariant_on_all_six_points(self) -> None:
        points = self.rows("candidate")
        self.assertEqual(6, len(points), msg="three scales, two priceings")
        for row in points:
            self.assertLessEqual(float(row["peak_used_pct"]), 90.0, msg=str(row))
            self.assertEqual(0, int(row["oom_count"]), msg=str(row))
            self.assertGreaterEqual(float(row["promote_recovery_pct"]), 100.0, msg=str(row))
            self.assertEqual(0, int(row["banks_stranded"]), msg=str(row))

    def test_the_wall_clock_win_survives_the_whole_sensitivity_sweep(self) -> None:
        before = {self.key(row): float(row["wall_s"]) for row in self.rows("baseline")}
        self.assertEqual(6, len(before))
        for row in self.rows("candidate"):
            name = self.key(row)
            gain = 1.0 - (float(row["wall_s"]) / before[name])
            self.assertGreaterEqual(gain, 0.25, msg=f"{name}: {gain}")

    def test_the_old_walk_still_breaks_the_card_and_strands_the_tier(self) -> None:
        for row in self.rows("baseline"):
            self.assertEqual(1, int(row["oom_count"]), msg=str(row))
            self.assertLess(float(row["promote_recovery_pct"]), 100.0, msg=str(row))
            self.assertGreater(float(row["peak_used_pct"]), 90.0, msg=str(row))
            self.assertGreater(int(row["banks_stranded"]), 0, msg=str(row))
            self.assertEqual(BANKS_OLD, int(row["k_demote"]), msg=str(row))

    def test_the_decode_tax_stays_inside_the_price_it_was_approved_for(self) -> None:
        gates = dict(self.result["gates"])
        worst = max(float(dict(gates[name])["decode_not_worse_ms"])
                    for name in sorted(gates) if name != "go")
        trace = dict(self.result["trace"])
        if not bool(trace.get("synthetic")):
            self.assertLessEqual(worst, 150.0, msg=f"decode tax {worst}")
            for row in self.rows("candidate"):
                self.assertLessEqual(int(row["k_demote"]), 25, msg=str(row))
                self.assertLessEqual(int(row["k_demote"]) * BANK_MIB,
                                     J.BG_STRAND_CAP_DEFAULT_MIB, msg=str(row))

    def test_the_strict_original_gate_is_reported_as_unmet_not_moved(self) -> None:
        gates = dict(self.result["gates"])
        self.assertFalse(bool(gates["go"]))
        for name in sorted(key for key in gates if key != "go"):
            self.assertFalse(bool(dict(gates[name])["decode_gate"]), msg=name)
            self.assertTrue(bool(dict(gates[name])["rank_stable"]), msg=name)
