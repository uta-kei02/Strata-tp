"""#L2W - a foreign core walks the spare card through two banks, not twenty-two (serve/l2_window.py).

The window is the caller the tier never had: it borrows FNX_IMG_WINDOW_BANKS banks (2), runs one slice of an
asset inside them, and hands those banks back before the next slice asks.  What the desk checks here is the three
promises the design hangs on (docs/step1_unified_128m_bank_design.md 2.4):

  * the peak is the window - a 2.8 GiB phase (xmoe_rw/src/xmoe_rw/jit_synthesis.py:128, 22.4 banks) borrows two
    banks twelve times over and never more than FNX_IMG_WINDOW_MAX (4) at one instant,
  * every way out hands the lease back - a slice that throws, a walk that runs out of room, a `with` block,
  * off (which is how every box starts) the picture draw asks the room it always asked, un-named, and does not
    even poll the tier.

    python -m unittest serve.test_l2_window -v
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import images as images_api  # noqa: E402
from serve import l2_window  # noqa: E402

MIB = 1024 * 1024
GIB = 1024 * MIB
# what one synthesis phase estimates today: 2.8 GiB = 22.4 banks of 128 MiB
PHASE_A_BYTES = int(2.8 * GIB)


class FakeDoor:
    """A desk tier: `banks` banks of 128 MiB, `free` MiB of them off the card, at most `lendable` ever lent.

    Every knock is recorded with its target and its name, so a test counts the banks a demote was asked to move
    instead of trusting a figure.  `answer` picks how loudly the card reports: "figures" is a real engine
    (free_before / free_after / banks_demoted), "words" is a tier that answers only ok, and "already" is a card
    that had the room before the poll said it did not - the three shapes _banks_open reads."""

    def __init__(self, banks=45, free_mib=0, lendable=45, answer="figures"):
        self.bank_mib = l2_window.BANK_MIB
        self.total = int(banks)
        self.free = int(free_mib)
        self.lendable = int(lendable)
        self.down = 0                     # banks out of this tier right now
        self.answer = answer
        self.knocks: list[tuple[int, str]] = []
        self.hands: list[tuple[int, str]] = []

    def free_mib(self) -> int:
        return self.free

    def ask_room(self, target_free_mib: int, tenant: str) -> dict:
        target = int(target_free_mib)
        before = self.free
        self.knocks.append((target, tenant))
        wanted = l2_window.ceil_div(max(0, target - before), self.bank_mib)
        gave = max(0, min(wanted, self.lendable - self.down))
        self.free += gave * self.bank_mib
        self.down += gave
        if self.answer == "words":
            return {"ok": True}
        if self.answer == "already":
            # the room was there before the demote was asked for: the engine answers idempotent, nothing moved
            return {"ok": True, "free_before_mib": before, "free_after_mib": max(target, before),
                    "banks_demoted": 0, "state": "unchanged"}
        return {"ok": True, "free_before_mib": before, "free_after_mib": self.free,
                "banks_demoted": gave, "state": "stepped"}

    def hand_back(self, mib: int, tenant: str) -> dict:
        banks = min(int(mib) // self.bank_mib, self.down)
        self.free -= banks * self.bank_mib
        self.down -= banks
        self.hands.append((int(mib), tenant))
        return {"ok": True, "free_after_mib": self.free, "banks_active": self.total - self.down}


class SlicePlan(unittest.TestCase):
    """plan_slices: the asset cut into window-sized pieces, every byte exactly once."""

    def test_every_size_and_window_covers_the_asset_exactly_once(self):
        sizes = [0, 1, 127 * MIB, 128 * MIB, 129 * MIB, 256 * MIB, PHASE_A_BYTES, 31 * GIB]
        for banks in (1, 2, 4, 8):
            room = banks * 128 * MIB
            for total in sizes:
                slices = l2_window.plan_slices(total, banks)
                self.assertEqual(sum(size for _, size in slices), total, f"banks={banks} total={total}")
                off = 0
                for start, size in slices:
                    self.assertEqual(start, off, f"banks={banks} total={total}")
                    self.assertGreater(size, 0, f"banks={banks} total={total}")
                    self.assertLessEqual(size, room, f"banks={banks} total={total}")
                    off += size
                self.assertEqual(off, total)

    def test_the_2_8_gib_walk_through_two_banks_is_twelve_steps(self):
        slices = l2_window.plan_slices(PHASE_A_BYTES, 2)
        self.assertEqual(len(slices), 12)
        self.assertEqual(slices[-1][0] + slices[-1][1], PHASE_A_BYTES)
        self.assertLess(slices[-1][1], 256 * MIB)          # the twelfth carries the remainder, not an empty bank

    def test_nothing_is_streamed_for_an_asset_or_a_window_of_no_bytes(self):
        self.assertEqual(l2_window.plan_slices(PHASE_A_BYTES, 0), [])
        self.assertEqual(l2_window.plan_slices(0, 2), [])


class Knobs(unittest.TestCase):
    """The three knobs: off by default, and the ceiling is a clamp rather than a suggestion."""

    def test_the_window_is_off_until_somebody_turns_it_on(self):
        for env in ({}, {"FNX_IMG_WINDOW": "0"}, {"FNX_IMG_WINDOW": ""}, {"FNX_IMG_WINDOW": "off"}):
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertFalse(l2_window.enabled())
        for word in ("1", "true", "YES", "on"):
            with mock.patch.dict(os.environ, {"FNX_IMG_WINDOW": word}, clear=True):
                self.assertTrue(l2_window.enabled())

    def test_the_default_window_is_two_banks_under_a_ceiling_of_four(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual((l2_window.window_banks(), l2_window.max_banks()), (2, 4))

    def test_a_wider_window_than_the_ceiling_is_clamped_not_guessed(self):
        with mock.patch.dict(os.environ, {"FNX_IMG_WINDOW_BANKS": "400"}, clear=True):
            self.assertEqual(l2_window.window_banks(), 4)          # clamped to the ceiling, not to 400
        with mock.patch.dict(os.environ, {"FNX_IMG_WINDOW_BANKS": "0"}, clear=True):
            self.assertEqual(l2_window.window_banks(), 1)          # a window of nothing is still one bank
        with mock.patch.dict(os.environ, {"FNX_IMG_WINDOW_BANKS": "nonsense"}, clear=True):
            self.assertEqual(l2_window.window_banks(), 2)          # a typo falls back to the default
        with mock.patch.dict(os.environ, {"FNX_IMG_WINDOW_MAX": "0"}, clear=True):
            self.assertEqual(l2_window.max_banks(), 1)
        with mock.patch.dict(os.environ, {"FNX_IMG_WINDOW_MAX": "1000"}, clear=True):
            self.assertEqual(l2_window.max_banks(), 64)            # the clamp, not the typo
        with mock.patch.dict(os.environ, {"FNX_IMG_WINDOW_MAX": "6"}, clear=True):
            self.assertEqual((l2_window.max_banks(), l2_window.window_banks()), (6, 2))


class Walking(unittest.TestCase):
    """The window itself: the peak, the hand-back on every way out, and a card that will not lend."""

    def test_a_2_8_gib_phase_peaks_at_the_window_and_walks_twelve_slices(self):
        door = FakeDoor()
        seen: list[int] = []
        window = l2_window.Window(door, l2_window.IMG_TENANT)

        def one_slice(offset, size, banks):
            seen.append(door.down)                          # what the tier is actually lending right now

        report = window.walk(PHASE_A_BYTES, one_slice)
        self.assertEqual(report["slices"], 12)
        self.assertEqual(report["bytes"], PHASE_A_BYTES)
        self.assertFalse(report["short"])
        self.assertEqual(report["peak_banks"], 2)
        self.assertEqual(report["peak_mib"], 256)
        # a slice asks for its own size and no more: eleven full windows, and the twelfth - 51 MiB left of the
        # 2.8 GiB - walks in on one bank
        self.assertEqual(seen, [2] * 11 + [1])
        self.assertLessEqual(report["peak_banks"], report["ceiling"])
        self.assertEqual(door.down, 0)                      # and the tier is whole when the walk is through
        self.assertEqual(len(door.knocks), 12)
        for target, _tenant in door.knocks:
            self.assertLessEqual(target, l2_window.max_banks() * l2_window.BANK_MIB)

    def test_a_request_wider_than_the_ceiling_narrows_instead_of_failing(self):
        door = FakeDoor()
        window = l2_window.Window(door, l2_window.CLIP_TENANT, banks=32)
        self.assertLessEqual(window.banks, window.ceiling)   # 32 banks of a 4-bank worker is a 4-bank worker
        report = window.walk(31 * GIB, lambda off, size, banks: None)
        self.assertLessEqual(report["peak_banks"], 4)
        self.assertEqual(report["bytes"], 31 * GIB)
        self.assertEqual(door.down, 0)

    def test_a_slice_that_throws_hands_its_banks_back_and_the_throw_travels_on(self):
        door = FakeDoor()
        window = l2_window.Window(door, l2_window.IMG_TENANT)

        def boom(offset, size, banks):
            raise RuntimeError("the UNet stopped mid-block")

        with self.assertRaises(RuntimeError):
            window.walk(PHASE_A_BYTES, boom)
        self.assertEqual(door.down, 0)                       # the lease came home on the way out of the slice
        self.assertEqual(window.down, 0)
        self.assertEqual(len(door.hands), 1)                 # and exactly once: hand_back is idempotent
        window.hand_back()
        self.assertEqual(door.hands, [(256, l2_window.IMG_TENANT)])

    def test_a_with_block_hands_home_too_whatever_happened_inside_it(self):
        door = FakeDoor()
        with l2_window.Window(door, l2_window.IMG_TENANT) as window:
            self.assertEqual(window.borrow(256), 2)
            self.assertEqual(door.down, 2)
        self.assertEqual(door.down, 0)
        self.assertEqual(window.down, 0)

    def test_a_card_with_no_room_halts_the_walk_short_after_one_halved_try(self):
        door = FakeDoor(free_mib=0, lendable=0)
        said: list[str] = []
        window = l2_window.Window(door, l2_window.IMG_TENANT, say=said.append)
        report = window.walk(PHASE_A_BYTES, lambda off, size, banks: None)
        self.assertTrue(report["short"])
        self.assertEqual(report["slices"], 0)
        self.assertEqual(report["bytes"], 0)
        self.assertIn("no room", report["why"])
        self.assertEqual([ask["asked_banks"] for ask in window.asks], [2, 1])   # one halving, then it stops
        self.assertEqual(len(said), 1)
        self.assertEqual(door.down, 0)

    def test_a_card_that_already_had_the_room_is_a_full_window_not_a_refusal(self):
        door = FakeDoor(answer="already")
        window = l2_window.Window(door, l2_window.IMG_TENANT)
        self.assertEqual(window.borrow(256), 2)             # it did make the room: the walk runs
        self.assertEqual(window.peak, 2)

    def test_a_tier_that_answers_in_words_only_is_taken_at_its_own_word(self):
        door = FakeDoor(answer="words")
        window = l2_window.Window(door, l2_window.IMG_TENANT)
        self.assertEqual(window.borrow(256), 2)
        window.hand_back()
        report = window.walk(512 * MIB, lambda off, size, banks: None)
        self.assertEqual(report["slices"], 2)
        self.assertEqual(report["peak_banks"], 2)

    def test_a_second_room_while_standing_in_the_first_is_refused_out_loud(self):
        from serve.l2_window import WindowFull
        door = FakeDoor()
        window = l2_window.Window(door, l2_window.IMG_TENANT)
        window.borrow(128)
        with self.assertRaises(WindowFull):
            window.borrow(128)
        self.assertEqual(door.down, 1)                      # the refused ask took nothing more
        window.hand_back()
        self.assertEqual(window.borrow(128), 1)             # and the same window works again

    def test_every_knock_carries_the_workers_name(self):
        door = FakeDoor()
        window = l2_window.Window(door, l2_window.CLIP_TENANT)
        window.walk(600 * MIB, lambda off, size, banks: None)
        self.assertGreaterEqual(len(door.knocks), 3)
        self.assertEqual({name for _t, name in door.knocks}, {l2_window.CLIP_TENANT})
        self.assertEqual({name for _m, name in door.hands}, {l2_window.CLIP_TENANT})
        self.assertTrue(all(a["tenant"] == l2_window.CLIP_TENANT for a in window.asks))


class RoomArithmetic(unittest.TestCase):
    """bounded_room: the 22..32-bank bulk borrow, which is the design 1.8 root cause, capped at the ceiling."""

    def test_a_2_8_gib_ask_on_a_busy_card_becomes_four_banks_not_twenty_three(self):
        door = FakeDoor(free_mib=128)
        ask, banks, why = l2_window.bounded_room(door, PHASE_A_BYTES // MIB)
        self.assertEqual((ask, banks), (128 + 4 * 128, 4))     # free + ceiling * bank_mib
        self.assertLessEqual(ask - door.free_mib(), l2_window.max_banks() * l2_window.BANK_MIB)
        self.assertIn("a slice at a time", why)

    def test_a_target_the_card_already_satisfies_is_handed_back_unchanged(self):
        door = FakeDoor(free_mib=3000)
        ask, banks, why = l2_window.bounded_room(door, PHASE_A_BYTES // MIB)
        self.assertEqual((ask, banks, why), (PHASE_A_BYTES // MIB, 23, ""))

    def test_an_ask_that_fits_under_the_ceiling_is_not_touched(self):
        door = FakeDoor(free_mib=1024)
        self.assertEqual(l2_window.bounded_room(door, 384)[:2], (384, 3))
        self.assertEqual(l2_window.bounded_room(door, 0)[:2], (0, 0))


class PictureDraw(unittest.TestCase):
    """serve/images.py: the same three knobs, seen from the funnel all three tier asks walk through."""

    class Gen:
        def __init__(self):
            self.lines: list[str] = []

        def _say(self, msg) -> None:
            self.lines.append(str(msg))

    class Svc:
        """Stand-in service: answers the three tier words and records the exact shape of each call, which is how a
        test proves an OFF switch sends exactly the call it always sent."""

        def __init__(self, free_mib=128, bank_mib=128, no_tenant_word=False, status_raises=False):
            self.calls: list[tuple] = []
            self._free = int(free_mib)
            self._bank_mib = int(bank_mib)
            self.no_tenant_word = bool(no_tenant_word)
            self.status_raises = bool(status_raises)
            self.gpu_lease = None

        def l2_status(self, timeout: float = 15.0) -> dict:
            if self.status_raises:
                raise RuntimeError("the engine is not running")
            return {"tier_free_mib": self._free, "bank_mib": self._bank_mib}

        def l2_demote(self, target_free_mib=0, release_mib=None, all_=False, allow_pf_bypass=True,
                      timeout=None, **kw):
            if self.no_tenant_word and "tenant" in kw:
                raise TypeError("l2_demote() got an unexpected keyword argument 'tenant'")
            self.calls.append(("demote", int(target_free_mib), bool(all_), dict(kw)))
            return {"ok": True, "free_after_mib": int(target_free_mib), "state": "stepped", "took_ms": 5.0}

        def l2_promote(self, restore_mib=None, all_=True, timeout=None, **kw):
            if self.no_tenant_word and "tenant" in kw:
                raise TypeError("l2_promote() got an unexpected keyword argument 'tenant'")
            self.calls.append(("promote", restore_mib, dict(kw)))
            return {"ok": True, "banks_active": 45, "banks_total": 45, "state": "active", "took_ms": 3.0}

    def test_off_the_room_asked_for_is_the_room_planned_and_the_tier_is_not_even_polled(self):
        svc, gen = self.Svc(), self.Gen()
        job = {"l2": {}}
        with mock.patch.dict(os.environ, {}, clear=True):
            ask, tenant = images_api._l2_window_room(svc, gen, job, PHASE_A_BYTES // MIB, "all")
        self.assertEqual((ask, tenant), (PHASE_A_BYTES // MIB, ""))
        self.assertEqual(job["l2"], {})
        self.assertEqual(gen.lines, [])

    def test_on_the_demote_ask_is_capped_at_four_banks_and_asked_under_the_pictures_name(self):
        svc, gen = self.Svc(free_mib=128), self.Gen()
        job = {"l2": {}}
        env = {"FNX_IMG_WINDOW": "1"}
        with mock.patch.dict(os.environ, env, clear=True):
            images_api._l2_step_down(svc, gen, job, {}, "all", PHASE_A_BYTES // MIB, 5.0, None, 1)
        kind, target, all_, kw = svc.calls[0]
        self.assertEqual(kind, "demote")
        self.assertEqual(target, 128 + 4 * 128)               # 640 MiB, not 2867: four banks, not 22.4
        self.assertFalse(all_)                                # and the whole tier stays on the card: no all=1
        self.assertEqual(kw.get("tenant"), l2_window.IMG_TENANT)
        self.assertEqual(job["l2"]["window"]["asked_mib"], 640)
        self.assertEqual(job["l2"]["window"]["requested_mib"], PHASE_A_BYTES // MIB)
        self.assertEqual(job["l2"]["window"]["banks"], 4)
        self.assertEqual(job["l2"]["window"]["mode_used"], "target")   # the plan said "all"; the wire says target
        self.assertTrue(any("keeps the ask at 640 MiB free" in line for line in gen.lines))

    def test_the_hand_back_closes_the_same_tenant_column_the_borrow_opened(self):
        svc, gen = self.Svc(free_mib=128), self.Gen()
        job = {"l2": {"window": {"tenant": l2_window.IMG_TENANT, "asked_mib": 640}}}
        images_api._l2_step_up_move(svc, gen, job, 5.0, 1, "empty", "the-draw")
        kind, restore, kw = svc.calls[0]
        self.assertEqual((kind, restore), ("promote", None))
        self.assertEqual(kw.get("mode"), "empty")
        self.assertEqual(kw.get("owner"), "the-draw")
        self.assertEqual(kw.get("tenant"), l2_window.IMG_TENANT)

    def test_a_window_off_job_never_learns_the_word_so_its_promote_is_the_old_one(self):
        svc, gen = self.Svc(), self.Gen()
        images_api._l2_step_up_move(svc, gen, {"l2": {}}, 5.0, 1, "", "the-draw")
        # the owner word predates the window; what must not appear is a mode the draw never asked for, or a tenant
        # column the draw never opened
        self.assertEqual(svc.calls[0][2], {"owner": "the-draw"})

    def test_a_serve_with_no_word_for_a_name_falls_back_to_the_call_it_knows(self):
        svc, gen = self.Svc(no_tenant_word=True), self.Gen()
        job = {"l2": {}}
        with mock.patch.dict(os.environ, {"FNX_IMG_WINDOW": "1"}, clear=True):
            images_api._l2_step_down(svc, gen, job, {}, "all", PHASE_A_BYTES // MIB, 5.0, None, 1)
        kind, target, all_, kw = svc.calls[0]               # the retry without a name, and the same capped room
        self.assertEqual((kind, target, all_, kw), ("demote", 640, False, {}))
        self.assertEqual(job["l2"]["demote"]["ok"], True)

    def test_a_tier_this_box_cannot_read_leaves_the_plan_alone_and_says_so_once(self):
        svc, gen = self.Svc(status_raises=True), self.Gen()
        job = {"l2": {}}
        with mock.patch.dict(os.environ, {"FNX_IMG_WINDOW": "1"}, clear=True):
            ask, tenant = images_api._l2_window_room(svc, gen, job, PHASE_A_BYTES // MIB, "all")
        self.assertEqual((ask, tenant), (PHASE_A_BYTES // MIB, ""))
        self.assertEqual(len([line for line in gen.lines if "cannot read the tier" in line]), 1)
