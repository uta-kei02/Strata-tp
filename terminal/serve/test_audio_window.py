"""#L2A - an audio turn walks the spare card as an AUDIO_CORE_RO tenant (serve/audio.py).

Step 1d's promise is that an audio model joins the arena without changing anybody else's arithmetic
(docs/step1_unified_128m_bank_design.md 2.1, 2.4).  What the desk can prove about that, with no card in sight:

  * the window's rule holds for the new tenant too - peak <= FNX_IMG_WINDOW_MAX (4), every way out hands the banks
    home, a 30 GiB model walks in two-bank steps,
  * block boundaries are the walk's boundaries: every byte of every block runs exactly once, and no slice carries
    the tail of one block and the head of the next,
  * three tenants at once - img_core, clip, audio_core - never cross columns in the ledger, never over-lend the
    tier, and every lease closes; the model's own rows (L2_COLD) are not a tenant and never appear,
  * the name and the payload class are the engine's own pair (engine/src/split/src/l2_bank_class.hpp:41-101), and
    off (the default) the turn asks nothing at all.

    python -m unittest serve.test_audio_window -v
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import audio as audio_api  # noqa: E402
from serve import l2_window  # noqa: E402
from serve.test_l2_window import FakeDoor  # noqa: E402

MIB = 1024 * 1024
GIB = 1024 * MIB
BANK = l2_window.BANK_MIB                      # 128 MiB, the unit the tier lends in
# an audio model's own footprint: encoder + decoder, 15 GiB each.  240 banks - the bulk ask this window replaces.
ENCODER_BYTES = 15 * GIB
DECODER_BYTES = 15 * GIB
BLOCKS = [("encoder", ENCODER_BYTES), ("decoder", DECODER_BYTES)]


class LedgerDoor:
    """A desk tier with the engine's tenant ledger on it (engine/src/split/src/l2_bank_class.hpp:294-322).

    A demote adds to the named column, a promote gives back to the same column and clamps at zero, and an unknown
    name is refused and changes nothing - the three rules the C++ `add` / `give_back` carry.  A real tier also has
    the model's own rows on it (L2_COLD / L2_HOT), which are never in the ledger; `model_rows` keeps that count so a
    test can say the tier still knows what it lent them."""

    def __init__(self, banks=42, free_mib=0, lendable=42):
        self.bank_mib = BANK
        self.total = int(banks)
        self.free = int(free_mib)
        self.lendable = int(lendable)
        self.model_rows = banks * BANK // MIB     # the arena before anybody borrowed it
        self.ledger: dict[str, int] = {}
        self.max_outstanding = 0
        self.moves: list[tuple[str, str, int]] = []    # (demote / promote / refused, tenant, banks)

    def free_mib(self) -> int:
        return self.free

    def outstanding(self) -> int:
        return sum(self.ledger.values())

    def ask_room(self, target_free_mib: int, tenant: str) -> dict:
        before = self.free
        want = l2_window.ceil_div(max(0, int(target_free_mib) - before), self.bank_mib)
        gave = max(0, min(want, self.lendable - self.outstanding()))
        self.free += gave * self.bank_mib
        if gave:
            self.ledger[tenant] = self.ledger.get(tenant, 0) + gave
            self.model_rows -= gave * self.bank_mib
        self.max_outstanding = max(self.max_outstanding, self.outstanding())
        self.moves.append(("demote", tenant, gave))
        return {"ok": True, "free_before_mib": before, "free_after_mib": self.free, "banks_demoted": gave}

    def hand_back(self, mib: int, tenant: str) -> dict:
        want = max(0, int(mib) // self.bank_mib)
        own = self.ledger.get(tenant, 0)
        if not own:                                   # give_back() on an unknown column: false, nothing moved
            self.moves.append(("refused", tenant, want))
            who = tenant or "an un-named caller"
            return {"ok": False, "why": f"{who} holds no banks", "free_after_mib": self.free}
        banks = min(want, own)                        # ... and a count larger than the borrow clamps to zero
        self.ledger[tenant] = own - banks
        if not self.ledger[tenant]:
            del self.ledger[tenant]
        self.free -= banks * self.bank_mib
        self.model_rows += banks * self.bank_mib
        self.moves.append(("promote", tenant, banks))
        return {"ok": True, "free_after_mib": self.free, "bank_tenants": self.line()}

    def line(self) -> str:
        """GET /v1/l2/status's `bank_tenants` shape: `name:banks`, comma separated (l2_bank_class.hpp:330)."""
        return ",".join(f"{name}:{banks}" for name, banks in self.ledger.items())


def columns(line) -> dict:
    """The ledger line read back as `{name: banks}`.

    A test that compared the line as a string was comparing the order the engine happens to walk its dictionary in;
    the order is the tier's to choose, the columns are the promise."""
    out: dict[str, int] = {}
    for part in str(line or "").split(","):
        name, _, banks = part.partition(":")
        if name:
            out[name] = int(banks or 0)
    return out


class TenantDictionary(unittest.TestCase):
    """The name and the class are one pair, and the pair is the engine's."""

    def test_audio_borrows_as_audio_core_under_audio_core_ro(self):
        self.assertEqual(audio_api.AUDIO_TENANT, "audio_core")
        self.assertEqual(audio_api.AUDIO_CLASS, "AUDIO_CORE_RO")
        self.assertEqual(l2_window.klass_of(l2_window.AUDIO_TENANT), audio_api.AUDIO_CLASS)

    def test_every_tenant_name_is_a_class_the_engine_prints(self):
        # bound to the header rather than to this file's opinion: each class name has to be a case of name_of()
        src = (ROOT.parent / "engine" / "src" / "split" / "src" / "l2_bank_class.hpp").read_text(encoding="utf-8")
        self.assertEqual(sorted(l2_window.TENANT_CLASS.values()), ["AUDIO_CORE_RO", "IMG_CORE_RO", "TEACHER_RO"])
        for name in l2_window.TENANT_CLASS.values():
            self.assertIn(f'return "{name}"', src, name)
        self.assertIn('AudioCoreRo = 3', src)

    def test_an_unknown_or_empty_tenant_claims_no_class(self):
        self.assertEqual(l2_window.klass_of(""), "")
        self.assertEqual(l2_window.klass_of(None), "")
        self.assertEqual(l2_window.klass_of("somebody_elses"), "")

    def test_a_leaf_is_an_audio_asset_by_class_and_tag(self):
        ok, why = audio_api.asset_is_audio({"payload_class": "AUDIO_CORE_RO", "format_tag": "AUDIO_FRAME"})
        self.assertTrue(ok, why)
        for tag in ("SAFETENSORS_TENSOR", "RAW"):     # a plain tensor cut is still an audio core's bytes
            self.assertTrue(audio_api.asset_is_audio({"payload_class": "AUDIO_CORE_RO", "format_tag": tag})[0])
        # the trunk's own rows, and another tenant's core, are the two refusals that matter
        self.assertFalse(audio_api.asset_is_audio({"payload_class": "L2_COLD", "format_tag": "GGUF_ROW"})[0])
        self.assertFalse(audio_api.asset_is_audio({"payload_class": "IMG_CORE_RO", "format_tag": "AUDIO_FRAME"})[0])
        self.assertFalse(audio_api.asset_is_audio({"payload_class": "AUDIO_CORE_RO", "format_tag": "GGUF_ROW"})[0])
        self.assertIn("payload_class", audio_api.asset_is_audio({})[1])


class Knobs(unittest.TestCase):
    """FNX_AUDIO_WINDOW off by default, two banks, and the tier's ceiling stays the ceiling."""

    def test_the_audio_window_is_off_until_somebody_turns_it_on(self):
        for env in ({}, {"FNX_AUDIO_WINDOW": "0"}, {"FNX_AUDIO_WINDOW": ""}, {"FNX_AUDIO_WINDOW": "off"}):
            with mock.patch.dict(os.environ, env, clear=True):
                self.assertFalse(audio_api.enabled())
        for word in ("1", "true", "YES", "on"):
            with mock.patch.dict(os.environ, {"FNX_AUDIO_WINDOW": word}, clear=True):
                self.assertTrue(audio_api.enabled())

    def test_the_default_is_two_banks_under_the_windows_single_ceiling(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(audio_api.window_banks(), 2)
        with mock.patch.dict(os.environ, {"FNX_IMG_WINDOW_MAX": "1"}, clear=True):
            self.assertEqual(audio_api.window_banks(), 1)        # a ceiling of one is a walk of one
        with mock.patch.dict(os.environ, {"FNX_IMG_WINDOW_MAX": "6"}, clear=True):
            self.assertEqual(audio_api.window_banks(), 2)

    def test_audio_banks_are_clamped_and_a_typo_falls_back(self):
        with mock.patch.dict(os.environ, {"FNX_AUDIO_WINDOW_BANKS": "400"}, clear=True):
            self.assertEqual(audio_api.window_banks(), 4)
        with mock.patch.dict(os.environ, {"FNX_AUDIO_WINDOW_BANKS": "0"}, clear=True):
            self.assertEqual(audio_api.window_banks(), 1)
        with mock.patch.dict(os.environ, {"FNX_AUDIO_WINDOW_BANKS": "nonsense"}, clear=True):
            self.assertEqual(audio_api.window_banks(), 2)


class BlockPlan(unittest.TestCase):
    """plan_blocks: blocks cut by the window, every byte exactly once, never across a block boundary."""

    def test_every_byte_of_every_block_appears_once(self):
        for banks in (1, 2, 4):
            for sizes in ([0], [1], [BANK * MIB], [BANK * MIB + 1], [ENCODER_BYTES, DECODER_BYTES],
                          [7 * MIB, 0, 13 * MIB + 5]):
                plan = audio_api.plan_blocks(sizes, banks)
                seen: dict[int, int] = {}
                for index, _name, off, size in plan:
                    self.assertGreater(size, 0)
                    self.assertLessEqual(size, banks * BANK * MIB)
                    self.assertEqual(seen.get(index, 0), off, f"banks={banks} sizes={sizes}")
                    seen[index] = off + size
                for index, size in enumerate(sizes):
                    self.assertEqual(seen.get(index, 0), size, f"banks={banks} sizes={sizes}")

    def test_a_slice_never_carries_two_blocks(self):
        plan = audio_api.plan_blocks(BLOCKS, 2)
        for _i, _n, _off, _size in plan:
            self.assertEqual(_off + _size <= ENCODER_BYTES or _off >= ENCODER_BYTES, True)

    def test_an_empty_block_streams_nothing_and_names_are_stable(self):
        self.assertEqual(audio_api.plan_blocks([0, 0], 2), [])
        self.assertEqual([n for _i, n, _o, _s in audio_api.plan_blocks([2 * BANK * MIB], 1)],
                         ["block0", "block0"])

    def test_a_negative_block_is_a_refusal_not_an_empty_one(self):
        with self.assertRaises(ValueError):
            audio_api.plan_blocks([1024, -1], 2)
        with self.assertRaises(ValueError):
            audio_api.plan_blocks([("encoder",)], 2)


class Walking(unittest.TestCase):
    """A turn walks: the peak is the window, every way out hands the lease back, and short stops the walk."""

    @staticmethod
    def _sink(*_args):
        return None

    def test_a_30_gib_model_walks_two_banks_at_a_time_and_never_wider(self):
        with mock.patch.dict(os.environ, {"FNX_AUDIO_WINDOW": "1"}, clear=True):
            door = FakeDoor(banks=42, free_mib=0, lendable=42)
            report = audio_api.run_turn(door, BLOCKS, self._sink)
        self.assertTrue(report["ran"])
        self.assertEqual((report["bytes"], report["blocks"]), (ENCODER_BYTES + DECODER_BYTES, 2))
        self.assertEqual(report["slices"], (ENCODER_BYTES + DECODER_BYTES) // (2 * BANK * MIB))
        self.assertLessEqual(report["peak_banks"], 4)
        self.assertEqual(report["peak_banks"], 2)
        self.assertEqual(report["lease_open"], 0)
        self.assertEqual(report["tenant"], audio_api.AUDIO_TENANT)
        self.assertEqual(report["class"], audio_api.AUDIO_CLASS)

    def test_every_slice_borrows_once_and_hands_back_once(self):
        with mock.patch.dict(os.environ, {"FNX_AUDIO_WINDOW": "1"}, clear=True):
            door = FakeDoor(banks=42, free_mib=0, lendable=42)
            report = audio_api.run_turn(door, BLOCKS, self._sink)
            knocks = [t for _target, t in door.knocks]
            hands = [t for _mib, t in door.hands]
        self.assertEqual(set(knocks), {audio_api.AUDIO_TENANT})
        self.assertEqual(set(hands), {audio_api.AUDIO_TENANT})
        self.assertEqual(len(knocks), len(hands), "a lease opened and never closed")
        self.assertEqual(len(hands), report["slices"], "the window stacked instead of sliding")
        self.assertEqual(door.down, 0)

    def test_a_slice_that_throws_hands_its_banks_back_and_the_throw_travels(self):
        seen = {"decoder_slices": 0}

        def boom(index, name, off, size, banks):
            if index == 1:
                seen["decoder_slices"] += 1
                if seen["decoder_slices"] == 3:            # three decoder slices in, the decoder stops
                    raise RuntimeError("the decoder stopped")

        with mock.patch.dict(os.environ, {"FNX_AUDIO_WINDOW": "1"}, clear=True):
            door = FakeDoor(banks=42, free_mib=0, lendable=42)
            walk = audio_api.AudioWalk(door)
            with self.assertRaises(RuntimeError):
                walk.run(BLOCKS, boom)
            self.assertEqual(walk.holding, 0)
            self.assertEqual(door.down, 0)
            # the throwing slice handed its banks back in its `finally`: no lease is left standing anywhere
            self.assertEqual(len(door.hands), len(door.knocks))
            self.assertEqual(len(door.hands), (ENCODER_BYTES // (2 * BANK * MIB)) + 3)

    def test_a_tier_with_no_room_stops_at_the_first_knock_and_leaves_no_thing_down(self):
        with mock.patch.dict(os.environ, {"FNX_AUDIO_WINDOW": "1"}, clear=True):
            door = FakeDoor(banks=42, free_mib=0, lendable=0)     # nothing loose at all
            seen = {"slices": 0}

            def count(*_args):
                seen["slices"] += 1

            walk = audio_api.AudioWalk(door)
            report = walk.run(BLOCKS, count)
        self.assertTrue(report["short"])
        self.assertIn("no room", report["why"])
        # it stopped before the first byte ran, said which block it stopped on, and did not knock twice
        self.assertEqual((report["slices"], report["bytes"], seen["slices"], report["peak_banks"]), (0, 0, 0, 0))
        # it tried the window, tried half of it, and stopped: an empty answer is a cue, not a reason to knock harder
        self.assertEqual([target for target, _t in door.knocks], [2 * BANK, 1 * BANK])
        self.assertEqual([tenant for _target, tenant in door.knocks], [audio_api.AUDIO_TENANT] * 2)
        self.assertIn("encoder", report["why"])
        self.assertEqual(walk.holding, 0)
        self.assertEqual(door.down, 0)

    def test_a_tier_with_one_bank_loose_walks_the_whole_model_in_smaller_steps(self):
        # the tier's room, not the model's size, decides the step: a card with one bank loose still answers
        with mock.patch.dict(os.environ, {"FNX_AUDIO_WINDOW": "1"}, clear=True):
            door = FakeDoor(banks=42, free_mib=0, lendable=1)
            report = audio_api.run_turn(door, BLOCKS, self._sink)
        self.assertTrue(report["ran"])
        self.assertFalse(report["short"])
        self.assertEqual(report["bytes"], ENCODER_BYTES + DECODER_BYTES)
        self.assertEqual(report["peak_banks"], 1)
        self.assertEqual(door.down, 0)
        self.assertEqual(len(door.knocks), len(door.hands))

    def test_a_wider_window_is_fewer_steps_and_still_never_the_whole_model(self):
        def walk(banks_env):
            with mock.patch.dict(os.environ, {"FNX_AUDIO_WINDOW": "1", "FNX_AUDIO_WINDOW_BANKS": banks_env},
                                 clear=True):
                door = FakeDoor(banks=42, free_mib=0, lendable=42)
                return door, audio_api.run_turn(door, BLOCKS, self._sink)

        with mock.patch.dict(os.environ, {}, clear=True):
            _d2, r2 = walk("2")
            _d4, r4 = walk("4")
            _d400, r400 = walk("400")
        self.assertEqual((r2["slices"], r2["peak_banks"]), (120, 2))
        self.assertEqual((r4["slices"], r4["peak_banks"]), (60, 4))
        self.assertEqual(r400["peak_banks"], 4, "a knob of 400 banks is still a typo")

    def test_off_asks_nothing_at_all(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            door = FakeDoor(banks=42, free_mib=0, lendable=42)
            report = audio_api.run_turn(door, BLOCKS, self._sink)
        self.assertFalse(report["ran"])
        self.assertEqual((report["slices"], report["bytes"], report["peak_banks"]), (0, 0, 0))
        self.assertEqual(door.knocks, [])
        self.assertEqual(door.hands, [])
        self.assertIn("FNX_AUDIO_WINDOW", report["why"])


class MixedTenants(unittest.TestCase):
    """Three tenants and the model's own rows at once: no crossed columns, no over-lend, every lease closed."""

    def _windows(self, door):
        return {
            l2_window.IMG_TENANT: l2_window.Window(door, l2_window.IMG_TENANT, banks=2),
            l2_window.CLIP_TENANT: l2_window.Window(door, l2_window.CLIP_TENANT, banks=2),
            audio_api.AUDIO_TENANT: audio_api.AudioWalk(door).win,
        }

    def test_interleaved_leases_never_cross_ledger_columns(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            door = LedgerDoor(banks=42, free_mib=0, lendable=42)
            wins = self._windows(door)
            # open all three before closing any: 2 + 2 + 2 banks of three different classes at one instant
            for name, win in wins.items():
                self.assertEqual(win.borrow(256), 2, name)
            self.assertEqual(columns(door.line()),
                           {"img_core": 2, "clip": 2, "audio_core": 2})
            self.assertEqual(door.outstanding(), 6)
            # close them in another order: a hand back moves one column, never its neighbour's
            for name in (audio_api.AUDIO_TENANT, l2_window.IMG_TENANT, l2_window.CLIP_TENANT):
                self.assertEqual(wins[name].hand_back(), 2, name)
                self.assertEqual(door.outstanding(), {"audio_core": 4, "img_core": 2, "clip": 0}[name], name)
            self.assertEqual(door.ledger, {})
            self.assertEqual({w.holding if hasattr(w, "holding") else w.down for w in wins.values()}, {0})

    def test_a_hand_back_for_a_tenant_that_holds_nothing_steals_nothing(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            door = LedgerDoor(banks=42, free_mib=0, lendable=42)
            wins = self._windows(door)
            wins[audio_api.AUDIO_TENANT].borrow(256)
            wins[l2_window.IMG_TENANT].borrow(256)
            # an empty window asking for room back: idempotent, and the tier refuses an unknown column
            self.assertEqual(wins[l2_window.CLIP_TENANT].hand_back(), 0)
            self.assertEqual(columns(door.line()), {"audio_core": 2, "img_core": 2})
            stale = l2_window.Window(door, l2_window.CLIP_TENANT, banks=2)
            self.assertEqual(stale.hand_back(), 0)
            lent = [("demote", audio_api.AUDIO_TENANT, 2), ("demote", l2_window.IMG_TENANT, 2)]
            self.assertEqual(door.moves, lent, "an empty window asks the tier for nothing at all")
            # the tier's own rule: a hand back against a column nobody holds is refused, and moves nothing
            self.assertFalse(door.hand_back(BANK * MIB, l2_window.CLIP_TENANT)["ok"])
            self.assertEqual([m[0] for m in door.moves][-1], "refused")
            self.assertEqual(door.ledger[audio_api.AUDIO_TENANT], 2)
            self.assertEqual(door.ledger[l2_window.IMG_TENANT], 2)

    def test_the_tier_is_never_lent_more_than_it_can_stand(self):
        with mock.patch.dict(os.environ, {"FNX_AUDIO_WINDOW": "1", "FNX_AUDIO_WINDOW_BANKS": "4"}, clear=True):
            door = LedgerDoor(banks=42, free_mib=0, lendable=8)     # 8 banks may leave the model at once
            audio_win = audio_api.AudioWalk(door)
            img = l2_window.Window(door, l2_window.IMG_TENANT, banks=4)
            clip = l2_window.Window(door, l2_window.CLIP_TENANT, banks=4)
            self.assertEqual(audio_win.win.borrow(512), 4)          # the audio turn takes what is loose
            self.assertEqual(img.borrow(512), 4)
            self.assertEqual(clip.borrow(512), 0)                   # nothing left: it waits, it does not steal
            self.assertEqual(door.outstanding(), 8)
            self.assertLessEqual(door.max_outstanding, door.lendable)
            audio_win.win.hand_back()
            self.assertEqual(clip.borrow(512), 4)                   # the room came back through its own column
            for win in (img, clip, audio_win.win):
                win.hand_back()
            self.assertEqual((door.ledger, door.outstanding()), ({}, 0))

    def test_the_models_own_rows_stay_out_of_the_tenant_ledger(self):
        with mock.patch.dict(os.environ, {"FNX_AUDIO_WINDOW": "1"}, clear=True):
            door = LedgerDoor(banks=42, free_mib=0, lendable=42)
            report = audio_api.run_turn(door, [("encoder", 4 * BANK * MIB)], lambda *_a: None)
        self.assertEqual(report["slices"], 2)
        self.assertEqual(door.ledger, {})
        self.assertEqual(door.model_rows, 42 * BANK // MIB)         # everything the window took came back


class BulkRoom(unittest.TestCase):
    """A turn that still asks once, asked in bounded form (l2_window.bounded_room under audio's name)."""

    def test_a_bulk_ask_over_the_ceiling_becomes_the_ceiling_plus_what_is_free(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            door = FakeDoor(banks=42, free_mib=128, lendable=42)    # 128 MiB free, 42 banks on the card
            ask, banks, why = audio_api.bulk_room(door, 12 * 1024)  # 12 GiB = 96 banks
        self.assertEqual((ask, banks), (128 + 4 * BANK, 4))
        self.assertIn("96 banks", why)

    def test_a_target_the_card_already_has_is_handed_back_unchanged(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            door = FakeDoor(banks=42, free_mib=2048, lendable=42)
            ask, banks, why = audio_api.bulk_room(door, 1024)
        self.assertEqual((ask, banks, why), (1024, 8, ""))

    def test_nothing_is_asked_for_no_room(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(audio_api.bulk_room(FakeDoor(), 0), (0, 0, ""))


if __name__ == "__main__":
    unittest.main()
