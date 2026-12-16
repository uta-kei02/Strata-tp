"""A walk that gave the card to a draw leaves the tier with the draw.

The 8002 verification of commit 46 lost chapter two's picture to a CUDA
out-of-memory and the two lines that made it are six lines apart in
``server_8002.log``:

* ``L290 L2 demote: ok=True ... banks 2/43 active, 8596 MiB free`` -- chapter
  two's render had just taken its room, and the image job said so
  (``image job: the L2 tier stepped down``);
* ``L340 jit: phase=bg_evolve event=cutoff ... cutoff_reason=render_arrived``,
  then ``L341 L2 promote: ok=True ... banks 43/43 active`` with no companion
  line at all.  Every promote the image job makes is followed by ``image job:
  the L2 tier is back on the spare card``; this one had none, and it named no
  amount -- the whole-tier shape of ``_bg_give_room_back``'s ``owe_back`` path,
  which is the pass that had walked into a tier the draw parked and then took
  the card while it was still down.

So the learner's own tidying poured 41 banks back onto a card the draw was
standing on, and ``pre_evolve`` -- the same render, one step later -- died
trying to grow beside 7.46 GiB that was already there.  The hand-back was not
late.  It was somebody else's to make: the tier is leased to the picture, and
serve/images.py hands it home exactly once, on that request's way out.

These tests hold the card and the tier up on CPU and count the promote calls.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tools", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from test_commit37_the_card_it_asks_for import CardReads, on_a_card
from test_jit_background_evolve import BackgroundTestCase
from xmoe_rw import jit_synthesis as J
from xmoe_rw.jit_synthesis import CUTOFF_RENDER_ARRIVED, CUTOFF_TIME_BUDGET

#: the chapter-two card: the draw had 8,596 MiB of the 11,776 and 41 banks down
CARD_TOTAL_MIB = 11776.0
DRAW_FREE_MIB = 8596.0


class TheDrawHoldsTheRoomTest(BackgroundTestCase):
    """``cutoff_reason == render_arrived`` means the walk does not speak."""

    def setUp(self) -> None:
        self.order: List[str] = []

    def a_walk_that_let_the_card_go(
        self,
        *,
        cutoff: str = CUTOFF_RENDER_ARRIVED,
        borrowed: bool = False,
        owe_back: bool = True,
    ) -> Any:
        """A pass on the card, with the tier down for somebody else's draw.

        Turn two of that rerun is the shape: the learner opened its card while
        chapter one's picture still held the tier parked, so the park was a debt
        (``owe_back``) rather than a lease it asked for.
        """
        session = on_a_card(self, llm_base_url="http://127.0.0.1:9")
        card = J._blank_card()
        card.update({
            "device": J.BG_DEVICE_CUDA,
            "mounted": True,
            "borrowed": bool(borrowed),
            "owe_back": bool(owe_back),
            "target_free_mib": 4157.6,
            "estimated_vram_mib": 3312.102,
            "promote_mode": "empty",
        })
        session._bg_card = card
        session._bg_row["cutoff_reason"] = str(cutoff)
        # the bank going home is not what is under test, and it is the same call
        # every way out makes
        session._bg_give_card_back = lambda: self.order.append("bank_written_home")
        return session

    def promote_counter(self) -> Any:
        seen: List[Dict[str, Any]] = []

        def promote(base: str, **kw: Any) -> Dict[str, Any]:
            self.order.append("promote")
            seen.append(dict(kw))
            return {"ok": True, "body": {"ok": True}}

        return promote, seen

    def test_a_walk_that_gave_the_card_to_a_draw_never_asks_the_tier_home(self) -> None:
        session = self.a_walk_that_let_the_card_go()
        promote, seen = self.promote_counter()
        # the skip happens before the card is even looked at, so a tier that
        # answers nothing here is the bug: only the ask is counted
        with mock.patch.object(J.llm_client, "l2_promote", promote):
            session._bg_give_room_back()
        self.assertEqual([], seen, msg="the draw's room was handed home by the walk")
        self.assertEqual([], self.order, msg="not even the release ran: the ask was never meant")
        card = session._bg_card
        self.assertIs(True, card["promote_attempted"],
                      msg="a second way out must not get a second try")
        self.assertEqual(CUTOFF_RENDER_ARRIVED, str(card["promote_skipped"]))
        self.assertIs(False, card["promoted_after"])
        self.assertEqual("", str(card["promote_error"]),
                         msg="a deliberate skip is not a failed promote")
        row = J._card_telemetry(card)
        self.assertEqual(CUTOFF_RENDER_ARRIVED, row["l2_promote_skipped"])
        self.assertIs(False, bool(row["l2_promoted_after"]))

    def test_the_walk_its_own_clock_ran_out_on_still_hands_the_room_back(self) -> None:
        """The other way out is untouched: a ``budget`` cutoff still speaks."""
        session = self.a_walk_that_let_the_card_go(cutoff=CUTOFF_TIME_BUDGET)
        promote, seen = self.promote_counter()
        with mock.patch.object(J.gc, "collect", lambda *a, **kw: None), \
                mock.patch.object(J.torch.cuda, "is_available", lambda: True), \
                mock.patch.object(J.torch.cuda, "is_initialized", lambda: False), \
                mock.patch.object(J.torch.cuda, "synchronize", lambda *a, **kw: None), \
                mock.patch.object(J.torch.cuda, "empty_cache", lambda *a, **kw: None), \
                mock.patch.object(J.torch.cuda, "mem_get_info",
                                  CardReads(DRAW_FREE_MIB).mem_get_info), \
                mock.patch.object(J.llm_client, "l2_promote", promote):
            session._bg_give_room_back()
        self.assertEqual(1, len(seen), msg=str(self.order))
        # a park the pass walked into is not its to size: the whole tier, no word
        self.assertIs(None, seen[0]["restore_mib"])
        self.assertIs(True, seen[0]["all"])
        self.assertIs(None, seen[0]["mode"])
        card = session._bg_card
        self.assertIs(True, card["promoted_after"])
        self.assertEqual("", str(card.get("promote_skipped") or ""))

    def test_a_walk_that_borrowed_its_own_room_still_sizes_it(self) -> None:
        """And a lease it asked for still goes back sized, with its own mode."""
        session = self.a_walk_that_let_the_card_go(cutoff=CUTOFF_TIME_BUDGET,
                                                   borrowed=True, owe_back=False)
        promote, seen = self.promote_counter()
        with mock.patch.object(J.gc, "collect", lambda *a, **kw: None), \
                mock.patch.object(J.torch.cuda, "is_available", lambda: True), \
                mock.patch.object(J.torch.cuda, "is_initialized", lambda: False), \
                mock.patch.object(J.torch.cuda, "synchronize", lambda *a, **kw: None), \
                mock.patch.object(J.torch.cuda, "empty_cache", lambda *a, **kw: None), \
                mock.patch.object(J.torch.cuda, "mem_get_info",
                                  CardReads(DRAW_FREE_MIB).mem_get_info), \
                mock.patch.object(J.llm_client, "l2_promote", promote):
            session._bg_give_room_back()
        self.assertEqual(1, len(seen), msg=str(self.order))
        self.assertEqual(4157.6, float(seen[0]["restore_mib"]))
        self.assertIs(False, seen[0]["all"])
        self.assertEqual("empty", str(seen[0]["mode"]))

    def test_the_finally_itself_decides_before_the_cleanup_speaks(self) -> None:
        """The reason is written by ``_bg_anytime_cutoff``, which runs first.

        ``_background_loop``'s ``finally`` calls the cutoff and then the cleanup,
        so the skip has to be keyed off what the cutoff decided -- and a walk that
        ended ``yielded`` is exactly a draw arriving.
        """
        session = self.a_walk_that_let_the_card_go(cutoff="")
        session._bg_row["state"] = "yielded"
        promote, seen = self.promote_counter()
        with mock.patch.object(J.gc, "collect", lambda *a, **kw: None), \
                mock.patch.object(J.torch.cuda, "is_available", lambda: True), \
                mock.patch.object(J.torch.cuda, "is_initialized", lambda: False), \
                mock.patch.object(J.torch.cuda, "synchronize", lambda *a, **kw: None), \
                mock.patch.object(J.torch.cuda, "empty_cache", lambda *a, **kw: None), \
                mock.patch.object(J.torch.cuda, "mem_get_info",
                                  CardReads(DRAW_FREE_MIB).mem_get_info), \
                mock.patch.object(J.llm_client, "l2_promote", promote):
            session._bg_anytime_cutoff(session._bg_row, taught_for=0.3)
            self.assertEqual(CUTOFF_RENDER_ARRIVED, str(session._bg_row["cutoff_reason"]))
            session._bg_close_card()
        self.assertEqual([], seen, msg="the closed walk stole the picture's room")
        settled = session.bg_evolve_status()
        self.assertEqual(CUTOFF_RENDER_ARRIVED, str(settled["cutoff_reason"]))
        self.assertEqual(CUTOFF_RENDER_ARRIVED, str(settled["l2_promote_skipped"]))
        self.assertIs(False, bool(settled["l2_promoted_after"]))
        said = [note for note in session.notes if "background learner taught on" in note]
        self.assertEqual(1, len(said), msg=str(session.notes))
        self.assertIn("promote skipped", said[0])
        self.assertIn(CUTOFF_RENDER_ARRIVED, said[0])

    def test_a_card_that_owes_nothing_still_says_nothing(self) -> None:
        """Nothing borrowed, nothing parked: the skip is not a new voice."""
        session = self.a_walk_that_let_the_card_go(borrowed=False, owe_back=False)
        promote, seen = self.promote_counter()
        with mock.patch.object(J.llm_client, "l2_promote", promote):
            session._bg_give_room_back()
        self.assertEqual([], seen)
        self.assertEqual("", str(session._bg_card.get("promote_skipped") or ""))


if __name__ == "__main__":
    unittest.main(verbosity=2)
