"""A pinned walk keeps the experts it was taught, and never ends at one gate.

Two of the three failures in ``verify_c46_20261216_194128`` were decisions the
schedule took without being asked.

*The slot set.*  The pin named eight clones (``L0/E13 ... L0/E78``) and the bank
was cloned for exactly those, but every chapter hands the worker the experts its
own prefill happened to fire.  Chapter two fired ``L0/E86 ...``, the worker fed
those names straight into ``bank.slots_for``, and the bank answered
``ColdCloneError: slot L0/E86 is not cloned by this bank`` -- chapters two, three
and four aborted, and with them every revision and the after-chapters walk.  A
pinned walk therefore re-aims the request at the pin before a single slot name is
resolved, and a pin written ``"[0, 13]"`` means the same slot as ``"L0/E13"``.

*The gate.*  Chapter one cleared both cosines at its first chunk, wrote
``cutoff_reason`` ``gated`` and stopped; the chapter that came next found its own
fork already ``gated_active`` and declined to learn at all.  Progressive mode
books the graduation and keeps the lesson running, and off keeps every step of
the old contract.

CPU only throughout: synthetic teacher, hand-built UNet, one torch thread and
fixed seeds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from test_bg_evolve_delta_persist import draw_a_turn
from test_direct_clip_free_preserves_trained_weights import (
    OTHER_PROMPT,
    SLOTS_RENAMED,
    notes_of,
    slot_keys,
)
from test_fork_swiglu_production_integration import (
    PROMPT,
    DeterministicTestCase,
)
from test_jit_image_worker import W, by_name, cmd_row, first, npy_file
from test_jit_image_worker import WorkerTestCase
from test_jit_synthesis_session import SLOTS, make_tiny_bank, tap
from test_progressive_rerender_continuous_walk import (
    DRAW_SEED,
    graduate_a_fork,
    open_chapter_session,
    read_pin,
)
from xmoe_rw.cold_clone_rw import ColdCloneError
from xmoe_rw.jit_synthesis import PROGRESSIVE_PIN_FILENAME

#: what the engine named on the wire in the 19:41 box: nine experts, none of them
#: one of the eight the walk was cloned for
FIRED_SLOTS = SLOTS_RENAMED


class CloneBankKnowsItsOwnSlotsTest(DeterministicTestCase):
    """The refusal, on the real bank, so the fix answers something it did not invent."""

    def test_a_bank_answers_only_for_the_slots_it_was_cloned_for(self) -> None:
        bank = make_tiny_bank()
        self.assertEqual([0, 1], [int(index) for index in bank.slots_for(SLOTS)])
        with self.assertRaises(ColdCloneError) as caught:
            bank.slots_for(FIRED_SLOTS)
        message = str(caught.exception)
        self.assertIn("is not cloned by this bank", message)
        self.assertIn(slot_keys(FIRED_SLOTS)[0], message)


class PinnedWalkReAimsTheRequestTest(DeterministicTestCase):
    """A chapter that fired different experts continues the walk instead of dying."""

    def test_a_renamed_chapter_lands_on_the_pinned_slots(self) -> None:
        state_dir = self.state_dir()
        chapter_one = graduate_a_fork(state_dir, progressive_rerender=True)
        pinned_fork = str(chapter_one["fork_id"])
        self.assertTrue(pinned_fork)

        second = open_chapter_session(
            state_dir, progressive_rerender=True, quality_threshold=0.88
        )
        # the third argument is the experts this chapter fired, and the walk has
        # never heard of them
        pre = second.start_pre_evolve(tap(16), PROMPT, FIRED_SLOTS, threaded=False)
        self.assertTrue(bool(pre), msg="chapter two never opened")

        walk = dict(second.report()["progressive"])
        self.assertTrue(bool(walk["pinned"]), "the reopen must re-apply the pin")
        self.assertEqual(
            sorted(slot_keys(SLOTS)),
            sorted(str(key) for key in walk["cold_slot_keys"]),
            "a foreign slot set reached the trained bank",
        )
        self.assertEqual(pinned_fork, str(walk["fork_id"]))
        self.assertFalse(bool(walk["retargeted"]))

        rewrite = dict(walk["request_slot_rewrite"])
        self.assertEqual(
            sorted(slot_keys(FIRED_SLOTS)),
            sorted(str(key) for key in rewrite.get("asked") or ()),
            "the rewrite never said what the chapter asked for",
        )
        self.assertEqual(
            sorted(slot_keys(SLOTS)),
            sorted(str(key) for key in rewrite.get("used") or ()),
            "the rewrite never said what the walk used",
        )
        self.assertIn("pinned slots", notes_of(second.report()).lower())

        second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        drawn = second.render(out_png=str(state_dir / "ch2_rev2.png"), seed=DRAW_SEED)
        self.assertTrue(bool(drawn["png"]["ok"]), msg=str(drawn["png"]))
        self.assertEqual(
            0.0,
            float(drawn["render"]["teacher_blend"]),
            "a progressive chapter ships the expert alone",
        )

    def test_a_renamed_chapter_draws_a_revision_it_can_remember(self) -> None:
        state_dir = self.state_dir()
        graduate_a_fork(state_dir, progressive_rerender=True)
        second = open_chapter_session(
            state_dir, progressive_rerender=True, quality_threshold=0.88
        )
        second.start_pre_evolve(tap(16), PROMPT, FIRED_SLOTS, threaded=False)
        # A re-draw is what a chapter does after it has drawn, so phase A has to
        # close before the second picture is asked for -- the rename is what is
        # under test here, not the turn order.
        second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        booked = second.remember_progressive_scene(
            "ch2",
            prompt=OTHER_PROMPT,
            hidden_pre_path=str(npy_file(state_dir, rows=16, seed=77)),
            seed=DRAW_SEED,
            width=64,
            height=64,
            steps=3,
        )
        self.assertTrue(bool(booked["remembered"]), msg=str(booked))
        again = second.rerender(
            tap(16, seed=77),
            OTHER_PROMPT,
            out_png=str(state_dir / "ch2_rev3.png"),
            seed=DRAW_SEED,
            tag="ch2",
        )
        self.assertTrue(bool(again["png"]["ok"]), msg=str(again["png"]))
        self.assertEqual(0.0, float(again["render"]["teacher_blend"]))
        self.assertEqual(
            sorted(slot_keys(SLOTS)),
            sorted(str(key) for key in again["cold_slot_keys"]),
        )

    def test_an_off_turn_still_refuses_experts_the_bank_never_cloned(self) -> None:
        """The re-aim belongs to progressive mode; off keeps its refusal.

        Nothing here is a nicer answer for a turn nobody pinned -- an off chapter
        that names experts the saved bank was never cloned for has always died on
        ``ColdCloneError``, and a guard that quietly moved it onto the trained
        eight would be a behaviour change wearing a compatibility coat.
        """
        state_dir = self.state_dir()
        graduate_a_fork(state_dir)
        second = open_chapter_session(
            state_dir, quality_threshold=0.88, direct_clip_free_requires_slot_match=False
        )
        with self.assertRaises(ColdCloneError) as caught:
            second.start_pre_evolve(tap(16), PROMPT, FIRED_SLOTS, threaded=False)
        self.assertIn("is not cloned by this bank", str(caught.exception))
        walk = dict(second.report()["progressive"])
        self.assertEqual({}, dict(walk["request_slot_rewrite"]))
        self.assertFalse(bool(walk["on"]), "off may not be re-aimed into progressive mode")
        self.assertFalse(bool(walk["pinned"]), "off leaves no pin for a later chapter")
        self.assertEqual(
            [],
            [str(key) for key in walk["cold_slot_keys"]],
            "a refused off turn must die at the refusal, not move onto other experts",
        )


class PinSpellingTest(DeterministicTestCase):
    """One slot, one name: brackets, ``L0/E13`` and a pair all mean the same clone."""

    def test_every_spelling_canonicalises_and_nonsense_is_dropped(self) -> None:
        session = open_chapter_session(self.state_dir(), progressive_rerender=True)
        keys = session._pin_slot_keys(
            [
                "[0, 13]",
                "L0/E22",
                (1, 3),
                {"layer": 2, "expert_id": 9},
                "L1E4",
                "[0, 13]",
                "not a slot",
                "7",
            ]
        )
        self.assertEqual(
            ["L0/E13", "L0/E22", "L1/E3", "L2/E9", "L1/E4"],
            keys,
            "a pin that could not be read in one entry lost the whole set",
        )
        self.assertIn("not a cold slot", notes_of(session.report()).lower())

    def test_a_pin_written_in_brackets_is_read_back_as_named_slots(self) -> None:
        state_dir = self.state_dir()
        chapter_one = graduate_a_fork(state_dir, progressive_rerender=True)
        pin = read_pin(state_dir)
        self.assertEqual(
            sorted(slot_keys(SLOTS)),
            sorted(str(key) for key in pin.get("cold_experts", ())),
            "the pin written by a chapter must be canonical",
        )
        # the same eight written the way a hand-edited config writes them
        pin["cold_experts"] = ["[%d, %d]" % (slot[0], slot[1]) for slot in SLOTS]
        (state_dir / PROGRESSIVE_PIN_FILENAME).write_text(
            json.dumps(pin), encoding="utf-8"
        )
        third = open_chapter_session(state_dir, progressive_rerender=True)
        walk = dict(third.report()["progressive"])
        self.assertTrue(bool(walk["pinned"]))
        self.assertEqual(
            sorted(slot_keys(SLOTS)),
            sorted(str(key) for key in walk["pin_cold_experts"]),
            "a bracketed pin named a different slot set than the walk was taught on",
        )
        third.start_pre_evolve(tap(16), PROMPT, FIRED_SLOTS, threaded=False)
        self.assertEqual(
            sorted(slot_keys(SLOTS)),
            sorted(str(key) for key in third.report()["progressive"]["cold_slot_keys"]),
        )


class WalkDoesNotEndAtOneGraduationTest(DeterministicTestCase):
    """The gate opens; the walk stays shut."""

    def _walk(self, state_dir: Path, *, progressive: bool) -> Dict[str, Any]:
        session = open_chapter_session(
            state_dir, progressive_rerender=progressive, quality_threshold=0.88
        )
        draw_a_turn(session)
        status = session.start_background_evolve(threaded=False)
        self.assertTrue(bool(status.get("started")), msg=str(status))
        return dict(status)

    def test_off_still_closes_the_walk_at_its_first_graduation(self) -> None:
        status = self._walk(self.state_dir(), progressive=False)
        self.assertTrue(bool(status["gated"]), msg=str(status))
        self.assertEqual("gated", str(status.get("cutoff_reason") or ""))
        self.assertEqual("gated", str(status.get("state") or ""))

    def test_on_keeps_learning_past_the_chunk_that_opened_the_gate(self) -> None:
        status = self._walk(self.state_dir(), progressive=True)
        self.assertNotEqual(
            "gated",
            str(status.get("cutoff_reason") or ""),
            "progressive mode ended the walk on its own graduation",
        )
        self.assertNotEqual("gated", str(status.get("state") or ""))
        self.assertGreater(int(status.get("steps") or 0), 1)

    def test_a_fork_the_first_chapter_graduated_still_learns(self) -> None:
        state_dir = self.state_dir()
        graduate_a_fork(state_dir, progressive_rerender=True)

        second = open_chapter_session(
            state_dir, progressive_rerender=True, quality_threshold=0.88
        )
        second.start_pre_evolve(tap(16), PROMPT, FIRED_SLOTS, threaded=False)
        second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        status = second.start_background_evolve(threaded=False)
        self.assertTrue(
            bool(status.get("started")),
            "a graduated fork closed the next chapter's walk: %s" % (status,),
        )
        self.assertGreater(int(status.get("steps") or 0), 0)
        self.assertNotEqual("gated", str(status.get("cutoff_reason") or ""))

    def test_off_declines_to_teach_a_fork_that_already_graduated(self) -> None:
        state_dir = self.state_dir()
        graduate_a_fork(state_dir)
        second = open_chapter_session(
            state_dir, quality_threshold=0.88, direct_clip_free_requires_slot_match=False
        )
        second.start_pre_evolve(tap(16), PROMPT, threaded=False)
        second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        status = second.start_background_evolve(threaded=False)
        self.assertFalse(bool(status.get("started")))
        self.assertIn("already graduated", str(status.get("reason") or ""))


class RenamedChaptersOverThePipeTest(WorkerTestCase):
    """The same two chapters over NDJSON, each naming experts the pin never saw."""

    def test_two_chapters_and_one_revision_survive_a_renamed_request(self) -> None:
        tmp = self.state_dir()
        growing = dict(
            progressive_rerender=True,
            bg_evolve_target_cos=0.55,
            bg_evolve_target_pooled=0.90,
            bg_evolve_max_steps=32,
            bg_evolve_budget_s=60.0,
        )
        rows: List[Dict[str, Any]] = []
        for chapter, prompt, tag in (
            (1, PROMPT, "ch1"),
            (2, OTHER_PROMPT, "ch2"),
        ):
            # Chapter one is taught on the eight the vessel named, and the pin is
            # written from what it kept.  Chapter two arrives with the eight its
            # own prefill fired, exactly as the engine names them on the wire --
            # and a walk that answered those names to the bank is the 19:41 box.
            fired = {} if chapter == 1 else {"cold_experts": list(slot_keys(FIRED_SLOTS))}
            rows.append(
                cmd_row(
                    tmp,
                    W.PRE_EVOLVE,
                    hidden_pre_path=str(npy_file(tmp, rows=16, seed=4 + chapter)),
                    prompt=prompt,
                    bootstrap_prompts=["snow on a tin roof"],
                    scene_tag=tag,
                    **dict(growing, **fired),
                )
            )
            rows.append(
                cmd_row(
                    tmp,
                    W.FINALIZE_AND_RENDER,
                    prompt=prompt,
                    h_post_path=str(
                        npy_file(
                            tmp, rows=6, seed=9 + chapter, name="post-%d.npy" % chapter
                        )
                    ),
                    out_png=str(tmp / ("%s_rev%d.png" % (tag, chapter))),
                    scene_tag=tag,
                    keep_open=True,
                    **dict(growing, **fired),
                )
            )
        rows.append(
            cmd_row(
                tmp,
                W.RERENDER_CHAPTERS,
                revision="rev2",
                tags=["ch1", "ch2"],
                renders={
                    "ch1": str(tmp / "ch1_rev2.png"),
                    "ch2": str(tmp / "ch2_rev2.png"),
                },
                keep_open=True,
                **growing,
            )
        )
        code, events = self.serve(rows, bg_grace_s=0.0)
        self.assertEqual([], by_name(events, W.ERROR_EVENT), msg=str(events))
        self.assertEqual(0, code, msg=str(events))

        pinned = sorted(str(key) for key in read_pin(tmp).get("cold_experts", ()))
        self.assertEqual(sorted(slot_keys(SLOTS)), pinned)
        for name in ("ch1_rev1.png", "ch2_rev2.png"):
            self.assertTrue((tmp / name).is_file(), "%s never shipped" % name)

        rev = first(events, "rerender_chapters_ok")
        self.assertTrue(bool(rev["ok"]), msg=str(rev["images"]))
        self.assertEqual(2, len(rev["images"]))
        for frame in rev["images"]:
            self.assertTrue(bool(frame["ok"]), msg=str(frame))
            self.assertEqual(0.0, float(frame["teacher_blend"]))
            self.assertEqual(
                pinned,
                sorted(str(key) for key in frame["cold_slot_keys"]),
                "a revision drew from experts other than the pinned ones",
            )
        self.assertEqual(2, int(rev["progressive"]["scenes"]))
