"""A rename is not amnesia, and a memory is not a education.

Two failures, one picture.  The 07:52 box was handed a different cold slot set
for chapter 1 -- ``L0/E13..E59`` became ``L0/E86..E413`` -- and opening the bank
read that as "the saved RW bank lacks L0/E86" and answered with a brand-new blank
clone.  A blank clone answers every tap with the anchor alone, so chapter 1 and
chapter 2 shipped byte-identical PNGs under two different prompts, and the same
teacherless turn wrote those blanks back over the learned file.  Rows are
addressed by slot *index*, so the rename cost nothing but the name: what is now
happened is the weights move onto tonight's slots, and a clone with nothing on it
is refused the shortcut instead of drawing with it.

The second failure is the gate.  A dual ridge fitted on twelve scenes answers
*those* twelve at 0.999977 whatever it says about the thirteenth: the box
promoted a fork on that number after eight steps, and scored the very same scene
at 0.437 one chapter later.  So a graduation now has to survive the scenes the
solve was never shown, and the ledger keeps that held-out number as its last word
-- otherwise the next chapter drops CLIP on the strength of a ridge answering its
own rows.

Pinned here:

* a bank trained on one slot set answers, byte for byte, from a bank built for
  another, and the two turns draw two different pictures;
* a blank clone asked to draw CLIP-free is refused, keeps the teacher, and never
  writes itself over the file a later turn trains from;
* the held-out score tells a memorised fit from a learned one, on tensors and
  through a real session, and decides graduation and the ledger;
* and a rank-limited output basis keeps each half's columns at its own offset,
  which is what lets one basis answer both halves at all.

CPU only: synthetic teacher, hand-built UNet, one torch thread, fixed seed.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_bg_evolve_delta_persist import draw_a_turn, forks_on_ssd
from test_fork_swiglu_production_integration import (
    BOOTSTRAP_PROMPTS,
    BiasTeacher,
    DeterministicTestCase,
    PROMPT,
    SEED,
    answer,
    bg_config,
    boom_factory,
    drift,
    measured,
    turn_config,
)
from test_jit_synthesis_session import config, tap, tiny_unet_loader
from xmoe_rw.cold_clone_rw import ColdExpertCloneBank, ColdSlot
from xmoe_rw.fork_swiglu_bridge import block_output_basis
from xmoe_rw.jit_replay import MODE_DIRECT, MODE_EVOLVE
from xmoe_rw.jit_synthesis import (
    DEFAULT_DELTA_GATE_COS,
    JitSynthesisSession,
    bridge_carries_an_answer,
    closed_form_generalisation,
)
from xmoe_rw.l2_fork_pool import STATE_GATED_ACTIVE

#: the chapter-1 slot set the box actually got, same count, no name in common
SLOTS_RENAMED = ((4, 7), (9, 11))

#: a prompt the state has never been shown, so a fixed vector cannot hide behind
#: the one scene it does know
OTHER_PROMPT = "owl over a frozen lake"

#: the seed both chapter draws use, so the only thing that may change the PNG is
#: the conditioning that produced it
DRAW_SEED = 4242


def slot_keys(slots: Sequence[Any]) -> List[str]:
    """The names a bank reports for these slots, whatever form the vessel sent."""
    return [ColdSlot.from_any(slot).key for slot in slots]


def notes_of(row: Dict[str, Any]) -> str:
    return " | ".join(str(note) for note in (row.get("notes") or []))


#: what a chapter that moved its experts may still do without a teacher.  The
#: 07:20 box drew fog three chapters running on a bank whose hosts had all moved,
#: so ``direct_clip_free_requires_slot_match`` now means on and a retargeted turn
#: keeps its teacher (:meth:`JitSynthesisConfig.direct_slot_match_required_choice`).
#: This fixture is about the *weights* surviving a rename, so it asks for the
#: pre-retarget policy on purpose; the refusal itself is pinned in
#: ``test_graduation_requires_generalisation_and_retarget``.
NO_SLOT_GATE = {"direct_clip_free_requires_slot_match": False}


class RenamedSlotsKeepTheirAnswerTest(DeterministicTestCase):
    def test_a_renamed_slot_set_draws_with_the_weights_it_earned(self) -> None:
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        first = JitSynthesisSession(
            turn_config(tmp),
            teacher_factory=BiasTeacher,
            unet_loader=tiny_unet_loader,
        )
        draw_a_turn(first)
        self.assertTrue(Path(first.bank_path).is_file())

        index = int(first.primary)
        hidden = tap(16)
        taught = answer(first.bank, index, hidden)
        trained = measured(first.bank, index, hidden, BiasTeacher())
        self.assertGreaterEqual(
            float(trained["delta_cos_cond"]), float(DEFAULT_DELTA_GATE_COS)
        )
        # the reference for "did the answer survive": a taught clone answers two
        # different taps differently, which is the one thing a blank clone cannot
        self.assertGreater(
            drift(taught, answer(first.bank, index, tap(16, seed=31))),
            0.0,
            msg="this fixture's trained clone is already the fixed vector",
        )

        torch.manual_seed(SEED)
        second = JitSynthesisSession(
            config(tmp, teacher="synthetic", cold_experts=SLOTS_RENAMED, **NO_SLOT_GATE),
            teacher_factory=boom_factory(),
            unet_loader=tiny_unet_loader,
        )
        pre = second.start_pre_evolve(tap(16), PROMPT, threaded=False)
        self.assertEqual(str(pre["mode"]), MODE_DIRECT)
        self.assertTrue(bool(pre["clip_skipped"]))
        self.assertEqual(float(pre["teacher_blend"]), 0.0)
        self.assertEqual(list(pre["cold_slot_keys"]), slot_keys(SLOTS_RENAMED))
        self.assertTrue(
            bool(pre["empty_baseline"]["present"]),
            msg="a teacherless turn still draws against the cached empty row",
        )
        notes = notes_of(pre)
        # the note that keeps the weights says "instead of rebuilding it"; a bank
        # that really was thrown away says "; rebuilding it" or "unreadable"
        self.assertIn("retargeted", notes, msg=f"the bank was thrown away again: {notes}")
        self.assertNotIn("; rebuilding it", notes, msg=f"the bank was thrown away: {notes}")
        self.assertNotIn("unreadable", notes, msg=f"the bank could not be read: {notes}")
        for clone in range(second.bank.n_clones):
            self.assertTrue(
                bool(bridge_carries_an_answer(second.bank.interfaces[clone].bridge)),
                msg=f"clone {clone} came back blank across a rename",
            )
            self.assertLess(
                drift(answer(second.bank, clone, hidden), answer(first.bank, clone, hidden)),
                1e-6,
                msg=f"clone {clone} drifted across the rename",
            )

        fin = second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        self.assertEqual(float(fin["teacher_blend"]), 0.0)
        self.assertFalse(bool(fin["teacher_open"]))
        chapter_png = tmp / "renamed_chapter.png"
        drawn = second.render(out_png=str(chapter_png), seed=DRAW_SEED)
        self.assertTrue(bool(drawn["png"]["ok"]), msg=str(drawn["png"]))

        # the file on disk has to be the learned one: writing the clone this turn
        # built over the file it came from is how one rename cost every chapter
        reloaded = ColdExpertCloneBank.load(second.bank_path)
        self.assertEqual(list(slot_keys(reloaded.slots)), slot_keys(SLOTS_RENAMED))
        self.assertLess(
            drift(answer(reloaded, index, hidden), taught),
            1e-6,
            msg="cold_clone.safetensors no longer holds the answer that chapter drew",
        )

        # and the collapse the box shipped -- two chapters, two prompts, one MD5
        torch.manual_seed(SEED)
        third = JitSynthesisSession(
            config(tmp, teacher="synthetic", **NO_SLOT_GATE),
            teacher_factory=boom_factory(),
            unet_loader=tiny_unet_loader,
        )
        other = third.start_pre_evolve(
            tap(16, seed=31),
            OTHER_PROMPT,
            threaded=False,
            force_mode=MODE_DIRECT,
        )
        self.assertEqual(str(other["mode"]), MODE_DIRECT)
        self.assertTrue(bool(other["clip_skipped"]))
        third.finish_evolve(tap(6, seed=9), OTHER_PROMPT, "blurry")
        other_png = tmp / "other_chapter.png"
        drawn_other = third.render(out_png=str(other_png), seed=DRAW_SEED)
        self.assertTrue(bool(drawn_other["png"]["ok"]), msg=str(drawn_other["png"]))
        # the report names a picture without saying where it lives, which is what
        # keeps an absolute path out of the ledger a vessel forwards verbatim
        self.assertEqual(str(drawn["png"]["path"]), chapter_png.name)
        self.assertEqual(str(drawn_other["png"]["path"]), other_png.name)
        self.assertNotEqual(
            chapter_png.read_bytes(),
            other_png.read_bytes(),
            msg="two prompts drew one picture, which is the 07:52 collapse",
        )


class BlankBankRefusesClipFreeTest(DeterministicTestCase):
    def test_a_clone_that_was_never_taught_may_not_drop_the_teacher(self) -> None:
        tmp = self.state_dir()
        opened: List[Any] = []

        def build() -> Any:
            teacher = BiasTeacher()
            opened.append(teacher)
            return teacher

        torch.manual_seed(SEED)
        session = JitSynthesisSession(
            config(tmp, teacher="synthetic"),
            teacher_factory=build,
            unet_loader=tiny_unet_loader,
        )
        self.assertTrue(bool(session._bank_is_blank()), msg="a fresh state should start blank")
        pre = session.start_pre_evolve(
            tap(16),
            PROMPT,
            bootstrap_prompts=list(BOOTSTRAP_PROMPTS),
            threaded=False,
            force_mode=MODE_DIRECT,
        )

        # the request said "no teacher"; the state says "I have nothing to draw with"
        self.assertEqual(str(pre["mode"]), MODE_EVOLVE)
        self.assertFalse(bool(pre["clip_skipped"]))
        verdict = dict((pre.get("blend_gate") or {}).get("delta_gate") or {})
        self.assertTrue(bool(verdict.get("blank_bank")), msg=f"verdict: {verdict}")
        self.assertFalse(bool(verdict.get("passed")))
        self.assertEqual(float(verdict.get("trust") if verdict.get("trust") is not None else -1.0), 0.0)
        self.assertIn("holds no learned conditioning", str(verdict.get("reason") or ""))
        self.assertIn("direct_clip_free refused", notes_of(pre))
        self.assertAlmostEqual(
            float(verdict.get("delta_gate_cos") or 0.0),
            float(DEFAULT_DELTA_GATE_COS),
        )

        # and a blank sheet may never become the file the next chapter trains from
        session.clip_skipped = True
        try:
            self.assertFalse(bool(session._may_write_the_bank_file()))
        finally:
            session.clip_skipped = False

        fin = session.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        self.assertEqual(
            len(opened),
            1,
            msg="a refused turn has to put the encoder back on the card",
        )
        self.assertGreater(
            float(fin["teacher_blend"]),
            0.0,
            msg="a blank clone was allowed to draw at teacher_blend 0.0",
        )
        self.assertTrue(bool(fin["clip_loaded"]))


def memorised_rows(
    scenes: int = 12,
    *,
    cond_width: int = 16,
    pooled_width: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each scene answers with a column of its own; every scene shares one pooled row.

    A ridge can tell these twelve apart for free -- one row per scene in the
    design -- and has learned nothing a thirteenth scene could use, which is the
    shape of the twelve-chapter-summary replay the box graduated on.
    """
    features = torch.eye(int(scenes), dtype=torch.float32)
    answers = torch.zeros((int(scenes), int(cond_width) + int(pooled_width)), dtype=torch.float32)
    for index in range(int(scenes)):
        answers[index, index % int(cond_width)] = 1.0
    answers[:, cond_width:] = torch.linspace(-1.0, 1.0, int(pooled_width))
    return features, answers


def related_rows(
    scenes: int = 12,
    *,
    cond_width: int = 16,
    feature_width: int = 24,
    seed: int = 11,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scenes whose answer genuinely follows the tap, under the same loud constant.

    The ``+3.0`` is the shared row every teacher carries: it is what a whole-feature
    cosine pays for, and it lives nowhere in the difference from ``""``.
    """
    gen = torch.Generator().manual_seed(int(seed))
    features = torch.randn(int(scenes), int(feature_width), generator=gen)
    mixing = torch.randn(int(feature_width), int(cond_width * 2), generator=gen)
    answers = features @ mixing
    answers[:, :cond_width] = answers[:, :cond_width] + 3.0
    return features, answers


class ClosedFormGeneralisationTest(unittest.TestCase):
    def test_a_solve_that_only_remembered_scores_nothing_on_a_stranger(self) -> None:
        features, answers = memorised_rows()
        report = closed_form_generalisation(
            features, answers, cond_width=16, output_rank=24
        )
        self.assertEqual(int(report["rows"]), 12)
        self.assertGreaterEqual(int(report["held_rows"]), 1)
        self.assertGreaterEqual(int(report["fitted_rows"]), 2)
        self.assertGreaterEqual(
            float(report["seen_cos_cond"]),
            0.99,
            msg="the fitted score should be flattering, that is the pathology",
        )
        self.assertLess(
            float(report["delta_cos_cond"]),
            0.1,
            msg="a stranger scored high, so this does not measure memory",
        )
        # the raw-cosine reading would have opened the gate on this solve
        self.assertGreaterEqual(float(report["seen_cos_cond"]), float(DEFAULT_DELTA_GATE_COS))
        self.assertLess(float(report["delta_cos_cond"]), float(DEFAULT_DELTA_GATE_COS))
        # and the same ledger always yields the same verdict
        self.assertEqual(
            report,
            closed_form_generalisation(features.clone(), answers.clone(), cond_width=16, output_rank=24),
        )

    def test_a_real_relationship_survives_the_same_holdout(self) -> None:
        features, answers = related_rows()
        report = closed_form_generalisation(
            features, answers, cond_width=16, output_rank=24
        )
        self.assertGreaterEqual(float(report["delta_cos_cond"]), 0.5)
        self.assertLess(
            float(report["delta_cos_cond"]),
            float(report["seen_cos_cond"]) - 0.2,
            msg="a fit this honest should not be scoring itself either",
        )
        self.assertGreaterEqual(float(report["seen_cos_cond"]), 0.99)

    def test_two_scenes_have_nothing_to_hold_out_and_say_so(self) -> None:
        features, answers = memorised_rows(2)
        report = closed_form_generalisation(
            features, answers, cond_width=16, output_rank=24
        )
        self.assertIsNone(report["delta_cos_cond"])
        self.assertIsNone(report["seen_cos_cond"])
        self.assertIn("too few distinct scenes", str(report["reason"] or ""))


class HalfRankOutputBasisTest(unittest.TestCase):
    def test_each_half_keeps_its_own_columns_at_its_own_offset(self) -> None:
        gen = torch.Generator().manual_seed(19)
        targets = torch.randn(9, 40, generator=gen)
        basis = block_output_basis(targets, cond_width=24, rank_ceiling=4)
        self.assertEqual(tuple(basis.shape), (40, 4))
        self.assertEqual(float(basis[24:, :2].abs().max()), 0.0)
        self.assertEqual(float(basis[:24, 2:].abs().max()), 0.0)
        gram = basis.transpose(0, 1) @ basis
        self.assertLess(float((gram - torch.eye(int(basis.shape[1]))).abs().max()), 1e-5)

    def test_a_half_nobody_filled_costs_no_columns(self) -> None:
        gen = torch.Generator().manual_seed(23)
        targets = torch.randn(6, 30, generator=gen)
        whole = block_output_basis(targets, cond_width=30, rank_ceiling=3)
        self.assertEqual(tuple(whole.shape), (30, 3))
        empty = block_output_basis(targets, cond_width=0, rank_ceiling=3)
        self.assertEqual(tuple(empty.shape), (30, 3))
        self.assertEqual(tuple(block_output_basis(targets, cond_width=30, rank_ceiling=0).shape), (30, 0))


class MemorisedFitDoesNotGraduateTest(DeterministicTestCase):
    def test_a_walk_that_only_remembered_its_own_scenes_stays_maturing(self) -> None:
        tmp = self.state_dir()
        torch.manual_seed(SEED)
        session = JitSynthesisSession(
            bg_config(
                tmp,
                bootstrap_steps=24,
                evolve_steps=4,
                finish_steps=3,
                bg_evolve_max_steps=24,
                # the raw bar this fixture clears in eight steps, which is exactly
                # how the box promoted a fork it had only memorised
                bg_evolve_target_cos=0.90,
                bg_evolve_target_pooled=0.90,
            ),
            teacher_factory=BiasTeacher,
            unet_loader=tiny_unet_loader,
        )
        draw_a_turn(session)
        status = session.start_background_evolve(threaded=False)
        self.assertTrue(bool(status.get("started")), msg=f"no walk ran: {status}")

        generalisation = dict(session.report().get("generalisation") or {})
        self.assertGreaterEqual(
            int(generalisation.get("held_rows") or 0),
            1,
            msg="the held-out question was never asked, so the gate was the old one",
        )
        self.assertGreaterEqual(float(generalisation.get("seen_cos_cond") or 0.0), 0.99)
        self.assertLess(
            float(generalisation["delta_cos_cond"]),
            float(DEFAULT_DELTA_GATE_COS),
            msg="a memorised solve scored well on unseen scenes, so this fixture stopped meaning anything",
        )

        # ... and no fork was promoted on it
        self.assertEqual(
            [
                row
                for row in forks_on_ssd(tmp)
                if str(row.get("state")) == STATE_GATED_ACTIVE
            ],
            [],
            msg=f"a memorised walk graduated: {forks_on_ssd(tmp)}",
        )
        # ... and the ledger's last word is the held-out number, not the memorised
        # one the next chunk would otherwise have written back over it
        persisted = session._persisted_delta_cos()
        self.assertIsNotNone(persisted)
        self.assertLess(float(persisted or 0.0), float(DEFAULT_DELTA_GATE_COS))

        opened: List[Any] = []

        def build() -> Any:
            teacher = BiasTeacher()
            opened.append(teacher)
            return teacher

        torch.manual_seed(SEED)
        next_turn = JitSynthesisSession(
            config(tmp, teacher="synthetic"),
            teacher_factory=build,
            unet_loader=tiny_unet_loader,
        )
        pre = next_turn.start_pre_evolve(tap(16), PROMPT, threaded=False)
        self.assertNotEqual(str(pre["mode"]), MODE_DIRECT)
        self.assertFalse(bool(pre["clip_skipped"]))
        fin = next_turn.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        self.assertEqual(
            len(opened),
            1,
            msg="a fresh chapter dropped CLIP on a number a ridge gave itself",
        )
        self.assertGreater(float(fin["teacher_blend"]), 0.0)
