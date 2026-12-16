"""The walk that never calls its first graduation the finish.

Four chapters of fog (``verify_c46_20261216_072003``) came out of one decision
taken at the start of chapter one: ``F00002`` graduated at 8 steps on weights
that had already diverged, every later chapter read that word instead of a
measurement, and the last chapter of the run -- the least-trained picture in it
-- was called finished.  The progressive schedule answers that by refusing the
word: nothing stops learning, every picture goes out at its own deadline from
the expert alone, every chapter already drawn is drawn again from the newest
weights, and after the last chapter the walk keeps going until four cosines and
a length term all agree.

Pinned here:

* off is still the old mode, to the letter: the graduation closes phase A, the
  blend is the old blend, ``report()["encoder_skipped"]`` still reads true, no
  ``progressive_pin.json`` ever appears, a re-draw list stays empty and the
  after-chapters walk declines with a reason;
* on, the same turn keeps phase A open -- the verdict says
  ``progressive_continues`` and the note says so -- and ships ``teacher_blend``
  0.0 out of a teacher that is still open underneath, so ``encoder_skipped``
  reads false exactly as the vessel's revision label claims;
* the fork and the cold slot set are pinned to disk and put back on reopen, even
  when the vessel asks chapter two for a different expert window: the walk does
  not get reset by a retarget it never agreed to;
* two remembered chapters re-draw as two different pictures, expert-only, from
  one fork, and the re-draw leaves the learned bank file alone;
* the after-chapters walk honours both a step cap and the off switch, reports
  the four scores it walked on, and flushes the weights it ships;
* over the wire, ``rerender_chapters`` and ``post_chapter_evolve`` answer their
  own ``*_ok`` event, never close the turn, never draw an error, and the taps
  they re-draw from are archived where a later chapter can still find them.

CPU only throughout: synthetic teachers, hand-built UNets, one torch thread and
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

import torch

from test_bg_evolve_delta_persist import draw_a_turn
from test_direct_clip_free_preserves_trained_weights import (
    SLOTS_RENAMED,
    notes_of,
    slot_keys,
)
from test_fork_swiglu_production_integration import (
    PROMPT,
    SEED,
    BiasTeacher,
    DeterministicTestCase,
)
from test_jit_image_worker import (
    W,
    by_name,
    cmd_row,
    first,
    npy_file,
)
from test_jit_image_worker import WorkerTestCase
from test_jit_synthesis_session import SLOTS, config, tap, tiny_unet_loader
from xmoe_rw.cold_clone_rw import ColdExpertCloneBank
from xmoe_rw.jit_synthesis import JitSynthesisError
from xmoe_rw.jit_synthesis import (
    DEFAULT_POST_CHAPTER_REL_MSE_CEILING,
    DEFAULT_FINAL_TARGET_SCORE,
    PROGRESSIVE_PIN_FILENAME,
    JitSynthesisSession,
)
from xmoe_rw.workers import jit_image_worker as WORKER

#: the shape of a chapter on this fixture: short enough to graduate on a
#: synthetic teacher, and a learner that keeps walking after the PNG
CHAPTER_TURN: Dict[str, Any] = dict(
    bootstrap_steps=24,
    evolve_steps=4,
    finish_steps=3,
    evolve_strategy="background_after_clip",
    bg_evolve_max_steps=48,
    bg_evolve_budget_s=60.0,
    bg_evolve_target_cos=0.90,
    bg_evolve_target_pooled=0.90,
    generalisation_gate=False,
)

DRAW_SEED = 4242

#: the four cosines a progressive bar is measured on, plus the length term
SCORES = (
    "cos_cond",
    "cos_pooled",
    "delta_cos_cond",
    "delta_cos_pooled",
    "delta_rel_mse_cond",
)


def chapter_config(state_dir: Path, **kw: Any) -> Any:
    """One chapter of the mother-vessel cycle, with the caller's switches on top."""
    base = dict(CHAPTER_TURN)
    base.update(kw)
    return config(state_dir, teacher="synthetic", **base)


def open_chapter_session(state_dir: Path, **kw: Any) -> JitSynthesisSession:
    """A fresh chapter session on this state directory, seeded like every other."""
    torch.manual_seed(SEED)
    return JitSynthesisSession(
        chapter_config(state_dir, **kw),
        teacher_factory=BiasTeacher,
        unet_loader=tiny_unet_loader,
    )


def read_pin(state_dir: Path) -> Dict[str, Any]:
    """The pin file as the next chapter will read it (``{}`` when absent)."""
    path = state_dir / PROGRESSIVE_PIN_FILENAME
    if not path.is_file():
        return {}
    return dict(json.loads(path.read_text(encoding="utf-8")))


def bank_fingerprint(path: Path) -> Any:
    """A checksum of the weights a chapter would train from, so "unchanged" means it."""
    saved = ColdExpertCloneBank.load(path)
    rows = []
    for name, value in sorted(saved.tensor_payload().items(), key=lambda item: str(item[0])):
        flat = value.detach().double()
        rows.append(
            (
                str(name),
                round(float(flat.abs().sum().item()), 9),
                round(float(flat.sum().item()), 9),
            )
        )
    return tuple(rows)


def graduate_a_fork(state_dir: Path, **kw: Any) -> Dict[str, Any]:
    """Chapter one: teach the scene, graduate the fork, hand back its ledger row."""
    first_session = open_chapter_session(state_dir, **kw)
    draw_a_turn(first_session)
    status = first_session.start_background_evolve(threaded=False)
    if not bool(status.get("gated")):
        raise AssertionError("the fixture must graduate before the schedule is tested")
    return dict(first_session.report())


class OffIsStillTheOldModeTest(DeterministicTestCase):
    """``progressive_rerender`` unset must not cost one byte of the old turn."""

    def test_the_graduation_still_closes_phase_a(self) -> None:
        state_dir = self.state_dir()
        graduate_a_fork(state_dir)
        self.assertFalse(
            (state_dir / PROGRESSIVE_PIN_FILENAME).is_file(),
            "off must not leave a pin file behind",
        )

        second = open_chapter_session(state_dir, quality_threshold=0.88)
        pre = second.start_pre_evolve(tap(16), PROMPT, threaded=False)
        self.assertTrue(
            bool(pre["clip_skipped"]),
            "off still ships the second chapter CLIP-free, as it always did",
        )
        gate = dict((pre.get("blend_gate") or {}).get("delta_gate") or {})
        self.assertFalse(bool(gate.get("progressive_continues")))
        self.assertNotIn("progressive", notes_of(pre))

        second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        drawn = second.render(out_png=str(state_dir / "off.png"), seed=DRAW_SEED)
        self.assertTrue(bool(drawn["png"]["ok"]), msg=str(drawn["png"]))
        report = second.report()
        self.assertFalse(bool(report["progressive"]["on"]))
        self.assertEqual(0, int(report["progressive"]["scenes"]))
        self.assertTrue(
            bool(report["encoder_skipped"]),
            "an off turn reports the encoder skip it actually took",
        )

    def test_remembering_and_the_walk_both_decline_off(self) -> None:
        state_dir = self.state_dir()
        graduate_a_fork(state_dir)
        session = open_chapter_session(state_dir, quality_threshold=0.88)
        session.start_pre_evolve(tap(16), PROMPT, threaded=False)
        session.finish_evolve(tap(6, seed=9), PROMPT, "blurry")

        booked = session.remember_progressive_scene(
            "ch1", prompt=PROMPT, hidden_pre_path=str(state_dir / "tap.npy")
        )
        self.assertFalse(bool(booked["remembered"]))
        self.assertIn("off", str(booked["reason"]).lower())
        self.assertEqual([], session.progressive_scenes())

        before = bank_fingerprint(Path(session.bank_path))
        walk = session.post_chapter_evolve(max_steps=4, budget_s=30.0)
        self.assertFalse(bool(walk["ran"]))
        self.assertIn("off", str(walk["reason"]).lower())
        self.assertEqual(before, bank_fingerprint(Path(session.bank_path)))

    def test_the_resolvers_answer_the_documented_defaults(self) -> None:
        state_dir = self.state_dir()
        cfg = chapter_config(state_dir)
        self.assertFalse(bool(cfg.progressive_rerender_choice()))
        self.assertFalse(bool(cfg.post_chapter_continue_choice()))
        self.assertEqual(
            float(DEFAULT_FINAL_TARGET_SCORE), float(cfg.final_target_score_choice())
        )
        self.assertEqual(
            float(DEFAULT_POST_CHAPTER_REL_MSE_CEILING),
            float(cfg.post_chapter_rel_mse_ceiling_choice()),
        )
        on = chapter_config(state_dir, progressive_rerender=True)
        self.assertTrue(bool(on.progressive_rerender_choice()))
        self.assertTrue(
            bool(on.post_chapter_continue_choice()),
            "the walk follows progressive mode when the operator said nothing",
        )
        refused = chapter_config(
            state_dir, progressive_rerender=True, post_chapter_continue=False
        )
        self.assertFalse(bool(refused.post_chapter_continue_choice()))


class ProgressiveShipsExpertOnlyTest(DeterministicTestCase):
    """On, no graduation ends the walk and no teacher is mixed into a frame."""

    def test_the_second_chapter_keeps_phase_a_open_and_ships_the_expert(self) -> None:
        state_dir = self.state_dir()
        graduate_a_fork(state_dir, progressive_rerender=True)

        second = open_chapter_session(
            state_dir, progressive_rerender=True, quality_threshold=0.88
        )
        pre = second.start_pre_evolve(tap(16), PROMPT, threaded=False)
        self.assertFalse(
            bool(pre["clip_skipped"]),
            "the first graduation may not close phase A in progressive mode",
        )
        gate = dict((pre.get("blend_gate") or {}).get("delta_gate") or {})
        self.assertTrue(bool(gate.get("progressive_continues")))
        self.assertIn("progressive", notes_of(pre))
        self.assertEqual(0.0, float(pre["teacher_blend"]))
        self.assertTrue(
            bool(second.report()["teacher_open"]),
            "CLIP stays underneath to collect and score the pairs",
        )

        second.finish_evolve(tap(6, seed=9), PROMPT, "blurry")
        drawn = second.render(out_png=str(state_dir / "rev1.png"), seed=DRAW_SEED)
        self.assertTrue(bool(drawn["png"]["ok"]), msg=str(drawn["png"]))
        self.assertEqual(0.0, float(drawn["render"]["teacher_blend"]))
        report = second.report()
        self.assertTrue(bool(report["progressive"]["on"]))
        self.assertFalse(
            bool(report["encoder_skipped"]),
            "the frame is expert-only, but the encoder was never skipped",
        )

    def test_one_fork_and_one_slot_set_are_pinned_across_the_run(self) -> None:
        state_dir = self.state_dir()
        chapter_one = graduate_a_fork(state_dir, progressive_rerender=True)
        pinned_fork = str(chapter_one["fork_id"])
        self.assertTrue(pinned_fork)

        pin = read_pin(state_dir)
        self.assertEqual(pinned_fork, str(pin.get("fork_id") or ""))
        self.assertEqual(
            sorted(slot_keys(SLOTS)),
            sorted(str(key) for key in (pin.get("cold_experts") or ())),
        )

        # chapter two asks for a different expert window; the pin overrules it
        third = open_chapter_session(
            state_dir,
            progressive_rerender=True,
            cold_experts=SLOTS_RENAMED,
        )
        third.start_pre_evolve(tap(16), PROMPT, threaded=False)
        report = third.report()
        row = dict(report["progressive"])
        self.assertTrue(bool(row["pinned"]), "the reopen must re-apply the pin")
        self.assertEqual(
            sorted(slot_keys(SLOTS)),
            sorted(str(key) for key in row["pin_cold_experts"]),
        )
        self.assertEqual(
            sorted(slot_keys(SLOTS)), sorted(str(key) for key in row["cold_slot_keys"])
        )
        self.assertEqual(pinned_fork, str(row["pin_fork_id"]))
        self.assertEqual(pinned_fork, str(row["fork_id"]))
        self.assertFalse(
            bool(row["retargeted"]),
            "a window the vessel swapped must not reset what the walk is standing on",
        )
        self.assertIn("keeps the cold slots", notes_of(report))


class ProgressiveRedrawTest(DeterministicTestCase):
    """A revision history draws the same chapter twice and gets two pictures."""

    def _taught_session(self, state_dir: Path, **kw: Any) -> JitSynthesisSession:
        session = open_chapter_session(state_dir, progressive_rerender=True, **kw)
        draw_a_turn(session)
        return session

    def test_two_chapters_redraw_apart_from_one_another(self) -> None:
        state_dir = self.state_dir()
        session = self._taught_session(state_dir)
        learned = bank_fingerprint(Path(session.bank_path))

        one = session.remember_progressive_scene(
            "ch1",
            prompt=PROMPT,
            hidden_pre_path=str(npy_file(state_dir, rows=16, seed=4)),
            seed=DRAW_SEED,
            width=64,
            height=64,
            steps=3,
        )
        two = session.remember_progressive_scene(
            "ch2",
            prompt="owl over a frozen lake",
            hidden_pre_path=str(npy_file(state_dir, rows=16, seed=77)),
            seed=DRAW_SEED,
            width=64,
            height=64,
            steps=3,
        )
        self.assertTrue(bool(one["remembered"]) and bool(two["remembered"]))
        self.assertEqual(["ch1", "ch2"], [s["tag"] for s in session.progressive_scenes()])
        self.assertEqual(
            ["ch1", "ch2"],
            [str(scene.get("tag")) for scene in read_pin(state_dir).get("scenes", ())],
            "a re-draw list that dies with the session cannot be drawn again",
        )

        rev1 = session.rerender(
            tap(16, seed=4),
            PROMPT,
            out_png=str(state_dir / "ch1_rev1.png"),
            seed=DRAW_SEED,
            tag="ch1",
        )
        rev2 = session.rerender(
            tap(16, seed=77),
            "owl over a frozen lake",
            out_png=str(state_dir / "ch2_rev2.png"),
            seed=DRAW_SEED,
            tag="ch2",
        )
        for drawn in (rev1, rev2):
            self.assertTrue(bool(drawn["png"]["ok"]), msg=str(drawn["png"]))
            self.assertEqual(0.0, float(drawn["render"]["teacher_blend"]))
            self.assertEqual(
                str(drawn["fork_id"]), str(session.report()["fork_id"])
            )
        self.assertEqual("ch1", str(rev1["tag"]))
        self.assertEqual("ch2", str(rev2["tag"]))
        self.assertNotEqual(
            (state_dir / "ch1_rev1.png").read_bytes(),
            (state_dir / "ch2_rev2.png").read_bytes(),
            "two prompts drew one picture, which is the collapse this mode exists to kill",
        )
        self.assertEqual(
            learned,
            bank_fingerprint(Path(session.bank_path)),
            "re-drawing a chapter may never rewrite the weights the next one trains on",
        )

    def test_the_after_chapters_walk_honours_its_cap_and_flushes(self) -> None:
        state_dir = self.state_dir()
        session = self._taught_session(state_dir)
        session.remember_progressive_scene(
            "ch1",
            prompt=PROMPT,
            hidden_pre_path=str(npy_file(state_dir, rows=16, seed=4)),
        )
        session.remember_progressive_scene(
            "ch2",
            prompt="owl over a frozen lake",
            hidden_pre_path=str(npy_file(state_dir, rows=16, seed=77)),
        )

        walk = session.post_chapter_evolve(max_steps=4, budget_s=60.0)
        self.assertTrue(bool(walk["ran"]), msg=str(walk["reason"]))
        self.assertLessEqual(int(walk["steps"]), 4)
        self.assertTrue(int(walk["steps"]) >= 1, msg="the walk never took a step")
        self.assertEqual(4, int(walk["max_steps"]))
        self.assertIsInstance(bool(walk["final_target_reached"]), bool)
        self.assertIsInstance(bool(walk["rolled_back"]), bool)
        self.assertTrue(str(walk["reason"]))
        for phase in ("before", "after"):
            score = dict(walk[phase])
            for key in SCORES:
                self.assertIn(key, score, msg=f"{phase} never measured {key}")
            self.assertIn("quality", score)
            self.assertGreaterEqual(
                int(score["scenes"]),
                2,
                "a bar measured on one scene is the in-sample bar this mode replaced",
            )
            self.assertEqual(
                float(DEFAULT_FINAL_TARGET_SCORE), float(score["target"])
            )
        self.assertEqual(
            float(DEFAULT_POST_CHAPTER_REL_MSE_CEILING),
            float(walk["rel_mse_ceiling"]),
        )

        # whatever it ships is what is on disk now
        reloaded = bank_fingerprint(Path(session.bank_path))
        live = []
        for name, value in sorted(
            session.bank.tensor_payload().items(), key=lambda item: str(item[0])
        ):
            flat = value.detach().double()
            live.append(
                (
                    str(name),
                    round(float(flat.abs().sum().item()), 9),
                    round(float(flat.sum().item()), 9),
                )
            )
        self.assertEqual(tuple(live), reloaded, "the walk shipped weights it never saved")
        self.assertEqual(
            walk["steps"],
            int(session.report()["progressive"]["post_chapter"]["steps"]),
        )

    def test_a_walk_declined_when_the_operator_turned_it_off(self) -> None:
        state_dir = self.state_dir()
        session = self._taught_session(state_dir, post_chapter_continue=False)
        before = bank_fingerprint(Path(session.bank_path))
        walk = session.post_chapter_evolve(max_steps=4, budget_s=30.0)
        self.assertFalse(bool(walk["ran"]))
        self.assertIn("post_chapter_continue", str(walk["reason"]))
        self.assertEqual(before, bank_fingerprint(Path(session.bank_path)))


class ProgressiveWireContractTest(WorkerTestCase):
    """The two new commands answer for themselves and never end the turn."""

    def turn_rows(
        self, tmp: Path, chapter: int, *, tag: str, png: str, **kw: Any
    ) -> List[Dict[str, Any]]:
        """One chapter over the pipe: think, then finalize and render."""
        prompt = PROMPT if chapter == 1 else "owl over a frozen lake"
        pre = npy_file(tmp, rows=16, seed=4 + chapter)
        post = npy_file(tmp, rows=6, seed=9 + chapter, name=f"post-{chapter}.npy")
        return [
            cmd_row(
                tmp,
                W.PRE_EVOLVE,
                hidden_pre_path=str(pre),
                prompt=prompt,
                bootstrap_prompts=["snow on a tin roof"],
                scene_tag=tag,
                **kw,
            ),
            cmd_row(
                tmp,
                W.FINALIZE_AND_RENDER,
                prompt=prompt,
                h_post_path=str(post),
                out_png=str(tmp / png),
                scene_tag=tag,
                keep_open=True,
                **kw,
            ),
        ]

    def test_rerender_and_the_walk_answer_without_closing_the_turn(self) -> None:
        tmp = self.state_dir()
        growing = dict(
            progressive_rerender=True,
            bg_evolve_target_cos=0.55,
            bg_evolve_target_pooled=0.90,
            bg_evolve_max_steps=32,
            bg_evolve_budget_s=60.0,
        )
        rows: List[Dict[str, Any]] = []
        rows += self.turn_rows(tmp, 1, tag="ch1", png="ch1_rev1.png", **growing)
        rows += self.turn_rows(tmp, 2, tag="ch2", png="ch2_rev2.png", **growing)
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
        rows.append(
            cmd_row(
                tmp,
                W.POST_CHAPTER_EVOLVE,
                max_steps=3,
                budget_s=30.0,
                keep_open=True,
                **growing,
            )
        )
        code, events = self.serve(rows, bg_grace_s=0.0)
        self.assertEqual([], by_name(events, W.ERROR_EVENT), msg=str(events))
        self.assertEqual(0, code, msg=str(events))

        rev = first(events, "rerender_chapters_ok")
        self.assertEqual("rev2", str(rev["revision"]))
        self.assertTrue(bool(rev["ok"]), msg=str(rev["images"]))
        self.assertEqual(2, len(rev["images"]))
        self.assertEqual(["ch1", "ch2"], [row["tag"] for row in rev["images"]])
        for frame in rev["images"]:
            self.assertTrue(bool(frame["ok"]), msg=str(frame))
            self.assertEqual(0.0, float(frame["teacher_blend"]))
            self.assertTrue(str(frame["path"]))
            self.assertEqual(
                [str(key) for key in frame["cold_slot_keys"]],
                sorted(str(key) for key in read_pin(tmp).get("cold_experts", ())),
                "a revision frame came from a slot set other than the pinned one",
            )
        self.assertTrue(bool(rev["progressive"]["on"]))
        self.assertEqual(2, int(rev["progressive"]["scenes"]))

        walked = first(events, "post_chapter_evolve_ok")
        self.assertTrue(bool(walked["post_chapter"]["ran"]), msg=str(walked))
        self.assertLessEqual(int(walked["post_chapter"]["steps"]), 3)
        self.assertTrue(bool(walked["progressive"]["on"]))

        # the taps a re-draw needs outlive the turn that took them
        archive = tmp / WORKER.PROGRESSIVE_TAP_DIRNAME
        self.assertTrue(archive.is_dir(), "no archived tap means no chapter to redraw")
        self.assertTrue(any(p.is_file() for p in archive.iterdir()))
        closed = by_name(events, W.DONE_EVENT)
        self.assertEqual(2, len(closed), "only the two draws may close a turn")
        self.assertTrue(all(bool(row["ok"]) for row in closed), msg=str(closed))

    def test_an_off_turn_records_nothing_and_the_walk_declines(self) -> None:
        tmp = self.state_dir()
        rows: List[Dict[str, Any]] = []
        rows += self.turn_rows(tmp, 1, tag="ch1", png="off1.png")
        rows.append(
            cmd_row(
                tmp,
                W.RERENDER_CHAPTERS,
                revision="rev1",
                renders={"ch1": str(tmp / "again.png")},
                keep_open=True,
            )
        )
        rows.append(cmd_row(tmp, W.POST_CHAPTER_EVOLVE, max_steps=3, keep_open=True))
        code, events = self.serve(rows, bg_grace_s=0.0)
        self.assertEqual([], by_name(events, W.ERROR_EVENT), msg=str(events))
        self.assertEqual(0, code, msg=str(events))
        rev = first(events, "rerender_chapters_ok")
        self.assertEqual([], rev["images"], "off mode may not have a re-draw list")
        self.assertFalse(bool(rev["progressive"]["on"]))
        self.assertEqual(0, int(rev["progressive"]["scenes"]))
        self.assertFalse((tmp / "again.png").is_file())
        self.assertFalse((tmp / WORKER.PROGRESSIVE_TAP_DIRNAME).is_dir())
        walked = first(events, "post_chapter_evolve_ok")
        self.assertFalse(bool(walked["post_chapter"]["ran"]))
        self.assertTrue(str(walked["post_chapter"]["reason"]))

    def test_the_new_keys_are_request_only_not_configuration(self) -> None:
        for key in (
            "renders",
            "tags",
            "revision",
            "scene_tag",
            "budget_s",
            "max_steps",
            "target_score",
            "rel_mse_ceiling",
        ):
            self.assertIn(key, W.REQUEST_ONLY_KEYS)
        tmp = self.state_dir()
        row = cmd_row(
            tmp,
            W.PRE_EVOLVE,
            renders={"ch1": "x.png"},
            tags=["ch1"],
            revision="rev1",
            scene_tag="ch1",
            budget_s=30.0,
            max_steps=3,
            target_score=0.9,
            rel_mse_ceiling=0.25,
            progressive_rerender=True,
        )
        cfg = W.config_from_request(row)
        self.assertTrue(bool(cfg.progressive_rerender_choice()))
        # the control: a key nobody knows is still refused, so the whitelist above
        # is a whitelist and not a validator that stopped looking
        with self.assertRaises(JitSynthesisError) as caught:
            W.config_from_request(cmd_row(tmp, W.PRE_EVOLVE, rsion="rev1"))
        self.assertIn("rsion", str(caught.exception))
