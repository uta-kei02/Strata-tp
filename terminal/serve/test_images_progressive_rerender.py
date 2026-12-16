"""Commit 69: a story that keeps learning draws every chapter it has already drawn, again.

"progressive_rerender" turns the chapter cycle inside out.  Off - the default, and every byte of the cycle that ran
before the walk existed - a chapter ships one picture from whatever blend of teacher and expert happened to be true
at that instant, and that picture is never looked at again.  On, the whole story is one continuous distillation: the
fork and the eight slots pinned at chapter one, every chapter shipped at its deadline from the expert alone
(teacher_blend 0.0, no CLIP mixed into a shipped picture), and every chapter already drawn drawn again from the
weights the walk has reached by now - rev1 after chapter one, rev2 after chapter two, rev3 after three, rev4 after
four.  After the last chapter the walk goes on teaching every scene it collected until the four cosines and the
relative cond error clear the bar, or until its seconds and steps run out, whichever comes first, and then draws all
four once more under "final".  The originals are never touched, so a four-chapter story carries 1 + 2 + 3 + 4
revisions beside its four pictures and fourteen in total.

Three faces here, in order of how much machine they ask for:

  SwitchResolution   the six knobs, resolved the way every other synthesis switch is (this request, then the
                     settings, then silence, which is xmoe_rw's own off), and the wire shape that leaves a worker
                     that has never heard of the walk exactly the request it used to get.
  RedrawAndWalk      the two hands serve uses (serve/images.py jit_progressive_rerender / jit_post_chapter_walk),
                     asked of a holder answered by hand: what goes down the pipe, what comes back, and the
                     every-way-it-can-fail list that must cost a chapter nothing.
  WalkOverHttp       one four-chapter story over a real socket, with serve/fixtures/fake_jit_worker.py as the
                     drawer and serve/test_l2_tier.py's bank table as the spare card: the fourteen frames, one
                     fork and one slot set across every one of them, and the tier ledger back where it started.

    python -m unittest serve.test_images_progressive_rerender -v
"""
from __future__ import annotations

import contextlib
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import images as images_api                                        # noqa: E402
from serve.frontend import ChatTemplate                                       # noqa: E402
from serve.server import ByteTokenizer, Service, serve                        # noqa: E402
from serve.test_images import fake_args, image_cfg                            # noqa: E402
from serve.test_images_auto import fake_png                                   # noqa: E402
from serve.test_images_inline_stream import (MARK_FOUR, MARK_ONE, MARK_THREE, MARK_TWO, SCENE_FOUR, SCENE_ONE,
                                             SCENE_THREE, SCENE_TWO, pictures_in)          # noqa: E402
from serve.test_images_jit import (CKPT, GrownEngine, fake_jit, jit_cfg, probe_stub, wait_tier_back)                            # noqa: E402

TEMPLATE = ROOT / "serve" / "chat_template.jinja"
CHAT = "/v1/chat/completions"

# the six knobs, in the order serve resolves them (serve/images.py JIT_PROGRESSIVE_FIELDS).  Listed here as words
# rather than read off the module so a test fails when the order or the set of names moves under somebody's hands.
KNOBS = ("progressive_rerender", "post_chapter_continue", "final_target_score", "post_chapter_budget_s",
         "post_chapter_max_steps", "post_chapter_rel_mse_ceiling")
# the keys of the two walk commands: which chapters to draw again, where each one lands, and the bar and caps of
# the teaching pass.  Request keys, never configuration fields (serve/images.py JIT_REQUEST_KEYS /
# JIT_NEGOTIABLE_KEYS): a draw command that carried a configuration key would reach JitSynthesisConfig and be
# refused as unknown, which is the bug this split exists to keep.
WIRE_KEYS = ("renders", "tags", "revision", "scene_tag", "budget_s", "max_steps", "target_score",
             "rel_mse_ceiling")

OUTLINE = ("</think>\n\nBlock PLAN:\nThe keeper climbs the stair; inside, the lamp burns low.\n"
           "Block CAST:\nThe keeper: an old man, grey wool coat, brass lantern in hand.")
# four chapters, one marked scene each: the shape the live model actually answered with in
# verify_c46_20261216_114129, where a walking story has to be able to draw chapter one a second time
CHAPTER_ONE = (f"</think>\n\nChapter one.  The keeper climbed the stair before the sun.\n{MARK_ONE}\n"
               "The light turned once and the sea went gold.")
CHAPTER_TWO = (f"</think>\n\nChapter two.  Inside, the lamp burned low.\n{MARK_TWO}\n"
               "He slept, and the tower kept its watch.")
CHAPTER_THREE = f"</think>\n\nChapter three.  A fox came in out of the fog.\n{MARK_THREE}\nNothing else was asked."
CHAPTER_FOUR = (f"</think>\n\nChapter four.  She was not the keeper anybody remembered.\n{MARK_FOUR}\n"
                "The tower kept her name anyway.")
SCRIPT = [OUTLINE, CHAPTER_ONE, CHAPTER_TWO, CHAPTER_THREE, CHAPTER_FOUR]
SCENES = [SCENE_ONE, SCENE_TWO, SCENE_THREE, SCENE_FOUR]

# what the drawer answers as its pinned pair: one fork and one slot set, from chapter one to the final four
FORK = "F00007"
SLOTS = ["L0/E13", "L0/E59", "L0/E78"]
# the cold experts serve/test_images_jit.py GrownEngine reports from a tap ("cold=3:12,7:900"), spelled the way a
# report spells them: the seats chapter one was taught on, and therefore the seats every later chapter has to be
# drawn again on.  A re-draw that names different seats is a different fork wearing the story's clothes.
COLD_PAIR = ("L3/E12", "L7/E900")


def spoken(cold) -> tuple:
    """[layer, expert] pairs as a report would write them - the same spelling serve/images.py hands the worker."""
    out = []
    for item in cold or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            out.append("L%s/E%s" % (item[0], item[1]))
    return tuple(out)


class SwitchResolution(unittest.TestCase):
    """The six knobs, before anybody draws: who wins, what is sent, and what silence means.

    Same three-way rule as the encoder switch beside them, and the same reason: the page that turned the toggle on
    knows best, then the operator's settings file, and neither saying a word leaves the key out of the row entirely
    so that xmoe_rw answers with its own default - off, which is the chapter cycle that ran before the walk.  The
    four numbers deliberately keep no copy of their own here: 0.90, 180, 800 and 0.25 live in xmoe_rw, and a second
    set of them in serve is one more set that can drift out of step with the code that decides the walk."""

    def test_untouched_settings_leave_every_knob_unsaid_and_out_of_every_row(self):
        s = images_api.jit_settings({})
        for name in KNOBS:
            self.assertIsNone(s[name], f"jit_settings invented a default for {name!r}")
        cfg = images_api.jit_config({}, s, {})
        for name in KNOBS:
            self.assertNotIn(name, cfg, f"jit_config put {name!r} on the wire without being asked")
        for cmd in ("pre_evolve", "finalize_and_render", "oneshot"):
            row = images_api.jit_row(cmd, {}, s, {})
            self.assertEqual(row["cmd"], cmd)
            for name in KNOBS:
                self.assertNotIn(name, row, f"a settings file that never mentioned the walk still sent {name!r}")
        # and the environment stays quiet with it: an old machine starts with the environment it always had
        env = images_api.jit_env({}, images_api.jit_settings({"xmoe_rw_dir": "checkout"}))
        for name in ("XMOE_RW_PROGRESSIVE_RERENDER", "XMOE_RW_POST_CHAPTER_CONTINUE", "XMOE_RW_FINAL_TARGET_SCORE",
                     "XMOE_RW_POST_CHAPTER_BUDGET_S", "XMOE_RW_POST_CHAPTER_MAX_STEPS",
                     "XMOE_RW_POST_CHAPTER_REL_MSE_CEILING"):
            self.assertNotIn(name, env, f"{name} was written for a settings file that never named it")

    def test_what_the_request_says_beats_what_the_settings_say_in_both_directions(self):
        on = images_api.jit_settings({"xmoe_rw_progressive_rerender": True})
        self.assertIs(on["progressive_rerender"], True)
        # settings on, request silent: the settings answer
        self.assertIs(images_api.jit_config({}, on, {})["progressive_rerender"], True)
        self.assertTrue(images_api.jit_progressive_on({}, on, {}))
        # settings on, request says no: the page wins, because it is the page that drew the chapter
        self.assertIs(images_api.jit_config({}, on, {"progressive_rerender": False})["progressive_rerender"], False)
        self.assertFalse(images_api.jit_progressive_on({}, on, {"progressive_rerender": False}))
        # settings off, request says yes: the page wins the other way as well
        off = images_api.jit_settings({"xmoe_rw_progressive_rerender": False})
        self.assertIs(images_api.jit_config({}, off, {"progressive_rerender": True})["progressive_rerender"], True)
        self.assertTrue(images_api.jit_progressive_on({}, off, {"progressive_rerender": True}))
        # nothing standing, nothing said: off, and never an exception
        self.assertFalse(images_api.jit_progressive_on({}, {}, None))
        self.assertFalse(images_api.jit_progressive_on({}, {}, {}))
        # a value that never passed the request check travels as it was typed: truthy junk turns the walk on
        # instead of raising in the middle of a chapter, and the place that refuses it is the check itself
        self.assertEqual(images_api.jit_config({}, on, {"progressive_rerender": "junk"})["progressive_rerender"],
                         "junk", "a bad tri-state was rewritten on the way to the check that refuses it")
        self.assertTrue(images_api.jit_progressive_on({}, off, {"progressive_rerender": "junk"}))

    def test_the_settings_spellings_and_their_environment_names_both_reach_the_worker(self):
        picked = images_api.jit_settings({"xmoe_rw_dir": "checkout",
                                          "xmoe_rw_progressive_rerender": True,
                                          "xmoe_rw_post_chapter_continue": False,
                                          "xmoe_rw_final_target_score": 0.95,
                                          "xmoe_rw_post_chapter_budget_s": 30,
                                          "xmoe_rw_post_chapter_max_steps": 12.0,
                                          "xmoe_rw_post_chapter_rel_mse_ceiling": 0.2})
        self.assertIs(picked["progressive_rerender"], True)
        self.assertIs(picked["post_chapter_continue"], False)
        self.assertAlmostEqual(picked["final_target_score"], 0.95)
        self.assertAlmostEqual(picked["post_chapter_budget_s"], 30.0)
        self.assertEqual(picked["post_chapter_max_steps"], 12)   # steps are counted, so a float is sent as an int
        self.assertAlmostEqual(picked["post_chapter_rel_mse_ceiling"], 0.2)
        env = images_api.jit_env({}, picked)
        self.assertEqual(env["XMOE_RW_PROGRESSIVE_RERENDER"], "1")
        self.assertEqual(env["XMOE_RW_POST_CHAPTER_CONTINUE"], "0")
        self.assertEqual(env["XMOE_RW_FINAL_TARGET_SCORE"], "0.95")
        self.assertEqual(env["XMOE_RW_POST_CHAPTER_BUDGET_S"], "30")
        self.assertEqual(env["XMOE_RW_POST_CHAPTER_MAX_STEPS"], "12")
        self.assertEqual(env["XMOE_RW_POST_CHAPTER_REL_MSE_CEILING"], "0.2")
        # the environment alone answers as well, for a box configured without a settings file
        with mock.patch.dict(os.environ, {"XMOE_RW_PROGRESSIVE_RERENDER": "1", "XMOE_RW_POST_CHAPTER_MAX_STEPS": "7"}):
            self.assertIs(images_api.jit_settings({})["progressive_rerender"], True)
            self.assertEqual(images_api.jit_settings({})["post_chapter_max_steps"], 7)
        # and a switch named badly is an error where the settings are read, not a silently ignored toggle
        with self.assertRaises(ValueError):
            images_api.jit_settings({"xmoe_rw_progressive_rerender": "maybe"})

    def test_parse_request_carries_the_switch_as_a_tri_state_and_the_body_only_when_said(self):
        self.assertIsNone(images_api.parse_request({"prompt": "a cat"}, {})["progressive_rerender"])
        self.assertIs(images_api.parse_request({"prompt": "a cat", "progressive_rerender": True}, {})
                      ["progressive_rerender"], True)
        self.assertIs(images_api.parse_request({"prompt": "a cat", "progressive_rerender": "false"}, {})
                      ["progressive_rerender"], False)
        # image_request is the other half: unsaid the key is absent, so nothing downstream can tell "off" from "the
        # client never spoke", and xmoe_rw's own default is the one that answers
        self.assertNotIn("progressive_rerender", images_api.image_request({"backend": "vulkan"}, "a cat"))
        self.assertIs(images_api.image_request({"progressive_rerender": True}, "a cat")["progressive_rerender"], True)
        self.assertIs(images_api.image_request({"progressive_rerender": False}, "a cat")["progressive_rerender"],
                      False)

    def test_the_knobs_are_configuration_fields_and_the_two_commands_keys_are_request_only(self):
        self.assertEqual(tuple(images_api.JIT_PROGRESSIVE_FIELDS), KNOBS)
        for name in KNOBS:
            self.assertIn(name, images_api.JIT_CONFIG_FIELDS, f"{name} cannot be set by a settings file at all")
        for name in WIRE_KEYS:
            self.assertIn(name, images_api.JIT_REQUEST_KEYS, f"{name} is refused by jit_row")
            self.assertIn(name, images_api.JIT_NEGOTIABLE_KEYS,
                          f"{name} cannot be dropped when an older worker refuses it")
            self.assertNotIn(name, images_api.JIT_CONFIG_FIELDS,
                             f"{name} belongs to one request, not to the operator's settings")
        # the two new commands are not pool commands: they are asked of the standing drawer, and answered by it
        for cmd in ("rerender_chapters", "post_chapter_evolve"):
            self.assertNotIn(cmd, images_api.JIT_POOL_COMMANDS)
            self.assertEqual(images_api.jit_row(cmd, {}, images_api.jit_settings({}), {},
                                                tags=["ch1"], revision="rev1",
                                                renders={"ch1": "drawer/ch1-rev1.png"})["cmd"], cmd)

    def test_a_status_page_with_nobody_standing_still_names_the_walk_as_off(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        gen = images_api.ImageGen(image_cfg(Path(tmp.name), gpu_policy="l2_demote"))
        gen.jit_holder = None
        out = images_api.jit_status(gen, ask=0.1)
        self.assertIs(out["resident"], False)
        for name in KNOBS:
            self.assertIn(name, out, f"/v1/status hides {name!r} from an operator who wants to check the walk")
            self.assertIsNone(out[name])
        self.assertEqual(out["progressive"], {"on": False, "scene_tags": []})


class StandingDrawer:
    """The one worker a walking story leaves standing, answered by hand.

    A chapter cycle asks both walk commands of a real process, but the two helpers under test need only what
    serve/images.py jit_hatch / jit_park / _jit_askable_worker need of a holder: resident, busy, _closed, work, a
    pid, gone(), askable(), send(), wait_for(), close().  `answers` scripts a reply per command; left alone the
    drawer paints one picture per tag it was asked for, from the pinned fork, with no teacher mixed in - which is
    what xmoe_rw's own rerender_chapters_ok row says (jit_image_worker's rerender forces teacher_blend 0.0 and never
    persists, so a re-draw cannot corrupt the weights the next chapter trains on)."""

    def __init__(self, work: Path, answers: dict | None = None, raises: bool = False):
        self.work, self.answers, self.raises = work, dict(answers or {}), raises
        self.resident, self.busy, self._closed = True, False, False
        self.proc = types.SimpleNamespace(pid=424242)
        self.sent: list = []
        self.closes = 0

    def gone(self) -> bool:
        return False

    def askable(self) -> bool:
        return bool(self.resident) and not self.busy and not self._closed

    def send(self, row: dict) -> bool:
        self.sent.append(dict(row))
        return not self._closed

    def wait_for(self, events, timeout: float, cancel=None) -> dict | None:
        if self.raises:
            raise RuntimeError("this drawer broke in the middle of an answer")
        row = self.sent[-1]
        cmd = str(row.get("cmd") or "")
        scripted = self.answers.get(cmd)
        if scripted is not None:
            return dict(scripted) if isinstance(scripted, dict) else scripted
        if cmd == "rerender_chapters":
            images = []
            for tag in [str(t) for t in (row.get("tags") or [])]:
                where = Path(str((row.get("renders") or {}).get(tag) or ""))
                where.parent.mkdir(parents=True, exist_ok=True)
                where.write_bytes(fake_png(64, 64, 7, f"{tag}@{row.get('revision')}"))
                images.append({"tag": tag, "ok": True, "path": str(where), "seed": 7, "teacher_blend": 0.0,
                               "prompt": f"the scene of {tag}", "fork_id": FORK, "cold_slot_keys": list(SLOTS),
                               "cos_cond": 0.9123, "cos_pooled": 0.8642, "delta_cos_cond": 0.9012,
                               "delta_cos_pooled": 0.85, "delta_rel_mse_cond": 0.12})
            return {"event": "rerender_chapters_ok", "cmd": cmd, "ok": bool(images),
                    "revision": str(row.get("revision") or ""), "images": images}
        if cmd == "post_chapter_evolve":
            return {"event": "post_chapter_evolve_ok", "cmd": cmd, "ok": True,
                    "post_chapter": {"ran": True, "steps": 40, "final_target_reached": True,
                                     "reason": "all four cosines cleared the bar"}}
        return {"event": "error", "cmd": cmd, "error": f"this drawer has no {cmd}"}

    def close(self) -> None:
        self.closes += 1
        self._closed = True


class RedrawAndWalk(unittest.TestCase):
    """The two hands of the walk, without a process between them.

    What is asserted is what the reader gets and what the worker was told: one frame per remembered chapter, back in
    the chapter's own slot, with the measured blend and cosines still on it; and, on every way this can fail, no
    frames and a chapter cycle that goes on to hand the tier back - which is the promise the whole feature rests on.
    """

    BASE = "http://127.0.0.1:8002"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.gen = images_api.ImageGen(image_cfg(self.d, gpu_policy="l2_demote"))
        self.gen.jit = images_api.jit_settings(self.gen.cfg)
        self.work = self.d / "drawer"
        self.work.mkdir(parents=True, exist_ok=True)

    def standing(self, answers=None, raises: bool = False) -> StandingDrawer:
        drawer = StandingDrawer(self.work, answers, raises)
        self.gen.jit_holder = drawer
        return drawer

    def redraw(self, revision: str, tags, answers=None, raises: bool = False) -> list:
        self.standing(answers, raises)
        return images_api.jit_progressive_rerender(self.gen, self.gen.cfg, self.gen.jit, {"model": CKPT}, revision,
                                                   tags, self.BASE)

    def test_a_re_draw_asks_for_its_chapters_and_draws_each_into_its_own_file(self):
        drawer = self.standing()
        frames = images_api.jit_progressive_rerender(self.gen, self.gen.cfg, self.gen.jit, {"model": CKPT},
                                                    "rev2", ["ch1", "ch2", "ch3"], self.BASE)
        row = drawer.sent[-1]
        self.assertEqual(row["cmd"], "rerender_chapters")
        self.assertEqual(row["tags"], ["ch1", "ch2", "ch3"])
        self.assertEqual(row["revision"], "rev2")
        # every picture lands in the drawer's own folder, where the next chapter's weights are standing
        self.assertEqual(row["renders"], {tag: str(self.work / f"{tag}-rev2.png") for tag in ("ch1", "ch2", "ch3")})
        self.assertEqual([f["slot"] for f in frames], [0, 1, 2], "a re-draw lost the chapter it belonged to")
        self.assertEqual([f["tag"] for f in frames], ["ch1", "ch2", "ch3"])
        self.assertTrue(all(f["draw"] for f in frames), frames)
        self.assertEqual({f["revision"] for f in frames}, {"rev2"})
        self.assertEqual({f["revision_label"] for f in frames}, {"rev2"})
        self.assertEqual({f["teacher_blend"] for f in frames}, {0.0}, "a shipped picture mixed the teacher into it")
        self.assertEqual({f["fork_id"] for f in frames}, {FORK})
        self.assertEqual({tuple(f["cold_slot_keys"]) for f in frames}, {tuple(SLOTS)})
        urls = [f["url"] for f in frames]
        self.assertEqual(len(set(urls)), 3, "three chapters stored one picture")
        for frame in frames:
            self.assertTrue(frame["url"].startswith(f"{self.BASE}/v1/images/files/"), frame["url"])
            self.assertTrue((self.gen.dir / frame["url"].rsplit("/", 1)[-1]).read_bytes(),
                            "the frame named a file that is not there")
        # the drawer came back idle: the next chapter asks the same worker, it does not plant a second one
        self.assertIs(self.gen.jit_holder, drawer)
        self.assertIs(drawer.busy, False)

    def test_a_chapter_that_failed_keeps_its_frame_and_says_why(self):
        one, two = self.work / "ch1-rev1.png", self.work / "ch3-rev1.png"
        one.parent.mkdir(parents=True, exist_ok=True)
        one.write_bytes(fake_png(64, 64, 7, "ch1@rev1"))
        two.write_bytes(b"")
        frames = self.redraw("rev1", ["ch1", "ch2", "ch3"], answers={
            "rerender_chapters": {"event": "rerender_chapters_ok", "cmd": "rerender_chapters", "ok": False,
                                  "revision": "rev1", "images": [
                                      {"tag": "ch1", "ok": True, "path": str(one), "teacher_blend": 0.0,
                                       "fork_id": FORK, "cold_slot_keys": list(SLOTS)},
                                      {"tag": "ch2", "ok": False,
                                       "error": "this drawer has no scene 'ch2' to draw again"},
                                      # ok but the file is gone: the store is the thing that fails, and it fails
                                      # into this frame rather than out of the chapter cycle
                                      {"tag": "ch3", "ok": True, "path": str(self.work / "vanished.png")}]}})
        self.assertEqual([f["tag"] for f in frames], ["ch1", "ch2", "ch3"])
        self.assertEqual([f["draw"] for f in frames], [True, False, False])
        self.assertEqual(frames[1]["error"], "this drawer has no scene 'ch2' to draw again")
        self.assertIn("could not be stored", frames[2]["error"])
        self.assertNotIn("url", frames[1])
        self.assertEqual(frames[0]["slot"], 0)

    def test_nobody_standing_busy_refused_or_broken_costs_nothing_and_hands_the_drawer_back(self):
        # nothing standing: no command, no frames
        frames = images_api.jit_progressive_rerender(self.gen, self.gen.cfg, self.gen.jit, {"model": CKPT},
                                                    "rev1", ["ch1"], self.BASE)
        self.assertEqual(frames, [])
        # busy: a turn is speaking to it, and a second reader would eat that turn's answer
        drawer = self.standing()
        drawer.busy = True
        self.assertEqual(images_api.jit_progressive_rerender(self.gen, self.gen.cfg, self.gen.jit, {"model": CKPT},
                                                             "rev1", ["ch1"], self.BASE), [])
        self.assertEqual(drawer.sent, [])
        # refused in xmoe_rw's own words (a drawer that never tapped a chapter)
        self.assertEqual(self.redraw("rev1", ["ch1"], answers={"rerender_chapters": {
            "event": "error", "cmd": "rerender_chapters",
            "error": "rerender_chapters: JitWorkerError: needs a session"}}), [])
        # and a drawer that raised: the chapter keeps its picture, and the holder is handed back
        frames = self.redraw("rev1", ["ch1", "ch2"], raises=True)
        self.assertEqual(frames, [])
        held = self.gen.jit_holder
        self.assertIsNotNone(held)
        self.assertIs(held.busy, False)

    def test_the_teaching_pass_hands_over_only_the_caps_the_settings_named(self):
        drawer = self.standing()
        walked = images_api.jit_post_chapter_walk(self.gen, self.gen.cfg, self.gen.jit, {"model": CKPT})
        row = drawer.sent[-1]
        self.assertEqual(row["cmd"], "post_chapter_evolve")
        for wire in ("budget_s", "max_steps", "target_score", "rel_mse_ceiling"):
            self.assertNotIn(wire, row, f"a settings file that never named a cap still sent {wire!r}")
        self.assertIs(walked["final_target_reached"], True)
        self.assertEqual(walked["steps"], 40)
        capped = images_api.jit_settings({"xmoe_rw_post_chapter_budget_s": 30, "xmoe_rw_post_chapter_max_steps": 12,
                                          "xmoe_rw_final_target_score": 0.95,
                                          "xmoe_rw_post_chapter_rel_mse_ceiling": 0.2})
        drawer2 = self.standing()
        images_api.jit_post_chapter_walk(self.gen, self.gen.cfg, capped, {"model": CKPT})
        over = drawer2.sent[-1]
        self.assertAlmostEqual(over["budget_s"], 30.0)
        self.assertEqual(over["max_steps"], 12)
        self.assertAlmostEqual(over["target_score"], 0.95)
        self.assertAlmostEqual(over["rel_mse_ceiling"], 0.2)
        # an answer that carries no walk row is the {} of a cycle that already shipped its chapters
        self.assertEqual(self.walk(answers={"post_chapter_evolve": {"event": "post_chapter_evolve_ok",
                                                                   "cmd": "post_chapter_evolve", "ok": True}}), {})
        self.assertEqual(self.walk(raises=True), {})
        self.assertEqual(self.walk(nobody=True), {})

    def walk(self, answers=None, raises: bool = False, nobody: bool = False) -> dict:
        if not nobody:
            self.standing(answers, raises)
        return images_api.jit_post_chapter_walk(self.gen, self.gen.cfg, self.gen.jit, {"model": CKPT})

    def test_four_chapters_ship_ten_revisions_and_a_final_four_on_one_fork(self):
        self.standing()
        seen, total = [], 0
        for index in range(1, 5):
            tags = [f"ch{n}" for n in range(1, index + 1)]
            frames = images_api.jit_progressive_rerender(self.gen, self.gen.cfg, self.gen.jit, {"model": CKPT},
                                                        f"rev{index}", tags, self.BASE)
            self.assertEqual(len(frames), index, f"chapter {index} drew the wrong number of revisions")
            total += len(frames)
            seen.extend(frames)
        self.assertEqual(total, 10, "1 + 2 + 3 + 4 is the revision history the page shows")
        self.assertEqual([f["revision"] for f in seen].count("rev4"), 4)
        # one painter for the whole book: no teacher blend on any frame, and the same pair of hands throughout
        self.assertEqual({f["teacher_blend"] for f in seen}, {0.0})
        self.assertEqual({f["fork_id"] for f in seen}, {FORK})
        self.assertEqual({tuple(f["cold_slot_keys"]) for f in seen}, {tuple(SLOTS)})
        walked = images_api.jit_post_chapter_walk(self.gen, self.gen.cfg, self.gen.jit, {"model": CKPT})
        self.assertIs(walked["final_target_reached"], True)
        final = images_api.jit_progressive_rerender(self.gen, self.gen.cfg, self.gen.jit, {"model": CKPT},
                                                   "final", ["ch1", "ch2", "ch3", "ch4"], self.BASE)
        self.assertEqual(len(final), 4)
        self.assertEqual({f["revision"] for f in final}, {"final"})
        self.assertEqual(len(seen) + len(final), 14)
        self.assertEqual({f["teacher_blend"] for f in final}, {0.0})
class WalkOverHttp(unittest.TestCase):
    """One four-chapter story over a real socket, drawn by serve/fixtures/fake_jit_worker.py.

    Everything above this class asks a helper a question.  This one asks the whole feature a question, in the order
    a reader experiences it: a story is told, four chapters come out, and each chapter's page is drawn again from
    the weights the walk had reached when the next chapter finished.  The tier mock is the 45-bank arena of
    serve/test_l2_tier, the drawer is a real subprocess running the fixture, and the twelve frames on top of the
    four originals are read off the wire rather than asserted about a thread - which is the only way to know that a
    re-draw reached the reader, in the chapter's own slot, from one fork, without costing a chapter or a promote.

    serve/test_images_jit.py's `probe_stub` is wired by hand here (its HTTP tests build a Service directly, where
    no text-engine probe exists): chapters two, three and four draw through the ordinary pipeline, and that
    pipeline takes its rows from images.tap_probe.  Without it every chapter after the first answers draw=false and
    the walk has only chapter one to re-draw - a harness gap, and exactly the one this class would otherwise
    measure as a missing feature.

    The control beside it is the same story with the switch unsaid: four pictures, twelve frames fewer, and no
    walk command in the drawer's ledger at all.  That is the byte-for-byte promise, not a degraded mode.

        python -m unittest serve.test_images_progressive_rerender -v
    """

    ON = {"backend": images_api.JIT_RUNNER, "model": CKPT, "seed": 7, "steps": 4, "max_images": 4,
          "chapter_cycle": True, "progressive_rerender": True, "response_format": "b64_json"}
    OFF = {"backend": images_api.JIT_RUNNER, "model": CKPT, "seed": 7, "steps": 4, "max_images": 4,
           "chapter_cycle": True, "response_format": "b64_json"}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        self.httpd = None
        self.svc = None
        self.said: list = []
        self.start(True)

    def retire_drawer(self) -> None:
        """A worker the server left standing is the server's to hang up on: it survives the folder it drew into,
        and the next test must not adopt it."""
        gen = getattr(self, "svc", None)
        gen = getattr(gen, "images", None)
        holder = getattr(gen, "jit_holder", None)
        if holder is not None:
            images_api.jit_retire(holder)
            gen.jit_holder = None

    def tearDown(self):
        self.retire_drawer()
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None

    def start(self, walk: bool) -> None:
        """A server, a tier, a drawer, and the one question the story will be asked.

        The background strategy is on purpose: a walking story is one long conversation with one standing worker,
        and the drawer has to still be standing - and still holding chapter one's fork - when chapter four's
        re-draw is asked of it.  `walk` only moves the switch on the request, so the two tests below differ in
        exactly one word."""
        self.retire_drawer()
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
        self.engine = GrownEngine(ByteTokenizer(), SCRIPT)
        tok = getattr(self.engine, "tok", None) or ByteTokenizer()
        self.engine.loaded = True
        self.svc = Service(self.engine, tok, ChatTemplate(TEMPLATE))
        cfg = jit_cfg(self.d)
        cfg["xmoe_rw_evolve_strategy"] = images_api.JIT_STRATEGY_BACKGROUND
        self.svc.images = images_api.ImageGen(cfg)
        probe_stub(self.svc.images)
        self.svc.images._say = lambda line: self.said.append(str(line))
        self.httpd = serve(self.svc, port=0)
        self.walk = walk

    def story(self, options: dict) -> tuple:
        """The one ask of the whole test: write the book, one illustration per chapter, and stream it."""
        body = {"messages": [{"role": "user", "content": "四章の物語を書いて、各章に一枚ずつ絵を添えて"}],
                "auto_image": True, "stream": True, "max_tokens": 800, "image_options": dict(options)}
        connection = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=240)
        try:
            connection.request("POST", CHAT, json.dumps(body), {"Content-Type": "application/json"})
            reply = connection.getresponse()
            raw, status = reply.read(), reply.status
        finally:
            connection.close()
        self.assertEqual(status, 200, raw[:400])
        frames = [f for f in raw.decode().split("\n\n") if f]
        payloads = [json.loads(f.partition("data: ")[2]) for f in frames if f.startswith("data: ")
                    and not f.endswith("[DONE]")]
        return payloads, frames

    # --------------------------------------------------------------------------- what the drawer was told
    @contextlib.contextmanager
    def watched(self, mock_row: dict | None = None):
        """Watch the standing drawer: every command it accepted, in order.

        The three names live until the test ends, not until the request does - a chapter cycle opens its worker on
        a thread of its own, and a recording window that shuts with the answer loses commands that were always
        going to arrive."""
        handle, where = tempfile.mkstemp(prefix="walk-calls-", suffix=".jsonl", dir=str(self.d))
        os.close(handle)
        over = {fake_jit.CALLS: where}
        if mock_row is not None:
            over[fake_jit.MOCK] = json.dumps(mock_row)

        def commands(want: int = 0) -> list:
            until, rows = time.monotonic() + 30.0, []
            while True:
                rows = [json.loads(line) for line in Path(where).read_text(encoding="utf-8").splitlines()
                        if line.strip()]
                if len(rows) >= max(1, want) or time.monotonic() > until:
                    return rows
                time.sleep(0.05)

        held = getattr(self, "_watch_held", None)
        if held is None:
            held = self._watch_held = {}
            self.addCleanup(self._watch_release)
        for name, value in over.items():
            held.setdefault(name, os.environ.get(name))
            os.environ[name] = value
        yield commands

    def _watch_release(self) -> None:
        for name, value in (getattr(self, "_watch_held", None) or {}).items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        self._watch_held = {}

    @staticmethod
    def by_revision(rows: list) -> dict:
        """The revision frames grouped by their label, in the order the reader received them."""
        groups: dict = {}
        for row in rows:
            groups.setdefault(str(row.get("revision")), []).append(row)
        return groups

    # -----------------------------------------------------------------------------------------------------
    def test_a_walking_story_ships_four_chapters_then_ten_revisions_and_a_final_four(self):
        with self.watched() as commands:
            payloads, frames = self.story(self.ON)
        # the story reached its reader whole: one outline ask plus four chapters, one [DONE], every chapter's words
        self.assertEqual(frames.count("data: [DONE]"), 1, frames[-3:])
        self.assertEqual(self.engine.calls, 5, self.engine.calls)
        words = "".join(str((p.get("choices") or [{}])[0].get("delta", {}).get("content", "")) for p in payloads)
        for line in ("Chapter one.", "Chapter two.", "Chapter three.", "Chapter four."):
            self.assertIn(line, words, "the walk cut the story short")
        rows = pictures_in(payloads)
        originals = [row for row in rows if not row.get("revision")]
        revisions = [row for row in rows if row.get("revision")]
        # four originals, one per chapter, in the slots the markers were announced with
        self.assertEqual(len(originals), 4, [row.get("error") for row in originals])
        self.assertTrue(all(row.get("draw") for row in originals), [row.get("error") for row in originals])
        self.assertEqual(sorted(int(row["slot"]) for row in originals), [0, 1, 2, 3])
        # 1 + 2 + 3 + 4 revisions, then four more drawn from what the after-chapters walk reached: fourteen
        self.assertEqual(len(revisions), 14, [row.get("revision") for row in revisions])
        groups = self.by_revision(revisions)
        self.assertEqual({label: len(groups[label]) for label in groups},
                         {"rev1": 1, "rev2": 2, "rev3": 3, "rev4": 4, "final": 4})
        # every revision drew, landed in its chapter's own slot, and was drawn by one painter on one fork
        self.assertTrue(all(row.get("draw") for row in revisions), [row.get("error") for row in revisions])
        self.assertEqual({float(row["teacher_blend"]) for row in revisions}, {0.0})
        # one painter for the whole book: one fork on all fourteen frames, and the eight seats chapter one learned
        # on - which is xmoe_rw's progressive_pin.json seen from the socket, because a re-draw of chapter one is
        # only "chapter one with what it has learned" while the fork and the seats are the ones it learned on.
        pinned = {str(row.get("fork_id") or "") for row in revisions}
        self.assertEqual(len(pinned), 1, [row.get("fork_id") for row in revisions])
        self.assertTrue(pinned.pop(), "a revision was drawn by no fork at all")
        self.assertEqual({tuple(row.get("cold_slot_keys") or []) for row in revisions}, {COLD_PAIR},
                         "a revision was drawn on seats some other chapter picked")
        for label, count in (("rev1", 1), ("rev2", 2), ("rev3", 3), ("rev4", 4), ("final", 4)):
            self.assertEqual([row["tag"] for row in groups[label]], [f"ch{n}" for n in range(1, count + 1)],
                             f"{label} re-drew the wrong chapters")
            self.assertEqual([int(row["slot"]) for row in groups[label]], list(range(count)),
                             f"{label} landed outside its chapters' slots")
            for row in groups[label]:
                self.assertIn("url", row, f"{label} handed the reader a frame with no picture")
                self.assertEqual(row["revision_label"], label)
        # what the drawer was asked, in order: one re-draw per chapter boundary, then the teaching pass, then the
        # last four - and neither of the two commands closing the turn it belongs to
        asked = commands(want=6)
        seated = [row for row in asked if row.get("cold_experts")]
        self.assertTrue(seated, "no command of the story carried the seats it grew on")
        self.assertEqual(spoken(seated[0]["cold_experts"]), COLD_PAIR,
                         "the walk drew on seats other than the ones the first chapter was taught on")
        names = [str(row.get("cmd") or "") for row in asked]
        self.assertEqual(names.count("rerender_chapters"), 5, names)
        self.assertEqual(names.count("post_chapter_evolve"), 1, names)
        redrawn = [row for row in asked if row.get("cmd") == "rerender_chapters"]
        self.assertEqual([str(row.get("revision")) for row in redrawn], ["rev1", "rev2", "rev3", "rev4", "final"])
        self.assertEqual([[str(t) for t in (row.get("tags") or [])] for row in redrawn],
                         [[f"ch{n}" for n in range(1, count + 1)] for count in (1, 2, 3, 4, 4)])
        for row in redrawn:
            renders = row.get("renders") or {}
            self.assertEqual(sorted(renders), sorted(row["tags"]), "a chapter was asked for with nowhere to land")
            for tag, where in renders.items():
                self.assertTrue(Path(str(where)).name.startswith(f"{tag}-"), f"{tag} was told to land elsewhere")
        # and the two commands are request-only: nothing of the walk reached the worker's own configuration
        self.assertNotIn("final_target_score", asked[0], "a request key was sent as configuration")
        # the log the operator reads says the same thing the socket said
        for needle in ("phase=rerender revision=rev1", "phase=rerender revision=final", "phase=post_chapter"):
            self.assertTrue(any(needle in line for line in self.said),
                            f"the chapter log never said {needle!r}: {self.said}")
        # the spare card is whole again, one balanced staircase for the whole book, and every hand-back was the
        # cheap one.  Five round trips rather than the off story's four: a walking chapter boundary that nobody is
        # standing in borrows the room itself (serve/server.py walk_room_open), which is the one thing that keeps
        # a re-draw off a card whose banks all came back up between two chapters -- verify_c46_20261216_194128.
        wait_tier_back(self.engine)
        self.assertEqual([a[0] for a in self.engine.asks], ["demote", "promote"] * 5, self.engine.asks)
        self.assertEqual(self.engine.modes, ["empty"] * 5, self.engine.modes)

    def test_every_revision_and_the_teaching_pass_are_asked_while_the_tier_is_down(self):
        """A re-draw asked of a card with every bank resident is no re-draw at all: 194128 proves it.

        That box promoted chapter one's banks the moment its lesson closed (server_8002.log:203), the synthesis
        turn errored one line later (:204), and rev1 went in on 132 MiB free: OutOfMemoryError, frames=0 for
        chapter one (:205) and for every chapter after it (:282, :347, :420, :422).  The ledger can only say
        "balanced" after the fact, so this test asks the question at the moment it matters: it wraps the two hands
        serve uses (serve/images.py jit_progressive_rerender / jit_post_chapter_walk) and records, on the way in,
        what the tier was and which ask was the newest.  Every one of the five re-draws and the teaching pass must
        be standing inside a step-down that has not been answered yet - newest ask "demote", state not "active" -
        and all of them together may cost exactly one staircase, because the walk returns the room once and the
        chapter boundary never promotes twice.

        Recorded through the module attribute, which is how server.py reads it at call time, so the wrapper is the
        real hand with one note taken on the way through: what the drawer receives down the pipe is untouched."""
        self.start(True)
        real_redraw, real_teach = images_api.jit_progressive_rerender, images_api.jit_post_chapter_walk
        seen: list = []

        def spy(which: str, hand):
            def wrapped(*args, **kwargs):
                seen.append((which, str(args[4]) if which == "rerender_chapters" else "",
                             self.engine.state, [a[0] for a in self.engine.asks]))
                return hand(*args, **kwargs)
            return wrapped

        with self.watched() as commands:
            with mock.patch.object(images_api, "jit_progressive_rerender",
                                   spy("rerender_chapters", real_redraw)), \
                 mock.patch.object(images_api, "jit_post_chapter_walk", spy("post_chapter_evolve", real_teach)):
                payloads, frames = self.story(self.ON)
            asked = commands(want=6)
        # the walk ran, and it ran the whole way: four revisions, the teaching pass, then the last four
        self.assertEqual([row[0] for row in seen],
                         ["rerender_chapters"] * 4 + ["post_chapter_evolve", "rerender_chapters"], seen)
        self.assertEqual([row[1] for row in seen][:4], ["rev1", "rev2", "rev3", "rev4"], seen)
        self.assertEqual(seen[-1][1], "final", seen)
        for which, revision, state, asks in seen:
            self.assertNotEqual(state, "active", f"{which} {revision!r} was asked of a card with its banks up: {asks}")
            self.assertEqual(asks[-1], "demote", f"{which} {revision!r} walked after the promote: {asks}")
        # the drawer got the same commands it always got, notes or no notes
        names = [str(row.get("cmd") or "") for row in asked]
        self.assertEqual(names.count("rerender_chapters"), 5, names)
        self.assertEqual(names.count("post_chapter_evolve"), 1, names)
        # and the room the walk borrowed came home: one staircase, all of it the cheap promote
        wait_tier_back(self.engine)
        asks = [a[0] for a in self.engine.asks]
        self.assertEqual(asks, ["demote", "promote"] * (len(asks) // 2), self.engine.asks)
        self.assertEqual(self.engine.modes, ["empty"] * len(self.engine.modes), self.engine.modes)
        self.assertEqual(asks.count("promote"), 5, self.engine.asks)

    def test_the_same_story_with_the_switch_unsaid_ships_four_pictures_and_nothing_else(self):
        """Off is the chapter cycle that ran before the walk existed: four pictures, no re-draw, same tier ledger.

        Nothing here is asked of the drawer that a checkout from last month would not have understood, and the
        twelve extra frames are simply absent rather than empty - which is what lets the page keep showing one
        picture per chapter when its toggle is off."""
        self.start(False)
        with self.watched() as commands:
            payloads, frames = self.story(self.OFF)
        self.assertEqual(frames.count("data: [DONE]"), 1, frames[-3:])
        self.assertEqual(self.engine.calls, 5, self.engine.calls)
        rows = pictures_in(payloads)
        self.assertEqual(len(rows), 4, [row.get("error") for row in rows])
        self.assertTrue(all(row.get("draw") for row in rows), [row.get("error") for row in rows])
        self.assertEqual([row for row in rows if row.get("revision")], [], "the walk ran with the switch unsaid")
        asked = commands(want=4)
        names = [str(row.get("cmd") or "") for row in asked]
        for cmd in ("rerender_chapters", "post_chapter_evolve"):
            self.assertNotIn(cmd, names, f"{cmd} was asked of a drawer on a story that never asked to walk")
        self.assertFalse(any("phase=rerender" in line or "phase=post_chapter" in line for line in self.said),
                         f"the log announced a walk that did not run: {self.said}")
        wait_tier_back(self.engine)
        self.assertEqual([a[0] for a in self.engine.asks], ["demote", "promote"] * 4, self.engine.asks)
        self.assertEqual(self.engine.modes, ["empty"] * 4, self.engine.modes)
