"""A guide that teaches reading, a factor that cannot be a kernel, a second chance.

Three things the real 8002 box asked for, none of them SDXL-specific.

* the reading guides.  A self-written adapter and a self-written lesson are both
  guesses read out of a header portrait, and a smaller vessel guessing them needs
  the *method* spelled out: how a shape is read, and which reading is a trap.
  What the guides must not do is quote an answer -- a guide that names a family or
  a constant stops teaching and starts cheating, because the next checkpoint is
  blind again.  So the tests below scan both guides, and the pages they are spliced
  into, for every number a portrait was supposed to yield;
* the geometry gate.  The box was handed ``conv_out.weight``'s 3x3 kernel as the
  spatial downsample factor, the verifier smiled at it, and the UNet refused
  ``skip resolution (171, 171) != hidden (172, 172)`` -- an HTTP 500.  A spatial
  factor is ``2 ** num_down_stages``, so an odd one is refused in the child
  process, by the handle and on every cached file written before the gate existed.
  The refusal says *power of two, not a kernel size*; it never says the number the
  model should have answered, because that would be the same cheating in reverse;
* the second chance.  In ``"auto"`` a misread that only shows up once the tensors
  are real is the engine's problem, not the picture's: the turn is retried once
  without the adapter, and the reason is left in ``notes`` and ``render["adapter"]``
  where an operator reads it.  ``"require"`` asked for the adapter by name, so it
  keeps its failure.

Everything runs with ``CUDA_VISIBLE_DEVICES=""``: no card, no server, no download.
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from test_adapter_synth import GOOD, ScriptedLlm, tiny_checkpoint
from test_commit29_llm_patience_and_compact_lessons import heavy_page, real_shaped_bank
from test_jit_synthesis_session import config as session_config
from test_jit_synthesis_session import tiny_unet_loader as session_unet_loader
from test_jit_synthesis_session import tap as session_tap
from test_warm_fork_and_distill_synth import StateDirCase
from xmoe_rw import adapter_synth as A
from xmoe_rw import distill_synth as DS
from xmoe_rw import jit_synthesis as J
from xmoe_rw import reading_guide as G
from xmoe_rw.loaders import sdxl_runtime as R

#: every number or name that would hand the model an answer it was supposed to
#: read out of the portrait itself
ANSWERS = (
    "0.00085", "0.012", "0.99915", "0.00466", "0.13025", "scaled_linear",
    "SDXL", "sdxl", "Illustrious", "illustrious", "2048", "1280", "768",
    "conv_out",
)

#: the answer the real box was given: a 3x3 kernel width, read as a spatial factor
KERNEL_WIDTH = GOOD.replace('"vae_down_factor": 8,', '"vae_down_factor": 3,')

#: a guide must stay out of a small vessel's way
ADAPTER_GUIDE_MAX_CHARS = 1400
DISTILL_GUIDE_MAX_CHARS = 1000
#: and the whole lesson page must stay under two thousand tokens
LESSON_PAGE_MAX_CHARS = 8000


class GuideShapeTest(StateDirCase):
    """The guides teach reading; they do not hand over the answer."""

    def test_neither_guide_names_a_model_or_hands_over_a_constant(self) -> None:
        for name in ("ADAPTER_READING_GUIDE", "DISTILL_READING_GUIDE"):
            page = getattr(G, name)
            for answer in ANSWERS:
                self.assertNotIn(answer, page, msg=f"{answer!r} leaked into {name}")

    def test_both_guides_stay_short_enough_for_a_small_vessel(self) -> None:
        adapter = G.ADAPTER_READING_GUIDE
        distill = G.DISTILL_READING_GUIDE
        self.assertLessEqual(len(adapter), ADAPTER_GUIDE_MAX_CHARS,
                             msg=f"the adapter guide grew to {len(adapter)} characters")
        self.assertLessEqual(len(distill), DISTILL_GUIDE_MAX_CHARS,
                             msg=f"the lesson guide grew to {len(distill)} characters")
        # short, but not a stub: each one has to carry the readings it exists for
        self.assertGreaterEqual(len(adapter), 600, msg="the adapter guide went thin")
        self.assertGreaterEqual(len(distill), 500, msg="the lesson guide went thin")

    def test_the_guides_are_plain_ascii_english(self) -> None:
        for name in ("ADAPTER_READING_GUIDE", "DISTILL_READING_GUIDE"):
            page = getattr(G, name)
            odd = sorted({ch for ch in page if ord(ch) > 127})
            self.assertEqual([], odd, msg=f"{name} carries {odd}")

    def test_the_adapter_page_carries_the_adapter_guide(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c33-portrait-")
        summary = A.inspect_checkpoint_summary(
            tiny_checkpoint(tmp, name="guide-check.safetensors"))
        page = "\n".join(str(row.get("content") or "")
                         for row in A.build_messages(summary))
        self.assertIn(G.ADAPTER_READING_GUIDE, page)
        for answer in ANSWERS:
            self.assertNotIn(answer, G.ADAPTER_READING_GUIDE)

    def test_the_lesson_page_carries_the_lesson_guide(self) -> None:
        page = "\n".join(str(row.get("content") or "")
                         for row in DS.build_recipe_messages(heavy_page(real_shaped_bank())))
        self.assertIn(G.DISTILL_READING_GUIDE, page)

    def test_the_lesson_page_still_fits_a_small_window(self) -> None:
        messages = DS.build_recipe_messages(heavy_page(real_shaped_bank()))
        total = sum(len(str(row.get("content") or "")) for row in messages)
        self.assertLessEqual(total, LESSON_PAGE_MAX_CHARS,
                             msg=f"the lesson prompt grew to {total} characters")
        self.assertLessEqual(total // 4, LESSON_PAGE_MAX_CHARS // 4)

    def test_the_guides_teach_how_and_never_what(self) -> None:
        adapter = G.ADAPTER_READING_GUIDE
        for principle in ("[out_ch, in_ch, kH, kW]", "NEVER a spatial factor",
                          "2 ** num_down_stages", "to_k / to_v", "running product",
                          "60-120 lines"):
            self.assertIn(principle, adapter, msg=f"{principle!r} missing from the adapter guide")
        distill = G.DISTILL_READING_GUIDE
        for principle in ("scale-aware", ".detach()", "compute_distill_loss",
                          "init_bridge_from_pair", "80-140 lines"):
            self.assertIn(principle, distill, msg=f"{principle!r} missing from the lesson guide")

    def test_rewriting_a_guide_never_rekeys_a_cache(self) -> None:
        """The guides are prose: they may be re-taught without orphaning a cache."""
        tmp = self.state_dir(prefix="xmoe-c33-keys-")
        ckpt = tiny_checkpoint(tmp, name="guide-check.safetensors")
        page = heavy_page(real_shaped_bank())
        before = (A.checkpoint_fingerprint(ckpt), DS.recipe_fingerprint(page))
        with mock.patch.object(G, "ADAPTER_READING_GUIDE", "read the portrait, nothing else\n"), \
                mock.patch.object(G, "DISTILL_READING_GUIDE", "read the snapshot, nothing else\n"):
            after = (A.checkpoint_fingerprint(ckpt), DS.recipe_fingerprint(page))
        self.assertEqual(before, after)


class GeometryGateTest(StateDirCase):
    """A spatial factor is a stage count; a convolution span is not."""

    def portrait(self, tmp: Path) -> Dict[str, Any]:
        return A.inspect_checkpoint_summary(
            tiny_checkpoint(tmp, name="geometry-check.safetensors"))

    def describe(self, **kw: Any) -> Dict[str, Any]:
        base = {
            "architecture": "unknown", "in_channels": 4, "vae_down_factor": 8,
            "vae_scaling_factor": 0.1, "ctx_dim": 1024, "pooled_dim": 512,
            "time_ids_dim": 6, "value_range": "tanh",
        }
        base.update(kw)
        return base

    def test_only_a_whole_power_of_two_is_a_spatial_factor(self) -> None:
        good = [1, 2, 4, 8, 16, 32, 64]
        bad = [3, 5, 0, 6, 7, 9, 12, 128, 256, None, "eight", 2.5, True]
        for value in good:
            self.assertTrue(A.is_power_of_two(value), msg=str(value))
        for value in bad:
            self.assertFalse(A.is_power_of_two(value), msg=str(value))

    def test_a_kernel_width_answered_as_a_spatial_factor_is_refused(self) -> None:
        for factor in (3, 5, 6, 12, 0, 128, None, "3"):
            problems = A.describe_geometry_problems(self.describe(vae_down_factor=factor))
            joined = " ".join(problems)
            self.assertIn("power-of-two spatial", joined, msg=str(problems))
            self.assertIn("convolution kernel size", joined, msg=str(problems))
        self.assertEqual([], A.describe_geometry_problems(self.describe()))

    def test_the_plane_count_and_both_widths_are_checked_too(self) -> None:
        for planes in (0, -4, 2048, 65, None, 4.0, "4"):
            joined = " ".join(A.describe_geometry_problems(self.describe(in_channels=planes)))
            self.assertIn("input planes", joined, msg=str(planes))
        self.assertEqual([], A.describe_geometry_problems(self.describe(in_channels=64)))
        for key in ("ctx_dim", "pooled_dim"):
            for value in (0, -8, None, 1.5, "wide"):
                joined = " ".join(A.describe_geometry_problems(self.describe(**{key: value})))
                self.assertIn("must be a whole width greater than zero", joined,
                              msg=f"{key}={value!r}: {joined}")

    def test_a_refusal_never_hands_over_the_number_it_wanted(self) -> None:
        complaints = list(A.describe_geometry_problems(self.describe(vae_down_factor=3)))
        complaints += A.describe_geometry_problems(
            self.describe(in_channels=512, ctx_dim=0, pooled_dim=None))
        for note in complaints:
            for answer in ANSWERS:
                self.assertNotIn(answer, note, msg=f"{answer!r} leaked into {note!r}")
            # the right factor must not appear as a standalone suggestion either
            self.assertIsNone(re.search(r"(?<![\w.])8(?![\w.])", note), msg=note)

    def test_the_child_refuses_the_file_that_answered_a_kernel_width(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c33-child-")
        self.assertIn('"vae_down_factor": 3,', KERNEL_WIDTH, msg="the fixture did not swap")
        verdict = A.run_isolated_checks(KERNEL_WIDTH, header_summary=self.portrait(tmp))
        self.assertFalse(bool(verdict["ok"]), msg=str(verdict["checks"]))
        named = {str(row.get("name")): row for row in verdict["checks"]}
        self.assertIn("describe_geometry", named)
        self.assertFalse(bool(named["describe_geometry"]["ok"]))
        joined = " ".join(str(item) for item in verdict["errors"])
        self.assertIn("power-of-two spatial", joined)
        for answer in ANSWERS:
            self.assertNotIn(answer, joined, msg=f"{answer!r} leaked into {joined[:400]!r}")

    def test_a_good_file_still_passes_the_new_gate(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c33-good-")
        verdict = A.run_isolated_checks(GOOD, header_summary=self.portrait(tmp))
        self.assertTrue(bool(verdict["ok"]), msg=str(verdict["errors"]))
        named = {str(row.get("name")): row for row in verdict["checks"]}
        self.assertTrue(bool(named["describe_geometry"]["ok"]), msg=str(named["describe_geometry"]))

    def test_the_handle_refuses_a_bad_geometry_when_the_renderer_asks(self) -> None:
        wrong = self.describe(vae_down_factor=3)
        handle = A.AdapterHandle({"describe_model": lambda summary: dict(wrong)},
                                 {"header_summary": {}})
        with self.assertRaises(A.AdapterSynthError) as caught:
            handle.describe()
        message = str(caught.exception)
        self.assertIn("power-of-two spatial", message)
        for answer in ANSWERS:
            self.assertNotIn(answer, message, msg=f"{answer!r} in {message!r}")

    def test_a_cached_file_with_a_bad_factor_is_rewritten_once(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c33-cache-")
        ckpt = tiny_checkpoint(tmp, name="geometry-check.safetensors")
        state = tmp / "state"
        summary = self.portrait(tmp)
        fingerprint = str(summary["fingerprint"])
        A.commit_adapter(state, fingerprint, KERNEL_WIDTH, checkpoint_name="geometry-check")
        cached = A.read_cached_adapter(state, fingerprint)
        self.assertTrue(bool(cached["ok"]), "the file itself still lints and matches")
        complaint = A.cached_describe_complaint(cached["path"], summary)
        self.assertIn("power-of-two spatial", complaint, msg=complaint)
        answer = A.solve_adapter(ckpt, state, mode=A.MODE_AUTO, llm_fn=ScriptedLlm([GOOD]))
        row = answer["row"]
        self.assertTrue(bool(row["used"]), msg=str(row))
        self.assertEqual(A.SOURCE_SYNTHESIZED, row["source"], msg=str(row))
        self.assertEqual(1, int(row["llm_calls"]))
        joined = " ".join(str(item) for item in row["attempts"][0]["errors"])
        self.assertIn("geometry gate", joined, msg=str(row["attempts"]))
        # and the rewritten file is now free: no more LLM on the next turn
        again = A.solve_adapter(ckpt, state, mode=A.MODE_AUTO, llm_fn=ScriptedLlm([]))
        self.assertEqual(A.SOURCE_CACHE, again["row"]["source"], msg=str(again["row"]))


class BrokenAdapterSecondChanceTest(StateDirCase):
    """A verified adapter that breaks on real tensors may be stepped aside once."""

    def session(self, tmp: Path, mode: str) -> Any:
        ckpt = tiny_checkpoint(tmp, name="fallback-check.safetensors")
        return J.JitSynthesisSession(
            session_config(tmp, checkpoint=str(ckpt), adapter_mode=mode),
            unet_loader=session_unet_loader,
            adapter_llm_fn=ScriptedLlm([GOOD]),
        )

    def boom(self, hits: Dict[str, int]):
        def blow(self, *args: Any, **kwargs: Any) -> Any:
            hits["extra_cond"] += 1
            raise R.RuntimeLoadError("skip resolution (17, 17) != hidden (18, 18)")

        return blow

    def phase_a(self, session: Any) -> None:
        """No vessel draws before it has finished reading itself."""
        session.start_pre_evolve(session_tap(16), "a red fox at dusk", threaded=False)
        session.finish_evolve(session_tap(6, seed=9), "a red fox at dusk")

    def test_auto_retries_once_without_the_adapter_and_says_why(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c33-auto-")
        session = self.session(tmp, "auto")
        self.phase_a(session)
        hits = {"extra_cond": 0}
        with mock.patch.object(A.AdapterHandle, "extra_cond", self.boom(hits)):
            report = session.render(out_png=str(tmp / "second-chance.png"))
        png = report["png"]
        self.assertTrue(bool(png["ok"]), msg=str(png))
        self.assertTrue(Path(str(tmp / "second-chance.png")).is_file())
        self.assertEqual(1, hits["extra_cond"], "the retried turn must not consult it again")
        self.assertIsNone(session._adapter)
        self.assertTrue(bool(session._adapter_retried))
        row = report["render"]["adapter"]
        self.assertFalse(bool(row["used"]), msg=str(row))
        self.assertEqual(A.SOURCE_BUILTIN, row["source"], msg=str(row))
        self.assertIn("RuntimeLoadError", str(row.get("error") or ""), msg=str(row))
        self.assertIn("skip resolution", str(row.get("error") or ""), msg=str(row))
        notes = " | ".join(str(item) for item in report["notes"])
        self.assertIn("broke the draw", notes)
        self.assertIn("built-in way", notes)
        # the fingerprint and the file it came from stay where an operator can find them
        self.assertEqual(str(A.checkpoint_fingerprint(tmp / "fallback-check.safetensors")),
                         str(row["fingerprint"]))
        self.assertTrue(str(row["path"]).endswith(A.ADAPTER_FILE), msg=str(row))

    def test_a_second_turn_needs_no_second_retry(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c33-twice-")
        session = self.session(tmp, "auto")
        self.phase_a(session)
        hits = {"extra_cond": 0}
        with mock.patch.object(A.AdapterHandle, "extra_cond", self.boom(hits)):
            session.render(out_png=str(tmp / "one.png"))
            report = session.render(out_png=str(tmp / "two.png"))
        self.assertEqual(1, hits["extra_cond"], msg="the adapter is distrusted for the session")
        self.assertEqual(A.SOURCE_BUILTIN, report["render"]["adapter"]["source"])

    def test_require_keeps_its_failure(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c33-require-")
        session = self.session(tmp, "require")
        self.phase_a(session)
        hits = {"extra_cond": 0}
        with mock.patch.object(A.AdapterHandle, "extra_cond", self.boom(hits)):
            with self.assertRaises(R.RuntimeLoadError):
                session.render(out_png=str(tmp / "named.png"))
        self.assertEqual(1, hits["extra_cond"])

    def test_a_turn_that_never_used_an_adapter_is_not_retried(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c33-off-")
        session = J.JitSynthesisSession(
            session_config(tmp, checkpoint="", adapter_mode="off"),
            unet_loader=session_unet_loader,
            adapter_llm_fn=ScriptedLlm([GOOD]),
        )
        self.phase_a(session)

        def blow(self, *args: Any, **kwargs: Any) -> Any:
            raise R.RuntimeLoadError("nothing was adapted here")

        with mock.patch.object(A.AdapterHandle, "extra_cond", blow):
            report = session.render(out_png=str(tmp / "plain.png"))
        self.assertTrue(bool(report["png"]["ok"]), msg=str(report["png"]))
        self.assertFalse(bool(session._adapter_retried))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
