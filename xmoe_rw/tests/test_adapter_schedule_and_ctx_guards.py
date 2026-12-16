"""A table has to end where a sampler can start, and a width has to be one the
file actually has.

Two ruined pictures on the real 8002 box were refused by nothing.

* the 02:14 run answered ``make_schedule`` with betas from ``1e-4`` to ``2e-2``,
  one per index, accumulated over the whole diffusion.  The table is 1,000
  entries long, falls the whole way, holds 1,000 distinct levels and ends under
  the tail ceiling, so every existing gate waved it -- and the terminal
  ``alpha-bar`` of ``4.04e-5`` reads as a noise standard deviation of ~157, an
  amplitude no latent space lives at.  The draw came back a burned cyan field
  (``final_rms 2.02``);
* the 08:09 run clipped a cosine tail at ``1e-8``.  Same four green checks, and
  a terminus that asks for noise at ``1e4`` -- blue static, ``final_rms 1704``.
  The same run also answered ``ctx_dim = 768``, the vocabulary width of one text
  tower it could see in the portrait, while the backbone's own key projections
  measure their input at 2048; the runtime pushed a narrow context through a wide
  projection and nothing downstream could tell.

Both gates are model-free by construction.  The noise gate reads one number out
of the table itself -- ``sqrt((1 - alpha_bar) / alpha_bar)`` at the terminus --
and asks that it be an ordinary noise level, not one checkpoint's endpoint.  The
width gate reads shapes out of the very header the portrait came from.  Neither
file names an architecture, and neither quotes a trained answer.

Everything runs with ``CUDA_VISIBLE_DEVICES=""``: no card, no server, no real
checkpoint on disk.
"""

from __future__ import annotations

import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch
from safetensors.torch import save_file

from test_adapter_synth import GOOD, tiny_checkpoint
from xmoe_rw import adapter_synth as A

#: an adapter whose only fault is a cosine tail clipped to a rounding error --
#: the 08:09 answer, restated around the good file so nothing else can excuse it
_COSINE_TAIL = '''def make_schedule(num_steps, total_timesteps=1000):
    table = []
    last = int(total_timesteps) - 1
    for index in range(int(total_timesteps)):
        point = float(index) / float(last) if last > 0 else 0.0
        table.append(max(1e-8, math.cos(point * math.pi / 2.0) ** 2))
    return table


'''
_HEAD, _REST = GOOD.split("def make_schedule", 1)
_TAIL = _REST.split("def build_extra_cond", 1)
assert _HEAD and len(_TAIL) == 2, "the good fixture lost the two hooks this joins around"
CLIPPED_TAIL = _HEAD + _COSINE_TAIL + "def build_extra_cond" + _TAIL[1]


def cosine_with_a_clipped_tail(steps: int = 1000, clip: float = 1e-8) -> List[float]:
    """The 08:09 terminus: a cosine walked down to a hard little floor."""
    last = max(1, int(steps) - 1)
    return [max(clip, math.cos((float(index) / last) * math.pi / 2.0) ** 2)
            for index in range(int(steps))]


def linear_betas(start: float, stop: float, steps: int = 1000) -> List[float]:
    """A running product of one beta per index, ramped from ``start`` to ``stop``."""
    table: List[float] = []
    prod = 1.0
    last = max(1, int(steps) - 1)
    for index in range(int(steps)):
        beta = float(start) + (float(stop) - float(start)) * (float(index) / last)
        prod *= (1.0 - beta)
        table.append(prod)
    return table


def scaled_linear_betas(start: float, stop: float, steps: int = 1000) -> List[float]:
    """The same product with the ramp bent through a square root."""
    table: List[float] = []
    prod = 1.0
    last = max(1, int(steps) - 1)
    low, high = math.sqrt(float(start)), math.sqrt(float(stop))
    for index in range(int(steps)):
        point = float(index) / last
        beta = (low + (high - low) * point) ** 2
        prod *= (1.0 - beta)
        table.append(prod)
    return table


def one_deep_cliff(steps: int = 1000, cliff: float = 13.0) -> List[float]:
    """A table that accumulates honestly until its very last entry.

    The terminus stays at an ordinary noise level, so whatever the gate reports
    here can only be the cliff: a tail that was clipped or pasted rather than
    multiplied, caught by shape and not by its endpoint.
    """
    head = 0.13
    table = [1.0 - (1.0 - head) * (float(index) / float(max(1, steps - 2)))
             for index in range(int(steps) - 1)]
    table.sort(reverse=True)
    table.append(table[-1] / float(cliff))
    return table


def wide_checkpoint(tmp: Path, name: str = "wide-backbone.safetensors",
                    context_width: int = 1024) -> Path:
    """A header whose cross-attention input width is measurable, not guessable.

    ``attn2`` changes width, so the width it maps in from is the conditioning
    width; ``attn1`` is square and only ever sees its own block.  The text tower
    carries a third, narrower width that a nervous reader can mistake for the
    answer -- which is exactly what the real box did.
    """
    trunk = "model.diffusion_model.input_blocks.4.attention_blocks."
    save_file(
        {
            trunk + "1.transformer_blocks.0.attn2.to_k.weight":
                torch.zeros(5120, int(context_width)),
            trunk + "1.transformer_blocks.0.attn2.to_v.weight":
                torch.zeros(5120, int(context_width)),
            trunk + "0.transformer_blocks.0.attn1.to_k.weight": torch.zeros(5120, 5120),
            "conditioner.embedders.0.transformer.text_model.embeddings."
            "token_embedding.weight": torch.zeros(4096, 768),
            "first_stage_model.decoder.conv_out.weight": torch.zeros(3, 3, 3, 3),
        },
        str(path := tmp / name),
    )
    return path


class WorkspaceCase(unittest.TestCase):
    def workspace(self) -> Path:
        root = Path(tempfile.mkdtemp(prefix="xmoe-c52-guards-"))
        self.addCleanup(shutil.rmtree, root, True)
        return root


class NoiseTerminusTest(unittest.TestCase):
    """In range, monotone, long enough and distinct is still not reachable."""

    def test_the_arithmetic_is_the_arithmetic(self) -> None:
        self.assertEqual(0.0, A.sigma_from_alpha_bar(1.0))
        self.assertEqual(1.0, A.sigma_from_alpha_bar(0.5))
        self.assertEqual(float("inf"), A.sigma_from_alpha_bar(0.0))
        self.assertEqual(float("inf"), A.sigma_from_alpha_bar(-1.0))
        self.assertEqual(float("inf"), A.sigma_from_alpha_bar(float("nan")))
        self.assertEqual(float("inf"), A.sigma_from_alpha_bar("warm"))
        # the two ends the gate is named after, read back out of the gate itself
        self.assertAlmostEqual(A.SIGMA_MAX_CEILING,
                               A.sigma_from_alpha_bar(1.0 / (1.0 + A.SIGMA_MAX_CEILING ** 2)))
        self.assertAlmostEqual(A.SIGMA_MAX_FLOOR,
                               A.sigma_from_alpha_bar(1.0 / (1.0 + A.SIGMA_MAX_FLOOR ** 2)))

    def test_the_clipped_cosine_tail_that_broke_the_box_is_refused(self) -> None:
        table = cosine_with_a_clipped_tail()
        self.assertEqual([], A.schedule_problems(table, 1000),
                         "every gate that existed let this one through")
        problems = A.schedule_noise_problems(table, 1000)
        self.assertTrue(problems, msg=str(problems))
        joined = " ".join(problems)
        self.assertIn("1e+04", joined, msg=str(problems))
        self.assertIn("clipped", joined)
        # the cliff is a second, independent complaint about the same tail
        self.assertIn("between entry 998 and entry 999", joined)

    def test_the_over_hot_beta_ramp_that_broke_the_other_one_is_refused(self) -> None:
        table = linear_betas(1e-4, 2e-2)
        self.assertEqual([], A.schedule_problems(table, 1000),
                         "a full-length falling product with distinct levels passes the old four")
        problems = A.schedule_noise_problems(table, 1000)
        self.assertTrue(problems, msg=str(problems))
        joined = " ".join(problems)
        self.assertIn("157", joined, msg=str(problems))
        self.assertIn("no sampler starts that far out", joined)
        self.assertNotIn("factor of", joined,
                         "a ramp accumulated one beta at a time has no cliff to report")

    def test_a_refusal_carries_the_measured_numbers_and_no_models_answer(self) -> None:
        for table in (cosine_with_a_clipped_tail(), linear_betas(1e-4, 2e-2)):
            joined = " ".join(A.schedule_noise_problems(table, 1000))
            terminus = table[-1]
            sigma = A.sigma_from_alpha_bar(terminus)
            self.assertIn(f"{terminus:.3g}", joined)
            self.assertIn(f"{sigma:.3g}", joined)
            self.assertIn(f"{1.0 / (1.0 + A.SIGMA_MAX_CEILING ** 2):.3g}", joined)
            for leaked in ("SDXL", "sdxl", "Illustrious", "scaled_linear"):
                self.assertNotIn(leaked, joined, msg=f"{leaked!r} in {joined!r}")
            for answer in ("0.00085", "0.012", "0.99915", "0.00466"):
                self.assertNotIn(answer, joined, msg=f"{answer!r} in {joined!r}")

    def test_the_noise_is_too_shallow_as_well_as_too_deep(self) -> None:
        """A table that stops near 1 keeps the picture it was handed."""
        table = [1.0 - (1.0 - 0.9) * (float(index) / 999.0) for index in range(1000)]
        problems = A.schedule_noise_problems(table, 1000)
        self.assertTrue(problems, msg=str(problems))
        joined = " ".join(problems)
        self.assertIn("cannot destroy the picture", joined)
        self.assertIn(f"{A.sigma_from_alpha_bar(0.9):.3g}", joined)

    def test_an_ordinary_table_passes_and_says_nothing(self) -> None:
        """Ramps of three ordinary shapes, none of them a checkpoint's answer."""
        healthy = (
            scaled_linear_betas(0.00085, 0.012),
            linear_betas(0.00085, 0.012),
            cosine_with_a_clipped_tail(clip=1e-3),
        )
        seen: List[float] = []
        for table in healthy:
            problems = A.schedule_noise_problems(table, 1000)
            sigma = A.sigma_from_alpha_bar(table[-1])
            self.assertEqual([], problems, msg=f"sigma={sigma:.4g} {problems}")
            seen.append(sigma)
        # the band these tables actually sit at, so the bounds above are shown to
        # bracket ordinary diffusions rather than only the two failures
        self.assertLessEqual(5.0, min(seen))
        self.assertGreaterEqual(45.0, max(seen))

    def test_a_probe_is_never_asked_for_a_diffusions_terminus(self) -> None:
        """A 50-entry table cannot promise a starting point, so the gate is quiet."""
        for steps in (1, 4, 50, A.NOISE_GATE_MIN_STEPS - 1):
            table = [1.0] * steps
            table[-1] = 1e-8
            self.assertEqual([], A.schedule_noise_problems(table, steps), msg=str(steps))
        deep = cosine_with_a_clipped_tail(steps=A.NOISE_GATE_MIN_STEPS)
        self.assertTrue(A.schedule_noise_problems(deep, A.NOISE_GATE_MIN_STEPS))
        self.assertEqual([], A.schedule_noise_problems(deep, 4))
        self.assertEqual([], A.schedule_noise_problems(deep, 1000),
                         "a table whose length does not match the diffusion is the "
                         "length gates problem, not this one")

    def test_a_single_deep_cliff_is_named_by_index_at_an_ordinary_terminus(self) -> None:
        table = one_deep_cliff()
        self.assertEqual([], A.schedule_problems(table, 1000))
        self.assertTrue(A.SIGMA_MAX_FLOOR < A.sigma_from_alpha_bar(table[-1])
                        < A.SIGMA_MAX_CEILING)
        problems = A.schedule_noise_problems(table, 1000)
        self.assertEqual(1, len(problems), msg=str(problems))
        self.assertIn("factor of 13", problems[0])
        self.assertIn("between entry 998 and entry 999", problems[0])

    def test_a_table_that_is_not_numbers_makes_no_claim(self) -> None:
        self.assertEqual([], A.schedule_noise_problems([], 1000))
        self.assertEqual([], A.schedule_noise_problems(["warm"] * 1000, 1000))
        self.assertEqual([], A.schedule_noise_problems([float("nan")] * 1000, 1000))


class ContextWidthGateTest(WorkspaceCase):
    """A whole number is not the same thing as a width this checkpoint has."""

    def test_the_portrait_measures_the_width_from_the_header(self) -> None:
        tmp = self.workspace()
        summary = A.inspect_checkpoint_summary(wide_checkpoint(tmp))
        self.assertEqual("model.diffusion_model.", str(summary["unet_prefix"]))
        self.assertEqual([1024], list(summary["cross_attention_widths"]))
        self.assertEqual([1024, 5120], list(summary["projection_input_widths"]))
        self.assertEqual([1024], A.measured_context_widths(summary))

    def test_a_width_the_file_never_shows_is_refused_with_both_numbers(self) -> None:
        tmp = self.workspace()
        summary = A.inspect_checkpoint_summary(wide_checkpoint(tmp))
        problems = A.describe_context_problems({"ctx_dim": 768}, summary)
        self.assertTrue(problems, msg=str(problems))
        joined = " ".join(problems)
        self.assertIn("ctx_dim = 768", joined)
        self.assertIn("1024", joined)
        self.assertIn("to_k / to_v", joined)
        self.assertIn("vocabulary", joined)
        self.assertEqual([], A.describe_context_problems({"ctx_dim": 1024}, summary))

    def test_the_gate_is_a_whole_number_check_before_it_is_a_width_check(self) -> None:
        tmp = self.workspace()
        summary = A.inspect_checkpoint_summary(wide_checkpoint(tmp))
        for unanswered in (None, 0, -1, 1.5, "1024", True):
            self.assertEqual([], A.describe_context_problems({"ctx_dim": unanswered}, summary),
                             msg=str(unanswered))

    def test_a_portrait_that_shows_no_projection_stays_quiet(self) -> None:
        tmp = self.workspace()
        summary = A.inspect_checkpoint_summary(
            tiny_checkpoint(tmp, name="no-projections.safetensors"))
        self.assertEqual([], list(summary["cross_attention_widths"]))
        self.assertEqual([], A.measured_context_widths(summary))
        self.assertEqual([], A.describe_context_problems({"ctx_dim": 768}, summary))
        self.assertEqual([], A.describe_context_problems({"ctx_dim": 768}, None))

    def test_a_square_key_projection_is_only_a_fallback(self) -> None:
        """With no width-changing projection, the wider list answers instead."""
        portrait = {"unet_prefix": "model.diffusion_model.", "projection_input_widths": [5120]}
        self.assertEqual([5120], A.measured_context_widths(portrait))
        self.assertEqual([], A.describe_context_problems({"ctx_dim": 5120}, portrait))
        self.assertTrue(A.describe_context_problems({"ctx_dim": 768}, portrait))

    def test_a_narrow_width_measured_elsewhere_is_still_the_narrow_answer(self) -> None:
        tmp = self.workspace()
        summary = A.inspect_checkpoint_summary(
            wide_checkpoint(tmp, name="narrower.safetensors", context_width=256))
        self.assertEqual([256], A.measured_context_widths(summary))
        self.assertEqual([], A.describe_context_problems({"ctx_dim": 256}, summary))
        self.assertTrue(A.describe_context_problems({"ctx_dim": 2048}, summary))

    def test_a_cached_misread_loses_its_cache_to_the_width_gate(self) -> None:
        tmp = self.workspace()
        path = tmp / "adapter.py"
        path.write_text(GOOD, encoding="utf-8")
        summary = A.inspect_checkpoint_summary(
            wide_checkpoint(tmp, name="cached-misread.safetensors"))
        self.assertIn("ctx_dim = 2048",
                      A.cached_describe_complaint(path, summary),
                      "a cached 2048 in a 1024-wide file must cost a repair round")
        roomy = A.inspect_checkpoint_summary(
            wide_checkpoint(tmp, name="roomy.safetensors", context_width=2048))
        self.assertEqual("", A.cached_describe_complaint(path, roomy))


class IsolatedGuardTest(WorkspaceCase):
    """The child interpreter, not the parent, is where both new faults pay."""

    def portrait(self, tmp: Path, name: str) -> Dict[str, Any]:
        return A.inspect_checkpoint_summary(
            tiny_checkpoint(tmp, name=f"{name}.safetensors"))

    def test_the_good_file_carries_both_new_checks(self) -> None:
        tmp = self.workspace()
        summary = self.portrait(tmp, "guards-good")
        summary["cross_attention_widths"] = [2048]
        verdict = A.run_isolated_checks(GOOD, header_summary=summary)
        self.assertTrue(bool(verdict["ok"]), msg=str(verdict["errors"]))
        named = {str(row.get("name")): row for row in verdict["checks"]}
        self.assertIn("schedule_sigma", named)
        self.assertIn("describe_context", named)
        self.assertTrue(bool(named["schedule_sigma"]["ok"]), msg=str(named["schedule_sigma"]))
        self.assertTrue(bool(named["describe_context"]["ok"]),
                        msg=str(named["describe_context"]))

    def test_the_child_refuses_a_tail_no_sampler_can_start_from(self) -> None:
        tmp = self.workspace()
        verdict = A.run_isolated_checks(CLIPPED_TAIL,
                                        header_summary=self.portrait(tmp, "guards-tail"))
        self.assertFalse(bool(verdict["ok"]), msg=str(verdict["checks"]))
        joined = " ".join(str(item) for item in verdict["errors"])
        self.assertIn("schedule_sigma", joined)
        self.assertIn("1e+04", joined)

    def test_the_child_refuses_a_context_width_the_header_does_not_show(self) -> None:
        tmp = self.workspace()
        summary = self.portrait(tmp, "guards-width")
        summary["cross_attention_widths"] = [1024]
        verdict = A.run_isolated_checks(GOOD, header_summary=summary)
        self.assertFalse(bool(verdict["ok"]), msg=str(verdict["checks"]))
        joined = " ".join(str(item) for item in verdict["errors"])
        self.assertIn("describe_context", joined)
        self.assertIn("ctx_dim = 2048", joined)
        self.assertIn("1024", joined)


if __name__ == "__main__":
    unittest.main()
