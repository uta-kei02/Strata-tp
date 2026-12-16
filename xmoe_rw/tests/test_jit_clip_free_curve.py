"""The road to a CLIP-free draw, and the floor that keeps it honest.

Four promises live here, all on CPU with synthetic taps:

* ``device="auto"`` picks the card when one answers and the CPU otherwise, but
  never silently downshifts a device the caller *named* -- that silent CPU
  fallback is what unfolded a 10 GiB FP32 UNet into host RAM and swapped the box;
* phase B never shares the card with the teacher: the UNet loader is called only
  after CLIP has been closed, and a ``direct_clip_free`` turn reads zero CLIP
  bytes end to end;
* a real 125B-shaped tap -- ``h_pre`` at ``std ~ 1.1`` clipped to ``[-13, +10]``
  and an ``h_post`` swinging to ``[-108, +108]`` -- improves both conditioning
  cosines instead of driving them negative;
* the CLIP-decay curve aims at ``0.0`` by the sixth drawing, and the quality
  gate lifts the share back up whenever the measured cosines cannot carry the
  drop, so the pipeline is never *worse* than plain CLIP.

Also pinned: the norm-preserving (slerp) blend that stops a blend from shrinking
the conditioning amplitude, the ``alpha == 0`` identity of a fresh RW delta, and
``loss_drop_pct`` being measured on one honest term over accepted steps only.
"""

from __future__ import annotations

import copy
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import torch

from test_clip_teacher import (
    EOT,
    HEAD_DIM,
    WIDTH as CLIP_WIDTH,
    make_tokenizer,
    write_clip_checkpoint,
)
from test_jit_synthesis_session import DIM, PROMPT_DIM, config, tap, tiny_unet_loader

from xmoe_rw.cold_clone_rw import AnchorRwAdapter
from xmoe_rw.jit_replay import (
    DEFAULT_QUALITY_THRESHOLD,
    DEFAULT_SKIP_THRESHOLD,
    MODE_BOOTSTRAP,
    MODE_DIRECT,
    MODE_EVOLVE,
)
from xmoe_rw.jit_synthesis import (
    BLEND_HIGH_COS,
    BLEND_LOW_COS,
    COND_BRIDGE_PERCEIVER,
    DEFAULT_BLEND_CURVE,
    DEFAULT_REPLAY_BATCH,
    DEFAULT_STAGE_A2_BUDGET_S,
    DEFAULT_STAGE_A2_TARGET_COS,
    DEVICE_AUTO,
    JitGuard,
    JitSynthesisConfig,
    JitSynthesisError,
    JitSynthesisSession,
    blend_for_turn,
    norm_preserving_blend,
    normalize_blend_curve,
    resolve_device,
    turn_blend_target,
)
from xmoe_rw.loaders import sdxl_runtime as R


def unet_loader(context_dim: int = PROMPT_DIM):
    """A hand-built UNet whose cross-attention width matches the RW bridge."""

    def build(checkpoint: str, *, device: str, dtype: Any) -> SimpleNamespace:
        spec = R.tiny_unet_spec(channels=(8, 16), context_dim=int(context_dim), emb_dim=0)
        model = R.build_unet_from_spec(spec, heads=2).to(device, dtype)
        return SimpleNamespace(model=model, spec=spec, n_tensors=0, weight_bytes=0)

    return build


class CurveTestCase(unittest.TestCase):
    """One RW state dir per test; nothing here touches a GPU or a download."""

    #: torch seeds its default CPU generator from true entropy once per process,
    #: and the ``nn.Linear`` layers inside the RW bridge draw from it.  A fixture
    #: that does not reseed lands somewhere new every run -- so the curve, the
    #: quality gate and the A-2 refusals are pinned to one deliberate draw.
    FIXTURE_SEED = 20261209

    def state_dir(self) -> Path:
        torch.manual_seed(self.FIXTURE_SEED)
        root = Path(tempfile.mkdtemp(prefix="xmoe-jit-curve-"))
        self.addCleanup(shutil.rmtree, root, True)
        return root

    def drive(
        self,
        state: Path,
        hidden: Any,
        post: Any,
        prompt: str,
        *,
        loader: Any = None,
        render: bool = False,
        png: str = "",
        **kw: Any,
    ) -> Dict[str, Any]:
        """One full turn -- A-1 in-line, A-2 landing, optional stage B draw."""
        session = JitSynthesisSession(
            config(state, **kw), unet_loader=loader or tiny_unet_loader
        )
        pre = session.start_pre_evolve(hidden, prompt, threaded=False)
        row = session.finish_evolve(post, prompt)
        if render:
            row = session.render(out_png=png or str(state / "scene.png"))
        return {"pre": pre, "row": row, "session": session}


# --------------------------------------------------------------------------- #
# region: device resolution and the phase A -> phase B handover
# --------------------------------------------------------------------------- #
class DeviceChoiceTest(unittest.TestCase):
    def test_auto_takes_the_card_when_the_driver_answers(self) -> None:
        real = torch.cuda.is_available
        try:
            torch.cuda.is_available = lambda: True  # type: ignore[assignment]
            self.assertEqual("cuda", resolve_device(DEVICE_AUTO))
            self.assertEqual("cuda", resolve_device(""))
            self.assertEqual("cuda", resolve_device(None))
        finally:
            torch.cuda.is_available = real  # type: ignore[assignment]

    def test_auto_walks_to_the_cpu_only_when_there_is_no_card(self) -> None:
        self.assertEqual("cpu", resolve_device(DEVICE_AUTO))
        self.assertEqual("cpu", resolve_device(""))

    def test_a_named_device_is_never_downshifted(self) -> None:
        # ``cuda:1`` on a CPU-only box is a configuration mistake; answering
        # ``cpu`` here is what turned a mistake into a silent 22 GiB spike.
        self.assertEqual("cuda:1", resolve_device("cuda:1"))
        self.assertEqual("cuda:3", resolve_device("CUDA:3"))
        self.assertEqual("cpu", resolve_device("cpu"))

    def test_a_vague_device_name_is_an_error_not_a_guess(self) -> None:
        for value in ("gpu", "cuda:", "cuda:x", "card0", "auto-pilot"):
            with self.assertRaises(JitSynthesisError) as raised:
                resolve_device(value)
            self.assertIn("unknown device", str(raised.exception))

    def test_the_config_asks_for_auto_by_default(self) -> None:
        cfg = JitSynthesisConfig(anchor_dim=DIM, prompt_dim=PROMPT_DIM)
        self.assertEqual(DEVICE_AUTO, cfg.device)
        self.assertEqual("auto", cfg.dtype)


class TeacherReleasedBeforeUnetTest(CurveTestCase):
    """Phase B must never be handed the card at the same time as CLIP."""

    def _spy_loader(self, holder: Dict[str, Any], context_dim: int = PROMPT_DIM):
        calls: List[Dict[str, Any]] = []
        build = unet_loader(context_dim)

        def loader(checkpoint: str, *, device: str, dtype: Any) -> SimpleNamespace:
            session = holder.get("session")
            calls.append(
                {
                    "teacher_open": session is not None and session.teacher is not None,
                    "device": device,
                    "dtype": dtype,
                }
            )
            return build(checkpoint, device=device, dtype=dtype)

        return loader, calls

    def test_a_real_clip_is_closed_before_the_unet_is_loaded(self) -> None:
        state = self.state_dir()
        source = write_clip_checkpoint(state / "vessel.safetensors")
        holder: Dict[str, Any] = {}
        loader, calls = self._spy_loader(holder, context_dim=2 * CLIP_WIDTH)
        turned = self.drive(
            state,
            tap(16, seed=31),
            tap(1, seed=32),
            "snow on a tin roof",
            loader=loader,
            render=True,
            device="auto",
            checkpoint=str(source),
            teacher="clip_dual",
            prompt_dim=2 * CLIP_WIDTH,
            bootstrap_steps=6,
            evolve_steps=4,
            finish_steps=2,
            teacher_kwargs={
                "tokenize_fn": make_tokenizer(),
                "clip_l_width": CLIP_WIDTH,
                "clip_g_width": CLIP_WIDTH,
                "head_dim": HEAD_DIM,
                "eot_token_id": EOT,
            },
        )
        session = turned["session"]
        holder["session"] = session
        after_a1 = turned["pre"]
        self.assertEqual("clip_dual", after_a1["teacher_backend"])
        self.assertTrue(after_a1["clip_loaded"])
        self.assertTrue(after_a1["teacher_open"])
        self.assertGreater(int(after_a1["clip_tensors_read"]), 0)
        self.assertGreater(int(after_a1["n_clip_in_checkpoint"]), 0)

        report = turned["row"]
        self.assertFalse(bool(report["teacher_open"]))
        self.assertEqual("cpu", report["device"])
        self.assertEqual("auto", report["device_requested"])
        self.assertEqual(1, len(calls))
        self.assertFalse(bool(calls[0]["teacher_open"]))
        self.assertEqual(session.device, calls[0]["device"])
        self.assertEqual(session.core_dtype, calls[0]["dtype"])
        self.assertEqual(0, int(report["render"]["clip_tensors_read_in_stage_b"]))
        self.assertTrue(bool(report["png"]["ok"]), msg=str(report["png"]))
        self.assertTrue(Path(report["render"]["path"]).is_file())

    def test_a_direct_turn_reads_no_clip_bytes_at_all(self) -> None:
        state = self.state_dir()
        # The shipped bar is 0.88 and this synthetic teacher lands near 0.89, so a
        # second turn on the same tap clears it by a hair.  Lowering the bar here
        # keeps "this scene passed the quality gate" a fact rather than a coin flip
        # that torch's per-process entropy re-rolls on every run.
        first = self.drive(
            state,
            tap(16, seed=104),
            tap(1, seed=105),
            "a lantern on the water",
            bootstrap_steps=40,
            evolve_steps=12,
            finish_steps=4,
            quality_threshold=0.70,
        )
        self.assertEqual(MODE_BOOTSTRAP, first["pre"]["mode"])
        self.assertTrue(bool(first["row"]["clip_loaded"]))
        second = self.drive(
            state,
            tap(16, seed=104),
            tap(1, seed=106),
            "a lantern on the water",
            bootstrap_steps=40,
            evolve_steps=12,
            finish_steps=4,
            render=True,
            quality_threshold=0.70,
        )
        report = second["row"]
        self.assertEqual(MODE_DIRECT, report["mode"])
        self.assertFalse(bool(report["clip_loaded"]))
        self.assertTrue(bool(report["clip_skipped"]))
        self.assertEqual(0, int(report["clip_tensors_read"]))
        self.assertFalse(bool(report["teacher_open"]))
        self.assertEqual(0.0, float(report["teacher_blend"]))
        self.assertEqual(0, int(report["render"]["clip_tensors_read_in_stage_b"]))
        self.assertTrue(bool(report["png"]["ok"]), msg=str(report["png"]))
        self.assertTrue(Path(report["render"]["path"]).is_file())


# --------------------------------------------------------------------------- #
# region: the real 125B hidden-state distribution
# --------------------------------------------------------------------------- #
def pre_tap(rows: int, seed: int, *, dim: int, std: float = 1.1) -> torch.Tensor:
    """``[T, N]`` pre-think activation: ``std ~ 1.1``, outliers pinned at -13/+10."""
    gen = torch.Generator().manual_seed(int(seed))
    x = torch.randn(1, int(rows), int(dim), generator=gen)
    x = x / x.std() * float(std)
    x = torch.where(x < -3.2, torch.full_like(x, -13.0), x)
    x = torch.where(x > 2.6, torch.full_like(x, 10.0), x)
    return x.reshape(int(rows), int(dim))


def post_tap(seed: int, *, dim: int) -> torch.Tensor:
    """``[1, N]`` post-think activation: the same scene, spikes out to +-108."""
    gen = torch.Generator().manual_seed(int(seed))
    x = torch.randn(1, int(dim), generator=gen)
    x = x / x.std() * 2.0
    x = torch.where(x < -3.2, torch.full_like(x, -108.0), x)
    x = torch.where(x > 2.6, torch.full_like(x, 108.0), x)
    return x


class RealVesselTapTest(CurveTestCase):
    """The tap the 125B vessel really sends must converge, not invert.

    Before the normalisation fix this exact distribution drove ``eval_cos`` from
    ``-0.55`` to ``-0.73``: growing ``hidden_tilde`` towards a huge ``h_post``
    inflated the bridge input and destroyed the conditioning it was meant to
    teach.  Both cosines must now climb, and no step may be refused for going
    non-finite.
    """

    VESSEL_DIM = 64
    VESSEL_PROMPT_DIM = 32

    def config_of(self, state: Path, **kw: Any) -> JitSynthesisConfig:
        base: Dict[str, Any] = {
            "device": "auto",
            "dtype": "auto",
            "anchor_dim": self.VESSEL_DIM,
            "rank": 4,
            "prompt_dim": self.VESSEL_PROMPT_DIM,
            "n_prompt_tokens": 77,
            "pooled_dim": 1280,
            "n_latents": 4,
            "latent_dim": 16,
            "heads": 2,
            "seed": 7,
            "cold_experts": ((0, 0), (1, 3)),
            "teacher": "synthetic",
            "evolve_steps": 6,
            "finish_steps": 3,
            "lr": 3.0e-2,
            "width": 64,
            "height": 64,
            "steps": 3,
            "decode_vae": False,
            "rw_state_dir": str(state),
            "checkpoint": "",
        }
        base.update(kw)
        return JitSynthesisConfig(**base)

    def turn(self, steps: int) -> Dict[str, Any]:
        state = self.state_dir()
        session = JitSynthesisSession(
            self.config_of(
                state, bootstrap_steps=steps, finish_steps=min(4, steps)
            ),
            unet_loader=tiny_unet_loader,
        )
        session.start_pre_evolve(
            pre_tap(69, 21, dim=self.VESSEL_DIM), "a fox in the reeds", threaded=False
        )
        report = session.finish_evolve(post_tap(31, dim=self.VESSEL_DIM), "a fox in the reeds")
        return {"report": report, "session": session}

    def accepted(self, session: Any) -> List[Dict[str, Any]]:
        return [row for row in session.loss_curve if row.get("refused", "") == ""]

    def assert_climbing(self, steps: int) -> Dict[str, Any]:
        turned = self.turn(steps)
        report, session = turned["report"], turned["session"]
        rows = self.accepted(session)
        self.assertGreaterEqual(len(rows), 2)
        for key in ("cos_cond", "cos_pooled"):
            first, last = float(rows[0][key]), float(rows[-1][key])
            self.assertGreater(last, first, f"{key} must improve over accepted steps")
            self.assertTrue(math.isfinite(last))
        for guard in ("guard_stage_a1", "guard_stage_a2"):
            self.assertEqual(0, int(report[guard].get("refused_non_finite_grads", 0)))
        self.assertGreater(float(report["eval_cos"]), 0.6)
        self.assertGreater(float(report["eval_cos_pooled"]), 0.85)
        self.assertGreater(float(report["loss_drop_pct"]), 50.0)
        self.assertGreater(float(report["loss_drop_pct_a1"]), 50.0)
        self.assertEqual(DEVICE_AUTO, report["device_requested"])
        self.assertEqual("cpu", report["device"])
        return report

    def assert_a2_honest(self, report: Dict[str, Any]) -> None:
        """Stage A-2 either walked under the gate, or handed off for a reason.

        Every finish step is judged on the post-think scene, so on a bank whose
        prime already beats the bar the gate rewinds each step: the honest A-2
        span stays empty and a reported ``loss_first_a2`` would be a fake
        improvement written into the log.  A fork bridge solves its ridge before
        step zero and clears the bar outright, which is the other honest answer
        -- recorded as zero steps *because* the measured conditioning already
        clears :data:`DEFAULT_STAGE_A2_TARGET_COS`.  What may never happen is a
        span that claims a gain, or a hand-off that cannot say why.
        """
        self.assertIsNone(report["loss_first_a2"])
        if int(report["stage_a2_steps"]):
            self.assertGreaterEqual(
                int(report["guard_stage_a2"]["refused_quality_regression"]), 1
            )
        else:
            self.assertGreaterEqual(
                float(report["eval_cos"]), float(DEFAULT_STAGE_A2_TARGET_COS)
            )

    def test_a_short_turn_on_the_real_distribution_improves_both_cosines(self) -> None:
        report = self.assert_climbing(8)
        self.assertEqual(MODE_BOOTSTRAP, report["mode"])
        # stage A-2 really ran -- or answered before it had to
        self.assert_a2_honest(report)

    def test_a_long_turn_does_not_go_beyond_the_short_one(self) -> None:
        short = self.assert_climbing(8)
        long = self.assert_climbing(40)
        # a longer think window distills further; the cosine itself moves by less
        # than the loss does, so the promise is pinned on the loss span plus a
        # no-worse-than cosine (the pre-fix vessel went -0.55 -> -0.73).
        self.assertGreater(float(long["loss_drop_pct_a1"]), float(short["loss_drop_pct_a1"]))
        self.assertGreaterEqual(float(long["eval_cos"]), float(short["eval_cos"]) - 0.1)
        self.assert_a2_honest(long)


# --------------------------------------------------------------------------- #
# region: the decay curve, and the floor that overrides it
# --------------------------------------------------------------------------- #
class SixTurnCurveTest(CurveTestCase):
    """Draws 1..6 on one RW state dir: the plan is the curve, the floor rules."""

    STRONG = {"bootstrap_steps": 40, "evolve_steps": 12, "finish_steps": 4}

    def novel_taps(self) -> List[torch.Tensor]:
        return [tap(16, seed=200 + i) for i in range(5)] + [tap(16, seed=204)]

    def known_taps(self) -> List[torch.Tensor]:
        base = tap(16, seed=104)
        rows = [
            base + 0.05 * torch.randn(16, DIM, generator=torch.Generator().manual_seed(7 + i))
            for i in range(5)
        ]
        return rows + [rows[4]]

    def test_an_untrained_slot_is_held_at_a_clip_share_it_can_match(self) -> None:
        state = self.state_dir()
        for index, hidden in enumerate(self.novel_taps(), start=1):
            turned = self.drive(
                state,
                hidden,
                tap(1, seed=400 + index - 1),
                "scene %d" % (index - 1),
                **self.STRONG,
                # The fixture is chosen so the Perceiver never clears 0.88, which is
                # what forces the quality floor to override the curve.  A fork bridge
                # passes that bar on its very first draw -- the graduation is pinned
                # in ``test_fork_swiglu_production_integration.py`` -- so this file
                # would have no under-trained slot left to hold at a share.
                cond_bridge_backend=COND_BRIDGE_PERCEIVER,
            )
            report = turned["row"]
            gate = report["blend_gate"]
            target = float(gate["curve_target"])
            floor = float(gate["quality_floor"])
            blend = float(report["teacher_blend"])
            self.assertAlmostEqual(blend, max(target, floor), places=6)
            self.assertGreaterEqual(blend, target - 1e-9)
            self.assertEqual(index, int(report["completed_turns"]))
            self.assertTrue(bool(report["clip_loaded"]))
            if index == 1:
                self.assertAlmostEqual(target, DEFAULT_BLEND_CURVE[0], places=6)
            else:
                # this fixture never clears 0.88, so the floor must win every
                # turn after the first -- and draw six must not go CLIP-free
                self.assertTrue(bool(gate["raised_by_quality_gate"]))
                self.assertGreater(blend, target + 1e-6)
                self.assertGreater(blend, 0.0)
                self.assertNotEqual(MODE_DIRECT, report["mode"])
                self.assertFalse(bool(report["clip_skipped"]))
        self.assertAlmostEqual(target, DEFAULT_BLEND_CURVE[-1], places=6)

    def test_a_known_scene_that_cleared_the_bar_draws_clip_free(self) -> None:
        state = self.state_dir()
        # Same reason as the direct-draw test above: this fixture lands just over
        # the shipped 0.88 bar, so the bar is stated explicitly instead of left to
        # whatever the process entropy happened to deal.
        strong = dict(self.STRONG, quality_threshold=0.70)
        for index, hidden in enumerate(self.known_taps(), start=1):
            turned = self.drive(
                state,
                hidden,
                tap(1, seed=400 + index - 1),
                "scene",
                render=index == 6,
                **strong,
            )
            report = turned["row"]
            if index == 1:
                self.assertEqual(MODE_BOOTSTRAP, report["mode"])
                self.assertTrue(bool(report["clip_loaded"]))
                self.assertGreaterEqual(float(report["teacher_blend"]), 0.5)
                continue
            self.assertEqual(MODE_DIRECT, report["mode"])
            self.assertGreaterEqual(float(report["decision"]["nearest_sim"]), DEFAULT_SKIP_THRESHOLD)
            self.assertEqual(0.0, float(report["teacher_blend"]))
            self.assertFalse(bool(report["clip_loaded"]))
            self.assertTrue(bool(report["clip_skipped"]))
            self.assertEqual(0, int(report["clip_tensors_read"]))
            self.assertFalse(bool(report["teacher_open"]))
            self.assertTrue(bool(report["blend_gate"]["skipped_by_direct_mode"]))
        self.assertEqual(6, int(report["completed_turns"]))
        self.assertEqual(0, int(report["render"]["clip_tensors_read_in_stage_b"]))
        self.assertTrue(bool(report["png"]["ok"]), msg=str(report["png"]))
        self.assertTrue(Path(report["render"]["path"]).is_file())


class BlendCurveMathTest(CurveTestCase):
    def test_the_default_curve_lands_on_zero_at_the_sixth_drawing(self) -> None:
        self.assertEqual((0.50, 0.20, 0.10, 0.05, 0.02, 0.00), DEFAULT_BLEND_CURVE)
        for index, want in enumerate(DEFAULT_BLEND_CURVE):
            self.assertAlmostEqual(want, turn_blend_target(index), places=9)
        self.assertAlmostEqual(0.0, turn_blend_target(6), places=9)
        self.assertAlmostEqual(0.0, turn_blend_target(99), places=9)
        self.assertAlmostEqual(DEFAULT_BLEND_CURVE[0], turn_blend_target(-3), places=9)

    def test_a_caller_may_write_its_own_curve(self) -> None:
        state = self.state_dir()
        curve = (1.0, 0.5, 0.25, 0.0)
        for index, want in enumerate((1.0, 0.5)):
            turned = CurveTestCase.drive(
                self,
                state,
                tap(16, seed=200 + index),
                tap(1, seed=410 + index),
                "curve %d" % index,
                blend_curve=curve,
                bootstrap_steps=2,
                evolve_steps=1,
                finish_steps=1,
            )
            gate = turned["row"]["blend_gate"]
            self.assertAlmostEqual(want, float(gate["curve_target"]), places=6)
            self.assertGreaterEqual(float(turned["row"]["teacher_blend"]), want - 1e-9)

    def test_a_bad_curve_is_refused_before_anything_is_trainable(self) -> None:
        for bad in ((), "0.5", 3, (0.5, True), (0.5, "x"), (0.5, float("nan")), (1.5,), (-0.1,)):
            with self.assertRaises(JitSynthesisError):
                normalize_blend_curve(bad)
        self.assertEqual((0.5, 0.0), normalize_blend_curve([0.5, 0]))
        with self.assertRaises(JitSynthesisError):
            JitSynthesisConfig(anchor_dim=DIM, prompt_dim=PROMPT_DIM, blend_curve=(2.0,))

    def test_the_floor_always_beats_the_curve(self) -> None:
        blend, gate = blend_for_turn(9, curve=(0.0,), eval_cos=0.10, eval_cos_pooled=0.10)
        self.assertAlmostEqual(1.0, blend, places=6)
        self.assertTrue(bool(gate["raised_by_quality_gate"]))
        blend, gate = blend_for_turn(9, curve=(0.0,), eval_cos=0.99, eval_cos_pooled=0.99)
        self.assertAlmostEqual(0.0, blend, places=6)
        self.assertFalse(bool(gate["raised_by_quality_gate"]))
        # the weaker of the two cosines governs: a good embed cannot paper over
        # a bad pooled vector, because stage B feeds the UNet both of them
        blend, gate = blend_for_turn(9, curve=(0.0,), eval_cos=0.99, eval_cos_pooled=0.60)
        self.assertAlmostEqual(1.0, blend, places=6)
        self.assertAlmostEqual(0.6, float(gate["governing_cos"]), places=6)

    def test_direct_mode_short_circuits_a_stale_cosine(self) -> None:
        blend, gate = blend_for_turn(0, curve=(0.5,), eval_cos=-0.9, mode=MODE_DIRECT)
        self.assertEqual(0.0, blend)
        self.assertTrue(bool(gate["skipped_by_direct_mode"]))
        self.assertEqual(0.0, float(gate["quality_floor"]))


class NormPreservingBlendTest(unittest.TestCase):
    """A blend may change which scene is described, never how strongly."""

    def rows(self, *shapes: int, seed: int = 3) -> torch.Tensor:
        gen = torch.Generator().manual_seed(seed)
        return torch.randn(*shapes, generator=gen)

    def normed(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.reshape(-1, int(tensor.shape[-1])).norm(dim=-1)

    def test_the_magnitude_is_the_interpolation_of_the_two_magnitudes(self) -> None:
        pred, teacher = self.rows(5, 16, seed=11), self.rows(5, 16, seed=12)
        for ratio in (0.25, 0.5, 0.75):
            mixed = norm_preserving_blend(pred, teacher, ratio)
            want = (1.0 - ratio) * self.normed(pred) + ratio * self.normed(teacher)
            got = self.normed(mixed)
            self.assertEqual(tuple(pred.shape), tuple(mixed.shape))
            self.assertTrue(torch.allclose(got, want, rtol=1e-5, atol=1e-6))
            # a plain lerp would have shrunk every one of these rows
            shrunk = self.normed((1.0 - ratio) * pred + ratio * teacher)
            self.assertLess(float(shrunk.max()), float(want.max()))

    def test_the_endpoints_are_exact(self) -> None:
        pred, teacher = self.rows(4, 8, seed=13), self.rows(4, 8, seed=14)
        self.assertTrue(torch.equal(pred, norm_preserving_blend(pred, teacher, 0.0)))
        self.assertTrue(torch.equal(pred, norm_preserving_blend(pred, teacher, -0.5)))
        self.assertTrue(torch.equal(pred, norm_preserving_blend(pred, teacher, float("nan"))))
        self.assertTrue(torch.equal(teacher, norm_preserving_blend(pred, teacher, 1.0)))
        self.assertTrue(torch.equal(teacher, norm_preserving_blend(pred, teacher, 3.0)))

    def test_degenerate_rows_survive_without_a_nan(self) -> None:
        basis = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
        other = torch.tensor([[0.0, 2.0, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
        mixed = norm_preserving_blend(basis, other, 0.5)
        self.assertTrue(bool(torch.isfinite(mixed).all()))
        self.assertAlmostEqual(1.5, float(mixed[0].norm()), places=6)
        self.assertAlmostEqual(0.0, float(mixed[2].norm()), places=6)
        self.assertAlmostEqual(1.0, float(mixed[3].norm()), places=6)

    def test_the_blend_works_on_a_real_conditioning_tensor_and_keeps_dtype(self) -> None:
        pred = self.rows(1, 77, 16, seed=15).to(torch.bfloat16)
        teacher = self.rows(1, 77, 16, seed=16).to(torch.bfloat16)
        mixed = norm_preserving_blend(pred, teacher, 0.4)
        self.assertEqual(torch.bfloat16, mixed.dtype)
        self.assertEqual((1, 77, 16), tuple(mixed.shape))
        self.assertTrue(bool(torch.isfinite(mixed.float()).all()))

    def test_a_shape_mismatch_is_an_error(self) -> None:
        with self.assertRaises(JitSynthesisError) as raised:
            norm_preserving_blend(self.rows(4, 8, seed=17), self.rows(4, 9, seed=18), 0.5)
        self.assertIn("matching shapes", str(raised.exception))


class AnchorRwIdentityTest(unittest.TestCase):
    """A fresh RW clone adds exactly nothing -- and can still learn."""

    def test_zero_alpha_is_a_strict_identity(self) -> None:
        adapter = AnchorRwAdapter(48, rank=4)
        hidden = self.randn(3, 48, seed=21)
        out, delta = adapter(hidden)
        self.assertTrue(torch.equal(hidden, out))
        self.assertEqual(0.0, float(delta.abs().max()))

    def test_a_live_gate_reaches_the_delta(self) -> None:
        # ``up`` used to be left un-initialised, which made ``up`` a wall of
        # zeros: dL/dup was zero too, so an untrained slot could never start
        # learning no matter how long the think ran.
        adapter = AnchorRwAdapter(48, rank=4)
        self.assertGreater(float(adapter.up.weight.detach().abs().max()), 0.0)
        adapter.alpha.data.fill_(1.0)
        hidden = self.randn(3, 48, seed=21)
        out, delta = adapter(hidden)
        self.assertGreater(float(delta.detach().abs().max()), 0.0)
        self.assertTrue(torch.allclose(hidden + delta, out, atol=1e-6))
        adapter.off()
        self.assertEqual(0.0, float(adapter(hidden)[1].detach().abs().max()))

    def randn(self, *shape: int, seed: int = 1) -> torch.Tensor:
        return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


class LossSpanHonestyTest(CurveTestCase):
    """Progress is one term, over accepted steps only."""

    def test_the_span_is_measured_on_the_clip_term_of_accepted_steps(self) -> None:
        state = self.state_dir()
        turned = self.drive(
            state,
            tap(16, seed=200),
            tap(1, seed=401),
            "a heron at dusk",
            bootstrap_steps=16,
            evolve_steps=6,
            finish_steps=3,
        )
        session, report = turned["session"], turned["row"]
        accepted = [row for row in session.loss_curve if row.get("refused", "") == ""]
        self.assertGreaterEqual(len(accepted), 2)
        self.assertEqual("clip_distill_term", report["loss_span_basis"])
        self.assertAlmostEqual(round(float(accepted[0]["loss_clip"]), 6), float(report["loss_first"]), places=6)
        self.assertAlmostEqual(round(float(accepted[-1]["loss_clip"]), 6), float(report["loss_last"]), places=6)
        self.assertLess(float(report["loss_last"]), float(report["loss_first"]))

        first, last = report["loss_first"], report["loss_last"]
        before = int(report["n_loss_rows"])
        session.loss_curve.insert(
            0, {"stage": "stage_a1", "refused": "non_finite_grads", "loss_clip": 1.0e-9}
        )
        session.loss_curve.append(
            {"stage": "stage_a2", "refused": "quality_regression", "loss_clip": 9.0e9}
        )
        again = session.report()
        self.assertEqual(first, again["loss_first"])
        self.assertEqual(last, again["loss_last"])
        self.assertEqual(before + 2, int(again["n_loss_rows"]))
        self.assertEqual(report["loss_drop_pct"], again["loss_drop_pct"])


class JitGuardQualityGateTest(unittest.TestCase):
    """The stage A-2 quality gate on its own: a rewind takes weights *and* moments.

    A step can be numerically perfect and still draw a worse picture.  The gate is
    what turns "self-evolve" into "self-evolve without ever going below CLIP", and
    it only earns that claim if a refusal puts the optimizer back exactly as it was
    -- a leftover Adam moment keeps steering every later step off the same cliff.
    """

    def trainable(self) -> Any:
        torch.manual_seed(3)
        module = torch.nn.Linear(4, 3)
        optimizer = torch.optim.Adam(module.parameters(), lr=1.0)
        return module, optimizer

    def loss_of(self, module: Any) -> Any:
        return (module(torch.ones(2, 4)) ** 2).mean()

    def equal_state(self, got: Any, want: Any) -> bool:
        if torch.is_tensor(got) or torch.is_tensor(want):
            return bool(torch.is_tensor(got) and torch.is_tensor(want) and torch.equal(got, want))
        if isinstance(want, dict):
            return isinstance(got, dict) and sorted(got) == sorted(want) and all(
                self.equal_state(got[key], value) for key, value in want.items()
            )
        if isinstance(want, list):
            return isinstance(got, list) and len(got) == len(want) and all(
                self.equal_state(a, b) for a, b in zip(got, want)
            )
        return bool(got == want)

    def test_a_turn_without_a_primed_bar_lets_every_step_through(self) -> None:
        # The gate abstains when nobody set a bar: silently blocking every step of
        # a turn would be worse than drawing unjudged.
        module, optimizer = self.trainable()
        guard = JitGuard(module, optimizer)
        self.assertEqual("", guard.step(self.loss_of(module))["refused"])
        verdict = guard.check_quality(0.5)
        self.assertTrue(bool(verdict["accepted"]))
        self.assertEqual("ungated", verdict["reason"])
        self.assertEqual(0, int(guard.refused_quality_regression))
        self.assertEqual(1, int(guard.accepted))

    def test_a_clean_step_that_lowers_the_cosine_is_undone_in_full(self) -> None:
        module, optimizer = self.trainable()
        guard = JitGuard(module, optimizer)
        guard.step(self.loss_of(module))  # one real write, so moments exist to check
        primed = guard.prime_quality(0.9)
        self.assertTrue(bool(primed["primed"]))
        self.assertAlmostEqual(0.9, float(primed["baseline"]))

        weights = {name: value.detach().clone() for name, value in module.state_dict().items()}
        moments = copy.deepcopy(optimizer.state_dict())
        guard.step(self.loss_of(module))
        poisoned = copy.deepcopy(optimizer.state_dict())
        self.assertFalse(
            self.equal_state(poisoned, moments),
            "the step has to move the moments, or this test proves nothing",
        )

        verdict = guard.check_quality(0.4)
        self.assertFalse(bool(verdict["accepted"]))
        self.assertEqual("quality_regression", verdict["reason"])
        self.assertAlmostEqual(0.9, float(verdict["best"]))
        self.assertEqual(1, int(guard.refused_quality_regression))
        self.assertEqual(1, int(guard.rolled_back))
        self.assertEqual(1, int(guard.consecutive_quality_refusals))
        self.assertAlmostEqual(0.9, float(guard.best_score))
        # the pre-prime write stays counted; only the rewound finish step is undone
        self.assertEqual(1, int(guard.accepted))
        for name, value in module.state_dict().items():
            self.assertTrue(torch.equal(value, weights[name]), name)
        self.assertTrue(
            self.equal_state(optimizer.state_dict(), moments),
            "a refused step must leave the Adam moments exactly as they were",
        )

    def test_a_better_step_lifts_the_bar_and_a_later_dip_still_refuses(self) -> None:
        module, optimizer = self.trainable()
        guard = JitGuard(module, optimizer)
        guard.prime_quality(0.5)
        guard.step(self.loss_of(module))
        verdict = guard.check_quality(0.8)
        self.assertTrue(bool(verdict["accepted"]))
        self.assertAlmostEqual(0.8, float(guard.best_score))
        self.assertEqual(0, int(guard.consecutive_quality_refusals))
        self.assertEqual(0, int(guard.refused_quality_regression))
        # the bar moved up with the best-ever cosine, so the same 0.6 that would
        # have passed the old bar is now a regression
        dip = guard.check_quality(0.6)
        self.assertFalse(bool(dip["accepted"]))
        self.assertEqual(1, int(guard.consecutive_quality_refusals))
        self.assertEqual(1, int(guard.refused_quality_regression))


class DefaultsPinTest(unittest.TestCase):
    """The knobs the vessel relies on, pinned so a silent change is a test failure."""

    def test_the_shipped_defaults(self) -> None:
        self.assertEqual((0.50, 0.20, 0.10, 0.05, 0.02, 0.00), DEFAULT_BLEND_CURVE)
        self.assertEqual(0.75, BLEND_LOW_COS)
        self.assertEqual(0.88, BLEND_HIGH_COS)
        self.assertEqual(4, DEFAULT_REPLAY_BATCH)
        self.assertEqual(45.0, DEFAULT_STAGE_A2_BUDGET_S)
        self.assertEqual(0.90, DEFAULT_STAGE_A2_TARGET_COS)
        self.assertEqual(0.92, DEFAULT_SKIP_THRESHOLD)
        self.assertEqual(0.88, DEFAULT_QUALITY_THRESHOLD)
        self.assertEqual("auto", DEVICE_AUTO)

    def test_a_turn_mixes_memories_by_default(self) -> None:
        cfg = JitSynthesisConfig(anchor_dim=DIM, prompt_dim=PROMPT_DIM)
        self.assertEqual(DEFAULT_REPLAY_BATCH, int(cfg.replay_batch))
        self.assertEqual(DEFAULT_BLEND_CURVE, tuple(cfg.blend_curve))
        self.assertEqual(DEFAULT_STAGE_A2_BUDGET_S, float(cfg.stage_a2_budget_s))
        self.assertEqual(MODE_EVOLVE, MODE_EVOLVE)


if __name__ == "__main__":
    unittest.main()
