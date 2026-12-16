"""Draw like the reference pipeline; learn like a calm one.

Two independent defects made a self-evolved picture drift away from the
reference render, and a third made the after-hours learner oscillate instead of
graduating.  Each is pinned here on CPU, with no card and no download.

* **The beta table.**  Every SDXL run -- Illustrious / Pony included -- was
  trained on diffusers' ``scaled_linear`` schedule, ``linspace(sqrt(b0),
  sqrt(b1), n) ** 2``.  The sampler shipped the straight line, which bends the
  low-t signal the first Euler steps live on.
* **The ADM row.**  ``time_ids`` is not noise of the right shape: it is six real
  numbers -- original height and width, the two crop offsets, target height and
  width -- each expanded by the projector the timestep uses.  A random row draws
  *a* picture, not the one that was asked for.
* **The tower nonlinearity.**  CLIP-L ships ``quick_gelu``; the OpenCLIP-bigG
  half of ``text_encoder_2`` ships the plain erf ``gelu``.  Forcing bigG through
  ``quick_gelu`` lands a 0.60 cosine against the pipeline's own conditioning.

And the learner: one Adam for the whole session (per-chunk Adam forgot its
moments at every chunk edge, which is what made ``cos_cond`` swing +0.55 /
-0.37), and a rate capped for the long host walk.  Measured on the real SDXL
CLIP conditioning -- tap ``[1,110,2560]`` -> ``cond [1,77,2048]`` -- ``lr 1e-2``
stalled at 0.3407 after 240 steps with eight negative spikes, while the capped
rate reached 0.9174 / 0.9919 in 88 steps with none.
"""

from __future__ import annotations

import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch
import torch.nn.functional as F

from test_clip_teacher import (
    EOT,
    HEAD_DIM,
    VOCAB,
    WIDTH,
    comfyui_big_g_rows,
    comfyui_clip_l_rows,
    make_tokenizer,
    write_clip_checkpoint,
)
from test_jit_background_evolve import UNGRADUATED, BackgroundTestCase, bg_config
from test_jit_synthesis_session import config, tap, tiny_unet_loader
from xmoe_rw import clip_teacher as CT
from xmoe_rw import sampler
from xmoe_rw.jit_synthesis import (
    BG_CHUNK_STEPS,
    DEFAULT_BG_LEARN_RATE,
    STRATEGY_BACKGROUND,
    JitSynthesisConfig,
    JitSynthesisSession,
    ScenePair,
)
from xmoe_rw.l2_fork_pool import STATE_GATED_ACTIVE
from xmoe_rw.loaders import sdxl_runtime as R


def reference_scaled_linear(
    n: int, start: float, end: float
) -> List[float]:
    """diffusers' own table, in float64: ``linspace(sqrt, sqrt, n) ** 2``.

    ``DDPMScheduler.set_timesteps_from_scratch`` computes exactly this before
    ``1 - betas`` and a cumulative product, so a float64 evaluation of it is the
    contract a drawn picture is graded against.
    """
    table = torch.linspace(
        start**0.5, end**0.5, int(n), dtype=torch.float64
    ) ** 2
    return [float(value) for value in table]


# --------------------------------------------------------------------------- #
# the noise schedule
# --------------------------------------------------------------------------- #
class ScheduleFidelityTests(unittest.TestCase):
    def test_scaled_linear_matches_the_pipeline_entry_for_entry(self) -> None:
        betas = sampler.betas_scaled_linear(1000)
        self.assertEqual(len(betas), 1000)
        expected = reference_scaled_linear(1000, 0.00085, 0.012)
        worst = max(abs(a - b) for a, b in zip(betas, expected))
        self.assertLess(worst, 1e-9, msg=f"worst beta drift {worst:.3e}")

        alphas = sampler.alphas_cumprod(betas)
        ref = torch.cumprod(1.0 - torch.tensor(expected, dtype=torch.float64), dim=0)
        self.assertLess(max(abs(a - float(b)) for a, b in zip(alphas, ref)), 1e-9)

    def test_default_schedule_is_the_trained_table_not_the_straight_line(self) -> None:
        sched = sampler.default_schedule()
        self.assertEqual(len(sched), sampler.DEFAULT_TOTAL_TIMESTEPS)
        self.assertEqual(sched, sampler.alphas_cumprod(sampler.betas_scaled_linear(1000)))
        self.assertAlmostEqual(sched[0], 1.0 - 0.00085, places=9)
        self.assertTrue(all(0.0 < b < a <= 1.0 for a, b in zip(sched, sched[1:])))
        straight = sampler.alphas_cumprod(sampler.betas_linear(1000))
        self.assertGreater(
            max(abs(a - b) for a, b in zip(sched, straight)),
            1e-6,
            msg="the straight line and the trained table must not agree",
        )

    def test_beta_tables_keep_their_contract(self) -> None:
        one = sampler.betas_scaled_linear(1)
        self.assertEqual(one, [0.00085])
        for table in (sampler.betas_scaled_linear(7), sampler.betas_linear(7)):
            self.assertAlmostEqual(table[0], 0.00085, places=12)
            self.assertAlmostEqual(table[-1], 0.012, places=12)
            self.assertTrue(all(a < b for a, b in zip(table, table[1:])))
        for bad in (0, -3):
            with self.assertRaises(sampler.SamplerError):
                sampler.betas_scaled_linear(bad)
        for lo, hi in ((0.012, 0.00085), (-0.1, 0.5), (0.0, 1.5)):
            with self.assertRaises(sampler.SamplerError):
                sampler.betas_scaled_linear(100, lo, hi)


# --------------------------------------------------------------------------- #
# the ADM canvas row
# --------------------------------------------------------------------------- #
def reference_time_ids(values: Sequence[float], dim: int = R.TIME_IDS_DIM) -> torch.Tensor:
    """Re-derive ``[cos(x f), sin(x f)]`` per field, independently of the module."""
    fields = max(1, int(dim) // 6)
    half = fields // 2
    freqs = torch.exp(-math.log(10000.0) * (torch.arange(half, dtype=torch.float64) / half))
    blocks: List[torch.Tensor] = []
    padded = [float(v) for v in values][:6]
    padded += [0.0] * (6 - len(padded))
    for value in padded:
        args = torch.tensor([value], dtype=torch.float64) * freqs
        blocks.append(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))
    row = torch.cat(blocks, dim=-1).reshape(1, fields * 6)
    want = int(dim)
    if int(row.shape[1]) > want:
        row = row[:, :want]
    elif int(row.shape[1]) < want:
        row = torch.cat([row, torch.zeros(1, want - int(row.shape[1]))], dim=1)
    return row


class SdxlTimeIdsTests(unittest.TestCase):
    def test_the_six_numbers_are_the_canvas(self) -> None:
        row = R.sdxl_time_ids([1024.0, 1024.0, 0.0, 0.0, 1024.0, 1024.0])
        self.assertEqual(tuple(row.shape), (1, int(R.TIME_IDS_DIM)))
        self.assertTrue(bool(torch.isfinite(row).all()))
        self.assertTrue(torch.equal(row, R.sdxl_time_ids(
            [1024.0, 1024.0, 0.0, 0.0, 1024.0, 1024.0]
        )))
        self.assertTrue(
            torch.allclose(
                row.to(torch.float64),
                reference_time_ids([1024.0, 1024.0, 0.0, 0.0, 1024.0, 1024.0]),
                atol=2e-3,
                rtol=1e-5,
            ),
            msg="the field order or the projector drifted",
        )
        landscape = R.sdxl_time_ids([768.0, 1024.0, 0.0, 0.0, 768.0, 1024.0])
        self.assertFalse(torch.allclose(row, landscape))
        cropped = R.sdxl_time_ids([1024.0, 1024.0, 64.0, 0.0, 1024.0, 1024.0])
        self.assertFalse(torch.allclose(row, cropped))

    def test_short_rows_pad_and_a_smaller_dim_slices(self) -> None:
        short = R.sdxl_time_ids([512.0, 512.0])
        self.assertTrue(
            torch.allclose(
                short.to(torch.float64),
                reference_time_ids([512.0, 512.0]),
                atol=2e-3,
                rtol=1e-5,
            ),
            msg="absent fields must be padded with zeros",
        )
        self.assertFalse(
            torch.allclose(
                short.to(torch.float64),
                reference_time_ids([512.0, 512.0, 0.0, 0.0, 512.0, 512.0]),
                atol=2e-3,
                rtol=1e-5,
            ),
            msg="absent fields must not be invented from the canvas size",
        )
        tiny = R.sdxl_time_ids([1024.0] * 6, dim=13)
        self.assertEqual(tuple(tiny.shape), (1, 13))
        self.assertTrue(bool(torch.isfinite(tiny).all()))

    def test_the_row_follows_the_plane_it_was_asked_for(self) -> None:
        wide = R.sdxl_time_ids([1024.0] * 6, dtype=torch.float64)
        self.assertEqual(wide.dtype, torch.float64)
        self.assertEqual(wide.device.type, "cpu")
        rows = R.sdxl_time_ids(torch.tensor([[512.0] * 6, [1024.0] * 6]))
        self.assertEqual(tuple(rows.shape), (2, int(R.TIME_IDS_DIM)))
        self.assertFalse(torch.allclose(rows[0], rows[1]))


class RenderTimeIdsTests(unittest.TestCase):
    """The row the UNet is handed, captured at the model boundary."""

    def state_dir(self) -> Path:
        root = Path(tempfile.mkdtemp(prefix="xmoe-time-ids-"))
        self.addCleanup(shutil.rmtree, root, True)
        return root

    def capture_loader(self, box: List[Dict[str, Any]]):
        """Wrap the real module so ``module_plane`` still sees its parameters."""

        class Recording(torch.nn.Module):
            def __init__(self, inner: torch.nn.Module) -> None:
                super().__init__()
                self.inner = inner

            def forward(
                self,
                sample: torch.Tensor,
                timestep: torch.Tensor,
                context: torch.Tensor,
                added: Any = None,
            ) -> torch.Tensor:
                if isinstance(added, dict):
                    box.append({key: value.detach().clone() for key, value in added.items()})
                return self.inner(sample, timestep, context, added)

        def loader(checkpoint: str, *, device: str, dtype: Any) -> SimpleNamespace:
            inner = tiny_unet_loader(checkpoint, device=device, dtype=dtype)
            return SimpleNamespace(
                model=Recording(inner.model), spec=inner.spec, n_tensors=0, weight_bytes=0
            )

        return loader

    def test_render_hands_the_real_canvas_to_the_unet(self) -> None:
        box: List[Dict[str, Any]] = []
        session = JitSynthesisSession(
            config(self.state_dir()), unet_loader=self.capture_loader(box)
        )
        session.start_pre_evolve(tap(16), "a red fox at dusk")
        session.finish_evolve(tap(1, seed=9), "a red fox at dusk", "blurry")
        first = session.render(width=640, height=768, steps=2, seed=11,
                               out_png=str(self.state_dir() / "one.png"))
        drawn = first["render"]
        self.assertTrue(bool(drawn["ok"]), msg=f"{drawn} notes={first['notes']}")
        self.assertGreater(len(box), 0, msg="the draw never reached the UNet")

        expected = R.sdxl_time_ids([768.0, 640.0, 0.0, 0.0, 768.0, 640.0])
        for row in box:
            ids = row["time_ids"]
            self.assertEqual(tuple(ids.shape), (1, int(R.TIME_IDS_DIM)))
            self.assertEqual(ids.dtype, torch.float32)
            self.assertEqual(ids.device.type, "cpu")
            self.assertTrue(
                torch.equal(ids, expected),
                msg="time_ids is not the [target_h, target_w, 0, 0, target_h, target_w] row",
            )
            pooled_row = row["text_embeds"]
            self.assertEqual(tuple(pooled_row.shape), (1, int(session.config.pooled_dim)))
            self.assertEqual(pooled_row.dtype, ids.dtype)
            self.assertEqual(pooled_row.device.type, ids.device.type)
            self.assertTrue(bool(torch.isfinite(pooled_row).all()))

        # a seed change moves the noise, never the canvas
        box.clear()
        again = session.render(width=640, height=768, steps=2, seed=4041,
                               out_png=str(self.state_dir() / "two.png"))
        self.assertTrue(bool(again["render"]["ok"]), msg=str(again["notes"]))
        self.assertGreater(len(box), 0)
        for row in box:
            self.assertTrue(torch.equal(row["time_ids"], expected))

    def test_a_different_size_is_a_different_row(self) -> None:
        box: List[Dict[str, Any]] = []
        session = JitSynthesisSession(
            config(self.state_dir()), unet_loader=self.capture_loader(box)
        )
        session.start_pre_evolve(tap(16), "a red fox at dusk")
        session.finish_evolve(tap(1, seed=9), "a red fox at dusk", "blurry")
        session.render(
            width=320, height=512, steps=1, out_png=str(self.state_dir() / "small.png")
        )
        self.assertGreater(len(box), 0)
        portrait = R.sdxl_time_ids([512.0, 320.0, 0.0, 0.0, 512.0, 320.0])
        for row in box:
            self.assertTrue(torch.equal(row["time_ids"], portrait))
        self.assertFalse(
            torch.equal(portrait, R.sdxl_time_ids([768.0, 640.0, 0.0, 0.0, 768.0, 640.0]))
        )


# --------------------------------------------------------------------------- #
# the two towers, two nonlinearities
# --------------------------------------------------------------------------- #
class TowerActivationTests(unittest.TestCase):
    def test_the_width_decides_the_nonlinearity(self) -> None:
        self.assertEqual(CT.resolve_tower_activation(1280), "gelu")
        self.assertEqual(CT.resolve_tower_activation(2048), "gelu")
        self.assertEqual(CT.resolve_tower_activation(1279), "quick_gelu")
        self.assertEqual(CT.resolve_tower_activation(1024), "quick_gelu")
        self.assertEqual(CT.resolve_tower_activation(768), "quick_gelu")
        self.assertEqual(CT.resolve_tower_activation(64), "quick_gelu")
        self.assertEqual(CT.GELU_TOWER_MIN_WIDTH, 1280)

    def test_an_explicit_word_still_wins(self) -> None:
        for name in CT.ACTIVATIONS:
            self.assertEqual(
                CT.resolve_tower_activation(1280, requested=name), name
            )
            self.assertEqual(
                CT.resolve_tower_activation(64, requested=name), name
            )
        self.assertEqual(CT.resolve_tower_activation(1280, requested="auto"), "gelu")
        self.assertEqual(CT.resolve_tower_activation(1280, requested=""), "gelu")

    def test_the_erf_definition_is_the_pipeline_definition(self) -> None:
        probe = torch.linspace(-6.0, 6.0, 512, dtype=torch.float32)
        self.assertTrue(
            torch.equal(CT._activation(probe, "gelu"), F.gelu(probe))
        )
        self.assertTrue(
            torch.equal(CT._activation(probe, "gelu_tanh"), F.gelu(probe, approximate="tanh"))
        )
        quick = CT._activation(probe, "quick_gelu")
        self.assertGreater(
            float((quick - F.gelu(probe)).abs().max()), 1e-4,
            msg="quick_gelu and gelu must be measurably different, or the choice is moot",
        )
        with self.assertRaises(CT.ClipTeacherError):
            CT._activation(probe, "silu")

    def checkpoint(self, rows: Dict[str, Sequence[int]]) -> Path:
        root = Path(tempfile.mkdtemp(prefix="xmoe-act-"))
        self.addCleanup(shutil.rmtree, root, True)
        return write_clip_checkpoint(root / "sdxl-bigg.safetensors", rows=rows)

    def bigg_checkpoint(self) -> Path:
        """clip_l at 64 wide beside a 1280-wide bigG: the real width split."""
        return self.checkpoint(
            {
                **comfyui_clip_l_rows(width=WIDTH, layers=2),
                **comfyui_big_g_rows(width=1280, layers=2, vocab=VOCAB),
            }
        )

    def test_a_bigg_sized_tower_loads_with_erf_gelu(self) -> None:
        teacher = CT.SdxlClipTeacher(
            checkpoint=str(self.bigg_checkpoint()),
            tokenize_fn=make_tokenizer(),
            device="cpu",
            dtype="float32",
            prompt_dim=WIDTH + 1280,
            activation="auto",
            head_dim=HEAD_DIM,
            clip_l_width=WIDTH,
            clip_g_width=1280,
            eot_token_id=EOT,
        )
        stats = teacher.stats()
        self.assertEqual(stats["clip_l_activation"], "quick_gelu")
        self.assertEqual(stats["open_clip_g_activation"], "gelu")
        self.assertEqual(stats["open_clip_g_width"], 1280)
        self.assertEqual(stats["clip_l_width"], WIDTH)
        cond, pooled = teacher.encode("a red fox at dusk")
        self.assertEqual(tuple(cond.shape), (1, 77, WIDTH + 1280))
        self.assertEqual(tuple(pooled.shape), (1, 1280))
        self.assertTrue(bool(torch.isfinite(cond).all()))
        self.assertTrue(bool(torch.isfinite(pooled).all()))
        teacher.close()

    def test_a_pinned_activation_is_kept_for_old_callers(self) -> None:
        teacher = CT.SdxlClipTeacher(
            checkpoint=str(self.bigg_checkpoint()),
            tokenize_fn=make_tokenizer(),
            device="cpu",
            dtype="float32",
            prompt_dim=WIDTH + 1280,
            activation="quick_gelu",
            head_dim=HEAD_DIM,
            clip_l_width=WIDTH,
            clip_g_width=1280,
            eot_token_id=EOT,
        )
        self.assertEqual(teacher.stats()["open_clip_g_activation"], "quick_gelu")
        teacher.close()


# --------------------------------------------------------------------------- #
# the after-hours learner: one Adam, one calm rate
# --------------------------------------------------------------------------- #
class LearnerContinuityTests(BackgroundTestCase):
    def finish_turn(self, session: JitSynthesisSession) -> None:
        """Land phase A only; the learner is what is under test, not the draw."""
        session.start_pre_evolve(
            tap(16),
            "a red fox at dusk",
            bootstrap_prompts=["snow on a tin roof", "a lighthouse in the rain"],
        )
        session.finish_evolve(tap(1, seed=9), "a red fox at dusk", "blurry, low detail")

    def test_one_adam_survives_every_chunk(self) -> None:
        steps = BG_CHUNK_STEPS * 3
        session = JitSynthesisSession(
            bg_config(self.state_dir(), bg_evolve_max_steps=steps, **UNGRADUATED)
        )
        self.finish_turn(session)
        seen: List[Tuple[Any, Any]] = []
        original = session._train

        def spy(count: int, pairs: Any, **kw: Any) -> List[Dict[str, Any]]:
            seen.append((kw.get("optimizer"), kw.get("guard")))
            return original(count, pairs, **kw)

        session._train = spy
        status = session.start_background_evolve(threaded=False)
        self.assertEqual(int(status["chunks"]), 3, msg=str(status))
        self.assertEqual(len(seen), 3)
        self.assertTrue(all(pair[0] is not None for pair in seen))
        first_optimizer, first_guard = seen[0]
        for optimizer, guard in seen[1:]:
            self.assertIs(optimizer, first_optimizer)
            self.assertIs(guard, first_guard)

        # Adam's own counters: a rebuilt optimizer restarts at 1 every chunk, so a
        # total above one chunk's worth is only reachable with memory kept.
        optimizer = session.guard_bg.optimizer
        params = list(optimizer.param_groups[0]["params"])
        self.assertGreater(len(params), 0)
        steps_seen = [int(optimizer.state[p]["step"]) for p in params if p in optimizer.state]
        self.assertGreater(len(steps_seen), 0)
        self.assertGreater(max(steps_seen), BG_CHUNK_STEPS)
        moments = 0.0
        for param in params:
            state = optimizer.state.get(param, {})
            for moment in ("exp_avg", "exp_avg_sq"):
                self.assertIn(moment, state)
                tensor = state[moment]
                self.assertTrue(bool(torch.isfinite(tensor).all()))
            moments += float(state["exp_avg_sq"].abs().sum())
        # a rebuilt Adam has no accumulated second moment at all, which is the
        # amnesia this fix exists to remove
        self.assertGreater(moments, 0.0, msg="Adam carries no accumulated moments")

    def test_the_host_rate_is_capped(self) -> None:
        hot = JitSynthesisSession(
            bg_config(self.state_dir(), lr=3.0e-2, bg_evolve_max_steps=BG_CHUNK_STEPS,
                      **UNGRADUATED)
        )
        self.assertEqual(hot._bg_learn_rate(), DEFAULT_BG_LEARN_RATE)
        self.assertEqual(hot.bg_evolve_status()["learn_rate"], DEFAULT_BG_LEARN_RATE)
        self.assertEqual(float(hot.config.lr), 3.0e-2)
        self.finish_turn(hot)
        hot.start_background_evolve(threaded=False)
        self.assertEqual(hot.guard_bg.optimizer.param_groups[0]["lr"], DEFAULT_BG_LEARN_RATE)

        calm = JitSynthesisSession(
            bg_config(self.state_dir(), lr=1.0e-4, bg_evolve_max_steps=BG_CHUNK_STEPS,
                      **UNGRADUATED)
        )
        self.assertAlmostEqual(calm._bg_learn_rate(), 1.0e-4, places=12)
        self.assertEqual(calm.bg_evolve_status()["learn_rate"], 1.0e-4)


# --------------------------------------------------------------------------- #
# the learner at SDXL scale: no oscillation, a real graduation
# --------------------------------------------------------------------------- #
def host_tap(rows: int, *, dim: int = 2560, seed: int = 3) -> torch.Tensor:
    """A 125B-shaped tap: ``std ~ 1.1`` with sparse outliers, clipped as the vessel's is."""
    gen = torch.Generator().manual_seed(seed)
    base = torch.randn(rows, dim, generator=gen) * 1.1
    spikes = torch.randn(rows, dim, generator=gen)
    base[spikes.abs() > 2.55] *= 6.0
    return base.clamp(-13.0, 10.0)


def sdxl_like_target(seed: int = 7) -> Tuple[torch.Tensor, torch.Tensor]:
    """CLIP-sized conditioning: an 8-dimensional spectrum, like the real encoder's.

    Measured on the real ``waiIllustriousSDXL_v170`` CLIP pair, the 77 x 2048
    conditioning sits inside eight directions that carry 0.957 of its energy, so
    a rank-8 basis reproduces the difficulty of the job (row 0 five times wider
    than the rest, an amplitude of +-13) without shipping a checkpoint to CI.
    A target with white noise in every direction -- std 1.2, 211-norm rows --
    was tried first and stalls at 0.683 for any rate, because a Perceiver is not
    asked to fit noise.
    """
    gen = torch.Generator().manual_seed(seed)
    basis = torch.randn(8, 2048, generator=gen)
    codes = torch.randn(77, 8, generator=gen)
    cond = (codes @ basis)[None]
    cond = cond * (0.86 / cond.std())
    cond[0, 0] *= 5.0
    cond[0, 1:3] *= 2.8
    cond = cond + torch.randn(1, 77, 2048, generator=gen) * 0.25
    pooled = torch.randn(1, 1280, generator=gen)
    pooled = pooled * (12.1 / pooled.norm())
    return cond, pooled


class SdxlScaleLearnerTests(unittest.TestCase):
    def state_dir(self) -> Path:
        root = Path(tempfile.mkdtemp(prefix="xmoe-bg-real-"))
        self.addCleanup(shutil.rmtree, root, True)
        return root

    def test_the_learner_climbs_to_graduation_at_sdxl_scale(self) -> None:
        cond, pooled = sdxl_like_target()
        # measured: std 1.05, mean row norm 42.8, row 0 alone 174.9 wide
        self.assertGreater(float(cond.std()), 0.9)
        self.assertLess(float(cond.std()), 1.3)
        self.assertGreater(float(cond.norm(dim=-1).mean()), 30.0)
        self.assertGreater(float(cond[0, 0].norm()), 150.0)
        session = JitSynthesisSession(
            JitSynthesisConfig(
                device="cpu",
                dtype="auto",
                anchor_dim=2560,
                prompt_dim=2048,
                n_prompt_tokens=77,
                pooled_dim=1280,
                n_latents=64,
                latent_dim=256,
                heads=4,
                cold_experts=((12, 88),),
                teacher="synthetic",
                evolve_strategy=STRATEGY_BACKGROUND,
                bg_evolve_max_steps=192,
                bg_evolve_budget_s=0.0,
                bg_evolve_target_cos=0.90,
                bg_evolve_target_pooled=0.90,
                lr=1.0e-2,
                seed=7,
                rw_state_dir=str(self.state_dir()),
                checkpoint="",
                decode_vae=False,
                persist=True,
            )
        )
        session.start_pre_evolve(host_tap(110), "a fox at dusk")
        session.finish_evolve(host_tap(1, seed=9), "a fox at dusk", "blurry")

        trace: List[Tuple[int, float, float]] = []
        original_probe = session._bg_probe

        def traced_probe() -> Dict[str, Any]:
            row = original_probe()
            trace.append(
                (int(session._bg_row["steps"]), float(row["cos_cond"]),
                 float(row["cos_pooled"]))
            )
            return row

        session._bg_probe = traced_probe
        status = session.start_background_evolve(
            pairs=[ScenePair(tap=host_tap(110), cond=cond, pooled=pooled, source="fixture")],
            threaded=False,
        )
        self.assertGreaterEqual(len(trace), 2, msg="the learner never probed")
        self.assertTrue(
            all(cos >= 0.0 for _, cos, _ in trace),
            msg=f"cos_cond sign-flipped: {[(s, round(c, 4)) for s, c, _ in trace]}",
        )
        self.assertLess(trace[0][1], trace[-1][1])
        self.assertTrue(bool(status["gated"]), msg=str(status))
        self.assertEqual(status["state"], "gated")
        self.assertGreaterEqual(float(status["eval_cos"]), 0.90)
        self.assertGreaterEqual(float(status["eval_cos_pooled"]), 0.90)
        self.assertLessEqual(int(status["steps"]), 128)
        record = session.pool.get(session.fork_id)
        self.assertIsNotNone(record)
        self.assertEqual(record.state, STATE_GATED_ACTIVE)


if __name__ == "__main__":
    unittest.main()
