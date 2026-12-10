"""Multi-step sampler math, hand-rolled PNG IO and the 8002 LLM client.

Commit 7 turns a text prompt into a real PNG, so three previously missing
layers get their own contract tests here.  Everything runs on CPU with no CUDA
context, no network beyond a loopback stub server, and no file left behind.

Covered:

* the noise schedule: alpha-bar table, the descending timestep span with its
  ``-1`` clean-latent sentinel, ``alpha_bar_at`` bounds and ``beta_between``;
* both samplers land on the predicted ``x0`` for a perfect denoiser, seed
  handling really is reproducible, CFG maths, and every argument guard raises
  ``SamplerError`` instead of producing a silently wrong image;
* ``clip_x0`` clamps the x0 estimate (and therefore the finished latent);
* PNG write -> decode round trip is byte exact, all four PNG row filters
  reverse correctly, corrupt bytes / truncation / a foreign file are rejected,
  header-only sizing never decodes, and a NaN core clamps to black *and* is
  counted so ``ok`` stays False;
* layout resolution for CHW / HWC / gray, including the ambiguous cube case;
* the LLM client speaks only ``GET /v1/models`` and ``POST /v1/chat/completions``
  (the two endpoints the Strata host actually serves), never raises, and falls
  back deterministically when the server is down.
"""

from __future__ import annotations

import json
import math
import shutil
import tempfile
import threading
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = str(ROOT / "src")
if SRC not in __import__("sys").path:
    __import__("sys").path.insert(0, SRC)

from xmoe_rw import llm_client, png_io, sampler


# ---------------------------------------------------------------------------
# sampler: schedule maths
# ---------------------------------------------------------------------------


class ScheduleTests(unittest.TestCase):
    def test_beta_and_alpha_tables(self) -> None:
        betas = sampler.betas_linear(1000)
        self.assertEqual(len(betas), 1000)
        self.assertAlmostEqual(betas[0], 0.00085, places=9)
        self.assertAlmostEqual(betas[-1], 0.012, places=9)
        self.assertTrue(all(betas[i] < betas[i + 1] for i in range(len(betas) - 1)))

        alpha_bar = sampler.alphas_cumprod(betas)
        self.assertEqual(len(alpha_bar), 1000)
        self.assertLess(alpha_bar[0], 1.0)
        self.assertGreater(alpha_bar[-1], 0.0)
        self.assertTrue(all(alpha_bar[i] > alpha_bar[i + 1] for i in range(len(alpha_bar) - 1)))

    def test_default_schedule_matches_sdxl_defaults(self) -> None:
        sched = sampler.default_schedule()
        self.assertEqual(len(sched), sampler.DEFAULT_TOTAL_TIMESTEPS)
        self.assertAlmostEqual(sched[0], 1.0 - 0.00085, places=9)

    def test_timestep_span_descends_with_clean_sentinel(self) -> None:
        span = sampler.timestep_span(20)
        self.assertEqual(len(span), 21)
        self.assertEqual(span[0], 999)
        self.assertEqual(span[1], 949)
        self.assertEqual(span[-2], 49)
        self.assertEqual(span[-1], -1)
        self.assertTrue(all(span[i] > span[i + 1] for i in range(len(span) - 1)))

        one_step = sampler.timestep_span(1)
        self.assertEqual(one_step, [999, -1])

    def test_alpha_bar_bounds(self) -> None:
        sched = sampler.default_schedule()
        self.assertEqual(sampler.alpha_bar_at(sched, -1), 1.0)
        self.assertEqual(sampler.alpha_bar_at(sched, 0), sched[0])
        with self.assertRaises(sampler.SamplerError):
            sampler.alpha_bar_at(sched, len(sched))

    def test_beta_between_is_the_effective_step_noise(self) -> None:
        sched = sampler.default_schedule()
        self.assertEqual(sampler.beta_between(sched, 500, 500), 0.0)
        self.assertAlmostEqual(sampler.beta_between(sched, 999, -1), 1.0 - sched[999])
        mid = sampler.beta_between(sched, 500, 450)
        self.assertGreater(mid, 0.0)
        self.assertLessEqual(mid, 1.0)
        self.assertAlmostEqual(
            mid, max(0.0, 1.0 - sampler.alpha_bar_at(sched, 500) / sampler.alpha_bar_at(sched, 450))
        )

    def test_schedule_argument_guards(self) -> None:
        with self.assertRaises(sampler.SamplerError):
            sampler.betas_linear(0)
        with self.assertRaises(sampler.SamplerError):
            sampler.betas_linear(8, start=0.5, end=0.1)
        with self.assertRaises(sampler.SamplerError):
            sampler.alphas_cumprod([0.0, 1.0])
        with self.assertRaises(sampler.SamplerError):
            sampler.timestep_span(0)
        with self.assertRaises(sampler.SamplerError):
            sampler.timestep_span(20, total_timesteps=10)


# ---------------------------------------------------------------------------
# sampler: tensor steps
# ---------------------------------------------------------------------------


def _perfect_denoiser(x0: torch.Tensor):
    """Return the epsilon that makes the x0 estimate exactly ``x0``."""
    sched = sampler.default_schedule()

    def model_fn(sample: torch.Tensor, timestep: torch.Tensor, index: int) -> torch.Tensor:
        t = int(timestep.reshape(-1)[0].item())
        ab_t = sampler.alpha_bar_at(sched, t)
        return (sample - math.sqrt(ab_t) * x0) / math.sqrt(1.0 - ab_t)

    return model_fn


class StepTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sched = sampler.default_schedule()
        self.x = torch.randn(1, 2, 3, 3, generator=_seeded(11))
        self.eps = torch.randn(1, 2, 3, 3, generator=_seeded(12))

    def test_x0_inversion_round_trips(self) -> None:
        ab_t = self.sched[300]
        x0 = sampler.x0_from_eps(self.x, self.eps, ab_t)
        rebuilt = math.sqrt(ab_t) * x0 + math.sqrt(1.0 - ab_t) * self.eps
        self.assertTrue(torch.allclose(rebuilt, self.x, atol=1e-6))

    def test_x0_bounds_guard(self) -> None:
        with self.assertRaises(sampler.SamplerError):
            sampler.x0_from_eps(self.x, self.eps, 0.0)

    def test_euler_last_step_lands_on_x0(self) -> None:
        prev = sampler.euler_step(self.x, self.eps, ab_t=self.sched[49], ab_prev=1.0)
        x0 = sampler.x0_from_eps(self.x, self.eps, self.sched[49])
        self.assertTrue(torch.allclose(prev, x0, atol=1e-7))

    def test_euler_eta_requires_noise(self) -> None:
        with self.assertRaises(sampler.SamplerError):
            sampler.euler_step(self.x, self.eps, ab_t=self.sched[500], ab_prev=self.sched[450], eta=0.5)
        noisy = sampler.euler_step(
            self.x,
            self.eps,
            ab_t=self.sched[500],
            ab_prev=self.sched[450],
            eta=0.5,
            noise=torch.randn_like(self.x),
        )
        self.assertTrue(torch.isfinite(noisy).all())

    def test_euler_step_bounds_guard(self) -> None:
        with self.assertRaises(sampler.SamplerError):
            sampler.euler_step(self.x, self.eps, ab_t=self.sched[10], ab_prev=0.0)

    def test_ancestral_last_step_lands_on_x0(self) -> None:
        prev = sampler.euler_ancestral_step(
            self.x, self.eps, ab_t=self.sched[49], ab_prev=1.0, beta=sampler.beta_between(self.sched, 49, -1)
        )
        x0 = sampler.x0_from_eps(self.x, self.eps, self.sched[49])
        self.assertTrue(torch.allclose(prev, x0, atol=1e-7))

    def test_ancestral_interior_step_is_finite_and_moving(self) -> None:
        t, prev_t = 500, 450
        prev = sampler.euler_ancestral_step(
            self.x,
            self.eps,
            ab_t=self.sched[t],
            ab_prev=self.sched[prev_t],
            beta=sampler.beta_between(self.sched, t, prev_t),
            noise=torch.ones_like(self.x),
        )
        self.assertTrue(torch.isfinite(prev).all())
        self.assertFalse(torch.allclose(prev, self.x))

    def test_ancestral_argument_guards(self) -> None:
        for bad_prev in (0.0, 1.5):
            with self.assertRaises(sampler.SamplerError):
                sampler.euler_ancestral_step(
                    self.x, self.eps, ab_t=self.sched[100], ab_prev=bad_prev, beta=0.5
                )
        with self.assertRaises(sampler.SamplerError):
            sampler.euler_ancestral_step(
                self.x, self.eps, ab_t=self.sched[100], ab_prev=0.9, beta=1.5
            )

    def test_classifier_free_guidance_math(self) -> None:
        uncond = torch.full((1, 2, 2, 2), 0.25)
        cond = torch.full((1, 2, 2, 2), 0.75)
        self.assertTrue(torch.equal(sampler.classifier_free_guidance(uncond, cond, 1.0), cond))
        mixed = sampler.classifier_free_guidance(uncond, cond, 2.0)
        self.assertTrue(torch.allclose(mixed, torch.full((1, 2, 2, 2), 1.25)))
        weak = sampler.classifier_free_guidance(uncond, cond, 0.5)
        self.assertTrue(torch.allclose(weak, torch.full((1, 2, 2, 2), 0.5)))
        with self.assertRaises(sampler.SamplerError):
            sampler.classifier_free_guidance(uncond, cond.reshape(2, 2, 2, 1), 2.0)


def _seeded(seed: int) -> torch.Generator:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    return gen


class RunSamplerTests(unittest.TestCase):
    SHAPE = (1, 2, 4, 4)

    def test_perfect_denoiser_converges_for_both_samplers(self) -> None:
        x0 = torch.linspace(-0.9, 0.9, 32).reshape(self.SHAPE)
        for which in sampler.SAMPLERS:
            latents, trace = sampler.run_sampler(
                _perfect_denoiser(x0),
                shape=self.SHAPE,
                sampler=which,
                num_steps=6,
                seed=7,
            )
            self.assertTrue(trace["finite"], msg=f"{which} trace not finite")
            self.assertEqual(trace["n_non_finite_steps"], 0)
            self.assertEqual(len(trace["rows"]), 6)
            self.assertLess(float((latents - x0).abs().max()), 1e-5, msg=which)

    def test_seed_is_reproducible_and_seed_dependent(self) -> None:
        model = _perfect_denoiser(torch.zeros(self.SHAPE))
        run = lambda seed: sampler.run_sampler(
            model, shape=self.SHAPE, sampler="euler_a", num_steps=4, seed=seed
        )[0]
        self.assertTrue(torch.equal(run(3), run(3)))
        self.assertFalse(torch.equal(run(3), run(4)))

    def test_injected_generator_state_advances(self) -> None:
        model = _perfect_denoiser(torch.zeros(self.SHAPE))
        shared = _seeded(5)
        first, _ = sampler.run_sampler(
            model, shape=self.SHAPE, sampler="euler_a", num_steps=3, generator=shared
        )
        second, _ = sampler.run_sampler(
            model, shape=self.SHAPE, sampler="euler_a", num_steps=3, generator=shared
        )
        self.assertFalse(torch.equal(first, second))

    def test_initial_latent_is_used_and_checked(self) -> None:
        latents, trace = sampler.run_sampler(
            lambda *_: torch.zeros(self.SHAPE),
            shape=self.SHAPE,
            num_steps=3,
            initial_latent=torch.ones(self.SHAPE),
        )
        self.assertTrue(torch.isfinite(latents).all())
        self.assertGreater(float(latents.abs().min()), 0.0)
        self.assertEqual(trace["num_steps"], 3)
        with self.assertRaises(sampler.SamplerError):
            sampler.run_sampler(
                lambda *_: torch.zeros(self.SHAPE),
                shape=self.SHAPE,
                num_steps=2,
                initial_latent=torch.ones(1, 2, 3, 3),
            )

    def test_cfg_is_active_only_with_uncond_fn(self) -> None:
        x0 = torch.zeros(self.SHAPE)
        cond_model = _perfect_denoiser(torch.ones(self.SHAPE))
        uncond_model = _perfect_denoiser(-torch.ones(self.SHAPE))
        latents, trace = sampler.run_sampler(
            cond_model,
            shape=self.SHAPE,
            uncond_fn=uncond_model,
            guidance_scale=4.0,
            num_steps=4,
            seed=1,
        )
        self.assertTrue(trace["cfg_active"])
        self.assertEqual(trace["guidance_scale"], 4.0)
        self.assertTrue(torch.isfinite(latents).all())

        plain, plain_trace = sampler.run_sampler(
            cond_model, shape=self.SHAPE, num_steps=4, seed=1
        )
        self.assertFalse(plain_trace["cfg_active"])
        self.assertTrue(torch.allclose(plain, torch.ones(self.SHAPE), atol=1e-5))

    def test_driver_argument_guards(self) -> None:
        noop = lambda *_: torch.zeros(self.SHAPE)
        with self.assertRaises(sampler.SamplerError):
            sampler.run_sampler(noop, shape=(1, 2, 4))
        with self.assertRaises(sampler.SamplerError):
            sampler.run_sampler(noop, shape=self.SHAPE, guidance_scale=6.0)
        with self.assertRaises(sampler.SamplerError):
            sampler.run_sampler(noop, shape=self.SHAPE, sampler="heun")
        with self.assertRaises(sampler.SamplerError):
            sampler.run_sampler(noop, shape=self.SHAPE, sampler="euler_a", eta=0.4)
        with self.assertRaises(sampler.SamplerError):
            sampler.run_sampler(lambda *_: torch.zeros(1, 2, 4, 5), shape=self.SHAPE, num_steps=2)
        with self.assertRaises(sampler.SamplerError):
            sampler.run_sampler(noop, shape=self.SHAPE, dtype="fp8")

    def test_clip_x0_clamps_the_finished_latent(self) -> None:
        far = torch.full(self.SHAPE, 4.0)
        model = _perfect_denoiser(far)
        unclipped, _ = sampler.run_sampler(model, shape=self.SHAPE, num_steps=4, seed=1)
        clipped, _ = sampler.run_sampler(
            model, shape=self.SHAPE, num_steps=4, seed=1, clip_x0=True
        )
        self.assertAlmostEqual(float(unclipped.abs().max()), 4.0, places=4)
        self.assertAlmostEqual(float(clipped.abs().max()), 1.0, places=4)

    def test_trace_reports_dtype_device_and_callback_rows(self) -> None:
        seen: List[Dict[str, Any]] = []
        _, trace = sampler.run_sampler(
            lambda *_: torch.zeros(self.SHAPE),
            shape=self.SHAPE,
            num_steps=3,
            seed=2,
            dtype="fp32",
            callback=lambda index, total, x, row: seen.append({"index": index, "total": total, "row": row}),
        )
        self.assertEqual(len(seen), 3)
        self.assertEqual(seen[-1]["total"], 3)
        self.assertEqual(trace["dtype"], "torch.float32")
        self.assertEqual(trace["device"], "cpu")
        self.assertEqual(trace["seed"], 2)
        self.assertEqual(trace["timesteps"], sampler.timestep_span(3))
        self.assertGreaterEqual(trace["final_rms"], 0.0)


# ---------------------------------------------------------------------------
# png_io
# ---------------------------------------------------------------------------


def _forward_filter(row: bytes, previous: bytes, *, kind: int, channels: int) -> bytes:
    """Apply PNG filter ``kind`` to one row (the inverse of ``_unfilter``).

    A decoder rebuilds ``Rec(x) = Flt(x) + Rec(x-bpp)`` in place, so every
    predictor sees the *reconstructed* (original) neighbour, never the encoded
    one.  Encoding therefore subtracts the original left byte.
    """
    out = bytearray(row)
    for i in range(len(row)):
        left = row[i - channels] if i >= channels else 0
        up = previous[i]
        upper_left = previous[i - channels] if i >= channels else 0
        if kind == 0:
            pred = 0
        elif kind == 1:
            pred = left
        elif kind == 2:
            pred = up
        elif kind == 3:
            pred = (left + up) >> 1
        elif kind == 4:
            predictor = left + up - upper_left
            da, db, dc = abs(predictor - left), abs(predictor - up), abs(predictor - upper_left)
            pred = left if (da <= db and da <= dc) else (up if db <= dc else upper_left)
        else:  # pragma: no cover - guarded by the caller
            raise AssertionError(kind)
        out[i] = (row[i] - pred) & 0xFF
    return bytes(out)


class PngIoTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="xmoe_png_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _rgb_chw(self) -> List[List[List[float]]]:
        height, width = 5, 4
        return [
            [[(x + y * width) / 19.0 - 0.5 for x in range(width)] for y in range(height)],
            [[(x - y) / 8.0 for x in range(width)] for y in range(height)],
            [[math.sin(x + y) * 0.4 for x in range(width)] for y in range(height)],
        ]

    def test_write_then_decode_is_byte_exact(self) -> None:
        image = self._rgb_chw()
        target = self.tmp / "rgb.png"
        info = png_io.write_png(target, image)
        self.assertTrue(info["ok"], msg=str(info))
        self.assertEqual((info["width"], info["height"], info["channels"]), (4, 5, 3))
        self.assertEqual(info["value_range"], "tanh")
        self.assertTrue(info["finite"])
        self.assertGreater(info["file_size_bytes"], 0)

        decoded = png_io.decode_png(target)
        self.assertEqual(decoded["width"], 4)
        self.assertEqual(decoded["channels"], 3)
        self.assertEqual(decoded["bit_depth"], 8)
        self.assertEqual(decoded["color_type"], 2)
        self.assertEqual(decoded["filters_seen"], [0])
        height, width, channels, rows = png_io.to_scanplanes(image)
        expected, _ = png_io.quantise(rows)
        self.assertEqual(decoded["samples"], expected)
        self.assertEqual(decoded["n_samples"], height * width * channels)

    def test_chw_tensor_interleaves_pixels_not_planes(self) -> None:
        """A [3, H, W] block must ship pixel-interleaved, not plane-side-by-side.

        The real 8002 comparison showed ch10.png split into three vertical R/G/B
        bands: the chw branch used to walk channels in the outer loop, which is a
        plane ladder, not a scanline.
        """
        height, width = 4, 6
        red = (1.0, -1.0, -1.0)
        blue = (-1.0, -1.0, 1.0)
        planes = [
            [[(red if x < width // 2 else blue)[c] for x in range(width)] for y in range(height)]
            for c in range(3)
        ]
        got_h, got_w, channels, rows = png_io.to_scanplanes(planes)
        self.assertEqual((got_h, got_w, channels), (height, width, 3))
        self.assertEqual(len(rows), height)
        self.assertTrue(all(len(row) == width * channels for row in rows))
        self.assertEqual(rows[0][0:3], list(red))
        self.assertEqual(rows[0][3:6], list(red))
        self.assertEqual(rows[0][-3:], list(blue))
        self.assertNotEqual(rows[0][:width], [red[0]] * width)

        target = self.tmp / "halves.png"
        info = png_io.write_png(target, planes)
        self.assertTrue(info["ok"], msg=str(info))
        decoded = png_io.decode_png(target)
        samples = decoded["samples"]
        self.assertEqual(decoded["channels"], 3)
        self.assertEqual(decoded["n_samples"], height * width * 3)
        for y in range(height):
            for x in range(width):
                offset = (y * width + x) * 3
                expected = (255, 0, 0) if x < width // 2 else (0, 0, 255)
                self.assertEqual(tuple(samples[offset : offset + 3]), expected, msg=f"pixel ({x}, {y})")

    def test_greyscale_and_batch_axis(self) -> None:
        gray = [[[y / 4.0 for _ in range(3)] for y in range(4)]]
        info = png_io.write_png(self.tmp / "gray.png", gray)
        self.assertEqual((info["width"], info["height"], info["channels"]), (3, 4, 1))
        decoded = png_io.decode_png(self.tmp / "gray.png")
        self.assertEqual(decoded["color_type"], 0)
        self.assertEqual(decoded["channels"], 1)
        self.assertEqual(decoded["n_samples"], 12)

    def test_layout_resolution(self) -> None:
        self.assertEqual(png_io.resolve_layout([5, 4]), "gray")
        self.assertEqual(png_io.resolve_layout([3, 5, 4]), "chw")
        self.assertEqual(png_io.resolve_layout([5, 4, 3]), "hwc")
        # a cube is genuinely ambiguous; channel-first wins by contract
        self.assertEqual(png_io.resolve_layout([3, 3, 3]), "chw")
        with self.assertRaises(png_io.PngError):
            png_io.resolve_layout([5, 4, 7])
        with self.assertRaises(png_io.PngError):
            png_io.resolve_layout([3, 4, 5, 6])

        hwc = [[ [0.0, 0.25, 0.5], [0.75, 1.0, -0.25] ] for _ in range(2)]
        height, width, channels, rows = png_io.to_scanplanes(hwc, layout="hwc")
        self.assertEqual((height, width, channels), (2, 2, 3))
        self.assertEqual(rows[0][:3], [0.0, 0.25, 0.5])

    def test_layout_errors(self) -> None:
        with self.assertRaises(png_io.PngError):
            png_io.to_scanplanes(b"\x00\x01\x02\x03")
        with self.assertRaises(png_io.PngError):
            png_io.to_scanplanes([])
        with self.assertRaises(png_io.PngError):
            png_io.to_scanplanes([[0.1, 0.2], [0.3]])

    def test_quantise_ranges_and_clamping(self) -> None:
        rows = [[-1.0, 0.0, 1.0], [2.0, -3.0, 0.5]]
        payload, stats = png_io.quantise(rows, value_range="tanh")
        self.assertEqual(payload, bytes([0, 128, 255, 255, 0, round(0.75 * 255)]))
        self.assertEqual(stats["value_range"], "tanh")
        self.assertEqual((stats["min"], stats["max"]), (-3.0, 2.0))
        self.assertTrue(stats["finite"])
        # -1 and -3 both shift to <= 0, 1 and 2 both shift to >= 1
        self.assertEqual(stats["clipped_low"], 2)
        self.assertEqual(stats["clipped_high"], 2)

        payload01, stats01 = png_io.quantise([[0.0, 0.5, 1.0]], value_range="01")
        self.assertEqual(payload01, bytes([0, 128, 255]))
        self.assertEqual((stats01["min"], stats01["max"]), (0.0, 1.0))

        with self.assertRaises(png_io.PngError):
            png_io.quantise([[0.0]], value_range="srgb")

    def test_non_finite_samples_are_counted_and_block_ok(self) -> None:
        image = [[[float("nan"), 0.2], [math.inf, -0.1]]]
        info = png_io.write_png(self.tmp / "nan.png", image)
        self.assertFalse(info["ok"])
        self.assertEqual(info["n_non_finite"], 2)
        self.assertFalse(info["finite"])
        decoded = png_io.decode_png(self.tmp / "nan.png")
        # every non-finite sample clamps to black
        self.assertEqual(decoded["samples"][0], 0)
        self.assertEqual(decoded["samples"][2], 0)

    def test_all_four_row_filters_reverse(self) -> None:
        width, height, channels = 4, 3, 3
        original = bytes(((i * 37 + 11) % 251 for i in range(width * height * channels)))
        for kind in (1, 2, 3, 4):
            raw = bytearray()
            previous = bytes(width * channels)
            for y in range(height):
                line = original[y * width * channels : (y + 1) * width * channels]
                raw.append(kind)
                raw.extend(_forward_filter(line, previous, kind=kind, channels=channels))
                previous = line
            encoded = (
                png_io.SIGNATURE
                + png_io._chunk(
                    b"IHDR",
                    width.to_bytes(4, "big") + height.to_bytes(4, "big") + bytes((8, 2, 0, 0, 0)),
                )
                + png_io._chunk(b"IDAT", zlib.compress(bytes(raw), 6))
                + png_io._chunk(b"IEND", b"")
            )
            target = self.tmp / f"filter_{kind}.png"
            target.write_bytes(encoded)
            decoded = png_io.decode_png(target)
            self.assertEqual(decoded["samples"], original, msg=f"filter {kind}")
            self.assertEqual(decoded["filters_seen"], [kind])

    def test_corruption_is_detected(self) -> None:
        target = self.tmp / "corrupt.png"
        png_io.write_png(target, [[[0.1, 0.2], [0.3, 0.4]]])
        data = bytearray(target.read_bytes())
        # flip one byte inside the IDAT payload: the CRC must catch it
        idat_at = data.find(b"IDAT")
        data[idat_at + 4] ^= 0xFF
        target.write_bytes(bytes(data))
        with self.assertRaises(png_io.PngError):
            png_io.decode_png(target)

        truncated = self.tmp / "truncated.png"
        png_io.write_png(truncated, [[[0.1, 0.2], [0.3, 0.4]]])
        blob = truncated.read_bytes()
        truncated.write_bytes(blob[: len(blob) - 8])
        with self.assertRaises(png_io.PngError):
            png_io.read_png_size(truncated)

        foreign = self.tmp / "foreign.bin"
        foreign.write_bytes(b"NOT A PNG AT ALL")
        self.assertFalse(png_io.png_signature_ok(foreign))
        with self.assertRaises(png_io.PngError):
            png_io.read_png_size(foreign)
        self.assertFalse(png_io.png_signature_ok(self.tmp / "does-not-exist.png"))

    def test_read_png_size_is_header_only(self) -> None:
        target = self.tmp / "size.png"
        png_io.write_png(target, [[[y / 3.0 for y in range(6)] for _ in range(4)]], value_range="01")
        info = png_io.read_png_size(target)
        self.assertNotIn("samples", info)
        self.assertEqual((info["width"], info["height"], info["channels"]), (6, 4, 1))
        self.assertTrue(info["ok"])
        self.assertEqual(info["chunk_names"], ["IHDR", "IDAT", "IEND"])
        self.assertGreater(info["n_idat"], 0)
        self.assertEqual(info["file_size_bytes"], target.stat().st_size)

    def test_tensor_input_matches_list_input(self) -> None:
        image = self._rgb_chw()
        tensor = torch.tensor(image)
        list_info = png_io.write_png(self.tmp / "list.png", image)
        tensor_info = png_io.write_png(self.tmp / "tensor.png", tensor)
        for key in ("width", "height", "channels", "min", "max", "n_samples"):
            self.assertEqual(list_info[key], tensor_info[key], msg=key)
        self.assertEqual(
            png_io.decode_png(self.tmp / "list.png")["samples"],
            png_io.decode_png(self.tmp / "tensor.png")["samples"],
        )

    def test_encode_png_geometry_guards(self) -> None:
        with self.assertRaises(png_io.PngError):
            png_io.encode_png([[1, 2, 3]], width=2, height=1, channels=2)
        with self.assertRaises(png_io.PngError):
            png_io.encode_png([[1, 2]], width=1, height=2, channels=2)
        with self.assertRaises(png_io.PngError):
            png_io.encode_png([[1, 2]], width=2, height=1, channels=4)


# ---------------------------------------------------------------------------
# llm_client (8002 / Strata host)
# ---------------------------------------------------------------------------


class _StubHandler(BaseHTTPRequestHandler):
    server_version = "xmoe-stub/1.0"
    routes: Dict[str, Any] = {}
    seen: List[str] = []

    def _reply(self, path: str) -> None:
        type(self).seen.append(path)
        spec = type(self).routes.get(path)
        if spec is None:
            body = json.dumps({"error": {"message": "not found"}}).encode("utf-8")
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        status, payload = spec if isinstance(spec, tuple) else (200, spec)
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        self._reply(self.path)

    def do_POST(self) -> None:  # noqa: N802 - stdlib naming
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            json.loads(self.rfile.read(length).decode("utf-8"))
        self._reply(self.path.split("?")[0])

    def log_message(self, *args: Any) -> None:  # silence the stub
        return


class LlmClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5.0)

    def setUp(self) -> None:
        _StubHandler.seen = []
        _StubHandler.routes = {
            "/v1/models": {"object": "list", "data": [{"id": "iq3_s"}]},
            "/v1/chat/completions": {
                "object": "chat.completion",
                "model": "iq3_s",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "1girl, smile, blue_sky"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 7, "completion_tokens": 5},
            },
        }

    def test_normalize_base_url(self) -> None:
        self.assertEqual(llm_client.normalize_base_url(None), "")
        self.assertEqual(llm_client.normalize_base_url("   "), "")
        for word in ("none", "OFF", "offline", "disabled"):
            self.assertEqual(llm_client.normalize_base_url(word), "")
        self.assertEqual(llm_client.normalize_base_url("127.0.0.1:8002"), "http://127.0.0.1:8002")
        self.assertEqual(
            llm_client.normalize_base_url("http://127.0.0.1:8002///"), "http://127.0.0.1:8002"
        )
        self.assertEqual(llm_client.endpoint("http://h:1/", "v1/models"), "http://h:1/v1/models")
        self.assertEqual(llm_client.endpoint("", "/v1/models"), "/v1/models")

    def test_offline_short_circuits_without_network(self) -> None:
        probed = llm_client.probe("")
        self.assertFalse(probed["ok"])
        self.assertEqual(probed["error"], "offline (no base url)")
        self.assertEqual(_StubHandler.seen, [])
        expanded = llm_client.expand_prompt("", "a cat")
        self.assertEqual(expanded["source"], "offline")
        self.assertEqual(expanded["positive"], "a cat")
        self.assertEqual(_StubHandler.seen, [])
        self.assertEqual(llm_client.resolve_model("off"), "")

    def test_probe_lists_models(self) -> None:
        found = llm_client.probe(self.base, timeout=5.0)
        self.assertTrue(found["ok"], msg=str(found))
        self.assertEqual(found["status"], 200)
        self.assertEqual(found["models"], ["iq3_s"])
        self.assertEqual(found["n_models"], 1)
        self.assertIsNone(found["error"])
        self.assertEqual(set(_StubHandler.seen), {"/v1/models"})

    def test_expand_prompt_uses_only_the_two_supported_endpoints(self) -> None:
        expanded = llm_client.expand_prompt(self.base, "空の下で笑う少女", timeout=5.0)
        self.assertEqual(expanded["source"], "llm")
        self.assertEqual(expanded["tags"], ["1girl", "smile", "blue_sky"])
        self.assertEqual(expanded["positive"], "1girl, smile, blue_sky")
        self.assertTrue(any("llm reachable" in line for line in expanded["log"]))
        self.assertTrue(expanded["chat"]["ok"])
        # the contract is the endpoint set: the Strata host serves no
        # /v1/embeddings and no hidden-state route, so nothing else may appear
        self.assertLessEqual(set(_StubHandler.seen), {"/v1/models", "/v1/chat/completions"})
        self.assertEqual(_StubHandler.seen.count("/v1/chat/completions"), 1)
        self.assertEqual(_StubHandler.seen[0], "/v1/models")

    def test_expand_prompt_falls_back_when_no_tags_come_back(self) -> None:
        _StubHandler.routes["/v1/chat/completions"] = {
            "choices": [{"message": {"role": "assistant", "content": "   "}}]
        }
        expanded = llm_client.expand_prompt(self.base, "sunset", timeout=5.0)
        self.assertEqual(expanded["source"], "llm_fallback")
        self.assertEqual(expanded["positive"], "sunset")
        self.assertEqual(expanded["tags"], [])

    def test_expand_prompt_falls_back_when_chat_errors(self) -> None:
        _StubHandler.routes["/v1/chat/completions"] = (500, {"error": {"message": "boom"}})
        expanded = llm_client.expand_prompt(self.base, "sunset", timeout=5.0)
        self.assertEqual(expanded["source"], "offline")
        self.assertEqual(expanded["positive"], "sunset")
        self.assertFalse(expanded["chat"]["ok"])
        self.assertIn("HTTP 500", expanded["chat"]["error"])

    def test_expand_prompt_offline_when_the_port_is_closed(self) -> None:
        closed = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
        dead = f"http://127.0.0.1:{closed.server_address[1]}"
        closed.server_close()
        expanded = llm_client.expand_prompt(dead, "a lighthouse", timeout=3.0)
        self.assertEqual(expanded["source"], "offline")
        self.assertEqual(expanded["positive"], "a lighthouse")
        probed = llm_client.probe(dead, timeout=3.0)
        self.assertFalse(probed["ok"])
        self.assertEqual(probed["status"], 0)
        self.assertTrue(probed["error"])

    def test_chat_with_an_explicit_model(self) -> None:
        answered = llm_client.chat(self.base, "hello", model="iq3_s", timeout=5.0)
        self.assertTrue(answered["ok"], msg=str(answered))
        self.assertEqual(answered["content"], "1girl, smile, blue_sky")
        self.assertEqual(answered["model"], "iq3_s")
        self.assertEqual(answered["finish_reason"], "stop")
        self.assertEqual(answered["usage"]["completion_tokens"], 5)
        self.assertEqual(set(_StubHandler.seen), {"/v1/chat/completions"})

    def test_chat_without_a_model_resolves_one_first(self) -> None:
        answered = llm_client.chat(self.base, "hello", timeout=5.0)
        self.assertTrue(answered["ok"], msg=str(answered))
        self.assertEqual(set(_StubHandler.seen), {"/v1/models", "/v1/chat/completions"})

    def test_chat_reports_an_empty_completion(self) -> None:
        _StubHandler.routes["/v1/chat/completions"] = {"choices": []}
        answered = llm_client.chat(self.base, "hello", model="iq3_s", timeout=5.0)
        self.assertFalse(answered["ok"])
        self.assertEqual(answered["content"], "")
        self.assertEqual(answered["error"], "empty completion content")

    def test_empty_prompt_never_touches_the_network(self) -> None:
        expanded = llm_client.expand_prompt(self.base, "   ", timeout=5.0)
        self.assertEqual(expanded["positive"], "")
        self.assertEqual(expanded["log"], ["empty prompt; nothing to expand"])
        self.assertEqual(_StubHandler.seen, [])

    def test_tag_splitting_dedupes_filters_and_caps(self) -> None:
        tags = llm_client._split_tags('1girl, "SMILE", smile, none, please, blue_sky\nrain, coat')
        self.assertEqual(tags, ["1girl", "SMILE", "blue_sky", "rain", "coat"])
        many = llm_client._split_tags(", ".join(f"t{i}" for i in range(120)))
        self.assertEqual(len(many), llm_client.TAG_LIMIT)
        self.assertEqual(many[0], "t0")
        long_tag = llm_client._split_tags("x" * 300)
        self.assertEqual(len(long_tag[0]), 96)
