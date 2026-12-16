"""Stage B keeps exactly one model on the card, and proves it in the ordering.

A 5070 with its L2 cache demoted has ~7.4 GiB free, and the draw used to ask for
more than that: the UNet (~5.1 GiB) stayed resident through a full-size VAE
decode, both the sampler and the decode ran outside ``no_grad``, and nothing was
handed back before ``l2_promote`` came asking for 5.5 GiB a heartbeat after the
PNG landed.  What these tests hold is the handover itself rather than the pixel:
the latent grid is planned from the checkpoint header, denoising runs grad-free,
the UNet is *gone* before the VAE loader is entered, the picture is on the host
before the VAE is dropped, and the allocator gets its blocks back on the blown-up
path too.

Covered:

* the standard path runs ``unet_load -> sampler -> release -> vae_load ->
  decode -> release``, with the UNet weakref already dead at ``vae_load``;
* no autograd inside ``run_sampler`` or ``vae.decode``, and ``rescale=True``;
* an injected ``vae_loader`` (a mock with its own stride) is still probed first,
  so mock geometry survives and the standard loader is never called;
* a sampler blowup releases the card, never reaches the VAE, and leaves the
  session unrendered -- and so does a blowup while the conditioning is built,
  which is the other half of the window the UNet is on the card for;
* the header plan equals what ``load_sdxl_vae_only`` reports, so the grid -- and
  with it the picture -- is unchanged (synthetic SDXL, diffusers only).
"""

from __future__ import annotations

import gc
import sys
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_jit_synthesis_session import (
    HAVE_DIFFUSERS,
    PNG_MAGIC,
    PROMPT_DIM,
    JitSessionTestCase,
    config,
    tap,
)
from xmoe_rw import jit_synthesis as J
from xmoe_rw.jit_synthesis import STAGE_FINISHED, STAGE_RENDERED, JitSynthesisSession
from xmoe_rw.loaders import sdxl_runtime as R


class FakeVae:
    """Enough of a ``VaeHandle`` to plan a grid and answer exactly one decode."""

    def __init__(self, events: List[str], sink: Dict[str, Any], *, levels: int = 4) -> None:
        self.config: Dict[str, Any] = {"block_out_channels": tuple([8] * int(levels))}
        self._events = events
        self._sink = sink

    def decode(self, latent: torch.Tensor, *, rescale: bool = True) -> torch.Tensor:
        self._events.append("vae_decode")
        self._sink["decode_grad_enabled"] = bool(torch.is_grad_enabled())
        self._sink["decode_rescale"] = bool(rescale)
        return torch.zeros(1, 3, 8, 8, dtype=torch.float32)


class OneModelAtATimeTest(JitSessionTestCase):
    """Every stage-B handover, watched step by step on CPU."""

    def setUp(self) -> None:
        self.events: List[str] = []
        self.sink: Dict[str, Any] = {}

    # -------------------------------------------------------------- the fixtures
    def session_ready(self) -> JitSynthesisSession:
        """A session that finished phase A, so ``render`` is next in line."""
        tmp = self.state_dir()
        session = JitSynthesisSession(
            config(
                tmp,
                decode_vae=True,
                bootstrap_steps=3,
                evolve_steps=2,
                finish_steps=2,
                steps=2,
            )
        )
        session.start_pre_evolve(tap(16), "a red fox at dusk", threaded=False)
        session.finish_evolve(tap(6, seed=9), "a red fox at dusk")
        return session

    def _unet_loader(self) -> Any:
        events, sink = self.events, self.sink

        def load(checkpoint: str, *, device: str, dtype: Any) -> SimpleNamespace:
            events.append("unet_load")
            spec = R.tiny_unet_spec(channels=(8, 16), context_dim=PROMPT_DIM, emb_dim=0)
            model = R.build_unet_from_spec(spec, heads=2).to(device, dtype)
            sink["unet"] = weakref.ref(model)
            return SimpleNamespace(model=model, spec=spec, n_tensors=1234, weight_bytes=4321)

        return load

    def _sampler(self, *, boom: Optional[BaseException]) -> Any:
        events, sink = self.events, self.sink
        real = J.sampler_mod.run_sampler

        def run(model_fn: Any, **kw: Any) -> Any:
            events.append("sampler_start")
            sink["sampler_grad_enabled"] = bool(torch.is_grad_enabled())
            try:
                if boom is not None:
                    raise boom
                out = real(model_fn, **kw)
                sink["sampler_latents_device"] = str(out[0].device)
                return out
            finally:
                events.append("sampler_end")

        return run

    def _vae_loader(self) -> Any:
        events, sink = self.events, self.sink

        def load(checkpoint: str, *, device: str, dtype: Any) -> FakeVae:
            events.append("vae_load")
            gc.collect()
            held = sink.get("unet")
            sink["unet_alive_at_vae_load"] = bool(held is not None and held() is not None)
            handle = FakeVae(events, sink)
            sink["vae"] = weakref.ref(handle)
            return handle

        return load

    def _release(self) -> Any:
        events = self.events
        real = J.release_card

        def release() -> None:
            events.append("release_card")
            real()

        return release

    def _watch(self, *, boom: Optional[BaseException] = None) -> Any:
        return (
            mock.patch.object(J.sampler_mod, "run_sampler", self._sampler(boom=boom)),
            mock.patch.object(J, "release_card", self._release()),
            mock.patch.object(R, "load_sdxl_vae_only", self._vae_loader()),
        )

    # ------------------------------------------------------------------- the tests
    def draw(self, session: JitSynthesisSession, **kw: Any) -> Dict[str, Any]:
        first, second, third = self._watch(**kw)
        with first, second, third:
            session.unet_loader = self._unet_loader()
            return session.render(out_png=str(self.state_dir() / "draw.png"))

    def test_the_unet_is_gone_before_the_vae_is_loaded(self) -> None:
        row = self.draw(self.session_ready())

        self.assertEqual(
            [
                "unet_load",
                "sampler_start",
                "sampler_end",
                "release_card",
                "vae_load",
                "vae_decode",
                "release_card",
            ],
            self.events,
        )
        # the release that matters: the module was already unreachable
        self.assertFalse(bool(self.sink["unet_alive_at_vae_load"]))
        self.assertFalse(bool(self.sink["decode_grad_enabled"]))
        self.assertTrue(bool(self.sink["decode_rescale"]))

        render = row["render"]
        self.assertTrue(bool(row["png"]["ok"]), msg=str(row["png"]))
        self.assertTrue(bool(render["decode_vae"]))
        self.assertEqual(8, int(render["vae_down_factor"]))
        self.assertEqual(1234, int(render["unet"]["n_tensors"]))
        self.assertEqual(4321, int(render["unet"]["weight_bytes"]))
        self.assertEqual(STAGE_RENDERED, str(row["state"]))

        gc.collect()
        self.assertIsNone(self.sink["vae"](), "the VAE outlived its own decode")

    def test_neither_the_sampler_nor_the_decode_runs_under_autograd(self) -> None:
        self.draw(self.session_ready())
        self.assertFalse(bool(self.sink["sampler_grad_enabled"]))
        self.assertFalse(bool(self.sink["decode_grad_enabled"]))
        self.assertEqual("cpu", str(self.sink["sampler_latents_device"]))

    def test_a_blowup_still_hands_the_card_back_and_never_reaches_the_vae(self) -> None:
        session = self.session_ready()
        with self.assertRaises(RuntimeError) as caught:
            self.draw(session, boom=RuntimeError("CUDA out of memory"))
        self.assertIn("out of memory", str(caught.exception))

        self.assertEqual(
            ["unet_load", "sampler_start", "sampler_end", "release_card"], self.events
        )
        self.assertEqual(STAGE_FINISHED, session.stage)
        gc.collect()
        held = self.sink["unet"]
        self.assertIsNone(held(), "the UNet survived a blown-up draw")

    def test_a_blowup_while_conditioning_also_hands_the_card_back(self) -> None:
        """An OOM before the sampler retires the UNet too, and never draws."""
        session = self.session_ready()

        def condition(*args: Any, **kw: Any) -> Any:
            raise RuntimeError("CUDA out of memory while conditioning")

        first, second, third = self._watch()
        with (
            first,
            second,
            third,
            mock.patch.object(type(session.bank), "condition", condition),
        ):
            session.unet_loader = self._unet_loader()
            with self.assertRaises(RuntimeError) as caught:
                session.render(out_png=str(self.state_dir() / "unbuilt.png"))
        self.assertIn("out of memory", str(caught.exception))

        # nothing was ever sampled, and the card was still handed back once
        self.assertEqual(["unet_load", "release_card"], self.events)
        self.assertEqual(STAGE_FINISHED, session.stage)
        gc.collect()
        held = self.sink["unet"]
        self.assertIsNone(held(), "the UNet survived a conditioning blowup")

    def test_an_injected_vae_loader_keeps_its_own_geometry(self) -> None:
        """A mock stride (2x here) is honoured and the standard loader sits out."""
        session = self.session_ready()
        real = J.sampler_mod.run_sampler
        events = self.events

        def probe(checkpoint: str, *, device: str, dtype: Any) -> FakeVae:
            events.append("vae_probe")
            return FakeVae(events, self.sink, levels=2)

        def sampler(model_fn: Any, **kw: Any) -> Any:
            events.append("sampler_start")
            try:
                return real(model_fn, **kw)
            finally:
                events.append("sampler_end")

        standard = mock.Mock(name="load_sdxl_vae_only")
        with (
            mock.patch.object(J.sampler_mod, "run_sampler", sampler),
            mock.patch.object(R, "load_sdxl_vae_only", standard),
        ):
            session.unet_loader = self._unet_loader()
            session.vae_loader = probe
            row = session.render(out_png=str(self.state_dir() / "probe.png"))

        self.assertEqual(
            ["unet_load", "vae_probe", "sampler_start", "sampler_end", "vae_decode"],
            events,
        )
        standard.assert_not_called()
        render = row["render"]
        self.assertEqual(2, int(render["vae_down_factor"]))
        self.assertEqual(32, int(render["latent_side"]))
        self.assertTrue(bool(render["decode_vae"]))


@unittest.skipUnless(HAVE_DIFFUSERS, "the synthetic SDXL fixture needs diffusers")
class LatentGridPlannedFromTheHeaderTest(JitSessionTestCase):
    """The header plan is the loaded VAE stride, so the picture is unchanged."""

    def setUp(self) -> None:
        self.tmp = self.state_dir()
        self.checkpoint = self.tmp / "sdxl.safetensors"
        R.write_synthetic_sdxl(
            self.checkpoint,
            channels=(8, 16),
            context_dim=PROMPT_DIM,
            dtype="F16",
            with_clip=True,
        )

    def _session(self) -> JitSynthesisSession:
        return JitSynthesisSession(
            config(
                self.tmp,
                checkpoint=str(self.checkpoint),
                decode_vae=True,
                bootstrap_steps=3,
                evolve_steps=2,
                finish_steps=2,
                steps=2,
            )
        )

    def test_the_plan_matches_the_loaded_vae(self) -> None:
        session = self._session()
        planned = session._planned_vae_down_factor(str(self.checkpoint))
        loaded = R.load_sdxl_vae_only(
            str(self.checkpoint), device="cpu", dtype=torch.float16
        )
        try:
            self.assertEqual(2, planned)
            self.assertEqual(session._vae_down_factor(loaded), planned)
        finally:
            del loaded
        # a file with nothing readable still plans a grid rather than raising
        self.assertEqual(8, session._planned_vae_down_factor(""))
        self.assertEqual(8, session._planned_vae_down_factor(str(self.tmp / "absent")))

    def test_the_draw_keeps_the_grid_it_would_always_have_had(self) -> None:
        session = self._session()
        session.start_pre_evolve(tap(16), "a red fox at dusk", threaded=False)
        session.finish_evolve(tap(6, seed=9), "a red fox at dusk")
        target = self.tmp / "planned.png"
        row = session.render(out_png=str(target))
        render = row["render"]
        self.assertTrue(bool(row["png"]["ok"]), msg=str(row["png"]))
        self.assertEqual(PNG_MAGIC, target.read_bytes()[: len(PNG_MAGIC)])
        self.assertTrue(bool(render["decode_vae"]))
        self.assertEqual(2, int(render["vae_down_factor"]))
        self.assertEqual(64 // 2, int(render["latent_side"]))
        self.assertGreater(int(render["unet"]["n_tensors"]), 0)
        self.assertEqual(0, int(row["clip_tensors_read"]))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
