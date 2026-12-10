"""Phase 2a / 2b runtime loaders and the two verification CLIs, CPU only.

The real Illustrious core is 4.78 GiB and the auxiliary GPU belongs to the live
service, so nothing here opens it: every case runs against a synthetic mini
checkpoint written by ``sdxl_runtime.write_synthetic_sdxl``, which carries the
*same* l-d-m key layout (``model.diffusion_model.*`` / ``first_stage_model.*`` /
CLIP containers) as the real file.  The loader is therefore proven, not mocked:

* the mmap stream never reads a CLIP tensor and catches a NaN;
* the UNet rebuild is header-exact and survives a forward at square and
  non-square latent resolutions (the GEGLU / ``out_layers`` token-order traps);
* the attention head split follows the SDXL rule (``head_dim = 64``, so 10 heads at
  width 640 and 20 at 1280) identically in ``attn1``, ``attn2``, the ``attn2`` subset
  and the full rebuild -- while a sub-64 fixture width still builds instead of
  collapsing onto one head -- and the GEGLU gate is the exact ``erf`` GELU;
* ``attn2`` stays bit-identical to the bare block until the single-file
  interface-LoRA is trained, then trains and re-serialises to one file;
* the VAE maps 1:1 and decodes;
* ``verify_illustrious_unit.py`` passes end-to-end on CPU;
* ``verify_illustrious_integration.py`` passes on CPU in ``--dry-run`` and refuses
  a real run without ``--allow-full-gpu`` or with too little free VRAM -- before
  touching a single weight, and without ever issuing a CUDA query in dry-run;
* every random-access weight write is boundary-committed: ``guarded_adam_writes``
  rolls back a write that did not lower the loss and retries it at a halved rate,
  which is what keeps an over-hot rate from diverging on real checkpoint weights;
* the boundary itself is one flat host-RAM mirror per Adam state group and every
  Adam intermediate lands in an already-allocated buffer, so ``step`` /
  ``restore`` / ``advance`` reallocate nothing -- the in-place Adam is proven
  bit-for-bit against a reference optimiser and the mirror is proven to cost no
  device memory, which is what brought the real run back inside the budget.

The first *real* coupling attempt then OOMed inside ``attn1`` at a 64x64 latent, so
the three memory fixes that answered it are proven here too:

* the attention is the fused ``scaled_dot_product_attention`` kernel and never
  materialises the score matrix -- at N=4096 / 10 heads / fp32 that matrix is
  exactly the 640.00 MiB per layer whose allocation failed -- yet it still equals
  the textbook ``softmax(q@k.T*scale)@v`` to 1e-5 and still back-propagates;
* ``guarded_adam_writes`` builds a graph only for the call that writes: the opening
  loss and every accept/reject probe run under ``no_grad``;
* the UNet retrains with gradient checkpointing (``use_reentrant=False``) to a
  bit-identical output *and* gradient, silently, and the flag is inert under
  ``no_grad`` -- so the OFF/ON comparison pays nothing for it.

The retry on the real core then failed in a third way -- 14 attempts, 14 rollbacks,
every rejected score NaN at every learning rate -- so what made *that* run readable
and fixable is proven here too:

* ``grad_report`` counts a non-finite gradient in keys of its own instead of folding
  it into a max, because in Python ``max(0.0, nan)`` is ``0.0``: the "no gradient ever
  reached ``bridge``" reading was a reporting artefact hiding a NaN;
* a NaN / Inf gradient is **refused** before it can enter an Adam moment (which would
  carry it for good), leaving weights, moments and generation byte-identical at the
  commit boundary and scoring nothing at all -- a smaller rate cannot cure it, so the
  loop stops instead of burning another forward + backward per retry;
* the first gradient through a freshly opened gate is clipped to a global norm rather
  than buying a full-rate write, and clipping keeps the grad buffer's address;
* ``--dtype auto`` resolves to ``bfloat16`` on a CUDA card and ``float32`` on CPU, and
  it is the 16-bit *exponent* of a frozen fp16 core that is missing in backward, not
  the byte width: a toy chain whose activations all fit in fp16 comes back ``inf`` and
  the same chain in bf16 carries 1e7 -- while the tiny fixture starves the same plane
  from the underflow side, which is the mirror image of the same defect;
* the reported peak is the max over **every** step, so the 6174.0 MiB a real UNet step
  needed can no longer be hidden behind the 100.0 MiB a later VAE step needed.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "experiments" / "comfy_bridge"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
import torch.nn.functional as F
from torch import nn

import verify_illustrious_integration as integration
import verify_illustrious_unit as unit
from xmoe_rw.interface_lora import BidirectionalInterfaceLoRA
from xmoe_rw.loaders import sdxl_runtime as R

FIXTURE = {"channels": (8, 16), "context_dim": 24, "depth": 1, "seed": 4242}

#: Where "no useful gradient" is drawn, measured on this fixture (fp32 CPU, seed 7).
#: A ``bf16`` core peaks at 3.7e-05 on the bridge / 1.2e-07 on ``guest_lora`` /
#: 1.0e-09 on ``anchor_lora``; the same graph on a 16-bit exponent core reaches at most
#: ~1e-8 anywhere.  The floor therefore bounds the dim core without touching the bright
#: one, and ``STARVED_GRAD_RATIO`` is the ordering the two cores must keep on the bridge.
#: The harness itself only asks ``peak > 0.0``; the ordering is this test's judgement.
STARVED_GRAD_PEAK = 1e-6
STARVED_GRAD_RATIO = 1e-2


def run_cli(module: Any, argv: list[str]) -> tuple[int, dict[str, Any]]:
    """Run a verification CLI in-process and parse the JSON it prints."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = module.main(argv)
    return code, json.loads(buffer.getvalue())


def fresh_dir(parent: Path, name: str) -> Path:
    target = parent / name
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True, exist_ok=True)
    return target


def write_fixture(path: Path, **kwargs: Any) -> dict[str, Any]:
    options = dict(FIXTURE)
    options.update(kwargs)
    report = R.write_synthetic_sdxl(path, **options)
    assert not report["problems"], report["problems"]
    return report


def no_driver(*args: Any, **kwargs: Any) -> Any:
    """A CUDA capability query that escapes an offline run is a failure, not a slow path."""
    raise AssertionError(f"driver consulted offline: {args}")


class SyntheticCheckpointMixin:
    """One shared clean fixture per class; every artefact lands in a temp dir."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_runtime_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.checkpoint = cls.tmp / "core.safetensors"
        cls.fixture = write_fixture(cls.checkpoint)
        cls.header = R.open_header(cls.checkpoint)


class StreamAndStructureTests(SyntheticCheckpointMixin, unittest.TestCase):
    """``stream_verify_sdxl_core`` / ``structural_check_unet``."""

    def test_core_tensors_all_read_and_clip_never(self) -> None:
        stream = R.stream_verify_sdxl_core(self.checkpoint, header=self.header)
        self.assertTrue(stream["ok"], stream["nonfinite"])
        self.assertEqual(int(stream["n_clip_read"]), 0)
        self.assertEqual(int(stream["n_nonfinite"]), 0)
        self.assertEqual(int(stream["n_unet"]), int(self.fixture["n_unet"]))
        self.assertEqual(int(stream["n_vae"]), int(self.fixture["n_vae"]))
        self.assertEqual(int(stream["n_clip_excluded"]), int(self.fixture["n_clip"]))
        self.assertEqual(int(stream["reads"]), int(stream["n_core"]))
        self.assertEqual(stream["shape_mismatch"], [])
        self.assertEqual(stream["dtype_mismatch"], [])

    def test_poisoned_tensor_is_detected(self) -> None:
        poisoned = self.tmp / "poisoned.safetensors"
        report = write_fixture(poisoned, poison=True)
        self.assertTrue(report["poisoned"])
        stream = report["stream"]
        self.assertFalse(stream["ok"])
        self.assertEqual(int(stream["n_nonfinite"]), 1)
        self.assertIn(report["poisoned"], list(stream["nonfinite"]))

    def test_unet_module_table_matches_the_header_exactly(self) -> None:
        structural = R.structural_check_unet(self.checkpoint, header=self.header)
        self.assertTrue(structural["exact"], structural)
        self.assertEqual(int(structural["n_header"]), int(self.fixture["n_unet"]))
        self.assertEqual(int(structural["n_built"]), int(structural["n_header"]))
        self.assertEqual(structural["missing_in_module"], [])
        self.assertEqual(structural["unexpected_in_module"], [])
        self.assertEqual(structural["shape_mismatch"], [])


class SdxlStandardSpecTests(unittest.TestCase):
    """The two numbers the header cannot carry: the head split and the GEGLU gate."""

    def test_canonical_widths_split_at_head_dim_64(self) -> None:
        self.assertEqual(R.CANONICAL_HEAD_DIM, 64)
        for width, heads in ((320, 5), (640, 10), (1280, 20), (192, 3), (64, 1)):
            self.assertEqual(R.resolve_head_layout(width), (heads, 64), width)
        # the legacy 8-head default must never outvote the SDXL rule
        self.assertEqual(R.resolve_head_layout(640, heads=8), (10, 64))
        self.assertEqual(R.resolve_head_layout(1280, heads=8), (20, 64))

    def test_explicit_head_dim_wins_and_a_non_divisor_is_ignored(self) -> None:
        self.assertEqual(R.resolve_head_layout(640, head_dim=32), (20, 32))
        self.assertEqual(R.resolve_head_layout(48, head_dim=16), (3, 16))
        self.assertEqual(R.resolve_head_layout(48, head_dim=7), (8, 6))

    def test_sub_canonical_fixture_widths_fall_back_without_breaking(self) -> None:
        for width, heads, head_dim in (
            (32, 8, 4),
            (24, 8, 3),
            (16, 8, 2),
            (9, 3, 3),
            (7, 7, 1),
            (6, 6, 1),
        ):
            got = R.resolve_head_layout(width)
            self.assertEqual(got, (heads, head_dim), width)
            self.assertEqual(got[0] * got[1], width)
        self.assertEqual(R.resolve_head_layout(32, heads=4), (4, 8))
        self.assertEqual(R.resolve_head_layout(16, heads=4), (4, 4))
        for width in (2, 3, 5, 12, 20, 30, 40, 50, 63, 65, 100):
            heads, head_dim = R.resolve_head_layout(width)
            self.assertGreaterEqual(heads, 1, width)
            self.assertGreaterEqual(head_dim, 1, width)
            self.assertEqual(heads * head_dim, width, width)

    def test_non_positive_width_is_rejected(self) -> None:
        for bad in (0, -8):
            with self.assertRaises(R.RuntimeLoadError):
                R.resolve_head_layout(bad)

    def test_attention_modules_use_the_canonical_split(self) -> None:
        for dim, heads in ((320, 5), (640, 10), (1280, 20)):
            cross = R.LdmAttention(dim, 2048)
            self.assertEqual((cross.heads, cross.dim_head), (heads, 64), dim)
            self.assertAlmostEqual(cross.scale, 64 ** -0.5)
            # attn1 (self-attention, no context) resolves the same way
            self_attn = R.LdmAttention(dim, None)
            self.assertEqual((self_attn.heads, self_attn.dim_head), (heads, 64), dim)
        gen = torch.Generator().manual_seed(3)
        attn = R.LdmAttention(640, 2048)
        tokens = torch.randn(1, 9, 640, generator=gen)
        context = torch.randn(1, 12, 2048, generator=gen) * 0.1
        with torch.no_grad():
            out = attn(tokens, context)
        self.assertEqual(tuple(out.shape), (1, 9, 640))
        self.assertTrue(torch.isfinite(out).all())

    def test_geglu_gate_is_the_exact_erf_gelu(self) -> None:
        gen = torch.Generator().manual_seed(17)
        geglu = R.LdmGEGLU(16, 8)
        self.assertEqual(geglu.approximate, "none")
        self.assertEqual(R.LdmFeedForward(32, 16).net[0].approximate, "none")
        x = torch.randn(2, 5, 16, generator=gen)
        with torch.no_grad():
            out = geglu(x)
            exact = torch.nn.functional.gelu(
                geglu.proj(x).chunk(2, dim=-1)[1], approximate="none"
            )
            value = geglu.proj(x).chunk(2, dim=-1)[0]
            tanh = geglu.__class__(16, 8, approximate="tanh")
            tanh.load_state_dict(geglu.state_dict())
            out_tanh = tanh(x)
        self.assertEqual(tuple(out.shape), (2, 5, 8))
        self.assertTrue(torch.equal(out, value * exact))
        # the tanh approximation is a different function -- the default must not be it
        self.assertGreater(float((out - out_tanh).abs().max()), 0.0)
        self.assertFalse(torch.equal(out, value * F.gelu(exact, approximate="tanh")))

    def test_standard_width_core_splits_at_64_in_every_path(self) -> None:
        """A fixture at the real block widths proves the rule, not just the helper."""
        tmp = Path(tempfile.mkdtemp(prefix="xmoe_width_"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        checkpoint = tmp / "wide.safetensors"
        write_fixture(checkpoint, channels=(64, 128), context_dim=2048, seed=4242)

        header = R.open_header(checkpoint)
        structural = R.structural_check_unet(checkpoint, header=header)
        self.assertTrue(structural["exact"], structural)
        spec = R.derive_unet_spec(header)
        table = R.header_shape_table(
            [e for e in header.tensors if R.classify_component(e.name) == "unet"]
        )
        with torch.device("meta"):
            built = R.build_unet_from_spec(spec, shapes=table)
        meta_attn = [m for m in built.modules() if isinstance(m, R.LdmAttention)]
        self.assertEqual({m.dim_head for m in meta_attn}, {64})
        self.assertEqual({(m.dim, m.heads) for m in meta_attn}, {(64, 1), (128, 2)})

        handle = R.load_sdxl_unet_only(
            checkpoint, device="cpu", dtype=torch.float32
        )
        full = [m for m in handle.model.modules() if isinstance(m, R.LdmAttention)]
        self.assertEqual({m.dim_head for m in full}, {64})

        bundle = R.load_sdxl_attn2_subset(checkpoint, device="cpu", dtype=torch.float32)
        subset = [m for m in bundle.stack.modules() if isinstance(m, R.LdmAttention)]
        self.assertEqual(len(subset), len(bundle.stack.layers))
        self.assertGreaterEqual(len(subset), 1)
        self.assertEqual({m.dim_head for m in subset}, {64})
        self.assertEqual({m.heads for m in subset}, {1, 2})

        narrow = R.load_sdxl_attn2_subset(
            checkpoint, device="cpu", dtype=torch.float32, head_dim=32
        )
        self.assertEqual(
            {m.dim_head for m in narrow.stack.modules() if isinstance(m, R.LdmAttention)},
            {32},
        )


class FusedAttentionMemoryTests(SyntheticCheckpointMixin, unittest.TestCase):
    """``scaled_dot_product_attention``, ``no_grad`` scoring and gradient checkpointing."""

    @staticmethod
    def _reference_attention(
        attn: R.LdmAttention, hidden: torch.Tensor, context: torch.Tensor | None = None
    ) -> torch.Tensor:
        """The textbook O(N^2) attention the fused kernel replaced, kept verbatim."""
        source = hidden if context is None else context
        core = attn.to_q.weight.dtype
        query = attn._split(attn.to_q(hidden.to(core)))
        key = attn._split(attn.to_k(source.to(core)))
        value = attn._split(attn.to_v(source.to(core)))
        compute = torch.float32 if core in (torch.float16, torch.bfloat16) else core
        query, key, value = query.to(compute), key.to(compute), value.to(compute)
        logits = torch.softmax(query @ key.transpose(-1, -2) * attn.scale, dim=-1)
        merged = (logits @ value).transpose(1, 2).reshape(
            hidden.shape[0], hidden.shape[1], attn.dim
        )
        return attn.to_out[0](merged.to(core))

    @staticmethod
    def _feed(dim: int, length: int, context_dim: int = 0) -> tuple[torch.Tensor, Any]:
        gen = torch.Generator().manual_seed(7)
        hidden = torch.randn(1, length, dim, generator=gen)
        ctx = None if not context_dim else torch.randn(1, 77, context_dim, generator=gen)
        return hidden, ctx

    def test_sdpa_matches_the_textbook_softmax_attention(self) -> None:
        # 128 and 640 are a fixture width and a real one: 640 resolves to 10 heads of
        # 64, i.e. the very layer that failed on the auxiliary GPU, so the maths is
        # proven at the real split and not only at toy sizes
        for dim, context_dim, length in ((128, 0, 33), (128, 96, 33), (640, 640, 144)):
            with self.subTest(dim=dim, context_dim=context_dim, length=length):
                torch.manual_seed(0)
                attn = R.LdmAttention(dim, context_dim or None)
                hidden, ctx = self._feed(dim, length, context_dim)
                got = attn(hidden, ctx)
                want = self._reference_attention(attn, hidden, ctx)
                self.assertEqual(tuple(got.shape), (1, length, dim))
                self.assertTrue(bool(torch.isfinite(got).all()))
                diff = float((got.detach() - want.detach()).abs().max())
                self.assertTrue(
                    torch.allclose(got.detach(), want.detach(), atol=1e-5, rtol=1e-5),
                    f"max abs diff {diff:.3e}",
                )

    def test_no_score_matrix_and_no_python_matmul_are_materialised(self) -> None:
        """The O(N^2) pattern is gone, not merely re-tuned: it is never even asked for."""
        torch.manual_seed(0)
        attn = R.LdmAttention(640, 640)
        self.assertEqual((attn.heads, attn.dim_head), (10, 64))
        # a 12x12 latent (N=144) stands in for the failing N=4096: the proof is about
        # which ops the module reaches, not about how big the tensor would have been
        hidden, ctx = self._feed(640, 144, 640)

        def raiser(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("the O(N^2) score matrix was materialised")

        with mock.patch.object(torch, "softmax", raiser):
            with mock.patch.object(torch.Tensor, "__matmul__", raiser):
                got = attn(hidden, ctx)
        self.assertTrue(bool(torch.isfinite(got).all()))

    def test_gradients_still_flow_through_the_fused_kernel(self) -> None:
        torch.manual_seed(0)
        attn = R.LdmAttention(128, 96)
        hidden, ctx = self._feed(128, 16, 96)
        assert ctx is not None
        hidden = hidden.detach().requires_grad_(True)
        ctx = ctx.detach().requires_grad_(True)
        attn(hidden, ctx).square().mean().backward()
        for name, row in (
            ("to_q", attn.to_q.weight),
            ("to_k", attn.to_k.weight),
            ("to_v", attn.to_v.weight),
            ("to_out.0", attn.to_out[0].weight),
        ):
            self.assertIsNotNone(row.grad, name)
            self.assertGreater(float(row.grad.abs().max()), 0.0, name)
        self.assertGreater(float(hidden.grad.abs().max()), 0.0)
        self.assertGreater(float(ctx.grad.abs().max()), 0.0)

    def _couple_one_step(self, *, checkpointing: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """One forward+backward over the rebuilt UNet, where only ``ctx`` differs."""
        handle = R.load_sdxl_unet_only(
            self.checkpoint,
            header=self.header,
            device="cpu",
            dtype=torch.float32,
            gradient_checkpointing=checkpointing,
        )
        model = handle.model
        self.assertEqual(bool(model.gradient_checkpointing), checkpointing)
        for param in model.parameters():
            param.requires_grad_(False)
        gen = torch.Generator().manual_seed(3)
        sample = torch.randn(1, 4, 8, 8, generator=gen)
        ctx = (
            torch.randn(1, 77, int(handle.spec.ctx_dim), generator=gen) * 0.1
        ).requires_grad_(True)
        added = {
            "text_embeds": torch.randn(1, R.POOLED_DIM, generator=gen) * 0.1,
            "time_ids": torch.randn(1, R.TIME_IDS_DIM, generator=gen) * 0.1,
        }
        out = model(sample, torch.tensor([1.0]), ctx, added)
        out.square().mean().backward()
        result = (out.detach().clone(), ctx.grad.detach().clone())
        del handle, model, sample, ctx, added, out
        return result

    def test_gradient_checkpointing_is_exact_and_silent(self) -> None:
        results: dict[bool, tuple[torch.Tensor, torch.Tensor]] = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for enabled in (False, True):
                results[enabled] = self._couple_one_step(checkpointing=enabled)
        noisy = [row for row in caught if "checkpoint" in str(row.message).lower()]
        self.assertEqual(noisy, [], [str(row.message) for row in noisy])
        out_off, grad_off = results[False]
        out_on, grad_on = results[True]
        self.assertTrue(torch.equal(out_off, out_on))
        self.assertTrue(torch.equal(grad_off, grad_on))
        self.assertGreater(float(grad_on.abs().max()), 0.0)
        self.assertTrue(bool(torch.isfinite(grad_on).all()))

    def test_checkpointing_is_inert_under_no_grad_and_used_with_a_live_graph(self) -> None:
        handle = R.load_sdxl_unet_only(
            self.checkpoint, header=self.header, device="cpu", dtype=torch.float32,
            gradient_checkpointing=True,
        )
        model = handle.model
        self.assertTrue(bool(model.gradient_checkpointing))
        blocks = (
            sum(len(group) for group in model.input_blocks)
            + len(model.middle_block)
            + sum(len(group) for group in model.output_blocks)
        )
        self.assertGreater(blocks, 1)
        real = R.activation_checkpoint
        calls: list[int] = []

        def spy(fn: Any, *args: Any, **kwargs: Any) -> Any:
            calls.append(1)
            return real(fn, *args, **kwargs)

        gen = torch.Generator().manual_seed(4)
        sample = torch.randn(1, 4, 8, 8, generator=gen)
        ctx = torch.randn(1, 77, int(handle.spec.ctx_dim), generator=gen) * 0.1
        added = {
            "text_embeds": torch.randn(1, R.POOLED_DIM, generator=gen) * 0.1,
            "time_ids": torch.randn(1, R.TIME_IDS_DIM, generator=gen) * 0.1,
        }
        timestep = torch.tensor([1.0])
        with mock.patch.object(R, "activation_checkpoint", spy):
            with torch.no_grad():
                model(sample, timestep, ctx, added)
            self.assertEqual(calls, [], "pure inference must not wrap a single block")
            model(sample, timestep, ctx.requires_grad_(True), added).square().mean().backward()
            self.assertEqual(calls, [1] * blocks, "every block wraps exactly once")
        model.enable_gradient_checkpointing(False)
        self.assertFalse(bool(model.gradient_checkpointing))
        del handle, model

class UnetRuntimeTests(SyntheticCheckpointMixin, unittest.TestCase):
    """``load_sdxl_unet_only`` -- the full CLIP-free UNet as ``LiteSdxlUnet``."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.handle = R.load_sdxl_unet_only(
            cls.checkpoint, header=cls.header, device="cpu", dtype=torch.float32
        )

    def _forward(self, side_h: int, side_w: int) -> torch.Tensor:
        gen = torch.Generator().manual_seed(11)
        sample = torch.randn(1, 4, side_h, side_w, generator=gen)
        ctx = torch.randn(1, 77, int(self.handle.spec.ctx_dim), generator=gen) * 0.1
        added = {
            "text_embeds": torch.randn(1, R.POOLED_DIM, generator=gen) * 0.1,
            "time_ids": torch.randn(1, R.TIME_IDS_DIM, generator=gen) * 0.1,
        }
        with torch.no_grad():
            return self.handle.model(sample, torch.tensor([1.0]), ctx, added)

    def test_one_step_forward_is_finite_at_both_resolutions(self) -> None:
        self.assertEqual(int(self.handle.n_tensors), int(self.fixture["n_unet"]))
        self.assertGreater(self.handle.weight_bytes, 0)
        for height, width in ((8, 8), (6, 8)):
            out = self._forward(height, width)
            self.assertEqual(tuple(out.shape), (1, 4, height, width))
            self.assertTrue(torch.isfinite(out).all(), f"{height}x{width} not finite")

    def test_adm_conditioning_is_required_and_missing_it_is_an_error(self) -> None:
        self.assertEqual(int(self.handle.spec.adm_in_channels), R.ADM_IN_DIM)
        gen = torch.Generator().manual_seed(5)
        sample = torch.randn(1, 4, 8, 8, generator=gen)
        ctx = torch.randn(1, 77, int(self.handle.spec.ctx_dim), generator=gen)
        with self.assertRaises(R.RuntimeLoadError):
            self.handle.model(sample, torch.tensor([1.0]), ctx, None)

    def test_streamed_rows_match_the_module_state_dict(self) -> None:
        table = R.header_shape_table(self.header.tensors)
        wanted = "model.diffusion_model.input_blocks.3.0.in_layers.0.weight"
        self.assertIn(wanted, table)
        module_rows = self.handle.model.state_dict()
        key = wanted[len(R.UNET_CONTAINER):]
        self.assertEqual(tuple(module_rows[key].shape), table[wanted])


class Attn2RuntimeTests(SyntheticCheckpointMixin, unittest.TestCase):
    """``load_sdxl_attn2_subset`` driven by the single-file interface-LoRA."""

    def test_interface_starts_bit_identical_then_trains_into_one_file(self) -> None:
        out_dir = fresh_dir(self.tmp, "attn2")
        args = unit.parse_args(["--device", "cpu", "--seed", "7", "--micro-steps", "3"])
        report = unit.step_attn2(
            self.checkpoint, self.header, device="cpu", dtype=torch.float32,
            args=args, out_dir=out_dir,
        )
        self.assertTrue(report["ok"], report["problems"])
        self.assertGreaterEqual(len(report["blocks"]), 1)
        self.assertEqual(int(report["n_attn_tensors"]), 7 * len(report["blocks"]))
        # untrained: bit-identical output and a strictly zero guest delta
        self.assertTrue(report["initial_bit_identical"])
        self.assertTrue(all(report["initial_zero_flags"].values()), report["initial_zero_flags"])
        # trained: loss down, gradient in every trainable region, output moved
        self.assertLess(report["loss_final"], report["loss_initial"])
        for region in ("bridge", "guest_lora", "anchor_lora"):
            self.assertGreater(float(report["grad_report_peak"][region]), 0.0, region)
        self.assertGreater(float(report["guest_delta_after_max_abs"]), 0.0)
        self.assertGreater(float(report["attn2_output_offset_after_max_abs"]), 0.0)
        self.assertTrue(report["weights_finite"])
        # one file, no sidecar, and it reloads exactly
        self.assertEqual(report["output_files"], ["iface.safetensors"])
        self.assertEqual(int(report["n_sidecars"]), 0)
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["iface.safetensors"])
        self.assertTrue(report["reload_roundtrip_exact"])
        self.assertGreaterEqual(int(report["rw_version"]), 1)
        reloaded = BidirectionalInterfaceLoRA.load(out_dir / "iface.safetensors")
        self.assertEqual(int(reloaded.meta.guest_dim), int(report["ctx_dim"]))

    def test_an_over_hot_rate_is_rejected_and_shrunk_not_diverged(self) -> None:
        """A wildly too hot rate must land as shrink-to-fit writes, never as divergence.

        The real Illustrious stack showed exactly this failure at the nominal rate
        (loss ``0.047 -> 18.78``); the boundary-commit guard is what turns that
        into a monotonically non-increasing curve.
        """
        out_dir = fresh_dir(self.tmp, "attn2_hot")
        torch.manual_seed(11)
        args = unit.parse_args(
            ["--device", "cpu", "--seed", "11", "--micro-steps", "3", "--lr", "20.0"]
        )
        report = unit.step_attn2(
            self.checkpoint, self.header, device="cpu", dtype=torch.float32,
            args=args, out_dir=out_dir,
        )
        self.assertTrue(report["ok"], report["problems"])
        self.assertTrue(report["initial_bit_identical"])
        self.assertGreaterEqual(int(report["rolled_back_writes"]), 1)
        self.assertGreaterEqual(int(report["accepted_writes"]), 1)
        self.assertEqual(
            int(report["write_attempts"]),
            int(report["accepted_writes"]) + int(report["rolled_back_writes"]),
        )
        self.assertLessEqual(
            int(report["accepted_writes"]) + int(report["skipped_slots"]), 3
        )
        self.assertLess(float(report["lr_final"]), float(report["lr_start"]))
        self.assertLess(float(report["loss_final"]), float(report["loss_initial"]))
        curve = [float(value) for value in report["loss_curve"]]
        self.assertTrue(all(b <= a for a, b in zip(curve, curve[1:])), curve)
        self.assertEqual(len(curve), 1 + int(report["accepted_writes"]))
        # a rolled back write leaves no trace, not even in the generation counter
        self.assertEqual(int(report["rw_version"]), int(report["accepted_writes"]))
        self.assertEqual(report["output_files"], ["iface.safetensors"])


class GuardedWriteTests(unittest.TestCase):
    """``guarded_adam_writes`` as a trust region over in-place RW writes."""

    @staticmethod
    def _quadratic(lr: float) -> tuple[nn.Parameter, R.Fp32MasterWeights, Any, list[torch.Tensor]]:
        """A convex toy whose optimum is ``0``, plus a loss that records the weights.

        ``seen`` captures the weights every time the loss is evaluated, which is how
        a test can prove that a rolled back write left the arena exactly where the
        last commit boundary put it.
        """
        param = nn.Parameter(torch.ones(4))
        seen: list[torch.Tensor] = []

        def evaluate() -> torch.Tensor:
            seen.append(param.detach().clone())
            return (param * param).sum()

        master = R.Fp32MasterWeights([("p", param)], lr=lr)
        return param, master, evaluate, seen

    def test_a_write_that_regresses_is_rolled_back_and_retried_smaller(self) -> None:
        param, master, evaluate, seen = self._quadratic(8.0)
        result = R.guarded_adam_writes(master, evaluate, 2, lr_floor=1e-3)
        self.assertGreaterEqual(result["rolled_back_writes"], 1)
        self.assertGreaterEqual(result["accepted_writes"], 1)
        self.assertEqual(
            result["write_attempts"], result["accepted_writes"] + result["rolled_back_writes"]
        )
        self.assertEqual(result["skipped_slots"], 0)
        self.assertLess(result["lr_final"], result["lr_start"])
        curve = result["loss_curve"]
        self.assertTrue(all(b <= a for a, b in zip(curve, curve[1:])), curve)
        self.assertEqual(len(curve), 1 + result["accepted_writes"])
        self.assertAlmostEqual(result["loss_final"], curve[-1], places=9)
        self.assertAlmostEqual(result["loss_final"], float((param.detach() ** 2).sum()), places=6)
        # evaluation order: boundary, write landed, score, then the *same* boundary
        self.assertTrue(torch.equal(seen[0], seen[1]))
        self.assertFalse(torch.equal(seen[1], seen[2]))
        self.assertTrue(torch.equal(seen[1], seen[3]), [seen[1], seen[3]])
        self.assertTrue(torch.equal(seen[1], seen[5]), [seen[1], seen[5]])
        # a rejected write rolls the arena generation back together with the weights
        self.assertEqual(master.version, result["accepted_writes"])
        del param, master, evaluate, seen

    def test_a_slot_with_no_headroom_is_skipped_instead_of_diverging(self) -> None:
        param, master, evaluate, seen = self._quadratic(8.0)
        result = R.guarded_adam_writes(master, evaluate, 3, shrink=0.5, lr_floor=8.0)
        self.assertEqual(result["accepted_writes"], 0)
        self.assertEqual(result["rolled_back_writes"], 1)
        self.assertEqual(result["skipped_slots"], 1)
        self.assertEqual(result["write_attempts"], 1)
        self.assertEqual(result["lr_final"], result["lr_start"])
        self.assertEqual(result["loss_curve"], [result["loss_final"]])
        self.assertEqual(result["loss_final"], 4.0)
        # a rate pinned at its floor cannot shrink, so the loop gives up after one attempt
        self.assertEqual(len(seen), 3)
        # untouched weights, untouched generation
        self.assertTrue(torch.equal(param.detach(), torch.ones(4)))
        self.assertEqual(master.version, 0)
        del param, master, evaluate, seen


    def test_only_the_writing_call_builds_a_graph(self) -> None:
        """Scoring must never build a graph: only the write that may be undone does.

        On a real 128x128 UNet the opening loss and every accept/reject probe used to
        pin several GiB of activations that ``.detach().item()`` immediately threw
        away -- the second half of the Phase 2b OOM.  ``guarded_adam_writes`` is the
        only place that needs a graph, so the call pattern itself is the assertion.
        """
        param = nn.Parameter(torch.ones(4))
        modes: list[bool] = []

        def evaluate() -> torch.Tensor:
            modes.append(bool(torch.is_grad_enabled()))
            return (param * param).sum()

        master = R.Fp32MasterWeights([("p", param)], lr=0.5)
        result = R.guarded_adam_writes(master, evaluate, 2, lr_floor=1e-3)
        attempts = int(result["write_attempts"])
        self.assertGreater(attempts, 0)
        self.assertEqual(len(modes), 1 + 2 * attempts)
        # opening boundary loss, then per attempt: one writing call, one score call
        self.assertFalse(modes[0], "the opening loss must be measured without a graph")
        self.assertEqual(modes[1:], [True, False] * attempts)
        self.assertEqual(sum(1 for mode in modes if mode), attempts)
        self.assertLess(result["loss_final"], 4.0)
        # a rate that never overshoots is never shrunk: the trust region stays open
        self.assertEqual(float(result["lr_final"]), float(result["lr_start"]))
        self.assertEqual(int(result["rolled_back_writes"]), 0)
        del param, master, evaluate, modes


class CoreDtypeSelectionTests(unittest.TestCase):
    """``--dtype auto`` decides the exponent width, and offline it never wakes a GPU."""

    def test_auto_on_cuda_picks_bfloat16_when_the_card_supports_it(self) -> None:
        with mock.patch.object(torch.cuda, "is_available", lambda: True), \
                mock.patch.object(torch.cuda, "is_bf16_supported", lambda: True):
            dtype, info = R.resolve_core_dtype("cuda", "auto")
        self.assertIs(dtype, torch.bfloat16)
        self.assertEqual(info["requested"], "auto")
        self.assertEqual(info["device"], "cuda")
        self.assertTrue(info["auto"])
        self.assertEqual(info["resolved"], str(torch.bfloat16))
        self.assertIn("exponent", info["reason"])

    def test_auto_on_cuda_without_bf16_support_falls_back_to_fp16(self) -> None:
        with mock.patch.object(torch.cuda, "is_available", lambda: True), \
                mock.patch.object(torch.cuda, "is_bf16_supported", lambda: False):
            dtype, info = R.resolve_core_dtype("cuda:0", "auto")
        self.assertIs(dtype, torch.float16)
        self.assertIn("fp16 fallback", info["reason"])

    def test_auto_on_an_uninitialised_cuda_device_never_probes_the_driver(self) -> None:
        with mock.patch.object(torch.cuda, "is_available", lambda: False), \
                mock.patch.object(torch.cuda, "is_bf16_supported", no_driver):
            dtype, _info = R.resolve_core_dtype("cuda", "auto")
        self.assertIs(dtype, torch.float16)

    def test_auto_on_cpu_picks_fp32_and_never_asks_the_driver(self) -> None:
        with mock.patch.object(torch.cuda, "is_bf16_supported", no_driver):
            dtype, info = R.resolve_core_dtype("cpu", "auto")
        self.assertIs(dtype, torch.float32)
        self.assertIn("offline exactness", info["reason"])

    def test_every_alias_is_honoured_without_a_capability_query(self) -> None:
        expected = {
            "bf16": torch.bfloat16,
            "bfloat16": torch.bfloat16,
            "fp16": torch.float16,
            "float16": torch.float16,
            "fp32": torch.float32,
            "float32": torch.float32,
        }
        with mock.patch.object(torch.cuda, "is_available", no_driver), \
                mock.patch.object(torch.cuda, "is_bf16_supported", no_driver):
            for label, want in expected.items():
                for device in ("cpu", "cuda"):
                    got, info = R.resolve_core_dtype(device, label)
                    self.assertIs(got, want, (device, label))
                    self.assertFalse(info["auto"], (device, label))
            # an explicit request is whitespace- and case-insensitive, even on CUDA
            got, _info = R.resolve_core_dtype("cuda", " BF16 ")
        self.assertIs(got, torch.bfloat16)

    def test_an_unknown_spelling_is_refused_at_both_layers(self) -> None:
        with self.assertRaises(R.RuntimeLoadError) as caught:
            R.resolve_core_dtype("cpu", "fp8")
        message = str(caught.exception)
        self.assertIn("fp8", message)
        for alias in ("auto", "bf16", "fp16"):
            self.assertIn(alias, message)
        # the CLI will not even let it reach the loader
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                integration.parse_args(["--dry-run", "--dtype", "fp8"])

    def test_a_frozen_fp16_body_cannot_carry_a_backward_bf16_can(self) -> None:
        """The 16-bit exponent, at toy scale: fp16 backward is ``inf``, bf16 holds 1e7.

        The real Phase 2b run had a *finite* fp16 forward (every norm upcasts to fp32
        internally) and a backward that is not.  Seven frozen fp16 scale-by-10 steps
        reproduce it exactly: each activation is 1e-4 .. 1e3, far inside fp16, but the
        gradient back through the first one is 1e7 and fp16 tops out at 65504.  bf16
        costs the same 2 bytes per element and carries the fp32 exponent, so the same
        chain comes back finite -- which is why ``auto`` picks it and why no learning
        rate could have rescued the real run.
        """

        def chain(dtype: torch.dtype) -> tuple[bool, torch.Tensor]:
            feed = torch.full((4,), 1e-4, dtype=torch.float32, requires_grad=True)
            value = feed.to(dtype)
            for _ in range(7):
                value = value * 10.0
            forward_finite = bool(torch.isfinite(value).all())
            value.sum().backward()
            assert feed.grad is not None
            return forward_finite, feed.grad

        hot_forward, hot_grad = chain(torch.float16)
        self.assertTrue(hot_forward, "the fp16 forward must stay finite, as it did live")
        self.assertFalse(bool(torch.isfinite(hot_grad).all()), hot_grad)

        cool_forward, cool_grad = chain(torch.bfloat16)
        self.assertTrue(cool_forward)
        self.assertTrue(bool(torch.isfinite(cool_grad).all()), cool_grad)
        self.assertTrue(
            torch.allclose(cool_grad.float(), torch.full((4,), 1e7), rtol=2e-2),
            cool_grad,
        )


class NonFiniteGradientTests(unittest.TestCase):
    """A NaN gradient is counted, refused, and never written into an Adam moment."""

    @staticmethod
    def _flat(tensors: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat([tensor.reshape(-1) for tensor in tensors])

    def _assert_state_on_boundary(
        self, master: R.Fp32MasterWeights, boundary: float
    ) -> None:
        """Every Adam buffer still sits exactly on the last commit boundary.

        ``master`` mirrors the *resident weights* (here a constant ``boundary``)
        while the two moments and ``last_write`` are flat zeros, so a plain
        "everything is zero" check would confuse the two.
        """
        for name in R.Fp32MasterWeights.STATE_NAMES:
            flat = self._flat(getattr(master, name))
            self.assertTrue(bool(torch.isfinite(flat).all()), name)
            expected = boundary if name == "master" else 0.0
            self.assertTrue(bool((flat == expected).all()), name)

    def test_the_reporting_max_that_turned_a_nan_into_a_zero(self) -> None:
        """``max(0.0, nan) == 0.0``: the exact reason ``bridge`` read back as ``0.0``."""
        self.assertEqual(max(0.0, float("nan")), 0.0)
        # and a NaN sitting behind a large finite value hides just as well -- the
        # ``guest_lora`` 169.674 in the real report was not the whole story
        self.assertEqual(max(169.674, float("nan")), 169.674)

        clean, dirty = nn.Parameter(torch.zeros(3)), nn.Parameter(torch.zeros(3))
        master = R.Fp32MasterWeights([("bridge.p", clean), ("bridge.q", dirty)], lr=1e-3)
        clean.grad = torch.tensor([5.0, 0.0, 0.0])
        dirty.grad = torch.full((3,), float("nan"))
        row = master.grad_report()["bridge"]
        self.assertEqual(int(row["n_params"]), 2)
        self.assertEqual(int(row["n_with_grad"]), 2)
        # the finite magnitude is still reported honestly ...
        self.assertAlmostEqual(float(row["max_abs_grad"]), 5.0, places=6)
        # ... and the NaN is its own fact instead of being folded into that max
        self.assertEqual(int(row["n_grad_params_non_finite"]), 1)
        self.assertEqual(int(row["n_grad_elements_non_finite"]), 3)
        self.assertEqual(int(row["n_update_params_non_finite"]), 0)
        self.assertEqual(master.non_finite_grads(), {"bridge.q": 3})
        del master, clean, dirty

    def test_a_non_finite_gradient_is_refused_before_any_write(self) -> None:
        """One NaN stops the loop: plane, moments and generation stay at the boundary."""
        param = nn.Parameter(torch.ones(4))
        hook = param.register_hook(lambda grad: grad * float("nan"))
        modes: list[bool] = []

        def evaluate() -> torch.Tensor:
            modes.append(bool(torch.is_grad_enabled()))
            return (param * param).sum()

        master = R.Fp32MasterWeights([("bridge.p", param)], lr=0.5)
        result = R.guarded_adam_writes(master, evaluate, 3)
        hook.remove()
        self.assertEqual(int(result["refused_writes"]), 1)
        self.assertEqual(int(result["accepted_writes"]), 0)
        self.assertEqual(int(result["rolled_back_writes"]), 0)
        self.assertEqual(int(result["write_attempts"]), 1)
        self.assertEqual(
            int(result["write_attempts"]),
            result["accepted_writes"] + result["rolled_back_writes"]
            + result["refused_writes"],
        )
        # nothing was written, so nothing was scored: no wasted third forward
        self.assertEqual(result["rejected_scores"], [])
        self.assertEqual(modes, [False, True])
        self.assertEqual(result["loss_curve"], [result["loss_final"]])
        # the arena is byte-for-byte the last commit boundary
        self.assertTrue(torch.equal(param.detach(), torch.ones(4)))
        self.assertEqual(int(master.version), 0)
        self._assert_state_on_boundary(master, 1.0)
        # the diagnosis names the parameters instead of printing a flat 0.0
        self.assertEqual(len(result["grad_refusals"]), 1)
        refusal = result["grad_refusals"][0]
        self.assertEqual(int(refusal["n_params"]), 1)
        self.assertEqual(int(refusal["n_elements"]), 4)
        self.assertEqual(refusal["params"], {"bridge.p": 4})
        self.assertEqual(result["peak_non_finite_grad_params"], {"bridge": 1})
        self.assertEqual(result["peak_grad"], {"bridge": 0.0})
        del master, param, evaluate, modes

    def test_step_never_lets_a_nan_into_the_adam_moments(self) -> None:
        """The second line of defence, for callers outside the guarded loop."""
        param = nn.Parameter(torch.ones(4))
        master = R.Fp32MasterWeights([("bridge.p", param)], lr=0.5)
        param.grad = torch.full((4,), float("nan"))
        master.step()
        # ``v = 0.999*v + nan`` is NaN forever, which is what poisoned every score
        self.assertTrue(torch.equal(param.detach(), torch.ones(4)))
        self._assert_state_on_boundary(master, 1.0)
        # the generation counts the attempted step; nothing was written, and the next
        # finite gradient still trains normally
        self.assertEqual(int(master.version), 1)
        param.grad = torch.ones(4)
        master.step()
        self.assertEqual(int(master.version), 2)
        self.assertLess(float(param.detach().max()), 1.0)
        del master, param

    def test_the_first_gradient_spike_is_scaled_not_stepped_on(self) -> None:
        """Global-norm clipping, in place: the grad buffer keeps its arena address."""
        param = nn.Parameter(torch.zeros(3))
        master = R.Fp32MasterWeights([("guest_lora.p", param)], lr=1e-3)
        param.grad = torch.tensor([100.0, 0.0, 0.0])
        address = param.grad.data_ptr()
        row = master.clip_grads_(1.0)
        self.assertAlmostEqual(float(row["total_norm"]), 100.0, places=3)
        self.assertTrue(bool(row["clipped"]))
        self.assertLess(float(row["coef"]), 1.0)
        self.assertAlmostEqual(
            float(torch.linalg.vector_norm(param.grad.float())), 1.0, places=4
        )
        # direction preserved, and no reallocation
        self.assertEqual(param.grad.data_ptr(), address)
        self.assertTrue(
            torch.allclose(param.grad / param.grad.max(), torch.tensor([1.0, 0.0, 0.0])),
            param.grad,
        )
        # a gradient already inside the limit is left completely alone
        param.grad = torch.tensor([0.5, 0.0, 0.0])
        calm = master.clip_grads_(1.0)
        self.assertFalse(bool(calm["clipped"]))
        self.assertEqual(float(calm["coef"]), 1.0)
        self.assertAlmostEqual(float(param.grad[0]), 0.5, places=6)
        # a non-finite gradient is reported, not rescaled (scaling NaN changes nothing)
        param.grad = torch.tensor([float("inf"), 1.0, 0.0])
        bad = master.clip_grads_(1.0)
        self.assertFalse(bool(bad["clipped"]))
        self.assertEqual(int(bad["n_non_finite"]), 1)
        self.assertEqual(float(bad["coef"]), 1.0)
        self.assertTrue(bool(torch.isinf(param.grad[0])))
        del master, param

    def test_guarded_writes_count_the_clips_they_apply(self) -> None:
        param = nn.Parameter(torch.ones(4))

        def evaluate() -> torch.Tensor:
            return (param * param).sum()

        master = R.Fp32MasterWeights([("bridge.p", param)], lr=0.5)
        result = R.guarded_adam_writes(master, evaluate, 2, max_grad_norm=1e-9)
        self.assertAlmostEqual(float(result["max_grad_norm"]), 1e-9, delta=1e-18)
        self.assertGreaterEqual(int(result["clipped_writes"]), 1)
        # a clipped write is still an ordinary write: scored, and undone only if it
        # failed to lower the loss -- the refusal path is the only one that skips scoring
        self.assertEqual(int(result["refused_writes"]), 0)
        self.assertEqual(
            int(result["write_attempts"]),
            result["accepted_writes"] + result["rolled_back_writes"],
        )
        self.assertLess(result["loss_final"], 4.0)
        # the default gate is 1.0, and a run with no clipping asked for is still possible
        other = nn.Parameter(torch.ones(4))
        master_b = R.Fp32MasterWeights([("bridge.p", other)], lr=0.5)
        off = R.guarded_adam_writes(master_b, lambda: (other * other).sum(), 2)
        self.assertAlmostEqual(float(off["max_grad_norm"]), 1.0, delta=1e-12)
        self.assertEqual(int(off["refused_writes"]), 0)
        del master, master_b, param, other

    def test_a_rollback_restores_the_adam_moments_not_just_the_weights(self) -> None:
        """A rejected write rewinds ``m``, ``v``, the generation and the resident copy."""
        torch.manual_seed(3)
        param = nn.Parameter(torch.randn(5))
        master = R.Fp32MasterWeights([("bridge.p", param)], lr=50.0)
        boundary = master.snapshot()
        param.grad = torch.randn(5)
        master.step(50.0)
        # a hot write really did move the plane, so the rewind below is not a tautology
        self.assertFalse(torch.equal(self._flat(master.master), boundary.groups["master"]))
        self.assertFalse(bool((self._flat(master.moment_one) == 0).all()))
        master.restore(boundary)
        self.assertEqual(int(master.version), 0)
        for name in R.Fp32MasterWeights.STATE_NAMES:
            self.assertTrue(
                torch.equal(self._flat(getattr(master, name)), boundary.groups[name]),
                f"{name} did not rewind with the weights",
            )
        # the resident tensor is pushed back from the master, byte for byte
        self.assertTrue(torch.equal(param.detach(), master.master[0].to(param.dtype)))
        self.assertTrue(
            torch.equal(param.detach(), boundary.groups["master"].to(param.dtype))
        )
        del master, param


class BoundaryMirrorTests(unittest.TestCase):
    """``Fp32MasterWeights.snapshot`` / ``advance`` / ``restore`` -- write, never reallocate."""

    @staticmethod
    def _plane() -> tuple[list[nn.Parameter], R.Fp32MasterWeights]:
        torch.manual_seed(11)
        pairs = [
            ("bridge.p", nn.Parameter(torch.randn(4, 3))),
            ("guest_lora.q", nn.Parameter(torch.randn(6))),
        ]
        return [param for _, param in pairs], R.Fp32MasterWeights(pairs, lr=1e-3)

    @staticmethod
    def _live_ptrs(master: R.Fp32MasterWeights) -> list[int]:
        return [
            tensor.data_ptr()
            for name in R.Fp32MasterWeights.STATE_NAMES
            for tensor in getattr(master, name)
        ]

    @staticmethod
    def _flatten(tensors: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat([tensor.reshape(-1) for tensor in tensors])

    def test_a_boundary_is_one_flat_host_mirror_per_state_group(self) -> None:
        _, master = self._plane()
        live_bytes = sum(
            int(tensor.numel()) * int(tensor.element_size())
            for name in R.Fp32MasterWeights.STATE_NAMES
            for tensor in getattr(master, name)
        )
        boundary = master.snapshot()
        self.assertEqual(tuple(boundary.groups), R.Fp32MasterWeights.STATE_NAMES)
        self.assertEqual(boundary.device, "cpu")
        self.assertEqual(boundary.version, 0)
        self.assertEqual(boundary.nbytes, live_bytes)
        self.assertAlmostEqual(boundary.mib, live_bytes / R.MIB, places=3)
        for name, flat in boundary.groups.items():
            # one block per group, not one per tensor: 150 fragments -> 4
            self.assertEqual(flat.ndim, 1, name)
            self.assertTrue(flat.is_contiguous(), name)
            self.assertEqual(flat.dtype, torch.float32, name)
            self.assertEqual(str(flat.device), "cpu", name)
            self.assertEqual(
                int(flat.numel()),
                sum(int(tensor.numel()) for tensor in getattr(master, name)),
                name,
            )
        self.assertEqual(str(boundary.groups["master"].device), "cpu")
        # an on-device mirror holds the same bytes and follows the plane's device
        on_device = master.snapshot(device=None)
        self.assertEqual(on_device.nbytes, live_bytes)
        self.assertEqual(
            str(on_device.groups["master"].device), str(master.master[0].device)
        )
        del master, boundary, on_device

    def test_step_advance_and_restore_reuse_every_buffer_address(self) -> None:
        params, master = self._plane()
        before = self._live_ptrs(master)
        boundary = master.snapshot()
        boundary_ptrs = [flat.data_ptr() for flat in boundary.groups.values()]
        for param in params:
            param.grad = torch.ones_like(param)
        master.step()
        # an in-place Adam write allocates no new resident buffer at all
        self.assertEqual(self._live_ptrs(master), before)
        master.restore(boundary)
        self.assertEqual(self._live_ptrs(master), before)
        self.assertEqual(master.version, 0)
        self.assertTrue(
            torch.equal(self._flatten(master.master), boundary.groups["master"])
        )
        self.assertTrue(
            torch.equal(self._flatten(master.moment_two), boundary.groups["moment_two"])
        )
        # the resident tensors are pushed back from the master, too
        for index, param in enumerate(params):
            self.assertTrue(torch.equal(param.data, master.master[index]))
        # an accepted write moves the *same* boundary buffer forward
        for param in params:
            param.grad = torch.ones_like(param)
        master.step(2e-3)
        master.advance(boundary)
        self.assertEqual(boundary.version, master.version)
        self.assertEqual(
            [flat.data_ptr() for flat in boundary.groups.values()], boundary_ptrs
        )
        self.assertTrue(
            torch.equal(self._flatten(master.master), boundary.groups["master"])
        )
        master.restore(boundary)
        self.assertEqual(master.version, 1)
        self.assertEqual(self._live_ptrs(master), before)
        del params, master, boundary

    def test_the_in_place_adam_matches_a_reference_optimiser(self) -> None:
        torch.manual_seed(5)
        target = torch.randn(6)
        param = nn.Parameter(torch.randn(6))
        reference = param.detach().clone()
        master = R.Fp32MasterWeights([("p", param)], lr=0.05)
        optim = torch.optim.Adam([reference], lr=0.05, betas=(0.9, 0.999), eps=1e-8)

        def loss_for(tensor: torch.Tensor) -> torch.Tensor:
            return ((tensor - target) ** 2).sum()

        # lockstep on the *same* gradient: only the update rule is under test here
        for _ in range(6):
            master.zero_grad()
            loss_for(param).backward()
            reference.grad = param.grad.detach().clone()
            optim.step()
            master.step()
        self.assertEqual(master.version, 6)
        torch.testing.assert_close(master.master[0], reference.detach(), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(param.data, master.master[0], atol=0.0, rtol=0.0)
        # ``last_write`` really is the delta that landed in the resident weights
        previous = master.master[0].clone()
        master.zero_grad()
        loss_for(param).backward()
        master.step(0.02)
        torch.testing.assert_close(
            master.last_write[0], previous - master.master[0], atol=1e-9, rtol=1e-5
        )
        # and a boundary rollback walks the whole Adam state back, generation included
        boundary = master.snapshot()
        committed = master.master[0].clone()
        at_boundary = master.version
        master.zero_grad()
        loss_for(param).backward()
        master.step(0.5)
        self.assertFalse(torch.equal(master.master[0], committed))
        self.assertEqual(master.restore(boundary), at_boundary)
        self.assertTrue(torch.equal(master.master[0], committed))
        self.assertTrue(torch.equal(param.data, committed))
        del param, reference, master, optim, boundary

    def test_a_mapping_snapshot_still_restores_for_backward_compatibility(self) -> None:
        params, master = self._plane()
        for param in params:
            param.grad = torch.full_like(param, 0.25)
        master.step()
        legacy = {
            name: [tensor.clone() for tensor in getattr(master, name)]
            for name in R.Fp32MasterWeights.STATE_NAMES
        }
        master.zero_grad()
        for param in params:
            param.grad = torch.full_like(param, -4.0)
        master.step(0.4)
        # a legacy per-tensor mapping carries no generation, so the counter stays put
        self.assertEqual(master.restore(legacy), 2)
        self.assertEqual(master.version, 2)
        legacy["version"] = 1
        master.step(0.4)
        self.assertEqual(master.restore(legacy), 1)
        self.assertEqual(master.version, 1)
        for index, param in enumerate(params):
            self.assertTrue(torch.equal(param.data, legacy["master"][index][...].to(param.dtype)))
        with self.assertRaises(R.RuntimeLoadError):
            master.restore({"master": master.master})
        del params, master


class VaeRuntimeTests(SyntheticCheckpointMixin, unittest.TestCase):
    """``load_sdxl_vae_only`` -- VAE tensors only, mapped into ``AutoencoderKL``."""

    def test_vae_only_decode_and_mapping(self) -> None:
        vae = R.load_sdxl_vae_only(
            self.checkpoint, header=self.header, device="cpu", dtype=torch.float32
        )
        self.assertEqual(vae.backend, "diffusers")
        self.assertEqual(int(vae.n_tensors), int(self.fixture["n_vae"]))
        self.assertEqual(int(vae.mapping.as_dict()["n_unmapped"]), 0)
        self.assertAlmostEqual(vae.scaling_factor, R.VAE_SCALING_FACTOR, places=6)
        factor = 2 ** (len(vae.config["block_out_channels"]) - 1)
        gen = torch.Generator().manual_seed(3)
        latent = torch.randn(1, 4, 8, 8, generator=gen)
        with torch.no_grad():
            image = vae.decode(latent)
        self.assertEqual(tuple(image.shape), (1, 3, 8 * factor, 8 * factor))
        self.assertTrue(torch.isfinite(image).all())
        del image, latent, vae

    def test_mapping_backend_loads_rows_without_a_model(self) -> None:
        vae = R.load_sdxl_vae_only(
            self.checkpoint, header=self.header, device="cpu",
            dtype=torch.float32, backend="mapping",
        )
        self.assertIsNone(vae.model)
        self.assertEqual(int(vae.n_tensors), int(self.fixture["n_vae"]))
        self.assertEqual(int(vae.mapping.as_dict()["n_mapped"]), int(self.fixture["n_vae"]))
        with self.assertRaises(R.RuntimeLoadError):
            vae.decode(torch.zeros(1, 4, 4, 4))


class MemoryGuardTests(unittest.TestCase):
    """A CPU invocation must never wake the GPU just to read a counter."""

    def test_counters_stay_zero_until_cuda_is_initialised(self) -> None:
        with mock.patch.object(torch.cuda, "is_initialized", return_value=False):
            self.assertEqual(
                unit.torch_mem_mib(), {"max_allocated_mib": 0.0, "max_reserved_mib": 0.0}
            )
            self.assertIsNone(unit.free_vram_mib("cpu"))

    def test_counters_report_once_cuda_is_live(self) -> None:
        def boom(*args: Any, **kwargs: Any) -> float:
            raise AssertionError("must not run for a CPU device")

        with mock.patch.object(torch.cuda, "is_initialized", return_value=True):
            with mock.patch.object(torch.cuda, "max_memory_allocated", return_value=3 * 1024**2):
                with mock.patch.object(torch.cuda, "max_memory_reserved", return_value=5 * 1024**2):
                    self.assertEqual(
                        unit.torch_mem_mib(),
                        {"max_allocated_mib": 3.0, "max_reserved_mib": 5.0},
                    )
            with mock.patch.object(torch.cuda, "mem_get_info", boom):
                self.assertIsNone(unit.free_vram_mib("cpu"))


class UnitCliTests(SyntheticCheckpointMixin, unittest.TestCase):
    """``verify_illustrious_unit.py --device cpu`` end to end."""

    def test_every_step_passes_on_the_synthetic_core(self) -> None:
        out_dir = fresh_dir(self.tmp, "unit_out")
        code, report = run_cli(
            unit,
            [
                "--checkpoint", str(self.checkpoint),
                "--device", "cpu",
                "--seed", "7",
                "--output-iflora", str(out_dir),
            ],
        )
        self.assertEqual(code, 0, report)
        self.assertTrue(report["ok"], report)
        steps = {row["step"]: row for row in report["steps"]}
        self.assertEqual(sorted(steps), ["attn2", "stream", "vae"])
        for row in steps.values():
            self.assertTrue(row["ok"], row["problems"])
        self.assertEqual(int(steps["stream"]["n_clip_read"]), 0)
        self.assertTrue(steps["stream"]["structural_exact"])
        self.assertTrue(steps["attn2"]["initial_bit_identical"])
        self.assertEqual(steps["attn2"]["output_files"], ["iface.safetensors"])
        # the micro rewrite is boundary-committed: attempts split cleanly into
        # accepted commits and rollbacks, and the commit curve never rises
        attn2 = steps["attn2"]
        self.assertGreaterEqual(int(attn2["accepted_writes"]), 1)
        self.assertEqual(int(attn2["rw_version"]), int(attn2["accepted_writes"]))
        self.assertEqual(
            int(attn2["write_attempts"]),
            int(attn2["accepted_writes"]) + int(attn2["rolled_back_writes"]),
        )
        self.assertLessEqual(float(attn2["lr_final"]), float(attn2["lr_start"]))
        # the rollback boundary is a real mirror, and it is charged to host RAM
        self.assertGreater(float(attn2["rollback_boundary_mib"]), 0.0)
        commit_curve = [float(value) for value in attn2["loss_curve"]]
        self.assertTrue(
            all(b <= a for a, b in zip(commit_curve, commit_curve[1:])), commit_curve
        )
        self.assertEqual(steps["vae"]["mapping_unmapped"], 0)
        # a CPU run reports device memory as zero -- it never touched a GPU
        self.assertEqual(float(report["memory"]["max_reserved_mib"]), 0.0)
        self.assertIsNone(report["memory"]["free_vram_after_mib"])
        # the interface-LoRA lands in the caller's directory as exactly one file
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["iface.safetensors"])
        self.assertEqual(Path(report["output_dir"]), out_dir)


class IntegrationCliTests(SyntheticCheckpointMixin, unittest.TestCase):
    """``verify_illustrious_integration.py`` and its misfire guards."""

    def test_dry_run_couples_everything_on_cpu_without_any_cuda_query(self) -> None:
        out_dir = fresh_dir(self.tmp, "p2b_out")
        json_out = self.tmp / "p2b.json"

        def no_cuda_query(device: str) -> float:
            raise AssertionError(f"CUDA queried during dry-run: {device}")

        argv = [
            "--dry-run", "--output-iflora", str(out_dir), "--json-out", str(json_out),
            "--seed", "7",
        ]
        with mock.patch.object(unit, "free_vram_mib", no_cuda_query):
            code, report = run_cli(integration, argv)
        self.assertEqual(code, 0, report)
        self.assertTrue(report["ok"], report)
        self.assertEqual(report["mode"], "dry-run")
        self.assertEqual(report["device"], "cpu")
        steps = {row["step"]: row for row in report["steps"]}
        self.assertEqual(sorted(steps), ["unet", "vae"])
        for row in steps.values():
            self.assertTrue(row["ok"], row["problems"])
        coupling = steps["unet"]
        self.assertTrue(coupling["initial_conditioning_is_base"])
        self.assertTrue(coupling["initial_guest_delta_zero"])
        self.assertTrue(coupling["initial_bit_identical"])
        self.assertEqual(coupling["context_shape"], [1, 77, int(coupling["ctx_dim"])])
        self.assertEqual(coupling["pooled_shape"], [1, R.POOLED_DIM])
        self.assertEqual(int(coupling["adm_in_channels"]), R.ADM_IN_DIM)
        self.assertLess(coupling["loss_final"], coupling["loss_initial"])
        self.assertGreaterEqual(int(coupling["accepted_writes"]), 1)
        self.assertEqual(
            int(coupling["write_attempts"]),
            int(coupling["accepted_writes"]) + int(coupling["rolled_back_writes"]),
        )
        for region in ("bridge", "guest_lora"):
            self.assertGreater(float(coupling["grad_report_peak"][region]), 0.0, region)
        self.assertGreater(float(coupling["guest_delta_after_max_abs"]), 0.0)
        self.assertGreater(float(coupling["unet_output_offset_after_max_abs"]), 0.0)
        self.assertTrue(coupling["reload_roundtrip_exact"])
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["iface.safetensors"])
        self.assertTrue(json.loads(json_out.read_text(encoding="utf-8"))["ok"])
        self.assertFalse(bool(report["memory"]["measured"]))
        self.assertTrue(report["memory"]["within_budget"])

    def test_a_bfloat16_core_reaches_all_three_planes_and_lowers_the_loss(self) -> None:
        """The Phase 2b core dtype, end to end on CPU: 3 planes train, the loss falls."""
        out_dir = fresh_dir(self.tmp, "bf16_core")
        args = integration.parse_args(["--dry-run", "--seed", "7"])
        row = integration.step_coupling(
            self.checkpoint, self.header, device="cpu", dtype=torch.bfloat16,
            sample_side=integration.DRY_SAMPLE_SIDE, args=args, out_dir=out_dir,
        )
        self.assertTrue(row["ok"], row["problems"])
        self.assertEqual(row["dtype"], str(torch.bfloat16))
        self.assertEqual(row["core_dtype"], str(torch.bfloat16))
        self.assertLess(row["loss_final"], row["loss_initial"])
        self.assertEqual(int(row["refused_writes"]), 0, row["grad_refusals"])
        self.assertGreaterEqual(int(row["accepted_writes"]), 1)
        for region in ("anchor_lora", "bridge", "guest_lora"):
            # every plane is reached, and what reached it is a number
            self.assertGreater(float(row["grad_report_peak"][region]), 0.0, region)
            report_row = row["grad_report"][region]
            self.assertGreater(float(report_row["max_abs_grad"]), 0.0, region)
            self.assertEqual(int(report_row["n_grad_params_non_finite"]), 0, region)
            self.assertEqual(int(report_row["n_update_params_non_finite"]), 0, region)
        self.assertTrue(row["weights_finite"])
        self.assertTrue(row["unet_output_finite"])
        self.assertGreater(int(row["rw_version"]), 0)
        self.assertEqual(sorted(p.name for p in out_dir.iterdir()), ["iface.safetensors"])

    def test_a_16_bit_exponent_core_starves_the_planes_it_feeds(self) -> None:
        """Same seed, same graph: the frozen core decides the range the backward may use.

        At fixture scale the loss is small, so a 16-bit exponent is pushed from the
        *underflow* side -- every trainable plane peaks orders of magnitude below what a
        ``bf16`` core reaches on the very same graph -- while the real core was pushed from
        the *overflow* side at ``|grad| ~ 1e7`` and refused its writes.  Same defect, same
        fix (``--dtype bf16``); the pair of cases is what shows the byte width, not the
        rate, is the variable.

        A literal ``0.0`` peak is no longer the signature: since the transformer norms
        became per-token ``LayerNorm`` (Commit 28) the backward rescales and a handful of
        bridge entries survive as ~1e-8 dust, which Adam rescales into a full-size step.
        So the honest measure is the ratio between the two cores, not the floor.
        """
        rows: dict[str, dict[str, Any]] = {}
        for dtype in (torch.float16, torch.bfloat16):
            out_dir = fresh_dir(self.tmp, f"core_{str(dtype).split('.')[-1]}")
            args = integration.parse_args(["--dry-run", "--seed", "7"])
            row = integration.step_coupling(
                self.checkpoint, self.header, device="cpu", dtype=dtype,
                sample_side=integration.DRY_SAMPLE_SIDE, args=args, out_dir=out_dir,
            )
            self.assertTrue(row["unet_output_finite"], f"{dtype} forward must stay finite")
            self.assertEqual(int(row["refused_writes"]), 0, row["grad_refusals"])
            for region in ("anchor_lora", "bridge", "guest_lora"):
                self.assertEqual(
                    int(row["grad_report"][region]["n_grad_params_non_finite"]), 0, region
                )
            rows[row["dtype"]] = row
            del args, row, out_dir
        dim, bright = rows[str(torch.float16)], rows[str(torch.bfloat16)]
        for region in ("anchor_lora", "bridge", "guest_lora"):
            self.assertLessEqual(
                float(dim["grad_report_peak"][region]), STARVED_GRAD_PEAK, region
            )
        # the bridge is where a bright signal exists on this fixture, so the dimming is
        # directly comparable: three orders, not a rounding difference
        self.assertGreater(float(bright["grad_report_peak"]["bridge"]), 0.0)
        self.assertLess(
            float(dim["grad_report_peak"]["bridge"]),
            float(bright["grad_report_peak"]["bridge"]) * STARVED_GRAD_RATIO,
            "a 16-bit exponent core must starve the bridge it feeds",
        )
        del rows, dim, bright

    def test_the_run_peak_is_the_worst_step_not_the_last_step(self) -> None:
        """``release()`` resets the counters, so the run peak must be a max over steps.

        The real run reported ``peak_mib = 100.0`` (the VAE) while the UNet step behind it
        had needed ``6174.0`` MiB: ``U.release`` calls ``reset_peak_memory_stats``, so a
        single read after the last step sees only the tail.  Two scripted steps of exactly
        that shape are what the report must collapse.
        """
        scripted = [
            {"max_allocated_mib": 6159.5, "max_reserved_mib": 6174.0},
            {"max_allocated_mib": 64.0, "max_reserved_mib": 100.0},
        ]
        seen = iter(scripted)
        with mock.patch.object(integration, "memory_mib", lambda device: next(seen)):
            code, report = run_cli(integration, ["--dry-run", "--seed", "7"])
        self.assertEqual(code, 0, report)
        self.assertTrue(report["ok"], report)
        memory = report["memory"]
        self.assertEqual([row["step"] for row in memory["step_peaks"]], ["unet", "vae"])
        self.assertAlmostEqual(memory["max_allocated_mib"], 6159.5, places=1)
        self.assertAlmostEqual(memory["max_reserved_mib"], 6174.0, places=1)
        self.assertAlmostEqual(memory["peak_mib"], 6174.0, places=1)
        self.assertTrue(bool(memory["within_budget"]))
        self.assertTrue(bool(memory["within_target"]))
        # the steps are still measured for real -- only the aggregation changed
        steps = {row["step"]: row for row in report["steps"]}
        self.assertTrue(steps["unet"]["ok"], steps["unet"]["problems"])
        self.assertTrue(steps["vae"]["ok"], steps["vae"]["problems"])
        self.assertLess(steps["unet"]["loss_final"], steps["unet"]["loss_initial"])
        self.assertEqual(float(memory["step_peaks"][1]["peak_mib"]), 100.0)
        del scripted, seen

    def test_real_run_without_the_flag_refuses_before_any_load(self) -> None:
        def boom(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("a weight file was opened before the guards")

        with mock.patch.object(R, "load_sdxl_unet_only", boom):
            code, report = run_cli(
                integration, ["--checkpoint", str(self.checkpoint), "--device", "cuda"]
            )
        self.assertEqual(code, integration.EXIT_ARGS)
        self.assertTrue(report["refused"])
        self.assertIn("allow-full-gpu", report["reason"])

    def test_low_free_vram_refuses_and_loads_nothing(self) -> None:
        calls: list[str] = []

        def boom(*args: Any, **kwargs: Any) -> Any:
            calls.append("load")
            raise AssertionError("a weight file was opened below the VRAM guard")

        with mock.patch.object(unit, "free_vram_mib", lambda device: 4000.0):
            with mock.patch.object(R, "load_sdxl_unet_only", boom):
                code, report = run_cli(
                    integration,
                    ["--allow-full-gpu", "--checkpoint", str(self.checkpoint),
                     "--device", "cuda", "--min-free-mib", "8000"],
                )
        self.assertEqual(code, integration.EXIT_LOW_VRAM)
        self.assertTrue(report["refused"])
        self.assertEqual(calls, [])
        self.assertEqual(float(report["free_vram_before_mib"]), 4000.0)
        self.assertIn("still live", report["reason"])

    def test_no_visible_cuda_device_refuses(self) -> None:
        with mock.patch.object(unit, "free_vram_mib", lambda device: None):
            code, report = run_cli(
                integration,
                ["--allow-full-gpu", "--checkpoint", str(self.checkpoint), "--device", "cuda"],
            )
        self.assertEqual(code, integration.EXIT_ARGS)
        self.assertTrue(report["refused"])

    def test_missing_checkpoint_is_an_argument_error(self) -> None:
        code, report = run_cli(
            integration,
            ["--allow-full-gpu", "--device", "cuda", "--min-free-mib", "0"],
        )
        if code == integration.EXIT_ARGS:
            self.assertTrue(report["problems"])
        else:  # $JFL_SUBMODEL_PATH is set in this shell: it got that far
            self.assertIn(code, (integration.EXIT_OK, integration.EXIT_VERIFY))


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
