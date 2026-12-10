"""Commit 28: the lite UNet must draw what the reference draws, and the url must fold.

Two failures were pinned down on the real machine and are locked in here.

* Every transformer block normalised its tokens with a *spatial* ``GroupNorm``, so
  at a real 1024x1024 latent (N = 4096 tokens) each token was averaged over the
  whole picture instead of over its own channels, and a ``teacher_blend = 1.0``
  render came back as abstract noise.  ``diffusers.BasicTransformerBlock`` puts
  ``nn.LayerNorm(dim)`` in front of self-attention, cross-attention and the GEGLU
  feed forward -- with the fix, one fp32 CPU step through the real checkpoint
  weights matches ``UNet2DConditionModel`` at ``cos = 1.00000000`` and
  ``max_abs = 1.2e-06`` (measured; the opt-in parity class needs
  ``XMOE_RW_REF_CKPT`` and ``XMOE_RW_REF_PARITY=1`` and drives both models with the
  same fixed tensors, whose condition statistics follow the measured real CLIP rms).
* ``normalize_base_url`` kept a trailing ``/v1``, so the operational
  ``http://127.0.0.1:8002/v1`` turned into ``/v1/v1/chat/completions`` -- a 404
  that made ``adapter_synth`` and ``distill_synth`` fall back with zero trials.

The offline contract is unchanged: nothing here touches a driver, and the heavy
parity case stays skipped unless it is explicitly switched on.
"""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import math
import os
import re
import shutil
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from xmoe_rw import llm_client, sampler
from xmoe_rw.loaders import sdxl_runtime as R

FIXTURE = {"channels": (8, 16), "context_dim": 24, "depth": 1, "seed": 4242}

#: The reference eps: SDXL ships ``norm_eps = 1e-5`` for the resnet GroupNorms and
#: the transformer LayerNorms alike, and that is also the torch default.
REFERENCE_EPS = 1e-5


def write_fixture(path: Path, **kwargs: Any) -> dict[str, Any]:
    options = dict(FIXTURE)
    options.update(kwargs)
    report = R.write_synthetic_sdxl(path, **options)
    assert not report["problems"], report["problems"]
    return report


def reference_timestep_embedding(dim: int, values: list[float]) -> torch.Tensor:
    """``diffusers`` ``Timesteps(dim, flip_sin_to_cos=True, freq_shift=0)``.

    Re-typed from scratch on purpose: if the projector inside the loader drifts,
    the UNet sees a different resolution row on every step and no amount of
    CLIP-side tuning can bring the picture back.
    """
    half = dim // 2
    positions = torch.tensor([[float(v)] for v in values], dtype=torch.float32)
    bands = torch.exp(
        -math.log(10000.0) * (torch.arange(half, dtype=torch.float32) / half)
    )
    args = positions * bands.unsqueeze(0)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


#: ldm resnet sub-module name -> the ``diffusers`` resnet name it lives under.
_RESNET_SUB = {
    "in_layers.0.": "norm1.",
    "in_layers.2.": "conv1.",
    "out_layers.0.": "norm2.",
    "out_layers.3.": "conv2.",
    "emb_layers.1.": "time_emb_proj.",
    "skip_connection.": "conv_shortcut.",
}

#: a unet state dict already in reference naming starts with one of these
_REFERENCE_HEADS = (
    "conv_in.",
    "conv_norm_out.",
    "conv_out.",
    "time_embedding.",
    "add_embedding.",
    "down_blocks.",
    "up_blocks.",
    "mid_block.",
)


def _renumber_linear(match: "re.Match[str]") -> str:
    """``0.`` -> ``linear_1.`` and ``2.`` -> ``linear_2.``, as the reference numbers them."""
    return "linear_%d." % (int(match.group(1)) // 2 + 1)


def _resnet_sub(rest: str) -> str:
    for old, new in _RESNET_SUB.items():
        if rest.startswith(old):
            return new + rest[len(old):]
    raise KeyError(rest)


def ldm_to_diffusers(name: str) -> str:
    """Map one ldm-named SDXL unet key onto its ``diffusers`` counterpart.

    ComfyUI checkpoints store ``input_blocks.4.1.transformer_blocks.0.attn1.to_q``
    while ``UNet2DConditionModel`` wants ``down_blocks.1.attentions.0...``, so the
    parity step has to rename or ``load_state_dict(strict=True)`` refuses the whole
    table -- the exact 1680-key failure seen when this case first ran.  Checkpoints
    already in reference naming pass through untouched; anything else raises, so a
    new dialect can never be silently mis-loaded into the reference.
    """
    if name.startswith(_REFERENCE_HEADS):
        return name
    if name.startswith("time_embed."):
        tail = name[len("time_embed."):]
        return "time_embedding." + re.sub(r"^(\d+)\.", _renumber_linear, tail)
    if name.startswith("label_emb.0."):
        tail = name[len("label_emb.0."):]
        return "add_embedding." + re.sub(r"^(\d+)\.", _renumber_linear, tail)
    if name.startswith("out.0."):
        return "conv_norm_out." + name[len("out.0."):]
    if name.startswith("out.2."):
        return "conv_out." + name[len("out.2."):]
    if name.startswith("input_blocks.0.0."):
        return "conv_in." + name[len("input_blocks.0.0."):]
    if name.startswith("middle_block."):
        rest = name[len("middle_block."):]
        head, _, tail = rest.partition(".")
        if head == "1":
            return "mid_block.attentions.0." + tail
        if head == "0":
            return "mid_block.resnets.0." + _resnet_sub(tail)
        if head == "2":
            return "mid_block.resnets.1." + _resnet_sub(tail)
        raise KeyError(name)
    match = re.match(r"^input_blocks\.(\d+)\.(.*)$", name)
    if match:
        step = int(match.group(1)) - 1
        level, pos = step // 3, step % 3
        rest = match.group(2)
        if rest.startswith("0.op."):
            return "down_blocks.%d.downsamplers.0.conv.%s" % (level, rest[len("0.op."):])
        if rest.startswith("1."):
            return "down_blocks.%d.attentions.%d.%s" % (level, pos, rest[len("1."):])
        if rest.startswith("0."):
            return "down_blocks.%d.resnets.%d.%s" % (level, pos, _resnet_sub(rest[len("0."):]))
        raise KeyError(name)
    match = re.match(r"^output_blocks\.(\d+)\.(.*)$", name)
    if match:
        step = int(match.group(1))
        level, pos = step // 3, step % 3
        rest = match.group(2)
        if rest.startswith("2."):
            return "up_blocks.%d.upsamplers.0.conv.%s" % (level, rest[len("2.conv."):])
        if rest.startswith("1."):
            return "up_blocks.%d.attentions.%d.%s" % (level, pos, rest[len("1."):])
        if rest.startswith("0."):
            return "up_blocks.%d.resnets.%d.%s" % (level, pos, _resnet_sub(rest[len("0."):]))
        raise KeyError(name)
    raise KeyError(name)


class FixtureCase(unittest.TestCase):
    """One shared synthetic SDXL fixture per class, in a temp dir."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="xmoe_c28_"))
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.checkpoint = cls.tmp / "core.safetensors"
        cls.fixture = write_fixture(cls.checkpoint)
        cls.header = R.open_header(cls.checkpoint)


class TransformerNormTests(FixtureCase):
    """``norm1`` / ``norm2`` / ``norm3`` normalise tokens, the conv path stays GroupNorm."""

    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.handle = R.load_sdxl_unet_only(
            cls.checkpoint, header=cls.header, device="cpu", dtype=torch.float32
        )

    @classmethod
    def tearDownClass(cls) -> None:
        del cls.handle
        gc.collect()

    def test_every_transformer_block_uses_a_per_token_layernorm(self) -> None:
        blocks = [
            module
            for module in self.handle.model.modules()
            if isinstance(module, R.LdmTransformerBlock)
        ]
        self.assertGreater(len(blocks), 0, "the fixture has no transformer block")
        for block in blocks:
            width = int(block.norm1.normalized_shape[0])
            for name in ("norm1", "norm2", "norm3"):
                norm = getattr(block, name)
                self.assertIsInstance(norm, nn.LayerNorm, f"{name} is {type(norm).__name__}")
                self.assertEqual(tuple(norm.normalized_shape), (width,))
                self.assertAlmostEqual(float(norm.eps), REFERENCE_EPS, places=12)

    def test_the_convolutional_path_keeps_its_group_norm(self) -> None:
        resnets = [
            module
            for module in self.handle.model.modules()
            if isinstance(module, R.LdmResnetBlock)
        ]
        self.assertGreater(len(resnets), 0)
        for block in resnets:
            # ``LdmResnetBlock`` carries its two norms inside ``in_layers`` /
            # ``out_layers``, exactly where the checkpoint names them ``in_layers.0``
            # and ``out_layers.0``.
            for name, norm in (
                ("in_layers.0", block.in_layers[0]),
                ("out_layers.0", block.out_layers[0]),
            ):
                self.assertIsInstance(norm, nn.GroupNorm, f"{name} is {type(norm).__name__}")
                self.assertAlmostEqual(float(norm.eps), REFERENCE_EPS, places=12)
        zeros = [
            module
            for module in self.handle.model.modules()
            if isinstance(module, R.LdmZeroBlock)
        ]
        self.assertGreater(len(zeros), 0)
        for zero in zeros:
            self.assertIsInstance(zero.norm, nn.GroupNorm)
        self.assertIsInstance(self.handle.model.out[0], nn.GroupNorm)

    def test_no_transformer_block_anywhere_keeps_a_group_norm(self) -> None:
        mixed = [
            f"{type(module).__name__}.{name}"
            for module in self.handle.model.modules()
            if isinstance(module, R.LdmTransformerBlock)
            for name in ("norm1", "norm2", "norm3")
            if isinstance(getattr(module, name), nn.GroupNorm)
        ]
        self.assertEqual(mixed, [])

    def test_attn2_subset_norm2_is_a_layernorm_too(self) -> None:
        bundle = R.load_sdxl_attn2_subset(
            self.checkpoint, header=self.header, device="cpu", dtype=torch.float32
        )
        found = [module for module in bundle.stack.modules() if isinstance(module, R.Attn2Layer)]
        self.assertGreater(len(found), 0, "no Attn2Layer in the bundle")
        for layer in found:
            self.assertIsInstance(layer.norm2, nn.LayerNorm)
            self.assertAlmostEqual(float(layer.norm2.eps), REFERENCE_EPS, places=12)

    def test_a_token_is_normalised_independently_of_its_neighbours(self) -> None:
        """The exact property GroupNorm broke: extra positions may not move a token."""
        width, groups = 32, 4
        gen = torch.Generator().manual_seed(3)
        tokens = torch.randn(1, 6, width, generator=gen)
        extra = torch.randn(1, 10, width, generator=gen)

        token_norm = R._token_norm(width)
        with torch.no_grad():
            short = R._channel_norm(token_norm, tokens)
            long = R._channel_norm(token_norm, torch.cat([tokens, extra], dim=1))
        self.assertTrue(
            torch.allclose(short[0], long[0][:6], atol=1e-6),
            "a per-token norm must not depend on how long the sequence is",
        )

        channel_norm = R._group_norm(width, groups)
        with torch.no_grad():
            short = R._channel_norm(channel_norm, tokens)
            long = R._channel_norm(channel_norm, torch.cat([tokens, extra], dim=1))
        self.assertFalse(
            torch.allclose(short[0], long[0][:6], atol=1e-6),
            "GroupNorm is exactly the norm that let neighbours move the token",
        )

    def test_token_norm_equals_a_plain_layernorm_over_channels(self) -> None:
        width = 32
        norm = R._token_norm(width)
        gen = torch.Generator().manual_seed(9)
        tokens = torch.randn(2, 5, width, generator=gen)
        with torch.no_grad():
            got = R._channel_norm(norm, tokens)
            want = F.layer_norm(tokens, (width,), norm.weight, norm.bias, REFERENCE_EPS)
        self.assertTrue(torch.allclose(got, want, atol=1e-7))


class ReferenceFormulaTests(unittest.TestCase):
    """The pieces that cannot be read back from a tensor table match the reference."""

    def test_time_ids_match_the_reference_timestep_projector(self) -> None:
        row = [1024.0, 1024.0, 0.0, 0.0, 1024.0, 1024.0]
        got = R.sdxl_time_ids(row, dim=R.TIME_IDS_DIM)
        self.assertEqual(tuple(got.shape), (1, R.TIME_IDS_DIM))
        field = R.SDXL_TIME_IDS_FIELDS
        one = R.TIME_IDS_DIM // field
        for index, value in enumerate(row):
            start, stop = index * one, (index + 1) * one
            want = reference_timestep_embedding(one, [value])[0]
            self.assertTrue(
                torch.allclose(got[0, start:stop], want, atol=1e-6),
                f"time_ids field {index} (value {value}) drifted from the projector",
            )

    def test_geglu_gate_stays_the_exact_erf_gelu(self) -> None:
        geglu = R.LdmGEGLU(8, 4)
        geglu.eval()
        gen = torch.Generator().manual_seed(21)
        with torch.no_grad():
            for parameter in geglu.parameters():
                parameter.normal_(generator=gen)
            x = torch.randn(1, 5, 8, generator=gen)
            projected = geglu.proj(x)
            value, gate = projected.chunk(2, dim=-1)
            want = value * F.gelu(gate)  # approximate="none" is the torch default
            self.assertEqual(geglu.approximate, "none")
            self.assertTrue(torch.allclose(geglu(x), want, atol=1e-7))

    def test_attention_scale_is_head_dim_to_the_minus_half(self) -> None:
        for width in (320, 640, 1280):
            heads, head_dim = R.resolve_head_layout(width)
            attention = R.LdmAttention(width, None, heads, head_dim=head_dim)
            self.assertEqual(int(head_dim), R.CANONICAL_HEAD_DIM)
            self.assertAlmostEqual(float(attention.scale), float(head_dim) ** -0.5, places=12)

    def test_scaled_linear_beta_table_matches_the_training_shape(self) -> None:
        n, start, end = 1000, 0.00085, 0.012
        got = sampler.betas_scaled_linear(n, start, end)
        lo, hi = start**0.5, end**0.5
        want = [(lo + (hi - lo) * i / (n - 1)) ** 2 for i in range(n)]
        self.assertEqual(len(got), n)
        for index in (0, 1, 499, 998, 999):
            self.assertAlmostEqual(got[index], want[index], places=15)
        self.assertAlmostEqual(got[0], start, places=15)
        self.assertAlmostEqual(got[-1], end, places=15)
        self.assertTrue(all(got[i] <= got[i + 1] for i in range(n - 1)))
        # the straight line is the old shape and must not be what we draw with
        self.assertNotEqual(got, sampler.betas_linear(n, start, end))

    def test_default_schedule_is_the_scaled_linear_alpha_bar(self) -> None:
        self.assertEqual(sampler.default_schedule(), sampler.alphas_cumprod(
            sampler.betas_scaled_linear()))

    def test_euler_step_matches_the_reference_exponential_integrator(self) -> None:
        """``eta = 0`` is the exponential integrator on the variance-scaled variable.

        ``diffusers.EulerDiscreteScheduler`` integrates ``x / sqrt(alpha_bar)`` with
        ``sigma = sqrt(1 - alpha_bar) / sqrt(alpha_bar)``, then multiplies the result
        back by ``sqrt(alpha_bar_prev)``.  Writing the step in the *unscaled* ``x``
        instead drops exactly that factor, which is why the assertion below rescales.
        """
        gen = torch.Generator().manual_seed(17)
        x = torch.randn(1, 4, 4, 4, generator=gen)
        eps = torch.randn(1, 4, 4, 4, generator=gen)
        schedule = sampler.default_schedule()
        for t, prev in ((999, 966), (500, 466), (33, 0)):
            ab_t = sampler.alpha_bar_at(schedule, t)
            ab_prev = sampler.alpha_bar_at(schedule, prev)
            got = sampler.euler_step(x, eps, ab_t=ab_t, ab_prev=ab_prev)
            root_t, root_prev = math.sqrt(ab_t), math.sqrt(ab_prev)
            sigma = math.sqrt(1.0 - ab_t) / root_t
            sigma_prev = math.sqrt(1.0 - ab_prev) / root_prev
            x_hat = x / root_t
            x0 = x_hat - sigma * eps
            derivative = (x_hat - x0) / sigma
            want = root_prev * (x_hat + (sigma_prev - sigma) * derivative)
            self.assertTrue(
                torch.allclose(got, want, atol=1e-5),
                f"euler step {t}->{prev} is not the reference integrator",
            )



class UnetKeyRenameTests(unittest.TestCase):
    """The parity step may only load a weight table it can name exactly.

    A silent mis-rename would leave the reference unet holding random weights and
    the comparison would still "run" -- so the mapping is pinned key by key here,
    without a checkpoint and without diffusers installed.
    """

    CASES = {
        "input_blocks.0.0.weight": "conv_in.weight",
        "input_blocks.1.0.in_layers.2.weight": "down_blocks.0.resnets.0.conv1.weight",
        "input_blocks.1.0.out_layers.3.bias": "down_blocks.0.resnets.0.conv2.bias",
        "input_blocks.1.0.emb_layers.1.weight": "down_blocks.0.resnets.0.time_emb_proj.weight",
        "input_blocks.1.0.skip_connection.bias": "down_blocks.0.resnets.0.conv_shortcut.bias",
        "input_blocks.2.0.op.weight": "down_blocks.0.downsamplers.0.conv.weight",
        "input_blocks.4.1.norm.bias": "down_blocks.1.attentions.0.norm.bias",
        "input_blocks.4.1.proj_in.weight": "down_blocks.1.attentions.0.proj_in.weight",
        "input_blocks.4.1.proj_out.weight": "down_blocks.1.attentions.0.proj_out.weight",
        "input_blocks.4.1.transformer_blocks.0.attn1.to_q.weight": (
            "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.weight"
        ),
        "input_blocks.4.1.transformer_blocks.0.ff.net.0.proj.weight": (
            "down_blocks.1.attentions.0.transformer_blocks.0.ff.net.0.proj.weight"
        ),
        "middle_block.0.in_layers.0.weight": "mid_block.resnets.0.norm1.weight",
        "middle_block.1.proj_in.weight": "mid_block.attentions.0.proj_in.weight",
        "middle_block.2.out_layers.0.weight": "mid_block.resnets.1.norm2.weight",
        "output_blocks.3.2.conv.weight": "up_blocks.1.upsamplers.0.conv.weight",
        "output_blocks.5.1.transformer_blocks.1.norm3.weight": (
            "up_blocks.1.attentions.2.transformer_blocks.1.norm3.weight"
        ),
        "output_blocks.8.0.in_layers.2.weight": "up_blocks.2.resnets.2.conv1.weight",
        "time_embed.0.weight": "time_embedding.linear_1.weight",
        "time_embed.2.bias": "time_embedding.linear_2.bias",
        "label_emb.0.0.weight": "add_embedding.linear_1.weight",
        "out.0.weight": "conv_norm_out.weight",
        "out.2.bias": "conv_out.bias",
    }

    def test_every_ldm_row_lands_on_its_reference_name(self) -> None:
        for ldm, want in self.CASES.items():
            self.assertEqual(ldm_to_diffusers(ldm), want, ldm)

    def test_reference_naming_passes_through_untouched(self) -> None:
        for want in self.CASES.values():
            self.assertEqual(ldm_to_diffusers(want), want)

    def test_an_unknown_dialect_raises_instead_of_loading_silently(self) -> None:
        for junk in ("input_blocks.1.0.mystery.weight", "middle_block.7.norm.weight",
                     "output_blocks.0.9.conv.weight", "blocks.3.weight"):
            with self.assertRaises(KeyError):
                ldm_to_diffusers(junk)


class LlmUrlTests(unittest.TestCase):
    """``/v1`` in, ``/v1`` once -- for every path this module speaks."""

    BASE_WITH_PREFIX = "http://127.0.0.1:8002/v1"
    BASE_BARE = "http://127.0.0.1:8002"

    def test_a_trailing_version_prefix_is_folded_into_the_origin(self) -> None:
        for given in (
            self.BASE_WITH_PREFIX,
            self.BASE_WITH_PREFIX + "/",
            self.BASE_WITH_PREFIX + "///",
            self.BASE_BARE,
        ):
            self.assertEqual(llm_client.normalize_base_url(given), self.BASE_BARE)
        self.assertEqual(llm_client.normalize_base_url("http://h/api/v1"), "http://h/api")
        self.assertEqual(llm_client.normalize_base_url("http://v1"), "http://v1")
        self.assertEqual(llm_client.normalize_base_url("http://h:8080/v1alpha"), "http://h:8080/v1alpha")
        for given in ("http://h/v1", "http://v1", "127.0.0.1:8002"):
            once = llm_client.normalize_base_url(given)
            self.assertEqual(llm_client.normalize_base_url(once), once, "not idempotent")

    def test_the_offline_words_still_short_circuit(self) -> None:
        for word in (None, "", "   ", "none", "OFF", "offline", "disabled"):
            self.assertEqual(llm_client.normalize_base_url(word), "")

    def test_endpoint_never_doubles_the_version(self) -> None:
        for base in (self.BASE_WITH_PREFIX, self.BASE_BARE):
            for path in (
                "/v1/chat/completions",
                "/v1/models",
                llm_client.L2_STATUS_PATH,
                llm_client.L2_DEMOTE_PATH,
                llm_client.L2_PROMOTE_PATH,
                "v1/chat/completions",
            ):
                url = llm_client.endpoint(base, path)
                self.assertEqual(url.count("/v1"), 1, url)
                self.assertNotIn("/v1/v1/", url)
                self.assertTrue(url.startswith(self.BASE_BARE + "/v1/"), url)

    def test_every_request_asks_one_version_path(self) -> None:
        seen: list[str] = []

        def fake_request(url: str, **kwargs: Any) -> dict[str, Any]:
            seen.append(url)
            return {
                "ok": True,
                "status": 200,
                "body": {"data": [{"id": "iq3_s"}], "choices": [
                    {"message": {"role": "assistant", "content": "ok"},
                     "finish_reason": "stop"}
                ], "model": "iq3_s"},
                "error": None,
                "elapsed_ms": 1.0,
            }

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                mock.patch.object(llm_client, "_request", fake_request)
            )
            llm_client.probe(self.BASE_WITH_PREFIX, timeout=1.0)
            llm_client.chat(self.BASE_WITH_PREFIX, "hi", model="iq3_s", timeout=1.0)
            llm_client.l2_status(self.BASE_WITH_PREFIX, timeout=1.0)
            llm_client.l2_demote(self.BASE_WITH_PREFIX, timeout=1.0)
        self.assertEqual(
            seen,
            [
                self.BASE_BARE + "/v1/models",
                self.BASE_BARE + "/v1/chat/completions",
                self.BASE_BARE + "/v1/l2/status",
                self.BASE_BARE + "/v1/l2/demote",
            ],
        )

    def test_the_synth_llm_wrapper_hands_over_a_folded_base(self) -> None:
        from xmoe_rw import adapter_synth

        captured: dict[str, Any] = {}

        def fake_chat(base: str, prompt: str, **kwargs: Any) -> dict[str, Any]:
            captured["base"] = base
            return {"ok": True, "content": "```python\nx = 1\n```"}

        with mock.patch.object(llm_client, "chat", fake_chat):
            fn = adapter_synth.default_llm_fn(self.BASE_WITH_PREFIX, "iq3_s")
            self.assertIn("x = 1", fn([{"role": "user", "content": "go"}]))
        self.assertEqual(captured["base"], self.BASE_BARE)


class RealCheckpointParityTests(unittest.TestCase):
    """One fp32 CPU step of the real checkpoint against ``diffusers`` (opt-in).

    Both models are ~10 GiB in fp32, so they are built one at a time and the case
    stays switched off unless the operator points at a checkpoint on purpose::

        XMOE_RW_REF_CKPT=<the safetensors> XMOE_RW_REF_PARITY=1 ...
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.ckpt = os.environ.get("XMOE_RW_REF_CKPT", "").strip()
        wanted = os.environ.get("XMOE_RW_REF_PARITY", "").strip().lower()
        if wanted in ("", "0", "off", "no"):
            raise unittest.SkipTest("set XMOE_RW_REF_PARITY=1 to run the parity step")
        if not cls.ckpt or not os.path.isfile(cls.ckpt):
            raise unittest.SkipTest("XMOE_RW_REF_CKPT does not point at a checkpoint")
        if importlib.util.find_spec("diffusers") is None:
            raise unittest.SkipTest("the parity step needs diffusers")

    def _reference(self) -> torch.Tensor:
        from diffusers import UNet2DConditionModel

        config = {
            "act_fn": "silu",
            "addition_embed_type": "text_time",
            "addition_time_embed_dim": 256,
            "attention_head_dim": [5, 10, 20],
            "block_out_channels": [320, 640, 1280],
            "cross_attention_dim": 2048,
            "down_block_types": ["DownBlock2D", "CrossAttnDownBlock2D", "CrossAttnDownBlock2D"],
            "downsample_padding": 1,
            "in_channels": 4,
            "layers_per_block": 2,
            "mid_block_type": "UNetMidBlock2DCrossAttn",
            "norm_eps": REFERENCE_EPS,
            "norm_num_groups": 32,
            "out_channels": 4,
            "projection_class_embeddings_input_dim": 2816,
            "transformer_layers_per_block": [1, 2, 10],
            "up_block_types": ["CrossAttnUpBlock2D", "CrossAttnUpBlock2D", "UpBlock2D"],
            "use_linear_projection": True,
        }
        rows = {}
        prefix = "model.diffusion_model."
        with contextlib.ExitStack() as stack:
            stack.enter_context(torch.device("meta"))
            model = UNet2DConditionModel(**config)
        from safetensors import safe_open

        with safe_open(self.ckpt, framework="pt") as handle:
            for name in handle.keys():
                if name.startswith(prefix):
                    rows[ldm_to_diffusers(name[len(prefix):])] = handle.get_tensor(name).to(
                        torch.float32
                    )
        model.load_state_dict(rows, strict=True, assign=True)
        del rows
        model.eval()
        inputs = self._inputs()
        with torch.no_grad():
            out = model(
                inputs["latent"],
                inputs["timestep"],
                encoder_hidden_states=inputs["cond"],
                added_cond_kwargs={
                    "text_embeds": inputs["pooled"],
                    "time_ids": inputs["raw_time_ids"],
                },
            ).sample
        result = out.float()
        del model, out
        gc.collect()
        return result

    def _inputs(self, side: int = 16) -> dict[str, torch.Tensor]:
        gen = torch.Generator().manual_seed(20261210)
        raw = torch.tensor([[float(8 * side)] * 2 + [0.0, 0.0] + [float(8 * side)] * 2])
        return {
            "latent": torch.randn(1, 4, side, side, generator=gen) * 0.4,
            "timestep": torch.tensor([500.0]),
            "cond": torch.randn(1, 77, 2048, generator=gen) * 0.9,
            "pooled": torch.randn(1, 1280, generator=gen) * 0.9,
            # ``diffusers`` projects the six pixel numbers itself (``add_time_proj``),
            # while the lite loader keeps that projection outside the unet and takes
            # the ``TIME_IDS_DIM``-wide row -- so the step hands each side its own.
            "raw_time_ids": raw,
            "time_ids": R.sdxl_time_ids(raw, dim=R.TIME_IDS_DIM),
        }

    def test_one_step_matches_the_reference_unet(self) -> None:
        want = self._reference()
        handle = R.load_sdxl_unet_only(self.ckpt, device="cpu", dtype=torch.float32)
        handle.model.eval()
        inputs = {name: tensor.clone() for name, tensor in self._inputs().items()}
        with torch.no_grad():
            got = handle.model(
                inputs["latent"],
                inputs["timestep"],
                encoder_hidden_states=inputs["cond"],
                added_cond_kwargs={
                    "text_embeds": inputs["pooled"],
                    "time_ids": inputs["time_ids"],
                },
            )
        if hasattr(got, "sample"):
            got = got.sample
        got = got.float()
        flat_a, flat_b = got.reshape(-1), want.reshape(-1)
        cos = float(torch.dot(flat_a, flat_b) / (flat_a.norm() * flat_b.norm()))
        rel = float((got - want).norm() / want.norm())
        print(
            "parity step: cos=%.8f max_abs=%.3e rel_l2=%.3e"
            % (cos, float((got - want).abs().max()), rel),
            flush=True,
        )
        self.assertGreaterEqual(cos, 0.9999, f"cos {cos} below the reference")
        self.assertLessEqual(rel, 1e-4, f"rel_l2 {rel} above the reference")


if __name__ == "__main__":
    unittest.main()
