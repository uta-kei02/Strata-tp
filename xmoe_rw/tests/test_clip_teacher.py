"""The two CLIP towers that really live inside one SDXL single file.

Stage A used to distil a synthetic stand-in, which can never teach more than
the tap already holds.  ``xmoe_rw.clip_teacher`` reads ``conditioner.embedders.0``
(CLIP-L) and ``conditioner.embedders.1`` (OpenCLIP bigG) straight out of a
single-file checkpoint and nothing else -- which is also what lets a
``direct_clip_free`` turn read **zero** CLIP bytes, because that turn never
builds this object at all.

A real SDXL file is 7 GiB and there is not one on this machine, so the fixture
is a hand-written mini checkpoint in the *same* namespace: HF-style
``encoder.layers.N`` for clip_l, fused-``qkv`` ``transformer.resblocks.N`` for
bigG, plus an UNet and a VAE tensor that must never be touched.
"""

from __future__ import annotations

import importlib.util
import json
import hashlib
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Sequence
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F
from safetensors.torch import safe_open, save_file

from xmoe_rw import clip_teacher as CT
from xmoe_rw.jit_synthesis import (
    JitSynthesisConfig,
    SyntheticCondTeacher,
    build_teacher,
)
from xmoe_rw.loaders import sdxl_runtime as R

#: mini geometry: both towers 64 wide, so cat(clip_l, bigG) is 128 wide
WIDTH = 64
VOCAB = 1000
TOKENS = 77
LAYERS = 2
POOLED = 1280
PROMPT_DIM = 2 * WIDTH
HEAD_DIM = 8
#: the end-of-text id, deliberately *below* the body ids so a tokenizer-side
#: argmax guess would land somewhere else: naming the row is what is load-bearing
EOT = 7

HF_ROOT = "conditioner.embedders.0.text_model"
G_ROOT = "conditioner.embedders.1"


def hf_rows() -> Dict[str, Sequence[int]]:
    """diffusers SDXL clip_l: HF block layout under ``text_model``."""
    rows: Dict[str, Sequence[int]] = {
        f"{HF_ROOT}.embeddings.token_embedding.weight": (VOCAB, WIDTH),
        f"{HF_ROOT}.embeddings.position_embedding.weight": (TOKENS, WIDTH),
        f"{HF_ROOT}.final_layer_norm.weight": (WIDTH,),
        f"{HF_ROOT}.final_layer_norm.bias": (WIDTH,),
        # the projection is a sibling of text_model, not inside the stack
        "conditioner.embedders.0.text_projection": (WIDTH, WIDTH),
    }
    for layer in range(LAYERS):
        base = f"{HF_ROOT}.encoder.layers.{layer}"
        rows[f"{base}.layer_norm1.weight"] = (WIDTH,)
        rows[f"{base}.layer_norm1.bias"] = (WIDTH,)
        for part in ("q", "k", "v"):
            rows[f"{base}.self_attn.{part}_proj.weight"] = (WIDTH, WIDTH)
            rows[f"{base}.self_attn.{part}_proj.bias"] = (WIDTH,)
        rows[f"{base}.self_attn.out_proj.weight"] = (WIDTH, WIDTH)
        rows[f"{base}.self_attn.out_proj.bias"] = (WIDTH,)
        rows[f"{base}.layer_norm2.weight"] = (WIDTH,)
        rows[f"{base}.layer_norm2.bias"] = (WIDTH,)
        rows[f"{base}.mlp.fc1.weight"] = (4 * WIDTH, WIDTH)
        rows[f"{base}.mlp.fc1.bias"] = (4 * WIDTH,)
        rows[f"{base}.mlp.fc2.weight"] = (WIDTH, 4 * WIDTH)
        rows[f"{base}.mlp.fc2.bias"] = (WIDTH,)
    return rows


def open_clip_rows() -> Dict[str, Sequence[int]]:
    """diffusers SDXL bigG: OpenCLIP fused-qkv layout, no ``text_model`` level."""
    rows: Dict[str, Sequence[int]] = {
        f"{G_ROOT}.token_embedding.weight": (VOCAB, WIDTH),
        f"{G_ROOT}.positional_embedding.weight": (TOKENS, WIDTH),
        f"{G_ROOT}.ln_final.weight": (WIDTH,),
        f"{G_ROOT}.ln_final.bias": (WIDTH,),
        # OpenCLIP stores a bare [in_features, out_features] matrix
        f"{G_ROOT}.text_projection": (WIDTH, POOLED),
    }
    for layer in range(LAYERS):
        base = f"{G_ROOT}.transformer.resblocks.{layer}"
        rows[f"{base}.ln_1.weight"] = (WIDTH,)
        rows[f"{base}.ln_1.bias"] = (WIDTH,)
        rows[f"{base}.attn.qkv.weight"] = (3 * WIDTH, WIDTH)
        rows[f"{base}.attn.qkv.bias"] = (3 * WIDTH,)
        rows[f"{base}.attn.out_proj.weight"] = (WIDTH, WIDTH)
        rows[f"{base}.attn.out_proj.bias"] = (WIDTH,)
        rows[f"{base}.ln_2.weight"] = (WIDTH,)
        rows[f"{base}.ln_2.bias"] = (WIDTH,)
        rows[f"{base}.mlp.c_fc.weight"] = (4 * WIDTH, WIDTH)
        rows[f"{base}.mlp.c_fc.bias"] = (4 * WIDTH,)
        rows[f"{base}.mlp.c_proj.weight"] = (WIDTH, 4 * WIDTH)
        rows[f"{base}.mlp.c_proj.bias"] = (WIDTH,)
    return rows


#: what a **ComfyUI-packed** SDXL (Illustrious, Pony, any single-file export that
#: kept the original CLIP parameters) really writes, key for key.  Two of the
#: loose tensors carry no ``.weight`` at all -- bigG's ``positional_embedding``
#: is a bare ``[77, width]`` parameter and its ``text_projection`` a bare square
#: ``[width, width]`` one -- which is exactly what used to fail in the field with
#: ``no word/position embedding under '...embedders.1.model' (390 keys)``.
COMFYUI_G_ROOT = "conditioner.embedders.1.model"
COMFYUI_L_ROOT = "conditioner.embedders.0.transformer.text_model"
REAL_G_BLOCKS = 32
REAL_L_BLOCKS = 12
#: 6 loose bigG tensors plus 12 per block; 5 loose clip_l tensors plus 16 per block
REAL_G_KEYS = 6 + 12 * REAL_G_BLOCKS
REAL_L_KEYS = 5 + 16 * REAL_L_BLOCKS


def comfyui_big_g_rows(
    *,
    width: int = WIDTH,
    layers: int = REAL_G_BLOCKS,
    vocab: int = VOCAB,
    tokens: int = TOKENS,
) -> Dict[str, Sequence[int]]:
    """OpenCLIP-bigG exactly as a real file ships it: fused ``attn.in_proj_*``."""
    rows: Dict[str, Sequence[int]] = {
        f"{COMFYUI_G_ROOT}.token_embedding.weight": (vocab, width),
        f"{COMFYUI_G_ROOT}.positional_embedding": (tokens, width),
        f"{COMFYUI_G_ROOT}.logit_scale": (),
        f"{COMFYUI_G_ROOT}.ln_final.weight": (width,),
        f"{COMFYUI_G_ROOT}.ln_final.bias": (width,),
        # bare and *square*: a shape guess cannot tell this from an nn.Linear
        f"{COMFYUI_G_ROOT}.text_projection": (width, width),
    }
    for layer in range(layers):
        base = f"{COMFYUI_G_ROOT}.transformer.resblocks.{layer}"
        rows[f"{base}.ln_1.weight"] = (width,)
        rows[f"{base}.ln_1.bias"] = (width,)
        rows[f"{base}.attn.in_proj_weight"] = (3 * width, width)
        rows[f"{base}.attn.in_proj_bias"] = (3 * width,)
        rows[f"{base}.attn.out_proj.weight"] = (width, width)
        rows[f"{base}.attn.out_proj.bias"] = (width,)
        rows[f"{base}.ln_2.weight"] = (width,)
        rows[f"{base}.ln_2.bias"] = (width,)
        rows[f"{base}.mlp.c_fc.weight"] = (4 * width, width)
        rows[f"{base}.mlp.c_fc.bias"] = (4 * width,)
        rows[f"{base}.mlp.c_proj.weight"] = (width, 4 * width)
        rows[f"{base}.mlp.c_proj.bias"] = (width,)
    return rows


def comfyui_clip_l_rows(
    *,
    width: int = WIDTH,
    layers: int = REAL_L_BLOCKS,
    vocab: int = VOCAB,
    tokens: int = TOKENS,
) -> Dict[str, Sequence[int]]:
    """CLIP-L under ``embedders.0.transformer.text_model``, HF block naming.

    ``embeddings.position_ids`` is ``[1, 77]``: an embedding-shaped name that is
    no embedding at all, so the loader has to ask the file for widths rather than
    take the first name that looks friendly.
    """
    rows: Dict[str, Sequence[int]] = {
        f"{COMFYUI_L_ROOT}.embeddings.token_embedding.weight": (vocab, width),
        f"{COMFYUI_L_ROOT}.embeddings.position_embedding.weight": (tokens, width),
        f"{COMFYUI_L_ROOT}.embeddings.position_ids": (1, tokens),
        f"{COMFYUI_L_ROOT}.final_layer_norm.weight": (width,),
        f"{COMFYUI_L_ROOT}.final_layer_norm.bias": (width,),
    }
    for layer in range(layers):
        base = f"{COMFYUI_L_ROOT}.encoder.layers.{layer}"
        for norm in ("layer_norm1", "layer_norm2"):
            rows[f"{base}.{norm}.weight"] = (width,)
            rows[f"{base}.{norm}.bias"] = (width,)
        for part in ("q", "k", "v"):
            rows[f"{base}.self_attn.{part}_proj.weight"] = (width, width)
            rows[f"{base}.self_attn.{part}_proj.bias"] = (width,)
        rows[f"{base}.self_attn.out_proj.weight"] = (width, width)
        rows[f"{base}.self_attn.out_proj.bias"] = (width,)
        rows[f"{base}.mlp.fc1.weight"] = (4 * width, width)
        rows[f"{base}.mlp.fc1.bias"] = (4 * width,)
        rows[f"{base}.mlp.fc2.weight"] = (width, 4 * width)
        rows[f"{base}.mlp.fc2.bias"] = (width,)
    return rows


NOISE_ROWS: Dict[str, Sequence[int]] = {
    "model.diffusion_model.input_blocks.0.0.weight": (320, 4, 3, 3),
    "first_stage_model.encoder.conv_in.weight": (320, 3, 3, 3),
}


def make_tokenizer(*, tokens: int = TOKENS, vocab: int = VOCAB):
    """A deterministic 77-row tokenizer: the fixture is about shapes, not BPE."""

    def encode(text: str) -> List[int]:
        digest = hashlib.sha256(str(text).encode("utf-8")).digest()
        body = [100 + (int(row) % (vocab - 100)) for row in digest]
        out = list((body * tokens)[: tokens - 6])
        out.append(EOT)
        while len(out) < tokens:
            out.append(0)
        return out[:tokens]

    return encode


def write_clip_checkpoint(
    path: Path, *, rows: Dict[str, Sequence[int]] | None = None, noise: bool = True
) -> Path:
    """Write the mini SDXL file, float32, with the UNet/VAE noise beside it."""
    table = {**hf_rows(), **open_clip_rows()} if rows is None else rows
    if noise:
        table = {**table, **NOISE_ROWS}
    gen = torch.Generator().manual_seed(1234)
    payload = {
        name: torch.randn(shape, generator=gen).clone()
        for name, shape in table.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(payload, str(path))
    return path


def clip_free_rows() -> Dict[str, Sequence[int]]:
    """A CLIP-free core file: UNet + VAE only, exactly what a promoted host holds."""
    return dict(NOISE_ROWS)


class ClipTeacherTestCase(unittest.TestCase):
    def checkpoint(self, rows: Dict[str, Sequence[int]] | None = None) -> Path:
        root = Path(tempfile.mkdtemp(prefix="xmoe-clip-teacher-"))
        self.addCleanup(shutil.rmtree, root, True)
        return write_clip_checkpoint(root / "sdxl-mini.safetensors", rows=rows)

    def teacher(self, checkpoint: Path | None = None, **kw) -> CT.SdxlClipTeacher:
        source = self.checkpoint() if checkpoint is None else checkpoint
        return CT.SdxlClipTeacher(
            checkpoint=str(source),
            tokenize_fn=make_tokenizer(),
            prompt_dim=PROMPT_DIM,
            clip_l_width=WIDTH,
            clip_g_width=WIDTH,
            head_dim=HEAD_DIM,
            eot_token_id=EOT,
            **kw,
        )


class ReadsOnlyTheEmbeddersTest(ClipTeacherTestCase):
    def test_no_unet_or_vae_tensor_is_read(self) -> None:
        source = self.checkpoint()
        teacher = self.teacher(source)
        self.addCleanup(teacher.close)
        self.assertTrue(teacher.read_names, "the teacher must log what it read")
        self.assertEqual(int(teacher.tensors_read), len(teacher.read_names))
        self.assertTrue(
            all(
                name.startswith(("conditioner.embedders.0.", "conditioner.embedders.1."))
                for name in teacher.read_names
            ),
            msg=str(sorted(set(teacher.read_names))[:6]),
        )
        for name in teacher.read_names:
            self.assertNotIn(R.classify_component(name), ("unet", "vae"), msg=name)
        for name in NOISE_ROWS:
            self.assertNotIn(name, teacher.read_names)
        # ... and the file really did hold them, so the filter was a choice
        buckets = R.component_buckets(R.open_header(source))
        self.assertTrue(buckets["unet"] and buckets["vae"])
        self.assertGreater(int(teacher.n_clip_tensors), 0)
        self.assertEqual(
            int(teacher.n_text_encoder_tensors),
            len(buckets["clip_l"]) + len(buckets["clip_open_clip"]),
        )

    def test_every_claim_about_the_two_towers_is_the_file_s(self) -> None:
        teacher = self.teacher()
        self.addCleanup(teacher.close)
        stats = teacher.stats()
        self.assertEqual(LAYERS, int(stats["clip_l_layers"]))
        self.assertEqual(LAYERS, int(stats["open_clip_g_layers"]))
        self.assertEqual(WIDTH, int(stats["clip_l_width"]))
        self.assertEqual(WIDTH, int(stats["open_clip_g_width"]))
        self.assertEqual("clip_dual", stats["backend"])
        self.assertTrue(bool(stats["loaded"]))
        self.assertEqual(torch.float32, teacher.dtype)
        self.assertEqual(torch.device("cpu"), teacher.device)
        with safe_open(str(Path(teacher.checkpoint)), framework="pt") as handle:
            got_l = handle.get_tensor(f"{HF_ROOT}.embeddings.token_embedding.weight")
        self.assertTrue(torch.equal(got_l, teacher.clip_l.token_embedding.data))


class ConditioningShapeTest(ClipTeacherTestCase):
    def test_encode_builds_sdxls_own_conditioning(self) -> None:
        teacher = self.teacher()
        self.addCleanup(teacher.close)
        cond, pooled = teacher.encode("a red fox at dusk")
        self.assertEqual((1, TOKENS, PROMPT_DIM), tuple(cond.shape))
        self.assertEqual((1, POOLED), tuple(pooled.shape))
        self.assertTrue(bool(torch.isfinite(cond).all()))
        self.assertTrue(bool(torch.isfinite(pooled).all()))
        self.assertEqual(1, int(teacher.encode_calls))
        self.assertEqual(TOKENS, len(teacher.last_ids))
        # SDXL's real layout: body ids, the end-of-text row, then padding
        ids = [int(row) for row in teacher.last_ids]
        at = ids.index(EOT)
        self.assertEqual([0] * (TOKENS - at - 1), ids[at + 1 :])
        named_row, argmax_row = _recompute_pooled(teacher, ids)
        self.assertTrue(
            torch.allclose(pooled[0], named_row, atol=1e-5),
            "pooled must be the named end-of-text row, projected",
        )
        self.assertFalse(
            torch.allclose(pooled[0], argmax_row, atol=1e-4),
            "a named end-of-text token must win over the largest-id fallback",
        )
        other, _ = teacher.encode_negative("")
        self.assertEqual((1, TOKENS, PROMPT_DIM), tuple(other.shape))
        self.assertEqual(2, int(teacher.encode_calls))
        self.assertFalse(
            torch.equal(cond, other),
            "an empty prompt must not be the same conditioning as a real one",
        )

    def test_hidden_from_the_vessel_is_ignored(self) -> None:
        teacher = self.teacher()
        self.addCleanup(teacher.close)
        plain, plain_pooled = teacher.encode("a red fox at dusk")
        with_tap, with_pooled = teacher.encode(
            "a red fox at dusk", hidden=torch.randn(9, WIDTH)
        )
        self.assertTrue(torch.equal(plain, with_tap))
        self.assertTrue(torch.equal(plain_pooled, with_pooled))

    def test_close_hands_both_towers_back(self) -> None:
        teacher = self.teacher()
        self.assertTrue(teacher.clip_l is not None and teacher.clip_g is not None)
        teacher.close()
        self.assertFalse(bool(teacher.loaded))
        self.assertIsNone(teacher.clip_l)
        self.assertIsNone(teacher.clip_g)
        self.assertFalse(bool(teacher.stats()["loaded"]))
        teacher.close()  # idempotent: a second release must not raise


def _recompute_pooled(teacher: CT.SdxlClipTeacher, ids: List[int]):
    """Recompute the ADM row from the tower, to prove *which* row was picked."""
    table = torch.tensor([ids], dtype=torch.long)
    _, last = teacher.clip_g(table)
    normed = F.layer_norm(
        last, (WIDTH,), teacher.clip_g.ln_final_weight, teacher.clip_g.ln_final_bias
    )
    projection = teacher.clip_g.text_projection
    at = int(ids.index(EOT))
    guess = int(max(range(len(ids)), key=lambda i: ids[i]))
    return normed[0, at] @ projection, normed[0, guess] @ projection


class UsableCheckpointTest(ClipTeacherTestCase):
    def test_a_real_pair_with_a_tokenizer_is_usable(self) -> None:
        ok, why = CT.usable_checkpoint(self.checkpoint(), tokenize_fn=make_tokenizer())
        self.assertTrue(ok)
        self.assertIsNone(why)

    def test_a_clip_free_file_cannot_teach(self) -> None:
        ok, why = CT.usable_checkpoint(
            self.checkpoint(rows=clip_free_rows()), tokenize_fn=make_tokenizer()
        )
        self.assertFalse(ok)
        assert why is not None
        self.assertIn("no SDXL encoder pair", why)

    def test_no_tokenizer_is_a_reasoned_no(self) -> None:
        source = self.checkpoint()
        with mock.patch.dict(os.environ):
            os.environ.pop(CT.TOKENIZER_DIR_ENV, None)
            ok, why = CT.usable_checkpoint(source, tokenize_fn=None)
            self.assertFalse(ok)
            self.assertEqual(CT._TOKENIZER_MISSING, why)
            with self.assertRaises(CT.ClipTeacherError) as raised:
                CT.SdxlClipTeacher(checkpoint=str(source), tokenize_fn=None)
        self.assertIn(CT.TOKENIZER_DIR_ENV, str(raised.exception))

    def test_a_pair_without_a_transformer_stack_is_not_usable(self) -> None:
        rows = {
            "conditioner.embedders.0.text_model.embeddings.token_embedding.weight": (
                VOCAB,
                WIDTH,
            ),
            "conditioner.embedders.1.token_embedding.weight": (VOCAB, WIDTH),
            "conditioner.embedders.1.text_projection": (WIDTH, POOLED),
        }
        ok, why = CT.usable_checkpoint(
            self.checkpoint(rows=rows), tokenize_fn=make_tokenizer()
        )
        self.assertFalse(ok)
        assert why is not None
        self.assertIn("no transformer stack", why)

    def test_a_missing_file_is_reported_not_raised(self) -> None:
        ok, why = CT.usable_checkpoint("/nonexistent/sdxl.safetensors")
        self.assertFalse(ok)
        self.assertIn("no checkpoint file", str(why))


class BuildTeacherTest(ClipTeacherTestCase):
    def cfg(self, checkpoint: str = "") -> JitSynthesisConfig:
        return JitSynthesisConfig(
            checkpoint=checkpoint,
            anchor_dim=32,
            prompt_dim=PROMPT_DIM,
            pooled_dim=POOLED,
            n_prompt_tokens=TOKENS,
        )

    def test_auto_uses_the_clip_that_lives_in_the_file(self) -> None:
        source = self.checkpoint()
        teacher = build_teacher(
            "auto",
            checkpoint=str(source),
            config=self.cfg(str(source)),
            tokenize_fn=make_tokenizer(),
            clip_l_width=WIDTH,
            clip_g_width=WIDTH,
            head_dim=HEAD_DIM,
            eot_token_id=EOT,
        )
        self.assertIsInstance(teacher, CT.SdxlClipTeacher)
        self.assertEqual("clip_dual", teacher.backend)
        cond, pooled = teacher.encode("snow on a tin roof")
        self.assertEqual((1, TOKENS, PROMPT_DIM), tuple(cond.shape))
        self.assertEqual((1, POOLED), tuple(pooled.shape))
        teacher.close()

    def test_auto_falls_back_to_synthetic_with_a_note(self) -> None:
        teacher = build_teacher("auto", checkpoint="", config=self.cfg())
        self.assertIsInstance(teacher, SyntheticCondTeacher)
        self.assertIn("teacher auto -> synthetic", str(getattr(teacher, "auto_note", "")))

    def test_auto_falls_back_for_a_clip_free_file(self) -> None:
        source = self.checkpoint(rows=clip_free_rows())
        teacher = build_teacher(
            "auto",
            checkpoint=str(source),
            config=self.cfg(str(source)),
            tokenize_fn=make_tokenizer(),
        )
        self.assertIsInstance(teacher, SyntheticCondTeacher)
        self.assertIn("no SDXL encoder pair", str(getattr(teacher, "auto_note", "")))

    def test_forcing_a_real_teacher_on_a_clip_free_file_raises(self) -> None:
        source = self.checkpoint(rows=clip_free_rows())
        with self.assertRaises(CT.ClipTeacherError) as raised:
            build_teacher(
                "clip_dual",
                checkpoint=str(source),
                config=self.cfg(str(source)),
                tokenize_fn=make_tokenizer(),
            )
        self.assertIn("holds no SDXL encoder pair", str(raised.exception))

    def test_sdxl_ckpt_is_the_same_teacher_under_another_name(self) -> None:
        source = self.checkpoint()
        teacher = build_teacher(
            "sdxl_ckpt",
            checkpoint=str(source),
            config=self.cfg(str(source)),
            tokenize_fn=make_tokenizer(),
            clip_l_width=WIDTH,
            clip_g_width=WIDTH,
            head_dim=HEAD_DIM,
            eot_token_id=EOT,
        )
        self.assertEqual("sdxl_ckpt", teacher.backend)
        self.assertIsInstance(teacher, CT.SdxlClipTeacher)
        teacher.close()


class KeyLayoutTest(ClipTeacherTestCase):
    def test_the_open_clip_stack_is_read_from_its_keys_not_its_root(self) -> None:
        # In a single-file SDXL both encoders hang off conditioner.embedders.<i>,
        # so the root cannot tell the dialects apart: only the keys below it can.
        self.assertEqual(
            "open_clip",
            CT._tower_kind(
                G_ROOT,
                [f"transformer.resblocks.{i}.ln_1.weight" for i in range(LAYERS)],
            ),
        )
        self.assertEqual(
            "hf",
            CT._tower_kind(
                HF_ROOT,
                [f"encoder.layers.{i}.layer_norm1.weight" for i in range(LAYERS)],
            ),
        )

    def test_both_dialects_are_rebuilt_from_their_own_naming(self) -> None:
        source = self.checkpoint()
        names = [entry.name for entry in R.open_header(source).tensors]
        l_names = [n for n in names if n.startswith("conditioner.embedders.0.")]
        g_names = [n for n in names if n.startswith("conditioner.embedders.1.")]
        l_root = sorted(_layer_roots(l_names))[0]
        g_root = sorted(_layer_roots(g_names))[0]
        self.assertEqual(HF_ROOT, l_root)
        self.assertEqual(G_ROOT, g_root)
        table_l = CT._KeyTable(l_names, l_root)
        table_g = CT._KeyTable(g_names, g_root)
        self.assertEqual("hf", table_l.dialect)
        self.assertEqual("open_clip", table_g.dialect)
        self.assertIsNotNone(table_l.block_name(1, "self_attn.q_proj.weight"))
        self.assertIsNotNone(table_g.block_name(1, "attn.qkv.weight"))
        self.assertIsNone(table_g.block_name(1, "self_attn.q_proj.weight"))

    def test_the_projection_is_found_beside_the_stack(self) -> None:
        names = list(hf_rows()) + list(open_clip_rows())
        self.assertEqual(
            "conditioner.embedders.0.text_projection",
            CT._find_leaf(names, ("text_projection",)),
        )
        g_names = [n for n in names if n.startswith("conditioner.embedders.1.")]
        self.assertEqual(
            f"{G_ROOT}.text_projection", CT._find_leaf(g_names, ("text_projection",))
        )

    def test_a_wrong_width_is_refused_rather_than_rescaled(self) -> None:
        source = self.checkpoint()
        with self.assertRaises(CT.ClipTeacherError) as raised:
            CT.SdxlClipTeacher(
                checkpoint=str(source),
                tokenize_fn=make_tokenizer(),
                prompt_dim=PROMPT_DIM,
                clip_l_width=768,
            )
        self.assertIn("expected 768", str(raised.exception))


class ComfyuiRealFileTest(ClipTeacherTestCase):
    """The 390-key bigG pack a real RTX-box checkpoint ships, loaded whole.

    Field failure: ``ClipTeacherError: open_clip_g: no word/position embedding
    under 'conditioner.embedders.1.model' (dialect open_clip, 390 keys)``.  The
    file was fine; the loader only knew the older open_clip naming, wanted an
    ``attn.qkv.weight`` that Illustrious spells ``attn.in_proj_weight``, and had
    no candidate for a position table stored as a bare ``positional_embedding``.
    """

    def real_rows(self) -> Dict[str, Sequence[int]]:
        return {**comfyui_clip_l_rows(), **comfyui_big_g_rows()}

    def real_teacher(self, rows: Dict[str, Sequence[int]] | None = None, **kw):
        source = self.checkpoint(self.real_rows() if rows is None else rows)
        return CT.SdxlClipTeacher(
            checkpoint=str(source),
            tokenize_fn=make_tokenizer(),
            prompt_dim=2 * WIDTH,
            pooled_dim=WIDTH,
            clip_l_width=WIDTH,
            clip_g_width=WIDTH,
            head_dim=HEAD_DIM,
            eot_token_id=EOT,
            **kw,
        )

    def test_the_packed_file_is_exactly_the_key_counts_the_field_saw(self) -> None:
        # the fixture must stay honest: 390 bigG keys, 197 clip_l keys
        self.assertEqual(390, len(comfyui_big_g_rows()))
        self.assertEqual(197, len(comfyui_clip_l_rows()))
        source = self.checkpoint(self.real_rows())
        names = [entry.name for entry in R.open_header(source).tensors]
        g = [name for name in names if name.startswith(COMFYUI_G_ROOT + ".")]
        l = [name for name in names if name.startswith("conditioner.embedders.0.")]
        self.assertEqual(REAL_G_KEYS, len(g))
        self.assertEqual(REAL_L_KEYS, len(l))
        self.assertIn(f"{COMFYUI_G_ROOT}.positional_embedding", g)
        self.assertIn(f"{COMFYUI_G_ROOT}.text_projection", g)
        # ... and the header probe that Strata's ``teacher: auto`` uses agrees
        row = CT.encoder_pair_in_header(source)
        self.assertEqual("", row["reason"])
        self.assertEqual(REAL_G_BLOCKS, int(row["clip_g_layers"]))
        self.assertEqual(REAL_L_BLOCKS, int(row["clip_l_layers"]))
        usable, why = CT.usable_checkpoint(source, tokenize_fn=make_tokenizer())
        self.assertTrue(usable, msg=str(why))

    def test_the_390_key_pack_teaches_without_one_rename(self) -> None:
        teacher = self.real_teacher()
        self.addCleanup(teacher.close)
        stats = teacher.stats()
        self.assertEqual(REAL_G_BLOCKS, int(stats["open_clip_g_layers"]))
        self.assertEqual(REAL_L_BLOCKS, int(stats["clip_l_layers"]))
        self.assertIn(f"{COMFYUI_G_ROOT}.positional_embedding", teacher.read_names)
        self.assertIn(f"{COMFYUI_G_ROOT}.text_projection", teacher.read_names)
        self.assertIn(
            "conditioner.embedders.0.transformer.text_model.embeddings."
            "token_embedding.weight",
            teacher.read_names,
        )
        # position_ids is a lookup table, not an embedding: never read
        self.assertFalse(
            any(name.endswith("embeddings.position_ids") for name in teacher.read_names),
            msg=str(sorted(teacher.read_names)),
        )
        for name in teacher.read_names:
            self.assertNotIn(R.classify_component(name), ("unet", "vae"), msg=name)
        cond, pooled = teacher.encode("a red fox at dusk")
        self.assertEqual((1, TOKENS, 2 * WIDTH), tuple(cond.shape))
        self.assertEqual((1, WIDTH), tuple(pooled.shape))
        self.assertTrue(bool(torch.isfinite(cond).all()))
        self.assertTrue(bool(torch.isfinite(pooled).all()))

    def test_the_square_bare_projection_is_multiplied_from_the_right(self) -> None:
        # [width, width] read as an nn.Linear would silently mirror the matrix
        teacher = self.real_teacher()
        self.addCleanup(teacher.close)
        self.assertEqual("matmul", teacher.clip_g.projection_layout)
        cond, pooled = teacher.encode("a red fox at dusk")
        ids = torch.tensor([teacher.last_ids_g], dtype=torch.long)
        _, last = teacher.clip_g(ids)
        normed = F.layer_norm(
            last, (WIDTH,), teacher.clip_g.ln_final_weight, teacher.clip_g.ln_final_bias
        )
        row = normed[0, int(teacher.last_ids_g.index(EOT))]
        projection = teacher.clip_g.text_projection
        self.assertTrue(torch.allclose(pooled[0], row @ projection, atol=1e-5))
        self.assertFalse(
            torch.allclose(pooled[0], F.linear(row, projection), atol=1e-4),
            "a bare CLIP projection must not be applied as an nn.Linear",
        )

    def _rel_names(self, rows: Dict[str, Sequence[int]], root: str) -> List[str]:
        cut = len(root) + 1
        return sorted(name[cut:] for name in rows if name.startswith(root + "."))

    def test_a_missing_bare_position_table_quotes_the_real_keys(self) -> None:
        rows = {
            name: shape
            for name, shape in self.real_rows().items()
            if name != f"{COMFYUI_G_ROOT}.positional_embedding"
        }
        with self.assertRaises(CT.ClipTeacherError) as raised:
            self.real_teacher(rows)
        message = str(raised.exception)
        self.assertIn("no position embedding", message)
        self.assertIn(repr(COMFYUI_G_ROOT), message)
        self.assertIn("dialect open_clip", message)
        relatives = self._rel_names(rows, COMFYUI_G_ROOT)
        self.assertIn(f"{len(relatives)} keys", message)
        # both ends of the real key list, so the next fix needs no re-probe
        self.assertIn(relatives[0], message)
        self.assertIn(relatives[-1], message)

    def test_a_missing_word_table_is_named_the_same_way(self) -> None:
        rows = {
            name: shape
            for name, shape in self.real_rows().items()
            if name != f"{COMFYUI_G_ROOT}.token_embedding.weight"
        }
        with self.assertRaises(CT.ClipTeacherError) as raised:
            self.real_teacher(rows)
        message = str(raised.exception)
        self.assertIn("no word embedding", message)
        relatives = self._rel_names(rows, COMFYUI_G_ROOT)
        self.assertIn(relatives[0], message)
        self.assertIn(relatives[-1], message)

    def test_a_renamed_attention_slot_quotes_that_block(self) -> None:
        rows = self.real_rows()
        base = f"{COMFYUI_G_ROOT}.transformer.resblocks.5"
        rows = {
            (f"{base}.attn.attention_weight" if name == f"{base}.attn.in_proj_weight"
             else f"{base}.attn.attention_bias" if name == f"{base}.attn.in_proj_bias"
             else name): shape
            for name, shape in rows.items()
        }
        with self.assertRaises(CT.ClipTeacherError) as raised:
            self.real_teacher(rows)
        message = str(raised.exception)
        self.assertIn("block 5 holds none of", message)
        self.assertIn("attn.q_proj.weight", message)
        self.assertIn("transformer.resblocks.5.mlp.c_fc.weight", message)
        self.assertNotIn("transformer.resblocks.6.", message)


def _layer_roots(names: Sequence[str]) -> List[str]:
    return sorted(set(CT._find_layer_keys(names).values()))


# --------------------------------------------------------------------------- #
# tokenizer fixtures (a real HF layout, tiny on purpose)
# --------------------------------------------------------------------------- #
#: what a HuggingFace SDXL snapshot really looks like: one tokenizer per text
#: encoder, each in its own sub-directory beside the weights, so naming the
#: snapshot must not quietly feed clip_l's padding to bigG
SNAPSHOT_SUBDIR_L = "tokenizer"
SNAPSHOT_SUBDIR_G = "tokenizer_2"

#: the ids a CLIP tokenizer declares for its specials; ``EOT`` above is the
#: *checkpoint's* pooled-position id and is deliberately different, because the
#: row and the pooling read the same token from two different places
BOS_ID = 0
EOS_ID = 1
UNK_ID = 2
PROMPT_L_PAD_ID = 2
PROMPT_G_PAD_ID = 3

TOKENIZER_WORDS = [
    "<|startoftext|>", "<|endoftext|>", "!", "a", "red", "fox", "at", "dusk", "snow",
    "on", "tin", "roof", "the", "lighthouse", "rain",
]


def write_tokenizer_dir(target: Path, *, pad_word: str, pad_id: int, extra: int = 0) -> Path:
    """One offline CLIP tokenizer directory: vocab, merges, and the two configs.

    The pad word is given its own vocabulary slot whose id matches the id the
    config declares, so the padded tail is unambiguous whichever of the two the
    tokenizer chooses to honour.
    """
    target.mkdir(parents=True, exist_ok=True)
    vocab = {word: index for index, word in enumerate(TOKENIZER_WORDS)}
    vocab[pad_word] = pad_id
    for step in range(int(extra)):
        vocab[f"zz{step}"] = len(TOKENIZER_WORDS) + step
    (target / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    (target / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    (target / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "bos_token_id": BOS_ID,
                "eos_token_id": EOS_ID,
                "pad_token_id": pad_id,
                "unk_token_id": UNK_ID,
                "model_max_length": TOKENS,
            }
        ),
        encoding="utf-8",
    )
    (target / "special_tokens_map.json").write_text(
        json.dumps(
            {
                "bos_token": "<|startoftext|>",
                "eos_token": "<|endoftext|>",
                "pad_token": pad_word,
                "unk_token": pad_word,
            }
        ),
        encoding="utf-8",
    )
    return target


def snapshot_tree(root: Path) -> Path:
    """``<root>/tokenizer`` + ``<root>/tokenizer_2``, each padding differently."""
    write_tokenizer_dir(
        root / SNAPSHOT_SUBDIR_L, pad_word="<|pad_l|>", pad_id=PROMPT_L_PAD_ID, extra=9
    )
    write_tokenizer_dir(
        root / SNAPSHOT_SUBDIR_G, pad_word="<|pad_g|>", pad_id=PROMPT_G_PAD_ID, extra=13
    )
    return root


class ClipTokenRowTest(unittest.TestCase):
    """The 77-token SDXL row itself, which needs no tokenizer installed."""

    def test_a_row_that_already_terminated_is_only_padded(self) -> None:
        row = CT._clip_token_row([0, 9, 8, EOT], TOKENS, eos_token_id=EOT, pad_token_id=0)
        self.assertEqual(TOKENS, len(row))
        self.assertEqual([0, 9, 8, EOT], row[:4])
        self.assertEqual([0] * (TOKENS - 4), row[4:])

    def test_a_row_that_lost_its_terminator_gets_one_back(self) -> None:
        row = CT._clip_token_row([0, 9, 8, 71], 8, eos_token_id=EOT, pad_token_id=0)
        self.assertEqual([0, 9, 8, EOT, 0, 0, 0, 0], row)

    def test_a_truncated_row_still_ends_on_the_pooled_token(self) -> None:
        row = CT._clip_token_row(
            list(range(20, 120)), TOKENS, eos_token_id=EOT, pad_token_id=0
        )
        self.assertEqual(TOKENS, len(row))
        self.assertEqual(EOT, row[TOKENS - 1])
        self.assertEqual(list(range(20, 96)), row[:TOKENS - 1])

    def test_a_tokenizer_without_an_end_of_text_token_is_left_alone(self) -> None:
        row = CT._clip_token_row([4, 5, 6], 6, eos_token_id=-1, pad_token_id=0)
        self.assertEqual([4, 5, 6, 0, 0, 0], row)

    def test_a_zero_width_row_is_empty(self) -> None:
        self.assertEqual([], CT._clip_token_row([0, 1, 2], 0, pad_token_id=0))


class TowerTokenizerChoiceTest(ClipTeacherTestCase):
    """Two encoders, two rows: the tower asked for decides the tokenizer."""

    def test_the_second_tower_tokenizer_overrides_only_the_second_tower(self) -> None:
        def encode_g(text: str) -> List[int]:
            return [222] * (TOKENS - 1) + [EOT]

        teacher = self.teacher(tokenize_fn_g=encode_g)
        self.assertEqual(
            {"source": "caller", "shared": True, "open_clip_g_source": "caller"},
            teacher.stats()["tokenizer"],
        )
        row_l, row_g = teacher.ids_for("a red fox at dusk", "l"), teacher.ids_for(
            "a red fox at dusk", "open_clip_g"
        )
        self.assertEqual((1, TOKENS), tuple(row_l.shape))
        self.assertEqual((1, TOKENS), tuple(row_g.shape))
        self.assertNotEqual(row_l.tolist(), row_g.tolist())
        self.assertEqual([222] * (TOKENS - 1) + [EOT], row_g.tolist()[0])
        self.assertEqual(str(teacher.device), str(row_g.device))
        teacher.close()

    def test_an_unknown_tower_is_named_rather_than_defaulted(self) -> None:
        teacher = self.teacher()
        with self.assertRaises(CT.ClipTeacherError) as raised:
            teacher.ids_for("a red fox", "nope")
        self.assertIn("unknown text tower", str(raised.exception))
        self.assertIn("open_clip_g", str(raised.exception))
        teacher.close()


@unittest.skipUnless(
    importlib.util.find_spec("transformers") is not None,
    "a real tokenizer directory is read with transformers.CLIPTokenizer",
)
class SnapshotTokenizerTest(unittest.TestCase):
    """A HuggingFace SDXL **snapshot directory** is a first-class tokenizer source.

    Measured on the venv (transformers 5.x, ``local_files_only=True``): a fixture
    tree with ``tokenizer/`` (pad id 2) and ``tokenizer_2/`` (pad id 3) yields
    ``{'clip_l_dir': 'tokenizer', 'open_clip_g_dir': 'tokenizer_2', 'shared': False}``
    and two different 77-token rows, one per encoder.  Before this commit the
    teacher resolved the snapshot down to ``tokenizer/`` and then handed *that*
    to the pair builder, which could not see ``tokenizer_2/`` at all and shared
    clip_l's row with bigG.
    """

    def snapshot(self) -> Path:
        root = Path(tempfile.mkdtemp(prefix="xmoe-snapshot-"))
        self.addCleanup(shutil.rmtree, root, True)
        return snapshot_tree(root)

    def teacher_for(self, root: Path, **kw) -> CT.SdxlClipTeacher:
        checkpoint = write_clip_checkpoint(root / "sdxl-mini.safetensors")
        return CT.SdxlClipTeacher(
            checkpoint=str(checkpoint),
            tokenizer_dir=str(root),
            prompt_dim=PROMPT_DIM,
            clip_l_width=WIDTH,
            clip_g_width=WIDTH,
            head_dim=HEAD_DIM,
            eot_token_id=EOT,
            **kw,
        )

    def test_a_snapshot_root_resolves_to_the_inner_tokenizer(self) -> None:
        root = self.snapshot()
        resolved, why = CT.resolve_tokenizer_dir(root)
        self.assertEqual("", why)
        self.assertEqual(root / SNAPSHOT_SUBDIR_L, resolved)
        bare, bare_why = CT.resolve_tokenizer_dir(root / SNAPSHOT_SUBDIR_L)
        self.assertEqual("", bare_why)
        self.assertEqual(root / SNAPSHOT_SUBDIR_L, bare)

    def test_an_unrelated_directory_is_refused_with_the_names_it_missed(self) -> None:
        root = self.snapshot()
        empty = root / "empty"
        empty.mkdir()
        resolved, why = CT.resolve_tokenizer_dir(empty)
        self.assertIsNone(resolved)
        assert why is not None
        self.assertIn(CT.TOKENIZER_DIR_ENV, why)
        for name in CT._TOKENIZER_FILES:
            self.assertIn(name, why)
        self.assertIn(f"{CT.TOKENIZER_SUBDIR_L}/ sub-directory", why)

    def test_a_snapshot_feeds_each_tower_its_own_row(self) -> None:
        root = self.snapshot()
        encode_l, encode_g, info = CT.build_tokenizers(root)
        self.assertEqual(SNAPSHOT_SUBDIR_L, info["clip_l_dir"])
        self.assertEqual(SNAPSHOT_SUBDIR_G, info["open_clip_g_dir"])
        self.assertFalse(info["shared"])
        self.assertEqual(TOKENS, info["n_prompt_tokens"])
        self.assertEqual(PROMPT_L_PAD_ID, info["clip_l_pad_token_id"])
        self.assertEqual(PROMPT_G_PAD_ID, info["open_clip_g_pad_token_id"])
        row_l, row_g = encode_l("a red fox at dusk"), encode_g("a red fox at dusk")
        for row, pad in ((row_l, PROMPT_L_PAD_ID), (row_g, PROMPT_G_PAD_ID)):
            self.assertEqual(TOKENS, len(row))
            self.assertEqual(BOS_ID, row[0])
            self.assertIn(EOS_ID, row)
            self.assertEqual([pad] * 6, row[-6:])
        self.assertNotEqual(row_l, row_g)

    def test_one_tokenizer_alone_is_shared_rather_than_refused(self) -> None:
        root = self.snapshot()
        _, _, info = CT.build_tokenizers(root / SNAPSHOT_SUBDIR_L)
        self.assertTrue(info["shared"])
        self.assertEqual(info["clip_l_dir"], info["open_clip_g_dir"])
        self.assertEqual(info["clip_l_pad_token_id"], info["open_clip_g_pad_token_id"])

    def test_the_single_tokenizer_builder_also_accepts_a_snapshot_root(self) -> None:
        root = self.snapshot()
        self.assertEqual(TOKENS, len(CT.build_tokenizer(root)("snow on a tin roof")))

    def test_the_teacher_pairs_both_tokenizers_from_a_snapshot_root(self) -> None:
        teacher = self.teacher_for(self.snapshot())
        info = teacher.stats()["tokenizer"]
        self.assertEqual(SNAPSHOT_SUBDIR_L, info["clip_l_dir"])
        self.assertEqual(SNAPSHOT_SUBDIR_G, info["open_clip_g_dir"])
        self.assertFalse(info["shared"])
        self.assertNotEqual(
            teacher.ids_for("a red fox at dusk", "l").tolist(),
            teacher.ids_for("a red fox at dusk", "g").tolist(),
        )
        cond, pooled = teacher.encode("snow on a tin roof")
        self.assertEqual((1, TOKENS, PROMPT_DIM), tuple(cond.shape))
        self.assertEqual((1, POOLED), tuple(pooled.shape))
        teacher.close()

    def test_naming_the_inner_directory_still_pairs_the_towers(self) -> None:
        root = self.snapshot()
        checkpoint = write_clip_checkpoint(root / "sdxl-mini.safetensors")
        teacher = CT.SdxlClipTeacher(
            checkpoint=str(checkpoint),
            tokenizer_dir=str(root / SNAPSHOT_SUBDIR_L),
            prompt_dim=PROMPT_DIM,
            clip_l_width=WIDTH,
            clip_g_width=WIDTH,
            head_dim=HEAD_DIM,
            eot_token_id=EOT,
        )
        info = teacher.stats()["tokenizer"]
        self.assertEqual(SNAPSHOT_SUBDIR_L, info["clip_l_dir"])
        self.assertEqual(SNAPSHOT_SUBDIR_G, info["open_clip_g_dir"])
        self.assertFalse(info["shared"])
        teacher.close()

    def test_the_environment_variable_names_the_snapshot(self) -> None:
        root = self.snapshot()
        checkpoint = write_clip_checkpoint(root / "sdxl-mini.safetensors")
        with mock.patch.dict(os.environ, {CT.TOKENIZER_DIR_ENV: str(root)}):
            ok, why = CT.usable_checkpoint(checkpoint, tokenize_fn=None)
            self.assertTrue(ok)
            self.assertIsNone(why)
            teacher = CT.SdxlClipTeacher(
                checkpoint=str(checkpoint),
                prompt_dim=PROMPT_DIM,
                clip_l_width=WIDTH,
                clip_g_width=WIDTH,
                head_dim=HEAD_DIM,
                eot_token_id=EOT,
            )
            self.assertEqual(
                SNAPSHOT_SUBDIR_G, teacher.stats()["tokenizer"]["open_clip_g_dir"]
            )
            teacher.close()

    def test_a_directory_with_no_tokenizer_is_a_reasoned_no(self) -> None:
        root = self.snapshot()
        empty = root / "empty"
        empty.mkdir()
        checkpoint = write_clip_checkpoint(root / "sdxl-mini.safetensors")
        ok, why = CT.usable_checkpoint(checkpoint, tokenize_fn=None, tokenizer_dir=empty)
        self.assertFalse(ok)
        self.assertIn(CT.TOKENIZER_DIR_ENV, str(why))


if __name__ == "__main__":
    unittest.main()
