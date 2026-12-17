"""The 04:25 production box: a synthetic teacher left standing on the host.

Nine illustration jobs in a row came back as

    the synthesis worker gave up while growing: pre_evolve: RuntimeError: Expected
    all tensors to be on the same device, but got mat2 is on cpu, different from
    other tensors on cuda:0 (when checking argument in method wrapper_CUDA_mm)

while the novel they were drawn into kept writing.  The worker report beside each
failure said ``teacher_backend="synthetic"``, ``clip_loaded=true``,
``clip_tensors_read=0``, ``n_clip_in_checkpoint=587`` and ``device="cuda"``, and its
notes ran ``teacher auto -> synthetic: no CLIP tokenizer`` first: this machine names
no CLIP tokenizer directory, so :func:`build_teacher` took the honest fallback -- and
the fallback was the one teacher in the file that had never been told which card it
was standing on.

Every other branch of :func:`build_teacher` is handed ``resolve_device(cfg.device)``
and ``cfg.dtype``; ``SyntheticCondTeacher`` took neither.  Its five fixed random
matrices were drawn by a host generator and stayed on the host in fp32, and
``encode`` moved the tapped sequence's *dtype* and never its device.  torch casts a
dtype but never a device, so a card-resident tap multiplied by a host-resident
weight is the error above rather than a slow path.  The suite missed it because every
fixture built the class with its host default: teacher and tap were always on the
same plane, which is the one arrangement that cannot show the bug.

What a CPU-only box can still check follows.  ``meta`` stands in for "a plane that
is not this one", and it fails the way the old code did rather than by raising:
torch multiplies host rows by meta weights and hands back *host* rows, so a teacher
built for another plane that answers on the host is caught by asserting where the
answer landed, not by catching an exception.  The real card is exercised by the last
test, and only where a driver is answering.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch

from xmoe_rw.jit_synthesis import (
    JitSynthesisConfig,
    SyntheticCondTeacher,
    build_teacher,
)

#: mini geometry, and the production tap shape: 123 rows of one chapter's scene code
ANCHOR = 32
TOKENS = 77
PROMPT_DIM = 128
POOLED = 1280
ROWS = 123

#: every fixed matrix the teacher is made of; one left behind is the bug
WEIGHTS = ("W_down", "W_pe", "W_pool", "token_gain", "token_bias")


def scene_host(*, seed: int = 5) -> torch.Tensor:
    """One chapter's tapped scene code, on the host: ``[ROWS, ANCHOR]`` fp32."""
    gen = torch.Generator().manual_seed(int(seed))
    return torch.randn(ROWS, ANCHOR, generator=gen)


class TheTeacherMeetsTheCardItWasBuiltForTest(unittest.TestCase):
    def teacher(self, **kw) -> SyntheticCondTeacher:
        kw.setdefault("anchor_dim", ANCHOR)
        kw.setdefault("n_prompt_tokens", TOKENS)
        kw.setdefault("prompt_dim", PROMPT_DIM)
        kw.setdefault("pooled_dim", POOLED)
        kw.setdefault("latent_dim", 16)
        kw.setdefault("seed", 17)
        return SyntheticCondTeacher(**kw)

    def test_the_fallback_is_told_which_plane_it_is_on(self) -> None:
        """The wiring, not just the class: ``cfg.device`` / ``cfg.dtype`` reach a
        synthetic teacher exactly as they reach ``clip_dual``."""
        teacher = build_teacher(
            "auto",
            checkpoint="",
            config=JitSynthesisConfig(
                checkpoint="",
                anchor_dim=ANCHOR,
                prompt_dim=PROMPT_DIM,
                pooled_dim=POOLED,
                n_prompt_tokens=TOKENS,
                device="cpu",
                dtype="bf16",
            ),
        )
        self.assertIsInstance(teacher, SyntheticCondTeacher)
        self.assertEqual("cpu", str(teacher.device))
        self.assertEqual(torch.bfloat16, teacher.dtype)
        for name in WEIGHTS:
            row = getattr(teacher, name)
            self.assertEqual(torch.bfloat16, row.dtype, f"{name} kept another dtype")
            self.assertEqual("cpu", row.device.type, f"{name} stayed on {row.device}")

    def test_every_fixed_matrix_lands_on_the_asked_plane(self) -> None:
        """A teacher built for another plane carries its whole readout there.

        ``auto`` on a non-CUDA device is fp32 and never asks the driver, so this runs
        with ``CUDA_VISIBLE_DEVICES=""`` exactly as it runs on the card.
        """
        teacher = self.teacher(device="meta")
        self.assertEqual(torch.float32, teacher.dtype)
        for name in WEIGHTS:
            row = getattr(teacher, name)
            self.assertEqual("meta", row.device.type, f"{name} stayed on {row.device}")

    def test_a_tap_from_another_plane_conditions_on_the_teacher_s(self) -> None:
        """The production mix: host scene code, teacher parked elsewhere.

        The old code answered on the *tap's* plane -- ``to(dtype=...)`` leaves the tap
        where it is -- so the plane of the answer is the assertion, not an exception.
        """
        teacher = self.teacher(device="meta")
        cond, pooled = teacher.encode("snow on a tin roof", scene_host())
        self.assertEqual((1, TOKENS, PROMPT_DIM), tuple(cond.shape))
        self.assertEqual((1, POOLED), tuple(pooled.shape))
        self.assertEqual("meta", cond.device.type, "the conditioning rode the tap")
        self.assertEqual("meta", pooled.device.type, "the pooled row rode the tap")
        self.assertEqual(teacher.dtype, cond.dtype)

    def test_the_prompt_derived_term_travels_with_the_conditioning(self) -> None:
        """``text_gain`` draws its noise on the host too, so it has to move as well."""
        teacher = self.teacher(device="meta", text_gain=0.1)
        cond, pooled = teacher.encode("snow on a tin roof", scene_host())
        self.assertEqual("meta", cond.device.type, "the host noise anchored the answer")
        # on the host, where numbers can actually be compared: the term has to change
        # the answer, and it has to change it away from a teacher without one
        loud, _ = self.teacher(device="cpu", text_gain=0.1).encode(
            "snow on a tin roof", scene_host())
        quiet, _ = self.teacher(device="cpu").encode("snow on a tin roof", scene_host())
        self.assertFalse(torch.equal(loud, quiet), "the text term never reached the conditioning")

    def test_one_seed_is_one_teacher_whatever_plane_follows(self) -> None:
        """Moving the readout may not redraw it: the draw is seed-fixed on the host.

        A generator cannot be created on ``meta``, and a card generator would answer
        with different numbers than the host one, so the matrices are drawn on the
        host and only then handed over -- which is what keeps "one seed, one teacher"
        true across a plane change.
        """
        host = self.teacher(device="cpu")
        again = self.teacher(device="cpu")
        for name in WEIGHTS:
            self.assertTrue(torch.equal(getattr(host, name), getattr(again, name)), name)
        bf16 = self.teacher(device="cpu", dtype="bf16")
        for name in WEIGHTS:
            moved = getattr(bf16, name).float()
            drawn = getattr(host, name).float()
            self.assertEqual(tuple(drawn.shape), tuple(moved.shape), name)
            self.assertTrue(
                torch.allclose(moved, drawn, rtol=2e-2, atol=1e-3),
                f"{name} was redrawn by the move, not rounded",
            )

    @unittest.skipUnless(torch.cuda.is_available(), "no driver answering")
    def test_a_card_resident_tap_meets_a_card_resident_readout(self) -> None:
        """The real mix, run only where a card is there to be asked."""
        teacher = self.teacher(device="cuda")
        tap = scene_host().cuda()
        try:
            cond, pooled = teacher.encode("snow on a tin roof", tap)
        finally:
            teacher.close()
        self.assertEqual("cuda", teacher.W_down.device.type)
        self.assertEqual("cuda", cond.device.type)
        self.assertEqual("cuda", pooled.device.type)
        self.assertEqual(teacher.dtype, cond.dtype)


if __name__ == "__main__":
    unittest.main()
