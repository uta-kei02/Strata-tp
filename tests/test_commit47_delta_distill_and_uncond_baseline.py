"""A shared bias is not a lesson, so distil the difference from nothing.

The 8002 rerun drew three pictures and only one of them was its own.  The draw
that still mixed the teacher in (``teacher_blend`` 1.0) looked like its prompt,
while ``evolve`` (``cos_cond`` 0.777, blend 0.0) and ``direct_clip_free``
(blend 0.0) drew the *same* fixed sepia line art for two different chapters.
Reading the replay back explains why both scores were lies:

* every teacher row carries a constant the text tower adds to all of them -- the
  BOS row measured RMS 4.36 where a row carrying a word measured 0.61, and the
  two halves of the same feature axis differed by 1.5x -- so matching that
  constant alone buys ``cos_cond`` 0.78 and ``cos_pooled`` 0.99 with no scene
  learned at all;
* ``direct_clip_free`` opens no encoder, so the classifier-free branch fell back
  to ``torch.zeros_like``.  Guidance is a subtraction, ``uncond + cfg * (cond -
  uncond)``; with a zero ``uncond`` the amplification lands on exactly the
  constant the bridge remembered, which is the fixed line art;
* two prompts were enough to promote the run, and a bridge taught two rows
  answers an unseen chapter with something very close to its own average.

Four promises follow, none of which names a model or a modality:

1. the encoder's own answer for ``""`` (``T_empty``) is asked once, while a
   teacher happens to be on the card, and cached beside the bank.  It scores the
   empty-condition difference, the distilled loss and the gate; a later turn that
   opens no encoder puts it in the classifier-free branch only when asked to by
   name, because handing a text-tower constant to a renderer that never trained
   on one burns the picture (the next commit measures that on the real box);
2. every score that is allowed to drop CLIP reads ``delta_cos_*`` -- the cosine
   of ``T - T_empty`` -- together with how many *different* prompts the teacher
   was asked about, so one shared constant can no longer buy a blend of ``0.0``;
3. the built-in loss charges every token position and every block of the feature
   axis the same price on that difference, and the synthetic lesson recipe is
   versioned so a cached ``v1`` recipe regenerates;
4. the single window that opens a teacher also seeds it: phrases cut out of the
   chapter brief plus general contrast rows go in as one batch, and nothing is
   loaded a second time to do it.

The geometry below is built to carry the measured pathology on purpose -- one
loud first row, shared padding rows, a 1.5x split down the feature axis -- so
every number in these tests is reproducible on CPU in a few seconds with no
download and no card.
"""

from __future__ import annotations

import sys
import unittest
import zlib
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch
import torch.nn.functional as F

from test_jit_synthesis_session import (  # noqa: E402
    PNG_MAGIC,
    PROMPT_DIM,
    JitSessionTestCase,
    config as session_config,
    listed,
    tap,
    tiny_unet_loader,
)
from xmoe_rw import eval_trace as T  # noqa: E402
from xmoe_rw.cold_clone_rw import R_STATE_FILENAME  # noqa: E402
from xmoe_rw.jit_replay import REPLAY_STATE_FILENAME  # noqa: E402
from xmoe_rw.jit_synthesis import (  # noqa: E402
    DEFAULT_BOOTSTRAP_SEED_MAX,
    EMPTY_BASELINE_FILENAME,
    JitSynthesisSession,
    MODE_DIRECT,
    MODE_EVOLVE,
    blend_for_turn,
    clip_distill_loss,
    delta_gate_verdict,
    feature_block_bounds,
    teacher_blend_for,
)

# ---------------------------------------------------------------- synthetic scene
#: rows and width of a teacher row; deliberately nothing SDXL-shaped, the point
#: is that the balance term has to work on whatever vessel it is handed
TOKENS, WIDTH, POOLED, PAD = 12, 64, 32, 3
#: how loud each of the two fixed components is: the anchor row, the padding row
ANCHOR_GAIN, PAD_GAIN = 7.0, 4.0
#: the measured gap between the two halves of one real feature axis
HALF_GAIN = 1.5
#: rank of the prompt-dependent part, and the codes that drive it
RANK = 3
CODES = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1), (0, 1, -1), (0, -1, 1))
#: rows a word actually lives on: the anchor row and the padding rows do not
SEMANTIC = slice(1, TOKENS - PAD)
#: the bar a CLIP-free draw has to clear, and how many prompts it must have seen
DELTA_BAR = 0.75
SAMPLES_SEEN = 6


def _half_amplitude(tensor: torch.Tensor) -> torch.Tensor:
    """Lift the first half of the feature axis, the way the real rows do."""
    out = tensor.clone()
    out[..., : out.shape[-1] // 2] *= HALF_GAIN
    return out


def build_scene() -> Dict[str, Any]:
    """Teacher rows with the measured pathology, and nothing else changed.

    One row (position 0) carries a constant several times louder than a row that
    carries a word, the last ``PAD`` rows are the same padding answer for every
    prompt, the feature axis is louder in its first half, and the part that
    actually follows the prompt lives only on the semantic rows.
    """
    gen = torch.Generator().manual_seed(13)
    empty = torch.zeros(TOKENS, WIDTH)
    empty[0] = torch.randn(WIDTH, generator=gen) * ANCHOR_GAIN
    padding = torch.randn(WIDTH, generator=gen) * PAD_GAIN
    empty[TOKENS - PAD :] = padding
    empty = _half_amplitude(empty)
    basis = _half_amplitude(torch.randn(RANK, TOKENS, WIDTH, generator=gen))
    silent = torch.tensor([0] + list(range(TOKENS - PAD, TOKENS)))
    basis = basis.index_copy(1, silent, torch.zeros(RANK, PAD + 1, WIDTH))

    pool_gen = torch.Generator().manual_seed(19)
    pool_basis = _half_amplitude(torch.randn(RANK, POOLED, generator=pool_gen))
    empty_pool = torch.randn(POOLED, generator=pool_gen) * 5.0

    codes = torch.tensor([list(code) + [1.0] for code in CODES], dtype=torch.float32)
    cond = empty.unsqueeze(0) + torch.einsum("br,rtd->btd", codes[:, :RANK], basis)
    pooled = empty_pool.unsqueeze(0) + torch.einsum("br,rp->bp", codes[:, :RANK], pool_basis)
    return {
        "empty": empty,
        "empty_pool": empty_pool,
        "basis": basis,
        "pool_basis": pool_basis,
        "codes": codes,
        "cond": cond,
        "pooled": pooled,
    }


def measure(
    pred_cond: torch.Tensor,
    pred_pooled: torch.Tensor,
    scene: Dict[str, Any],
    **kw: Any,
) -> Dict[str, Any]:
    """Score a prediction against the scene, with the empty answer handed in."""
    return clip_distill_loss(
        pred_cond,
        scene["cond"],
        pred_pooled,
        scene["pooled"],
        baseline_cond=scene["empty"],
        baseline_pooled=scene["empty_pool"],
        **kw,
    )


def walk(
    scene: Dict[str, Any],
    *,
    steps: int,
    balance_weight: float = 1.0,
    seed: int = 7,
    lr: float = 8.0e-2,
    init: float = 0.1,
) -> Dict[str, Any]:
    """Train a prompt-keyed bridge on the scene and report what it learned.

    A tiny linear map from the prompt codes to the whole row is enough to answer
    the question, and it is the same shape the real bridge grows: one row of
    weights per scene code, plus a constant row that can memorise the bias.
    Starting from zero would freeze Adam on the first cosine step, so the walk
    starts from small weights like a freshly grown residual does.
    """
    gen = torch.Generator().manual_seed(seed)
    cond_weights = (
        torch.randn(RANK + 1, TOKENS, WIDTH, generator=gen) * init
    ).requires_grad_()
    pool_weights = (torch.randn(RANK + 1, POOLED, generator=gen) * init).requires_grad_()
    optimizer = torch.optim.Adam([cond_weights, pool_weights], lr=lr)
    codes = scene["codes"]
    for _ in range(int(steps)):
        pred_cond = torch.einsum("br,rtd->btd", codes, cond_weights)
        pred_pool = torch.einsum("br,rp->bp", codes, pool_weights)
        row = measure(pred_cond, pred_pool, scene, balance_weight=balance_weight)
        optimizer.zero_grad(set_to_none=True)
        row["loss"].backward()
        optimizer.step()
    with torch.no_grad():
        pred_cond = torch.einsum("br,rtd->btd", codes, cond_weights.detach())
        pred_pool = torch.einsum("br,rp->bp", codes, pool_weights.detach())
        row = measure(pred_cond, pred_pool, scene, balance_weight=balance_weight)
        delta_pred = pred_cond - scene["empty"]
        delta_target = scene["cond"] - scene["empty"]
        per_position = F.cosine_similarity(
            delta_pred, delta_target, dim=-1
        ).mean(dim=0)
        flat_pred = delta_pred.reshape(-1, TOKENS * WIDTH)
        flat_target = delta_target.reshape(-1, TOKENS * WIDTH)
        per_block = [
            float(
                F.cosine_similarity(
                    flat_pred[:, start:stop], flat_target[:, start:stop], dim=-1
                ).mean()
            )
            for start, stop in feature_block_bounds(TOKENS * WIDTH)
        ]
        apart = [
            float(
                F.cosine_similarity(
                    pred_cond[index].reshape(1, -1), pred_cond[other].reshape(1, -1)
                )
            )
            for index in range(3)
            for other in range(index + 1, 3)
        ]
    row["per_position"] = per_position
    row["per_block"] = per_block
    row["apart"] = apart
    return row


class SharedBiasIsNotALessonTest(unittest.TestCase):
    """A constant row and a loud half must not pass for a learned scene."""

    def setUp(self) -> None:
        self.scene = build_scene()

    def test_one_row_and_two_halves_own_the_plain_target(self) -> None:
        cond = self.scene["cond"]
        energy = cond.pow(2).mean(dim=-1).mean(dim=0)
        share = float(energy[0] / energy.sum())
        self.assertGreaterEqual(
            share,
            0.3,
            msg="the anchor row was supposed to hold a third of the plain loss",
        )
        loud = cond[..., : WIDTH // 2].pow(2).mean()
        quiet = cond[..., WIDTH // 2 :].pow(2).mean()
        self.assertGreater(float(loud / quiet), 2.0, msg="the two halves differ by 1.5x")
        padding = cond[:, TOKENS - PAD :]
        self.assertTrue(
            bool((padding[0:1] == padding).all()),
            msg="the padding rows are one shared answer, not six scenes",
        )
        # and only the empty-condition difference can see which rows moved
        delta_energy = (cond - self.scene["empty"]).pow(2).mean()
        self.assertLess(
            float(delta_energy / cond.pow(2).mean()),
            0.5,
            msg="most of the raw target is the constant, not the scene",
        )

    def test_a_constant_answer_clears_the_raw_bar_and_fails_the_delta_bar(self) -> None:
        cond = self.scene["cond"]
        constant = cond.mean(dim=0, keepdim=True).expand_as(cond)
        constant_pool = (
            self.scene["pooled"].mean(dim=0, keepdim=True).expand_as(self.scene["pooled"])
        )
        row = measure(constant, constant_pool, self.scene)
        self.assertGreaterEqual(
            float(row["cos_cond"]),
            DELTA_BAR,
            msg="the average vector is supposed to look like a passing score",
        )
        self.assertGreaterEqual(float(row["cos_pooled"]), DELTA_BAR)
        self.assertLessEqual(float(row["delta_cos_cond"]), 0.1)
        self.assertLessEqual(float(row["delta_cos_pooled"]), 0.1)

        gate = delta_gate_verdict(row["delta_cos_cond"], SAMPLES_SEEN)
        self.assertIs(bool(gate["passed"]), False)
        self.assertIn("delta", str(gate["reason"]))

        blend, verdict = blend_for_turn(
            5,
            eval_cos=row["cos_cond"],
            eval_cos_pooled=row["cos_pooled"],
            mode=MODE_DIRECT,
            delta_cos_cond=row["delta_cos_cond"],
            distinct_prompts=SAMPLES_SEEN,
        )
        self.assertEqual(1.0, float(blend), msg="a bias-only bridge keeps its teacher")
        self.assertIs(bool(verdict["delta_gate"]["passed"]), False)
        self.assertGreaterEqual(
            float(
                teacher_blend_for(
                    row["cos_cond"], MODE_EVOLVE, delta_cos=row["delta_cos_cond"]
                )
            ),
            0.99,
        )

    def test_a_walk_on_the_difference_clears_every_row_and_every_block(self) -> None:
        row = walk(self.scene, steps=400)
        self.assertGreaterEqual(float(row["delta_cos_cond"]), 0.9)
        self.assertGreaterEqual(float(row["delta_cos_pooled"]), 0.9)
        self.assertLess(float(row["delta_rel_mse_cond"]), 0.05)
        per_position = row["per_position"]
        for index in range(SEMANTIC.start, SEMANTIC.stop):
            self.assertGreaterEqual(
                float(per_position[index]),
                DELTA_BAR,
                msg=f"row {index} carries a word and was never learned",
            )
        for index, score in enumerate(row["per_block"]):
            self.assertGreaterEqual(
                score,
                DELTA_BAR,
                msg=f"feature block {index} was left to the loud half",
            )
        self.assertLess(
            max(row["apart"]),
            0.9,
            msg="two prompts must not answer with the same picture",
        )
        gate = delta_gate_verdict(row["delta_cos_cond"], SAMPLES_SEEN)
        self.assertIs(bool(gate["passed"]), True, msg=str(gate))
        blend, verdict = blend_for_turn(
            5,
            eval_cos=row["cos_cond"],
            eval_cos_pooled=row["cos_pooled"],
            mode=MODE_DIRECT,
            delta_cos_cond=row["delta_cos_cond"],
            distinct_prompts=SAMPLES_SEEN,
        )
        self.assertEqual(0.0, float(blend))
        self.assertIs(bool(verdict["delta_gate"]["passed"]), True)

    def test_the_balance_term_teaches_the_quiet_block_first(self) -> None:
        """With the same steps, the quiet half is further along when priced."""
        for seed in (7, 21):
            priced = walk(self.scene, steps=80, balance_weight=1.0, seed=seed)
            plain = walk(self.scene, steps=80, balance_weight=0.0, seed=seed)
            self.assertGreaterEqual(
                min(priced["per_block"]) - min(plain["per_block"]),
                0.03,
                msg=f"seed {seed}: pricing the quiet block bought nothing",
            )

    def test_two_prompts_never_buys_a_clip_free_draw(self) -> None:
        gate = delta_gate_verdict(0.95, 2)
        self.assertIs(bool(gate["passed"]), False)
        self.assertIn("prompts", str(gate["reason"]))
        blend, verdict = blend_for_turn(
            5,
            eval_cos=0.99,
            eval_cos_pooled=0.99,
            mode=MODE_DIRECT,
            delta_cos_cond=0.95,
            distinct_prompts=2,
        )
        self.assertGreater(float(blend), 0.0)
        self.assertIs(bool(verdict["delta_gate"]["passed"]), False)
        # both bars clear, and only then may the teacher go
        self.assertIs(bool(delta_gate_verdict(0.95, 4)["passed"]), True)
        # a state that measured nothing keeps the decision it always made
        quiet = delta_gate_verdict(None, None)
        self.assertIs(bool(quiet["passed"]), True)
        self.assertIsNone(quiet["delta_cos_cond"])


# ----------------------------------------------------------- the turn, on CPU
#: a chapter brief long enough to cut several phrases out of, and the words in it
#: that must never reach a published line
CHAPTER = (
    "An orange orchard at dusk. A walrus waits by a wooden bridge. "
    "The kettle is already cold. Salt wind crosses the deck"
)
PRIVATE = ("orchard", "walrus", "kettle", "grainy")


class FixedTextTower:
    """A text tower that reads bytes and never the tap it was handed.

    Two encodes of the same bytes answer with the same rows -- that is what makes
    an empty-condition baseline worth caching, and exactly what the synthetic
    stand-in cannot do (it reads the hidden state, so its answer for ``""`` is
    one more scene code).  Every answer carries the same loud constant row, so a
    bridge that fits only the constant still measures a healthy raw cosine.
    """

    def __init__(
        self,
        *,
        n_prompt_tokens: int = 77,
        prompt_dim: int = PROMPT_DIM,
        pooled_dim: int = 1280,
    ) -> None:
        self.n_prompt_tokens = int(n_prompt_tokens)
        self.prompt_dim = int(prompt_dim)
        self.pooled_dim = int(pooled_dim)
        self.backend = "clip_l"
        self.loaded = True
        self.tensors_read = 0
        self.encode_calls = 0
        self.n_clip_tensors = 587
        self.seen: List[str] = []
        gen = torch.Generator().manual_seed(23)
        constant = torch.randn(self.n_prompt_tokens, self.prompt_dim, generator=gen) * 0.4
        constant[0] = constant[0] * 6.0
        self.constant = constant
        self.constant_pool = torch.randn(self.pooled_dim, generator=gen) * 4.0

    def _answer(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        if not text:
            return self.constant.unsqueeze(0), self.constant_pool.unsqueeze(0)
        gen = torch.Generator().manual_seed(zlib.crc32(text.encode("utf-8")))
        scene = torch.randn(self.n_prompt_tokens, self.prompt_dim, generator=gen)
        scene_pool = torch.randn(self.pooled_dim, generator=gen)
        return (
            (self.constant + scene).unsqueeze(0),
            (self.constant_pool + scene_pool).unsqueeze(0),
        )

    def encode(self, text: str, hidden: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        self.encode_calls += 1
        key = str(text)
        if key not in self.seen:
            self.seen.append(key)
            self.tensors_read += 1
        return self._answer(key)

    def close(self) -> None:
        self.loaded = False


class TowerShelf:
    """Counts how often a turn opens an encoder, and hands out one tower each time."""

    def __init__(self) -> None:
        self.opened = 0
        self.towers: List[FixedTextTower] = []

    def factory(self) -> FixedTextTower:
        self.opened += 1
        tower = FixedTextTower()
        self.towers.append(tower)
        return tower

    def answers_for(self, text: str) -> tuple[torch.Tensor, torch.Tensor]:
        """What the towers in this shelf say about ``text``, whichever was open."""
        for tower in self.towers:
            if text in tower.seen:
                return tower._answer(text)
        return FixedTextTower()._answer(text)


def no_teacher() -> Any:
    """A factory a blind draw is not allowed to call."""
    raise AssertionError("a blind draw promised never to open the teacher")


class TheEncodersOwnNothingTest(JitSessionTestCase):
    """``T_empty`` is asked once while a teacher is up, then it answers blind."""

    def teacher_turn(
        self, where: Path, shelf: TowerShelf, **config_kw: Any
    ) -> Dict[str, Any]:
        session = JitSynthesisSession(
            session_config(where, **config_kw),
            teacher_factory=shelf.factory,
            unet_loader=tiny_unet_loader,
        )
        session.start_pre_evolve(tap(16), CHAPTER, threaded=False)
        return session.finish_evolve(tap(1, seed=9), CHAPTER, "grainy")

    def test_the_turn_that_opens_a_teacher_caches_what_nothing_means(self) -> None:
        tmp = self.state_dir()
        shelf = TowerShelf()
        finished = self.teacher_turn(tmp, shelf)

        self.assertEqual(1, shelf.opened, "the baseline costs no second load")
        cached = tmp / EMPTY_BASELINE_FILENAME
        self.assertTrue(cached.is_file(), "the answer has to outlive the turn")

        baseline = finished["empty_baseline"]
        self.assertIs(bool(baseline["present"]), True)
        self.assertEqual("teacher", str(baseline["source"]))
        self.assertIs(bool(baseline["probe"]["stable"]), True)
        self.assertGreaterEqual(float(baseline["probe"]["agreement"]), 0.999)

        from safetensors.torch import load_file

        payload = load_file(str(cached))
        self.assertEqual(
            tuple(payload["cond"].shape), (1, 77, PROMPT_DIM)
        )
        self.assertEqual(tuple(payload["pooled"].shape), (1, 1280))
        expected = shelf.answers_for("")
        self.assertTrue(
            torch.allclose(payload["cond"], expected[0], atol=1e-6),
            msg="the cache must hold the encoder's own rows, not a resampled guess",
        )
        # the difference was scored while the teacher was still up
        self.assertIsNotNone(finished["eval_delta_cos"])
        self.assertIsNotNone(finished["eval_delta_cos_pooled"])
        self.assertIsNotNone(finished["eval_delta_rel_mse_cond"])
        self.assertGreaterEqual(int(finished["distinct_teacher_prompts"]), 1)

    def test_a_teacher_that_reads_the_tap_has_no_baseline_to_leave_behind(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(session_config(tmp), unet_loader=tiny_unet_loader)
        session.start_pre_evolve(tap(16), CHAPTER, threaded=False)
        finished = session.finish_evolve(tap(1, seed=9), CHAPTER, "grainy")

        self.assertIs(bool(finished["empty_baseline"]["present"]), False)
        self.assertIs(bool(finished["empty_baseline"]["probe"]["stable"]), False)
        self.assertFalse((tmp / EMPTY_BASELINE_FILENAME).exists())
        self.assertEqual(
            [R_STATE_FILENAME, REPLAY_STATE_FILENAME],
            listed(tmp),
            "a synthetic teacher still leaves exactly the two files it always left",
        )

    def test_a_blind_draw_keeps_its_zero_until_the_row_is_asked_for(self) -> None:
        tmp = self.state_dir()
        shelf = TowerShelf()
        self.teacher_turn(tmp, shelf)

        second = JitSynthesisSession(
            session_config(tmp), teacher_factory=no_teacher, unet_loader=tiny_unet_loader
        )
        pre = second.start_pre_evolve(
            tap(16), CHAPTER, threaded=False, force_mode="direct_clip_free"
        )
        self.assertEqual(MODE_DIRECT, str(pre["mode"]))
        self.assertFalse(bool(pre["clip_loaded"]))
        self.assertIs(bool(pre["clip_skipped"]), True)

        landed = second.finish_evolve(tap(1, seed=9), CHAPTER, "grainy")
        self.assertEqual("finished", str(landed["state"]))
        self.assertEqual(0.0, float(landed["teacher_blend"]))

        drawn = second.render(out_png=str(tmp / "blind.png"))
        self.assertEqual(PNG_MAGIC, (tmp / "blind.png").read_bytes()[:8])
        # the cached row is a measuring stick, not a negative: a blind draw pushes
        # against the same nothing every picture was ever graded against
        self.assertEqual("zeros", str(drawn["render"]["uncond_source"]))
        self.assertEqual("zeros", str(drawn["uncond_source"]))

        from safetensors.torch import load_file

        payload = load_file(str(tmp / EMPTY_BASELINE_FILENAME))
        zeros_cond = torch.zeros(1, 77, PROMPT_DIM)
        zeros_pool = torch.zeros(1, 1280)
        uncond_cond, uncond_pool = second._uncond_branch(zeros_cond, zeros_pool)
        self.assertTrue(
            torch.equal(uncond_cond, zeros_cond),
            msg="the unconditional branch is the plain zero unless opted in",
        )
        self.assertTrue(torch.equal(uncond_pool, zeros_pool))

        # and the row is still there to be asked for by name
        opted = JitSynthesisSession(
            session_config(tmp, uncond_empty_baseline=True),
            teacher_factory=no_teacher,
            unet_loader=tiny_unet_loader,
        )
        asked = opted.start_pre_evolve(
            tap(16), CHAPTER, threaded=False, force_mode="direct_clip_free"
        )
        self.assertEqual(MODE_DIRECT, str(asked["mode"]))
        opted_landed = opted.finish_evolve(tap(1, seed=9), CHAPTER, "grainy")
        self.assertEqual("finished", str(opted_landed["state"]))
        self.assertEqual(0.0, float(opted_landed["teacher_blend"]))
        opted_draw = opted.render(out_png=str(tmp / "opted.png"))
        self.assertEqual("empty_baseline", str(opted_draw["render"]["uncond_source"]))
        uncond_cond, uncond_pool = opted._uncond_branch(zeros_cond, zeros_pool)
        self.assertTrue(
            torch.allclose(uncond_cond, payload["cond"], atol=1e-6),
            msg="the unconditional branch is the encoder's own empty row",
        )
        self.assertTrue(torch.allclose(uncond_pool, payload["pooled"], atol=1e-6))
        self.assertNotEqual(0.0, float(uncond_cond.abs().sum()))
        self.assertFalse(bool(torch.equal(uncond_cond, zeros_cond)))


class TheFirstWindowIsNeverOneSentenceTest(JitSessionTestCase):
    """The one teacher window is fed the whole brief, at no extra load."""

    def test_a_brief_seeds_many_questions_and_still_opens_the_teacher_once(
        self,
    ) -> None:
        tmp = self.state_dir()
        shelf = TowerShelf()
        session = JitSynthesisSession(
            session_config(tmp), teacher_factory=shelf.factory, unet_loader=tiny_unet_loader
        )
        pre = session.start_pre_evolve(tap(16), CHAPTER, threaded=False)

        self.assertEqual("bootstrap", str(pre["mode"]))
        self.assertEqual(1, shelf.opened, "variety is bought inside the one window")
        seeded = int(pre["seed_pairs"])
        self.assertGreaterEqual(seeded, 6, "a four-sentence brief seeds one question?")
        self.assertLessEqual(seeded, 1 + DEFAULT_BOOTSTRAP_SEED_MAX)
        self.assertIs(bool(pre["empty_baseline"]["present"]), True)

        asked = sorted(set(shelf.towers[0].seen))
        self.assertGreaterEqual(len(asked), 6, "one encode per extra row, no more")
        self.assertIn(CHAPTER, asked, "the brief itself is still the first row")
        for row in asked:
            if row == CHAPTER:
                continue
            self.assertLessEqual(
                len(row.split()),
                8,
                msg=f"a seed row is a phrase, not a paragraph: {row!r}",
            )
        self.assertIn("", asked, "the empty-condition probe is the one free row")
        self.assertEqual(
            len(asked),
            int(pre["seed_pairs"]) + 1,
            "the teacher was asked about each row exactly once, plus the empty probe",
        )

    def test_a_small_cap_honours_the_prompts_the_caller_named(self) -> None:
        tmp = self.state_dir()
        shelf = TowerShelf()
        session = JitSynthesisSession(
            session_config(tmp, bootstrap_seed_max=1),
            teacher_factory=shelf.factory,
            unet_loader=tiny_unet_loader,
        )
        pre = session.start_pre_evolve(
            tap(16),
            CHAPTER,
            bootstrap_prompts=["a bell tower above the fog"],
            threaded=False,
        )
        self.assertEqual(2, int(pre["seed_pairs"]), "one named row, one pair")

    def test_a_teacher_with_no_baseline_keeps_exactly_the_pairs_it_always_kept(
        self,
    ) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(session_config(tmp), unet_loader=tiny_unet_loader)
        pre = session.start_pre_evolve(
            tap(16),
            CHAPTER,
            bootstrap_prompts=["a bell tower above the fog", "steam under a bridge"],
            threaded=False,
        )
        self.assertEqual(3, int(pre["seed_pairs"]), "the old one-pair contract stands")
        self.assertIs(bool(pre["empty_baseline"]["present"]), False)


class TheTrailScoresTheDifferenceTest(JitSessionTestCase):
    """``eval_trace.jsonl`` carries the delta, and nothing a reader can name."""

    def test_the_trail_scores_the_delta_and_holds_no_path_no_prompt(self) -> None:
        tmp = self.state_dir()
        shelf = TowerShelf()
        session = JitSynthesisSession(
            session_config(tmp), teacher_factory=shelf.factory, unet_loader=tiny_unet_loader
        )
        session.start_pre_evolve(tap(16), CHAPTER, threaded=False)
        session.finish_evolve(tap(1, seed=9), CHAPTER, "grainy")

        trail = tmp / T.TRACE_FILE_NAME
        rows = T.events_from_file(trail)
        self.assertGreater(len(rows), 0, "the turn left no paper trail")
        scored = [
            row
            for row in rows
            if "delta_cos_cond" in row and row["delta_cos_cond"] is not None
        ]
        self.assertGreater(len(scored), 0, "the delta was never put on the trail")
        for row in scored:
            for key in ("delta_cos_cond", "delta_cos_pooled"):
                value = float(row[key])
                self.assertGreaterEqual(value, -1.0)
                self.assertLessEqual(value, 1.0)
            self.assertGreaterEqual(float(row["delta_rel_mse_cond"]), 0.0)
        last = scored[-1]
        self.assertIsNotNone(last.get("delta_cos_pooled"))

        text = trail.read_text("utf-8")
        self.assertTrue(text.isascii(), "a published trail is ASCII")
        self.assertNotIn("/", text, "a location never belongs in the trail")
        self.assertNotIn(str(tmp), text)
        for word in PRIVATE:
            self.assertNotIn(word, text, "a prompt is not telemetry")


if __name__ == "__main__":
    unittest.main()
