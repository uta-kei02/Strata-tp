"""Think-parallel self-evolution and the CLIP-free draw, end to end on CPU.

A turn is split in two on purpose: stage A-1 distills *while the vessel is
still talking*, stage A-2 lands the settled scene and frees CLIP before the
UNet ever touches the card, and stage B draws from the RW slots alone.  The
tests below hold each of those promises with a tiny synthetic teacher and a
hand-built UNet, so nothing here needs a GPU or a download.

Covered:

* ``start_pre_evolve`` returns at once and keeps taking accepted steps while a
  think is in flight, then ``finish_evolve`` lands A-2, drops the teacher and
  persists exactly two files; ``render`` writes a real PNG with no teacher open;
* a think that ends early trims stage A-1 instead of killing it;
* a scene the replay buffer already knows never opens the teacher at all --
  zero factory calls, ``teacher_blend`` exactly ``0.0``;
* ``abort`` releases the teacher, writes nothing back, and closes the turn;
* ``JitGuard`` refuses a step whose gradients went non-finite and restores
  weights *and* Adam moments;
* the decay blend band: fully CLIP-free above ``blend_high``, full teacher
  below ``blend_low``, linear in between;
* against a real ``.safetensors`` checkpoint (diffusers only) the default
  loaders carry A -> B with a VAE decode.
"""

from __future__ import annotations

import importlib.util
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch

from xmoe_rw.cold_clone_rw import R_STATE_FILENAME, ColdExpertCloneBank
from xmoe_rw.jit_replay import REPLAY_STATE_FILENAME
from xmoe_rw.interface_lora import SDXL_COND_BRIDGE
from xmoe_rw.jit_synthesis import (
    COND_BRIDGE_PERCEIVER,
    JitGuard,
    JitSynthesisConfig,
    JitSynthesisError,
    JitSynthesisSession,
    SyntheticCondTeacher,
    clip_distill_loss,
    teacher_blend_for,
)
from xmoe_rw.loaders import sdxl_runtime as R

HAVE_DIFFUSERS = importlib.util.find_spec("diffusers") is not None

DIM = 32
PROMPT_DIM = 24
SLOTS = ((0, 0), (1, 3))
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

#: ``eval_trace.jsonl`` is append-only observability: no later turn reads it
#: back, so it stays out of the lists below that say what a turn persisted
PAPER_TRAIL = "eval_trace.jsonl"


def listed(where: Path) -> List[str]:
    """Names a turn left behind in its state dir, minus its paper trail."""
    return sorted(
        path.name for path in where.glob("*") if path.name != PAPER_TRAIL
    )

#: every metric the caller (``out/Strata``) reads back must be present
REQUIRED_REPORT_KEYS = (
    "mode",
    "state",
    "clip_loaded",
    "clip_skipped",
    "clip_tensors_read",
    "teacher_backend",
    "teacher_open",
    "teacher_blend",
    "eval_cos",
    "eval_cos_pooled",
    "rw_version",
    "cold_slots_used",
    "cold_slot_keys",
    "primary_slot",
    "stage_a1_steps",
    "stage_a1_sec",
    "stage_a2_steps",
    "stage_a2_sec",
    "stage_b_sec",
    "phase_a_sec",
    "phase_b_sec",
    "think_window_sec",
    "overlapped_with_think",
    "sequence",
    "decision",
    "replay",
    "router",
    "guard_stage_a1",
    "guard_stage_a2",
    "loss_first",
    "loss_last",
    "loss_drop_pct",
    "n_loss_rows",
    "stage_a1_error",
    "png",
    "render",
    "prompt",
    "negative_prompt",
    "phase_a_budget_gib",
    "phase_b_budget_gib",
    "cuda_mem",
    "core_dtype",
    "core_dtype_selection",
    "persisted",
    "bank_file",
    "checkpoint",
    "notes",
)


def tiny_unet_loader(checkpoint: str, *, device: str, dtype: Any) -> SimpleNamespace:
    """A hand-built UNet in the ldm layout, so stage B needs no download."""
    spec = R.tiny_unet_spec(channels=(8, 16), context_dim=PROMPT_DIM, emb_dim=0)
    model = R.build_unet_from_spec(spec, heads=2).to(device, dtype)
    return SimpleNamespace(model=model, spec=spec, n_tensors=0, weight_bytes=0)


def make_tiny_bank(**kw: Any) -> ColdExpertCloneBank:
    geo: Dict[str, Any] = {
        "anchor_dim": DIM,
        "rank": 2,
        "prompt_dim": PROMPT_DIM,
        "n_prompt_tokens": 77,
        "pooled_dim": 1280,
        "n_latents": 4,
        "latent_dim": 16,
        "heads": 2,
        "seed": 11,
    }
    geo.update(kw)
    return ColdExpertCloneBank(SLOTS, **geo)


def config(state_dir: Path, **kw: Any) -> JitSynthesisConfig:
    """Laptop-sized geometry; the SDXL contract (77 tokens / 1280 pooled) stands."""
    base: Dict[str, Any] = {
        "device": "cpu",
        "dtype": "auto",
        "anchor_dim": DIM,
        "rank": 2,
        "prompt_dim": PROMPT_DIM,
        "n_prompt_tokens": 77,
        "pooled_dim": 1280,
        "n_latents": 4,
        "latent_dim": 16,
        "heads": 2,
        "seed": 7,
        "cold_experts": SLOTS,
        "teacher": "synthetic",
        "bootstrap_steps": 40,
        "evolve_steps": 4,
        "finish_steps": 3,
        "lr": 3.0e-2,
        "width": 64,
        "height": 64,
        "steps": 3,
        "decode_vae": False,
        "rw_state_dir": str(state_dir),
        "checkpoint": "",
    }
    base.update(kw)
    return JitSynthesisConfig(**base)


def tap(rows: int, *, seed: int = 5, dim: int = DIM) -> torch.Tensor:
    gen = torch.Generator().manual_seed(int(seed))
    return torch.randn(int(rows), int(dim), generator=gen)


class JitSessionTestCase(unittest.TestCase):
    """Shared temp-dir plumbing: one RW state dir per test, always cleaned."""

    def state_dir(self) -> Path:
        root = Path(tempfile.mkdtemp(prefix="xmoe-jit-session-"))
        self.addCleanup(shutil.rmtree, root, True)
        return root

    def wait_until(self, predicate: Any, *, what: str, timeout: float = 40.0) -> None:
        stop = time.time() + float(timeout)
        while time.time() < stop:
            if predicate():
                return
            time.sleep(0.02)
        self.fail(f"timed out waiting for {what}")


class StageFlowTest(JitSessionTestCase):
    def test_pre_evolve_runs_while_the_vessel_is_thinking(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(config(tmp), unet_loader=tiny_unet_loader)
        row = session.start_pre_evolve(
            tap(16),
            "a red fox at dusk",
            bootstrap_prompts=["snow on a tin roof", "a lighthouse in the rain"],
        )
        self.assertEqual([], [key for key in REQUIRED_REPORT_KEYS if key not in row])
        self.assertEqual("bootstrap", row["mode"])
        self.assertEqual("pre_running", row["state"])
        self.assertTrue(bool(row["clip_loaded"]))
        self.assertFalse(bool(row["clip_skipped"]))
        self.assertEqual(["L0/E0", "L1/E3"], list(row["cold_slot_keys"]))
        self.assertTrue(session.pre_running(), "stage A-1 must run off the calling thread")

        self.wait_until(
            lambda: int(session.report()["stage_a1_steps"]) >= 2,
            what="stage A-1 to accept steps during the think",
        )
        self.assertTrue(session.pre_running())

        row = session.finish_evolve(tap(8, seed=9), "a red fox at dusk")
        self.assertEqual("finished", row["state"])
        self.assertGreaterEqual(int(row["stage_a1_steps"]), 1)
        # Stage A-2 stops the moment the conditioning clears the bar, and a bridge
        # that answers from a closed form can clear it before step zero: the
        # promise it keeps is the cosine measured below, never a step count.
        self.assertLessEqual(int(row["stage_a2_steps"]), 3)
        self.assertEqual("", row["stage_a1_error"], msg=str(row["notes"]))
        self.assertFalse(session.pre_running())

        first = row["loss_first"]
        self.assertIsNotNone(first)
        assert first is not None
        # The ridge is solved before step zero, so the first accepted row of a
        # primed stage already sits on the floor of the CLIP objective: this
        # turn opens at 0.000136 where the same scenario opened at 2.915 while
        # the bridge still had to climb out of silence.  Nothing under a floor
        # can fall further, and every later step is graded on a rotating router
        # term over a different scene, so a primed stage keeps one progress
        # promise -- the conditioning it hands stage B, measured on the same bar
        # that let stage A-2 stop at zero steps.  The descent promise lives on
        # in the bridge that cannot prime, in the test just below.
        self.assertTrue(
            any(str(note).startswith("closed form primed") for note in row["notes"]),
            msg=str(row["notes"]),
        )
        self.assertLess(float(first), 0.05)
        self.assertGreaterEqual(
            float(row["eval_cos"]), float(session.config.stage_a2_target_cos)
        )
        self.assertEqual(0, int(row["guard_stage_a1"]["refused_non_finite_grads"]))
        self.assertEqual(
            int(row["stage_a1_steps"]), int(row["guard_stage_a1"]["accepted"])
        )

        # A-2 measured the distill and handed the card back.
        self.assertIsNotNone(row["eval_cos"])
        self.assertTrue(0.0 <= float(row["teacher_blend"]) <= 1.0)
        self.assertFalse(bool(row["teacher_open"]))
        self.assertGreater(float(row["think_window_sec"]), 0.0)
        self.assertTrue(bool(row["overlapped_with_think"]))

        written = row["persisted"]
        self.assertTrue(bool(written["written"]))
        self.assertEqual(R_STATE_FILENAME, written["bank"])
        self.assertEqual(REPLAY_STATE_FILENAME, written["replay"])
        self.assertEqual(
            sorted([R_STATE_FILENAME, REPLAY_STATE_FILENAME]),
            listed(tmp),
        )

    def test_a_bridge_that_cannot_prime_pays_for_its_descent(self) -> None:
        """The loss-curve promise survives on the bridge that has no closed form.

        ``cond_bridge_backend="perceiver"`` asks for the cross-attention answer,
        which cannot solve a ridge and so never primes: its stage A-1 must still
        walk downhill one accepted step at a time, exactly as it did before the
        closed form existed.
        """
        tmp = self.state_dir()
        session = JitSynthesisSession(
            config(tmp, cond_bridge_backend=COND_BRIDGE_PERCEIVER),
            unet_loader=tiny_unet_loader,
        )
        session.start_pre_evolve(
            tap(16),
            "a red fox at dusk",
            bootstrap_prompts=["snow on a tin roof", "a lighthouse in the rain"],
        )
        self.wait_until(
            lambda: int(session.report()["stage_a1_steps"]) >= 2,
            what="stage A-1 to accept steps on an unprimed bridge",
        )
        row = session.finish_evolve(tap(8, seed=9), "a red fox at dusk")
        self.assertEqual("finished", row["state"])
        self.assertEqual(SDXL_COND_BRIDGE, row["cond_bridge"]["backend"])
        self.assertFalse(
            any(str(note).startswith("closed form primed") for note in row["notes"]),
            msg=str(row["notes"]),
        )
        first, last = row["loss_first"], row["loss_last"]
        self.assertIsNotNone(first)
        assert first is not None and last is not None
        self.assertLess(float(last), float(first))
        self.assertGreater(float(row["loss_drop_pct"]), 0.0)
        self.assertEqual(
            int(row["stage_a1_steps"]), int(row["guard_stage_a1"]["accepted"])
        )

    def test_render_is_clip_free_and_writes_a_real_png(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(
            config(tmp, bootstrap_steps=3), unet_loader=tiny_unet_loader
        )
        session.start_pre_evolve(tap(16), "a red fox at dusk", threaded=False)
        session.finish_evolve(tap(6, seed=9), "a red fox at dusk")
        row = session.render(out_png=str(tmp / "scene.png"))
        self.assertEqual("rendered", row["state"])
        self.assertTrue(bool(row["png"]["ok"]), msg=str(row["png"]))
        target = tmp / "scene.png"
        self.assertTrue(target.is_file())
        self.assertEqual(PNG_MAGIC, target.read_bytes()[: len(PNG_MAGIC)])
        self.assertFalse(bool(row["teacher_open"]))
        self.assertEqual(0, int(row["render"]["clip_tensors_read_in_stage_b"]))
        self.assertEqual(0, int(row["clip_tensors_read"]))
        render = row["render"]
        self.assertEqual([64, 64], render["draw_size"])
        self.assertEqual(3, int(render["steps"]))
        self.assertFalse(bool(render["decode_vae"]))
        self.assertGreater(float(row["stage_b_sec"]), 0.0)
        # re-drawing a finished turn is legal: the RW conditioning stands alone
        again = session.render(out_png=str(tmp / "again.png"), seed=99)
        self.assertTrue(bool(again["png"]["ok"]), msg=str(again["png"]))
        self.assertEqual(99, int(again["render"]["seed"]))

    def test_a_short_think_trims_stage_a1_instead_of_killing_it(self) -> None:
        tmp = self.state_dir()
        budget = 400
        session = JitSynthesisSession(
            config(tmp, bootstrap_steps=budget), unet_loader=tiny_unet_loader
        )
        session.start_pre_evolve(tap(16), "a red fox at dusk")
        self.assertTrue(session.pre_running())
        session.notify_think_done(tap(6, seed=9))
        self.wait_until(
            lambda: not session.pre_running(), what="stage A-1 to stop at a step boundary"
        )
        row = session.finish_evolve(tap(6, seed=9), "a red fox at dusk")
        self.assertEqual("finished", row["state"])
        self.assertGreaterEqual(int(row["stage_a1_steps"]), 1)
        self.assertLess(int(row["stage_a1_steps"]), budget)
        self.assertEqual(
            int(row["stage_a1_steps"]), int(row["guard_stage_a1"]["accepted"])
        )
        self.assertTrue(any("cut short" in note for note in row["notes"]), msg=str(row["notes"]))

    def test_a_known_scene_never_opens_the_teacher(self) -> None:
        tmp = self.state_dir()
        calls: List[int] = []

        def factory() -> SyntheticCondTeacher:
            calls.append(1)
            return SyntheticCondTeacher(
                anchor_dim=DIM,
                n_prompt_tokens=77,
                prompt_dim=PROMPT_DIM,
                pooled_dim=1280,
                latent_dim=16,
                seed=17,
            )

        # A chapter may only drop CLIP over a clone that was actually taught.
        # The 07:52 box forced the shortcut onto a blank bank, drew two chapters
        # from one fixed vector and wrote the blanks back over the learned file,
        # so a "known scene" here is now a scene this state dir has paid for.
        taught = JitSynthesisSession(
            config(tmp), teacher_factory=factory, unet_loader=tiny_unet_loader
        )
        taught.start_pre_evolve(tap(16), "a red fox at dusk", threaded=False)
        taught.finish_evolve(tap(6, seed=9), "a red fox at dusk")
        taught_calls = len(calls)
        self.assertGreater(taught_calls, 0, msg="the teacher never opened to teach")

        session = JitSynthesisSession(
            config(tmp), teacher_factory=factory, unet_loader=tiny_unet_loader
        )
        row = session.start_pre_evolve(
            tap(16), "a red fox at dusk", force_mode="direct_clip_free"
        )
        self.assertEqual("direct_clip_free", row["mode"])
        self.assertTrue(bool(row["clip_skipped"]))
        self.assertFalse(bool(row["clip_loaded"]))
        self.assertEqual(0.0, float(row["teacher_blend"]))
        self.assertEqual(taught_calls, len(calls))
        self.assertEqual("pre_done", row["state"])

        row = session.finish_evolve(tap(6, seed=9), "a red fox at dusk")
        self.assertEqual("finished", row["state"])
        self.assertEqual(0, int(row["stage_a2_steps"]))
        self.assertEqual(0.0, float(row["teacher_blend"]))
        self.assertEqual(taught_calls, len(calls))

        row = session.render(out_png=str(tmp / "direct.png"))
        self.assertTrue(bool(row["png"]["ok"]), msg=str(row["png"]))
        self.assertEqual(taught_calls, len(calls))
        self.assertFalse(bool(row["teacher_open"]))
        self.assertEqual(0, int(row["render"]["clip_tensors_read_in_stage_b"]))
        self.assertEqual(0.0, float(row["render"]["teacher_blend"]))

    def test_abort_frees_the_teacher_and_writes_nothing_back(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(config(tmp), unet_loader=tiny_unet_loader)
        session.start_pre_evolve(tap(16), "a red fox at dusk")
        self.assertTrue(session.pre_running())
        row = session.abort(reason="the vessel answered in text")
        self.assertEqual("aborted", row["state"])
        self.assertIsNone(session.teacher)
        self.assertFalse(bool(row["teacher_open"]))
        self.assertFalse(bool(row["persisted"].get("written")))
        self.assertEqual([], listed(tmp))
        self.assertTrue(any("aborted" in note for note in row["notes"]))
        self.assertFalse(session.pre_running())
        self.assertFalse((tmp / "never.png").is_file())
        with self.assertRaises(JitSynthesisError):
            session.finish_evolve(tap(4, seed=3), "a red fox at dusk")
        with self.assertRaises(JitSynthesisError):
            session.render(out_png=str(tmp / "never.png"))
        # the card is free for the next turn: a fresh session starts clean
        other = JitSynthesisSession(config(tmp), unet_loader=tiny_unet_loader)
        self.assertEqual("bootstrap", other.start_pre_evolve(tap(16), "a new scene")["mode"])

    def test_a_session_pre_evolves_exactly_once(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(
            config(tmp, bootstrap_steps=2), unet_loader=tiny_unet_loader
        )
        session.start_pre_evolve(tap(16), "a red fox at dusk", threaded=False)
        with self.assertRaises(JitSynthesisError):
            session.start_pre_evolve(tap(16), "a second scene", threaded=False)
        with self.assertRaises(JitSynthesisError):
            session.render(out_png=str(tmp / "early.png"))
        session.finish_evolve(None, "a red fox at dusk")
        with self.assertRaises(JitSynthesisError):
            session.abort()

    def test_the_report_labels_the_tap_the_way_it_arrived(self) -> None:
        """The report keeps the vessel's own layout, not the batch it was padded to."""
        tmp = self.state_dir()
        base = tap(16)
        for hidden, layout, n_tokens in (
            (base, "sequence", 16),
            (base[:1], "row", 1),
            (base[0], "vector", 1),
            (base.unsqueeze(0), "batch", 16),
        ):
            session = JitSynthesisSession(
                config(tmp, bootstrap_steps=0), unet_loader=tiny_unet_loader
            )
            row = session.start_pre_evolve(hidden, "a red fox at dusk", threaded=False)
            shapes = row["sequence"]
            self.assertEqual(layout, shapes["layout"], msg=str(shapes))
            self.assertEqual(n_tokens, int(shapes["n_tokens"]), msg=str(shapes))
            self.assertEqual(DIM, int(shapes["dim"]), msg=str(shapes))
            self.assertEqual([int(v) for v in hidden.shape], list(shapes["input_shape"]))
            self.assertEqual("", row["stage_a1_error"], msg=str(row["notes"]))
        # A trimmed tap keeps its arrival layout; only the token count moves.
        trimmed = JitSynthesisSession(
            config(tmp, bootstrap_steps=0, max_pre_tap_tokens=8), unet_loader=tiny_unet_loader
        )
        row = trimmed.start_pre_evolve(base, "a red fox at dusk", threaded=False)
        self.assertEqual("sequence", row["sequence"]["layout"], msg=str(row["sequence"]))
        self.assertEqual(8, int(row["sequence"]["n_tokens"]), msg=str(row["sequence"]))
        self.assertEqual([16, DIM], list(row["sequence"]["input_shape"]))


class TeacherBlendTest(unittest.TestCase):
    def test_the_blend_band_is_exactly_the_contract(self) -> None:
        kw = {"blend_low": 0.75, "blend_high": 0.88}
        self.assertEqual(0.0, teacher_blend_for(0.90, "evolve", **kw))
        self.assertEqual(0.0, teacher_blend_for(0.88, "evolve", **kw))
        self.assertEqual(1.0, teacher_blend_for(0.70, "evolve", **kw))
        self.assertEqual(1.0, teacher_blend_for(0.75, "evolve", **kw))
        middle = teacher_blend_for(0.815, "evolve", **kw)
        self.assertGreater(middle, 0.0)
        self.assertLess(middle, 1.0)
        self.assertAlmostEqual(0.5, middle, places=6)
        self.assertEqual(1.0, teacher_blend_for(None, "evolve", **kw))
        self.assertEqual(1.0, teacher_blend_for(float("nan"), "evolve", **kw))
        self.assertEqual(1.0, teacher_blend_for(float("inf"), "evolve", **kw))
        # a known scene goes direct no matter what an older cosine said
        self.assertEqual(0.0, teacher_blend_for(0.10, "direct_clip_free", **kw))
        self.assertEqual(0.0, teacher_blend_for(None, "direct_clip_free", **kw))
        for value in (0.0, 0.5, 1.0, 1.2, -1.0, None):
            got = teacher_blend_for(value, "evolve", **kw)
            self.assertTrue(0.0 <= got <= 1.0, msg=f"{value} -> {got}")


class JitGuardRollbackTest(JitSessionTestCase):
    def setUp(self) -> None:
        self.teacher = SyntheticCondTeacher(
            anchor_dim=DIM,
            n_prompt_tokens=77,
            prompt_dim=PROMPT_DIM,
            pooled_dim=1280,
            latent_dim=16,
            seed=17,
        )
        self.h = tap(16)

    def _loss(self, bank: ColdExpertCloneBank) -> torch.Tensor:
        cond, pooled = self.teacher.encode("a red fox at dusk", self.h)
        out = bank.condition(0, self.h)
        return clip_distill_loss(out["prompt_embeds"], cond, out["pooled"], pooled)["loss"]

    def test_a_poisoned_step_restores_weights_and_adam_moments(self) -> None:
        bank = make_tiny_bank()
        params = bank.trainable_parameters([bank.slots[0].key])
        self.assertTrue(params)
        optimizer = torch.optim.Adam(params, lr=3.0e-2)
        guard = JitGuard(bank, optimizer, max_grad_norm=1.0)

        first = guard.step(self._loss(bank))
        self.assertEqual("", first["refused"], msg=str(first))
        self.assertEqual(1, guard.report()["accepted"])
        moments = optimizer.state_dict()["state"]
        self.assertTrue(moments, "Adam must own moments after a written step")
        self.assertTrue(
            all({"exp_avg", "exp_avg_sq"} <= set(row) for row in moments.values())
        )

        saved = guard.snapshot()
        params[0].register_hook(lambda grad: torch.full_like(grad, float("nan")))
        second = guard.step(self._loss(bank))
        self.assertEqual("non_finite_grads", second["refused"])
        self.assertEqual(1, int(second["n_non_finite_grad_params"]))
        report = guard.report()
        self.assertEqual(1, report["refused_non_finite_grads"])
        self.assertEqual(1, report["accepted"], "a poisoned step is not progress")

        now = bank.state_dict()
        self.assertEqual(sorted(saved["model"]), sorted(now))
        for name, value in now.items():
            self.assertTrue(torch.equal(value, saved["model"][name]), msg=name)

        after = optimizer.state_dict()["state"]
        before = saved["optimizer"]["state"]
        self.assertEqual(sorted(after), sorted(before))
        for index, row in before.items():
            for name, value in row.items():
                current = after[index][name]
                if isinstance(value, torch.Tensor):
                    self.assertTrue(torch.equal(current, value), msg=f"{index}.{name}")
                else:
                    self.assertEqual(value, current, msg=f"{index}.{name}")

    def test_a_non_finite_loss_is_refused_before_any_write(self) -> None:
        bank = make_tiny_bank()
        params = bank.trainable_parameters([bank.slots[0].key])
        optimizer = torch.optim.Adam(params, lr=3.0e-2)
        guard = JitGuard(bank, optimizer)
        saved = guard.snapshot()
        for bad in (float("nan"), float("inf")):
            row = guard.step(torch.tensor(bad))
            self.assertEqual("non_finite_loss", row["refused"])
            self.assertEqual(0, guard.report()["accepted"])
        for name, value in bank.state_dict().items():
            self.assertTrue(torch.equal(value, saved["model"][name]), msg=name)


@unittest.skipUnless(HAVE_DIFFUSERS, "the synthetic SDXL fixture needs diffusers")
class RealCheckpointTest(JitSessionTestCase):
    def test_default_loaders_carry_a_turn_with_a_vae_decode(self) -> None:
        tmp = self.state_dir()
        checkpoint = tmp / "sdxl.safetensors"
        R.write_synthetic_sdxl(
            checkpoint,
            channels=(8, 16),
            context_dim=PROMPT_DIM,
            dtype="F16",
            with_clip=True,
        )
        self.assertTrue(checkpoint.is_file())
        session = JitSynthesisSession(
            config(
                tmp,
                checkpoint=str(checkpoint),
                decode_vae=True,
                bootstrap_steps=3,
                evolve_steps=2,
                finish_steps=2,
                steps=2,
            )
        )
        row = session.start_pre_evolve(tap(16), "a red fox at dusk", threaded=False)
        self.assertEqual("bootstrap", row["mode"])
        session.finish_evolve(tap(6, seed=9), "a red fox at dusk")
        row = session.render(out_png=str(tmp / "real.png"))
        self.assertTrue(bool(row["png"]["ok"]), msg=str(row["png"]))
        self.assertEqual(PNG_MAGIC, (tmp / "real.png").read_bytes()[: len(PNG_MAGIC)])
        render = row["render"]
        self.assertTrue(bool(render["decode_vae"]))
        self.assertGreater(int(render["unet"]["n_tensors"]), 0)
        self.assertEqual(0, int(row["clip_tensors_read"]))
