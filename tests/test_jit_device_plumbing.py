"""One plane per turn: nothing may multiply across a device it did not choose.

The real 5070 failure this file exists for is one line of torch::

    RuntimeError: Expected all tensors to be on the same device, but got mat2
    is on cuda:0, different from other tensors on cpu
    (when checking argument in method wrapper_CUDA_mm)

raised inside ``bank.route(h_pre)`` at ``jit_synthesis.py:1858``.  A bank parked
on the card met a tap read straight off a ``.npy``, and every one of the seams
between them -- the router, the bridge, the remembered teacher rows, the sampler
-- was a binary op across two planes.  These tests hold the seams shut on a
laptop with no card at all, by moving the *module* instead of the machine: a
``float64`` tap against a ``float32`` bank is the same mismatch in miniature, and
a ``float16`` UNet behind a ``float32`` session is the same mismatch stage B
actually has to survive.

Covered:

* :func:`xmoe_rw.cold_clone_rw.on_plane` re-expresses a tap on a plane, keeps a
  matched tap as the *same object*, follows a ``meta`` placeholder, and stays
  inside the autograd graph;
* :func:`xmoe_rw.loaders.sdxl_runtime.module_plane` reads dtype from any
  parameter but device only from one that really has bytes, so a block-streamed
  UNet reports where its live blocks compute;
* the adapters, the bank (``route`` / ``condition`` / ``observe`` /
  ``initial_identity``) and ``router_distill_loss`` all answer in their own
  dtype for a wider tap -- and an untrained clone is still *exactly* identity
  for one, ``max_abs_delta == 0.0``;
* the losses unify the two sides themselves, and a bootstrap tap is drawn on the
  host before anything is moved;
* a rebuilt CLIP tower parked on ``meta`` still answers on ``meta``;
* one whole ``JitSynthesisSession`` turn fed ``float64`` taps of ``T = 1, 16,
  77, 128`` keeps every single bank argument on the bank plane, renders through
  a ``float16`` UNet whose five per-step inputs are all ``('cpu', fp16)``,
  remembers its replay rows as host ``float32``, and writes a real PNG;
* ``abort`` mid-think releases the teacher, writes nothing back, and refuses to
  abort or render a second time instead of raising twice.
"""

from __future__ import annotations

import shutil
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import torch
import torch.nn as nn

from xmoe_rw.clip_teacher import NativeClipTower
from xmoe_rw.cold_clone_rw import AnchorRwAdapter, ColdExpertCloneBank, RouterBiasAdapter
from xmoe_rw.cold_clone_rw import on_plane as tap_on_plane
from xmoe_rw.jit_replay import JitReplayBuffer
from xmoe_rw.jit_synthesis import (
    JitSynthesisError,
    JitSynthesisSession,
    align_pair,
    clip_distill_loss,
    router_distill_loss,
    synthetic_tap,
    think_distill_loss,
)
from xmoe_rw.loaders import sdxl_runtime as R
from test_jit_synthesis_session import (
    DIM,
    PNG_MAGIC,
    PROMPT_DIM,
    REQUIRED_REPORT_KEYS,
    JitSessionTestCase,
    config,
    make_tiny_bank,
    tap,
)

POOL_DIM = 1280
TOKEN_ROWS = (1, 16, 77, 128)


def plane_of(value: Any) -> Tuple[str, str]:
    """``("cpu", "torch.float32")`` for a tensor, ``None`` for anything else."""
    if not isinstance(value, torch.Tensor):
        return ("-", "-")
    return (str(value.device), str(value.dtype))


def fill_tower(tower: NativeClipTower, *, seed: int = 3) -> NativeClipTower:
    """Give a freshly built tower the tensors its forward actually reads.

    ``NativeClipTower`` is allocated with ``torch.empty(0)`` placeholders and
    filled by the checkpoint loader, so a bare tower has the right *class* and no
    right shapes: forwarding one raises ``IndexError``.  Filling it here is the
    loader's job done by hand, with a local generator so the numbers never move.
    """
    width = int(tower.width)
    generator = torch.Generator().manual_seed(int(seed))
    tower.token_embedding.data = torch.randn(tower.vocab_size, width, generator=generator)
    tower.position_embedding.data = torch.randn(tower.n_positions, width, generator=generator)
    tower.ln_final_weight.data = torch.ones(width)
    tower.ln_final_bias.data = torch.zeros(width)
    tower.text_projection.data = torch.randn(width, width, generator=generator)
    for layer in range(tower.n_layers):
        for name in ("block_attn_q", "block_attn_k", "block_attn_v", "block_attn_out"):
            getattr(tower, f"{name}_weight").data[layer] = (
                torch.randn(width, width, generator=generator) * 0.2
            )
        getattr(tower, "block_fc1_weight").data[layer] = (
            torch.randn(4 * width, width, generator=generator) * 0.2
        )
        getattr(tower, "block_fc2_weight").data[layer] = (
            torch.randn(width, 4 * width, generator=generator) * 0.2
        )
    return tower


def spy_on_bank(bank: ColdExpertCloneBank, seen: List[Dict[str, Any]]) -> None:
    """Record the plane of *every* tensor handed to the three tap-taking methods.

    ``nn.Module.__setattr__`` routes a plain function into the instance dict, so
    the wrapper shadows the class method without touching the parameters -- which
    is what lets the same spy survive ``bank.to(device, dtype)``.
    """
    for name in ("condition", "route", "observe"):
        original = getattr(bank, name)

        def wrapped(
            *args: Any,
            _name: str = name,
            _original: Callable[..., Any] = original,
            **kw: Any,
        ) -> Any:
            for position, value in enumerate(args):
                seen.append({"method": _name, "at": f"arg{position}", "plane": plane_of(value)})
            for key, value in kw.items():
                if key == "base" and isinstance(value, tuple):
                    for offset, item in enumerate(value):
                        seen.append(
                            {"method": _name, "at": f"base[{offset}]", "plane": plane_of(item)}
                        )
                else:
                    seen.append({"method": _name, "at": f"kw:{key}", "plane": plane_of(value)})
            return _original(*args, **kw)

        setattr(bank, name, wrapped)


def fp16_unet_loader(calls: List[Dict[str, str]]) -> Callable[..., SimpleNamespace]:
    """A stage B loader that parks the UNet in ``float16`` no matter what is asked.

    The session runs on ``float32`` here exactly as it does on a 5070 whose card
    dtype was resolved for the *teacher*, while the streamed UNet is ``float16``:
    stage B must therefore aim at ``module_plane(handle.model)``, and the recorder
    proves which plane each of the five per-step inputs actually arrived on.
    """

    class Recorder(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(
            self,
            sample: torch.Tensor,
            timestep: torch.Tensor,
            encoder_hidden_states: torch.Tensor,
            added_cond_kwargs: Any = None,
        ) -> torch.Tensor:
            calls.append(
                {
                    "sample": str(plane_of(sample)),
                    "timestep": str(plane_of(timestep)),
                    "context": str(plane_of(encoder_hidden_states)),
                    "text_embeds": str(plane_of((added_cond_kwargs or {}).get("text_embeds"))),
                    "time_ids": str(plane_of((added_cond_kwargs or {}).get("time_ids"))),
                }
            )
            return self.inner(sample, timestep, encoder_hidden_states, added_cond_kwargs)

    def loader(checkpoint: str, *, device: Any, dtype: Any) -> SimpleNamespace:
        spec = R.tiny_unet_spec(channels=(8, 16), context_dim=PROMPT_DIM, emb_dim=0)
        inner = R.build_unet_from_spec(spec, heads=2).to(device, torch.float16)
        return SimpleNamespace(
            model=Recorder(inner), spec=spec, n_tensors=0, weight_bytes=0
        )

    return loader


class TapPlaneTest(unittest.TestCase):
    def test_a_wider_tap_is_re_expressed_on_the_asked_plane(self) -> None:
        source = torch.arange(6, dtype=torch.float64).reshape(2, 3)
        moved = tap_on_plane(source, torch.zeros(2, 3, dtype=torch.float32))
        self.assertEqual(("cpu", "torch.float32"), plane_of(moved))
        self.assertTrue(torch.equal(moved, source.to(torch.float32)))

    def test_a_tap_already_on_the_plane_is_handed_straight_back(self) -> None:
        plane = torch.zeros(5, dtype=torch.float32)
        source = torch.ones(5, dtype=torch.float32)
        self.assertIs(source, tap_on_plane(source, plane), "a matched plane must not copy")

    def test_a_placeholder_plane_carries_the_tap_with_the_module(self) -> None:
        plane = torch.zeros(3, 3, device="meta", dtype=torch.float16)
        self.assertEqual(("meta", "torch.float16"), plane_of(tap_on_plane(torch.ones(3, 3), plane)))

    def test_following_a_plane_stays_inside_the_gradient(self) -> None:
        leaf = torch.ones(3, dtype=torch.float64, requires_grad=True)
        tap_on_plane(leaf, torch.zeros(3, dtype=torch.float16)).mul(2.0).sum().backward()
        self.assertIsNotNone(leaf.grad)
        assert leaf.grad is not None
        self.assertEqual("torch.float64", str(leaf.grad.dtype))
        self.assertTrue(torch.equal(leaf.grad, torch.full((3,), 2.0, dtype=torch.float64)))


class ModulePlaneTest(unittest.TestCase):
    def test_a_real_module_answers_with_its_own_storage(self) -> None:
        model = nn.Linear(4, 4).to(dtype=torch.float16)
        self.assertEqual(("cpu", "torch.float16"), tuple(str(v) for v in R.module_plane(model)))

    def test_a_full_placeholder_module_falls_back_to_the_callers_hint(self) -> None:
        model = nn.Linear(4, 4).to(dtype=torch.bfloat16).to("meta")
        plane = R.module_plane(model, device="cuda:0", dtype=torch.float64)
        self.assertEqual(
            ("cuda:0", "torch.bfloat16"),
            tuple(str(v) for v in plane),
            "the dtype survives a clean-drop, so only the device may come from the caller",
        )

    def test_a_module_without_any_parameter_answers_with_the_hints(self) -> None:
        plane = R.module_plane(nn.Sequential(nn.Flatten()), device="cuda:0", dtype=torch.bfloat16)
        self.assertEqual(("cuda:0", "torch.bfloat16"), tuple(str(v) for v in plane))

    def test_the_dtype_of_a_placeholder_and_the_device_of_a_real_block_both_count(self) -> None:
        dropped = nn.Linear(4, 4).to(dtype=torch.bfloat16).to("meta")
        resident = nn.Linear(4, 4).to(dtype=torch.float32)
        plane = R.module_plane(nn.Sequential(dropped, resident), device="cuda:7", dtype=torch.float64)
        self.assertEqual(
            ("cpu", "torch.bfloat16"),
            tuple(str(v) for v in plane),
            "dtype from any parameter, device only from one with bytes",
        )

    def test_a_plane_that_names_only_one_half_moves_only_that_half(self) -> None:
        source = torch.ones(2, 2, dtype=torch.float32)
        moved = R.on_plane(source, (None, torch.float64))
        self.assertEqual("torch.float64", str(moved.dtype))
        self.assertEqual("cpu", str(moved.device), "an unnamed device must not move")
        ghost = R.on_plane(source, (torch.device("meta"), None))
        self.assertEqual("meta", str(ghost.device))
        self.assertEqual("torch.float32", str(ghost.dtype), "an unnamed dtype must not change")

    def test_an_unnamed_plane_leaves_the_tensor_exactly_as_it_is(self) -> None:
        source = torch.ones(2, 2, dtype=torch.float32)
        self.assertIs(source, R.on_plane(source, (None, None)))


class AdapterPlaneTest(unittest.TestCase):
    def test_the_anchor_answers_a_wider_tap_in_its_own_dtype(self) -> None:
        adapter = AnchorRwAdapter(8, 2, seed=5)
        mixed, delta = adapter(torch.randn(1, 1, 8, dtype=torch.float64))
        self.assertEqual("torch.float32", str(mixed.dtype))
        self.assertEqual("torch.float32", str(delta.dtype))

    def test_the_anchor_delta_of_an_untrained_adapter_is_exactly_zero(self) -> None:
        adapter = AnchorRwAdapter(8, 2, seed=5)
        _mixed, delta = adapter(torch.randn(1, 1, 8, dtype=torch.float64))
        self.assertEqual(0.0, float(delta.abs().max().item()))

    def test_the_router_scores_a_wider_tap_on_its_key_plane(self) -> None:
        row = RouterBiasAdapter(2, 8, seed=3).scores(torch.randn(1, 1, 8, dtype=torch.float64))
        for key in ("cos", "gates"):
            self.assertEqual(("cpu", "torch.float32"), plane_of(row[key]), msg=key)


class BankPlaneTest(unittest.TestCase):
    def test_the_plane_the_bank_reports_is_the_plane_it_moves_to(self) -> None:
        bank = make_tiny_bank()
        self.assertEqual(("cpu", "torch.float32"), (str(bank.plane_device), str(bank.plane_dtype)))
        bank.to(dtype=torch.float64)
        self.assertEqual(("cpu", "torch.float64"), (str(bank.plane_device), str(bank.plane_dtype)))

    def test_a_wider_tap_routes_on_the_banks_plane(self) -> None:
        row = make_tiny_bank().route(tap(4).to(torch.float64))
        self.assertEqual(2, len(row["gates"]))
        self.assertIn(row["primary_slot"], ("L0/E0", "L1/E3"))
        self.assertGreater(min(row["gates"]), 0.0)
        self.assertLess(row["max_gate"], 1.0)
        self.assertGreater(row["max_gate"], 0.0)

    def test_conditioning_any_sequence_length_keeps_every_output_on_the_plane(self) -> None:
        bank = make_tiny_bank()
        for rows in TOKEN_ROWS:
            out = bank.condition(0, tap(rows, seed=rows).to(torch.float64))
            for key in ("hidden_tilde", "hidden_tilde_batched", "prompt_embeds", "pooled"):
                self.assertEqual(
                    ("cpu", "torch.float32"), plane_of(out[key]), msg=f"T={rows} {key}"
                )
            self.assertEqual([1, 77, PROMPT_DIM], out["cond_shape"], msg=f"T={rows}")
            self.assertEqual([1, POOL_DIM], out["pooled_shape"], msg=f"T={rows}")
            self.assertEqual(rows, int(out["sequence"]["n_tokens"]), msg=f"T={rows}")

    def test_an_untrained_clone_is_still_exactly_identity_for_a_wider_tap(self) -> None:
        identity = make_tiny_bank().initial_identity(tap(16).to(torch.float64))
        self.assertEqual(0.0, identity["max_abs_delta"])
        self.assertEqual(0.0, identity["cond_max_abs"])
        self.assertTrue(identity["exact_identity"])
        self.assertEqual(2, len(identity["clones"]))

    def test_observing_a_wider_tap_leaves_the_router_keys_on_their_plane(self) -> None:
        bank = make_tiny_bank()
        bank.observe(0, tap(9, seed=4).to(torch.float64), rate=0.3)
        self.assertEqual(("cpu", "torch.float32"), plane_of(bank.router.keys))
        self.assertAlmostEqual(1.0, float(bank.router.keys.norm(dim=-1).max().item()), places=5)

    def test_a_card_resident_bank_asks_for_its_own_dtype(self) -> None:
        bank = make_tiny_bank()
        bank.to(dtype=torch.float64)
        out = bank.condition(1, tap(32, seed=6).to(torch.float32))
        self.assertEqual("torch.float64", str(out["prompt_embeds"].dtype))


class RouterLossPlaneTest(unittest.TestCase):
    def test_a_refused_router_term_lies_where_the_loss_sum_lies(self) -> None:
        bank = make_tiny_bank()
        self.assertEqual(
            ("cpu", "torch.float32"), plane_of(router_distill_loss(bank, tap(4), (0,), weight=0.0))
        )
        bank.to(dtype=torch.float64)
        self.assertEqual(
            ("cpu", "torch.float64"), plane_of(router_distill_loss(bank, tap(4), (), weight=1.0))
        )

    def test_a_live_router_term_follows_the_bank_and_not_the_tap(self) -> None:
        bank = make_tiny_bank()
        self.assertEqual(
            "torch.float32",
            str(router_distill_loss(bank, tap(4).to(torch.float64), (0,), weight=1.0).dtype),
        )
        bank.to(dtype=torch.float64)
        self.assertEqual(
            "torch.float64",
            str(router_distill_loss(bank, tap(4), (0,), weight=1.0).dtype),
        )


class LossPlaneTest(unittest.TestCase):
    def test_a_placeholder_prediction_drags_the_remembered_target_onto_it(self) -> None:
        pred, target = align_pair(torch.zeros(1, 8, device="meta"), torch.ones(1, 8), name="probe")
        self.assertEqual("meta", str(target.device))
        self.assertEqual("meta", str(pred.device))

    def test_a_refused_width_is_still_named_rather_than_pooled_away(self) -> None:
        with self.assertRaises(JitSynthesisError):
            align_pair(torch.zeros(1, 8), torch.ones(1, 9), name="clip prompt_embeds")

    def test_the_clip_loss_survives_the_two_sides_having_different_dtypes(self) -> None:
        row = clip_distill_loss(
            torch.randn(1, 77, 16),
            torch.randn(1, 77, 16, dtype=torch.float64),
            torch.randn(1, POOL_DIM),
            torch.randn(1, POOL_DIM, dtype=torch.float64),
        )
        self.assertEqual("torch.float64", str(row["loss"].dtype))
        for key in ("loss_cond", "loss_pooled"):
            self.assertTrue(float(row[key].detach().item()) > 0.0, msg=key)
        self.assertEqual([1, 77, 16], [1, 77, 16])

    def test_the_think_loss_survives_the_two_sides_having_different_dtypes(self) -> None:
        row = think_distill_loss(torch.randn(1, 16), torch.randn(1, 16, dtype=torch.float64))
        self.assertEqual("torch.float64", str(row["loss"].dtype))
        self.assertGreaterEqual(float(row["cos"]), -1.0)
        self.assertLessEqual(float(row["cos"]), 1.0)

    def test_a_bootstrap_tap_is_drawn_on_the_host_and_only_then_moved(self) -> None:
        host = synthetic_tap("a red fox at dusk", dim=DIM)
        self.assertEqual(("cpu", "torch.float32"), plane_of(host))
        self.assertTrue(torch.equal(host, synthetic_tap("a red fox at dusk", dim=DIM)))
        self.assertFalse(
            torch.equal(host, synthetic_tap("a lighthouse in the rain", dim=DIM))
        )
        twin = synthetic_tap("a red fox at dusk", dim=DIM, dtype=torch.float16)
        self.assertEqual("torch.float16", str(twin.dtype))
        self.assertTrue(torch.allclose(twin.to(torch.float32), host, atol=2e-3))
        self.assertAlmostEqual(1.0, float(host.norm().item()), places=5)
        self.assertEqual(
            ("meta", "torch.float16"),
            plane_of(synthetic_tap("a red fox at dusk", dim=DIM, device="meta", dtype=torch.float16)),
        )


class NativeTowerPlaneTest(unittest.TestCase):
    def test_a_filled_tower_answers_on_the_cpu_where_it_was_built(self) -> None:
        tower = fill_tower(
            NativeClipTower(
                name="l",
                width=8,
                n_layers=2,
                vocab_size=16,
                n_positions=77,
                head_dim=4,
                activation="gelu",
            )
        )
        ids = torch.randint(0, 16, (1, 12), dtype=torch.long)
        penultimate, last = tower(ids)
        self.assertEqual([1, 12, 8], [int(v) for v in penultimate.shape])
        self.assertEqual(("cpu", "torch.float32"), plane_of(penultimate))
        self.assertEqual(("cpu", "torch.float32"), plane_of(tower.pooled(last, ids)))

    def test_a_tower_parked_on_a_placeholder_answers_on_that_placeholder(self) -> None:
        tower = fill_tower(
            NativeClipTower(
                name="g",
                width=8,
                n_layers=2,
                vocab_size=16,
                n_positions=77,
                head_dim=4,
                activation="gelu",
            )
        ).to("meta")
        self.assertEqual("meta", str(tower.token_embedding.device))
        ids = torch.randint(0, 16, (1, 12), dtype=torch.long)
        penultimate, last = tower(ids)
        self.assertEqual("meta", str(penultimate.device))
        self.assertEqual("meta", str(tower.pooled(last, ids).device))
        self.assertEqual([1, 12, 8], [int(v) for v in penultimate.shape])


class SessionPlaneTest(JitSessionTestCase):
    """One whole turn fed deliberately-wider taps, with every seam recorded."""

    def _one_turn(self, rows: int) -> Dict[str, Any]:
        state = self.state_dir()
        bank_calls: List[Dict[str, Any]] = []
        model_calls: List[Dict[str, str]] = []
        session = JitSynthesisSession(config(state), unet_loader=fp16_unet_loader(model_calls))
        spy_on_bank(session.bank, bank_calls)
        bank_plane = (str(session.bank.plane_device), str(session.bank.plane_dtype))
        self.assertEqual(("cpu", "torch.float32"), bank_plane)

        row = session.start_pre_evolve(
            tap(rows, seed=rows).to(torch.float64),
            "a red fox at dusk",
            bootstrap_prompts=["snow on a tin roof"],
            threaded=False,
        )
        self.assertEqual("bootstrap", row["mode"], msg=str(row["notes"]))
        self.assertEqual(rows, int(row["sequence"]["n_tokens"]))
        self.assertEqual([rows, DIM], list(row["sequence"]["input_shape"]))
        self.assertEqual(bank_plane, plane_of(session.h_pre))

        row = session.finish_evolve(
            tap(1, seed=rows + 1).to(torch.float64), "a red fox at dusk", "blurry"
        )
        self.assertEqual("finished", row["state"], msg=str(row["notes"]))
        self.assertEqual("", row["stage_a1_error"], msg=str(row["notes"]))
        self.assertEqual(bank_plane, plane_of(session.h_post))
        self.assertFalse(bool(row["teacher_open"]), "the teacher must go before the draw")

        drawn = session.render(out_png=str(state / "out.png"))
        self.assertTrue(bool(drawn["render"]["ok"]), msg=str(drawn["notes"]))
        self.assertTrue(bool(drawn["png"]["ok"]), msg=str(drawn["notes"]))

        return {
            "state": state,
            "drawn": drawn,
            "bank_calls": bank_calls,
            "model_calls": model_calls,
            "bank_plane": bank_plane,
            "session": session,
        }

    def test_every_tap_handed_to_the_bank_arrives_on_the_bank_plane(self) -> None:
        for rows in TOKEN_ROWS:
            with self.subTest(rows=rows):
                turn = self._one_turn(rows)
                off_plane = [
                    row
                    for row in turn["bank_calls"]
                    if row["plane"] != ("-", "-") and row["plane"] != turn["bank_plane"]
                ]
                self.assertEqual([], off_plane, msg=f"T={rows} left the plane")
                methods = {row["method"] for row in turn["bank_calls"]}
                self.assertEqual({"condition", "route", "observe"}, methods)

    def test_stage_b_aims_at_the_unet_plane_rather_than_the_sessions(self) -> None:
        turn = self._one_turn(16)
        self.assertGreater(len(turn["model_calls"]), 1, "a sampler must have stepped")
        wrong = [call for call in turn["model_calls"] if set(call.values()) != {"('cpu', 'torch.float16')"}]
        self.assertEqual([], wrong, msg=str(wrong[:3]))

    def test_the_replay_rows_are_remembered_as_host_tensors(self) -> None:
        turn = self._one_turn(32)
        rows = JitReplayBuffer.load(turn["session"].replay_path).all()
        self.assertGreaterEqual(len(rows), 1)
        for row in rows:
            self.assertEqual(
                ("cpu", "torch.float32"),
                plane_of(row.hidden_pre),
                "a card-resident tap goes home before it is memorised",
            )

    def test_the_turn_reports_every_metric_the_caller_reads_back(self) -> None:
        turn = self._one_turn(77)
        drawn = turn["drawn"]
        self.assertEqual([], [key for key in REQUIRED_REPORT_KEYS if key not in drawn])
        self.assertTrue(Path(turn["state"] / "out.png").read_bytes().startswith(PNG_MAGIC))


class AbortPlaneTest(JitSessionTestCase):
    def test_an_abort_mid_think_releases_the_teacher_and_writes_nothing_back(self) -> None:
        state = self.state_dir()
        session = JitSynthesisSession(config(state), unet_loader=fp16_unet_loader([]))
        session.start_pre_evolve(
            tap(16).to(torch.float64),
            "a red fox at dusk",
            bootstrap_prompts=["snow on a tin roof"],
        )
        self.assertTrue(session.pre_running())
        self.assertTrue(bool(session.report()["teacher_open"]))

        row = session.abort(reason="the caller hung up")
        self.assertEqual("aborted", row["state"])
        self.assertFalse(session.pre_running())
        self.assertFalse(bool(row["teacher_open"]))
        self.assertEqual([], sorted(path.name for path in state.iterdir()))

    def test_an_aborted_turn_refuses_to_abort_or_draw_instead_of_failing_twice(self) -> None:
        state = self.state_dir()
        session = JitSynthesisSession(config(state), unet_loader=fp16_unet_loader([]))
        session.start_pre_evolve(tap(4).to(torch.float64), "a red fox at dusk")
        session.abort()
        again = session.abort(reason="the worker closed its pipe")
        self.assertEqual("aborted", again["state"], "a second hang-up must not raise twice")
        with self.assertRaises(JitSynthesisError):
            session.render()


if __name__ == "__main__":
    unittest.main()
