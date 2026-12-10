"""Room to answer, a page small enough to read, and a worker that keeps listening.

Every case here traces back to a measurement on the real box, and all four are
"the loop spent what it had on the wrong thing".

* the vessel spent 3,072 of its 4,096 tokens thinking and returned
  ``finish_reason: "length"`` with the python file cut in half, on every retry,
  so nothing ever verified.  ``chat`` now carries a ``thinking_budget``, resends
  once without it if the server refuses an unknown field, and reports the reason
  the answer stopped.  A cut answer is told apart from a wrong one: the repair
  prompt says *write the whole file*, not *fix this line*;
* the two-sided lesson page measured 7,008 tokens -- more than half the window
  the answer needed -- because it spelled every trainable plane of every slot.
  Folding the slot axis into ``{}`` keeps every name and shape a planner can
  act on and drops the page to a fraction of it, with the recipe fingerprint
  unchanged by anything that is not structure;
* the learner fired its first chat call a moment after the picture shipped, so
  the engine's ``l2_promote`` waited on a lock and the lesson itself ran on the
  slow tier.  The learner now asks the ledger whether the banks are home before
  it pays for a call, and holds only a few seconds;
* a resident worker blocked its reader for ``bg_grace_s`` right after ``done``,
  which is how ``bg_evolve_status`` stopped being answered for 20 s, and the
  idle clock then killed a learner that was still maturing the fork.  A resident
  worker goes straight back to the pipe, and a learner still working holds the
  idle window shut instead of being executed by it.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_adapter_synth import GOOD, DANGEROUS, tiny_checkpoint
from test_jit_image_worker import (
    PNG_MAGIC,
    PoolPipeTestCase,
    by_name,
    cmd_row,
    npy_file,
    tiny_unet_loader,
)
from test_jit_synthesis_session import config as session_config
from test_jit_synthesis_session import tiny_unet_loader as session_unet_loader
from test_warm_fork_and_distill_synth import GOOD_RECIPE, StateDirCase, snapshot_page
from xmoe_rw import adapter_synth as A
from xmoe_rw import distill_synth as DS
from xmoe_rw import jit_synthesis as J
from xmoe_rw import llm_client
from xmoe_rw.cold_clone_rw import ColdExpertCloneBank
from xmoe_rw.workers import jit_image_worker as W

BASE = "http://127.0.0.1:9/v1"
CHAT_URL = "http://127.0.0.1:9/v1/chat/completions"

#: a half-written ``build_extra_cond``: the dict opens and the answer ran out
CUT = (
    GOOD[: GOOD.index("def build_extra_cond(")]
    + 'def build_extra_cond(width, height, pooled):\n'
    "    numbers = [[float(height), float(width), 0.0, 0.0, float(height), float(width)]]\n"
    "    return {\n"
    '        "text_embeds": pooled,\n'
    + GOOD[GOOD.index("def normalize_latent_for_vae("):]
)
#: compiles, but forgot one required name -- a genuine mistake, not a cut
NO_SCHEDULE = GOOD[: GOOD.index("def make_schedule(")] + GOOD[GOOD.index("def build_extra_cond("):]
#: the lesson equivalent: the return dict opens and the answer ran out
CUT_RECIPE = GOOD_RECIPE.replace(
    '    return {"loss": loss, "cos_cond": cc, "cos_pooled": cp}',
    '    return {"loss": loss,\n',
)


class LessonUnavailable(RuntimeError):
    """What the session raises when no lesson can be reached at all."""




class pinned_env:
    """Pin named variables for the duration of a ``with`` block.

    ``None`` means "this test wants the variable absent", which is how the
    default of ``XMOE_RW_LLM_THINKING_BUDGET`` can be tested without depending on
    what the caller's shell happened to export.
    """

    def __init__(self, **overrides: Optional[str]) -> None:
        self.names = list(overrides)
        self.wanted = overrides
        self.saved: Dict[str, Optional[str]] = {}

    def __enter__(self) -> "pinned_env":
        for name in self.names:
            self.saved[name] = os.environ.get(name)
            value = self.wanted[name]
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = str(value)
        return self

    def __exit__(self, *exc: Any) -> bool:
        for name in self.names:
            before = self.saved[name]
            if before is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = before
        return False


def completion(text: str, finish_reason: str = "stop") -> Dict[str, Any]:
    """One OpenAI-shaped body, with the stop reason the client must report."""
    return {
        "model": "vessel",
        "choices": [{"finish_reason": finish_reason,
                     "message": {"role": "assistant", "content": text}}],
    }


def fake_request(script: Sequence[int]) -> Any:
    """A ``_request`` stand-in that replays statuses and records every payload."""
    seen: List[Dict[str, Any]] = []

    def call(url: str, *, payload: Optional[Dict[str, Any]] = None,
             timeout: float = 0.0, method: Optional[str] = None) -> Dict[str, Any]:
        seen.append({"url": url, "payload": dict(payload or {}), "method": method})
        status = int(script[min(len(seen) - 1, len(script) - 1)])
        ok = 200 <= status < 300
        return {
            "ok": ok,
            "status": status,
            "body": completion("print(1)\n") if ok else {"error": "refused"},
            "error": None if ok else f"http {status}",
            "elapsed_ms": 1.0,
        }

    return call, seen


class ScriptedAnswer:
    """A model that answers in order, and remembers what it was shown.

    It takes the optional ``stats`` dict, which is how a caller learns the answer
    stopped for length rather than being judged for content.
    """

    def __init__(self, answers: Sequence[str], *, finish_reason: str = "") -> None:
        self.answers = list(answers)
        self.finish_reason = finish_reason
        self.prompts: List[str] = []
        self.calls = 0

    def __call__(self, messages: Sequence[Dict[str, str]],
                 stats: Optional[Dict[str, Any]] = None) -> str:
        self.calls += 1
        for row in messages:
            if str(row.get("role")) != "system":
                self.prompts.append(str(row.get("content")))
        if stats is not None and self.finish_reason:
            stats["finish_reason"] = self.finish_reason
        if not self.answers:
            raise AssertionError("the scripted model ran out of answers")
        return self.answers.pop(0)


class BlindAnswer:
    """The old one-argument ``llm_fn`` contract: messages in, code out."""

    def __init__(self, answers: Sequence[str]) -> None:
        self.answers = list(answers)
        self.calls = 0

    def __call__(self, messages: Sequence[Dict[str, str]]) -> str:
        self.calls += 1
        if not self.answers:
            raise AssertionError("the scripted model ran out of answers")
        return self.answers.pop(0)


class LearnerStub:
    """A session-shaped learner a worker thread can be watched through."""

    def __init__(self, *, running: bool = True) -> None:
        self.running = running
        self.yields = 0
        self.starts = 0

    def start_background_evolve(self) -> Dict[str, Any]:
        self.starts += 1
        return {"state": "running" if self.running else "idle", "running": self.running}

    def bg_evolve_status(self) -> Dict[str, Any]:
        return {"state": "running" if self.running else "idle", "running": self.running}

    def yield_background(self) -> Dict[str, Any]:
        self.yields += 1
        self.running = False
        return {"state": "yielded", "running": False}


class ThinkingBudgetPayloadTest(unittest.TestCase):
    """The reasoning cap reaches the wire, and a refusal costs one resend."""

    def test_only_a_real_number_leaves_as_thinking_budget(self) -> None:
        for given, expected in ((None, None), (512, 512), (0, 0), (-5, None), (True, None)):
            call, seen = fake_request([200])
            with mock.patch.object(llm_client, "_request", call):
                out = llm_client.chat(BASE, "hello", model="m", thinking_budget=given)
            self.assertTrue(bool(out["ok"]), msg=str(out))
            payload = seen[0]["payload"]
            self.assertEqual(expected, payload.get("thinking_budget"), msg=str(payload))
            self.assertEqual(expected is not None, "thinking_budget" in payload)
            self.assertEqual(expected, out["thinking_budget"])
            self.assertEqual(CHAT_URL, seen[0]["url"])
            self.assertEqual("stop", out["finish_reason"])

    def test_an_unknown_field_refusal_resends_once_without_the_budget(self) -> None:
        call, seen = fake_request([400, 200])
        with mock.patch.object(llm_client, "_request", call):
            out = llm_client.chat(BASE, "hello", model="m", thinking_budget=512)
        self.assertEqual(2, len(seen), msg="the field got exactly one clean chance")
        self.assertIn("thinking_budget", seen[0]["payload"])
        self.assertNotIn("thinking_budget", seen[1]["payload"])
        self.assertEqual(CHAT_URL, seen[1]["url"])
        self.assertEqual(1, out["retries"])
        self.assertIs(True, out["thinking_budget_dropped"])
        self.assertTrue(bool(out["ok"]), msg=str(out))
        self.assertEqual(200, out["status"])

    def test_a_refusal_without_a_budget_is_reported_and_not_retried(self) -> None:
        for statuses, budget in ((([400], None)), ([512], 512), ([500], 512)):
            call, seen = fake_request(statuses)
            with mock.patch.object(llm_client, "_request", call):
                out = llm_client.chat(BASE, "hello", model="m", thinking_budget=budget)
            self.assertEqual(1, len(seen), msg=f"{statuses} {budget}")
            self.assertEqual(0, out["retries"])
            self.assertIs(False, out["thinking_budget_dropped"])
            self.assertFalse(bool(out["ok"]))

    def test_an_unset_endpoint_costs_no_traffic_at_all(self) -> None:
        call, seen = fake_request([200])
        with mock.patch.object(llm_client, "_request", call):
            out = llm_client.chat("", "hello", model="m", thinking_budget=512)
        self.assertEqual([], seen)
        self.assertEqual("offline (no base url)", out["error"])


class BudgetEnvTest(unittest.TestCase):
    """The code-writing callers ask for a budget by default, and can be told otherwise."""

    def test_the_environment_decides_only_when_the_caller_does_not(self) -> None:
        cases = (
            (None, 512),        # unset: the code-writing default
            ("0", 0),           # think as little as the server allows
            ("unset", None),
            ("OFF", None),
            ("none", None),
            ("-1", None),
            ("abc", 512),       # nonsense falls back, it never disables the cap
            ("700", 700),
        )
        for raw, expected in cases:
            with pinned_env(**{A.LLM_THINKING_BUDGET_ENV: raw}):
                self.assertEqual(expected, A.resolve_thinking_budget(), msg=repr(raw))
        for given, expected in ((256, 256), (0, 0), (-3, None)):
            with pinned_env(**{A.LLM_THINKING_BUDGET_ENV: "700"}):
                self.assertEqual(expected, A.resolve_thinking_budget(given))

    def test_the_budget_is_resolved_when_the_model_is_asked(self) -> None:
        calls: List[Dict[str, Any]] = []

        def fake_chat(base_url: str, prompt: str, **kw: Any) -> Dict[str, Any]:
            calls.append(kw)
            return {"ok": True, "content": "print(1)\n", "finish_reason": "stop",
                    "thinking_budget": kw.get("thinking_budget"),
                    "thinking_budget_dropped": False, "retries": 0}

        fn = A.default_llm_fn(BASE, "iq3_s")
        with pinned_env(**{A.LLM_THINKING_BUDGET_ENV: None}):
            with mock.patch.object(llm_client, "chat", fake_chat):
                stats_a: Dict[str, Any] = {}
                fn([{"role": "user", "content": "write it"}], stats=stats_a)
            with pinned_env(**{A.LLM_THINKING_BUDGET_ENV: "77"}):
                with mock.patch.object(llm_client, "chat", fake_chat):
                    stats_b: Dict[str, Any] = {}
                    fn([{"role": "user", "content": "write it"}], stats=stats_b)
        self.assertEqual(512, calls[0]["thinking_budget"])
        self.assertEqual(77, calls[1]["thinking_budget"])
        for stats in (stats_a, stats_b):
            for key in ("finish_reason", "thinking_budget", "thinking_budget_dropped",
                        "truncated", "content_chars"):
                self.assertIn(key, stats, msg=str(stats))

    def test_the_output_window_leaves_room_for_a_whole_file(self) -> None:
        self.assertEqual(4096, A.DEFAULT_LLM_MAX_TOKENS)
        self.assertEqual(4096, DS.DEFAULT_LLM_MAX_TOKENS)
        self.assertEqual(512, A.DEFAULT_LLM_THINKING_BUDGET)
        self.assertEqual("XMOE_RW_LLM_THINKING_BUDGET", A.LLM_THINKING_BUDGET_ENV)
        self.assertGreaterEqual(A.DEFAULT_LLM_MAX_TOKENS - A.DEFAULT_LLM_THINKING_BUDGET, 3500)
        self.assertGreaterEqual(DS.DEFAULT_LLM_MAX_TOKENS - A.DEFAULT_LLM_THINKING_BUDGET, 3500)


class TruncatedAnswerRepairTest(StateDirCase):
    """A cut-off answer is told "write the whole file", not "this line is wrong"."""

    def test_a_cut_is_recognised_and_a_typo_is_not(self) -> None:
        self.assertIs(True, A.looks_truncated(""))
        self.assertIs(True, A.looks_truncated("x = (1,"))
        self.assertIs(True, A.looks_truncated('x = "abc'))
        self.assertIs(True, A.looks_truncated("def g():"))
        self.assertIs(True, A.looks_truncated('x = """abc'))
        self.assertIs(True, A.looks_truncated(CUT))
        self.assertIs(True, A.looks_truncated(CUT_RECIPE))
        self.assertIs(False, A.looks_truncated(GOOD))
        self.assertIs(False, A.looks_truncated(GOOD_RECIPE))
        # a real syntax mistake is not a cut: the repair must quote the mistake
        self.assertIs(False, A.looks_truncated("def h(:\n    pass\n"))

        lint = A.lint_adapter(CUT)
        self.assertFalse(bool(lint["ok"]))
        self.assertTrue(any("syntax error" in item for item in lint["errors"]),
                        msg=str(lint["errors"]))
        self.assertFalse(bool(A.lint_adapter(NO_SCHEDULE)["ok"]))
        recipe = DS.lint_recipe(CUT_RECIPE)
        self.assertFalse(bool(recipe["ok"]))
        self.assertTrue(any("syntax error" in item for item in recipe["errors"]),
                        msg=str(recipe["errors"]))
        # a dangerous import compiles fine: it must not be dressed up as a cut
        self.assertIs(False, A.looks_truncated(DANGEROUS))
        self.assertFalse(bool(A.lint_adapter(DANGEROUS)["ok"]))

    def test_a_half_written_adapter_costs_one_repair_round(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c29-adapter-")
        rec = ScriptedAnswer([CUT, GOOD])
        with pinned_env(**{A.LLM_THINKING_BUDGET_ENV: None}):
            answer = A.solve_adapter(tiny_checkpoint(tmp), tmp / "state",
                                     mode=A.MODE_AUTO, llm_fn=rec)
        row = answer["row"]
        self.assertTrue(bool(row["used"]), msg=str(row))
        self.assertEqual(2, int(row["llm_calls"]))
        stages = [str(item["stage"]) for item in row["attempts"]]
        self.assertEqual(["cache", "lint"], stages, msg=str(row["attempts"]))
        errors = row["attempts"][1]["errors"]
        self.assertEqual(A.TRUNCATION_NOTE, errors[0], msg=str(errors))
        # and the model actually got told, on the next round
        self.assertIn("COMPLETE", rec.prompts[1])
        self.assertIn("token limit", rec.prompts[1])

    def test_a_genuine_mistake_is_reported_as_a_mistake(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c29-typo-")
        answer = A.solve_adapter(tiny_checkpoint(tmp), tmp / "state", mode=A.MODE_AUTO,
                                 llm_fn=BlindAnswer([NO_SCHEDULE]), max_repair_rounds=0)
        row = answer["row"]
        self.assertFalse(bool(row["used"]), msg=str(row))
        errors = row["attempts"][-1]["errors"]
        self.assertEqual("missing top-level def make_schedule(...)", errors[0], msg=str(errors))
        self.assertNotIn(A.TRUNCATION_NOTE, errors)

    def test_a_cut_is_believed_even_when_the_file_compiles(self) -> None:
        """``finish_reason == "length"`` means the file stopped short of the contract."""
        tmp = self.state_dir(prefix="xmoe-c29-cut-flag-")
        rec = ScriptedAnswer([NO_SCHEDULE], finish_reason="length")
        answer = A.solve_adapter(tiny_checkpoint(tmp), tmp / "state", mode=A.MODE_AUTO,
                                 llm_fn=rec, max_repair_rounds=0)
        row = answer["row"]
        self.assertFalse(bool(row["used"]), msg=str(row))
        errors = row["attempts"][-1]["errors"]
        self.assertEqual(A.TRUNCATION_NOTE, errors[0], msg=str(errors))
        self.assertTrue(any("make_schedule" in item for item in errors[1:]), msg=str(errors))

    def test_a_half_written_lesson_is_repaired_the_same_way(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c29-recipe-")
        rec = ScriptedAnswer([CUT_RECIPE, GOOD_RECIPE])
        answer = DS.solve_recipe(snapshot_page(), tmp, mode=DS.MODE_AUTO, llm_fn=rec)
        row = answer["row"]
        self.assertTrue(bool(row["used"]), msg=str(row))
        self.assertEqual("lint", str(row["attempts"][1]["stage"]), msg=str(row["attempts"]))
        # a lesson is told to answer shorter, not merely to answer again
        self.assertTrue(str(row["attempts"][1]["errors"][0]).startswith(A.TRUNCATION_NOTE),
                        msg=str(row["attempts"]))
        self.assertIn("100", str(row["attempts"][1]["errors"][0]), msg=str(row["attempts"]))
        written = sorted((tmp / DS.RECIPE_DIR_NAME).glob(f"*/{DS.RECIPE_FILE}"))
        self.assertTrue(written, msg=str(sorted(tmp.glob("*"))))


def _stub_expert(index: int) -> Any:
    """A fired-expert row with a chatty extra field the page must not carry."""

    class Stub:
        def __init__(self) -> None:
            self.row = {
                "key": f"L{index}/E{index}",
                "tier": "L2-L1" if index % 2 else "L2",
                "fire_count": 3 * index,
                "router_weight": 0.1 * index + 0.0001,
                "score": (0.1 * index + 0.0001) * 0.9,
                "slot": [1, 2],
                "extra_note": "x" * 80,
            }

        def as_dict(self, with_fingerprint: bool = True) -> Dict[str, Any]:
            return dict(self.row)

    return Stub()


def real_shaped_bank() -> ColdExpertCloneBank:
    """An 8-slot fork at the geometry a real SDXL turn carries."""
    return ColdExpertCloneBank(
        tuple((index, index * 3) for index in range(8)),
        anchor_dim=32, rank=2, prompt_dim=24, n_prompt_tokens=77, pooled_dim=1280,
        n_latents=4, latent_dim=16, heads=2, seed=11,
    )


def heavy_page(bank: Any, *, pooled_shape: Sequence[int] = (1, 1280),
               amplitude: float = 1.1, telemetry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The page as an operator hands it over: real checkpoint, 8 slots, 160 steps."""
    gen = torch.Generator().manual_seed(11)
    header = {
        "n_tensors": 812,
        "total_payload_bytes": 7_000_000_000,
        "dtypes": {"F32": 812},
        "architecture": "sdxl",
        "fingerprint": "abc123",
        "unet_prefix": "model.diffusion_model.",
        "components": {"unet": 500, "vae": 250, "clip_l": 200, "clip_g": 390, "other": 1},
        "prefixes": {"model.diffusion_model.input_blocks.0": {"count": 5, "sample": "x"}},
    }
    if telemetry is None:
        telemetry = {
            "steps": 160,
            "loss": [4.0 - 0.01 * index for index in range(160)],
            "cos_cond": [0.1 + 0.005 * index for index in range(160)],
            "cos_pooled": [0.5 + 0.003 * index for index in range(160)],
            "grad_norm": [1.0 + (index % 7) for index in range(160)],
            "flags": {"oscillating": False, "stalled": True, "nan": False},
            "status": "stalled",
            "reason": "flat",
        }
    return DS.build_distill_snapshot(
        bank=bank,
        warm_experts=[_stub_expert(index) for index in range(1, 9)],
        h_pre=torch.randn(1, 110, 2560, generator=gen) * amplitude,
        h_post=torch.randn(1, 1, 2560, generator=gen) * 20.0,
        target_cond=torch.randn(1, 77, 2048, generator=gen) * 25.0,
        target_pooled=torch.randn(1, 1280, generator=gen) * 3.0
        if tuple(pooled_shape) == (1, 1280) else torch.randn(*pooled_shape, generator=gen) * 3.0,
        checkpoint="waiIllustriousSDXL_v170.safetensors",
        header_summary=header,
        telemetry=telemetry,
    )


class CompactPageTest(StateDirCase):
    """The lesson page must leave most of the window to the answer."""

    def test_the_real_shaped_page_fits_the_window(self) -> None:
        page = heavy_page(real_shaped_bank())
        blob = json.dumps(page, sort_keys=True, separators=(",", ":"))
        self.assertLessEqual(len(blob), 6000, msg=f"page grew to {len(blob)} characters")
        messages = DS.build_recipe_messages(page)
        total = sum(len(str(row.get("content") or "")) for row in messages)
        self.assertLessEqual(total, 9000, msg=f"prompt grew to {total} characters")
        self.assertLessEqual(total // 4, 2250)

    def test_every_trainable_plane_is_still_named_just_once_per_surface(self) -> None:
        bank = real_shaped_bank()
        page = heavy_page(bank)
        ledger = page["self_expert"]["trainable"]
        planes = sum(1 for _name, param in bank.named_parameters()
                     if bool(getattr(param, "requires_grad", False)))
        self.assertEqual(267, planes)
        self.assertEqual(planes, int(ledger["planes"]))
        groups = ledger["groups"]
        self.assertLessEqual(len(groups), 12)
        self.assertTrue(any("{}" in template for template in groups), msg=str(sorted(groups)))
        anchors = groups["anchor_rw.{}"]
        self.assertEqual(8, int(anchors["slots"]))
        self.assertEqual("2x32", anchors["params"]["down.weight"])
        self.assertEqual("", anchors["params"]["alpha"])

    def test_telemetry_arrives_as_a_summary_not_a_dump(self) -> None:
        page = heavy_page(real_shaped_bank())
        telemetry = page["training_telemetry"]
        for name in ("loss", "cos_cond", "cos_pooled"):
            series = telemetry[name]
            self.assertLessEqual(len(series), 24, msg=f"{name} kept {len(series)} points")
        self.assertEqual(4.0, float(telemetry["loss"][0]))
        self.assertAlmostEqual(2.41, float(telemetry["loss"][-1]), places=4)
        self.assertEqual(0.1, float(telemetry["cos_cond"][0]))
        self.assertAlmostEqual(0.895, float(telemetry["cos_cond"][-1]), places=3)
        norm = telemetry["grad_norm"]
        self.assertEqual(160, int(norm["n"]))
        self.assertEqual(1.0, float(norm["min"]))
        self.assertEqual(7.0, float(norm["max"]))
        self.assertAlmostEqual(3.98125, float(norm["mean"]), places=5)

    def test_nothing_the_planner_cannot_use_reaches_the_page(self) -> None:
        bank = real_shaped_bank()
        page = heavy_page(bank)
        self.assertNotIn("components", page["target_model"])
        blob = json.dumps(page, sort_keys=True, separators=(",", ":"))
        self.assertNotIn("x" * 40, blob, msg="an expert's prose rode along")
        for row in page["self_expert"]["experts"]:
            self.assertEqual({"key", "tier", "fire_count", "router_weight", "score"},
                             set(row), msg=str(row))
        for name in ("cond", "pooled"):
            stats = page["target_model"][name]
            self.assertNotIn("numel", stats, msg=str(stats))
            self.assertNotIn("finite", stats, msg=str(stats))
            self.assertTrue({"shape", "rms", "mean", "std", "min", "max"} <= set(stats))

    def test_the_fingerprint_tracks_structure_and_ignores_progress(self) -> None:
        bank = real_shaped_bank()
        page = heavy_page(bank)
        first = DS.recipe_fingerprint(page)
        light = heavy_page(bank, amplitude=5.0, telemetry={"steps": 5, "loss": [1.0]})
        self.assertEqual(first, DS.recipe_fingerprint(light),
                         msg="amplitude and progress are not identity")
        wider = heavy_page(bank, pooled_shape=(1, 640))
        self.assertNotEqual(first, DS.recipe_fingerprint(wider),
                            msg="a different target shape is a different lesson")

    def test_an_older_flat_ledger_still_keys_stably(self) -> None:
        folded = DS._trainable_structure(real_shaped_bank() and
                                         DS._trainable_names(real_shaped_bank()))
        flat = DS._trainable_structure([{"name": "anchor_rw.0.alpha", "shape": ()}])
        self.assertTrue(folded)
        self.assertTrue(flat)
        self.assertIn("anchor_rw.0.alpha", ",".join(flat))

    def test_a_folded_rate_key_reaches_every_slot_and_nothing_else(self) -> None:
        for pattern, names, expected in (
            ("anchor_rw.{}.alpha",
             ["anchor_rw.0.alpha", "anchor_rw.7.alpha", "anchor_rw.0.alphax",
              "xanchor_rw.0.alpha"], [True, True, False, False]),
            ("interfaces.{}",
             ["interfaces.0.bridge.stage1.weight", "interfaces2.0.x", "interfaces.7.x"],
             [True, False, True]),
            ("projection", ["projection.weight", "xprojection"], [True, False]),
        ):
            matches = DS._scale_matcher(pattern)
            self.assertEqual(expected, [bool(matches(name)) for name in names],
                             msg=f"{pattern} -> {names}")

    def test_a_lesson_names_rates_for_surfaces_not_for_planes(self) -> None:
        hooks = {"plan_partial_opt": lambda snapshot: {
            "learning_rate": 3.0e-4,
            "max_grad_norm": 1.0,
            "weight_decay": 0.0,
            "lr_scale": {"anchor_rw.{}.alpha": 0.1, "interfaces.{}": 2.0},
        }}
        handle = DS.RecipeHandle(hooks, {"source": "cache"})
        shared = torch.zeros(1)
        groups = handle.param_groups(
            [("anchor_rw.0.alpha", shared), ("anchor_rw.7.alpha", shared),
             ("interfaces.3.bridge.stage1.weight", shared), ("router.score", shared)],
            3.0e-4,
        )
        self.assertEqual(3, len(groups))
        self.assertEqual(4, sum(len(group["params"]) for group in groups))
        rates = sorted(float(group["lr"]) for group in groups)
        self.assertAlmostEqual(3.0e-5, rates[0], places=10)
        self.assertAlmostEqual(3.0e-4, rates[1], places=10)
        self.assertAlmostEqual(6.0e-4, rates[2], places=10)


#: the worker's own line for "the caller stopped doing real work"
IDLE_EVENT = "idle_timeout"


class L2PatienceTest(StateDirCase):
    """The learner asks the ledger whether the banks are home before it pays.

    On the real box the learner's first chat call landed a moment after the
    picture shipped, so the caller's ``l2_promote`` parked on the engine lock for
    103 s and the lesson itself then ran on the slow tier -- measured 9.4x slower
    than the same maths on the card.  One cheap read of ``/v1/l2/status`` is what
    tells the learner to hold still, and only when a call is actually coming.
    """

    def learner(self, tmp: Path, **kw: Any) -> J.JitSynthesisSession:
        """A session that would ask the vessel for a lesson, on the host."""
        wanted: Dict[str, Any] = {"distill_mode": "auto", "llm_base_url": BASE}
        wanted.update(kw)
        return J.JitSynthesisSession(session_config(tmp, **wanted),
                                     unet_loader=session_unet_loader)

    def test_one_ledger_read_reports_exactly_what_the_wait_needs(self) -> None:
        tmp = self.state_dir()
        session = self.learner(tmp)
        with mock.patch.object(llm_client, "l2_status", return_value={
                "ok": True, "status": 200, "body": {"state": "partial_l3"},
                "error": None, "elapsed_ms": 1.0}):
            mid_promote = session._l2_ledger_row(BASE)
        self.assertEqual("partial_l3", mid_promote["state"])
        self.assertIs(True, mid_promote["reachable"])
        self.assertEqual("", mid_promote["reason"])
        with mock.patch.object(llm_client, "l2_status", return_value={
                "ok": False, "status": 404, "body": None, "error": "http 404"}):
            not_strata = session._l2_ledger_row(BASE)
        self.assertIs(False, not_strata["reachable"])
        self.assertEqual("", not_strata["state"])
        self.assertEqual("no /v1/l2/status ledger (HTTP 404)", not_strata["reason"])
        with mock.patch.object(llm_client, "l2_status", return_value={
                "ok": True, "status": 200, "body": "not a ledger", "error": None}):
            odd = session._l2_ledger_row(BASE)
        self.assertIs(False, odd["reachable"])
        self.assertEqual("no /v1/l2/status ledger (HTTP 200)", odd["reason"])
        with mock.patch.object(llm_client, "l2_status", side_effect=OSError("socket gone")):
            broken = session._l2_ledger_row(BASE)
        self.assertIs(False, broken["reachable"])
        self.assertTrue(str(broken["reason"]).startswith("OSError"), msg=str(broken))
        with mock.patch.object(llm_client, "l2_status") as never:
            dark = session._l2_ledger_row("")
        self.assertEqual(0, never.call_count, "no endpoint means no traffic at all")
        self.assertIs(False, dark["reachable"])
        self.assertEqual("no llm endpoint", dark["reason"])

    def test_the_hold_lands_the_moment_the_ledger_says_home(self) -> None:
        tmp = self.state_dir()
        session = self.learner(tmp)
        script = ["partial_l3", "partial_l3", "active"]
        seen: List[str] = []

        def ledger(base_url: str) -> Dict[str, Any]:
            state = script[min(len(seen), len(script) - 1)]
            seen.append(state)
            return {"state": state, "reachable": True, "reason": ""}

        with pinned_env(**{J.BG_L2_WAIT_POLL_ENV: "0.05", J.BG_L2_WAIT_MAX_ENV: "10"}), \
                mock.patch.object(session, "_l2_ledger_row", side_effect=ledger):
            row = session._wait_for_l2_active()
        self.assertEqual("active", row["outcome"], msg=str(row))
        self.assertEqual(["partial_l3", "partial_l3", "active"], list(row["states"]))
        self.assertGreaterEqual(float(row["waited_ms"]), 70.0, msg=str(row))
        self.assertEqual(10.0, float(row["max_s"]))
        self.assertEqual("", row["reason"])

    def test_a_card_that_never_left_is_not_held_at_all(self) -> None:
        tmp = self.state_dir()
        session = self.learner(tmp)

        def ledger(base_url: str) -> Dict[str, Any]:
            return {"state": "active", "reachable": True, "reason": ""}

        with pinned_env(**{J.BG_L2_WAIT_POLL_ENV: "0.05", J.BG_L2_WAIT_MAX_ENV: "10"}), \
                mock.patch.object(session, "_l2_ledger_row", side_effect=ledger):
            row = session._wait_for_l2_active()
        self.assertEqual("already_active", row["outcome"], msg=str(row))
        self.assertEqual(["active"], list(row["states"]))

    def test_a_server_without_a_ledger_is_never_waited_on(self) -> None:
        tmp = self.state_dir()
        session = self.learner(tmp)
        asked: List[str] = []

        def ledger(base_url: str) -> Dict[str, Any]:
            asked.append(base_url)
            return {"state": "", "reachable": False,
                    "reason": "no /v1/l2/status ledger (HTTP 404)"}

        with pinned_env(**{J.BG_L2_WAIT_POLL_ENV: "0.05", J.BG_L2_WAIT_MAX_ENV: "10"}), \
                mock.patch.object(session, "_l2_ledger_row", side_effect=ledger):
            row = session._wait_for_l2_active()
        self.assertEqual("not_waiting", row["outcome"], msg=str(row))
        self.assertEqual(1, len(asked), "one read is enough to know nobody is home")
        self.assertIn("HTTP 404", str(row["reason"]))

    def test_nothing_is_asked_when_no_lesson_is_coming(self) -> None:
        tmp = self.state_dir()
        quiet = self.learner(tmp, llm_base_url="")
        with mock.patch.object(quiet, "_l2_ledger_row") as probe:
            row = quiet._wait_for_l2_active()
        self.assertEqual("no_llm_endpoint", row["outcome"], msg=str(row))
        self.assertEqual(0, probe.call_count)
        inline = self.learner(tmp, distill_mode="off")
        with mock.patch.object(inline, "_l2_ledger_row") as probe:
            held = inline._wait_for_l2_active()
        self.assertEqual("distill_off", held["outcome"], msg=str(held))
        self.assertEqual(0, probe.call_count, "a lesson that will not run is not de-conflicted")

    def test_the_hold_is_bounded_and_says_what_it_was_waiting_for(self) -> None:
        tmp = self.state_dir()
        session = self.learner(tmp)

        def ledger(base_url: str) -> Dict[str, Any]:
            return {"state": "partial_l3", "reachable": True, "reason": ""}

        with pinned_env(**{J.BG_L2_WAIT_POLL_ENV: "0.05", J.BG_L2_WAIT_MAX_ENV: "0.2"}), \
                mock.patch.object(session, "_l2_ledger_row", side_effect=ledger):
            row = session._wait_for_l2_active()
        self.assertEqual("timeout", row["outcome"], msg=str(row))
        self.assertEqual(0.2, float(row["max_s"]))
        self.assertIn("partial_l3", str(row["reason"]))
        self.assertGreaterEqual(float(row["waited_ms"]), 200.0, msg=str(row))
        self.assertLess(float(row["waited_ms"]), 1500.0, "a courtesy wait, not a lease")

    def test_the_learner_waits_before_it_pays_for_the_first_lesson(self) -> None:
        """The order is the whole fix: ledger first, then the chat call."""
        tmp = self.state_dir()
        session = self.learner(tmp, bg_evolve_max_steps=0, bg_evolve_budget_s=0.0)
        script = ["partial_l3", "active"]
        order: List[str] = []

        def ledger(base_url: str) -> Dict[str, Any]:
            state = script[min(len(order), len(script) - 1)]
            order.append(f"l2_{len(order)}")
            return {"state": state, "reachable": True, "reason": ""}

        def lesson(*args: Any, **kw: Any) -> "tuple[Any, Dict[str, Any]]":
            order.append("lesson")
            session._recipe_row = {"source": "cache"}
            return None, {}

        notes: List[str] = []
        session._bg_row["state"] = "running"
        with pinned_env(**{J.BG_L2_WAIT_POLL_ENV: "0.05", J.BG_L2_WAIT_MAX_ENV: "10"}), \
                mock.patch.object(session, "_l2_ledger_row", side_effect=ledger), \
                mock.patch.object(session, "resolve_recipe_pair", side_effect=lesson), \
                mock.patch.object(session, "_note",
                                  side_effect=lambda text: notes.append(str(text))):
            session._background_loop()
        self.assertEqual(["l2_0", "l2_1", "lesson"], order,
                         "the chat call may not precede the ledger read")
        self.assertEqual("max_steps", session._bg_row["state"])
        held = dict(session._recipe_row.get("l2_wait") or {})
        self.assertEqual("active", held.get("outcome"), msg=str(session._recipe_row))
        self.assertEqual(["partial_l3", "active"], list(held.get("states") or []))
        self.assertTrue(
            any("the background learner held its first lesson call" in text for text in notes),
            msg=f"the hold must be visible in the turn notes: {notes!r}",
        )

    def test_a_lesson_that_cannot_be_reached_never_bites_the_loop(self) -> None:
        tmp = self.state_dir()
        session = self.learner(tmp, bg_evolve_max_steps=0, bg_evolve_budget_s=0.0)

        def lesson(*args: Any, **kw: Any) -> "tuple[Any, Dict[str, Any]]":
            raise LessonUnavailable("no vessel")

        session._bg_row["state"] = "running"
        with mock.patch.object(session, "_wait_for_l2_active", return_value={
                "outcome": "no_llm_endpoint", "waited_ms": 0.0, "states": [],
                "max_s": 0.0, "reason": ""}), \
                mock.patch.object(session, "resolve_recipe_pair", side_effect=lesson):
            session._background_loop()
        self.assertEqual("error", session._bg_row["state"])
        self.assertIn("LessonUnavailable", str(session._bg_row["reason"]))


class ResidentLearnerHygieneTest(PoolPipeTestCase):
    """A resident worker keeps answering the pipe, and the idle clock waits for it.

    Both halves were measured on the real box: a ``keep_open`` worker parked its
    reader for the whole ``bg_grace_s`` window right after ``done``, so
    ``bg_evolve_status`` went unanswered for 20 s; and the idle watchdog then
    fired while the learner was still maturing the fork, throwing a graduation
    away between two chunks.
    """

    def ask_timed(self, worker: Any, row: Dict[str, Any], want: str,
                  *, timeout: float = 30.0) -> "tuple[Dict[str, Any], float]":
        """One command, and how long its reply took -- the grace window is a claim."""
        target = len(by_name(worker.events, want)) + 1
        started = time.monotonic()
        worker.send(row)
        while time.monotonic() - started < float(timeout):
            worker.pump(0.05)
            rows = by_name(worker.events, want)
            if len(rows) >= target:
                return rows[-1], time.monotonic() - started
        raise AssertionError(f"no {want} reply within {timeout}s: {worker.events!r}")

    def test_a_resident_worker_goes_straight_back_to_the_pipe(self) -> None:
        learner = LearnerStub()
        started = time.monotonic()
        status = W._mature(learner, bg_grace_s=8.0, keep_open=True)
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 1.0, msg=f"a resident worker blocked for {elapsed:.3f}s")
        self.assertIs(True, status.get("running"), msg=str(status))
        self.assertEqual(1, learner.starts)
        self.assertEqual(0, learner.yields, "a resident learner is not paused yet")

    def test_a_worker_that_is_leaving_still_gets_its_grace_window(self) -> None:
        learner = LearnerStub()
        started = time.monotonic()
        status = W._mature(learner, bg_grace_s=0.2, keep_open=False)
        elapsed = time.monotonic() - started
        self.assertGreaterEqual(elapsed, 0.2, msg=f"the grace window vanished: {elapsed:.3f}s")
        self.assertEqual(1, learner.yields, "leaving must pause at a step boundary")
        self.assertIs(False, status.get("running"), msg=str(status))

    def test_no_learner_means_no_window_to_sit_in(self) -> None:
        self.assertEqual({}, W._mature(None, bg_grace_s=5.0, keep_open=True))
        self.assertEqual({}, W._mature(None, bg_grace_s=5.0, keep_open=False))

    def test_a_maturing_fork_holds_the_idle_window_shut_and_stays_answerable(self) -> None:
        tmp = self.state_dir()
        growing = {
            "evolve_strategy": J.STRATEGY_BACKGROUND,
            "bg_evolve_target_cos": 0.995,
            "bg_evolve_target_pooled": 0.995,
            # measured on this box: the tiny scene spends ~40 steps/s and its
            # cos_cond is still climbing at 6 s, so a 5 s budget keeps the fork
            # maturing across the whole idle window -- the window the old
            # watchdog used to execute it inside
            "bg_evolve_max_steps": 100000,
            "bg_evolve_budget_s": 5.0,
        }
        idle_exit_s = 2.0
        watch_cmd = W.BG_EVOLVE_STATUS + W.OK_SUFFIX
        # a host-only turn: no vessel, no lesson, no adapter, so nothing here
        # depends on a server that is not part of this test
        with pinned_env(**{name: None for name in (
                "XMOE_RW_DISTILL_MODE", "XMOE_RW_ADAPTER_MODE",
                "XMOE_RW_LLM_BASE_URL", "XMOE_RW_LLM_MODEL")}):
            worker = self.resident(unet_loader=tiny_unet_loader, poll_s=0.05,
                                   idle_exit_s=idle_exit_s, bg_grace_s=8.0)
            worker.send(cmd_row(tmp, W.PRE_EVOLVE,
                                hidden_pre_path=str(npy_file(tmp, rows=16, seed=4)),
                                prompt="a red fox at dusk",
                                bootstrap_prompts=["snow on a tin roof"], **growing))
            self.assertTrue(worker.await_event(W.ACCEPTED_EVENT, timeout=120.0),
                            msg=str(worker.events))
            worker.send(cmd_row(tmp, W.FINALIZE_AND_RENDER, prompt="a red fox at dusk",
                                h_post_path=str(npy_file(tmp, rows=6, seed=9)),
                                out_png=str(tmp / "one.png"), keep_open=True, **growing))
            self.assertTrue(worker.await_event(W.DONE_EVENT, timeout=240.0),
                            msg=str(worker.events))
            self.assertTrue(worker.thread.is_alive(), "keep_open must not close the worker")

            # 1) the reader is back at once: the watch is answered well inside the
            #    8 s grace window the old code blocked the pipe for -- and the
            #    answer says the learner is already maturing
            probe, waited = self.ask_timed(worker, cmd_row(tmp, W.BG_EVOLVE_STATUS),
                                           watch_cmd, timeout=10.0)
            self.assertLessEqual(waited, 3.0,
                                 msg=f"bg_evolve_status took {waited:.2f}s behind the draw")
            self.assertTrue(bool(probe.get("running")),
                            msg=f"the learner must work the moment the picture ships: {probe!r}")
            seen_running = True
            watched_at = time.monotonic()

            # 2) the fork must outlive idle_exit_s.  A monitor that only ever
            #    reads -- never a real turn -- holds the pipe open past the
            #    second the old clock fired, and is still answered in ms
            idle: List[Dict[str, Any]] = []
            while time.monotonic() < watched_at + idle_exit_s + 1.0:
                worker.pump(0.1)
                idle = by_name(worker.events, IDLE_EVENT)
                self.assertFalse(idle, msg=f"the idle clock fired while learning: {idle!r}")
            probe, waited = self.ask_timed(worker, cmd_row(tmp, W.BG_EVOLVE_STATUS),
                                           watch_cmd, timeout=10.0)
            self.assertLessEqual(waited, 3.0,
                                 msg=f"the watch went quiet mid-maturation: {waited:.2f}s")
            self.assertTrue(
                bool(probe.get("running")),
                msg=f"a maturing fork must outlive idle_exit_s={idle_exit_s} s: {probe!r}",
            )
            self.assertGreaterEqual(int(probe.get("steps") or 0), 1,
                                    msg=f"a maturing fork must have spent steps: {probe!r}")

            # 3) the same monitor then reads until the learner settles on its own
            #    budget, and never watches it get executed for being busy
            stopped_at = 0.0
            deadline = time.monotonic() + 120.0
            while not stopped_at and time.monotonic() < deadline:
                probe, _ = self.ask_timed(worker, cmd_row(tmp, W.BG_EVOLVE_STATUS),
                                          watch_cmd)
                idle = by_name(worker.events, IDLE_EVENT)
                self.assertFalse(idle, msg=f"the idle clock fired while learning: {idle!r}")
                if not bool(probe.get("running")):
                    stopped_at = time.monotonic()
                else:
                    worker.pump(0.2)
            self.assertTrue(stopped_at, msg=f"the learner never settled: {probe!r}")

            # 4) the window reopens from the moment the learner stops, so an idle
            #    worker still walks away -- just not in the middle of a graduation
            self.assertTrue(worker.await_event(IDLE_EVENT, timeout=60.0),
                            msg=str(worker.events))
            idle_time = time.monotonic()
            gap = idle_time - stopped_at
            self.assertGreaterEqual(gap, idle_exit_s - 0.5,
                                    msg=f"idle fired {gap:.2f}s after the learner stopped")
            self.assertLessEqual(gap, idle_exit_s + 4.0, msg=f"idle took {gap:.2f}s to fire")
            idle = by_name(worker.events, IDLE_EVENT)[0]
            self.assertEqual("rendered", str(idle["state"]), msg=str(idle))
            self.assertIn(f"idle for more than {idle_exit_s} s", str(idle["reason"]))
            self.assertGreaterEqual(int(idle["bg_evolve_steps"]), 1, msg=str(idle))
            self.assertNotEqual("running", str(idle["bg_evolve_state"]), msg=str(idle))
            self.assertEqual([], by_name(worker.events, W.ERROR_EVENT), msg=str(worker.events))
            self.assertEqual(PNG_MAGIC, (tmp / "one.png").read_bytes()[: len(PNG_MAGIC)])
            worker.close_write()
            self.assertTrue(worker.join(timeout=90.0), msg="an idle worker must reap cleanly")
            self.assertEqual([0], worker.codes)


if __name__ == "__main__":
    unittest.main()
