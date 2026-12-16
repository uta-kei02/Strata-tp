"""The model writes its own adapter, grades it in a child, then never pays again.

Commit 26 gives the synthesis path a fourth kind of knowledge: instead of a
human hand-editing the noise table, the ADM row and the latent scaling factor
for every new checkpoint dialect, the running LLM is shown a *header-only*
portrait of the file and answers with one python file.  That file is then:

* gated by an AST that refuses every import but math / typing / torch / numpy
  and every call that could touch a file, a socket or the interpreter;
* executed in a **separate interpreter** with no CUDA, a timeout, and a
  synthetic input set, so a wrong answer costs a child process and never the
  mother vessel;
* handed back to the LLM for a repair when either gate refuses it;
* committed to ``<state_dir>/adapters/<fingerprint>/`` only once it passes, and
  reused from there for free.

Everything below runs with ``CUDA_VISIBLE_DEVICES=""``: no card, no download,
no real checkpoint on disk.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import torch
from safetensors.torch import save_file

from xmoe_rw import adapter_synth as A
from xmoe_rw import jit_synthesis as J
from xmoe_rw.jit_synthesis import (
    JitSynthesisConfig,
    JitSynthesisError,
    JitSynthesisSession,
)

#: an adapter that satisfies every clause of the contract; the good answer the
#: mock model gives on its third try
GOOD_BODY = '''
def describe_model(header_summary):
    return {
        "architecture": "sdxl",
        "in_channels": 4,
        "vae_down_factor": 8,
        "vae_scaling_factor": 0.13025,
        "ctx_dim": 2048,
        "pooled_dim": 1280,
        "time_ids_dim": 6,
        "value_range": "tanh",
    }


def make_schedule(num_steps, total_timesteps=1000):
    lowest = math.sqrt(0.00085)
    highest = math.sqrt(0.012)
    table = []
    prod = 1.0
    last = int(total_timesteps) - 1
    for index in range(int(total_timesteps)):
        point = float(index) / float(last) if last > 0 else 0.0
        beta = (lowest + (highest - lowest) * point) ** 2
        prod = prod * (1.0 - beta)
        table.append(prod)
    return table


def build_extra_cond(width, height, pooled):
    numbers = [[float(height), float(width), 0.0, 0.0, float(height), float(width)]]
    return {
        "text_embeds": pooled,
        "time_ids": torch.tensor(numbers, dtype=pooled.dtype),
    }


def normalize_latent_for_vae(latents, scaling_factor):
    return latents / scaling_factor
'''
GOOD = "import math\nimport torch\n\nADAPTER_API_VERSION = 1\n\n\n" + GOOD_BODY

#: passes the AST gate but not the graded run: an alpha-bar table that climbs
BROKEN_SCHEDULE = GOOD.replace(
    "        table.append(prod)",
    "        table.append(0.5 * (float(index) + 1.0))",
)
#: the first answer a nervous model gives: it reaches for the filesystem
DANGEROUS = "import os\n\nADAPTER_API_VERSION = 1\n\n\ndef helper(path):\n" \
            "    return os.path.join(path, 'x')\n"


def tiny_checkpoint(tmp: Path, name: str = "tiny-sdxl.safetensors") -> Path:
    """A four-tensor safetensors file with real SDXL component names."""
    path = tmp / name
    save_file(
        {
            "conditioner.embedders.0.transformer.text_model.embeddings."
            "token_embedding.weight": torch.zeros(1, 768),
            "conditioner.embedders.1.model.token_embedding.weight": torch.zeros(1, 1280),
            "model.diffusion_model.input_blocks.0.0.weight": torch.zeros(4, 4, 3, 3),
            "first_stage_model.decoder.conv_out.weight": torch.zeros(3, 3, 3, 3),
        },
        str(path),
    )
    return path


class ScriptedLlm:
    """A model that answers in order, and says so when it ran out of answers."""

    def __init__(self, answers: List[str]) -> None:
        self.answers = list(answers)
        self.calls = 0

    def __call__(self, messages: Any) -> str:
        self.calls += 1
        if self.calls > len(self.answers):
            raise AssertionError(f"the model was asked {self.calls} times, "
                                 f"only {len(self.answers)} answers were scripted")
        return self.answers[self.calls - 1]


class AdapterTestCase(unittest.TestCase):
    def workspace(self) -> Path:
        root = Path(tempfile.mkdtemp(prefix="xmoe-adapter-"))
        self.addCleanup(shutil.rmtree, root, True)
        return root


class LintGateTest(AdapterTestCase):
    def test_every_way_out_of_the_sandbox_is_refused(self) -> None:
        for label, source in (
            ("import os", "import os\n"),
            ("import subprocess", "import subprocess\n"),
            ("import socket", "import socket\n"),
            ("call open()", "def f():\n    return open('x')\n"),
            ("call exec()", "def f(s):\n    return exec(s)\n"),
            ("call eval()", "def f(s):\n    return eval(s)\n"),
            ("call getattr()", "def f(a):\n    return getattr(a, 'x')\n"),
            ("call __import__()", "def f(n):\n    return __import__(n)\n"),
        ):
            row = A.lint_adapter(source)
            self.assertFalse(row["ok"], msg=f"the gate accepted {label}")
            self.assertTrue(row["errors"], msg=f"no reason given for {label}")

    def test_the_allowed_imports_pass_and_numpy_is_not_a_reason(self) -> None:
        allowed = GOOD.replace("import math\nimport torch\n", "")
        for extra in (
            "import math\nimport torch\n",
            "import math\nimport numpy\n",
            "from typing import Dict\nimport math\nimport torch\n",
            "import xmoe_rw.loaders.sdxl_runtime as R\nimport math\nimport torch\n",
        ):
            row = A.lint_adapter(extra + allowed)
            self.assertTrue(row["ok"], msg=f"{extra!r}: {row['errors']}")

    def test_a_missing_hook_is_named(self) -> None:
        row = A.lint_adapter("ADAPTER_API_VERSION = 1\n\n\ndef describe_model(h):\n    return {}\n")
        self.assertFalse(row["ok"])
        joined = " ".join(row["errors"])
        for hook in ("make_schedule", "build_extra_cond", "normalize_latent_for_vae"):
            self.assertIn(hook, joined)


class HeaderPortraitTest(AdapterTestCase):
    def test_the_portrait_is_read_from_the_header_alone(self) -> None:
        tmp = self.workspace()
        ckpt = tiny_checkpoint(tmp)
        started = time.perf_counter()
        summary = A.inspect_checkpoint_summary(ckpt)
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 5.0, "a header read must not become a payload read")
        # JSON-safe: the whole portrait is what gets handed to the model
        json.dumps(summary, sort_keys=True)
        self.assertEqual(16, len(str(summary["fingerprint"]).split("-")[-1]))
        self.assertEqual(4, int(summary["n_tensors"]))
        self.assertEqual(
            {"clip_l": 1, "clip_open_clip": 1, "unet": 1, "vae": 1},
            dict(summary["components"]),
        )
        self.assertEqual("model.diffusion_model.", str(summary["unet_prefix"]))
        self.assertEqual("tiny-sdxl.safetensors", str(summary["checkpoint_name"]))
        self.assertEqual(int(ckpt.stat().st_size), int(summary["file_size_bytes"]))
        # the same file always means the same fingerprint, and a different one
        # never does
        self.assertEqual(str(summary["fingerprint"]), A.checkpoint_fingerprint(ckpt))
        other = tmp / "other.safetensors"
        save_file(
            {
                "model.diffusion_model.input_blocks.0.0.weight": torch.zeros(4, 4, 5, 5),
                "first_stage_model.decoder.conv_out.weight": torch.zeros(3, 3, 3, 3),
            },
            str(other),
        )
        self.assertNotEqual(
            str(summary["fingerprint"]), str(A.inspect_checkpoint_summary(other)["fingerprint"])
        )


class SelfRepairTest(AdapterTestCase):
    def test_dangerous_then_broken_then_good_lands_verified_in_the_cache(self) -> None:
        tmp = self.workspace()
        ckpt = tiny_checkpoint(tmp)
        state = tmp / "state"
        llm = ScriptedLlm([DANGEROUS, BROKEN_SCHEDULE, GOOD])
        answer = A.solve_adapter(ckpt, state, mode="auto", llm_fn=llm)
        row = answer["row"]
        self.assertTrue(bool(row["used"]), msg=str(row["attempts"]))
        self.assertEqual(A.SOURCE_SYNTHESIZED, row["source"])
        self.assertEqual(3, int(row["llm_calls"]))
        self.assertEqual(2, int(row["repair_rounds"]))
        self.assertEqual("sdxl", row["architecture"])
        self.assertEqual(3, llm.calls)
        stages = [str(item["stage"]) for item in row["attempts"]]
        self.assertEqual(["cache", "lint", "isolated"], stages)
        # every refusal is quoted back to the model, in order
        first = str(row["attempts"][1]["errors"][0])
        self.assertIn("os", first)
        second = str(row["attempts"][2]["errors"][0])
        self.assertIn("schedule", second)
        self.assertIn("outside (0, 1]", second)

        paths = A.cache_paths(state, str(row["fingerprint"]))
        self.assertTrue(Path(paths["code"]).is_file())
        meta = json.loads(Path(paths["meta"]).read_text(encoding="utf-8"))
        self.assertEqual(str(row["fingerprint"]), meta["fingerprint"])
        self.assertEqual(2, int(meta["repair_rounds"]))
        self.assertEqual(str(row["code_sha256"]), meta["code_sha256"])
        self.assertEqual(int(A.ADAPTER_API_VERSION), int(meta["api_version"]))
        self.assertTrue(bool(meta["verified_at"]))
        self.assertTrue(meta["checks"], "the graded checks must be kept")

    def test_the_handle_revalidates_every_answer_it_is_given(self) -> None:
        tmp = self.workspace()
        ckpt = tiny_checkpoint(tmp)
        answer = A.solve_adapter(ckpt, tmp / "state", mode="auto",
                                 llm_fn=ScriptedLlm([GOOD]))
        handle = answer["handle"]
        self.assertIsNotNone(handle)
        self.assertEqual(8, handle.vae_down_factor())
        self.assertAlmostEqual(0.13025, float(handle.vae_scaling_factor()), places=8)
        self.assertEqual("tanh", handle.value_range())
        table = handle.schedule(4)
        self.assertEqual(1000, len(table))
        self.assertLess(table[0], 1.0)
        self.assertGreater(table[-1], 0.0)
        self.assertLess(table[-1], table[0])
        pooled = torch.zeros(1, 1280, dtype=torch.bfloat16)
        extra = handle.extra_cond(1024, 1024, pooled, time_ids_dim=1536)
        self.assertEqual((1, 1280), tuple(extra["text_embeds"].shape))
        self.assertEqual((1, 1536), tuple(extra["time_ids"].shape))
        for name, tensor in extra.items():
            self.assertEqual(pooled.dtype, tensor.dtype, msg=name)
            self.assertEqual(pooled.device, tensor.device, msg=name)
        latents = torch.ones(1, 4, 8, 8)
        got = float(handle.normalize_latents(latents)[0, 0, 0, 0])
        self.assertAlmostEqual(1.0 / 0.13025, got, places=5)


class CacheReuseTest(AdapterTestCase):
    def test_the_second_turn_costs_no_llm_call_at_all(self) -> None:
        tmp = self.workspace()
        ckpt = tiny_checkpoint(tmp)
        state = tmp / "state"
        first = A.solve_adapter(ckpt, state, mode="auto", llm_fn=ScriptedLlm([GOOD]))
        self.assertTrue(bool(first["row"]["used"]))
        second = A.solve_adapter(ckpt, state, mode="auto", llm_fn=ScriptedLlm([]))
        row = second["row"]
        self.assertEqual(0, int(row["llm_calls"]))
        self.assertEqual(A.SOURCE_CACHE, row["source"])
        self.assertTrue(bool(row["used"]))
        self.assertEqual(str(first["row"]["fingerprint"]), str(row["fingerprint"]))
        self.assertEqual(str(first["row"]["path"]), str(row["path"]))
        self.assertEqual(0, int(row["repair_rounds"]))
        self.assertEqual("sdxl", row["architecture"])
        # the cached file still drives the sampler
        self.assertEqual(1000, len(second["handle"].schedule(4)))

    def test_a_cache_written_by_hand_is_rejected_until_it_lints(self) -> None:
        tmp = self.workspace()
        ckpt = tiny_checkpoint(tmp)
        state = tmp / "state"
        summary = A.inspect_checkpoint_summary(ckpt)
        fingerprint = str(summary["fingerprint"])
        paths = A.cache_paths(state, fingerprint)
        Path(paths["code"]).parent.mkdir(parents=True, exist_ok=True)
        Path(paths["code"]).write_text("import os\nprint(os.getcwd())\n", encoding="utf-8")
        Path(paths["meta"]).write_text(json.dumps({"code_sha256": "deadbeef"}), encoding="utf-8")
        cached = A.read_cached_adapter(state, fingerprint)
        self.assertFalse(bool(cached["ok"]))
        self.assertTrue(str(cached["reason"]))
        llm = ScriptedLlm([GOOD])
        answer = A.solve_adapter(ckpt, state, mode="auto", llm_fn=llm)
        self.assertEqual(A.SOURCE_SYNTHESIZED, answer["row"]["source"])
        self.assertEqual(1, llm.calls)


class ModeTest(AdapterTestCase):
    def test_off_never_asks_and_require_refuses_what_auto_forgives(self) -> None:
        tmp = self.workspace()
        ckpt = tiny_checkpoint(tmp)
        llm = ScriptedLlm([])
        off = A.solve_adapter(ckpt, tmp / "state", mode="off", llm_fn=llm)
        self.assertIsNone(off["handle"])
        self.assertEqual(A.SOURCE_BUILTIN, off["row"]["source"])
        self.assertEqual(0, int(off["row"]["llm_calls"]))

        missing = str(tmp / "nothing-here.safetensors")
        auto = A.solve_adapter(missing, tmp / "state", mode="auto", llm_fn=llm)
        self.assertIsNone(auto["handle"])
        self.assertTrue(str(auto["row"]["error"]))

        with self.assertRaises(A.AdapterSynthError):
            A.solve_adapter(missing, tmp / "state", mode="require", llm_fn=llm)
        self.assertEqual(0, llm.calls)

        with self.assertRaises(A.AdapterSynthError):
            A.solve_adapter(ckpt, tmp / "state", mode="sometimes", llm_fn=llm)

    def test_a_model_that_never_delivers_falls_back_with_its_reason(self) -> None:
        tmp = self.workspace()
        ckpt = tiny_checkpoint(tmp)
        llm = ScriptedLlm([DANGEROUS, DANGEROUS, DANGEROUS, DANGEROUS])
        answer = A.solve_adapter(ckpt, tmp / "state", mode="auto", llm_fn=llm)
        row = answer["row"]
        self.assertIsNone(answer["handle"])
        self.assertFalse(bool(row["used"]))
        self.assertEqual(A.SOURCE_BUILTIN, row["source"])
        self.assertEqual(4, int(row["llm_calls"]))  # max_repair_rounds=3 -> 4 tries
        self.assertTrue(str(row["error"]))
        self.assertEqual(4, len([item for item in row["attempts"] if item["stage"] == "lint"]))
        # require raises the same exhaustion instead of drawing quietly
        with self.assertRaises(A.AdapterSynthError):
            A.solve_adapter(ckpt, tmp / "state", mode="require", llm_fn=ScriptedLlm(
                [DANGEROUS] * 4))


class JitConfigWiringTest(AdapterTestCase):
    def test_the_four_settings_are_read_out_of_a_request(self) -> None:
        cfg = JitSynthesisConfig.from_mapping(
            {
                "adapter_mode": "AUTO",
                "llm_base_url": "http://127.0.0.1:8002/v1",
                "llm_model": "iq3_s",
                "adapter_max_repairs": 1,
            }
        )
        self.assertEqual("auto", cfg.adapter_mode)
        self.assertEqual("http://127.0.0.1:8002/v1", cfg.llm_base_url)
        self.assertEqual("iq3_s", cfg.llm_model)
        self.assertEqual(1, int(cfg.adapter_max_repairs))
        self.assertEqual("auto", cfg.adapter_mode_choice())

    def test_an_empty_mode_asks_the_environment_and_bad_values_are_refused(self) -> None:
        self.assertEqual("off", JitSynthesisConfig().adapter_mode_choice())
        with mock.patch.dict(J.os.environ, {J.ADAPTER_MODE_ENV: " Require "}):
            self.assertEqual("require", JitSynthesisConfig().adapter_mode_choice())
        with mock.patch.dict(J.os.environ, {J.ADAPTER_MODE_ENV: "magic"}):
            with self.assertRaises(JitSynthesisError):
                JitSynthesisConfig().adapter_mode_choice()
        # an explicit field still beats the environment
        with mock.patch.dict(J.os.environ, {J.ADAPTER_MODE_ENV: "require"}):
            self.assertEqual("off", JitSynthesisConfig(adapter_mode="off").adapter_mode_choice())
        with self.assertRaises(JitSynthesisError):
            JitSynthesisConfig(adapter_mode="magic")
        with self.assertRaises(JitSynthesisError):
            JitSynthesisConfig(adapter_max_repairs=-1)
        # the LLM settings come from the environment when a request leaves them blank
        with mock.patch.dict(
            J.os.environ,
            {J.LLM_BASE_URL_ENV: "http://127.0.0.1:8002/v1", J.LLM_MODEL_ENV: "iq3_s"},
        ):
            resolved = JitSynthesisConfig().resolved()
            self.assertEqual("http://127.0.0.1:8002/v1", resolved.llm_base_url)
            self.assertEqual("iq3_s", resolved.llm_model)


class RenderUsesTheGeneratedFileTest(AdapterTestCase):
    """The whole point: a synthesized file, not a human, drives stage B."""

    def config(self, tmp: Path, **kw: Any) -> JitSynthesisConfig:
        base: Dict[str, Any] = {
            "device": "cpu",
            "dtype": "auto",
            "anchor_dim": 32,
            "rank": 2,
            "prompt_dim": 24,
            "n_prompt_tokens": 77,
            "pooled_dim": 1280,
            "n_latents": 4,
            "latent_dim": 16,
            "heads": 2,
            "seed": 7,
            "cold_experts": ((0, 0), (1, 3)),
            "teacher": "synthetic",
            "bootstrap_steps": 8,
            "evolve_steps": 2,
            "finish_steps": 2,
            "width": 32,
            "height": 32,
            "steps": 2,
            "decode_vae": False,
            "rw_state_dir": str(tmp),
        }
        base.update(kw)
        return JitSynthesisConfig(**base)

    @staticmethod
    def unet_loader(checkpoint: str, *, device: str, dtype: Any):
        from xmoe_rw.loaders import sdxl_runtime as R

        spec = R.tiny_unet_spec(channels=(8, 16), context_dim=24, emb_dim=0)
        model = R.build_unet_from_spec(spec, heads=2).to(device, dtype)
        from types import SimpleNamespace

        return SimpleNamespace(model=model, spec=spec, n_tensors=0, weight_bytes=0)

    def run_turn(self, session: JitSynthesisSession, tmp: Path) -> Dict[str, Any]:
        session.start_pre_evolve(
            torch.randn(16, 32, generator=torch.Generator().manual_seed(5)),
            "a red fox at dusk",
            threaded=False,
        )
        session.finish_evolve(
            torch.randn(6, 32, generator=torch.Generator().manual_seed(9)),
            "a red fox at dusk",
        )
        report = session.render(out_png=str(tmp / "drawn.png"))
        self.assertTrue(bool(report["png"]["ok"]), msg=str(report["png"]))
        return report

    def test_auto_mode_draws_with_the_generated_schedule_and_adm_row(self) -> None:
        tmp = self.workspace()
        ckpt = tiny_checkpoint(tmp)
        llm = ScriptedLlm([DANGEROUS, "```python\n" + GOOD + "\n```"])
        session = JitSynthesisSession(
            self.config(tmp, checkpoint=str(ckpt), adapter_mode="auto"),
            unet_loader=self.unet_loader,
            adapter_llm_fn=llm,
        )
        hits = {"schedule": 0, "extra_cond": 0}
        real_schedule = A.AdapterHandle.schedule
        real_extra = A.AdapterHandle.extra_cond

        def spy_schedule(self, *args: Any, **kwargs: Any) -> Any:
            hits["schedule"] += 1
            return real_schedule(self, *args, **kwargs)

        def spy_extra(self, *args: Any, **kwargs: Any) -> Any:
            hits["extra_cond"] += 1
            return real_extra(self, *args, **kwargs)

        with mock.patch.object(A.AdapterHandle, "schedule", spy_schedule), mock.patch.object(
            A.AdapterHandle, "extra_cond", spy_extra
        ):
            report = self.run_turn(session, tmp)
        render = report["render"]
        self.assertEqual(1, hits["schedule"], "the noise table must come from the file")
        self.assertEqual(2, hits["extra_cond"], "both ADM rows must come from the file")
        self.assertEqual("builtin", render["vae_latent_norm"])

        used = render["adapter"]
        self.assertTrue(bool(used["used"]))
        self.assertEqual(A.SOURCE_SYNTHESIZED, used["source"])
        self.assertEqual(1, int(used["repair_rounds"]))
        self.assertEqual("sdxl", used["architecture"])
        self.assertEqual(str(used["fingerprint"]), str(A.checkpoint_fingerprint(ckpt)))
        self.assertEqual(
            str(A.cache_paths(tmp / "", str(used["fingerprint"]))["code"]),
            str(used["path"]),
        )
        self.assertTrue(Path(str(used["path"])).is_file())
        # the repair loop ran, and the fenced answer was unwrapped
        self.assertEqual(2, llm.calls)
        # memoised: a second draw asks the model nothing and re-solves nothing
        with mock.patch.object(A.AdapterHandle, "extra_cond", spy_extra):
            session.render(out_png=str(tmp / "again.png"))
        self.assertEqual(2, llm.calls)

    def test_auto_mode_falls_back_to_the_builtin_answers_with_a_note(self) -> None:
        tmp = self.workspace()
        ckpt = tiny_checkpoint(tmp)
        llm = ScriptedLlm([DANGEROUS] * 4)
        session = JitSynthesisSession(
            self.config(tmp, checkpoint=str(ckpt), adapter_mode="auto"),
            unet_loader=self.unet_loader,
            adapter_llm_fn=llm,
        )
        hits = {"schedule": 0, "extra_cond": 0}
        real_schedule = A.AdapterHandle.schedule
        real_extra = A.AdapterHandle.extra_cond

        def spy_schedule(self, *args: Any, **kwargs: Any) -> Any:
            hits["schedule"] += 1
            return real_schedule(self, *args, **kwargs)

        def spy_extra(self, *args: Any, **kwargs: Any) -> Any:
            hits["extra_cond"] += 1
            return real_extra(self, *args, **kwargs)

        with mock.patch.object(A.AdapterHandle, "schedule", spy_schedule), mock.patch.object(
            A.AdapterHandle, "extra_cond", spy_extra
        ):
            report = self.run_turn(session, tmp)
        render = report["render"]
        self.assertEqual(0, hits["schedule"])
        self.assertEqual(0, hits["extra_cond"])
        self.assertFalse(bool(render["adapter"]["used"]))
        self.assertEqual(A.SOURCE_BUILTIN, render["adapter"]["source"])
        self.assertEqual("builtin", render["vae_latent_norm"])
        notes = " | ".join(str(item) for item in report["notes"])
        self.assertIn("built-in SDXL answers", notes)

    def test_off_mode_is_the_unchanged_path_and_never_touches_the_llm(self) -> None:
        tmp = self.workspace()
        ckpt = tiny_checkpoint(tmp)
        session = JitSynthesisSession(
            self.config(tmp, checkpoint=str(ckpt)),
            unet_loader=self.unet_loader,
            adapter_llm_fn=ScriptedLlm([]),
        )
        report = self.run_turn(session, tmp)
        render = report["render"]
        self.assertFalse(bool(render["adapter"]["used"]))
        self.assertEqual(A.SOURCE_BUILTIN, render["adapter"]["source"])
        self.assertEqual("", str(render["adapter"]["fingerprint"]))
        self.assertFalse((tmp / A.ADAPTER_DIR_NAME).exists())


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
