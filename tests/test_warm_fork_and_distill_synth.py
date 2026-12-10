"""A fork grown from an expert that *actually fired*, taught by a lesson it wrote.

Two promises live here.  The first is parentage: a learning fork should inherit
the shape of the expert the vessel really routed to on the 5070 -- the one that
fired, and if it rode back to the 2080 Ti in the same window, the ``L2-L1``
promotion band -- and never a cold slot that merely happened to be listed.  The
second is pedagogy: the distillation rate, the loss and the progress doctor are
no longer hand-tuned per architecture but *authored by the running model*, gated
by an AST, graded in a separate interpreter, and only then trusted.

Covered:

* ``start_pre_evolve(warm_experts=...)`` picks the busiest fired host, records
  ``fork_policy`` / ``origin_tier`` / ``fire_count`` / ``router_weight`` on the
  fork, and repeats them through ``pool_manifest.json``, a reload, and
  ``build_meta_map``;
* the parent's weights are a borrowed reference: no byte moves, no gradient
  attaches, and the tensor is not even relocated, across pre / finish / render
  and several learner chunks (copy-on-write);
* a request that names no fired expert keeps the old answer exactly -- cold
  slot, ``cold_legacy``, ``unknown`` tier, zero counts -- and a manifest
  written before these four keys still loads;
* ``rank_warm_experts`` orders by fire count, then router weight, then score,
  drops never-fired rows, honours ``top_k``, and reads every row shape the
  router can emit;
* ``lint_recipe`` refuses ``os`` / ``subprocess`` / ``open()`` / ``exec()`` /
  a missing hook / a wrong API version, and the isolated child refuses a
  detached loss, a rate outside (1e-8, 1.0] and an unknown diagnosis;
* the self-repair loop walks danger-import -> broken-loss -> good lesson,
  commits the winner to ``recipes/<fingerprint>/`` and then serves it from
  cache at zero LLM cost; ``auto`` falls back, ``require`` raises, ``off``
  never asks;
* end to end, ``distill_mode="auto"`` + ``background_after_clip`` graduates the
  fork at ``cos_cond >= 0.90`` and ``cos_pooled >= 0.90`` using the lesson the
  model wrote, on CPU.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_jit_synthesis_session import PNG_MAGIC, config, tap, tiny_unet_loader
from xmoe_rw import distill_synth as DS
from xmoe_rw.jit_synthesis import (
    _CONFIG_KINDS,
    ADAPTER_MODE_ENV,
    DISTILL_MODE_ENV,
    FORK_POLICY_ENV,
    JitSynthesisConfig,
    JitSynthesisError,
    JitSynthesisSession,
    STRATEGY_BACKGROUND,
)
from xmoe_rw.l2_fork_pool import (
    FORK_POLICY_COLD_LEGACY,
    FORK_POLICY_WARM_L2_L1,
    L2ForkPool,
    L2ForkPoolError,
    POOL_FORMAT,
    POOL_MANIFEST_FILENAME,
    STATE_FORKED,
    STATE_GATED_ACTIVE,
    STATE_MATURING,
    TIER_L1,
    TIER_L2,
    TIER_L2_L1,
    TIER_UNKNOWN,
    WARM_FORK_TOP_K,
    normalize_fork_policy,
    normalize_origin_tier,
    rank_warm_experts,
    warm_experts_from_rows,
)
from xmoe_rw.linguistic_rw import build_meta_map

# --------------------------------------------------------------------------- #
# the lesson the model writes, in the three shapes the loop must react to
# --------------------------------------------------------------------------- #
RECIPE_HEAD = "RECIPE_API_VERSION = 1\n"

PLAN_HOOK = '''

def plan_partial_opt(snapshot):
    return {
        "learning_rate": 3.0e-4,
        "max_grad_norm": 1.0,
        "weight_decay": 0.0,
        "optimizer": "adam",
        "schedule": "cosine",
        "warmup_steps": 2,
    }
'''

INIT_HOOK = '''

def init_bridge_from_pair(bank, train_slots, tap, target_cond, target_pooled, snapshot):
    return {"touched": len(list(train_slots))}
'''

LOSS_HOOK = '''

def _cos(a, b):
    a = a.reshape(a.shape[0], -1)
    b = b.reshape(b.shape[0], -1)
    num = (a * b).sum(dim=-1)
    den = a.norm(dim=-1) * b.norm(dim=-1) + 1.0e-6
    return num / den


def _rel_mse(a, b):
    scale = b.reshape(b.shape[0], -1).pow(2).mean(dim=-1) + 1.0e-6
    return (a - b).reshape(a.shape[0], -1).pow(2).mean(dim=-1) / scale


def compute_distill_loss(pred_cond, target_cond, pred_pooled, target_pooled, extra):
    cc = float(_cos(pred_cond, target_cond).mean().item())
    cp = float(_cos(pred_pooled, target_pooled).mean().item())
    loss = _rel_mse(pred_cond, target_cond).mean() + _rel_mse(pred_pooled, target_pooled).mean()
    loss = loss + (1.0 - cc) + (1.0 - cp)
    return {"loss": loss, "cos_cond": cc, "cos_pooled": cp}


def diagnose_progress(history, snapshot):
    if len(history) < 2:
        return {"status": "ok", "reason": "warming up"}
    last = float(history[-1].get("loss") or 0.0)
    prev = float(history[-2].get("loss") or 0.0)
    if last > prev * 1.2:
        return {"status": "oscillating", "action": "halve the rate", "reason": "loss rose"}
    return {"status": "ok", "reason": "descent"}
'''

#: a lesson that satisfies the contract and actually descends
GOOD_RECIPE = RECIPE_HEAD + PLAN_HOOK + INIT_HOOK + LOSS_HOOK
#: the same lesson, but the loss no longer reaches the bridge
DETACHED_RECIPE = GOOD_RECIPE.replace(
    'return {"loss": loss, "cos_cond": cc, "cos_pooled": cp}',
    'return {"loss": loss.detach(), "cos_cond": cc, "cos_pooled": cp}',
)
#: the same lesson with a rate that torches the run
HOT_RECIPE = GOOD_RECIPE.replace('"learning_rate": 3.0e-4,', '"learning_rate": 5.0,')
#: a hallucination that reaches outside the sandbox
DANGEROUS_RECIPE = "import subprocess\n" + GOOD_RECIPE

PROMPT = "a red fox at dusk"
BOOTSTRAP = ["snow on a tin roof", "a lighthouse in the rain"]
CHECKPOINT_NAME = "waiIllustriousSDXL_v170.safetensors"


def fired_rows(*, host_weight: Any = None) -> List[Dict[str, Any]]:
    """A router window: one cold slot and three experts that really fired."""
    rows = [
        # listed in the cold ledger, never routed to: not evidence of anything
        {"layer": 0, "expert": 0, "tier": "L2", "fire_count": 0, "router_weight": 0.99},
        # fired on the card, a little
        {"layer": 7, "expert": 21, "tier": TIER_L2, "fire_count": 3, "router_weight": 0.41},
        # the promotion band, and by far the busiest this window
        {
            "layer": 12,
            "expert": 88,
            "tier": TIER_L2_L1,
            "fire_count": 41,
            "router_weight": 0.83,
            "score": 0.79,
        },
        # already home, quieter than the band it left
        {"layer": 3, "expert": 5, "tier": TIER_L1, "fire_count": 9, "router_weight": 0.77},
    ]
    if host_weight is not None:
        rows[2]["weight"] = host_weight
    return rows


def warm_config(state_dir: Path, **kw: Any) -> JitSynthesisConfig:
    """A background-maturation turn on the laptop fixture."""
    base: Dict[str, Any] = {
        "evolve_strategy": STRATEGY_BACKGROUND,
        "bg_evolve_max_steps": 16,
        "bg_evolve_budget_s": 60.0,
        "bg_evolve_target_cos": 0.99,
        "bg_evolve_target_pooled": 0.99,
    }
    base.update(kw)
    return config(state_dir, **base)


def sha_of(tensor: Any) -> str:
    flat = tensor.detach().to("cpu", torch.float32).contiguous()
    return hashlib.sha256(bytes(flat.numpy().tobytes())).hexdigest()


def snapshot_page() -> Dict[str, Any]:
    """The two-sided page, at the amplitude band the real card measures."""
    gen = torch.Generator().manual_seed(11)
    return DS.build_distill_snapshot(
        h_pre=torch.randn(1, 110, 2560, generator=gen) * 1.1,
        h_post=torch.randn(1, 1, 2560, generator=gen) * 20.0,
        target_cond=torch.randn(1, 77, 2048, generator=gen) * 25.0,
        target_pooled=torch.randn(1, 1280, generator=gen) * 3.0,
        checkpoint=CHECKPOINT_NAME,
    )


@contextlib.contextmanager
def neutral_env(**overrides: str) -> Any:
    """Pin the three loop-mode variables so a stray shell export cannot move a test."""
    saved = dict(os.environ)
    try:
        for name in (DISTILL_MODE_ENV, FORK_POLICY_ENV, ADAPTER_MODE_ENV):
            os.environ.pop(name, None)
        os.environ.update({str(key): str(value) for key, value in overrides.items()})
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


class StateDirCase(unittest.TestCase):
    """One scratch directory per test, always removed."""

    def state_dir(self, prefix: str = "xmoe-c27-") -> Path:
        root = Path(tempfile.mkdtemp(prefix=prefix))
        self.addCleanup(shutil.rmtree, root, True)
        return root


class WarmForkParentTest(StateDirCase):
    def test_the_busiest_fired_host_becomes_the_parent(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(warm_config(tmp), unet_loader=tiny_unet_loader)
        row = session.start_pre_evolve(tap(16), PROMPT, bootstrap_prompts=BOOTSTRAP,
                                       warm_experts=fired_rows())
        self.assertTrue(str(row["fork_id"]), "a background turn owns a learning fork")

        record = session.pool.get(session.fork_id)
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual("L12/E88", record.origin_key)
        self.assertEqual(TIER_L2_L1, record.origin_tier)
        self.assertEqual(41, int(record.fire_count))
        self.assertAlmostEqual(0.83, float(record.router_weight), places=9)
        self.assertEqual(FORK_POLICY_WARM_L2_L1, record.fork_policy)
        self.assertEqual(STATE_MATURING, record.state)
        self.assertTrue(record.l1_promoted, "the parent rides back to the L1 cycle")

        notes = " ".join(str(item) for item in session.report()["notes"])
        self.assertIn("growing the fork from fired expert L12/E88", notes)

        report = session.report()
        self.assertEqual(FORK_POLICY_WARM_L2_L1, report["fork_policy"])
        keys = [str(item.get("key")) for item in report["warm_experts"]]
        self.assertEqual(["L0/E0", "L7/E21", "L12/E88", "L3/E5"], keys)
        band = [item for item in report["warm_experts"] if item.get("key") == "L12/E88"][0]
        self.assertEqual(TIER_L2_L1, band["tier"])
        self.assertEqual(41, int(band["fire_count"]))

    def test_a_never_fired_cold_slot_is_never_chosen(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(warm_config(tmp), unet_loader=tiny_unet_loader)
        rows = [dict(row) for row in fired_rows()]
        for row in rows:
            if row.get("layer") == 0:
                row["router_weight"] = 1.0
        session.start_pre_evolve(tap(16), PROMPT, bootstrap_prompts=BOOTSTRAP,
                                 warm_experts=rows)
        record = session.pool.get(session.fork_id)
        assert record is not None
        self.assertNotEqual("L0/E0", record.origin_key)


class WarmForkCopyOnWriteTest(StateDirCase):
    def test_the_parent_weights_are_borrowed_not_touched(self) -> None:
        tmp = self.state_dir()
        gen = torch.Generator().manual_seed(3)
        host = torch.randn(6, 4, generator=gen) * 1.7
        before_sha = sha_of(host)
        before_ptr = int(host.data_ptr())

        session = JitSynthesisSession(
            warm_config(tmp, bg_evolve_max_steps=16), unet_loader=tiny_unet_loader
        )
        session.start_pre_evolve(tap(16), PROMPT, bootstrap_prompts=BOOTSTRAP,
                                 warm_experts=fired_rows(host_weight=host))
        band = [item for item in session.warm_experts if item.key == "L12/E88"]
        self.assertEqual(1, len(band))
        self.assertEqual(before_sha, band[0].fingerprint)
        self.assertEqual(
            [6, 4], [int(n) for n in band[0].weight_stats()["shape"]]
        )

        session.finish_evolve(tap(1, seed=9), PROMPT, "blurry, low detail")
        png = session.render(out_png=str(tmp / "one.png"))
        self.assertEqual("rendered", str(png["state"]))
        self.assertTrue((tmp / "one.png").read_bytes().startswith(PNG_MAGIC))
        for _ in range(2):
            session.start_background_evolve(threaded=False)

        self.assertEqual(before_ptr, int(host.data_ptr()), "the host was not relocated")
        self.assertEqual(before_sha, sha_of(host), "not one byte of the parent moved")
        self.assertIsNone(host.grad)
        self.assertFalse(bool(host.requires_grad))


class ForkProvenancePersistenceTest(StateDirCase):
    def test_manifest_reload_and_meta_map_all_keep_the_four_keys(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(warm_config(tmp), unet_loader=tiny_unet_loader)
        session.start_pre_evolve(tap(16), PROMPT, bootstrap_prompts=BOOTSTRAP,
                                 warm_experts=fired_rows())
        fork_id = str(session.fork_id)

        manifest = json.loads((tmp / POOL_MANIFEST_FILENAME).read_text(encoding="utf-8"))
        entries = [row for row in manifest["forks"] if row.get("fork_id") == fork_id]
        self.assertEqual(1, len(entries))
        entry = entries[0]
        self.assertEqual(FORK_POLICY_WARM_L2_L1, entry["fork_policy"])
        self.assertEqual(TIER_L2_L1, entry["origin_tier"])
        self.assertEqual(41, int(entry["fire_count"]))
        self.assertAlmostEqual(0.83, float(entry["router_weight"]), places=9)

        reopened = L2ForkPool.load(tmp / POOL_MANIFEST_FILENAME)
        again = reopened.get(fork_id)
        self.assertIsNotNone(again)
        assert again is not None
        self.assertEqual(FORK_POLICY_WARM_L2_L1, again.fork_policy)
        self.assertEqual(TIER_L2_L1, again.origin_tier)
        self.assertEqual(41, int(again.fire_count))
        self.assertAlmostEqual(0.83, float(again.router_weight), places=9)

        brief = build_meta_map(tap(16), session.pool)
        candidates = [row for row in brief["candidates"] if row.get("fork_id") == fork_id]
        self.assertEqual(1, len(candidates))
        self.assertEqual(FORK_POLICY_WARM_L2_L1, candidates[0]["fork_policy"])
        self.assertEqual(TIER_L2_L1, candidates[0]["origin_tier"])
        self.assertEqual(41, int(candidates[0]["fire_count"]))
        self.assertAlmostEqual(0.83, float(candidates[0]["router_weight"]), places=9)


class ColdLegacyBackcompatTest(StateDirCase):
    def test_a_turn_that_names_no_fired_expert_keeps_the_old_answer(self) -> None:
        tmp = self.state_dir()
        session = JitSynthesisSession(warm_config(tmp), unet_loader=tiny_unet_loader)
        session.start_pre_evolve(tap(16), PROMPT, bootstrap_prompts=BOOTSTRAP)

        record = session.pool.get(session.fork_id)
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual(
            str(session.bank.slots[session.primary].key), record.origin_key
        )
        self.assertIn(record.origin_key, ["L0/E0", "L1/E3"])
        self.assertEqual(FORK_POLICY_COLD_LEGACY, record.fork_policy)
        self.assertEqual(TIER_UNKNOWN, record.origin_tier)
        self.assertEqual(0, int(record.fire_count))
        self.assertAlmostEqual(0.0, float(record.router_weight), places=9)

        notes = " ".join(str(item) for item in session.report()["notes"])
        self.assertIn("asked for fired experts and got none", notes)
        self.assertEqual([], session.report()["warm_experts"])

    def test_the_old_fork_from_l2_call_still_works(self) -> None:
        pool = L2ForkPool(self.state_dir())
        record = pool.fork_from_l2("L12/E88", prefill_weight=0.5)
        self.assertEqual("L12/E88", record.origin_key)
        self.assertEqual(STATE_FORKED, record.state)
        self.assertEqual(FORK_POLICY_COLD_LEGACY, record.fork_policy)
        self.assertEqual(TIER_UNKNOWN, record.origin_tier)
        self.assertEqual(0, int(record.fire_count))
        self.assertAlmostEqual(0.0, float(record.router_weight), places=9)

    def test_a_manifest_written_before_the_four_keys_still_loads(self) -> None:
        tmp = self.state_dir()
        legacy = {
            "format": POOL_FORMAT,
            "max_slots": 4,
            "key_dim": 32,
            "turn": 2,
            "seq": 1,
            "evictions": 0,
            "forks": [
                {
                    "fork_id": "fork-0001",
                    "origin_key": "L12/E88",
                    "track": "modality_gen",
                    "state": STATE_MATURING,
                    "prefill_weight": 0.4,
                    "l1_promoted": True,
                    "origin_slot": {"layer": 12, "expert_id": 88},
                    "seed_key": "",
                    "nearest_fork_id": "",
                    "created_turn": 1,
                    "last_used_turn": 1,
                    "score": 0.0,
                    "score_pooled": 0.0,
                    "steps": 8,
                    "gate_note": "",
                    "weights": {},
                    "history": [],
                    "meta": {},
                }
            ],
            "pruned": [],
        }
        (tmp / POOL_MANIFEST_FILENAME).write_text(
            json.dumps(legacy, sort_keys=True), encoding="utf-8"
        )
        pool = L2ForkPool.load(tmp / POOL_MANIFEST_FILENAME)
        record = pool.get("fork-0001")
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual("L12/E88", record.origin_key)
        self.assertEqual(FORK_POLICY_COLD_LEGACY, record.fork_policy)
        self.assertEqual(TIER_UNKNOWN, record.origin_tier)
        self.assertEqual(0, int(record.fire_count))


class WarmExpertRankingTest(unittest.TestCase):
    def test_order_is_fire_count_then_router_weight_then_score(self) -> None:
        ranked = rank_warm_experts(fired_rows())
        self.assertEqual(["L12/E88", "L3/E5", "L7/E21"], [row.key for row in ranked])
        self.assertNotIn("L0/E0", [row.key for row in ranked])

    def test_top_k_and_tie_breaks_are_stable(self) -> None:
        rows = [
            {"layer": 4, "expert": 4, "tier": "L2", "fire_count": 5, "router_weight": 0.2},
            {"layer": 4, "expert": 2, "tier": "L1", "fire_count": 5, "router_weight": 0.2},
            {"layer": 9, "expert": 1, "tier": "L2", "fire_count": 5, "router_weight": 0.9},
        ]
        ranked = rank_warm_experts(rows)
        self.assertEqual(["L9/E1", "L4/E4", "L4/E2"], [row.key for row in ranked])
        self.assertEqual(
            ["L9/E1", "L4/E4"],
            [row.key for row in rank_warm_experts(rows, top_k=2)],
            "a still-on-the-card tier outranks one already home",
        )
        self.assertEqual(4, WARM_FORK_TOP_K)

    def test_every_row_shape_the_router_can_emit_is_read(self) -> None:
        rows = warm_experts_from_rows(
            [
                "L0/E18",
                {"origin_key": "L6/E7"},
                (2, 9),
                {"layer": 5, "expert_id": 6, "tier": "L2/L1", "fire_count": 2},
                {"key": "L1/E1"},
                {"nonsense": True},
            ]
        )
        self.assertEqual(
            ["L0/E18", "L6/E7", "L2/E9", "L5/E6", "L1/E1"], [row.key for row in rows]
        )
        self.assertEqual(TIER_L2_L1, rows[3].tier)
        self.assertEqual(0, len(warm_experts_from_rows(None)))

    def test_tier_and_policy_words_are_normalised_or_refused(self) -> None:
        self.assertEqual(TIER_L2_L1, normalize_origin_tier("L2-L1"))
        self.assertEqual(TIER_L2_L1, normalize_origin_tier("l2/l1"))
        self.assertEqual(TIER_L2_L1, normalize_origin_tier("promoted"))
        self.assertEqual(TIER_L1, normalize_origin_tier("L1"))
        self.assertEqual(TIER_UNKNOWN, normalize_origin_tier(None))
        self.assertEqual(TIER_UNKNOWN, normalize_origin_tier("stratosphere"))
        self.assertEqual(FORK_POLICY_COLD_LEGACY, normalize_fork_policy(""))
        self.assertEqual(FORK_POLICY_COLD_LEGACY, normalize_fork_policy(None))
        self.assertEqual(FORK_POLICY_WARM_L2_L1, normalize_fork_policy("WARM_L2_L1"))
        with self.assertRaises(L2ForkPoolError):
            normalize_fork_policy("warmish")


class DistillConfigTest(StateDirCase):
    def test_the_three_new_knobs_are_declared_and_default_to_the_old_behaviour(self) -> None:
        self.assertEqual("str", _CONFIG_KINDS["distill_mode"])
        self.assertEqual("int", _CONFIG_KINDS["distill_max_repairs"])
        self.assertEqual("str", _CONFIG_KINDS["fork_source_policy"])
        with neutral_env():
            cfg = config(self.state_dir())
            self.assertEqual(DS.MODE_OFF, cfg.distill_mode_choice())
            self.assertEqual(FORK_POLICY_WARM_L2_L1, cfg.fork_policy_choice())

    def test_the_environment_can_turn_the_loop_on(self) -> None:
        with neutral_env(**{DISTILL_MODE_ENV: "AUTO", FORK_POLICY_ENV: "cold_legacy"}):
            cfg = config(self.state_dir())
            self.assertEqual(DS.MODE_AUTO, cfg.distill_mode_choice())
            self.assertEqual(FORK_POLICY_COLD_LEGACY, cfg.fork_policy_choice())

    def test_a_bad_mode_or_policy_is_refused_at_construction(self) -> None:
        with self.assertRaises(JitSynthesisError):
            config(self.state_dir(), distill_mode="maybe")
        with self.assertRaises(JitSynthesisError):
            config(self.state_dir(), fork_source_policy="warmish")
        with self.assertRaises(JitSynthesisError):
            config(self.state_dir(), distill_max_repairs=-1)
        row = JitSynthesisConfig.from_mapping({"distill_mode": "REQUIRE"})
        self.assertEqual(DS.MODE_REQUIRE, row.distill_mode)


class RecipeLintTest(unittest.TestCase):
    def test_the_good_lesson_passes_the_gate(self) -> None:
        verdict = DS.lint_recipe(GOOD_RECIPE)
        self.assertTrue(verdict["ok"], verdict["errors"])
        self.assertTrue(str(verdict.get("code_sha256") or ""))

    def test_every_way_out_of_the_sandbox_is_refused(self) -> None:
        for label, code in (
            ("import os", "import os\n" + GOOD_RECIPE),
            ("import subprocess", DANGEROUS_RECIPE),
            ("open()", GOOD_RECIPE + "\nDATA = open('x').read()\n"),
            ("exec()", GOOD_RECIPE + "\nexec('a = 1')\n"),
            ("eval()", GOOD_RECIPE + "\nB = eval('1 + 1')\n"),
            ("__import__", GOOD_RECIPE + "\nMOD = __import__('os')\n"),
        ):
            verdict = DS.lint_recipe(code)
            self.assertFalse(verdict["ok"], f"{label} should not reach the child")

    def test_the_contract_itself_is_enforced(self) -> None:
        missing = DS.lint_recipe(GOOD_RECIPE.replace("def diagnose_progress", "def the_doctor"))
        self.assertFalse(missing["ok"])
        self.assertIn("diagnose_progress", " ".join(missing["errors"]))
        wrong = DS.lint_recipe(GOOD_RECIPE.replace("RECIPE_API_VERSION = 1", "RECIPE_API_VERSION = 2"))
        self.assertFalse(wrong["ok"])
        self.assertEqual(DS.RECIPE_API_VERSION, 1)


class RecipeHandleContractTest(StateDirCase):
    def setUp(self) -> None:
        self.page = snapshot_page()

    def _handle(self, code: str = GOOD_RECIPE) -> DS.RecipeHandle:
        tmp = self.state_dir()
        target = tmp / DS.RECIPE_FILE
        target.write_text(code, encoding="utf-8")
        return DS.RecipeHandle(DS.load_recipe_module(target), {"source": "cache"})

    def test_the_plan_is_validated_and_the_ceiling_respected(self) -> None:
        handle = self._handle()
        plan = handle.plan(self.page)
        self.assertAlmostEqual(3.0e-4, float(plan["learning_rate"]), places=12)
        self.assertAlmostEqual(3.0e-4, handle.learn_rate(3.0e-2, ceiling=3.0e-2), places=12)
        self.assertAlmostEqual(1.0, handle.max_grad_norm(0.5), places=9)
        self.assertAlmostEqual(0.0, handle.weight_decay(0.25), places=9)
        clamped = self._handle(
            GOOD_RECIPE.replace('"learning_rate": 3.0e-4,', '"learning_rate": 0.9,')
        )
        self.assertAlmostEqual(0.02, clamped.learn_rate(3.0e-2, ceiling=0.02), places=12)

    def test_learning_rates_are_split_per_named_surface(self) -> None:
        handle = self._handle(
            GOOD_RECIPE.replace(
                '"schedule": "cosine",',
                '"schedule": "cosine",\n        "lr_scale": {"anchor_rw.": 0.25},',
            )
        )
        params: List[Tuple[str, Any]] = [
            ("anchor_rw.gate", torch.nn.Parameter(torch.randn(3))),
            ("interfaces.bridge.stage1.weight", torch.nn.Parameter(torch.randn(3))),
        ]
        groups = handle.param_groups(params, 4.0e-2)
        self.assertEqual(2, len(groups))
        rates = sorted(round(float(row["lr"]), 10) for row in groups)
        self.assertEqual([1.0e-2, 4.0e-2], rates)

    def test_a_loss_that_breaks_the_contract_raises_instead_of_retraining(self) -> None:
        handle = self._handle()
        pred = torch.randn(1, 4, 8, requires_grad=True)
        target = torch.randn(1, 4, 8)
        row = handle.loss(pred, target, pred, target)
        self.assertTrue(bool(row["loss"].requires_grad))
        lying = self._handle(
            GOOD_RECIPE.replace('"cos_cond": cc,', '"cos_cond": 7.0,')
        )
        with self.assertRaises(DS.DistillSynthError):
            lying.loss(pred, target, pred, target)
        detached = self._handle(DETACHED_RECIPE)
        self.assertFalse(bool(detached.loss(pred, target, pred, target)["loss"].requires_grad))

    def test_an_unusable_diagnosis_degrades_to_ok_with_a_note(self) -> None:
        handle = self._handle(
            GOOD_RECIPE.replace(
                'return {"status": "ok", "reason": "descent"}',
                'return {"status": "descent!", "reason": "no such status"}',
            )
        )
        answer = handle.diagnose([{"loss": 1.0}, {"loss": 0.9}], self.page)
        self.assertEqual("ok", answer["status"])
        self.assertTrue(handle.notes)

    def test_a_diagnosis_of_trouble_is_reported_as_written(self) -> None:
        handle = self._handle()
        answer = handle.diagnose([{"loss": 1.0}, {"loss": 4.0}], self.page)
        self.assertEqual("oscillating", answer["status"])
        self.assertIn(answer["status"], DS.REVISION_STATUSES)


class RecipeSelfRepairTest(StateDirCase):
    """The four-stage loop against a mock vessel: gate, grade, repair, cache."""

    def setUp(self) -> None:
        self.page = snapshot_page()
        self.calls = 0

    def _scripted(self, answers: List[str]) -> Any:
        state = {"n": 0, "calls": 0}

        def llm(messages: Any) -> str:
            state["calls"] += 1
            answer = answers[min(int(state["n"]), len(answers) - 1)]
            state["n"] += 1
            return answer

        return llm, state

    def test_danger_then_broken_loss_then_a_lesson_that_trains(self) -> None:
        tmp = self.state_dir()
        llm, state = self._scripted([DANGEROUS_RECIPE, DETACHED_RECIPE, GOOD_RECIPE])
        answer = DS.solve_recipe(self.page, tmp, mode=DS.MODE_AUTO, llm_fn=llm)
        row = answer["row"]
        self.assertTrue(bool(row["used"]))
        self.assertEqual(DS.SOURCE_SYNTHESIZED, row["source"])
        self.assertEqual(2, int(row["repair_rounds"]))
        self.assertEqual(3, int(row["llm_calls"]))
        self.assertEqual(3, int(state["calls"]))
        stages = [str(entry["stage"]) for entry in row["attempts"]]
        self.assertIn("lint", stages)
        self.assertIn("isolated", stages)
        self.assertIsNotNone(answer["handle"])

        cache = tmp / DS.RECIPE_DIR_NAME / str(row["fingerprint"])
        self.assertTrue((cache / DS.RECIPE_FILE).is_file())
        meta = json.loads((cache / DS.META_FILE).read_text(encoding="utf-8"))
        self.assertEqual(2, int(meta["repair_rounds"]))
        self.assertEqual(str(row["code_sha256"]), str(meta["code_sha256"]))
        self.assertTrue(str(meta["verified_at"]))
        self.assertEqual(CHECKPOINT_NAME, str(meta["checkpoint_name"]))

        second = DS.solve_recipe(self.page, tmp, mode=DS.MODE_AUTO, llm_fn=llm)
        self.assertEqual(DS.SOURCE_CACHE, second["row"]["source"])
        self.assertTrue(bool(second["row"]["used"]))
        self.assertEqual(3, int(state["calls"]), "a cache hit must not reach the model")

        forced = DS.solve_recipe(
            self.page, tmp, mode=DS.MODE_AUTO, llm_fn=llm, ignore_cache=True
        )
        self.assertEqual(DS.SOURCE_SYNTHESIZED, forced["row"]["source"])
        self.assertEqual(
            4, int(state["calls"]), "a re-diagnosis asks for exactly one fresh lesson"
        )

    def test_auto_falls_back_and_says_so_while_require_raises(self) -> None:
        tmp = self.state_dir()
        llm, _state = self._scripted([DANGEROUS_RECIPE])
        answer = DS.solve_recipe(self.page, tmp, mode=DS.MODE_AUTO, llm_fn=llm)
        self.assertIsNone(answer["handle"])
        self.assertFalse(bool(answer["row"]["used"]))
        self.assertEqual(DS.SOURCE_BUILTIN, answer["row"]["source"])
        self.assertEqual(
            DS.DEFAULT_MAX_REPAIR_ROUNDS + 1,
            int(answer["row"]["llm_calls"]),
            "one ask plus every allowed repair round",
        )
        self.assertTrue(str(answer["row"]["error"]))

        with self.assertRaises(DS.DistillSynthError):
            DS.solve_recipe(self.page, self.state_dir(), mode=DS.MODE_REQUIRE, llm_fn=llm)

    def test_off_never_reaches_the_model(self) -> None:
        def loud(messages: Any) -> str:
            raise AssertionError("mode off must not call the vessel")

        answer = DS.solve_recipe(self.page, self.state_dir(), mode=DS.MODE_OFF, llm_fn=loud)
        self.assertIsNone(answer["handle"])
        self.assertEqual(0, int(answer["row"]["llm_calls"]))
        self.assertEqual(DS.SOURCE_BUILTIN, answer["row"]["source"])

    def test_the_cache_key_is_the_shape_being_taught_not_one_run_numbers(self) -> None:
        plain = DS.recipe_fingerprint(self.page)
        with_telemetry = dict(self.page)
        with_telemetry["training_telemetry"] = {
            "steps": 40,
            "loss": [4.0, 3.9],
            "flags": {"oscillating": True},
        }
        self.assertEqual(plain, DS.recipe_fingerprint(with_telemetry))

        gen = torch.Generator().manual_seed(7)
        louder = DS.build_distill_snapshot(
            h_pre=torch.randn(1, 110, 2560, generator=gen) * 22.0,
            h_post=torch.randn(1, 1, 2560, generator=gen) * 190.0,
            target_cond=torch.randn(1, 77, 2048, generator=gen) * 60.0,
            target_pooled=torch.randn(1, 1280, generator=gen) * 9.0,
            checkpoint=CHECKPOINT_NAME,
        )
        self.assertEqual(
            plain, DS.recipe_fingerprint(louder), "an amplitude band is not a new maths"
        )

        narrower = DS.build_distill_snapshot(
            h_pre=torch.randn(1, 110, 2560, generator=gen) * 1.1,
            h_post=torch.randn(1, 1, 2560, generator=gen) * 20.0,
            target_cond=torch.randn(1, 77, 1024, generator=gen) * 25.0,
            target_pooled=torch.randn(1, 1280, generator=gen) * 3.0,
            checkpoint=CHECKPOINT_NAME,
        )
        self.assertNotEqual(
            plain, DS.recipe_fingerprint(narrower), "a different cond width is"
        )


class RecipeDrivenGraduationTest(StateDirCase):
    """``distill_mode="auto"`` + ``background_after_clip``, end to end on CPU."""

    def test_the_written_lesson_carries_the_fork_past_both_bars(self) -> None:
        tmp = self.state_dir()
        calls = {"n": 0}

        def llm(messages: Any) -> str:
            calls["n"] += 1
            return GOOD_RECIPE

        cfg = config(
            tmp,
            evolve_strategy=STRATEGY_BACKGROUND,
            bg_evolve_max_steps=768,
            bg_evolve_budget_s=300.0,
            bg_evolve_target_cos=0.90,
            bg_evolve_target_pooled=0.90,
            distill_mode="auto",
        )
        session = JitSynthesisSession(cfg, unet_loader=tiny_unet_loader, distill_llm_fn=llm)
        session.start_pre_evolve(tap(16), PROMPT, bootstrap_prompts=BOOTSTRAP)
        session.finish_evolve(tap(1, seed=9), PROMPT, "blurry, low detail")
        self.assertEqual("rendered", str(session.render(out_png=str(tmp / "one.png"))["state"]))

        floor = session._bg_probe()
        self.assertIsNotNone(floor["cos_cond"])
        assert floor["cos_cond"] is not None and floor["cos_pooled"] is not None
        self.assertLess(float(floor["cos_cond"]), 0.5)

        status: Dict[str, Any] = {}
        for _ in range(3):
            status = session.start_background_evolve(threaded=False)
            if status.get("gated"):
                break
        self.assertTrue(
            bool(status.get("gated")),
            f"the written lesson never graduated the fork: {status}",
        )
        self.assertGreaterEqual(float(status["eval_cos"]), 0.90)
        self.assertGreaterEqual(float(status["eval_cos_pooled"]), 0.90)
        self.assertLessEqual(int(status["steps"]), 768)
        self.assertNotEqual("error", str(status.get("state")))

        record = session.pool.get(session.fork_id)
        self.assertIsNotNone(record)
        assert record is not None
        self.assertEqual(STATE_GATED_ACTIVE, record.state)

        row = session.report()["distill_recipe"]
        self.assertTrue(bool(row["used"]), row.get("error"))
        self.assertIn(str(row["source"]), (DS.SOURCE_SYNTHESIZED, DS.SOURCE_CACHE))
        self.assertEqual(1, int(calls["n"]))
        self.assertEqual(0, int(row["repair_rounds"]))
        self.assertTrue(Path(str(row["path"])).is_file())
        self.assertTrue(str(row["fingerprint"]))
        self.assertTrue([item for item in (row.get("diagnoses") or [])])


if __name__ == "__main__":
    unittest.main(verbosity=2)
