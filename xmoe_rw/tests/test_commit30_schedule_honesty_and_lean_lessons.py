"""A schedule must be able to denoise, a lesson must fit, a quiet ledger waits.

All three cases were measured on the real 8002 box, and all three are a gate
that asked the wrong question.

* the 125B wrote ``make_schedule`` as twenty single ``1 - beta`` values padded
  out to 1,000 entries with ``0.988``.  Every value was finite, in range and
  non-increasing, the head sat above the tail, so the verifier passed it -- and
  the picture came back a pure mosaic, because a cumulative table that stops at
  ``0.988`` never removed the noise.  The rules below ask four model-free
  questions instead: is the table the length of the *diffusion*, does it actually
  fall to its last entry, is the back half still moving, and does it change when
  only ``num_steps`` changed;
* every lesson answer ran to 394-433 lines and stopped with
  ``finish_reason: "length"``, four rounds running.  The natural reply to a file
  cut in half is a longer file, so the contract now prices the maths rather than
  the length and a repair says *shorter*;
* the learner read ``demoted_l3``, the server went quiet for the seven seconds
  its promote took, and the wait called that "nothing to wait for" and paid for
  its lesson on the slow tier.  Once a real state has been seen, quiet is waited
  out; only a server that was never home is ignored.

Everything here runs with ``CUDA_VISIBLE_DEVICES=""``: no card, no server, no
real checkpoint.  Nothing in the prompts or the grader names SDXL or any of its
constants -- the model is meant to read those out of the header portrait itself.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _candidate in (ROOT / "src", ROOT / "tests"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import torch

from test_adapter_synth import GOOD, ScriptedLlm, tiny_checkpoint
from test_commit29_llm_patience_and_compact_lessons import (
    BASE,
    CUT_RECIPE,
    ScriptedAnswer,
    pinned_env,
)
from test_jit_synthesis_session import config as session_config
from test_jit_synthesis_session import tiny_unet_loader as session_unet_loader
from test_warm_fork_and_distill_synth import GOOD_RECIPE, StateDirCase, snapshot_page
from xmoe_rw import adapter_synth as A
from xmoe_rw import distill_synth as DS
from xmoe_rw import jit_synthesis as J

#: every number or name that would hand the model an answer it was supposed to
#: read out of the checkpoint itself
SDXL_ANSWERS = ("0.00085", "0.012", "0.99915", "0.00466", "scaled_linear",
                "SDXL", "sdxl", "Illustrious", "illustrious")


def cumulative(depth: int = 1000, *, start: float = 0.0001,
               stop: float = 0.02) -> List[float]:
    """A hand-rolled running product: one beta per index, never padded."""
    table: List[float] = []
    prod = 1.0
    last = max(1, int(depth)) - 1
    for index in range(int(depth)):
        point = float(index) / float(last) if last > 0 else 0.0
        prod *= 1.0 - (start + (stop - start) * point)
        table.append(prod)
    return table


def swap_make_schedule(body: str) -> str:
    """GOOD with only its ``make_schedule`` replaced; every other hook stays."""
    start = GOOD.index("def make_schedule(")
    stop = GOOD.index("def build_extra_cond(")
    return GOOD[:start] + body + GOOD[stop:]


#: exactly what the real box produced: ``num_steps`` single betas, then the last
#: value repeated until the table is 1,000 entries long
PADDED_TAIL = swap_make_schedule('''def make_schedule(num_steps, total_timesteps=1000):
    steps = max(2, int(num_steps))
    lowest = math.sqrt(0.00085)
    highest = math.sqrt(0.012)
    head = []
    last = steps - 1
    for index in range(steps):
        point = float(index) / float(last) if last > 0 else 0.0
        beta = (lowest + (highest - lowest) * point) ** 2
        head.append(1.0 - beta)
    return head + [head[-1]] * (int(total_timesteps) - steps)


''')

#: a full-length, in-range, deeply-falling table -- but one rebuilt from the
#: sampler's horizon, so it moves when only ``num_steps`` moves
STEP_BOUND = swap_make_schedule('''def make_schedule(num_steps, total_timesteps=1000):
    steps = max(2, int(num_steps))
    lowest = 0.00085
    highest = 0.012
    table = []
    prod = 1.0
    last = steps - 1
    for index in range(int(total_timesteps)):
        point = float(index % steps) / float(last)
        beta = lowest + (highest - lowest) * point
        prod = prod * (1.0 - beta)
        table.append(prod)
    return table


''')


def the_padded_table() -> List[float]:
    """The real 8002 answer, as numbers: 20 single betas, 980 copies of 0.988."""
    lowest = math.sqrt(0.00085)
    highest = math.sqrt(0.012)
    head = [1.0 - (lowest + (highest - lowest) * (float(i) / 19.0)) ** 2
            for i in range(20)]
    return head + [head[-1]] * 980


class AlphaBarGateTest(unittest.TestCase):
    """In range and falling is not the same thing as having denoised."""

    def test_the_padded_tail_that_broke_the_real_box_is_refused(self) -> None:
        problems = A.schedule_problems(the_padded_table(), 1000)
        self.assertTrue(problems, msg=str(problems))
        joined = " ".join(problems)
        self.assertIn("alphas_cumprod[-1] = 0.988", joined)
        self.assertIn("frozen", joined)
        self.assertIn("total_timesteps", joined)
        self.assertIn("running product", joined)

    def test_the_old_leniency_is_exactly_what_missed_it(self) -> None:
        """The broken table is finite, in range, monotone, and head above tail."""
        table = the_padded_table()
        self.assertEqual(1000, len(table))
        self.assertTrue(all(0.0 < value <= 1.0 for value in table))
        self.assertTrue(all(table[i] >= table[i + 1] for i in range(999)))
        self.assertTrue(table[0] > table[-1])
        self.assertTrue(A.schedule_problems(table, 1000),
                        "the four checks above let a mosaic through")

    def test_a_hand_rolled_cumulative_table_passes_clean(self) -> None:
        for ramp in ((0.0001, 0.02), (0.00085, 0.012), (0.002, 0.04)):
            table = cumulative(1000, start=ramp[0], stop=ramp[1])
            self.assertEqual([], A.schedule_problems(table, 1000), msg=str(ramp))
            self.assertLess(table[-1], 0.05, msg=str(ramp))

    def test_a_short_table_is_not_demanded_a_deep_terminus(self) -> None:
        tiny = cumulative(8, start=0.02, stop=0.05)
        self.assertEqual(1.0, A.tail_ceiling(8))
        self.assertEqual([], A.schedule_problems(tiny, 8))

    def test_the_terminus_bar_walks_with_the_depth_of_the_table(self) -> None:
        self.assertEqual(0.05, A.tail_ceiling(1000))
        self.assertEqual(0.05, A.tail_ceiling(256))
        self.assertEqual(0.15, A.tail_ceiling(128))
        self.assertEqual(0.35, A.tail_ceiling(64))
        self.assertEqual(0.60, A.tail_ceiling(32))
        self.assertEqual(1.0, A.tail_ceiling(31))
        self.assertEqual(A.TAIL_ABSOLUTE_CAP, A.tail_ceiling(4096))

    def test_a_back_half_that_freezes_is_refused(self) -> None:
        """A deep enough terminus, so only the frozen half is left to complain about."""
        table = cumulative(1000, start=0.002, stop=0.06)
        self.assertLess(table[499], 0.05, msg=str(table[499]))
        frozen = table[:500] + [table[499]] * 500
        joined = " ".join(A.schedule_problems(frozen, 1000))
        self.assertIn("frozen", joined, msg=str(joined))
        self.assertNotIn("alphas_cumprod[-1]", joined, msg=str(joined))

    def test_a_back_half_that_levels_off_early_is_refused(self) -> None:
        table = cumulative(1000, start=0.002, stop=0.06)
        crawl = [table[499] * (1.0 - 0.002 * float(i) / 499.0) for i in range(500)]
        flat = table[:500] + crawl
        self.assertTrue(all(flat[i] >= flat[i + 1] for i in range(999)))
        self.assertLess(flat[-1], 0.05, msg=str(flat[-1]))
        joined = " ".join(A.schedule_problems(flat, 1000))
        self.assertIn("barely decays", joined, msg=str(joined))
        self.assertNotIn("alphas_cumprod[-1]", joined, msg=str(joined))

    def test_a_table_stretched_over_a_few_levels_is_refused(self) -> None:
        sparse = [1.0, 0.8, 0.6, 0.4, 0.2] * 200
        joined = " ".join(A.schedule_problems(sparse, 1000))
        self.assertIn("distinct values", joined, msg=str(joined))

    def test_a_table_that_moves_with_num_steps_is_refused(self) -> None:
        good = cumulative(1000)
        self.assertEqual([], A.schedule_invariance_problems(good, list(good)))
        drifted = [0.5 * value for value in good]
        joined = " ".join(A.schedule_invariance_problems(good, drifted))
        self.assertIn("depends on num_steps", joined, msg=str(joined))
        self.assertIn("total_timesteps", joined)
        short = " ".join(A.schedule_invariance_problems(good, good[:64]))
        self.assertIn("changed length", short, msg=str(short))

    def test_a_table_that_is_not_numbers_is_refused_plainly(self) -> None:
        self.assertIn("not a list of numbers",
                      " ".join(A.schedule_problems(["warm"], 1000)))
        self.assertIn("empty", " ".join(A.schedule_problems([], 1000)))
        self.assertIn("not a list of numbers",
                      " ".join(A.schedule_invariance_problems(good := [0.5], ["x"])))

    def test_the_grader_never_names_an_architecture_or_a_constant(self) -> None:
        complaints = list(A.schedule_problems(the_padded_table(), 1000))
        complaints += A.schedule_problems([1.0, 0.8, 0.6, 0.4, 0.2] * 200, 1000)
        complaints += A.schedule_problems(cumulative(1000)[:40], 40)
        complaints += A.schedule_invariance_problems(
            cumulative(1000), [0.5 * value for value in cumulative(1000)])
        for note in complaints:
            for answer in SDXL_ANSWERS:
                self.assertNotIn(answer, note, msg=f"{answer!r} leaked into {note!r}")


class ModelFreeWordingTest(StateDirCase):
    """The page may state the contract; it may not state the answer."""

    def test_the_contract_spells_the_table_as_a_running_product(self) -> None:
        page = A.CONTRACT
        self.assertIn("total_timesteps", page)
        self.assertIn("RUNNING PRODUCT", page)
        self.assertIn("never hand back num_steps entries", page)
        self.assertIn("repeating one value", page)
        self.assertIn("must return the identical list", page)

    def test_the_contract_holds_no_sdxl_answer(self) -> None:
        for answer in SDXL_ANSWERS:
            self.assertNotIn(answer, A.CONTRACT, msg=f"{answer!r} in the contract")
        self.assertIn("never copy a number in from a model you happen to have",
                      A.CONTRACT)

    def test_a_repair_page_holds_no_sdxl_answer_either(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c30-page-")
        summary = A.inspect_checkpoint_summary(
            tiny_checkpoint(tmp, name="portrait-check.safetensors"))
        messages = A.build_messages(summary,
                                    prior_errors=["the table stopped at 0.988"],
                                    round_index=1)
        page = "\n".join(str(row.get("content") or "") for row in messages)
        for answer in SDXL_ANSWERS:
            self.assertNotIn(answer, page, msg=f"{answer!r} leaked into the repair page")
        self.assertIn("total_timesteps", page)


class IsolatedScheduleGradingTest(StateDirCase):
    """The child interpreter, not the parent, is where a bad table pays."""

    def portrait(self, tmp: Path) -> Dict[str, Any]:
        return A.inspect_checkpoint_summary(
            tiny_checkpoint(tmp, name="portrait-check.safetensors"))

    def test_the_good_file_carries_the_two_new_checks(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c30-good-")
        verdict = A.run_isolated_checks(GOOD, header_summary=self.portrait(tmp))
        self.assertTrue(bool(verdict["ok"]), msg=str(verdict["errors"]))
        named = {str(row.get("name")): row for row in verdict["checks"]}
        self.assertIn("schedule_tail", named)
        self.assertIn("schedule_invariance", named)
        self.assertTrue(bool(named["schedule_tail"]["ok"]), msg=str(named["schedule_tail"]))
        self.assertTrue(bool(named["schedule_invariance"]["ok"]),
                        msg=str(named["schedule_invariance"]))

    def test_the_child_refuses_the_padded_tail_that_broke_the_box(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c30-pad-")
        verdict = A.run_isolated_checks(PADDED_TAIL, header_summary=self.portrait(tmp))
        self.assertFalse(bool(verdict["ok"]), msg=str(verdict["checks"]))
        joined = " ".join(str(item) for item in verdict["errors"])
        self.assertIn("schedule_tail", joined)
        self.assertIn("alphas_cumprod[-1] = 0.988", joined)
        self.assertIn("frozen", joined)
        self.assertNotIn("schedule_values", joined,
                         "the old in-range check still waved it, so the new one must fire")

    def test_the_child_refuses_a_table_rebuilt_from_the_samplers_horizon(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c30-drift-")
        verdict = A.run_isolated_checks(STEP_BOUND, header_summary=self.portrait(tmp))
        self.assertFalse(bool(verdict["ok"]), msg=str(verdict["checks"]))
        joined = " ".join(str(item) for item in verdict["errors"])
        self.assertIn("schedule_invariance", joined)
        self.assertIn("depends on num_steps", joined)
        self.assertNotIn("alphas_cumprod[-1]", joined,
                         "a falling full-length table is refused for drift, not for its tail")

    def test_the_refusal_quoted_back_to_the_model_carries_no_hint(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c30-words-")
        verdict = A.run_isolated_checks(PADDED_TAIL, header_summary=self.portrait(tmp))
        joined = " ".join(str(item) for item in verdict["errors"])
        for answer in SDXL_ANSWERS:
            self.assertNotIn(answer, joined, msg=f"{answer!r} leaked into {joined!r}")


class StaleCacheTest(StateDirCase):
    """A cached mosaic must not be replayed for free forever."""

    def test_a_cache_that_the_new_gate_refuses_is_rewritten_once(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c30-stale-")
        ckpt = tiny_checkpoint(tmp, name="portrait-check.safetensors")
        state = tmp / "state"
        summary = A.inspect_checkpoint_summary(ckpt)
        fingerprint = str(summary["fingerprint"])
        A.commit_adapter(state, fingerprint, PADDED_TAIL, checkpoint_name="portrait-check")
        self.assertTrue(bool(A.read_cached_adapter(state, fingerprint)["ok"]),
                        "the file itself still lints and matches its checksum")
        llm = ScriptedLlm([GOOD])
        answer = A.solve_adapter(ckpt, state, mode=A.MODE_AUTO, llm_fn=llm)
        row = answer["row"]
        self.assertEqual(A.SOURCE_SYNTHESIZED, row["source"], msg=str(row))
        self.assertEqual(1, int(row["llm_calls"]))
        self.assertEqual("cache", str(row["attempts"][0]["stage"]))
        joined = " ".join(str(item) for item in row["attempts"][0]["errors"])
        self.assertIn("decay gate", joined, msg=str(row["attempts"]))
        self.assertIn("alphas_cumprod[-1] = 0.988", joined)
        self.assertTrue(bool(row["used"]))

    def test_a_good_cache_is_still_free_and_untouched(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c30-free-")
        ckpt = tiny_checkpoint(tmp, name="portrait-check.safetensors")
        state = tmp / "state"
        first = A.solve_adapter(ckpt, state, mode=A.MODE_AUTO, llm_fn=ScriptedLlm([GOOD]))
        self.assertTrue(bool(first["row"]["used"]))
        second = A.solve_adapter(ckpt, state, mode=A.MODE_AUTO, llm_fn=ScriptedLlm([]))
        self.assertEqual(A.SOURCE_CACHE, second["row"]["source"])
        self.assertEqual(0, int(second["row"]["llm_calls"]))
        self.assertEqual(1000, len(second["handle"].schedule(4)))


class LeanLessonContractTest(unittest.TestCase):
    """A lesson that runs to four hundred lines is an answer that ran out of tokens."""

    def test_the_recipe_contract_prices_the_maths_not_the_length(self) -> None:
        page = DS.RECIPE_CONTRACT
        self.assertIn("80 and 140 lines", page)
        self.assertIn("no docstrings", page)
        self.assertIn("four contract", page)
        self.assertIn("functions and nothing else", page)
        self.assertIn("An empty", page)
        self.assertIn("dict is a complete and welcome answer", page)
        self.assertIn("under ten lines", page)

    def test_the_system_page_states_the_same_ceiling(self) -> None:
        messages = DS.build_recipe_messages(snapshot_page())
        self.assertIn("80 to 140 lines", str(messages[0]["content"]))
        self.assertNotIn("at most 140 lines", str(messages[1]["content"]),
                         "a first round has nothing to repair")

    def test_a_repair_round_orders_the_lesson_shorter(self) -> None:
        messages = DS.build_recipe_messages(snapshot_page(), prior_errors=["stalled"],
                                            round_index=2)
        page = str(messages[1]["content"])
        self.assertIn("at most 140 lines", page)
        self.assertIn("round 2", page)

    def test_a_cut_lesson_is_told_to_finish_short(self) -> None:
        note = DS.RECIPE_TRUNCATION_NOTE
        self.assertTrue(note.startswith(A.TRUNCATION_NOTE), msg=note)
        self.assertIn("100 lines", note)
        self.assertIn("COMPLETE", note)


class CutLessonRepairTest(StateDirCase):
    """The repair prompt for a file that stopped mid-dict says *shorter*."""

    def test_the_vessel_asking_for_a_cut_lesson_gets_a_lean_order(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c30-cut-")
        rec = ScriptedAnswer([CUT_RECIPE, GOOD_RECIPE])
        answer = DS.solve_recipe(snapshot_page(), tmp, mode=DS.MODE_AUTO, llm_fn=rec)
        row = answer["row"]
        self.assertTrue(bool(row["used"]), msg=str(row))
        self.assertIn("100 lines", rec.prompts[1], msg=rec.prompts[1][-400:])
        self.assertIn("token limit", rec.prompts[1])


class QuietLedgerPatienceTest(StateDirCase):
    """Quiet after a real answer is still promote; quiet from the start is nobody home."""

    def learner(self, tmp: Path, **kw: Any) -> J.JitSynthesisSession:
        wanted: Dict[str, Any] = {"distill_mode": "auto", "llm_base_url": BASE}
        wanted.update(kw)
        return J.JitSynthesisSession(session_config(tmp, **wanted),
                                     unet_loader=session_unet_loader)

    @staticmethod
    def home(state: str) -> Dict[str, Any]:
        return {"state": state, "reachable": True, "reason": ""}

    @staticmethod
    def gone() -> Dict[str, Any]:
        return {"state": "", "reachable": False, "reason": "OSError: timed out"}

    def scripted(self, script: List[Dict[str, Any]], seen: List[Dict[str, Any]]):
        def ledger(base_url: str) -> Dict[str, Any]:
            row = script[min(len(seen), len(script) - 1)]
            seen.append(dict(row))
            return dict(row)

        return ledger

    def test_a_quiet_ledger_after_a_real_state_is_waited_out(self) -> None:
        """The 8002 shape: demoted, then seven starved seconds, then home."""
        tmp = self.state_dir(prefix="xmoe-c30-blip-")
        session = self.learner(tmp)
        seen: List[Dict[str, Any]] = []
        ledger = self.scripted(
            [self.home("demoted_l3"), self.gone(), self.gone(), self.home("active")], seen)
        with pinned_env(**{J.BG_L2_WAIT_POLL_ENV: "0.05", J.BG_L2_WAIT_MAX_ENV: "10"}), \
                mock.patch.object(session, "_l2_ledger_row", side_effect=ledger):
            row = session._wait_for_l2_active()
        self.assertEqual("active", row["outcome"], msg=str(row))
        self.assertEqual(["demoted_l3", "active"], list(row["states"]))
        self.assertEqual(2, int(row["blips"]))
        self.assertGreaterEqual(float(row["waited_ms"]), 90.0, msg=str(row))
        self.assertEqual("", row["reason"])

    def test_a_server_that_was_never_home_is_still_read_once(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c30-dark-")
        session = self.learner(tmp)
        seen: List[Dict[str, Any]] = []
        ledger = self.scripted([self.gone(), self.gone(), self.home("active")], seen)
        with pinned_env(**{J.BG_L2_WAIT_POLL_ENV: "0.05", J.BG_L2_WAIT_MAX_ENV: "10"}), \
                mock.patch.object(session, "_l2_ledger_row", side_effect=ledger):
            row = session._wait_for_l2_active()
        self.assertEqual("not_waiting", row["outcome"], msg=str(row))
        self.assertEqual(1, len(seen), "no ledger means no patience spent")
        self.assertEqual(0, int(row["blips"]))

    def test_a_ledger_that_goes_dark_forever_reports_a_timeout(self) -> None:
        tmp = self.state_dir(prefix="xmoe-c30-quiet-")
        session = self.learner(tmp)
        seen: List[Dict[str, Any]] = []
        ledger = self.scripted([self.home("partial_l3"), self.gone()], seen)
        with pinned_env(**{J.BG_L2_WAIT_POLL_ENV: "0.05", J.BG_L2_WAIT_MAX_ENV: "0.3"}), \
                mock.patch.object(session, "_l2_ledger_row", side_effect=ledger):
            row = session._wait_for_l2_active()
        self.assertEqual("timeout", row["outcome"], msg=str(row))
        self.assertIn("went quiet", str(row["reason"]))
        self.assertIn("partial_l3", str(row["reason"]))
        self.assertGreaterEqual(int(row["blips"]), 1)
        self.assertLess(float(row["waited_ms"]), 3000.0, "a courtesy wait, not a lease")

    def test_the_default_wait_is_long_enough_for_a_real_promote(self) -> None:
        self.assertEqual(15.0, float(J.DEFAULT_BG_L2_WAIT_MAX_S))
        tmp = self.state_dir(prefix="xmoe-c30-ceiling-")
        session = self.learner(tmp)
        ledger = self.scripted([self.home("active")], [])
        with pinned_env(**{J.BG_L2_WAIT_MAX_ENV: None, J.BG_L2_WAIT_POLL_ENV: "0.05"}), \
                mock.patch.object(session, "_l2_ledger_row", side_effect=ledger):
            row = session._wait_for_l2_active()
        self.assertEqual("already_active", row["outcome"], msg=str(row))
        self.assertEqual(15.0, float(row["max_s"]))
