#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 8z generalized M2-bugfix / Gate S (S-2): ONE environment, three layers, graded as one hand-off.

Bug A and Bug B were both invisible to the unit tests that shipped with them, and neither one was a mistake inside a
calculation -- each was a mistake at a hand-off that no test was standing at:

  * Bug A: the host RAM planner answers GiB, the pool bound is MiB.  `boot_l3_cap_mib()` returned the GiB figure
    under the MiB name (engine/src/tpopt/tp_opt.hpp:841-846 before the fix), so `FNX_L3_CAP_MIB=auto` booted with
    "96 pools hold 0 of 13 MiB page-locked ... 3453200 refused since boot" and both cards answered
    "344064 expert rows answered zero" (logs/../grow_state_8010/strata-tp.log:33199, :33242-33243, :34228-34237).
  * Bug B: the short-pass gate said "no stream", the cards handed 108 rows back, and the host cut them into
    `p.stage[l]` -- which is `palloc<char>()`, i.e. cudaMalloc DEVICE memory (src/prefill.cu:1354,
    src/pf_common.cuh:46-65).  The process died in libc's memmove (grow_8010.log:22413).

A test that recomputes the arithmetic cannot catch either one, so this file recomputes NOTHING.  It drives the three
real layers and hands each one's output to the next:

  layer 1  out/Strata/scripts/prod_8010_ctl.sh --dry-run   the plan the operator reads, as printed
  layer 2  out/run_strata_tp.sh --dry-run                   the launcher's own `auto` resolution, read back out of
           the `PLANEVT` lines it prints for exactly this test (out/run_strata_tp.sh:1072-1091)
  layer 3  engine/src/split/tools/lifecycle_sim_test.cpp --check-env
           the engine's own parsers over layer 2's answer: fnx::env_int, fnx::mem::boot_plan_env / plan /
           plan_l3_cap_mib, fnx::seat::cold_pool_sizing, fnx::l2pf::parse_gate_cfg / gate_decide,
           fnx::seat::zb_pf_direct / zb_pf_cut_host

Only the box itself is allowed to be a fixture (a desk cannot promise the same MemAvailable twice while production's
classic boot is running next to it), and it is injected as /proc-shaped numbers, not as an expected answer.
Production's 8010 is never touched: `CUDA_VISIBLE_DEVICES=""`, no card, no engine, no write to the mount.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import test_prod_8010_routes as routes                       # noqa: E402  (its desk is this desk)

REPO = routes.REPO                                          # out/Strata
WORK = os.path.dirname(REPO)                                # the work dir around out/
LAUNCHER = os.path.join(WORK, "run_strata_tp.sh")
SIM_SRC = os.path.join(REPO, "engine", "src", "split", "tools", "lifecycle_sim_test.cpp")
SPLIT_SRC = os.path.join(REPO, "engine", "src", "split", "src")
SPLIT_TOOLS = os.path.join(REPO, "engine", "src", "split", "tools")
ENGINE_INC = os.path.join(REPO, "engine", "include")

# The box the two bugs were caught on, as the engine reads it: MemTotal 61 GiB, MemAvailable 18.4 GiB, a 56 GiB
# cgroup, and 36.0 GiB of non-reclaimable memory that is nobody's but the engine's -- which is exactly the
# `self 36.0 others 6.6 room 49.4` of the boot that printed the plan line above (strata-tp.log:33199).  Injecting it
# is not cheating: the numbers go in as /proc reads, and every figure this file asserts comes out of the engine.
SIM_SNAPSHOT = {"S8Z_SIM_MEM_TOTAL_GIB": "61", "S8Z_SIM_MEM_AVAIL_GIB": "18.4",
                "S8Z_SIM_SELF_GIB": "36", "S8Z_SIM_CGROUP_GIB": "56", "S8Z_SIM_P_COLD": "0.502"}
# NL=48 layers x FNX_NCARD=2 cards, the fixture's own geometry (lifecycle_sim_test.cpp:87-92: one cold row is
# 1,086,208 bytes, the tables 322.1 MiB of tok_embd plus 27,466 MiB of PLE)
NL, NEXP, TOPK, MAXT, NCARD = 48, 512, 10, 16, 2
ROW_BYTES = 1086208


def plan_lines(stdout):
    """Every `[ctl8010] PLAN:` line, stripped of its prefix."""
    return [one.split("PLAN:", 1)[1].strip() for one in stdout.splitlines() if "PLAN:" in one]


def launch_plan(stdout, script):
    """The one PLAN line that runs `script`, or None.  A plan is `setsid nohup env ... <script> <args> >> log 2>&1`.
    `start classic` prints the same shape without setsid, and the classic launcher's name is different, so the
    launcher name -- not the word "PLAN" -- is what picks the line out."""
    for one in plan_lines(stdout):
        try:
            toks = shlex.split(one)
        except ValueError:
            continue
        if any(os.path.basename(t) == script for t in toks):
            return one
    return None


def split_plan(plan):
    """A plan line into (env pairs, `-u` names, launcher, arguments)."""
    toks = shlex.split(plan)
    i = toks.index("env")
    rest = toks[i + 1:]
    pairs, unsets, launcher, args = [], set(), None, []
    while rest:
        tok = rest.pop(0)
        if launcher is None:
            if tok in ("-u", "--unset"):
                if rest:
                    unsets.add(rest.pop(0))
                continue
            if tok.startswith("-"):
                continue
            if "=" in tok:
                pairs.append(tok)
                continue
            launcher = tok
            continue
        if tok in (">>", ">", "2>&1", "<", "&"):
            break
        args.append(tok)
    assert launcher, "no launcher in the plan:\n%s" % plan
    return pairs, unsets, launcher, args


class ThreeLayerContractTestCase(unittest.TestCase):
    """The plan, the launcher and the engine have to agree without either of them knowing the others' answer."""

    @classmethod
    def setUpClass(cls):
        cls.root = routes._tmp("contract3")
        cls.grow = os.path.join(cls.root, "Strata-grow")
        cls.state = os.path.join(cls.root, "grow_state_8010")
        os.makedirs(os.path.join(cls.root, "Strata", "engine"))
        cls.bin = os.path.join(cls.root, "stage-stand-in")
        with open(cls.bin, "wb") as handle:
            handle.write(b"the proven reload build, in miniature\n" * 2048)
        cls.bin_md5 = routes.md5_of(cls.bin)
        got = routes.run(["bash", routes.DEPLOY, "--dest", cls.grow, "--state", cls.state,
                          "--bin-src", cls.bin, "--bin-md5", cls.bin_md5,
                          "--vocab-src", routes.VOCAB, "--vocab-md5", routes.md5_of(routes.VOCAB)],
                         env=routes.desk_env(cls.root))
        if got.returncode != 0:
            raise AssertionError("the temp deploy failed: %s" % (got.stdout + got.stderr))

        # layer 3 is the real parser, so it has to be the real binary: build it out of the same sources CMake
        # builds it from (engine/src/split/CMakeLists.txt:254-262), in the temp tree, and never next to the repo
        cls.gxx = shutil.which("g++")
        if not cls.gxx:
            raise unittest.SkipTest("no g++ on this desk, so layer 3 cannot be built")
        cls.sim = os.path.join(cls.root, "lifecycle_sim_test")
        built = routes.run([cls.gxx, "-std=c++17", "-O1", "-pthread", "-DFNX_NCARD=%d" % NCARD, "-DFNX_27B=0",
                            "-I", SPLIT_SRC, "-I", SPLIT_TOOLS, "-I", ENGINE_INC, SIM_SRC,
                            "-o", cls.sim, "-ldl"], env=routes.desk_env(cls.root), timeout=900)
        if built.returncode != 0:
            raise AssertionError("layer 3 did not build: %s" % (built.stdout + built.stderr))
        cls.build_warnings = built.stderr.strip()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    # ---- layer 1 ---------------------------------------------------------------------------------------------
    def ctl(self, *argv, extra=None):
        env = {"GROW_BIN_MD5": self.bin_md5}
        env.update(extra or {})
        got = routes.run(["bash", routes.CTL] + list(argv), env=routes.desk_env(self.root, env))
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        return got.stdout

    # ---- layer 2 ---------------------------------------------------------------------------------------------
    def launcher(self, pairs, launcher, args):
        """Run the launcher with the plan's environment, and read the resolved environment back out of it."""
        env = ["env", "CUDA_VISIBLE_DEVICES="]
        for one in pairs:
            env.append(one)
        got = routes.run(env + ["bash", launcher] + args + ["--dry-run"], env=routes.desk_env(self.root), timeout=600)
        self.assertEqual(got.returncode, 0, "layer 2 failed:\n%s\n%s" % (got.stdout, got.stderr))
        resolved, order = {}, []
        for line in got.stdout.splitlines():
            if not line.startswith("PLANEVT "):
                continue
            name, _, value = line[len("PLANEVT "):].partition("=")
            self.assertNotIn(name, resolved, "%s is printed twice, so the contract has two answers" % name)
            resolved[name] = value
            order.append(name)
        self.assertTrue(resolved, "the launcher printed no PLANEVT lines:\n%s" % got.stdout[:4000])
        return resolved, got.stdout

    # ---- layer 3 ---------------------------------------------------------------------------------------------
    def engine(self, resolved, inject=True, drop=(), extra_sim=None, base=None, extra_env=None):
        """Hand the launcher's answer to the engine's own parsers.

        An EMPTY PLANEVT value is the launcher saying "nobody named this knob", and fnx::env_* treats an empty
        string as unset (engine/src/split/src/env.hpp), so it is dropped here rather than passed as "".
        `LAUNCHER_CPU_PCT` is the launcher's own quota number, not a name the engine reads: the engine's percentage
        is FNX_CPU_PCT, which the launcher deliberately pins to 100 under a cgroup (run_strata_tp.sh:722).
        """
        env = dict(os.environ)
        for key in list(env):
            if key.startswith("S8Z_"):
                env.pop(key)
        # `base` is layer 1's own `env NAME=VALUE` list. The launcher hands everything it was given straight to the
        # engine and dumps PLANEVT only for the names it resolves itself, so a pass-through knob -- FNX_L2_*,
        # FNX_ZB_PF_SEED, FNX_L3_DROP_PROMOTED -- is in the plan and NOT in PLANEVT. Dropping it here would grade a
        # boot the boot is not.
        for one in base or ():
            name, _, value = one.partition("=")
            env[name] = value
        for name, value in resolved.items():
            if name == "LAUNCHER_CPU_PCT" or name in drop or value == "":
                env.pop(name, None)
                continue
            env[name] = value
        for name in drop:
            env.pop(name, None)
        if inject:
            env.update(SIM_SNAPSHOT)
        else:
            for name in SIM_SNAPSHOT:
                env.pop(name, None)
        if extra_sim:
            env.update({one: str(val) for one, val in extra_sim.items() if str(val) != ""})
        # an engine-side name the launcher only passes through (FNX_L2_DEFER_MARGIN_GIB, FNX_L2_RESERVE_GIB ...):
        # layer 1 puts it in the plan, layer 2 never resolves it, layer 3 must read exactly what was written
        if extra_env:
            env.update({one: str(val) for one, val in extra_env.items() if str(val) != ""})
        got = routes.run([self.sim, "--check-env"], env=env, timeout=300)
        self.assertEqual(got.returncode, 0, "layer 3 failed: %s\n%s" % (got.stdout, got.stderr))
        lines = [one for one in got.stdout.splitlines() if one.startswith("S8ZENV ")]
        self.assertEqual(len(lines), 1, "layer 3 answered %d lines" % len(lines))
        answer = {}
        for field in lines[0].split()[1:]:
            name, _, value = field.partition("=")
            answer[name] = value
        answer["_plan"] = [one for one in got.stdout.splitlines() if one.startswith("S8ZPLAN ")]
        return answer

    def chain(self, launcher_path=None, sim=None, **extra):
        """The three layers in one call, exactly as a boot walks them.

        `launcher_path` swaps layer 2 for a copy.  Step 8z M3's launcher change was drafted in
        `logs/tmp/s8z_gen_m3_launcher/run_strata_tp.sh` (the patch is `logs/tmp/s8z_gen_m3_launcher.patch`) and is now
        APPLIED to `out/run_strata_tp.sh` itself -- the file production's classic boot also reads, which is why it is
        git-untracked and backed up (`logs/tmp/run_strata_tp.sh.bak_pre_m3`).  Passing a copy still works for an A/B.
        `sim` adds engine-side fixtures (a CPU count, a card size, a look's picks) that layer 3 injects as
        /proc-shaped facts.
        """
        out = self.ctl("start", "zeroboot-grow", "--no-loop", "--dry-run", extra=extra)
        plan = launch_plan(out, "run_strata_tp.sh")
        self.assertTrue(plan, "no grow launcher plan:\n%s" % out)
        pairs, unsets, launcher, args = split_plan(plan)
        resolved, launcher_out = self.launcher(pairs, launcher_path or launcher, args)
        answer = self.engine(resolved, extra_sim=sim, base=pairs)
        return out, pairs, launcher_out, resolved, answer

    # ---- the cases ------------------------------------------------------------------------------------------
    def test_all_auto_reaches_the_engine_as_a_box_that_can_seat_its_rows(self):
        """Case 1: nobody named anything.  Bug A's shape has to be impossible at the far end of the chain."""
        out, pairs, launcher_out, resolved, answer = self.chain()
        planned = dict(one.split("=", 1) for one in pairs)
        self.assertEqual(self.build_warnings, "", "layer 3 built with warnings:\n%s" % self.build_warnings)
        # layer 1 -> layer 2: the plan's words are the launcher's words
        # The first five are names the launcher RESOLVES, so they come back as PLANEVT lines
        # (out/run_strata_tp.sh:1092's list). FNX_L2_DEFER_CONTRACT is NOT one of them: like every FNX_L2_* name it
        # is a pass-through, and a launcher export would only duplicate what layer 1 already put in the environment
        # -- and the launcher keeps its own classic default (run_strata_tp.sh:131 exports FNX_L2_RESERVE_GIB=2.0),
        # so printing the resolved name here would grade a boot the boot is not. The layer-1 assertion below plus
        # the layer-3 answer (l2_defer_contract=1) is the contract for that one.
        for name, value in (("FNX_ZERO_BOOT", "1"), ("FNX_L3_CAP_MIB", "auto"), ("FNX_L2_PF_MIN_ROWS", "auto"),
                            ("FNX_ZB_FILL_SCRATCH", "1"), ("FNX_ZB_FILL_SCRATCH_MIB", "auto"),
                            ("FNX_L2_DEFER_CONTRACT", "1")):
            self.assertEqual(planned.get(name), value, "layer 1 never planned %s=%s" % (name, value))
            if name == "FNX_L2_DEFER_CONTRACT":
                self.assertNotIn(name, resolved,
                                 "layer 2 now resolves %s, and its own default would stand in for the plan's value"
                                 % name)
                continue
            self.assertEqual(resolved.get(name), value, "layer 2 lost %s=%s" % (name, value))
        # layer 2 -> layer 3: the engine read them, and its answer is a pool the engine can actually use
        self.assertEqual(answer["zero_boot"], "1")
        self.assertEqual(answer["l3_cap_named"], "auto")
        self.assertEqual(answer["gate_mode"], "auto")
        self.assertEqual(answer["fill_scratch"], "1")
        self.assertEqual(answer["cut_host"], "1", "the host cut road is the answer to Bug B; it has to be ON")
        # Step 8z M3b: a grow boot runs the SECOND tier of its own reservation by default, and the runtime margin is
        # the card's own 2 % (l2_defer.hpp::margin_gib), not a constant
        self.assertEqual(answer["l2_defer_contract"], "1",
                         "the tier did not reserve its own later asks: the 8010's boot spent 481 MiB after printing"
                         " a 1.50 GiB reservation and the growth loop stopped distilling\n%s" % answer)
        self.assertAlmostEqual(float(answer["l2_defer_margin_gib"]), 0.24, places=3,
                               msg="the runtime margin for a 12 GiB card is 2 %% of it: %s" % answer)
        # Phase O1: the clean lane and the unowned-seat fill default to THE BOOT, so a full-auto grow boot reaches
        # the engine with both ON. Nothing in the plan set these two names -- l2_bank_pick.hpp answered them from
        # fnx::zero_boot(), which is exactly the seam that hid Bug A.
        self.assertEqual(answer["bank_clean_first"], "1",
                         "a zeroboot-grow boot did not price the clean lane first: %s" % answer)
        self.assertEqual(answer["bank_seat_fill"], "1",
                         "a zeroboot-grow boot left promote(mode=\"empty\")'s empty seats with nobody to close them: %s"
                         % answer)
        # Step 8z Phase O2: the copy-on-write overlay is a PINNED ceiling, and grow deliberately sets nothing for it --
        # an overlay nobody has measured inside a 56 GiB cgroup must not be pinned by a default. src/l3_cow.hpp reads
        # the name once, at boot, and 0 means no table and no allocation, so the supply road (expert_fill -> l3_pool /
        # the L2 banks / the prefill cut / the L1 host pairs) stays on the model's own file.
        self.assertEqual(answer["l3_cow_mib"], "0",
                         "a grow boot armed an overlay the operator never named: %s" % answer)
        self.assertAlmostEqual(float(answer["cow_gib"]), 0.0, places=3,
                               msg="a boot with no overlay billed the RAM plan for one: %s" % answer)
        # and the one line the operator reads at boot says so: fnx::mem::plan_line prints ` cow <gib>` only when the
        # plan is holding room back, so an unarmed boot prints the line it has always printed
        self.assertNotIn(" cow ", " ".join(answer["_plan"]), "a plan with no overlay printed one: %s" % answer["_plan"])
        self.assertEqual(answer["pool_too_small"], "0")
        self.assertEqual(answer["pool_no_pool"], "0")
        # 8 GiB, not 10: Step 8z M3 column 3 rebands the pool on purpose. The v3 A/B's Case 1 arm took a 14.4 GiB
        # bound and ended at pgscan_direct 10,795,638 / workingset_refault_file 20,003,035 / VmSwap 8.81 GiB with
        # ring_ffn 7.34-21.85 ms, while the 12.0 GiB arm settled at ring_ffn 1.08 ms
        # (logs/tmp/s8z_gen_m1m2_live_ab_v3.txt). fnx::mem::plan() now keeps kPlanCacheKeepGiB for the page cache,
        # which answers 9.5 GiB total on this box -- still three orders of magnitude away from Bug A's 13.
        self.assertGreaterEqual(int(answer["l3_total_mib"]), 8000,
                                "Bug A answered 13 MiB for the whole pool set: %s" % answer)
        self.assertLessEqual(int(answer["l3_total_mib"]), 11000,
                             "the pool took more than its calibration band: %s" % answer)
        self.assertNotEqual(int(answer["l3_total_mib"]), 13)
        self.assertEqual(int(answer["l3_total_mib"]), int(answer["l3_per_card_mib"]) * NCARD)
        self.assertEqual(int(answer["pools"]), NL * NCARD, "one bound per layer per card")
        self.assertGreaterEqual(int(answer["pool_bytes"]), 100 * 1024 * 1024,
                                "a pool under one expert row seats nothing (that is Bug A)")
        self.assertGreaterEqual(float(answer["lock_gib"]), 27.0, "the tables are what mlock has to cover")
        self.assertGreaterEqual(int(answer["fill_slots"]), 8, "the fill ring needs several rows in flight")
        self.assertEqual(answer["plan_ok"], "1", "the injected box must pass its own plan: %s" % answer["_plan"])
        # and the live box, where the plan may legitimately refuse: the pools still cannot be Bug A's 13 MiB
        live = self.engine(resolved, inject=False)
        self.assertEqual(live["pool_too_small"], "0", "the live box produced a pool smaller than one row")
        if live["pool_no_pool"] == "0":
            self.assertGreaterEqual(int(live["pool_bytes"]), ROW_BYTES,
                                    "a live pool that cannot seat a row is the silent 8010 shape")

    def test_named_values_survive_auto_all_the_way_down(self):
        """Case 2: the operator named MLOCK / L3 / swap / CPU.  `auto` must not overwrite a named value.

        The launcher resolved a named `auto` over an operator's `STRATA_TP_*` value on 2026-12-31, which is the
        same class of bug as Bug A one layer up: the number a boot runs on has to be the number the operator wrote.
        """
        out, pairs, launcher_out, resolved, answer = self.chain(
            **{"L3_COW_MIB": "4096", "L3_CAP_MIB": "6144", "STRATA_TP_MLOCK_MAX_GIB": "24",
               "STRATA_TP_MEM_SWAP_MAX": "32", "STRATA_TP_CPU_PCT": "75"})
        named = dict(one.split("=", 1) for one in pairs)
        self.assertEqual(named.get("FNX_L3_CAP_MIB"), "6144", "layer 1 dropped the named pool bound")
        self.assertEqual(named.get("FNX_L3_COW_MIB"), "4096",
                         "layer 1 never planned the pinned ceiling the operator named: %s" % out)
        self.assertEqual(named.get("STRATA_TP_MLOCK_MAX_GIB"), "24", "layer 1 dropped the named lock ceiling")
        self.assertEqual(resolved.get("STRATA_TP_MEM_SWAP_MAX"), "32", "layer 2 resolved the named swap away")
        self.assertEqual(launcher_out.count("PLANEVT LAUNCHER_CPU_PCT=75"), 1,
                         "the launcher's own resolved CPU percentage is not 75")
        self.assertEqual(answer["l3_cap_named"], "6144")
        self.assertEqual(int(answer["l3_per_card_mib"]), 6144)
        self.assertEqual(int(answer["l3_total_mib"]), 6144 * NCARD)
        self.assertEqual(int(answer["pool_bytes"]), 6144 * NCARD * 1024 * 1024 // (NL * NCARD),
                         "one bound split over the layers of one card")
        self.assertEqual(answer["mlock_cap"], "24", "the engine never saw the named ceiling")
        self.assertAlmostEqual(float(answer["lock_gib"]), 24.0, places=2,
                               msg="the plan locked a different amount than the operator asked for")
        self.assertEqual(answer["plan_ok"], "1", "a named 6144 + 24 has to pass the plan on this box")
        self.assertEqual(answer["pool_too_small"], "0")
        self.assertEqual(answer["zero_boot"], "1")
        # Phase O1: the operator named pool bound, lock ceiling, swap and CPU share -- NOT the bank knobs, so they
        # follow the boot. A named arm that banks must still price clean first and close its own seats.
        self.assertEqual(answer["bank_clean_first"], "1", "a named arm lost the clean lane: %s" % answer)
        self.assertEqual(answer["bank_seat_fill"], "1", "a named arm lost the seat fill: %s" % answer)
        # Phase O2 through the same named arm: the engine has to ANSWER 4096, and the plan has to hold that much room
        # back (src/l3_cow.hpp's static-init note -> engine/src/tpopt/tp_opt.hpp:556 / :568 -> need). An operator who
        # named the pool bound himself keeps it -- the overlay shrinks a formula, never a declaration -- but the
        # promise still moves `need`, which is the number the boot is refused or allowed on.
        self.assertEqual(answer["l3_cow_mib"], "4096",
                         "the named pinned ceiling never reached the engine: %s" % answer)
        self.assertAlmostEqual(float(answer["cow_gib"]), 4.0, places=3,
                               msg="the plan did not bill the overlay the operator declared: %s" % answer)
        # `fnx: plan:` carries the promise (tp_opt.hpp:607), and the promise is inside `need`: the boot that gets
        # allowed or refused is allowed or refused WITH the overlay counted, not after it. The named 6144/card pool
        # above is unchanged on purpose -- an operator's declaration is not shrunk by another formula.
        self.assertIn(" cow 4.00 ", " ".join(answer["_plan"]),
                      "the boot never printed the room it is holding back: %s" % answer["_plan"])
        self.assertGreaterEqual(float(answer["need_gib"]), 4.0,
                                "need was computed as though no overlay existed: %s" % answer)
        self.assertEqual(answer["plan_ok"], "1", "a 4 GiB overlay plus a named pool does not fit this box: %s" % answer)

    def test_switch_classic_strips_every_knob_the_engine_would_otherwise_read(self):
        """Case 3: the classic route must reach the engine with NO growth knob alive.

        The plan prints `-u NAME` for everything it strips; applying that list to the environment a grow boot would
        have handed the launcher is what a fallback actually does, so it is what is checked here -- and the engine's
        answer has to be the pre-zero-boot engine.
        """
        out_grow, pairs, launcher_out, resolved, _ = self.chain()
        classic = self.ctl("start", "classic", "--dry-run")
        plan = launch_plan(classic, "run_strata_prod_8010.sh")
        self.assertTrue(plan, "no classic launcher plan:\n%s" % classic)
        _, unsets, _, _ = split_plan(plan)
        for name in ("FNX_ZERO_BOOT", "FNX_L3_CAP_MIB", "FNX_L2_PF_MIN_ROWS", "FNX_ZB_PF_CUT_HOST",
                     "FNX_ZB_FILL_SCRATCH", "FNX_ZB_FILL_SCRATCH_MIB", "FNX_ZB_DRAIN_FLOOR_MIB",
                     "FNX_MLOCK_ORDER", "FNX_MLOCK_TOK_MIN_MIB", "STRATA_TP_MLOCK_MAX_GIB",
                     "STRATA_TP_MEM_SWAP_MAX", "STRATA_TP_CPU_PCT", "STRATA_TP_MEM_CAP_GIB", "FNX_CPU_PCT",
                     "FNX_ZB_PF_SEED", "FNX_L3_DROP_PROMOTED", "FNX_L2_DYN_SHAPE", "FNX_L2_DYN_MIN_GAIN_PT",
                     "FNX_L2_DYN_SHAPE_REF_TOKENS", "FNX_L2_RESERVE_GIB", "FNX_L2_EXTERNAL_RESERVE_GIB",
                     # Phase O1's four. Their DEFAULT is fnx::zero_boot(), so a value an operator left in a shell
                     # must not follow the automatic fallback into classic; FNX_L2_BANK_MIB itself is a knob classic
                     # reads as well, and stays out of the strip list on purpose.
                     "FNX_L2_BANK_CLEAN_FIRST", "FNX_L2_SEAT_FILL", "FNX_L2_BANK_SEAT_FILL_ROWS",
                     "FNX_L2_BANK_SEAT_FILL_MIB"):
            self.assertIn(name, unsets, "%s is not stripped for classic:\n%s" % (name, plan))
            self.assertNotIn("%s=" % name, plan, "%s is still being set for classic" % name)
        # the launcher resolved these names; the classic strip list must cover every one of them that is a knob
        leaked = [name for name in resolved
                  if name not in unsets and name != "LAUNCHER_CPU_PCT" and resolved[name] != ""
                  and (name.startswith("FNX_") or name.startswith("STRATA_TP_"))]
        self.assertEqual(leaked, [], "these resolved knobs survive a fallback to classic: %s" % leaked)
        answer = self.engine(resolved, drop=unsets)
        self.assertEqual(answer["zero_boot"], "0")
        self.assertEqual(answer["gate_mode"], "off", "a classic boot must not carry the short-pass gate")
        self.assertEqual(answer["fill_scratch"], "0", "the fill scratch is a zero-boot road only")
        # Step 8z M3b: the second tier is a zero-boot road too. Even a LEAKED FNX_L2_DEFER_CONTRACT=1 would not arm
        # it (contract_on() asks fnx::zero_boot() first), and the strip list is what keeps the name out of the log.
        self.assertEqual(answer["l2_defer_contract"], "0",
                         "a stripped environment ran the two-tier contract under classic: %s" % answer)
        # review 3: FNX_L2_DYN_SHAPE's default IS the boot, so a stripped environment must reach the engine as OFF --
        # a classic re-lay keeps the full ask and never stands down (l2_dyn_shape.hpp::shape_on).
        self.assertEqual(answer["dyn_shape"], "0",
                         "a stripped environment left the re-lay shape ON for classic: %s" % answer)
        self.assertEqual(int(answer["dyn_pairs"]), int(answer["dyn_named_pairs"]),
                         "classic must trade the whole named ask at any picks count: %s" % answer)
        # review 4: and classic's unset FNX_L2_RESERVE_GIB is kept as the 2.0 it always was, formula untouched
        self.assertEqual(answer["l2_reserve_state"], "classic-keeps-number",
                         "classic was handed a reservation rule instead of its number: %s" % answer)
        self.assertAlmostEqual(float(answer["l2_named_reserve_gib"]), 2.0, places=3,
                               msg="classic's unset reserve is no longer 2.0 GiB: %s" % answer)
        self.assertAlmostEqual(float(answer["l2_reserve_gib"]), 2.0, places=3,
                               msg="classic keeps 2.0 GiB whatever the external floor says: %s" % answer)
        # Phase O1: the same rule one layer further down. clean_lane_first() / seat_fill_on() default to
        # fnx::zero_boot(), so a STRIPPED environment must reach classic with the park-first lane it has always
        # priced in and with no seat fill at all -- one flipped byte here is a demote that parks RAM classic never
        # paid for.
        self.assertEqual(answer["bank_clean_first"], "0",
                         "a stripped environment priced the clean lane first under classic: %s" % answer)
        self.assertEqual(answer["bank_seat_fill"], "0",
                         "a stripped environment filled seats classic never had: %s" % answer)
        # Phase O2, one layer further: classic never learned src/l3_cow.hpp, and the ceiling is read at boot, so an
        # inherited FNX_L3_COW_MIB would page-lock RAM behind a tier that cannot ask for it. GROW_KNOBS now carries
        # the name, which is what makes the strip reach the engine as 0 -- and the RAM plan stays unbilled.
        self.assertEqual(answer["l3_cow_mib"], "0",
                         "a stripped environment armed the copy-on-write overlay for classic: %s" % answer)
        self.assertAlmostEqual(float(answer["cow_gib"]), 0.0, places=3,
                               msg="classic was billed room for an overlay it cannot pin: %s" % answer)
        self.assertNotIn(" cow ", " ".join(answer["_plan"]),
                         "a stripped classic boot printed an overlay it cannot pin: %s" % answer["_plan"])


    # ---- Step 8z M3: the four figures the v3 A/B left on the table, checked across the hand-offs -----------------
    # Layer 2 is the launcher that would actually boot this box.  M3's auto-CPU_PCT rule is in out/run_strata_tp.sh
    # since the confirmation turn, so the real file is the subject; S8Z_M3_LAUNCHER overrides it (that is how the
    # review round ran against logs/tmp/s8z_gen_m3_launcher/run_strata_tp.sh before the patch was applied), and the
    # draft copy stays as the last candidate so the review evidence can still be reproduced on a box whose launcher
    # has not been touched.
    M3_LAUNCHER_CANDIDATES = (os.environ.get("S8Z_M3_LAUNCHER", ""),
                              os.path.join(WORK, "run_strata_tp.sh"),
                              os.path.join(os.path.dirname(WORK), "logs", "tmp", "s8z_gen_m3_launcher",
                                           "run_strata_tp.sh"))

    def m3_launcher(self):
        """The launcher to walk layer 2 through: the override, else out/run_strata_tp.sh, else the draft copy."""
        for one in self.M3_LAUNCHER_CANDIDATES:
            if one and os.path.exists(one):
                return one
        raise unittest.SkipTest("no launcher to test: neither out/run_strata_tp.sh nor the draft copy exists")

    def test_the_cpu_share_the_launcher_picks_is_the_share_the_engine_would_pick(self):
        """Layer 2's awk and layer 3's fnx::mem::plan_cpu_share have to answer the SAME percentage.

        Column 3's `CPU_PCT=auto` is one rule written twice on purpose -- once where the cgroup is set (the launcher)
        and once where the engine reasons about its own box -- and a v3 measured it wrong: 87 % of the CPUs ran
        `ring_ffn 7.34-21.85 ms` while 75 % ran 1.08 ms (logs/tmp/s8z_gen_m1m2_live_ab_v3.txt's decprof lines).
        The launcher names the CPU count it used, so the desk hands that count to the engine and compares percentages
        -- no arithmetic is repeated here.
        """
        launcher = self.m3_launcher()
        out, pairs, launcher_out, resolved, answer = self.chain(
            launcher_path=launcher, sim={"S8Z_SIM_LOGICAL_CPUS": ""})
        planned = dict(one.split("=", 1) for one in pairs)
        self.assertEqual(planned.get("STRATA_TP_CPU_PCT"), "auto", "layer 1 no longer asks the box for its share")
        got = resolved.get("LAUNCHER_CPU_PCT", "")
        self.assertTrue(got.isdigit(), "layer 2 did not resolve CPU_PCT:\n%s" % launcher_out[:4000])
        said = [one for one in launcher_out.splitlines() if one.startswith("[auto] CPU_PCT=")]
        self.assertEqual(len(said), 1, "layer 2 must say the arithmetic it used:\n%s" % launcher_out[:4000])
        # "[auto] CPU_PCT=75: 32 allowed CPUs minus ..." -- the count the launcher measured, read back, not assumed
        m = re.search(r"\[auto\] CPU_PCT=(\d+):\s*(\d+) allowed CPUs", launcher_out)
        self.assertTrue(m, "layer 2's line does not name the CPU count it used: %r" % said[:1])
        launch_pct, launch_cpus = int(m.group(1)), int(m.group(2))
        self.assertEqual(launch_pct, int(got), "layer 2's own answer and its line disagree")
        again = self.engine(resolved, extra_sim={"S8Z_SIM_LOGICAL_CPUS": launch_cpus})
        self.assertEqual(int(again["auto_cpu_logical"]), launch_cpus, "layer 3 did not read the injected box")
        self.assertEqual(int(again["auto_cpu_pct"]), launch_pct,
                         "the awk in layer 2 answered %d%% and fnx::mem::plan_cpu_pct answered %s%% for the same %d"
                         " CPUs" % (launch_pct, again["auto_cpu_pct"], launch_cpus))
        self.assertGreaterEqual(int(again["auto_cpu_workers"]), 1,
                                "the share has to leave the engine's workers at least one CPU")
        self.assertLessEqual(int(again["auto_cpu_pct"]), 80,
                             "the over-dense band this calibration exists to avoid is above 80 % (v3 ran 87 %)")

    def test_the_growth_loops_free_floor_arrives_as_the_tiers_reservation(self):
        """`--free-mib-floor 1536` and the engine's reservation must be ONE number by the time CUDA is asked.

        Column 4's single source of truth: layer 1 converts the loop's MiB floor into
        FNX_L2_EXTERNAL_RESERVE_GIB, layer 2 passes it through, and layer 3's fnx::l2res -- with
        FNX_L2_RESERVE_GIB=auto, grow's default and the WORD for "nobody named a number" (review 4: a 0 is an
        operator's own number, not a spelling of auto) -- answers the GiB the tier leaves free on a card of the size
        the desk names.  On a 12 GiB card with the loop holding 1.5 GiB, the answer is 1.5, not the 2.0 GiB
        l2_pf.cu used to hardcode over the operator's knob.
        """
        out, pairs, launcher_out, resolved, answer = self.chain(sim={"S8Z_SIM_GPU_TOTAL_GIB": "12"})
        planned = dict(one.split("=", 1) for one in pairs)
        self.assertEqual(planned.get("FNX_L2_EXTERNAL_RESERVE_GIB"), "1.500",
                         "layer 1 did not derive the reservation floor from GROW_FREE_MIB_FLOOR")
        self.assertEqual(planned.get("FNX_L2_RESERVE_GIB"), "auto",
                         "grow still names a number the formula should weigh (the word is auto, not 0)")
        # layer 2 resolves only its own names (run_strata_tp.sh:1083's PLANEVT list), and passes everything else
        # straight through to the engine -- so the check here is "it neither dropped it nor rewrote it", and the
        # proof it arrived is layer 3's own answer below.
        self.assertIn("FNX_L2_EXTERNAL_RESERVE_GIB=1.500", pairs, "layer 1 never put the floor in the environment")
        self.assertIn(resolved.get("FNX_L2_EXTERNAL_RESERVE_GIB", "1.500"), ("1.500",),
                      "layer 2 rewrote a knob it does not resolve")
        self.assertAlmostEqual(float(answer["l2_external_reserve_gib"]), 1.5, places=3)
        # the engine's own reader: kNoNumber (-1) plus l2_reserve_state=auto, which is what makes "0" mean 0 again
        self.assertEqual(answer["l2_reserve_state"], "auto", "layer 3 did not read the word as auto: %s" % answer)
        self.assertAlmostEqual(float(answer["l2_named_reserve_gib"]), -1.0, places=3,
                               msg="an auto boot must reach fnx::l2res with no number: %s" % answer)
        self.assertAlmostEqual(float(answer["l2_reserve_gib"]), 1.5, places=3,
                               msg="the tier kept %s GiB on a 12 GiB card while the loop asks for 1.5: %s"
                                   % (answer["l2_reserve_gib"], answer))
        self.assertEqual(answer["l2_reserve_over_ceiling"], "0", "1.5 GiB of a 12 GiB card is inside the ceiling")
        # M3b's margin: the word answers 2 % of THIS card, and a named number replaces the formula whole
        named_margin = self.engine(resolved, extra_sim={"S8Z_SIM_GPU_TOTAL_GIB": "24"}, base=pairs)
        self.assertAlmostEqual(float(named_margin["l2_defer_margin_gib"]), 0.48, places=3,
                               msg="a 24 GiB card wants 2 %% of itself, not a constant: %s" % named_margin)
        fixed = self.engine(resolved, extra_env={"FNX_L2_DEFER_MARGIN_GIB": "1.25"}, base=pairs)
        self.assertAlmostEqual(float(fixed["l2_defer_margin_gib"]), 1.25, places=3,
                               msg="an operator's margin is his own number: %s" % fixed)
        # and the ceiling says no out loud when somebody asks a 12 GiB card for more than a quarter of it
        tight = self.engine(resolved, extra_sim={"S8Z_SIM_GPU_TOTAL_GIB": "8", "FNX_L2_EXTERNAL_RESERVE_GIB": "6.0"},
                          base=pairs)
        self.assertEqual(tight["l2_reserve_over_ceiling"], "1", "an over-ceiling floor must be reported, not swallowed")
        self.assertLessEqual(float(tight["l2_reserve_gib"]), 2.0, "the ceiling is 25 % of the card")

    def test_a_short_look_arrives_shaped_and_a_long_look_arrives_untouched(self):
        """The re-lay's shape is decided by the engine at the far end, not by a number typed in a script.

        FNX_L2_DYN_SHAPE=1 with FNX_L2_DYN_N=256 (l2_offload.hpp:77 reads it), and the ratio's BASIS is the model's
        own reference turn -- FNX_L2_DYN_SHAPE_REF_TOKENS x TOPK x NL (l2_dyn_shape.hpp), 2,048 x 10 x 48 = 983,040
        picks on this build.  The old draft divided by the 16,384-pick FNX_L2_DYN_MIN_PICKS floor, which every turn
        above 35 tokens had already passed, so the shape was dead on the box; the numbers below are the v3 run's own
        windows at their real scale (33,600 / 221,000 / 8,451,000 picks), not a 690-pick fixture.
        """
        out, pairs, launcher_out, resolved, long_look = self.chain(
            sim={"S8Z_SIM_DYN_PICKS": "8451000"}, L2_DYN_N="256")
        self.assertIn("FNX_L2_DYN_SHAPE=1", pairs, "grow does not stand the guard up")
        self.assertIn("FNX_L2_DYN_N=256", pairs, "layer 1 lost the named pairs")
        self.assertEqual(int(long_look["dyn_named_pairs"]), 256, "layer 2 lost the named pairs")
        self.assertEqual(int(long_look["dyn_floor_picks"]), 16384, "the floor is the engine's own default")
        self.assertEqual(int(long_look["dyn_ref_tokens"]), 2048, "the reference turn is the engine's own default")
        self.assertEqual(int(long_look["dyn_ref_picks"]), 983040,
                         "layer 3's basis is not ref_tokens x TOPK x NL for this build: %s" % long_look)
        self.assertEqual(int(long_look["dyn_pairs"]), 256,
                         "long-A-cold's 8,451,000 picks is full evidence and must move exactly what it moved before")
        # short-warm: the window the v3 run traded 249 pairs in (221,000 picks) now stays inside a quarter of the ask
        warm = self.engine(resolved, extra_sim={"S8Z_SIM_DYN_PICKS": "221000"}, base=pairs)
        self.assertLessEqual(int(warm["dyn_pairs"]), 64,
                             "the 221,000-pick short-warm window must ask at most DYN_N/4 = 64 pairs, it asked %s"
                             % warm["dyn_pairs"])
        self.assertGreaterEqual(int(warm["dyn_pairs"]), 1, "and it never asks for nothing")
        probe = self.engine(resolved, extra_sim={"S8Z_SIM_DYN_PICKS": "33600"}, base=pairs)
        self.assertLessEqual(int(probe["dyn_pairs"]), 32,
                             "a 70-token probe (33,600 picks) must stay in the low band, it asked %s\n%s"
                             % (probe["dyn_pairs"], probe))
        self.assertGreaterEqual(int(probe["dyn_pairs"]), 1, "and it never asks for nothing")
        # the basis is a model property the operator can restate: doubling the reference halves the ask
        longer = self.engine(resolved, extra_sim={"S8Z_SIM_DYN_PICKS": "33600",
                                                  "FNX_L2_DYN_SHAPE_REF_TOKENS": "4096"}, base=pairs)
        self.assertEqual(int(longer["dyn_ref_picks"]), 1966080,
                         "layer 2 or 3 lost the declared reference turn: %s" % longer)
        self.assertLessEqual(int(longer["dyn_pairs"]), int(probe["dyn_pairs"]),
                             "a longer reference turn must not make the same probe look MORE evidenced")
        off = self.engine(resolved, extra_sim={"S8Z_SIM_DYN_PICKS": "33600", "FNX_L2_DYN_SHAPE": "0"}, base=pairs)
        self.assertEqual(int(off["dyn_pairs"]), 256, "FNX_L2_DYN_SHAPE=0 must be the pre-M3 build, byte for byte")


if __name__ == "__main__":
    unittest.main(verbosity=2)
