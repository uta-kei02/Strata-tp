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
    def engine(self, resolved, inject=True, drop=()):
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

    def chain(self, **extra):
        """The three layers in one call, exactly as a boot walks them."""
        out = self.ctl("start", "zeroboot-grow", "--no-loop", "--dry-run", extra=extra)
        plan = launch_plan(out, "run_strata_tp.sh")
        self.assertTrue(plan, "no grow launcher plan:\n%s" % out)
        pairs, unsets, launcher, args = split_plan(plan)
        resolved, launcher_out = self.launcher(pairs, launcher, args)
        return out, pairs, launcher_out, resolved, self.engine(resolved)

    # ---- the cases ------------------------------------------------------------------------------------------
    def test_all_auto_reaches_the_engine_as_a_box_that_can_seat_its_rows(self):
        """Case 1: nobody named anything.  Bug A's shape has to be impossible at the far end of the chain."""
        out, pairs, launcher_out, resolved, answer = self.chain()
        planned = dict(one.split("=", 1) for one in pairs)
        self.assertEqual(self.build_warnings, "", "layer 3 built with warnings:\n%s" % self.build_warnings)
        # layer 1 -> layer 2: the plan's words are the launcher's words
        for name, value in (("FNX_ZERO_BOOT", "1"), ("FNX_L3_CAP_MIB", "auto"), ("FNX_L2_PF_MIN_ROWS", "auto"),
                            ("FNX_ZB_FILL_SCRATCH", "1"), ("FNX_ZB_FILL_SCRATCH_MIB", "auto")):
            self.assertEqual(planned.get(name), value, "layer 1 never planned %s=%s" % (name, value))
            self.assertEqual(resolved.get(name), value, "layer 2 lost %s=%s" % (name, value))
        # layer 2 -> layer 3: the engine read them, and its answer is a pool the engine can actually use
        self.assertEqual(answer["zero_boot"], "1")
        self.assertEqual(answer["l3_cap_named"], "auto")
        self.assertEqual(answer["gate_mode"], "auto")
        self.assertEqual(answer["fill_scratch"], "1")
        self.assertEqual(answer["cut_host"], "1", "the host cut road is the answer to Bug B; it has to be ON")
        self.assertEqual(answer["pool_too_small"], "0")
        self.assertEqual(answer["pool_no_pool"], "0")
        self.assertGreaterEqual(int(answer["l3_total_mib"]), 10000,
                                "Bug A answered 13 MiB for the whole pool set: %s" % answer)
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
            **{"L3_CAP_MIB": "6144", "STRATA_TP_MLOCK_MAX_GIB": "24",
               "STRATA_TP_MEM_SWAP_MAX": "32", "STRATA_TP_CPU_PCT": "75"})
        named = dict(one.split("=", 1) for one in pairs)
        self.assertEqual(named.get("FNX_L3_CAP_MIB"), "6144", "layer 1 dropped the named pool bound")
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
                     "STRATA_TP_MEM_SWAP_MAX", "STRATA_TP_CPU_PCT", "STRATA_TP_MEM_CAP_GIB", "FNX_CPU_PCT"):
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
