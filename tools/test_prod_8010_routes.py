#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Step 8b-7 / production 8010's two routes: the deploy script and the controller, tested without production.

`out/Strata/scripts/deploy_prod_8010_grow.sh` and `out/Strata/scripts/prod_8010_ctl.sh` are the two halves of a
desk that can put the growing route beside the shipping one and move between them in one command.  Both halves are
judged here on paper and in a temp directory only:

  * the deploy is run for real into a temp tree -- so the copies it promises are *bytes on disk*, not symlinks into
    `logs/tmp/` (which a sweep deletes), and the classic home is shown to come out byte-for-byte untouched;
  * the controller is run with `--dry-run` -- the plan it prints is the contract the operator reads before touching
    production, so the plan's `env` list is asserted token by token: `classic` must strip every growth knob, and
    `zeroboot-grow` must compose them, carry the adopted ledger and name the same `--out-dir` the loop will use;
  * where a live server is needed, a `ThreadingHTTPServer` on a spare port plays the part.  Production's 8010 is
    never the target of a test, and no card, engine or bank is touched: `CUDA_VISIBLE_DEVICES=""` for the lot.
"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import re
import shutil
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import l8b2_idle_loop as ll            # noqa: E402  (its parser is the contract the controller's plan must satisfy)

REPO = os.path.dirname(HERE)                                     # out/Strata
WORK = os.path.dirname(REPO)                                    # the work dir around out/
SCRIPTS = os.path.join(REPO, "scripts")
DEPLOY = os.path.join(SCRIPTS, "deploy_prod_8010_grow.sh")
CTL = os.path.join(SCRIPTS, "prod_8010_ctl.sh")

STAGE_BIN = os.path.join(WORK, "logs", "tmp", "gatec_step1", "stage_strata", "engine", "strata-split-2-sm75")
STAGE_MD5 = "019853e0f2928d32675a90a6eb3d7623"                   # logs/tmp/s8z_o2b_gateB.txt（Step 8z Phase O2-b の host 側だけ。SASS 0 行差分）
GROW_DEFAULT_KNOBS = {"FNX_ZERO_BOOT_HYDRATE_ROWS": "1024",
                      # The bound stopped being a measured number and became a measured machine: cold_budget_mib()
                      # (src/zero_boot.hpp:198-221) answers unset / empty / "auto" with the host RAM planner's own
                      # l3_auto / ncard, and the 2026-12-31 live A/B read that planner answering 12.0 GiB total
                      # (6.00 GiB a card) on this box -- the same bound the boot that passed the ceiling check
                      # carried by hand as L3_CAP_MIB=6144 (logs/tmp/s8z_gen_m1m2_live_ab.txt: "l3 12.0 total =
                      # 6.00/card ... need 41.7 left 7.9 -> ok"). 8192 and 4096 stay one name away, and an empty
                      # name is still the engine's own 4096 (zero_boot.hpp:212).
                      "FNX_L3_CAP_MIB": "auto",
                      "FNX_L2_DYN_FILE_N": "256",
                      # The re-lay's TOTAL frame, not the file-sourced part of it. Raising FNX_L2_DYN_FILE_N to 256
                      # changed nothing on the 8010 for a full bench: every swap line still read
                      # "l2: dyn: swap: 64 pairs" (logs/tmp/s8z_b1bd1_bench.log:72 / :80 / :87 / :94 / :156 / :164),
                      # because dyn_swap_n() (engine/src/split/src/l2_offload.hpp:75-79, FNX_L2_DYN_N default 64)
                      # caps the pairs a boundary may move and the file rows live INSIDE that cap. The two numbers
                      # are one decision, so they are defaulted together: 256 pairs costs 4x the measured 7.4-8.5 ms
                      # of a 64-pair swap (45.0 / 94.7 ms were the first cold looks), so ~31-34 ms at a quiet
                      # boundary -- still one round's worth on this model.
                      "FNX_L2_DYN_N": "256",
                      # s8z_b1bd1's pass2 vs pass4, same machine same prompts: long-A (17,445 tok, 0 reused)
                      # 38.18 -> 29.59 s and long-B (22,386 tok) 30.20 -> 25.82 s, Prefill 22.88 s = 1.05 s per
                      # 1,024 new tok. Bundling a layer's cold-row stage reads into four passes is -16 to -25% of
                      # the wall clock, and it fit: 736 / 754 MiB free on the 2080 Tis and 1,565 MiB on the 5070,
                      # no OOM anywhere in the case. The engine throws outside 1..8 (prefill.cu:1147), which in
                      # production is the auto-fallback to classic for nothing -- so the bound is checked here.
                      "FNX_PF_PASS": "4",
                      # Step 8z generalized M1: the tier's stream does not follow the routing, it walks the pass's
                      # slots, so a 69-token prompt paid 6,200.3 ms of slot fills for 7,368 streamed rows to answer
                      # the 381 experts a layer had been asked for, against 3,528.0 ms / 3,084 calls of the cards'
                      # own cut (logs/tmp/s8z_tier1_ple_oculink_probe.txt:14 / :19 -- 92% of that pass was bytes the
                      # cards were never going to run). "auto" asks the model instead of a constant tuned on this
                      # box: l2_pf_min_rows.hpp inverts the coupon-collector U(R) over NEXP / TOPK and the run's own
                      # measured p_cold, and the engine prints the arithmetic it used. 0 is the old build (MAXT
                      # alone), a positive number is the operator's own floor, and classic resolves to no gate at all
                      # even when nobody names it, which is what keeps a classic plan byte for byte what it was.
                      "FNX_L2_PF_MIN_ROWS": "auto",
                      # Step 8z generalized M2 (対策 A + the box-shaped numbers). FNX_ZB_FILL_SCRATCH is the switch
                      # that seats a cold row straight into the card's own pinned ring instead of asking l3_pool for
                      # it: the 2026-12-31 grow boot read 27,942 rows into the pool's bound and was refused 73,999
                      # times by a builder that was itself a refill row (logs/tmp/s8z_tier1_ple_oculink_probe.txt),
                      # and every one of those rows was then released keep=false because PR #27 -- a host copy of
                      # bytes that live in VRAM. The ring's DMA lifetime rule (fill_arena.hpp's three states and the
                      # fence-before-sync order) is unit-tested for byte equality against the synchronous road.
                      # The other three are not settings, they are facts: MLOCK 8 GiB / swap 8 GiB / CPU 50 % are
                      # what one 2026-12 machine wanted, and auto asks that machine instead (run_strata_tp.sh §5.2,
                      # with the same shape fnx::mem::plan uses). 87 % of the CPUs here is the measured 75 %-takes-
                      # wait_l3-from-6.14-to-2.31-ms curve (logs/tmp/s8z_tier1_bench.txt) generalised by the box.
                      "FNX_ZB_FILL_SCRATCH": "1",
                      "FNX_ZB_FILL_SCRATCH_MIB": "auto",
                      "STRATA_TP_MLOCK_MAX_GIB": "auto",
                      "STRATA_TP_MEM_SWAP_MAX": "auto",
                      "STRATA_TP_CPU_PCT": "auto",
                      # Step 8z generalized M3 (the four v3-bottlecols). The live A/B of 2027-01-01 finished clean --
                      # no SIGSEGV, "answered zero" 0, no output collapse -- and left four numbers on the table
                      # (logs/tmp/s8z_gen_m1m2_live_ab_v3.txt).  FNX_ZB_PF_SEED plants the rows a pass has ALREADY
                      # cut into l3_pool while there is room, without evicting anybody (l3_pool.hpp::seed_if_room):
                      # M2's fill scratch took `built` 32,680 -> 7,142 and `dropped` 25,314 -> 0, and the price was a
                      # pool at `0 ready` when the first decode window started -- `wall 58.65 ms`, `wait_l3 17.06`,
                      # `refused(building) 71,066` against the settled 3.02 ms.  FNX_L3_DROP_PROMOTED is the same
                      # ledger's other side: a row a HIGHER tier now holds (VRAM L1, or the 5070's resident set) gives
                      # its page-locked host frame back, never a seat a reader is on.  FNX_L2_DYN_SHAPE bounds one
                      # re-lay by the evidence one look has (l2_dyn_shape.hpp), because a 70-token probe moved
                      # `249 pairs` and the next long Codex turn started at `10.1%` cover -- measured against THIS
                      # model's own long turn (FNX_L2_DYN_SHAPE_REF_TOKENS x TOPK x NL = 983,040 picks here): a
                      # look's counter is rows x TOPK x NL, so the old 16,384-pick floor sat behind every turn above
                      # 35 tokens and the shape was dead code on the real box.  FNX_L2_RESERVE_GIB=auto means
                      # "nobody named a number", spelled as the WORD and not as a 0 (an operator's 0 stays his 0):
                      # the reservation comes out of l2_reserve.hpp's one formula (max of 1 GiB, 10 % of the card,
                      # and what is held OUTSIDE the engine), and that outside number is derived below from
                      # GROW_FREE_MIB_FLOOR -- until now l2_pf.cu's hardcoded 2.0 GiB floor silently outranked the
                      # operator's knob and the 5070's 1,699 MiB of free VRAM stayed out of the tier's reach.
                      # classic boots none of these: its unset FNX_L2_RESERVE_GIB reads 2.0 and resolve() keeps that
                      # number without asking the formula, and shape_on() defaults to fnx::zero_boot() = off, so a
                      # stripped classic boot gets the pre-M3 answers (seed/drop/shape exist only on zero-boot roads).
                      "FNX_ZB_PF_SEED": "1",
                      "FNX_L3_DROP_PROMOTED": "1",
                      "FNX_L2_DYN_SHAPE": "1",
                      "FNX_L2_RESERVE_GIB": "auto",
                      "FNX_L2_EXTERNAL_RESERVE_GIB": "1.500"}
# The pool bound went 8,192 -> 4,096 when Step 8z B-1 (src/prefill.cu's FNX_ZB_PF_DIRECT) took the cold rows of
# the PROMPT road off the pinned pool, and back to 8,192 when the 230-turn run on top of B-1 measured what the
# DECODE alone needs (logs/tmp/s8z_post_b1b4_gap_audit.md). 4,096 MiB / 48 layers is one 85.33 MiB slice =
# 83 rows a layer a card (l3_pool.hpp:236's self.cap_rows), while a decode round actually asks for about 92
# (180.9 cold rows / 48 layers / 2 cards): the pool is full, so l3_pool.hpp:343-353 evicts one row for every
# row it builds -- built 1,389,651 / dropped 1,389,651 inside the window, ready pinned at 8,006 -- and those
# 26.21 rows x 0.204 ms a round are 5.35 ms of the 7.33 ms a round that grow lost to classic at 100K+.
# 8,192 is 166 rows a layer, ~1.8x the demand, for `shared` 9.8 -> ~17 GiB against 34 GiB available. 12,288
# was tried first: `shared` 25 GiB pushed `available` down to 20 GiB and the model's page cache out with it
# (logs/tmp/s8z_prefill_and_tier_fill_audit.md sec.2), which is why the bound stops at 8,192.
# 256 for the re-lay is the same arithmetic one tier up: 64 rows a look against ~9,258 promotable rows a card
# never catches a domain (cover% p50 stayed at 16.8% over 31,318 decode rounds), and a 64-pair swap costs
# 7.7 ms p50 (grow log 4697-4699), so 4x of it is ~31 ms at a quiet boundary -- one round.
# Step 8z B-1 / B-4's own switches: grow stands up with NONE of them, because the engine's default already IS
# the B-1 / B-4 ON value (src/zero_boot.hpp's zb_pf_direct, l2_offload.hpp's l2_init_hot / dyn_warmup). A grow
# boot with nobody naming anything must carry no line for them, naming one 0 is the retreat, and naming one
# empty is the same boot as not naming it. The measurement knobs stay out of the default plan for the same
# reason -- an unset FNX_PF_ROWS leaves the engine's own 1,024 rows / 2 chunks (engine.cu:321-322) alone.
# Step 8z B-1b / D-1 add one more switch of the same shape. FNX_L3_FAST_PIN (engine/src/split/src/l3_pool.hpp's
# fnx::l3::fast_pin) is ON by default, and grow boots with it ON without ever naming it; naming 0 is the retreat,
# and it takes away exactly two things: the lock-free early return a `release(keep=false)` makes while the bound is
# not mapped full (off a mapped_at_ mirror that can only lag LOW, so the worst it can do is defer a drop that
# evicted nobody), and the shared-line read-modify-write every pin of an already-held row used to make on the pool's
# LRU clock. What stays put either way is the pin count, the drop at a full bound (t12 of the pool's desk test walks
# both roads and compares them line for line), and the victim order a first touch still writes.
GROW_RETREAT_KNOBS = {"ZB_PF_DIRECT": ("FNX_ZB_PF_DIRECT", "0"),
                      "L3_FAST_PIN": ("FNX_L3_FAST_PIN", "0"),
                      "L2_INIT_HOT": ("FNX_L2_INIT_HOT", "0"),
                      "L2_DYN_WARMUP": ("FNX_L2_DYN_WARMUP", "0")}
GROW_MEASURE_KNOBS = {"PF_ROWS": ("FNX_PF_ROWS", "4096"),
                      "L3_CHUNK_MIB": ("FNX_L3_CHUNK_MIB", "16"),
                      "LOAD_TRACE": ("FNX_LOAD_TRACE", "1"),
                      "PF_TIMING": ("FNX_PF_TIMING", "1"),
                      # the one the speed gap audit asked for that is still nobody's default. L2_GIB is the 5070
                      # arena's GiB bound and takes decimals (env_num, l2_offload.cu:2275/:2438) -- a value it
                      # cannot read throws and closes the whole tier (same file :2450-2452), so nothing but a
                      # number gets through. PF_PASS moved up into GROW_DEFAULT_KNOBS: pass4 is measured, so grow
                      # stands up with it now and an unset name is no longer "the engine's own answer".
                      "L2_GIB": ("FNX_L2_GIB", "9.0")}
SHIP_MD5 = "443db65350dbde071a851c9350f419be"                    # out/Strata/engine/strata-split-2-sm75
VOCAB = os.path.join(REPO, "engine", "draft_vocab_en.bin")


def md5_of(path):
    if not os.path.isfile(path):
        return ""
    h = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(argv, env=None, timeout=900):
    return subprocess.run(argv, env=env, capture_output=True, text=True, timeout=timeout)


def desk_env(root, extra=None):
    """An environment pointed at a temp tree. PROD_DIR moves every path the controller owns, so a test cannot
    reach the production mount by forgetting one variable."""
    env = dict(os.environ)
    env.update({
        "PROD_DIR": root,
        "PROD_ROOT": root,
        "CUDA_VISIBLE_DEVICES": "",
        "STRATA_TP_PYTHON": sys.executable,
        "GROW_STOP_WAIT_S": "2",
        "GROW_PORT_WAIT_S": "2",
        "GROW_HEALTH_WAIT_S": "5",
    })
    # The bench knobs are exactly what these tests argue about, so whoever ran the test must not be able to
    # hand one in from their own shell -- an unset ZB_HYDRATE_ROWS is a different plan from an empty one now.
    for key in ("ZB_SWAP_FLOOR_MIB", "ZB_HYDRATE_ROWS", "L3_CAP_MIB", "L2_DYN_FILE", "L2_DYN_FILE_N",
                "L2_DYN_N", "ZB_PF_DIRECT", "L3_FAST_PIN", "L2_INIT_HOT", "L2_DYN_WARMUP", "PF_ROWS",
                "L3_CHUNK_MIB", "LOAD_TRACE", "PF_TIMING", "PF_PASS", "L2_GIB",
                # The M1/M2 names and the launcher's OWN names for the box-shaped three: grow inherits a value that
                # is already in the environment under FNX_L3_CAP_MIB / STRATA_TP_* before it answers "auto" of its
                # own, so a developer's shell must not be able to move a default plan in either direction.
                "L2_PF_MIN_ROWS", "ZB_FILL_SCRATCH", "ZB_FILL_SCRATCH_MIB", "ZB_SEAT_SLACK_ROWS",
                "ZB_PF_CUT_HOST",
                "MLOCK_MAX_GIB", "MEM_SWAP_MAX", "CPU_PCT", "MEM_CAP_GIB",
                "FNX_L3_CAP_MIB", "STRATA_TP_MLOCK_MAX_GIB", "STRATA_TP_MEM_SWAP_MAX",
                "STRATA_TP_CPU_PCT", "STRATA_TP_MEM_CAP_GIB",
                # Phase O2's pinned ceiling: grow deliberately sets NOTHING for it, so a developer's shell that
                # happens to carry FNX_L3_COW_MIB would otherwise plan an overlay the production boot has no idea
                # it was about to pin (src/l3_cow.hpp reads the name exactly once, at boot).
                "L3_COW_MIB", "FNX_L3_COW_MIB"):
        env.pop(key, None)
    for key, value in (extra or {}).items():
        env[key] = str(value)
    return env


def read_text(path):
    with open(path, encoding="utf-8") as handle:
        return handle.read()


def _tmp(tag):
    return tempfile.mkdtemp(prefix="prod8010-%s-" % tag)


class _MockServer(http.server.BaseHTTPRequestHandler):
    """A stand-in for a live 8010: it answers the doors the controller reads, and remembers every request."""

    protocol_version = "HTTP/1.1"

    def _send(self, code, payload=b"{}"):
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        if payload:
            self.wfile.write(payload)

    def do_GET(self):                                          # noqa: N802
        self.server.hits.append(("GET", self.path))
        if self.path == "/health":
            self._send(200, b'{"ok":true}')
        else:
            self._send(404)

    def do_POST(self):                                         # noqa: N802
        size = int(self.headers.get("content-length") or 0)
        body = self.rfile.read(size).decode("utf-8", "replace") if size else ""
        self.server.hits.append(("POST", self.path, body))
        if self.path == "/v1/l2/fold":
            if "reload" in body:
                self._send(200, json.dumps({"ok": True, "gen": 3, "rows": 0, "noted": 0, "took_ms": 1.0,
                                            "arena_seats": 0, "fired": 0, "dec_fired": 0}).encode())
            else:
                self._send(200, json.dumps({"ok": True, "armed": 1, "gen": 2, "noted": 6, "arena_seats": 3,
                                            "fired": 732, "dec_fired": 24350, "no_mirror": 5}).encode())
        elif self.path == "/v1/l8/tap":
            self._send(200, json.dumps({"ok": True, "armed": 1, "gen": 3, "cap": 2048,
                                        "out": self.server.tap_out}).encode())
        else:
            self._send(404)

    def log_message(self, *args, **kwargs):                    # noqa: D401
        pass


def mock_serve(tap_out):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockServer)
    server.hits = []
    server.tap_out = tap_out
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    return server, int(server.server_address[1]), worker


def free_port():
    """A port nobody holds.  `start` refuses a busy port so it cannot claim an incumbent's /health 200 as its own;
    a test that wants the *rest* of the pre-flight to run has to hand it a port that is actually open."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = int(probe.getsockname()[1])
    probe.close()
    return port


class DeployTestCase(unittest.TestCase):
    """The deploy really deploys: bytes, MD5 gates, and a classic home that cannot have noticed."""

    @classmethod
    def setUpClass(cls):
        cls.root = _tmp("deploy")
        cls.classic = os.path.join(cls.root, "Strata")
        os.makedirs(os.path.join(cls.classic, "engine"))
        with open(os.path.join(cls.classic, "engine", "strata-split-2-sm75"), "wb") as handle:
            handle.write(b"the shipping engine, untouched by this script\n")
        cls.classic_md5 = md5_of(os.path.join(cls.classic, "engine", "strata-split-2-sm75"))
        with open(os.path.join(cls.root, "strata_tp.prod.conf"), "wb") as handle:
            handle.write(b"# a stand-in conf\n")
        # a small stand-in for the 138 MB stage binary, so the byte-for-byte checks stay cheap
        cls.fake_bin = os.path.join(cls.root, "stage-stand-in")
        with open(cls.fake_bin, "wb") as handle:
            handle.write(b"the proven reload build, this time in miniature\n" * 4096)
        cls.grow = os.path.join(cls.root, "Strata-grow")
        cls.state = os.path.join(cls.root, "grow_state_8010")
        got = run(["bash", DEPLOY, "--dest", cls.grow, "--state", cls.state,
                   "--bin-src", cls.fake_bin, "--bin-md5", md5_of(cls.fake_bin),
                   "--vocab-src", VOCAB, "--vocab-md5", md5_of(VOCAB)], env=desk_env(cls.root))
        if got.returncode != 0:
            raise AssertionError("the deploy failed: %s\n%s" % (got.stdout, got.stderr))
        cls.deploy_out = got.stdout

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_scripts_parse_with_bash(self):
        for one in (DEPLOY, CTL):
            self.assertTrue(os.access(one, os.X_OK), "%s is not executable" % one)
            got = run(["bash", "-n", one])
            self.assertEqual(got.returncode, 0, "%s: %s" % (one, got.stderr))
            self.assertEqual(got.stderr.strip(), "", "%s printed to stderr: %s" % (one, got.stderr))

    def test_both_scripts_expect_the_same_proven_stage_binary(self):
        """Two hard-coded numbers drift: the deploy script and the controller have to want one build."""
        pats = {DEPLOY: r'BIN_MD5="\$\{BIN_MD5:-([0-9a-f]{32})\}"',
                CTL: r'GROW_BIN_MD5="\$\{GROW_BIN_MD5:-([0-9a-f]{32})\}"'}
        for one, pat in sorted(pats.items()):
            got = re.search(pat, read_text(one))
            self.assertTrue(got, "%s no longer states the stage md5 it expects in one place" % one)
            self.assertEqual(got.group(1), STAGE_MD5,
                             "%s expects %s while the tools expect %s (logs/tmp/s8b23_gateB.txt)"
                             % (os.path.basename(one), got.group(1), STAGE_MD5))

    def test_no_pkill_and_cuda_launch_blocking_refused(self):
        for one in (DEPLOY, CTL):
            text = read_text(one)
            lines = text.splitlines()
            # the header is everything up to the shell's own `set -euo pipefail` line (a doc line that merely
            # quotes those words must not become the boundary, or the comment test below reads the header as code)
            at = [i for i, line in enumerate(lines) if line.strip() == "set -euo pipefail"]
            self.assertTrue(at, "%s has no `set -euo pipefail` line of its own" % one)
            body = "\n".join(line for line in lines[at[0] + 1:] if not line.lstrip().startswith("#"))
            self.assertNotIn("pkill", body, "%s kills a process by name somewhere below its header" % one)
            self.assertIn("set -euo pipefail", text)
        ctl_text = read_text(CTL)
        self.assertIn("env -u CUDA_LAUNCH_BLOCKING", ctl_text)      # grow: stripped from the child's environment
        self.assertIn("CUDA_LAUNCH_BLOCKING", ctl_text.split("GROW_KNOBS", 1)[1].split(")", 1)[0])

    def test_engine_bits_are_real_copies(self):
        bin_dst = os.path.join(self.grow, "engine", "strata-split-2-sm75")
        self.assertTrue(os.path.isfile(bin_dst))
        self.assertFalse(os.path.islink(bin_dst), "the deployed binary must not be a symlink into logs/tmp/")
        self.assertEqual(md5_of(bin_dst), md5_of(self.fake_bin))
        self.assertEqual(os.stat(bin_dst).st_size, os.stat(self.fake_bin).st_size)
        self.assertTrue(os.access(bin_dst, os.X_OK))
        vocab_dst = os.path.join(self.grow, "engine", "draft_vocab_en.bin")
        self.assertFalse(os.path.islink(vocab_dst))
        self.assertEqual(md5_of(vocab_dst), md5_of(VOCAB))
        link = os.path.join(self.grow, "engine", "strata-split-2")
        self.assertTrue(os.path.islink(link))
        self.assertEqual(os.readlink(link), "strata-split-2-sm75")
        self.assertEqual(md5_of(os.path.realpath(link)), md5_of(self.fake_bin))

    def test_trees_copied_without_build_leftovers(self):
        self.assertTrue(os.path.isfile(os.path.join(self.grow, "terminal", "serve", "server.py")))
        self.assertTrue(os.path.isfile(os.path.join(self.grow, "tools", "l8b2_online_idle.py")))
        self.assertTrue(os.path.isfile(os.path.join(self.grow, "tools", "l8b2_idle_loop.py")))
        self.assertTrue(os.path.isfile(os.path.join(self.grow, "tools", "l8_bench_online_exp.jsonl")))
        self.assertTrue(os.path.isfile(os.path.join(self.grow, "scripts", "prod_8010_ctl.sh")))
        # the 1.2 GB build leftover, the logs and the test scratch must not ride along
        self.assertFalse(os.path.exists(os.path.join(self.grow, "terminal", "engine")))
        self.assertFalse(os.path.exists(os.path.join(self.grow, "terminal", "logs")))
        for leaf, _dirs, files in os.walk(self.grow):
            for name in files:
                self.assertFalse(name.endswith(".pyc"), "%s rode along" % os.path.join(leaf, name))
            self.assertNotIn("__pycache__", leaf.split(os.sep))
            self.assertFalse(os.path.basename(leaf).startswith("tmpl7cry"), "%s rode along" % leaf)

    def test_state_seeded_without_clobbering(self):
        self.assertTrue(os.path.isdir(os.path.join(self.state, "live", "tap")))
        self.assertTrue(os.path.isdir(os.path.join(self.state, "live", "base")))
        self.assertTrue(os.path.isdir(os.path.join(self.state, "live", "adopted")))
        boot = os.path.join(self.state, "live", "fold_source_boot.txt")
        self.assertTrue(os.path.isfile(boot))
        self.assertEqual(os.path.getsize(boot), 0, "the mother's ledger is the empty one")
        receipt = os.path.join(self.state, "deploy.json")
        doc = json.loads(read_text(receipt))
        self.assertEqual(doc["bin_md5"], md5_of(self.fake_bin))
        self.assertEqual(doc["vocab_md5"], md5_of(VOCAB))
        self.assertEqual(doc["classic_bin_md5"], self.classic_md5)

        # a running adoption must survive a re-deploy: boot ledger, state.json and an adopted generation
        with open(boot, "w", encoding="utf-8") as handle:
            handle.write("# an adopted row, kept across deploys\nbank=x\n")
        gen = os.path.join(self.state, "live", "adopted", "gen_0007")
        os.makedirs(gen, exist_ok=True)
        led = os.path.join(gen, "fold_source_adopted.txt")
        with open(led, "w", encoding="utf-8") as handle:
            handle.write("bank=adopted\n")
        with open(os.path.join(self.state, "state.json"), "w", encoding="utf-8") as handle:
            json.dump({"active_generation": 7, "active_ledger": led}, handle)
        again = run(["bash", DEPLOY, "--dest", self.grow, "--state", self.state,
                     "--bin-src", self.fake_bin, "--bin-md5", md5_of(self.fake_bin),
                     "--vocab-src", VOCAB, "--vocab-md5", md5_of(VOCAB)], env=desk_env(self.root))
        self.assertEqual(again.returncode, 0, again.stdout + again.stderr)
        self.assertEqual(read_text(boot), "# an adopted row, kept across deploys\nbank=x\n")
        doc = json.loads(read_text(os.path.join(self.state, "state.json")))
        self.assertEqual(int(doc["active_generation"]), 7)
        self.assertTrue(os.path.isfile(led))

    def test_classic_home_is_untouched(self):
        self.assertEqual(md5_of(os.path.join(self.classic, "engine", "strata-split-2-sm75")), self.classic_md5)
        self.assertFalse(os.path.exists(os.path.join(self.classic, "terminal")))
        self.assertFalse(os.path.exists(os.path.join(self.classic, "tools")))
        self.assertFalse(os.path.exists(os.path.join(self.classic, "grow_state_8010")))

    def test_md5_gate_refuses_an_unproven_binary(self):
        got = run(["bash", DEPLOY, "--dest", os.path.join(self.root, "elsewhere"),
                   "--state", os.path.join(self.root, "elsewhere_state"),
                   "--bin-src", self.classic + "/engine/strata-split-2-sm75",
                   "--bin-md5", STAGE_MD5, "--vocab-src", VOCAB, "--vocab-md5", md5_of(VOCAB)],
                  env=desk_env(self.root))
        self.assertEqual(got.returncode, 62, got.stdout + got.stderr)
        self.assertIn("MD5", got.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.root, "elsewhere")))

    def test_dest_inside_the_classic_home_is_refused(self):
        got = run(["bash", DEPLOY, "--dest", os.path.join(self.classic, "Strata-grow"),
                   "--state", os.path.join(self.root, "in_state"),
                   "--bin-src", self.fake_bin, "--bin-md5", md5_of(self.fake_bin),
                   "--vocab-src", VOCAB, "--vocab-md5", md5_of(VOCAB)], env=desk_env(self.root))
        self.assertEqual(got.returncode, 63, got.stdout + got.stderr)

    def test_dry_run_writes_nothing(self):
        fresh = _tmp("dry")
        try:
            before = sorted(p.replace(fresh, "") for p in _walk(fresh))
            got = run(["bash", DEPLOY, "--dry-run", "--dest", os.path.join(fresh, "Strata-grow"),
                       "--state", os.path.join(fresh, "grow_state_8010"),
                       "--bin-src", self.fake_bin, "--bin-md5", md5_of(self.fake_bin),
                       "--vocab-src", VOCAB, "--vocab-md5", md5_of(VOCAB)], env=desk_env(fresh))
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            self.assertIn("DRY-RUN", got.stdout)
            self.assertIn(md5_of(self.fake_bin), got.stdout)
            after = sorted(p.replace(fresh, "") for p in _walk(fresh))
            self.assertEqual(before, after, "a dry-run deploy wrote somewhere: %s" % (set(after) - set(before)))
        finally:
            shutil.rmtree(fresh, ignore_errors=True)


def loop_argv_of(plan_line):
    """The loop's argv out of a `PLAN: setsid nohup ... >> log 2>&1 &` line -- the shell parts cut away."""
    tokens = shlex.split(plan_line)
    at = [i for i, one in enumerate(tokens) if one.endswith("l8b2_idle_loop.py")][0]
    rest = tokens[at + 1:]
    stop = [i for i, one in enumerate(rest) if one.startswith(">") or one.startswith("2>") or one == "&"]
    return rest[:min(stop)] if stop else rest


def _walk(root):
    for leaf, dirs, files in os.walk(root):
        for name in dirs + files:
            yield os.path.join(leaf, name)


class ControllerPlanTestCase(unittest.TestCase):
    """`--dry-run` is what an operator reads before touching 8010, so the plan's environment is the contract."""

    @classmethod
    def setUpClass(cls):
        cls.root = _tmp("ctl")
        cls.grow = os.path.join(cls.root, "Strata-grow")
        cls.state = os.path.join(cls.root, "grow_state_8010")
        cls.route = os.path.join(cls.root, "prod_8010.route")
        os.makedirs(os.path.join(cls.root, "Strata", "engine"))
        cls.bin = os.path.join(cls.root, "stage-stand-in")
        with open(cls.bin, "wb") as handle:
            handle.write(b"the proven reload build, in miniature\n" * 2048)
        cls.bin_md5 = md5_of(cls.bin)
        got = run(["bash", DEPLOY, "--dest", cls.grow, "--state", cls.state,
                   "--bin-src", cls.bin, "--bin-md5", cls.bin_md5,
                   "--vocab-src", VOCAB, "--vocab-md5", md5_of(VOCAB)], env=desk_env(cls.root))
        if got.returncode != 0:
            raise AssertionError(got.stdout + got.stderr)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def ctl(self, *argv, extra=None):
        env = {"GROW_BIN_MD5": self.bin_md5}
        env.update(extra or {})
        return run(["bash", CTL] + list(argv), env=desk_env(self.root, env))

    def test_classic_plan_strips_every_growth_knob(self):
        got = self.ctl("start", "classic", "--dry-run")
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        line = [one for one in got.stdout.splitlines() if "run_strata_prod_8010.sh" in one]
        self.assertTrue(line, "no classic launch plan:\n%s" % got.stdout)
        plan = line[0]
        for knob in ("FNX_ZERO_BOOT", "FNX_ZB_CUT_PARALLEL", "FNX_ZB_LOOKAHEAD", "FNX_PF_DELTA_SWAP",
                     "FNX_PF_DELTA_FOLD", "FNX_PF_DELTA_FOLD_SEAT", "FNX_PF_DELTA_FOLD_DEC",
                     "FNX_PF_DELTA_FOLD_MIB", "FNX_PF_DELTA_FOLD_SRC", "FNX_TAP_SPEC", "FNX_TAP_OUT",
                     "FNX_L4_CATALOG", "L8B2_OUT", "ZB128_L8_OUT", "ZB128_HDD", "FNX_PF_TIMING",
                     "FNX_ZERO_BOOT_HYDRATE_ROWS", "FNX_L3_CAP_MIB", "FNX_L2_DYN_FILE", "FNX_L2_DYN_FILE_N",
                     "FNX_L2_DYN_N",
                     "FNX_ZB_PF_DIRECT", "FNX_L3_FAST_PIN", "FNX_L2_INIT_HOT", "FNX_L2_DYN_WARMUP",
                     "FNX_L2_DYN_WARMUP_LOOKS",
                     "FNX_PF_ROWS", "FNX_L3_CHUNK_MIB", "FNX_LOAD_TRACE", "FNX_PF_PASS", "FNX_L2_GIB",
                     "FNX_L3_COW_MIB"):
            self.assertIn("-u %s" % knob, plan, "%s is not stripped for classic:\n%s" % (knob, plan))
            self.assertNotIn("%s=" % knob, plan, "%s is still being set for classic:\n%s" % (knob, plan))
        self.assertIn("STRATA_TP_HOME=%s" % os.path.join(self.root, "Strata"), plan)
        self.assertIn("STRATA_TP_CONF=%s" % os.path.join(self.root, "strata_tp.prod.conf"), plan)
        self.assertIn("--daemon", plan)

    def test_the_short_pass_gate_is_named_for_grow_and_refused_when_junk(self):
        """FNX_L2_PF_MIN_ROWS has three answers and the launcher admits exactly those three.

        auto / -1 / 0 / a positive whole number up to 8,192 -- the engine reads the same three shapes
        (src/l2_pf_min_rows.hpp's parse_gate_cfg) and prints one line naming the threshold it picked, but a typo
        must not ride into a production boot: the engine falls back to auto for a spelling it cannot read, and a
        bench would then compare an unknown gate against a known one. So the range and the shape are refused here
        with rc=66, the same way every other measurement knob is.
        """
        def plan_of(extra=None):
            got = self.ctl("start", "zeroboot-grow", "--dry-run", extra=extra or {})
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            return [one for one in got.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]

        # unset is grow's own answer, and the plan says where it came from
        self.assertIn("FNX_L2_PF_MIN_ROWS=auto", plan_of())
        # a named number wins over the default, and so does the off switch and the auto alias
        for value in ("auto", "-1", "0", "128", "8192"):
            plan = plan_of({"L2_PF_MIN_ROWS": value})
            self.assertIn("FNX_L2_PF_MIN_ROWS=%s" % value, plan,
                          "the operator's %s never reached the grow environment\n%s" % (value, plan))
            self.assertIn("grow bench knob: FNX_L2_PF_MIN_ROWS=%s" % value,
                          self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_PF_MIN_ROWS": value}).stdout,
                          "the plan has to say which name carried %s" % value)
        # naming it empty is "ask the engine", which for grow means no line of its own at all
        emptied = plan_of({"L2_PF_MIN_ROWS": ""})
        self.assertNotIn("FNX_L2_PF_MIN_ROWS=", emptied,
                         "an emptied gate must reach the engine as nothing, not as grow's auto\n%s" % emptied)
        for garbage in ("twelve", "12x", "256rows", "-- auto", "8193", "-2"):
            bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_PF_MIN_ROWS": garbage})
            self.assertEqual(bad.returncode, 66,
                             "%s is not one of auto / -1 / 0..8192, and rc=66 is the answer\n%s"
                             % (garbage, bad.stdout + bad.stderr))
            self.assertIn("L2_PF_MIN_ROWS", bad.stderr + bad.stdout)

    def test_the_fill_scratch_is_armed_for_grow_and_refused_when_junk(self):
        """FNX_ZB_FILL_SCRATCH / _MIB: the seat-fill road, and the one word that puts it back.

        The scratch is the host-only half of 対策 A (fill_arena.hpp): a cold row nobody has cut yet goes into the
        card's pinned ring instead of the pool's bound. grow arms it by default because that is where the measured
        27,942 built / 73,999 refused(building) came from (logs/tmp/s8z_tier1_ple_oculink_probe.txt); naming 0 is
        the whole retreat (expert_body(), the road every build until now ran), and the size stays auto because the
        ring's rows come from the card (gu_e_stride + down_e_stride) and its MiB from the ceiling the box answers.
        classic never reaches it -- engine.cu's zb_fill_scratch_on() asks fnx::zero_boot() first -- but the names
        are stripped all the same, because a fallback that inherits a knob is a fallback that fails twice.
        """
        def plan_of(extra=None):
            got = self.ctl("start", "zeroboot-grow", "--dry-run", extra=extra or {})
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            return [one for one in got.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]

        self.assertIn("FNX_ZB_FILL_SCRATCH=1", plan_of(),
                      "grow does not arm the fill scratch:\n%s" % plan_of())
        self.assertIn("FNX_ZB_FILL_SCRATCH_MIB=auto", plan_of(),
                      "the ring's size is the ceiling's answer, not a constant:\n%s" % plan_of())
        for op, eng, values in (("ZB_FILL_SCRATCH", "FNX_ZB_FILL_SCRATCH", ("0", "1")),
                                ("ZB_FILL_SCRATCH_MIB", "FNX_ZB_FILL_SCRATCH_MIB", ("auto", "AUTO", "16", "1024"))):
            for value in values:
                plan = plan_of({op: value})
                self.assertIn("%s=%s" % (eng, value), plan,
                              "the operator's %s=%s never reached the grow environment\n%s" % (op, value, plan))
            emptied = plan_of({op: ""})
            self.assertNotIn("%s=" % eng, emptied,
                             "an emptied %s must reach the engine as nothing, not as grow's default\n%s" % (op, emptied))
        # shapes the engine would silently turn back into a default, or a ring nobody can pin: 66 here, not at boot
        for op, garbage in (("ZB_FILL_SCRATCH", "2"), ("ZB_FILL_SCRATCH", "true"), ("ZB_FILL_SCRATCH", "off"),
                            ("ZB_FILL_SCRATCH_MIB", "twelve"), ("ZB_FILL_SCRATCH_MIB", "1025"),
                            ("ZB_FILL_SCRATCH_MIB", "15"), ("ZB_FILL_SCRATCH_MIB", "0"),
                            ("ZB_FILL_SCRATCH_MIB", "-1")):
            bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={op: garbage})
            self.assertEqual(bad.returncode, 66,
                             "%s=%r is not one of the shapes this knob has\n%s" % (op, garbage, bad.stdout + bad.stderr))
            self.assertIn(op, bad.stderr + bad.stdout)

    def test_the_box_shaped_knobs_answer_the_box_and_refuse_a_typo(self):
        """MLOCK / SWAP / CPU share go auto for grow, and stay a number the operator can still name.

        These three are the launcher's own numbers (out/run_strata_tp.sh reads STRATA_TP_* at :50 / :59 / :65 /
        :85), so grow has to hand them over by those names, and classic has to lose them (the probe's fallback
        died on exactly this: logs/tmp/s8z_tier1_ple_oculink_probe.txt:35 and :49). "auto" is the only word that
        means "ask the machine" here -- "-1", which the row-count knobs use, means nothing to a GiB or a per cent,
        so it is refused at 66 rather than reaching bash's arithmetic.
        """
        def plan_of(extra=None):
            got = self.ctl("start", "zeroboot-grow", "--dry-run", extra=extra or {})
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            return [one for one in got.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]

        plan = plan_of()
        for eng in ("STRATA_TP_MLOCK_MAX_GIB", "STRATA_TP_MEM_SWAP_MAX", "STRATA_TP_CPU_PCT"):
            self.assertIn("%s=auto" % eng, plan, "grow does not ask the box for %s:\n%s" % (eng, plan))
        for op, eng, value in (("MLOCK_MAX_GIB", "STRATA_TP_MLOCK_MAX_GIB", "24"),
                               ("MEM_SWAP_MAX", "STRATA_TP_MEM_SWAP_MAX", "16"),
                               ("CPU_PCT", "STRATA_TP_CPU_PCT", "75")):
            named = plan_of({op: value})
            self.assertIn("%s=%s" % (eng, value), named,
                          "the operator's %s=%s lost to grow's auto\n%s" % (op, value, named))
            self.assertNotIn("%s=auto" % eng, named, "auto survived a named %s\n%s" % (op, named))
            emptied = plan_of({op: ""})
            self.assertNotIn("%s=" % eng, emptied,
                             "an emptied %s must reach the launcher as nothing, not as auto\n%s" % (op, emptied))
        for op, garbage in (("MLOCK_MAX_GIB", "-1"), ("MLOCK_MAX_GIB", "513"), ("MLOCK_MAX_GIB", "auto2"),
                            ("MEM_SWAP_MAX", "-1"), ("MEM_SWAP_MAX", "513"), ("MEM_SWAP_MAX", "eight"),
                            ("CPU_PCT", "-1"), ("CPU_PCT", "101"), ("CPU_PCT", "75%")):
            bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={op: garbage})
            self.assertEqual(bad.returncode, 66,
                             "%s=%r is neither auto nor a number in range\n%s" % (op, garbage, bad.stdout + bad.stderr))
            self.assertIn(op, bad.stderr + bad.stdout)

    def test_the_launcher_s_own_names_are_inherited_before_grow_answers_auto(self):
        """An operator who named STRATA_TP_* had their number, and grow's default overwrote it. Measured.

        The 2026-12-31 live A/B booted with STRATA_TP_MLOCK_MAX_GIB=24 / STRATA_TP_CPU_PCT=75 in the environment
        and the plan carried auto (logs/tmp/s8z_gen_m1m2_live_ab.txt, the m1m2_24_6144 case): the short operator
        names were unset, so grow stood its own auto up under the SAME name the operator had used. A default may
        fill a gap; it may not outvote a number that is already there. So an unset short name inherits the
        launcher's / the engine's name (prod_8010_ctl.sh's prefer_named), auto is the answer only when neither is
        set, and an explicitly emptied short name still means "nothing" -- not "whatever the shell happens to hold".
        """
        def plan_of(extra=None):
            got = self.ctl("start", "zeroboot-grow", "--dry-run", extra=extra or {})
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            return [one for one in got.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]

        # ① the live boot's own environment: launcher names only, no short names
        named = plan_of({"STRATA_TP_MLOCK_MAX_GIB": "24", "STRATA_TP_MEM_SWAP_MAX": "32", "STRATA_TP_CPU_PCT": "75"})
        for want in ("STRATA_TP_MLOCK_MAX_GIB=24", "STRATA_TP_MEM_SWAP_MAX=32", "STRATA_TP_CPU_PCT=75"):
            self.assertIn(want, named, "grow's auto outvoted the operator's own %s\n%s" % (want, named))
        self.assertNotIn("STRATA_TP_MLOCK_MAX_GIB=auto", named, "auto came back over a named 24")
        self.assertNotIn("STRATA_TP_CPU_PCT=auto", named, "auto came back over a named 75")
        said = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"STRATA_TP_CPU_PCT": "75"})
        self.assertIn("\u6b63\u5f0f\u540d\u3092\u7d99\u627f", said.stdout,
                      "the plan has to say where an inherited number came from")

        # ② the short name still outranks the launcher's name, and the ceiling inherits the same way
        both = plan_of({"STRATA_TP_MLOCK_MAX_GIB": "24", "MLOCK_MAX_GIB": "28", "STRATA_TP_MEM_CAP_GIB": "56"})
        self.assertIn("STRATA_TP_MLOCK_MAX_GIB=28", both, "the short name must outrank the launcher's own name")
        self.assertNotIn("STRATA_TP_MLOCK_MAX_GIB=24", both)
        self.assertIn("STRATA_TP_MEM_CAP_GIB=56", both, "an inherited ceiling has to reach the launcher")

        # ③ an emptied short name is still nothing: neither auto nor the inherited value
        emptied = plan_of({"STRATA_TP_MLOCK_MAX_GIB": "24", "MLOCK_MAX_GIB": ""})
        self.assertNotIn("STRATA_TP_MLOCK_MAX_GIB=", emptied,
                         "an emptied short name must not become auto, and must not inherit 24\n%s" % emptied)

        # ④ the same rule for the engine's own name, and junk stays junk when it is inherited
        cold = plan_of({"FNX_L3_CAP_MIB": "6144"})
        self.assertIn("FNX_L3_CAP_MIB=6144", cold, "an inherited FNX_L3_CAP_MIB has to reach the engine")
        self.assertNotIn("FNX_L3_CAP_MIB=auto", cold, "auto overvoted an inherited bound")
        junk = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"STRATA_TP_MLOCK_MAX_GIB": "twenty"})
        self.assertEqual(junk.returncode, 66, "an inherited value is not exempt from the fail-closed check")

    def test_the_cold_pool_bound_is_autoword_now_that_the_planner_answers_it(self):
        """The engine takes FNX_L3_CAP_MIB=auto; the controller used to refuse the word with 66.

        cold_budget_mib() (src/zero_boot.hpp:198-221) treats unset, empty and "auto" as one question to
        fnx::mem::plan() -- the whole point of the M2 planner -- while prod_8010_ctl.sh validated the name as a
        plain int and answered "L3_CAP_MIB=auto \u306f\u6574\u3063\u3066\u3067\u306f\u3042\u308a\u307e\u305b\u3093" with 66 before an
        engine ever saw it (logs/tmp/s8z_gen_m1m2_live_ab.txt's m1m2_full_auto case). The knob therefore joins the
        autoword family the box-shaped three already use: the word reaches the planner, a number passes through
        untouched, and a word that is neither is refused at 66. Deliberately no range: the engine reads a negative
        as "no bound at all" (zero_boot.hpp:220), and 4096 / 6144 / 8192 all have to keep working.
        """
        def plan_of(extra=None):
            got = self.ctl("start", "zeroboot-grow", "--dry-run", extra=extra or {})
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            return [one for one in got.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]

        auto = plan_of({"L3_CAP_MIB": "auto"})
        self.assertIn("FNX_L3_CAP_MIB=auto", auto, "the word auto has to reach the planner\n%s" % auto)
        for value in ("4096", "6144", "8192", "65536"):
            named = plan_of({"L3_CAP_MIB": value})
            self.assertIn("FNX_L3_CAP_MIB=%s" % value, named, "%s is a bound the operator can still name" % value)
            self.assertNotIn("FNX_L3_CAP_MIB=auto", named, "auto survived a named bound")
        self.assertEqual(self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L3_CAP_MIB": "-1"}).returncode, 0,
                         "a negative means no bound at the engine, so refusing it here would lose a road")
        for garbage in ("AUTOmatic", "6144MiB", "6_144", "none"):
            bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L3_CAP_MIB": garbage})
            self.assertEqual(bad.returncode, 66, "L3_CAP_MIB=%r is neither auto nor a bound" % garbage)
            self.assertIn("L3_CAP_MIB", bad.stderr + bad.stdout)
        self.assertIn("-u FNX_L3_CAP_MIB", self.classic_plan()["classic"])

    def test_the_seat_slack_room_is_wired_for_retreat_and_never_stands_by_default(self):
        """FNX_ZB_SEAT_SLACK_ROWS: the room behind the last seat, and the switch that takes it away.

        Both prompt-stage rooms are sized to exactly the rows the seat promise counts -- pf_stage_bytes
        (prefill.cu:1310-1331) then cap = stage_bytes / row (:1738), and the overflow reserved by
        overflow_reserve (zero_boot.hpp:116-131) -- and the 2026-12-31 warm pass filled 326 + 186 of them with
        nothing left over, then died inside libc memmove on a write outside a mapping (journal "segfault at
        789a659b8600 ... error 6" twice, grow_8010.log:22323). The engine leaves one row of room by default; 0 is
        the byte-for-byte answer of every build before, so the operator needs the name -- and no grow default for
        it, because a default would move the plans every other test here argues about. The bounds are the C++
        clamp's (zero_boot.hpp's clamp_seat_slack, 0..64), and classic never sees the name at all.
        """
        def plan_of(extra=None):
            got = self.ctl("start", "zeroboot-grow", "--dry-run", extra=extra or {})
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            return [one for one in got.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]

        plain = plan_of()
        self.assertNotIn("FNX_ZB_SEAT_SLACK_ROWS", plain,
                         "grow must not stand a retreat switch up by default: the engine's one row is the answer\n%s" % plain)
        for value in ("0", "1", "4", "64"):
            named = plan_of({"ZB_SEAT_SLACK_ROWS": value})
            self.assertIn("FNX_ZB_SEAT_SLACK_ROWS=%s" % value, named,
                          "%s rows of room have to reach the engine\n%s" % (value, named))
        for garbage in ("65", "-1", "auto", "1MiB"):
            bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"ZB_SEAT_SLACK_ROWS": garbage})
            self.assertEqual(bad.returncode, 66,
                             "ZB_SEAT_SLACK_ROWS=%r is outside the C++ clamp\n%s" % (garbage, bad.stdout + bad.stderr))
        self.assertIn("-u FNX_ZB_SEAT_SLACK_ROWS", self.classic_plan()["classic"])

    def test_the_host_cut_stage_is_wired_for_retreat_and_never_stands_by_default(self):
        """FNX_ZB_PF_CUT_HOST: which KIND of memory the direct road's seats live in, and its retreat name.

        FNX_ZB_PF_DIRECT cuts a promised row out of the model's mapping with the HOST
        (expert_fill.hpp's fill_row_split), and the seats it cut into were `p.stage[l] = palloc<char>()` -- that is
        cudaMalloc, DEVICE memory (src/prefill.cu:1354, src/pf_common.cuh:46-65).  Nothing reached that road until
        the generalized M1 short-pass gate handed 108 rows back on a 69-token pass (l2_pf.cu:1725), and the 8010
        died in libc's memmove with a write into a page that is not there: strata-tp.log:34246-34251 and
        grow_8010.log:22413.  The fix is a page-locked mapped HOST stage, so the operator needs the switch back to
        the cold pool road (the road every build before FNX_ZB_PF_DIRECT ran), and needs it fail-closed.  grow
        stands up with NO line of its own because the engine's default is already 1 (zero_boot.hpp's
        zb_pf_cut_host), and a typo is refused here rather than riding into a boot where the engine would read the
        safe answer anyway and nobody would know the difference.
        """
        def plan_of(extra=None):
            got = self.ctl("start", "zeroboot-grow", "--dry-run", extra=extra or {})
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            return [one for one in got.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]

        plain = plan_of()
        self.assertNotIn("FNX_ZB_PF_CUT_HOST", plain,
                         "grow must not stand a retreat switch up by default: the engine's 1 is the answer\n%s" % plain)
        for value in ("0", "1"):
            named = plan_of({"ZB_PF_CUT_HOST": value})
            self.assertIn("FNX_ZB_PF_CUT_HOST=%s" % value, named,
                          "%s has to reach the engine, because 0 is the whole retreat\n%s" % (value, named))
        for garbage in ("2", "-1", "auto", "host", "1MiB"):
            bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"ZB_PF_CUT_HOST": garbage})
            self.assertEqual(bad.returncode, 66,
                             "ZB_PF_CUT_HOST=%r is not 0 or 1\n%s" % (garbage, bad.stdout + bad.stderr))
        # naming it empty is "ask the engine", and for the engine that question already has the answer 1 in it
        emptied = plan_of({"ZB_PF_CUT_HOST": ""})
        self.assertNotIn("FNX_ZB_PF_CUT_HOST", emptied,
                         "an emptied switch must reach the engine as nothing, not as a word it cannot read\n%s" % emptied)
        self.assertIn("-u FNX_ZB_PF_CUT_HOST", self.classic_plan()["classic"])

    def test_classic_strips_the_measurement_knobs_and_the_launcher_ones_too(self):
        """A fallback that inherits a knob is a fallback that fails twice (the probe measured exactly that).

        GROW_KNOBS was written for the zero-boot switches. The probe's auto-fallback died for a different reason:
        the launcher's own numbers (MLOCK / SWAP / CPU share) and the instrumentation switches were still in the
        environment, and classic either refuses them or comes up dark (logs/tmp/s8z_tier1_ple_oculink_probe.txt
        :35's exit=1 and :49's fallback failure). CLASSIC_STRIP is one list, and both start_classic paths -- the
        named switch and the automatic fallback -- go through it.
        """
        for knob in ("FNX_ZB_DRAIN", "FNX_ZB_DRAIN_FLOOR_MIB", "FNX_L2_PF_TIMING", "FNX_L2_PF_MIN_ROWS",
                     "FNX_DEC_PROF", "FNX_DEC_PROF_EVERY", "FNX_DEC_STATS", "FNX_DEC_STATS_EVERY",
                     "STRATA_TP_MLOCK_MAX_GIB", "FNX_MLOCK_MAX_GIB", "STRATA_TP_MEM_SWAP_MAX",
                     "STRATA_TP_MEM_CAP_GIB", "STRATA_TP_HOST_RAM_GIB", "STRATA_TP_CPU_PCT", "FNX_CPU_PCT",
                     "FNX_ZB_FILL_SCRATCH", "FNX_ZB_FILL_SCRATCH_MIB", "FNX_ZB_SEAT_SLACK_ROWS",
                     "FNX_ZB_PF_CUT_HOST", "FNX_MLOCK_ORDER", "FNX_MLOCK_TOK_MIN_MIB",
                     # the three the three-layer contract test caught on 2027-01-01: the grow launcher resolves the
                     # conf's MEM_CAP_GIB and exports FNX_RAM_LIMIT_GB / _MARGIN_GIB / _MIN_GIB itself
                     # (out/run_strata_tp.sh:720 / :743), while classic's launcher never sets them and the engine
                     # falls to 56 / 4.0 / 6.0 (model.cpp:2402 / :2425 / :2426).  Stripping them is free today --
                     # the production conf says exactly those three -- and it is the only thing that keeps a
                     # fallback on a big box from booting classic under the grow route's ceiling.
                     "FNX_RAM_LIMIT_GB", "FNX_RAM_MARGIN_GIB", "FNX_RAM_MIN_GIB",
                     "STRATA_TP_RAM_MARGIN_GIB", "STRATA_TP_RAM_MIN_GIB",
                     "STRATA_TP_L2_PF_TIMING", "STRATA_TP_DEC_PROF", "STRATA_TP_DEC_PROF_EVERY",
                     "STRATA_TP_DEC_STATS", "STRATA_TP_DEC_STATS_EVERY"):
            self.assertIn(knob, self.classic_plan()["classic"])
            self.assertIn("-u %s" % knob, self.classic_plan()["classic"],
                          "%s is not stripped for classic" % knob)
            self.assertNotIn("%s=" % knob, self.classic_plan()["classic"],
                             "%s is still being set for classic" % knob)
        # a fallback goes through the same start_classic, so the same list has to cover it: no second strip table
        with open(CTL) as handle:
            text = handle.read()
        self.assertEqual(text.count("for k in \"${CLASSIC_STRIP[@]}\""), 1,
                         "the strip list has to stay in one place, or the two roads drift")
        self.assertNotIn('for k in "${GROW_KNOBS[@]}"', text,
                         "start_classic may not go back to the narrow list: CLASSIC_STRIP is the one that covers classic")

    def classic_plan(self):
        """The two classic plans, in one place: the named switch and the plain start of the classic route."""
        cache = getattr(self, "_classic_plan_cache", None)
        if cache is None:
            cache = {}
            for tag, argv in (("classic", ("start", "classic")), ("switch", ("switch", "classic"))):
                got = self.ctl(*(argv + ("--dry-run",)))
                self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
                lines = [one for one in got.stdout.splitlines() if "run_strata_prod_8010.sh" in one]
                self.assertTrue(lines, "no classic launch plan for %s:\n%s" % (tag, got.stdout))
                cache[tag] = lines[0]
            self._classic_plan_cache = cache
        return cache

    def test_wait_health_gives_up_when_the_launcher_dies(self):
        """A launcher that exited is not a launcher that is slow: waiting 900 s for it is the bug, not the cure.

        The probe measured it end to end -- the grow launcher printed exit=1 eleven and a half seconds in, and
        wait_health still sat out the whole GROW_HEALTH_WAIT_S of 900 s with 8010 down
        (logs/tmp/s8z_tier1_ple_oculink_probe.txt:35). The function now takes the pid it started as a second
        argument and returns as soon as /proc says it is gone, while the limit itself stays exactly where it was.
        """
        with open(CTL) as handle:
            text = handle.read()
        start = text.index("wait_health() {")
        end = text.index("\n}\n", start) + 3
        src = text[start:end]
        self.assertIn('"${2:-}"', src, "wait_health has to take a pid it watches (and still work without one)")
        self.assertIn('alive "$watch"', src, "the liveness test is the same /proc one the rest of the controller uses")
        self.assertIn('wait_health "$GROW_HEALTH_WAIT_S" "$pid"', text,
                      "start_grow has to hand wait_health the launcher it just started")
        self.assertIn('wait_health "$GROW_HEALTH_WAIT_S" "$cpid"', text,
                      "start_classic has to hand wait_health the server it just started")

        harness = ("set -u\n"
                   "say() { printf '[harness] %s\\n' \"$*\"; }\n"
                   "alive() { [ -n \"${1:-}\" ] && [ -d \"/proc/$1\" ]; }\n"
                   "health_code() { printf '000'; }\n"
                   + src + "\n")
        # the launcher dies 0.3 s in, while the health wait was told to sit for an hour
        died = run(["bash", "-c", harness + "sleep 0.3 &\ndead=\"$!\"\n"
                    "t0=\"$(date +%s)\"\nwait_health 3600 \"$dead\"; rc=$?\nt1=\"$(date +%s)\"\n"
                    "printf 'rc=%s waited=%s\\n' \"$rc\" \"$((t1 - t0))\"\n"], timeout=120)
        self.assertEqual(died.returncode, 0, died.stdout + died.stderr)
        found = re.search(r"rc=(\d+) waited=(\d+)", died.stdout)
        self.assertTrue(found, "the harness never reported:\n%s" % died.stdout)
        self.assertEqual(found.group(1), "1", "a dead launcher has to be a failure, not a wait:\n%s" % died.stdout)
        self.assertLessEqual(int(found.group(2)), 8,
                             "the abort came back too late to be an abort: %s s\n%s" % (found.group(2), died.stdout))
        self.assertIn("もう居ません", died.stdout, "the operator has to be told which pid died:\n%s" % died.stdout)

        # a health that answers 200 is still a success, with or without a watched pid
        up = run(["bash", "-c", harness + "health_code() { printf '200'; }\n"
                  "wait_health 3600; printf 'rc=%s\\n' \"$?\"\n"], timeout=60)
        self.assertEqual(up.returncode, 0, up.stdout + up.stderr)
        self.assertIn("rc=0", up.stdout, "a healthy server is still healthy:\n%s" % up.stdout)

        # and with the pid alive, the limit is what closes the wait -- the old behaviour, untouched
        waits = run(["bash", "-c", harness + "sleep 60 &\nalive_pid=\"$!\"\n"
                     "t0=\"$(date +%s)\"\nwait_health 4 \"$alive_pid\"; rc=$?\nt1=\"$(date +%s)\"\n"
                     "kill \"$alive_pid\" 2>/dev/null\nprintf 'rc=%s waited=%s\\n' \"$rc\" \"$((t1 - t0))\"\n"],
                    timeout=120)
        self.assertEqual(waits.returncode, 0, waits.stdout + waits.stderr)
        found = re.search(r"rc=(\d+) waited=(\d+)", waits.stdout)
        self.assertTrue(found, "the harness never reported:\n%s" % waits.stdout)
        self.assertEqual(found.group(1), "1", "a live launcher still times out on the limit:\n%s" % waits.stdout)
        self.assertGreaterEqual(int(found.group(2)), 3,
                                "the limit is not a polling interval: it waited %s s\n%s"
                                % (found.group(2), waits.stdout))

    def test_grow_plan_composes_the_proven_knobs(self):
        got = self.ctl("start", "zeroboot-grow", "--dry-run")
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        line = [one for one in got.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one]
        self.assertTrue(line, "no grow launch plan:\n%s" % got.stdout)
        plan = line[0]
        want = ["STRATA_TP_HOME=%s" % self.grow,
                "FNX_ZERO_BOOT=1", "FNX_ZB_CUT_PARALLEL=1", "FNX_ZB_LOOKAHEAD=1",
                "FNX_PF_DELTA_SWAP=1", "FNX_PF_DELTA_FOLD=1", "FNX_PF_DELTA_FOLD_SEAT=1",
                "FNX_PF_DELTA_FOLD_DEC=1", "FNX_PF_DELTA_FOLD_MIB=256",
                "FNX_TAP_OUT=%s" % os.path.join(self.state, "live", "tap"),
                "FNX_TAP_MAX_SAMPLES=2048",
                "FNX_PF_DELTA_FOLD_SRC=%s" % os.path.join(self.state, "live", "fold_source_boot.txt"),
                "L8B2_OUT=%s" % os.path.join(self.state, "live"),
                "ZB128_L8_OUT=%s" % os.path.join(self.state, "live", "base"),
                "ZB128_HDD=%s" % os.path.join(self.state, "live"),
                "env -u CUDA_LAUNCH_BLOCKING",
                "--port 8010 --l2-gpu 0 --l2-pf 1 --l2-dec 1"]
        for one in want:
            self.assertIn(one, plan, "missing from the grow plan: %s\n%s" % (one, plan))
        self.assertIn("24:370,40:449,27:311,44:402,3:78,15:494", plan)

    def test_grow_plan_carries_the_adopted_ledger(self):
        gen = os.path.join(self.state, "live", "adopted", "gen_0002")
        os.makedirs(gen, exist_ok=True)
        led = os.path.join(gen, "fold_source_adopted.txt")
        with open(led, "w", encoding="utf-8") as handle:
            handle.write("bank=adopted\n")
        with open(os.path.join(self.state, "state.json"), "w", encoding="utf-8") as handle:
            json.dump({"active_generation": 2, "active_ledger": led}, handle)
        got = self.ctl("start", "zeroboot-grow", "--dry-run")
        plan = [one for one in got.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        self.assertIn("FNX_PF_DELTA_FOLD_SRC=%s" % led, plan)
        self.assertIn("採用世代", got.stdout)
        # a ledger named by state.json that is not on the drive cannot be reloaded: back to the mother
        with open(os.path.join(self.state, "state.json"), "w", encoding="utf-8") as handle:
            json.dump({"active_generation": 9, "active_ledger": os.path.join(gen, "gone.txt")}, handle)
        got = self.ctl("start", "zeroboot-grow", "--dry-run")
        plan = [one for one in got.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        self.assertIn("FNX_PF_DELTA_FOLD_SRC=%s" % os.path.join(self.state, "live", "fold_source_boot.txt"), plan)
        os.remove(os.path.join(self.state, "state.json"))

    def test_loop_plan_points_at_the_same_out_dir_and_never_boots(self):
        grow = self.ctl("start", "zeroboot-grow", "--dry-run").stdout
        plan = [one for one in grow.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        boot_out = [tok for tok in plan.split() if tok.startswith("L8B2_OUT=")][0].split("=", 1)[1]
        got = self.ctl("loop", "once", "--dry-run")
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        line = [one for one in got.stdout.splitlines() if "l8b2_idle_loop.py" in one][0]
        self.assertIn("--out-dir %s" % boot_out, line,
                      "the engine's ${L8B2_OUT} and the loop's --out-dir must name one directory")
        self.assertIn("--base-url http://127.0.0.1:8010", line)
        self.assertNotIn("--boot", line, "a resident loop may not start or restart the production server")
        self.assertIn("--free-mib-floor 1536", line)
        self.assertIn("--min-gain", line)

    def test_the_loop_plan_waits_for_ten_minutes_of_quiet_and_gives_the_slot_back(self):
        """The 2026-12-30 interrupt accident: 15 s of conversation pause started a 41-minute cycle on the slot."""
        got = self.ctl("loop", "once", "--dry-run")
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        line = [one for one in got.stdout.splitlines() if "l8b2_idle_loop.py" in one][0]
        self.assertIn("--idle-settle-s 600", line, "the production default has to be ten unbroken quiet minutes\n%s"
                      % line)
        self.assertIn("--max-cycle-s 1800", line, "a cycle must hand the slot back half an hour in\n%s" % line)
        # the plan is only a plan until the loop's own parser has read it: a renamed flag dies on a live engine
        argv = loop_argv_of(line)
        made = ll.build_parser().parse_args(argv)
        self.assertEqual(made.idle_settle_s, 600.0)
        self.assertEqual(made.max_cycle_s, 1800.0)
        self.assertEqual(made.stop_grace_s, 8.0, "the alarm that beats the launcher's 90 s SIGKILL is the default")
        moved = self.ctl("loop", "once", "--dry-run", extra={"LOOP_IDLE_SETTLE_S": "90", "LOOP_MAX_CYCLE_S": "0"})
        second = [one for one in moved.stdout.splitlines() if "l8b2_idle_loop.py" in one][0]
        self.assertIn("--idle-settle-s 90", second, "an operator may move the gate without editing the script")
        self.assertIn("--max-cycle-s 0", second, "0 is the loop's own word for no limit")
        self.assertEqual(ll.build_parser().parse_args(loop_argv_of(second)).max_cycle_s, 0.0)

    def test_the_swap_floor_reaches_grow_only_when_the_operator_names_it(self):
        """ZB_SWAP_FLOOR_MIB is the Step 1 measurement knob: opt-in for grow, always stripped for classic."""
        with_floor = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"ZB_SWAP_FLOOR_MIB": "2048"})
        self.assertEqual(with_floor.returncode, 0, with_floor.stdout + with_floor.stderr)
        plan = [one for one in with_floor.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        self.assertIn("FNX_ZB_SWAP_FLOOR_MIB=2048", plan, "the knob never reached the grow environment\n%s" % plan)
        self.assertIn("FNX_ZB_SWAP_FLOOR_MIB=2048（設定済み）", with_floor.stdout, "the plan has to say it is set")
        plain = self.ctl("start", "zeroboot-grow", "--dry-run")
        self.assertEqual(plain.returncode, 0, plain.stdout + plain.stderr)
        plain_plan = [one for one in plain.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        self.assertNotIn("FNX_ZB_SWAP_FLOOR_MIB=", plain_plan,
                         "unset must leave the engine's own default (zero_boot.hpp:456-467) alone\n%s" % plain_plan)
        self.assertIn("未設定", plain.stdout)
        classic = self.ctl("start", "classic", "--dry-run", extra={"ZB_SWAP_FLOOR_MIB": "2048"})
        self.assertEqual(classic.returncode, 0, classic.stdout + classic.stderr)
        classic_plan = [one for one in classic.stdout.splitlines() if "run_strata_prod_8010.sh" in one][0]
        self.assertIn("-u FNX_ZB_SWAP_FLOOR_MIB", classic_plan,
                      "classic may not inherit a zero-boot knob it does not know\n%s" % classic_plan)
        self.assertNotIn("FNX_ZB_SWAP_FLOOR_MIB=2048", classic_plan)
        # -1 is the engine's word for "this half of the gate does not answer", so the controller has to take it
        minus = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"ZB_SWAP_FLOOR_MIB": "-1"})
        self.assertEqual(minus.returncode, 0, minus.stdout + minus.stderr)
        self.assertIn("FNX_ZB_SWAP_FLOOR_MIB=-1",
                      [one for one in minus.stdout.splitlines()
                       if "run_strata_tp.sh" in one and "setsid" in one][0])
        for garbage in ("lots", "2048MiB", "-- 2048", ""):
            bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"ZB_SWAP_FLOOR_MIB": garbage})
            if garbage == "":
                self.assertEqual(bad.returncode, 0, "an empty value is the same as not naming it: %s" % bad.stderr)
                continue
            self.assertEqual(bad.returncode, 66,
                             "a value the engine would silently drop has to be refused here (%r)\n%s"
                             % (garbage, bad.stdout + bad.stderr))
            self.assertIn("ZB_SWAP_FLOOR_MIB", bad.stderr + bad.stdout)

    def test_the_bench_knobs_reach_grow_and_are_stripped_for_classic(self):
        """Step 2's measurement knobs are named for grow, named away from classic, and refused when junk.

        out/run_strata_tp.sh:826 copies whatever FNX_* the child's environment carries into the run.json
        "env", so a knob that reaches this environment is recorded as well. Five of them now carry a GROW
        default of their own (1024 hydrate rows / 8192 MiB cold pool / 256 file rows / 256 pairs a re-lay /
        4 prefill passes -- test_grow_carries_the_measured_defaults_below), so what has to stay at the
        engine's own default is the one nobody defaulted (FNX_L2_DYN_FILE) and every one of them the
        moment the operator names it empty instead.
        """
        named = {"ZB_HYDRATE_ROWS": ("FNX_ZERO_BOOT_HYDRATE_ROWS", "512"),
                 "L3_CAP_MIB": ("FNX_L3_CAP_MIB", "8192"),
                 "L2_DYN_FILE": ("FNX_L2_DYN_FILE", "0"),
                 "L2_DYN_FILE_N": ("FNX_L2_DYN_FILE_N", "8"),
                 # the re-lay's total frame named below its new grow default: the operator's number has to win
                 # over the defaulted one, which is how an operator sizes a swap down in the middle of an incident
                 "L2_DYN_N": ("FNX_L2_DYN_N", "128")}
        named_env = {op: one[1] for op, one in named.items()}

        set_all = self.ctl("start", "zeroboot-grow", "--dry-run", extra=dict(named_env))
        self.assertEqual(set_all.returncode, 0, set_all.stdout + set_all.stderr)
        plan = [one for one in set_all.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        for op, (eng, val) in sorted(named.items()):
            self.assertIn("%s=%s" % (eng, val), plan,
                          "%s never reached the grow environment\n%s" % (op, plan))
            self.assertIn("grow bench knob: %s=%s" % (eng, val), set_all.stdout,
                          "the plan has to say which knob it took from where (%s)" % op)

        plain = self.ctl("start", "zeroboot-grow", "--dry-run")
        self.assertEqual(plain.returncode, 0, plain.stdout + plain.stderr)
        plain_plan = [one for one in plain.stdout.splitlines()
                      if "run_strata_tp.sh" in one and "setsid" in one][0]
        self.assertNotIn("FNX_L2_DYN_FILE=", plain_plan,
                         "a switch nobody defaulted must leave the engine default alone\n%s" % plain_plan)
        for eng, val in sorted(GROW_DEFAULT_KNOBS.items()):
            self.assertIn("%s=%s" % (eng, val), plain_plan,
                          "grow does not carry its measured default for %s\n%s" % (eng, plain_plan))

        classic = self.ctl("start", "classic", "--dry-run", extra=dict(named_env))
        self.assertEqual(classic.returncode, 0, classic.stdout + classic.stderr)
        classic_plan = [one for one in classic.stdout.splitlines() if "run_strata_prod_8010.sh" in one][0]
        for eng, _ in sorted(named.values()):
            self.assertIn("-u %s" % eng, classic_plan,
                          "classic may inherit a knob it does not know (%s)\n%s" % (eng, classic_plan))
            self.assertNotIn("%s=" % eng, classic_plan,
                             "classic is still being told a value for %s\n%s" % (eng, classic_plan))

        for op, _ in sorted(named.items()):
            for garbage in ("lots", "512MiB", "-- 512"):
                bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={op: garbage})
                self.assertEqual(bad.returncode, 66,
                                 "a value the engine would silently drop has to be refused here (%s=%r)\n%s"
                                 % (op, garbage, bad.stdout + bad.stderr))
                self.assertIn(op, bad.stderr + bad.stdout, "%s is not named in the refusal" % op)
            empty = self.ctl("start", "zeroboot-grow", "--dry-run", extra={op: ""})
            self.assertEqual(empty.returncode, 0, "an empty value is the same as not naming it: %s" % empty.stderr)
            empty_plan = [one for one in empty.stdout.splitlines()
                          if "run_strata_tp.sh" in one and "setsid" in one][0]
            self.assertNotIn("%s=" % named[op][0], empty_plan,
                             "%s= has to mean the engine's own number, not grow's default\n%s"
                             % (op, empty.stdout))

        # a switch knob answers 0 or 1 only: 2 would reach the engine and silently mean "on" there
        two = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_DYN_FILE": "2"})
        self.assertEqual(two.returncode, 66, "a bit knob that takes 2 leaves the operator guessing\n%s"
                         % (two.stdout + two.stderr))
        self.assertIn("L2_DYN_FILE", two.stderr + two.stdout)

    def test_pf_pass_and_l2_gib_are_bounded_where_the_engine_would_throw(self):
        """A knob the engine throws on has to be refused here, not watched as a route that failed to boot.

        These two are the speed-gap pair from logs/tmp/s8z_post_b1b4_gap_audit.md, and neither one is safe to
        hand the engine: FNX_PF_PASS outside 1..8 aborts the prefill setup (prefill.cu:1146-1147 throws, which
        in production means the auto-fallback to classic for nothing), and an FNX_L2_GIB the C++ cannot parse
        throws inside the L2 setup and closes the whole 5070 tier with one line (l2_offload.cu:2436-2452). So
        PF_PASS is an integer 1..8 and L2_GIB is a positive decimal -- 8 and 9.5 are the same kind of answer to
        `env_num`, and the free 1,703 MiB on the card is exactly the room between them. Empty still means the
        launcher's own number (run_strata_tp.sh:319 passes 2, :130 passes 8.0) while an UNSET PF_PASS is grow's
        own measured 4 (s8z_b1bd1: long-A 38.18 -> 29.59 s, long-B 30.20 -> 25.82 s), and classic strips both.
        """
        for val in ("1", "4", "8"):
            got = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"PF_PASS": val})
            self.assertEqual(got.returncode, 0, "PF_PASS=%s is inside what the engine takes\n%s"
                             % (val, got.stdout + got.stderr))
            plan = [one for one in got.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
            self.assertIn("FNX_PF_PASS=%s" % val, plan, "PF_PASS=%s never reached grow\n%s" % (val, plan))
        for val in ("0", "9", "8.5", "lots", "-1"):
            bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"PF_PASS": val})
            self.assertEqual(bad.returncode, 66,
                             "PF_PASS=%r throws at prefill.cu:1147 -- the plan must stop it first\n%s"
                             % (val, bad.stdout + bad.stderr))
            self.assertIn("PF_PASS", bad.stderr + bad.stdout)

        for val in ("8", "9.0", "9.5", "10"):
            got = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_GIB": val})
            self.assertEqual(got.returncode, 0, "L2_GIB=%s is a number the engine reads\n%s"
                             % (val, got.stdout + got.stderr))
            plan = [one for one in got.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
            self.assertIn("FNX_L2_GIB=%s" % val, plan, "L2_GIB=%s never reached grow\n%s" % (val, plan))
        for val in ("lots", "9..5", ".5", "-2", "9 MiB"):
            bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_GIB": val})
            self.assertEqual(bad.returncode, 66,
                             "L2_GIB=%r would throw and take the 5070 tier with it (l2_offload.cu:2436-2452)\n%s"
                             % (val, bad.stdout + bad.stderr))
            self.assertIn("L2_GIB", bad.stderr + bad.stdout)

        for val in ("", None):
            extra = {} if val is None else {"L2_GIB": "", "PF_PASS": ""}
            got = self.ctl("start", "zeroboot-grow", "--dry-run", extra=extra)
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            plan = [one for one in got.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
            if val is None:
                self.assertIn("FNX_PF_PASS=4", plan,
                              "nobody named PF_PASS, and grow's measured default is the answer\n%s" % plan)
            else:
                self.assertNotIn("FNX_PF_PASS=", plan,
                                 "an emptied PF_PASS must reach the launcher's own 2, not grow's 4\n%s" % plan)
            self.assertNotIn("FNX_L2_GIB=", plan, "an emptied L2_GIB must reach the launcher's own 8.0")

    def test_grow_carries_the_measured_defaults_without_being_named(self):
        """s8b25 measured the speed of these three numbers, so grow now stands up with them by itself.

        The run that took a round to 27.66 ms (from 7-10 tok/s before Step 2A) set
        FNX_ZERO_BOOT_HYDRATE_ROWS=1024 / FNX_L3_CAP_MIB=8192 / FNX_L2_DYN_FILE_N=64 by hand, and grow has
        carried the hydrate rows ever since. Step 8z B-1 (src/prefill.cu's FNX_ZB_PF_DIRECT) cut the PROMPT
        road's cold rows straight into the stage, which took the pool off the prompt and put the question on
        the decode alone -- and the 230-turn run on top of B-1 answered it: 4,096 MiB a card is 83 rows a
        layer against a demand of ~92, so the pool evicts one row per row built and hands back 5.35 ms of the
        7.33 ms a round grow is still losing to classic. The bound is therefore 8,192 again (166 rows,
        `shared` ~17 GiB of 34 GiB available), and the re-lay frame goes 64 -> 256 rows because cover% sat at
        16.8% p50 across 31,318 decode rounds at the smaller frame. Two more joined it after s8z_b1bd1 ran: the
        re-lay's TOTAL frame went 64 -> 256 pairs because a 256-row FILE_N alone kept printing "swap: 64 pairs"
        (the pairs cap sits outside the file cap, l2_offload.hpp:75-79), and FNX_PF_PASS went 2 -> 4 because the
        same bench measured long-A 38.18 -> 29.59 s and long-B 30.20 -> 25.82 s with the VRAM to spare. See
        GROW_DEFAULT_KNOBS above for the whole ledger. The operator keeps the last word -- same name to another
        number, same name empty for the engine's or the launcher's own -- and classic has to lose every one of
        them, because these are zero-boot answers it never learned.
        """
        plain = self.ctl("start", "zeroboot-grow", "--dry-run")
        self.assertEqual(plain.returncode, 0, plain.stdout + plain.stderr)
        plan = [one for one in plain.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        for eng, val in sorted(GROW_DEFAULT_KNOBS.items()):
            self.assertIn("%s=%s" % (eng, val), plan, "%s is not a grow default:\n%s" % (eng, plan))
        self.assertIn("grow 既定", plain.stdout, "the plan has to say the value came from grow, not the operator")

        # one operator number, one engine default: the named one moves, the emptied one does not appear
        over = self.ctl("start", "zeroboot-grow", "--dry-run",
                        extra={"ZB_HYDRATE_ROWS": "2048", "L3_CAP_MIB": ""})
        self.assertEqual(over.returncode, 0, over.stdout + over.stderr)
        over_plan = [one for one in over.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        self.assertIn("FNX_ZERO_BOOT_HYDRATE_ROWS=2048", over_plan,
                      "the operator's own number lost to grow's default\n%s" % over_plan)
        self.assertNotIn("FNX_ZERO_BOOT_HYDRATE_ROWS=1024", over_plan)
        self.assertNotIn("FNX_L3_CAP_MIB=", over_plan,
                         "an emptied knob must reach the engine as nothing, not as grow's default\n%s" % over_plan)
        for still, why in (("FNX_L2_DYN_FILE_N=256", "the file rows of a re-lay"),
                           ("FNX_L2_DYN_N=256", "the pairs a re-lay may move"),
                           ("FNX_PF_PASS=4", "the prefill's stage passes")):
            self.assertIn(still, over_plan, "%s has to stand while the other two move\n%s" % (why, over_plan))

        # junk is still junk now that a default exists behind it
        for op in ("ZB_HYDRATE_ROWS", "L3_CAP_MIB", "L2_DYN_FILE_N", "L2_DYN_N", "PF_PASS"):
            for garbage in ("lots", "1024MiB", "-- 1024"):
                bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={op: garbage})
                self.assertEqual(bad.returncode, 66,
                                 "grow's default must not swallow a typo (%s=%r)\n%s"
                                 % (op, garbage, bad.stdout + bad.stderr))
                self.assertIn(op, bad.stderr + bad.stdout)

        # and the old route still sees none of it
        classic = self.ctl("start", "classic", "--dry-run")
        self.assertEqual(classic.returncode, 0, classic.stdout + classic.stderr)
        classic_plan = [one for one in classic.stdout.splitlines() if "run_strata_prod_8010.sh" in one][0]
        for eng in sorted(GROW_DEFAULT_KNOBS):
            self.assertIn("-u %s" % eng, classic_plan, "classic inherits %s\n%s" % (eng, classic_plan))
            self.assertNotIn("%s=" % eng, classic_plan, "classic is still being told %s\n%s" % (eng, classic_plan))

    def test_the_m3_knobs_are_wired_fail_closed_and_the_free_floor_becomes_the_reservation(self):
        """Step 8z M3's five names: grow defaults them, junk is refused at 66, classic loses all five.

        The point of this file's contract is that one number has one home.  The online growth loop's
        `--free-mib-floor 1536` (GROW_FREE_MIB_FLOOR) and the engine's `FNX_L2_RESERVE_GIB` used to be two numbers
        that both claimed to keep room on the 5070 -- and the engine's hardcoded 2.0 GiB floor won every time
        (l2_pf.cu:613 before M3), so the loop's floor was a wish.  Here the MiB floor is converted once, on the plan
        line, into FNX_L2_EXTERNAL_RESERVE_GIB, and FNX_L2_RESERVE_GIB=auto says "let the formula answer" -- the
        word, not a 0: the engine reads three states (unset 2.0 / auto / a number) and a classic boot's unset is 2.0.
        """
        plain = self.ctl("start", "zeroboot-grow", "--dry-run")
        self.assertEqual(plain.returncode, 0, plain.stdout + plain.stderr)
        plan = [one for one in plain.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        for eng, val in (("FNX_ZB_PF_SEED", "1"), ("FNX_L3_DROP_PROMOTED", "1"), ("FNX_L2_DYN_SHAPE", "1"),
                         ("FNX_L2_RESERVE_GIB", "auto"), ("FNX_L2_EXTERNAL_RESERVE_GIB", "1.500")):
            self.assertIn("%s=%s" % (eng, val), plan, "%s is not a grow default:\n%s" % (eng, plan))
        # the reference turn is the ENGINE's default until somebody names one, so a plain grow plan must not carry it
        self.assertNotIn("FNX_L2_DYN_SHAPE_REF_TOKENS=", plan,
                         "grow declared a reference turn the engine already answers at 2,048 rows:\n%s" % plan)
        # the floor and the reservation are one number, in the unit each side speaks
        self.assertIn("FNX_L2_EXTERNAL_RESERVE_GIB=1.500", plain.stdout,
                      "the plan has to say where the 1.5 came from (GROW_FREE_MIB_FLOOR=1536)")
        over = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"GROW_FREE_MIB_FLOOR": "3072"})
        over_plan = [one for one in over.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        # --dry-run names the loop only in summary; what the desk CAN check is that the same floor was carried to
        # both sides of the house -- the loop's GROW_FREE_MIB_FLOOR and the engine's reservation, one derivation.
        self.assertIn("GROW_FREE_MIB_FLOOR=3072", over.stdout,
                      "the plan does not say which floor the reservation came from")
        self.assertIn("FNX_L2_EXTERNAL_RESERVE_GIB=3.000", over_plan,
                      "the engine kept the old floor while the loop moved to 3 GiB\n%s" % over_plan)
        self.assertNotIn("FNX_L2_EXTERNAL_RESERVE_GIB=1.500", over_plan)

        # the retreat and the guard rail, one name at a time
        off = self.ctl("start", "zeroboot-grow", "--dry-run",
                       extra={"ZB_PF_SEED": "0", "L3_DROP_PROMOTED": "0", "L2_DYN_SHAPE": "0",
                              "L2_RESERVE_GIB": "2", "L2_EXTERNAL_RESERVE_GIB": "0"})
        off_plan = [one for one in off.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        for eng, val in (("FNX_ZB_PF_SEED", "0"), ("FNX_L3_DROP_PROMOTED", "0"), ("FNX_L2_DYN_SHAPE", "0"),
                         ("FNX_L2_RESERVE_GIB", "2"), ("FNX_L2_EXTERNAL_RESERVE_GIB", "0")):
            self.assertIn("%s=%s" % (eng, val), off_plan, "%s=%s did not reach the boot\n%s" % (eng, val, off_plan))

        # review 4: the word and a number are different states, and numauto still lets a DECIMAL floor through (an
        # autoword-only contract would have thrown the legitimate 1.5 away at rc=66).
        named = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_RESERVE_GIB": "1.5"})
        self.assertEqual(named.returncode, 0, named.stdout + named.stderr)
        named_plan = [one for one in named.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        self.assertIn("FNX_L2_RESERVE_GIB=1.5", named_plan,
                      "an operator's 1.5 GiB is his own floor, not a spelling of auto\n%s" % named_plan)
        self.assertNotIn("FNX_L2_RESERVE_GIB=auto", named_plan, "the declared number replaced the word\n%s" % named_plan)
        # 0 stays a declared 0, and the reference turn is a fail-closed whole number
        zero = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_RESERVE_GIB": "0"})
        self.assertEqual(zero.returncode, 0, zero.stdout + zero.stderr)
        zero_plan = [one for one in zero.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        self.assertIn("FNX_L2_RESERVE_GIB=0", zero_plan, "0 has to reach the engine as 0, never as auto\n%s" % zero_plan)
        ref = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_DYN_SHAPE_REF_TOKENS": "4096"})
        self.assertEqual(ref.returncode, 0, ref.stdout + ref.stderr)
        ref_plan = [one for one in ref.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        self.assertIn("FNX_L2_DYN_SHAPE_REF_TOKENS=4096", ref_plan,
                      "a model with shorter turns cannot set its reference from the plan\n%s" % ref_plan)

        for op in ("ZB_PF_SEED", "L3_DROP_PROMOTED", "L2_DYN_SHAPE"):
            for garbage in ("2", "lots", "-1"):
                bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={op: garbage})
                self.assertEqual(bad.returncode, 66, "a bit knob took %s=%r\n%s" % (op, garbage, bad.stdout + bad.stderr))
                self.assertIn(op, bad.stderr + bad.stdout)
        for op, garbage in (("L2_RESERVE_GIB", "1.5.5"), ("L2_EXTERNAL_RESERVE_GIB", "-1"),
                            ("L2_DYN_MIN_GAIN_PT", "0.6.0"), ("L2_RESERVE_GIB", "automatic"),
                            ("L2_DYN_SHAPE_REF_TOKENS", "auto"), ("L2_DYN_SHAPE_REF_TOKENS", "0")):
            bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={op: garbage})
            self.assertEqual(bad.returncode, 66, "a number knob took %s=%r\n%s" % (op, garbage, bad.stdout + bad.stderr))
            self.assertIn(op, bad.stderr + bad.stdout)

        # classic never learned any of this, and an inherited value would change its tier
        classic = self.ctl("start", "classic", "--dry-run", extra={"FNX_ZB_PF_SEED": "1", "FNX_L3_DROP_PROMOTED": "1",
                                                                   "FNX_L2_DYN_SHAPE": "1",
                                                                   "FNX_L2_DYN_SHAPE_REF_TOKENS": "4096",
                                                                   "STRATA_TP_CPU_PCT": "75",
                                                                   "FNX_L2_RESERVE_GIB": "auto",
                                                                   "FNX_L2_EXTERNAL_RESERVE_GIB": "1.5"})
        self.assertEqual(classic.returncode, 0, classic.stdout + classic.stderr)
        classic_plan = [one for one in classic.stdout.splitlines() if "run_strata_prod_8010.sh" in one][0]
        for eng in ("FNX_ZB_PF_SEED", "FNX_L3_DROP_PROMOTED", "FNX_L2_DYN_SHAPE", "FNX_L2_DYN_MIN_GAIN_PT",
                    "FNX_L2_DYN_SHAPE_REF_TOKENS", "FNX_L2_RESERVE_GIB", "FNX_L2_EXTERNAL_RESERVE_GIB",
                    "STRATA_TP_CPU_PCT"):
            self.assertIn("-u %s" % eng, classic_plan, "classic inherits %s\n%s" % (eng, classic_plan))
            self.assertNotIn("%s=" % eng, classic_plan, "classic is still being told %s\n%s" % (eng, classic_plan))

    def test_the_tier_reserves_its_own_later_asks_before_it_cuts_the_arena(self):
        """Step 8z M3b: a reservation is a promise for the life of the process, not one printed moment.

        The 8010 printed `reserve 1.50 GiB` (grow_state_8010/strata-tp.log:41899), took `arena 7.50 GiB ... slots
        1098 MiB x2` (:41901) and then, AFTER that line, bought its own run table (l2_pf.cu:949), its expert maps
        (:959), its difference fold (:1240-:1268), its decode windows (l2_dec.cu:775-:778 / :889-:892) and a probe
        scratch (l2_offload.cu:3401). nvidia-smi later read 1,174 MiB free -- 362 MiB under the 1,536 MiB floor
        this file derives FNX_L2_EXTERNAL_RESERVE_GIB from, so tools/l8b2_idle_loop.py stopped distilling
        (logs/tmp/s8z_gen_m3_systest_report.md sec.6-2). FNX_L2_DEFER_CONTRACT=1 holds those asks out of the
        arena's envelope; FNX_L2_DEFER_MARGIN_GIB is the runtime's share (cublasLt, its algorithm cache, the graph
        pools). Classic runs neither: src/l2_defer.hpp's contract_on() is false without FNX_ZERO_BOOT.
        """
        def plan_of(out):
            return [one for one in out.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]

        plain = self.ctl("start", "zeroboot-grow", "--dry-run")
        self.assertEqual(plain.returncode, 0, plain.stdout + plain.stderr)
        self.assertIn("FNX_L2_DEFER_CONTRACT=1", plan_of(plain.stdout),
                      "a grow boot that does not reserve its own later asks is the boot that measured 1,174 MiB")

        off = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_DEFER_CONTRACT": "0"})
        self.assertEqual(off.returncode, 0, off.stdout + off.stderr)
        off_plan = plan_of(off.stdout)
        self.assertIn("FNX_L2_DEFER_CONTRACT=0", off_plan, "the one-second retreat did not reach the boot\n%s" % off_plan)
        self.assertNotIn("FNX_L2_DEFER_CONTRACT=1", off_plan)

        margin = self.ctl("start", "zeroboot-grow", "--dry-run",
                          extra={"L2_DEFER_MARGIN_GIB": "auto", "L2_DEFER_CONTRACT": "1"})
        self.assertEqual(margin.returncode, 0, margin.stdout + margin.stderr)
        self.assertIn("FNX_L2_DEFER_MARGIN_GIB=auto", plan_of(margin.stdout),
                      "the runtime margin is a formula on the card, and the word has to reach the engine")
        half = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_DEFER_MARGIN_GIB": "0.5"})
        self.assertEqual(half.returncode, 0, half.stdout + half.stderr)
        self.assertIn("FNX_L2_DEFER_MARGIN_GIB=0.5", plan_of(half.stdout),
                      "a decimal margin is a legitimate declaration (numauto, like the reservation itself)")

        for garbage in ("2", "auto", "lots", "-1"):
            bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_DEFER_CONTRACT": garbage})
            self.assertEqual(bad.returncode, 66, "a bit knob took L2_DEFER_CONTRACT=%r\n%s" % (garbage, bad.stdout + bad.stderr))
            self.assertIn("L2_DEFER_CONTRACT", bad.stdout + bad.stderr)
        for garbage in ("auto2", "9", "0.5.5", "-0.5"):
            bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_DEFER_MARGIN_GIB": garbage})
            self.assertEqual(bad.returncode, 66, "the margin took %r\n%s" % (garbage, bad.stdout + bad.stderr))
            self.assertIn("L2_DEFER_MARGIN_GIB", bad.stdout + bad.stderr)

        # classic never learned about a second tier, and an inherited name would still change nothing in the engine --
        # contract_on() refuses it -- but a leak here is how a stripped boot starts carrying grow's arithmetic
        classic = self.ctl("start", "classic", "--dry-run", extra={"FNX_L2_DEFER_CONTRACT": "1",
                                                                  "FNX_L2_DEFER_MARGIN_GIB": "0.5"})
        self.assertEqual(classic.returncode, 0, classic.stdout + classic.stderr)
        classic_plan = [one for one in classic.stdout.splitlines() if "run_strata_prod_8010.sh" in one][0]
        for eng in ("FNX_L2_DEFER_CONTRACT", "FNX_L2_DEFER_MARGIN_GIB"):
            self.assertIn("-u %s" % eng, classic_plan, "classic inherits %s\n%s" % (eng, classic_plan))
            self.assertNotIn("%s=" % eng, classic_plan, "classic is still being told %s\n%s" % (eng, classic_plan))

    def test_the_pinned_overlay_ceiling_is_named_only_when_the_operator_names_it(self):
        """Step 8z Phase O2: FNX_L3_COW_MIB is a ceiling, and grow's default is to build no table at all.

        The overlay is where an expert row distilled after boot reaches the cards without touching the original GGUF
        (src/l3_cow.hpp, and POST /v1/l3/cow through server.py).  Its pinned ceiling is read ONCE, at boot
        (src/l3_cow.hpp::mib() caches it), and 0 means "no table, no allocation, not one byte of behaviour moved".
        So the controller sets nothing for it: a grow default would be an overlay nobody has measured on a 56 GiB
        cgroup yet, and the 8010 of this branch runs with the door shut.  What has to hold is the three-layer
        contract: the operator's L3_COW_MIB reaches the engine under the engine's own name, a value the C++ parse
        would throw away is refused here with 66 (auto, a decimal, a negative, one over the 64 GiB ceiling), and
        classic -- which never learned the word -- has the name removed entirely.
        """
        def plan_of(out):
            return [one for one in out.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]

        plain = self.ctl("start", "zeroboot-grow", "--dry-run")
        self.assertEqual(plain.returncode, 0, plain.stdout + plain.stderr)
        self.assertNotIn("FNX_L3_COW_MIB=", plan_of(plain.stdout),
                         "an overlay the operator never named must not be pinned by default\n%s" % plain.stdout)

        named = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L3_COW_MIB": "4096"})
        self.assertEqual(named.returncode, 0, named.stdout + named.stderr)
        self.assertIn("FNX_L3_COW_MIB=4096", plan_of(named.stdout),
                      "the operator's short name has to reach the engine under the name the engine reads")

        # 0 is a declaration, not "unset wearing a number": writing it is the operator pinning nothing on purpose
        zero = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L3_COW_MIB": "0"})
        self.assertEqual(zero.returncode, 0, zero.stdout + zero.stderr)
        self.assertIn("FNX_L3_COW_MIB=0", plan_of(zero.stdout), "an explicit 0 is the switch, stated")

        # the ceiling itself: src/l3_cow.hpp's kCowMibCeiling is 65,536 MiB, and it CLAMPS a bigger number rather
        # than refusing it. Here is where the operator is told instead of being quietly rounded down.
        at_top = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L3_COW_MIB": "65536"})
        self.assertEqual(at_top.returncode, 0, at_top.stdout + at_top.stderr)
        self.assertIn("FNX_L3_COW_MIB=65536", plan_of(at_top.stdout))

        for garbage in ("auto", "AUTO", "4096.0", "1.5", "-1", "65537", "lots", "4 GiB", ""):
            bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L3_COW_MIB": garbage})
            if garbage == "":
                # an explicitly EMPTY value is the switch being off on both sides (l3_cow.hpp::parse_mib), so the
                # controller passes the nothing through rather than inventing a number
                self.assertEqual(bad.returncode, 0, "an empty L3_COW_MIB is the operator saying nothing\n%s" % bad.stdout)
                self.assertNotIn("FNX_L3_COW_MIB=", plan_of(bad.stdout))
                continue
            self.assertEqual(bad.returncode, 66, "the ceiling took L3_COW_MIB=%r\n%s" % (garbage, bad.stdout + bad.stderr))
            self.assertIn("L3_COW_MIB", bad.stdout + bad.stderr)

        classic = self.ctl("start", "classic", "--dry-run", extra={"FNX_L3_COW_MIB": "4096", "L3_COW_MIB": "4096"})
        self.assertEqual(classic.returncode, 0, classic.stdout + classic.stderr)
        classic_plan = [one for one in classic.stdout.splitlines() if "run_strata_prod_8010.sh" in one][0]
        self.assertIn("-u FNX_L3_COW_MIB", classic_plan,
                      "classic would inherit an overlay it cannot read\n%s" % classic_plan)
        self.assertNotIn("FNX_L3_COW_MIB=", classic_plan, "classic is still being told the ceiling\n%s" % classic_plan)

    def test_the_relay_frame_is_said_to_the_launcher_and_not_only_to_the_environment(self):
        """FNX_L2_DYN_N has to be named on the command line, or the production conf answers 64.

        out/run_strata_tp.sh decides L2_DYN_N in three steps: the environment (:167), then the conf (:388, and
        the production conf reads `L2_DYN_N = 64` at :99), then the command line (:472). So the grow default
        FNX_L2_DYN_N=256 went back down to 64 on the 8010 the moment it was launched from the production tree --
        the same "the plan said 256, the machine did 64 pairs" that l2_offload.hpp:75-79 caused from the other
        side. The controller does not touch the conf (it is the operator's file); it wins with --l2-dyn-n.
        A number named below the default has to win, a name emptied has to send neither the flag nor the
        variable so the conf's answer stands, and a signed value has to be environment-only because
        run_strata_tp.sh:428's need_int refuses a sign -- with the plan saying which one happened. Classic gets
        neither, exactly like every other zero-boot answer.
        """
        def plan_of(out, needle):
            return [one for one in out.splitlines() if needle in one and "setsid" in one][0]

        plain = self.ctl("start", "zeroboot-grow", "--dry-run")
        self.assertEqual(plain.returncode, 0, plain.stdout + plain.stderr)
        self.assertIn("--l2-dyn-n 256", plan_of(plain.stdout, "run_strata_tp.sh"),
                      "grow's frame never reached the launcher's own argument")

        over = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_DYN_N": "128"})
        self.assertEqual(over.returncode, 0, over.stdout + over.stderr)
        over_plan = plan_of(over.stdout, "run_strata_tp.sh")
        self.assertIn("--l2-dyn-n 128", over_plan, "the operator's frame lost to grow's default\n%s" % over_plan)
        self.assertNotIn("--l2-dyn-n 256", over_plan)
        self.assertIn("FNX_L2_DYN_N=128", over_plan, "the same number has to reach run.json's env too")

        emptied = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_DYN_N": ""})
        self.assertEqual(emptied.returncode, 0, emptied.stdout + emptied.stderr)
        empty_plan = plan_of(emptied.stdout, "run_strata_tp.sh")
        self.assertNotIn("--l2-dyn-n", empty_plan,
                         "an emptied knob must leave the conf and the engine alone\n%s" % empty_plan)
        self.assertNotIn("FNX_L2_DYN_N=", empty_plan)

        signed = self.ctl("start", "zeroboot-grow", "--dry-run", extra={"L2_DYN_N": "-1"})
        self.assertEqual(signed.returncode, 0, signed.stdout + signed.stderr)
        signed_plan = plan_of(signed.stdout, "run_strata_tp.sh")
        self.assertNotIn("--l2-dyn-n", signed_plan,
                         "run_strata_tp.sh:428 would refuse a sign and take the launch down\n%s" % signed_plan)
        self.assertIn("FNX_L2_DYN_N=-1", signed_plan, "the environment still carries what the operator named")
        self.assertIn("run_strata_tp.sh:428", signed.stdout,
                      "the plan has to say why the flag is missing, not leave it quiet")

        classic = self.ctl("start", "classic", "--dry-run")
        self.assertEqual(classic.returncode, 0, classic.stdout + classic.stderr)
        classic_plan = [one for one in classic.stdout.splitlines() if "run_strata_prod_8010.sh" in one][0]
        self.assertNotIn("--l2-dyn-n", classic_plan, "classic is being told a frame it never learned")
        self.assertIn("-u FNX_L2_DYN_N", classic_plan)

    def test_the_step8z_retreat_and_measure_knobs_are_wired(self):
        """Step 8z B-1 / B-4: the retreat switches and the measuring knobs are named-only for grow.

        The engine's default IS the B-1 / B-4 ON value (src/zero_boot.hpp's zb_pf_direct, src/l2_offload.hpp's
        l2_init_hot and dyn_warmup), so a grow boot with nobody naming anything must carry no line for them: a
        grow default would quietly move this route onto a different answer than the one the C++ desk pins
        (zb_warm_lay_test.cpp, l3_pool_test.cpp's peek case). An operator who names one 0 gets the retreat road
        -- Prefill back up through the cold pool, the idle refill in plain seat order, the first-window gate
        shut -- names junk and is refused with rc=66 rather than watched the engine drop it in silence, names a
        switch 2 and is refused for the same reason, and names one empty and gets the boot they did not name.
        classic loses every one of them set or not: a classic run has no direct-cut road to turn off, and an
        unknown FNX_* left in its environment is the failure run_strata_prod_8010.sh:34-38 already died on.
        """
        all_named = {}
        for group in (GROW_RETREAT_KNOBS, GROW_MEASURE_KNOBS):
            for op, (_, val) in group.items():
                all_named[op] = val

        # nobody named anything: the plan carries none of them, so the engine's own answer is the only answer
        plain = self.ctl("start", "zeroboot-grow", "--dry-run")
        self.assertEqual(plain.returncode, 0, plain.stdout + plain.stderr)
        plain_plan = [one for one in plain.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        for group in (GROW_RETREAT_KNOBS, GROW_MEASURE_KNOBS):
            for op, (eng, _) in sorted(group.items()):
                self.assertNotIn("%s=" % eng, plain_plan,
                                 "grow invented %s for a knob nobody named, and the engine default is exactly "
                                 "the B-1 / B-4 ON value (%s)\n%s" % (eng, op, plain_plan))

        # named: every one of them lands, and the plan says the operator named it
        named = self.ctl("start", "zeroboot-grow", "--dry-run", extra=all_named)
        self.assertEqual(named.returncode, 0, named.stdout + named.stderr)
        named_plan = [one for one in named.stdout.splitlines() if "run_strata_tp.sh" in one and "setsid" in one][0]
        for group in (GROW_RETREAT_KNOBS, GROW_MEASURE_KNOBS):
            for op, (eng, val) in sorted(group.items()):
                self.assertIn("%s=%s" % (eng, val), named_plan,
                              "%s never reached the grow environment\n%s" % (op, named_plan))
                self.assertIn("grow bench knob: %s=%s" % (eng, val), named.stdout,
                              "the plan has to say the value came from the operator (%s)" % op)

        # junk is refused here, not quietly dropped by the engine's env_int
        for group in (GROW_RETREAT_KNOBS, GROW_MEASURE_KNOBS):
            for op in sorted(group):
                for garbage in ("lots", "0x1", "-- 0"):
                    bad = self.ctl("start", "zeroboot-grow", "--dry-run", extra={op: garbage})
                    self.assertEqual(bad.returncode, 66,
                                     "%s=%r would have reached the engine and been dropped in silence\n%s"
                                     % (op, garbage, bad.stdout + bad.stderr))
                    self.assertIn(op, bad.stderr + bad.stdout)

        # a switch answers 0 / 1 / empty -- 2 would mean "on" to the engine and nothing to the operator
        for op in sorted(GROW_RETREAT_KNOBS):
            eng = GROW_RETREAT_KNOBS[op][0]
            two = self.ctl("start", "zeroboot-grow", "--dry-run", extra={op: "2"})
            self.assertEqual(two.returncode, 66, "%s is a switch: 2 leaves the operator guessing\n%s"
                             % (op, two.stdout + two.stderr))
            empty = self.ctl("start", "zeroboot-grow", "--dry-run", extra={op: ""})
            self.assertEqual(empty.returncode, 0, "an empty value is the same as not naming it: %s" % empty.stderr)
            empty_plan = [one for one in empty.stdout.splitlines()
                          if "run_strata_tp.sh" in one and "setsid" in one][0]
            self.assertNotIn("%s=" % eng, empty_plan, "%s= has to mean the engine's own number\n%s" % (op, empty.stdout))

        # classic: set or unset, none of them may be in the environment it inherits
        for env_extra in ({}, all_named):
            classic = self.ctl("start", "classic", "--dry-run", extra=env_extra)
            self.assertEqual(classic.returncode, 0, classic.stdout + classic.stderr)
            classic_plan = [one for one in classic.stdout.splitlines() if "run_strata_prod_8010.sh" in one][0]
            for group in (GROW_RETREAT_KNOBS, GROW_MEASURE_KNOBS):
                for _, (eng, _) in sorted(group.items()):
                    self.assertIn("-u %s" % eng, classic_plan, "classic inherits %s\n%s" % (eng, classic_plan))
                    self.assertNotIn("%s=" % eng, classic_plan,
                                     "classic is being told a value for %s\n%s" % (eng, classic_plan))

    def test_switch_plans_stop_then_start(self):
        for route, needle in (("classic", "run_strata_prod_8010.sh"), ("zeroboot-grow", "run_strata_tp.sh")):
            got = self.ctl("switch", route, "--dry-run")
            self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
            out = got.stdout
            stop_at = [i for i, one in enumerate(out.splitlines()) if "PLAN:" in one and "loop.pid" in one]
            start_at = [i for i, one in enumerate(out.splitlines()) if needle in one]
            self.assertTrue(stop_at and start_at, "no stop / start plan for %s:\n%s" % (route, out))
            self.assertLess(stop_at[0], start_at[0], "%s must stop before it starts" % route)
        self.assertFalse(os.path.exists(self.route), "a dry-run switch must not record a route")

    def test_rollback_delta_plan_never_restarts_the_server(self):
        got = self.ctl("rollback-delta", "gen_0001", "--dry-run")
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        line = [one for one in got.stdout.splitlines() if "l8b2_idle_loop.py" in one][0]
        self.assertIn("--rollback-to gen_0001", line)
        self.assertNotIn("--boot", line)
        self.assertNotIn("run_strata", line)

    def test_grow_start_refuses_an_unverified_deploy(self):
        for tag, argv, want in (("", ["start", "zeroboot-grow"], 62), ("dry", ["start", "zeroboot-grow", "--dry-run"], 0)):
            fresh = _tmp("nothing" + tag)
            try:
                got = run(["bash", CTL] + argv, env=desk_env(fresh, {"GROW_DIR": "/nonexistent/grow",
                                                                     "STATE_DIR": "/nonexistent/state",
                                                                     "PROD_PORT": free_port()}))
                self.assertEqual(got.returncode, want, "%s: %s" % (argv, got.stdout + got.stderr))
                if want == 62:
                    self.assertIn("deploy_prod_8010_grow.sh", got.stderr)
                else:
                    self.assertIn("未検証", got.stdout)      # a dry-run still prints the plan, with a warning
            finally:
                shutil.rmtree(fresh, ignore_errors=True)

    def test_unknown_route_and_option_are_refused(self):
        self.assertEqual(self.ctl("start", "moonshine").returncode, 64)
        self.assertEqual(self.ctl("switch").returncode, 64)
        self.assertEqual(self.ctl("start", "classic", "--bogus").returncode, 64)


class LiveMockTestCase(unittest.TestCase):
    """`status` and `rollback-delta` talk to a *running* server. A mock on a spare port is that server."""

    def setUp(self):
        self.root = _tmp("live")
        self.state = os.path.join(self.root, "grow_state_8010")
        os.makedirs(os.path.join(self.state, "live"))
        self.server, self.port, self.worker = mock_serve(os.path.join(self.state, "live", "tap"))

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        shutil.rmtree(self.root, ignore_errors=True)

    def env(self, extra=None):
        return desk_env(self.root, dict({"PROD_PORT": self.port}, **(extra or {})))

    def test_status_reads_health_fold_tap_and_state(self):
        with open(os.path.join(self.state, "state.json"), "w", encoding="utf-8") as handle:
            json.dump({"active_generation": 2, "active_ledger": "", "promotes": 1,
                       "streak_no_promote": 0, "streak_errors": 0, "halted": ""}, handle)
        got = run(["bash", CTL, "status"], env=self.env())
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        out = got.stdout
        self.assertIn("health    : 200", out)
        self.assertIn("armed=1", out)
        self.assertIn("dec_fired=24350", out)          # the decode counter rides beside the prefill one
        self.assertIn("fired=732", out)
        self.assertIn("active_generation=2", out)
        self.assertIn("armed=1", out)
        paths = [one[1] for one in self.server.hits]
        self.assertIn("/v1/l2/fold", paths)
        self.assertIn("/v1/l8/tap", paths)

    def test_status_parser_works_without_jq(self):
        got = run(["bash", CTL, "status"], env=self.env({"CTL_USE_JQ": "0"}))
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        self.assertIn("dec_fired=24350", got.stdout)

    def test_status_dry_run_touches_no_socket(self):
        run(["bash", CTL, "status", "--dry-run"], env=self.env())
        self.assertEqual([one for one in self.server.hits], [])

    def test_start_refuses_a_port_that_is_already_owned(self):
        """A `start` on a live port must not claim the incumbent's /health 200 as its own."""
        got = run(["bash", CTL, "start", "zeroboot-grow"], env=self.env())
        self.assertEqual(got.returncode, 64, got.stdout + got.stderr)
        self.assertIn("start は空いたポートにだけ効きます", got.stdout + got.stderr)
        self.assertEqual([one for one in self.server.hits if one[1] == "/health"], [],
                         "the refusal must not even ask the incumbent server")
        self.assertFalse(os.path.exists(os.path.join(self.root, "prod_8010.route")),
                         "a refused start saves no route")

    def test_start_on_a_free_port_plans_the_grow_route(self):
        """The same command with the port released is a plan, not a refusal."""
        self.server.shutdown()
        self.server.server_close()
        got = run(["bash", CTL, "start", "zeroboot-grow", "--dry-run"], env=self.env())
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        self.assertIn("FNX_ZERO_BOOT=1", got.stdout)
        self.assertNotIn("start は空いたポートにだけ効きます", got.stdout + got.stderr)

    def test_rollback_delta_reloads_the_ledger_and_nothing_else(self):
        got = run(["bash", CTL, "rollback-delta", "empty"], env=self.env())
        self.assertEqual(got.returncode, 0, got.stdout + got.stderr)
        reloads = [one for one in self.server.hits if one[0] == "POST" and one[1] == "/v1/l2/fold"]
        self.assertEqual(len(reloads), 1, "exactly one hot reload, saw %s" % reloads)
        self.assertIn("reload", reloads[0][2])
        self.assertEqual([one for one in self.server.hits if one[1] == "/v1/l8/tap"], [],
                         "a rollback must not rotate the tap")
        self.assertEqual([one for one in self.server.hits if one[0] == "POST" and one[1] not in
                          ("/v1/l2/fold", "/v1/l8/tap")], [])
        doc = json.loads(read_text(os.path.join(self.state, "state.json")))
        self.assertEqual(int(doc["active_generation"]), 0)
        self.assertEqual(doc["active_ledger"], "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
