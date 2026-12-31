#!/usr/bin/env python3
"""l8b2_pilot.py -- one command at a desk: does a learned LOWRANK_DELTA actually move an answer?

8b-1's fork moved bytes and changed nothing (alpha = 0, tools/l8_fork.py).  tools/l8b2_distill.py now learns a real,
non-zero difference for a seat on the RTX 5070.  The open question is the one a person can only see on a live box:
ask the same coding questions before the delta and after a no-stop catalog reload, and read the two scores side by
side.  This pilot answers that in one command and puts the machine back the way it found it.

    cd /run/media/utamaru/SSD-PUTU3C/codex_debug
    out/Strata/tools/l8b2_pilot.py --dry-run                 # the whole plan, nothing started, nothing written
    out/Strata/tools/l8b2_pilot.py --seat 24:370             # the real pilot (8010 parked, stage 8002 booted)

The steps, in the order they run:

  0  guards       the 5070 alone by UUID, 1536 MiB free or nothing (tools/l8b2_distill.py:99-133); the four
                 binaries, the mother's shards and the shipping engine snapshotted before a byte moves
  1  park 8010   TERM the production process group named by out/logs/prod_8010.pid, and wait for the port to clear
  2  boot 8002   the stage binary under logs/tmp/gatec_step1/stage_strata, on a copy of the production conf
                 (the production conf is never edited), with FNX_TAP_SPEC / FNX_TAP_OUT armed and
                 FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1 -- without that flag a different ledger list is refused
                 (l4_reload.hpp:126-131), and with FNX_L4_CATALOG naming the delta ledgers: the reload door has two
                 gates, and an empty catalog means the engine never advertises `l4_reload=1` so the endpoint answers
                 400 before the engine hears the ask (l4_catalog.hpp:62-64, :651-655; sfnx.cpp:1660-1662;
                 server.py:5852-5856, :5877-5879).  The 2026-12-28 desk run hit exactly that.
  3  before      tools/l8_teacher.py asks the coding set with no hint and grades it (pass@1), and the tap writes
                 that seat's (h_pre, h_post) rows next to the run -- for a seat the L2 tier runs, out of the tier's
                 own step (engine/src/split/src/l2_pf.cu calls l8tap::tier_open / tier_card / tier_close), because a
                 card's row of part keeps the previous chunk's bytes; each boot cuts its own engine log and tap
                 directory first, so a dead run's `launcher pid=` line and its old leaves cannot be read as ours
  4  teacher pass the same questions carrying a reference solution in the prompt -- a teacher JSONL
                 (--teacher-cache), or the before-pass answers that actually graded correct (--allow-self-hint).
                 A second boot, because the tap opens its file once per process (l8_tap.cpp:145-164, "wb"):
                 a second prompt appends to the first, and the target has to be separable -- so the first server has
                 to be gone, proved by a closed port and a returned card, before the second is asked for anything
  5  stop        the hinted stage has to be gone before the solver asks for the card.  Guard 2 refuses below 1536
                 MiB free (`tools/l8b2_distill.py:117-139`) and a booted 8002 holds about 10.4 GiB of the 5070's
                 11.8, which leaves a couple of hundred -- so distilling beside a running stage would answer
                 "fail-closed, no allocation" for every seat.  The desk run of 2026-12-28 never saw it: its solver
                 died on an import one line earlier.  The stop is proved by a closed port and the free MiB
  6  distill     tools/l8b2_distill.py, one seat at a time inside the 768 MiB frame: rank r LOWRANK_DELTA,
                 crystallized by `bank_split encode-delta` into a .bank128 + .idx and a delta ledger.  It runs under
                 the interpreter that can actually import torch and gguf (`--solver-python`, `$STRATA_SOLVER_PYTHON`,
                 or a probe that empties CUDA_VISIBLE_DEVICES before trying), not necessarily the python that started
                 this pilot
  7  boot again  the stage comes back (a third boot, its own log and tap directory) so the reload and everything
                 measured after it happen on one live server
  8  apply       POST /v1/l4/catalog/reload with that ledger (l8_contract.reload_request), timed in milliseconds,
                 then /v1/l2/status has to answer
  9  after       the same questions, the same sampling, no hint -- before vs after in one JSON and on stdout
 10  roll back   POST the reload with manifests null = "the ledgers this process started with", stop 8002 (proved by
                 a closed port, not by a pid that already exited), restore 8010 through out/run_strata_prod_8010.sh
                 with a sane wait and its log tail on failure, and sweep the scratch
                 (the 128 MiB identity bank and every staging file included, so SSD-PUTU3C never fills up).  The two
                 tap directories survive a failing run -- they cost a stage boot each -- and only a pass sweeps them
                 (`--keep-taps-on-fail` keeps them either way).  `ok` is counted at the end by `judge()`: an unrun
                 boot, an empty tap, a solver with no interpreter, a delta that reads back as nothing
                 (`restoration_rel_l2`), a bank that fails its CRC, a reload that missed or 8010 not coming back all
                 answer `ok: false` and exit 1

It is deliberately small: no harness file is edited, no C++ is built, nothing is pushed, and the production
binary is never replaced -- the stage binary is the one with the tap.

`ok` is recomputed at the end from what actually happened (`judge`), and the process exits non-zero with it: a pilot
that stopped the stage badly, distilled nothing and left 8010 dark is a failure, whatever the plan promised.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))                       # out/Strata/tools
REPO = os.path.dirname(HERE)                                             # out/Strata
WORK = os.path.dirname(os.path.dirname(REPO))                            # the work dir around out/
sys.path.insert(0, HERE)
import l8_contract as kc          # noqa: E402
import l8_fork as lf              # noqa: E402  (the shard resolver, so the pilot reads what the fork would read)
import l8b2_distill as b2         # noqa: E402  (torch is imported inside it, only when a seat is distilled)

STAGE = os.path.join(WORK, "logs", "tmp", "gatec_step1", "stage_strata")
STAGE_BIN = os.path.join(STAGE, "engine", "strata-split-2-sm75")
SHIP_BIN = os.path.join(REPO, "engine", "strata-split-2-sm75")
LAUNCHER = os.path.join(WORK, "out", "run_strata_tp.sh")
PROD_RESTART = os.path.join(WORK, "out", "run_strata_prod_8010.sh")
PROD_PID = os.path.join(WORK, "out", "logs", "prod_8010.pid")
PROD_LOG = os.path.join(WORK, "out", "logs", "prod_8010.log")
PROD_CONF = "/run/media/utamaru/SSD-PUTU3C/strata-tp/strata_tp.prod.conf"
CODING_SET = os.path.join(HERE, "l8_bench_coding.jsonl")
DRAFT_VOCAB = os.path.join(REPO, "engine", "draft_vocab_en.bin")
MOTHER_DEFAULT = ("/run/media/utamaru/68B64B4FB64B1D46/AI/models/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/"
                  "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf")
# The stage the pilot boots has to be the tap build the desk measured.  It moved twice since: ef7ce41c made a tier
# seat record rows instead of a bare header, and 8fd3c579 is the same tap plus Step 8b-3's reload door (L2FOLD) and
# window book (L8TAP), and 0837ca79 is that plus the seat door: fold_plan() may now fold a row the arena is holding
# onto the base it is already standing on (FNX_PF_DELTA_FOLD_SEAT, l2_pf.cu's arena_base_holds).  Gate B: cuobjdump
# -arch sm_75 against logs/tmp/s3i_res.txt still 0 diff lines, 3,542 symbols unchanged, 0 new kernels.  1230bff3 is
# that plus the difference riding a decode window as well (src/l2_dec.cu's fold_window, counted as `dec_fired`), and
# it is the same 0 diff lines with no new kernel (logs/tmp/s8b12_gateB.txt).  04112f5a is that with the decode window
# armed from its three knobs instead of from a tier that is wired after it -- engine.cu:888 opens the worker before
# engine.cu:1107/1141 reaches prefill.cu:1348 -- which is why a boot that folded 240 times over a prompt reported
# dec_fired 0 (logs/tmp/s8b12_online/run.json); same 0 diff lines, same 3,542 symbols, no new kernel
# (logs/tmp/s8b13_gateB.txt).  4d116f12 is that with the zero boot's two speed fixes: the page drain gate reads
# the swap growth since the last look instead of VmSwap's level (src/zero_boot.hpp's parse_swap_gate,
# src/model.cpp), and the tier's re-lay can raise a newcomer from the model's own file with no page-locked row
# behind it (src/l2_offload.cu, FNX_L2_DYN_FILE / FNX_L2_DYN_FILE_N) -- host side only, again 0 cuobjdump diff
# lines, 3,542 symbols unchanged and the same sm_75 device SASS (logs/tmp/s8b23_gateB.txt).  5eeee89e is that with
# the re-lay's "does a first-tier seat hold this row?" asked of the cards' seat PLAN too, not only of the loader's
# snapshot -- a zero boot's snapshot is all -1 for the whole run, so both l2: dyn lines counted 0 while the idle
# refill had seated all 24,456 card seats, and the hottest rows the 2080 TIs answer were being offered to the 5070
# (src/l2_relay_undo.hpp's held_by_a_first_tier_seat, src/l2_offload.cu's l1_plan); host side again, 0 cuobjdump diff
# lines, 3,542 symbols unchanged and the same sm_75 device SASS (logs/tmp/s8b26_gateB.txt).
# The stage leaf is a symlink into
# build_sm75, so Gate B moving is what moves it; the
# shipping binary next door is never touched.
STAGE_MD5_WANTED = "851946bd55599dfc41fe8256a2d81256"   # Gate B of the Step 8z generalized M2-bugfix turn (logs/tmp/s8z_gen_m2bugfix_gateB.txt)
SHIP_MD5_WANTED = "443db65350dbde071a851c9350f419be"

# The solver's interpreter.  l8b2_distill.py needs torch and gguf; the interpreter that starts this pilot need not
# carry them, and on 2026-12-28 it did not: the pilot launched the solver with sys.executable (/usr/bin/python3) and
# every seat died on "ModuleNotFoundError: No module named 'gguf'" after the stage had already been booted and
# parked.  So the solver's interpreter is looked for, probed, and named in the document.
SOLVER_ENV = "STRATA_SOLVER_PYTHON"
SOLVER_PROBE = ("import torch, gguf; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); "
                "print('gguf', getattr(gguf, '__version__', None) or gguf.__file__)")
DESK_VENV = os.path.join(os.path.dirname(WORK), "strata_env", "venv", "bin", "python")


def log(line):
    sys.stderr.write("l8b2p: %s\n" % line)
    sys.stderr.flush()


def md5_of(path):
    try:
        done = subprocess.run(["md5sum", path], capture_output=True, text=True, timeout=3600.0)
    except OSError:
        return ""
    return (done.stdout or "").split()[0] if done.returncode == 0 else ""


def sh(cmd, env=None, timeout=3600.0):
    """Run a command and answer (lines, rc), the way the other 8b tools do (l7_distill.py:1390-1397)."""
    e = os.environ.copy()
    e.update(env or {})
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=float(timeout), env=e)
    except subprocess.TimeoutExpired:
        return ["the command did not answer within %s s" % timeout], 124
    except OSError as exc:
        return ["cannot run %s: %s" % (cmd[0] if cmd else "?", exc)], 127
    lines = [l for l in ((done.stdout or "") + "\n" + (done.stderr or "")).splitlines() if l.strip()]
    return lines, int(done.returncode)


def http_json(url, body=None, timeout=8.0):
    """(status, document_or_text, elapsed_ms).  A refused request is still an answer, with its own body.

    An HTTPError is not a transport failure: the server answered, with a code and a sentence, and the sentence is
    the diagnosis.  POST /v1/l4/catalog/reload answers a shut reload door with 400 and
    {"error": {"type": "invalid_request_error", "message": ...}} (server.py:10300-10318), a refused reload with 503
    and the engine's own why (server.py:10320-10326).  Collapsing both to `http: 0` and the message to
    "<url>: HTTP Error 400: Bad Request" is what left the 2026-12-28 desk run with a reason nobody could read."""
    data = None if body is None else json.dumps(body, sort_keys=True).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as done:
            raw = done.read().decode("utf-8", "replace")
            code = done.getcode()
    except urllib.error.HTTPError as exc:
        # the status the server sent, and the body it sent with it -- both kept verbatim
        try:
            body_bytes = exc.read() or b""
        except Exception:                                         # noqa: BLE001 - a closed error body is still a 4xx
            body_bytes = b""
        finally:
            exc.close()                                           # the socket behind a 4xx is ours to shut
        text = body_bytes.decode("utf-8", "replace")
        try:
            answered = json.loads(text)
        except ValueError:
            answered = text[:1200]
        ms = int((time.time() - started) * 1000)
        return int(exc.code), answered, ms
    except Exception as exc:                                      # noqa: BLE001 - nothing answered at all
        return 0, "%s: %s" % (url, exc), int((time.time() - started) * 1000)
    ms = int((time.time() - started) * 1000)
    try:
        return int(code), json.loads(raw), ms
    except ValueError:
        return int(code), raw[:400], ms


def health(port):
    code, _doc, _ms = http_json("http://127.0.0.1:%s/health" % port, timeout=4.0)
    return code


def wait_health(port, want, wait_s, step=3):
    waited = 0
    while waited < float(wait_s):
        code = health(port)
        if (code == 200) == bool(want):
            return code, waited
        time.sleep(step)
        waited += step
    return health(port), waited


def port_open(port, timeout=1.0):
    """True when something accepts on 127.0.0.1:port.  A health code is not proof: a server that is dying keeps the
    socket open and keeps answering, which is exactly how a desk run lost 30 minutes."""
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=float(timeout)):
            return True
    except OSError:
        return False


def wait_port_closed(port, wait_s, step=2):
    """(still_open, waited_s).  The port, not the pid, is what the next boot and the restarter collide on."""
    waited = 0.0
    while port_open(port):
        if waited >= float(wait_s):
            return True, waited
        time.sleep(step)
        waited += step
    return False, waited


def tail_file(path, keep=40, chunk=65536):
    """The last `keep` lines of a log without reading it whole (out/logs/prod_8010.log passes 60 MB a day)."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - int(chunk)))
            data = fh.read().decode("utf-8", "replace")
    except OSError:
        return []
    return [one for one in data.splitlines() if one.strip()][-int(keep):]


def launcher_pid_from_log(path):
    """The launcher's own announcement (`run_strata_tp.sh:1126` prints `launcher pid=$$`): the pid to signal.

    The newest one wins.  The desk run of 2026-12-28 read `launcher_pid_log: 2811511` out of an
    `engine_before.log` a previous run had left behind, while the process this run actually started was
    2835300 -- so the tail is scanned back to front, and `fresh_run_scratch` below makes sure a stale log is not
    there at all."""
    for line in reversed(tail_file(path, 400)):
        if "launcher pid=" in line:
            try:
                return int(line.split("launcher pid=", 1)[1].split()[0])
            except (ValueError, IndexError):
                continue
    return 0


def owned_pids(run_jsons):
    """Pids naming one of *this* run's run.json leaves: the launcher's own tree, and nothing else on the box.

    Production's config (`strata-tp.run.json`) and the legacy 8000 pack never carry our out-dir, so a sweep through
    this list cannot reach 8010 or 8000 -- a name-pattern kill would (see the head note of out/run_strata_prod_8010.sh:
    "pkill は使わない")."""
    wanted = [one for one in (run_jsons if isinstance(run_jsons, (list, tuple)) else [run_jsons]) if one]
    if not wanted:
        return []
    lines, rc = sh(["ps", "-eo", "pid=,args="], timeout=20)
    if rc != 0:
        return []
    out, mine = [], int(os.getpid())
    for line in lines:
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        if pid == mine:
            continue
        if any(one in parts[1] for one in wanted):
            out.append(pid)
    return out


def tap_stats(spec, seats):
    """What a tap directory really holds: records per leaf and rows per seat, counted before the sweep erases it.

    Read through the writer's own framing -- magic and header `src/l8_tap_rules.hpp:43-52`, `record_bytes = 16 + dim*4`
    at :184, the 16 B record head at :223-228 (`layer, expert, token_pos, seq`, four uint32 -- the same reading as
    l8b2_distill.py:357) -- so a run that recorded nothing answers 0 records here instead of a
    bare file list.  torch-free on purpose: the pilot reports this whatever the solver went on to do."""
    out = {"spec": str(spec), "files": [], "records_total": 0, "seat_records": {}, "problems": []}
    for seat in seats:
        out["seat_records"][str(seat)] = 0
    for path in b2.tap_files_for(spec):
        name = os.path.basename(path)
        try:
            size = os.path.getsize(path)
            with open(path, "rb") as fh:
                head = fh.read(64)
                if len(head) != 64:
                    out["problems"].append("%s: %d bytes and a tap header is 64" % (name, len(head)))
                    continue
                if head[:6] != b"L8TAP1":
                    out["problems"].append("%s: the header reads %r, not L8TAP1" % (name, head[:6]))
                    continue
                version, dim, n_cards, cap, n_seats = struct.unpack("<IIIII", head[8:28])
                if int(version) != 1:
                    out["problems"].append("%s: tap format version %d, and only version 1 exists" % (name, version))
                    continue
                width = 16 + int(dim) * 4
                whole = (size - 64) // width
                if (size - 64) % width:
                    out["problems"].append("%s: %d bytes past %d whole records" % (name, (size - 64) % width, whole))
                body = fh.read(whole * width)
        except (OSError, struct.error) as exc:
            out["problems"].append("%s: %s" % (name, exc))
            continue
        per_seat = {}
        for i in range(whole):
            lay, exp = struct.unpack("<II", body[i * width:i * width + 8])
            per_seat["%d:%d" % (lay, exp)] = per_seat.get("%d:%d" % (lay, exp), 0) + 1
        pairs = min(int(n_seats), 9)
        names = struct.unpack("<%dH" % (2 * pairs), head[28:28 + 4 * pairs]) if pairs else ()
        out["files"].append({"name": name, "bytes": size, "dim": int(dim), "version": int(version),
                             "n_cards": int(n_cards), "cap": int(cap), "records": whole,
                             "header_seats": ["%d:%d" % (names[k], names[k + 1]) for k in range(0, 2 * pairs, 2)]})
        out["records_total"] += whole
        for seat in seats:
            out["seat_records"][str(seat)] += per_seat.get(str(seat), 0)
    return out


def probe_python(py, runner=None, timeout=180.0):
    """(ok, what it answers, problem): can this interpreter carry the solver?

    `CUDA_VISIBLE_DEVICES` is emptied for the probe (tools/l8b2_distill.py:99-133 owns the real guard): trying an
    interpreter must never be the thing that touches a card."""
    if not py:
        return False, "", "no interpreter was named"
    if not os.path.exists(py):
        return False, "", "%s is not an interpreter on this box" % py
    run = runner or (lambda argv: sh(argv, env={"CUDA_VISIBLE_DEVICES": ""}, timeout=timeout))
    lines, rc = run([py, "-c", SOLVER_PROBE])
    if rc != 0:
        tail = " / ".join([str(one) for one in lines[-2:]])[:200] if lines else "no output"
        return False, "", "%s cannot import torch and gguf (rc=%s): %s" % (py, rc, tail)
    return True, " ".join([str(one) for one in lines])[:160], ""


def solver_candidates(env=None, exe=""):
    """Every interpreter worth trying, best first, with repeats cut.

    A `--solver-python` given on the command line does not come through here: `resolve_solver_python` probes that one
    and refuses if it cannot import torch, because a named interpreter is an instruction, not a hint.  The list below
    is what a run with no flag gets: `$STRATA_SOLVER_PYTHON`, the venv the shell has activated, the interpreter
    running this pilot, the venv this checkout's 8b tools have always used, then whatever `PATH` calls `python3`."""
    env = os.environ if env is None else env
    seen, out = set(), []

    def add(one):
        one = str(one or "").strip()
        if not one:
            return
        # normpath, not realpath: this venv's `bin/python` is a symlink to /usr/bin/python3, and reading through
        # the symlink is exactly the difference between an interpreter with gguf and one without it
        key = os.path.normpath(os.path.abspath(one))
        if key in seen:
            return
        seen.add(key)
        out.append(one)

    add(env.get(SOLVER_ENV))
    if env.get("VIRTUAL_ENV"):
        add(os.path.join(str(env["VIRTUAL_ENV"]), "bin", "python"))
    add(exe or sys.executable)
    add(DESK_VENV)
    for one in (env.get("PATH") or "").split(os.pathsep):
        if one and os.path.exists(os.path.join(one, "python3")):
            add(os.path.join(one, "python3"))
        if len(out) >= 8:
            break
    return out


def resolve_solver_python(explicit="", runner=None, env=None, exe=""):
    """The interpreter `l8b2_distill.py` runs under, plus what was tried and why the rest were not.

    Nothing here guesses a version: an interpreter counts when it imports both torch and gguf, which is what the
    solver needs (l8b2_distill.py imports gguf inside read_seat()).  Answers `path: ""` and a problem list when
    none of them can, which is a fail-closed refusal to distill rather than a seat lost to ModuleNotFoundError."""
    wanted = [explicit] if explicit else solver_candidates(env=env, exe=exe)
    tried, problems = [], []
    for one in wanted:
        ok, detail, why = probe_python(one, runner=runner)
        tried.append({"path": one, "ok": bool(ok), "detail": detail, "why": why})
        if ok:
            return {"path": one, "torch": detail, "explicit": bool(explicit), "tried": tried, "problems": []}
        if why:
            problems.append(why)
    if explicit:
        problems.insert(0, "--solver-python %s was named on purpose and cannot import torch and gguf" % explicit)
    else:
        problems.append("none of the %d interpreters this run probed carries torch and gguf, so the solver has "
                        "nothing to distill with (name one with --solver-python)" % len(tried))
    return {"path": "", "torch": "", "explicit": bool(explicit), "tried": tried, "problems": problems}


def distill_argv(seat, args, tap_a, tap_b, json_out, solver_python, asset_prefix="", tap_pairs="", delta_ledger=""):
    """The solver call, spelled once so the plan and the run cannot drift apart.

    `--make-base` is not optional: a delta adds itself onto whole rows, and l8b2_distill.py:748-749 refuses the run
    without a base bank -- the desk run of 2026-12-28 answered rc=1 for exactly that reason.  The interpreter is
    the one `resolve_solver_python` probed, not `sys.executable`: the desk run of 2026-12-28 resolved the venv,
    printed it in the plan, and still died on "ModuleNotFoundError: No module named 'gguf'" at
    l8b2_distill.py:168, because the call inside main() left this argument out and the default handed the seat back
    to `sys.executable`.  There is no default any more, so leaving it out is a TypeError, not a lost run.

    `--keep-work` is not cosmetic: the stage boots with the fold ledger the solver writes, and that ledger names the
    delta bank and the identity base bank by knob, so both leaves still have to be on the drive when the tier opens
    them (engine.cu:2067, :2097).  The solver's own cleanup erased them -- the desk run reported `cleaned: true` --
    which left a ledger pointing at files that were already gone.  The end-of-run sweep (`sweep_targets`) takes them
    instead, so nothing is left behind on SSD-PUTU3C either.  `--delta-ledger` gives each seat its own leaf, because
    the default name is one shared file and a second seat would overwrite the first seat's line.

    `--asset-prefix` is the other half of the same trap, and the Step 8b-4 audit found it in the engine's own naming:
    the *delta* bank leaf comes from the plan's `asset_prefix` (l8b2_distill.py:664 hands `args.asset_prefix` to
    bank_split), and so does the identity staging leaf (`l8_fork.staging_path_for`, l8_fork.py:394-396, called with
    `<prefix>-id` at l8b2_distill.py:921/:926).  With the default both are `l8b2-...` whatever the seat is, which is
    why the Step 8b-3 desk run wrote `logs/tmp/s8b3_online/l8b2-0000.bank128` for seat 24/370 - and a second seat
    would have written over it.  A caller that distills several seats names one prefix per seat; the ledger still
    refers to every leaf through the same two knobs (`${L8B2_OUT}` / `${ZB128_L8_OUT}`), which is what
    bank128.hpp:1069-1090 (`knob_ref_shape`) and engine.cu's `resolve_ref` allow.

    `tap_pairs` is the Step 8b-4 fix for the other thing the desk run measured: handing the solver one whole plain
    pass and one whole hinted pass and joining them on `token_pos` matches twelve different questions against each
    other, and the hinted question has also moved up behind the teacher's own text
    (l8b2_distill.py:622 puts the reference in front of the task).  A caller that collected one question per window
    names the pair manifest here instead, and `l8b2_distill.py:tap_pairs_input` joins each pair on the shared task
    suffix; with it, `--tap` / `--tap-target` are not sent at all, so nobody can read a mixed window back in."""
    tap_flags = ["--tap-pairs", str(tap_pairs)] if tap_pairs else ["--tap", tap_a, "--tap-target", tap_b]
    return [solver_python or sys.executable, os.path.join(HERE, "l8b2_distill.py"), "--seat", seat, "--mother-gguf",
            args.mother_gguf, "--rank", str(args.rank)] + tap_flags + ["--make-base",
            "--keep-work", "--out-dir", args.out_dir, "--json-out", json_out, "--model-id-base", "l8b2-pilot",
            "--delta-ledger", delta_ledger or fold_ledger_path(args.out_dir, seat),
            *(["--asset-prefix", str(asset_prefix)] if asset_prefix else []),
            "--base-url", "http://127.0.0.1:%s" % args.port]


def bail(doc, message):
    """Stop the run with a reason, and leave that reason inside the document the person reads."""
    doc["aborted"] = message
    raise SystemExit(message)


def judge(doc):
    """Every promise the pilot makes, answered from its own document; an empty list is the only pass.

    The 2026-12-28 desk run printed `ok: true` with a stage still holding the card, an empty tap_hinted, no distilled
    seat and production 8010 unreachable, because `ok` was written once in `plan()` and never asked again."""
    early = bool(doc.get("aborted"))
    ports = doc.get("ports") or {}
    stage_port, prod_port = ports.get("stage"), ports.get("production")
    problems = []
    if early:
        problems.append("the run stopped early: %s" % doc.get("aborted"))
    for one in doc.get("missing") or []:
        problems.append("a path the pilot needs is not there: %s" % one)
    solver = doc.get("solver_python") or {}
    if not early and not solver.get("path"):
        problems.append("the solver has no interpreter that imports torch and gguf: nothing could be distilled")
    for one in solver.get("problems") or []:
        problems.append("solver python: %s" % one)
    for one in doc.get("binary_problems") or []:
        problems.append(one)
    if (doc.get("park_8010") or {}).get("health_after") == 200:
        problems.append("production %s still answered after TERM" % prod_port)
    for key in ("boot_before", "boot_hinted", "boot_apply"):
        one = doc.get(key)
        if one is None:
            if not early:
                problems.append("%s never ran" % key)
            continue
        if one.get("health") != 200:
            problems.append("%s answered health %s" % (key, one.get("health")))
        if int(one.get("waited_s") or 0) == 0:
            problems.append("%s answered in 0 s: a boot that fast rode on a server that was already there" % key)
        held, logged = int(one.get("launcher_pid") or 0), int(one.get("launcher_pid_log") or 0)
        if held and logged and held != logged:
            problems.append("%s: the launcher reports pid %d and this run holds pid %d, so a killpg would miss it"
                            % (key, logged, held))
    for key in ("before", "hinted_grade", "after"):
        one = doc.get(key)
        if one is None:
            if not early:
                problems.append("%s never ran" % key)
            continue
        if one.get("collect_rc") != 0 or one.get("grade_rc") != 0:
            problems.append("%s: collect rc=%s grade rc=%s" % (key, one.get("collect_rc"), one.get("grade_rc")))
        if one.get("pass_at_1") is None:
            problems.append("%s graded no score" % key)
    stats = doc.get("tap_stats") or {}
    for tag in ("before", "hinted"):
        one = stats.get(tag)
        if one is None:
            if not early:
                problems.append("tap_stats.%s was never counted" % tag)
            continue
        if int(one.get("records_total") or 0) <= 0:
            problems.append("tap_%s holds 0 records: nothing was recorded, so nothing could be distilled" % tag)
        empty = sorted(str(k) for k, v in (one.get("seat_records") or {}).items() if int(v or 0) <= 0)
        if empty:
            problems.append("tap_%s holds no row for seat(s) %s" % (tag, ",".join(empty)))
        for one_problem in one.get("problems") or []:
            problems.append("tap_%s: %s" % (tag, one_problem))
    for one in doc.get("distill") or []:
        if int(one.get("rc") or 0) != 0:
            problems.append("the solver for seat %s returned rc=%s" % (one.get("seat"), one.get("rc")))
        if one.get("encode_rc") != 0:
            problems.append("the solver for seat %s cut no ledger (encode_rc=%s)"
                            % (one.get("seat"), one.get("encode_rc")))
        else:
            # an encode that answers 0 is not an apply: a rank-r delta whose row folds back as nothing (the desk run's
            # rank-1 fit removed 0.0012% and read back coef 0.0) cannot move one token through the reload
            rel = one.get("restoration_rel_l2")
            if rel is not None and float(rel) >= 0.5:
                problems.append("the delta for seat %s reads back as nothing (restoration_rel_l2=%s), so the reload "
                                "had no weight to fold" % (one.get("seat"), rel))
        for crc in one.get("crc_problems") or []:
            problems.append("the delta bank for seat %s fails its CRC: %s" % (one.get("seat"), crc))
    if doc.get("distill") and not any(one.get("encode_rc") == 0 and one.get("ledger") for one in doc["distill"]):
        problems.append("no seat crystallized a ledger, so there was nothing to republish")
    for key in ("apply", "rollback"):
        one = doc.get(key)
        if one is None:
            if not early:
                problems.append("%s never ran" % key)
        elif one.get("http") != 200:
            problems.append("%s answered HTTP %s" % (key, one.get("http")))
    # A 200 from POST /v1/l4/catalog/reload is not a weight moving.  The fold ledger is read once per process
    # (`st.fold_src_done`, engine.cu:1997-1998) and the POST only publishes a new catalog generation
    # (l4_reload.hpp:179-190), so the apply boot's own `l2pf: foldsrc:` line is the only evidence that `fold_apply`
    # (l2_pf.cu:2740, :2752) had a difference to add at all.
    if doc.get("boot_apply") is not None:
        fold = doc.get("apply_fold")
        if not fold:
            problems.append("apply_fold holds nothing, so nothing shows the apply boot was ever handed the delta")
        elif not fold.get("readable"):
            problems.append("apply_fold cannot read %s, so the fold is unproven" % fold.get("log"))
        else:
            for line in fold.get("off_lines") or []:
                problems.append("the tier declined the fold: %s" % line)
            for line in fold.get("refused_lines") or []:
                problems.append("the fold refused a ledger line: %s" % line)
            if int(fold.get("refused_rows") or 0) > 0:
                problems.append("the fold source refused %d row(s)" % int(fold["refused_rows"]))
            if int(fold.get("noted_rows") or 0) <= 0:
                problems.append("the fold source noted 0 row(s) on the apply boot, so fold_apply had nothing to add "
                                "and before/after measured the same weights")
    for key in ("stop_before", "stop_hinted", "stop_stage"):
        if (doc.get(key) or {}).get("port_still_open"):
            problems.append("%s left port %s answering" % (key, stage_port))
    freed = doc.get("stage_freed") or {}
    if freed.get("port_open"):
        problems.append("port %s was still open before the hinted boot" % stage_port)
    if freed.get("free_mib") is not None and int(freed["free_mib"]) < b2.VRAM_FLOOR_MIB:
        problems.append("%s still answers %s MiB free after the stage stopped, and the floor is %s"
                        % (b2.GPU_UUID, freed["free_mib"], b2.VRAM_FLOOR_MIB))
    window = doc.get("solver_window") or {}
    if window.get("port_open"):
        problems.append("port %s was still open when the solver asked for the card" % stage_port)
    if window.get("free_mib") is not None and int(window["free_mib"]) < b2.VRAM_FLOOR_MIB:
        problems.append("%s answers %s MiB free with the stage stopped, and guard 2 will not let the solver "
                        "allocate below %s" % (b2.GPU_UUID, window["free_mib"], b2.VRAM_FLOOR_MIB))
    if not early and not window:
        problems.append("solver_window was never measured, so the distill ran on a card nobody checked")
    cleared = doc.get("stage_port_cleared") or {}
    if cleared.get("health") == 200 or cleared.get("tcp_open"):
        problems.append("stage %s is still serving at the end of the run (health %s)"
                        % (stage_port, cleared.get("health")))
    launch = doc.get("restore_8010_launch") or {}
    if launch and int(launch.get("rc") or 0) != 0:
        problems.append("the %s restarter returned rc=%s" % (prod_port, launch.get("rc")))
    restore = doc.get("restore_8010") or {}
    if restore.get("health") != 200:
        problems.append("production %s answers %s after the pilot" % (prod_port, restore.get("health")))
    for one in doc.get("mother_ro") or []:
        problems.append("the mother moved: %s" % json.dumps(one, ensure_ascii=False, sort_keys=True)[:200])
    if doc.get("ship_md5_after") and doc["ship_md5_after"] != SHIP_MD5_WANTED:
        problems.append("the shipping binary moved to %s" % doc["ship_md5_after"])
    return problems


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def teacher_answers(path):
    """{item id: the answer text} out of a teacher JSONL (the shape tools/l8_teacher.py collect writes)."""
    if not path:
        return {}
    rows, out = read_jsonl(path), {}
    for row in rows:
        text = row.get("content") or row.get("answer") or row.get("text") or ""
        if not text:
            chosen = (row.get("choices") or [{}])[0].get("message") or {}
            text = chosen.get("content") or ""
        key = str(row.get("id") or row.get("item_id") or "")
        if key and text:
            out[key] = text.strip()
    return out


def hinted_items(set_path, answers, out_path):
    """The same questions with a reference solution in front of them: context distillation, no weight moved.

    `l8_teacher.py` puts `--system` in front of every item and the item's own `prompt` after it, so the reference
    rides in the prompt: same id, same grader, a different cache key (prompt_sha hashes the messages)."""
    items = read_jsonl(set_path)
    out, carried = [], 0
    for item in items:
        ref = str(answers.get(str(item.get("id") or "")) or "").strip()
        one = dict(item)
        if ref:
            one["prompt"] = ("Reference solution:\n%s\n\nStudy the reference, then answer the task yourself.\n\n%s"
                             % (ref, item.get("prompt") or ""))
            carried += 1
        out.append(one)
    write_jsonl(out_path, out)
    return out_path, carried


def taps_to_keep(doc, asked=False):
    """Which tap directories the end-of-run sweep must not erase.

    A failing run keeps them: `tap_before` and `tap_hinted` are written by two boots of the stage (six minutes of
    waiting), and the desk run of 2026-12-28 lost 555 + 1,036 recorded rows to a sweep that ran before anybody had
    read them.  `--keep-taps-on-fail` keeps them even when the run passed."""
    return ["tap_before", "tap_hinted"] if (asked or bool(judge(doc))) else []


def sweep_targets(doc, asked, leaves):
    """The scratch leaves the end-of-run sweep erases; the two tap dirs only survive a failure.

    `taps_to_keep` answers what to *keep*, so the sweep has to drop everything else -- the desk run's own mistake
    was a predicate that erased exactly the directories it had been told to keep.  The apply boot's tap is a
    by-product of a stage that had to come back for the reload, so it goes with the banks either way."""
    keep = taps_to_keep(doc, asked)
    return [one for one in leaves
            if one.endswith((".bank128", ".idx", ".safetensors", ".gguf")) or one in ("base", "work", "tap_apply")
            or (one in ("tap_before", "tap_hinted") and one not in keep)]


def fresh_run_scratch(log_path, tap_dir):
    """Cut a boot's own log and tap directory before the stage starts, and answer them back.

    Both are read as if they belonged to the run that is starting: `launcher_pid_from_log` would find an older
    run's `launcher pid=` line, and `tap_stats` would count rows a previous process recorded (the tap opens its
    file `"wb"`, but only for the layers it can answer, so a directory can carry a dead run's leaves).  The desk
    run of 2026-12-28 reported `launcher_pid_log: 2811511` for exactly that reason."""
    parent = os.path.dirname(log_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(log_path, "wb"):
        pass
    if os.path.isdir(tap_dir):
        shutil.rmtree(tap_dir, ignore_errors=True)
    os.makedirs(tap_dir, exist_ok=True)
    return log_path, tap_dir


# -------------------------------------------------------------------------------- tier budget, in rank terms
# `FNX_PF_DELTA_FOLD_MIB` is one reservation that fold_setup() halves (delta_fold.hpp:103-110), so the 128 MiB the
# engine uses when the knob is absent leaves 64 MiB of basis.  One rank term costs 18.75 MiB at this model's width
# (l8b2_distill.py:34), so 64 fits three and a fourth answers Why::BasisOverCap -- while 256, the clamp's ceiling
# (l2_pf.cu), fits six.  Counting the terms is therefore the whole of the sizing rule:
#
#   * one *bundle* (N neighbouring seats forked into one bank, `--rank R`) costs R terms, and
#   * N seats distilled one at a time cost N terms even at rank 1, because each seat writes a bank of its own.
#
# The 2026-12-29 desk run is the second case and it was invisible: six scattered seats at rank 1
# (logs/tmp/s8b15_hot6/run.json) with the default 128 basis, which is why the boot now opens the knob itself.
FOLD_MIB_ENV = "FNX_PF_DELTA_FOLD_MIB"
FOLD_MIB_DEFAULT = 128              # delta_fold.hpp's own reservation when the knob is absent
FOLD_MIB_MAX = 256                  # the clamp l2_pf.cu puts on it, so also the biggest ask
FOLD_MIB_TERM_MIB = 19              # one rank term of basis, 18.75 MiB rounded up (l8b2_distill.py:34)


def fold_terms_capacity(mib):
    """How many rank terms one reservation of `mib` MiB can carry."""
    return max(0, (int(mib) // 2) // FOLD_MIB_TERM_MIB)


def fold_rank_terms(seats, rank=1, bundled=False):
    """The number of basis rank terms this ask needs -- a bundle counts its rank, scattered seats count themselves."""
    rows = max(1, len([one for one in (seats or []) if str(one).strip()]))
    terms = max(1, int(rank or 1))
    return terms if bundled else rows * terms


def fold_mib_for_terms(terms):
    """The knob value that fits `terms`, or 0 to say nothing and keep the engine's own default."""
    try:
        need = int(terms)
    except (TypeError, ValueError):
        return 0
    return 0 if need <= fold_terms_capacity(FOLD_MIB_DEFAULT) else FOLD_MIB_MAX


def fold_mib_choice(terms, environ=None):
    """What to hand the boot for `FNX_PF_DELTA_FOLD_MIB`, and who decided it.

    An explicit knob the operator exported wins over the count -- it is the one place a desk can shrink or widen a
    tier budget without touching the seat list -- but only when it is an integer in 0..256: a value the engine would
    clamp (or refuse to parse) is not a request, so it is ignored and said."""
    env = os.environ if environ is None else environ
    raw = str((env or {}).get(FOLD_MIB_ENV) or "").strip()
    try:
        need = int(terms)
    except (TypeError, ValueError):
        need = 0
    out = {"terms": need, "env_value": raw, "default_mib": FOLD_MIB_DEFAULT, "max_mib": FOLD_MIB_MAX,
           "fits_default": fold_terms_capacity(FOLD_MIB_DEFAULT), "fits_max": fold_terms_capacity(FOLD_MIB_MAX),
           "source": "default", "mib": 0, "why": ""}
    if raw:
        try:
            asked = int(raw)
        except ValueError:
            asked, why = -1, "%s=%r is not an integer" % (FOLD_MIB_ENV, raw)
        else:
            why = ("%s=%d is outside 0..%d, which is all the engine will take" % (FOLD_MIB_ENV, asked, FOLD_MIB_MAX)
                   if not 0 <= asked <= FOLD_MIB_MAX else "")
        if why:
            # refused, and said: the count below decides, but whoever reads run.json has to see that a knob was
            # exported by hand and what was wrong with it
            out["env_rejected"] = why
        else:
            out.update({"mib": asked, "source": "env"})
            return out
    computed = fold_mib_for_terms(need)
    out["mib"] = computed
    out["source"] = "count" if computed else "default"
    if computed:
        out["why"] = ("%d rank terms do not fit %d MiB of basis (%d of them: %d MiB halves to %d MiB at %d MiB a "
                      "term), so the boot opens %d"
                      % (need, FOLD_MIB_DEFAULT, fold_terms_capacity(FOLD_MIB_DEFAULT), FOLD_MIB_DEFAULT,
                         FOLD_MIB_DEFAULT // 2, FOLD_MIB_TERM_MIB, FOLD_MIB_MAX))
    if out.get("env_rejected"):
        out["why"] = "%s, so it is ignored; %s" % (out["env_rejected"],
                                                  out["why"] or "the default stands")
    return out


def boot(port, conf, run_json, log_path, tap_dir, catalog, spec, cap, out_dir="", fold_src="", fold_mib=0):
    """One stage server, in its own session, tap armed.  Answers (proc, env, problem).

    `setsid` alone, never `setsid` *and* `start_new_session`: the latter already makes the child a group leader, so
    util-linux setsid forks and exits, the pid we hold dies at once, and the launcher reparents to init.  The desk run
    of 2026-12-28 did exactly that: `stop()` read "already stopped" while `engine_before.log:65` announced a launcher
    pid we never held, the hinted boot was refused (rc=64, "起動ポート 8002 は既に別のプロセスが LISTEN"), and the
    hinted pass recorded nothing.  Exec'd in place, Popen's pid IS the launcher's pid and the session leader, so one
    killpg reaches the launcher, `server.py` and the engine, and nothing outside this session."""
    env = boot_env(port, conf, run_json, tap_dir, spec, cap, out_dir, catalog, fold_src, fold_mib)
    # "wb", not "ab": the log names the launcher pid this run has to signal, and an append inherits the previous
    # run's announcement along with its dead pid (fresh_run_scratch)
    log_path, tap_dir = fresh_run_scratch(log_path, tap_dir)
    with open(log_path, "wb") as sink:
        proc = subprocess.Popen(["setsid", "bash", LAUNCHER, "--port", str(port), "--l2-gpu", "0",
                                 "--l2-pf", "1", "--l2-dec", "1"], stdout=sink, stderr=subprocess.STDOUT, env=env)
    # The wrapper has to call setsid() and exec the launcher before its group is ours, so this is given a moment; what
    # must never happen is the wrapper *exiting* (util-linux setsid forks when it is already a group leader, which is
    # what `start_new_session=True` used to guarantee) or the group staying somebody else's.
    waited, pgid = 0.0, 0
    while waited < 3.0:
        try:
            pgid = int(os.getpgid(proc.pid))
        except OSError as exc:
            return proc, env, "the launcher I started (pid %d) is already gone: %s" % (proc.pid, exc)
        if pgid == int(proc.pid):
            return proc, env, ""
        if proc.poll() is not None:
            return proc, env, ("the process this run started (pid %d) exited while handing over the session, so the "
                               "launcher is a grandchild that no killpg from here can reach" % proc.pid)
        time.sleep(0.2)
        waited += 0.2
    return proc, env, ("the launcher (pid %d) sits in process group %d, so a killpg would reach processes this run "
                       "did not start" % (proc.pid, pgid))


def boot_env(port, conf, run_json, tap_dir, spec, cap, out_dir, catalog="", fold_src="", fold_mib=0):
    """The environment one stage boot answers with, spelled once so a plan and a run cannot drift apart.

    Three doors have to be open together for the apply to be an apply, and every one of them was shut on the
    2026-12-28 desk run's POST:

      * FNX_L4_CATALOG  -- `l4cat::armed()` is "the knob is not empty" (l4_catalog.hpp:66-71), and
        `reload_armed()` is that AND FNX_L4_CATALOG_RELOAD (l4_catalog.hpp:651-655).  With the catalog unset the
        engine never prints `l4_reload=1` (sfnx.cpp:1660-1662), the service refuses before the engine hears the ask
        (server.py:5852-5856, :5877-5879) and the endpoint answers 400 with no engine line at all.
      * FNX_PF_DELTA_FOLD plus FNX_PF_DELTA_SWAP -- `l2_pf.cu:841-846` turns the fold off by itself ("a difference
        nobody has written down has nothing to be added onto") without the swap, and `fold_apply` is the only place a
        LOWRANK_DELTA reaches a token (l2_pf.cu:2740, :2752).
      * FNX_PF_DELTA_FOLD_SEAT -- and this is the one the 2026-12-29 desk run was missing.  `fold_plan()` used to ask
        for a row the pass *streams*, and a 19-48 token prompt streams nothing: the Step 3 run prints
        "3060 experts to card 2 (3060 resident, 0 streamed" beside its 4-row and 62-row passes
        (logs/tmp/gatec_step1/run/20261222-133005/s3bon/strata-tp.log:160,171).  The hot seat answered on the tier
        1,104 times in one window and its difference rode 0 times (logs/tmp/s8b3_online/run.json).  With the door
        open a seat the arena holds folds onto the base it is already standing on -- the plan still checks that
        base's digest against the bank before it adds anything (l2_pf.cu's arena_base_holds).
      * L8B2_OUT / ZB128_L8_OUT -- the fold ledger and the delta manifest name their banks `${L8B2_OUT}/...` and
        `${ZB128_L8_OUT}/...`, and `bank128::resolve_ref` (bank128.hpp:1093-1108) reads exactly those names.

    `fold_src` is empty for the before and the hinted boot on purpose: those two passes are the mother answering
    with nothing added, so the engine keeps the byte-for-byte default shape (no foldsrc line, no lease, no word).
    """
    env = {"STRATA_TP_HOME": STAGE, "STRATA_TP_CONF": conf, "STRATA_TP_PORT": str(port),
           "STRATA_TP_RUN_JSON": run_json, "STRATA_TP_LOAD_TRACE": "1",
           "FNX_TAP_SPEC": spec, "FNX_TAP_OUT": tap_dir, "FNX_TAP_MAX_SAMPLES": str(cap),
           "FNX_L4_CATALOG_RELOAD": "1", "FNX_L4_CATALOG_RELOAD_ALLOW_LIST": "1"}
    if catalog:
        env["FNX_L4_CATALOG"] = catalog
    if out_dir:
        env["L8B2_OUT"] = out_dir                        # the delta bank, and the manifest's nvme tier
        env["ZB128_L8_OUT"] = os.path.join(out_dir, "base")   # the identity base bank the delta adds itself onto
        env["ZB128_HDD"] = out_dir                       # the manifest's hdd tier (l8b2_distill.py:819 sets the same)
    if fold_src:
        env.update({"FNX_PF_DELTA_SWAP": "1", "FNX_PF_DELTA_FOLD": "1", "FNX_PF_DELTA_FOLD_SRC": fold_src,
                    "FNX_PF_DELTA_FOLD_SEAT": "1"})   # short prompts stream nothing: fold the seat where it stands
        # A fold that is armed but says nothing about its budget gets the engine's own 128, and 128 is only ever
        # enough for three rank terms: the caller's number wins, and when it named none this function counts them
        # from the seat list itself (fold_mib_choice).  With no fold_src the knob is not written at all, which is how
        # the shipping run keeps delta_fold.hpp's own split.
        fold_mib = int(fold_mib or 0) or fold_mib_choice(fold_rank_terms(str(spec).split(","))).get("mib", 0)
    if fold_mib:
        # `FNX_PF_DELTA_FOLD_MIB` is the whole reservation and fold_setup() splits it in two (delta_fold.hpp:103-110),
        # so the default 128 leaves 64 MiB for basis: three rank terms at this model's width, and a fourth answers
        # Why::BasisOverCap.  256 holds six and is the clamp's ceiling -- which is also why 256 is the biggest ask.
        env[FOLD_MIB_ENV] = str(int(fold_mib))
    return env


def fold_ledger_path(out_dir, seat):
    """The fold ledger one seat's solver writes (the solver's default is one shared leaf; a pilot that distills
    several seats names one per seat, or the second seat overwrites the first)."""
    return os.path.join(out_dir, "graduates_%s.txt" % str(seat).replace(":", "_"))


def fold_source_path(out_dir):
    return os.path.join(out_dir, "fold_source_l8b2.txt")


def combine_fold_ledgers(paths, out_path):
    """One FNX_PF_DELTA_FOLD_SRC out of the per-seat ledgers: delta_fold::load_src() reads a single file
    (delta_fold.hpp:900-903), and the solver answers one seat per call.  Comments are dropped -- the engine's own
    reader skips them (plans/fold_source_step3b.txt carries four), and a joined file with one header says more."""
    lines = ["# Step 8b-2 fold source for FNX_PF_DELTA_FOLD_SRC: the seat ledgers joined, one line per seat.",
             "# bank= / base= stay ${NAME} refs (bank128.hpp:1093-1108); the boot exports L8B2_OUT and ZB128_L8_OUT."]
    kept = []
    for one in paths:
        if not one or not os.path.exists(one):
            continue
        with open(one, encoding="utf-8") as fh:
            for line in fh:
                text = line.strip()
                if text and not text.startswith("#"):
                    lines.append(text)
                    kept.append(one)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return out_path, kept


def log_bytes(path):
    """Where a boot starts in a log every boot appends to (run_strata_tp.sh:813 names
    dirname(STRATA_TP_RUN_JSON)/strata-tp.log), so a needle can be matched against this boot's lines only."""
    try:
        return int(os.path.getsize(path))
    except OSError:
        return 0


def engine_lines(path, start, needles=("l8tap",), limit=80):
    """The lines one boot added to the engine's shared log -- which is the only way to tell this run's
    `l8tap: ... answers on a card` from a previous run's."""
    try:
        with open(path, "rb") as fh:
            fh.seek(max(0, int(start)))
            raw = fh.read(8 * 1024 * 1024).decode("utf-8", "replace")
    except OSError:
        return []
    hit = [one for one in raw.splitlines() if any(w in one for w in needles)]
    return hit[-int(limit):]


def fold_evidence(path, start):
    """What the engine itself said about the delta while the apply boot loaded.

    The reload POST answers 200 whatever the tier was told, because the fold ledger is read once per process
    (`st.fold_src_done`, engine.cu:1997-1998) and the POST only publishes a new catalog generation
    (l4_reload.hpp:179-190).  So `fnx: l2pf: foldsrc:` (engine.cu:2293-2300) is the line that says whether
    `fold_apply` (l2_pf.cu:2740, :2752) had a difference to add at all, and `fnx: l2pf: fold: off (` (l2_pf.cu:842-850)
    is the tier declining the whole optimization.  Both are read out of the boot's own window in the log."""
    out = {"log": path, "readable": os.path.exists(path), "window": [], "noted_rows": None, "refused_rows": None,
           "off_lines": [], "refused_lines": []}
    for line in engine_lines(path, start, ("l2pf: foldsrc", "l2pf: fold:", "l4delta", "l4cat:"), 120):
        out["window"].append(line)
        if "l2pf: fold: off (" in line or "l2pf: foldsrc: off" in line:
            out["off_lines"].append(line)
        if "foldsrc: line " in line:
            out["refused_lines"].append(line)
        found = re.search(r"(\d+) streamed row\(s\) noted as a base plus a difference, (\d+) refused", line)
        if found:
            out["noted_rows"] = int(found.group(1))
            out["refused_rows"] = int(found.group(2))
        if "names no row" in line:
            out["off_lines"].append(line)
    return out


def stop(proc, port=0, run_jsons=()):
    """TERM the session this run started, then prove the port closed.  Answers a dict, never a bare word.

    The launcher stops its own tree on TERM (`run_strata_tp.sh:1145-1170`), so the signal is the normal path; the net
    below is for the case that cost a desk run -- a stage whose pid we lost.  A sweep happens only for a process whose
    command line names one of *this* run's run.json leaves, which no other server on the box carries."""
    how, killed = "no stage process", []
    if proc is not None and proc.poll() is None:
        how = "term"
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except OSError as exc:
            how = "killpg refused: %s" % exc
        for _ in range(120):
            if proc.poll() is not None:
                how = "stopped"
                break
            time.sleep(1)
        if how == "term":
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                pass
            how = "killed"
    open_now, waited = wait_port_closed(port, 30) if port else (False, 0.0)
    if open_now and run_jsons:
        for pid in owned_pids(run_jsons):
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
                killed.append(int(pid))
            except OSError:
                pass
        open_now, more = wait_port_closed(port, 60)
        waited += more
        if open_now:
            for pid in owned_pids(run_jsons):
                try:
                    os.killpg(os.getpgid(pid), signal.SIGKILL)
                except OSError:
                    pass
            open_now, more = wait_port_closed(port, 30)
            waited += more
    if proc is not None and proc.poll() is None:
        how = "still running"
    return {"how": how, "launcher_pid": (int(proc.pid) if proc is not None else 0), "killed_pids": killed,
            "port_still_open": bool(open_now), "waited_s": int(waited)}


def ask_grade(port, set_path, out_dir, tag, max_tokens, reasoning):
    """collect + grade through tools/l8_teacher.py, which owns the sandbox checks and the cache key."""
    resp = os.path.join(out_dir, "resp_%s.jsonl" % tag)
    grade = os.path.join(out_dir, "grade_%s.json" % tag)
    url = "http://127.0.0.1:%s" % port
    collect = [sys.executable, os.path.join(HERE, "l8_teacher.py"), "collect", "--set", set_path,
               "--role", "mother", "--base-url", url, "--max-tokens", str(max_tokens), "--out", resp]
    if reasoning:
        collect += ["--reasoning-effort", reasoning]
    clines, crc = sh(collect, timeout=7200.0)
    glines, grc = sh([sys.executable, os.path.join(HERE, "l8_teacher.py"), "grade", "--set", set_path,
                      "--responses", resp, "--json-out", grade], timeout=900.0)
    doc = kc.load_json(grade)[0] if os.path.exists(grade) else None
    rows = (doc or {}).get("rows") or []
    return {"tag": tag, "collect_rc": crc, "grade_rc": grc, "responses": resp, "grade": grade,
            "pass_at_1": (doc or {}).get("pass_at_1"), "passed": (doc or {}).get("passed"),
            "broken": (doc or {}).get("broken"), "answered": (doc or {}).get("answered"),
            "ok_ids": sorted(str(one.get("id") or "") for one in rows if one.get("ok")),
            "sha_responses": md5_of(resp) if os.path.exists(resp) else "", "tail": (glines or clines)[-3:]}


def plan(args, solver=None):
    """The whole run as one document, before anything is started.  `solver` is the probed interpreter, so the
    printed command and the command that runs cannot drift apart (distill_argv takes it as argv[0])."""
    seats = [s.strip() for s in str(args.seat).split(",") if s.strip()]
    tap_a, tap_b = os.path.join(args.out_dir, "tap_before"), os.path.join(args.out_dir, "tap_hinted")
    tap_c = os.path.join(args.out_dir, "tap_apply")
    conf = os.path.join(args.out_dir, os.path.basename(args.conf))
    coding_hinted = os.path.join(args.out_dir, "l8_bench_coding_hinted.jsonl")
    fold_src = fold_source_path(args.out_dir)
    run_c_json = os.path.join(args.out_dir, "run_apply.json")
    return {
        "stage": "8b-2.pilot",
        "guards": {"uuid": b2.GPU_UUID, "free_mib_floor": b2.VRAM_FLOOR_MIB, "fraction": b2.MEM_FRACTION,
                   "peak_budget_mib": b2.PEAK_BUDGET_MIB},
        "ports": {"production": args.prod_port, "stage": args.port},
        "seats": seats,
        "solver_python_wanted": (solver or {}).get("path", ""),
        "taps_kept_on_failure": True,          # taps_to_keep(): a failing run's tap dirs survive the sweep
        "solver_window": "the hinted stage stops, every seat is distilled in the freed VRAM (guard 2 needs %s MiB"
                         " free and a booted stage leaves a few hundred), then the stage boots a third time so the"
                         " reload and the answers after it are measured on one live server" % b2.VRAM_FLOOR_MIB,
        "paths": {"stage_bin": STAGE_BIN, "ship_bin": SHIP_BIN, "launcher": LAUNCHER, "prod_conf": args.conf,
                  "conf_copy": conf, "coding_set": CODING_SET, "coding_hinted": coding_hinted,
                  "teacher_cache": args.teacher_cache or "(none: --allow-self-hint or the synthetic target)",
                  "draft_vocab": DRAFT_VOCAB, "out_dir": args.out_dir, "tap_before": tap_a, "tap_hinted": tap_b,
                  "tap_apply": tap_c,
                  "fold_source": fold_src,
                  "engine_log": os.path.join(args.out_dir, "strata-tp.log"),
                  "engine_logs": [os.path.join(args.out_dir, "engine_before.log"),
                                  os.path.join(args.out_dir, "engine_hinted.log"),
                                  os.path.join(args.out_dir, "engine_apply.log")]},
        "commands": {
            "park_8010": "kill -TERM -$(ps -o pgid= %s | tr -d ' ')" % args.prod_port,
            "boot": ["setsid", "bash", LAUNCHER, "--port", str(args.port), "--l2-gpu", "0", "--l2-pf", "1",
                     "--l2-dec", "1"],
            # what the third boot -- the one the reload lands on -- is handed: the catalog that arms the reload door,
            # the fold trio that lets the tier add the delta at all, and the two knobs the ledgers name
            "boot_apply_env": boot_env(args.port, conf, run_c_json, tap_c, args.seat, args.tap_cap, args.out_dir,
                                       "<delta-ledgers>", fold_src),
            "apply_contract": "the delta joins at that boot (delta_fold reads its ledger once per process,"
                              " engine.cu:1997-1998); the POST re-reads the same ledgers between the windows and"
                              ' {"manifests": null} rolls back to exactly that list, which is the 4 ms no-stop'
                              " round trip this pilot is allowed to claim",
            "before": [sys.executable, os.path.join(HERE, "l8_teacher.py"), "collect", "--set", CODING_SET,
                       "--role", "mother", "--base-url", "http://127.0.0.1:%s" % args.port],
            "distill": distill_argv("<one seat>", args, tap_a, tap_b,
                                    os.path.join(args.out_dir, "distill_one_seat.json"),
                                    (solver or {}).get("path", "")),
            # the placeholder carries no space, because a reload list is one long ':'-joined word
            # (l8_contract.reload_request:560-580 refuses anything with whitespace in it)
            "apply": kc.republish_command("http://127.0.0.1:%s" % args.port, "<delta-ledgers>"),
            "rollback": kc.republish_command("http://127.0.0.1:%s" % args.port, None),
            "restore_8010": ["bash", PROD_RESTART, "--daemon"]},
        "ok": True,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Step 8b-2's one-command desk pilot: does a delta change an answer?")
    ap.add_argument("--seat", default="24:370", help="one seat, or a comma list (tap takes them all)")
    ap.add_argument("--mother-gguf", dest="mother_gguf", default=MOTHER_DEFAULT)
    ap.add_argument("--out-dir", dest="out_dir", default=os.path.join(WORK, "logs", "tmp", "s8b2_pilot"))
    ap.add_argument("--conf", default=PROD_CONF, help="copied next to the run; the production conf is never edited")
    ap.add_argument("--catalog", default=os.environ.get("GATEC_S8B1_CATALOG", ""),
                    help="the FNX_L4_CATALOG list the apply boot starts with; '' names the delta ledgers the solver "
                         "crystallized, which is what arms the reload door (an empty catalog leaves the endpoint "
                         "refusing every ask, server.py:5852-5856)")
    ap.add_argument("--teacher-cache", dest="teacher_cache", default=os.environ.get("GATEC_S8B1_TEACHER_CACHE", ""),
                    help="a JSONL of teacher answers to put in front of the hinted pass")
    ap.add_argument("--allow-self-hint", dest="self_hint", action="store_true",
                    help="no teacher JSONL: reference the before-pass answers that actually graded correct")
    ap.add_argument("--solver-python", dest="solver_python", default=os.environ.get(SOLVER_ENV, ""),
                    help="the interpreter that carries torch and gguf for l8b2_distill.py; empty probes for one "
                         "(the probe empties CUDA_VISIBLE_DEVICES, so trying one never touches a card)")
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--tap-cap", dest="tap_cap", type=int, default=2048)
    ap.add_argument("--max-tokens", dest="max_tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", dest="reasoning", default="none")
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--prod-port", dest="prod_port", type=int, default=8010)
    ap.add_argument("--boot-wait", dest="boot_wait", type=int, default=1500)
    ap.add_argument("--restore-wait", dest="restore_wait", type=int, default=240,
                    help="how long to wait for 8010 to come back; a stuck card needs the log tail, not 30 minutes")
    ap.add_argument("--keep", action="store_true", help="leave the scratch (banks, staging, tap files) in place")
    ap.add_argument("--keep-taps-on-fail", dest="keep_taps_on_fail", action="store_true",
                    help="keep tap_before / tap_hinted even when the run passed (a failing run keeps them anyway)")
    ap.add_argument("--json-out", dest="json_out", default="")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    args = ap.parse_args(argv)

    started = time.time()
    solver = resolve_solver_python(args.solver_python)
    doc = plan(args, solver)
    doc["solver_python"] = solver
    log("solver python: %s%s" % (solver.get("path") or "(none)", " " + str(solver.get("torch"))[:60]
                                 if solver.get("path") else ""))
    doc["dry_run"] = bool(args.dry_run)
    seats = [s.strip() for s in str(args.seat).split(",") if s.strip()]
    run_a_json = os.path.join(args.out_dir, "run_before.json")      # written by the launcher, and the only name
    run_b_json = os.path.join(args.out_dir, "run_hinted.json")      # this run may be swept by -- nothing else has it
    run_c_json = os.path.join(args.out_dir, "run_apply.json")       # the third boot: the one the reload lands on
    # the engine's own leaf: run_strata_tp.sh:813 writes "log" as dirname(STRATA_TP_RUN_JSON)/strata-tp.log, so all
    # three boots of this run append to one file.  Each boot's own window starts where the last one ended, which is
    # the only way to tell this run's `l8tap:` / `l2pf: foldsrc:` lines from a previous run's.
    engine_log = os.path.join(args.out_dir, "strata-tp.log")
    fold_src = fold_source_path(args.out_dir)

    need = [("stage binary", STAGE_BIN), ("launcher", LAUNCHER), ("production restarter", PROD_RESTART),
            ("production conf", args.conf), ("coding set", CODING_SET), ("mother shard", args.mother_gguf)]
    doc["missing"] = [label for label, path in need if not os.path.exists(path)]
    doc["binaries"] = {"stage_md5": md5_of(STAGE_BIN), "stage_md5_wanted": STAGE_MD5_WANTED,
                       "ship_md5": md5_of(SHIP_BIN), "ship_md5_wanted": SHIP_MD5_WANTED}
    doc["binary_problems"] = []
    if doc["binaries"]["stage_md5"] != STAGE_MD5_WANTED:
        doc["binary_problems"].append("the stage binary is %s, not the tap build %s"
                                      % (doc["binaries"]["stage_md5"] or "?", STAGE_MD5_WANTED))
    if doc["binaries"]["ship_md5"] != SHIP_MD5_WANTED:
        doc["binary_problems"].append("the shipping binary moved: %s, not %s"
                                      % (doc["binaries"]["ship_md5"] or "?", SHIP_MD5_WANTED))

    shards = lf.resolve_mother_shards(args.mother_gguf) if os.path.exists(args.mother_gguf) else []
    doc["mother_shards"] = [os.path.basename(p) for p in shards]
    before_mother = kc.snapshot_paths(shards) if shards else []

    if args.dry_run:
        log("--dry-run: nothing is started, nothing is written")
        dry = list(doc["missing"]) + list(doc["binary_problems"]) + list(solver.get("problems") or [])
        if not solver.get("path"):
            dry.append("the solver has no interpreter that imports torch and gguf: name one with --solver-python")
        doc["dry_run_problems"] = dry
        doc["ok"] = not dry
        # an explicit --json-out is the person's own path, not the run's scratch: the plan is worth keeping next to
        # the command that will be run, and writing it neither starts a port nor creates out_dir
        if args.json_out:
            kc.dump_json(args.json_out, doc)
        for one in dry:
            log("dry-run problem: %s" % one)
        print(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True))
        return 0 if not dry else 1

    os.makedirs(args.out_dir, exist_ok=True)
    proc = None
    parked = None
    try:
        # 0  the same three guards the solver runs, answered before the production server is touched
        free = b2.free_vram_mib()
        doc["guards"]["free_mib_before"] = free
        if free < b2.VRAM_FLOOR_MIB:
            bail(doc, "guard: %s answers %s MiB free and the floor is %s -- nothing is stopped"
                 % (b2.GPU_UUID, free, b2.VRAM_FLOOR_MIB))
        # 1  park the production port
        pid = 0
        if os.path.exists(PROD_PID):
            try:
                pid = int(open(PROD_PID, encoding="utf-8").read().strip())
            except ValueError:
                pid = 0
        if health(args.prod_port) == 200:
            if not pid:
                bail(doc, "8010 answers but %s names no pid: refusing to park a server I cannot identify" % PROD_PID)
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            code, waited = wait_health(args.prod_port, False, 180)
            parked = {"pid": pid, "health_after": code, "waited_s": waited}
            doc["park_8010"] = parked
            if code == 200:
                bail(doc, "8010 still answers after TERM; the pilot stops before it boots a second server")
        else:
            doc["park_8010"] = {"why": "8010 was not answering before this run"}

        # 2  the stage's conf is a copy; the production one keeps its bytes
        conf = os.path.join(args.out_dir, os.path.basename(args.conf))
        subprocess.run(["cp", args.conf, conf], check=True, timeout=60)
        doc["conf_copy"] = {"from": args.conf, "to": conf}

        # 3  before: no hint, and the tap writes this seat's rows
        tap_a = os.path.join(args.out_dir, "tap_before")
        log_a = os.path.join(args.out_dir, "engine_before.log")
        tp_a = log_bytes(engine_log)
        proc, env, why = boot(args.port, conf, run_a_json, log_a, tap_a, args.catalog, args.seat, args.tap_cap,
                              args.out_dir)
        code, waited = wait_health(args.port, True, args.boot_wait)
        doc["boot_before"] = {"health": code, "waited_s": waited, "launcher_pid": int(proc.pid),
                              "launcher_pid_log": launcher_pid_from_log(log_a), "env": env,
                              "engine_lines": engine_lines(engine_log, tp_a)}
        if why:
            bail(doc, why)
        if code != 200:
            bail(doc, "stage %d did not answer /health (see %s)" % (args.port, log_a))
        doc["before"] = ask_grade(args.port, CODING_SET, args.out_dir, "before", args.max_tokens, args.reasoning)
        doc["tap_stats"] = {"before": tap_stats(tap_a, seats)}

        # 4  teacher pass, on a fresh process so the tap file separates
        answers = teacher_answers(args.teacher_cache)
        if not answers and args.self_hint:
            resp = doc["before"]["responses"]
            ok = set(doc["before"].get("ok_ids") or [])
            for row in (read_jsonl(resp) if os.path.exists(resp) else []):
                text = (row.get("content") or "").strip()
                if str(row.get("id") or "") in ok and text:
                    answers[str(row.get("id") or "")] = text
        if not answers:
            bail(doc, "no teacher reference to distill from: pass --teacher-cache FILE or --allow-self-hint")
        set_hinted, carried = hinted_items(CODING_SET, answers, os.path.join(args.out_dir,
                                                                             "l8_bench_coding_hinted.jsonl"))
        doc["hinted_set"] = {"path": set_hinted, "items_with_a_reference": carried, "items": len(read_jsonl(set_hinted))}
        doc["stop_before"] = stop(proc, args.port, (run_a_json, run_b_json))
        proc = None
        open_now, open_waited = wait_port_closed(args.port, 60)
        free_after = b2.free_vram_mib()
        doc["stage_freed"] = {"port_open": open_now, "waited_s": int(open_waited), "free_mib": free_after,
                              "free_mib_floor": b2.VRAM_FLOOR_MIB}
        if open_now:
            bail(doc, "port %d still answers after stop_before (%s): the hinted pass would ride on the survivor and "
                      "record nothing" % (args.port, json.dumps(doc["stop_before"], sort_keys=True)))
        if free_after is not None and free_after < b2.VRAM_FLOOR_MIB:
            bail(doc, "%s answers %s MiB free after stopping the stage and the floor is %s, so the solver would be "
                      "refused before it could distill anything" % (b2.GPU_UUID, free_after, b2.VRAM_FLOOR_MIB))
        tap_b = os.path.join(args.out_dir, "tap_hinted")
        log_b = os.path.join(args.out_dir, "engine_hinted.log")
        tp_b = log_bytes(engine_log)
        proc, env, why = boot(args.port, conf, run_b_json, log_b, tap_b, args.catalog, args.seat, args.tap_cap,
                              args.out_dir)
        code, waited = wait_health(args.port, True, args.boot_wait)
        doc["boot_hinted"] = {"health": code, "waited_s": waited, "launcher_pid": int(proc.pid),
                              "launcher_pid_log": launcher_pid_from_log(log_b),
                              "engine_lines": engine_lines(engine_log, tp_b)}
        if why:
            bail(doc, why)
        if code != 200:
            bail(doc, "stage %d did not answer for the hinted pass (see %s)" % (args.port, log_b))
        doc["hinted_grade"] = ask_grade(args.port, set_hinted, args.out_dir, "hinted", args.max_tokens,
                                        args.reasoning)
        doc["tap_files"] = {"before": sorted(os.listdir(tap_a)) if os.path.isdir(tap_a) else [],
                            "hinted": sorted(os.listdir(tap_b)) if os.path.isdir(tap_b) else []}
        doc["tap_stats"] = {"before": tap_stats(tap_a, seats), "hinted": tap_stats(tap_b, seats)}

        # 5  the solver needs the card the stage is standing on.  Guard 2 wants 1,536 MiB free and a booted stage
        #     leaves a few hundred, so the hinted stage stops, every seat is distilled inside that window, and the
        #     stage comes back for the apply -- the reload itself stays restart-free (step 7).
        doc["stop_hinted"] = stop(proc, args.port, (run_a_json, run_b_json, run_c_json))
        proc = None
        open_now, open_waited = wait_port_closed(args.port, 60)
        free_for_solver = b2.free_vram_mib()
        doc["solver_window"] = {"port_open": open_now, "waited_s": int(open_waited), "free_mib": free_for_solver,
                                "free_mib_floor": b2.VRAM_FLOOR_MIB}
        if open_now:
            bail(doc, "port %d still answers after the hinted stage stopped (%s), so guard 2 would refuse the solver "
                      "before it read a single weight" % (args.port, json.dumps(doc["stop_hinted"], sort_keys=True)))
        if free_for_solver is not None and free_for_solver < b2.VRAM_FLOOR_MIB:
            bail(doc, "%s answers %s MiB free with the stage stopped and guard 2's floor is %s, so no seat can be "
                      "distilled: the pilot stops here and keeps both taps"
                 % (b2.GPU_UUID, free_for_solver, b2.VRAM_FLOOR_MIB))
        doc["distill"] = []
        for seat in seats:
            js = os.path.join(args.out_dir, "distill_%s.json" % seat.replace(":", "_"))
            if not solver.get("path"):
                # an unresolved interpreter is not a seat that failed: name it, keep the taps, distill nothing
                doc["distill"].append({"seat": seat, "rc": 127, "solver_python": "",
                                       "tail": ["no interpreter on this box imports torch and gguf, so there is no"
                                                " solver to run: name one with --solver-python"]})
                continue
            lines, rc = sh(distill_argv(seat, args, tap_a, tap_b, js, solver["path"]), timeout=7200.0)
            one = kc.load_json(js)[0] if os.path.exists(js) else None
            d = (one or {}).get("distilled") or {}
            c = (one or {}).get("crystallized") or {}
            pairs = (one or {}).get("tap") or {}
            doc["distill"].append({"seat": seat, "rc": rc, "solver_python": solver.get("path", ""),
                                   "fold_ledger": fold_ledger_path(args.out_dir, seat),
                                   "before_mse": d.get("before_mse"),
                                   "after_mse": d.get("after_mse"), "removed_pct": d.get("removed_pct"),
                                   "seconds": d.get("seconds"), "peak_reserved_mib": d.get("peak_reserved_mib"),
                                   "card_used_delta_mib": d.get("card_used_delta_mib"),
                                   "tap_rows_used": pairs.get("rows_used"), "tap_pre_cards": pairs.get("pre_cards"),
                                   "tap_target_cards": pairs.get("target_cards"),
                                   "tap_problems": pairs.get("problems"),
                                   "encode_rc": c.get("encode_rc"), "ledger": c.get("ledger"),
                                   "crc_problems": c.get("crc_problems"),
                                   "restoration_rel_l2": c.get("restoration_rel_l2"), "tail": lines[-3:]})
        ledgers = [str(one.get("ledger")) for one in doc["distill"] if one.get("encode_rc") == 0 and one.get("ledger")]
        if not ledgers:
            bail(doc, "no seat crystallized a ledger, so there is nothing to republish")

        # 7  the stage comes back for the apply, so the POST and the answers after it are measured on one live server
        log_c = os.path.join(args.out_dir, "engine_apply.log")
        tap_c = os.path.join(args.out_dir, "tap_apply")
        # one FNX_PF_DELTA_FOLD_SRC for the whole stage: delta_fold::load_src() reads a single file
        # (delta_fold.hpp:900-903), and the solver answers one seat per call.
        fold_src, fold_kept = combine_fold_ledgers([one.get("fold_ledger") for one in doc["distill"]
                                                    if one.get("encode_rc") == 0], fold_src)
        doc["fold_source"] = {"path": fold_src, "ledgers": fold_kept}
        if len(fold_kept) != len(ledgers):
            bail(doc, "%d seat(s) crystallized a ledger and %d left a fold line, so a weight was distilled and then "
                      "never handed to the tier" % (len(ledgers), len(fold_kept)))
        # The reload door has two gates: FNX_L4_CATALOG_RELOAD *and* a non-empty FNX_L4_CATALOG
        # (l4_catalog.hpp:66-71 armed(), :651-655 reload_armed()).  With the catalog unset the engine never prints
        # `l4_reload=1` (sfnx.cpp:1660-1662), the service refuses before the engine hears the ask (server.py:5852-5856,
        # :5877-5879) and the POST answers 400 with not one engine line in the log -- the desk run of 2026-12-28.  So
        # the apply boot starts WITH the delta ledgers, the POST re-reads that same list, and `manifests: null` rolls
        # back to exactly it.  The delta itself joins at this boot: the fold ledger is read once per process
        # (engine.cu:1997-1998), so the POST cannot be the application boundary and is not claimed to be one.
        catalog_c = args.catalog or ":".join(os.path.abspath(one) for one in ledgers)
        tp_c = log_bytes(engine_log)
        proc, env, why = boot(args.port, conf, run_c_json, log_c, tap_c, catalog_c, args.seat, args.tap_cap,
                              args.out_dir, fold_src)
        code, waited = wait_health(args.port, True, args.boot_wait)
        doc["boot_apply"] = {"health": code, "waited_s": waited, "launcher_pid": int(proc.pid),
                             "launcher_pid_log": launcher_pid_from_log(log_c), "env": env,
                             "catalog": catalog_c, "fold_source": fold_src,
                             "engine_lines": engine_lines(engine_log, tp_c)}
        doc["apply_fold"] = fold_evidence(engine_log, tp_c)
        if why:
            bail(doc, why)
        if code != 200:
            bail(doc, "stage %d did not answer for the apply (see %s)" % (args.port, log_c))

        # 8  apply: one POST, no stop, timed
        body, why = kc.reload_request(":".join(os.path.abspath(p) for p in ledgers))
        if body is None:
            bail(doc, "the reload body is refused: %s" % why)
        code, got, ms = http_json("http://127.0.0.1:%s/v1/l4/catalog/reload" % args.port, body, timeout=600.0)
        status_code, status_doc, _ = http_json("http://127.0.0.1:%s/v1/l2/status" % args.port, timeout=20.0)
        doc["apply"] = {"http": code, "reload_ms": ms, "ledgers": ledgers, "answer": got,
                        "l2_status_http": status_code, "l2_status_keys": sorted(status_doc) if isinstance(
                            status_doc, dict) else str(status_doc)[:200]}
        if code != 200:
            bail(doc, "the reload did not land (HTTP %s): %s" % (code, json.dumps(got)[:400]))

        # 9  after: the same questions, the same sampling, no hint
        doc["after"] = ask_grade(args.port, CODING_SET, args.out_dir, "after", args.max_tokens, args.reasoning)
        b, a = doc["before"].get("pass_at_1"), doc["after"].get("pass_at_1")
        doc["verdict"] = {"coding_before": b, "coding_after": a,
                          "delta_pass_at_1": (None if (b is None or a is None) else round(a - b, 6)),
                          "improved": (a is not None and b is not None and a > b),
                          "answers_changed": bool(doc["before"].get("sha_responses")
                                                  and doc["before"].get("sha_responses")
                                                  != doc["after"].get("sha_responses"))}

        # 10  roll back the catalog before anything else stops
        rb, _ = kc.reload_request(None)
        code, got, ms = http_json("http://127.0.0.1:%s/v1/l4/catalog/reload" % args.port, rb, timeout=600.0)
        doc["rollback"] = {"http": code, "reload_ms": ms, "answer": got}
    finally:
        doc["stop_stage"] = stop(proc, args.port, (run_a_json, run_b_json, run_c_json))
        code, waited = wait_health(args.port, False, 180)
        open_now, open_waited = wait_port_closed(args.port, 30)
        doc["stage_port_cleared"] = {"health": code, "waited_s": waited, "tcp_open": open_now,
                                     "waited_tcp_s": int(open_waited)}
        if parked is not None or health(args.prod_port) != 200:
            lines, rc = sh(["bash", PROD_RESTART, "--daemon"], timeout=180.0)
            doc["restore_8010_launch"] = {"rc": rc, "tail": lines[-3:]}
        else:
            doc["restore_8010_launch"] = {"rc": 0, "tail": ["8010 was never parked, so nothing had to be restarted"]}
        code, waited = wait_health(args.prod_port, True, args.restore_wait)
        doc["restore_8010"] = {"health": code, "waited_s": waited}
        if code != 200:
            doc["restore_8010"]["prod_log_tail"] = tail_file(PROD_LOG, 40)
        doc["mother_ro"] = kc.verify_unchanged(before_mother, kc.snapshot_paths(shards)) if shards else []
        doc["ship_md5_after"] = md5_of(SHIP_BIN)
        doc["taps_kept"] = taps_to_keep(doc, args.keep_taps_on_fail)
        if not args.keep and os.path.isdir(args.out_dir):
            for leaf in sweep_targets(doc, args.keep_taps_on_fail, os.listdir(args.out_dir)):
                try:
                    subprocess.run(["rm", "-rf", os.path.join(args.out_dir, leaf)], check=False, timeout=300)
                except Exception:                                   # noqa: BLE001
                    pass
            doc["swept"] = True
        doc["problems"] = judge(doc)
        doc["ok"] = not doc["problems"]
        doc["took_s"] = round(time.time() - started, 1)
        if args.json_out:
            kc.dump_json(args.json_out, doc)
        for one in doc["problems"]:
            log("problem: %s" % one)
        print(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True))
    return 0 if doc["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
