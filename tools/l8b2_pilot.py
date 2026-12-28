#!/usr/bin/env python3
"""l8b2_pilot.py -- one command at a desk: does a learned LOWRANK_DELTA actually move an answer?

8b-1's fork moved bytes and changed nothing (alpha = 0, tools/l8_fork.py).  tools/l8b2_distill.py now learns a real,
non-zero difference for a seat on the RTX 5070.  The open question is the one a person can only see on a live box:
ask the same coding questions before the delta and after a no-stop catalog reload, and read the two scores side by
side.  This pilot answers that in one command and puts the machine back the way it found it.

    cd /run/media/utamaru/SSD-PUTU3C/codex_debug
    out/Strata/tools/l8b2_pilot.py --dry-run                 # the whole plan, nothing started, nothing written
    out/Strata/tools/l8b2_pilot.py --seat 24:370             # the real pilot (8010 parked, stage 8002 booted)

The nine steps, in the order they run:

  0  guards       the 5070 alone by UUID, 1536 MiB free or nothing (tools/l8b2_distill.py:99-133); the four
                 binaries, the mother's shards and the shipping engine snapshotted before a byte moves
  1  park 8010   TERM the production process group named by out/logs/prod_8010.pid, and wait for the port to clear
  2  boot 8002   the stage binary under logs/tmp/gatec_step1/stage_strata, on a copy of the production conf
                 (the production conf is never edited), with FNX_TAP_SPEC / FNX_TAP_OUT armed and
                 FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1 -- without that flag a different ledger list is refused
                 (l4_reload.hpp:126-131)
  3  before      tools/l8_teacher.py asks the coding set with no hint and grades it (pass@1), and the tap writes
                 that seat's (h_pre, h_post) rows next to the run
  4  teacher pass the same questions carrying a reference solution in the prompt -- a teacher JSONL
                 (--teacher-cache), or the before-pass answers that actually graded correct (--allow-self-hint).
                 A second boot, because the tap opens its file once per process (l8_tap.cpp:145-164, "wb"):
                 a second prompt appends to the first, and the target has to be separable
  5  distill     tools/l8b2_distill.py, one seat at a time inside the 768 MiB frame: rank r LOWRANK_DELTA,
                 crystallized by `bank_split encode-delta` into a .bank128 + .idx and a delta ledger
  6  apply       POST /v1/l4/catalog/reload with that ledger (l8_contract.reload_request), timed in milliseconds,
                 then /v1/l2/status has to answer
  7  after       the same questions, the same sampling, no hint -- before vs after in one JSON and on stdout
  8  roll back   POST the reload with manifests null = "the ledgers this process started with", stop 8002,
                 restore 8010 through out/run_strata_prod_8010.sh, wait for /health, and sweep the scratch
                 (the 128 MiB identity bank and every staging file included, so SSD-PUTU3C never fills up)

It is deliberately small: no harness file is edited, no C++ is built, nothing is pushed, and the production
binary is never replaced -- the stage binary is the one with the tap.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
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
PROD_CONF = "/run/media/utamaru/SSD-PUTU3C/strata-tp/strata_tp.prod.conf"
CODING_SET = os.path.join(HERE, "l8_bench_coding.jsonl")
DRAFT_VOCAB = os.path.join(REPO, "engine", "draft_vocab_en.bin")
MOTHER_DEFAULT = ("/run/media/utamaru/68B64B4FB64B1D46/AI/models/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF/"
                  "IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf")
STAGE_MD5_WANTED = "f5b49abfd5be8acfb88a0d9b596ae6a0"    # the tap build, logs/tmp/s8b2_gateB.txt
SHIP_MD5_WANTED = "443db65350dbde071a851c9350f419be"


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
    """(status, document_or_text, elapsed_ms).  A refused request is still an answer."""
    data = None if body is None else json.dumps(body, sort_keys=True).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as done:
            raw = done.read().decode("utf-8", "replace")
            code = done.getcode()
    except Exception as exc:                                      # noqa: BLE001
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


def boot(port, conf, run_json, log_path, tap_dir, catalog, spec, cap):
    """One stage server, its own session (so stopping it cannot reach anything else), tap armed."""
    env = {"STRATA_TP_HOME": STAGE, "STRATA_TP_CONF": conf, "STRATA_TP_PORT": str(port),
           "STRATA_TP_RUN_JSON": run_json, "STRATA_TP_LOAD_TRACE": "1",
           "FNX_TAP_SPEC": spec, "FNX_TAP_OUT": tap_dir, "FNX_TAP_MAX_SAMPLES": str(cap),
           "FNX_L4_CATALOG_RELOAD": "1", "FNX_L4_CATALOG_RELOAD_ALLOW_LIST": "1"}
    if catalog:
        env["FNX_L4_CATALOG"] = catalog
    os.makedirs(tap_dir, exist_ok=True)
    with open(log_path, "ab") as sink:
        proc = subprocess.Popen(["setsid", "bash", LAUNCHER, "--port", str(port), "--l2-gpu", "0",
                                 "--l2-pf", "1", "--l2-dec", "1"], stdout=sink, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True)
    return proc, env


def stop(proc):
    if not proc or proc.poll() is not None:
        return "already stopped"
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except OSError as exc:
        return "killpg refused: %s" % exc
    for _ in range(120):
        if proc.poll() is not None:
            return "stopped"
        time.sleep(1)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except OSError:
        pass
    return "killed"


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


def plan(args):
    seats = [s.strip() for s in str(args.seat).split(",") if s.strip()]
    tap_a, tap_b = os.path.join(args.out_dir, "tap_before"), os.path.join(args.out_dir, "tap_hinted")
    conf = os.path.join(args.out_dir, os.path.basename(args.conf))
    coding_hinted = os.path.join(args.out_dir, "l8_bench_coding_hinted.jsonl")
    return {
        "stage": "8b-2.pilot",
        "guards": {"uuid": b2.GPU_UUID, "free_mib_floor": b2.VRAM_FLOOR_MIB, "fraction": b2.MEM_FRACTION,
                   "peak_budget_mib": b2.PEAK_BUDGET_MIB},
        "ports": {"production": args.prod_port, "stage": args.port},
        "seats": seats,
        "paths": {"stage_bin": STAGE_BIN, "ship_bin": SHIP_BIN, "launcher": LAUNCHER, "prod_conf": args.conf,
                  "conf_copy": conf, "coding_set": CODING_SET, "coding_hinted": coding_hinted,
                  "teacher_cache": args.teacher_cache or "(none: --allow-self-hint or the synthetic target)",
                  "draft_vocab": DRAFT_VOCAB, "out_dir": args.out_dir, "tap_before": tap_a, "tap_hinted": tap_b,
                  "engine_logs": [os.path.join(args.out_dir, "engine_before.log"),
                                  os.path.join(args.out_dir, "engine_hinted.log")]},
        "commands": {
            "park_8010": "kill -TERM -$(ps -o pgid= %s | tr -d ' ')" % args.prod_port,
            "boot": ["setsid", "bash", LAUNCHER, "--port", str(args.port), "--l2-gpu", "0", "--l2-pf", "1",
                     "--l2-dec", "1"],
            "before": [sys.executable, os.path.join(HERE, "l8_teacher.py"), "collect", "--set", CODING_SET,
                       "--role", "mother", "--base-url", "http://127.0.0.1:%s" % args.port],
            "distill": [sys.executable, os.path.join(HERE, "l8b2_distill.py"), "--seat", "<one seat>",
                        "--rank", str(args.rank), "--tap", tap_a, "--tap-target", tap_b, "--out-dir", args.out_dir],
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
                    help="the FNX_L4_CATALOG list the stage boots with ('' = whatever the launcher picks)")
    ap.add_argument("--teacher-cache", dest="teacher_cache", default=os.environ.get("GATEC_S8B1_TEACHER_CACHE", ""),
                    help="a JSONL of teacher answers to put in front of the hinted pass")
    ap.add_argument("--allow-self-hint", dest="self_hint", action="store_true",
                    help="no teacher JSONL: reference the before-pass answers that actually graded correct")
    ap.add_argument("--rank", type=int, default=1)
    ap.add_argument("--tap-cap", dest="tap_cap", type=int, default=2048)
    ap.add_argument("--max-tokens", dest="max_tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", dest="reasoning", default="none")
    ap.add_argument("--port", type=int, default=8002)
    ap.add_argument("--prod-port", dest="prod_port", type=int, default=8010)
    ap.add_argument("--boot-wait", dest="boot_wait", type=int, default=1500)
    ap.add_argument("--restore-wait", dest="restore_wait", type=int, default=1800)
    ap.add_argument("--keep", action="store_true", help="leave the scratch (banks, staging, tap files) in place")
    ap.add_argument("--json-out", dest="json_out", default="")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    args = ap.parse_args(argv)

    started = time.time()
    doc = plan(args)
    doc["dry_run"] = bool(args.dry_run)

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
        print(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True))
        return 0 if not doc["missing"] and not doc["binary_problems"] else 1

    os.makedirs(args.out_dir, exist_ok=True)
    proc = None
    parked = None
    try:
        # 0  the same three guards the solver runs, answered before the production server is touched
        free = b2.free_vram_mib()
        doc["guards"]["free_mib_before"] = free
        if free < b2.VRAM_FLOOR_MIB:
            raise SystemExit("guard: %s answers %s MiB free and the floor is %s -- nothing is stopped"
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
                raise SystemExit("8010 answers but %s names no pid: refusing to park a server I cannot identify"
                                 % PROD_PID)
            os.killpg(os.getpgid(pid), signal.SIGTERM)
            code, waited = wait_health(args.prod_port, False, 180)
            parked = {"pid": pid, "health_after": code, "waited_s": waited}
            doc["park_8010"] = parked
            if code == 200:
                raise SystemExit("8010 still answers after TERM; the pilot stops before it boots a second server")
        else:
            doc["park_8010"] = {"why": "8010 was not answering before this run"}

        # 2  the stage's conf is a copy; the production one keeps its bytes
        conf = os.path.join(args.out_dir, os.path.basename(args.conf))
        subprocess.run(["cp", args.conf, conf], check=True, timeout=60)
        doc["conf_copy"] = {"from": args.conf, "to": conf}

        # 3  before: no hint, and the tap writes this seat's rows
        tap_a = os.path.join(args.out_dir, "tap_before")
        proc, env = boot(args.port, conf, os.path.join(args.out_dir, "run_before.json"),
                         os.path.join(args.out_dir, "engine_before.log"), tap_a, args.catalog, args.seat,
                         args.tap_cap)
        code, waited = wait_health(args.port, True, args.boot_wait)
        doc["boot_before"] = {"health": code, "waited_s": waited, "env": env}
        if code != 200:
            raise SystemExit("stage 8002 did not answer /health (see %s)" % os.path.join(args.out_dir,
                                                                                          "engine_before.log"))
        doc["before"] = ask_grade(args.port, CODING_SET, args.out_dir, "before", args.max_tokens, args.reasoning)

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
            raise SystemExit("no teacher reference to distill from: pass --teacher-cache FILE or --allow-self-hint")
        set_hinted, carried = hinted_items(CODING_SET, answers, os.path.join(args.out_dir,
                                                                             "l8_bench_coding_hinted.jsonl"))
        doc["hinted_set"] = {"path": set_hinted, "items_with_a_reference": carried, "items": len(read_jsonl(set_hinted))}
        doc["stop_before"] = stop(proc)
        proc = None
        tap_b = os.path.join(args.out_dir, "tap_hinted")
        proc, env = boot(args.port, conf, os.path.join(args.out_dir, "run_hinted.json"),
                         os.path.join(args.out_dir, "engine_hinted.log"), tap_b, args.catalog, args.seat,
                         args.tap_cap)
        code, waited = wait_health(args.port, True, args.boot_wait)
        doc["boot_hinted"] = {"health": code, "waited_s": waited}
        if code != 200:
            raise SystemExit("stage 8002 did not answer for the hinted pass")
        doc["hinted_grade"] = ask_grade(args.port, set_hinted, args.out_dir, "hinted", args.max_tokens,
                                        args.reasoning)
        doc["tap_files"] = {"before": sorted(os.listdir(tap_a)), "hinted": sorted(os.listdir(tap_b))}

        # 5  distill one seat at a time on the 5070 and crystallize each with encode-delta
        doc["distill"] = []
        for seat in [s.strip() for s in str(args.seat).split(",") if s.strip()]:
            js = os.path.join(args.out_dir, "distill_%s.json" % seat.replace(":", "_"))
            lines, rc = sh([sys.executable, os.path.join(HERE, "l8b2_distill.py"), "--seat", seat,
                            "--mother-gguf", args.mother_gguf, "--rank", str(args.rank), "--tap", tap_a,
                            "--tap-target", tap_b, "--out-dir", args.out_dir, "--json-out", js,
                            "--model-id-base", "l8b2-pilot",
                            "--base-url", "http://127.0.0.1:%s" % args.port], timeout=7200.0)
            one = kc.load_json(js)[0] if os.path.exists(js) else None
            d = (one or {}).get("distilled") or {}
            c = (one or {}).get("crystallized") or {}
            doc["distill"].append({"seat": seat, "rc": rc, "before_mse": d.get("before_mse"),
                                   "after_mse": d.get("after_mse"), "removed_pct": d.get("removed_pct"),
                                   "seconds": d.get("seconds"), "peak_reserved_mib": d.get("peak_reserved_mib"),
                                   "card_used_delta_mib": d.get("card_used_delta_mib"),
                                   "encode_rc": c.get("encode_rc"), "ledger": c.get("ledger"),
                                   "crc_problems": c.get("crc_problems"),
                                   "restoration_rel_l2": c.get("restoration_rel_l2"), "tail": lines[-3:]})
        ledgers = [str(one.get("ledger")) for one in doc["distill"] if one.get("encode_rc") == 0 and one.get("ledger")]
        if not ledgers:
            raise SystemExit("no seat crystallized a ledger, so there is nothing to republish")

        # 6  apply: one POST, no stop, timed
        body, why = kc.reload_request(":".join(os.path.abspath(p) for p in ledgers))
        if body is None:
            raise SystemExit("the reload body is refused: %s" % why)
        code, got, ms = http_json("http://127.0.0.1:%s/v1/l4/catalog/reload" % args.port, body, timeout=600.0)
        status_code, status_doc, _ = http_json("http://127.0.0.1:%s/v1/l2/status" % args.port, timeout=20.0)
        doc["apply"] = {"http": code, "reload_ms": ms, "ledgers": ledgers, "answer": got,
                        "l2_status_http": status_code, "l2_status_keys": sorted(status_doc) if isinstance(
                            status_doc, dict) else str(status_doc)[:200]}
        if code != 200:
            raise SystemExit("the reload did not land (HTTP %s): %s" % (code, json.dumps(got)[:400]))

        # 7  after: the same questions, the same sampling, no hint
        doc["after"] = ask_grade(args.port, CODING_SET, args.out_dir, "after", args.max_tokens, args.reasoning)
        b, a = doc["before"].get("pass_at_1"), doc["after"].get("pass_at_1")
        doc["verdict"] = {"coding_before": b, "coding_after": a,
                          "delta_pass_at_1": (None if (b is None or a is None) else round(a - b, 6)),
                          "improved": (a is not None and b is not None and a > b),
                          "answers_changed": bool(doc["before"].get("sha_responses")
                                                  and doc["before"].get("sha_responses")
                                                  != doc["after"].get("sha_responses"))}

        # 8  roll back the catalog before anything else stops
        rb, _ = kc.reload_request(None)
        code, got, ms = http_json("http://127.0.0.1:%s/v1/l4/catalog/reload" % args.port, rb, timeout=600.0)
        doc["rollback"] = {"http": code, "reload_ms": ms, "answer": got}
    finally:
        doc["stop_stage"] = stop(proc) if proc else "no stage process"
        code, waited = wait_health(args.port, False, 180)
        doc["stage_port_cleared"] = {"health": code, "waited_s": waited}
        lines, rc = sh(["bash", PROD_RESTART, "--daemon"], timeout=60.0)
        doc["restore_8010_launch"] = {"rc": rc, "tail": lines[-3:]}
        code, waited = wait_health(args.prod_port, True, args.restore_wait)
        doc["restore_8010"] = {"health": code, "waited_s": waited}
        doc["mother_ro"] = kc.verify_unchanged(before_mother, kc.snapshot_paths(shards)) if shards else []
        doc["ship_md5_after"] = md5_of(SHIP_BIN)
        if not args.keep and os.path.isdir(args.out_dir):
            for leaf in os.listdir(args.out_dir):
                path = os.path.join(args.out_dir, leaf)
                if leaf.endswith((".bank128", ".idx", ".safetensors", ".gguf")) or leaf in (
                        "base", "work", "tap_before", "tap_hinted"):
                    try:
                        subprocess.run(["rm", "-rf", path], check=False, timeout=300)
                    except Exception:                               # noqa: BLE001
                        pass
            doc["swept"] = True
        doc["took_s"] = round(time.time() - started, 1)
        if args.json_out:
            kc.dump_json(args.json_out, doc)
        print(json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
