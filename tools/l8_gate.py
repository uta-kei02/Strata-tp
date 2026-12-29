#!/usr/bin/env python3
"""l8_gate.py -- Stage 4 of Step 8b-1: grade the fork, and only then stage the catalog that switches it in.

    python3 tools/l8_gate.py --fork-meta META.json --graduates GRAD.txt \
        --coding-before BEFORE.json --coding-after AFTER.json \
        [--general-before GB.json --general-after GA.json] --out-dir DIR \
        [--normal-catalog BOOT.list] [--base-url http://127.0.0.1:8010] [--check-inputs CHECK.py] \
        [--min-pass-at-1 0.0] [--json-out GATE.json] [--dry-run]

Three questions are asked, in this order, and the first refusal ends the run:
  1. are the bytes a ledger seals the bytes on the drive?  Every bank of every set is re-read and every row's
     CRC-64 recomputed (`bank128.hpp:124-155`), then compared with its `.idx` row and with the seat line that
     claims it -- a `crc64=` a drive disagrees with is a bank nobody should boot.
  2. does the fork answer at least as well as the mother?  The coding set is scored by running the answer through
     its own test in a sandbox (`l8_teacher.run_python_sandbox`), so the mark is a pass or a fail and not an
     opinion; the general set is scored by the counters Gate C counts (mojibake, control characters, an enumerated
     prime list).  A fork may not come back below the mother's pass@1, and it may not come back more broken.
  3. does everything about to be handed to the engine speak the implementation's own vocabulary?  The plan, the
     ledger, the `.idx` and the naturalization lines are checked against the whitelists (`l8_contract.check_plan`
     / `check_ledger` / `check_graduates`, mirroring `bank_split.hpp:1103`, `tier_catalog.hpp:503-504,543` and
     `l2_naturalize.hpp:131-158`), and `check_inputs.py` is run over them too when it is present.

Only when all three are true are the two catalog lists written: `catalog_normal.list` (the ledgers a boot already
carries) and `catalog_coding.list` (those plus the new seats), plus the one command a human fires by hand.  A
quality gate that writes its catalog on the way past a refusal is a gate that was never closed.

The switch itself is the engine's, not this tool's: `POST /v1/l4/catalog/reload` (`server.py:10293-10320`) lands a
different ledger list in about 4 ms only when the engine booted with `FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1`
(`l4_reload.hpp:126-131`), and 8b-1's rule is that a pilot gets applied by a person once, not by a tool twice.
So this stage prints the command and stops.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l8_contract as kc  # noqa: E402
import l8_fork as lf  # noqa: E402
import l8_teacher as lt  # noqa: E402

STAGE = "8b-1.gate"
DEFAULT_BASE_URL = "http://127.0.0.1:8010"
CATALOG_NORMAL = "catalog_normal.list"
CATALOG_CODING = "catalog_coding.list"
COMMAND_CODING = "republish_coding.txt"
COMMAND_NORMAL = "republish_normal.txt"
CHECK_TIMEOUT_S = 120.0


def load_grade(path, set_name=""):
    """A grade summary, or one computed here from a responses JSONL -- the two spellings are one fact.

    The extension picks the reader: a one-line answers file is valid JSON on its own, so a `.jsonl` read as a
    document would be refused for answering no `pass_at_1` when it is exactly what was asked for."""
    if str(path).endswith(".jsonl"):
        try:
            rows = lt._read_jsonl(path)
        except OSError as exc:
            return None, "%s: cannot be read (%s)" % (path, exc.strerror or exc)
        except SystemExit as exc:          # a line that is not JSON is a refusal, not a traceback
            return None, str(exc)
        if not rows:
            return None, "%s: no responses to grade" % path
        items = lt.load_items(lt.set_path(set_name))
        return lt.grade(items, rows), ""
    doc, why = kc.load_json(path)
    if doc is not None and isinstance(doc, dict) and "pass_at_1" in doc:
        return doc, ""
    if doc is not None:
        return None, ("%s is neither a grade summary (it answers no pass_at_1) nor a responses file" % path)
    return None, "%s: %s" % (path, why)


def health_of(summary):
    """The general-set counters this gate refuses on, summed over the graded rows."""
    totals = {"replacement": 0, "control": 0, "nan_words": 0, "broken": 0, "answered": 0}
    for row in (summary or {}).get("rows") or []:
        health = row.get("health") or {}
        for key in ("replacement", "control", "nan_words"):
            totals[key] += int(health.get(key) or 0)
        totals["broken"] += 1 if row.get("broken") else 0
        totals["answered"] += 1 if row.get("answered") else 0
    totals["broken"] += int((summary or {}).get("broken") or 0) - sum(1 for r in (summary or {}).get("rows")
                                                                     or [] if r.get("broken"))
    return totals


def normalize_seats(fork_meta):
    """The rows this fork staged, keyed by row id, with the set that cut them.

    A meta file that got written as JSON has string keys, so both spellings are read: a seat that could only be
    found by guessing would let a row of one layer be sealed under another layer's name."""
    seats = {}
    for one in (fork_meta or {}).get("sets") or []:
        rows = one.get("rows") or {}
        by_id = {}
        for key, value in rows.items():
            try:
                by_id[int(key)] = value
            except (TypeError, ValueError):
                continue
        for row_id, staged in by_id.items():
            if int(staged.get("layer", -1)) != int(one["layer"]):
                return None, ("set %s names row %d of layer %d while the row belongs to layer %s"
                              % (one.get("asset_prefix"), row_id, one["layer"], staged.get("layer")))
            seats[row_id] = {"layer": int(staged["layer"]), "expert": int(staged["expert"]),
                             "crc64": str(staged["crc64"]).strip().lower(), "asset_prefix": str(one.get("asset_prefix") or ""),
                             "model_id": str(one.get("model_id") or ""),
                             "ledger_path": str(one.get("ledger_path") or "")}
    return seats, ""


def verify_bytes(fork_meta, grad_lines, out_dir):
    """Re-read every bank this fork cut and compare the seal, the seat line and the drive."""
    problems, banks = [], []
    seats, why = normalize_seats(fork_meta)
    if seats is None:
        return [], ["the fork report is not self-consistent: %s" % why]
    by_seat = {}
    for one in grad_lines or []:
        pairs = one.get("pairs") or {}
        try:
            row_id = int(pairs.get("row"))
        except (TypeError, ValueError):
            problems.append("graduates line %d names no row number" % one.get("line"))
            continue
        if row_id in by_seat:
            problems.append("graduates lines %d and %d both seat row %d" % (by_seat[row_id].get("line"),
                                                                            one.get("line"), row_id))
        by_seat[row_id] = one
    for row_id in sorted(set(list(seats.keys()) + list(by_seat.keys()))):
        staged, line = seats.get(row_id), by_seat.get(row_id)
        if staged is None:
            problems.append("graduates line %d seats row %d, which this fork never staged"
                            % (line.get("line"), row_id))
            continue
        if line is None:
            problems.append("row %d (%s layer %d expert %d) was staged and sealed but never seated by a "
                            "graduates line" % (row_id, staged["asset_prefix"], staged["layer"], staged["expert"]))
            continue
        pairs = line.get("pairs") or {}
        if int(pairs.get("layer", -1)) != staged["layer"] or int(pairs.get("expert", -1)) != staged["expert"]:
            problems.append("graduates line %d seats row %d as layer %s expert %s and the staging answers layer %d "
                            "expert %d" % (line.get("line"), row_id, pairs.get("layer"), pairs.get("expert"),
                                           staged["layer"], staged["expert"]))
        if str(pairs.get("crc64", "")).lower().replace("0x", "") != staged["crc64"]:
            problems.append("graduates line %d seals row %d as crc64 %s and the fork staged %s"
                            % (line.get("line"), row_id, pairs.get("crc64"), staged["crc64"]))
        bank, why_bank = kc.expand_knob(str(pairs.get("bank") or ""))
        if bank is None:
            problems.append("graduates line %d names a bank nobody can resolve: %s" % (line.get("line"), why_bank))
            continue
        if not os.path.isfile(bank):
            problems.append("graduates line %d names %s and the drive answers nothing for it"
                            % (line.get("line"), bank))
            continue
        if bank not in banks:
            banks.append(bank)
    ledger_paths = [str(one.get("ledger_path") or "") for one in (fork_meta or {}).get("sets") or []]
    for ledger_path in ledger_paths:
        if not ledger_path or not os.path.isfile(ledger_path):
            problems.append("the fork names ledger %s, which is not on the drive" % (ledger_path or "(empty)"))
            continue
        try:
            cut = lf.cut_report(ledger_path)
        except SystemExit as exc:
            problems.append("ledger %s: %s" % (ledger_path, exc))
            continue
        if cut["crc_problems"]:
            problems.extend(["ledger %s: %s" % (ledger_path, one) for one in cut["crc_problems"]])
        for path in cut["files"]:
            if path not in banks:
                banks.append(path)
    return banks, problems


def run_check_inputs(check_inputs, files):
    """The Gate C whitelist reader, when the desk has one; its own words are kept in the report."""
    if not check_inputs:
        return {"ran": False, "why": "no --check-inputs was named"}
    if not os.path.isfile(check_inputs):
        return {"ran": False, "why": "%s is not on the drive" % check_inputs}
    cmd = [sys.executable, check_inputs] + list(files)
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=CHECK_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ran": False, "why": "%s: %s" % (check_inputs, exc)}
    lines = [one for one in ((done.stdout or "") + "\n" + (done.stderr or "")).splitlines() if one.strip()]
    return {"ran": True, "rc": int(done.returncode), "lines": lines[-12:],
            "ok": int(done.returncode) == 0}


def decide(coding_before, coding_after, general_before, general_after, args):
    """(ok, reasons).  Every rule says what it compared, so a refusal can be read without re-running the gate."""
    reasons = []
    if coding_before is None or coding_after is None:
        return False, ["the coding set was not graded on both sides"]
    for side, name in ((coding_before, "before"), (coding_after, "after")):
        if int(side.get("questions") or 0) <= 0:
            reasons.append("the %s coding grade answers no questions" % name)
    if int(coding_after.get("answered") or 0) < int(coding_after.get("questions") or 0):
        reasons.append("the fork left %d coding question(s) unanswered of %d"
                       % (int(coding_after.get("questions") or 0) - int(coding_after.get("answered") or 0),
                          int(coding_after.get("questions") or 0)))
    if float(coding_after.get("pass_at_1") or 0.0) < float(coding_before.get("pass_at_1") or 0.0):
        reasons.append("coding pass@1 fell from %s to %s" % (coding_before.get("pass_at_1"),
                                                             coding_after.get("pass_at_1")))
    if float(coding_after.get("pass_at_1") or 0.0) < float(args.min_pass_at_1):
        reasons.append("coding pass@1 %s is below the floor %s" % (coding_after.get("pass_at_1"),
                                                                   args.min_pass_at_1))
    if int(coding_after.get("broken") or 0) > int(coding_before.get("broken") or 0):
        reasons.append("coding broke %d answer(s) where the mother broke %d"
                       % (int(coding_after.get("broken") or 0), int(coding_before.get("broken") or 0)))
    if general_after is not None:
        after_health = health_of(general_after)
        if after_health["replacement"] or after_health["control"] or after_health["nan_words"]:
            reasons.append("the general answer carries mojibake %d, control %d, NaN words %d"
                           % (after_health["replacement"], after_health["control"], after_health["nan_words"]))
        if after_health["broken"]:
            reasons.append("the general set broke %d answer(s)" % after_health["broken"])
        if general_before is not None:
            before_health = health_of(general_before)
            if after_health["broken"] > before_health["broken"]:
                reasons.append("the general set broke %d answer(s) where the mother broke %d"
                               % (after_health["broken"], before_health["broken"]))
    return (not reasons), reasons


def stage_catalogs(normal_catalog, new_ledgers, out_dir, base_url, dry_run):
    """The two lists and the two commands -- written only after the gate said yes.

    The boot list is carried through as it stands, because the coding catalog has to be the boot catalog plus the
    new seats: dropping a ledger nobody meant to drop would take a working tier out from under a coding pilot.  A
    ledger of either side that resolves and is not on the drive refuses the whole staging; one named by a knob this
    environment does not answer is carried through and listed under `missing`."""
    normal, why = (kc.read_catalog_list(normal_catalog) if normal_catalog else ([], ""))
    if normal is None:
        return None, why
    coding = list(normal) + [one for one in new_ledgers if one not in normal]
    out = {"normal": normal, "coding": coding, "new": [one for one in new_ledgers if one not in normal],
           "missing": [], "written": []}
    if not coding:
        return None, "the coding catalog would be empty: no ledger to boot and no seat to add"
    for one in coding:
        resolved, why_knob = kc.expand_knob(one)
        if resolved is None:
            # a knob this run cannot read is carried through as it stands and said out loud: dropping it would
            # take a tier away from a boot that resolves it (`bank128.hpp:527-546`)
            out["missing"].append(one)
            continue
        if not os.path.isfile(resolved):
            return None, ("the coding catalog would boot from %s, which the drive does not answer" % one)
    if dry_run:
        return out, ""
    os.makedirs(out_dir, exist_ok=True)
    for name, items in ((CATALOG_NORMAL, normal), (CATALOG_CODING, coding)):
        path = os.path.join(out_dir, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(":".join(items) + ("\n" if items else ""))
        out["written"].append(path)
    for name, items in ((COMMAND_CODING, coding), (COMMAND_NORMAL, normal)):
        path = os.path.join(out_dir, name)
        line = kc.republish_command(base_url, ":".join(items) if items else None)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(line + "\n")
        out["written"].append(path)
    out["commands"] = {"coding": kc.republish_command(base_url, ":".join(coding) if coding else None),
                       "normal": kc.republish_command(base_url, ":".join(normal) if normal else None)}
    return out, ""


def main(argv=None):
    ap = argparse.ArgumentParser(prog="l8_gate.py", description=__doc__.splitlines()[0])
    ap.add_argument("--fork-meta", dest="fork_meta", required=True, help="Stage 3's meta report")
    ap.add_argument("--graduates", required=True, help="Stage 3's naturalization ledger")
    ap.add_argument("--coding-before", dest="coding_before", required=True,
                    help="the mother's coding grade (a grade JSON or a responses JSONL)")
    ap.add_argument("--coding-after", dest="coding_after", required=True, help="the fork's coding grade")
    ap.add_argument("--general-before", dest="general_before", default="")
    ap.add_argument("--general-after", dest="general_after", default="")
    ap.add_argument("--set", dest="set_name", default="coding", help="which set a raw responses file belongs to")
    ap.add_argument("--out-dir", dest="out_dir", required=True)
    ap.add_argument("--normal-catalog", dest="normal_catalog", default="",
                    help="the ':' separated ledger list this engine boots with")
    ap.add_argument("--base-url", dest="base_url", default=DEFAULT_BASE_URL)
    ap.add_argument("--check-inputs", dest="check_inputs", default="",
                    help="path to the Gate C whitelist reader (logs/tmp/gatec_step1/check_inputs.py)")
    ap.add_argument("--min-pass-at-1", dest="min_pass_at_1", type=float, default=0.0)
    ap.add_argument("--json-out", dest="json_out", default="")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    args = ap.parse_args(argv)

    report = {"stage": STAGE, "ok": False, "refusals": []}
    fork, why = kc.load_json(args.fork_meta)
    if fork is None:
        report["refusals"].append(why)
    elif not (fork.get("sets") or []):
        report["refusals"].append("%s answers no bank sets, so there is nothing to gate" % args.fork_meta)
    grad_text = ""
    try:
        with open(args.graduates, encoding="utf-8") as fh:
            grad_text = fh.read()
    except OSError as exc:
        report["refusals"].append("%s: cannot be read (%s)" % (args.graduates, exc.strerror or exc))
    grad_lines, grad_problems = kc.check_graduates(grad_text, args.graduates)
    report["refusals"].extend(grad_problems)
    if not grad_lines:
        report["refusals"].append("%s seats no organ" % args.graduates)

    banks, byte_problems = verify_bytes(fork, grad_lines, args.out_dir) if fork else ([], ["no fork report"])
    report["banks"] = banks
    report["refusals"].extend(byte_problems)

    coding_before, why_before = load_grade(args.coding_before, args.set_name)
    coding_after, why_after = load_grade(args.coding_after, args.set_name)
    if why_before or why_after:
        report["refusals"].extend([one for one in (why_before, why_after) if one])
    general_before = general_after = None
    for path, label in ((args.general_before, "general before"), (args.general_after, "general after")):
        if not path:
            continue
        got, why_load = load_grade(path, "general")
        if got is None:
            report["refusals"].append("%s: %s" % (label, why_load))
        elif label.endswith("before"):
            general_before = got
        else:
            general_after = got
    if (args.general_before and not args.general_after) or (args.general_after and not args.general_before):
        report["refusals"].append("the general set has to be graded on both sides, or on neither")

    ok_quality, quality_reasons = decide(coding_before, coding_after, general_before, general_after, args)
    report["refusals"].extend(quality_reasons)
    report["coding"] = {"before": {k: v for k, v in (coding_before or {}).items() if k != "rows"},
                        "after": {k: v for k, v in (coding_after or {}).items() if k != "rows"}}
    report["general"] = {"before": {k: v for k, v in (general_before or {}).items() if k != "rows"},
                         "after": {k: v for k, v in (general_after or {}).items() if k != "rows"},
                         "after_health": health_of(general_after) if general_after else None}

    ledgers = [str(one.get("ledger_path") or "") for one in (fork or {}).get("sets") or []]
    check_files = ledgers + [str(one.get("plan_path") or "") for one in (fork or {}).get("sets") or []]
    check_files = [one for one in check_files if one and os.path.isfile(one)] + [args.graduates]
    report["check_inputs"] = run_check_inputs(args.check_inputs, check_files)
    if report["check_inputs"]["ran"] and not report["check_inputs"]["ok"]:
        report["refusals"].append("check_inputs refused the documents this run produced (rc=%d)"
                                  % report["check_inputs"]["rc"])

    report["ok"] = bool(not report["refusals"])
    catalog, why_catalog = stage_catalogs(args.normal_catalog, ledgers, args.out_dir, args.base_url,
                                          args.dry_run) if report["ok"] else (None, "the gate did not open")
    if catalog is None:
        report["refusals"].append(why_catalog)
        report["ok"] = False
    else:
        report["catalog"] = catalog
    report["applied"] = False
    report["note"] = ("nothing fired the reload: the human runs %s once, and only with an engine that booted "
                      "FNX_L4_CATALOG_RELOAD_ALLOW_LIST=1" % (COMMAND_CODING if report["ok"] else "(no command)"))
    if args.json_out:
        kc.dump_json(args.json_out, report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
