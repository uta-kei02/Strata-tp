#!/usr/bin/env python3
"""l8_heat.py -- Stage 1 of Step 8b-1: which seats are the centre of the conversation right now.

    python3 tools/l8_heat.py --heat before.json [--heat-after after.json] --out seats.json \
            [--top-k 8] [--hint-mother M.json] [--mother-fp sha256:...] \
            [--url http://127.0.0.1:8010/api/expert-heat]
    python3 tools/l8_heat.py --routes before.bin --routes-after after.bin --hint-mother M.json --out seats.json

Three ways to choose, and every one of them reads the engine's own answer rather than a guess of ours:

  * one snapshot            the ranked pairs the running engine saved (`GET /api/expert-heat`,
                            `terminal/serve/expert_heat.py:43-68`), hottest first;
  * a before / after pair   the same ranks taken before and after the coding questions ran, so a seat that only
                            lights up for code is separated from one that is hot for every conversation;
  * a routes tally          `$FNX_ROUTE_FILE`, the u32 `[decode | prompt][layers][experts]` count the split engine
                            writes after every reply (`sfnx.cpp:715-781`, `engine.cu:3500-3512`).  This one exists
                            because `/api/expert-heat` needs `expert_profile_save`, and a split engine cannot be
                            given it: `learned_profile_args` adds `--expert-profile-save` from the conf key alone
                            (`server_parts/engines.py:903-923`) while the split main's `parse_args` does not know that
                            option (`sfnx.cpp:131-266`), so the service dies at start rather than answer 404.  The
                            tally is the same fact one write before a profile would be.  It is a bare array, so the
                            shape has to be named (`--route-layers/--route-experts`) or answered by the portrait.
                            A tally only ever grows (`sfnx.cpp:740-775`), so a before / after pair is read as a count difference: `gain`
                            is `count_after - count_before` and the seats that fired most often for the coding
                            questions come first, with the rank movement kept under `rank_gain`
                            (run/20261228-104405 picked eight tied L0 seats while the +3,892 leaders waited).
                            `tie_width_at_cut` says how many seats tie with the last chosen one, and a seat that
                            only counted prompt tokens is still heat.

An `/api/expert-heat` answer carries ranks and nothing else -- no counts, no "is in VRAM right now" flag
(`expert_heat.py:5-7`, and `placement.hpp:49` says the profile file "carries a ranking and no counts").  So this
stage never claims a row is resident; it claims only that the engine itself put this pair here.  The estimated
size comes from the mother's own portrait (`tools/l7_hints.py`: `experts.per_expert_KiB`), and without one the
estimate is refused rather than invented.

Everything is fail-closed: no answer, a 404, a schema that moved, or fewer ranked seats than `--top-k` and the
stage answers a reason and writes nothing.  The mother's files are only stat'ed, never opened for writing
(`l8_contract.snapshot_paths`), and the stage that reads them is Stage 3.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l8_contract as kc  # noqa: E402

DEFAULT_TOP_K = 8          # the seat count Step 7b / 7c booted with (FNX_L2_NATURALIZE_QUOTA=8, design 4.5)
STAGE = "8b-1.heat"


def fetch_heat(url, timeout_s=10.0):
    """(document, reason) for one `GET /api/expert-heat`.  Only called when `--url` was given."""
    try:
        with urllib.request.urlopen(url, timeout=float(timeout_s)) as done:
            return json.loads(done.read().decode("utf-8")), ""
    except Exception as exc:                                          # noqa: BLE001 - a refused endpoint is an answer
        return None, "%s: %s" % (url, exc)


def per_expert_kib(hint):
    """The mother's own mean bytes-per-expert, from her portrait -- or None when she does not answer it."""
    experts = (hint or {}).get("experts") or {}
    ki = (experts.get("per_expert_KiB") or {}).get("mean")
    if isinstance(ki, bool) or not isinstance(ki, (int, float)):
        return None
    return float(ki)


def mother_shape(hint):
    """(layers, experts_per_layer) the portrait answered, or (None, None)."""
    dims = (hint or {}).get("dims") or {}
    nl, ne = dims.get("block_count"), dims.get("expert_count")
    if isinstance(nl, bool) or not isinstance(nl, int) or nl <= 0:
        return None, None
    if isinstance(ne, bool) or not isinstance(ne, int) or ne <= 0:
        return None, None
    return nl, ne


def _counts(doc):
    """The per-pair pick counts a doc carries (a routes tally does, an `/api/expert-heat` answer does not)."""
    got = (doc or {}).get("counts")
    return got if isinstance(got, list) else None


def _index(fields):
    return dict(((s["layer"], s["expert"]), s) for s in kc.ranked_seats(fields))


def pick(before, after=None, top_k=DEFAULT_TOP_K, est_kib=None, counts_before=None, counts_after=None):
    """The top-k seats and the reason there are not k of them.

    A routes tally carries the engine's own pick counts, so a pair of tallies is ordered by `count_after -
    count_before`: the seats that fired most often while the coding questions ran.  Ranking alone was the old order,
    and on a tally that is a trap -- a pair the "before" snapshot did not place carries rank -1, and the sentinel
    `(ranked_before + 1)` beat every real movement.  run/20261228-104405 has 3,875 such pairs (23,213 ranked after minus 19,338 ranked before): all eight chosen
    seats answered `+19339`, all eight tied, and the (layer, expert) tie-break handed the fork eight L0 seats worth
    +7..+163 fires while the real leaders (+3,892 down to +3,064) never got a look-in.

    So the counts decide when they are there, and the rank movement rides along under `rank_gain` as the
    tie-breaker.  An `/api/expert-heat` answer carries ranks and no counts (`expert_heat.py:5-7`), so there the rank
    delta stays the order exactly as it was.  Ties always fall on (layer, expert), and two runs answer the same
    seats either way."""
    b_idx = _index(before)
    experts = before["experts"]
    ranked = []
    if after is None:
        for (layer, expert), one in b_idx.items():
            ranked.append((int(one["rank"]), 0, 0, layer, expert, int(one["rank"]), int(one["rank"])))
    else:
        a_idx = _index(after)
        with_counts = counts_before is not None and counts_after is not None
        for layer, expert in set(b_idx) | set(a_idx):
            rb = int(b_idx.get((layer, expert), {}).get("rank", -1))
            ra = int(a_idx.get((layer, expert), {}).get("rank", -1))
            if ra < 0:
                continue                                      # cooled out of the answer: not a candidate
            rank_gain = (rb - ra) if rb >= 0 else (int(before["ranked"]) + 1)
            row = layer * experts + expert
            delta = (int(counts_after[row]) - int(counts_before[row])) if with_counts else rank_gain
            ranked.append((-delta, -rank_gain, rank_gain, layer, expert, rb, ra))
    ranked.sort()
    seats = []
    for order, item in enumerate(ranked[:int(top_k)]):
        lead, _rank_key, rank_gain, layer, expert, rank_before, rank_after = item
        seats.append({"layer": layer, "expert": expert,
                      "rank": rank_after if after is not None else rank_before,
                      "rank_before": rank_before, "rank_after": rank_after,
                      "gain": (-lead) if after is not None else 0,
                      "rank_gain": rank_gain if after is not None else 0,
                      "order": order,
                      "row": layer * experts + expert,
                      "est_kib": est_kib})
    return seats


def tie_width(seats, counts_before, counts_after):
    """How many candidate seats tie with the last seat this run chose, by fire-count delta.

    The number a reader needs next to the seat list: one chosen seat whose delta is tied 3,875 ways means the
    tally cannot tell which of them is the hot one, and `--top-k` is a coin toss dressed as a ranking."""
    if not seats or counts_before is None or counts_after is None:
        return None
    if len(counts_before) != len(counts_after):
        return None
    cut = int(seats[-1].get("gain") or 0)
    return sum(1 for i in range(len(counts_before))
               if int(counts_after[i]) > 0 and int(counts_after[i]) - int(counts_before[i]) == cut)


def build(before_doc, after_doc=None, top_k=DEFAULT_TOP_K, hint=None, mother_fp=""):
    """(report, reason) for one selection.  reason non-empty means the stage refuses and nothing is written."""
    before, why = kc.parse_heat(before_doc)
    if before is None:
        return None, why
    after = None
    if after_doc is not None:
        after, why = kc.parse_heat(after_doc)
        if after is None:
            return None, why
        if (after["layers"], after["experts"]) != (before["layers"], before["experts"]):
            return None, ("the two heat answers describe different shapes (%d x %d then %d x %d): a conversation "
                          "that changed the model is not a before / after pair"
                          % (before["layers"], before["experts"], after["layers"], after["experts"]))
    if before["ranked"] <= 0:
        return None, "the engine ranked no pair at all, so there is no hot seat to fork"
    est = per_expert_kib(hint) if hint is not None else None
    nl, ne = mother_shape(hint) if hint is not None else (None, None)
    if hint is not None and est is None:
        return None, "the mother's portrait answers no experts.per_expert_KiB.mean, so a row's size cannot be estimated"
    if hint is not None and (nl, ne) != (before["layers"], before["experts"]):
        return None, ("the portrait describes %s layers x %s experts and the engine answered %d x %d: one mother, "
                      "one shape" % (nl, ne, before["layers"], before["experts"]))
    counts_before, counts_after = _counts(before_doc), _counts(after_doc)
    seats = pick(before, after, top_k=top_k, est_kib=est, counts_before=counts_before, counts_after=counts_after)
    for one in seats:
        if counts_before is not None:
            one["count_before"] = counts_before[one["row"]]
        if counts_after is not None:
            one["count_after"] = counts_after[one["row"]]
    if len(seats) < int(top_k):
        return None, ("only %d ranked seat(s) are answerable and --top-k asked for %d: widening the fork beyond the "
                      "ranked pairs would seat a row the engine never put anywhere" % (len(seats), int(top_k)))
    seen = set()
    for one in seats:
        key = (one["layer"], one["expert"])
        if key in seen:
            return None, "the selection names layer %d expert %d twice" % (one["layer"], one["expert"])
        seen.add(key)
    report = {"stage": STAGE, "top_k": int(top_k), "mode": "before_after" if after is not None else "single",
              "layers": before["layers"], "experts_per_layer": before["experts"],
              "ranked_before": before["ranked"], "ranked_after": (after or {}).get("ranked"),
              "order_by": ("rank" if after is None else
                           ("count_delta" if (counts_before is not None and counts_after is not None)
                            else "rank_delta")),
              "tie_width_at_cut": tie_width(seats, counts_before, counts_after),
              "mother_fingerprint": mother_fp or "",
              "est_kib_per_row": est,
              "est_total_mib": (round(sum(s["est_kib"] for s in seats) / 1024.0, 3) if est is not None else None),
              "seats": seats}
    return report, ""


def heat_from_routes_or_refuse(cells, layers, experts, path):
    """(doc, reason) for tally cells: an answer shaped like the API's, or the reason this tally is not heat."""
    return kc.heat_from_routes(cells, layers, experts, source=path)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="l8_heat.py", description=__doc__.splitlines()[0], add_help=True)
    ap.add_argument("--heat", help="a saved GET /api/expert-heat answer (the before snapshot)")
    ap.add_argument("--heat-after", dest="heat_after", help="the same answer taken after the coding questions ran")
    ap.add_argument("--routes", help="a saved $FNX_ROUTE_FILE tally (the before snapshot); needs a shape, see "
                                     "--route-layers/--route-experts or --hint-mother")
    ap.add_argument("--routes-after", dest="routes_after",
                    help="the same tally taken after the coding questions ran")
    ap.add_argument("--route-layers", dest="route_layers", type=int,
                    help="block_count of the model the tally belongs to (default: the portrait's)")
    ap.add_argument("--route-experts", dest="route_experts", type=int,
                    help="expert_count of the model the tally belongs to (default: the portrait's)")
    ap.add_argument("--url", help="ask a running engine instead of reading a saved answer")
    ap.add_argument("--hint-mother", dest="hint_mother", help="the mother's l7_hints portrait, for the size estimate")
    ap.add_argument("--mother-fp", dest="mother_fp", default="", help="the mother's fingerprint, recorded only")
    ap.add_argument("--top-k", dest="top_k", type=int, default=DEFAULT_TOP_K)
    ap.add_argument("--out", help="where to write the seat table; without it the report goes to stdout only")
    ap.add_argument("--dry-run", dest="dry_run", action="store_true", help="read and decide, write nothing")
    args = ap.parse_args(argv)

    if not args.url and not args.heat and not args.routes:
        print(json.dumps({"stage": STAGE, "ok": False, "why": "nothing to read: give --heat, --routes or --url"}))
        return 2
    if args.routes and (args.heat or args.url):
        print(json.dumps({"stage": STAGE, "ok": False,
                          "why": "the before snapshot is one thing: a --routes tally or an --heat/--url answer, "
                                 "not both"}))
        return 2
    if args.routes_after and not args.routes:
        print(json.dumps({"stage": STAGE, "ok": False,
                          "why": "--routes-after has nothing to compare against: --routes is the before snapshot"}))
        return 2
    if args.routes_after and args.heat_after:
        print(json.dumps({"stage": STAGE, "ok": False,
                          "why": "the after snapshot is one thing: --routes-after or --heat-after, not both"}))
        return 2
    if args.top_k <= 0:
        print(json.dumps({"stage": STAGE, "ok": False, "why": "--top-k has to ask for at least one seat"}))
        return 2

    hint, hint_shape = None, (None, None)
    if args.hint_mother:
        hint, why = kc.load_json(args.hint_mother)
        if hint is None:
            print(json.dumps({"stage": STAGE, "ok": False, "why": why}))
            return 1
        hint_shape = mother_shape(hint)

    before_doc, before_path = None, args.heat
    if args.routes:
        nl = args.route_layers if args.route_layers else hint_shape[0]
        ne = args.route_experts if args.route_experts else hint_shape[1]
        if not nl or not ne:
            print(json.dumps({"stage": STAGE, "ok": False,
                              "why": ("a --routes tally is a bare array of counts: name the model it belongs to with "
                                      "--route-layers/--route-experts, or give a --hint-mother portrait")}))
            return 2
        cells, why = kc.read_routes(args.routes, nl, ne)
        if cells is None:
            print(json.dumps({"stage": STAGE, "ok": False, "why": why}))
            return 1
        before_doc, before_path = heat_from_routes_or_refuse(cells, nl, ne, args.routes)
        if before_doc is None:
            print(json.dumps({"stage": STAGE, "ok": False, "why": before_path}))
            return 1
    elif args.url:
        before_doc, why = fetch_heat(args.url)
        if before_doc is None:
            print(json.dumps({"stage": STAGE, "ok": False, "why": why}))
            return 1
    else:
        before_doc, why = kc.load_json(args.heat)
        if before_doc is None:
            print(json.dumps({"stage": STAGE, "ok": False, "why": why}))
            return 1

    after_doc = None
    if args.routes_after:
        cells, why = kc.read_routes(args.routes_after, before_doc["layers"], before_doc["experts"])
        if cells is None:
            print(json.dumps({"stage": STAGE, "ok": False, "why": why}))
            return 1
        after_doc, why = heat_from_routes_or_refuse(cells, before_doc["layers"], before_doc["experts"],
                                                    args.routes_after)
        if after_doc is None:
            print(json.dumps({"stage": STAGE, "ok": False, "why": why}))
            return 1
    elif args.heat_after:
        after_doc, why = kc.load_json(args.heat_after)
        if after_doc is None:
            print(json.dumps({"stage": STAGE, "ok": False, "why": why}))
            return 1

    report, why = build(before_doc, after_doc, top_k=args.top_k, hint=hint, mother_fp=args.mother_fp)
    if report is None:
        print(json.dumps({"stage": STAGE, "ok": False, "why": why}, ensure_ascii=False))
        return 1
    report["ok"] = True
    report["heat_source"] = ("routes" if args.routes else ("url" if args.url else "saved"))
    report["inputs"] = {"heat": (before_path or args.url) if not args.routes else "",
                        "heat_after": args.heat_after or "",
                        "routes": args.routes or "", "routes_after": args.routes_after or "",
                        "hint_mother": args.hint_mother or ""}
    if args.out and not args.dry_run:
        kc.dump_json(args.out, report)
        report["written"] = args.out
    elif args.dry_run:
        report["written"] = None
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
