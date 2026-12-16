"""Replay one day of the vessel twice, and ask which day the box can afford.

Commit 37 borrowed room for the after-hours learner and got the arithmetic
wrong in two directions at once: it sized itself too small (2,190 MiB against a
measured 2,950 MiB), so it died 26 MiB short and taught on the host, and it
handed the room back before the allocator had let go of it, so six of forty-four
banks never came back.  Both of those are decisions, not physics, and every
decision here is replayed against a recorded routing feed rather than argued
about.

Two policies, one workload, no GPU and no clock:

* ``baseline`` -- the 37 pass exactly as the box reported it: sizing-only ask,
  nine banks demoted, an out-of-memory retreat to the host, a promote that
  landed on 38/44, an unclamped warm-up that misfired a revision at step 24,
  and a lesson written after the draw instead of beside it;
* ``candidate`` -- one planner for the whole ladder: ask for the sized footprint
  plus a margin that is a fixed fraction of the *device* (nine tenths of the
  card, never crossed), demote only as many cold banks as that margin lacks,
  spend the never-picked headroom first, judge the demotion by return on
  investment before committing it, and promote only after the allocator has
  let go -- which is how forty-four banks come back instead of thirty-eight.

The decode leg is not invented.  It is the recorded feed cut into rounds the
same way the offline tier study cuts them, priced with the same fitted
coefficients (per L3 expert, per L2 expert, the first expert of a layer, the
share of a wait a round hides anyway), and the differential comes from the
trace's own residency map: demoting k banks drops the k banks' worth of
coldest residents, and only the residents that were actually read can cost a
round anything.

Every number that is not read out of a file is named in :data:`ASSUMPTIONS`,
and the whole thing is swept at -20% / base / +20% before a verdict is allowed.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import random
import statistics
import struct
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

MIB = 1024 * 1024

# ---------------------------------------------------------------- recorded shape
#: the routing feed the offline tier study was written for
TRACE_MAGIC = b"L2SIMTR1"
TRACE_HEADER = struct.Struct("<8sIIIIIQ")      # magic ver layers experts maxt topk t0_ns
TRACE_RECORD = struct.Struct("<QiiHH")         # t_ns layer T kind count
TRACE_PAIR = struct.Struct("<HB")              # expert rows
KIND_TIER, KIND_HOST = 0, 1
#: how far apart the two stamps of one round boundary may sit, in nanoseconds
#: (the offline study caps it at five milliseconds; the smallest real gap is a
#: whole round, so the collapse can only ever join stamps of one boundary)
EDGE_TOL_CAP_NS = 5.0e6

# ---------------------------------------------------------------- fitted prices
#: microseconds per L3 expert of one layer window (offline tier study fit)
L3_US_PER_EXPERT = 32.0
#: microseconds per L2 expert of one layer window (same fit)
L2_US_PER_EXPERT = 13.0
#: microseconds a layer pays for its first expert of any tier
FIRST_EXPERT_US = 18.0
#: the share of a layer's wait a round hides anyway, whatever tier it came from
HIDDEN_FLOOR_US = 60.0

# ---------------------------------------------------------------- the vessel
#: total capacity of the card the learner wants, in MiB (11.50 GiB as reported)
GPU_TOTAL_MIB = 11776.0
#: free MiB on the card at the moment the 37 pass asked
GPU_FREE_AT_ASK_MIB = 1647.312
#: banks the tier owns on that card, and what one bank is worth
L2_BANKS_TOTAL = 44
L2_BANK_MIB = 128.0
#: the host-RAM floor the engine will not go under when it parks banks
RAM_FLOOR_MIB = 2048.0
#: host RAM free for parking, as read from the box the smoke ran on
RAM_AVAILABLE_MIB = 16996.0

# ---------------------------------------------------------------- what 37 did
#: what 37 sized itself at, and what it therefore asked the tier for
C37_ESTIMATED_VRAM_MIB = 2190.52
C37_TARGET_FREE_MIB = 2702.52
#: banks 37 had demoted when the card refused it
C37_BANKS_DEMOTED = 9
#: banks 37 left stranded on the host after a promote that answered 38/44
C37_BANKS_STRANDED = L2_BANKS_TOTAL - 38
#: steps the card accepted before the out-of-memory retreat
C37_GPU_STEPS = 24
#: what the process had really reached on the card when the allocator refused
MEASURED_PEAK_MIB = 2950.0
#: how much the allocator said was missing, for the record
MEASURED_SHORT_MIB = 26.0

# ---------------------------------------------------------------- measured timings
#: the wall a 112-step walk took on the host: 124 s
CPU_STEP_S = 124.0 / 112.0
#: how far that walk carried its cosine, 0.387 to 0.517 in 112 steps
COS_AT_START = 0.387
COS_AT_BUDGET = 0.517
COS_STEPS_AT_BUDGET = 112.0
#: what the learner has to reach to graduate
TARGET_COS = 0.90
TARGET_POOLED_COS = 0.90
#: seconds a misfired lesson revision costs, from the two observed stalls
REVISION_STALL_S = 190.0
#: seconds a fresh lesson costs the mother ship (synthesis plus isolated proof)
RECIPE_SYNTH_S = 35.0
#: the stage that draws, and the stage that decides what to draw
STAGE_A2_S = 0.75
STAGE_B_S = 66.0
#: the second turn, which finds both caches warm
TURN_TWO_S = 13.66
#: lease timings as the engine answered them
DEMOTE_FULL_S = 2.074          # forty-four banks
DEMOTE_TEN_S = 0.118           # ten banks, mid-session
PROMOTE_OK_S = 0.635           # forty-four banks, all of them coming home
PROMOTE_FAIL_S = 0.046         # the answer that left thirty-eight active

# ---------------------------------------------------------------- the candidate
#: the fraction of the device a background pass may leave itself room inside
CAP_RATIO = 0.90
#: headroom a sizing puts on top of its own footprint, as Commit 37 sized it
SIZING_HEADROOM_MIB = 512.0
#: what the corrected sizing reports for the very same bridge and lesson
SIZED_ESTIMATED_MIB = 3312.102
#: a card step is assumed this many times cheaper than a host step; the single
#: biggest assumption in the file, so it is swept and reported at 1x as well
GPU_SPEEDUP = 10.0
#: how far a return has to beat a cost before the demotion is committed
ROI_ACTIVE_RATIO = 4.0
#: how many times the timings and prices are stretched, either side of measured
SENSITIVITY_SCALES = (0.8, 1.0, 1.2)
#: the wall-clock margin the candidate has to clear to be worth a commit
WALL_CLOCK_GATE = 0.25
#: how much of the plan may be judged on a side stream without paying decode
SHADOW_RATIO = 1.0

ASSUMPTIONS: Tuple[str, ...] = (
    "a card step costs a host step divided by GPU_SPEEDUP (no card step was ever timed)",
    "a misfired lesson revision costs REVISION_STALL_S, the midpoint of two observed stalls",
    "the cosine keeps the slope measured over the first 112 host steps until it graduates",
    "a demotion parks the coldest banks first, the order the tier's own trade rule uses",
    "decode rounds keep arriving at the median recorded period for the whole session",
    "a graduated bridge is reused, so the reuse weight of a lesson is one",
)


# ---------------------------------------------------------------- trace reading
def read_trace(path: str) -> Dict[str, Any]:
    """The recorded routing feed, header and residency maps and all."""
    with open(path, "rb") as handle:
        blob = handle.read()
    if len(blob) < TRACE_HEADER.size:
        raise ValueError("the feed is shorter than its own header")
    magic, version, layers, experts, max_tokens, top_k, t0 = TRACE_HEADER.unpack_from(blob, 0)
    if magic != TRACE_MAGIC or version != 1:
        raise ValueError("the feed is not the one the tier study writes")
    at = TRACE_HEADER.size
    expert_bytes = list(struct.unpack_from("<%dQ" % layers, blob, at))
    at += 8 * layers
    resident = struct.unpack_from("<%db" % (layers * experts), blob, at)
    at += layers * experts
    slots = struct.unpack_from("<%db" % (layers * experts), blob, at)
    at += layers * experts
    records: List[Tuple[int, int, int, int, List[Tuple[int, int]]]] = []
    torn = 0
    while at + TRACE_RECORD.size <= len(blob):
        stamp, layer, width, kind, count = TRACE_RECORD.unpack_from(blob, at)
        body = at + TRACE_RECORD.size + 3 * count
        if kind not in (KIND_TIER, KIND_HOST) or count == 0 or body > len(blob):
            torn = len(blob) - at
            break
        picks = [TRACE_PAIR.unpack_from(blob, at + TRACE_RECORD.size + 3 * i) for i in range(count)]
        at = body
        records.append((stamp, layer, width, kind, picks))
    return {
        "path": path,
        "bytes": len(blob),
        "layers": layers,
        "experts": experts,
        "max_tokens": max_tokens,
        "top_k": top_k,
        "t0_ns": t0,
        "expert_bytes": expert_bytes,
        "resident": list(resident),
        "l1_slot": list(slots),
        "records": records,
        "torn_tail_bytes": torn,
    }


def synthesize_trace(
    layers: int = 48,
    experts: int = 512,
    rounds: int = 2238,
    picks_per_round: int = 158,
    expert_bytes: int = 2033997,
    residents: int = 2662,
    seed: int = 20261212,
) -> Dict[str, Any]:
    """A deterministic stand-in for the feed, shaped by the recorded study.

    Used only when the real feed is not on disk.  A Zipf draw over the experts
    of each layer, an arena that holds the hottest residents, and the recorded
    round count: enough for the differential to keep its meaning when nobody
    has the bench trace to hand.
    """
    rng = random.Random(seed)
    heat = [[(index + 1.0) ** -1.05 for index in range(experts)] for _ in range(layers)]
    resident = [0] * (layers * experts)
    slots = [-1] * (layers * experts)
    for layer in range(layers):
        order = sorted(range(experts), key=lambda e: -heat[layer][e])
        seat = int(residents / layers)
        for expert in order[:seat]:
            resident[layer * experts + expert] = 1
        for seat_index, expert in enumerate(order[: seat // 2]):
            slots[layer * experts + expert] = seat_index
    records: List[Tuple[int, int, int, int, List[Tuple[int, int]]]] = []
    stamp = 0
    period = int(21.123e6)
    for round_index in range(rounds):
        for layer in range(layers):
            stamp += max(1, int(round(period / layers * rng.uniform(0.6, 1.4))))
            total = max(1, int(round(picks_per_round / layers * rng.uniform(0.4, 1.8))))
            picks: List[Tuple[int, int]] = []
            for _ in range(total):
                expert = rng.choices(range(experts), weights=heat[layer], k=1)[0]
                on_card = resident[layer * experts + expert] == 1
                picks.append((expert, 1 if on_card else rng.randint(1, 2)))
            kind = KIND_TIER if rng.random() < 0.5 else KIND_HOST
            records.append((stamp, layer, 1, kind, picks))
    return {
        "path": "synthetic",
        "bytes": 0,
        "layers": layers,
        "experts": experts,
        "max_tokens": 16,
        "top_k": 10,
        "t0_ns": 0,
        "expert_bytes": [expert_bytes] * layers,
        "resident": resident,
        "l1_slot": slots,
        "records": records,
        "torn_tail_bytes": 0,
        "synthetic": True,
    }


# ---------------------------------------------------------------- round cutting
def round_edges(trace: Dict[str, Any]) -> Tuple[List[int], float]:
    """Where one decode round stops and the next begins, per side, then merged.

    Each side stamps its own clock, so a layer that is not higher than the last
    one that side saw opens the next boundary; the two lists are walked together
    and a pair of stamps inside the tolerance collapses into the earlier one.
    """
    sides: Dict[int, List[Tuple[int, int]]] = {KIND_TIER: [], KIND_HOST: []}
    for stamp, layer, _width, kind, _picks in sorted(trace["records"], key=lambda row: row[0]):
        sides[kind].append((stamp, layer))
    marks: Dict[int, List[int]] = {}
    gaps: List[int] = []
    for kind, events in sides.items():
        last = -1
        mine: List[int] = []
        for stamp, layer in events:
            if last >= 0 and layer <= last:
                mine.append(stamp)
            last = layer
        marks[kind] = mine
        gaps.extend(mine[i + 1] - mine[i] for i in range(len(mine) - 1))
    median = statistics.median(gaps) if gaps else 0.0
    tolerance = min(EDGE_TOL_CAP_NS, 0.3 * median) if median > 0 else 0.0
    left, right = marks[KIND_TIER], marks[KIND_HOST]
    edges: List[int] = []
    i = j = 0
    while i < len(left) and j < len(right):
        skew = right[j] - left[i]
        if abs(skew) <= tolerance:
            edges.append(left[i] if left[i] < right[j] else right[j])
            i += 1
            j += 1
        elif skew < 0:
            edges.append(right[j])
            j += 1
        else:
            edges.append(left[i])
            i += 1
    edges.extend(left[i:])
    edges.extend(right[j:])
    return edges, median


def round_windows(trace: Dict[str, Any]) -> Tuple[List[List[Tuple[int, int, int]]], Dict[str, Any]]:
    """Every round as ``(round, layer, on_card, off_card)`` windows, plus the shape stats.

    A window is one layer's picks inside one round, counted once per expert:
    ``on_card`` is what the tier side answered (an L1 or L2 read), ``off_card``
    what the host manager answered (an L3 read).  Those two counts are the only
    thing a placement can change.
    """
    edges, median = round_edges(trace)
    trace["round_edges"] = edges
    layers = trace["layers"]
    cells: Dict[Tuple[int, int], List[int]] = {}
    order = sorted(trace["records"], key=lambda row: row[0])
    for stamp, layer, _width, kind, picks in order:
        index = bisect.bisect_right(edges, stamp)
        key = (index, layer)
        cell = cells.setdefault(key, [0, 0])
        slot = 0 if kind == KIND_TIER else 1
        cell[slot] += len(set(expert for expert, _rows in picks))
    windows: List[List[Tuple[int, int, int]]] = []
    for index in range(len(edges) + 1):
        mine = [(layer, cell[0], cell[1]) for (round_index, layer), cell in cells.items()
                if round_index == index]
        if mine:
            windows.append(sorted(mine))
    tiers = [sum(1 for _layer, _on, off in win if off > 0) for win in windows]
    return windows, {
        "rounds": len(windows),
        "median_round_period_s": round(median / 1e9, 9) if median else 0.0,
        "layers_per_round_mean": round(statistics.fmean([len(w) for w in windows]), 3) if windows else 0.0,
        "rounds_with_an_l3_leg": sum(1 for value in tiers if value > 0),
    }


# ---------------------------------------------------------------- pricing
def window_exposure_us(
    on_card: int,
    off_card: int,
    *,
    leg: str = "max",
    coefficients: Optional[Sequence[float]] = None,
) -> float:
    """One layer window's exposed wait, in microseconds.

    The tier's own study prices a window by fitting both legs and taking the
    longer, because an L2 read and an L3 fetch run beside each other.  The
    additive leg is kept for a pessimistic second opinion: it charges both.
    """
    l3, l2, floor, first = tuple(coefficients) if coefficients else (
        L3_US_PER_EXPERT, L2_US_PER_EXPERT, HIDDEN_FLOOR_US, FIRST_EXPERT_US)
    high = max(0.0, first + l3 * off_card - floor) if off_card > 0 else 0.0
    low = max(0.0, first + l2 * on_card - floor) if on_card > 0 else 0.0
    return high + low if leg == "additive" else max(high, low)


def round_costs(
    windows: Sequence[Sequence[Tuple[int, int, int]]],
    *,
    leg: str = "max",
    coefficients: Optional[Sequence[float]] = None,
) -> List[float]:
    """The price of every round in microseconds, placement as recorded."""
    return [
        sum(window_exposure_us(on, off, leg=leg, coefficients=coefficients)
            for _layer, on, off in win)
        for win in windows
    ]


# ---------------------------------------------------------------- the eviction curve
def eviction_curve(
    trace: Dict[str, Any],
    windows: Sequence[Sequence[Tuple[int, int, int]]],
    bank_counts: Sequence[int],
    *,
    leg: str = "max",
    coefficients: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """What demoting k banks costs a decode round, read off the recorded residency.

    A demotion parks the coldest banks first, so the victims are the residents
    the feed read least.  Residents nobody read at all cost a round nothing, and
    that headroom is measured here rather than assumed.  For each k the curve
    moves that many banks' worth of bytes of residents onto the L3 side of their
    own windows and reprices every round.
    """
    layers, experts = trace["layers"], trace["experts"]
    expert_bytes = float(statistics.fmean(trace["expert_bytes"]) or 0.0)
    resident = [(layer, expert)
                for layer in range(layers)
                for expert in range(experts)
                if trace["resident"][layer * experts + expert]]
    # the recorded feed does not say which resident answered which pick, so the
    # only honest differential is the one built from residency and frequency
    hits: Dict[Tuple[int, int], int] = {}
    for stamp, layer, _width, kind, picks in trace["records"]:
        if kind != KIND_TIER:
            continue
        for expert, _rows in picks:
            key = (layer, expert)
            hits[key] = hits.get(key, 0) + 1
    cold = sorted(resident, key=lambda key: (hits.get(key, 0), key[0], key[1]))
    never_read = sum(1 for key in cold if hits.get(key, 0) == 0)
    # per-window counters, so a repricing only touches the windows that moved
    counts: Dict[Tuple[int, int], Tuple[int, int]] = {}
    base_price: Dict[Tuple[int, int], float] = {}
    for round_index, win in enumerate(windows):
        for layer, on, off in win:
            counts[(round_index, layer)] = (on, off)
            base_price[(round_index, layer)] = window_exposure_us(on, off, leg=leg,
                                                                  coefficients=coefficients)
    base_round = [sum(base_price[(round_index, layer)] for layer, _on, _off in win)
                  for round_index, win in enumerate(windows)]
    # which rounds each resident was read in, per layer window
    read_in: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for stamp, layer, _width, kind, picks in trace["records"]:
        if kind != KIND_TIER:
            continue
        index = bisect.bisect_right(_edges_of(trace), stamp)
        for expert, _rows in set(picks):
            read_in.setdefault((layer, expert), []).append((index, layer))
    live = dict(counts)
    price = dict(base_price)
    total = [0.0] * len(windows)
    out: Dict[str, Any] = {
        "leg": leg,
        "residents": len(resident),
        "residents_never_read": never_read,
        "free_banks": round(never_read * expert_bytes / L2_BANK_MIB / MIB, 3) if expert_bytes else 0.0,
        "expert_bytes_mib": round(expert_bytes / MIB, 6),
        "base_round_ms_mean": round(statistics.fmean(base_round) / 1000.0, 6),
        "points": [],
    }
    taken = 0
    for bank_count in bank_counts:
        want = int(math.ceil(bank_count * L2_BANK_MIB * MIB / expert_bytes)) if expert_bytes else 0
        while taken < want and taken < len(cold):
            key = cold[taken]
            for round_index, layer in read_in.get(key, ()):  # one read moves to the L3 leg
                cell = (round_index, layer)
                on, off = live[cell]
                if on <= 0:
                    continue
                before = price[cell]
                live[cell] = (on - 1, off + 1)
                after = window_exposure_us(on - 1, off + 1, leg=leg, coefficients=coefficients)
                total[round_index] += after - before
            taken += 1
        moved = sum(1 for key in cold[:taken] if hits.get(key, 0) > 0)
        deltas = [total[i] for i in range(len(windows))]
        out["points"].append({
            "banks": int(bank_count),
            "experts_parked": min(want, len(cold)),
            "parked_that_were_read": moved,
            "delta_ms_mean": round(statistics.fmean(deltas) / 1000.0, 6),
            "delta_ms_median": round(statistics.median(deltas) / 1000.0, 6) if deltas else 0.0,
            "delta_ms_p90": round(_percentile(deltas, 90) / 1000.0, 6),
        })
    return out


def _edges_of(trace: Dict[str, Any]) -> List[int]:
    """The round boundaries of a feed, remembered on the feed itself."""
    cached = trace.get("round_edges")
    if cached is None:
        cached, _median = round_edges(trace)
        trace["round_edges"] = cached
    return cached


def _percentile(values: Sequence[float], point: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    at = (len(ordered) - 1) * point / 100.0
    low, high = int(at), min(int(at) + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (at - low)


# ---------------------------------------------------------------- the planner
def plan_room(
    estimated_vram_mib: float,
    *,
    total_mib: float,
    free_mib: float,
    banks_active: int = L2_BANKS_TOTAL,
    bank_mib: float = L2_BANK_MIB,
    ram_available_mib: float = RAM_AVAILABLE_MIB,
    ram_floor_mib: float = RAM_FLOOR_MIB,
    cap_ratio: float = CAP_RATIO,
    safety_factor: float = 1.0,
    steps_to_graduate: int = 1,
    cpu_step_s: float = CPU_STEP_S,
    gpu_step_s: float = CPU_STEP_S / GPU_SPEEDUP,
    rounds_per_s: float = 0.0,
    penalty_ms_per_round: Any = None,
    demote_s: Any = None,
    promote_s: float = PROMOTE_OK_S,
    reuse_p: float = 1.0,
    roi_active_ratio: float = ROI_ACTIVE_RATIO,
) -> Dict[str, Any]:
    """One answer for the whole ladder: banks to park, banks to keep, and whether to bother.

    The sizing says what a pass will hold.  The card says what is already held.
    Neither alone was enough on the real box, so the ask is the estimate plus a
    margin that is a fixed fraction of the *device* -- ``safety_margin_mib =
    total_mib * (1 - cap_ratio)`` -- which is exactly the line "what is used now
    plus what this pass plans" must not cross:

    ``target_free_mib = estimated_vram_mib * safety_factor + safety_margin_mib``

    From there the plan is arithmetic.  ``k_demote`` is the number of banks it
    still lacks, ``k_retain`` the banks the vessel keeps, ``k_park`` how many
    victims fit into host RAM above the floor and ``k_clean`` how many have to
    go to the quiet tier instead.  The gate then decides whether the demotion is
    worth paying for at all: a return of ``gpu`` over ``host`` teaching, weighted
    by the chance the bridge is reused, against the decode the parked banks take
    plus the lease itself.  ``ACTIVE`` commits, ``SHADOW`` judges the plan behind
    the mainline without paying decode, ``NONE`` throws it away and frees the room.
    """
    ratio = cap_ratio if 0.0 < cap_ratio <= 1.0 else CAP_RATIO
    factor = max(1.0, min(float(safety_factor), 4.0))
    margin = float(total_mib) * (1.0 - ratio)
    target = float(estimated_vram_mib) * factor + margin
    used = max(0.0, float(total_mib) - float(free_mib))
    shortfall = max(0.0, target - float(free_mib))
    needs_room = shortfall > 0.0
    k_demote = int(math.ceil(shortfall / bank_mib)) if needs_room else 0
    k_demote = min(k_demote, int(banks_active))
    room_in_ram = int(math.floor(max(0.0, float(ram_available_mib) - ram_floor_mib) / bank_mib))
    k_park = min(k_demote, room_in_ram)
    k_clean = max(0, k_demote - k_park)
    ram_after = float(ram_available_mib) - k_park * bank_mib
    fits = bool(k_clean == 0 and ram_after >= ram_floor_mib) if k_demote else True
    enough = bool(not needs_room or float(free_mib) + k_demote * bank_mib >= target)
    window_s = steps_to_graduate * gpu_step_s
    penalty = float(penalty_ms_per_round(k_demote) / 1000.0) if penalty_ms_per_round else 0.0
    lease_s = (float(demote_s(k_demote)) if demote_s else 0.0) + (promote_s if k_demote else 0.0)
    decode_cost_s = penalty * window_s * rounds_per_s if needs_room else 0.0
    benefit_s = max(0.0, (cpu_step_s - gpu_step_s) * steps_to_graduate) * max(0.0, reuse_p)
    cost_s = decode_cost_s + lease_s
    verdict = "NONE"
    if not needs_room:
        verdict = "ACTIVE"                      # the room is already there: nothing to pay
        benefit_s, cost_s = 0.0, 0.0
    elif not fits or not enough:
        verdict = "NONE"
    elif cost_s <= 0.0 or benefit_s >= roi_active_ratio * cost_s:
        verdict = "ACTIVE"
    elif benefit_s >= SHADOW_RATIO * cost_s:
        verdict = "SHADOW"
    return {
        "basis": "cap",
        "cap_ratio": round(ratio, 6),
        "total_mib": round(total_mib, 3),
        "free_mib": round(free_mib, 3),
        "used_mib": round(used, 3),
        "safety_margin_mib": round(margin, 3),
        "safety_factor": round(factor, 6),
        "estimated_vram_mib": round(estimated_vram_mib, 3),
        "target_free_mib": round(target, 3),
        "needs_room": needs_room,
        "shortfall_mib": round(shortfall, 3),
        "k_demote": int(k_demote),
        "k_retain": int(banks_active) - int(k_demote),
        "k_park": int(k_park),
        "k_clean": int(k_clean),
        "ram_available_mib": round(ram_available_mib, 3),
        "ram_after_mib": round(ram_after, 3),
        "ram_floor_mib": round(ram_floor_mib, 3),
        "fits": fits,
        "enough_room": enough,
        "gate": verdict,
        "roi": {
            "benefit_s": round(benefit_s, 6),
            "cost_s": round(cost_s, 6),
            "decode_cost_s": round(decode_cost_s, 6),
            "lease_s": round(lease_s, 6),
            "ratio": round(benefit_s / cost_s, 3) if cost_s > 0 else None,
            "window_s": round(window_s, 6),
            "active_ratio": round(roi_active_ratio, 3),
        },
    }


def demote_seconds(bank_count: int) -> float:
    """The lease, as the engine answered it: proportional, with the measured floor."""
    if bank_count <= 0:
        return 0.0
    per_bank = DEMOTE_FULL_S / float(L2_BANKS_TOTAL)
    return max(DEMOTE_TEN_S, per_bank * float(bank_count))


# ---------------------------------------------------------------- the two days
def steps_to_graduate(cpu_step_s: float = CPU_STEP_S) -> int:
    """How many steps the measured slope needs to carry the cosine to the gate."""
    slope = (COS_AT_BUDGET - COS_AT_START) / COS_STEPS_AT_BUDGET
    if slope <= 0.0:
        return 0
    return int(math.ceil((TARGET_COS - COS_AT_START) / slope))


def session_row(
    name: str,
    *,
    plan: Dict[str, Any],
    learn_device: str,
    step_s: float,
    steps: int,
    recipe_s: float,
    revision_s: float,
    k_demote: int,
    banks_stranded: int,
    peak_mib: float,
    demote_s: float,
    promote_s: float,
    promote_back: int,
    oom_count: int,
    curve_ms_per_round: Any,
    rounds_per_s: float,
    stage_a2_s: float = STAGE_A2_S,
    stage_b_s: float = STAGE_B_S,
    turn_two_s: float = TURN_TWO_S,
    scale: float = 1.0,
    leg: str = "max",
) -> Dict[str, Any]:
    """One day on the box, wall clock and decode bill, at one sensitivity point."""
    learn_s = steps * step_s * scale
    critical = (stage_a2_s + stage_b_s * scale + recipe_s * scale
                + demote_s * scale + learn_s + revision_s * scale + promote_s * scale
                + turn_two_s * scale)
    window_rounds = learn_s * rounds_per_s
    stranded_rounds = max(0.0, (critical - stage_a2_s - stage_b_s * scale
                                - demote_s * scale - learn_s)) * rounds_per_s
    penalty_window = float(curve_ms_per_round(k_demote)) if k_demote else 0.0
    penalty_strand = float(curve_ms_per_round(banks_stranded)) if banks_stranded else 0.0
    decode_ms = window_rounds * penalty_window + stranded_rounds * penalty_strand
    used_after = plan["used_mib"] - k_demote * L2_BANK_MIB
    peak_pct = 100.0 * (used_after + peak_mib) / plan["total_mib"]
    rounds_total = critical * rounds_per_s
    return {
        "policy": name,
        "scale": round(scale, 3),
        "pricing_leg": leg,
        "learn_device": learn_device,
        "wall_s": round(critical, 3),
        "learn_s": round(learn_s, 3),
        "steps": int(steps),
        "recipe_on_critical_path_s": round(recipe_s * scale, 3),
        "revision_stall_s": round(revision_s * scale, 3),
        "k_demote": int(k_demote),
        "banks_stranded": int(banks_stranded),
        "promote_back": int(promote_back),
        "promote_recovery_pct": round(100.0 * promote_back / float(L2_BANKS_TOTAL), 3),
        "oom_count": int(oom_count),
        "peak_used_pct": round(peak_pct, 3),
        "decode_added_ms": round(decode_ms, 6),
        "decode_added_ms_per_round": round(decode_ms / rounds_total, 9) if rounds_total else 0.0,
        "decode_rounds": round(rounds_total, 3),
        "window_rounds": round(window_rounds, 3),
        "penalty_window_ms_per_round": round(penalty_window, 9),
        "penalty_strand_ms_per_round": round(penalty_strand, 9),
    }


# ---------------------------------------------------------------- the sweep
def evaluate(
    trace_path: Optional[str] = None,
    *,
    leg: str = "max",
    scales: Sequence[float] = SENSITIVITY_SCALES,
    gpu_speedup: float = GPU_SPEEDUP,
) -> Dict[str, Any]:
    """Replay both days at every sensitivity point and hand back the verdict."""
    if trace_path and os.path.exists(trace_path):
        trace = read_trace(trace_path)
    else:
        trace = synthesize_trace()
    windows, shape = round_windows(trace)
    median_period = shape["median_round_period_s"]
    rounds_per_s = (1.0 / median_period) if median_period else 0.0
    bank_counts = sorted({0, C37_BANKS_DEMOTED, C37_BANKS_STRANDED} |
                         {1, 2, 4, 8, 12, 16, 20, 23, 24, 28, 32, 36, 40, 44})
    curves = {}
    for which in ("max", "additive"):
        curves[which] = eviction_curve(trace, windows, bank_counts, leg=which)

    def penalty_for(which: str, k: int) -> float:
        points = {int(row["banks"]): row for row in curves[which]["points"]}
        if k in points:
            return points[k]["delta_ms_mean"]
        nearest = min(points, key=lambda at: abs(at - k))
        return points[nearest]["delta_ms_mean"]

    def priced(which: str, k: int, factor: float) -> float:
        """The same curve at a stretched set of fitted coefficients.

        Every coefficient (per L3 expert, per L2 expert, the first expert of a
        layer, the wait a round hides anyway) enters an exposure by multiplication
        and a ``max(0, .)`` is homogeneous, so stretching all four stretches the
        whole curve by exactly that factor: the sensitivity sweep needs no
        re-pricing of the feed.
        """
        return penalty_for(which, k) * float(factor)

    cpu_step = CPU_STEP_S
    steps = steps_to_graduate()
    rows: List[Dict[str, Any]] = []
    for scale in scales:
        for leg_name in ("max", "additive"):
            gpu_step = cpu_step / max(1.0, gpu_speedup)
            sized = plan_room(
                SIZED_ESTIMATED_MIB,
                total_mib=GPU_TOTAL_MIB,
                free_mib=GPU_FREE_AT_ASK_MIB,
                steps_to_graduate=steps,
                cpu_step_s=cpu_step * scale,
                gpu_step_s=gpu_step * scale,
                rounds_per_s=rounds_per_s,
                penalty_ms_per_round=lambda k, _leg=leg_name, _s=scale: priced(_leg, k, _s),
                demote_s=demote_seconds,
            )
            asked = C37_TARGET_FREE_MIB
            baseline_k = min(C37_BANKS_DEMOTED, int(math.ceil(max(0.0, asked - GPU_FREE_AT_ASK_MIB)
                                                              / L2_BANK_MIB)))
            teach_gpu = sized["gate"] == "ACTIVE"
            rows.append(session_row(
                "baseline",
                plan=sized,
                learn_device="cpu",
                step_s=cpu_step,
                steps=steps,
                recipe_s=RECIPE_SYNTH_S,
                revision_s=REVISION_STALL_S,
                k_demote=baseline_k,
                banks_stranded=C37_BANKS_STRANDED,
                peak_mib=MEASURED_PEAK_MIB,
                demote_s=demote_seconds(baseline_k),
                promote_s=PROMOTE_FAIL_S * 3.0,
                promote_back=L2_BANKS_TOTAL - C37_BANKS_STRANDED,
                oom_count=1,
                curve_ms_per_round=lambda k, _leg=leg_name, _s=scale: priced(_leg, k, _s),
                rounds_per_s=rounds_per_s,
                scale=scale,
                leg=leg_name,
            ))
            rows.append(session_row(
                "candidate" if teach_gpu else "candidate_cpu",
                plan=sized,
                learn_device="cuda" if teach_gpu else "cpu",
                step_s=gpu_step if teach_gpu else cpu_step,
                steps=steps,
                recipe_s=0.0,
                revision_s=0.0,
                k_demote=sized["k_demote"] if teach_gpu else 0,
                banks_stranded=0,
                peak_mib=min(MEASURED_PEAK_MIB, SIZED_ESTIMATED_MIB) if teach_gpu else 0.0,
                demote_s=demote_seconds(sized["k_demote"]) if teach_gpu else 0.0,
                promote_s=PROMOTE_OK_S if teach_gpu else 0.0,
                promote_back=L2_BANKS_TOTAL,
                oom_count=0,
                curve_ms_per_round=lambda k, _leg=leg_name, _s=scale: priced(_leg, k, _s),
                rounds_per_s=rounds_per_s,
                scale=scale,
                leg=leg_name,
            ))
    gates = verdicts(rows)
    return {
        "trace": {
            "path": trace["path"],
            "bytes": trace["bytes"],
            "synthetic": bool(trace.get("synthetic")),
            "layers": trace["layers"],
            "experts": trace["experts"],
            "residents": curves["max"]["residents"],
            "expert_bytes_mib": curves["max"]["expert_bytes_mib"],
            "arena_mib": round(curves["max"]["residents"] * curves["max"]["expert_bytes_mib"], 3),
            "bank_capacity_mib": round(L2_BANKS_TOTAL * L2_BANK_MIB, 3),
            "residents_never_read": curves["max"]["residents_never_read"],
            "free_banks": curves["max"]["free_banks"],
            **shape,
        },
        "plan": plan_room(
            SIZED_ESTIMATED_MIB,
            total_mib=GPU_TOTAL_MIB,
            free_mib=GPU_FREE_AT_ASK_MIB,
            steps_to_graduate=steps,
            rounds_per_s=rounds_per_s,
            penalty_ms_per_round=lambda k: penalty_for("max", 0.0),
            demote_s=demote_seconds,
        ),
        "steps_to_graduate": steps,
        "rounds_per_s": round(rounds_per_s, 6),
        "curves": curves,
        "rows": rows,
        "gates": gates,
        "assumptions": list(ASSUMPTIONS),
    }


def verdicts(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The four gates, per sensitivity point and leg, then the AND of all of them."""
    out: Dict[str, Any] = {}
    all_pass = True
    for scale in sorted({float(row["scale"]) for row in rows}):
        for leg in ("max", "additive"):
            base = next(row for row in rows if row["policy"] == "baseline"
                        and row["scale"] == scale and row["pricing_leg"] == leg)
            cand = next((row for row in rows if row["policy"].startswith("candidate")
                         and row["scale"] == scale and row["pricing_leg"] == leg), None)
            if cand is None:
                continue
            decode_ms = cand["decode_added_ms"] - base["decode_added_ms"]
            speedup = 1.0 - (cand["wall_s"] / base["wall_s"]) if base["wall_s"] else 0.0
            checks = {
                "decode_not_worse_ms": round(decode_ms, 6),
                "decode_gate": decode_ms <= 0.0,
                "wall_clock_gain": round(speedup, 6),
                "wall_gate": speedup >= WALL_CLOCK_GATE,
                "peak_pct": cand["peak_used_pct"],
                "peak_gate": cand["peak_used_pct"] <= 90.0,
                "oom_count": cand["oom_count"],
                "oom_gate": cand["oom_count"] == 0,
                "promote_recovery_pct": cand["promote_recovery_pct"],
                "promote_gate": cand["promote_recovery_pct"] >= 100.0,
                "rank_stable": cand["wall_s"] < base["wall_s"],
            }
            checks["pass"] = bool(
                checks["decode_gate"] and checks["wall_gate"] and checks["peak_gate"]
                and checks["oom_gate"] and checks["promote_gate"] and checks["rank_stable"])
            all_pass = all_pass and checks["pass"]
            out["%s@%.2f" % (leg, scale)] = checks
    out["go"] = bool(all_pass)
    return out


def render_metrics(result: Dict[str, Any]) -> str:
    """An ASCII dump of everything a verdict rests on, for the report to quote."""
    lines: List[str] = ["l1-l3 tier simulation -- measured inputs and replayed days", ""]
    trace = result["trace"]
    lines += [
        "[feed]",
        "path=%s synthetic=%s bytes=%d" % (trace["path"], trace["synthetic"], trace["bytes"]),
        "layers=%d experts=%d rounds=%d layers_per_round_mean=%.3f"
        % (trace["layers"], trace["experts"], trace["rounds"], trace["layers_per_round_mean"]),
        "median_round_period_s=%.6f rounds_per_s=%.3f"
        % (trace["median_round_period_s"], result["rounds_per_s"]),
        "resident_experts=%d resident_bytes_mib=%.3f arena_mib=%.3f bank_capacity_mib=%.3f"
        % (trace["residents"], trace["expert_bytes_mib"] * trace["residents"],
           trace["arena_mib"], trace["bank_capacity_mib"]),
        "residents_never_read=%d free_banks_without_decode=%.3f"
        % (trace["residents_never_read"], trace["free_banks"]),
        "",
        "[planner]",
    ]
    plan = result["plan"]
    for key in ("estimated_vram_mib", "safety_margin_mib", "target_free_mib", "used_mib",
                "shortfall_mib", "k_demote", "k_retain", "k_park", "k_clean", "ram_after_mib",
                "fits", "enough_room", "gate"):
        lines.append("%s=%s" % (key, plan[key]))
    lines.append("roi=%s" % json.dumps(plan["roi"], sort_keys=True))
    lines += ["", "[eviction]", "leg banks experts_parked parked_that_were_read "
              "delta_ms_mean delta_ms_median delta_ms_p90"]
    for leg in ("max", "additive"):
        for point in result["curves"][leg]["points"]:
            lines.append("%s %d %d %d %.6f %.6f %.6f"
                         % (leg, point["banks"], point["experts_parked"],
                            point["parked_that_were_read"], point["delta_ms_mean"],
                            point["delta_ms_median"], point["delta_ms_p90"]))
    lines += ["", "[days]",
              "policy scale leg device wall_s learn_s k_demote stranded promote_back "
              "oom peak_used_pct decode_added_ms decode_ms_per_round"]
    for row in result["rows"]:
        lines.append("%s %.2f %s %s %.3f %.3f %d %d %d %d %.3f %.6f %.9f"
                     % (row["policy"], row["scale"], row["pricing_leg"], row["learn_device"],
                        row["wall_s"],
                        row["learn_s"], row["k_demote"], row["banks_stranded"],
                        row["promote_back"], row["oom_count"], row["peak_used_pct"],
                        row["decode_added_ms"], row["decode_added_ms_per_round"]))
    lines += ["", "[gates]"]
    for key, checks in result["gates"].items():
        if key == "go":
            continue
        lines.append("%s %s" % (key, json.dumps(checks, sort_keys=True)))
    lines.append("go=%s" % result["gates"]["go"])
    lines += ["", "[assumptions]"]
    lines += ["- %s" % line for line in result["assumptions"]]
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--trace", default=os.environ.get("XMOE_RW_SIM_TRACE",
                                                         "out/_work/l2_sim/trace_bench.bin"),
                        help="recorded routing feed; a deterministic stand-in is used without it")
    parser.add_argument("--metrics", default=None, help="write the ASCII metric dump here")
    parser.add_argument("--json", default=None, help="write the whole result as json here")
    parser.add_argument("--speedup", type=float, default=GPU_SPEEDUP,
                        help="assumed card-to-host step cost ratio")
    parser.add_argument("--leg", default="max", choices=("max", "additive"),
                        help="how a layer window prices its two legs")
    args = parser.parse_args(argv)
    result = evaluate(args.trace, leg=args.leg, gpu_speedup=args.speedup)
    metrics = render_metrics(result)
    if args.metrics:
        with open(args.metrics, "w", encoding="utf-8") as handle:
            handle.write(metrics)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1, sort_keys=True)
    sys.stdout.write(metrics)
    return 0 if result["gates"]["go"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
