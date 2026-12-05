#!/usr/bin/env python3
"""scripts/tp/tp_solver.py - constrained GPU placement for the TP launcher.

The launcher used to place cards with a handful of shell rules: best group by VRAM bandwidth, the odd card
becomes the expert tier, a wider link turns Prefill on. That is enough for the two or three cards a desktop
has, and it is wrong for the boxes that actually matter: an integrated memory (one shared pool, so "resident"
and "host" are the same bytes), a PCIe switch behind several cards (so the uplink, not the slot, is the limit),
a display that quietly ate 3 GiB of a 12 GB card, or a CUDA toolkit that cannot build for the oldest card in
the room.

This module solves the placement instead of guessing it. It reads a description of the box plus the model it
has to carry, throws away every candidate that cannot physically run, and minimises the estimated time of one
decode round over what is left. Only the standard library is used, and memory is never touched: the caller
measured everything already.

    python3 tp_solver.py < box.json              machine-readable answer on stdout
    python3 tp_solver.py --shell --mode auto < box.json    KEY=value lines for the launcher
    python3 tp_solver.py --human --mode auto < box.json    prose for install.sh --check

Import solve() to use it without a subprocess. The answer is deterministic: candidates are walked in card
order and ties break on card index, so the same input always places the same way.
"""

import argparse
import json
import math
import sys

# ------------------------------------------------------------------ defaults
# The reference model is the 78 GB MoE the tuning was measured against: about 4.5 GiB of dense weights,
# 2.2 GiB of MTP head, 48.8 GiB of experts, and a KV cache that grows 1.5 GiB per 64 K of context. A caller
# that knows the real file size passes model_gib and every one of these scales with it.
MODEL_DEFAULTS = {
    "model_gib": 78.0,
    "dense_gib": 4.5,
    "mtp_gib": 2.2,
    "experts_gib": 48.8,
    "l1_floor_gib": 2.9,
    "max_ctx": 65536,
    "kv_per_64k_gib": 1.5,
    "mtp_required": True,
    "allow_l2_mtp": False,
    "max_l2_cards": 1,
}

# Margins. free_gib already excludes what someone else allocated, but it does not say whether that was the
# desktop, so a card that looks busy gets a margin taken off once rather than twice. planning_basis=installed
# is the second pass, used only when nothing fits: it plans the box as it would look with the server stopped,
# which is what install.sh --check is for.
OCCUPIED_PROBE_GIB = 0.8
DISPLAY_MARGIN_GIB = 1.0
BASE_MARGIN_GIB = 1.0
ARENA_MARGIN_GIB = 0.5
SHARED_MARGIN_GIB = 6.0
# What one card has to keep for everything that is not an expert, measured on real loads rather than divided out
# of a model size. A tensor-parallel pool really does split this job, and 15.2 GiB of KV cache plus workspace over
# the cards is what a long context costs there. One card splits nothing: every resident dense tensor of all 48
# layers, the MTP head, the KV cache and the runtime live on it. The 8.5 GiB that carries the load on a 12 GB
# card does not carry it on a bigger one: on a 22 GB card at 64K with MTP on, a reserve of 8.50 gave 12.82 GiB
# of experts, left 2,071 MiB standing after the dense set, and died 3 MiB wide on the first prefill buffer right
# after 940 MiB had gone to the KV cache. That fixed cost is 9.3 to 9.5 GiB, so 9.5 is the one-card number now;
# 6.8 overflowed it part way through the layers, 15.2 / 1 overflowed it the other way by leaving no expert room.
# Below 2 GiB a reserve stops meaning anything, so that is the floor.
RESERVE_ONE_CARD_GIB = 9.5
RESERVE_ONE_CARD_MAX_GIB = 11.5
RESERVE_POOL_GIB = 15.2
RESERVE_FLOOR_GIB = 2.0
RESERVE_FRAC_ONE_CARD = 0.60
RESERVE_FRAC_POOL = 0.40
# Auto sizing never spends the last of a card. Of whatever the fixed cost leaves, it uses nine tenths and puts
# the tenth - never under half a GiB - back into the reserve as headroom for prefill buffers and CUDA graphs.
# An explicit --vram-reserve-gib overrides the answer, so an operator who wants the tight number can take it.
RESERVE_HEADROOM_FRAC = 0.10
RESERVE_HEADROOM_FLOOR_GIB = 0.5

# The heat curve. Hits as a function of the GiB that stand close to the compute: 27.5 GiB of the expert set
# answers 86 % of the reads, and the next 5.5 GiB only adds about five points. A power law with that one point
# fitted (exponent 0.34) reproduces both, which is the shape a Zipf-ish routing curve has.
HEAT_REF_GIB = 27.5
HEAT_REF_HIT = 0.86
HEAT_EXP = 0.34

# Per-round cost model. h1 / h2 / h3 are the fractions of a decode round answered by the L1 cards, by the L2
# tier's own arena, and by host RAM. A resident expert on the tier is read at the tier's memory bandwidth and
# its answer comes back over the link, so the two rates combine in series.
LINK_FACTOR = {"N": 1.0, "NV": 0.98, "PIX": 0.94, "PXB": 0.9, "PHB": 0.85, "SYS": 0.85, "?": 0.85}
LINK_ORDER = {"N": 0, "NV": 1, "PIX": 2, "PXB": 3, "PHB": 4, "SYS": 5, "?": 6}
TP_SYNC_PENALTY = 0.015
UMA_L1_SHARE = 0.45
UMA_L2_SHARE = 0.9
# An integrated memory pays for itself twice: the CPU reads the same chips the GPU does, so an expert that fell
# all the way out to host RAM does not get the bus to itself. Halving the L3 rate on a shared-memory box is what
# makes "keep the model on the cards" win there instead of tying with "leave the rest on RAM".
UMA_L3_SHARE = 0.5

# An arena-resident expert is read by the tier card itself: what crosses the link is the window's activation
# rows and the answer rows (l2_dec uploads a job table and one activation blob per window, and the answer that
# comes back is the same shape), not the expert weights. So the tier answers at its own memory bandwidth, and
# the link only trims that by how much round-trip and synchronisation it costs. A narrow link trims more.
LINK_QUAL_MIN, LINK_QUAL_MAX = 0.85, 0.97
LINK_QUAL_NARROW_GBS, LINK_QUAL_WIDE_GBS = 8.0, 30.0
CPU_BW_DEFAULT_GBS = 45.0
# What the machine's own RAM can hand out per second. Two channels of DDR4-3200 answer about 35 GB/s and two
# channels of DDR5-5600 about 63, and the difference decides whether an expert that fell out to L3 costs a quarter
# of a decode round or a tenth of one - which in turn decides whether it is worth buying a second card at all.
# A caller that cannot say passes nothing and gets the old cpu_bw_gbs answer, so a box that never measured keeps
# the placement it always had. An SoC that shares its memory with the GPU is corrected by UMA_L3_SHARE, not here.
HOST_RAM_BW_DEFAULT_GBS = 45.0
HOST_RAM_BW_AARCH64_GBS = 200.0
# Under this, an expert that fell out to RAM costs so much of a decode round that buying a tier card is almost
# always right - and the loader should fill that card straight from the GGUF instead of through page-locked RAM.
HOST_RAM_BW_LOW_GBS = 40.0
PREFILL_WEIGHT = 0.05
FULL_COVERAGE = 0.01
# Below this relative gap the two placements are not a winner, they are the same answer twice: the tier link
# quality that turns h2 into a rate is an estimate between 0.85 and 0.97, and the pair moves more than two
# percent on its own. Inside the band the split wins, because tensor parallel divides the FFN maths as well
# as the bytes - which is the rule that says two equal cards behind a direct link go to TP by default.
TIE_REL_BAND = 0.02

# An arch the installed toolkit cannot build for is not a slow card, it is a card that cannot be in the room.
# sm_70 left the CUDA 13 line; everything the launcher knows about still builds on 12.x.
ARCH_MIN_CUDA = {70: (13, 0)}
TP_CARD_COUNTS = (1, 2, 3, 4, 6, 8)
MAX_CARDS = 8
MODES = ("tp+booster", "l1+booster", "tp", "single")


def _f(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _family(name):
    """Fold a marketing name into a family key: vendor and interface noise goes, a model suffix stays."""
    txt = str(name or "").lower()
    for noise in ("nvidia", "geforce", "graphics", "oc", "ramon"):
        txt = txt.replace(noise, " ")
    return " ".join(txt.split())


def heat(gib):
    """Fraction of the expert reads a set of `gib` GiB standing close enough to answer."""
    if gib <= 0:
        return 0.0
    return min(1.0, HEAT_REF_HIT * (gib / HEAT_REF_GIB) ** HEAT_EXP)


def link_quality_gbs(gbs):
    """How much of the tier's own bandwidth survives the trip over its link to the decode pool."""
    if gbs <= 0:
        return LINK_QUAL_MIN
    span = LINK_QUAL_WIDE_GBS - LINK_QUAL_NARROW_GBS
    if span <= 0:
        return LINK_QUAL_MAX
    step = min(1.0, max(0.0, (gbs - LINK_QUAL_NARROW_GBS) / span))
    return LINK_QUAL_MIN + (LINK_QUAL_MAX - LINK_QUAL_MIN) * step


def series(low, high):
    """Two rates in series: the bytes must cross both."""
    if low <= 0 or high <= 0:
        return 0.0
    return 1.0 / (1.0 / low + 1.0 / high)


# ------------------------------------------------------------------ input
def normalize(raw):
    """Fill in what the caller left out, and drop what cannot be a card."""
    inp = dict(raw or {})
    model = dict(MODEL_DEFAULTS)
    model.update({k: v for k, v in (inp.get("model") or {}).items() if k in MODEL_DEFAULTS})
    if _f(model.get("model_gib")) > 0:
        base = _f(MODEL_DEFAULTS["model_gib"])
        scale = _f(model["model_gib"]) / base
        for key in ("dense_gib", "mtp_gib", "experts_gib"):
            model[key] = _f(MODEL_DEFAULTS[key]) * scale
    inp["model"] = model

    host = {"ram_total_gib": 0.0, "ram_avail_gib": 0.0, "cpu_bw_gbs": CPU_BW_DEFAULT_GBS,
            "cuda_version": None, "host_ram_bw_gbs": None, "machine": ""}
    host.update({k: v for k, v in (inp.get("host") or {}).items() if k in host})
    if host["cpu_bw_gbs"] is None or _f(host["cpu_bw_gbs"]) <= 0:
        host["cpu_bw_gbs"] = CPU_BW_DEFAULT_GBS
    host["machine"] = str(host.get("machine") or "").strip().lower()
    inp["host"] = host

    cards, notes, dropped = [], [], []
    for idx, card in enumerate(inp.get("gpus") or []):
        if not isinstance(card, dict):
            continue
        index = card.get("index", idx)
        try:
            index = int(index)
        except (TypeError, ValueError):
            continue
        total = _f(card.get("total_gib"))
        free = _f(card.get("free_gib"))
        if total <= 0 and free <= 0:
            continue
        if total <= 0:
            total = free
        if free <= 0 or free > total:
            free = total
        one = dict(card)
        one.update({
            "index": index,
            "name": str(card.get("name") or "GPU %d" % index),
            "arch": int(_f(card.get("arch"), 75)),
            "total_gib": total,
            "free_gib": free,
            "display_active": bool(card.get("display_active")),
            "is_uma": bool(card.get("is_uma")),
            "mem_bw_gbs": _f(card.get("mem_bw_gbs")),
            "host_link_gbs": _f(card.get("host_link_gbs")),
            "pcie_upstream_group": card.get("pcie_upstream_group"),
            "pcie_upstream_gbs": _f(card.get("pcie_upstream_gbs")) or None,
        })
        if one["is_uma"] and one["host_link_gbs"] <= 0:
            one["host_link_gbs"] = one["mem_bw_gbs"]
        cards.append(one)
    if len(cards) > MAX_CARDS:
        keep = sorted(cards, key=lambda c: (-c["mem_bw_gbs"], -c["total_gib"], c["index"]))[:MAX_CARDS]
        extra = sorted(c["index"] for c in cards if c not in keep)
        dropped = extra
        cards = sorted(keep, key=lambda c: c["index"])
        notes.append("more than %d CUDA cards are visible; cards %s are left out of the placement" %
                     (MAX_CARDS, ",".join(str(i) for i in extra)))
    inp["gpus"] = cards
    inp["dropped_cards"] = dropped
    inp["probe_notes"] = notes
    inp.setdefault("topo", {})
    inp.setdefault("mode", "auto")
    inp.setdefault("forced_gpus", None)
    inp.setdefault("forced_l2_gpu", None)
    inp.setdefault("force", False)
    return inp


def parse_version(text):
    parts = str(text or "").split(".")
    try:
        return (int(parts[0]), int(parts[1]))
    except (IndexError, ValueError):
        return None


# ------------------------------------------------------------------ constraints
def effective_free(card, basis):
    """The GiB a run may actually stand on, with the desktop's share taken out once."""
    if basis == "installed":
        out = card["total_gib"] - BASE_MARGIN_GIB
        if card["display_active"]:
            out -= DISPLAY_MARGIN_GIB
        return max(0.0, out)
    out = card["free_gib"]
    if card["display_active"] or (card["total_gib"] - card["free_gib"]) >= OCCUPIED_PROBE_GIB:
        out -= DISPLAY_MARGIN_GIB
    return max(0.0, out)


def reserve_weights(model):
    """Everything a run carries beside the experts: the resident dense set, the draft head when the run has one,
    and the KV cache at the context it was asked for."""
    dense = _f(model["dense_gib"])
    mtp = _f(model["mtp_gib"]) if model.get("mtp_required") else 0.0
    kv = _f(model["kv_per_64k_gib"]) * max(1, int(_f(model["max_ctx"], 65536))) / 65536.0
    return dense + mtp + kv


def _min_card_gib(members, by_index):
    """The smallest card of the decode pool, which is the only card the reserve clamp may look at. The tier is
    deliberately left out: it answers experts and never carries the dense set, so a small booster beside a pool
    must not pull the promise the pool cards are given down to its own size."""
    sizes = [_f(by_index[m]["total_gib"]) for m in members if m in by_index]
    sizes = [x for x in sizes if x > 0]
    return min(sizes) if sizes else 0.0


def _min_usable_gib(members, by_index, basis):
    """The smallest usable footprint of the decode pool, which is the room the headroom may be priced against.
    A pool is only as big as its tightest card: promising a tenth of a room one of the cards does not have is
    how a plan that looks affordable stops dead part way through the load."""
    room = [effective_free(by_index[m], basis) for m in members if m in by_index]
    return min(room) if room else 0.0


def reserve_per_card(cards, model, min_card_gib=0.0, usable_vram=0.0):
    """What one card of the pool must keep for dense weights, the MTP head, the KV cache and the runtime.

    Two shapes, both measured rather than divided out of a model size. A tensor-parallel pool really does split
    the job, and RESERVE_POOL_GIB of KV cache and workspace is what a long context costs it. One card splits
    nothing: every resident dense tensor of all 48 layers, the draft head, the KV cache and the runtime live
    on it, and the number that carries a 78 GB MoE through the load is RESERVE_ONE_CARD_GIB. A smaller model
    needs proportionally less, so the one-card number scales with the weights it really has.
    min_card_gib is the smallest pool card: a promise a card cannot keep costs expert budget, so the answer is
    clamped to a fraction of that card, and never below the share of the weights alone.
    usable_vram is the smallest usable footprint of that same pool. A card has to live beside its experts, so
    auto sizing keeps a tenth of the room the fixed cost leaves over (RESERVE_HEADROOM_*) instead of booking
    all of it; leave it at 0 and the answer is the bare fixed cost, which is what a card's whole envelope means.
    """
    n = max(1, int(cards))
    share = reserve_weights(model)
    if n == 1:
        ref = reserve_weights(MODEL_DEFAULTS) or 1.0
        out = max(RESERVE_ONE_CARD_GIB * share / ref, share + 0.2, RESERVE_FLOOR_GIB)
        out = max(min(out, RESERVE_ONE_CARD_MAX_GIB), share + 0.2)
        frac = RESERVE_FRAC_ONE_CARD
    else:
        out = max(share, RESERVE_POOL_GIB) / n
        frac = RESERVE_FRAC_POOL
    if min_card_gib > 0:
        cap = max(RESERVE_FLOOR_GIB, frac * min_card_gib, share / n)
        out = min(out, cap)
    if usable_vram > 0:
        room = max(0.0, usable_vram - out)
        out += max(RESERVE_HEADROOM_FLOOR_GIB, RESERVE_HEADROOM_FRAC * room)
    return round(out, 2)


def l1_floor_per_card(cards, model):
    return max(0.0, _f(model["l1_floor_gib"])) / max(1, int(cards))


def capacity_ok(card, cards, model, basis="free", min_card_gib=0.0, usable_vram=0.0):
    """A card joins the pool only if what is left after its reserve can still hold something."""
    need = reserve_per_card(cards, model, min_card_gib, usable_vram) + l1_floor_per_card(cards, model)
    return effective_free(card, basis) >= need, need


def capacity_reason(card, cards, model, basis, min_card_gib=0.0, usable_vram=0.0):
    """The same sentence for every card the MTP-required capacity rule had to turn down."""
    need = reserve_per_card(cards, model, min_card_gib, usable_vram) + l1_floor_per_card(cards, model)
    room = effective_free(card, basis)
    floor = max(0.0, _f(model["l1_floor_gib"])) / max(1, int(cards))
    when = "while the rest of the box runs" if basis == "free" else "with the server stopped"
    return ("card %d (%s) has %.2f GiB usable %s; a %d-card pool must keep %.2f GiB of that for the dense "
            "weights, the MTP head and the KV cache, which leaves less than the %.2f GiB an expert pool "
            "needs" % (card["index"], card["name"].strip(), room, when, cards, need, floor))


def uma_budget_ok(candidate, inp, basis):
    """Integrated memory: the arena and the host copy are the same bytes, so they are counted once.

    A GB10 or a Grace answers cuMemInfo with the machine's own pool, so a plan that puts 100 GiB of experts
    on it and keeps the rest on RAM is asking for both halves of one pool. Checked after scoring, because the
    honest number is the one the placement would actually occupy.
    """
    cards, model = inp["by_index"], inp["model"]
    members, tier = candidate["gpus"], candidate["l2"]
    need = reserve_per_card(len(members), model, _min_card_gib(members, cards),
                            _min_usable_gib(members, cards, basis))
    shared = 0.0
    for member in members:
        if cards[member]["is_uma"]:
            shared += max(0.0, effective_free(cards[member], basis) - need)
    if tier is not None and cards[tier]["is_uma"]:
        shared += candidate["f2_gib"]
    if shared <= 0:
        return True, ""
    ram = _f(inp["host"]["ram_avail_gib"]) or _f(inp["host"]["ram_total_gib"])
    if ram <= 0:
        return True, ""
    residual = max(0.0, _f(model["experts_gib"]) - candidate["f1_gib"] - candidate["f2_gib"])
    want = shared + residual + _f(model["dense_gib"]) + _f(model["mtp_gib"]) + SHARED_MARGIN_GIB
    if want > ram:
        return False, ("the shared-memory cards of this plan take %.1f GiB of machine memory, and the experts "
                       "that stay on RAM plus the weights need %.1f GiB more: %.1f GiB of the %.1f GiB free, "
                       "so the pool would be booked twice" %
                       (shared, residual + _f(model["dense_gib"]) + _f(model["mtp_gib"]) + SHARED_MARGIN_GIB,
                        want, ram))
    return True, ""


def buildable(card, cuda):
    """(ok, reason): can the installed toolkit build a kernel for this card at all."""
    need = ARCH_MIN_CUDA.get(int(card["arch"]))
    if need and cuda and cuda >= need:
        return False, ("sm_%d cannot be built by CUDA %s (that architecture was dropped after CUDA 12.8; "
                       "use the 12.8 toolkit or a volta-forever build)" % (card["arch"], fmt_cuda(cuda)))
    return True, ""


def fmt_cuda(version):
    return "%d.%d" % version if version else "unknown"


def link_between(a, b, topo):
    table = topo or {}
    for pair in ("%d-%d" % (a, b), "%d-%d" % (b, a)):
        kind = str(table.get(pair, "")).upper()
        if kind:
            return kind
    return "?"


def group_link_factor(members, topo):
    """The worst link inside the pool: TP is only as fast as its narrowest pair."""
    if len(members) < 2:
        return LINK_FACTOR["N"], "N"
    worst = ""
    for i, a in enumerate(members):
        for b in members[i + 1:]:
            kind = link_between(a, b, topo)
            if kind.startswith("NV"):
                kind = "NV"
            if not worst or LINK_ORDER.get(kind, 6) > LINK_ORDER.get(worst, 6):
                worst = kind
    if not worst:
        worst = "N"
    return LINK_FACTOR.get(worst, LINK_FACTOR["?"]), worst


def same_class(a, b):
    """Two cards a tensor-parallel split may treat as equals: same model, or same arch and size class."""
    if _family(a["name"]) and _family(a["name"]) == _family(b["name"]):
        return True
    big, small = max(a["total_gib"], b["total_gib"]), min(a["total_gib"], b["total_gib"])
    return a["arch"] == b["arch"] and big > 0 and (big - small) / big <= 0.15


def group_eligible(members, mode, by_index, topo, force):
    """(ok, warnings): the hard rules on a pool, plus the ones --mode tp and --force are allowed to bend."""
    warns = []
    if len(members) not in TP_CARD_COUNTS:
        return False, ["a tensor-parallel pool is built for 1, 2, 3, 4, 6 or 8 cards (this is %d)" % len(members)]
    if len(members) >= 2:
        head = by_index[members[0]]
        for other in members[1:]:
            if not same_class(head, by_index[other]):
                msg = ("cards %s and %s are different enough that splitting the model across them wastes "
                       "memory" % (members[0], other))
                if force or mode == "tp":
                    warns.append(msg + " (allowed because that placement was asked for)")
                else:
                    return False, [msg]
        _factor, worst = group_link_factor(members, topo)
        if worst not in ("NV", "PIX"):
            msg = ("cards %s sit behind %s, not a direct link: tensor parallel has to cross the chipset" %
                   (",".join(str(m) for m in members), worst))
            if force or mode == "tp":
                warns.append(msg + " (allowed because that placement was asked for)")
            else:
                return False, [msg]
    return True, warns


# ------------------------------------------------------------------ scoring
def host_link_for(card, using, by_index):
    """What one card can read from host RAM while the rest of the placement runs.

    A card on its own root complex gets its own link. Cards behind one switch share its uplink, so the
    bandwidth they can each count on is the uplink divided by how many of them this placement actually drives;
    counting the slot width on both cards would double-book a wire that exists once.
    """
    own = _f(card["host_link_gbs"])
    group = card.get("pcie_upstream_group")
    up = card.get("pcie_upstream_gbs")
    if group and up and up > 0:
        peers = [other for other in using
                 if by_index[other].get("pcie_upstream_group") == group]
        share = up / max(1, len(peers))
        return min(own, share) if own > 0 else share
    return own


def l2_arena_gib(card, l2_pf, model, basis):
    """How much of the tier card the plan asks the engine to fill with experts."""
    total = card["total_gib"]
    if l2_pf == 2:
        ask = total * 0.9
    else:
        ask = total * 0.8 - 2.0
    ask = max(8.0, ask)
    room = effective_free(card, basis) - ARENA_MARGIN_GIB
    return max(0.0, min(ask, max(0.0, room)))


def host_ram_bw(inp):
    """What the machine's own RAM answers per second, in GB/s.

    The fifth axis. An expert that fell out of both the pool and the tier is read from system RAM, and how fast
    that reads is a property of the memory sticks, not of any card: two channels of DDR4 answer about half of
    what two channels of DDR5 do. A caller that never measured passes nothing and keeps the old cpu_bw_gbs
    answer, so a box that cannot say still gets the placement it always had.
    """
    raw = inp["host"].get("host_ram_bw_gbs")
    if raw is not None and _f(raw) > 0:
        return _f(raw)
    return _f(inp["host"]["cpu_bw_gbs"], CPU_BW_DEFAULT_GBS)


def score(candidate, inp):
    """The five axes folded into one number: estimated seconds for a decode round."""
    by_index, model, host = inp["by_index"], inp["model"], inp["host"]
    members, tier, l2_pf, basis = candidate["gpus"], candidate["l2"], candidate["l2_pf"], inp["basis"]
    using = list(members) + ([tier] if tier is not None else [])
    ram_bw = host_ram_bw(inp)

    mem_sum = sum(_f(by_index[m]["mem_bw_gbs"]) for m in members)
    if mem_sum <= 0:
        mem_sum = sum(by_index[m]["total_gib"] for m in members) * 30.0
    factor, worst = group_link_factor(members, inp["topo"])
    bw_l1 = mem_sum * factor * (1.0 - TP_SYNC_PENALTY * (len(members) - 1))
    if len(members) == 1 and by_index[members[0]]["is_uma"]:
        bw_l1 = mem_sum * UMA_L1_SHARE
    if bw_l1 <= 0:
        return None

    need = reserve_per_card(len(members), model, _min_card_gib(members, by_index),
                            _min_usable_gib(members, by_index, basis))
    floor = l1_floor_per_card(len(members), model)
    f1 = sum(max(0.0, effective_free(by_index[m], basis) - need) for m in members)
    f2 = 0.0
    rate_l2 = 0.0
    if tier is not None:
        card = by_index[tier]
        f2 = l2_arena_gib(card, l2_pf, model, basis)
        tier_bw = _f(card["mem_bw_gbs"])
        back = host_link_for(card, using, by_index)
        quality = UMA_L2_SHARE if card["is_uma"] else link_quality_gbs(back)
        rate_l2 = tier_bw * quality
    h1 = heat(f1)
    h2 = max(0.0, heat(f1 + f2) - h1)
    h3 = max(0.0, 1.0 - h1 - h2)

    l1_links = [host_link_for(by_index[m], using, by_index) for m in members]
    bw_l3 = min(ram_bw, sum(x for x in l1_links if x > 0) or 0.0)
    if bw_l3 <= 0:
        bw_l3 = ram_bw
    if any(by_index[c]["is_uma"] for c in using):
        bw_l3 *= UMA_L3_SHARE

    t_round = h1 / bw_l1
    if h2 > 0 and rate_l2 > 0:
        t_round += h2 / rate_l2
    if h3 > 0:
        t_round += h3 / bw_l3

    streamed = max(0.0, _f(model["experts_gib"]) - f1 - f2)
    if streamed > 0:
        if l2_pf == 1 and tier is not None:
            stream_bw = host_link_for(by_index[tier], using, by_index)
        else:
            stream_bw = sum(x for x in l1_links if x > 0)
        stream_bw = min(ram_bw, stream_bw) if stream_bw > 0 else 0.0
        if stream_bw > 0:
            t_round += PREFILL_WEIGHT * streamed / stream_bw

    candidate.update({
        "t_round": t_round, "h1": h1, "h2": h2, "h3": h3,
        "f1_gib": f1, "f2_gib": f2, "bw_l1_gbs": bw_l1, "bw_l3_gbs": bw_l3,
        "rate_l2_gbs": rate_l2, "link": worst, "reserve_per_card_gib": need, "l1_floor_per_card_gib": floor,
        "l3_cost_ms": (h3 / bw_l3 * 1000.0) if bw_l3 > 0 else 0.0, "ram_bw_gbs": ram_bw,
        "same_class_pool": 1 if len(members) >= 2 and worst in ("NV", "PIX") and
        all(same_class(by_index[members[0]], by_index[m]) for m in members[1:]) else 0,
    })
    return candidate


def choose_l2_pf(tier, members, by_index, inp):
    """Stream the heavy Prefill weights to the tier, or leave them on the pool?"""
    card = by_index[tier]
    if card["is_uma"]:
        return 1, ("card %s shares the machine's memory, so it streams and prefills with no copy over a link"
                   % tier)
    l2_link = host_link_for(card, list(members) + [tier], by_index)
    l1_links = [host_link_for(by_index[m], list(members) + [tier], by_index) for m in members]
    l1_best = max((x for x in l1_links if x > 0), default=0.0)
    l1_sum = sum(x for x in l1_links if x > 0)
    if l2_link <= 0 or l1_best <= 0:
        return 1, "the PCIe width of one side is unreadable, so the L2 prefill path stays on"
    if l2_link >= 1.5 * l1_best:
        return 1, ("the booster card %s link is %.1fx wider than the decode pool (%.1f GB/s), so prefill "
                   "flows to it" % (tier, l2_link / l1_best, l1_best))
    if l2_link > l1_sum:
        return 1, ("the booster card %s link is wider than the whole decode pool (%.1f GB/s), so the L2 "
                   "prefill path stays on" % (tier, l1_sum))
    return 2, ("the booster card %s link (%.1f GB/s) is no wider than the decode pool (%.1f GB/s), so it "
               "keeps the arena-resident experts only and the pool prefills" % (tier, l2_link, l1_best))


def rank_backchannel(tier, h3, by_index, members, inp):
    """How hard to push the host-to-arena swaps, given how much of the model is still out on RAM."""
    if h3 <= FULL_COVERAGE:
        return 0, 0, ("cards %s hold %d%% of the expert reads, so nothing is left to swap: L2_DYN=0, L2_2Q=0" %
                      (",".join(str(m) for m in members) + (","+str(tier) if tier is not None else ""),
                       int(round((1 - h3) * 100))))
    link = host_link_for(by_index[tier], list(members) + [tier], by_index)
    if link >= 15.0:
        return 2, 0, ("the tier link is %.1f GB/s, so the hot experts move in on their own: L2_DYN=2; a second "
                      "queue behind it pays off after measurement (L2_2Q=1 with L2_2Q_K=8, HYS=2.0, "
                      "MIN_HEAT=4.0)" % link)
    if link > 0 and link <= 8.0:
        return 2, 0, ("the tier link is only %.1f GB/s, so the swaps stay at the path boundaries: L2_DYN=2 "
                      "and L2_2Q=0, a busy second queue would fight for the same wire" % link)
    return 2, 0, "L2_DYN=2 keeps the hot experts in the arena; L2_2Q stays off until it is measured"


# ------------------------------------------------------------------ the solve
def solve(raw):
    """Every candidate the box can physically serve, then the one with the cheapest decode round."""
    inp = normalize(raw)
    by_index = {card["index"]: card for card in inp["gpus"]}
    inp["by_index"] = by_index
    cuda = parse_version(inp["host"].get("cuda_version"))
    result = {"mode": inp["mode"], "planning_basis": "free", "notes": list(inp["probe_notes"]),
              "excluded": [], "warnings": [], "model": dict(inp["model"]),
              "input_cards": [c["index"] for c in inp["gpus"]]}

    if not inp["gpus"]:
        result.update(ok=False, error="no CUDA card is visible through nvidia-smi")
        return result
    if inp["mode"] not in MODES + ("auto",):
        result.update(ok=False, error='unknown mode "%s" (%s)' % (inp["mode"], ", ".join(("auto",) + MODES)))
        return result

    usable, blocked = [], []
    for card in inp["gpus"]:
        ok, why = buildable(card, cuda)
        if ok:
            usable.append(card["index"])
        else:
            blocked.append((card["index"], why))
    for index, why in blocked:
        result["excluded"].append({"index": index, "reason": why, "kind": "toolchain"})
    if not usable:
        result.update(ok=False, error="CUDA %s cannot build for any of the cards on this box" % fmt_cuda(cuda))
        return result
    if blocked:
        result["warnings"].append("CUDA %s cannot build sm_70: cards %s are left out" %
                                  (fmt_cuda(cuda), ",".join(str(i) for i, _ in blocked)))

    for basis in ("free", "installed"):
        inp["basis"] = basis
        out = _place(inp, usable, by_index, cuda, basis, result)
        if out:
            return out
    result["ok"] = False
    # A shape the caller asked for by name is refused for the shape's own reason. Blaming capacity for a card
    # shortage sent people at the wrong fix, so a shortage is reported as a shortage.
    shape = result.pop("shape_reason", None)
    result["error"] = shape or (
        "no placement on this box can carry %g GiB of model: every card that the toolkit can "
        "build for is either too full to keep the dense weights, the MTP head and a KV cache, "
        "or too far from the others to share a split with" % _f(inp["model"]["model_gib"]))
    return result


def _candidates(inp, usable, want):
    """Every (pool, tier) pair the mode allows. single = one card and nothing beside it, tp = a split and
    nothing beside it, the two booster modes demand an expert tier, which is what "booster" means. The
    booster-free shapes stay reachable in auto through single and tp, so nothing is lost by insisting."""
    n = len(usable)
    out = []
    for size in TP_CARD_COUNTS:
        if size > n:
            continue
        for combo in _combinations(usable, size):
            members = list(combo)
            if want == "single":
                if size == 1:
                    out.append((members, None))
                continue
            if want == "tp":
                if size >= 2:
                    out.append((members, None))
                continue
            if (want == "l1+booster") != (size == 1):
                continue
            rest = [i for i in usable if i not in members]
            # One tier per placement: the engine takes a single FNX_L2_GPU today. max_l2_cards is read so a
            # future multi-tier engine only has to widen this loop, and the ranked spares are already shaped.
            for tier in rest:
                out.append((members, tier))
    return out


def _l2_slots(inp):
    return max(1, int(_f(inp["model"].get("max_l2_cards"), 1)))


def _combinations(pool, size):
    if size == 0:
        yield ()
        return
    for i, head in enumerate(pool):
        for rest in _combinations(pool[i + 1:], size - 1):
            yield (head,) + rest


def _place(inp, usable, by_index, cuda, basis, shared):
    """Solve on one planning basis; returns the answer, or None when nothing fits on this basis."""
    want = inp["mode"]
    force = bool(inp["force"])
    forced_gpus = _id_list(inp.get("forced_gpus"))
    forced_l2 = _id_list(inp.get("forced_l2_gpu"))
    drops = {}
    best = None
    checked = 0
    for mode in (MODES if want == "auto" else (want,)):
        for members, tier in _candidates(inp, usable, mode):
            checked += 1
            # A pinned card is judged on its own merits. The shape test runs before a single capacity or arena
            # reason is written down, so a forced placement that cannot fit explains the card it pinned and
            # never the neighbours the caller already ruled out.
            if forced_gpus is not None and sorted(forced_gpus) != sorted(members):
                continue
            if forced_l2 is not None and tier not in forced_l2:
                continue
            # The rules bend for a caller who asked for the shape, not for auto trying it: auto that could
            # split a 5070 with a 3060 behind the chipset would pick the split every time and never be wrong.
            ok, warns = group_eligible(members, want, by_index, inp["topo"], force)
            if not ok:
                continue
            fits = True
            pool_usable = _min_usable_gib(members, by_index, basis)
            for member in members:
                good, _need = capacity_ok(by_index[member], len(members), inp["model"], basis, 0.0, pool_usable)
                if not good:
                    fits = False
                    _drop(drops, member, "capacity",
                          capacity_reason(by_index[member], len(members), inp["model"], basis, 0.0, pool_usable))
            if not fits:
                continue
            if tier is not None and not _tier_has_room(by_index[tier], basis):
                _drop(drops, tier, "tier_room",
                      "card %d (%s) has no room left for an expert arena %s" %
                      (tier, by_index[tier]["name"].strip(),
                       "while the rest of the box runs" if basis == "free" else "with the server stopped"))
                continue
            cand = {"mode": mode, "gpus": list(members), "l2": tier, "warnings": list(warns)}
            if tier is not None:
                cand["l2_pf"], cand["l2_pf_why"] = choose_l2_pf(tier, members, by_index, inp)
            else:
                cand["l2_pf"], cand["l2_pf_why"] = 0, "no expert tier in this placement"
            scored = score(cand, inp)
            if scored is None:
                continue
            fits, why_shared = uma_budget_ok(scored, inp, basis)
            if not fits:
                for member in members:
                    if by_index[member]["is_uma"]:
                        _drop(drops, member, "shared_memory", why_shared)
                if tier is not None and by_index[tier]["is_uma"]:
                    _drop(drops, tier, "shared_memory", why_shared)
                continue
            if best is None or _better(scored, best):
                best = scored
    if best is None:
        if want in ("l1+booster", "tp+booster") and len(usable) < 2:
            _drop(drops, usable[0] if usable else -1, "mode",
                  "mode %s wants an expert tier beside the decode pool, and this box has one CUDA card" % want)
        if want != "auto":
            reason = shape_reason(want, usable)
            if reason and "shape_reason" not in shared:
                shared["shape_reason"] = reason
        shared["excluded"] = _merge_exclusions(shared["excluded"], drops.values())
        return None
    best = _finalize(best, inp, basis, checked)
    best["excluded"] = _merge_exclusions(shared["excluded"], drops.values())
    best["warnings"] = shared["warnings"] + best["warnings"]
    best["notes"] = _merge_notes(shared["notes"], best.get("notes", []))
    return best


def _merge_notes(known, extra):
    """Probe notes first, then what the winning placement itself noticed - without saying it twice."""
    out, seen = [], set()
    for item in list(known) + list(extra):
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def _tier_has_room(card, basis):
    return effective_free(card, basis) > ARENA_MARGIN_GIB





def _better(a, b):
    if abs(a["t_round"] - b["t_round"]) > TIE_REL_BAND * min(a["t_round"], b["t_round"]):
        return a["t_round"] < b["t_round"]
    # A near tie is not a win for the smaller number: on this band the equal-card pool is the placement the
    # launcher was written to prefer, so it takes the slot before coverage or link width gets a say.
    if a.get("same_class_pool") != b.get("same_class_pool"):
        return a.get("same_class_pool") > b.get("same_class_pool")
    # Same round time: prefer the placement that covers more of the model, then the fatter tier link,
    # then fewer cards, then the lower indices. Deterministic either way.
    if abs((a["h1"] + a["h2"]) - (b["h1"] + b["h2"])) > 1e-12:
        return (a["h1"] + a["h2"]) > (b["h1"] + b["h2"])
    if a["mode"] != b["mode"]:
        order = {"tp+booster": 0, "l1+booster": 1, "tp": 2, "single": 3}
        if order[a["mode"]] != order[b["mode"]]:
            return order[a["mode"]] < order[b["mode"]]
    if a["l2"] is not None and b["l2"] is not None:
        if abs(a["rate_l2_gbs"] - b["rate_l2_gbs"]) > 1e-12:
            return a["rate_l2_gbs"] > b["rate_l2_gbs"]
    if len(a["gpus"]) != len(b["gpus"]):
        return len(a["gpus"]) < len(b["gpus"])
    return a["gpus"] < b["gpus"]


def _id_list(value):
    """Pinned card indices as a sorted list, or None when nothing was pinned. A scalar ("0", 0), a comma list
    ("0,1") and a real list all mean the same thing, so a caller that pins one tier card with "0" and a caller
    that pins it with [0] get the same plan. Anything that is not a plain number is dropped rather than raising:
    a stray flag should cost the pin, not the whole placement."""
    if value is None or value == "":
        return None
    raw = list(value) if isinstance(value, (list, tuple)) else str(value).replace(";", ",").split(",")
    out = []
    for item in raw:
        try:
            out.append(int(str(item).strip()))
        except ValueError:
            continue
    return sorted(out) if out else None


def _drop(drops, index, kind, reason):
    """Record why a card was turned down, once per card and reason."""
    if (index, kind) not in drops:
        drops[(index, kind)] = {"index": index, "kind": kind, "reason": reason}


def exclude_text(item):
    """One line naming a card that was turned down. The capacity and arena reasons are written as whole
    sentences that already carry the card, a toolkit reason starts at the architecture, so the prefix goes on
    only when it would not say "card 0" twice."""
    reason = str(item["reason"]).replace("\n", " ")
    if reason.startswith("card "):
        return reason
    return "card %s: %s" % (item["index"], reason)


def shape_reason(want, usable):
    """Why an explicitly requested shape cannot be served at all, as opposed to not fitting right now. Only
    the card count is decided here, so the answer holds for both planning bases."""
    n = len(usable)
    if want == "tp" and n < 2:
        return "tensor parallel needs at least 2 CUDA cards the toolkit can build for, and this box has %d" % n
    if want in ("l1+booster", "tp+booster") and n < 2:
        return ("mode %s keeps an expert tier beside the decode pool, and this box has one CUDA card the "
                "toolkit can build for" % want)
    if want == "tp+booster" and n < 3:
        return ("mode tp+booster splits the model over at least 2 cards and keeps a separate card for the "
                "expert arena, and this box has %d CUDA cards the toolkit can build for: --mode l1+booster "
                "runs the same cards as one decode card plus a tier" % n)
    return None


def _merge_exclusions(*groups):
    out, seen = [], set()
    for group in groups:
        for item in group:
            key = (item.get("index"), item.get("kind"))
            if key in seen:
                continue
            seen.add(key)
            out.append(item)
    return out


def _finalize(best, inp, basis, checked):
    by_index, model = inp["by_index"], inp["model"]
    members, tier = best["gpus"], best["l2"]
    notes = []
    if basis == "installed":
        notes.append("planning on the installed VRAM of each card: nothing free on this box could hold the "
                     "model with MTP, so this is the placement with the server stopped")
    l2_dyn, l2_2q, back_why = 0, 0, ""
    if tier is not None:
        l2_dyn, l2_2q, back_why = rank_backchannel(tier, best["h3"], by_index, members, inp)
    ram_pressure = False
    residual = max(0.0, _f(model["experts_gib"]) - best["f1_gib"] - best["f2_gib"])
    need_ram = residual + _f(model["dense_gib"]) + _f(model["mtp_gib"]) + 6.0
    avail = _f(inp["host"]["ram_avail_gib"])
    if avail > 0 and avail < need_ram:
        ram_pressure = True
        notes.append("host RAM is tight for this plan: the %.1f GiB that stays on RAM plus the tables needs "
                     "%.1f GiB and only %.1f GiB is free, so the loader goes straight to the arena" %
                     (residual, need_ram, avail))
    ram_bw = _f(inp["host"].get("host_ram_bw_gbs"))
    narrow_ram = 0 < ram_bw <= HOST_RAM_BW_LOW_GBS
    l2_direct = 1 if (tier is not None and (best["l2_pf"] == 2 or by_index[tier]["is_uma"] or ram_pressure or
                                            narrow_ram)) else 0

    extra = []
    preset = str(inp.get("preset", "recommended"))
    if preset == "recommended":
        if tier is not None:
            extra = ["L2_PF=%d" % best["l2_pf"], "L2_DEC=1", "L2_DROP_HOST=2", "L2_DYN=%d" % l2_dyn,
                     "MOE_WSHARE=1", "DYN_DRAFT=1"]
            if l2_direct:
                extra.append("L2_DIRECT_LOAD=1")
        else:
            extra = ["MOE_WSHARE=1", "DYN_DRAFT=1"]
        extra.append("DYN_DRAFT_M=%d" % _draft_m(len(members)))
        if tier is not None:
            gib = _l2_gib(by_index[tier], best["l2_pf"])
            if gib > 8:
                extra.append("L2_GIB=%d" % gib)
    used = set(members) | ({tier} if tier is not None else set())
    rest = [i for i in inp["by_index"] if i not in used]
    ranked = sorted(rest, key=lambda i: (-_f(by_index[i]["mem_bw_gbs"]),
                                         -_f(host_link_for(by_index[i], list(members), by_index)), i))
    if inp["host"]["machine"] == "aarch64" and best["h3"] > FULL_COVERAGE:
        notes.append("this host decodes on arm and the plan still leaves %.0f%% of the expert reads to RAM: the "
                     "CPU hybrid TP path is tuned on x86, so expect that share to answer slower than the "
                     "estimate says" % (best["h3"] * 100))
    best["planning_basis"] = basis
    best.update({
        "ok": True, "cards": len(members),
        "l2_direct": l2_direct, "l2_dyn": l2_dyn, "l2_2q": l2_2q, "backchannel_why": back_why,
        "extra": ";".join(extra), "l2_pool_ranked": ranked[:_l2_slots(inp) * 2] if ranked else [],
        "spare_gpus": ranked, "candidates_seen": checked, "ram_pressure": ram_pressure,
        "why": _why(best, inp), "scores": _scores(best, inp), "model": dict(model),
        "cards_free_gib": {str(m): round(effective_free(by_index[m], basis), 2) for m in members},
        "reserve_per_card_gib": round(best["reserve_per_card_gib"], 2),
        "t_round_ms": round(best["t_round"] * 1000.0, 3),
        "h1": round(best["h1"], 4), "h2": round(best["h2"], 4), "h3": round(best["h3"], 4),
        "l3_cost_ms": round(best["l3_cost_ms"], 3), "ram_bw_gbs": round(best["ram_bw_gbs"], 1),
    })
    best["notes"] = notes + best.get("notes", [])
    return best


def _draft_m(cards):
    m = 49152 * max(1, cards)
    return min(131072, max(16384, m))


def _l2_gib(card, l2_pf):
    total = card["total_gib"]
    if total <= 0:
        return 8
    n = int(total * 0.9) if l2_pf == 2 else int(total * 0.8 - 2)
    return max(8, n)


def _label_card(card):
    bits = ["%g GiB" % card["total_gib"]]
    if card["mem_bw_gbs"] > 0:
        bits.append("%.0f GB/s VRAM" % card["mem_bw_gbs"])
    if card["host_link_gbs"] > 0:
        bits.append("%.1f GB/s to host RAM" % card["host_link_gbs"])
    if card["is_uma"]:
        bits.append("shared memory")
    return "%s (%s)" % (card["name"].strip(), ", ".join(bits))


def _why(best, inp):
    by_index = inp["by_index"]
    members, tier = best["gpus"], best["l2"]
    names = ",".join(str(m) for m in members)
    if best["mode"] == "single":
        return "card %s runs the model alone; the split and the L2 tier buy nothing here" % names
    if best["mode"] == "tp":
        return ("%d cards carry tensor parallel at %.0f GB/s of combined memory bandwidth (%s link); no "
                "expert tier" % (len(members), best["bw_l1_gbs"], LINK_NAME.get(best["link"], best["link"])))
    if best["mode"] == "l1+booster":
        why = ("card %s decodes alone at %.0f GB/s, card %s holds the expert tier" %
               (names, best["bw_l1_gbs"], _label_card(by_index[tier])))
    else:
        why = ("%d cards carry tensor parallel at %.0f GB/s of combined memory bandwidth (%s link), card %s "
               "holds the expert tier" % (len(members), best["bw_l1_gbs"], LINK_NAME.get(best["link"], best["link"]),
                                          _label_card(by_index[tier])))
    if best["l2_pf"] == 1:
        why += " and prefills"
    elif best["l2_pf"] == 2:
        why += ", arena-resident experts only"
    else:
        why += " while the pool keeps prefill"
    why += "; %.0f%% of the reads answer from the pool, %.0f%% from the tier, %.0f%% still from host RAM" % (
        best["h1"] * 100, best["h2"] * 100, best["h3"] * 100)
    return why


LINK_NAME = {"N": "one card", "NV": "NVLink", "PIX": "the same PCIe switch", "PXB": "a PCIe bridge",
             "PHB": "the chipset", "SYS": "the CPU interconnect", "?": "an unreadable link"}


def _scores(best, inp):
    by_index = inp["by_index"]
    members, tier = best["gpus"], best["l2"]
    parts = ["pool[%s] score %.0f GB/s combined VRAM bandwidth, %s link, reserve %.2f GiB per card" %
             (",".join(str(m) for m in members), best["bw_l1_gbs"], LINK_NAME.get(best["link"], best["link"]),
              best["reserve_per_card_gib"])]
    using = list(members) + ([tier] if tier is not None else [])
    for member in members:
        parts.append("card %d keeps %.2f GiB usable, %.2f GiB free for experts, reads host RAM at %.1f GB/s" %
                     (member, effective_free(by_index[member], best["planning_basis"]),
                      max(0.0, effective_free(by_index[member], best["planning_basis"]) -
                          best["reserve_per_card_gib"]),
                      host_link_for(by_index[member], using, by_index)))
    if tier is not None:
        parts.append("booster[%d] %s, arena %.2f GiB, %.0f GB/s of VRAM answered over a %.1f GB/s link" %
                     (tier, _label_card(by_index[tier]), best["f2_gib"], best["rate_l2_gbs"],
                      host_link_for(by_index[tier], using, by_index)))
        parts.append("host RAM reads go through %.1f GB/s of decode-pool link" % best["bw_l3_gbs"])
    parts.append("machine RAM answers %.1f GB/s, so the reads that fell out of both cards cost %.2f ms of a "
                 "round, reached through %.1f GB/s of pool link" %
                 (best["ram_bw_gbs"], best["l3_cost_ms"], best["bw_l3_gbs"]))
    parts.append("estimate %.2f ms per decode round, coverage pool %.3f tier %.3f host %.3f" %
                 (best["t_round"] * 1000.0, best["h1"], best["h2"], best["h3"]))
    return ";".join(parts)


# ------------------------------------------------------------------ output
def _blocked_by_mtp(res):
    """True when the answer failed on capacity while the MTP head was still required."""
    if res.get("model", {}).get("mtp_required", True) is not True:
        return False
    return any(item.get("kind") == "capacity" for item in res.get("excluded", []))


def to_shell(res):
    """KEY=value lines the launcher reads, in the shape tp_pick already emits."""
    if not res.get("ok"):
        line = (res.get("error") or "no placement fits this box")
        if res.get("excluded"):
            reasons = []
            for item in res["excluded"]:
                reasons.append(exclude_text(item))
            line = "%s (%s)" % (line, "; ".join(reasons))
        if _blocked_by_mtp(res):
            line = ("%s. MTP was not switched off: add a card with room for it, use a smaller model, or say "
                    "--drafting off to mean it" % line)
        print("err=%s" % line.replace("\n", " "))
        return 1
    keys = [("mode", res["mode"]),
            ("gpus", ",".join(str(i) for i in res["gpus"])),
            ("l2", "none" if res["l2"] is None else str(res["l2"])),
            ("cards", res["cards"]),
            ("l2pf", res["l2_pf"]),
            ("l2pfwhy", res.get("l2_pf_why", "")),
            ("l2direct", res["l2_direct"]),
            ("l2dyn", res["l2_dyn"]),
            ("l2q", res["l2_2q"]),
            ("why", res["why"]),
            ("scores", res["scores"]),
            ("extra", res["extra"]),
            ("basis", res["planning_basis"]),
            ("reserve", "%.2f" % res["reserve_per_card_gib"]),
            ("ram_bw", "%.1f" % res["ram_bw_gbs"]),
            ("t_round", res["t_round_ms"]),
            ("coverage", "pool %.3f tier %.3f host %.3f" % (res["h1"], res["h2"], res["h3"])),
            ("backchannel", res.get("backchannel_why", "")),
            ("spare", ",".join(str(i) for i in res["spare_gpus"])),
            ("pool_ranked", ",".join(str(i) for i in res["l2_pool_ranked"]))]
    for key, value in keys:
        print("%s=%s" % (key, str(value).replace("\n", " ")))
    for item in res.get("excluded", []):
        print("excluded=%s|%s" % (item["index"], exclude_text(item)))
    for note in res.get("notes", []):
        print("note=%s" % note.replace("\n", " "))
    for warn in res.get("warnings", []):
        print("warn=%s" % warn.replace("\n", " "))
    return 0


def to_human(res):
    """The prose install.sh --check prints, so a person can disagree with the machine."""
    if not res.get("ok"):
        print("  no placement: %s" % (res.get("error") or "nothing fits"))
        for item in res.get("excluded", []):
            print("    %s" % exclude_text(item))
        if _blocked_by_mtp(res):
            print("    MTP was not switched off to make this work: add a card with room for it, use a smaller "
                  "model, or say --drafting off to mean it")
        return 1
    print("  mode: %s (%s basis)" % (res["mode"], res["planning_basis"]))
    print("  plan: %s" % res["why"])
    for part in res["scores"].split(";"):
        print("  why:  %s" % part)
    if res["l2"] is None:
        print("  no expert tier: every card in the pool does tensor parallel")
    else:
        print("  L2_PF would be %d: %s" % (res["l2_pf"], res.get("l2_pf_why", "")))
        print("  back channel: %s" % res.get("backchannel_why", ""))
        if res["l2_direct"]:
            print("  L2_DIRECT_LOAD would be 1: the tier's experts go straight into its arena, they never "
                  "enter page-locked RAM")
    if res["planning_basis"] == "free":
        print("  capacity: %s" % ", ".join("card %s has %.2f GiB usable" % (k, v)
                                           for k, v in sorted(res["cards_free_gib"].items())))
    print("  reserve: %.2f GiB per card for dense weights, MTP and the KV cache" % res["reserve_per_card_gib"])
    print("  host RAM: %.1f GB/s, which prices the %.0f%% of expert reads that stayed on RAM at %.2f ms of a "
          "decode round" % (res["ram_bw_gbs"], res["h3"] * 100, res["l3_cost_ms"]))
    if res["spare_gpus"]:
        print("  spare cards: %s (a second tier later, or a model on another port)" %
              ", ".join(str(i) for i in res["spare_gpus"]))
    for item in res.get("excluded", []):
        print("  skipped: %s" % exclude_text(item))
    for note in res.get("notes", []):
        print("  note: %s" % note)
    for warn in res.get("warnings", []):
        print("  warn: %s" % warn)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="place the CUDA cards on this box")
    ap.add_argument("--mode", default=None, help="auto, tp, tp+booster, l1+booster, single")
    ap.add_argument("--gpus", default=None, help="pin the pool, for example 1,2")
    ap.add_argument("--l2-gpu", default=None, help="pin the expert tier card")
    ap.add_argument("--preset", default="recommended", choices=("recommended", "upstream"))
    ap.add_argument("--host-ram-bw", dest="host_ram_bw", default=None,
                    help="what the machine's own RAM answers per second, in GB/s")
    ap.add_argument("--force", action="store_true", help="accept a placement that only violates the soft rules")
    ap.add_argument("--shell", action="store_true", help="KEY=value lines for the launcher")
    ap.add_argument("--human", action="store_true", help="prose for install.sh --check")
    ap.add_argument("--pretty", action="store_true", help="indent the JSON answer")
    ap.add_argument("input", nargs="?", help="box description (default: stdin)")
    args = ap.parse_args(argv)

    try:
        text = open(args.input).read() if args.input else sys.stdin.read()
    except OSError as exc:
        print("err=cannot read the box description: %s" % exc)
        return 2
    try:
        raw = json.loads(text or "{}")
    except ValueError as exc:
        print("err=the box description is not JSON: %s" % exc)
        return 2
    if not isinstance(raw, dict):
        print("err=the box description must be a JSON object")
        return 2
    if args.host_ram_bw is not None:
        raw.setdefault("host", {})["host_ram_bw_gbs"] = args.host_ram_bw
    for key, value in (("mode", args.mode), ("forced_gpus", args.gpus), ("forced_l2_gpu", args.l2_gpu),
                       ("preset", args.preset), ("force", args.force if args.force else None)):
        if value is not None:
            raw[key] = value

    res = solve(raw)
    if args.shell:
        return to_shell(res)
    if args.human:
        return to_human(res)
    json.dump(res, sys.stdout, indent=2 if args.pretty else None, sort_keys=True)
    sys.stdout.write("\n")
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
