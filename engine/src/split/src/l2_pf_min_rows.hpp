// engine/src/split/src/l2_pf_min_rows.hpp - FNX_L2_PF_MIN_ROWS: is this pass too short for the tier's stream to pay
// for itself?
//
// Why a short pass is a loss at all: the tier's stream does not follow the routing, it walks the pass's slots, so a
// 69-token prompt still pushed 15.27 GiB (7,368 rows) through the tier in order to answer the 381 experts the router
// actually picked out of a 512-expert layer -- `l2pf: pass 5 timing ... slot fills 6,200.3 ms` against
// `l3: cold expert rows cut out of the file 3,528.0 ms in 3,084 call(s)` (logs/tmp/s8z_tier1_ple_oculink_probe.txt
// :14 / :19). The card's own cut costs 1.144 ms a row and the tier's fill costs 0.842 ms a row, but the tier only
// earns that back on rows the cards would have cut; on rows the cards were never going to run it is 100% waste, and
// 92% of that pass was exactly that.
//
// The contract (logs/tmp/s8z_generalized_design_spec.md §3.1) has three shapes and nothing else:
//   0            off. The only floor is the MAXT bound l2_pf.cu:1685 has always applied: byte for byte the old build.
//   positive     manual. A pass with fewer rows than this does not stream; the cards' zb_direct / cold_ip roads cut
//                exactly the experts the router picked, which is the road the same prompt runs on without a tier.
//   auto / -1    the model's own shape decides, from the coupon-collector cost model below -- measured inputs only.
// Unset or empty means auto under FNX_ZERO_BOOT and off under classic, which is the whole reason this header exists:
// a number that was calibrated on one box (256, the previous draft's fixed threshold) becomes a number any model
// answers for, and classic is never asked.
//
// Header only and pure: /proc, CUDA and the engine stay on the other side of the seam, so a unit test can feed four
// model shapes in as arguments (engine/src/split/tools/generalized_m1_test.cpp) and get the four thresholds of §3.3
// out of the same arithmetic an operator reads in the boot log.
#pragma once

#include "l2_fill_order.hpp"   // the very test the tier runs per expert: l2_fill_order.hpp:140 held_by_every_card

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace fnx {
namespace l2pf {

enum GateMode { kGateOff = 0, kGateManual = 1, kGateAuto = 2 };

// what FNX_L2_PF_MIN_ROWS said, resolved once per run
struct GateCfg {
    int mode = kGateOff;
    long long manual = 0;            // the value a manual gate compares a pass against
    bool zero_boot = false;          // classic (FNX_ZERO_BOOT=0) may not be gated at all
    bool garbage = false;            // the operator typed something unparseable: the caller says so, loudly
    std::string raw;                 // the environment's own text, for the one line
};

inline bool gate_word_is_auto(const char* v) {
    char low[8] = {'a', 'u', 't', 'o', 0, 0, 0, 0};
    int i = 0;
    for (; i < 4 && v[i]; ++i) {
        char ch = v[i];
        if (ch >= 'A' && ch <= 'Z') ch = (char) (ch + 32);
        if (ch != low[i]) return false;
    }
    return i == 4 && v[4] == '\0';
}

// The three-value contract above. Deliberately not fnx::env_int (src/env.hpp:34): that one throws on "auto", and a
// throw inside prefill's plan() would close a pass for a spelling. An unparseable value falls back to auto and the
// caller prints what it was -- and the launcher has already refused it with rc=66 before an engine ever saw it
// (scripts/prod_8010_ctl.sh's bench_knob), so in practice garbage here means somebody bypassed the launcher.
inline GateCfg parse_gate_cfg(const char* raw, bool zero_boot) {
    GateCfg c;
    c.zero_boot = zero_boot;
    c.raw = raw ? raw : "";
    if (!raw || !*raw) {                       // unset or explicitly empty: the build's own default
        c.mode = zero_boot ? kGateAuto : kGateOff;
        return c;
    }
    if (gate_word_is_auto(raw) || std::strcmp(raw, "-1") == 0) {
        c.mode = kGateAuto;
        return c;
    }
    char* end = nullptr;
    const long long x = std::strtoll(raw, &end, 10);
    if (!end || end == raw || *end != '\0') {
        c.mode = zero_boot ? kGateAuto : kGateOff;
        c.garbage = true;
        return c;
    }
    if (x <= 0) {
        c.mode = kGateOff;                     // 0 and every negative but -1: the old build, no gate
        c.manual = 0;
    } else {
        c.mode = kGateManual;
        c.manual = x;
    }
    return c;
}

// p_cold: the share of one layer's experts that no card holds in its own expert cache. The tier already asks this
// question expert by expert while it builds a pass (l2_pf.cu's in_l1), and the answer is a property of the run rather
// than an assumption about the model, so it is measured and not guessed -- through the same predicate, so the two can
// never disagree. Nothing is assumed when the tables are not there either: a card with no slot table holds nothing,
// so every row is cold, which is exactly what held_by_every_card() answers and which pulls the gate down to its floor
// (stream sooner), the safe direction for a pass the cards cannot answer for themselves.
inline double cold_fraction(const int* const* slot_of, int ncard, int nl, int nexp) {
    if (nl <= 0 || nexp <= 0) return 0.0;   // no layers to ask about: no share at all
    size_t cold = 0, total = 0;
    for (int l = 0; l < nl; ++l)
        for (int e = 0; e < nexp; ++e) {
            const size_t i = (size_t) l * (size_t) nexp + (size_t) e;
            if (!fnx::l2fill::held_by_every_card(slot_of, ncard, i)) ++cold;
            ++total;
        }
    return total ? (double) cold / (double) total : 0.0;
}

// the cost model's answer for one model shape. Every figure is one the tier can measure; the defaults are the two
// probes' numbers, so the boot line and the unit test quote the same arithmetic.
struct GateShape {
    int rows = 0;              // the threshold: a pass with fewer rows than this leaves the tier alone
    int nexp = 0, topk = 0, maxt = 0;
    double p_cold = 0.0;       // measured: cold_fraction()
    double s_rows = 0.0;       // the rows one layer can stream: auto starts at 0.30 * NEXP (7,368 rows / 48 layers
                               // = 153 rows a layer on the probe's short pass, which is 0.30 of 512)
    double t_fill = 0.0;       // ms a tier row costs: 6,200.3 ms / 7,368 rows = 0.842
    double t_cut = 0.0;        // ms a card row costs: 3,528.0 ms / 3,084 calls = 1.144
    double kappa = 1.0;        // routing concentration: 1.0 uniform (the safe side), the probe measured 0.34
    double target = 0.0;       // S * (t_fill / t_cut): the rows the stream may buy before it stops paying
    double r_raw = 0.0;        // the coupon-collector inversion below, before the structural bounds
    int floor_rows = 0, cap_rows = 0;
    bool floored = false, capped = false;
};

// U(R) = NEXP * (1 - (1 - TOPK/NEXP)^R) rows of an expert set are touched by R routed rows, so inverting it for the
// R at which p_cold * U(R) reaches the pass's own worth gives the break-even pass length:
//   target_rows = S * (t_fill / t_cut)
//   R_raw = ln(1 / (1 - min(0.95, target / (kappa * p_cold * NEXP)))) / -ln(1 - TOPK/NEXP)
//   R_auto = clamp(round(R_raw), max(MAXT, 2*NEXP/TOPK), min(1024, 8*NEXP/TOPK))
// The bounds are structure, not tuning: below 2*NEXP/TOPK the pass is a fraction of one expert window and the gate
// would only hide a rounding error, and past 8*NEXP/TOPK every expert of a layer has been picked about once, so a
// routing filter has nothing left to skip and the answer is the long-pass road (l2_pf.cu's tier) either way.
// The 0.95 ceiling on the share is the same fact in the other direction: at saturation the logarithm runs away.
inline GateShape auto_gate_shape(int nexp, int topk, int maxt, double p_cold, double s_share = 0.30,
                                 double t_fill = 0.842, double t_cut = 1.144, double kappa = 1.0) {
    GateShape g;
    g.nexp = nexp > 0 ? nexp : 0;
    g.topk = topk > 0 ? topk : 0;
    g.maxt = maxt > 0 ? maxt : 1;
    g.p_cold = p_cold < 0.0 ? 0.0 : (p_cold > 1.0 ? 1.0 : p_cold);
    if (t_fill <= 0.0) t_fill = 0.842;
    if (t_cut <= 0.0) t_cut = 1.144;
    if (kappa <= 0.0) kappa = 1.0;
    if (s_share <= 0.0) s_share = 0.30;
    g.t_fill = t_fill, g.t_cut = t_cut, g.kappa = kappa;
    if (g.nexp <= 0 || g.topk <= 0 || g.topk > g.nexp) {
        g.rows = g.maxt;                       // an unusable shape: keep the floor the build has always had
        g.floor_rows = g.maxt, g.cap_rows = g.maxt, g.floored = true;
        return g;
    }
    g.s_rows = s_share * (double) g.nexp;
    g.target = g.s_rows * (t_fill / t_cut);
    const double reach = kappa * (g.p_cold < 1e-6 ? 1e-6 : g.p_cold) * (double) g.nexp;
    double share = reach > 0.0 ? g.target / reach : 0.95;
    if (!(share > 0.0)) share = 0.0;
    if (share > 0.95) share = 0.95;
    const double per = -(double) g.topk / (double) g.nexp;   // the per-row chance of one expert
    g.r_raw = std::log(1.0 / (1.0 - share)) / (-std::log(1.0 + per));
    g.floor_rows = g.maxt;
    const double f2 = 2.0 * (double) g.nexp / (double) g.topk;
    if ((int) f2 > g.floor_rows) g.floor_rows = (int) f2;
    g.cap_rows = 8 * g.nexp / g.topk;
    if (g.cap_rows > 1024) g.cap_rows = 1024;
    if (g.cap_rows < g.floor_rows) g.cap_rows = g.floor_rows;
    int want = (int) (g.r_raw + 0.5);          // round half up, so a shape on the boundary is the floor's side
    if (want < g.floor_rows) {
        want = g.floor_rows;
        g.floored = true;
    }
    if (want > g.cap_rows) {
        want = g.cap_rows;
        g.capped = true;
    }
    g.rows = want;
    return g;
}

inline int auto_min_rows(int nexp, int topk, int maxt, double p_cold, double s_share = 0.30,
                         double t_fill = 0.842, double t_cut = 1.144, double kappa = 1.0) {
    return auto_gate_shape(nexp, topk, maxt, p_cold, s_share, t_fill, t_cut, kappa).rows;
}

// FNX_ZERO_BOOT's warm-up asks this question before a single expert has been seated, and at that moment every row of
// every layer answers "no card holds this" -- the two cards lay their arena seats one at a time, and cold_fraction()
// asks the question over BOTH (l2_fill_order.hpp:140), so an empty intersection answers p_cold = 1.000 even while
// each card is half full. A threshold taken there is a threshold about a state the run is only passing through, and
// the 2026-12-31 8010 boot is what priced it: the 64-token warm pass asked the gate at p_cold = 1.000, the gate
// answered 102 rows and froze that number for the life of the process, the warm pass streamed nothing and handed
// "512 back to cards that hold no copy of them" for every layer it walked, and the process died inside libc memmove
// while writing those seats (grow_state_8010/strata-tp.log:33179-33188, grow_8010.log:22323 exit=1). So an auto
// answer is taken only from a seated machine, and the freezing waits for the same moment: rows = 0 says "let the
// tier stream", frozen = false says "ask the machine again on the next pass".
//
// 0.95 is auto_gate_shape()'s own ceiling on the share of a layer a pass can win, read from the other side: a layer
// no card holds a copy of is not a tier economy to break even on, it is a cold start, and the coupon model's
// logarithm runs away there anyway.
constexpr double kUnseatedPCold = 0.95;

inline bool cards_seated(double p_cold) { return p_cold < kUnseatedPCold; }

// What FNX_L2_PF_MIN_ROWS answers for one pass, and whether that answer is the run's answer for good. Manual and off
// freeze on the spot -- neither of them asks the machine anything, and classic's off is the answer that keeps a
// classic plan byte for byte what it was. Auto freezes at the first pass whose cards are actually seated.
struct GateDecision {
    int rows = 0;          // the length a pass is compared against; 0 = never bypass
    bool frozen = false;   // false: do not cache this, the next pass measures again
};

// `shape` (optional) takes what the answer was made of, so the caller's one line can name its inputs. An unseated
// auto answer fills nothing: there is no shape behind a threshold that was not taken.
inline GateDecision gate_decide(const GateCfg& c, int nexp, int topk, int maxt, double p_cold,
                                GateShape* shape = nullptr) {
    GateDecision d;
    if (c.mode == kGateManual) {
        d.rows = c.manual > 1000000LL ? 1000000 : (int) c.manual;   // longer than any pass the engine holds
        d.frozen = true;
        if (shape) shape->nexp = nexp, shape->topk = topk, shape->maxt = maxt > 0 ? maxt : 1;
        return d;
    }
    if (c.mode != kGateAuto) {
        d.rows = 0, d.frozen = true;
        if (shape) shape->nexp = nexp, shape->topk = topk, shape->maxt = maxt > 0 ? maxt : 1;
        return d;
    }
    if (!cards_seated(p_cold)) return d;
    const GateShape g = auto_gate_shape(nexp, topk, maxt, p_cold);
    if (shape) *shape = g;
    d.rows = g.rows, d.frozen = true;
    return d;
}

// The boot line (§3.4): the arithmetic, the inputs it was fed, and the environment that asked for it, in one line a
// bench can grep. Built here rather than at the call site because the format is the contract.
// The line an unseated auto answer prints -- once per run, not once per pass, because every pass of a cold boot asks.
inline std::string wait_line(const GateCfg& c, double p_cold) {
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "fnx: l2pf: short-pass gate auto: not deciding yet (p_cold=%.3f: no card holds a copy of a whole"
                  " layer, so this pass is a cold start and not a short pass)  [FNX_L2_PF_MIN_ROWS=%s]",
                  p_cold, c.raw.empty() ? "(unset)" : c.raw.c_str());
    return std::string(buf);
}

inline std::string gate_line(const GateCfg& c, const GateShape* shape = nullptr) {
    char buf[512];
    const char* raw = c.raw.empty() ? "(unset)" : c.raw.c_str();
    if (c.mode == kGateManual) {
        std::snprintf(buf, sizeof(buf),
                      "fnx: l2pf: short-pass gate manual: rows<%lld streams nothing (NEXP=%d TOPK=%d MAXT=%d)"
                      "  [FNX_L2_PF_MIN_ROWS=%s]",
                      c.manual, shape ? shape->nexp : 0, shape ? shape->topk : 0, shape ? shape->maxt : 0, raw);
        return std::string(buf);
    }
    if (c.mode == kGateOff) {
        std::snprintf(buf, sizeof(buf),
                      "fnx: l2pf: short-pass gate off (rows<%d = MAXT is the only floor)  [FNX_L2_PF_MIN_ROWS=%s]",
                      shape ? shape->maxt : 0, raw);
        return std::string(buf);
    }
    std::snprintf(buf, sizeof(buf),
                  "fnx: l2pf: short-pass gate auto: rows<%d streams nothing (NEXP=%d TOPK=%d p_cold=%.3f "
                  "S=%.0f rows t_fill=%.2f t_cut=%.2f ms kappa=%.2f %s%s)  [FNX_L2_PF_MIN_ROWS=%s]",
                  shape ? shape->rows : 0, shape ? shape->nexp : 0, shape ? shape->topk : 0,
                  shape ? shape->p_cold : 0.0, shape ? shape->s_rows : 0.0, shape ? shape->t_fill : 0.0,
                  shape ? shape->t_cut : 0.0, shape ? shape->kappa : 0.0,
                  shape && shape->floored ? "floor-driven" : (shape && shape->capped ? "saturated" : "raw"),
                  shape && shape->floored ? "  [floor=max(MAXT,2*NEXP/TOPK)]" : "", raw);
    return std::string(buf);
}

}  // namespace l2pf
}  // namespace fnx
