// engine/src/split/src/l2_dyn_shape.hpp - how big one tier re-lay may be, given the evidence one look actually has.
//
// What the online growth loop cost the long Codex turns (Step 8z M3 column 4): l2_offload.cu's relay_picks() asks the
// same question at every pass boundary -- "which experts did this stretch want that the arena does not hold?" -- and
// then trades up to FNX_L2_DYN_N pairs. The FNX_L2_DYN_MIN_PICKS floor (16,384) was built to stop a five-token
// question re-laying over noise, and FNX_L2_DYN_WARMUP (Step 8z B-4) later cut that floor to a quarter for the first
// four looks of a cold arena, because a cold arena is the one case where trading early pays.
//
// The two together let a SHORT turn re-lay at full size: the 2027-01-01 grow A/B shows exactly that --
//   `fnx: l2: dyn: swap: 249 pairs (0 with a first-tier slot, 249 out of the model's file) in 25.1 ms,
//     +14142 picks est (10.1% -> 16.5%), verify=off`
// right after a 70-token prompt, and again `253 pairs ... (13.1% -> 23.4%)` after the long one
// (logs/tmp/s8z_gen_m1m2_live_ab_v3.txt). The long one is the trade the tier wants. The short one is a ranking made
// from 70 rows x TOPK picks: a fifth of the floor's evidence, moving the arena's whole resident set anyway -- and the
// NEXT long Codex turn then starts from a tier that was re-laid for the short question, with its L2 hit share down
// (10.1% on that window, against the 20 %+ a settled long session holds).
//
// One rule, and it is a ratio rather than a machine constant:
//
//     reference picks    ref   = FNX_L2_DYN_SHAPE_REF_TOKENS x TOPK x NL     (2,048 rows of THIS model)
//     evidence fraction  frac  = min(1, since / ref)                        picks seen / a long turn's picks
//     pairs this look    ask   = max(1, named_pairs * frac)                 named_pairs = FNX_L2_DYN_N (0 = unbounded)
//     stand down         gain  = moved / since  < kMinCoverGainPt           (a look that would not move cover is flapping)
//
// Why the denominator is the MODEL's and not FNX_L2_DYN_MIN_PICKS. The first draft of this header divided by the
// 16,384-pick floor, and on the real box that made the whole rule dead code: a look's picks are
// rows x TOPK x NL -- counted over every layer, which is what l2_offload.cu:3852-3856 sums -- so on this model's
// 48 layers x 10 picks a 70-token prompt is 70 x 480 = 33,600 picks, the 70-token short-warm of the v3 A/B is
// 221,000, and long-A-cold's 17,445-token prompt is 8,451,000 (logs/tmp/s8z_gen_m1m2_live_ab_v3.txt's
// "l2: dyn: swap: 249 pairs" after short-warm, and its counts lines). Every one of those is already past 16,384, so
// frac was 1.0 for any turn over 35 tokens and the ask stayed at the full 256 pairs -- which is exactly the
// 249-pair re-lay that cost the next long Codex turn its L2 hit share. Dividing by a turn of REFERENCE length
// (2,048 rows, a long-enough-to-rank prompt) says the same thing on a 48-layer model and on a 32-layer one, and
// answers "how much of a long turn does this look hold" rather than "is this look past a constant".
//
// At frac = 1 -- a turn of 2,048 rows or longer, or a run of shorter ones -- both rules answer exactly what they
// did before the knob, bit for bit, and FNX_L2_DYN_SHAPE=0 is only the fast way back to that.
//
// The gain rule is the per-look twin of the per-pair rule the picker already applies at l2_offload.cu:4045
// ("the newcomer has to be wanted at least twice as much as the victim"). It runs after the picker has filled
// `picked` and BEFORE the tier is parked (l2_offload.cu:4129), so standing down moves no byte -- the same exit the
// picker's own "those pairs wait for the next boundary" already takes at :4126.
//
// Pure and header only, so the desk drives a whole session through it -- long 17k, three 70-token probes, long 22k --
// and checks the pairs, the stand-downs and the bit-exactness of a pure long session (lifecycle_sim_test.cpp's G4).
//
// classic answers "off". relay_picks() is only reached with FNX_L2_DYN >= 2, and every classic run has its own
// answer for how big a re-lay is; the default here is fnx::zero_boot(), so an environment with the grow knobs
// stripped (switch classic, and the automatic fallback that strips them) gets the pre-M3 behaviour with no byte
// moved -- not because a classic run would be harmed, but because a knob that changes classic by default is a knob
// nobody measured.
#pragma once

#include "env.hpp"
#include "zero_boot.hpp"   // the default is fnx::zero_boot(): a stripped environment is classic, and classic is off

#include <algorithm>
#include <cstdio>
#include <string>

namespace fnx {
namespace l2dyn {

// the least a look may move the tier's covered share, in percentage points, to be worth parking the tier for.
// 0.5 pt of a 14.5 M-pick run is 72 k picks; the measured long-turn gains are 10.3 and 6.4 pt (the two lines above),
// so this stops flapping and never stops a real trade.
constexpr double kMinCoverGainPt = 0.5;

// FNX_L2_DYN_SHAPE: unset = the two rules above under FNX_ZERO_BOOT and OFF for a classic run, 1 = the rules,
// 0 = the build that ran before Step 8z M3, byte for byte. A value that does not parse keeps whatever the boot
// itself would have answered, the way every other measuring knob does.
inline bool shape_on() {
    static const bool v = []() {
        const bool dflt = fnx::zero_boot();
        try {
            return env_int("FNX_L2_DYN_SHAPE", dflt ? 1 : 0) != 0;
        } catch (const std::exception&) {
            return dflt;
        }
    }();
    return v;
}

// FNX_L2_DYN_SHAPE_REF_TOKENS (default 2,048): the turn length whose picks are "full evidence". It is a TURN count,
// not a pick count, so the same word means the same thing on a model with other layers or other top-k -- the
// multiplication below is what turns it into picks. 1 is the floor: a reference of 0 rows would answer frac = 1
// for every look, which is the dead rule the 16,384-pick floor was on the real box.
constexpr long long kRefTokens = 2048;

inline long long shape_ref_tokens() {
    static const long long v = []() {
        try {
            const long long x = env_int("FNX_L2_DYN_SHAPE_REF_TOKENS", kRefTokens);
            return x >= 1 ? x : kRefTokens;
        } catch (const std::exception&) {
            return kRefTokens;
        }
    }();
    return v;
}

// reference picks = ref_tokens x TOPK x NL. TOPK x NL is exactly what a look's counter adds per routed row
// (l2_offload.cu:3852-3856 sums [decode|prompt][NL][NEXP], and every row carries TOPK picks in each of the NL
// layers), so this is the ONE place the model's shape enters the ratio and the caller passes what the build knows.
// A model with no MoE (topk 0) or no layers answers 0, which pairs_ask() reads as "shape nothing".
inline unsigned long long ref_picks(long long ref_tokens, int topk, int nlayers) {
    if (ref_tokens < 1 || topk < 1 || nlayers < 1) return 0;
    return (unsigned long long) ref_tokens * (unsigned long long) topk * (unsigned long long) nlayers;
}

inline double min_gain_pt() {
    static const double v = []() {
        try {
            const double x = env_num("FNX_L2_DYN_MIN_GAIN_PT", kMinCoverGainPt);
            return x >= 0.0 ? x : kMinCoverGainPt;
        } catch (const std::exception&) {
            return kMinCoverGainPt;
        }
    }();
    return v;
}

// the evidence fraction, in [0, 1]. `basis` is this model's reference picks -- a 0 basis (a model whose shape answers
// nothing, or a reference the operator turned off) means "no ratio to make" and answers 1, which leaves the pairs
// alone rather than inventing a bound.
inline double evidence_fraction(unsigned long long since, unsigned long long basis) {
    if (basis == 0) return 1.0;
    if (since >= basis) return 1.0;
    return (double) since / (double) basis;
}

// How many pairs this look may trade. named_pairs = FNX_L2_DYN_N, and 0 means "as many as the arena holds" -- an
// unbounded ask the engine has always honoured, which the clamp does not silently bound (that would be a behaviour
// change behind a knob that is supposed to only SHAPE the evidence-driven case).
inline std::size_t pairs_ask(bool on, std::size_t named_pairs, unsigned long long since,
                             unsigned long long basis) {
    if (!on || named_pairs == 0) return named_pairs;
    const double frac = evidence_fraction(since, basis);
    if (frac >= 1.0) return named_pairs;
    std::size_t n = (std::size_t) ((double) named_pairs * frac);
    if (n < 1) n = 1;
    return n < named_pairs ? n : named_pairs;
}

// The flapping guard: did this look's picked set move the covered share enough to be worth parking the tier?
// `moved` is the picks the picked pairs would bring inside, `since` the picks the look saw -- the same two numbers
// the swap line prints as `+N picks est (x% -> y%)`.
inline bool gain_ok(bool on, unsigned long long since, unsigned long long moved, double floor_pt) {
    if (!on || floor_pt <= 0.0) return true;
    if (since == 0) return false;
    const double pt = 100.0 * (double) moved / (double) since;
    return pt + 1e-9 >= floor_pt;
}

// One line when a look was shaped, so the bench can see the ratio rather than guess it -- including what the ratio
// was measured against, because "evidence 0.225" with no basis printed is a number a reader cannot check.
inline std::string shape_line(unsigned long long since, unsigned long long basis, std::size_t named_pairs,
                              std::size_t asked) {
    char buf[320];
    std::snprintf(buf, sizeof(buf),
                  "fnx: l2: dyn: shape: %zu of %zu pairs (evidence %llu of %llu picks = %.3f of a %lld-row turn,"
                  " min cover gain %.2f pt)  [FNX_L2_DYN_SHAPE=0 for the full ask]",
                  asked, named_pairs, since, basis, evidence_fraction(since, basis), shape_ref_tokens(),
                  kMinCoverGainPt);
    return std::string(buf);
}

}  // namespace l2dyn
}  // namespace fnx
