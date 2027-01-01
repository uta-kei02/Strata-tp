// engine/src/split/src/l2_reserve.hpp - how much of a tier GPU stays free, answered once, from one formula.
//
// What was wrong before Step 8z M3: three places decided the same question and none of them asked the card.
//   * src/l2_offload.cu:2276 and :2439 each read FNX_L2_RESERVE_GIB (default 2.0) and stored it into the plan / the
//     context -- two readers of one knob, which the comment at :2443 already called out as a hazard.
//   * src/l2_pf.cu:613 then threw that answer away: `reserve_gib > 2.0 ? reserve_gib : 2.0`. A 2.0 GiB hard floor,
//     hardcoded, on every card -- so a 5070 asked to keep 1.0 GiB kept 2.0 anyway, and a 24 GB card kept 2.0 when
//     10 % of it (2.4 GiB) is what the desktop plus the tier's own churn wants. The floor is why 1,699 MiB of the
//     5070 sat unreachable in logs/tmp/s8z_gen_m1m2_live_ab_v3.txt while FNX_L2_GIB's envelope was being widened:
//     the number an operator sets and the number the code uses were different numbers.
//   * scripts/prod_8010_ctl.sh:140's GROW_FREE_MIB_FLOOR=1536 is the ONLINE GROWTH loop's own floor -- what
//     tools/l8b2_idle_loop.py will not start an idle round under -- and no part of the engine could see it. A tier
//     that reserves 2.0 GiB for "the desktop" and a growth loop that wants 1,536 MiB free are the same reservation
//     said twice in two places, which is exactly how a reserve stops being a reserve.
//
// The contract, in one line a bench can assert:
//     reserve = clamp(max(1.0, 0.10 * total, external, named), 0.5, ceil)
//     ceil    = max(0.5, named) when the operator named a number, else 0.25 * total
// `named` is FNX_L2_RESERVE_GIB and `external` is FNX_L2_EXTERNAL_RESERVE_GIB -- a reservation somebody OUTSIDE the
// engine is already holding against this card (the growth loop's free-MiB floor, a desktop compositor, a second
// process). Both are floors, so each only ever raises the answer; the ceiling is what stops a big external number
// from eating a small card alive, and an operator's own number is never clamped below itself.
//
// FNX_L2_RESERVE_GIB has three states, and "0" is not one of the spellings of "auto" (scripts/prod_8010_ctl.sh and
// the M1/M2 autoword contract both say the word, and a number the operator typed means the number):
//     unset            classic keeps 2.0 GiB, exactly what every build before Step 8z M3 kept
//     auto             nobody named a number: the formula alone answers, from the card and the external floor
//     <number>         the operator's own floor -- under classic it IS the reservation, under FNX_ZERO_BOOT it can
//                      only ever raise the formula's answer
// resolve() below is that rule in one call, so the preplan, setup() and l2_pf.cu's envelope cannot have three
// different opinions about it -- the disagreement this header exists to end.
//
// Every allocation the tier makes is then checked against the SAME answer: free_after = free - ask >= reserve.
// l2_pf.cu's split_slots() already asks cudaMemGetInfo and spends only free - keep; this header makes `keep` that
// formula and says so in the line it prints, so a boot shows which of the four inputs won.
//
// Header only, host-only: no CUDA call in here, so the desk feeds it the four card sizes and the three floors
// (engine/src/split/tools/lifecycle_sim_test.cpp's G4) and an engine reads the real card through cudaMemGetInfo and
// hands the number in. decide() / fits() / gib_from_mib() are pure functions of their arguments; only the two env
// readers below look at the environment, and one of them asks fnx::zero_boot() for classic's "keep the number".
#pragma once

#include "env.hpp"
#include "zero_boot.hpp"   // resolve()'s one classic test: a run that was never told keeps the number it always used

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace fnx {
namespace l2res {

constexpr double kFloorGib = 0.5;        // never reserve less than this: below it a cudaMalloc is a coin flip
constexpr double kAutoGib = 1.0;         // the 1 GiB every desktop GPU wants for the compositor and the X server
constexpr double kAutoShare = 0.10;      // 10 % of the card, the share the 2080 Ti runs have always wanted
constexpr double kCeilShare = 0.25;      // and never a quarter of the card more than that, whatever is asked
constexpr double kClassicDefaultGib = 2.0;   // FNX_L2_RESERVE_GIB unset: l2_offload.cu:2278 / :2445 have always read 2.0
constexpr double kNoNumber = -1.0;           // the word "auto": nobody named a number, so the formula alone answers

inline double clamp_share(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

struct Decision {
    double gib = 0.0;              // the reservation, in GiB
    bool external_over_ceiling = false;   // external asked more than the ceiling allows: say which, loudly
    bool named_over_ceiling = false;      // ... and the same for an operator's own number (it still wins)
    const char* driver = "auto-share";    // which input decided: auto-share | floor | external | named
};

// The formula above. A total at or under zero answers 0: no card was named, so there is nothing to reserve.
inline Decision decide(double total_gib, double external_gib, double named_gib) {
    Decision d;
    if (!(total_gib > 0.0)) return d;
    const double ext = external_gib > 0.0 ? external_gib : 0.0;
    const double named = named_gib > 0.0 ? named_gib : 0.0;
    double ceil_gib = kCeilShare * total_gib;
    if (named > 0.0 && named > ceil_gib) ceil_gib = named;      // an operator's number is never clamped down
    if (ceil_gib < kFloorGib) ceil_gib = kFloorGib;
    double want = kAutoGib;
    d.driver = "floor";
    const double share = kAutoShare * total_gib;
    if (share > want) want = share, d.driver = "auto-share";
    if (ext > want) want = ext, d.driver = "external";
    if (named > want) want = named, d.driver = "named";
    d.gib = clamp_share(want, kFloorGib, ceil_gib);
    // a reservation that came in from outside and had to be cut is the one case where the outside caller's own
    // invariant (its free-MiB floor) may not hold -- the engine says so instead of quietly breaking it.
    d.external_over_ceiling = ext > 0.0 && ext > d.gib + 1e-9;
    d.named_over_ceiling = named > 0.0 && named > d.gib + 1e-9;
    if (d.external_over_ceiling && ext < named) d.driver = "external-over-ceiling";
    return d;
}

inline double auto_gib(double total_gib, double external_gib, double named_gib) {
    return decide(total_gib, external_gib, named_gib).gib;
}

// "auto", in either case the operator's shell left it in, and nothing else. Whole-word compare: a value that starts
// with a-u-t-o but carries more (autо0, "auto2") is not the word and goes to the number parser, which will refuse it.
inline bool word_is_auto(const char* s) {
    return s && ((std::strcmp(s, "auto") == 0) || (std::strcmp(s, "AUTO") == 0));
}

// FNX_L2_RESERVE_GIB as one of its three states. The unset answer is the classic default, so a build that reads this
// and never calls resolve() still reserves what it always reserved; "auto" answers kNoNumber; a negative number is
// no floor at all and answers kNoNumber too; anything else is env_num's own exception, naming the variable and the
// value -- which is what turns the tier off with one line at l2_offload.cu:2453, exactly as it did before.
inline double named_gib() {
    const char* v = std::getenv("FNX_L2_RESERVE_GIB");
    if (!v || !*v) return kClassicDefaultGib;
    if (word_is_auto(v)) return kNoNumber;
    const double x = env_num("FNX_L2_RESERVE_GIB", kClassicDefaultGib);
    return x >= 0.0 ? x : kNoNumber;
}

// What the reservation IS for this card. A classic run that was handed a number, or handed nothing, keeps that number
// exactly -- that is the "1 バイトも変わらない" promise for the 8010's classic boot, whose unset variable answers 2.0.
// "auto" answers the formula, and a zero boot answers the formula with the operator's number as a floor.
inline double resolve(double named_asked, double total_gib, double external_gib) {
    if (named_asked == kNoNumber) return decide(total_gib, external_gib, 0.0).gib;
    if (!fnx::zero_boot()) return named_asked;
    return decide(total_gib, external_gib, named_asked).gib;
}

// ... and who is keeping it, said the same way for the three states. Built here because the format is the contract
// the three-layer test asserts on (tools/test_three_layer_contract.py reads the number back from --check-env).
inline const char* named_word(double named_asked) {
    return named_asked == kNoNumber ? "auto" : "number";
}

// FNX_L2_EXTERNAL_RESERVE_GIB (GiB, default 0 = nobody outside this engine is holding room on the tier).
// A value that does not parse is 0: a measurement reservation must never be the reason a working server stops.
inline double external_gib() {
    static const double v = []() {
        try {
            const double x = env_num("FNX_L2_EXTERNAL_RESERVE_GIB", 0.0);
            return x > 0.0 ? x : 0.0;
        } catch (const std::exception&) {
            return 0.0;
        }
    }();
    return v;
}

// the growth loop speaks whole MiB (l8b2_idle_loop.py --free-mib-floor 1536); the engine speaks GiB. The conversion
// is exact division -- 1,536 MiB is 1.5 GiB -- and rounding UP would over-reserve by half a GiB on that number.
inline double gib_from_mib(long long mib) { return mib > 0 ? (double) mib / 1024.0 : 0.0; }

// The invariant every allocation on this card must keep: after the ask, at least `reserve_gib` is still free.
inline bool fits(unsigned long long free_bytes, unsigned long long ask_bytes, double reserve_gib) {
    const unsigned long long keep = (unsigned long long) (reserve_gib * 1024.0 * 1024.0 * 1024.0);
    return free_bytes >= ask_bytes + keep;
}

// One line, so a boot names the number and the input that won. The kept number is resolve()'s, not decide()'s: a
// classic run that was handed 2.0 must read 2.0 here and mean it, and a run told "auto" reads the formula's answer
// with named=auto next to it. The ceiling printed is the ceiling decide() would have used for the same inputs.
inline std::string line(double total_gib, double external_gib, double named_asked) {
    const double named = named_asked == kNoNumber ? 0.0 : (named_asked > 0.0 ? named_asked : 0.0);
    const Decision d = decide(total_gib, external_gib, named);
    char named_buf[32];
    if (named_asked == kNoNumber)
        std::snprintf(named_buf, sizeof(named_buf), "auto");
    else
        std::snprintf(named_buf, sizeof(named_buf), "%.2f", named_asked);
    char buf[384];
    std::snprintf(buf, sizeof(buf),
                  "fnx: l2: reserve: %.2f GiB of %.1f kept (driver=%s, auto=1.0/10%% share, external=%.2f"
                  " [FNX_L2_EXTERNAL_RESERVE_GIB], FNX_L2_RESERVE_GIB=%s, ceiling=%.2f)",
                  resolve(named_asked, total_gib, external_gib), total_gib,
                  (named_asked != kNoNumber && !fnx::zero_boot()) ? "classic-keeps-number" : d.driver, external_gib,
                  named_buf, (named > kCeilShare * total_gib ? named : kCeilShare * total_gib));
    return std::string(buf);
}

}  // namespace l2res
}  // namespace fnx
