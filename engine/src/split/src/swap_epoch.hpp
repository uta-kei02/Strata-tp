// FNX_SWAP_EPOCH: when the first expert tier is allowed to change teams.
//
// The plan every layer runs (moe.cuh) does three jobs. It keeps the cache's own books - the score that cools every
// window, the lock that protects the slots this window is standing in, the re-lock that keeps them protected next
// window. And it picks the experts to promote. The first two cost a little GPU time and nothing else; the third
// names who moves, and a move means bytes over a link: 3..4 experts a round, 3.3..4.4 MiB a card, 1.4..1.6 ms a
// round spent waiting for copies that only repaid themselves many rounds later (the decprof ruler's tail_wait and
// cache tail columns, and cache_plan's 0.47 ms on top of them).
//
// So promotion runs in sections. A window is either a promotion round or an ordinary one; the plan reads one word
// on the card (ExpertCache::promote_go, model.hpp) and, when the word says ordinary, it keeps every book and moves
// nobody: the listing it hands the copies says "nobody moves", so the deferred copies at the end of the window
// move no bytes and the round waits for nothing. The word changes at most twice a section, and each change is a
// 4-byte copy the host puts on the window's own stream before the graph runs - the graph itself is never rebuilt
// or resized, and an ordinary round calls no CUDA API it did not call before.
//
// How long a section is follows the hit rate, because that is the one number that says whether the cache is still
// hungry. The rate costs nothing to know: the router already leaves each window's picks in the mapped box the host
// manager reads anyway (dec_stats.hpp does the same thing), so a window's L1 share is the rows that came from the
// tier and from the host worker, subtracted from the rows a window can route. Both cards' windows feed one number,
// and one controller decides for both - two cards that promoted on their own view would drift into different
// first teams, which is the one thing a two-card split cannot afford.
//
// A cold stretch (a fresh prompt, a new topic) wants sections short so the tier fills fast; a warm one wants them
// long, because once the first team is right another move is nearly always a mistake. So the length is a shift
// count, and it starts at the shortest length there is: every window. It doubles while the rate holds high and
// halves as the rate falls, and the moment the rate collapses it is back to every window. Every length it can reach
// is a power of two, which is what lets a section open on a bit test rather than a remainder.
//
// FNX_SWAP_EPOCH: 0 = promote every window, which is byte for byte what this did before the knob; 1 (default) =
// the adaptive section length below; any N > 1 = exactly N windows per section, for hand A/B without a rebuild.
//
// Two honest limits, both because the word is a hint about a round and not a fact about the cache:
//   - A round that promotes caps its moves at FNX_SWAP_CAP per layer (model.cpp), so a section of N windows moves
//     at most cap/N experts per layer per round on average, and a long one fills nothing new for a while. That is
//     why the controller starts every run at one window and only stretches after the rate has held high twice.
//   - The rate is read from a mapped box that the next window may already have rewritten (dec_stats.hpp's second
//     limit, verbatim). It steers a length, so a missed window shifts when the next section starts and nothing else.
#ifndef SPLIT_SWAP_EPOCH_HPP
#define SPLIT_SWAP_EPOCH_HPP

#include "env.hpp"
#include "kernels.hpp"

#include <algorithm>

namespace fnx {
namespace swap_epoch {

// what this window's plan is allowed to do, and whether the host has to tell the card about it
struct Decision {
    int go = 1;        // 1 = this window may promote, 0 = it plans and moves nobody
    bool push = false; // the word on the card differs from the one we last sent: send it, once, on the window's stream
};

// the knob, read once: a run that set it and a run that did not both keep one answer for their whole life, so no
// window can disagree with the graph it captured. Negative means unset; anything but 0 and 1 is a fixed length.
inline long long mode() {
    static const long long v = [] {
        const long long x = env_int("FNX_SWAP_EPOCH", 1);
        return x < 0 ? 1LL : x;
    }();
    return v;
}

// The rate is a Q10 fixed-point number, never a decimal one: 1024 means every row came from the tier. Nothing here
// needs finer grain than a tenth of a percent, and whole numbers keep one run's decisions bit for bit reproducible.
//
// Where the three lines sit comes from what a settled run reports about itself: once the first team has stopped
// moving, the rows the tier answers on its own land in a band of roughly 85..96 of 100, and a window that lands a
// few points below the top of that band is the first sign it has started to miss. That sign is not subtle downstream
// either: the wait for the rows the host worker had to answer instead (the ruler's wait_l3 column) jumps from its
// warm two milliseconds to four. Lines placed near 65 or 40 of 100 - the shape a cold tier suggested - never saw
// any of that band, so a run could sit at the longest section there is while the tier leaked. Pulling the lines up
// into the top of the band was the other way to get this wrong: a healthy run's rate wobbles a few points of its own
// accord between reads, so at 942 and 901 the stretch line was crossed about as often as it was held and the length
// fell back to one window over and over. In one ruler 169 of the 200 windows moved experts, the wait for pulling
// them came back at up to 1.30 ms, and the saving the sections buy was handed straight back. So HOLD now sits at the
// level the fastest measured run settled above (90 of 100), DROP sits under the wobble a healthy run shows by
// itself (82 of 100), and CRASH only fires where the rate has left the band for good (70 of 100): a new topic, not
// one bad read.
constexpr int Q10 = 1024;
constexpr uint32_t EWMA_SHIFT = 4;  // one sixteenth of the way to the newest window, as an arithmetic shift
constexpr int32_t HOLD_Q10 = 922;   // 922 of the 1024 rows came from the tier: the team is holding, stretch one
constexpr int32_t DROP_Q10 = 840;   // 840 of them: below the wobble of a healthy run, shorten after two reads
constexpr int32_t CRASH_Q10 = 717;  // 717 of them: a new topic, so go back to every window at once
// How far a section may stretch and how many reads in a row move it one step. The 82 of 1024 wide band between HOLD
// and DROP moves nothing, so a rate sitting on either line cannot flap the length; a rate between them holds it.
// A doubtful window cannot move it either: the smoother closes only a sixteenth of the distance per read, so a
// window a few points out of the band shifts the number by a point or two, and crossing a line takes either a leak
// that lasts STEP_STREAK reads or a window that answered almost nothing at all. One window of doubt therefore costs
// nothing, and a leak that survives two reads (about two rounds of decode) is shortened while it is still cheap.
constexpr uint32_t MAX_SHIFT = 4;   // sections of 1, 2, 4, 8, 16 windows
constexpr uint32_t STEP_STREAK = 2;

struct Ctrl {
    uint32_t shift = 0;      // log2 of the section length: 0 = promote every window, which is what a cold tier wants
    uint32_t win_id = 0;     // windows decided so far; one opens where the low shift bits of this are all zero
    uint32_t period = 1;     // the length this window used, so the ruler prints what actually ran
    int32_t ewma_q10 = -1;   // the smoothed L1 rate; below 0 = no window seen yet
    long long rows_miss = 0; // rows the tier and the host worker answered since the last sample
    long long rows_all = 0;  // rows a window can route over the same windows, both cards
    uint32_t hit_streak = 0;  // reads in a row at or above HOLD
    uint32_t miss_streak = 0;  // reads in a row below DROP
    long long promotes = 0;  // windows that were allowed to move the first team
    long long windows = 0;   // windows this controller decided
    long long promotes_shown = 0;  // what the ruler last printed: each of its lines covers its own stretch
    long long windows_shown = 0;
    int pushed = 1;          // the value the cards were last told (their word starts at 1)
};

inline Ctrl& ctrl() {
    static Ctrl c;
    return c;
}

// One window, as the router left it in the card's mapped box. Both cards call this once per window they wait for;
// it adds their rows together and reads nothing else, so a run that never asks for the ruler still pays a few loads
// of memory the host is already holding.
inline void note_window(int card, const CpuMoeBox* box) {
    if (mode() == 0 || box == nullptr || card < 0) return;
    Ctrl& c = ctrl();
    const int T = std::max(1, std::min(MAXT, (int) box->T));
    const int n_tier = std::min(std::max((int) box->n_l2, 0), MAXT * TOPK);
    const int n_host = std::min(std::max((int) box->n_miss, 0), MAXT * TOPK);
    long long rows = 0;
    for (int m = 0; m < n_tier; ++m) rows += std::max((int) box->l2_n[m], 0);
    for (int m = 0; m < n_host; ++m) rows += std::max((int) box->miss_n[m], 0);
    c.rows_miss += rows;
    c.rows_all += (long long) T * TOPK;
}

// Called once per window, before the window is uploaded. Everything the cards will do this window follows from the
// one Decision returned, so a two-card split never promotes one card and not the other.
inline Decision begin_window() {
    Ctrl& c = ctrl();
    ++c.windows;
    if (mode() == 0) {
        ++c.promotes;   // every window promotes, which is what a run without the knob did
        return Decision{1, false};
    }

    // the rate over the windows since the last sample, both cards, in Q10. Smoothing is one arithmetic shift of the
    // signed difference, so a single noisy window moves the number by a sixteenth of itself and no further.
    if (c.rows_all > 0) {
        long long miss = c.rows_miss > 0 ? c.rows_miss : 0;
        if (miss > c.rows_all) miss = c.rows_all;
        const int32_t sample = (int32_t) (Q10 - (int) (miss * Q10 / c.rows_all));
        c.ewma_q10 = (c.ewma_q10 < 0) ? sample : (c.ewma_q10 + ((sample - c.ewma_q10) >> EWMA_SHIFT));
        c.rows_miss = 0;
        c.rows_all = 0;
    }

    if (mode() > 1) {
        c.hit_streak = 0;
        c.miss_streak = 0;  // a fixed length: no steering, for a controlled comparison
    } else if (c.ewma_q10 >= 0) {
        if (c.ewma_q10 < CRASH_Q10) {
            c.shift = 0;  // the tier is answering for nobody: move every window again, from this one
            c.hit_streak = 0;
            c.miss_streak = 0;
        } else {
            if (c.ewma_q10 >= HOLD_Q10) {
                ++c.hit_streak;
                c.miss_streak = 0;
            } else if (c.ewma_q10 < DROP_Q10) {
                ++c.miss_streak;
                c.hit_streak = 0;
            } else {
                c.hit_streak = 0;
                c.miss_streak = 0;
            }
            if (c.hit_streak >= STEP_STREAK) {
                if (c.shift < MAX_SHIFT) ++c.shift;
                c.hit_streak = 0;
            } else if (c.miss_streak >= STEP_STREAK) {
                if (c.shift > 0) --c.shift;
                c.miss_streak = 0;
            }
        }
    }

    // A length the controller chose is always a power of two, so opening a section is a bit test: the windows whose
    // low shift bits are all zero are the ones allowed to move. shift 0 masks away every bit, so that is every
    // window. Only a hand-set length that is not a power of two still divides, and that path exists for the ruler.
    c.period = (mode() > 1) ? (uint32_t) std::max(1LL, mode()) : (1u << c.shift);
    const uint32_t mask = c.period - 1u;
    const bool promote = ((mask & c.period) == 0u) ? ((c.win_id & mask) == 0u) : ((c.win_id % c.period) == 0u);
    ++c.win_id;
    if (promote) ++c.promotes;

    Decision d;
    d.go = promote ? 1 : 0;
    d.push = (d.go != c.pushed);
    c.pushed = d.go;
    return d;
}

// What the ruler prints: the length in force, the rate that chose it, and how often the first team actually moved.
// Reading the two sample counters clears them, so every line covers the stretch since the ruler's own last line.
struct Shown {
    long long mode = 1;
    uint32_t shift = 0;
    uint32_t period = 1;
    uint32_t max_shift = MAX_SHIFT;
    int32_t ewma_q10 = -1;
    long long promotes = 0;       // windows in this stretch that were allowed to move
    long long windows = 0;        // windows in this stretch
    long long promotes_total = 0; // and the same since the run began
};

inline Shown report_state() {
    Ctrl& c = ctrl();
    Shown s;
    s.mode = mode();
    s.shift = c.shift;
    s.period = c.period;
    s.ewma_q10 = c.ewma_q10;
    s.promotes = c.promotes - c.promotes_shown;
    s.windows = c.windows - c.windows_shown;
    s.promotes_total = c.promotes;
    c.promotes_shown = c.promotes;
    c.windows_shown = c.windows;
    return s;
}

}  // namespace swap_epoch
}  // namespace fnx

#endif  // SPLIT_SWAP_EPOCH_HPP
