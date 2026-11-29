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
// long, because once the first team is right another move is nearly always a mistake. So the length doubles while
// the rate holds high and halves as soon as it falls (with a floor, so a cold stretch still fills, and a ceiling,
// so a warm one never stops moving altogether).
//
// FNX_SWAP_EPOCH: 0 = promote every window, which is byte for byte what this did before the knob; 1 (default) =
// the adaptive section length below; any N > 1 = exactly N windows per section, for hand A/B without a rebuild.
//
// Two honest limits, both because the word is a hint about a round and not a fact about the cache:
//   - A round that promotes caps its moves at FNX_SWAP_CAP per layer (model.cpp), so a section of N moves at most
//     cap/N experts per layer per round on average. A cold stretch is why the floor of the section length is 16.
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

struct Ctrl {
    int epoch = 16;             // windows per section, now
    int left = 0;               // windows until the next promotion round; 0 = this one is
    double hr = -1.0;           // the L1 hit rate, smoothed; below 0 = no window seen yet
    long long rows_miss = 0;    // rows the tier and the host worker answered since the last window was decided
    long long rows_all = 0;     // rows a window can route over the same windows, both cards
    int pushed = 1;             // the value the cards were last told (their word starts at 1)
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
    if (mode() == 0) return Decision{1, false};
    Ctrl& c = ctrl();

    // the rate over the windows since the last decision, smoothed a little so one noisy window cannot move the length
    if (c.rows_all > 0) {
        double inst = 1.0 - (double) c.rows_miss / (double) c.rows_all;
        inst = std::min(1.0, std::max(0.0, inst));
        c.hr = (c.hr < 0.0) ? inst : c.hr + (inst - c.hr) / 16.0;
        c.rows_miss = 0;
        c.rows_all = 0;
    }

    if (mode() > 1) {
        c.epoch = (int) mode();          // a fixed length: no steering, for a controlled comparison
    } else if (c.hr >= 0.0) {
        if (c.hr >= 0.90) c.epoch = std::min(c.epoch * 2, 256);
        else if (c.hr < 0.65) c.epoch = std::max(c.epoch / 2, 16);
    }

    const bool promote = (c.left <= 0);
    c.left = promote ? c.epoch : c.left - 1;

    Decision d;
    d.go = promote ? 1 : 0;
    d.push = (d.go != c.pushed);
    c.pushed = d.go;
    return d;
}

}  // namespace swap_epoch
}  // namespace fnx

#endif  // SPLIT_SWAP_EPOCH_HPP
