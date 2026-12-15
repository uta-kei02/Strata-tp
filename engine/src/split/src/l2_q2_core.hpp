// Phase 10's placement brain (docs/m3_plan.md sec.9.12): the part of a re-lay that decides *who* trades, with every
// CUDA and Model dependency taken out. The engine already knows how to move one expert's bytes 1-for-1 into an arena
// row it picked for the shape (l2_offload.cu's relay_picks); what it does not know is which trades are worth making
// between decode rounds, and how to stop the same pair from trading straight back out again.
//
// Three things answer that, all of them replayed offline first (out/_work/l2_sim/sim_l2_2q.py, whose walk() this file
// mirrors line for line):
//
//   * heat  - an EMA over picks. A pick adds 1.0; an expert nobody picks loses 1.5% per round. The engine's own
//             ranking restarts at every pass (l2_offload.cu:1095), which is far too coarse to trade on between two
//             rounds of a decode, so the decay carries across passes here and is applied lazily: hot(i, r) decays the
//             stored value by decay^(r - stamp) on read, so nothing has to be touched 24576 times a round.
//   * 2Q    - an expert that falls out of the arena for the first time is only *observed*. It takes a second fall
//             before it may be promoted, which is what keeps a one-off prompt expert from evicting something that
//             every decode would have wanted back.
//   * boost - the newcomer a trade just promoted starts at the victim's heat times 1.5 (at least as much as its own),
//             so the coldest-seat scan does not name it again one round later. The engine's own rule for a re-lay is
//             the harsher "no newcomer that holds a first-tier slot" (sec.9.9); a slot is read here as a veto for
//             both sides of a pair, which is the same safety with less bookkeeping.
//
// Nothing in this file moves a byte, calls CUDA or names a model: it takes the placement as arrays and answers with
// pairs, so the whole policy runs as a host-only unit test (out/_work/p10_2q/test_q2_core.cpp) with the arena standing
// in as an int.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace fnx {
namespace l2 {
namespace q2 {

// everything the knob can say, with the values the offline replay judged GO on (out/docs/step0_l2_2q_sim_verdict.md)
struct Conf {
    int k = 8;                // pairs one round may stage, and the number of stage frames (the arena's seats stay 1-for-1)
    double hys = 2.0;         // a newcomer must be wanted this many times more than the coldest victim
    double min_heat = 4.0;    // ... and wanted at least this much in absolute terms
    double decay = 0.985;     // what heat loses per round nobody picks it
    double boost = 1.5;       // a promoted newcomer starts at the victim's heat times this
    int min_obs = 2;          // 2Q: falls needed before an expert may be promoted
    int delay = 2;            // rounds from choosing a pair to it taking effect (the two rounds the DMA needs)
    size_t cand_cap = 2048;   // the observation list's ceiling, so a long run cannot grow the scan without bound
};

// one side's picks of the window that is running: the tier's worker writes the arena's hits (l2_dec.cu), the host
// manager writes the picks that fell to RAM (engine.cu), and both do it while this thread is somewhere else. Each
// Feed therefore has exactly one writer, and the reader only ever arrives at a window boundary - the point where the
// previous window's last layer already spun on that side's done counter (kernels.cu:2485 / 2496), so every record of
// the window that just ended is in the ring before the reader looks. A list is written slot-first and its count
// published afterwards, so the worst a racing writer can do is let one entry of the *next* window be counted a round
// early. Heat is a heuristic; that is worth zero extra synchronization.
class Feed {
  public:
    Feed() = default;
    Feed(int nl, int nexp, int cap)
        : nl_(nl > 0 ? nl : 0), nexp_(nexp > 0 ? nexp : 0), cap_(cap > 0 ? cap : 1),
          n_((size_t) (nl > 0 ? nl : 0)), e_((size_t) (nl > 0 ? nl : 0) * (size_t) (cap > 0 ? cap : 1), 0) {}

    // ids are expert numbers within one layer (the boxes' miss_w / l2_w columns, before the layer is folded in)
    void note(int layer, const int* ids, int count) {
        if (layer < 0 || layer >= nl_ || !ids || count <= 0) return;
        int n = n_[(size_t) layer].load(std::memory_order_relaxed);
        for (int m = 0; m < count && n < cap_; ++m) {
            const int e = ids[m];
            if (e < 0 || e >= nexp_) continue;   // the boxes are fixed size; a stale tail is not a pick
            e_[(size_t) layer * (size_t) cap_ + (size_t) n] = e;
            ++n;
        }
        n_[(size_t) layer].store(n, std::memory_order_release);
    }

    template <class Sink>
    void drain(Sink&& sink) {
        for (int l = 0; l < nl_; ++l) {
            const int n = n_[(size_t) l].load(std::memory_order_acquire);
            if (n <= 0) continue;
            sink(l, n, &e_[(size_t) l * (size_t) cap_]);
            n_[(size_t) l].store(0, std::memory_order_relaxed);
        }
    }

    int nl() const { return nl_; }
    int nexp() const { return nexp_; }
    int cap() const { return cap_; }

  private:
    int nl_ = 0, nexp_ = 0, cap_ = 0;
    std::vector<std::atomic<int>> n_;
    std::vector<int> e_;
};

// one trade: entry `ni` takes the arena row `row` that entry `vi` is giving up. `frame` is the stage slot the bytes
// rode in, filled and released by the CUDA side.
struct Pair {
    int ni = 0, vi = 0;
    int cls = -1;
    int frame = -1;
    long long row = -1;
    double hc = 0, hv = 0;
    int apply = 0;      // the round this trade takes effect (round + delay, set by select)
};

class Core {
  public:
    Core() = default;
    Core(size_t nidx, const Conf& conf) : nidx_(nidx), c_(conf) {
        heat_.assign(nidx_, 0.0);
        stamp_.assign(nidx_, -1);
        obs_.assign(nidx_, 0);
        flags_.assign(nidx_, 0);
        seen_.assign(nidx_, 0);
        lut_.clear();
        lut_.reserve(4096);
        double v = 1.0;
        for (int i = 0; i < 4096; ++i) {
            lut_.push_back(v);
            v *= c_.decay;
        }
    }

    void set_conf(const Conf& conf) { c_ = conf; }
    const Conf& conf() const { return c_; }

    // decayed heat of entry i as of round r. Entries nobody has ever named are zero and stay zero.
    double hot(size_t i, int round) const {
        const int seen = stamp_[i];
        if (seen < 0 || seen >= round) return heat_[i];
        const size_t d = (size_t) (round - seen);
        return heat_[i] * (d < lut_.size() ? lut_[d] : 0.0);
    }

    // Fold one pick in. The caller hands an entry index that already carries its layer (the arena numbering,
    // layer * nexp + expert), the placement `at` (>= 0: the arena holds that expert) and the `l1` veto bitmap (a
    // card held it in its own first-tier slot, so this tier never had to fetch it). A pick always feeds heat;
    // only a pick that fell out of both tiers grows the observation count, which is 2Q's first queue.
    void note_entry(int round, size_t i, const long long* at, const unsigned char* l1) {
        if (i >= nidx_ || seen_[i] == seq_) return;   // this window named it already (both sides counted once)
        seen_[i] = seq_;
        heat_[i] = hot(i, round) + 1.0;
        stamp_[i] = round;
        if (at && at[(size_t) i] >= 0) return;        // resident: it never fell, so 2Q has nothing to note
        if (l1 && l1[(size_t) i]) return;             // a card's own slot answered it: that byte is not this tier's
        if (++obs_[i] < (unsigned) (c_.min_obs > 0 ? c_.min_obs : 2)) return;
        if (flags_[i] & (kCand | kBusy)) return;      // already queued, or already on its way in
        flags_[i] |= kCand;
        cand_.push_back(i);
    }

    // a window is over: the next one must dedup against its own stamps, not this one's
    void end_window() { ++seq_; }

    // staged pairs whose effect round has come. They leave the queue here and are the CUDA side's business now; the
    // newcomer keeps its claim (kBusy) and the victim its mark (kTaken) until promote() or abandon() says otherwise.
    void due(int round, std::vector<Pair>& out) {
        size_t w = 0;
        for (size_t j = 0; j < pend_.size(); ++j) {
            if (pend_[j].apply <= round) out.push_back(pend_[j]);
            else pend_[w++] = pend_[j];
        }
        pend_.resize(w);
    }

    size_t inflight() const { return pend_.size(); }
    size_t candidates() const { return cand_.size(); }
    unsigned observations(size_t i) const { return i < nidx_ ? obs_[i] : 0; }

    // Drop everything that has not landed (a prefill is about to read the arena on its own terms). `freed`, when
    // given, receives the pairs so the CUDA side can hand their stage frames back; nothing was written, so the
    // placement stays exactly as it was.
    void clear_pending(std::vector<Pair>* freed = nullptr) {
        for (const Pair& p : pend_) {
            flags_[p.ni] &= ~kBusy;
            flags_[p.vi] &= ~kTaken;
            if (freed) freed->push_back(p);
        }
        pend_.clear();
    }

    // Choose this round's trades. `cls` groups entries whose layers are described alike (the shape key M3-2 built,
    // -1: this layer trades in neither direction); `room` is how many stage frames are free, which is where the
    // arena's seats and the pinned scratch both cap the answer. `scan` is the caller's live list of the entries that
    // currently hold an arena seat: only those can be a victim, so the seat hunt costs one pass over the residents
    // instead of one over every (layer, expert) the model has. Passing null falls back to scanning all of them,
    // which is what the host-only test does.
    // `parked` optionally names the entries a bank lease is answering from its own RAM right now (one bit per
    // entry, see l2_banks.hpp): those come back on demand from the lease that parked them, so naming them as a
    // newcomer would only spend a page-locked row on an expert that is about to be handed its arena seat anyway.
    // Null, or a bitmap with every bit clear, is the run that never demoted a bank: nothing here changes.
    void select(int round, const long long* at, const int* cls, const unsigned char* l1, int room,
                const int* scan, size_t scan_n, std::vector<Pair>& out,
                const std::atomic<unsigned long long>* parked = nullptr, int parked_words = 0) {
        if (room <= 0 || !at || !cls || !l1) return;
        prune(round, at, cls, l1, parked, parked_words);
        if (cand_.empty()) return;
        // Seat and newcomer must share a shape, so only the classes some candidate belongs to are worth scanning
        int top = -1;
        for (size_t j = 0; j < cand_.size(); ++j)
            if (cls[cand_[j]] > top) top = cls[cand_[j]];
        if (top < 0) return;
        want_.assign((size_t) top + 1, 0);
        for (size_t j = 0; j < cand_.size(); ++j)
            if (cls[cand_[j]] >= 0) want_[(size_t) cls[cand_[j]]] = 1;
        // ... and of those only the coldest `room + 4` residents of each class can ever be named, which turns the
        // seat hunt into one bounded pass with no per-class allocation
        const size_t keep = (size_t) room + 4;
        cold_.resize((size_t) top + 1);
        for (size_t c = 0; c < cold_.size(); ++c) cold_[c].clear();
        const size_t walk_n = scan ? scan_n : nidx_;
        for (size_t w = 0; w < walk_n; ++w) {
            const size_t i = scan ? (size_t) scan[w] : w;
            if (i >= nidx_) continue;
            const int c = cls[i];
            if (c < 0 || c >= (int) want_.size() || !want_[(size_t) c]) continue;
            if (at[i] < 0 || l1[i] || (flags_[i] & kTaken)) continue;
            std::vector<Seat>& b = cold_[(size_t) c];
            const double h = hot(i, round);
            if (b.size() < keep) {
                b.push_back({h, (int) i});
                if (b.size() == keep) std::sort(b.begin(), b.end());
                continue;
            }
            if (h < b.back().first) {
                b.back() = {h, (int) i};
                std::sort(b.begin(), b.end());
            }
        }
        // hottest newcomer first: the offline replay's order, and the only order that spends the K seats on the
        // experts the next rounds actually want
        std::sort(cand_.begin(), cand_.end(), [&](size_t a, size_t b) { return hot(a, round) > hot(b, round); });
        for (size_t j = 0; j < cand_.size() && (int) out.size() < room; ++j) {
            const int ni = (int) cand_[j];
            const int c = cls[ni];
            if (c < 0 || (size_t) c >= cold_.size() || cold_[(size_t) c].empty()) continue;
            const double hc = hot((size_t) ni, round);
            int vi = -1;
            double hv = 0;
            for (size_t u = 0; u < cold_[(size_t) c].size(); ++u) {
                const size_t cand_v = (size_t) cold_[(size_t) c][u].second;
                if (at[cand_v] < 0 || (flags_[cand_v] & kTaken) || l1[cand_v]) continue;
                vi = (int) cand_v;
                hv = cold_[(size_t) c][u].first;
                break;
            }
            if (vi < 0) continue;
            // the coldest seat of this shape is not worth the trade, and everything behind it is hotter: drop the
            // whole pool for this round rather than walk 512 entries to fail again (l2_offload.cu:1220-1222)
            if (hc < hv * c_.hys || hc < c_.min_heat) {
                cold_[(size_t) c].clear();
                continue;
            }
            Pair p;
            p.ni = ni;
            p.vi = vi;
            p.cls = c;
            p.row = at[vi];
            p.hc = hc;
            p.hv = hv;
            flags_[ni] |= kBusy;
            flags_[vi] |= kTaken;
            p.apply = round + (c_.delay > 0 ? c_.delay : 2);
            pend_.push_back(p);
            out.push_back(p);
        }
    }

    // the trade landed: the newcomer inherits the seat, and the protection that keeps it there
    void promote(const Pair& p, int round) {
        const double keep = hot((size_t) p.ni, round);
        const double boot = hot((size_t) p.vi, round) * c_.boost;
        heat_[p.ni] = keep > boot ? keep : boot;
        stamp_[p.ni] = round;
        flags_[p.ni] &= ~kBusy;
        flags_[p.vi] &= ~kTaken;
        drop_pending(p);
        drop_cand((size_t) p.vi);
        // the newcomer just left the observation list: it holds a seat now, so it is no longer something to promote
        drop_cand((size_t) p.ni);
    }

    // a staged pair whose effect round has come is not committable *right now* (the cards are still busy, or its
    // bytes have not landed): it must not be lost, so it goes back with a claim on the next boundary. The flags
    // stay, which keeps the seat and the newcomer claimed while it waits.
    void requeue(const Pair& p, int round) {
        Pair q = p;
        q.apply = round + 1;
        pend_.push_back(q);
    }

    // the seat went away underneath us (or the copy failed): the arena keeps what it had, and both sides come back
    void abandon(const Pair& p) {
        flags_[p.ni] &= ~kBusy;
        flags_[p.vi] &= ~kTaken;
        drop_pending(p);
    }

  private:
    static const unsigned char kCand = 1;    // on the observation list
    static const unsigned char kBusy = 2;    // chosen, bytes on their way, not yet committed
    static const unsigned char kTaken = 4;   // already named as a victim in a pair that has not landed

    void drop_cand(size_t i) {
        if (!(flags_[i] & kCand)) return;
        flags_[i] &= ~kCand;
        for (size_t j = 0; j < cand_.size(); ++j)
            if (cand_[j] == i) {
                cand_[j] = cand_.back();
                cand_.pop_back();
                return;
            }
    }

    // a landed or dropped pair leaves the staged queue: at most K entries, so a linear scan is the cheapest thing here
    void drop_pending(const Pair& p) {
        size_t w = 0;
        for (size_t j = 0; j < pend_.size(); ++j) {
            if (pend_[j].ni == p.ni && pend_[j].vi == p.vi) continue;
            pend_[w++] = pend_[j];
        }
        pend_.resize(w);
    }

    // stale candidates come off here: a resident, an in-flight entry, a shape nobody can pair, a first-tier holder and
    // anything whose decayed heat has fallen under a quarter of the bar all stop being interesting
    // Is entry i parked - answered from the bank lease's own held RAM? Such an entry's host bytes belong to that
    // lease, which is free to release them the moment the row lands back in the arena, so they must not be taken
    // on as a newcomer: a ledger row that names memory somebody else owns ends up lending bytes it cannot keep.
    // A victim needs no such test, because the seat hunt already insists on at[i] >= 0 and a parked entry has -1.
    static bool parked_row(const std::atomic<unsigned long long>* parked, int words, size_t i) {
        if (!parked || words <= 0 || i >= (size_t) words * 64) return false;
        return (parked[i >> 6].load(std::memory_order_acquire) & (1ULL << (i & 63))) != 0;
    }

    void prune(int round, const long long* at, const int* cls, const unsigned char* l1,
               const std::atomic<unsigned long long>* parked = nullptr, int parked_words = 0) {
        const double floor_h = c_.min_heat * 0.25;
        size_t w = 0;
        for (size_t j = 0; j < cand_.size(); ++j) {
            const size_t i = cand_[j];
            if (at[i] >= 0 || (flags_[i] & kBusy) || cls[i] < 0 || (l1 && l1[i]) || hot(i, round) < floor_h ||
                parked_row(parked, parked_words, i)) {
                flags_[i] &= ~kCand;
                continue;
            }
            cand_[w++] = i;
        }
        cand_.resize(w);
        if (cand_.size() <= c_.cand_cap) return;
        // a run that never stops picking would otherwise scan the same cold names forever
        std::nth_element(cand_.begin(), cand_.begin() + (ptrdiff_t) c_.cand_cap, cand_.end(),
                         [&](size_t a, size_t b) { return hot(a, round) > hot(b, round); });
        for (size_t j = c_.cand_cap; j < cand_.size(); ++j) flags_[cand_[j]] &= ~kCand;
        cand_.resize(c_.cand_cap);
    }

    size_t nidx_ = 0;
    Conf c_;
    std::vector<double> heat_, lut_;
    std::vector<int> stamp_;
    std::vector<unsigned> obs_, seen_;
    std::vector<unsigned char> flags_;
    std::vector<unsigned char> want_;
    struct Seat {
        double first;
        int second;
        bool operator<(const Seat& o) const { return first < o.first; }
    };
    std::vector<std::vector<Seat>> cold_;
    std::vector<Pair> pend_;
    std::vector<size_t> cand_;   // the observation list's second queue: entries cleared to promote
    unsigned seq_ = 1;
};

// ---------------------------------------------------------------------------
// The slot ledger: who holds a stage frame and a page-locked row, and what becomes of them when a trade commits.
// l2_offload.cu was written with exactly these rules; they live here so the host-only check
// (out/_work/p11_fix/test_q2_core.cpp) exercises the code the cards actually run, with the CUDA state stood in for
// by whatever the caller holds - the ledger is a template, so nothing here names a card count, a byte or a Model.
//
// Every bug the Phase 10+11 integration run found lives in this ledger: a committed trade that stayed on the
// crossing list and had its frame and rows handed back a second time (bad=44), a page-locked pool one shape class
// ate whole (no_land=1451), and an arena row whose byte ranges were agreed by two different rules. Each rule
// below has a case in that check.

// Take a stage frame. A frame listed twice on the free list is a bookkeeping bug, not a second frame: the in-use
// mark is what keeps one frame from being handed to two pairs, whatever the list itself has done.
template <class G>
int take_frame(G& g) {
    while (!g.free_fr.empty()) {
        const int f = g.free_fr.back();
        g.free_fr.pop_back();
        if (f >= 0 && f < (int) g.fr.size() && !g.fr_used[(size_t) f]) {
            g.fr_used[(size_t) f] = 1;
            return f;
        }
    }
    return -1;
}

// Hand one back. Only a frame that is actually borrowed goes back, so a double give cannot put one frame on the
// free list twice.
template <class G>
void give_frame(G& g, int f) {
    if (f >= 0 && f < (int) g.fr.size() && g.fr_used[(size_t) f]) {
        g.fr_used[(size_t) f] = 0;
        g.free_fr.push_back(f);
    }
}

// A split below this is not worth a ledger entry: no pick can use a sliver this small, and every round would walk
// it for nothing. The rows arm() makes are far larger, so this floor only ever keeps dust out of the free list.
constexpr size_t kLandDustBytes = 4096;

// The smallest tail worth putting back on a card's free list: the smallest shape that card can be asked for
// (g.lmin, which arm() measures from the model), because a tail under that fits no layer at all and every round
// would walk it for nothing. The dust floor is only the answer for a card whose shapes were never measured.
// Keeping lmin instead of a fixed page is also what stops a long run from bleeding: a cut that keeps the floor a
// row was made for leaves the rest of the block on the list, where the next smaller shape can still use it.
template <class G>
size_t land_keep(const G& g, int t) {
    size_t keep = kLandDustBytes;
    if (t >= 0 && (size_t) t < g.shapes.size() && !g.shapes[(size_t) t].empty()) keep = g.shapes[(size_t) t].front();
    return keep;
}

// Cut a borrowed row to the bytes this trade really holds, and put the rest back on the free list as a row of its
// own - the same page-locked block, the same device name, an address that starts where the cut was made. Bytes are
// neither invented nor lost: the head keeps exactly cap and the tail begins at raw + cap, so every address on the
// card is named once and the card's total is what arm() and the loader gave it. A row must never claim more than
// the bytes it holds, because phase A copies up to the end of it.
template <class G>
void trim_land(G& g, int t, int i, size_t cap, int cls, size_t keep) {
    auto& v = g.land[(size_t) t];
    if (i < 0 || (size_t) i >= v.size() || cap >= v[(size_t) i].cap) return;
    const size_t spare = v[(size_t) i].cap - cap;
    auto tail = v[(size_t) i];
    v[(size_t) i].cap = cap;
    v[(size_t) i].cls = cls;
    if (!tail.raw || spare < keep) return;
    tail.raw = tail.raw + cap;
    if (tail.cdev) tail.cdev = tail.cdev + cap;
    tail.cap = spare;
    tail.cls = -1;                                  // it fits no shape the loader named, so any pick may have it
    g.land[(size_t) t].push_back(tail);
    g.land_used[(size_t) t].push_back(0);
    g.free_land[(size_t) t].push_back((int) g.land[(size_t) t].size() - 1);
}

// A row of the right shape, big enough, and free. Prefer one that already fits this exact shape: the rows handed
// over by committed trades are sized for the class they came from, and re-finding a general row every round would
// strand them.
//
// How many distinct expert shapes the ledger reserves a row for on one card. A model has a handful at most (one
// per distinct expert layout); arm() keeps the largest ones, so a model with more still trades and only loses
// coverage of the shapes it dropped.
constexpr int kMaxShapes = 16;

// May a pick of `need` spend a free row of `cap` bytes? A row is worth what the largest shape it can hold is worth,
// and the row a commit gives back is always sized for the shape that just committed - so the last row a bigger
// shape could hold is worth more kept than spent. arm() sizes every row for the largest layer on its card, so
// without this the small shapes ate all of them within a few dozen commits and the largest shape then failed every
// pick for the rest of the run, no_land climbing with the round count while the pool still held plenty of bytes.
// One row per shape stays behind for that shape; the rest trade freely, and a card with a single shape (the common
// model) is never restricted at all.
template <class G>
bool land_spare(const G& g, int t, size_t need, size_t cap) {
    const auto& sh = g.shapes[(size_t) t];
    size_t serve = 0;
    for (size_t s = 0; s < sh.size(); ++s)
        if (sh[s] <= cap) serve = sh[s];
    if (serve <= need) return true;                     // no bigger shape could hold these bytes anyway
    const auto& v = g.land[(size_t) t];
    const auto& fq = g.free_land[(size_t) t];
    for (size_t seen = 0, q = 0; q < fq.size(); ++q) {
        const int i = fq[q];
        if (i < 0 || (size_t) i >= v.size() || g.land_used[(size_t) t][(size_t) i]) continue;
        if (v[(size_t) i].cap >= serve && ++seen > 1) return true;
    }
    return false;
}

// The second pass is best-fit, and the row is cut to the need before it is handed over. arm() sizes every row for
// the largest layer on its card (l2_offload.cu), while the layer that commits is usually a smaller one: under
// first-fit a full-sized row went to a small shape, the commit sized it down to that shape, and the bytes in
// between left the ledger for good. Over a long run that leak was the whole of no_land - 22,307 of them in 3,000
// rounds - because the bigger shape classes were left with free rows too small to fit and called every pick a
// failure, while the pool still had plenty of bytes on the list.
template <class G>
int take_land(G& g, int t, int cls, size_t need) {
    auto& v = g.land[(size_t) t];
    auto& fq = g.free_land[(size_t) t];
    for (int pass = 0; pass < 2; ++pass) {
        const bool exact = pass == 0;
        size_t best = (size_t) -1;
        for (size_t pick = 0; pick < fq.size(); ++pick) {
            const int i = fq[pick];
            if (i < 0 || (size_t) i >= v.size() || g.land_used[(size_t) t][(size_t) i]) continue;
            const size_t cap = v[(size_t) i].cap;
            if (cap < need) continue;
            if (exact != (v[(size_t) i].cls == cls)) continue;
            if (!exact && !land_spare(g, t, need, cap)) continue;
            if (best == (size_t) -1 || cap < v[(size_t) fq[best]].cap) best = pick;
        }
        if (best == (size_t) -1) continue;
        const int i = fq[best];
        fq[best] = fq.back();
        fq.pop_back();
        g.land_used[(size_t) t][(size_t) i] = 1;
        trim_land(g, t, i, need, cls, land_keep(g, t));
        return i;
    }
    return -1;
}

// A row back on its card's free list - once, and only if it was borrowed.
template <class G>
void give_land(G& g, int t, int i) {
    if (i >= 0 && i < (int) g.land[(size_t) t].size() && g.land_used[(size_t) t][(size_t) i]) {
        g.land_used[(size_t) t][(size_t) i] = 0;
        g.free_land[(size_t) t].push_back(i);
    }
}

// Which entry, if any, already names these bytes on this card - borrowed or free. A row is spare exactly once, so a
// second name for one address is a corruption: two trades stage over bytes an expert is still reading. The
// hand-over used to append a name for the row the newcomer came out of without looking at the entry that row
// already had, which is how one row ended up in two hands.
template <class G>
int land_owner(const G& g, int t, const void* raw) {
    if (!raw || t < 0 || (size_t) t >= g.land.size()) return -1;
    const auto& v = g.land[(size_t) t];
    for (size_t i = 0; i < v.size(); ++i)
        if (v[(size_t) i].raw && (const void*) v[(size_t) i].raw == raw) return (int) i;
    return -1;
}

// Does any row of this card other than `skip` claim bytes that overlap [raw, raw + cap)? FNX_L2_2Q_VERIFY only:
// the walk is over that card's rows, and two trades claiming part of one page-locked row is the one ledger fault
// that would publish a real corruption, so it is stopped before a byte of it moves.
template <class G>
bool land_clash(const G& g, int t, const void* raw, size_t cap, int skip) {
    if (!raw || cap == 0) return false;
    const char* lo = (const char*) raw;
    const char* hi = lo + cap;
    const auto& v = g.land[(size_t) t];
    for (size_t i = 0; i < v.size(); ++i) {
        if ((int) i == skip || !v[(size_t) i].raw || v[(size_t) i].cap == 0) continue;
        const char* o = v[(size_t) i].raw;
        if (lo < o + v[(size_t) i].cap && o < hi) return true;
    }
    return false;
}

// How many bytes a vacated row really holds, in the ledger's words: the same rule host_pieces() uses when it
// copies an expert's two slices into a row, so the row a trade hands back is sized by exactly the rule the copy
// was made with. Both sides read one file, so the two can never drift. whole means the two slices sit together and
// the row holds gs + ds; otherwise this address names only the gate|up block, and the rest is not this row's to
// hand back.
struct RowBytes {
    size_t cap = 0;
    bool whole = false;
};

template <class Ptr>
RowBytes vacated_row(Ptr gu, Ptr dn, size_t gs, size_t ds) {
    RowBytes r;
    r.whole = gu && dn && dn == gu + gs;
    r.cap = r.whole ? gs + ds : gs;
    return r;
}

// The hand-over of a committed trade. The row that carried the victim down does not go back to the free list: it is
// the victim's home in RAM now, so its entry stays borrowed for as long as the victim lives there. The row the
// newcomer came out of is the one that becomes spare, and cap is what those bytes really are - the two slices of
// the expert the newcomer left behind, the size the loader gave them and never more. arm()'s rows are sized for the
// largest layer on the card while a smaller layer may be the one that commits, and a spare that claims more bytes
// than it holds lets a later pick copy past the end of it.
//
// The spare joins the ledger through whoever already names it rather than under a new name: when an entry already
// has these bytes it is released where it stands (and cut to cap if it claimed more), and only bytes the ledger
// has never seen - a page-locked block the loader made - get a fresh entry. That is what keeps one address named
// exactly once, so a commit neither grows the pool by one entry each time nor lends a row two experts still hold.
// False means the hand-over could not be described at all; the caller stops the policy for the run rather than
// guess at it, because a row nobody can name is a row nobody may lend again.
// `lease_holds_scratch` says the bytes being handed back belong to the bank lease rather than to this ledger: the
// newcomer lived in RAM the demote borrowed for exactly that row, and the lease gives it back on its own when the
// row comes home. Naming those bytes here would add a ledger row for memory that is about to be released, and the
// next demote reuses the same address - which is how a committed trade ends up unable to name what it handed back.
// Nothing is released and nothing is added: the staged row stays the victim's home, which is all a commit asks of
// the hand-over. A parked newcomer is normally filtered out of select() before it gets here; this is the second
// door, and it is the one that keeps an older bitmap (or a row parked between select and commit) from being fatal.
template <class G, class Ptr>
bool hand_back_land(G& g, int t, int i, Ptr raw, Ptr cdev, size_t cap, int cls, bool lease_holds_scratch = false) {
    if (t < 0 || (size_t) t >= g.land.size() || i < 0 || (size_t) i >= g.land[(size_t) t].size()) return false;
    if (!raw || !cdev || cap == 0) return false;
    const int own = land_owner(g, t, (const void*) raw);
    if (own == i) return false;                                    // the staged row, standing in for itself
    const size_t keep = land_keep(g, t);
    if (own >= 0) {
        if (!g.land_used[(size_t) t][(size_t) own]) return false;   // spare already: a second hand-over of one row
        trim_land(g, t, own, cap, cls, keep);
        auto& e = g.land[(size_t) t][(size_t) own];
        e.cdev = cdev;                       // the card's own name for these bytes, the way this commit read it
        g.land_used[(size_t) t][(size_t) own] = 0;
        g.free_land[(size_t) t].push_back(own);
        return true;
    }
    if (lease_holds_scratch) return true;    // somebody else owns these bytes: nothing to lend, nothing to name
    auto spare = g.land[(size_t) t][(size_t) i];                   // an entry of this card's shape, a new address
    spare.raw = raw;
    spare.cdev = cdev;
    spare.cap = cap;
    spare.cls = cls;
    g.land[(size_t) t].push_back(spare);
    g.land_used[(size_t) t].push_back(0);
    g.free_land[(size_t) t].push_back((int) g.land[(size_t) t].size() - 1);
    return true;
}

// Where a staged trade went. One entry per newcomer, so a commit finds its frame and its rows again by the number
// the core keeps, and K stays small enough that a linear walk beats a map. The first match is only safe because
// settle_pend() removes an entry as soon as it has been answered: leave a committed pair on the list and the next
// boundary finds this same newcomer again and hands back what has already been given away.
template <class G>
size_t find_pend(const G& g, int ni) {
    for (size_t j = 0; j < g.pend.size(); ++j)
        if (g.pend[j].ni == ni) return j;
    return g.pend.size();
}

// Settle the crossing list: every row that was answered, refused or lost is no longer waiting, and the survivors
// keep their order. This is what makes find_pend()'s first match mean "the one trade still waiting for ni".
template <class G>
void settle_pend(G& g, const std::vector<unsigned char>& drop) {
    if (drop.empty()) return;
    std::vector<typename std::remove_reference<decltype(g.pend[0])>::type> kept;
    kept.reserve(g.pend.size());
    for (size_t j = 0; j < g.pend.size(); ++j)
        if (!drop[j]) kept.push_back(g.pend[j]);
    g.pend.swap(kept);
}

// A prefill is about to read the arena on its own terms, so the crossing list goes with it: clear_pending() has
// already let the core's whole queue go and hands those pairs back here. One walk decides each entry on its own -
// the pairs the core released are handed back exactly once, the rest are kept - and the list is kept by swapping
// in the survivors, exactly as settle_pend() does. Walking it by find_pend()'s first match instead, and never
// swapping, left a released pair behind: its frame and rows were already back on the free lists, so the next
// boundary that reached it - or the next trade to take that same frame, now marked borrowed again - handed a live
// trade's frame back a second time, and two trades ran over one stage frame. This lives here so the host-only
// check drives the same walk the cards run.
template <class P, class Release>
void drop_let_go(std::vector<P>& pend, const std::vector<Pair>& freed, Release release) {
    std::vector<P> kept;
    kept.reserve(pend.size());
    for (size_t j = 0; j < pend.size(); ++j) {
        bool let_go = false;
        for (const Pair& p : freed)
            if (p.ni == pend[j].ni) {
                let_go = true;
                break;
            }
        if (let_go) release(pend[j]);
        else kept.push_back(pend[j]);
    }
    pend.swap(kept);
}

// How one expert of a layer is laid out across the cards and inside the arena row that replaces it: each card's
// slice packed in card order, with no padding between slices. need is the arena row's payload and pre[t] is where
// card t's slice starts in it. The copy and the fold that checks it both use [pre[t], pre[t] + gs[t] + ds[t]), so
// the two rules cannot drift apart - if they ever did, the bytes that reached an arena row would not be the bytes
// that were sent. A zero stride means the layer was never fitted, and trades in neither direction.
template <class L>
bool lay_row(L& ly, int ncard) {
    size_t acc = 0;
    for (int t = 0; t < ncard; ++t) {
        ly.pre[(size_t) t] = acc;
        const size_t gs = ly.gs[(size_t) t], ds = ly.ds[(size_t) t];
        if (gs == 0 || ds == 0) return false;
        acc += gs + ds;
    }
    ly.need = acc;
    ly.ok = acc > 0;
    return ly.ok;
}

}  // namespace q2
}  // namespace l2
}  // namespace fnx
