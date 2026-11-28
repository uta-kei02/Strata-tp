// M3-2's decode ruler, second half: FNX_DEC_PROF=1 takes one verify window apart into the stretches its GPU really
// spends the round in, on both cards at once.
//
// Why a ruler inside the engine rather than an external profiler: a whole round is a captured CUDA Graph, and the
// number worth chasing is not which kernel is slowest but where the milliseconds the bytes alone do not explain have
// gone - the wait for the host worker (L3), the wait for the expert tier (L2), the two ring sums per layer, the wave
// rounding of the MoE launches, the host-side embedding read. Only the engine knows where those boundaries are.
//
// How the clock is taken without breaking the graph: every mark is one extra kernel launched on the very stream the
// window is captured on, and a kernel that reads %globaltimer is an ordinary capture node. On replay it runs where it
// was captured, so the stamps land between the same kernels every round; nothing about the graph's shape the engine
// depends on changes, and no field is added to the boxes the cards and the workers already share.
//
// Off (the default, and any value but exactly "1"): Engine's constructor allocates nothing, base() hands out a null
// buffer, every mark call launches nothing, and the merge kernel takes the path it took before this file existed. The
// one thing a build with this file in it costs an off run is the null check at each call site.
//
// What it costs when it is on: six stamp kernels per layer per card plus two for the head (the merge kernel's four
// come free, they are reads inside a kernel that runs anyway). That is ~290 trivial nodes per card per window - a
// probe's overhead, and it shows up in the gap column and in the window's own wall time, so it is never mistaken for
// the cost of the round.
//
// Two honest limits:
//   - Stamps are compared within one card only. %globaltimer is not guaranteed to agree between two cards, so the
//     card-to-card skew printed here comes from the per-card events the engine already reads, never from stamps.
//   - Only the window path (verify) stamps; a batched step's graphs never write the buffer, and collect() reads it
//     right after that window's own streams have synchronized, so what it prints is the window that just ran.
//
// One report is four lines, every FNX_DEC_PROF_EVERY windows (200 by default), read-and-cleared as it is printed:
//
//   fnx: decprof: <n> windows over <s>: wall = embed + launch, gpu, each card and the skew, the draft's share
//   fnx: decprof: card 0 ms per window: the eleven stretches, and how much of the card's own time they explain
//   fnx: decprof: card 1 ...
//   fnx: decprof: by window size: what a window of T rows costs, so a T=4 round is not averaged into a T=6 one
#ifndef SPLIT_DEC_PROF_HPP
#define SPLIT_DEC_PROF_HPP

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <cuda_runtime.h>

#include "kernels.hpp"

namespace fnx {
namespace dp {

// One layer's stamps, in the order the stream meets them:
//   0 the attention half begins, 1 its ring sum begins, 2 the FFN half begins, 3 moe_gate_up begins, 4 moe_down
//   begins, 5..8 the merge kernel's own four (it enters, the host worker answered, the tier answered, the add is
//   done), 9 the FFN half ends. The head keeps the two slots after the last layer's ten.
constexpr int STRIDE = 10;
constexpr int SLOTS = NL * STRIDE + 2;
constexpr int S_ATT = 0, S_RING = 1, S_FFN = 2, S_GU = 3, S_DN = 4, S_MERGE = 5, S_END = 9;
constexpr int HEAD0 = NL * STRIDE, HEAD1 = NL * STRIDE + 1;

// The eleven stretches those stamps bound. Everything between one layer's end and the next layer's beginning is the
// gap: what the replay costs beyond the work itself.
enum { SEG_ATT = 0, SEG_RING, SEG_ROUTER, SEG_GU, SEG_DN, SEG_L3, SEG_L2, SEG_ADD, SEG_RINGF, SEG_GAP, SEG_HEAD, NSEG };

inline const char* seg_name(int s) {
    static const char* const n[NSEG] = {"attn_gdn", "ring_attn", "router_shexp", "moe_gu", "moe_dn", "wait_l3",
                                        "wait_l2", "merge_add", "ring_ffn", "gap", "head"};
    return s >= 0 && s < NSEG ? n[s] : "?";
}

inline bool on() {
    static const bool v = []() {
        const char* e = std::getenv("FNX_DEC_PROF");
        return e != nullptr && std::strcmp(e, "1") == 0;
    }();
    return v;
}

inline long long every() {
    static const long long v = []() {
        const char* e = std::getenv("FNX_DEC_PROF_EVERY");
        const long long n = e != nullptr ? std::strtoll(e, nullptr, 10) : 0;
        return n > 0 ? n : 200;
    }();
    return v;
}

// One device buffer per card, allocated before any graph is captured (a cudaMalloc inside a capture would fail).
struct Slots {
    unsigned long long* p[NCARD] = {};
    int dev[NCARD] = {};
};

inline Slots& slots() {
    static Slots s;
    return s;
}

inline void alloc(int card, int device) {
    if (!on() || card < 0 || card >= NCARD) return;
    Slots& s = slots();
    if (s.p[card] != nullptr) return;
    s.dev[card] = device;
    int prev = -1;
    if (cudaGetDevice(&prev) != cudaSuccess) return;
    if (cudaSetDevice(device) != cudaSuccess) return;
    unsigned long long* p = nullptr;
    if (cudaMalloc(&p, sizeof(unsigned long long) * SLOTS) == cudaSuccess && p != nullptr
        && cudaMemset(p, 0, sizeof(unsigned long long) * SLOTS) == cudaSuccess) {
        s.p[card] = p;
        bool first = true;
        for (int c = 0; c < card; ++c)
            if (s.p[c] != nullptr) first = false;
        if (first)
            std::fprintf(stderr,
                         "fnx: decprof: armed: %d stamps a card a window (%d a layer, %d bytes), one report every %lld windows%c",
                         SLOTS, STRIDE, (int) (sizeof(unsigned long long) * SLOTS), every(), 10);
    } else {
        if (p != nullptr) cudaFree(p);
        std::fprintf(stderr, "fnx: decprof: off: card %d could not keep %d stamps; the round runs unmeasured%c", card, SLOTS, 10);
    }
    cudaSetDevice(prev);
}

// The layer's stamps (layer NL is the head), or null when the ruler is off or this card kept no buffer.
inline unsigned long long* base(int card, int layer) {
    if (!on()) return nullptr;
    const Slots& s = slots();
    if (card < 0 || card >= NCARD || s.p[card] == nullptr || layer < 0 || layer > NL) return nullptr;
    return s.p[card] + (size_t) layer * STRIDE;
}

inline void mark(int card, int layer, int slot, void* st) {
    if (unsigned long long* p = base(card, layer)) dp_stamp(p + slot, 1, st);
}

namespace detail {

struct Counters {
    std::atomic<long long> n{0};              // windows folded into the sample being built
    std::atomic<long long> origin{0};         // the clock of its first window
    std::atomic<long long> wall_ns{0};
    std::atomic<long long> embed_ns{0};       // the host embedding: where a major fault lands
    std::atomic<long long> gpu_ns{0};         // the slower card, from the engine's own events
    std::atomic<long long> launch_ns{0};      // the host time of the graph launches
    std::atomic<long long> card_ns[NCARD];    // each card's own time, so the skew is visible
    std::atomic<long long> draft_ns{0};       // the drafter's wall time, printed as a share of the round
    std::atomic<long long> draft_gpu_ns{0};
    std::atomic<long long> seg_ns[NSEG][NCARD];
    std::atomic<long long> bad{0};            // windows with a stamp that ran backwards or absurdly far: skipped
    std::atomic<long long> tn[MAXT + 1];      // windows per T, and what a window of that T cost
    std::atomic<long long> tgpu_ns[MAXT + 1];
};

inline Counters& ctr() {
    static Counters c;
    return c;
}

inline long long clock_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline void add(std::atomic<long long>& a, long long v) { a.fetch_add(v, std::memory_order_relaxed); }
inline long long take(std::atomic<long long>& a) { return a.exchange(0, std::memory_order_relaxed); }
inline double to_ms(long long ns) { return (double) ns / 1e6; }
inline double pct(double part, double whole) { return whole > 0.0 ? part * 100.0 / whole : 0.0; }

inline std::string fmt(const char* what, double v) {
    char t[32];
    std::snprintf(t, sizeof t, what, v);
    return std::string(t);
}

// One stamp window: never negative (the timer does not run back on a card, so a negative window means the buffer was
// read half-written) and never over a second (it does not run that far either; a wild value means a layer that never
// stamped at all).
inline bool ok_span(long long ns) { return ns >= 0 && ns <= 1000000000LL; }

}  // namespace detail

// Pull one card's stamps and fold the eleven stretches into the sample. Called by the thread that ran the window,
// after every card's stream has synchronized, so the buffer holds exactly that window's numbers.
inline void collect() {
    if (!on()) return;
    Slots& s = slots();
    static unsigned long long h[SLOTS];
    int prev = -1;
    if (cudaGetDevice(&prev) != cudaSuccess) return;
    for (int c = 0; c < NCARD; ++c) {
        if (s.p[c] == nullptr) continue;
        if (cudaSetDevice(s.dev[c]) != cudaSuccess) continue;
        if (cudaMemcpy(h, s.p[c], sizeof h, cudaMemcpyDeviceToHost) != cudaSuccess) continue;
        detail::Counters& k = detail::ctr();
        bool dirty = false;
        auto fold = [&](int seg, long long ns) {
            if (!detail::ok_span(ns)) {
                dirty = true;
                return;
            }
            detail::add(k.seg_ns[seg][c], ns);
        };
        for (int l = 0; l < NL; ++l) {
            const unsigned long long* m = h + (size_t) l * STRIDE;
            fold(SEG_ATT, (long long) (m[S_RING] - m[S_ATT]));
            fold(SEG_RING, (long long) (m[S_FFN] - m[S_RING]));
            fold(SEG_ROUTER, (long long) (m[S_GU] - m[S_FFN]));
            fold(SEG_GU, (long long) (m[S_DN] - m[S_GU]));
            fold(SEG_DN, (long long) (m[S_MERGE] - m[S_DN]));
            fold(SEG_L3, (long long) (m[S_MERGE + 1] - m[S_MERGE]));
            fold(SEG_L2, (long long) (m[S_MERGE + 2] - m[S_MERGE + 1]));
            fold(SEG_ADD, (long long) (m[S_MERGE + 3] - m[S_MERGE + 2]));
            fold(SEG_RINGF, (long long) (m[S_END] - m[S_MERGE + 3]));
            const unsigned long long next = (l + 1 < NL) ? h[(size_t) (l + 1) * STRIDE + S_ATT] : h[HEAD0];
            fold(SEG_GAP, (long long) (next - m[S_END]));
        }
        fold(SEG_HEAD, (long long) (h[HEAD1] - h[HEAD0]));
        if (dirty) detail::add(k.bad, 1);
    }
    cudaSetDevice(prev);
}

// The window the engine just ran, as the host measured it. Every field is a value the engine already keeps.
struct Sample {
    int T = 1;
    double wall_ms = 0.0;
    double embed_ms = 0.0;
    double gpu_ms = 0.0;
    double launch_ms = 0.0;
    double card_ms[NCARD] = {};
    double draft_ms = 0.0;
    double draft_gpu_ms = 0.0;
};

inline void report_maybe() {
    using namespace detail;
    if (!on()) return;
    Counters& k = ctr();
    if (k.n.load(std::memory_order_relaxed) < every()) return;
    const long long n = take(k.n), origin = take(k.origin), bad = take(k.bad);
    const long long dn = n > 0 ? n : 1;
    const long long wall = take(k.wall_ns), embed = take(k.embed_ns), gpu = take(k.gpu_ns), launch = take(k.launch_ns);
    const long long draft = take(k.draft_ns), draft_gpu = take(k.draft_gpu_ns);
    long long card_c[NCARD], seg[NSEG][NCARD], tn[MAXT + 1], tgpu[MAXT + 1];
    for (int c = 0; c < NCARD; ++c) {
        card_c[c] = take(k.card_ns[c]);
        for (int s = 0; s < NSEG; ++s) seg[s][c] = take(k.seg_ns[s][c]);
    }
    long long rows = 0;
    for (int t = 0; t <= MAXT; ++t) {
        tn[t] = take(k.tn[t]);
        tgpu[t] = take(k.tgpu_ns[t]);
        rows += tn[t] * t;
    }
    const long long skew = card_c[0] >= card_c[1] ? card_c[0] - card_c[1] : card_c[1] - card_c[0];
    std::fprintf(stderr,
                 "fnx: decprof: %lld windows over %.3f s (T avg %s, %lld rows): wall %s ms = embed %s + launch %s, gpu %s; "
                 "card 0 %s vs card 1 %s (skew %s, %s%% of the pair); draft %s = %s%% of the round (its gpu %s); unreadable windows %lld%c",
                 n, (double) (clock_ns() - origin) / 1e9, fmt("%.2f", (double) rows / (double) dn).c_str(), rows,
                 fmt("%.2f", to_ms(wall) / dn).c_str(), fmt("%.2f", to_ms(embed) / dn).c_str(),
                 fmt("%.2f", to_ms(launch) / dn).c_str(), fmt("%.2f", to_ms(gpu) / dn).c_str(),
                 fmt("%.2f", to_ms(card_c[0]) / dn).c_str(), fmt("%.2f", to_ms(card_c[1]) / dn).c_str(),
                 fmt("%.2f", to_ms(skew) / dn).c_str(), fmt("%.1f", pct((double) skew, (double) (card_c[0] + card_c[1]))).c_str(),
                 fmt("%.2f", to_ms(draft) / dn).c_str(), fmt("%.1f", pct((double) draft, (double) wall)).c_str(),
                 fmt("%.2f", to_ms(draft_gpu) / dn).c_str(), bad, 10);
    for (int c = 0; c < NCARD; ++c) {
        char buf[640];
        int off = std::snprintf(buf, sizeof buf, "fnx: decprof: card %d ms per window:", c);
        long long all = 0;
        for (int s = 0; s < NSEG && off > 0 && off < (int) sizeof buf - 40; ++s) {
            all += seg[s][c];
            off += std::snprintf(buf + off, sizeof buf - off, " %s=%s", seg_name(s), fmt("%.2f", to_ms(seg[s][c]) / dn).c_str());
        }
        std::snprintf(buf + (off > 0 ? off : 0), sizeof buf - (off > 0 ? off : 0), " | accounted %s%% of the card's %s ms",
                      fmt("%.1f", pct((double) all, (double) card_c[c])).c_str(), fmt("%.1f", to_ms(card_c[c]) / dn).c_str());
        std::fprintf(stderr, "%s%c", buf, 10);
    }
    char buf[512];
    int off = std::snprintf(buf, sizeof buf, "fnx: decprof: by window size (T: windows @ gpu ms):");
    for (int t = 1; t <= MAXT && off > 0 && off < (int) sizeof buf - 32; ++t)
        if (tn[t] != 0)
            off += std::snprintf(buf + off, sizeof buf - off, " T%d: %lld @ %s", t, tn[t], fmt("%.1f", to_ms(tgpu[t]) / (double) tn[t]).c_str());
    std::fprintf(stderr, "%s%c", buf, 10);
}

inline void sample(const Sample& s) {
    using namespace detail;
    if (!on()) return;
    Counters& k = ctr();
    if (k.n.fetch_add(1, std::memory_order_relaxed) == 0) k.origin.store(clock_ns(), std::memory_order_relaxed);
    add(k.wall_ns, (long long) (s.wall_ms * 1e6));
    add(k.embed_ns, (long long) (s.embed_ms * 1e6));
    add(k.gpu_ns, (long long) (s.gpu_ms * 1e6));
    add(k.launch_ns, (long long) (s.launch_ms * 1e6));
    add(k.draft_ns, (long long) (s.draft_ms * 1e6));
    add(k.draft_gpu_ns, (long long) (s.draft_gpu_ms * 1e6));
    for (int c = 0; c < NCARD; ++c) add(k.card_ns[c], (long long) (s.card_ms[c] * 1e6));
    const int t = s.T >= 1 && s.T <= MAXT ? s.T : 1;
    add(k.tn[t], 1);
    add(k.tgpu_ns[t], (long long) (s.gpu_ms * 1e6));
    report_maybe();
}

}  // namespace dp
}  // namespace fnx

#endif  // SPLIT_DEC_PROF_HPP
