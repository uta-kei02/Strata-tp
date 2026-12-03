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
// buffer, every mark call launches nothing, and no kernel reads the clock. The merge kernel shares its rows over the
// grid whether or not the ruler is on, which changes the bytes that land not at all; the one thing a build with this
// file in it costs an off run is the null check at each call site.
//
// What it costs when it is on: ten stamp kernels per layer per card (sixteen stamps a layer, since the merge
// kernel's three and the router's three come free as reads inside kernels that run anyway) plus two for the head.
// That is ~482 trivial nodes per card per window - a probe's overhead, and it shows up in the gap column and in the
// window's own wall time, so it is never mistaken for the cost of the round. The two counters the L1 cache copy
// kernel fills cost one thread of one block of a kernel that runs anyway, and a null pointer test in it while the
// ruler is off. The window's deferred copies cost four more stamps and two more counters, all of them beside the
// head (TAIL0..TAIL5, FNX_CACHE_TAIL), which is four trivial nodes for the whole window rather than per layer.
//
// Two honest limits:
//   - Stamps are compared within one card only. %globaltimer is not guaranteed to agree between two cards, so the
//     card-to-card skew printed here comes from the per-card events the engine already reads, never from stamps.
//   - Only the window path (verify) stamps; a batched step's graphs never write the buffer, and collect() reads it
//     right after that window's own streams have synchronized, so what it prints is the window that just ran.
//
// One report is ten lines, every FNX_DEC_PROF_EVERY windows (200 by default), read-and-cleared as it is printed:
//
//   fnx: decprof: <n> windows over <s>: wall = embed + launch, gpu, each card and the skew, the draft's share
//   fnx: decprof: card 0 ms per window: the twelve stretches, and how much of the card's own time they explain
//   fnx: decprof: card 1 ...
//   fnx: decprof: card 0 ffn_sub ms per window: the router_shexp stretch split into its four, and what the L1 cache
//     copied into its slots in line (its own last layer) while that window was running
//   fnx: decprof: card 0 cache tail ms per window: the listings the same cache deferred to one grid beside the head,
//     what that grid moved, and what its join still leaves waiting on this card's stream (FNX_CACHE_TAIL)
//   fnx: decprof: card 0 router_sub ms per window: what the copy engine moved (FNX_BOX_DMA, off by default after
//     measurement, so the column reads zero), then the router's one serial block split three ways and the write into
//     host memory with its fence behind it - the five summing to that row's router column
//   fnx: decprof: card 0 pinned_split ms per window: that last column cut open from inside the block - the writes
//     to the mapped box, the one system fence that publishes them, and the block retiring behind it
//   fnx: decprof: by window size: what a window of T rows costs, so a T=4 round is not averaged into a T=6 one
//   fnx: decprof: swap epoch report - how often the first team may move (FNX_SWAP_EPOCH), the L1 rate that chose
//     that length, and how often a window actually moved; one line per report, for both cards together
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
#include "swap_epoch.hpp"  // the section controller's own state, so its line lands in this report and nowhere else

namespace fnx {
namespace dp {

// One layer's stamps, in the order the stream meets them:
//   0 the attention half begins, 1 its ring sum begins, 2 the FFN half begins, 3 moe_gate_up begins, 4 moe_down
//   begins, 5..8 the merge kernel's own four (it enters, the host worker answered, the tier answered, the add is
//   done; the fourth is read in the stream right behind the grid, because the add runs over a grid and no one block's
//   finish is the card's), 9 the FFN half ends, and 10..12 the three marks that take the router_shexp stretch apart
//   (the hc read done, the router done, the last thing before the L1 cache copy starts). 13 and 14 are not times at
//   all: they are the two counters the cache copy kernel adds its listings into. 15..17 are read inside the router's
//   own launch and take its one serial block apart: 18 is stamped in the stream right behind the copy engine's move
//   of this layer's activation rows into the pinned box, 15 after the logits (and the fused shared expert's gate
//   part) are done, 16 after the job list, 17 after the cache plan; what is left up to mark 11 is the write into
//   host memory and its fence, and 19 / 20 cut that last stretch open from inside (in front of the system fence,
//   and right behind the two counters that wake the workers). 21..24 open the attention half the same way: 21 as its
//   hyper-connection read ends, then on a layer whose mixer is the gated recurrence 22 behind the two projections that
//   go out in one launch and 23 behind the recurrence, while on a layer whose mixer is the window's attention 22 lands
//   behind the selection, 37 behind the three projections and 23 behind the window's append, and 24 behind the
//   attention. Which road a layer took is told by whether 22 landed at all, so neither a model nor a layer count is
//   named anywhere. The head keeps the two slots after the last layer's stride, and the window's deferred L1 cache
//   copies the six after those.
//   Slots 25..32 belong to the gate|up launch and 33..36 to the down: what they read, and how much of their own grid
//   that reading filled. Those two are the biggest device columns left, and only their own launches can say whether
//   the rows they walk are the rows a window picked or the shape of their grid forcing them to walk more than that.
//   Each of the two keeps a slot that only its own launch can set, so a layer that really had nothing to read still
//   counts as measured instead of being thrown away as unreadable.
//   37 belongs to the attention road alone and cuts its projections open from the append that follows them: the two
//   are different work (three matrices streamed, then a per-row normalize and the window's K/V write), and only the
//   stream itself can say which of them holds the milliseconds. A layer that never wrote it keeps the one column.
constexpr int STRIDE = 38;   // the slots a layer times or counts; 37 is the last of them
constexpr int SLOTS = NL * STRIDE + 8;
constexpr int S_ATT = 0, S_RING = 1, S_FFN = 2, S_GU = 3, S_DN = 4, S_MERGE = 5, S_END = 9;
constexpr int S_SUB_HC = 10, S_SUB_ROUTER = 11, S_SUB_TAIL = 12;
constexpr int S_COPY = 13, S_COPY_BYTES = 14;
constexpr int S_R_DMA = 18, S_R_GEMV = 15, S_R_TOPK = 16, S_R_PLAN = 17;
constexpr int S_R_FENCE = 19, S_R_SEQ = 20;   // inside the last block, around the one system fence and its counters
constexpr int S_A_HC = 21, S_A_QSA = 22, S_A_QKV = 23, S_A_CORE = 24;   // the attention half, in stream order
// The two MoE launches' own counters, written by a one-block read of the job count inside the launch stream (moe.cuh).
// The gate|up writes the expert rows it really read, how many job rows it took against how many its grid offers (two
// halves of one slot, since they only mean anything as a ratio), the blocks that retired with no job row at all, and
// the weight bytes that reading moved; on a fused layer the shared expert's rows and bytes are counted apart, because
// they are read for every window instead of per pick. The seventh is the window's token count, which is what sorts the
// two columns by size; the eighth is a mark no one else can set, and it is the only thing that decides whether these
// slots mean anything. A layer whose window picked no expert at all reads zero rows honestly, so testing the counts
// for liveness threw those layers away and printed a few unreadable every run; testing the mark keeps them, and only
// a launch that never got a counter - or never ran at all - reads unreadable now. The down writes the first three of
// the same story plus its own mark: its reading is its input's rows, not weights streamed row by row.
constexpr int S_M_GU_ROWS = 25, S_M_GU_JOBS = 26, S_M_GU_IDLE = 27, S_M_GU_BYTES = 28, S_M_GU_SD_ROWS = 29,
              S_M_GU_SD_BYTES = 30, S_M_T = 31, S_M_GU_MARK = 32;
constexpr int S_M_DN_ROWS = 33, S_M_DN_JOBS = 34, S_M_DN_IDLE = 35, S_M_DN_MARK = 36;
constexpr int S_A_PREP = 37;   // between the three projections and the window's append, attention layers only
constexpr int HEAD0 = NL * STRIDE, HEAD1 = NL * STRIDE + 1;
// The deferred copies' six: the copies begun, the copies done, the window's stream reaching their join, that join
// letting go, and the two counters the one copy grid adds. Only the last layer of a window still copies in line, so
// a layer's own S_COPY / S_COPY_BYTES now count that layer alone and the rest are counted here.
constexpr int TAIL0 = NL * STRIDE + 2;

// Every slot one layer writes belongs to that layer's stride, or two layers would share a stamp and neither number
// would mean anything. The head's two slots sit outside the layers entirely (HEAD0 / HEAD1), and the deferred
// copies' six sit past those. The compile checks all three ranges, so a wider window or a deeper split can only
// break loudly, never by two stretches quietly reading each other's clock.
static_assert(S_END < STRIDE && S_SUB_HC < STRIDE && S_SUB_TAIL < STRIDE && S_COPY + 1 < STRIDE && S_R_DMA < STRIDE
              && S_R_GEMV < STRIDE && S_R_PLAN < STRIDE && S_R_FENCE < STRIDE && S_R_SEQ < STRIDE
              && S_A_HC < STRIDE && S_A_QSA < STRIDE && S_A_QKV < STRIDE && S_A_CORE < STRIDE
              && S_A_PREP < STRIDE
              && S_M_GU_ROWS < STRIDE && S_M_GU_JOBS < STRIDE && S_M_GU_IDLE < STRIDE && S_M_GU_BYTES < STRIDE
              && S_M_GU_SD_ROWS < STRIDE && S_M_GU_SD_BYTES < STRIDE && S_M_T < STRIDE && S_M_DN_ROWS < STRIDE
              && S_M_DN_JOBS < STRIDE && S_M_DN_IDLE < STRIDE && S_M_GU_MARK < STRIDE && S_M_DN_MARK < STRIDE,
              "every slot a layer stamps or counts must fit inside one layer's stride");
static_assert(HEAD1 < SLOTS && TAIL0 + 5 < SLOTS, "the head's two stamps and the tail's six must fit past the last layer");

// The twelve stretches those stamps bound. Everything between one layer's end and the next layer's beginning is the
// gap: what the replay costs beyond the work itself. tail_wait is not the deferred copies themselves - those run
// beside the head and never hold up the round - but what their join still leaves waiting on this card's stream.
enum {
    SEG_ATT = 0, SEG_RING, SEG_ROUTER, SEG_GU, SEG_DN, SEG_L3, SEG_L2, SEG_ADD, SEG_RINGF, SEG_GAP, SEG_HEAD, SEG_TAIL,
    NSEG
};

inline const char* seg_name(int s) {
    static const char* const n[NSEG] = {"attn_gdn", "ring_attn", "router_shexp", "moe_gu", "moe_dn", "wait_l3",
                                        "wait_l2", "merge_add", "ring_ffn", "gap", "head", "tail_wait"};
    return s >= 0 && s < NSEG ? n[s] : "?";
}

// The four stretches router_shexp is made of, and they sum to it exactly. hc_ffn is the hyper-connection read (on a
// layer whose shared expert is not fused into the router's and the routed gate|up's own launches, the launch of that
// expert's gate|up on the second stream falls in here too, though the work itself runs beside this stream). router is
// the routing: on a fused layer the shared expert's swiglu and down ride inside moe_gate_up's launch, so their bytes
// are charged to moe_gu and not here. shexp_tail is what is left between the router and the cache - the per-layer
// counting, tracing and prefetch probing, all opt-in, so on a plain run it is a launch gap. cache_copy is the L1
// cache's own copies in from RAM, and it is zero on a layer whose cache is not live.
enum { SUB_HC = 0, SUB_ROUTER, SUB_TAIL, SUB_CACHE, NSUB };

inline const char* sub_name(int s) {
    static const char* const n[NSUB] = {"hc_ffn", "router", "shexp_tail", "cache_copy"};
    return s >= 0 && s < NSUB ? n[s] : "?";
}

// The router's own launch opened up one stage further. Everything after its last block's fence is one block, in
// series, and the three marks inside it (moe.cuh) say which half of that series the milliseconds are in: gemv the
// logits themselves and, on a layer that fuses it, the shared expert's gate part; topk_jobs the top ten, the weights
// and the job list; cache_plan the L1 cache's plan with its victim scan; and pinned_split the split into three lists
// written straight into host memory, with the system fence that makes them visible. FNX_BOX_DMA moves the rows in
// front of the launch by the copy engine instead, and box_dma is that move: the five sum to ffn_sub's router column
// either way, with the rows in whichever of the two columns the run put them. A layer whose cache has no slots takes
// a shorter way out of the kernel and fills the last two marks itself, so the five still sum.
enum { RS_DMA = 0, RS_GEMV, RS_TOPK, RS_PLAN, RS_PIN, NRS };

inline const char* rs_name(int s) {
    static const char* const n[NRS] = {"box_dma", "gemv", "topk_jobs", "cache_plan", "pinned_split"};
    return s >= 0 && s < NRS ? n[s] : "?";
}

// The last of those five, opened one stage further. The measurements moved the activation rows to the copy engine and
// the shared expert out of the router's launch, and this column did not move by a hair - so whatever it is, it is not
// the bytes. pin_write is everything up to the one system fence, pin_fence is that fence together with the two
// counters that wake the worker and the tier, and pin_exit is the block retiring behind them: its own end, plus the
// start of the stream node that marks it. A layer with no picks never reaches the fence, and its whole column is
// charged to pin_write, so the three add up to pinned_split whichever way the run went.
enum { RP_WRITE = 0, RP_FENCE, RP_EXIT, NRP };

inline const char* rp_name(int s) {
    static const char* const n[NRP] = {"pin_write", "pin_fence", "pin_exit"};
    return s >= 0 && s < NRP ? n[s] : "?";
}

// The attention half, opened the same way. The two roads a layer can take are told apart by the stamps alone (a layer
// of the gated recurrence never writes the selection slot, a layer of the window's attention never leaves it empty),
// so a model with other mixes prints other layer counts without a line here changing. hc_attn is the hyper-connection
// read together with whatever feeds it - on the one layer that has it, the prompt-lookup part. gdn_qkvz is the state
// and gate projections, whether they went out in the one fused launch or split over two queues (the split waits on
// the second stream, so its span still covers the wait); gdn_core is the recurrence and its state update, and gdn_out
// the projection that follows it. On an attention layer attn_qsa is the indexer and the selection it makes, attn_qkv
// the three projections alone, attn_prep the window's append of them into the K/V cache, attn_core the attention
// itself including its own ring step, and attn_out the quantize ahead of the output projection. Both roads end at the
// same mark, so the columns of one row add up to that layer's attn_gdn and the two rows together to the whole stretch.
enum { GDN_HC = 0, GDN_QKVZ, GDN_CORE, GDN_OUT, NGDN };

inline const char* gdn_name(int s) {
    static const char* const n[NGDN] = {"hc_attn", "gdn_qkvz", "gdn_core", "gdn_out"};
    return s >= 0 && s < NGDN ? n[s] : "?";
}
enum { ATT_HC = 0, ATT_QSA, ATT_QKV, ATT_PREP, ATT_CORE, ATT_OUT, NATT };

inline const char* attn_name(int s) {
    static const char* const n[NATT] = {"hc_attn", "attn_qsa", "attn_qkv", "attn_prep", "attn_core", "attn_out"};
    return s >= 0 && s < NATT ? n[s] : "?";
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

// The window's deferred L1 cache copies, measured beside the head: the two stamps around the copies themselves, the
// two around the wait their join leaves on the window's own stream, and the two counters the copy grid adds. Null
// when the ruler is off, which is how the tail runs an unmeasured round.
inline unsigned long long* tail(int card) {
    if (!on()) return nullptr;
    const Slots& s = slots();
    if (card < 0 || card >= NCARD || s.p[card] == nullptr) return nullptr;
    return s.p[card] + TAIL0;
}

// The L1 cache copy kernel's two counters for the layer these stamps belong to: the experts it listed, then their
// bytes. A null stamp buffer means a null counter, which is how an off run pays nothing for them.
inline unsigned long long* copy_ctr(unsigned long long* prof) { return prof == nullptr ? nullptr : prof + S_COPY; }

// The two MoE launches' counters, in the same layer's stride: eight slots for the gate|up (its rows, its job rows
// against the grid's, the blocks it retired with nothing to do, the weight bytes it moved, the shared expert's two,
// the window's token count, and its liveness mark) and four for the down. A null stamp buffer hands back a null
// counter, which is how a run with the ruler off calls the two launches with exactly the arguments - and the code -
// it always did.
inline unsigned long long* gu_ctr(unsigned long long* prof) { return prof == nullptr ? nullptr : prof + S_M_GU_ROWS; }
inline unsigned long long* dn_ctr(unsigned long long* prof) { return prof == nullptr ? nullptr : prof + S_M_DN_ROWS; }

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
    std::atomic<long long> sub_ns[NSUB][NCARD];  // router_shexp taken apart: the four that sum to it
    std::atomic<long long> rs_ns[NRS][NCARD];    // the router's launch taken apart: the four that sum to its column
    std::atomic<long long> rp_ns[NRP][NCARD];    // pinned_split taken apart: the three that sum to its column
    std::atomic<long long> gdn_ns[NGDN][NCARD];  // the gated-recurrence layers' four, which sum to their attn_gdn
    std::atomic<long long> at_ns[NATT][NCARD];   // and the window-attention layers' five, the same stretch's other half
    std::atomic<long long> gdn_layers[NCARD];    // how many layers of a window took each road (the stamps say, not a model)
    std::atomic<long long> attn_layers[NCARD];
    std::atomic<long long> copy_n[NCARD];        // experts the L1 cache listed into its slots, per card
    std::atomic<long long> copy_bytes[NCARD];    // and the bytes those listings add up to
    std::atomic<long long> tail_ns[NCARD];       // the deferred copies themselves, run beside the head
    std::atomic<long long> tail_n[NCARD];        // and the experts / bytes that one grid moved out there
    std::atomic<long long> tail_bytes[NCARD];
    std::atomic<long long> moe_gu_rows[NCARD];      // the gate|up launch, counted by itself: rows, job rows against the
    std::atomic<long long> moe_gu_jobs[NCARD];      // grid it offers, blocks that found no job, weight bytes moved
    std::atomic<long long> moe_gu_grid[NCARD];
    std::atomic<long long> moe_gu_idle[NCARD];
    std::atomic<long long> moe_gu_bytes[NCARD];
    std::atomic<long long> moe_sd_rows[NCARD];      // a fused layer's shared expert, read every window rather than per pick
    std::atomic<long long> moe_sd_bytes[NCARD];
    std::atomic<long long> moe_dn_rows[NCARD];      // the same three for the down, whose reading is its input's rows
    std::atomic<long long> moe_dn_jobs[NCARD];
    std::atomic<long long> moe_dn_grid[NCARD];
    std::atomic<long long> moe_dn_idle[NCARD];
    std::atomic<long long> moe_gu_ns[MAXT + 1][NCARD];   // both columns sorted by the token count the launch reported
    std::atomic<long long> moe_dn_ns[MAXT + 1][NCARD];
    std::atomic<long long> moe_gu_bts[MAXT + 1][NCARD];
    std::atomic<long long> moe_tly[MAXT + 1];            // layers counted at each window size: the denominator of both
    std::atomic<long long> bad{0};            // windows with a stamp that ran backwards or absurdly far: skipped
    std::atomic<long long> sub_bad{0};        // same for the four sub marks only: the twelve are still printed
    std::atomic<long long> rs_bad{0};         // same for the router's four only: everything else is still printed
    std::atomic<long long> rp_bad{0};         // same for the three pinned marks only: the rows above stay printed
    std::atomic<long long> as_bad{0};         // same for the attention marks only: every row above stays printed
    std::atomic<long long> mo_bad{0};         // same for the MoE counters only: their row reads short, nothing else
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

// Pull one card's stamps and fold the twelve stretches into the sample. Called by the thread that ran the window,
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
        bool sub_dirty = false;
        auto foldsub = [&](int sub, long long ns) {
            if (!detail::ok_span(ns)) {
                sub_dirty = true;
                return;
            }
            detail::add(k.sub_ns[sub][c], ns);
        };
        bool rs_dirty = false;
        auto foldrs = [&](int which, long long ns) {
            if (!detail::ok_span(ns)) {
                rs_dirty = true;
                return;
            }
            detail::add(k.rs_ns[which][c], ns);
        };
        bool rp_dirty = false;
        auto foldrp = [&](int which, long long ns) {
            if (!detail::ok_span(ns)) {
                rp_dirty = true;
                return;
            }
            detail::add(k.rp_ns[which][c], ns);
        };
        bool as_dirty = false;
        auto foldgdn = [&](int which, long long ns) {
            if (!detail::ok_span(ns)) {
                as_dirty = true;
                return;
            }
            detail::add(k.gdn_ns[which][c], ns);
        };
        auto foldattn = [&](int which, long long ns) {
            if (!detail::ok_span(ns)) {
                as_dirty = true;
                return;
            }
            detail::add(k.at_ns[which][c], ns);
        };
        bool mo_dirty = false;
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
            // the four sub stretches, which add up to the SEG_ROUTER folded just above; a mark that did not land
            // spoils only these four, so it is counted apart from the twelve
            foldsub(SUB_HC, (long long) (m[S_SUB_HC] - m[S_FFN]));
            foldsub(SUB_ROUTER, (long long) (m[S_SUB_ROUTER] - m[S_SUB_HC]));
            foldsub(SUB_TAIL, (long long) (m[S_SUB_TAIL] - m[S_SUB_ROUTER]));
            foldsub(SUB_CACHE, (long long) (m[S_GU] - m[S_SUB_TAIL]));
            // one stage deeper inside the router's launch, and the five sum to SUB_ROUTER just above. The copy
            // engine's mark is not taken at all when the copies are off (the default): a stamp node of its own
            // between two real launches cost 0.18 ms a window, so the column reads zero and the rows stay where
            // they always were - charged to pinned_split, exactly as before the copy engine existed.
            const unsigned long long dma = m[S_R_DMA] ? m[S_R_DMA] : m[S_SUB_HC];
            foldrs(RS_DMA, (long long) (dma - m[S_SUB_HC]));
            foldrs(RS_GEMV, (long long) (m[S_R_GEMV] - dma));
            foldrs(RS_TOPK, (long long) (m[S_R_TOPK] - m[S_R_GEMV]));
            foldrs(RS_PLAN, (long long) (m[S_R_PLAN] - m[S_R_TOPK]));
            foldrs(RS_PIN, (long long) (m[S_SUB_ROUTER] - m[S_R_PLAN]));
            // the last column above, cut into three from inside the block (moe.cuh). A layer with no picks never
            // reaches the fence, and then the whole column is charged to pin_write: the three sum to pinned_split
            // whichever way the run went, so a missing mark cannot make the row lie.
            const bool p3 = m[S_R_FENCE] != 0ULL && m[S_R_SEQ] != 0ULL && m[S_R_SEQ] >= m[S_R_FENCE]
                            && m[S_R_FENCE] >= m[S_R_PLAN];
            foldrp(RP_WRITE, p3 ? (long long) (m[S_R_FENCE] - m[S_R_PLAN]) : (long long) (m[S_SUB_ROUTER] - m[S_R_PLAN]));
            foldrp(RP_FENCE, p3 ? (long long) (m[S_R_SEQ] - m[S_R_FENCE]) : 0LL);
            foldrp(RP_EXIT, p3 ? (long long) (m[S_SUB_ROUTER] - m[S_R_SEQ]) : 0LL);
            // the attention half, opened the same way and sorted by its own stamps: the gated recurrence never writes
            // the selection slot, so a layer that left it empty went the recurrence and the other took the window. A
            // mark that is missing or out of order spoils only these columns - never the twelve above or the four here
            const bool a_ok = m[S_A_HC] != 0ULL && m[S_A_QKV] != 0ULL && m[S_A_CORE] != 0ULL && m[S_A_HC] >= m[S_ATT]
                              && m[S_A_QKV] >= m[S_A_HC] && m[S_A_CORE] >= m[S_A_QKV] && m[S_RING] >= m[S_A_CORE];
            if (!a_ok)
                as_dirty = true;
            else if (m[S_A_QSA] != 0ULL && m[S_A_QSA] >= m[S_A_HC] && m[S_A_QKV] >= m[S_A_QSA]) {
                // the append sits behind the three projections and ahead of mark 23. A layer that never wrote 37 left
                // the projections and the append as one column, exactly as every report before the split printed it -
                // the two columns add up to the same number either way, so a missing stamp cannot make the row lie.
                const bool pp = m[S_A_PREP] != 0ULL && m[S_A_PREP] >= m[S_A_QSA] && m[S_A_QKV] >= m[S_A_PREP];
                detail::add(k.attn_layers[c], 1);
                foldattn(ATT_HC, (long long) (m[S_A_HC] - m[S_ATT]));
                foldattn(ATT_QSA, (long long) (m[S_A_QSA] - m[S_A_HC]));
                foldattn(ATT_QKV, (long long) ((pp ? m[S_A_PREP] : m[S_A_QKV]) - m[S_A_QSA]));
                foldattn(ATT_PREP, pp ? (long long) (m[S_A_QKV] - m[S_A_PREP]) : 0LL);
                foldattn(ATT_CORE, (long long) (m[S_A_CORE] - m[S_A_QKV]));
                foldattn(ATT_OUT, (long long) (m[S_RING] - m[S_A_CORE]));
            } else {
                detail::add(k.gdn_layers[c], 1);
                foldgdn(GDN_HC, (long long) (m[S_A_HC] - m[S_ATT]));
                foldgdn(GDN_QKVZ, (long long) (m[S_A_QKV] - m[S_A_HC]));
                foldgdn(GDN_CORE, (long long) (m[S_A_CORE] - m[S_A_QKV]));
                foldgdn(GDN_OUT, (long long) (m[S_RING] - m[S_A_CORE]));
            }
            // the cache copy kernel counted these into the layer's two slots; they are counts and bytes, not times
            detail::add(k.copy_n[c], (long long) m[S_COPY]);
            detail::add(k.copy_bytes[c], (long long) m[S_COPY_BYTES]);
            // and the two MoE launches counted themselves into the same stride (moe.cuh). Only a launch that was handed
            // a counter writes these slots, so a run with the ruler off leaves them zero and this whole block reads as
            // nothing happened. Liveness is the two marks only: a window that picked no expert really did read zero rows,
            // so the counts themselves cannot tell a measured zero from a launch that never wrote anything, and testing
            // them threw honest layers away. A mark is written by exactly one thing - the launch's own probe block - so
            // a missing mark means the launch never reported, and that alone is what unreadable counts.
            if (m[S_M_GU_MARK] != 1ULL || m[S_M_DN_MARK] != 1ULL)
                mo_dirty = true;
            else {
                detail::add(k.moe_gu_rows[c], (long long) m[S_M_GU_ROWS]);
                detail::add(k.moe_gu_jobs[c], (long long) (m[S_M_GU_JOBS] & 0xffffffffULL));
                detail::add(k.moe_gu_grid[c], (long long) ((m[S_M_GU_JOBS] >> 32) & 0xffffffffULL));
                detail::add(k.moe_gu_idle[c], (long long) m[S_M_GU_IDLE]);
                detail::add(k.moe_gu_bytes[c], (long long) m[S_M_GU_BYTES]);
                detail::add(k.moe_sd_rows[c], (long long) m[S_M_GU_SD_ROWS]);
                detail::add(k.moe_sd_bytes[c], (long long) m[S_M_GU_SD_BYTES]);
                detail::add(k.moe_dn_rows[c], (long long) m[S_M_DN_ROWS]);
                detail::add(k.moe_dn_jobs[c], (long long) (m[S_M_DN_JOBS] & 0xffffffffULL));
                detail::add(k.moe_dn_grid[c], (long long) ((m[S_M_DN_JOBS] >> 32) & 0xffffffffULL));
                detail::add(k.moe_dn_idle[c], (long long) m[S_M_DN_IDLE]);
                // the two columns sorted by the window size the launch itself reported. The spans are the same two the
                // twelve fold above, so a layer whose clock ran backwards is left out of both - the row here simply
                // covers fewer layers, and its own layer count is printed to say so.
                const long long gu_ns = (long long) (m[S_DN] - m[S_GU]), dn_ns = (long long) (m[S_MERGE] - m[S_DN]);
                if (detail::ok_span(gu_ns) && detail::ok_span(dn_ns)) {
                    const int tb = m[S_M_T] >= 1ULL && m[S_M_T] <= (unsigned long long) MAXT ? (int) m[S_M_T] : 0;
                    detail::add(k.moe_gu_ns[tb][c], gu_ns);
                    detail::add(k.moe_dn_ns[tb][c], dn_ns);
                    detail::add(k.moe_gu_bts[tb][c], (long long) m[S_M_GU_BYTES]);
                    detail::add(k.moe_tly[tb], 1);
                }
            }
        }
        // the window's deferred copies (FNX_CACHE_TAIL) stamped and counted themselves past the head's two slots.
        // A run that copies every layer in line never writes these six, and both numbers read zero - which is how
        // the row below tells the two roads apart instead of reporting a copy that never happened. The exposure is
        // the wait their join leaves on the window's own stream, not the copies: those run beside the head.
        if (h[TAIL0] != 0ULL && h[TAIL0 + 1] != 0ULL && h[TAIL0 + 1] >= h[TAIL0]) {
            detail::add(k.tail_ns[c], (long long) (h[TAIL0 + 1] - h[TAIL0]));
            detail::add(k.tail_n[c], (long long) h[TAIL0 + 4]);
            detail::add(k.tail_bytes[c], (long long) h[TAIL0 + 5]);
        }
        fold(SEG_TAIL, h[TAIL0 + 2] != 0ULL && h[TAIL0 + 3] >= h[TAIL0 + 2] ? (long long) (h[TAIL0 + 3] - h[TAIL0 + 2]) : 0LL);
        fold(SEG_HEAD, (long long) (h[HEAD1] - h[HEAD0]));
        if (dirty) detail::add(k.bad, 1);
        if (sub_dirty) detail::add(k.sub_bad, 1);
        if (rs_dirty) detail::add(k.rs_bad, 1);
        if (rp_dirty) detail::add(k.rp_bad, 1);
        if (as_dirty) detail::add(k.as_bad, 1);
        if (mo_dirty) detail::add(k.mo_bad, 1);
        // a stamp overwrites itself every window, a counter does not: the buffer is handed back to zero here. The
        // streams have all synchronized by the time collect() runs, so one fill of the whole buffer is both cheap and
        // in no danger of racing the next window.
        cudaMemset(s.p[c], 0, sizeof(unsigned long long) * SLOTS);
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
    const long long n = take(k.n), origin = take(k.origin), bad = take(k.bad), sub_bad = take(k.sub_bad),
                    rs_bad = take(k.rs_bad), rp_bad = take(k.rp_bad), as_bad = take(k.as_bad), mo_bad = take(k.mo_bad);
    const long long dn = n > 0 ? n : 1;
    const long long wall = take(k.wall_ns), embed = take(k.embed_ns), gpu = take(k.gpu_ns), launch = take(k.launch_ns);
    const long long draft = take(k.draft_ns), draft_gpu = take(k.draft_gpu_ns);
    long long card_c[NCARD], seg[NSEG][NCARD], sub[NSUB][NCARD], rs[NRS][NCARD], rp[NRP][NCARD], cp_n[NCARD], cp_b[NCARD];
    long long tl_n[NCARD], tl_b[NCARD], tl_ns[NCARD], tn[MAXT + 1], tgpu[MAXT + 1];
    long long gd[NGDN][NCARD], at[NATT][NCARD], gdn_ly[NCARD], at_ly[NCARD];
    long long mo_gr[NCARD], mo_gj[NCARD], mo_gg[NCARD], mo_gi[NCARD], mo_gb[NCARD], mo_sr[NCARD], mo_sb[NCARD];
    long long mo_dr[NCARD], mo_dj[NCARD], mo_dg[NCARD], mo_di[NCARD];
    long long mo_gu_ns[MAXT + 1][NCARD], mo_dn_ns[MAXT + 1][NCARD], mo_gb_ns[MAXT + 1][NCARD], mo_tly[MAXT + 1];
    for (int c = 0; c < NCARD; ++c) {
        card_c[c] = take(k.card_ns[c]);
        for (int s = 0; s < NSEG; ++s) seg[s][c] = take(k.seg_ns[s][c]);
        for (int s = 0; s < NSUB; ++s) sub[s][c] = take(k.sub_ns[s][c]);
        for (int s = 0; s < NRS; ++s) rs[s][c] = take(k.rs_ns[s][c]);
        for (int s = 0; s < NRP; ++s) rp[s][c] = take(k.rp_ns[s][c]);
        for (int s = 0; s < NGDN; ++s) gd[s][c] = take(k.gdn_ns[s][c]);
        for (int s = 0; s < NATT; ++s) at[s][c] = take(k.at_ns[s][c]);
        gdn_ly[c] = take(k.gdn_layers[c]);
        at_ly[c] = take(k.attn_layers[c]);
        cp_n[c] = take(k.copy_n[c]);
        cp_b[c] = take(k.copy_bytes[c]);
        tl_n[c] = take(k.tail_n[c]);
        tl_b[c] = take(k.tail_bytes[c]);
        tl_ns[c] = take(k.tail_ns[c]);
        mo_gr[c] = take(k.moe_gu_rows[c]);
        mo_gj[c] = take(k.moe_gu_jobs[c]);
        mo_gg[c] = take(k.moe_gu_grid[c]);
        mo_gi[c] = take(k.moe_gu_idle[c]);
        mo_gb[c] = take(k.moe_gu_bytes[c]);
        mo_sr[c] = take(k.moe_sd_rows[c]);
        mo_sb[c] = take(k.moe_sd_bytes[c]);
        mo_dr[c] = take(k.moe_dn_rows[c]);
        mo_dj[c] = take(k.moe_dn_jobs[c]);
        mo_dg[c] = take(k.moe_dn_grid[c]);
        mo_di[c] = take(k.moe_dn_idle[c]);
    }
    long long rows = 0;
    for (int t = 0; t <= MAXT; ++t) {
        tn[t] = take(k.tn[t]);
        tgpu[t] = take(k.tgpu_ns[t]);
        rows += tn[t] * t;
    }
    for (int t = 0; t <= MAXT; ++t) {
        mo_tly[t] = take(k.moe_tly[t]);
        for (int c = 0; c < NCARD; ++c) {
            mo_gu_ns[t][c] = take(k.moe_gu_ns[t][c]);
            mo_dn_ns[t][c] = take(k.moe_dn_ns[t][c]);
            mo_gb_ns[t][c] = take(k.moe_gu_bts[t][c]);
        }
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
    // the same two cards, one more time, with the biggest of those stretches opened up. Printing the sum of the four
    // next to router_shexp is the point: a mark that never ran shows up as four numbers that do not add up, and the
    // copy counter beside it says whether the L1 cache or the arithmetic is worth chasing.
    for (int c = 0; c < NCARD; ++c) {
        char buf[896];
        long long all = 0;
        for (int s = 0; s < NSUB; ++s) all += sub[s][c];
        int off = std::snprintf(buf, sizeof buf, "fnx: decprof: card %d ffn_sub ms per window:", c);
        for (int s = 0; s < NSUB && off > 0 && off < (int) sizeof buf - 40; ++s)
            off += std::snprintf(buf + off, sizeof buf - off, " %s=%s", sub_name(s), fmt("%.2f", to_ms(sub[s][c]) / dn).c_str());
        std::snprintf(buf + (off > 0 ? off : 0), sizeof buf - (off > 0 ? off : 0),
                      " | the four sum to %s of router_shexp's %s ms; the L1 cache listed %s experts / %s MiB a window "
                      "in line (its own last layer; the deferred ones sit on the tail row) at %s KiB an expert, "
                      "unreadable %lld. A fused layer charges the shared expert's gate|up to the "
                      "router's own launch and its swiglu and down to moe_gu; a non-fused one launches them in hc_ffn's "
                      "span and waits for them at moe_dn's end.",
                      fmt("%.2f", to_ms(all) / dn).c_str(), fmt("%.2f", to_ms(seg[SEG_ROUTER][c]) / dn).c_str(),
                      fmt("%.0f", (double) cp_n[c] / (double) dn).c_str(),
                      fmt("%.2f", (double) cp_b[c] / (double) dn / 1048576.0).c_str(),
                      fmt("%.0f", cp_n[c] > 0 ? (double) cp_b[c] / (double) cp_n[c] / 1024.0 : 0.0).c_str(), sub_bad);
        std::fprintf(stderr, "%s%c", buf, 10);
    }
    // and one stage deeper still, into the router's launch, whose last block is the one serial stretch the row above
    // cannot explain: its own arithmetic is parallel, everything from the fence on is a single block. Which of the
    // four is the big one says whether the bytes or the plan is worth chasing next.
    for (int c = 0; c < NCARD; ++c) {
        char rbuf[640];
        long long all = 0;
        for (int s = 0; s < NRS; ++s) all += rs[s][c];
        int off = std::snprintf(rbuf, sizeof rbuf, "fnx: decprof: card %d router_sub ms per window:", c);
        for (int s = 0; s < NRS && off > 0 && off < (int) sizeof rbuf - 40; ++s)
            off += std::snprintf(rbuf + off, sizeof rbuf - off, " %s=%s", rs_name(s), fmt("%.2f", to_ms(rs[s][c]) / dn).c_str());
        std::snprintf(rbuf + (off > 0 ? off : 0), sizeof rbuf - (off > 0 ? off : 0),
                      " | the five sum to %s of that card's router column of ffn_sub's %s ms; a layer with no cache slots "
                      "leaves cache_plan and pinned_split behind for the shorter way out, unreadable %lld",
                      fmt("%.2f", to_ms(all) / dn).c_str(), fmt("%.2f", to_ms(sub[SUB_ROUTER][c]) / dn).c_str(), rs_bad);
        std::fprintf(stderr, "%s%c", rbuf, 10);
    }
    // and the last of those five, cut open from inside the block: the writes the block makes to the mapped box, the
    // one system fence that publishes them, and the block retiring behind that fence. The fence is a whole GPU L2
    // flush over PCIe, so if it is the big one the way out is to stop publishing per layer, not to write less.
    for (int c = 0; c < NCARD; ++c) {
        char pbuf[640];
        long long all = 0;
        for (int s = 0; s < NRP; ++s) all += rp[s][c];
        int off = std::snprintf(pbuf, sizeof pbuf, "fnx: decprof: card %d pinned_split ms per window:", c);
        for (int s = 0; s < NRP && off > 0 && off < (int) sizeof pbuf - 40; ++s)
            off += std::snprintf(pbuf + off, sizeof pbuf - off, " %s=%s", rp_name(s), fmt("%.2f", to_ms(rp[s][c]) / dn).c_str());
        std::snprintf(pbuf + (off > 0 ? off : 0), sizeof pbuf - (off > 0 ? off : 0),
                      " | the three sum to %s of that card's pinned_split of %s ms; pin_fence is the one system fence "
                      "and the two counters, pin_exit the block retiring behind them plus the start of the node that "
                      "marks it, and a layer with no picks leaves the whole column in pin_write, unreadable %lld",
                      fmt("%.2f", to_ms(all) / dn).c_str(), fmt("%.2f", to_ms(rs[RS_PIN][c]) / dn).c_str(), rp_bad);
        std::fprintf(stderr, "%s%c", pbuf, 10);
    }
    // the copies this window's cache deferred, last of all: they ran on the second stream beside the head, so their
    // own milliseconds never sit in head or gap - only what their join still holds back shows there, and that is the
    // number worth watching. A window that copied every layer in line fills none of these six, so the row reads zero.
    for (int c = 0; c < NCARD; ++c) {
        char tbuf[512];
        int off = std::snprintf(tbuf, sizeof tbuf, "fnx: decprof: card %d cache tail ms per window:", c);
        std::snprintf(tbuf + (off > 0 ? off : 0), sizeof tbuf - (off > 0 ? off : 0),
                      " %s experts / %s MiB moved by one grid in %s beside the head, of which the join left %s waiting "
                      "on this card's stream (the head itself is %s); zero where the window copied in line",
                      fmt("%.0f", (double) tl_n[c] / (double) dn).c_str(),
                      fmt("%.2f", (double) tl_b[c] / (double) dn / 1048576.0).c_str(),
                      fmt("%.2f", to_ms(tl_ns[c]) / dn).c_str(), fmt("%.2f", to_ms(seg[SEG_TAIL][c]) / dn).c_str(),
                      fmt("%.2f", to_ms(seg[SEG_HEAD][c]) / dn).c_str());
        std::fprintf(stderr, "%s%c", tbuf, 10);
    }
    // the biggest of those twelve, opened the same way - and sorted by its own stamps rather than by a layer list, so
    // each road a mixer can take gets its own row and its own layer count. The two rows' columns bound attn_gdn
    // together, and the share printed beside them is how a mark that never landed shows up as numbers that do not add.
    for (int c = 0; c < NCARD; ++c) {
        char gbuf[640];
        long long gsum = 0, asum = 0;
        for (int s = 0; s < NGDN; ++s) gsum += gd[s][c];
        for (int s = 0; s < NATT; ++s) asum += at[s][c];
        int off = std::snprintf(gbuf, sizeof gbuf, "fnx: decprof: card %d gdn_sub ms per window (%s layers):", c,
                                fmt("%.0f", (double) gdn_ly[c]).c_str());
        for (int s = 0; s < NGDN && off > 0 && off < (int) sizeof gbuf - 40; ++s)
            off += std::snprintf(gbuf + off, sizeof gbuf - off, " %s=%s", gdn_name(s), fmt("%.2f", to_ms(gd[s][c]) / dn).c_str());
        std::snprintf(gbuf + (off > 0 ? off : 0), sizeof gbuf - (off > 0 ? off : 0),
                      " | the four sum to %s ms; gdn_qkvz is the state and the gate projections, in one launch where "
                      "they are fused and covering the wait where they are split",
                      fmt("%.2f", to_ms(gsum) / dn).c_str());
        std::fprintf(stderr, "%s%c", gbuf, 10);
        char abuf[768];
        off = std::snprintf(abuf, sizeof abuf, "fnx: decprof: card %d attn_sub ms per window (%s layers):", c,
                            fmt("%.0f", (double) at_ly[c]).c_str());
        for (int s = 0; s < NATT && off > 0 && off < (int) sizeof abuf - 40; ++s)
            off += std::snprintf(abuf + off, sizeof abuf - off, " %s=%s", attn_name(s), fmt("%.2f", to_ms(at[s][c]) / dn).c_str());
        std::snprintf(abuf + (off > 0 ? off : 0), sizeof abuf - (off > 0 ? off : 0),
                      " | the six sum to %s ms; the two rows together are %s of attn_gdn's %s ms (%s%%), unreadable %lld",
                      fmt("%.2f", to_ms(asum) / dn).c_str(), fmt("%.2f", to_ms(gsum + asum) / dn).c_str(),
                      fmt("%.2f", to_ms(seg[SEG_ATT][c]) / dn).c_str(),
                      fmt("%.1f", pct((double) (gsum + asum), (double) seg[SEG_ATT][c])).c_str(), as_bad);
        std::fprintf(stderr, "%s%c", abuf, 10);
    }
    // The two MoE launches counted by their own kernels. This is the only way to tell a row walk that streams more
    // weight than the window picked from one that reads exactly what it picked: the job rows a launch took against the
    // rows its own grid offers, and how many blocks retired with no row at all, come from inside the launch and cannot
    // be guessed from the outside. The MiB beside them is the device reading that cost, divided by the same launch's
    // own milliseconds; the tail of the row sorts all of it by the token count the launch was handed, so a window that
    // pays for a wider shape than it needed shows up as its own number instead of being averaged away.
    for (int c = 0; c < NCARD; ++c) {
        long long gns = 0, dns = 0, ly = 0;
        for (int t = 0; t <= MAXT; ++t) {
            gns += mo_gu_ns[t][c];
            dns += mo_dn_ns[t][c];
            ly += mo_tly[t];
        }
        char mbuf[1408];
        int off = std::snprintf(mbuf, sizeof mbuf,
                                "fnx: decprof: card %d moe_sub per window: gu=%s dn=%s ms | gu walked %s expert rows, "
                                "%s of %s job slots (%s%% of its grid), %s blocks retired with no row, %s MiB at %s GB/s; "
                                "dn %s rows, %s of %s slots (%s%%), %s blocks retired with no row; shared expert %s rows "
                                "/ %s MiB; %s layers counted, unreadable %lld",
                                c, fmt("%.2f", to_ms(gns) / dn).c_str(), fmt("%.2f", to_ms(dns) / dn).c_str(),
                                fmt("%.0f", (double) mo_gr[c] / (double) dn).c_str(),
                                fmt("%.0f", (double) mo_gj[c] / (double) dn).c_str(),
                                fmt("%.0f", (double) mo_gg[c] / (double) dn).c_str(),
                                fmt("%.1f", pct((double) mo_gj[c], (double) mo_gg[c])).c_str(),
                                fmt("%.0f", (double) mo_gi[c] / (double) dn).c_str(),
                                fmt("%.2f", (double) mo_gb[c] / (double) dn / 1048576.0).c_str(),
                                fmt("%.1f", gns > 0 ? (double) mo_gb[c] / (double) gns : 0.0).c_str(),
                                fmt("%.0f", (double) mo_dr[c] / (double) dn).c_str(),
                                fmt("%.0f", (double) mo_dj[c] / (double) dn).c_str(),
                                fmt("%.0f", (double) mo_dg[c] / (double) dn).c_str(),
                                fmt("%.1f", pct((double) mo_dj[c], (double) mo_dg[c])).c_str(),
                                fmt("%.0f", (double) mo_di[c] / (double) dn).c_str(),
                                fmt("%.0f", (double) mo_sr[c] / (double) dn).c_str(),
                                fmt("%.2f", (double) mo_sb[c] / (double) dn / 1048576.0).c_str(),
                                fmt("%.0f", (double) ly).c_str(), mo_bad);
        for (int t = 1; t <= MAXT && off > 0 && off < (int) sizeof mbuf - 96; ++t)
            if (mo_tly[t] != 0)
                off += std::snprintf(mbuf + off, sizeof mbuf - off, " | T%d: %s layers, gu/dn %s/%s ms at %s GB/s", t,
                                     fmt("%.0f", (double) mo_tly[t]).c_str(),
                                     fmt("%.2f", to_ms(mo_gu_ns[t][c]) / (double) mo_tly[t]).c_str(),
                                     fmt("%.2f", to_ms(mo_dn_ns[t][c]) / (double) mo_tly[t]).c_str(),
                                     fmt("%.1f", mo_gu_ns[t][c] > 0 ? (double) mo_gb_ns[t][c] / (double) mo_gu_ns[t][c]
                                                                     : 0.0).c_str());
        std::fprintf(stderr, "%s%c", mbuf, 10);
    }
    char buf[512];
    int off = std::snprintf(buf, sizeof buf, "fnx: decprof: by window size (T: windows @ gpu ms):");
    for (int t = 1; t <= MAXT && off > 0 && off < (int) sizeof buf - 32; ++t)
        if (tn[t] != 0)
            off += std::snprintf(buf + off, sizeof buf - off, " T%d: %lld @ %s", t, tn[t], fmt("%.1f", to_ms(tgpu[t]) / (double) tn[t]).c_str());
    std::fprintf(stderr, "%s%c", buf, 10);
    // the cache's own calendar, last: how often the first team is allowed to change, the rate that chose that
    // length, and how often a window really moved. The controller reads numbers the mapped boxes already leave
    // behind, so this line costs a run that never turned the ruler on nothing at all - report_maybe is already
    // behind on(), and swap_epoch's two counters are two host adds per window either way.
    const swap_epoch::Shown se = swap_epoch::report_state();
    std::fprintf(stderr,
                 "fnx: decprof: swap epoch: knob %lld, section every %u windows (shift %u of %u), rate %s (q10 %d), "
                 "first team moved %lld of %lld windows, %lld since the run began%s%c",
                 se.mode, se.period, se.shift, se.max_shift,
                 se.ewma_q10 >= 0 ? fmt("%.1f%%", (double) se.ewma_q10 * 100.0 / 1024.0).c_str() : "not seen yet",
                 se.ewma_q10, se.promotes, se.windows, se.promotes_total,
                 se.mode == 0 ? " (knob off: every window promotes, as before)" : "", 10);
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
