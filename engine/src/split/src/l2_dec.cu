// The tier card as the decode path's middle tier: see l2_dec.hpp.
#include "l2_dec.hpp"

#include "env.hpp"
#include "kernels.hpp"
#include "l2_offload.hpp"
#include "l2_pf.hpp"
#include "l2_defer.hpp"   // Step 8z M3b: the same sum l2_offload.cu cuts the arena against, and Gate S's G4 grades
#include "delta_fold.hpp"      // Step 8b-5b: dec_window_armed(), the door a decode window arms from
#include "l2_evac_book.hpp"    // ... and FNX_PF_DELTA_SWAP, the ledger that wrote the difference down
#include "model.hpp"
#include "dec_stats.hpp"
#include "l2_sim_trace.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace fnx {
namespace l2 {
namespace dec {
namespace {

constexpr int ROWS = MAXT * TOPK;                        // the pairs one window can route: the box's lists are this wide
constexpr size_t XQ_BYTES = (size_t) MAXT * q8_1_bytes(N);   // the window's activation rows, q8_1, as the card holds them

// Step 8b-5: the difference the prompt pass folds goes onto a decode window too (src/l2_pf.hpp's dec_fold_apply).
// The kernel that adds it indexes its job records as BigJob, while this path's job list is a Job: two layouts, whose
// y[] and out[] do not sit at the same byte offsets, so a window's rows are widened into the other layout on the way
// up rather than re-read as if the two were one. These are the three facts that make the widening legal. Nothing else
// about the two layouts is assumed -- in particular nothing here assumes a Job is a prefix of a BigJob, which it is
// not (the out[] of one is at byte 72 and of the other at byte 264).
static_assert(MAXT <= PF_JOB, "a decode window's rows have to fit the addition kernel's job record");
static_assert(offsetof(BigJob, y) == 2 * sizeof(int), "the fold copies a window's activation rows into y");
static_assert(offsetof(BigJob, out) == (2 + (size_t) PF_JOB) * sizeof(int), " ... and its answer rows into out");

// What the worker uploads, in one copy: the job count and both job tables. Job is ints only, so the device layout is
// this layout; &cnt doubles as the njobs the two kernels read, which is why the tables and the count travel together.
struct Blob {
    int cnt;
    Job gu[ROWS];
    Job dn[ROWS];
};
// The upload below sends a prefix of this layout and nothing else, so the byte offsets it moves by have to be the
// offsets the device reads at: standard layout is what makes offsetof answer with the address of a member rather
// than anything the compiler felt like doing. Job is ints only, so the two views stay one and the same object.
static_assert(std::is_standard_layout<Blob>::value, "the tier uploads a prefix of Blob by byte offset");

struct Card {
    CpuMoeBox* box = nullptr;         // the card's mapped page-locked box (host side); set last, it starts the work
    int dev = -1;
    char* map = nullptr;              // [NL * NEXP] on the card: the experts the arena holds
    cudaStream_t clr = nullptr;       // a non-blocking stream on this card, only to zero its map after a failure
    const char* const* ep_gu = nullptr;   // [NL * NEXP] on the tier: where this card's gate|up of an expert is
    const char* const* ep_dn = nullptr;   // and its down
    DW gu_e[NL];                      // the card's own expert matrices, copied so a launch needs no Model
    DW dn_e[NL];
    size_t gu_stride[NL] = {}, dn_stride[NL] = {};
    size_t gs[NL] = {}, pre[NL] = {};    // open()'s per-layer numbers, kept so relayout() needs no Model
    // FNX_L2_DEC_BATCH: one round of this card, held apart from the other card's round. Two cards' rounds of one
    // window then ride the tier at the same time, so each owns its upload, its rows and its answer table - and its
    // own stream, because waiting on the shared one for the first card is what made the second card's answer land a
    // round late. All of it belongs to the tier, and either all of it exists or none of it does (Card::batch).
    cudaStream_t bs = nullptr;
    cudaEvent_t bev = nullptr;          // closes this card's round, so the worker waits on a round, not on a stream
    Blob* bh = nullptr;                 // page-locked: this card's upload, reused only after its own event landed
    Blob* bd = nullptr;                 // tier: this card's copy of it
    void* bxq = nullptr;                // tier: this card's activation rows
    float* bgu = nullptr;               // tier: [ROWS][2 * ffs]
    float* bpart = nullptr;             // tier: [ROWS][N], which this card's answer copy reads
    // Step 8b-5: what a folded round needs that a plain one does not. The swiglu rows the window's down GEMM
    // multiplied (k_moe_down builds them in shared memory and throws them away, so the caller keeps its own copy),
    // and this card's down jobs widened into the layout that addition's kernel reads. open() allocates the three for
    // a run that armed FNX_PF_DELTA_FOLD and for no other, so a shipping run never sees these bytes at all.
    uint16_t* bh16 = nullptr;           // tier: [ROWS][ffs], f16 -- the activation the down band multiplies
    BigJob* bhbn = nullptr;             // page-locked: this card's down jobs, widened
    BigJob* bbdn = nullptr;             // tier: its device half, behind the box's own job copy on the same stream
    bool batch = false;
    unsigned long long last = 0;      // the last req_seq this card's round was answered
    long hits = 0, rows = 0, reqs = 0, shown = 0;   // shown: how many of this card's rounds the trace has printed
    double ms = 0;
};

struct S {
    bool on = false;
    bool dead = false;                // a tier failure: every later pick goes back to the cards, this thread zeroes the rest
    bool started = false;
    std::string why;
    int dev = -1;
    int ffs = 0;
    int cap = ROWS;
    bool relay = false;               // FNX_L2_DYN >= 2: track busy, because a re-lay may not cross a round
    bool batch = false;               // FNX_L2_DEC_BATCH: a round per card, the two of one window beside each other
    bool stats = false;
    bool trace = false;               // FNX_L2_DEC_TRACE: the rounds around a failure, so the log says which layer it died in
    int stage = 0;                    // FNX_L2_DEC_STAGE: which of those rounds' steps to print (1 lists, 2 upload, 4 kernels, 8 answer copy, 16 counter)
    cudaStream_t st = nullptr;        // the tier's decode stream: one, so one MoE runs at a time on that card
    Blob* hblob = nullptr;            // page-locked mirror of what goes up
    Blob* dblob = nullptr;
    void* xq = nullptr;               // tier: the window's activation rows, as the card wrote them
    float* gu = nullptr;              // tier: [ROWS][2 * ffs]
    float* part = nullptr;            // tier: [ROWS][N]
    // Step 8b-5: the same three tables for the shared-stream shape (FNX_L2_DEC_BATCH=0), and the one bool that says
    // whether this run has a difference to add anywhere. Off is two things at once -- nothing is allocated, and a
    // round costs one branch -- which is exactly what a process that never armed FNX_PF_DELTA_FOLD keeps.
    bool fold_dec = false;
    bool fold_said = false;           // a shape that refused the fold has printed its one line already
    uint16_t* h16 = nullptr;          // tier: [ROWS][ffs], f16
    BigJob* hbjn = nullptr;           // page-locked: the shared blob's down jobs, widened
    BigJob* fbdn = nullptr;           // tier: its device half
    Card card[NCARD];
    tpopt::WaitSlot wake;
    std::atomic<bool> busy{false};    // the worker is inside one card's round; a re-lay waits for this to drop
};

S& s() {
    static S v;
    return v;
}

// CUDA is strict about which device a handle belongs to, and this thread's device is the tier from start to finish
// except while a card's map is being cleared: that guard is what puts it back, on every way out.
struct DevGuard {
    int prev = 0;
    bool ok = false;

    explicit DevGuard(int dev) { ok = cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(dev) == cudaSuccess; }
    ~DevGuard() {
        if (ok) cudaSetDevice(prev);
    }
    DevGuard(const DevGuard&) = delete;
    DevGuard& operator=(const DevGuard&) = delete;
};

// the answer: the same fence, counter pair the host worker uses (engine.cu), on the box's own second counter so a
// round the tier answered never waits on the host and the other way round
void answer(Card& cd, unsigned long long cur) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *(volatile unsigned long long*) &cd.box->l2_done_seq = cur;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

// One line, the first time a window wanted the difference and a shape said no. A decode answers thousands of rounds a
// second, so the reason is said once and the two figures a status page reads are the ones that did not move
// (dec_fired / dec_fired_rows, src/l2_pf.hpp).
void fold_said(const char* why) {
    S& g = s();
    if (g.fold_said) return;
    g.fold_said = true;
    std::fprintf(stderr, "fnx: l2dec: fold: not added: %s%c", why, 10);
}

// Widen one window's down jobs into the record layout the addition reads, and put them behind the box's own copy on
// the same stream. The box's Job is [w, n, y[MAXT], out[MAXT]]; the kernel's is the prompt pass's BigJob
// [w, n, y[PF_JOB], out[PF_JOB]] -- hence the widening, and the static asserts above that say it cannot overflow. n is
// bounded by MAXT by the walk that filled these very rows (run() and fill_round() both refuse a pick with n > MAXT),
// so the widening copies what is already there and reads nothing past it. Values past n of a record are never read.
bool upload_fold_jobs(BigJob* dst, BigJob* mirror, const Job* jn, int njobs, cudaStream_t st) {
    if (njobs <= 0 || njobs > s().cap || !dst || !mirror || !jn) return false;
    for (int i = 0; i < njobs; ++i) {
        mirror[i].w = jn[i].w;
        mirror[i].n = jn[i].n;
        for (int q = 0; q < jn[i].n; ++q) {
            mirror[i].y[q] = jn[i].y[q];
            mirror[i].out[q] = jn[i].out[q];
        }
    }
    return cudaMemcpyAsync(dst, mirror, (size_t) njobs * sizeof(BigJob), cudaMemcpyHostToDevice, st) == cudaSuccess;
}

// The window's difference, added between the down GEMM and the copy that answers the box -- the one place a decode
// round holds both the activation and the answer, and the same order the prompt pass keeps (the GEMM, then the
// addition on the stream that wrote the rows, then whoever reads them). A round whose run has no fold armed costs
// this call and one bool: no swiglu, no launch, no copy, exactly the bytes it sent before Step 8b-5.
void fold_window(int t, int layer, int used, int njobs, const int* njobs_dev, const DW& dn_e, const float* gu,
                 float* part, uint16_t* h16, const BigJob* jobs, cudaStream_t st) {
    S& g = s();
    if (!g.fold_dec || !l2::pf::dec_fold_wanted(layer)) return;
    if (!h16 || !jobs || njobs <= 0 || njobs > g.cap || used <= 0 || used > ROWS) return;
    // The activation in the one shape the addition reads. swiglu_h16() takes gate|up rows exactly [gate ffs | up ffs]
    // and writes h rows ffs wide (moe_mma.cuh:526), which are the same two figures k_moe_down works with when it
    // builds h itself in shared memory (moe.cuh:617 reads g[b*32+lane] and g[ffs + b*32+lane]) -- so what this adds
    // over is the answer the GEMM multiplied, through the same silu_ the GEMM used, and the same one the prompt pass
    // adds over at l2_pf.cu:2877. This window's gate|up buffer is [ROWS][2 * ffs] by construction (Card and S above),
    // so the only figures left to ask are the down GEMM's own: its input width is this card's FF slice, which has to
    // fit the h16 rows this run allocated -- g.ffs, the widest slice any card has. A layer that does not fit is
    // refused, not guessed at.  No activation stride is passed in, because there is none to pass: the `sa` the two
    // GEMMs above take is the distance between *expert weight* rows (kernels.hpp:346-353, model.cpp:1196-1198 cuts
    // it), which says nothing at all about these rows -- comparing it with 2 * ffs refused every window.
    const int ffs = dn_e.n_in;
    if (ffs <= 0 || ffs > g.ffs || dn_e.n_out <= 0 || dn_e.n_out > N) {
        fold_said("this layer's down GEMM does not read the swiglu rows this window holds");
        return;
    }
    swiglu_h16(gu, ffs, used, h16, st);
    if (!l2::pf::dec_fold_apply(layer, t, h16, part, jobs, njobs_dev, njobs, (long long) ffs,
                                (long long) dn_e.n_out, st))
        fold_said("the tier's band for this layer and card is not this window's rows");
}

// Step 8b-5: the three tables a folded window needs -- the swiglu rows the addition multiplies, and this window's
// down jobs widened on both sides of the link. Said once because both shapes ask for the same three, and both fall
// back the same way when the tier has no room for them: the fold is dropped, and the windows answer as they did a
// moment ago. A run that never armed the fold never calls this, so its bytes on the tier are the bytes they were.
bool open_fold_tables(uint16_t** h16, BigJob** mirror, BigJob** dev) {
    S& g = s();
    return cudaMalloc((void**) h16, (size_t) ROWS * g.ffs * sizeof(uint16_t)) == cudaSuccess &&
           cudaHostAlloc((void**) mirror, (size_t) g.cap * sizeof(BigJob), cudaHostAllocDefault) == cudaSuccess &&
           cudaMalloc((void**) dev, (size_t) g.cap * sizeof(BigJob)) == cudaSuccess;
}

// A round whose rows the tier did not compute still has its picks out of the card's job list, so its rows have to be
// something: zero, which the ring sums as nothing. The whole array, so a pick this round did not count stays covered.
void zero_rows(Card& cd) { std::memset((void*) cd.box->l2_y_out, 0, sizeof(cd.box->l2_y_out)); }

// stop using the tier: zero every card's map so later layers stop sending picks, without waiting on the cards (the
// round that just failed has a kernel spinning on this answer, so a device sync here could never come back). The map
// is only a placement choice, so whenever the zero lands the sum stays whole.
void retire(const char* what) {
    S& g = s();
    if (g.dead) return;
    g.dead = true;
    std::fprintf(stderr, "fnx: l2dec: off: %s (later picks go back to the cards and the host worker)%c", what, 10);
    for (int t = 0; t < NCARD; ++t) {
        if (!g.card[t].map) continue;
        DevGuard on_card(g.card[t].dev);
        if (on_card.ok && g.card[t].clr) cudaMemsetAsync(g.card[t].map, 0, (size_t) NL * NEXP, g.card[t].clr);
    }
}

// one card's round. Everything here belongs to the tier: the worker's device is the tier's, so the uploads, both
// kernels and the sync are one context, and the only host-side write that matters is the counter at the end.
void run(int t, unsigned long long cur) {
    S& g = s();
    Card& cd = g.card[t];
    CpuMoeBox* bx = cd.box;
    const long long t0 = tpopt::now_ns();
    // Take the lists before anything else. The card runs its next layer while this round's kernels are still going,
    // and that layer's router rewrites the same lists (the host worker has exactly the same window); copying first
    // keeps the exposure to the microseconds between the counter and the copy instead of the milliseconds below.
    const int layer = bx->layer;
    const int T = std::max(1, std::min(MAXT, bx->T));
    const int n_l2 = std::min(std::max(bx->n_l2, 0), g.cap);
    bool bad = layer < 0 || layer >= NL;
    int njobs = 0, used = 0;
    // which number broke, so the log can say it: the card's merge reads the very same list, and one out-of-range
    // entry there is a write outside the rows of part it owns (merge_rows, kernels.cu)
    int badm = -1, badw = -1, badn = 0, bady = -1, bado = -1;
    const l2::Ctx& lc = l2::ctx();
    for (int m = 0; !bad && m < n_l2; ++m) {
        const int n = bx->l2_n[m], w = bx->l2_w[m];
        const size_t slot = (size_t) layer * NEXP + (size_t) w;
        if (n <= 0 || n > MAXT || used + n > ROWS || w < 0 || w >= NEXP || slot >= lc.at.size() || lc.at[slot] < 0) {
            bad = true; badm = m; badw = w; badn = n;   // the card wrote the lists; a shape or an expert out of range
            break;                                       // is a bug, not a thing to guess at: answer the round with zeros
        }
        Job& gu = g.hblob->gu[njobs];
        Job& dn = g.hblob->dn[njobs];
        gu.w = dn.w = w;
        gu.n = dn.n = n;
        for (int q = 0; q < n; ++q) {
            const int y = bx->l2_y[m][q], o = bx->l2_out[m][q];
            if (y < 0 || y >= T || o < 0 || o >= ROWS) { bad = true; badm = m; badw = w; badn = n; bady = y; bado = o; break; }
            gu.y[q] = y;                                  // the window row this pick reads, in the copy above
            gu.out[q] = dn.y[q] = dn.out[q] = used + q;   // compact: gate|up row, down's rows, and the D2H's order
        }
        if (bad) break;
        used += n;
        ++njobs;
    }
    // FNX_L2_SIM_TRACE (l2_sim_trace.hpp): the arena list this round answered, for card 0 only - the router sorts
    // the same window's picks the same way on both cards, so card 1's copy would add bytes, not facts. The box's
    // first njobs entries are exactly the prefix the walk above validated, so nothing new is read here; a round
    // that broke was answered with zeros and is left out. Off, note_tier returns at its own branch.
    if (t == 0 && !bad && njobs > 0) fnx::l2sim::note_tier(layer, T, bx->l2_w, bx->l2_n, njobs);
    // ... and to the between-rounds trader (l2_offload.hpp sec. M3-3): the same validated prefix, no second read
    // of the box. Off, note_tier returns at its own first branch, which is all this costs a run that unset it.
    if (t == 0 && !bad && njobs > 0) l2::q2::note_tier(layer, bx->l2_w, njobs);
    // FNX_L2_DEC_TRACE=1 prints each card's first 64 rounds and every round that broke: a decode is thousands of
    // rounds a second, so "the first 64 plus every bad one" is what fits in a log, and it is enough to say which
    // layer a window died in. FNX_L2_DEC_STAGE adds one line per step below it. Both default off and print nothing.
    const bool dbg = g.trace && (cd.shown < 64 || bad);
    if (dbg) ++cd.shown;
    const auto stage = [&](int bit, const char* what) {
        if (dbg && (g.stage & bit) != 0)
            std::fprintf(stderr, "fnx: l2dec: card %d layer %d: %s%c", cd.dev, layer, what, 10);
    };
    if (dbg)
        std::fprintf(stderr, "fnx: l2dec: card %d layer %d T %d: %d picks for the tier, %d jobs, %d rows%s%c", cd.dev, layer, T, n_l2,
                     njobs, used, bad ? " (the list broke, answered with zeros)" : "", 10);
    if (bad || njobs == 0) {
        // Nothing of ours this round, or a round we cannot answer: either way no launch, no event and no stream sync,
        // which is what a captured graph needs. Only a round the card really dropped picks needs the zero fill; a
        // round with no picks leaves the rows to whoever has them.
        if (bad || n_l2 > 0) zero_rows(cd);
        ++cd.reqs;
        // FNX_DEC_STATS (dec_stats.hpp): a round that ran nothing still cost the walk over its lists, so it is timed
        // with zero jobs and zero rows. Off, this is a branch and nothing else.
        if (fnx::dec_stats_on()) fnx::dec_stats_tier(t, tpopt::now_ns() - t0, 0, 0);
        answer(cd, cur);
        if (bad) {
            char why[192];
            std::snprintf(why, sizeof why,
                          "a decode pick list was out of range (card %d layer %d T %d n_l2 %d: m %d w %d n %d y %d out %d)",
                          cd.dev, layer, T, bx->n_l2, badm, badw, badn, bady, bado);
            retire(why);
        }
        return;
    }
    g.hblob->cnt = njobs;
    const int Pwin = T * TOPK;   // the rows the kernels index their outputs by: the same convention the cards use
    bool err = false;
    stage(2, "uploading the jobs and this card's activation rows");
    try {
        // Only what this window filled. The blob is sized for the widest window a layer can route, but a decode
        // window sends a handful of jobs, so the fixed full-blob copy was 43.5 KB a layer over the link for a few
        // hundred bytes of real payload - and the kernel behind it reads nothing past njobs (the count is its bound,
        // which is why cnt travels in the same message). Two sends because the two tables sit at the two ends of the
        // layout; the second is skipped entirely when the window has no jobs, and both stay on the tier's own stream,
        // so the order in front of gate|up and down is unchanged.
        const size_t job_bytes = (size_t) njobs * sizeof(Job);
        if (cudaMemcpyAsync(g.dblob, g.hblob, offsetof(Blob, gu) + job_bytes, cudaMemcpyHostToDevice, g.st) != cudaSuccess)
            err = true;
        if (!err && njobs > 0 &&
            cudaMemcpyAsync(&g.dblob->dn, &g.hblob->dn, job_bytes, cudaMemcpyHostToDevice, g.st) != cudaSuccess)
            err = true;
        if (!err && cudaMemcpyAsync(g.xq, bx->x_q8, (size_t) T * q8_1_bytes(N), cudaMemcpyHostToDevice, g.st) != cudaSuccess)
            err = true;
        // Step 8b-5: and the window's down jobs in the layout the addition reads, behind the same count on the same
        // stream. Asked for only by a run that armed the fold *and* a layer that has something to add, so every other
        // round moves the same bytes over the link it moved before.
        if (!err && g.fold_dec && l2::pf::dec_fold_wanted(layer))
            err = !upload_fold_jobs(g.fbdn, g.hbjn, g.hblob->dn, njobs, g.st);
        if (!err) {
            // the tier's own table for this layer: where this card's slice of each expert sits in the arena, at the
            // offset the arena was filled at (l2_offload.cu) and the same one the prompt pass reads (l2_pf.cu). The
            // card's DW says the shape, so the rows produced are this card's slice of the expert and nothing else.
            DW gu_e = cd.gu_e[layer], dn_e = cd.dn_e[layer];
            gu_e.ep = cd.ep_gu + (size_t) layer * NEXP;
            dn_e.ep = cd.ep_dn + (size_t) layer * NEXP;
            const int* njobs_dev = &g.dblob->cnt;
            stage(4, "gate|up and down, on the tier's own stream");
            moe_gate_up(gu_e, cd.gu_stride[layer], g.dblob->gu, njobs_dev, Pwin, (const void*) g.xq, g.gu, g.st);
            moe_down(dn_e, cd.dn_stride[layer], g.dblob->dn, njobs_dev, Pwin, g.gu, g.part, g.st);
            // Step 8b-5: the difference, onto these rows before the copy answers the box with them. Returns at once
            // for a run that did not arm the fold, so the round is the round it was.
            fold_window(t, layer, used, njobs, njobs_dev, dn_e, g.gu, g.part, g.h16, g.fbdn, g.st);
            if (cudaMemcpyAsync(bx->l2_y_out, g.part, (size_t) used * N * sizeof(float), cudaMemcpyDeviceToHost, g.st) != cudaSuccess)
                err = true;
            stage(8, "waiting for the answer copy to land in the box");
            {
                tpopt::WaitGuard guard("the expert tier's decode answer");
                if (cudaStreamSynchronize(g.st) != cudaSuccess) err = true;
            }
        }
    } catch (const std::exception& e) {
        retire(e.what());
        err = true;
    }
    // the error by name, not just "an error": a sticky illegal access and a launch that did not fit are different
    // faults with different fixes, and which one it was is the whole answer to the next question
    if (const cudaError_t kerr = cudaGetLastError(); kerr != cudaSuccess) {
        char why[160];
        std::snprintf(why, sizeof why, "a tier kernel reported an error: %s", cudaGetErrorName(kerr));
        retire(why);
        err = true;
    }
    if (err) zero_rows(cd);
    else {
        cd.hits += njobs;
        cd.rows += used;
    }
    ++cd.reqs;
    if (fnx::dec_stats_on()) {
        const long long took = tpopt::now_ns() - t0;
        cd.ms += (double) took / 1e6;
        // what the tier actually ran: a round that reported an error answered with zeros, so it owns no rows here
        fnx::dec_stats_tier(t, took, err ? 0 : njobs, err ? 0 : used);
    } else {
        cd.ms += (double) (tpopt::now_ns() - t0) / 1e6;
    }
    stage(16, "the counter, so the card's merge may read the rows");
    answer(cd, cur);
    if (g.stats && cd.reqs % 512 == 0)
        std::fprintf(stderr, "fnx: l2dec card %d: %ld requests, %ld hits, %ld rows, %.3f ms a request on the tier%c", cd.dev, cd.reqs,
                     cd.hits, cd.rows, cd.ms / (double) cd.reqs, 10);
}

// The widest window whose two kernels may be in flight at the same time. Past it the down kernel gathers the window's
// rows through one array that belongs to the device and not to a stream (moe.cuh's g_moe_hq), so two rounds over that
// line would overwrite each other's gather; at or under it down reads gate|up straight and the two rounds share
// nothing but the arena's bytes, which they only ever read. Every decode window this path answers is far under it.
constexpr int MOE_PRE_H = 8;

// One card's round, kept outside run()'s frame so a round may stay issued while the other card's round runs.
struct Round {
    int T = 1, layer = 0, njobs = 0, used = 0, n_l2 = 0;
    int t = 0;                        // which card's round this is: the fold's band is this card's slice of the expert
    int badm = -1, badw = -1, badn = 0, bady = -1, bado = -1;
    bool bad = false, dbg = false, err = false, threw = false;
    long long t0 = 0;
};

// Take this card's lists into its own upload: the same walk run() does into the shared one, for the same reason - the
// card is already routing its next layer and that router rewrites these arrays, so they are copied before anything
// else. The window's row count comes from the worker, which read it right behind the counter and the fence.
void fill_round(int t, Card& cd, int Tcap, Round& rd) {
    S& g = s();
    CpuMoeBox* bx = cd.box;
    rd.t0 = tpopt::now_ns();
    rd.t = t;
    rd.layer = bx->layer;
    rd.T = Tcap;
    rd.n_l2 = std::min(std::max(bx->n_l2, 0), g.cap);
    rd.bad = rd.layer < 0 || rd.layer >= NL;
    const l2::Ctx& lc = l2::ctx();
    for (int m = 0; !rd.bad && m < rd.n_l2; ++m) {
        const int n = bx->l2_n[m], w = bx->l2_w[m];
        const size_t slot = (size_t) rd.layer * NEXP + (size_t) w;
        if (n <= 0 || n > MAXT || rd.used + n > ROWS || w < 0 || w >= NEXP || slot >= lc.at.size() || lc.at[slot] < 0) {
            rd.bad = true; rd.badm = m; rd.badw = w; rd.badn = n;   // a shape or an expert out of range is a bug, not
            break;                                                  // a thing to guess at: answer the round with zeros
        }
        Job& gu = cd.bh->gu[rd.njobs];
        Job& dn = cd.bh->dn[rd.njobs];
        gu.w = dn.w = w;
        gu.n = dn.n = n;
        for (int q = 0; q < n; ++q) {
            const int y = bx->l2_y[m][q], o = bx->l2_out[m][q];
            if (y < 0 || y >= rd.T || o < 0 || o >= ROWS) {
                rd.bad = true; rd.badm = m; rd.badw = w; rd.badn = n; rd.bady = y; rd.bado = o;
                break;
            }
            gu.y[q] = y;                                  // the window row this pick reads, in the copy above
            gu.out[q] = dn.y[q] = dn.out[q] = rd.used + q;   // compact: gate|up row, down's rows, the copy's order
        }
        if (rd.bad) break;
        rd.used += n;
        ++rd.njobs;
    }
    rd.dbg = g.trace && (cd.shown < 64 || rd.bad);   // FNX_L2_DEC_TRACE: the first 64 rounds and every broken one
    if (rd.dbg) ++cd.shown;
    if (rd.dbg)
        std::fprintf(stderr, "fnx: l2dec: card %d layer %d T %d: %d picks for the tier, %d jobs, %d rows%s%c", cd.dev,
                     rd.layer, rd.T, rd.n_l2, rd.njobs, rd.used, rd.bad ? " (the list broke, answered with zeros)" : "", 10);
    if (rd.njobs > 0) cd.bh->cnt = rd.njobs;
    // ... and the same validated prefix goes to the simulator's feed (l2_sim_trace.hpp): the batch path is what
    // FNX_L2_DEC_BATCH=1, the default, actually runs, so run() above and this line are alternatives, never both.
    if (t == 0 && !rd.bad && rd.njobs > 0) fnx::l2sim::note_tier(rd.layer, rd.T, bx->l2_w, bx->l2_n, rd.njobs);
    // ... and to the between-rounds trader, from the batch path that is the default.
    if (t == 0 && !rd.bad && rd.njobs > 0) l2::q2::note_tier(rd.layer, bx->l2_w, rd.njobs);
}

// A round that launches nothing: no event, no wait, just the rows it owes and its counter. Only a round the card
// really dropped picks needs the zero fill; with no picks the rows stay whoever had them.
void answer_short(int t, Card& cd, unsigned long long cur, Round& rd) {
    if (rd.bad || rd.n_l2 > 0) zero_rows(cd);
    ++cd.reqs;
    if (fnx::dec_stats_on()) fnx::dec_stats_tier(t, tpopt::now_ns() - rd.t0, 0, 0);
    answer(cd, cur);
    if (rd.bad) {
        char why[192];
        std::snprintf(why, sizeof why,
                      "a decode pick list was out of range (card %d layer %d T %d n_l2 %d: m %d w %d n %d y %d out %d)",
                      cd.dev, rd.layer, rd.T, rd.n_l2, rd.badm, rd.badw, rd.badn, rd.bady, rd.bado);
        retire(why);
    }
}

// Put one card's inputs on its own stream and do not wait. Nothing here reads or writes another card's memory - the
// blob, the activation rows, gate|up's output and the answer rows are all this card's - so the order inside the
// stream stays the order the round always had (upload, gate|up, down, answer copy) while the two chains interleave.
void issue_uploads(Card& cd, Round& rd) {
    S& g = s();
    try {
        const size_t job_bytes = (size_t) rd.njobs * sizeof(Job);
        if (cudaMemcpyAsync(cd.bd, cd.bh, offsetof(Blob, gu) + job_bytes, cudaMemcpyHostToDevice, cd.bs) != cudaSuccess)
            rd.err = true;
        if (!rd.err && rd.njobs > 0 &&
            cudaMemcpyAsync(&cd.bd->dn, &cd.bh->dn, job_bytes, cudaMemcpyHostToDevice, cd.bs) != cudaSuccess)
            rd.err = true;
        if (!rd.err && cudaMemcpyAsync(cd.bxq, cd.box->x_q8, (size_t) rd.T * q8_1_bytes(N), cudaMemcpyHostToDevice, cd.bs) !=
                       cudaSuccess)
            rd.err = true;
        // Step 8b-5: the same window's down jobs again, widened into the record layout the addition indexes them as.
        // A third of the bytes of the two above for a round that folds, and nothing at all for one that does not.
        if (!rd.err && g.fold_dec && l2::pf::dec_fold_wanted(rd.layer))
            rd.err = !upload_fold_jobs(cd.bbdn, cd.bhbn, cd.bh->dn, rd.njobs, cd.bs);
    } catch (const std::exception& e) {
        retire(e.what());
        rd.err = true;
        rd.threw = true;
    }
}

// The same round's kernels, which the stream order already puts behind the uploads above, and the answer copy behind
// them. This half is separate from the uploads for one reason: the worker can put a whole round on the device and go
// back to filling the next card on the CPU, so the next card's fill runs behind this card's kernels instead of in
// front of them. A round that never got its uploads in launches nothing - the tier is already off by then.
void issue_kernels(Card& cd, Round& rd) {
    const int Pwin = rd.T * TOPK;   // the rows the kernels index their outputs by: the same convention the cards use
    const size_t out_bytes = (size_t) rd.used * N * sizeof(float);
    try {
        if (!rd.err) {
            // the tier's table for this layer: where this card's slice of each resident expert sits (l2_offload.cu)
            DW gu_e = cd.gu_e[rd.layer], dn_e = cd.dn_e[rd.layer];
            gu_e.ep = cd.ep_gu + (size_t) rd.layer * NEXP;
            dn_e.ep = cd.ep_dn + (size_t) rd.layer * NEXP;
            const int* cnt_dev = &cd.bd->cnt;
            moe_gate_up(gu_e, cd.gu_stride[rd.layer], cd.bd->gu, cnt_dev, Pwin, (const void*) cd.bxq, cd.bgu, cd.bs);
            moe_down(dn_e, cd.dn_stride[rd.layer], cd.bd->dn, cnt_dev, Pwin, cd.bgu, cd.bpart, cd.bs);
            // Step 8b-5: the difference rides these rows before the answer copy takes them down. Behind the GEMM that
            // wrote them, on the same stream, which is what says the addition cannot overtake its own GEMM.
            fold_window(rd.t, rd.layer, rd.used, rd.njobs, cnt_dev, dn_e, cd.bgu, cd.bpart, cd.bh16, cd.bbdn, cd.bs);
            if (cudaMemcpyAsync(cd.box->l2_y_out, cd.bpart, out_bytes, cudaMemcpyDeviceToHost, cd.bs) != cudaSuccess)
                rd.err = true;
        }
    } catch (const std::exception& e) {
        retire(e.what());
        rd.err = true;
        rd.threw = true;
    }
    // The event closes the round even when a copy refused, so the wait below lands at once rather than hanging on a
    // stream that has nothing left in it. A round whose launch threw is not waited on at all: run() skips its sync
    // for the same reason, because the kernel that failed is the one the tier would be waiting for.
    if (!rd.threw && cudaEventRecord(cd.bev, cd.bs) != cudaSuccess) rd.err = true;
}

// Wait for this card's round alone, not for a queue a later round may already be using. The watchdog rides the wait
// for the same reason it rides run()'s sync: a tier that stopped answering has to say so out loud.
bool sync_round(Card& cd) {
    tpopt::WaitGuard guard("the expert tier's decode answer");
    return cudaEventSynchronize(cd.bev) == cudaSuccess;
}

// The round has landed, or refused: the rows it owes, this card's counters, then the counter its merge reads.
// launched is the error a blocking wait would have handed back: a caller that waited on the round itself leaves it to
// be read here, and a caller that polled passes the value it saw, because a poll asks "not yet?" through the same
// flag and must not report its own question as the tier's fault.
void finish_round(int t, Card& cd, unsigned long long cur, Round& rd, cudaError_t launched = cudaGetLastError()) {
    S& g = s();
    if (const cudaError_t kerr = launched; kerr != cudaSuccess) {
        char why[160];
        std::snprintf(why, sizeof why, "a tier kernel reported an error: %s", cudaGetErrorName(kerr));
        retire(why);
        rd.err = true;
    }
    if (rd.err) zero_rows(cd);
    else {
        cd.hits += rd.njobs;
        cd.rows += rd.used;
    }
    ++cd.reqs;
    if (fnx::dec_stats_on()) {
        const long long took = tpopt::now_ns() - rd.t0;
        cd.ms += (double) took / 1e6;
        // the same rule run() follows: a round that reported an error answered with zeros, so it owns no rows here
        fnx::dec_stats_tier(t, took, rd.err ? 0 : rd.njobs, rd.err ? 0 : rd.used);
    } else {
        cd.ms += (double) (tpopt::now_ns() - rd.t0) / 1e6;
    }
    answer(cd, cur);
    if (g.stats && cd.reqs % 512 == 0)
        std::fprintf(stderr, "fnx: l2dec card %d: %ld requests, %ld hits, %ld rows, %.3f ms a request on the tier%c", cd.dev,
                     cd.reqs, cd.hits, cd.rows, cd.ms / (double) cd.reqs, 10);
}

// Both cards of one window at once: each card gets filled and put on the device whole before the worker goes back to
// the next card, so the next card's CPU fill runs behind the first card's kernels; then the rounds are answered in the
// order they land. Answering in landing order is the other half of what the two streams started: the wait used to cost
// the second card a whole round, first because one shared stream made the worker take card 0 from upload to answer
// before card 0's upload could even move, and then because a blocking wait per card held an answer that had landed
// behind the card that was still running. Two kinds of round still keep the one-at-a-time order: a window wider than
// MOE_PRE_H (the down kernel's per-device gather) and a round whose launch threw (the tier is off).
void batch_rounds(const int* pend, const unsigned long long* pcur, const int* pt, int np) {
    S& g = s();
    Round rd[NCARD];
    bool wait_later[NCARD] = {};
    for (int i = 0; i < np; ++i) {
        Card& cd = g.card[pend[i]];
        if (g.dead) {   // the other card's round retired the tier: this one goes back to the cards unanswered
            zero_rows(cd);
            answer(cd, pcur[i]);
            continue;
        }
        fill_round(pend[i], cd, pt[i], rd[i]);
        if (rd[i].bad || rd[i].njobs == 0) {
            answer_short(pend[i], cd, pcur[i], rd[i]);
            continue;
        }
        issue_uploads(cd, rd[i]);
        if (!rd[i].threw) issue_kernels(cd, rd[i]);
        if (rd[i].threw || rd[i].T > MOE_PRE_H) {
            if (!rd[i].threw && !sync_round(cd)) rd[i].err = true;
            finish_round(pend[i], cd, pcur[i], rd[i]);
            continue;
        }
        wait_later[i] = true;
    }
    bool pending = false;
    for (int i = 0; i < np; ++i) pending = pending || wait_later[i];
    if (!pending) return;
    // The rounds that are still going are polled, not waited on one after the other: the worker asks each card's own
    // event and answers the one that has landed, so a ready card never sits behind the card still running. A poll
    // says "not yet" through the last-error flag as well, so every not-ready takes the flag back out and the launch
    // refusals made above - all of which are in by now, since they were made before the first ask - are handed to
    // finish_round as the one value it would have read from a blocking wait. A device fault shows up as the ask's own
    // answer, which is the same thing a failed sync used to report.
    tpopt::WaitGuard guard("the expert tier's decode answer");
    const cudaError_t refused = cudaGetLastError();
    long long spins = 0;
    while (pending) {
        pending = false;
        for (int i = 0; i < np; ++i) {
            if (!wait_later[i]) continue;
            Card& cd = g.card[pend[i]];
            const cudaError_t q = cudaEventQuery(cd.bev);
            const bool landed = q != cudaErrorNotReady;
            (void) cudaGetLastError();
            if (!landed) {
                pending = true;
                continue;
            }
            wait_later[i] = false;
            finish_round(pend[i], cd, pcur[i], rd[i], q == cudaSuccess ? refused : q);
        }
        if (pending) tpopt::backoff(spins);
    }
}

// The tier's worker: one thread, which is enough - the work is the kernels, and they are on the device. Each card's
// round rides its own stream (FNX_L2_DEC_BATCH=1, the default) so the two chains of one window overlap instead of
// queueing behind each other; what belongs to the device rather than to a stream is only in the way above MOE_PRE_H,
// and a window that wide keeps taking one card at a time.
void worker() {
    S& g = s();
    if (cudaSetDevice(g.dev) != cudaSuccess) {
        retire("the tier card could not be made current for its worker");
        return;
    }
    tpopt::HotWait hw;
    while (true) {
        int pend[NCARD], pt[NCARD];
        unsigned long long pcur[NCARD];
        int np = 0;
        for (int t = 0; t < NCARD; ++t) {
            if (!g.card[t].box) continue;   // attached later, while its card was still being built
            const unsigned long long cur = *(volatile const unsigned long long*) &g.card[t].box->l2_req_seq;
            if (cur == g.card[t].last) continue;
            g.card[t].last = cur;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            pend[np] = t;
            pcur[np] = cur;
            // read the window's width here, not later: run() took it between the fence and its first copy, and the
            // card writes a new T into the box as soon as its next layer's router is done with this one
            pt[np] = std::max(1, std::min(MAXT, g.card[t].box->T));
            ++np;
        }
        if (np == 0) {
            tpopt::wait_for_work(g.wake, hw, [&g] {
                for (int t = 0; t < NCARD; ++t) {
                    if (!g.card[t].box) continue;
                    if (*(volatile const unsigned long long*) &g.card[t].box->l2_req_seq != g.card[t].last) return true;
                }
                return false;
            });
            continue;
        }
        hw.reset();
        // One busy window over the whole group, not one per card: a re-lay may not move the arena's rows while any
        // card's round is in flight, and with two cards in flight that spans both of their answer copies.
        if (g.relay) g.busy.store(true, std::memory_order_seq_cst);
        if (g.dead) {
            for (int i = 0; i < np; ++i) {
                zero_rows(g.card[pend[i]]);
                answer(g.card[pend[i]], pcur[i]);
            }
        } else if (g.batch) {
            batch_rounds(pend, pcur, pt, np);
        } else {
            for (int i = 0; i < np; ++i) run(pend[i], pcur[i]);
        }
        if (g.relay) g.busy.store(false, std::memory_order_seq_cst);
    }
}

}  // namespace

// Step 8z M3b (l2_defer.hpp): what open() below will ask the TIER card for, priced without touching CUDA, so
// l2_offload.cu can hold this back BEFORE it cuts the arena. Every term is one of open()'s own cudaMalloc lines -
// the shared window (:775-:778), the per-card expert tables (:824), the per-card batch windows (:889-:892), and the
// folded-window tables (:214-:216) for both - and each is the tier's memory, never a card's and never pinned host
// RAM (the `hblob` / `bh` / `mirror` allocations are host and are not priced here, and the per-card pick map at :918
// lives on the card). Host arithmetic only, so Gate S grades the same sum through l2_defer.hpp with no card in sight.
std::size_t deferred_bytes(const Model& m) {
    if (env_int("FNX_L2_DEC", 1) == 0) return 0;   // the whole path refuses, so it asks nothing
    if (NCARD < 1) return 0;
    if (env_flag("FNX_PF_MOE_Q8")) return 0;   // open() bails before any of these lines
    for (int l = 0; l < NL; ++l)
        if (m.cards[0].L[(size_t) l].gu_e.s.q || m.cards[0].L[(size_t) l].down_e.s.q) return 0;   // split Q8_0 scales: open() bails
    int ffs = 0;
    for (int t = 0; t < NCARD; ++t) {
        const int slice = (int) (m.cards[(size_t) t].ff1 - m.cards[(size_t) t].ff0);
        if (slice <= 0) return 0;   // open() refuses this shape too
        if (slice > ffs) ffs = slice;
    }
    const int cap_want = (int) env_int("FNX_L2_DEC_MAX", 0);
    const int cap = (cap_want > 0 && cap_want < ROWS) ? cap_want : ROWS;

    // one window per card (:854-:857) is asked for because FNX_L2_DEC_BATCH defaults on. A card that cannot pay drops
    // the batch and takes its rounds one at a time -- but it asks BEFORE the tier can fail anywhere else, so it is
    // priced. The folded-window tables (:215-:217) exist only for a run that arms the difference, once for the shared
    // path and once per batch card. The composition lives in l2_defer.hpp, which l2_offload.cu reads before the arena
    // asks for a byte and Gate S's G4 calls with the same arguments.
    const bool batch = env_int("FNX_L2_DEC_BATCH", 1) != 0;
    const bool fold_armed =
        deltafold::dec_window_armed(deltafold::on(), evac::pf_delta_swap(), env_int("FNX_PF_DELTA_FOLD_DEC", 1) != 0);
    const std::size_t fold_one = (std::size_t) ROWS * (size_t) ffs * sizeof(uint16_t) + (std::size_t) cap * sizeof(BigJob);
    return fnx::l2defer::dec_bytes(sizeof(Blob), XQ_BYTES, (std::size_t) ROWS, (std::size_t) ffs, (std::size_t) N,
                                   (std::size_t) NL * (std::size_t) NEXP, NCARD, batch, fold_one, fold_armed);
}

bool open(int card, Model& m, CpuMoeBox* hbox) {
    S& g = s();
    const l2::Ctx& lc = l2::ctx();
    if (!lc.ok) return false;   // no arena at all: silent, and the decode path is exactly what it was before M2b-2
    if (card < 0 || card >= NCARD || !hbox) return false;
    if (g.card[card].box) return g.on;
    if (!g.on) {
        const char* why = nullptr;
        if (env_int("FNX_L2_DEC", 1) == 0) why = "FNX_L2_DEC=0";
        // (tp-opt) NCARD == 1 is a real shape (one L1 card plus the tier card): the pick comes from the arena on the
        // tier, not from a second split card, so a single split card hands itself a pick exactly as two do.
        else if (NCARD < 1) why = "a decode round needs a card to hand a pick to";
        else if (lc.arena == nullptr || lc.at.size() < (size_t) NL * NEXP) why = "the arena holds no experts";
        else if (env_flag("FNX_PF_MOE_Q8"))
            why = "FNX_PF_MOE_Q8: the cards' experts run q8_1, and the arena still holds what the model loaded";
        for (int l = 0; !why && l < NL; ++l)
            if (m.cards[0].L[(size_t) l].gu_e.s.q || m.cards[0].L[(size_t) l].down_e.s.q)
                why = "its experts carry split Q8_0 scales, which the arena copy does not carry";
        int ffs = 0;
        for (int t = 0; t < NCARD && !why; ++t) {
            const int slice = (int) (m.cards[(size_t) t].ff1 - m.cards[(size_t) t].ff0);
            if (slice <= 0) why = "a card has no routed-expert slice (ff1 - ff0)";
            ffs = std::max(ffs, slice);
        }
        const int cap_want = (int) env_int("FNX_L2_DEC_MAX", 0);
        if (!why) g.cap = (cap_want > 0 && cap_want < ROWS) ? cap_want : ROWS;
        if (why) {
            if (card == 0) std::fprintf(stderr, "fnx: l2dec: off: %s%c", why, 10);
            return false;
        }
        g.dev = lc.dev;
        g.ffs = ffs;
        g.stats = env_flag("FNX_L2_DEC_STATS");
        g.trace = env_flag("FNX_L2_DEC_TRACE");
        g.stage = (int) env_int("FNX_L2_DEC_STAGE", 0);
        g.relay = l2::dyn_mode() >= 2;   // step 1 may move arena rows: the worker starts marking its rounds
        if (l2::q2::on()) g.relay = true;   // step 3 trades the same rows between rounds: it needs the mark too
        g.batch = env_int("FNX_L2_DEC_BATCH", 1) != 0;   // 0 = the shared stream, one round at a time, as before
        DevGuard on_tier(g.dev);   // everything below is the tier's memory, until a card's map says otherwise
        bool bad = !on_tier.ok;
        // lane 1: this stream IS the L2 hit maths, so it asks for the greatest priority the driver has
        // (FNX_L2_HIT_PRIORITY; "default" puts it back on the plain queue, byte for byte as before).
        if (!bad && hit_stream_open(reinterpret_cast<void**>(&g.st), "l2dec") < 0) bad = true;
        if (!bad && cudaMalloc((void**) &g.dblob, sizeof(Blob)) != cudaSuccess) bad = true;
        if (!bad && cudaMalloc(&g.xq, XQ_BYTES) != cudaSuccess) bad = true;
        if (!bad && cudaMalloc(&g.gu, (size_t) ROWS * 2 * g.ffs * sizeof(float)) != cudaSuccess) bad = true;
        if (!bad && cudaMalloc(&g.part, (size_t) ROWS * N * sizeof(float)) != cudaSuccess) bad = true;
        if (!bad && cudaHostAlloc((void**) &g.hblob, sizeof(Blob), cudaHostAllocDefault) != cudaSuccess) bad = true;
        // Step 8b-5: a run that armed the difference (FNX_PF_DELTA_FOLD, with FNX_PF_DELTA_FOLD_DEC=0 to keep the
        // prompt-only shape it had until now) also asks for the three small tables a folded decode window needs. A run
        // that never armed it -- every shipping run, the 8010 included -- does not reach this line's allocations at
        // all: the knobs answer off and the bytes on the tier are the bytes they were. Out of room here is not
        // fatal and does not turn the tier off: the fold is dropped and the windows answer as they did a moment ago.
        //
        // Step 8b-5b: the door is the knobs, and never the tier's own answer.  Asking l2::pf::fold_armed() here looked
        // reasonable and was wrong: this open() runs at engine.cu:888, inside the per-card loop, while the tier is
        // wired later still by engine.cu:1107/1141 -> prefill.cu:1348 -> l2_pf.cu:865-872.  fold_armed() was false at
        // this line for the life of the process, so the three tables below were never opened and the fold never ran:
        // the tier of logs/tmp/s8b12_online added its difference 240 times over a prompt and 0 times over the answer
        // that prompt wrote.  The per-round question stays with the tier -- l2_pf.hpp's dec_fold_wanted() reads
        // fold_on and this layer's counts -- so a tier that refused the fold, for want of room or of a ledger, keeps
        // the shape it had and costs a decode round one bool.
        g.fold_dec = deltafold::dec_window_armed(deltafold::on(), evac::pf_delta_swap(),
                                                 env_int("FNX_PF_DELTA_FOLD_DEC", 1) != 0);
        if (g.fold_dec && !open_fold_tables(&g.h16, &g.hbjn, &g.fbdn)) {
            std::fprintf(stderr, "fnx: l2dec: fold off: no room on the tier for a window's difference%c", 10);
            g.fold_dec = false;
        }
        // Said once per process, and only for a run that armed it: whoever reads a boot log can tell without waiting
        // for a counter whether this process has a difference to add over a decode answer at all.  Off is silent,
        // which is what the 8010's log has always been.
        if (g.fold_dec)
            std::fprintf(stderr, "fnx: l2dec: fold armed: a decode window adds this tier's difference over its down"
                                 " answer (the tier is wired after this open, so every round asks it again)%c", 10);
        if (bad) {
            std::fprintf(stderr, "fnx: l2dec: off: no room on the tier card for its decode tables%c", 10);
            return false;
        }
        // one expert table pair per card, on the tier: the arena's layout is [card 0 gate|up | card 0 down | card 1
        // gate|up | ...], so a card's offset is the bytes of the cards before it, and its down starts at the pool's
        // dn_off. The same lines the prompt pass uses (l2_pf.cu:895-916): fill both tables per layer without touching
        // the rows another layer already filled, and upload each table once. One table per card because a card's
        // slice is another card's offset.
        // Filling one shared array and shifting it in place (the first version) shifted the rows of every layer it
        // had already filled: layer 0 ended up 47 gate|up strides and 48 down strides past its own experts, so the
        // tier read the wrong weights, and the NaN that came back was what the two Turing cards faulted on (Xid 31,
        // a write to an unmapped address) one layer later. The bounds check below is why that cannot happen quietly
        // again: every entry of either table has to land inside the arena it came from.
        std::vector<const char*> ht_gu((size_t) NL * NEXP), ht_dn((size_t) NL * NEXP);
        for (int t = 0; t < NCARD && !bad; ++t) {
            for (int q = 0; q < 2 && !bad; ++q) {
                const size_t tb = (size_t) NL * NEXP * sizeof(char*);
                if (cudaMalloc((void**) (q ? &g.card[t].ep_dn : &g.card[t].ep_gu), tb) != cudaSuccess) bad = true;
            }
            if (bad) break;
            for (size_t i = 0; i < (size_t) NL * NEXP; ++i) { ht_gu[i] = nullptr; ht_dn[i] = nullptr; }
            for (int l = 0; l < NL; ++l) {
                const int p = m.cards[(size_t) t].ec.pool_of[l];
                const size_t gs = m.cards[(size_t) t].ec.dn_off[p];
                size_t pre = 0;
                for (int u = 0; u < t; ++u) {
                    const CardW& ow = m.cards[(size_t) u];
                    pre += ow.ec.slot_bytes[ow.ec.pool_of[l]];
                }
                g.card[t].gs[l] = gs;   // relayout() rebuilds these same two numbers without the Model in reach
                g.card[t].pre[l] = pre;
                for (int e = 0; e < NEXP; ++e) {
                    const size_t i = (size_t) l * NEXP + e;
                    if (lc.at[i] < 0) continue;
                    ht_gu[i] = lc.arena + lc.at[i] + pre;
                    ht_dn[i] = ht_gu[i] + gs;
                }
            }
            // neither table may point outside the arena: a stride applied to the wrong layer's rows is caught here,
            // at start-up, rather than as a garbage weight a layer later.
            for (size_t i = 0; i < (size_t) NL * NEXP && !bad; ++i) {
                for (int q = 0; q < 2; ++q) {
                    const char* p = q ? ht_dn[i] : ht_gu[i];
                    if (!p) continue;
                    if (p < lc.arena || p >= lc.arena + lc.bytes) {
                        std::fprintf(stderr, "fnx: l2dec: off: card %d layer %zu expert %zu's %s pointer %p is outside the arena [%p, %p)%c",
                                     t, i / NEXP, i % NEXP, q ? "down" : "gate|up", (const void*) p, (const void*) lc.arena,
                                     (const void*) (lc.arena + lc.bytes), 10);
                        bad = true;
                    }
                }
            }
            for (int q = 0; q < 2 && !bad; ++q) {
                const char** src = q ? ht_dn.data() : ht_gu.data();
                char** dst = q ? (char**) g.card[t].ep_dn : (char**) g.card[t].ep_gu;
                if (cudaMemcpy(dst, src, (size_t) NL * NEXP * sizeof(char*), cudaMemcpyHostToDevice) != cudaSuccess) bad = true;
            }
        }
        if (bad) {
            std::fprintf(stderr, "fnx: l2dec: off: the tier's expert tables would not upload%c", 10);
            return false;
        }
        for (int t = 0; t < NCARD; ++t) {
            for (int l = 0; l < NL; ++l) {
                g.card[t].gu_e[l] = m.cards[(size_t) t].L[(size_t) l].gu_e;
                g.card[t].dn_e[l] = m.cards[(size_t) t].L[(size_t) l].down_e;
                g.card[t].gu_stride[l] = m.cards[(size_t) t].L[(size_t) l].gu_e_stride;
                g.card[t].dn_stride[l] = m.cards[(size_t) t].L[(size_t) l].down_e_stride;
            }
        }
        // Each card's own round, on the tier: its stream, the event that closes a round, and the four tables a round
        // writes. Everything here is the tier's memory, so it sits inside the device guard above. Running out of room
        // is not fatal and does not turn the tier off - the batch is dropped and the cards are taken one at a time on
        // the shared stream, which is the shape this path had before.
        if (g.batch) {
            for (int t = 0; t < NCARD; ++t) {
                Card& cd = g.card[t];
                // Step 8b-5: asked for only by a run that armed the fold (see the shared path above).
                const bool fold_room = !g.fold_dec || open_fold_tables(&cd.bh16, &cd.bhbn, &cd.bbdn);
                const bool ok = cudaStreamCreateWithPriority(&cd.bs, cudaStreamNonBlocking, 0) == cudaSuccess &&
                                cudaEventCreateWithFlags(&cd.bev, cudaEventDisableTiming) == cudaSuccess &&
                                cudaHostAlloc((void**) &cd.bh, sizeof(Blob), cudaHostAllocDefault) == cudaSuccess &&
                                cudaMalloc((void**) &cd.bd, sizeof(Blob)) == cudaSuccess &&
                                cudaMalloc(&cd.bxq, XQ_BYTES) == cudaSuccess &&
                                cudaMalloc(&cd.bgu, (size_t) ROWS * 2 * g.ffs * sizeof(float)) == cudaSuccess &&
                                cudaMalloc(&cd.bpart, (size_t) ROWS * N * sizeof(float)) == cudaSuccess &&
                                // Step 8b-5: the same rule as the shared path above -- asked for only by a run that
                                // armed the fold, and a card that cannot find the room falls back to the shared
                                // stream, which already carries its own three tables.
                                fold_room;
                cd.batch = ok;
                if (!ok) g.batch = false;
            }
            if (!g.batch)
                std::fprintf(stderr, "fnx: l2dec: batch off: no room on the tier for a round per card, taking one at a time%c", 10);
        }
        g.on = true;
        std::fprintf(stderr, "fnx: l2dec: on: card %d (%s): %d experts resident, %d picks a window at most, beside the host worker%c",
                     lc.dev, lc.name.c_str(), lc.experts, g.cap, 10);
    }

    // this card's pick map, in its own memory: one byte per expert, read by its router as it splits the window
    std::vector<char> ht((size_t) NL * NEXP, 0);
    for (size_t i = 0; i < ht.size(); ++i) ht[i] = lc.at[i] >= 0 ? 1 : 0;
    bool bad = false;
    {
        // the map and the stream that clears it both belong to this card: CUDA refuses a handle used from another
        // device, and a clear that never landed would leave the router sending picks to a tier that stopped answering
        // them (the same handle-shape mistake as Phase 14's events)
        DevGuard on_card(m.cards[(size_t) card].dev);
        if (!on_card.ok || cudaStreamCreateWithFlags(&g.card[card].clr, cudaStreamNonBlocking) != cudaSuccess) bad = true;
        else if (cudaMalloc((void**) &g.card[card].map, (size_t) NL * NEXP) != cudaSuccess) bad = true;
        else if (cudaMemcpy(g.card[card].map, ht.data(), (size_t) NL * NEXP, cudaMemcpyHostToDevice) != cudaSuccess) bad = true;
    }
    if (bad) {
        std::fprintf(stderr, "fnx: l2dec: off: card %d's pick map would not fit%c", card, 10);
        return false;
    }
    g.card[card].dev = m.cards[(size_t) card].dev;
    g.card[card].box = hbox;   // last: from here the worker may take this card's rounds
    if (!g.started) {
        g.started = true;
        std::thread(worker).detach();
    }
    return true;
}

bool quiescent() {
    S& g = s();
    if (!g.on || g.dead || !g.started) return false;   // no worker to be idle: a re-lay would move rows nobody read
    if (g.relay && g.busy.load(std::memory_order_acquire)) return false;
    for (int t = 0; t < NCARD; ++t) {
        const Card& cd = g.card[t];
        if (!cd.box) continue;
        // the two counters are the worker's own "asked / answered" pair. While they differ, a round is either still
        // running on the tier or has not been picked up yet, and either way its kernels may read the rows a re-lay
        // is about to overwrite. Both are written by other threads, so read them the way the worker reads them.
        const unsigned long long asked = *(volatile const unsigned long long*) &cd.box->l2_req_seq;
        const unsigned long long done = *(volatile const unsigned long long*) &cd.box->l2_done_seq;
        if (asked != done) return false;
    }
    return true;
}

bool park(const int* idx, size_t n) {
    S& g = s();
    if (!g.on || g.dead) return false;
    if (!idx || n == 0) return true;
    std::vector<char> ht((size_t) NL * NEXP, 0);
    for (int t = 0; t < NCARD; ++t) {
        Card& cd = g.card[t];
        if (!cd.map) continue;
        DevGuard on_card(cd.dev);
        if (!on_card.ok || cudaMemcpy(ht.data(), (void*) cd.map, (size_t) NL * NEXP, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "fnx: l2: dyn: swap: off: card %d's pick map would not come down%c", cd.dev, 10);
            return false;
        }
        for (size_t k = 0; k < n; ++k)
            if (idx[k] >= 0 && (size_t) idx[k] < (size_t) NL * NEXP) ht[(size_t) idx[k]] = 0;
        if (cudaMemcpy(cd.map, ht.data(), (size_t) NL * NEXP, cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "fnx: l2: dyn: swap: off: card %d's parked pick map would not go back up%c", cd.dev, 10);
            return false;
        }
    }
    return true;
}

bool relayout() {
    S& g = s();
    if (!g.on || g.dead) return false;
    const l2::Ctx& lc = l2::ctx();
    const size_t nidx = (size_t) NL * NEXP;
    if (!lc.ok || lc.arena == nullptr || lc.at.size() != nidx) return false;
    std::vector<const char*> ht_gu(nidx), ht_dn(nidx);
    std::vector<char> ht(nidx, 0);
    DevGuard on_tier(g.dev);
    if (!on_tier.ok) return false;
    bool bad = false;
    // each card's two tables, from the same two numbers open() used: this card's gate|up sits at the bytes of the
    // cards before it and its down starts at the pool's dn_off. at[] is the only thing that changed, so rebuilding
    // the whole table is both the simplest and the least error-prone way to publish a re-lay.
    for (int t = 0; t < NCARD && !bad; ++t) {
        Card& cd = g.card[t];
        if (!cd.ep_gu || !cd.ep_dn) continue;
        for (size_t i = 0; i < nidx; ++i) {
            ht_gu[i] = nullptr;
            ht_dn[i] = nullptr;
        }
        for (int l = 0; l < NL; ++l) {
            const size_t gs = cd.gs[l], pre = cd.pre[l];
            for (int e = 0; e < NEXP; ++e) {
                const size_t i = (size_t) l * NEXP + e;
                if (lc.at[i] < 0) continue;
                ht_gu[i] = lc.arena + (size_t) lc.at[i] + pre;
                ht_dn[i] = ht_gu[i] + gs;
            }
        }
        // the same bounds check open() does at startup, here at every re-lay: an arena offset that belonged to a
        // different layout would come back as an illegal access on a card a layer later, which is how Xid 31 starts
        for (size_t i = 0; i < nidx && !bad; ++i) {
            for (int q = 0; q < 2; ++q) {
                const char* p = q ? ht_dn[i] : ht_gu[i];
                if (!p) continue;
                if (p < lc.arena || p >= lc.arena + lc.bytes) {
                    std::fprintf(stderr,
                                 "fnx: l2: dyn: swap: off: card %d layer %zu expert %zu's %s pointer %p is outside the "
                                 "arena [%p, %p)%c",
                                 cd.dev, i / NEXP, i % NEXP, q ? "down" : "gate|up", (const void*) p,
                                 (const void*) lc.arena, (const void*) (lc.arena + lc.bytes), 10);
                    bad = true;
                }
            }
        }
        for (int q = 0; q < 2 && !bad; ++q) {
            const char** src = q ? ht_dn.data() : ht_gu.data();
            char** dst = q ? (char**) cd.ep_dn : (char**) cd.ep_gu;
            if (cudaMemcpy(dst, src, nidx * sizeof(char*), cudaMemcpyHostToDevice) != cudaSuccess) bad = true;
        }
    }
    if (bad) return false;
    // the maps go up last, and whole: relayout() is also the undo of park(), so an entry at[] still covers comes
    // back to 1 here. A card that starts sending picks to an expert always finds its row already in the table.
    for (size_t i = 0; i < nidx; ++i) ht[i] = lc.at[i] >= 0 ? 1 : 0;
    for (int t = 0; t < NCARD && !bad; ++t) {
        Card& cd = g.card[t];
        if (!cd.map) continue;
        DevGuard on_card(cd.dev);
        if (!on_card.ok || cudaMemcpy(cd.map, ht.data(), nidx, cudaMemcpyHostToDevice) != cudaSuccess) bad = true;
    }
    return !bad;
}

// the entries a trade named, in range, sorted and without repeats, so patch_rows() and patch_map() can walk them as
// runs of neighbours. An out-of-range entry is a caller that traded something this tier never held: it is dropped
// here, and the same bound the whole-table paths check keeps the rest honest.
static std::vector<int> trade_entries(const int* idx, size_t n) {
    const size_t nidx = (size_t) NL * NEXP;
    std::vector<int> es;
    es.reserve(n);
    for (size_t u = 0; u < n; ++u) {
        const int i = idx[u];
        if (i >= 0 && (size_t) i < nidx) es.push_back(i);
    }
    std::sort(es.begin(), es.end());
    es.erase(std::unique(es.begin(), es.end()), es.end());
    return es;
}

// the shared start of both patches: same guards, same card, same tier. False means the caller keeps its own book as
// it was; nothing here has been uploaded yet.
static bool patch_guard(S& g, int card, const std::vector<int>& es) {
    if (!g.on || g.dead) return false;
    if (card < 0 || card >= NCARD) return false;
    const l2::Ctx& lc = l2::ctx();
    if (!lc.ok || lc.arena == nullptr || lc.at.size() != (size_t) NL * NEXP) return false;
    return !es.empty();
}

bool patch_rows(int card, const int* idx, size_t n) {
    if (n == 0 || idx == nullptr) return true;
    S& g = s();
    const std::vector<int> es = trade_entries(idx, n);
    if (!patch_guard(g, card, es)) return false;
    Card& cd = g.card[card];
    if (!cd.ep_gu || !cd.ep_dn) return true;   // this card never had tables: there is nothing to re-point
    const l2::Ctx& lc = l2::ctx();
    DevGuard on_tier(g.dev);
    if (!on_tier.ok) return false;
    std::vector<const char*> ht_gu, ht_dn;
    for (size_t a = 0; a < es.size(); ++a) {
        size_t b = a + 1;
        while (b < es.size() && es[b] == es[b - 1] + 1) ++b;
        const size_t len = b - a;
        ht_gu.resize(len);
        ht_dn.resize(len);
        for (size_t u = 0; u < len; ++u) {
            const int i = es[a + u], l = i / NEXP;
            const char* p = lc.at[(size_t) i] >= 0 ? lc.arena + (size_t) lc.at[(size_t) i] + cd.pre[l] : nullptr;
            const char* q = p ? p + cd.gs[l] : nullptr;
            // the same bounds check relayout() does: an offset from a layout that no longer exists would come back as
            // an illegal access on a card a layer later, and here it would cost a published trade to notice it
            if ((p && (p < lc.arena || p >= lc.arena + lc.bytes)) ||
                (q && (q < lc.arena || q >= lc.arena + lc.bytes)))
                return false;
            ht_gu[u] = p;
            ht_dn[u] = q;
        }
        for (int q = 0; q < 2; ++q) {
            const char** src = q ? ht_dn.data() : ht_gu.data();
            char** dst = q ? (char**) cd.ep_dn : (char**) cd.ep_gu;
            if (cudaMemcpy(dst + es[a], src, len * sizeof(char*), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        }
        a = b - 1;
    }
    return true;
}

bool patch_map(int card, const int* idx, size_t n) {
    if (n == 0 || idx == nullptr) return true;
    S& g = s();
    const std::vector<int> es = trade_entries(idx, n);
    if (!patch_guard(g, card, es)) return false;
    Card& cd = g.card[card];
    if (!cd.map) return true;   // this card never had a map: there is nothing to re-point
    const l2::Ctx& lc = l2::ctx();
    std::vector<char> ht;
    for (size_t a = 0; a < es.size(); ++a) {
        size_t b = a + 1;
        while (b < es.size() && es[b] == es[b - 1] + 1) ++b;
        const size_t len = b - a;
        ht.resize(len);
        for (size_t u = 0; u < len; ++u) ht[u] = lc.at[(size_t) es[a + u]] >= 0 ? 1 : 0;
        DevGuard on_card(cd.dev);
        if (!on_card.ok ||
            cudaMemcpy(cd.map + es[a], ht.data(), len, cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
        a = b - 1;
    }
    return true;
}

bool host_idle() {
    S& g = s();
    if (!g.on || g.dead || !g.started) return false;   // no worker to be idle: a trade would move rows nobody read
    for (int t = 0; t < NCARD; ++t) {
        const Card& cd = g.card[t];
        if (!cd.box) continue;
        // the host worker's own asked / answered pair, read the way the manager reads it. While the two differ, a
        // window is either still being served from page-locked RAM or has not been picked up, and either way its
        // worker may be reading the very row a trade is about to hand over.
        const CpuMoeBox* hb = cd.box;
        const unsigned long long asked = *(volatile const unsigned long long*) &hb->req_seq;
        const unsigned long long done = *(volatile const unsigned long long*) &hb->done_seq;
        if (asked != done) return false;
    }
    return true;
}

const char* map(int card) { return card >= 0 && card < NCARD ? s().card[card].map : nullptr; }

int cap() { return s().on ? s().cap : 0; }

tpopt::WaitSlot* wake() { return &s().wake; }

}  // namespace dec
}  // namespace l2
}  // namespace fnx
