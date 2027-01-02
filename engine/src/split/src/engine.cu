// The Engine (engine.hpp) for Qwen3.8-Flash-Next: its layers, its embeddings and its expert arena; what both models'
// engines share is engine_common.cu's (engine_parts.hpp).
#include <cstdlib>
#include "engine.hpp"
#include "engine_parts.hpp"
#include "env.hpp"
#include "peer_probe.hpp"
#include "pf_pick.hpp"
#include "l2_dec.hpp"
#include "l2_offload.hpp"
#include "dec_stats.hpp"
#include "dec_prof.hpp"
#include "l2_sim_trace.hpp"
#include "load_trace.hpp"
#include "zero_boot.hpp"
#include "l2_naturalize.hpp"   // the graduation's ledger: which organ takes which seat, and what "quiet" has to mean
#include "l3_cow.hpp"        // Step 8z Phase O2: FNX_L3_COW_MIB, and the quiet boundary a revised row lands on
#include "l2_banks.hpp"      // ... and the arena seat a revised row already occupies (fnx::l2::banks::seat_ptr)
#include "delta_decode.hpp"   // Step 2b: the three tags that add themselves onto a base, one row at a time
#include "delta_fold.hpp"   // Step 3a: which of those rows a prompt pass may answer in two pieces instead of one
#include "l2_evac_book.hpp"   // FNX_PF_DELTA_SWAP: which rows a difference could bring in place of the whole row
#include "l2_pf.hpp"          // Step 8b-3: handing the tier's fold registry back, so a ledger can be re-read live
#include "l4_bank.hpp"      // FNX_L4_BANK_FILL: the arena rows this ledger says a cut bank holds (src/l4_bank.hpp)
#include "l4_catalog.hpp"   // FNX_L4_CATALOG: which ledger says where a row's bytes sleep, and what a route may reach
#include "warm_pass.hpp"   // the detached host workers read the warm-up here, not through Engine::warming_

#include <cuda_runtime.h>
#ifndef _WIN32
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#if FNX_HIP
#include "hip/peer.h"
#endif
#include "hip/rccl.h"
#include "../../dsv41/ds4_gguf_cpu.hpp"
#include "../../tpopt/tp_opt.hpp"
#include "../../tpopt/tp_peer.hpp"
#include <atomic>

namespace fnx {

// FNX_ZERO_BOOT: until something asks, an expert's bytes live only in the model's own file. This cuts one row out of
// that mapping into the layer's page-locked cold pool (src/l3_pool.hpp) and hands the pair over pinned; the caller
// owns the reference until it releases it, so the bytes cannot be handed to somebody else mid-read. `must` is what a
// reader with no other way to answer its question passes -- the host MoE worker and the prompt pass: they wait for
// whichever builder got there first instead of accepting "later", so a required expert can never be quietly dropped.
// Null is the answer only when the row genuinely cannot be had (no pool for this layer, the pool refused, the source
// cannot answer); the caller then says so out loud rather than answering with a silent zero.
// Off, nothing calls this: every pair a reader can ask about was page-locked at load.
fnx::l3::Pool* cold_pair(const CardW& w, int l, int e, bool must, const char** gu, const char** dn, bool* built = nullptr) {
    if (gu) *gu = nullptr;
    if (dn) *dn = nullptr;
    if (l < 0 || l >= NL || e < 0 || e >= NEXP) return nullptr;
    if ((size_t) l >= w.cold_pool.size() || !w.cold_pool[(size_t) l]) return nullptr;
    const ColdPool* cp = w.cold_pool[(size_t) l].get();
    if (!cp->pool || !cp->geo.ok) return nullptr;
    const char* row = nullptr;
    if (cp->pool->ensure(e, &row, must, built) != fnx::l3::OK || !row) return nullptr;
    // The row is only an answer if it is laid out the way this card's readers read one: gate|up first, then the down
    // slice at the offset the layer's own stride says. That is the same test l2_pf.cu makes before it streams a file
    // row into a tier slot; here it guards the host MoE worker (which splits the row at gu_e_stride / 2), the arena
    // refill and the idle refill. A geometry that disagrees hands back weights arranged somewhere else, which is a
    // wrong answer rather than a missing one, so the row is given straight back and the caller says so out loud.
    const LayerW& LW = w.L[(size_t) l];
    if (cp->geo.gs != LW.gu_e_stride || cp->geo.gs + cp->geo.ds != LW.gu_e_stride + LW.down_e_stride) {
        cp->pool->release(e);  // looked at, not read: the pool may hand the row to somebody else
        static int mismatch_said = 0;
        if (mismatch_said < 3) {
            ++mismatch_said;
            std::fprintf(stderr, "fnx: zero boot: layer %d keeps its experts off the cold pool: the file cuts a row of"
                                 " %llu + %llu bytes and this card reads %llu + %llu\n", l,
                         (unsigned long long) cp->geo.gs, (unsigned long long) cp->geo.ds,
                         (unsigned long long) LW.gu_e_stride, (unsigned long long) LW.down_e_stride);
        }
        return nullptr;
    }
    if (gu) *gu = row;
    if (dn) *dn = row + cp->geo.gs;  // the row's down slice, exactly as the loader laid one out
    return cp->pool.get();
}

// Step 8z D-1 (FNX_L3_FAST_PIN, on): one pinned cold row, held by one CPU Hybrid TP worker for the whole round.
//
// gate|up and down are the SAME row of the SAME expert, and cold_pair() is what hands them over as one pair -- yet
// before this, a worker took its reference in phase 1, handed it straight back, and asked for that same row a second
// time in phase 2. On a pool whose bound is smaller than one round's fan-out that second ask is a second cut out of
// the model's file: the 8010 grow run of 2026-12-31 measured FNX_L3_CAP_MIB=4096 at one ~85 MiB slice = ~83 rows a
// layer per card while a decode round asks for ~92 (logs/tmp/s8z_post_b1b4_gap_audit.md), so a row released at the
// end of phase 1 was the very row pick_victim_locked() offered up, and l3_pool's own line showed 1,389,651 built
// against 1,389,651 dropped in a single look. Holding it across the barrier instead is the same row, the same
// addresses, and no file read at all.
//
// Why holding it is safe:
//   * the number of rows held at once does not grow. One worker holds at most one row at any moment, which is what
//     phase 1 already means; the barrier between the two phases cannot push the held count above the worker count,
//     so a pool that could answer phase 1 can answer phase 2;
//   * no wait can cycle. A mandatory ask sleeps on the builder of the row it wants, and a builder fills OUTSIDE the
//     pool lock and needs no other row to finish -- it never asks this worker to give anything back;
//   * the reference is handed back before p2_done is counted, so by the time the manager moves on the pool is exactly
//     as unheld as it was between rounds before this change;
//   * the destructor is the net: an expert the file cannot answer, a `continue` past a bad index, or a throw on the
//     way out all leave no reference behind.
//
// FNX_L3_FAST_PIN=0 puts every reference back exactly where the old code put it (after the slice that read it), and
// with FNX_ZERO_BOOT off nothing here is reached at all: cold_pair() has no caller.
struct ColdRowHold {
    fnx::l3::Pool* pool = nullptr;
    int l = -1, e = -1;
    const char* gu = nullptr;
    const char* dn = nullptr;
    bool built = false;  // did THIS call cut this row out of the file, or was it already here?
    ColdRowHold() = default;  // declaring the copy operations below would otherwise take the default one away
    ~ColdRowHold() { give_back(); }
    ColdRowHold(const ColdRowHold&) = delete;
    ColdRowHold& operator=(const ColdRowHold&) = delete;
    void give_back() {
        if (pool && e >= 0) pool->release(e);  // keep=true: where the row goes next is the pool's decision
        pool = nullptr;
        l = -1;
        e = -1;
        gu = nullptr;
        dn = nullptr;
        built = false;
    }
    bool holds(int nl, int ne) const { return pool != nullptr && l == nl && e == ne; }
    // the row for (nl, ne), pinned: the one it already holds if that is the same row, otherwise the old one back and
    // this one asked for. false only when the row genuinely cannot be had, in which case nothing is held.
    bool ask(const CardW& w, int nl, int ne) {
        if (holds(nl, ne)) {
            built = false;  // the row was cut once, by whoever asked first; a reuse never counts a second read
            return true;
        }
        give_back();
        gu = dn = nullptr;
        pool = cold_pair(w, nl, ne, true, &gu, &dn, &built);
        if (!pool) {
            l = -1;
            e = -1;
            gu = nullptr;
            dn = nullptr;
            built = false;
            return false;
        }
        l = nl;
        e = ne;
        return true;
    }
};

// Where an expert's bytes are right now, for a copy into a slot: the pair the loader page-locked, or -- under
// FNX_ZERO_BOOT, which never made one -- the row this call cuts out of the file. Returns the cold pool that holds the
// row when it answered from there, so the caller releases it the moment its copies are done; null when the answer is
// the loader's own pair, whose lifetime is the process. A row still being built is taken as "not now": a seat offered
// to the pool's readers is better left empty and filled at the next look than held open waiting.
fnx::l3::Pool* expert_body(const CardW& w, int i, const char** gu, const char** dn) {
    if (gu) *gu = nullptr;
    if (dn) *dn = nullptr;
    if (i < 0 || i >= NL * NEXP) return nullptr;
    const char* host_gu = w.ec_host_gu[(size_t) i];
    const char* host_dn = w.ec_host_dn[(size_t) i];
    if (host_gu && host_dn) {
        if (gu) *gu = host_gu;
        if (dn) *dn = host_dn;
        return nullptr;
    }
    if (!fnx::zero_boot()) return nullptr;  // off, a missing pair means this expert has no body at all
    return cold_pair(w, i / NEXP, i % NEXP, false, gu, dn);
}

// ---------------------------------------------------------------- Step 8z generalized M2: the fill scratch
//
// FNX_ZB_FILL_SCRATCH (default 1, zero boot only): a cold row that is not in the pool yet is cut straight into the
// card's own pinned ring instead of into the pool. The two seats this feeds -- arena_refill and zero_hydrate --
// release what they copy with keep=false (PR #27, engine.cu:1541-1550 and :1796), so for this road the pool was a
// toll: the 2026-12-31 grow boot read 27,942 rows into a 4,096 MiB bound and was refused 73,999 times by a builder
// that was itself a refill row, while the decode's own asks found 3,422 of ~37,000 rows
// (logs/tmp/s8z_tier1_ple_oculink_probe.txt). The ring cuts the same bytes from the same mapping and leaves the
// bound to the readers that keep what they cut.
//
// Three answers, in the order they are cheap:
//   1. the pair the loader page-locked, exactly as expert_body() has always answered it -- classic stops here, and
//      under FNX_ZERO_BOOT=0 nothing below is reached at all;
//   2. a row the pool already holds READY, borrowed with peek() rather than ensure(): it is page-locked, and a
//      reference costs no file read. Those looks now count in the pool's own peek line, which is honest -- they are
//      looks the pool answers -- and is the number the seat-fill counters below report as reuse;
//   3. nobody holds it: cut it into the ring, with no pool ask at all.
//
// The answer comes back the same way expert_body()'s does -- the pool that owns a borrowed row, or null when the
// bytes are the loader's pair or the ring's own slot. A ring slot is *reserved* here; the caller publishes it when
// it queues the copy (zero_hydrate) or gives it back the moment its synchronous copy returns (arena_refill). That
// distinction is the whole DMA-lifetime rule: 1,024 rows x 2 cards of cudaMemcpyAsync are in flight at once, so a
// single-row scratch would be overwritten before the card had read it.
//
// `*slot` answers the slot number when the bytes came out of the ring, and fnx::fill::kNoSlot otherwise. Nothing
// was written and nothing was reserved when the answer is null.
static bool zb_fill_scratch_on() {
    static const bool v = fnx::zero_boot() && env_int("FNX_ZB_FILL_SCRATCH", 1) != 0;
    return v;
}

// The drain the ring asks for when every slot is somebody's unread transfer. It has to name the card: zero_hydrate
// switches devices inside its own loop (engine.cu:1770), and stream 0 belongs to whichever one is current. Restoring
// the previous device keeps a wrap-around sync from moving the caller's ground under its next call. It never throws:
// a real failure shows up on the copy that queued it, where the engine's own ck() can say which seat was to blame.
static void fill_scratch_drain(void* user) {
    const int dev = (int) (intptr_t) user;
    int prev = 0;
    if (cudaGetDevice(&prev) != cudaSuccess) prev = dev;
    cudaSetDevice(dev);
    cudaStreamSynchronize((cudaStream_t) 0);
    if (prev != dev) cudaSetDevice(prev);
}

fnx::l3::Pool* expert_body_fill(fnx::fill::Arena& ar, bool scratch_on, const CardW& w, int i, const char** gu,
                                const char** dn, int* slot) {
    if (gu) *gu = nullptr;
    if (dn) *dn = nullptr;
    if (slot) *slot = fnx::fill::kNoSlot;
    if (i < 0 || i >= NL * NEXP) return nullptr;
    const char* host_gu = w.ec_host_gu[(size_t) i];
    const char* host_dn = w.ec_host_dn[(size_t) i];
    if (host_gu && host_dn) {
        if (gu) *gu = host_gu;
        if (dn) *dn = host_dn;
        return nullptr;   // the loader's pair: its lifetime is the process, and no reference is anybody's to give
    }
    if (!fnx::zero_boot()) return nullptr;   // off, a missing pair means this expert has no body at all
    const int l = i / NEXP, e = i % NEXP;
    if ((size_t) l >= w.cold_pool.size() || !w.cold_pool[(size_t) l]) return nullptr;
    const ColdPool* cp = w.cold_pool[(size_t) l].get();
    if (cp == nullptr || !cp->pool || !cp->geo.ok) return nullptr;
    // no ring, or the switch off: expert_body() is the function every build until now called, word for word, and the
    // retreat knob's whole promise is that this is exactly what a run gets back
    if (!scratch_on || !ar.open_()) return expert_body(w, i, gu, dn);
    // A row is only an answer laid out the way this card reads one -- the same test cold_pair() runs (engine.cu:70-88),
    // because a geometry that disagrees hands back weights arranged somewhere else, which is a wrong answer rather
    // than a missing one. cold_pair() still says so out loud for the road that goes through it.
    const LayerW& LW = w.L[(size_t) l];
    if (cp->geo.gs != LW.gu_e_stride || cp->geo.gs + cp->geo.ds != LW.gu_e_stride + LW.down_e_stride) return nullptr;
    const char* row = nullptr;
    if (cp->pool->peek(e, &row) == fnx::l3::OK && row) {
        if (gu) *gu = row;
        if (dn) *dn = row + cp->geo.gs;   // the row's down slice, exactly as the loader laid one out
        return cp->pool.get();
    }
    const int s = ar.take();
    if (s >= 0) {
        char* at = ar.buf(s);
        if (fnx::expert_fill::fill_row_split(cp->geo, (long long) e, at, at + cp->geo.gs)) {
            if (gu) *gu = at;
            if (dn) *dn = at + cp->geo.gs;
            if (slot) *slot = s;
            return nullptr;
        }
        ar.give_back(s);   // this row's bytes are not the mapping's to cut (a .bank128 geo answers whole rows): free
    }
    // Nothing in the ring answered, and the seat is still worth filling: expert_body() is the road every build until
    // now ran -- it asks the pool, which can read a bank-backed row and can wait for a builder -- and losing a seat
    // the old code could fill is a regression, not a speed-up. A ring full of unread transfers lands here too, which
    // is why the ring is sized to one hydrate batch (fill_scratch_open) rather than to a handful of rows.
    return expert_body(w, i, gu, dn);
}

// One kernel, one word: it writes the last word of the mapped page-locked CpuMoeBox. A card that cannot reach the
// tail of that mapping says so here, at start-up and under its own stage name, instead of a second later inside the
// first verify window (both Turing cards' Xid 31 FAULT_PDE ACCESS_TYPE_VIRT_WRITE could only be told apart by which
// writer and which word they touched). One launch and one sync per card, before anything is captured.
__global__ void k_box_tail(float* last) { *last = 1.0f; }

// FNX_ST2_PRIO: whose queue the window's deferred L1 cache copies ride beside the head - "high", "default" or "low",
// high when unset. A name the parser cannot read is a setting someone typed wrong, so it stops the start-up naming
// the variable and the value, the way every other FNX_ setting does (env.hpp).
inline int st2_prio_choice() {
    const char* v = std::getenv("FNX_ST2_PRIO");
    if (!v) return 0;
    char name[16] = {0};
    size_t n = 0;
    for (; v[n] != '\0' && n + 1 < sizeof(name); ++n)
        name[n] = (v[n] >= 'A' && v[n] <= 'Z') ? (char) (v[n] - 'A') : v[n];
    if (std::strcmp(name, "high") == 0) return 0;
    if (std::strcmp(name, "default") == 0) return 1;
    if (std::strcmp(name, "low") == 0) return 2;
    throw std::runtime_error(std::string("FNX_ST2_PRIO: '") + v + "' is not high, default or low");
}

// FNX_QKVZ_FUSE=0 puts the second matrix back on its own launch on the second stream; unset (the default) keeps the
// two matrices in the one launch. Nothing is chosen by a model's width here: the fused launch does the same sums in
// the same order as the two separate ones (dense.cuh), so the flag only moves work between two queues. It exists so
// a card that prefers the split can say so without a rebuild.
inline bool qkvz_fuse_on() {
    static const bool v = env_int("FNX_QKVZ_FUSE", 1) != 0;
    return v;
}

// FNX_ATTN_QKV_FUSE=1 lets a window's q / k / v share one launch at the row counts q8s_gemv itself picks its rows
// per warp by, instead of only at the count the fused launch was first compiled for; unset (the default) keeps the
// gate exactly where every build until now had it. Nothing here is a model's width: the fused launch does the same
// sums in the same order as the three separate ones (dense.cuh), a lower gate only moves the same three matrices
// into one kernel, and a shape under both gates keeps the three launches it has always had.
inline bool qkv_fuse_on() {
    static const bool v = env_int("FNX_ATTN_QKV_FUSE", 0) != 0;
    return v;
}

// FNX_L3_GU_STEP / FNX_L3_DN_STEP: how wide a chunk of an absent expert one host worker takes - gate/up rows for
// the first, down columns for the second. The two are work splitters, not part of the answer: gate/up runs one
// independent dot product per row (engine/src/dsv41/ds4_gg_cpu.cpp, dots() walks [r0,r1) calling vec_dot per row)
// and down is handed an absolute column range and writes exactly that, so every row of the answer is computed the
// same way no matter where the chunk boundaries fall, and a wider or narrower chunk moves the same sums between
// threads instead of changing them. A window measured the two narrow widths below the fastest of the ones tried: cut
// into many small chunks an expert hands a task to every worker thread, while a wide chunk leaves all but a couple of
// them idle until the widest thread comes back, and the round waits on that one. A width below 1 is a setting someone
// typed wrong, so it stops the start-up naming the variable and the value, the way every other
// FNX_ setting does (env.hpp); a width past the rows this split can ask for is one chunk of nothing, so it is
// clamped there and the clamp says so - a step of 0 would divide the chunk count below.
inline int l3_step(const char* name, int def, int hi) {
    const long long v = env_int(name, def);
    if (v < 1)
        throw std::runtime_error(std::string(name) + ": want a row count from 1 to " + std::to_string(hi) + ", got " + std::to_string(v));
    const int cap = hi < 1 ? def : hi;
    if (v > cap) {
        std::fprintf(stderr, "fnx: %s: %lld rows is past the %d this split covers, taking %d%c", name, v, cap, cap, 10);
        return cap;
    }
    return (int) v;
}

// FNX_L4_CATALOG: the L4 / L5 ledger, read at the engine's own boundary and turned into one absolute table of
// row -> asset (src/l4_catalog.hpp, docs/step4_unified_bank_catalog_design.md 3). Step 4a only *asks* the two
// questions that table answers -- which rows a cut bank would answer, and whether this route may reach them -- and
// prints what it counted. Nothing is seated, copied or refused that a run without the knob would not do: unset or
// empty, the whole path below is one test on a pointer, so the mother ship's GGUF answers every row the way it
// always did.
//
// The state is a function-local object of a class with members, the way nat_state() below holds the graduation's:
// a vector's members are instantiated in this translation unit, so no undefined symbol reaches the link line and no
// archive member (and no cubin nobody launches twice) follows it -- the trap step1 design 5 and step3 design 10.8
// both record. The knob itself stays a `static const char*` inside l4_catalog.hpp for the same reason.
l4cat::Ledger& l4_state() {
    static l4cat::Ledger s;
    return s;
}

// Read every ledger the knob names, once, and after that re-read only one whose size or mtime moved -- the rule
// tier_catalog.hpp keeps at :715: one stat per ledger per boundary, never a rescan. `at` names the boundary in the
// line, so a load line and a naturalize line about one table can be told apart. Off, this is one test and a return:
// no ledger opened, no index read, and not one word said.
int l4_note(const char* at) {
    if (!l4cat::armed()) return 0;
    l4cat::Ledger& L = l4_state();
    // Step 4b and 4c spend this table on rows: the arena fill and the prompt's streamed slot both read the ledger
    // this boundary opened, so it is pointed at it here and nowhere else. The address is a function-local object's,
    // alive for the life of the process, and arm() only takes it when one of the two doors is open -- so a 4a run,
    // and any run with neither FNX_L4_BANK_FILL nor FNX_L4_PF_BANK, hands over nothing and stays a 4a run. Asked by
    // the prompt's door alone, a run that pointed at nothing answered every streamed row from the model's mapping
    // (run/20261223-151018's Run 11b: "l4fill: prefill: 0 row(s) ... refused no entry 0", because no layer had been
    // described and no table handed over, so the ask never even reached the memo).
    l4bank::arm(&L);
    std::string err;
    if (!L.opened()) {
        if (!L.open(NL, NEXP, "", err)) {
            // fail-closed the way the rest of the tree does it: the catalog is what is refused, never the row.
            // Every row keeps answering from the GGUF, and the run says why the ledger did not.
            std::fprintf(stderr, "fnx: l4cat: %s: %s -- every row keeps answering from the original\n",
                         at ? at : "armed", err.c_str());
            return -1;
        }
        L.say(at);
        // Step 4d's line, and only with FNX_DELTA_FROM_CATALOG on: a run that reads seats says one line, a run that
        // also read the difference shelf says two, and a run with the door shut says the first and nothing else.
        L.say_delta(at);
        return 1;
    }
    const int moved = L.refresh(err);
    if (moved != 0) {
        L.say(at);   // moved, or moved and refused: either way the line names what changed
        L.say_delta(at);
    }
    return moved;
}

// May this route reach the bytes this row's ledger names? A row the catalog does not know is not a refusal: it is
// the GGUF read that has always happened, so the answer is yes and the run is the run it always was. Off, this
// never asks the question at all.
inline bool l4_route_ok(long long global_row, unsigned char route, std::string& err) {
    if (!l4cat::armed()) return true;
    l4cat::Ledger& L = l4_state();
    if (!L.opened()) l4_note("naturalize");   // a front end that never reached the load hook still gets its ledger
    // The pages-back promise is part of a batch's request, not of this one: 3.3's correction says a promise does not
    // open a platter, so the answer for a seat or a decode miss is asked without it.
    return L.route_ok(global_row, route, false, err);
}

// Step 8z Phase O2: the two questions the copy-on-write table asks a running engine -- what a card's own routed
// expert row IS, and what each seat's host pair pointed at. Declared here because the ctor binds them a thousand lines
// earlier than the definitions next to Engine::l3_cow(), which is where the model they read is in scope.
namespace {
bool cow_card_facts(void* ctx, int card, int layer, long long expert, fnx::cow::Facts& out, std::string& why);
bool cow_host_pair(void* ctx, int card, int layer, long long expert, const void*& gu, const void*& dn);
}  // namespace

Engine::Engine(Model& m, int max_ctx, int lanes) : m_(m), max_ctx_(std::min(max_ctx, (int) env_int("FNX_MAX_CTX", 32768))) {
    max_ctx = max_ctx_;
    lanes = 1;
    const double t_eng = fnx::load_ms();   // the loadtrace ruler: the engine's own share, from here to the last line of this ctor
    // the 27B build's settings: this Flash-Next engine has none of what they set, so one given is a mistake, not a
    // run of the default
    for (const char* k : {"FNX_PF_SKIP", "FNX_PF_SKIP_CONFIRM", "FNX_PF_SCORE_MIB", "FNX_PF_WINDOWS", "FNX_PF_SCORES",
                          "FNX_KV_PAGES", "FNX_KV_RESERVE_MIB"})
        if (std::getenv(k)) throw std::runtime_error(std::string(k) + " is the 27B's: Flash-Next has nothing it sets");
    // the rotary's scaling (choose_rope, src/rope.hpp): the model's own YaRN, FNX_ROPE_SCALE / FNX_YARN_ORIG_CTX, or
    // both when they agree; set once here, before any graph capture. Positions past what the rotary covers have angles
    // the model never saw, so a context past that is refused here rather than served
    rope_.base = m_.rope_base;
    long long env_orig = 0;
    if (std::getenv("FNX_YARN_ORIG_CTX")) {
        env_orig = env_int("FNX_YARN_ORIG_CTX", 0);
        if (env_orig <= 0 || env_orig > INT32_MAX)
            throw std::runtime_error("FNX_YARN_ORIG_CTX: want a trained context length from 1 to " + std::to_string(INT32_MAX) + ", got " +
                                     std::to_string(env_orig));
    }
    const RopeChoice rc = choose_rope(m_.yarn_factor, m_.yarn_orig, m_.ctx_train, std::getenv("FNX_ROPE_SCALE") ? rope_scale() : -1.0, env_orig);
    if (max_ctx > rc.limit)
        throw std::runtime_error("context " + std::to_string(max_ctx) + " is past the " + std::to_string(rc.limit) + " the rotary covers (" +
                                 (rc.S ? "trained " + std::to_string(rc.orig) + " x YaRN " + std::to_string(rc.S)
                                       : "the model's trained length; FNX_ROPE_SCALE=S (--rope-scale S) covers trained x S") +
                                 ")");
    if (rc.S) {
        rope_ = yarn_rope(m_.rope_base, rc.orig, rc.S, NROT);
        std::fprintf(stderr, "fnx: rope scaling YaRN x%.4f%s: n_ctx_orig %lld, pairs %.0f..%.0f of %d blended, mscale %.4f\n", rc.S,
                     rc.from_model ? " (the model's own)" : "", rc.orig, rope_.c_low, rope_.c_high, NROT / 2, rope_.mscale);
        if (!rc.from_model && max_ctx <= m_.ctx_train)
            std::fprintf(stderr, "fnx: note: context %d is within the trained %d: the scaling changes every position's rotary "
                         "and no length needs it\n", max_ctx, m_.ctx_train);
    }
    attn_i8_set_default(m_.g.iq_experts());   // the int8 prompt attention: on for the IQ3_S-type files, off for the others
    gdn_tc_set_default(!m_.g.iq_experts());   // the tensor-core GDN scan: off for the IQ3_S-type files (NVIDIA builds only compile it in)
    hc1_rows();   // FNX_HC1 checked now, not at the first hc read (inside a graph capture)
    const int extra_pages = (std::max(lanes, 1) - 1) * lane_block_pages();
    // the paged K/V pool: pages for the whole context (one more for the block a position past the last one needs)
    // and the extra lanes' blocks. Int8 rows: the context's pages as many as fit in their f16 bytes (the smallest ratio
    // of the cards': every card has the same pages)
    int ctx_pages = max_ctx / KVP_POS + 2;
    int n_pages = ctx_pages + extra_pages;
    // prompt-path memory per card in MiB, measured (FNX_PF_TIMING "prefill buffers on card", the same for both models on 2 cards), and what must stay free beside the K/V pool: the decode buffers,
    // graphs and cuBLAS workspaces (UD-Q4_K_XL on 2 x 48 GB: 6.5 GB are free after the weights; 8192 x 2 fits but leaves 0.8 GB, 4096 x 4 leaves 2.3 GB)
    constexpr size_t PF_MARGIN_MIB = 2000;
    // the prompt path's chunk and pass. NVIDIA default 8192 rows and 4 chunks a pass (owner 11-03); a card whose free VRAM after the weights cannot hold that beside the K/V pool and
    // the rest (UD-Q4_K_XL on 2 x 48 GB keeps ~12 GB) gets the largest of 8192 x 4, 8192 x 2, 4096 x 4, 4096 x 2 that fits. FNX_PF_ROWS / FNX_PF_PASS set by hand are used as given.
    {
        long long rows = 4096;
        pf_pass_pick_ = 0;
#if !FNX_HIP
        rows = 8192;
        if (!std::getenv("FNX_PF_ROWS") && !std::getenv("FNX_PF_PASS")) {
            size_t free_min = SIZE_MAX, kv_max = 0, arena_max = 0;
            for (int c = 0; c < NCARD; ++c) {
                ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
                size_t fr = 0, tot = 0;
                ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
                // #5496: FNX_ARENA's pool is allocated after this pick (arena_fill); without the arena nothing is taken off (pf_pick.hpp)
                const size_t arena_c = pf_arena_unallocated(m.cards[c].ec, m.arena);
                free_min = std::min(free_min, pf_free_after_arena(fr, arena_c));
                arena_max = std::max(arena_max, arena_c);
                kv_max = std::max(kv_max, (size_t) n_pages * kvp_page(c) * sizeof(uint16_t));
            }
            const size_t margin = kv_max + (PF_MARGIN_MIB << 20);
            const PfPick pick = pf_pick(free_min, margin);
            rows = pick.rows;
            pf_pass_pick_ = pick.pass;
            if ((pick.rows != 8192 || pick.pass != 4) && arena_max == 0)
                std::fprintf(stderr, "fnx: prompt path: %d rows, %d chunks a pass (the cards hold %zu MiB free after the weights, the K/V pool %zu MiB)\n", pick.rows, pick.pass,
                             free_min >> 20, kv_max >> 20);
            else if (pick.rows != 8192 || pick.pass != 4)
                std::fprintf(stderr, "fnx: prompt path: %d rows, %d chunks a pass (the cards hold %zu MiB free after the weights and the arena's slots, the K/V pool %zu MiB, the arena's slots up to %zu MiB)\n",
                             pick.rows, pick.pass, free_min >> 20, kv_max >> 20, arena_max >> 20);
        }
#endif
        rows = 1024;
        pf_pass_pick_ = 2;
        const long long pf_rows = env_int("FNX_PF_ROWS", rows);
        if (pf_rows < MAXT || pf_rows > 8192 || pf_rows % MAXT)
            throw std::runtime_error("FNX_PF_ROWS: a multiple of " + std::to_string(MAXT) + " from " + std::to_string(MAXT) + " to 8192, got " + std::to_string(pf_rows));
        pf_c_ = (int) pf_rows;
    }
    pf_jobs_ = pf_c_ * TOPK / PF_JOB + NEXP;   // jobs of up to PF_JOB pairs per expert, at most
    set_prompt_rows(pf_c_);
    // FNX_PEER (AMD only; hip/peer_policy.hpp has the rules: 0 host exchange, 1 try the peer push, unset the build's default): every directed pair is probed at start
    // (kernel stores into the peer, a full read-back compare on both sides, a flag round trip); any failure leaves the host exchange for the whole run with one line.
    // FNX_PEER_PARTS: 1 the window sums, 2 the attention merge, 3 both (the default)
    bool peer_on = false;
    int peer_parts = 0;
    const double t_p2p = fnx::load_ms();
#if FNX_HIP
    {
        std::vector<int> devs;
        for (int c = 0; c < NCARD; ++c) devs.push_back(m.cards[c].dev);
        const PeerDecision pd = peer_decide(std::getenv("FNX_PEER"), PEER_DEFAULT_ON, [&](std::string& why) { return peer_enable_and_probe(devs, why); });
        if (!pd.line.empty()) std::fprintf(stderr, "fnx: %s\n", pd.line.c_str());
        peer_on = pd.use;
        peer_parts = (int) env_int("FNX_PEER_PARTS", 3);
        if (peer_on) std::fprintf(stderr, "fnx: peer push: %s%s pushed into the peers' memory\n", peer_parts & 1 ? "the window sums " : "", peer_parts & 2 ? "and the attention merge" : "");
        {   // RCCL for the prompt sums: constant RCCL_DEFAULT_ON (off until the screens say otherwise), FNX_PF_RCCL=0/1 overrides
            const RcclDecision rd = rccl_decide(std::getenv("FNX_PF_RCCL"), peer_on, RCCL_DEFAULT_ON, [&](std::string& why) {
                std::shared_ptr<RcclState> st;
                if (!rccl_open(devs, st, why)) return false;
                rccl_ = st;
                return true;
            });
            if (!rd.line.empty()) std::fprintf(stderr, "fnx: %s\n", rd.line.c_str());
            rccl_on_ = rd.use;
        }
        // the prompt chunk sums through the peers' device memory (needs the peer push; RCCL, when it is in use, does the sums instead): FNX_PF_PEER=0 keeps the host exchange
        pf_peer_ = peer_on && !rccl_on_ && env_int("FNX_PF_PEER", 1) != 0;
        if (pf_peer_) std::fprintf(stderr, "fnx: peer push: the prompt chunk sums are pushed into the peers' device memory\n");
    }
    auto pxalloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (hipExtMallocWithFlags(&p, bytes, hipDeviceMallocFinegrained) != hipSuccess) throw std::runtime_error("FNX_PEER: fine-grained device allocation of " + std::to_string(bytes >> 10) + " KiB failed");
        ck(FNX_ZERO_DEV(p, bytes), "peer mailbox clear");
        own_dev(p);
        return p;
    };
#else
    if (NCARD > 1 && env_int("FNX_PEER", 1) != 0) {
        // tpopt::peer_enable asks the question through dlopen: the engine may not name a peer function (the split's own
        // rule, pinned by terminal/tests/split/test_split_engine.py and by the nm check in build_split_cuda.sh), and a set
        // of cards that has no direct path - an RTX 5070 beside an RTX 2080 Ti, or a BAR1 that does not cover the peer -
        // answers "no" here and the engine keeps the host exchange it has always had.
        std::vector<int> peer_devs;
        for (int c = 0; c < NCARD; ++c) peer_devs.push_back(m.cards[c].dev);
        const tpopt::PeerResult pr = tpopt::peer_enable(peer_devs);
        if (pr.ok) {
            peer_on = true;
            peer_parts = (int) env_int("FNX_PEER_PARTS", 3);
            const RcclDecision rd = rccl_decide(std::getenv("FNX_PF_RCCL"), peer_on, true, [&](std::string& why) {
                std::shared_ptr<RcclState> st;
                if (!rccl_open(peer_devs, st, why)) return false;
                rccl_ = st;
                return true;
            });
            if (!rd.line.empty()) std::fprintf(stderr, "fnx: %s\n", rd.line.c_str());
            rccl_on_ = rd.use;
            pf_peer_ = !rccl_on_ && env_int("FNX_PF_PEER", 1) != 0;
            std::fprintf(stderr, "fnx: CUDA NVLink P2P enabled through %s (peer_parts=%d, nccl_on=%d, pf_peer=%d)\n", pr.api.c_str(), peer_parts, (int) rccl_on_,
                         (int) pf_peer_);
        } else {
            std::fprintf(stderr, "fnx: CUDA P2P unavailable (%s): the host exchange is used and the engine starts as before%c", pr.why.c_str(), 10);
        }
    }
    auto pxalloc = [&](size_t bytes) -> void* {
        void* p = nullptr;
        ck(cudaMalloc(&p, bytes), "FNX_PEER: CUDA device allocation failed");
        ck(FNX_ZERO_DEV(p, bytes), "peer mailbox clear");
        own_dev(p);
        return p;
    };
#endif
    fnx::load_phase("engine: P2P / RCCL bring-up", t_p2p);
    const double t_cards = fnx::load_ms();
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m.cards[c];
        CardBuf* b = new CardBuf();
        b->dev = w.dev;
        ck(cudaSetDevice(w.dev), "cudaSetDevice");
        // FNX_DEC_PROF (dec_prof.hpp): the ruler's stamps live in device memory, so they must be allocated before the
        // first graph capture - a cudaMalloc inside one would fail. Off, this call returns at once and keeps nothing.
        dp::alloc(c, w.dev);
        // FNX_HOSTRING: no peer access is ever enabled; the cards exchange through host memory
        ck(cudaStreamCreateWithFlags(&b->st, cudaStreamNonBlocking), "stream");
        own_stream(b->st);
        ck(cudaStreamCreateWithFlags(&b->st2, cudaStreamNonBlocking), "stream");
        own_stream(b->st2);
        // FNX_CACHE_TAIL: the deferred L1 cache copies ride a stream of their own beside the window's head, and they
        // ask for the greatest priority (FNX_ST2_PRIO: high / default / low, high by default). Their grid is a handful
        // of blocks, so what they fight over is the launch and not the card: measured at the least priority the head
        // kept every SM until its own last row and the four blocks started 0.02 ms before it ended, so a 1.51 ms copy
        // was hidden by 0.02 ms. Given the greatest priority they take those few SMs first and the head runs over what
        // is left. Priority stays a hint and never a contract: a driver with no range, a range with no width, a
        // request it refuses, or an operator who asked for the default queue, all get the plain non-blocking stream.
        // st2 itself goes back to the queue it always had - the shared expert and prefill's sends ride it, and their
        // timing must not move whenever the copies' timing does (prefill.cu). Made here, before any graph is captured.
        static const int tail_prio = st2_prio_choice();
        int pri_lo = 0, pri_hi = 0;
        if (tail_prio == 1 || cudaDeviceGetStreamPriorityRange(&pri_lo, &pri_hi) != cudaSuccess || pri_lo == pri_hi
            || cudaStreamCreateWithPriority(&b->st_tail, cudaStreamNonBlocking, tail_prio == 0 ? pri_hi : pri_lo) != cudaSuccess)
            ck(cudaStreamCreateWithFlags(&b->st_tail, cudaStreamNonBlocking), "stream");
        own_stream(b->st_tail);
        ck(cudaEventCreateWithFlags(&b->fork, cudaEventDisableTiming), "event");
        own_event(b->fork);
        ck(cudaEventCreateWithFlags(&b->join, cudaEventDisableTiming), "event");
        own_event(b->join);
        // FNX_CACHE_TAIL: the same shape of fork and join, kept apart from the shared expert's pair so a layer that
        // forks for its shared expert and a window that forks for its cache copies never wait on each other. Made
        // here, before any graph is captured, because an event created inside a capture cannot be waited on by one.
        ck(cudaEventCreateWithFlags(&b->tail_fork, cudaEventDisableTiming), "event");
        own_event(b->tail_fork);
        ck(cudaEventCreateWithFlags(&b->tail_join, cudaEventDisableTiming), "event");
        own_event(b->tail_join);
        ck(cudaEventCreate(&b->ev0), "event");
        own_event(b->ev0);
        ck(cudaEventCreate(&b->ev1), "event");
        own_event(b->ev1);
        const int P = MAXT * TOPK, ffs = w.ff1 - w.ff0;
        b->R = dalloc<float>((size_t) MAXT * D);
        b->mixed = dalloc<float>((size_t) MAXT * N);
        b->bo_a = dalloc<float>((size_t) MAXT * N);
        b->bo_f = dalloc<float>((size_t) MAXT * N);
        b->inj_a = dalloc<float>(MAXT * HC);
        b->inj_f = dalloc<float>(MAXT * HC);
        b->hcs = dalloc<float>(hc_scratch_floats(MAXT));
        if (const int g = hc_prepare(b->hcs); g < hc_blocks())
            std::fprintf(stderr, "fnx: card %d: %d SMs: the hc read runs its %d blocks of work on %d\n", c, g, hc_blocks(), g);
        if (std::getenv("FNX_HC_BAR_WRAP")) {
            const long long n = env_int("FNX_HC_BAR_WRAP", 0);
            if (n <= 0 || n > 0xffffffffLL) throw std::runtime_error("FNX_HC_BAR_WRAP: want a barrier count > 0, got " + std::to_string(n));
            hc_preset_barrier(b->hcs, (unsigned) n);
        }
        b->xq = dalloc<uint8_t>((size_t) P * q8_1_bytes(N));
        b->qkvz = dalloc<float>((size_t) MAXT * (w.conv_ch() + w.nv() * HS));
        b->ab = dalloc<float>((size_t) MAXT * 2 * w.nv());
        b->gdn_scratch = dalloc<float>(gdn_scratch_floats(w.nv()));
        b->qg = dalloc<float>((size_t) MAXT * NQH * 2 * HD);
        b->k = dalloc<float>((size_t) MAXT * NKVH * HD);
        b->v = dalloc<float>((size_t) MAXT * NKVH * HD);
        b->att = dalloc<float>((size_t) MAXT * w.nq * HD);
        b->att_part = dalloc<float>(attn_scratch_floats(w.nq));
        b->logits = dalloc<float>((size_t) MAXT * (NEXP + 1));
        b->topw = dalloc<float>(P);
        b->topi = dalloc<int>(P);
        b->njobs = dalloc<int>(2);
        b->jobs_gu = dalloc<Job>(P + 1);
        b->jobs_dn = dalloc<Job>(P + 1);
        for (int T = 1; T <= MAXT; ++T) {
            Job j{};
            j.w = 0;
            j.n = T;
            for (int t = 0; t < T; ++t) { j.y[t] = t; j.out[t] = t; }
            b->dense[T] = dalloc<Job>(1);
            ck(cudaMemcpy(b->dense[T], &j, sizeof j, cudaMemcpyHostToDevice), "dense job");
        }
        // one row per layer plus the row a layer that still copies inline uses, so every listing the window planned
        // survives until the tail runs beside the head (FNX_CACHE_TAIL, kernels.hpp)
        if (w.ec.n_slots) b->cache_list = dalloc<int>((size_t) (NL + 1) * CACHE_LSTRIDE);
        // FNX_SWAP_EPOCH (swap_epoch.hpp): the one word the plan reads to know whether this window moves experts.
        // It lives on the card so a captured graph can read it without the host touching a node, and it starts at 1 -
        // a window before the controller has anything to say promotes, exactly as it did before the knob existed.
        // Allocated here, in the same place as the listings the copies read, because a cudaMalloc inside a capture
        // fails; a card with no slots has no plan to gate and keeps the null that means "always".
        if (w.ec.n_slots && !m.cards[c].ec.promote_go) {
            m.cards[c].ec.promote_go = dalloc<int>(1);
            const int one = 1;
            ck(cudaMemcpy(m.cards[c].ec.promote_go, &one, sizeof one, cudaMemcpyHostToDevice), "swap epoch flag");
        }
        b->gu = dalloc<float>((size_t) (P + MAXT) * 2 * ffs);
        b->part = dalloc<float>((size_t) (P + MAXT) * N);
        b->sh_gu = dalloc<float>((size_t) MAXT * 2 * ffs);
        b->sh_hq = dalloc<uint8_t>((size_t) MAXT * q8_1_bytes(ffs));
        if (!std::getenv("FNX_NO_TWIN")) {
            // the split twins: xq's rows of n <= N columns sit at r q8_1_bytes(n), so r n < P N
            q8_twin(b->xq, (size_t) P * q8_1_bytes(N), dalloc<int8_t>((size_t) P * N), dalloc<float>((size_t) P * N / 32));
            q8_twin(b->sh_hq, (size_t) MAXT * q8_1_bytes(ffs), dalloc<int8_t>((size_t) MAXT * ffs), dalloc<float>((size_t) MAXT * ffs / 32));
            for (const void* q : {(const void*) b->xq, (const void*) b->sh_hq}) own([q] { q8_untwin(q); });
        }
        b->ple_emb = dalloc<float>((size_t) MAXT * N);
        b->ple_key = dalloc<float>((size_t) 3 * MAXT * D);   // key, then room for gated and normalized rows
        b->ple_val = dalloc<float>((size_t) MAXT * N);
        b->head_logits = dalloc<float>((size_t) MAXT * (w.v1 - w.v0));
        b->best_v = dalloc<float>(MAXT);
        b->best_i = dalloc<int>(MAXT);
        b->am_keys = dalloc<unsigned long long>(MAXT);
        if (c == 0 && env_flag("FNX_PREFETCH_PROBE")) {
            b->probe_logits = dalloc<float>((size_t) MAXT * NEXP);
            b->probe_guess = dalloc<int>((size_t) NL * MAXT * TOPK);
            b->probe_cnt = dalloc<unsigned long long>(7);
        }
        // FNX_L2_DYN reads the same tally for its dry-run (l2_offload.cu's note_route_counts), so asking for the
        // dynamic tier turns the counters on by itself; with the knob off this is exactly the old condition.
        if (c == 0 && (env_flag("FNX_ROUTE_COUNT") || l2::dyn_mode() >= 1)) {
            b->route_cnt = dalloc<unsigned>((size_t) 2 * NL * NEXP);
            ck(cudaMemset(b->route_cnt, 0, (size_t) 2 * NL * NEXP * sizeof(unsigned)), "route counts");
        }
        if (const long long tr = env_int("FNX_ROUTE_TRACE", 0); c == 0 && tr > 0) {
            b->route_trace_cap = (unsigned long long) tr * 1000000ull;
            void* hp = nullptr;   // in mapped host memory: no VRAM for it
            ck(cudaHostAlloc(&hp, b->route_trace_cap * sizeof(unsigned), cudaHostAllocMapped), "route trace");
            own_pinned(hp);
            b->route_trace = (unsigned*) hp;
            b->route_trace_len = dalloc<unsigned long long>(1);
            ck(cudaMemset(b->route_trace_len, 0, sizeof(unsigned long long)), "route trace");
        }
        b->S.assign(NL, nullptr);
        b->chist.assign(NL, nullptr);
        b->snap.assign(NL, nullptr);
        b->hsnap.assign(NL, nullptr);
        b->kc.assign(NL, nullptr);
        b->vc.assign(NL, nullptr);
        b->qsa_ring.assign(NL, nullptr);
        b->qsa_pooled.assign(NL, nullptr);
        b->qsa_y = dalloc<float>((size_t) MAXT * qsa_rows());
        b->qsa_q = dalloc<float>((size_t) MAXT * 512);
        b->qsa_scores = dalloc<float>((size_t) MAXT * (max_ctx / 4));
        b->qsa_cells = dalloc<int>((size_t) MAXT * qsa_maxsel());
        b->qsa_ncells = dalloc<int>(MAXT);
        const size_t snap_floats = (size_t) (MAXT - 1) * w.nv() * HS * HS;
        int n_rec = 0;
        for (int l = 0; l < NL; ++l) n_rec += is_attn(l) ? 0 : 1;
        b->snap_block = dalloc<float>(snap_floats * n_rec);
        b->snap_block_bytes = snap_floats * n_rec * sizeof(float);
        for (int l = 0, k = 0; l < NL; ++l) {
            if (is_attn(l)) {
                b->qsa_ring[l] = dalloc<uint16_t>((size_t) qsa_ring_rows() * 128);
            } else {
                b->S[l] = dalloc<float>((size_t) w.nv() * HS * HS);
                b->chist[l] = dalloc<float>((size_t) 2 * 3 * w.conv_ch());
                b->snap[l] = b->snap_block + snap_floats * k++;
                b->hsnap[l] = dalloc<float>((size_t) MAXT * 3 * w.conv_ch());
            }
        }
        b->ple_hist = dalloc<float>((size_t) 9 * D);
        b->ple_hsnap = dalloc<float>((size_t) MAXT * 9 * D);
        b->ctl = dalloc<int>(2);
        b->ring.card = c;
        // sized for fp32 words (two per pair); fp16 pairs use the first half of each slot row's room
        b->ring.in = peer_on ? (unsigned long long*) pxalloc(ring_in_words(MAXT) * sizeof(unsigned long long)) : hxalloc<unsigned long long>(ring_in_words(MAXT));
        b->ring.ag = peer_on ? (unsigned long long*) pxalloc(ring_ag_words(MAXT) * sizeof(unsigned long long)) : hxalloc<unsigned long long>(ring_ag_words(MAXT));
        b->ring.f32 = ring_f32();
        b->ring.err = dalloc<unsigned>(1);
        b->att_ring.card = c;
        if (peer_on && (peer_parts & 1)) b->ring.pk = pxalloc((size_t) 2 * NCARD * MAXT * (N / 2) * sizeof(unsigned long long));
        b->att_ring.in = peer_on && (peer_parts & 2) ? (unsigned long long*) pxalloc(att_ring_words() * sizeof(unsigned long long))
                                                     : hxalloc<unsigned long long>(att_ring_words());
        b->att_ring.err = b->ring.err;
        if (env_int("FNX_CPU_MOE", 0) != 0 && !w.cpu_host_gu.empty()) {
            CpuMoeBox* hbox = nullptr;
            CpuMoeBox* dbox = nullptr;
            // Portable as well as Mapped: the tier card's worker reads this box's rows and answers into it from its
            // own context (l2_dec.cu), and a mapped allocation without Portable belongs to the card that made it
            // Page-locked memory reaches a card through the driver's own page tables, and those are laid out 2 MiB
            // (one page directory entry) at a time. A request that neither starts on nor rounds to that boundary
            // leaves the end of the struct in an entry of its own, and a kernel write there is an MMU fault rather
            // than a wrong number. M2b-2 grew the box past the first 2 MiB with the tier's lists, and both Turing
            // cards faulted writing it (Xid 31, ACCESS_TYPE_VIRT_WRITE) on the first window. So: whole 2 MiB blocks,
            // aligned to one, plus a block of slack past the end. The struct never needs that slack; it only makes
            // the mapping cover whole entries. The extra block also carries the alignment the raw pointer loses.
            constexpr size_t PDE = (size_t) 2 << 20;
            const size_t box_span = ((sizeof(CpuMoeBox) + PDE - 1) / PDE) * PDE;
            void* box_raw = nullptr;
            const double t_box = fnx::load_ms();
            ck(cudaHostAlloc(&box_raw, box_span + PDE, cudaHostAllocMapped | cudaHostAllocPortable), "cpu_box alloc");
            fnx::load_add("engine: cpu_box cudaHostAlloc (the host expert worker's mailbox)", fnx::load_ms() - t_box,
                          (long long) (box_span + PDE));
            b->cpu_box_raw = box_raw;
            b->cpu_box_bytes = box_span + PDE;
            hbox = (CpuMoeBox*) (((size_t) box_raw + (PDE - 1)) & ~(PDE - 1));
            std::memset(hbox, 0, sizeof(CpuMoeBox));
            ck(cudaHostGetDevicePointer((void**) &dbox, (void*) hbox, 0), "cpu_box dev ptr");
            // ... and prove the tail of that mapping by writing it, so the answer to "does a card own its whole box"
            // comes out at start-up (it costs one launch); the word goes back to zero for the rounds that follow.
            float* tail = nullptr, *tail_host = &hbox->l2_y_out[sizeof(hbox->l2_y_out) / sizeof(float) - 1];
            ck(cudaHostGetDevicePointer((void**) &tail, (void*) tail_host, 0), "cpu_box tail ptr");
            k_box_tail<<<1, 1, 0, b->st>>>(tail);
            ck(cudaStreamSynchronize(b->st), "cpu_box tail poke");
            *tail_host = 0.f;
            std::fprintf(stderr, "fnx: cpu_box: card %d host %p dev %p size %zu mapped %zu, tail poke ok%c", c, (void*) hbox, (void*) dbox,
                         sizeof(CpuMoeBox), box_span + PDE, 10);
            b->cpu_box = hbox;
            b->d_cpu_box = dbox;
            // the workers are barrier-synced, so more of them than the CPUs this box allows (cgroup quota, the affinity
            // mask, and STRATA_TP_CPU_PCT / FNX_CPU_PCT, default 50%) is not faster: it is the same work in more stalls.
            // This block runs once per card, so FNX_CPU_THREADS is read as a whole-process budget and split over the cards
            // (8 wanted on 3 cards is 2+2+2, not 8+8+8=24 inside a budget for 8), and never below one.
            const int n_threads = tpopt::clamp_threads_per_card((int) env_int("FNX_CPU_THREADS", 8), 24, NCARD);
            const int ff_slice = w.ff1 - w.ff0;
            std::vector<strata::ds4::gguf::IqCpu> fmts((size_t) NL);
            std::vector<bool> fmt_ok((size_t) NL, false);
            // the pool below is fixed-size, so what its rows must hold is tied to the model here: a row of ACT_BYTES
            // (one token's N-value activation), a row of FF_FLOATS floats (one expert's ff_slice) and a row of
            // HQ_BYTES (that slice quantized). The asserts say the widest this build's model can ask for still fits;
            // the run-time check below compares against gg_cpu_fmt's real numbers, so another model shape or another
            // quantized activation takes the layers that do not fit back onto the GPU path instead of overflowing.
            constexpr size_t ACT_BYTES_MAX = 65536, FF_FLOATS_MAX = 4096, HQ_BYTES_MAX = 65536;
            static_assert((size_t) FF_CARD_MAX <= FF_FLOATS_MAX, "a shared ff row must hold a card's widest FF slice");
            static_assert(4 * (size_t) N <= ACT_BYTES_MAX, "a shared activation row must hold the widest N-value activation");
            static_assert(4 * (size_t) FF_CARD_MAX <= HQ_BYTES_MAX, "a shared h row must hold the widest FF slice activation");
            static_assert(sizeof(((const CpuMoeBox*) nullptr)->miss_w) / sizeof(int) == (size_t) MAXT * TOPK,
                          "the slot table sizes the box's miss list");
            static_assert(sizeof(((const CpuMoeBox*) nullptr)->l2_w) / sizeof(int) == (size_t) MAXT * TOPK,
                          "the tier's pick list must be as wide as the slot's");
            static_assert(sizeof(((const CpuMoeBox*) nullptr)->x_q8) == (size_t) MAXT * q8_1_bytes(N),
                          "the tier must be handed the card's own activation bytes");
            for (int ll = 0; ll < NL; ++ll) {
                std::string ferr;
                strata::ds4::gguf::IqCpu f;
                if (strata::ds4::gguf::gg_cpu_fmt((int) w.L[(size_t) ll].gu_e.type, (int) w.L[(size_t) ll].down_e.type, N, ff_slice, f, ferr)) {
                    if (f.act_bytes > ACT_BYTES_MAX || f.h_bytes > HQ_BYTES_MAX || (size_t) ff_slice > FF_FLOATS_MAX) {
                        if (c == 0)
                            std::fprintf(stderr,
                                         "fnx: CPU MoE layer %d off: needs act %zu B / ff %d floats / h %zu B, the pool holds "
                                         "%zu / %zu / %zu%c",
                                         ll, f.act_bytes, ff_slice, f.h_bytes, ACT_BYTES_MAX, FF_FLOATS_MAX, HQ_BYTES_MAX, 10);
                    } else {
                        fmts[(size_t) ll] = f;
                        fmt_ok[(size_t) ll] = true;
                    }
                } else if (c == 0 && ll == 0) {
                    std::fprintf(stderr, "fnx: CPU MoE fmt warning: %s%c", ferr.c_str(), 10);
                }
            }
            // the two widths, read once per card here (l3_step above) so the workers, the manager that hands out
            // their tasks and the pool's chunk counts all agree on one number for the whole run. Both say what they
            // took in the line below, which is how a run with a knob set names the chunking it actually used.
            const int gu_step = l3_step("FNX_L3_GU_STEP", 16, ff_slice);
            const int dn_step = l3_step("FNX_L3_DN_STEP", 32, N);
            std::string wait_policy = tpopt::wait_policy_text();
            std::fprintf(stderr, "fnx: card %d CPU Hybrid TP worker started (%d threads, ff_slice=%d, gu_step=%d, dn_step=%d, wait=%s)%c", c,
                         n_threads, ff_slice, gu_step, dn_step, wait_policy.c_str(), 10);
            struct PersistentPool {
                std::atomic<unsigned long long> phase1_id{0};
                std::atomic<unsigned long long> phase2_id{0};
                // rev.14: the two parkable waits. The futex syscall only takes a 32 bit word, so the workers sleep here
                // rather than on the 64 bit phase counters; the manager publishes this slot right after each counter.
                tpopt::WaitSlot p1_slot;
                tpopt::WaitSlot p2_slot;
                std::atomic<int> next_gu_task{0};
                std::atomic<int> next_dn_task{0};
                std::atomic<int> p1_done{0};
                std::atomic<int> p2_done{0};
                // FNX_ZERO_BOOT: how many routed experts this card's host worker was asked about and could not answer
                // because no body has landed in RAM yet. Off, nothing ever increments it.
                std::atomic<long long> host_absent{0};
                // ... and how many it answered properly by cutting the row out of the model's own file on the spot.
                std::atomic<long long> cold_reads{0};
                int total_items = 0;
                int layer = 0;
                int n_miss = 0;
                int T = 1;
                int gu_chunks_per_item = 1;
                int dn_chunks_per_item = 1;
                int slot_offsets[MAXT * TOPK + 1];
                alignas(64) uint8_t shared_act[MAXT][ACT_BYTES_MAX];
                alignas(64) float shared_ff[MAXT * TOPK][FF_FLOATS_MAX];
                alignas(64) uint8_t shared_hq[MAXT * TOPK][HQ_BYTES_MAX];
            };
            auto* ppool = new PersistentPool();
            std::memset(ppool->slot_offsets, 0, sizeof(ppool->slot_offsets));
            for (int tid = 0; tid < n_threads; ++tid) {
                std::thread([hbox, &w, fmts, fmt_ok, ff_slice, ppool, gu_step, dn_step]() {
                    unsigned long long my_p1 = 0;
                    unsigned long long my_p2 = 0;
                    tpopt::HotWait p1_wait;
                    // FNX_MERGE_FP16 (kernels.hpp, the merge_fp16 flag): the card reads these answer rows back as
                    // halves. down is asked for an absolute column range and writes exactly that, so it lands in a
                    // worker's own fp32 row here and the conversion walks out of it - converting into the box in
                    // place would race the neighbouring chunk, whose halves sit inside the floats this chunk has not
                    // read yet.
                    // One row per worker, made once before the first round; the knob cannot move, so neither can this.
                    const bool f16 = merge_fp16();
                    const bool zb_moe = fnx::zero_boot();
                    // Step 8z D-1: may a worker keep the cold row it cut until the round that needed it is done? Read
                    // once here, beside the two switches above, for the same reason they are read here: the knob does
                    // not move while the run does, so neither does this. Off, every reference goes back where the
                    // slice that read it ended, exactly as it always did.
                    const bool l3_hold = zb_moe && fnx::l3::fast_pin();
                    // FNX_ZERO_BOOT, again: a warm-up pass routes experts nobody asked for and throws the answer away,
                    // so under a zero boot the rows it would cut out of the model's file are cut for nothing -- and cut
                    // twice over, because the pool's bound is smaller than one layer's fan-out and the rows the warm-up
                    // pushed through it are the rows the first real request then has to read again. The warm-up answers
                    // with the same zeros a pool that cannot answer answers with, and the run pays for the reads it
                    // needs. (src/warm_pass.hpp; the pass still runs the kernels, which is all it was ever for.)
                    // ... asked once a round, not once a thread. The guard that answers it is held for the span of
                    // Engine::warm_graphs() (engine_common.cu:355), which begins long after these workers were
                    // detached -- read here, where the thread had not started warming yet, it froze to false for the
                    // life of the run and the warm-up bought and threw away every row it routed (h_zb1: 3,006 rows
                    // and 10,241.5 ms of file reads inside a warm-up that was supposed to cost none of them).
                    std::vector<float> row;
                    if (f16) row.resize((size_t) N);
                    while (true) {
                        unsigned long long p1 = ppool->phase1_id.load(std::memory_order_acquire);
                        if (p1 == my_p1) {
                            // Nothing to do yet. rev.13 slept after ~1.1 ms of pausing, and that window fell short of the
                            // real gap: the manager only advances phase1_id on layers that miss (engine.cu:512), so this
                            // wait spans several layers and every miss event paid a ~0.5 ms wake-up. Pure pause reaches
                            // 30.32 ms a round but burns a whole core per idle worker, which is what crossed the CPU quota
                            // (nr_throttled +645). So: pause FNX_TP_HOT_US, then park on the slot - a parked worker costs
                            // ~0.5% of a core and comes back in ~0.01 ms, so the window no longer has to cover the gap.
                            tpopt::wait_for_work(ppool->p1_slot, p1_wait,
                                                 [&] { return ppool->phase1_id.load(std::memory_order_seq_cst) != my_p1; });
                            continue;
                        }
                        p1_wait.reset();
                        my_p1 = p1;
                        // Which pass this round belongs to. The guard (src/warm_pass.hpp) is the warm-up's own depth,
                        // so this has to be read per round: it is one acquire load, it short-circuits to false with
                        // FNX_ZERO_BOOT off exactly as it always did, and it is the only way a worker built before the
                        // warm-up can see a span that starts after it.
                        const bool warm_no_cold = zb_moe && fnx::warm_pass::on();
                        const int l = ppool->layer;
                        const int n_miss = ppool->n_miss;
                        const int total_items = ppool->total_items;
                        const int gu_chunks = ppool->gu_chunks_per_item;
                        const int total_gu_tasks = total_items * gu_chunks;
                        // Step 8z D-1: the one cold row this worker is reading, from the ask in phase 1 through the
                        // ask in phase 2 that needs the same row's other half. It is scoped to the round, and handed
                        // back below before p2_done is counted, so the pool is just as unheld between rounds as it
                        // was before -- and a worker never holds more than one row, which is what it already did.
                        ColdRowHold hold;
                        if (l >= 0 && l < NL && n_miss > 0 && fmt_ok[(size_t) l]) {
                            const auto& fmt = fmts[(size_t) l];
                            const size_t half_gu = w.L[(size_t) l].gu_e_stride / 2;
                            while (true) {
                                int task = ppool->next_gu_task.fetch_add(1, std::memory_order_relaxed);
                                if (task >= total_gu_tasks) break;
                                const int idx = task / gu_chunks;
                                const int c_idx = task % gu_chunks;
                                const int r0 = c_idx * gu_step;
                                const int r1 = std::min(ff_slice, r0 + gu_step);
                                int m = 0;
                                while (m + 1 < n_miss && ppool->slot_offsets[m + 1] <= idx) ++m;
                                const int s = idx - ppool->slot_offsets[m];
                                const int exp_id = hbox->miss_w[m];
                                const int tok_y = hbox->miss_y[m][s];
                                if (exp_id < 0 || exp_id >= NEXP || s < 0 || s >= MAXT || tok_y < 0 || tok_y >= MAXT ||
                                    idx < 0 || idx >= MAXT * TOPK) continue;
                                const size_t g_idx = (size_t) l * NEXP + exp_id;
                                const uint8_t* gate_ptr = (const uint8_t*) w.cpu_host_gu[g_idx];
                                const uint8_t* up_ptr = gate_ptr + half_gu;
                                // gate|up and down are handed over as one pair by whoever owns them (model.cpp writes
                                // both in the same step, l2_banks.cu rewinds both together), so asking for both is the
                                // same answer off -- and under FNX_ZERO_BOOT it is the difference between an expert
                                // that is missing and one that is half here. A missing one is not answered with a
                                // shrug: the file is asked for its row, here, and the answer is the same multiplication
                                // over the same rows. Only when even the file cannot answer does this task write zeros
                                // -- over exactly the rows it owns, because leaving shared_ff as it was would hand the
                                // previous window's activation to this expert, which is a wrong answer rather than a
                                // missing one.
                                const bool here = gate_ptr != nullptr && w.cpu_host_dn[g_idx] != nullptr;
                                // A worker that has to multiply by this expert waits for it: it is one of the two
                                // readers (with the prompt pass) that a BUILDING answer cannot be handed to, since it
                                // has no other way to answer this token.
                                fnx::l3::Pool* pool = nullptr;
                                bool cut = false;   // did this task read the row, or find it already here?
                                if (!here && zb_moe && !warm_no_cold) {
                                    // D-1: a row this worker is still holding for this very layer and expert answers
                                    // without asking again, and a row it is not holding is asked for exactly the way
                                    // it was. `built` rides along and keeps the one-row-one-count rule below honest:
                                    // a reuse never reports a second file read.
                                    if (hold.ask(w, l, exp_id)) {
                                        pool = hold.pool;
                                        gate_ptr = (const uint8_t*) hold.gu;
                                        up_ptr = gate_ptr + half_gu;
                                        cut = hold.built;
                                    }
                                }
                                if (here || pool) {
                                    const void* acts[1] = {ppool->shared_act[tok_y]};
                                    float* ffs[1] = {ppool->shared_ff[idx]};
                                    strata::ds4::gguf::gg_cpu_gate_up(fmt, gate_ptr, up_ptr, acts, 1, ffs, r0, r1, 0.0f);
                                    if (pool) {
                                        // FNX_L3_FAST_PIN off: read, and the page-locked room is the pool's again.
                                        // On, the row stays pinned for the rest of the round -- phase 2 multiplies by
                                        // the down slice of exactly these bytes.
                                        if (!l3_hold) hold.give_back();
                                        // One row, one count. A task is a column slice, and one row answers every slice
                                        // of its expert, so counting tasks reported ~20 reads where one had happened
                                        // (ff_slice / FNX_TP_GU_STEP) and the line became a wall of them.
                                        if (cut) {
                                            const long long n = ppool->cold_reads.fetch_add(1, std::memory_order_relaxed) + 1;
                                            if (n == 1 || n % 4096 == 0)
                                                std::fprintf(stderr, "fnx: card %d CPU Hybrid TP: %lld expert rows read "
                                                             "out of the file, because no copy was in RAM for them%c",
                                                             w.dev, n, 10);
                                        }
                                    }
                                } else if (zb_moe) {
                                    // The zeros are not optional: an answer row this task did not write still holds
                                    // whatever the task before it left there, and the card adds whatever it finds.
                                    std::memset(&ppool->shared_ff[idx][r0], 0, (size_t) (r1 - r0) * sizeof(float));
                                    // Counting them during a warm-up would be honest and useless: that pass has no
                                    // answer to be missing, and the count would drown the real ones.
                                    if (!warm_no_cold) {
                                        const long long n = ppool->host_absent.fetch_add(1, std::memory_order_relaxed) + 1;
                                        if (n == 1 || n % 4096 == 0)
                                            std::fprintf(stderr, "fnx: card %d CPU Hybrid TP: %lld expert rows answered "
                                                                 "zero because neither RAM nor the file could give them%c",
                                                         w.dev, n, 10);
                                    }
                                }
                            }
                        }
                        ppool->p1_done.fetch_add(1, std::memory_order_release);

                        // Wait for Phase 2 (Down projection across all threads): the same park as the phase-1 wait, so
                        // a worker that is done with gate/up hands its CPU back instead of holding a core until the
                        // manager finishes quantizing the intermediate.
                        tpopt::HotWait p2_wait;
                        while (ppool->phase2_id.load(std::memory_order_acquire) == my_p2) {
                            tpopt::wait_for_work(ppool->p2_slot, p2_wait,
                                                 [&] { return ppool->phase2_id.load(std::memory_order_seq_cst) != my_p2; });
                        }
                        my_p2 = ppool->phase2_id.load(std::memory_order_relaxed);
                        const int dn_chunks = ppool->dn_chunks_per_item;
                        const int total_dn_tasks = total_items * dn_chunks;
                        if (l >= 0 && l < NL && n_miss > 0 && fmt_ok[(size_t) l]) {
                            const auto& fmt = fmts[(size_t) l];
                            while (true) {
                                int task = ppool->next_dn_task.fetch_add(1, std::memory_order_relaxed);
                                if (task >= total_dn_tasks) break;
                                const int idx = task / dn_chunks;
                                const int c_idx = task % dn_chunks;
                                const int c0 = c_idx * dn_step;
                                const int c1 = std::min(N, c0 + dn_step);
                                int m = 0;
                                while (m + 1 < n_miss && ppool->slot_offsets[m + 1] <= idx) ++m;
                                const int exp_id = hbox->miss_w[m];
                                if (exp_id < 0 || exp_id >= NEXP || idx < 0 || idx >= MAXT * TOPK) continue;
                                const size_t g_idx = (size_t) l * NEXP + exp_id;
                                const uint8_t* down_ptr = (const uint8_t*) w.cpu_host_dn[g_idx];
                                // the other half of the same pair rule as above. Under FNX_ZERO_BOOT the pair may be
                                // in neither table, in which case the row is cut out of the file beside the phase-1
                                // answer and released as soon as this chunk has been read; the else branch is what is
                                // left when the file cannot answer either, and answers zero in whichever shape the
                                // card is reading.
                                const bool host_pair = down_ptr != nullptr && w.cpu_host_gu[g_idx] != nullptr;
                                fnx::l3::Pool* pool = nullptr;
                                if (!host_pair && zb_moe && !warm_no_cold) {
                                    // D-1, the other half of the pair rule: the row phase 1 pinned for this expert
                                    // answers this chunk with no ask at all, and with none of the second file cut a
                                    // bound smaller than one round's fan-out used to force between the two phases.
                                    if (hold.ask(w, l, exp_id)) {
                                        pool = hold.pool;
                                        down_ptr = (const uint8_t*) hold.dn;
                                    }
                                }
                                if (host_pair || pool) {
                                    const void* hqs[1] = {ppool->shared_hq[idx]};
                                    if (f16) {
                                        float* outs[1] = {row.data()};
                                        strata::ds4::gguf::gg_cpu_down(fmt, down_ptr, hqs, 1, outs, c0, c1);
                                        uint16_t* to = hbox->y_out_h + (size_t) idx * N + c0;
                                        const float* from = row.data() + c0;
                                        for (int q = 0; q < c1 - c0; ++q) to[q] = __half_as_ushort(__float2half_rn(from[q]));
                                    } else {
                                        float* outs[1] = {hbox->y_out + (size_t) idx * N};
                                        strata::ds4::gguf::gg_cpu_down(fmt, down_ptr, hqs, 1, outs, c0, c1);
                                    }
                                    // FNX_L3_FAST_PIN off: the row may be reused the moment this chunk is read. On,
                                    // the round's last give_back() below is what releases it.
                                    if (pool && !l3_hold) hold.give_back();
                                } else {
                                    // nothing for this expert at all: answer with zeros, in whichever shape the card is reading
                                    if (f16)
                                        std::memset(hbox->y_out_h + (size_t) idx * N + c0, 0, (size_t) (c1 - c0) * sizeof(uint16_t));
                                    else
                                        std::memset(hbox->y_out + (size_t) idx * N + c0, 0, (size_t) (c1 - c0) * sizeof(float));
                                }
                            }
                        }
                        // Step 8z D-1: this round's row goes back BEFORE the round is announced as done, so a
                        // manager looking at the pool between rounds sees exactly the unheld pool it saw before this
                        // change -- and the next round's ask, if it wants the same row, pays one cut for it.
                        hold.give_back();
                        ppool->p2_done.fetch_add(1, std::memory_order_release);
                    }
                }).detach();
            }
            // The tier card's worker beside the host one (l2_dec.hpp). The router sorted this window's picks three ways,
            // so the cards, the tier and the host worker each answer a disjoint part of the same window at the same
            // time; opening it here, per card, is what hands this card's box to that worker. False keeps decode exactly
            // as it was: no extra kernel, no extra event, no extra thread.
            const double t_dec = fnx::load_ms();
            const bool l2_dec_on = l2::dec::open(c, m, hbox);
            fnx::load_add("engine: l2::dec::open (the tier's decode worker, per card)", fnx::load_ms() - t_dec, 0);
            tpopt::WaitSlot* l2dec_wake = l2_dec_on ? l2::dec::wake() : nullptr;
            b->l2_dec_on = l2_dec_on;
            b->l2_dec_map = l2_dec_on ? l2::dec::map(c) : nullptr;
            // FNX_DEC_STATS (dec_stats.hpp): M3-2's ruler for the three-way split. Read once per card here, so the
            // environment is looked at once at start-up instead of once per window, and off costs one captured bool.
            const bool ds = fnx::dec_stats_on();
            // FNX_L2_SIM_TRACE (l2_sim_trace.hpp): the offline placement simulator's feed. Off, that is one bool and
            // no file. Card 0 only: the router sorts a window's picks the same way on both cards, so the other
            // card's two lists would be the same facts again. Done before the manager thread starts, so the header
            // is on disk before the first record can be appended.
            const bool tr = fnx::l2sim::on();
            if (tr && c == 0) {
                const l2::Ctx& lc = l2::ctx();
                fnx::l2sim::Header hd;
                hd.nl = NL;
                hd.nexp = NEXP;
                hd.maxt = MAXT;
                hd.topk = TOPK;
                if (lc.expert_bytes.size() >= (size_t) NL) hd.expert_bytes = lc.expert_bytes.data();
                if (!lc.at.empty()) {
                    hd.l2_at = lc.at.data();
                    hd.l2_at_n = lc.at.size();
                }
                if (!w.ec_slot0.empty()) {
                    hd.l1_slot = w.ec_slot0.data();
                    hd.l1_n = w.ec_slot0.size();
                }
                fnx::l2sim::init(hd);
            }
            std::thread([hbox, &w, fmts, fmt_ok, ff_slice, ppool, n_threads, gu_step, dn_step, l2dec_wake, c, ds,
                         tr]() {
                unsigned long long last_seq = 0;
                unsigned long long last_l2_seq = 0;
                tpopt::HotWait mgr_wait;
                while (true) {
                    unsigned long long cur = *(volatile const unsigned long long*) &hbox->req_seq;
                    unsigned long long cur_l2 = l2dec_wake ? *(volatile const unsigned long long*) &hbox->l2_req_seq : 0ULL;
                    if (cur == last_seq && cur_l2 == last_l2_seq) {
                        tpopt::wait_for_progress(mgr_wait);
                        continue;
                    }
                    mgr_wait.reset();
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    if (l2dec_wake && cur_l2 != last_l2_seq) {
                        last_l2_seq = cur_l2;
                        tpopt::publish(*l2dec_wake);   // the tier's worker waits on a slot only this thread can reach
                    }
                    // The ruler reads the box after the tier has been woken, so it can never delay that wake-up, and
                    // before the shortcut below, so a window whose picks all went to the tier still gets counted.
                    // That is the split M3-2 is after: this thread is the only one that reads both request counters.
                    if (ds) fnx::dec_stats_window(c, hbox);
                    if (cur == last_seq) continue;
                    const int n_miss = std::min(std::max(hbox->n_miss, 0), MAXT * TOPK);   // the slot table's capacity
                    const int l = hbox->layer;
                    const int T_cur = std::max(1, std::min(MAXT, hbox->T));
                    // ... and the same three reads feed the offline simulator (l2_sim_trace.hpp), for card 0 only.
                    // This line is only reached when req_seq moved, which the router does only when the host side has
                    // picks, so an empty list cannot be recorded as a window. Off, tr is false: one branch.
                    if (tr && c == 0 && n_miss > 0) fnx::l2sim::note_host(l, T_cur, hbox->miss_w, hbox->miss_n, n_miss);
                    // ... and the same reads feed the between-rounds trader (l2_offload.hpp sec. M3-3), for card 0
                    // only: the two halves of the CPU Hybrid TP route alike, so one side's ranking is the other's.
                    if (c == 0 && n_miss > 0) l2::q2::note_miss(l, hbox->miss_w, n_miss);
                    // the four spans dec_stats_host() wants, seeded to the window's start so a window with no L3 pick
                    // reports four zeros instead of a negative slice; off leaves all five at zero and changes nothing
                    long long ds_t0 = 0, ds_q = 0, ds_gu = 0, ds_hq = 0, ds_dn = 0;
                    if (ds) ds_t0 = ds_q = ds_gu = ds_hq = ds_dn = tpopt::now_ns();
                    if (n_miss > 0 && l >= 0 && l < NL && fmt_ok[(size_t) l]) {
                        const auto& fmt = fmts[(size_t) l];
                        ppool->layer = l;
                        ppool->n_miss = n_miss;
                        ppool->T = T_cur;
                        ppool->slot_offsets[0] = 0;
                        bool tok_used[MAXT] = {};
                        for (int m = 0; m < n_miss; ++m) {
                            ppool->slot_offsets[m + 1] = ppool->slot_offsets[m] + hbox->miss_n[m];
                            for (int s = 0; s < hbox->miss_n[m]; ++s) {
                                int ty = hbox->miss_y[m][s];
                                if (ty >= 0 && ty < T_cur) tok_used[ty] = true;
                            }
                        }
                        for (int ty = 0; ty < T_cur; ++ty) {
                            if (tok_used[ty]) {
                                strata::ds4::gguf::gg_cpu_quant(fmt.gu_act, hbox->x_in + (size_t) ty * N, N, ppool->shared_act[ty]);
                            }
                        }
                        if (ds) ds_q = tpopt::now_ns();   // the rows this card's misses need, quantized for the experts
                        // the miss jobs are at most T x TOPK pairs, so this fits by construction; a wider model would
                        // stop at the pool's slots (and zero their rows below) rather than write past them
                        const int want_items = ppool->slot_offsets[n_miss];
                        const int total_items = want_items > MAXT * TOPK ? MAXT * TOPK : want_items;
                        if (want_items > MAXT * TOPK)
                            std::fprintf(stderr, "fnx: CPU Hybrid TP: %d miss items over the pool's %d slots, the rest get zero%c",
                                         want_items, MAXT * TOPK, 10);
                        ppool->total_items = total_items;
                        ppool->gu_chunks_per_item = (ff_slice + gu_step - 1) / gu_step;
                        ppool->dn_chunks_per_item = (N + dn_step - 1) / dn_step;

                        // Launch Phase 1 (Parallel Gate/Up across all threads)
                        ppool->next_gu_task.store(0, std::memory_order_relaxed);
                        ppool->p1_done.store(0, std::memory_order_relaxed);
                        // seq_cst rather than release: wait_for_work() pairs a seq_cst read of this counter with the
                        // waiters registration inside publish(), and that single total order is what makes a lost wake-up
                        // impossible. On x86 the locked RMW is already a full barrier, so the change costs nothing.
                        ppool->phase1_id.fetch_add(1, std::memory_order_seq_cst);
                        tpopt::publish(ppool->p1_slot);
                        // the barrier is the one wait in this loop that can hang forever (a worker that never comes back),
                        // so it is armed like the card waits: pause then a 1 ms timer once FNX_TP_IDLE_US passes, so a
                        // throttled waiter still leaves CPU to the workers that do have work, and the watchdog so a
                        // barrier that never closes says which one and exits non-zero
                        tpopt::HotWait p1_barrier;
                        tpopt::WaitGuard guard("the CPU Hybrid TP phase-1 barrier");
                        while (ppool->p1_done.load(std::memory_order_acquire) < n_threads) {
                            tpopt::wait_for_progress(p1_barrier);
                        }
                        if (ds) ds_gu = tpopt::now_ns();   // gate|up across the pool, including the wait for its workers

                        // Quantize intermediate ff_slice for each item
                        for (int idx = 0; idx < total_items; ++idx) {
                            strata::ds4::gguf::gg_cpu_quant(fmt.d_act, ppool->shared_ff[idx], ff_slice, ppool->shared_hq[idx]);
                        }
                        if (ds) ds_hq = tpopt::now_ns();   // the intermediate slice, quantized for the down pass

                        // Launch Phase 2 (Parallel Down across all threads)
                        ppool->next_dn_task.store(0, std::memory_order_relaxed);
                        ppool->p2_done.store(0, std::memory_order_relaxed);
                        ppool->phase2_id.fetch_add(1, std::memory_order_seq_cst);
                        tpopt::publish(ppool->p2_slot);
                        tpopt::HotWait p2_barrier;
                        tpopt::WaitGuard guard2("the CPU Hybrid TP phase-2 barrier");
                        while (ppool->p2_done.load(std::memory_order_acquire) < n_threads) {
                            tpopt::wait_for_progress(p2_barrier);
                        }
                        if (ds) ds_dn = tpopt::now_ns();   // down across the pool, including the wait for its workers
                    }
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    *(volatile unsigned long long*) &hbox->done_seq = cur;
                    last_seq = cur;
                    if (ds) {
                        fnx::dec_stats_host(c, ds_q - ds_t0, ds_gu - ds_q, ds_hq - ds_gu, ds_dn - ds_hq, tpopt::now_ns() - ds_t0);
                        if (c == 0) fnx::dec_stats_report_maybe();   // one reporter: the totals are shared by both cards
                    }
                }
            }).detach();
        }
        cb_.push_back(b);
    }
    fnx::load_phase("engine: card buffers, pinned boxes, CPU workers and the tier decoder", t_cards);
    // every link carries a probe's stores before the ring's (src/peer_probe.hpp): one that drops them stops the engine
    // here, named, instead of in the first window's ring; a slow one is said and the engine goes on
    std::fprintf(stderr, "fnx: NVLink P2P Direct Exchange build: cards exchange directly through device memory over NVLink bridge (P2P=%s)%c", peer_on ? "ON" : "OFF", 10);
    // (tp-opt) NCARD == 1 has no ring to wire and no peer to push to: the next card is itself, and a one-hop mailbox
    // of one card would be a send to nowhere. The buffers stay, unused; every sum is local (src/kernels.cu).
    if constexpr (NCARD > 1) {
        for (int c = 0; c < NCARD; ++c) {
            cb_[c]->ring.next_in = cb_[(c + 1) % NCARD]->ring.in;
            cb_[c]->ring.next_ag = cb_[(c + 1) % NCARD]->ring.ag;
            cb_[c]->att_ring.next_in = cb_[(c + 1) % NCARD]->att_ring.in;
            for (int d = 0; d < NCARD; ++d) {
                cb_[c]->ring.peer_in[d] = cb_[d]->ring.in;
                cb_[c]->att_ring.peer_in[d] = cb_[d]->att_ring.in;
            }
            // one hop for the window sums and the attention merge on 3 or more cards (FNX_ONEHOP=0: the rings); the mailboxes live in the ring's buffers
            // FNX_ONEHOP=2 (screen): the one-hop sum on two cards too (each card adds the two fp16-rounded addends in fp32: one host round trip instead of two; the sums differ in the last bits)
            const bool onehop = (NCARD > 2 || peer_on || env_int("FNX_ONEHOP", 1) == 2) && env_int("FNX_ONEHOP", 1) != 0 && !cb_[c]->ring.f32;
            cb_[c]->ring.onehop = cb_[c]->att_ring.onehop = onehop;
            for (int d = 0; d < NCARD; ++d) cb_[c]->ring.peer_pk[d] = cb_[d]->ring.pk;
            cb_[c]->ring.peer = onehop && cb_[c]->ring.pk != nullptr;
        }
    }
    if (NCARD > 2 && env_int("FNX_ONEHOP", 1) != 0 && cb_[0]->ring.f32)
        std::fprintf(stderr, "fnx: FNX_RING_F32: the one-hop sum carries fp16 words only, the rings stay\n");
    // the prompt path's buffers now, so the arena below is sized from what is left after them
    const double t_pfalloc = fnx::load_ms();
    prefill_alloc();
    fnx::load_phase("engine: the prompt path's buffers (prefill_alloc)", t_pfalloc);
    const double t_arena = fnx::load_ms();
    // FNX_ARENA: the pool's own pages are those, or as many as every card's free VRAM holds beside the arena pool's
    // slots and FNX_ARENA_RESERVE_MIB, or FNX_ARENA_BASE_PAGES; the slots follow the own pages in the same allocation,
    // and the pool grows into them (lent coldest first) up to where every card keeps 2 MAXT TOPK slots. The buffers
    // above and the draft layer (an Mtp is made before its Engine) are already allocated, so the reserve is only what
    // comes later: the window graphs captured at first use (with batched drafts a verify graph per row total), cuBLAS's
    // workspaces and the lanes' page tables. Default 512: they took ~270 MiB a card on three cards and ~340 on two,
    // through one to six lanes, batched drafts and a 114k prompt
    if (m.arena) {
        const long long reserve_mib = env_int("FNX_ARENA_RESERVE_MIB", 512);
        if (reserve_mib < 0) throw std::runtime_error("FNX_ARENA_RESERVE_MIB: want MiB >= 0, got " + std::to_string(reserve_mib));
        const size_t reserve = (size_t) reserve_mib << 20;
        // a card with less free VRAM than the slots, the reserve and the smallest own pool (two cards, another process
        // on it, a leak): the coldest experts that many slots' worth go to RAM, placed again, and the engine goes on.
        // Too few slots left for a window is still an error (Model::place_experts says so)
        for (int round = 0;; ++round) {
            int more = 0;
            size_t short_mib = 0;
            for (int c = 0; c < NCARD; ++c) {
                const ExpertCache& ec = m.cards[c].ec;
                if (ec.arena_pool < 0) throw std::runtime_error("FNX_ARENA: card " + std::to_string(c) + " has no arena pool");
                ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
                size_t fr = 0, tot = 0;
                ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
                const size_t sb = ec.slot_bytes[ec.arena_pool],
                             need = (size_t) ec.n[ec.arena_pool] * sb + reserve + (size_t) (extra_pages + 1) * kvp_page(c) * sizeof(uint16_t) +
                                    2 * pf_stage_bytes(c);
                if (fr < need) {   // 256 MiB more than short, so the next engine's few MiB of drift place nothing again
                    more = std::max(more, (int) ((need - fr + (256u << 20) + sb - 1) / sb));
                    short_mib = std::max(short_mib, (need - fr) >> 20);
                }
            }
            if (!more) break;
            if (round == 8) throw std::runtime_error("FNX_ARENA: VRAM still short after placing the experts again 8 times");
            // two 32 GB cards are short by design; on three or more the experts fit unless something else holds VRAM
            std::fprintf(stderr, "fnx: VRAM short by %zu MiB on a card%s: %d more of the coldest experts to RAM\n", short_mib,
                         NCARD >= 3 ? " (another process on it?)" : "", more);
            m.free_experts();
            m.ram_extra += more;
            m.place_experts();
        }
        const double t_stages = fnx::load_ms();
        prefill_stages();
        fnx::load_add("engine: prefill stages, laid over the arena", fnx::load_ms() - t_stages, 0);
        for (int c = 0; c < NCARD; ++c) {
            const ExpertCache& ec = m.cards[c].ec;
            if (ec.arena_pool < 0) throw std::runtime_error("FNX_ARENA: card " + std::to_string(c) + " has no arena pool");
            ck(cudaSetDevice(m.cards[c].dev), "cudaSetDevice");
            size_t fr = 0, tot = 0;
            ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
            const size_t slots = (size_t) ec.n[ec.arena_pool] * ec.slot_bytes[ec.arena_pool], page = kvp_page(c) * sizeof(uint16_t);
            const int fit = fr > slots + reserve ? (int) ((fr - slots - reserve) / page) : 0;
            if (fit <= extra_pages)
                throw std::runtime_error("FNX_ARENA: card " + std::to_string(c) + " has " + std::to_string(fr >> 20) + " MiB free: the arena's " +
                                         std::to_string(slots >> 20) + " MiB of slots, " + std::to_string(reserve >> 20) +
                                         " MiB in reserve (FNX_ARENA_RESERVE_MIB) and the lanes' blocks do not fit");
            n_pages = std::min(n_pages, fit);
        }
        if (std::getenv("FNX_ARENA_BASE_PAGES")) {
            const long long want = env_int("FNX_ARENA_BASE_PAGES", 0);
            if (want <= extra_pages || want > n_pages)
                throw std::runtime_error("FNX_ARENA_BASE_PAGES: want " + std::to_string(extra_pages + 1) + " to " + std::to_string(n_pages) +
                                         " (the lanes' blocks take " + std::to_string(extra_pages) + ")");
            n_pages = (int) want;
        }
        arena_base_ = arena_w_ = n_pages;
        arena_cap_ = INT32_MAX;
        for (int c = 0; c < NCARD; ++c) {
            const ExpertCache& ec = m.cards[c].ec;
            const int p = ec.arena_pool, keep = EXPERT_WINDOW_SLOTS;
            const size_t page = kvp_page(c) * sizeof(uint16_t);
            const size_t room = (size_t) (ec.n[p] - keep) * ec.slot_bytes[p] + (arena_slot_off(c) - (size_t) n_pages * page);
            arena_cap_ = std::min(arena_cap_, n_pages + (int) (room / page));
        }
    } else {
        const double t_stages = fnx::load_ms();
        prefill_stages();
        fnx::load_add("engine: prefill stages, no arena", fnx::load_ms() - t_stages, 0);
    }
    fnx::load_phase("engine: the expert arena and the prompt path's stages", t_arena);
    const double t_pool = fnx::load_ms();
    for (int c = 0; c < NCARD; ++c) {
        CardBuf* b = cb_[c];
        ck(cudaSetDevice(b->dev), "cudaSetDevice");
        // the K/V pool and lane 0's page table (pages taken as it grows); with an arena the pool is its start and
        // n_pages counts the pages it can grow to
        if (m.arena) {
            ExpertCache& ec = m.cards[c].ec;
            const int p = ec.arena_pool;
            b->n_pages = arena_cap_;
            char* region = (char*) dalloc<uint8_t>(arena_slot_off(c) + (size_t) ec.n[p] * ec.slot_bytes[p]);
            b->pool = (uint16_t*) region;
            ec.pool[p] = region + arena_slot_off(c);
            m.cards[c].bytes += (size_t) ec.n[p] * ec.slot_bytes[p];
            arena_fill(c, b->st);
            size_t fr = 0, tot = 0;
            ck(cudaMemGetInfo(&fr, &tot), "cudaMemGetInfo");
            std::fprintf(stderr, "fnx: arena: card %d: %zu MiB free after its arena\n", c, fr >> 20);
        } else {
            b->n_pages = n_pages;
            b->pool = dalloc<uint16_t>((size_t) b->n_pages * kvp_page(c));
        }
        b->pt = dalloc<int>((size_t) b->n_pages);
        b->pg.pt = b->pt;
        b->pg.page = kvp_page(c);
        b->pg.rows = kvp_rows(c);
        b->pg.q8 = kv_q8();
        const size_t kv_halves = kvp_rows_halves(c, kv_q8());
        for (int l = 0, slot = 0; l < NL; ++l)
            if (is_attn(l)) {
                b->kc[l] = b->pool + (size_t) slot * kvp_slot(c);
                b->vc[l] = b->kc[l] + kv_halves;
                b->qsa_pooled[l] = b->kc[l] + 2 * kv_halves;
                ++slot;
            }
        {   // lane 0: the buffers above
            LaneDev L;
            L.pt = b->pt;
            L.S = b->S;
            L.chist = b->chist;
            L.ple_hist = b->ple_hist;
            L.ring = b->qsa_ring;
            L.ctl = dalloc<int>(2);
            b->lanes.push_back(L);
        }
    }
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "init sync"); }
    lanes_.emplace_back();
    fnx::load_phase("engine: the K/V pool and the lanes' page tables", t_pool);
    for (int i = m.arena ? arena_base_ : cb_[0]->n_pages; i-- > 0;) free_pages_.push_back(i);   // taken from the back: low pages first
    if (m.arena) {
        std::string per;
        for (int c = 0; c < NCARD; ++c) {
            const ExpertCache& ec = m.cards[c].ec;
            const int p = ec.arena_pool;
            char buf[96];
            std::snprintf(buf, sizeof buf, "%s%d x %.2f MiB (%.1f GiB)", c ? ", " : "", ec.n[p], ec.slot_bytes[p] / 1048576.0,
                          (double) ec.n[p] * ec.slot_bytes[p] / (1ull << 30));
            per += buf;
        }
        std::fprintf(stderr, "fnx: arena: the K/V pool's own %d pages (%d positions), up to %d (%d positions) by lending the slots of %s\n",
                     arena_base_, arena_base_ * KVP_POS, arena_cap_, arena_cap_ * KVP_POS, per.c_str());
    }
    if (std::getenv("FNX_RING_TAG_START")) {
        const long long v = env_int("FNX_RING_TAG_START", 0);
        if (v < 1 || v >= (long long) TAG_END)
            throw std::runtime_error("FNX_RING_TAG_START: want 1.." + std::to_string(TAG_END - 1) + ", got " + std::to_string(v));
        tag_max_ = (unsigned) v;
    }
    // M3-1: the tier is up (model.cpp's load called l2::setup), the prompt path has taken its slots (prefill_stages
    // -> l2_pf::setup) and decode has taken its map (l2::dec::open above), so an arena expert is answered by the
    // tier on both paths. This is the last point at which nothing is running: no window has been captured, no round
    // is going, and the host worker only reads these mirrors when a request arrives. So the copies the arena made
    // redundant can be given back here and nothing else has to know the order.
    const double t_drop = fnx::load_ms();
    // FNX_ZERO_BOOT: there is nothing here to give back. A zero boot never made the tier's page-locked expert copies
    // (model.cpp places nobody on either side of a card), so this call would walk the same tables to find no block and
    // print a refusal for a condition that is the whole point of the switch. Off, the line below is the first word.
    if (fnx::zero_boot())
        fnx::load_phase("engine: l2::drop_host skipped (FNX_ZERO_BOOT: the tier made no host copies)", t_drop);
    else {
        l2::drop_host(m_);
        fnx::load_phase("engine: l2::drop_host (the tier's redundant host copies given back)", t_drop);
    }
    // FNX_MLOCK_AFTER_DROP: the pages that came back with those copies, spent at once on the two host-read word
    // tables (model.cpp). Off by default, and a no-op when the tier gave nothing back or the tables were already
    // locked end to end - the rows they hold are plain reads either way, so a start that locks nothing more runs the
    // same, only slower on a cold page.
    const double t_lock = fnx::load_ms();
    // FNX_ZERO_BOOT: the same reason one step later. This second pass exists to spend RAM a hand-back just freed, and
    // here nothing was ever spent; the tables also took the whole page-lock allowance at the top of the load, because
    // the credit that normally holds part of it back answers 0 under the switch (model.cpp's drop_credit_gib). Skipped,
    // so a zero boot waits for no RAM that was never given back.
    if (fnx::zero_boot())
        fnx::load_phase("engine: lock_after_drop skipped (FNX_ZERO_BOOT: the first lock took the whole allowance)", t_lock);
    else {
        m_.lock_after_drop();
        fnx::load_phase("engine: lock_after_drop (the word tables take what came back)", t_lock);
    }
    // FNX_L4_CATALOG (docs/step4_unified_bank_catalog_design.md 3): the L4 / L5 ledger, read at the last point of the
    // load where reading a file is still the expected thing to do. Unset or empty, l4_note() answers on its first
    // line: no ledger opened, no stat, no index read, no word said, and every row keeps answering from the mother
    // ship's GGUF exactly as it did before Step 4a. The line it does print is the run's own answer to "which rows
    // would a bank answer, and is that bank actually there" - Step 4b is what starts spending that answer, so a 4a
    // run changes nothing but what it says.
    const double t_cat = fnx::load_ms();
    l4_note("load");
    if (l4cat::armed()) fnx::load_phase("engine: l4 catalog (the ledgers FNX_L4_CATALOG names)", t_cat);
    // M3-2 step 0 (docs/m3_plan.md sec.9.5): the same last quiet point, asked one question the code cannot answer by
    // reading it - can this context reach, read and write each of the two kinds of page-locked block a re-lay would
    // have to touch. Off unless FNX_L2_DYN says otherwise, and it changes nothing either way.
    const double t_probe = fnx::load_ms();
    l2::probe_pinned(m_, 0);
    l2::probe_pinned(m_, 1);
    fnx::load_phase("engine: probe_pinned (both kinds of page-locked block)", t_probe);
    // FNX_L2_2Q (l2_offload.hpp sec. M3-3): take the spare stream, the stage frames and the page-locked scratch.
    // Unset, this is one branch and reserves nothing; refused, it prints one line and the run keeps the placement
    // setup() left, for the rest of the run.
    const double t_q2 = fnx::load_ms();
    l2::q2::arm(m_);
    fnx::load_phase("engine: l2::q2::arm (the 2Q re-lay's stream, frames and scratch)", t_q2);
    // Step 8z Phase O2 (docs/step8z_generalized_tier_autotuning.md sec.10): the L3 copy-on-write table. OFF by
    // default -- FNX_L3_COW_MIB unset or 0 allocates nothing, binds nothing and this branch says one word. ON, the
    // table's storage is page-locked through the same cudaHostAlloc the loader takes (cpu_host_gu / cpu_host_dn is
    // what a card DMAs an L1 promotion out of, src/moe.cuh:110-113, and a pageable block would put that promotion
    // behind a copy), the seats are laid out for THIS model, and the two hooks that describe a row -- the card's own
    // facts, and the pair each seat used to point at -- are bound to the model this engine is serving.
    const double t_cow = fnx::load_ms();
    if (fnx::cow::on()) {
        static fnx::cow::Alloc cow_alloc;   // the hook outlives every row: the table holds the pointers, not this frame
        cow_alloc.alloc = [](void* ctx, std::size_t n) -> void* {
            (void) ctx;
            void* p = nullptr;
            return cudaHostAlloc(&p, n, cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess ? p : nullptr;
        };
        cow_alloc.free = [](void* ctx, void* p) { (void) ctx; if (p) cudaFreeHost(p); };
        cow_alloc.ctx = nullptr;
        cow_alloc.kind = "page-locked (cudaHostAlloc)";
        fnx::cow::set_alloc(cow_alloc);
        fnx::cow::table().configure(NL, NCARD, NEXP);
        fnx::cow::Orig of;
        of.of = &cow_card_facts;
        of.ctx = &m_;
        fnx::cow::set_orig(of);
        fnx::cow::Prev pv;
        pv.get = &cow_host_pair;
        pv.ctx = &m_;
        fnx::cow::set_prev(pv);
        std::fprintf(stderr, "fnx: l3 cow: armed -- FNX_L3_COW_MIB=%lld MiB of %s, %d cards x %d layers x %lld experts, "
                             "%.2f GiB still unclaimed\n",
                     (long long) fnx::cow::mib(), cow_alloc.kind, NCARD, NL, (long long) NEXP,
                     fnx::cow::unclaimed_gib());
        fnx::load_phase("engine: l3 cow (the overlay's hooks, and no byte pinned yet)", t_cow);
    }
    fnx::load_phase("engine: ctor total", t_eng);
    fnx::load_dump("engine: counters, at the end of the engine load");
}

void Engine::clear_rings() {
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "ring clear sync"); }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        ck(cudaMemset(b.ring.in, 0, ring_in_words(MAXT) * sizeof(unsigned long long)), "ring clear");
        ck(cudaMemset(b.ring.ag, 0, ring_ag_words(MAXT) * sizeof(unsigned long long)), "ring clear");
        ck(cudaMemset(b.att_ring.in, 0, att_ring_words() * sizeof(unsigned long long)), "ring clear");
        if (!pf_.empty()) pf_clear_ring(c);
    }
    for (CardBuf* b : cb_) { ck(cudaSetDevice(b->dev), "set"); ck(cudaDeviceSynchronize(), "ring clear sync"); }
    std::fprintf(stderr, "fnx: ring tags reached %u: the rings' buffers cleared, tags start again\n", tag_max_);
    tag_max_ = 1;
}

void Engine::tags_room(unsigned n) {
    if (tag_max_ + n + 1u >= TAG_END) clear_rings();
}

// an arena's K/V pool grows by at least this many pages a lend (64: ~12k positions f16), so lends stay rare
constexpr int ARENA_STEP = 64;

size_t Engine::arena_slot_off(int c) const {
    return ((size_t) arena_base_ * kvp_page(c) * sizeof(uint16_t) + 255) & ~(size_t) 255;
}

// the arena pool as loaded: the slot tables back to the model's first assignment (an earlier engine in this process
// lent, reclaimed and replaced slots), every expert of the pool's layers at its host copy, then each slot's expert
// copied in from it
void Engine::arena_fill(int c, cudaStream_t st) {
    ExpertCache& ec = m_.cards[c].ec;
    const CardW& w = m_.cards[c];
    const int p = ec.arena_pool;
    // only the arena pool's part: the other pools' slots keep what an earlier engine copied into them, and their
    // tables say so
    const int s0 = ec.s0[p], n = ec.n[p];
    const bool zb = fnx::zero_boot();
    // FNX_ZERO_BOOT: this pool was allocated a moment ago and nothing has been written into it, so an empty seat read
    // out of it would answer with whatever cudaMalloc left behind. Zeroing the rows once here is what lets a seat
    // stand for "no bytes yet" without costing a branch in the GEMM that reads it.
    if (zb) ck(cudaMemset(ec.pool[p], 0, (size_t) n * ec.slot_bytes[p]), "arena: empty seats read zero");
    ck(cudaMemcpy(ec.owner + s0, w.ec_owner0.data() + s0, (size_t) n * sizeof(int), cudaMemcpyHostToDevice), "arena: owners");
    std::vector<int> slot_of((size_t) NL * NEXP);
    ck(cudaMemcpy(slot_of.data(), ec.slot_of, slot_of.size() * sizeof(int), cudaMemcpyDeviceToHost), "arena: slots");
    for (int l = 0; l < NL; ++l)
        if (ec.pool_of[l] == p)
            for (int e = 0; e < NEXP; ++e) slot_of[(size_t) l * NEXP + e] = w.ec_slot0[(size_t) l * NEXP + e];
    ck(cudaMemcpy(ec.slot_of, slot_of.data(), slot_of.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: slots");
    ck(cudaMemset(ec.ref + s0, 0, (size_t) n), "arena: refs");
    ck(cudaMemcpy(ec.hand + p, &ec.s0[p], sizeof(int), cudaMemcpyHostToDevice), "arena: hand");
    ck(cudaMemset(ec.lent + p, 0, sizeof(int)), "arena: lent");
    const std::vector<int> owner(w.ec_owner0.begin() + s0, w.ec_owner0.begin() + s0 + n);
    std::vector<const char*> epg((size_t) NL * NEXP), epd(epg.size());
    ck(cudaMemcpy(epg.data(), ec.ep_gu, epg.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    ck(cudaMemcpy(epd.data(), ec.ep_dn, epd.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    for (int l = 0; l < NL; ++l)
        if (ec.pool_of[l] == p)
            for (int e = 0; e < NEXP; ++e) {
                const size_t i = (size_t) l * NEXP + e;
                if (!zb) {
                    epg[i] = w.ec_host_gu[i];
                    epd[i] = w.ec_host_dn[i];
                    continue;
                }
                // FNX_ZERO_BOOT: no page-locked original to point at yet, and the GEMM that follows reads this row with
                // no null test at all (moe_w.cuh:9). So an absent expert answers out of a row of this same pool, which
                // was zeroed above: its own seat when the residency plan sized one, otherwise one of the pool's rows
                // shared round robin. Same rule as the loader's table pass, and one row is later replaced by the
                // expert's own bytes the moment they arrive (k_cache_copy / arena_refill publish it).
                const int seat = (i < w.ec_seat0.size()) ? w.ec_seat0[i] : -1;
                const int s = fnx::seat::row_of(seat, s0, n, e);
                char* at = ec.pool[p] + (size_t) (s - s0) * ec.slot_bytes[p];
                epg[i] = at;
                epd[i] = at + ec.dn_off[p];
            }
    // the slots' experts in one kernel reading their host copies (a copy call each ran the cards one after another)
    std::vector<int> list;
    list.reserve((size_t) n + 1);
    list.push_back(n);
    for (int s = 0; s < ec.n[p]; ++s) {
        const int i = owner[(size_t) s];
        // An empty seat is not expert number -1: indexing a table there is a heap fault, not a wrong number. Off every
        // seat names an expert, so this test has never been true and the count below stays exactly what it was.
        if (!fnx::seat::has_owner(i)) continue;
        char* at = ec.pool[p] + (size_t) s * ec.slot_bytes[p];
        epg[(size_t) i] = at;
        epd[(size_t) i] = at + ec.dn_off[p];
        list.push_back(i);
    }
    list[0] = (int) list.size() - 1;   // the kernel reads list[0] entries after the count, so the count follows the list
    int* dlist = dalloc<int>(list.size());
    ck(cudaMemcpy(dlist, list.data(), list.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: fill list");
    cache_copy(ec, p, dlist, st);
    if (zb) {
        size_t nulls = 0;
        for (size_t k = 0; k < epg.size(); ++k)
            if (epg[k] == nullptr || epd[k] == nullptr) ++nulls;
        if (nulls)
            std::fprintf(stderr, "fnx: arena: card %d: %zu of %zu expert rows answer with no address, the GEMM reads one anyway\n",
                         c, nulls, epg.size());
    }
    ck(cudaMemcpyAsync(ec.ep_gu, epg.data(), epg.size() * sizeof(char*), cudaMemcpyHostToDevice, st), "arena: tables");
    // no wait here: the cards fill at once, and the constructor syncs every card before the engine is used (the tables
    // come from pageable vectors, copied out before cudaMemcpyAsync returns)
    ck(cudaMemcpyAsync(ec.ep_dn, epd.data(), epd.size() * sizeof(char*), cudaMemcpyHostToDevice, st), "arena: tables");
}

int Engine::arena_slots_for(int c, int w) const {
    const ExpertCache& ec = m_.cards[c].ec;
    const long need = (long) w * (long) (kvp_page(c) * sizeof(uint16_t)) - (long) arena_slot_off(c);
    if (need <= 0) return 0;
    const long sb = (long) ec.slot_bytes[ec.arena_pool];
    return (int) ((need + sb - 1) / sb);
}

std::vector<int> Engine::arena_lent() const {
    std::vector<int> v;
    if (arena_cap_)
        for (int c = 0; c < NCARD; ++c) v.push_back(arena_slots_for(c, arena_w_));
    return v;
}

// Card c's fill scratch, pinned the first time a cold row asks for one. Nothing here runs before that moment, so a
// boot that never cuts a cold row never pays for the ring; and `tried` is set on the way out either way, so a box
// that cannot pin one more buffer says so once rather than on every row.
//
// The size is the host RAM planner's answer, not a constant: FNX_ZB_FILL_SCRATCH_MIB unset or "auto" is
// fnx::fill::scratch_mib_auto(hard) -- 128 MiB on a 56 GiB ceiling, one MiB per 448 MiB above it, capped at 1 GiB --
// and the ring never holds more slots than one hydrate batch can put in flight (FNX_ZERO_BOOT_HYDRATE_ROWS), which
// is what a longer ring would only reserve against a race that cannot happen. `row_bytes` is read from the card, so
// an IQ3_S build, an IQ4_NL build and a wider model all get a ring that fits their rows without anybody re-deriving
// a constant (expert_fill.hpp's RowGeo carries the same two strides).
bool Engine::fill_scratch_open(int c) {
    FillScratch& f = fill_[(size_t) c];
    if (f.arena.open_()) return true;
    if (f.tried) return false;
    f.tried = true;
    if (!zb_fill_scratch_on()) return false;
    const CardW& w = m_.cards[(size_t) c];
    long long row_bytes = 0;
    for (int l = 0; l < NL; ++l) {
        const LayerW& L = w.L[(size_t) l];
        const long long rb = (long long) L.gu_e_stride + (long long) L.down_e_stride;
        if (rb > row_bytes) row_bytes = rb;
    }
    if (row_bytes <= 0) return false;
    double hard_gib = 56.0;
    const fnx::mem::Plan& pl = fnx::mem::boot_plan();
    if (pl.known && pl.hard > 0.0) hard_gib = pl.hard;
    long long mib = fnx::fill::scratch_mib_auto(hard_gib);
    const char* named = std::getenv("FNX_ZB_FILL_SCRATCH_MIB");
    if (named != nullptr && *named != '\0' && !fnx::mem::plan_word_is_auto(named)) {
        char* end = nullptr;
        const unsigned long long asked = std::strtoull(named, &end, 10);
        if (end != named) mib = (long long) asked;
    }
    if (mib <= 0) return false;   // 0 is FNX_ZB_FILL_SCRATCH=0 said in the other knob
    const int max_rows = std::max(1, (int) env_int("FNX_ZERO_BOOT_HYDRATE_ROWS", 64));
    const int slots = fnx::fill::arena_slots(mib * (long long) fnx::fill::kFillMiB, row_bytes, max_rows);
    if (slots <= 0) return false;
    const size_t bytes = (size_t) slots * (size_t) row_bytes;
    void* p = nullptr;
    const cudaError_t err = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
    if (err != cudaSuccess || p == nullptr) {
        cudaGetLastError();   // the refusal is the answer; the pool road still works, and says nothing new
        std::fprintf(stderr, "fnx: zero boot: card %d could not pin %lld MiB of fill scratch (%s): cold rows keep "
                             "going through the cold pool\n", c, (long long) (bytes >> 20), cudaGetErrorString(err));
        return false;
    }
    f.buf = (char*) p;
    const CardBuf* b = (size_t) c < cb_.size() ? cb_[(size_t) c] : nullptr;
    f.arena.open(f.buf, slots, (int) row_bytes, &fill_scratch_drain, (void*) (intptr_t) (b ? b->dev : 0));
    std::fprintf(stderr, "fnx: zero boot: card %d cuts cold rows into %lld MiB of pinned fill scratch: %d slots of "
                         "%lld + %lld bytes (FNX_ZB_FILL_SCRATCH_MIB=%s on a %.1f GiB ceiling, drained when the ring "
                         "wraps rather than at the batch end)\n", c, (long long) (bytes >> 20), slots,
                 (long long) w.L[0].gu_e_stride, (long long) w.L[0].down_e_stride,
                 named && *named ? named : "auto", hard_gib);
    return true;
}

// slots [to, from) of card c's arena pool, just given back empty: each takes one of the pool's experts not in a slot,
// the hottest first (the profile's score), copied in from its host copy (the card idle). Nothing lent then means every
// expert is in a slot, which the plan's early return relies on (cache_plan, moe.cuh)
void Engine::arena_refill(int c, int from, int to) {
    ExpertCache& ec = m_.cards[c].ec;
    const CardW& w = m_.cards[c];
    const int p = ec.arena_pool, s0 = ec.s0[p];
    const bool zb = fnx::zero_boot();
    std::vector<int> slot_of((size_t) NL * NEXP);
    ck(cudaMemcpy(slot_of.data(), ec.slot_of, slot_of.size() * sizeof(int), cudaMemcpyDeviceToHost), "arena: slots");
    std::vector<int> out;   // the pool's experts not in a slot
    for (int l = 0; l < NL; ++l)
        if (ec.pool_of[l] == p)
            for (int e = 0; e < NEXP; ++e)
                if (slot_of[(size_t) l * NEXP + e] < 0) out.push_back(l * NEXP + e);
    std::stable_sort(out.begin(), out.end(), [&](int a, int b) { return m_.score[(size_t) a] > m_.score[(size_t) b]; });
    // A zero boot starts with every expert out of a slot, which is the state this throw reads as an inconsistency; the
    // seats fill from the file as experts fire, and a refill that finds no bytes leaves the seat open for the next one.
    // Off, this is the same arithmetic it always was.
    if (!zb && ec.arena_full && to == 0 && (int) out.size() > from)
        throw std::runtime_error("arena: " + std::to_string(out.size()) + " experts out of a slot, " + std::to_string(from) + " slots to take them");
    const int n = std::min((int) out.size(), from - to);
    std::vector<int> owner((size_t) (from - to), -1);
    int no_body = 0;   // slots this refill could not fill because the expert's pair is not there yet
    int from_l3 = 0;   // slots it filled by cutting the expert out of the file into its layer's cold pool (FNX_ZERO_BOOT)
    int from_scratch = 0;   // ... or straight into the seat, out of the card's own pinned ring (FNX_ZB_FILL_SCRATCH)
    const bool scratch = zb_fill_scratch_on() && fill_scratch_open(c);
    std::vector<const char*> epg((size_t) NL * NEXP), epd(epg.size());
    ck(cudaMemcpy(epg.data(), ec.ep_gu, epg.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    ck(cudaMemcpy(epd.data(), ec.ep_dn, epd.size() * sizeof(char*), cudaMemcpyDeviceToHost), "arena: tables");
    for (int k = 0; k < n; ++k) {
        const int i = out[(size_t) k], s = to + k;
        const LayerW& L = w.L[(size_t) (i / NEXP)];
        char* at = ec.pool[p] + (size_t) s * ec.slot_bytes[p];
        // Both halves of the pair or neither: an expert whose page-locked original is not there yet cannot be copied,
        // and claiming the seat anyway would publish a row nobody wrote. Leave the seat empty (its owner stays -1) and
        // leave the expert out of a slot, so it is offered again at the next refill. Off, a full arena means every
        // expert here has an original, so this never fires and the count stays 0.
        // FNX_ZERO_BOOT: a zero boot made no page-locked pair, so expert_body_fill() (engine.cu:225) cuts the row out
        // of the model's own mapping -- out of the cold pool when the row is already sitting there READY, out of the
        // card's own pinned scratch when it is not (FNX_ZB_FILL_SCRATCH) -- and hands it over for exactly as long as
        // the two copies below take, then gives it back, so the pool's bound can be spent on somebody hotter. A pool that
        // is still building the row, or has no room for one, leaves the seat empty for the next refill rather than
        // publishing a row nobody wrote. Off, this is the same two table reads it always was.
        const char* src_gu = nullptr;
        const char* src_dn = nullptr;
        int fslot = fnx::fill::kNoSlot;
        fnx::l3::Pool* pool = expert_body_fill(fill_[(size_t) c].arena, scratch, w, i, &src_gu, &src_dn, &fslot);
        if (!src_gu || !src_dn) {
            ++no_body;
            continue;
        }
        ck(cudaMemcpy(at, src_gu, L.gu_e_stride, cudaMemcpyDefault), "arena: refill");
        ck(cudaMemcpy(at + ec.dn_off[p], src_dn, L.down_e_stride, cudaMemcpyDefault), "arena: refill");
        // cudaMemcpy is synchronous: the card has read every byte of the scratch by the time the call returns, so the
        // slot is the ring's again right here. That is the one road that never needs the ring to drain itself, and
        // the reason both roads share one arena instead of two buffers of different sizes.
        if (fslot >= 0) {
            fill_[(size_t) c].arena.give_back(fslot);
            ++from_scratch;
        }
        if (pool) {
            // Copied into a seat on the card: the room is the pool's again, and NOW is the moment to say so.
            // release()'s default is keep=true, which hands the row straight back and leaves it READY in the bound
            // -- a host duplicate of bytes that live in VRAM from here on, and the reason a 2026-12-31 grow boot
            // reached 27,900 built / 16,088 ready on a 16,383 MiB bound whose rows the tier then could not use:
            // the arena and the hydrate seats had already spent it on themselves, so the prompt's and the tier's
            // asks found 3,422 of their ~37,000 rows (logs/tmp/s8z_b1c_systest.log:71/:79/:82). keep=false offers
            // the row as an eviction candidate the instant the copies are done: below the bound it changes nothing
            // (l3_pool.hpp:295 returns without a lock), and at the bound it is the coldest possible offer, because
            // a seated row is one the decode will not ask for until something replaces the seat.
            pool->release(i % NEXP, /*keep=*/false);
            ++from_l3;
        }
        epg[(size_t) i] = at;
        epd[(size_t) i] = at + ec.dn_off[p];
        slot_of[(size_t) i] = s0 + s;
        owner[(size_t) k] = i;
    }
    if (from_l3 || from_scratch || no_body)
        std::fprintf(stderr, "fnx: arena: %d of %d slots filled, %d of them cut from the file into the cold pool, %d"
                             " cut into the card's fill scratch; %d stayed empty\n",
                     n - no_body, n, from_l3, from_scratch, no_body);
    ck(cudaMemcpy(ec.ep_gu, epg.data(), epg.size() * sizeof(char*), cudaMemcpyHostToDevice), "arena: tables");
    ck(cudaMemcpy(ec.ep_dn, epd.data(), epd.size() * sizeof(char*), cudaMemcpyHostToDevice), "arena: tables");
    ck(cudaMemcpy(ec.slot_of, slot_of.data(), slot_of.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: slots");
    ck(cudaMemcpy(ec.owner + s0 + to, owner.data(), owner.size() * sizeof(int), cudaMemcpyHostToDevice), "arena: owners");
}

namespace {
// FNX_ZERO_BOOT_HYDRATE: the switch, said once, because two places ask for it and their answers have to be one
// answer -- the refill, and the serve loop that decides how long to sleep before the next quiet boundary.
bool zero_hydrate_on() {
    static const bool v = fnx::zero_boot() && env_int("FNX_ZERO_BOOT_HYDRATE", 1) != 0;
    return v;
}
// How long the serve loop should wait before its next look: -1 until the refill has been asked once (armed, and what
// it will find is unknown), 0 while it has nothing to come back for soon, 1 while seats are still waiting for their
// bytes. The thread that takes a quiet boundary is the only one that writes it.
std::atomic<int> s_zh_wait{-1};
}  // namespace

// Does the idle refill still have empty seats to fill? A caller that sleeps between quiet boundaries asks this: a
// five second sleep between looks is what h_zb1 waited 30 s idle on and bought one tick with. Off, and once the refill
// has either filled what it could or stopped making progress, the answer is false -- and the loop goes back to the
// wait it has always used, which still comes back for the refill every five seconds.
bool Engine::zero_hydrate_pending() {
    return zero_hydrate_on() && s_zh_wait.load(std::memory_order_relaxed) != 0;
}

// FNX_ZERO_BOOT: the seats a zero boot left empty fill from the file while the run is quiet, hottest first. Opening
// every tier with seats nobody owns is what makes the start-up cheap; it also means the first requests after it read
// experts the start-up never loaded. This pass closes that gap off the critical path: the server calls it only at its
// quiet boundary, with no window in flight, and it touches only the seats whose owner is still -1 -- a refill writes
// every slot in its range, so it cannot be pointed at a handful of free seats. The order is the residency profile's
// (data/expert-routes.bin), exactly the order a refill would have used, and the bytes come from the same place a
// refill takes them (expert_body): the page-locked originals if the loader made them, otherwise the file. With the
// switch off nothing here runs, so a run that never asked for a zero boot never sees any of it.
//
// j_zb1 is what it costs when three parts of that rule are missing, so all three are part of it now:
//   * every pool, not just the arena's. A model's layers sit in up to EC_POOLS pools (model.hpp:104-107), and this
//     pass looked at ec.arena_pool alone. A run without FNX_ARENA has that pool number at -1 (model.hpp:119), so
//     card 0 and card 1 were both skipped: the tier's own refill seated 1,872 rows in 30 s while the cards seated 0
//     of theirs, and the decode stayed at 7.4 tok/s with 45,056 expert rows read out of the file per card.
//   * both cards, or neither. A slot holds one card's slice of a matrix, so an expert seated on card 0 alone is half
//     a pair: card 1 still answers it out of its cold pool, and the seat bought nothing. A candidate is seated only
//     when every card that lacks it has a free seat in the pool its layer belongs to AND bytes that fit that seat,
//     and every row this attempt borrowed is handed back whole when any one of them does not.
//   * the model's pages back. The rows a tick cut out of the file go back to the host once the card has them
//     (Model::zb_drain_spans), because a refill that runs for minutes is otherwise what pushes the engine's own
//     tables into swap -- the same accounting a prompt pass has to keep (src/model.cpp's FNX_ZB_DRAIN note).
int Engine::zero_hydrate(int max_rows) {
    const bool on = zero_hydrate_on();
    if (!on || max_rows <= 0) return 0;
    static bool said_start = false;
    static long long seated_total = 0, said_at = 0;
    static bool said_done = false;
    static int no_progress = 0;
    constexpr long long HYDRATE_LOG_SEATS = 256;   // a line every this many seats, so a quiet hour stays quiet
    if (!said_start) {
        said_start = true;
        std::fprintf(stderr, "fnx: zero boot: idle refill armed: at most %d seats a quiet boundary, hottest first\n", max_rows);
    }
    int filled = 0, from_l3 = 0, from_scratch = 0, empty_seats = 0, scanned = 0;
    // One window of one card's cache: the seats in it nobody owns, and the owners read back so they can be written
    // once instead of one memcpy per expert.
    struct Win {
        int pool = -1;
        int n_win = 0;
        std::vector<int> owner;      // the window's owners, as the card has them now
        std::vector<int> seats;      // the seats inside it that answer EMPTY, window slot numbers
        size_t at = 0;               // the next of those seats to hand out
        bool dirty = false;
    };
    // One card: the tables it seats into, the windows it can seat into, and what it still has to give back.
    struct Ctx {
        CardBuf* b = nullptr;
        CardW* w = nullptr;
        std::vector<int> slot_of;                       // [NL * NEXP]: the expert's slot, or -1
        std::vector<const char*> gu, dn;                // [NL * NEXP]: where its bytes are published
        std::vector<int> win_of;                        // [NL]: which window this layer's pool is, or -1
        std::vector<Win> wins;
        std::vector<std::pair<int, fnx::l3::Pool*>> held;   // rows read out of the file, released after the copies
        std::vector<std::vector<int>> read_e;           // per layer: which experts came from the file
        bool fill_ok = false;                           // this card's fill scratch is pinned and in play (M2)
        int put = 0;
    };
    std::vector<Ctx> ctx((size_t) NCARD);
    for (int c = 0; c < NCARD; ++c) {
        Ctx& x = ctx[(size_t) c];
        x.b = &*cb_[c];
        x.w = &m_.cards[c];
        ExpertCache& ec = x.w->ec;
        // With FNX_ARENA the arena's window says how many of that pool's slots are free of K/V; every other pool --
        // and every pool when no arena is lending -- is in play whole.
        const int arena_win = arena_cap_ ? arena_slots_for(c, arena_w_) : -1;
        fnx::seat::HydrateWin hw[EC_POOLS];
        const int nw = fnx::seat::hydrate_windows(ec.n, ec.n_pools, ec.arena_pool, arena_win, hw, EC_POOLS);
        if (nw <= 0) continue;
        ck(cudaSetDevice(x.b->dev), "set");
        ck(cudaDeviceSynchronize(), "zero boot: hydrate idle");   // the caller is at a quiet boundary: make it real
        // cudaHostAlloc registers with the current device, so this is where the ring gets pinned -- not from the
        // candidate loop below, which asks about experts while some other card is current.
        x.fill_ok = zb_fill_scratch_on() && fill_scratch_open(c);
        ++scanned;
        x.slot_of.assign((size_t) NL * NEXP, -1);
        x.gu.assign((size_t) NL * NEXP, nullptr);
        x.dn.assign((size_t) NL * NEXP, nullptr);
        ck(cudaMemcpy(x.slot_of.data(), ec.slot_of, x.slot_of.size() * sizeof(int), cudaMemcpyDeviceToHost), "zero boot: slots");
        ck(cudaMemcpy(x.gu.data(), ec.ep_gu, x.gu.size() * sizeof(char*), cudaMemcpyDeviceToHost), "zero boot: tables");
        ck(cudaMemcpy(x.dn.data(), ec.ep_dn, x.dn.size() * sizeof(char*), cudaMemcpyDeviceToHost), "zero boot: tables");
        x.win_of.assign((size_t) NL, -1);
        x.read_e.resize((size_t) NL);
        for (int k = 0; k < nw; ++k) {
            Win wn;
            wn.pool = hw[(size_t) k].pool;
            wn.n_win = hw[(size_t) k].n_win;
            wn.owner.assign((size_t) wn.n_win, fnx::seat::EMPTY);
            ck(cudaMemcpy(wn.owner.data(), ec.owner + ec.s0[wn.pool], wn.owner.size() * sizeof(int), cudaMemcpyDeviceToHost),
               "zero boot: owners");
            wn.seats = fnx::seat::free_seats(wn.owner.data(), wn.n_win, max_rows);
            if (wn.seats.empty()) continue;   // this window has nothing left to seat: the plan will not be asked to
            empty_seats += (int) wn.seats.size();
            for (int l = 0; l < NL; ++l)
                if (ec.pool_of[l] == wn.pool) x.win_of[(size_t) l] = (int) x.wins.size();
            x.wins.push_back(std::move(wn));
        }
    }
    // The experts at least one card has no seat for, hottest first. A card with no window to seat into is not asked
    // about: what it lacks it cannot take, and the pairing rule below reads only the cards that can.
    std::vector<const int*> slot_ptrs((size_t) NCARD, nullptr);
    for (int c = 0; c < NCARD; ++c)
        if (!ctx[(size_t) c].wins.empty()) slot_ptrs[(size_t) c] = ctx[(size_t) c].slot_of.data();
    const std::vector<int> cand = fnx::seat::hydrate_candidates(slot_ptrs.data(), NCARD, NL * NEXP, m_.score.data());
    // The rows this tick is about to seat, brought in by several threads at once. They are strided reads of the
    // model's own mapping, and one thread at a time measured 0.38 GiB/s of a 6.4 GB/s device on this very file; the
    // refill that took a 30 s idle window to seat 24 rows is that shape. The candidate list is every empty seat of
    // the model ranked by the route file -- 24,576 entries -- while a tick seats max_rows, so warming more than twice
    // what the tick can take would read rows it throws away. A card that already has the expert, or has no window for
    // its layer, is not warmed either: this tick would not seat it.
    if (!cand.empty()) {
        const size_t n_pre = std::min<size_t>(cand.size(), (size_t) std::max(1, max_rows) * 2);
        const double t_pre = fnx::load_trace_on() ? fnx::load_ms() : 0.0;
        std::atomic<unsigned long long> warmed{0};
        fnx::seat::fan_out((int) n_pre, fnx::seat::cut_threads(), [&](int a, int b) {
            for (int t = a; t < b; ++t) {
                const int i = cand[(size_t) t];
                const int l = i / NEXP;
                for (int c = 0; c < NCARD; ++c) {
                    Ctx& x = ctx[(size_t) c];
                    if (x.slot_of.empty() || x.slot_of[(size_t) i] >= 0) continue;
                    if (l >= (int) x.win_of.size() || x.win_of[(size_t) l] < 0) continue;
                    if (l >= (int) x.w->cold_pool.size() || !x.w->cold_pool[(size_t) l]) continue;
                    const fnx::expert_fill::RowGeo& geo = x.w->cold_pool[(size_t) l]->geo;
                    if (fnx::expert_fill::touch_row(geo, (long long) (i % NEXP)))
                        warmed += (unsigned long long) (geo.gs + geo.ds);
                }
            }
        });
        fnx::load_add("zero boot: hydrate rows prewarmed from the file", fnx::load_ms() - t_pre,
                      (long long) warmed.load(std::memory_order_relaxed));
    }
    int put = 0;   // experts seated on every card that was missing them, and the tick's own cap
    for (int i : cand) {
        if (put >= max_rows) break;
        const int e = i % NEXP;
        // First pass: does every card that lacks this expert have a seat for it AND bytes that fit that seat? The
        // rows this question borrows from a cold pool are only kept once the answer is yes on every card.
        int widx[NCARD];
        const char* sgu[NCARD];
        const char* sdn[NCARD];
        fnx::l3::Pool* pool[NCARD];
        int fslot[NCARD];   // the fill scratch's answer, when the bytes are the card's own (M2: FNX_ZB_FILL_SCRATCH)
        bool ok = true;
        for (int c = 0; c < NCARD; ++c) {
            widx[c] = -1;
            sgu[c] = nullptr;
            sdn[c] = nullptr;
            pool[c] = nullptr;
            fslot[c] = fnx::fill::kNoSlot;
            Ctx& x = ctx[(size_t) c];
            if (x.slot_of.empty() || x.slot_of[(size_t) i] >= 0) continue;   // this card has it in a seat already
            const int l = i / NEXP;
            if (l >= (int) x.win_of.size() || x.win_of[(size_t) l] < 0) {
                ok = false;   // no window for this layer: half a pair is not worth seating
                break;
            }
            Win& wn = x.wins[(size_t) x.win_of[(size_t) l]];
            if (wn.at >= wn.seats.size()) {
                ok = false;
                break;
            }
            const char* g = nullptr;
            const char* d = nullptr;
            fnx::l3::Pool* pl = expert_body_fill(fill_[(size_t) c].arena, x.fill_ok, *x.w, i, &g, &d, &fslot[c]);
            if (!g || !d) {
                ok = false;
                break;
            }
            const ExpertCache& ec = x.w->ec;
            const LayerW& L = x.w->L[(size_t) l];
            if (L.gu_e_stride > ec.dn_off[wn.pool] || ec.dn_off[wn.pool] + L.down_e_stride > ec.slot_bytes[wn.pool]) {
                if (pl) pl->release(e);   // the row would land outside the slot: give it straight back
                else if (fslot[c] >= 0) fill_[(size_t) c].arena.give_back(fslot[c]);   // ... and the scratch's too
                ok = false;
                break;
            }
            widx[c] = x.win_of[(size_t) l];
            sgu[c] = g;
            sdn[c] = d;
            pool[c] = pl;
        }
        if (!ok) {
            for (int z = 0; z < NCARD; ++z) {
                if (pool[z]) pool[z]->release(e);   // the pair waits for its other card: the pool keeps its row
                else if (fslot[z] >= 0) fill_[(size_t) z].arena.give_back(fslot[z]);   // never copied: the ring has it
            }
            continue;
        }
        // Second pass: seat it on every card that was missing it. The slot's bytes ride the card's own stream and the
        // tables are written after a sync, so a plan can never see a row whose bytes are still on their way.
        for (int c = 0; c < NCARD; ++c) {
            if (widx[c] < 0) continue;
            Ctx& x = ctx[(size_t) c];
            ExpertCache& ec = x.w->ec;
            Win& wn = x.wins[(size_t) widx[c]];
            const int s = wn.seats[wn.at], p = wn.pool;
            const LayerW& L = x.w->L[(size_t) (i / NEXP)];
            ck(cudaSetDevice(x.b->dev), "set");
            char* at = ec.pool[p] + (size_t) s * ec.slot_bytes[p];
            if (fslot[c] >= 0) {
                // Both halves of one seat from one slot, and the slot marked in flight before the lock leaves the
                // block. fill_arena.hpp's drain only frees what was already in flight when it fenced, so "published
                // before the sync" is the whole contract -- and one row of scratch (the design this replaces) would
                // have had the next fill overwrite bytes this transfer had not read yet.
                std::lock_guard<fnx::fill::Arena> hold(fill_[(size_t) c].arena);
                ck(cudaMemcpyAsync(at, sgu[c], L.gu_e_stride, cudaMemcpyDefault, (cudaStream_t) 0), "zero boot: hydrate");
                ck(cudaMemcpyAsync(at + ec.dn_off[p], sdn[c], L.down_e_stride, cudaMemcpyDefault, (cudaStream_t) 0),
                   "zero boot: hydrate");
                fill_[(size_t) c].arena.publish(fslot[c]);
            } else {
                ck(cudaMemcpyAsync(at, sgu[c], L.gu_e_stride, cudaMemcpyDefault, (cudaStream_t) 0), "zero boot: hydrate");
                ck(cudaMemcpyAsync(at + ec.dn_off[p], sdn[c], L.down_e_stride, cudaMemcpyDefault, (cudaStream_t) 0),
                   "zero boot: hydrate");
            }
            x.gu[(size_t) i] = at;
            x.dn[(size_t) i] = at + ec.dn_off[p];
            x.slot_of[(size_t) i] = ec.s0[p] + s;
            wn.owner[(size_t) s] = i;
            wn.dirty = true;
            ++wn.at;
            ++x.put;
            ++filled;
            if (pool[c]) {
                x.held.push_back({e, pool[c]});   // copied out of the pool's pinned row: released after the sync
                x.read_e[(size_t) (i / NEXP)].push_back(e);
                ++from_l3;
            } else if (fslot[c] >= 0) {
                // The file pages behind a scratch cut are the same pages a pool cut touched, so the drain that hands
                // them back to the host has to hear about them from this road too (Model::zb_drain_spans).
                x.read_e[(size_t) (i / NEXP)].push_back(e);
                ++from_scratch;
            }
        }
        ++put;
    }
    empty_seats -= filled;
    for (int c = 0; c < NCARD; ++c) {
        Ctx& x = ctx[(size_t) c];
        if (!x.w || !x.put) continue;
        ExpertCache& ec = x.w->ec;
        ck(cudaSetDevice(x.b->dev), "set");
        // fence BEFORE the wait: every scratch slot published at or below this number is one the card has read when
        // the sync returns, and only those go back. A second thread (an arena refill on the same card) publishing
        // between the fence and the settle keeps its slot, which is exactly what the generation is for.
        const unsigned long long fill_gen = fill_[(size_t) c].arena.fence();
        ck(cudaDeviceSynchronize(), "zero boot: hydrate bytes");
        fill_[(size_t) c].arena.settle(fill_gen);
        // The same reason as the arena refill above: these rows were copied into L1/L2 seats and the sync says the
        // copies are on the card, so a host copy of one is bound spent on a row nobody can ask for. The two asks
        // that ABORT a seat (the stride test, and the pair waiting on its other card) keep the default: those rows
        // never landed anywhere, and the next refill will want them.
        for (const std::pair<int, fnx::l3::Pool*>& h : x.held) h.second->release(h.first, /*keep=*/false);
        x.held.clear();
        ck(cudaMemcpy(ec.ep_gu, x.gu.data(), x.gu.size() * sizeof(char*), cudaMemcpyHostToDevice), "zero boot: tables");
        ck(cudaMemcpy(ec.ep_dn, x.dn.data(), x.dn.size() * sizeof(char*), cudaMemcpyHostToDevice), "zero boot: tables");
        ck(cudaMemcpy(ec.slot_of, x.slot_of.data(), x.slot_of.size() * sizeof(int), cudaMemcpyHostToDevice), "zero boot: slots");
        for (Win& wn : x.wins)
            if (wn.dirty)
                ck(cudaMemcpy(ec.owner + ec.s0[wn.pool], wn.owner.data(), wn.owner.size() * sizeof(int),
                              cudaMemcpyHostToDevice), "zero boot: owners");
        // Step 8z M3 column 2 (FNX_L3_DROP_PROMOTED): every expert named below has just been put onto this card's
        // first tier, and the device sync above is what says the bytes are on the card -- so a page-locked copy of the
        // same row in this layer's cold pool is bound spent on a row nobody can ask for any more. The rows that came
        // OUT of the pool are already given back by the release(keep=false) just above; this is the other road, the
        // one a Step 8z M3 seed can now create: the pass that seeded the pool is not the pass that hydrates the row,
        // so the frame would otherwise sit there until the LRU picked it. drop_if_unpinned() takes only a frame with
        // no reference on it -- drop_locked() re-checks the count after the state has moved and rolls the state back
        // when a reader arrived in between -- so a decode worker copying the row right now keeps it.
        // Off (FNX_L3_DROP_PROMOTED=0): not one call, and the pool holds what it held.
        if (fnx::seat::l3_drop_promoted()) {
            for (int l = 0; l < NL; ++l) {
                std::vector<int>& es = x.read_e[(size_t) l];
                if (es.empty() || (size_t) l >= x.w->cold_pool.size() || !x.w->cold_pool[(size_t) l] ||
                    !x.w->cold_pool[(size_t) l]->pool)
                    continue;
                fnx::l3::Pool* pl = x.w->cold_pool[(size_t) l]->pool.get();
                for (int e : es) (void) pl->drop_if_unpinned(e);
            }
        }
        // The file pages this card read go back to the host, coalesced into the runs it actually touched so a cold
        // neighbour's page is not handed over for nothing.
        if (m_.zb_drain_wanted()) {
            for (int l = 0; l < NL; ++l) {
                std::vector<int>& es = x.read_e[(size_t) l];
                if (es.empty() || (size_t) l >= x.w->cold_pool.size() || !x.w->cold_pool[(size_t) l]) continue;
                const fnx::expert_fill::RowGeo& geo = x.w->cold_pool[(size_t) l]->geo;
                if (!geo.ok) continue;
                std::sort(es.begin(), es.end());
                for (size_t k = 0; k < es.size();) {
                    size_t z = k;
                    while (z + 1 < es.size() && es[z + 1] == es[z] + 1) ++z;
                    fnx::expert_fill::Span sp[3];
                    if (fnx::expert_fill::read_spans(geo, es[k], es[z] + 1, sp) == 3) m_.zb_drain_spans(sp, 3);
                    k = z + 1;
                }
                es.clear();
            }
        }
    }
    // The tier's own empty seats, at the same quiet boundary and in the same order. It packs its rows from the bank
    // a demote is slowest to hand back, which is the part of this the cards' pool order cannot say for it.
    const int tier_placed = fnx::l2::idle_fill(m_, max_rows);   // the tier counts and prints its own rows, so the two
    // do not add up twice here: only the tally below reads this number
    seated_total += filled;
    if (filled && (seated_total >= said_at + HYDRATE_LOG_SEATS || said_at == 0)) {
        said_at = seated_total;
        std::fprintf(stderr, "fnx: zero boot: idle refill has seated %lld of the cards' experts in all; %d seats still empty\n",
                     seated_total, empty_seats);
    }
    if (!filled && !tier_placed && !empty_seats && scanned && !said_done) {
        said_done = true;
        std::fprintf(stderr, "fnx: zero boot: idle refill has no empty card seat left (%lld seated in all)\n", seated_total);
    }
    // How long the serve loop may sleep before its next look. It shortens only while this pass still has seats that
    // its own tick can fill; once the pass has said it is done, or has moved nothing for 8 ticks in a row, the loop
    // goes back to the five seconds it has always waited -- a seat whose bytes cannot be had is not worth waking for
    // twenty times a second forever, and a request must never queue behind a refill that has nothing left to do.
    no_progress = (filled + tier_placed == 0) ? no_progress + 1 : 0;
    const bool stale = said_done || no_progress >= 8;
    s_zh_wait.store(fnx::seat::hydrate_pending(on, stale, empty_seats, filled + tier_placed) ? 1 : 0,
                    std::memory_order_relaxed);
    return filled;
}

// ------------------------------------------------------------------ a graduation's organs, seated in the cards
//
// C36's ledger (src/l2_naturalize.hpp) says which organs a graduation produced and where their bytes live, and
// C38's mark_l1_owned() has already made the cards' residency plan reserve a seat for every one of them and leave
// the rows they displace to the L2 tier (l2_offload.cu:4347-4390). What is left is the seat write itself: read the
// row out of the `.bank128` it lives in, put each card's slice of it into the seat that card agreed to give, and
// publish the two address tables. It happens at one boundary and one only -- the cards' streams synced, no graph
// reading the tables, no bank leased, no decode worker holding a weight -- because a seat write under a graph that
// is still reading it is what this engine calls Xid 13.
//
// The state is one thread's and one process's: the serve loop's quiet boundary is its only caller
// (tools/sfnx.cpp:1315), and the verdicts cached below are decided once per organ. Same shape as the statics
// zero_hydrate keeps above, and the same reason -- a seat layout half-decided between two windows is a layout
// nothing asked for, and design 4.1's promise is that a restart comes back to the same one.
namespace {
// One `.bank128` this ledger points into, opened once. A Reader is a lease rather than a value (bank128.hpp:1216:
// it holds a descriptor, it cannot be copied) so the vector holds pointers, and what a RowGeo points at stays
// valid as the vector grows. `rd` empty means the path refused, once, and says the same thing to every organ.
struct NatBank {
    std::string path;
    std::unique_ptr<fnx::bank128::Reader> rd;
    std::string why_open;
    // A delta bank's meta row -- the basis vectors, or the channel mask (delta_decode.hpp:265).  Read once per bank
    // rather than once per organ: rank 2 over this model's width is 39 MB of basis, and a quiet boundary seats 16
    // organs, so an unread meta row would be 16 preads of the same bytes.  `meta_why` non-empty is the bank's
    // permanent answer, and every organ naming it gets that sentence instead of another read.
    fnx::delta::Meta meta;
    bool meta_asked = false;   // the load was attempted: a delta bank's meta row is read once, not once an organ
    std::string meta_why;
};

// The three segments a bank's row really is, in the order the row was cut out of the model: gate's rows, up's rows,
// and the down matrix's rows.  Not two per card: a bank is cut from the file at the full FF width, and each card's
// seat is its own slice of the same three (l2_naturalize.hpp's wide_geometry and gather_card, which the desk tests
// check against expert_fill's own row_geometry and fill_row).
constexpr int NAT_WIDE_SEGS = 3;

// What this process decided about one organ, once. `asked` caches the verdict, so a bank is opened, its row table
// searched and its check value compared one time per organ and not one time per quiet boundary -- and a refusal is
// permanent, because a mount an operator brings up later is a restart, not a seat to keep guessing about.
struct NatRow {
    bool asked = false;
    bool ok = false;
    std::string why;
    int bank = -1;                  // index into NatState::banks
    long long row_id = -1;
    std::size_t bytes = 0;
    // How wide the row was cut and where each card's bytes sit inside it.  A row is the model's wide row -- gate's
    // rows, then up's, then down's rows at the full FF width -- and a card's seat is the same expert at that card's
    // FF slice, so the row is *gathered* into the seats rather than read at a per-card offset.  The sums of the two
    // views agree when the slices tile the FF width, which is exactly why an arithmetic check alone cannot see the
    // difference: card 0 of a 2-card row read at offset 0 and cut to its seat length lands half of it in the wrong
    // matrix, and the bytes underneath it are then decoded in a block format they were never written in.
    fnx::nat::WideGeo wide;
    bool said = false;              // its refusal has been printed: one sentence per organ, not one per boundary
    // ---- a delta row, decided the same one time.  The row a difference adds itself onto lives in another bank
    // (the ledger's `base=`), and what lands in a seat is not one matrix: it is gate's rows and up's rows in one
    // block type and the down matrix's rows in another.  So the row is described by the three segments it really
    // is, each named by ggml's own type name rather than guessed from a byte count, and delta_decode.hpp refuses a
    // row whose segments do not add up to its width.
    bool is_delta = false;
    std::size_t delta_bytes = 0;      // the delta row's own bytes, read out of `bank`
    int base_bank = -1;               // index into NatState::banks, for the base row
    long long base_row = -1;          // and its row id (a delta's rows keep their base's ids)
    // What this organ's bytes answer to, by name.  A difference names the base it was learned on (the encoder's
    // fold, confirmed row for row against the base bank in front of us); a whole row names itself.  FNX_PF_DELTA_SWAP
    // is the only thing that asks for either, so with the switch off neither string is ever folded.
    std::string base_hex;               // the base bank's digest, for a delta
    unsigned long long base_crc = 0;    // and that base row's own check value
    std::string land_hex;               // a whole row's own bank digest
    unsigned long long land_crc = 0;    // and that row's own check value
    fnx::delta::Seg segs[NAT_WIDE_SEGS];
    int seg_type[NAT_WIDE_SEGS] = {};   // the ggml type behind each segment's name
    int n_segs = 0;
};

// One naturalized seat, as the party that filled it remembers it: which card's pool and seat, which expert answers
// from there, and which generation of the swap ledger wrote the line naming it. FNX_PF_DELTA_SWAP is the only thing
// that fills this list, and it exists because a seat is not the organ's forever -- an arena lend takes the slot back
// (arena_set), and the ledger has to stop promising a base that is no longer sitting in front of it.
struct NatSeat {
    int card = -1;
    int pool = -1;
    int seat = -1;
    int expert = -1;                  // layer * NEXP + expert: the ledger's own row number
    unsigned long long gen = 0;
};

struct NatState {
    bool armed = false;
    bool done = false;
    bool why_said = false;      // one bad line says what it got wrong, once, and then the loop stays quiet
    bool ready_valid = false;   // `ready`/`ready_org` match the verdicts; cleared by a read that just failed
    int seated = 0;             // organs whose bytes landed in the cards, over the life of the process
    std::vector<unsigned char> landed_once;
                                // one flag per ledger line: this run put this organ on the cards at least once.
                                // `seated` is the count of these, not the number of copies made -- a seat the arena
                                // lends away and this pass fills again is one seat, and summing the copies is what
                                // made run/20261224-032246 close with "48 of 48 ... 33 already answered" over 48
                                // organs.
    int said_at = 0;            // the tally the last progress line was printed at
    int no_progress = 0;        // boundaries in a row that seated nothing: three and the pass says it is done
    int plans = 0;              // boundaries a plan has been asked about.  The first one is the only moment the
                                // cards' own seats are still the boot's own answer, so it is the one boundary whose
                                // "this organ already answers" is worth naming: after it, a seat the pass itself
                                // filled would look like a seat the boot filled.
    int held_said = 0;          // "already answers" lines printed at the first boundary: 16, then one summary
    std::vector<fnx::nat::Organ> organs;      // the ledger, as read
    std::vector<NatRow> rows;                 // one verdict per ledger line
    std::vector<NatBank> banks;               // the banks opened to answer them
    std::vector<fnx::nat::Organ> ready;       // the organs a plan may be asked about, in the ledger's order
    std::vector<int> ready_org;               // the same, as indexes into `organs` and `rows`
    // What the process finally decided about each organ, over its whole life: one of l2_naturalize.hpp's OUT_ codes.
    // A plan answers for the organs it was handed this time, and the closing line has to answer for the ledger, so
    // the two are kept apart rather than one of them printed as if it were the other.
    std::vector<int> verdict;
    // Every seat a graduation holds right now, per card. A slot lent to K/V erases what sat in it, and the line
    // naming it has to be taken back with the slot -- so the seat, its expert and its generation are kept here for
    // the one path that takes a slot back (arena_set's lending side).
    std::vector<NatSeat> seats;
    // FNX_PF_DELTA_FOLD: how many registration refusals this process has printed. A fold that declines is not an
    // error - the row simply travels whole - so the reason is said a few times rather than once an organ an asset
    // happens to mention.
    int fold_said = 0;
    // FNX_PF_DELTA_FOLD_SRC: whether this process has read the streamed-row ledger yet. Read once, at the first
    // quiet boundary -- a ledger an operator edits mid-run is a restart, not a seat to keep re-reading.
    bool fold_src_done = false;
};
NatState& nat_state() {
    static NatState s;
    return s;
}

// FNX_L2_NATURALIZE_ROWS: organs one quiet boundary may seat. The cap bounds pick_seat's walk over a pool as much
// as it bounds the copies: a plan that seats 4,096 organs walks a full pool 4,096 times per card, which is seconds
// of host time spent in the one moment the run is supposed to be idle -- and idle time is exactly what a request
// that lands behind it waits through. 16 a boundary seats a 4,096-seat quota in 30 s of idle all by itself.
int nat_tick_rows() {
    static const int v = env_int("FNX_L2_NATURALIZE_ROWS", 16);
    return v > 0 ? v : 0;
}

inline std::string nat_hex(unsigned long long v) {
    char b[24];
    std::snprintf(b, sizeof b, "0x%016llx", (unsigned long long) v);
    return std::string(b);
}

// The name a log line calls an organ: the graduation's own id when the ledger carried one, its coordinates when it
// did not. Said the same way by the tier (l2_naturalize.hpp's delta_refusal) so two lines about one organ match.
inline std::string nat_name(const fnx::nat::Organ& o) {
    return o.organ_id.empty()
               ? ("layer " + std::to_string(o.layer) + ", expert " + std::to_string(o.expert))
               : o.organ_id;
}

// The two directions a delta needs, for one seat's segments, through ggml-cpu (ds4_gg_cpu.cpp) -- the same reader
// and writer that produced the GGUF's blocks, so a requantized row is written the way the file it came out of was.
// The context is the row's own verdict: the segment names were taken from the model's LayerW at arm time, so a name
// the row did not declare is a refusal here rather than a block type guessed at.  Both calls are function pointers
// into a struct delta_decode.hpp owns, which is why they take a `const void*` and not this Engine.
bool nat_codec_to_float(const void* ctx, const char* dtype, const unsigned char* row, std::size_t values,
                        float* out) {
    const NatRow* nr = static_cast<const NatRow*>(ctx);
    if (!nr || !dtype) return false;
    for (int k = 0; k < nr->n_segs; ++k) {
        if (nr->segs[k].dtype != dtype) continue;
        if (nr->segs[k].values != values) return false;
        return strata::ds4::gguf::gg_row_to_f32(nr->seg_type[k], row, (int64_t) values, out);
    }
    return false;
}

bool nat_codec_from_float(const void* ctx, const char* dtype, const float* row, std::size_t values,
                          unsigned char* dst) {
    const NatRow* nr = static_cast<const NatRow*>(ctx);
    if (!nr || !dtype) return false;
    for (int k = 0; k < nr->n_segs; ++k) {
        if (nr->segs[k].dtype != dtype) continue;
        if (nr->segs[k].values != values) return false;
        // The reason ggml gives back (an imatrix-only type, a value count that is not whole blocks) is the row's
        // segment count and format, which delta_decode.hpp already says more precisely than this could.
        std::string why;
        return strata::ds4::gguf::gg_quant_row(nr->seg_type[k], row, (int64_t) values, dst, why);
    }
    return false;
}

// Open one bank, once, and remember a refusal. Lifted out of resolve() (Step 3b-1) because the fold source ledger
// below opens banks too, and a bank opened twice by one process is two leases on the same file. check_src is left
// off because a graduated or noted organ is its own copy of the truth, not a re-cut of the model's file
// (bank128.hpp:1222-1227); a bank that will not open is remembered closed, so every line naming it gets the same
// refusal and the file is not opened again at every quiet boundary.
//
// The vector grows inside the call, so nothing above or below it may hold a reference into `st.banks` across it:
// take an index, or a Reader pointer (the Reader is heap-owned by a unique_ptr and does not move), never a NatBank&.
bool nat_open_bank(NatState& st, const std::string& p, int& bi_out, std::string& why) {
    int bi = -1;
    for (size_t z = 0; z < st.banks.size(); ++z)
        if (st.banks[z].path == p) {
            bi = (int) z;
            break;
        }
    if (bi < 0) {
        NatBank nb;
        nb.path = p;
        nb.rd.reset(new fnx::bank128::Reader());
        if (!nb.rd->open(p, why)) {
            nb.why_open = why;
            nb.rd.reset();
        }
        st.banks.push_back(std::move(nb));
        bi = (int) st.banks.size() - 1;
    }
    if (!st.banks[(size_t) bi].rd) {
        why = st.banks[(size_t) bi].why_open;
        if (why.empty()) why = p + ": refused earlier, and a bank is opened once";
        return false;
    }
    bi_out = bi;
    return true;
}

// FNX_PF_DELTA_FOLD + FNX_PF_DELTA_FOLD_SRC (Step 3b-1): note the rows that may stream as a base plus a
// difference, without seating anything.
//
// Step 3a wrote a fold entry for an organ this process *seated*: the graduation knew the row, so the tier was told
// about it on the way (engine.cu:2447-2494). Every other streamed row of a real run answered no_entry -- all
// 10,310 of them, in run/20261222-041141/s3aon/strata-tp.log:133 -- and nothing folded, because a tier that has
// never been told a row is a base, or is a difference, has no way to invent one.
//
// So this reads the asset an operator (or a Gate C runner) cut: one line per row, naming the difference bank and
// the base bank. What it promises is deliberately narrower than a graduation:
//
//   * no seat is chosen, no L1 weight is written, no lease is taken. The row keeps streaming; the only thing that
//     changes is that a prompt pass may answer it from bytes the tier already holds.
//   * the base is bound the way a graduation binds one -- the difference bank's own base_digest has to be the one
//     the named base bank's row table folds to, and the base row has to be the geometry this model's seats are.
//   * when the tier's own host copies of that row happen to be in front of us at this boundary, they are walked
//     and compared here too. They are usually *not*: a mirror lives while the bank under it is leased
//     (l2_banks.cu:1915-1929), and a quiet boundary leases nothing. Absent is therefore recorded as unchecked, not
//     as a refusal -- fold_plan() walks the same bytes on the pass that streams the row and refuses with
//     Why::Digest if they are not what the base says, which is where a mismatch has to be caught anyway.
//
// Refused lines are said up to eight times, then counted; the one summary line is what a Gate C verdict reads.
// Prefix is `l2pf: foldsrc:` and not `l2pf: fold:` so the two counts cannot be read as each other.
//
// `ledger` names the text ledger to read, and only Step 8b-3's reload ever passes one: a live process that distilled a
// newer difference asks for *that* file, and asking it must not silently get the catalog's difference shelf instead
// (`from_catalog` below wins over the environment by design at boot, and a reload that ignored the asked path would
// re-note the boot's answer and call it new). Null is the environment's own answer, byte for byte what every run
// before this one read.
int nat_fold_src_note(NatState& st, const Model& m, const std::string* ledger = nullptr) {
    if (st.fold_src_done) return 0;
    st.fold_src_done = true;
    const std::string path = ledger ? *ledger : fnx::deltafold::src_path();
    std::vector<fnx::deltafold::SrcRow> want;
    std::string err;
    // Step 4d: the catalog's difference shelf is the ledger, when the manifest holds one. The rows it yields go
    // through the *same* note below -- the tag has to be a difference, the base bank has to hold that row at this
    // model's width, and the base's own row table has to fold to the digest the difference was learned on -- so
    // nothing about a catalog row is trusted further than a hand-written line is. With the shelf empty, or the door
    // shut (the default), FNX_PF_DELTA_FOLD_SRC is read exactly as it has always been read.
    bool from_catalog = false;
    fnx::deltafold::CatalogCounts cc;
    std::string src_label = path;
    if (!ledger && fnx::l4cat::delta_armed()) {
        l4cat::Ledger& L = l4_state();
        if (!L.opened()) l4_note("fold source");   // a front end that never reached the load hook still gets its ledger
        if (L.opened() && fnx::deltafold::load_src_from_catalog(L, NL, NEXP, want, cc)) {
            from_catalog = true;
            src_label = std::string("the difference shelf of ") + fnx::l4cat::knob();
        }
    }
    if (!from_catalog) {
        if (!fnx::deltafold::load_src(path, NL, NEXP, want, err)) {
            std::fprintf(stderr, "fnx: l2pf: foldsrc: %s\n", err.c_str());
            return 0;
        }
    }
    if (want.empty()) {
        std::fprintf(stderr, "fnx: l2pf: foldsrc: %s names no row: nothing streams in two pieces\n",
                     src_label.c_str());
        return 0;
    }
    // Sized before the first note, exactly as the graduation path does it: an entry written into a table nobody
    // sized is a row that answers "no delta" for the life of the process (delta_fold.hpp:464).
    fnx::deltafold::ensure_rows(NL, NEXP);
    int noted = 0, refused = 0, checked = 0, unchecked = 0;
    // Step 3b-2: which of the noted rows answer with coefficients and which with masked channels. Said here because
    // the two are added by different kernels, and a Gate C that says "N rows noted" cannot tell a ledger that is
    // half ACTIVE_CHAN_DELTA from one that quietly never got past the low-rank branch.
    int noted_lr = 0, noted_ch = 0, noted_pl = 0;
    for (size_t q = 0; q < want.size(); ++q) {
        const fnx::deltafold::SrcRow& sr = want[q];
        std::string why;
        // ---- 1. the geometry this layer's seats really are, from the same LayerW/CardW a decode window reads.
        fnx::nat::WideGeo g;
        fnx::nat::CardGeo cgeo[NCARD];
        for (int c = 0; c < NCARD; ++c) {
            const CardW& cw = m.cards[(size_t) c];
            const LayerW& L = cw.L[(size_t) sr.layer];
            const int nf = L.down_e.n_in;
            cgeo[(size_t) c] = {cw.ff0,
                                cw.ff1,
                                (std::size_t) L.gu_e.row_bytes,
                                (std::size_t) L.gu_e.n_in,
                                (std::size_t) L.down_e.n_out,
                                (nf > 0 && nf % 32 == 0) ? ((std::size_t) L.down_e.row_bytes * 32) / (std::size_t) nf
                                                        : (std::size_t) 0,
                                L.gu_e_stride,
                                L.down_e_stride};
        }
        if (!fnx::nat::wide_geometry(cgeo, NCARD, g, err)) {
            why = "layer " + std::to_string(sr.layer) + ": " + err;
        }
        // ---- 2. the difference: bank, row, and the meta row that carries its basis vectors.
        std::string bpath, dpath;
        int bi = -1, bbi = -1;
        fnx::bank128::Reader* rd = nullptr;
        const fnx::bank128::Idx* idx = nullptr;
        if (why.empty()) {
            if (!fnx::bank128::resolve_ref(sr.bank, dpath, err)) {
                why = err;
            } else if (!nat_open_bank(st, dpath, bi, err)) {
                why = err;
            } else {
                rd = st.banks[(size_t) bi].rd.get();
                idx = &rd->index();
                // Step 3b-1 admits a LOWRANK_DELTA, Step 3b-2 an ACTIVE_CHAN_DELTA and Step 3b' a BITPLANE_SLICE,
                // for the same reason and with the same fail-closed checks below: the payload names channels of a
                // base the tier is already holding, so the GEMM answers with the base and the delta_apply kernel for
                // that tag adds the difference onto the answer. What is refused here is a bank that is not a
                // difference at all -- a whole-row tag would say "this row's payload is a row of the model", which
                // is what a fold entry must never mean. A plane's own debt (a unit recorded in its index) is paid
                // one step below, where the bytes of the bank can actually be asked (delta_fold.hpp src_tag_ok says
                // which tags are in at all).
                if (!fnx::deltafold::src_tag_ok(idx->tag))
                    why = dpath + " is a " + std::string(fnx::bank128::tag_name(idx->tag)) +
                          " bank, and a streamed row is only answered in two pieces by a difference:"
                          " LOWRANK_DELTA, ACTIVE_CHAN_DELTA or BITPLANE_SLICE";
                else if (idx->tag != fnx::bank128::tag_from_name(sr.tag))
                    why = dpath + " is a " + std::string(fnx::bank128::tag_name(idx->tag)) +
                          " bank, and the ledger line called it " + sr.tag;
                else if (!fnx::bank128::row_at(*idx, sr.row_id))
                    why = dpath + " holds no row " + std::to_string(sr.row_id);
            }
        }
        // ---- 3. the base it was measured over, and the digest both banks agree on.
        const fnx::bank128::Row* brow = nullptr;
        std::string hex;
        if (why.empty()) {
            if (!fnx::bank128::resolve_ref(sr.base, bpath, err)) {
                why = err;
            } else if (!nat_open_bank(st, bpath, bbi, err)) {
                why = "the base " + bpath + ": " + err;
            } else {
                // rd was taken before this push; the Reader is heap-owned, so it is still the same object.
                const fnx::bank128::Idx& bidx = st.banks[(size_t) bbi].rd->index();
                brow = fnx::bank128::row_at(bidx, sr.row_id);
                if (!brow) {
                    why = "the base " + bpath + " holds no row " + std::to_string(sr.row_id) +
                          ", which is the row this difference carries: a delta's rows keep their base's ids";
                } else if (brow->bytes != g.bytes) {
                    why = bpath + " row " + std::to_string(sr.row_id) + " is " + std::to_string(brow->bytes) +
                          " bytes and layer " + std::to_string(sr.layer) + "'s seats are " + std::to_string(g.bytes) +
                          " at the FF width " + std::to_string(g.ffn) + ": the base was cut at a different width than"
                          " the cards hold it";
                } else if (!fnx::delta::base_digest_of_index(bidx, sr.base, hex, err)) {
                    why = "the base " + bpath + ": " + err;
                } else if (idx->delta.base_digest != hex) {
                    why = dpath + " was learned on a base that folds " + idx->delta.base_digest + ", and " + bpath +
                          " folds " + hex + " out of its own row table: the difference is added onto the bytes it was"
                          " trained on, not onto a bank that looks similar";
                } else if (sr.digest.size() && sr.digest != hex) {
                    why = sr.base + " folds " + hex + " and the ledger line asked for " + sr.digest;
                } else if (sr.quant.size() && sr.quant != brow->quant) {
                    why = "the base " + bpath + " row " + std::to_string(sr.row_id) + " is " + brow->quant +
                          ", the ledger line asked for " + sr.quant;
                }
            }
        }
        // ---- 4. the basis vectors or channel mask (once per bank), and this row's own half of the difference.
        int fv = -1;
        unsigned long long n_active = 0;   // an ACTIVE_CHAN_DELTA's float count; a LOWRANK_DELTA leaves it 0
        float punit = 0.f;                 // a BITPLANE_SLICE's unit: what one set bit of its plane adds
        int pplane = -1;                   // ... and which plane the bank says it cut
        std::vector<unsigned char> hold;
        if (why.empty()) {
            NatBank& nb = st.banks[(size_t) bi];   // every open has happened: this reference outlives nothing
            if (!nb.meta_asked) {
                nb.meta_asked = true;
                if (!fnx::delta::load_meta(*nb.rd, nb.meta, nb.meta_why)) nb.meta.bytes.clear();
            }
            const int rank = idx->delta.rank;
            const bool chan_kind = (idx->tag == fnx::bank128::TagActiveChanDelta);
            const bool plane_kind = (idx->tag == fnx::bank128::TagBitplaneSlice);
            if (plane_kind) {
                // A plane carries no meta row at all, and delta_decode.hpp:load_meta refuses a bank that pretends
                // otherwise -- so there is nothing here to multiply or to name channels with. What a plane owes is
                // the value one set bit adds, and that only exists if the index says so (Step 3b'). A bank cut
                // before 3b' has neither scale nor unit: it is refused here, and the row keeps travelling whole,
                // which is the same answer the pass gave yesterday and never a silent weight.
                if (idx->delta.unit.empty()) {
                    why = dpath + " is a BITPLANE_SLICE bank cut before Step 3b' put a scale and a unit in its"
                          " index: the bits it holds add nothing at an output until they are named a value";
                } else {
                    std::string uerr;
                    if (!fnx::delta::plane_unit_of_index(*idx, punit, uerr)) {
                        why = dpath + ": " + uerr;
                    } else if (!rd->read_row_raw(sr.row_id, hold, err)) {
                        why = dpath + ": " + err;
                    } else if (hold.size() < fnx::delta::delta_round8(((std::size_t) g.chans + 7u) / 8u)) {
                        why = dpath + " row " + std::to_string(sr.row_id) + " is " + std::to_string(hold.size()) +
                              " bytes of plane bits and " + std::to_string(g.chans) + " channels need at least " +
                              std::to_string(fnx::delta::delta_round8(((std::size_t) g.chans + 7u) / 8u));
                    } else {
                        pplane = (int) idx->delta.plane_index;
                    }
                }
            } else if (!nb.meta.present || nb.meta.bytes.empty()) {
                why = dpath + (chan_kind ? " carries no channel mask, so its values belong to no channel"
                                         : " carries no basis vectors, so its coefficients have nothing to multiply");
            } else if (nb.meta.bytes.size() != fnx::delta::delta_meta_bytes(idx->tag, rank, g.chans)) {
                why = dpath + " carries " + std::to_string(nb.meta.bytes.size()) +
                      (chan_kind ? " bytes of channel mask, and a mask over " + std::to_string(g.chans) +
                                   " channels is " +
                                   std::to_string(fnx::delta::delta_meta_bytes(idx->tag, 0, g.chans)) + " of them"
                                 : " bytes of basis vectors for " + std::to_string(rank) + " vectors of " +
                                       std::to_string(g.chans) + " channels");
            } else if (!rd->read_row_raw(sr.row_id, hold, err)) {
                why = dpath + ": " + err;
            } else if (chan_kind) {
                // The mask first, because it is the only party that says how many floats this row owes. One list per
                // bank (delta_fold.hpp add_chan_mask), ascending, in the same order the decoder walks the bits
                // (src/delta_decode.hpp:98 active_chan_compose_row) -- and the row's payload has to carry exactly
                // that many floats. A bank whose rows were cut against another mask is refused here, not on a card.
                fv = fnx::deltafold::add_chan_mask(nb.meta.bytes.data(), nb.meta.bytes.size(), (long long) g.chans,
                                                   nb.path, err);
                const fnx::deltafold::Chan* cm = (fv >= 0) ? fnx::deltafold::chan_at(fv) : nullptr;
                if (!cm) {
                    why = fv < 0 ? err : dpath + ": its channel mask disappeared out of the fold ledger";
                } else if (hold.size() < fnx::delta::delta_round8(cm->w.size() * sizeof(float))) {
                    why = dpath + " row " + std::to_string(sr.row_id) + " is " + std::to_string(hold.size()) +
                          " bytes and the " + std::to_string(cm->w.size()) + " channels its mask names need at least " +
                          std::to_string(fnx::delta::delta_round8(cm->w.size() * sizeof(float)));
                } else {
                    n_active = (unsigned long long) cm->w.size();
                }
            } else if (hold.size() < (std::size_t) rank * sizeof(float)) {
                why = dpath + " row " + std::to_string(sr.row_id) + " is " + std::to_string(hold.size()) +
                      " bytes and rank " + std::to_string(rank) + " needs at least " +
                      std::to_string((std::size_t) rank * sizeof(float));
            } else {
                fv = fnx::deltafold::add_basis((const float*) nb.meta.bytes.data(), nb.meta.bytes.size(), rank,
                                               (long long) g.chans, nb.path, err);
                if (fv < 0) why = err;
            }
        }
        // ---- 5. the tier's own copies, when this boundary happens to be holding them.
        if (why.empty()) {
            const char* gu[NCARD];
            const char* dn[NCARD];
            size_t gu_len = 0, dn_len = 0;
            bool mirrors = true;
            for (int c = 0; c < NCARD; ++c) {
                const CardW& cw = m.cards[(size_t) c];
                const size_t i = (size_t) sr.layer * NEXP + (size_t) sr.expert;
                gu[c] = i < cw.cpu_host_gu.size() ? cw.cpu_host_gu[i] : nullptr;
                dn[c] = i < cw.cpu_host_dn.size() ? cw.cpu_host_dn[i] : nullptr;
                const int p = cw.ec.pool_of[sr.layer];
                if (p < 0 || p >= EC_POOLS) {
                    mirrors = false;
                    break;
                }
                const size_t gs = cw.ec.dn_off[p];
                const size_t need = gs + (cw.ec.slot_bytes[p] - gs);
                gu_len = gs;
                dn_len = need - gs;
                if (!gu[c] || !dn[c]) mirrors = false;
            }
            if (mirrors) {
                unsigned long long got = 0;
                std::string cerr;
                if (!fnx::deltafold::wide_crc(g, gu, dn, gu_len, dn_len, got, cerr)) {
                    why = std::string("the tier's own copies of layer ") + std::to_string(sr.layer) + ", expert " +
                          std::to_string(sr.expert) + " cannot be walked: " + cerr;
                } else if (got != brow->crc64) {
                    why = "layer " + std::to_string(sr.layer) + ", expert " + std::to_string(sr.expert) + " holds " +
                          nat_hex(got) + " and the base " + bpath + " row " + std::to_string(sr.row_id) + " is " +
                          nat_hex(brow->crc64) + ": the bytes the tier is holding are not the bytes this difference"
                          " was learned on";
                } else {
                    ++checked;
                }
            } else {
                ++unchecked;   // no mirror at this boundary: the plan re-checks the same bytes on the pass that needs them
            }
        }
        // ---- 6. written down, or refused with what it got wrong.
        if (why.empty()) {
            std::string nerr;
            const int arow = sr.layer * NEXP + sr.expert;
            const bool chan_kind_at = (idx && idx->tag == fnx::bank128::TagActiveChanDelta);
            const bool plane_kind_at = (idx && idx->tag == fnx::bank128::TagBitplaneSlice);
            bool wrote = false;
            if (plane_kind_at)
                wrote = fnx::deltafold::note_plane_row(arow, (long long) g.chans, g.ffn, hold.data(), hold.size(),
                                                       pplane, punit, hex.c_str(), sr.row_id,
                                                       (unsigned long long) g.bytes, brow->crc64,
                                                       l2::evac::swap_gen(), nerr);
            else if (chan_kind_at)
                wrote = fnx::deltafold::note_chan_row(arow, (long long) g.chans, g.ffn, fv,
                                                      (const float*) hold.data(), (std::size_t) n_active, hex.c_str(),
                                                      sr.row_id, (unsigned long long) g.bytes, brow->crc64,
                                                      l2::evac::swap_gen(), nerr);
            else
                wrote = fnx::deltafold::note_row(arow, idx->delta.rank, (long long) g.chans, g.ffn, fv,
                                                 (const float*) hold.data(), hex.c_str(), sr.row_id,
                                                 (unsigned long long) g.bytes, brow->crc64, l2::evac::swap_gen(), nerr);
            if (!wrote) {
                why = nerr;
            } else {
                ++noted;
                if (plane_kind_at) ++noted_pl;
                else if (chan_kind_at) ++noted_ch;
                else ++noted_lr;
            }
        }
        if (!why.empty()) {
            ++refused;
            if (st.fold_said < 8) {
                ++st.fold_said;
                std::fprintf(stderr, "fnx: l2pf: foldsrc: line %lld (layer %d expert %d): %s\n", sr.line, sr.layer,
                             sr.expert, why.c_str());
            }
        }
    }
    // What the shelf itself handed over, said once and apart: the summary above counts rows that reached the fold's
    // own checks, and these numbers are the ones that never got that far (no base to bind to, a platter, a payload
    // that is not there, a difference priced no smaller than its row). Off, this line does not exist.
    if (from_catalog)
        std::fprintf(stderr,
                     "fnx: l4delta: fold: %d streamed row(s) offered by the catalog shelf (%d low-rank, %d "
                     "masked-channel, %d bit-plane); %d with no whole-row base to bind to, %d shut out by the archive "
                     "gate, %d with their payload missing, %d with a tag this build cannot add back, %d priced no "
                     "smaller than their whole row\n",
                     cc.rows, cc.lowrank, cc.chan, cc.plane, cc.no_base, cc.route, cc.absent, cc.no_tag, cc.priced);
    std::fprintf(stderr,
                 "fnx: l2pf: foldsrc: %s: %d streamed row(s) noted as a base plus a difference, %d refused, %d "
                 "checked against the tier's own copies and %d with no copy at this boundary (rank cap %d, %zu MiB "
                 "of bases and vectors: %d carry coefficients, %d carry masked channels and %d carry bit"
                 " planes)\n",
                 src_label.c_str(), noted, refused, checked, unchecked, fnx::deltafold::rank_cap(),
                 (size_t) fnx::deltafold::mib_cap() >> 20, noted_lr, noted_ch, noted_pl);
    return noted;
}
}  // namespace

// ------------------------------------------------------------------ Step 8z Phase O2 (docs/step8z_generalized_tier_autotuning.md
// sec. 10): the L3 copy-on-write door.
//
// What a revision is, and what it is not. One (card, layer, expert)'s bytes, replaced by somebody else's -- a
// distilled expert, a rebaked one, a visual fork's -- while the model's own GGUF and its .bank128 stay byte for byte
// what they were. Every tier that reads a row (the cold pool, the tier's arena, the prompt stage, the CPU MoE) asks
// expert_fill::fill_row() for it, and fill_row() asks the overlay first, so the answer is ONE truth rather than four
// places remembering to look. What a revision is not is a new seat: the geometry, the strides, the quantization type
// and the seat's layout are the card's, checked when the row was registered (src/l3_cow.hpp's agree()) and never
// re-derived from what a manifest claimed about a model it had never met.
//
// Why the two pointer tables move too. A revision only the file readers can see is half a revision:
// cpu_host_gu / cpu_host_dn (src/model.hpp:241-242) is the pair an expert is PROMOTED to the first tier out of --
// moe.cuh:112 reads ec.host_gu / ec.host_dn and k_cache_copy DMAs from the address they hold -- and a seat that is
// already seated holds a COPY of the old bytes. So an install moves the pair, publishes the one pointer into each of
// the card's two tables, and rewrites every seat that already holds a copy: a first-tier pool slot, and the tier's
// arena row (fnx::l2::banks::seat_ptr, taken with the lease's own try_lock, so the lease -> table order at
// l2_offload.cu:2229 can never invert). A revert hands back exactly what the row remembered -- including a null
// original, which is what a zero boot answers, and which owes the seat back the model's own file.
//
// Why the boundary is naturalize's. The same four conditions the tier's own seat moves require (cards synced, no
// graph in flight, no bank lease held, host workers idle), made the same way in the same place: this thread is the
// one that decodes, so a command read here lands between windows and never inside one.
namespace {

// What this card's own routed expert row IS -- the ORIGINAL side of every comparison src/l3_cow.hpp makes, read out
// of the tensors and the strides the card was sized from. Bound once, at the end of the ctor; an install with nobody
// bound is refused rather than trusted, which is the rule that keeps the 2026-12-24 damage (an IQ4_XS row read as
// IQ4_NL, src/engine.cu:3590) from happening again on a manifest written on somebody else's machine.
bool cow_card_facts(void* ctx, int card, int layer, long long expert, fnx::cow::Facts& out, std::string& why) {
    Model* m = (Model*) ctx;
    auto no = [&](const char* msg) { why = msg; return false; };
    if (!m) return no("the engine was asked about a model it does not hold");
    if (card < 0 || card >= NCARD || (size_t) card >= m->cards.size()) return no("this tier has no such card");
    if (layer < 0 || layer >= NL) return no("this model has no such layer");
    if (expert < 0 || expert >= NEXP) return no("this model has no such routed expert");
    const CardW& cw = m->cards[(size_t) card];
    if (layer >= (int) cw.L.size()) return no("this card has not loaded that layer");
    const int p = cw.ec.pool_of[layer];
    if (p < 0 || p >= EC_POOLS) return no("that layer has no expert pool to size a seat from");
    const size_t gs = cw.L[(size_t) layer].gu_e_stride, ds = cw.L[(size_t) layer].down_e_stride;
    if (!gs || !ds) return no("this layer carries no routed experts to revise");
    const std::string base = "blk." + std::to_string(layer) + ".";
    const Tensor* tg = m->g.find(base + "ffn_gate_exps.weight");
    const Tensor* td = m->g.find(base + "ffn_down_exps.weight");
    if (!tg || !td) return no("the model's expert tensors are not in the file table");
    out = fnx::cow::Facts{};
    out.card = card;
    out.layer = layer;
    out.expert = expert;
    out.ncard = NCARD;
    out.gu_bytes = gs;
    out.dn_bytes = ds;
    out.dn_off = cw.ec.dn_off[p];
    out.slot_bytes = cw.ec.slot_bytes[p];
    out.gu_type = (std::uint32_t) tg->type;
    out.dn_type = (std::uint32_t) td->type;
    return true;
}

// The pair this seat used to point at. Asked once, when a row first lands on a seat; the revert of that seat -- or of
// any later revision of it, which inherits the answer -- hands it back. "No pair yet" is an ANSWER, and it is the
// honest one for a zero boot, where no page-locked original was ever made for the expert to be promoted from.
bool cow_host_pair(void* ctx, int card, int layer, long long expert, const void*& gu, const void*& dn) {
    gu = nullptr;
    dn = nullptr;
    Model* m = (Model*) ctx;
    if (!m || card < 0 || (size_t) card >= m->cards.size()) return false;
    if (layer < 0 || layer >= NL || expert < 0 || expert >= NEXP) return false;
    const CardW& cw = m->cards[(size_t) card];
    const size_t i = (size_t) layer * (size_t) NEXP + (size_t) expert;
    if (i >= cw.ec_host_gu.size() || i >= cw.ec_host_dn.size()) return false;
    gu = cw.ec_host_gu[i];
    dn = cw.ec_host_dn[i];
    return true;
}

// One seat's bytes asked from the model itself, into a page-locked bounce the caller owns. This is what a revert
// needs when the pair it is restoring was null: the seat must go back to the file's row, because the overlay's block
// it was filled from is already gone. fill_row() answers -- and after a revert the overlay no longer answers this
// seat, so the bytes are the model's own, exactly as they were before anybody revised them.
bool cow_row_from_file(Model& m, int card, int layer, long long expert, char*& bounce, size_t& gs, size_t& ds,
                       std::string& why) {
    bounce = nullptr;
    gs = ds = 0;
    if (card < 0 || (size_t) card >= m.cards.size()) return false;
    const CardW& cw = m.cards[(size_t) card];
    if (layer < 0 || layer >= (int) cw.cold_pool.size()) return false;
    const ColdPool* cp = cw.cold_pool[(size_t) layer].get();
    if (!cp || !cp->geo.ok || !cp->geo.gs || !cp->geo.ds) {
        why = "no cold pool can describe this layer's row, so its original cannot be re-read here";
        return false;
    }
    gs = cp->geo.gs;
    ds = cp->geo.ds;
    if (cudaHostAlloc((void**) &bounce, gs + ds, cudaHostAllocPortable) != cudaSuccess) {
        bounce = nullptr;
        why = "no page-locked bounce to carry an original row back in";
        return false;
    }
    if (!fnx::expert_fill::fill_row(cp->geo, expert, bounce)) {
        cudaFreeHost(bounce);
        bounce = nullptr;
        why = "the model's own file cannot answer this row";
        return false;
    }
    return true;
}

// The storage word, in the shape a control line can carry. A value is one word: terminal/serve/server.py's _l2_parse
// cuts the line on spaces, and a value that held one would arrive as three empty keys. The log line above keeps the
// human spelling ("4096 MiB of page-locked (cudaHostAlloc)") and this answers the same fact for a front end:
// page_locked, heap, or none_bound before an allocator was bound. Somebody else's allocator says so with its own
// word, punctuation replaced -- a new storage never comes back as nothing.
std::string cow_storage_word(const std::string& kind) {
    if (kind.empty()) return "none_bound";
    if (kind.find("page-locked") != std::string::npos) return "page_locked";
    if (kind.find("heap") != std::string::npos) return "heap";
    std::string word = kind;
    for (char& ch : word)
        if (ch == ' ' || ch == '(' || ch == ')') ch = '_';
    return word;
}

// Move the pair every row of `rows` covers, and rewrite every seat that already holds a copy of its bytes. Card by
// card, because the seat mirrors are one read per card and not one per row. `to_revised` picks the direction: an
// install points the pair at the overlay's page-locked block, a revert hands back what the row remembers.
//
// Every write into card memory goes through cudaMemcpy: the tier's arena is device-only access
// (l2_banks.cu:167-190) and a host memcpy into it faults, and the first tier's pool slots are the card's memory too.
// The caller stands on a synced boundary, so these copies are ordered against the next window's graph by
// construction -- which is also why no seat of this run can be reading a row while it is being rewritten.
struct CowMoved {
    long long pairs = 0;   // host pairs that moved
    long long seats = 0;   // first-tier slots rewritten
    long long arena = 0;   // tier arena rows rewritten
    std::string note;      // the first thing that could not be done, said rather than hidden
};

CowMoved cow_move_pairs(Model& m, const std::vector<fnx::cow::Row>& rows, bool to_revised) {
    CowMoved moved;
    for (int card = 0; card < NCARD; ++card) {
        std::vector<size_t> here;
        for (size_t k = 0; k < rows.size(); ++k)
            if (rows[k].f.card == card) here.push_back(k);
        if (here.empty()) continue;
        CardW& cw = m.cards[(size_t) card];
        const ExpertCache& ec = cw.ec;
        ck(cudaSetDevice(cw.dev), "l3 cow: set device");
        // The seats' mirrors, read AFTER the boundary's sync: mid-window they would say whatever the last plan said
        // rather than what the card has now -- the same reason naturalize_seats() mirrors them here and not earlier.
        std::vector<int> slot((size_t) NL * NEXP, -1);
        std::vector<const char*> epg((size_t) NL * NEXP, nullptr), epd(epg.size());
        if (ec.slot_of)
            ck(cudaMemcpy(slot.data(), ec.slot_of, slot.size() * sizeof(int), cudaMemcpyDeviceToHost), "l3 cow: read slots");
        if (ec.ep_gu)
            ck(cudaMemcpy(epg.data(), ec.ep_gu, epg.size() * sizeof(char*), cudaMemcpyDeviceToHost), "l3 cow: read seat tables");
        if (ec.ep_dn)
            ck(cudaMemcpy(epd.data(), ec.ep_dn, epd.size() * sizeof(char*), cudaMemcpyDeviceToHost), "l3 cow: read seat tables");
        for (size_t k : here) {
            const fnx::cow::Row& r = rows[k];
            const size_t i = (size_t) r.f.layer * (size_t) NEXP + (size_t) r.f.expert;
            if (i >= (size_t) NL * NEXP) continue;
            const char* ng = to_revised ? (const char*) r.gu : (const char*) r.was_gu;
            const char* nd = to_revised ? (const char*) r.dn : (const char*) r.was_dn;
            if (!r.holds_host_pair) {
                // Nobody answered what this seat's pair was. Leave the pair exactly where it is rather than guess at
                // it, and say so: the tier's rows still answer from the revision, but a promotion would not.
                if (moved.note.empty()) moved.note = "nobody answered what these seats' host pair was, so no pair moved";
                continue;
            }
            if (i < cw.ec_host_gu.size() && i < cw.ec_host_dn.size()) {
                cw.ec_host_gu[i] = ng;
                cw.ec_host_dn[i] = nd;
            }
            if (ec.host_gu && ec.host_dn) {
                ck(cudaMemcpy((void*) (ec.host_gu + i), &ng, sizeof(char*), cudaMemcpyHostToDevice), "l3 cow: publish gate pair");
                ck(cudaMemcpy((void*) (ec.host_dn + i), &nd, sizeof(char*), cudaMemcpyHostToDevice), "l3 cow: publish down pair");
            }
            // The pure host pair too -- but only while it still answers the pair this row covered. A parked row owns
            // its own pageable block (l2_banks.cu:2067-2080 saves and restores exactly these), and taking that block
            // away from a lease behind its back is the class of bug that ends in a read fault inside memcpy.
            if (i < cw.cpu_host_gu.size() && i < cw.cpu_host_dn.size()) {
                const bool still_ours = to_revised ? (cw.cpu_host_gu[i] == r.was_gu || cw.cpu_host_gu[i] == nullptr)
                                                   : (cw.cpu_host_gu[i] == (const char*) r.gu || cw.cpu_host_gu[i] == nullptr);
                if (still_ours) {
                    cw.cpu_host_gu[i] = ng;
                    cw.cpu_host_dn[i] = nd;
                } else if (moved.note.empty()) {
                    moved.note = "a park owns this seat's host block, so only the published pair moved";
                }
            }
            // What to copy FROM: the pair's own bytes, or -- when a revert restores a null original -- the model's
            // file, through a bounce this row owns. No source and no bounce means this seat cannot be refreshed
            // here; that is said, not swallowed.
            char* raw = nullptr;
            size_t bgs = 0, bds = 0;
            std::string file_why;
            const bool need_file = !to_revised && (!ng || !nd);
            if (need_file && !cow_row_from_file(m, card, r.f.layer, r.f.expert, raw, bgs, bds, file_why)) {
                if (moved.note.empty()) moved.note = file_why;
                continue;
            }
            const char* sg = need_file ? (const char*) raw : ng;
            const char* sd = need_file ? (const char*) raw + bgs : nd;
            if (need_file && (bgs != r.f.gu_bytes || bds != r.f.dn_bytes)) {
                if (moved.note.empty())
                    moved.note = "the model's own row is not the length the revision was, so no seat was rewritten";
                if (raw) cudaFreeHost(raw);
                continue;
            }
            if (sg && sd) {
                // a first-tier slot holds a copy of the old bytes: rewrite the copy
                if (slot[i] >= 0 && epg[i] && epd[i]) {
                    ck(cudaMemcpy((void*) epg[i], sg, r.f.gu_bytes, cudaMemcpyHostToDevice), "l3 cow: refresh first-tier gate");
                    ck(cudaMemcpy((void*) epd[i], sd, r.f.dn_bytes, cudaMemcpyHostToDevice), "l3 cow: refresh first-tier down");
                    ++moved.seats;
                }
                // and so does the tier's arena row, when this expert has one and its bank is mapped
                char* seat = nullptr;
                if (fnx::l2::banks::seat_ptr((int) i, r.f.slot_bytes, seat) && seat) {
                    ck(cudaMemcpy(seat, sg, r.f.gu_bytes, cudaMemcpyHostToDevice), "l3 cow: refresh arena gate");
                    ck(cudaMemcpy(seat + r.f.dn_off, sd, r.f.dn_bytes, cudaMemcpyHostToDevice), "l3 cow: refresh arena down");
                    ++moved.arena;
                }
            }
            if (raw) cudaFreeHost(raw);
            ++moved.pairs;
        }
    }
    return moved;
}

}  // namespace

// Step 8z Phase O2: the one door the overlay has, from the engine's own REPL (and through it, from
// POST /v1/l3/cow). `action` is status | install | revert | revert_all. `install` reads a manifest and its blob -- the
// two files tools/split_l3_cow_pack writes -- and applies them as ONE change; `revert` takes `row=card:layer:expert`
// back to what the model answered before; `revert_all` hands every row back at once. `out` carries either the fields a
// front end prints (` rows= gen= pinned_mib=`) or the reason (`why=`), never both.
//
// Every refusal leaves the table exactly as it was, which is what makes it safe to send this command from a loop that
// is not sure: a manifest naming a row this card cannot describe, a length or a quantization type that is not the
// card's, a payload whose checksum is not the one the manifest promised, a ceiling that is full, or a boundary that
// is not quiet. `status` asks no question of the cards and moves nothing, so a runner can read it as often as it likes.
int Engine::l3_cow(const std::string& action, const std::string& manifest_path, const std::string& blob_path,
                   const std::string& row, std::string& out) {
    out.clear();
    if (!fnx::cow::on()) {
        out = "why=FNX_L3_COW_MIB is 0: this run pins no revised rows";
        return 0;
    }
    char buf[320];
    fnx::cow::Stats st = fnx::cow::table().stats();
    const long long pinned_mib = (long long) (st.bytes / (1024ull * 1024ull));
    if (action == "status") {
        std::snprintf(buf, sizeof(buf),
                      " on=1 ceiling_mib=%lld pinned_mib=%lld rows=%lld installs=%lld reverts=%lld refused=%lld"
                      " gen=%lld unclaimed_gib=%.2f storage=%s",
                      (long long) fnx::cow::mib(), pinned_mib, st.rows, st.installs, st.reverts, st.refused, st.gen,
                      fnx::cow::unclaimed_gib(), cow_storage_word(st.kind).c_str());
        out = " action=status" + std::string(buf);
        return 1;
    }
    if (action != "install" && action != "revert" && action != "revert_all") {
        out = "why=action must be status, install, revert or revert_all (got '" + action + "')";
        return 0;
    }
    // ---- make the quiet boundary real, exactly as naturalize_seats() does (engine.cu:2892-2906). This thread is the
    // one that decodes, so a command read here lands between windows; syncing every card first is what makes "between"
    // mean something the card agrees with, and the four conditions are the ones l2_naturalize.hpp defines -- lease_zero
    // included, so a 128 MiB bank still lent to the growth loop owns its rows and nothing is rewritten behind it.
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cb_[(size_t) c]->dev), "l3 cow: set");
        ck(cudaDeviceSynchronize(), "l3 cow: cards idle");
    }
    fnx::nat::Quiet q;
    q.stream_synced = true;
    q.no_graph_inflight = !warming_ && !fnx::warm_pass::on();
    q.lease_zero = !fnx::l2::banks_lease_held();
    // a decode tier that was never opened cannot be a busy one -- the reading l2_banks.cu:805 stands on, and the
    // reason the two halves are or'd rather than and'd
    q.host_idle = (fnx::l2::dec::map(0) == nullptr) || fnx::l2::dec::host_idle();
    std::string quiet_why;
    if (!fnx::nat::may_write(q, &quiet_why)) { out = "why=not a quiet boundary: " + quiet_why; return 0; }

    std::vector<fnx::cow::Row> moved_rows;
    std::string why;
    if (action == "install") {
        if (manifest_path.empty() || blob_path.empty()) {
            out = "why=install wants manifest=<path> and blob=<path>";
            return 0;
        }
        if (!fnx::cow::load_and_apply(manifest_path, blob_path, q, moved_rows, why)) {
            out = "why=" + why;
            return 0;
        }
    } else if (action == "revert") {
        // row=card:layer:expert. Parsed strictly: a revert that guessed which of the three was missing would hand
        // somebody else's expert back.
        long long v[3] = {-1, -1, -1};
        size_t p = 0, part = 0;
        while (part < 3 && p <= row.size()) {
            const size_t colon = row.find(':', p);
            const std::string tok = row.substr(p, colon == std::string::npos ? std::string::npos : colon - p);
            char* end = nullptr;
            v[part] = (long long) std::strtoll(tok.c_str(), &end, 0);
            if (tok.empty() || (end && *end)) break;
            ++part;
            if (colon == std::string::npos) break;
            p = colon + 1;
        }
        if (part != 3 || v[0] < 0 || v[1] < 0 || v[2] < 0) {
            out = "why=revert wants row=card:layer:expert (got '" + row + "')";
            return 0;
        }
        fnx::cow::Row back;
        if (!fnx::cow::table().revert((int) v[0], (int) v[1], v[2], q, back, why)) { out = "why=" + why; return 0; }
        moved_rows.push_back(back);
    } else {
        if (!fnx::cow::table().revert_all(q, moved_rows, why)) { out = "why=" + why; return 0; }
    }

    const bool to_revised = (action == "install");
    const CowMoved moved = cow_move_pairs(m_, moved_rows, to_revised);
    st = fnx::cow::table().stats();
    std::snprintf(buf, sizeof(buf), " rows=%zu gen=%lld pinned_mib=%lld pairs=%lld first_tier_seats=%lld arena_rows=%lld",
                  moved_rows.size(), st.gen, (long long) (st.bytes / (1024ull * 1024ull)), moved.pairs, moved.seats,
                  moved.arena);
    out = " action=" + action + std::string(buf) + (moved.note.empty() ? "" : " note=" + moved.note);
    std::fprintf(stderr,
                 "fnx: l3 cow: %s -- %zu row(s), generation %lld, %lld MiB page-locked of a %lld MiB ceiling;"
                 " %lld host pair(s) moved, %lld first-tier seat(s) and %lld arena row(s) rewritten%s%s\n",
                 action.c_str(), moved_rows.size(), st.gen, (long long) (st.bytes / (1024ull * 1024ull)),
                 (long long) fnx::cow::mib(), moved.pairs, moved.seats, moved.arena,
                 moved.note.empty() ? "" : " -- note: ", moved.note.empty() ? "" : moved.note.c_str());
    return 1;
}

// FNX_PF_DELTA_FOLD_SRC: read the streamed-row ledger before the first prompt pass instead of after it.
// run/20261222-074007/s3bon ran the only pass this process streams thousands of experts through -- the warm
// 1100-token one, :132-134 with 10310 streamed rows and no_entry for every one of them -- and noted the ledger
// afterwards, at :154; the three requests that followed (:158 / :161 / :171) streamed nothing, so the fold never
// fired on a request anyone waited for. Noting it at load needs no quiet boundary because none of the note
// touches a device: the banks are pread, each base is compared host-side, and what gets written is
// delta_fold.hpp's host row table. The quiet boundary keeps asking through naturalize_seats() and finds it done
// (NatState::fold_src_done), so a front end that never reaches the load hook still gets its ledger.
int Engine::fold_source_note() {
    l4_note("load hook");   // off unless FNX_L4_CATALOG names a ledger: then this returns on its first line
    if (!fnx::deltafold::src_on()) return 0;   // off: no file opened, no row noted, no word said
    return nat_fold_src_note(nat_state(), m_);
}

// Step 8b-3: read the difference ledger again, inside a process that is still answering.
//
// The restart was the whole cost of the offline shape. A distilled difference lands as a `.bank128` plus one line
// naming it, and the only reader that line had ran once, at load (the gate above, and engine.cu's once-per-process
// `fold_src_done`) -- so the desk pilot of 2026-12-28 booted a *third* engine to fold the row it had just
// distilled (logs/tmp/s8b2_pilot/strata-tp.log:2458), to answer fourteen questions it could have answered with no restart.
// What the operator asked for is the other order: keep the answers coming, learn from them in the idle window, and
// let the next prompt pass fold what was learned.
//
// The order of the four steps is the design:
//   1. read the asked ledger with delta_fold.hpp's own reader and refuse it whole if a line is bad. Doing this first
//      is what keeps a typo from becoming a silent run with no differences;
//   2. hand the tier's registry back (l2_pf.cu's fold_reload_boundary) - the cached device pointers, the two bump
//      allocators and the three tables - *before* the host ledger changes, because the tier's copies answer to the
//      ledger that made them;
//   3. clear the host ledger (delta_fold.hpp's clear_all). Its basis dedupe keys on (src, rank, chans), so without
//      this a bank rewritten at a path the process has already read keeps the vectors it replaced;
//   4. re-note through the same note() the boot used -- same geometry checks, same base digests, same `l2pf: foldsrc:`
//      summary line, so a reload verdict is read exactly like a boot verdict.
//
// Two things a caller has to know, both of them stated rather than discovered at 3 a.m.:
//   * the caller stands at a quiet boundary. This thread is the one that decodes (tools/sfnx.cpp's control reader),
//     and fold_reload_boundary() writes plain tables -- same rule src/l4_reload.hpp keeps for the seat table;
//   * a bank is opened once per process (nat_open_bank above remembers a path and its Reader, because two opens of one
//      file are two leases). A reloaded ledger therefore names banks this process has not read yet -- the runner stamps
//      its generation into the asset name (`...-r2.bank128`) instead of rewriting a leaf under the engine. A bank that
//      *was* opened before is answered from what was read then, and the digest and geometry checks below are what
//      catch it if "then" is not what the line means.
//
// Rows noted, or -1 with the reason. Nothing is given back before step 2, so a refusal leaves the fold exactly where
// it was, and the next pass answers as it did a moment ago.
int Engine::fold_source_reload(const std::string& ledger, std::string& why) {
    why.clear();
    if (!fnx::deltafold::on()) {
        why = "FNX_PF_DELTA_FOLD is off, so this process folds nothing and has no ledger to read again";
        return -1;
    }
    if (!fnx::l2::pf::fold_armed()) {
        why = "the tier is not folding: FNX_PF_DELTA_FOLD needs FNX_PF_DELTA_SWAP=1 beside it and a tier that took its "
              "own room, and a fold that was never wired has no registry to swap";
        return -1;
    }
    // 1. the asked ledger first, refused whole before a byte of state moves. Empty means "back to whatever this
    // process would have read at load" -- the catalog shelf when one is armed, FNX_PF_DELTA_FOLD_SRC otherwise -- and
    // that path is not pre-probed, because the boot's own answer is what the note below already knows how to refuse.
    if (!ledger.empty()) {
        std::vector<fnx::deltafold::SrcRow> probe;
        std::string perr;
        if (!fnx::deltafold::load_src(ledger, NL, NEXP, probe, perr)) {
            why = perr;
            return -1;
        }
    }
    // 2 and 3. The tier hands back what the old ledger had it hold, and the host ledger forgets the rows themselves.
    if (!fnx::l2::pf::fold_reload_boundary()) {
        why = "the tier would not hand its fold registry back: a table refused to be written, so nothing was swapped";
        return -1;
    }
    fnx::deltafold::clear_all();
    // 4. the same note, with the once-per-process gate opened for this boundary and the refusal quota reset -- a
    // reload that printed nothing would otherwise be a reload whose eight refusals were already spent at load.
    NatState& st = nat_state();
    st.fold_src_done = false;
    st.fold_said = 0;
    const int noted = nat_fold_src_note(st, m_, ledger.empty() ? nullptr : &ledger);
    std::fprintf(stderr, "fnx: l2pf: foldsrc: re-noted at a quiet boundary: %d row(s) from %s, tier registry at "
                 "reload %d\n", noted, ledger.empty() ? "the boot's own ledger" : ledger.c_str(),
                 fnx::l2::pf::fold_reload_gen());
    return noted;
}

// Does the graduation's ledger still hold an organ this process has not seated? The serve loop asks this before it
// sleeps, exactly as it asks the one above it (engine.cu:1394). Off, and once the quota is seated or the pass has
// stopped making progress, the answer is false -- which is how a run without FNX_L2_NATURALIZE keeps the wait it
// always used, and the loop it always had.
bool Engine::naturalize_pending() {
    if (!fnx::nat::on()) return false;
    if (fnx::nat::quota() <= 0 || nat_tick_rows() <= 0) return false;
    NatState& st = nat_state();
    if (!st.armed) return true;   // what arming will find is unknown until the ledger has been read
    return !st.done && st.seated < fnx::nat::quota();
}

// FNX_L2_NATURALIZE: seat a graduation's organs, at the caller's quiet boundary, a capped handful per boundary.
// Returns the organs whose bytes actually landed. The seats are not chosen here: the residency plan decided them at
// load time (l2_offload.cu's mark_l1_owned), and this is the byte half of that decision, which is why the pass is
// all-or-nothing per organ -- a card that cannot give its slice seats the organ nowhere rather than half an answer.
//
// Three rules make it safe, and each is checked before a byte is written:
//   * the cards have to agree about the layout the ledger's rows divide between them. A seat is one card's slice of
//     one expert, so pools, first slots or widths that differ between cards would seat half a pair and answer that
//     layer wrong -- a silent wrong answer, the expensive kind under a graph.
//   * the row has to be the cards' slices joined in card order (l2_naturalize.hpp's row_slices), its check value
//     the one the bank says, its quant the one the ledger asked for, and its two halves small enough for one seat.
//     A row that is any of those things differently is refused with both numbers named, not fitted to one card.
//   * the boundary has to be real. The sync above is what turns the caller's "nothing is queued" into "nothing is
//     running", and the four answers below (streams, graph, lease, workers) are the same four l2_banks.cu's
//     standstill asks, because a seat write is a weight write.
int Engine::naturalize_seats() {
    l4_note("naturalize");   // the same last-quiet-boundary rule the fold ledger is noted at; off, one test and done
    // FNX_PF_DELTA_FOLD_SRC is noted at this boundary whether or not a graduation seated anything: the rows it
    // names are the ones that keep streaming, and a tier that was never told about them answers no_entry for all of
    // them.  With FNX_PF_DELTA_FOLD=0 this returns on the first line and touches nothing (design 4).
    if (fnx::deltafold::src_on()) nat_fold_src_note(nat_state(), m_);
    if (!fnx::nat::on()) return 0;
    const int quota = fnx::nat::quota();
    const int tick_rows = nat_tick_rows();
    if (quota <= 0 || tick_rows <= 0) return 0;
    NatState& st = nat_state();
    if (st.done) return 0;
    if (st.seated >= quota) {
        st.done = true;
        std::fprintf(stderr, "fnx: naturalize: the quota is seated: %d organ(s) answer from the cards' own seats\n",
                     st.seated);
        return 0;
    }
    // ---- arm once: read the ledger, and refuse a delta organ before a seat moves rather than after a copy
    if (!st.armed) {
        st.armed = true;
        std::string err;
        // Step 4d: a graduation can be named by a manifest instead of by a text ledger. The difference shelf of
        // FNX_L4_CATALOG already carries the organ, its row, the row's check value, the tag and the base it adds
        // itself onto, so those organs come out of the catalog and into the same seat path -- the same
        // FNX_L2_NAT_DELTA gate below, the same quota clamp, the same all-or-nothing per organ. An empty shelf, or
        // the door shut (the default), leaves FNX_L2_NATURALIZE_SRC as the only way in, byte for byte.
        std::string src = fnx::nat::src() ? std::string(fnx::nat::src()) : std::string();
        bool from_catalog = false;
        if (fnx::l4cat::delta_armed()) {
            l4cat::Ledger& L = l4_state();
            if (!L.opened()) l4_note("naturalize shelf");
            fnx::nat::CatalogOrganCounts oc;
            std::vector<fnx::nat::Organ> got;
            if (L.opened() && fnx::nat::records_from_catalog(L, NL, NEXP, got, oc) && !got.empty()) {
                st.organs = std::move(got);
                from_catalog = true;
                src = std::string("the difference shelf of ") + fnx::l4cat::knob();
                std::fprintf(stderr,
                             "fnx: l4delta: naturalize: %d organ(s) resolved off the catalog shelf (%d low-rank, %d "
                             "masked-channel, %d bit-plane); %d with no base named, %d shut out by the archive gate, "
                             "%d with their payload missing\n",
                             oc.organs, oc.lowrank, oc.chan, oc.plane, oc.no_base, oc.route, oc.absent);
            }
        }
        if (!from_catalog) {
            if (src.empty()) {
                std::fprintf(stderr, "fnx: naturalize: on with no FNX_L2_NATURALIZE_SRC, so no graduation has been "
                                     "named and no seat is asked for\n");
                st.done = true;
                return 0;
            }
            if (!fnx::nat::load_records(src, st.organs, err)) {
                std::fprintf(stderr, "fnx: naturalize: %s\n", err.c_str());
                st.done = true;
                return 0;
            }
        }
        st.rows.resize(st.organs.size());
        st.verdict.assign(st.organs.size(), fnx::nat::OUT_NONE);
        st.landed_once.assign(st.organs.size(), 0);
        int waiting = 0;
        int unplugged = 0;    // organs the ledger itself refused: their row sleeps where a decode may not reach
        for (size_t k = 0; k < st.organs.size(); ++k) {
            // FNX_L4_CATALOG: a seat is what the next decode reads, so the row's home is asked before the seat
            // moves, not after a copy. A ledger that says this row's bytes are on the archive refuses the seat the
            // same way the delta switch above does -- named, counted, and with nothing written. No knob here means
            // no question: l4_route_ok() answers yes before it looks at anything.
            std::string l4why;
            if (!l4_route_ok((long long) st.organs[k].layer * NEXP + st.organs[k].expert,
                             (unsigned char) fnx::tier::RouteDecodeHot, l4why)) {
                st.rows[k].asked = true;
                st.rows[k].why = l4why;
                st.rows[k].said = true;     // said here, so the plan below does not say it a second time
                st.verdict[k] = fnx::nat::OUT_REFUSED;
                if (++unplugged <= 16) std::fprintf(stderr, "fnx: l4cat: naturalize: %s\n", l4why.c_str());
                continue;
            }
            // FNX_L2_NAT_DELTA=1 (default 0) is what lets a delta through to the decoder added below; off, an organ
            // whose tag is a delta is refused here, before a seat moves, with the same sentence it always said.
            if (!fnx::nat::organ_is_delta(st.organs[k]) || fnx::nat::delta_on()) continue;
            st.rows[k].asked = true;
            st.rows[k].why = fnx::nat::delta_refusal(st.organs[k]);
            st.rows[k].said = true;         // this sentence is printed here, so the plan below does not print it twice
            st.verdict[k] = fnx::nat::OUT_REFUSED;
            if (++waiting <= 16) std::fprintf(stderr, "fnx: naturalize: %s\n", st.rows[k].why.c_str());
        }
        if (unplugged > 16)
            std::fprintf(stderr, "fnx: l4cat: naturalize: the other %d organ(s) are refused the same way\n",
                         unplugged - 16);
        std::fprintf(stderr,
                     "fnx: naturalize: armed from %s: %zu organ(s), %d waiting on a Step 2 decoder, at most %d a "
                     "quiet boundary, %d seats in all\n",
                     src.c_str(), st.organs.size(), waiting, tick_rows, quota);
        if (waiting > 16)
            std::fprintf(stderr, "fnx: naturalize: the other %d delta organ(s) are refused the same way\n",
                         waiting - 16);
        if (st.organs.empty()) {
            std::fprintf(stderr, "fnx: naturalize: %s names no organ: nothing to seat\n", src.c_str());
            st.done = true;
            return 0;
        }
    }
    // ---- the cards have to agree about the layout, and this is decided from m_ alone, before a byte is read
    int pool_of[NL];
    int win[EC_POOLS];
    int pool_first[EC_POOLS];
    for (int p = 0; p < EC_POOLS; ++p) {
        win[p] = 0;
        pool_first[p] = -1;
    }
    const ExpertCache& ec0 = m_.cards[0].ec;
    for (int l = 0; l < NL; ++l) pool_of[l] = ec0.pool_of[l];
    bool same = ec0.n_pools > 0;
    for (int p = 0; p < EC_POOLS && same; ++p) {
        int wmin = -1;
        for (int c = 0; c < NCARD && same; ++c) {
            const ExpertCache& ec = m_.cards[(size_t) c].ec;
            if (ec.n_pools != ec0.n_pools) {
                same = false;
                break;
            }
            for (int l = 0; l < NL && same; ++l) same = (ec.pool_of[l] == pool_of[l]);
            if (!same) break;
            if (ec.s0[p] != ec0.s0[p] || ec.n[p] != ec0.n[p]) {
                same = false;
                break;
            }
            // How many of this pool's seats a card may hand over: the width the idle refill uses, so a graduation
            // cannot take a seat the arena is lending to K/V (zero_hydrate's own formula, engine.cu:1451-1453).
            const int arena_win = arena_cap_ ? arena_slots_for(c, arena_w_) : -1;
            fnx::seat::HydrateWin hw[EC_POOLS];
            const int nw = fnx::seat::hydrate_windows(ec.n, ec.n_pools, ec.arena_pool, arena_win, hw, EC_POOLS);
            int mine = 0;
            for (int k = 0; k < nw; ++k)
                if (hw[(size_t) k].pool == p) mine = hw[(size_t) k].n_win;
            wmin = (wmin < 0) ? mine : std::min(wmin, mine);
        }
        if (!same) break;
        win[p] = wmin;
        pool_first[p] = ec0.s0[p];
    }
    if (!same) {
        st.done = true;
        std::fprintf(stderr,
                     "fnx: naturalize: the cards disagree about the pools' layout, so no organ can hold a whole row "
                     "between them: %d seat(s) seated so far, and no more\n", st.seated);
        return 0;
    }
    // ---- make the quiet boundary real, then answer for it honestly rather than assuming the caller checked
    for (int c = 0; c < NCARD; ++c) {
        ck(cudaSetDevice(cb_[(size_t) c]->dev), "set");
        ck(cudaDeviceSynchronize(), "naturalize: cards idle");
    }
    fnx::nat::Quiet q;
    q.stream_synced = true;   // synced just above, on every card, before anything was planned
    q.no_graph_inflight = !warming_ && !fnx::warm_pass::on();
    q.lease_zero = !fnx::l2::banks_lease_held();
    // dec::host_idle() answers false when the decode tier was never opened -- there is no worker there to be idle --
    // and a run with no tier is a run where nothing is reading weights. The same reading l2_banks.cu:805 stands on,
    // and the reason the two halves are or'd rather than and'd: a missing tier cannot be a busy one.
    q.host_idle = (fnx::l2::dec::map(0) == nullptr) || fnx::l2::dec::host_idle();
    std::string quiet_why;
    if (!fnx::nat::may_write(q, &quiet_why)) {
        if (!st.why_said) {
            st.why_said = true;
            std::fprintf(stderr, "fnx: naturalize: %s: no seat is written at this boundary\n", quiet_why.c_str());
        }
        return 0;
    }
    // ---- the cards' tables mirrored to the host, so a plan can be asked about them and written back in one copy
    // each. The mirrors are the only truth a plan sees, and they are read after the sync above: mid-window they
    // would say whatever the last plan said rather than what the card has now.
    struct CardM {
        int dev = 0;
        CardW* w = nullptr;
        std::vector<int> slot_of;          // [NL * NEXP]: the expert's slot, or EMPTY
        std::vector<const char*> gu, dn;   // [NL * NEXP]: where its two halves answer from
        std::vector<int> own[EC_POOLS];    // one pool's owners, by seat number inside the pool
        unsigned char dirty[EC_POOLS] = {};
        bool wrote = false;
    };
    std::vector<CardM> cards((size_t) NCARD);
    for (int c = 0; c < NCARD; ++c) {
        CardM& cm = cards[(size_t) c];
        cm.dev = cb_[(size_t) c]->dev;
        cm.w = &m_.cards[(size_t) c];
        ExpertCache& ec = cm.w->ec;
        ck(cudaSetDevice(cm.dev), "set");
        cm.slot_of.assign((size_t) NL * NEXP, fnx::nat::EMPTY);
        cm.gu.assign((size_t) NL * NEXP, nullptr);
        cm.dn.assign((size_t) NL * NEXP, nullptr);
        ck(cudaMemcpy(cm.slot_of.data(), ec.slot_of, cm.slot_of.size() * sizeof(int), cudaMemcpyDeviceToHost),
           "naturalize: slots");
        ck(cudaMemcpy(cm.gu.data(), ec.ep_gu, cm.gu.size() * sizeof(char*), cudaMemcpyDeviceToHost),
           "naturalize: tables");
        ck(cudaMemcpy(cm.dn.data(), ec.ep_dn, cm.dn.size() * sizeof(char*), cudaMemcpyDeviceToHost),
           "naturalize: tables");
        for (int p = 0; p < EC_POOLS; ++p) {
            cm.own[p].assign((size_t) (ec.n[p] > 0 ? ec.n[p] : 0), fnx::nat::EMPTY);
            if (!cm.own[p].empty())
                ck(cudaMemcpy(cm.own[p].data(), ec.owner + ec.s0[p], cm.own[p].size() * sizeof(int),
                              cudaMemcpyDeviceToHost), "naturalize: owners");
        }
    }
    // The four questions the ledger's planner asks (l2_naturalize.hpp:343), answered out of the mirrors. Plain
    // lambdas with no capture, so they are function pointers and the board travels as the context -- the same shape
    // the desk test answers them with, which is the point of asking them this way at all.
    struct Board {
        const int* pool_of;
        const int* win;
        std::vector<CardM>* cards;
    };
    Board board{pool_of, win, &cards};
    fnx::nat::Seats seats;
    seats.ctx = &board;
    seats.n_layers = NL;
    seats.n_experts = NEXP;
    seats.n_cards = NCARD;
    seats.pool_of = [](const void* ctx, int layer) {
        const Board* b = static_cast<const Board*>(ctx);
        return (layer >= 0 && layer < NL) ? b->pool_of[layer] : fnx::nat::EMPTY;
    };
    seats.pool_seats = [](const void* ctx, int pool) {
        const Board* b = static_cast<const Board*>(ctx);
        return (pool >= 0 && pool < EC_POOLS) ? b->win[pool] : 0;
    };
    seats.slot_of = [](const void* ctx, int card, int expert) {
        const Board* b = static_cast<const Board*>(ctx);
        if (card < 0 || card >= NCARD || expert < 0 || expert >= NL * NEXP) return fnx::nat::EMPTY;
        return (*b->cards)[(size_t) card].slot_of[(size_t) expert];
    };
    seats.owner = [](const void* ctx, int card, int pool, int seat) {
        const Board* b = static_cast<const Board*>(ctx);
        if (card < 0 || card >= NCARD || pool < 0 || pool >= EC_POOLS) return fnx::nat::EMPTY;
        const std::vector<int>& own = (*b->cards)[(size_t) card].own[pool];
        if (seat < 0 || seat >= (int) own.size()) return fnx::nat::EMPTY;
        return own[(size_t) seat];
    };
    // The route file's heat in the model's own double column (model.hpp:316): the ledger evicts the coldest owner
    // by the same number the residency plan ranks by, never by an int copy of it -- the bottom of the list is
    // exactly where an organ buys a seat, and that is where an int copy loses the order.
    seats.score = (m_.score.size() >= (size_t) NL * NEXP) ? m_.score.data() : nullptr;
    // ---- one verdict per organ, decided once, before a seat moves. The bank's own index is the truth about the
    // bytes (its tag, its row table, its check value); the ledger's tag is advisory, and the parser already
    // refused a name outside the dictionary. A refusal here is permanent: see NatRow above.
    auto resolve = [&](size_t k) -> bool {
        NatRow& nr = st.rows[k];
        if (nr.asked) return nr.ok;
        nr.asked = true;
        const fnx::nat::Organ& o = st.organs[k];
        if (o.layer < 0 || o.layer >= NL || o.expert < 0 || o.expert >= NEXP) {
            nr.why = "organ " + nat_name(o) + " names layer " + std::to_string(o.layer) + ", expert " +
                     std::to_string(o.expert) + " of a " + std::to_string(NL) + " x " + std::to_string(NEXP) + " model";
            return false;
        }
        if (o.bank.empty()) {
            nr.why = "organ " + nat_name(o) + " names no bank, so its bytes are nowhere this process can read";
            return false;
        }
        if (o.row_id < 0) {
            nr.why = "organ " + nat_name(o) + " names a bank but no row of it";
            return false;
        }
        std::string path, err;
        if (!fnx::bank128::resolve_ref(o.bank, path, err)) {
            nr.why = "organ " + nat_name(o) + ": " + err;
            return false;
        }
        // Open one bank, once, and remember a refusal (nat_open_bank, lifted out for the fold source ledger that
        // reads banks the same way).  The vector grows inside the call, so nothing above or below it holds a
        // reference into `st.banks` across it: an organ's bank and a delta's base bank are both open before either
        // index is looked at.
        auto open_bank = [&](const std::string& p, int& bi_out, std::string& why) -> bool {
            return nat_open_bank(st, p, bi_out, why);
        };
        int bi = -1;
        if (!open_bank(path, bi, err)) {
            nr.why = err;
            return false;
        }
        const unsigned char tag = st.banks[(size_t) bi].rd->index().tag;
        const bool is_delta = fnx::bank128::delta_tag(tag);
        // The bank's tag is checked again here even though read_row() refuses a delta too: a seat that is planned
        // and then fails to fill costs a victim's row for nothing, so the organ is refused before the plan.  With
        // FNX_L2_NAT_DELTA=1 the delta is not refused: it is resolved onto the base the ledger names, and the
        // refusal below is exactly the one this build gave before the switch existed.
        if (is_delta && !fnx::nat::delta_on()) {
            nr.why = path + " holds " + std::string(fnx::bank128::tag_name(tag)) +
                     " bytes, which add onto a base: this build seats whole rows, and Step 2 decodes the deltas";
            return false;
        }
        std::string bpath;
        int bbi = -1;
        if (is_delta) {
            if (o.base_ref.empty()) {
                nr.why = "organ " + nat_name(o) + " carries " + std::string(fnx::bank128::tag_name(tag)) +
                         " bytes and names no base=: a difference with no base named is a difference that cannot be "
                         "checked against the weights it was learned on";
                return false;
            }
            if (!fnx::bank128::resolve_ref(o.base_ref, bpath, err)) {
                nr.why = "organ " + nat_name(o) + ": " + err;
                return false;
            }
            if (!open_bank(bpath, bbi, err)) {
                nr.why = "the base " + bpath + " of organ " + nat_name(o) + ": " + err;
                return false;
            }
        }
        const fnx::bank128::Idx& idx = st.banks[(size_t) bi].rd->index();
        const fnx::bank128::Row* r = fnx::bank128::row_at(idx, o.row_id);
        if (!r) {
            nr.why = path + " holds no row " + std::to_string(o.row_id);
            return false;
        }
        if (r->bytes == 0) {
            nr.why = "row " + std::to_string(o.row_id) + " of " + path + " is recorded as 0 bytes";
            return false;
        }
        if (o.payload_crc64 != 0 && o.payload_crc64 != r->crc64) {
            nr.why = path + " row " + std::to_string(o.row_id) + " checks " + nat_hex(r->crc64) +
                     ", the ledger says " + nat_hex(o.payload_crc64);
            return false;
        }
        // A quant name is compared and never interpreted (design 4.1.2). The cards' seats carry no quant name of
        // their own to match against, so the only test that means anything is the one the ledger asked for: ask for
        // nothing and any row is accepted, ask by name and a row that says otherwise is refused.
        if (!o.quant_target.empty() && o.quant_target != r->quant) {
            nr.why = "row " + std::to_string(o.row_id) + " of " + path + " is " + r->quant +
                     ", the ledger asked for " + o.quant_target;
            return false;
        }
        // A seat's width and a row's width are the same number for a whole row and different ones for a difference.
        // A whole row is the model's own wide row -- gate's rows, up's rows, and the down matrix's rows at the full
        // FF width the bank was cut at -- and a card's seat is that same expert at its own FF slice, so the row is
        // *gathered* into the seats rather than read at a per-card offset.
        // A delta row stores only its own part -- rank coefficients, masked channels, or one bit plane -- while what
        // lands in the seat is the row that difference was measured over: the base bank's row of the same id.  So the
        // width a delta's seat holds comes from the base's row table, and the delta's own width travels beside it as
        // `delta_bytes` for the read below.  delta_decode.hpp is what reconciles the two, once per row.
        const fnx::bank128::Idx* bidx = nullptr;
        const fnx::bank128::Row* brow = nullptr;
        std::size_t seat_bytes = r->bytes;
        if (is_delta) {
            bidx = &st.banks[(size_t) bbi].rd->index();
            brow = fnx::bank128::row_at(*bidx, o.row_id);
            if (!brow) {
                nr.why = "the base " + bpath + " holds no row " + std::to_string(o.row_id) +
                         ", which is the row this delta carries: a delta's rows keep their base's ids";
                return false;
            }
            seat_bytes = brow->bytes;
        }
        // The two widths the cards seat at, and the FF slice each of them owns.  Nothing is guessed from a byte
        // count here: the numbers come from the same LayerW and CardW a decode window reads, and wide_geometry()
        // refuses a set of slices that does not cover the FF width exactly once.
        fnx::nat::CardGeo cgeo[NCARD];
        for (int c = 0; c < NCARD; ++c) {
            const CardW& cw = m_.cards[(size_t) c];
            const LayerW& L = cw.L[(size_t) o.layer];
            // down's rows hold one block per 32 FF values, so the block width comes out of the card's own down
            // input width.  A card whose down width is not whole 32s is not this model -- expert_fill.hpp:137
            // refuses it on the way in -- and a geometry built on it would gather bytes into a seat that is not
            // divided the way the block format divides them.
            const int nf = L.down_e.n_in;
            cgeo[(size_t) c] = {cw.ff0,
                                cw.ff1,
                                (std::size_t) L.gu_e.row_bytes,
                                (std::size_t) L.gu_e.n_in,
                                (std::size_t) L.down_e.n_out,
                                (nf > 0 && nf % 32 == 0) ? ((std::size_t) L.down_e.row_bytes * 32) / (std::size_t) nf
                                                         : (std::size_t) 0,
                                L.gu_e_stride,
                                L.down_e_stride};
        }
        std::string gerr;
        if (!fnx::nat::wide_geometry(cgeo, NCARD, nr.wide, gerr)) {
            nr.why = (is_delta ? bpath + " row " : path + " row ") + std::to_string(o.row_id) + ": " + gerr;
            return false;
        }
        // The row and the seats agree in geometry but not in width: the bank was cut for another model, or at
        // another FF width than this build splits.  Both numbers are named, because the operator is the one who
        // knows which of the two files is the wrong one.
        if (seat_bytes != nr.wide.bytes) {
            nr.why = (is_delta ? bpath + " row " : path + " row ") + std::to_string(o.row_id) + " is " +
                     std::to_string(seat_bytes) + " bytes and the cards' seats for layer " + std::to_string(o.layer) +
                     " are " + std::to_string(nr.wide.bytes) + " at the FF width " + std::to_string(nr.wide.ffn) +
                     ": the bank was cut at a different width than the cards seat it, so its bytes would land in a "
                     "matrix they were not written for";
            return false;
        }
        // Would the two halves actually fit one seat? apply() is all-or-nothing per organ, so a seat too small has
        // to be refused before the plan rather than found between two copies. Same arithmetic zero_hydrate uses
        // (engine.cu:1558-1560) because the slots are the same slots, and dn_off is where a seat's down half lives.
        const int pl = pool_of[o.layer];
        for (int c = 0; c < NCARD; ++c) {
            const ExpertCache& ec = m_.cards[(size_t) c].ec;
            const LayerW& L = m_.cards[(size_t) c].L[(size_t) o.layer];
            if (pl < 0 || pl >= EC_POOLS || L.gu_e_stride > ec.dn_off[pl] ||
                ec.dn_off[pl] + L.down_e_stride > ec.slot_bytes[pl]) {
                nr.why = path + " row " + std::to_string(o.row_id) + " does not fit a seat of pool " +
                         std::to_string(pl);
                return false;
            }
        }
        nr.bank = bi;
        nr.row_id = o.row_id;
        nr.bytes = seat_bytes;
        // ---- a delta, resolved.  Three things have to be true before a difference is ever added: the base is the
        // base the encoder folded (row for row, check value for check value), the bank carries the meta its tag
        // needs, and the seat's own two formats per card are the width and the names the delta was measured over.
        // All three are decided once per organ, here, and none of them is re-checked at the copies.
        if (is_delta) {
            std::string hex, derr;
            if (!fnx::delta::base_digest_of_index(*bidx, o.base_ref, hex, derr)) {
                nr.why = "organ " + nat_name(o) + ": " + derr;
                return false;
            }
            if (idx.delta.base_digest != hex) {
                nr.why = path + " was learned on a base that folds " + idx.delta.base_digest + ", and " + bpath +
                         " folds " + hex + " out of its own row table: the difference is added onto the weights it "
                         "was trained on, not onto a bank that looks similar";
                return false;
            }
            // Verified, so it can be written down: this is the digest a later plan has to see in front of it before a
            // difference may travel in place of the row.
            nr.base_hex = hex;
            nr.base_crc = brow->crc64;
            NatBank& nb = st.banks[(size_t) bi];
            if (!nb.meta_asked) {
                nb.meta_asked = true;
                if (!fnx::delta::load_meta(*nb.rd, nb.meta, nb.meta_why)) nb.meta.bytes.clear();
            }
            if (!nb.meta_why.empty()) {
                nr.why = path + ": " + nb.meta_why;
                return false;
            }
            // The base row's width is the seat's width, which the geometry above already demanded of both cards; what
            // is left to say here is that the base names weights at all.  A delta's own bytes are narrower or wider
            // than that by their tag's arithmetic, and decode_row() is where those two widths are reconciled.
            if (brow->bytes == 0) {
                nr.why = "the base " + bpath + " row " + std::to_string(o.row_id) + " is recorded as 0 bytes: a "
                         "difference adds itself onto weights, and this base row names none";
                return false;
            }
            // The three segments the row really is, in the order the bank holds them: gate's rows, then up's, then
            // the down matrix's rows -- each of them at the full FF width the bank was cut at, not one pair per card.
            // A card's seat is a slice of these three, and gather_card() cuts it after the decode.  Describing the row
            // as the cards' slices instead lays one card's down rows over another card's up rows: every sum still
            // agrees, and the bytes underneath decode in a block format they were never written in -- which is what
            // turned a bit plane into "a value no seat can hold" once.  A seat whose formats ggml cannot name is
            // refused here: a decoded row seated in a format nobody can read is the silent kind of wrong answer, and
            // this pass exists to avoid exactly that.
            const char* gname = nullptr;
            const char* dname = nullptr;
            int tgu = 0, tdn = 0;
            for (int c = 0; c < NCARD; ++c) {
                const LayerW& L = m_.cards[(size_t) c].L[(size_t) o.layer];
                const int ctgu = (int) L.gu_e.type, ctdn = (int) L.down_e.type;
                const char* cgname = strata::ds4::gguf::gg_type_name(ctgu);
                const char* cdname = strata::ds4::gguf::gg_type_name(ctdn);
                if (!cgname || !cdname) {
                    nr.why = "card " + std::to_string(c) + "'s seat for layer " + std::to_string(o.layer) +
                             " is a block type ggml has no name for: nothing can be requantized into it";
                    return false;
                }
                if (L.gu_e.n_out <= 0 || L.gu_e.n_in <= 0 || L.down_e.n_out <= 0 || L.down_e.n_in <= 0) {
                    nr.why = "card " + std::to_string(c) + "'s seat for layer " + std::to_string(o.layer) +
                             " has a matrix with no shape to decode";
                    return false;
                }
                if (L.gu_e.row_bytes * (std::size_t) L.gu_e.n_out != L.gu_e_stride ||
                    L.down_e.row_bytes * (std::size_t) L.down_e.n_out != L.down_e_stride) {
                    nr.why = "card " + std::to_string(c) + "'s seat for layer " + std::to_string(o.layer) +
                             " is not rows of its own row_bytes: a segment would be decoded at a width it was not "
                             "written at";
                    return false;
                }
                const std::size_t vgu = (std::size_t) L.gu_e.n_out * (std::size_t) L.gu_e.n_in;
                const std::size_t vdn = (std::size_t) L.down_e.n_out * (std::size_t) L.down_e.n_in;
                if (strata::ds4::gguf::gg_row_bytes(ctgu, (int64_t) vgu) != L.gu_e_stride ||
                    strata::ds4::gguf::gg_row_bytes(ctdn, (int64_t) vdn) != L.down_e_stride) {
                    nr.why = "card " + std::to_string(c) + " seats layer " + std::to_string(o.layer) + " as " +
                             std::to_string(L.gu_e_stride) + " + " + std::to_string(L.down_e_stride) +
                             " bytes of " + std::string(cgname) + " and " + std::string(cdname) +
                             ", and ggml writes those shapes differently: the delta is decoded into the bytes ggml "
                             "says, not into these";
                    return false;
                }
                // One row carries one gate|up matrix and one down matrix, seen at each card's slice.  Two cards that
                // seat the same layer in two different formats would need two rows, and a delta carries one.
                if (gname && (std::strcmp(gname, cgname) != 0 || std::strcmp(dname, cdname) != 0)) {
                    nr.why = "card 0 seats layer " + std::to_string(o.layer) + " as " + std::string(gname) + " and " +
                             std::string(dname) + " and card " + std::to_string(c) + " as " + std::string(cgname) +
                             " and " + std::string(cdname) + ": one row carries one format per matrix, so no single "
                             "decoding answers both";
                    return false;
                }
                if (!gname) {
                    gname = cgname;
                    dname = cdname;
                    tgu = ctgu;
                    tdn = ctdn;
                }
            }
            // The row's own three segments, at the FF width the geometry agreed on: gate and up are two matrices of
            // one shape and one format laid end to end, and down is one matrix whose rows run the whole FF width.
            const std::size_t half_v = (std::size_t) nr.wide.ffn * nr.wide.gu_n_in;
            const std::size_t dn_v = nr.wide.dn_n_out * (std::size_t) nr.wide.ffn;
            if (strata::ds4::gguf::gg_row_bytes(tgu, (int64_t) half_v) != nr.wide.gu_bytes / 2 ||
                strata::ds4::gguf::gg_row_bytes(tdn, (int64_t) dn_v) != nr.wide.dn_bytes) {
                nr.why = "layer " + std::to_string(o.layer) + " is a row of " + std::to_string(nr.wide.bytes) +
                         " bytes at the FF width " + std::to_string(nr.wide.ffn) + ", and " + std::string(gname) +
                         " and " + std::string(dname) + " write those shapes differently: the delta is decoded into "
                         "the bytes ggml says, not into these";
                return false;
            }
            nr.segs[0] = {0, half_v, nr.wide.gu_bytes / 2, gname};
            nr.segs[1] = {nr.wide.gu_bytes / 2, half_v, nr.wide.gu_bytes / 2, gname};
            nr.segs[2] = {nr.wide.gu_bytes, dn_v, nr.wide.dn_bytes, dname};
            nr.seg_type[0] = tgu;
            nr.seg_type[1] = tgu;
            nr.seg_type[2] = tdn;
            nr.n_segs = NAT_WIDE_SEGS;
            // A quant name asked for by the ledger is a name the seat has to actually be: the decoder requantizes
            // into the seat's two formats, and a ledger that names a third is asking for weights the seat cannot
            // hold. The row's own name is compared above (the check this build always made).
            if (!o.quant_target.empty()) {
                bool holds = false;
                for (int k = 0; k < nr.n_segs; ++k)
                    if (nr.segs[k].dtype == o.quant_target) holds = true;
                if (!holds) {
                    nr.why = "organ " + nat_name(o) + " asked for " + o.quant_target + ", and the seat it would take "
                             "is " + nr.segs[0].dtype + " and " + nr.segs[2].dtype + ": requantizing into a format " +
                             "the seat does not hold would answer this layer with weights that are not there";
                    return false;
                }
            }
            nr.is_delta = true;
            nr.delta_bytes = r->bytes;
            nr.base_bank = bbi;
            nr.base_row = o.row_id;
        }
        // FNX_PF_DELTA_SWAP: what this organ is made of, where a later plan can ask it. Written here rather than at
        // the copies because this is the one moment the organ has been proved - base folded, segments agreed, seat
        // formats confirmed - and a line about a refused organ could buy a wrong byte somewhere else. A whole row
        // names itself, so a difference learned on it in a later generation has something to be checked against.
        // Off (the default) nothing is sized, folded, written or asked.
        if (l2::evac::pf_delta_swap()) {
            l2::evac::Ledger& lg = l2::evac::swap_ledger();
            if (lg.rows() != NL * NEXP) lg.reset_rows(NL * NEXP);
            const int arow = o.layer * NEXP + o.expert;
            l2::evac::Delta seen;
            if (nr.is_delta && !lg.get_delta(arow, seen)) {
                l2::evac::BaseKey bk;
                if (nr.base_hex.size() < sizeof(bk.digest)) {
                    std::memcpy(bk.digest, nr.base_hex.c_str(), nr.base_hex.size() + 1);
                    bk.row_id = nr.base_row;
                    bk.bytes = nr.bytes;
                    bk.crc64 = nr.base_crc;
                }
                (void) lg.note_delta(arow, l2::evac::swap_gen(), fnx::bank128::tag_name(idx.tag), bk, nullptr,
                                     nr.delta_bytes, nr.bytes, 0, (unsigned long long) nr.bytes);
            } else if (!nr.is_delta && nr.land_hex.empty()) {
                std::string own, oerr;
                if (fnx::delta::base_digest_of_index(idx, o.bank, own, oerr)) {
                    nr.land_hex = own;
                    nr.land_crc = r->crc64;
                }
            }
            // FNX_PF_DELTA_FOLD (Step 3a): the same organ, written down a second time for a different reader. What
            // went in above says "a difference could stand in for this row"; what goes in here says what the
            // difference *is* - its rank, its coefficients, and the vectors they multiply - so a prompt pass can
            // answer the row with the base a card is already holding plus a rank-long line. Only LOWRANK_DELTA has
            // coefficients at all: an ACTIVE_CHAN_DELTA names channels and a BITPLANE_SLICE names bits, and neither
            // has a number to multiply a vector by, so both keep travelling whole (design 2, and Step 3b's work).
            //
            // Step 3b-2 and 3b' answered that: a seat's organ is written down for the fold ledger under all three
            // tags, because the fold ledger's job is to say what the *difference* is, and a masked row's floats and
            // a plane's bits are that answer just as coefficients are. Two of the three are registered here now; the
            // one case that still stays silent is a plane cut before 3b' gave it a unit -- the tag's own answer, not
            // a fault to print, and the row travels whole exactly as it did before the tag opened.
            if (nr.is_delta && fnx::deltafold::on()) {
                // Sized here, in front of the first note_row(): a boot naturalizes its organs at the quiescent
                // boundary, before any prompt pass has run plan() and before the tier has had a fold_setup() to
                // thank, and a row written into a ledger nobody sized is a row that answers "no delta" forever.
                fnx::deltafold::ensure_rows(NL, NEXP);
                std::string ferr;
                const int rank = idx.delta.rank;
                NatBank& nb = st.banks[(size_t) nr.bank];
                const bool chan_seat = (idx.tag == fnx::bank128::TagActiveChanDelta);
                const bool plane_seat = (idx.tag == fnx::bank128::TagBitplaneSlice);
                if (plane_seat) {
                    // No meta row, and no bank-shared numbers: the row's payload *is* the table, and the number one
                    // set bit adds came from the bank's own index. A bank cut before 3b' names neither scale nor
                    // unit, and that is the tag's answer -- no line, no refusal, and the row keeps travelling whole.
                    if (idx.delta.unit.empty()) {
                        // the index has no unit to add with: nothing for this build to write down
                    } else {
                        std::vector<unsigned char> hold;
                        std::string uerr;
                        float unit = 0.f;
                        if (!fnx::delta::plane_unit_of_index(idx, unit, uerr)) {
                            ferr = path + ": " + uerr;
                        } else if (!nb.rd->read_row_raw(o.row_id, hold, ferr)) {
                            // the row's own bits could not be read
                        } else if (!fnx::deltafold::note_plane_row(arow, (long long) nr.wide.chans, nr.wide.ffn,
                                                                  hold.data(), hold.size(),
                                                                  (int) idx.delta.plane_index, unit,
                                                                  nr.base_hex.c_str(), nr.base_row, nr.bytes,
                                                                  nr.base_crc, l2::evac::swap_gen(), ferr)) {
                            // note_plane_row named what it refused
                        }
                    }
                } else if (!chan_seat && idx.tag != fnx::bank128::TagLowrankDelta) {
                    // no refusal to log: the tag itself is the answer, and the plan says it once per pass
                } else if (!nb.meta.present || nb.meta.bytes.empty()) {
                    ferr = path + (chan_seat ? " carries no channel mask, so its values belong to no channel"
                                             : " carries no basis vectors, so its coefficients have nothing to multiply");
                } else if (nb.meta.bytes.size() !=
                           fnx::delta::delta_meta_bytes(idx.tag, rank, nr.wide.chans)) {
                    ferr = path + " carries " + std::to_string(nb.meta.bytes.size()) +
                           (chan_seat ? " bytes of channel mask, and a mask over " +
                                        std::to_string(nr.wide.chans) + " channels is " +
                                        std::to_string(fnx::delta::delta_meta_bytes(idx.tag, 0, nr.wide.chans)) +
                                        " of them"
                                      : " bytes of basis vectors for " + std::to_string(rank) +
                                            " vectors of " + std::to_string(nr.wide.chans) + " channels");
                } else if (chan_seat) {
                    const int fv = fnx::deltafold::add_chan_mask(nb.meta.bytes.data(), nb.meta.bytes.size(),
                                                                 (long long) nr.wide.chans, nb.path, ferr);
                    const fnx::deltafold::Chan* cm = (fv >= 0) ? fnx::deltafold::chan_at(fv) : nullptr;
                    if (!cm) {
                        // add_chan_mask said why (or the mask vanished out of a ledger that was just sized)
                    } else {
                        std::vector<unsigned char> hold;
                        if (!nb.rd->read_row_raw(o.row_id, hold, ferr)) {
                            // the row's own masked floats could not be read
                        } else if (hold.size() < fnx::delta::delta_round8(cm->w.size() * sizeof(float))) {
                            ferr = path + " row " + std::to_string(o.row_id) + " is " + std::to_string(hold.size()) +
                                   " bytes and the " + std::to_string(cm->w.size()) + " channels its mask names need"
                                   " at least " +
                                   std::to_string(fnx::delta::delta_round8(cm->w.size() * sizeof(float)));
                        } else if (!fnx::deltafold::note_chan_row(arow, (long long) nr.wide.chans, nr.wide.ffn, fv,
                                                                  (const float*) hold.data(), cm->w.size(),
                                                                  nr.base_hex.c_str(), nr.base_row, nr.bytes,
                                                                  nr.base_crc, l2::evac::swap_gen(), ferr)) {
                            // note_chan_row named what it refused
                        }
                    }
                } else {
                    const int fv = fnx::deltafold::add_basis((const float*) nb.meta.bytes.data(),
                                                             nb.meta.bytes.size(), rank, (long long) nr.wide.chans,
                                                             nb.path, ferr);
                    if (fv < 0) {
                        // add_basis said why
                    } else {
                        std::vector<unsigned char> hold;
                        if (!nb.rd->read_row_raw(o.row_id, hold, ferr)) {
                            // the row's own coefficients could not be read
                        } else if (hold.size() < (std::size_t) rank * sizeof(float)) {
                            ferr = path + " row " + std::to_string(o.row_id) + " is " +
                                   std::to_string(hold.size()) + " bytes and rank " + std::to_string(rank) +
                                   " needs at least " + std::to_string((std::size_t) rank * sizeof(float));
                        } else if (!fnx::deltafold::note_row(arow, rank, (long long) nr.wide.chans, nr.wide.ffn, fv,
                                                             (const float*) hold.data(), nr.base_hex.c_str(),
                                                             nr.base_row, nr.bytes, nr.base_crc,
                                                             l2::evac::swap_gen(), ferr)) {
                            // note_row named what it refused
                        }
                    }
                }
                // One line per organ that could not be registered, and only while somebody is looking: a fold that
                // declines is a fold that streams the row whole, which is never wrong and often simply what the
                // asset is.
                if (!ferr.empty() && st.fold_said < 8) {
                    ++st.fold_said;
                    std::fprintf(stderr, "fnx: naturalize: fold: %s/%lld: %s\n", nat_name(o).c_str(),
                                 (long long) o.row_id, ferr.c_str());
                }
            }
        }
        nr.ok = true;
        return true;
    };
    // ---- the organs a plan may be asked about, in the ledger's own order. Rebuilt when a read has just failed and
    // never on the ordinary boundary, so a bank is searched once per organ rather than once per tick.
    if (!st.ready_valid) {
        st.ready.clear();
        st.ready_org.clear();
        int shown = 0;
        for (size_t k = 0; k < st.organs.size(); ++k) {
            if (resolve(k)) {
                st.ready.push_back(st.organs[k]);
                st.ready_org.push_back((int) k);
                continue;
            }
            // A refusal is one sentence, per organ, and it has to be said out loud.  A base check that did not
            // match and the decoder's "this value fits no seat" both land here: until now the pass printed only
            // the first refusal it had, so a graduation that lost exactly one seat looked like one that lost none.
            if (st.verdict[k] == fnx::nat::OUT_NONE) st.verdict[k] = fnx::nat::OUT_REFUSED;
            NatRow& nr = st.rows[k];
            if (nr.said || st.verdict[k] != fnx::nat::OUT_REFUSED) continue;
            if (shown++ < 16) {
                nr.said = true;
                std::fprintf(stderr, "fnx: naturalize: %s: %s and its seat stays empty\n",
                             nat_name(st.organs[k]).c_str(), nr.why.c_str());
            }
        }
        int hushed = 0;
        for (size_t k = 0; k < st.rows.size(); ++k)
            if (!st.rows[k].ok && !st.rows[k].said && st.verdict[k] == fnx::nat::OUT_REFUSED) ++hushed;
        if (hushed > 0)
            std::fprintf(stderr, "fnx: naturalize: the other %d refused organ(s) say the same and are not repeated\n",
                         hushed);
        st.ready_valid = true;
        if (st.ready.empty()) {
            st.done = true;
            std::string first_why;
            for (const NatRow& nr : st.rows)
                if (!nr.ok && !nr.why.empty()) {
                    first_why = nr.why;
                    break;
                }
            std::fprintf(stderr, "fnx: naturalize: none of the %zu organ(s) can be seated by this build: %s\n",
                         st.organs.size(), first_why.empty() ? "the ledger names nothing" : first_why.c_str());
            return 0;
        }
    }
    // ---- what the cards can give, decided for the whole boundary at once. plan() seats an organ on every card or
    // on none, honours a seat hint only while it is free, and otherwise takes the pool's coldest owner by the route
    // file -- C36's layout contract, and the reason the ledger's order is the only order a restart can reproduce.
    const fnx::nat::Plan pl2 = fnx::nat::plan(st.ready, seats, std::min(tick_rows, quota - st.seated));
    // ---- what this boundary decided, kept per organ.  A plan answers for the organs it was handed now; the
    // closing line has to answer for the whole ledger, and printing one tally out of the other is how a run came
    // out reading "1 held / 3 already answered" out of a 4-organ graduation.  A seat this pass filled stays filled
    // in the tally, and only the first boundary may call an organ's own card seat the boot's answer -- so the
    // sixteen names are read out of the verdicts *before* the fold moves them, and the fold itself is the shared
    // one in l2_naturalize.hpp, which is what lets tools/l2_naturalize_test.cpp promise this sentence.
    ++st.plans;
    if (st.plans == 1) {
        for (size_t j = 0; j < pl2.outcome.size() && j < st.ready_org.size(); ++j) {
            const int k = st.ready_org[j];
            if (k < 0 || k >= (int) st.verdict.size()) continue;
            if (st.verdict[k] == fnx::nat::OUT_SEATED || pl2.outcome[j] != fnx::nat::OUT_HELD) continue;
            if (st.held_said++ < 16)
                std::fprintf(stderr, "fnx: naturalize: %s already answers from the cards' own seats: nothing moves\n",
                             nat_name(st.organs[(size_t) k]).c_str());
        }
    }
    fnx::nat::fold(st.verdict, st.ready_org, pl2.outcome);
    if (st.plans == 1 && pl2.held > 16)
        std::fprintf(stderr, "fnx: naturalize: the other %d organ(s) already answer from the cards' own seats\n",
                     pl2.held - 16);
    // Where the writes go: the mirrors above, and the dirty flags that say which pools have to be copied back. The
    // pool's first global slot number is identical on every card (checked before the sync), which is what lets one
    // SlotBase answer for all of them.
    struct Wr {
        Board* b;
    };
    Wr wr{&board};
    fnx::nat::Write writer;
    writer.ctx = &wr;
    writer.set_slot_of = [](void* ctx, int card, int expert, int slot) {
        Board* b = static_cast<Wr*>(ctx)->b;
        if (card < 0 || card >= NCARD || expert < 0 || expert >= NL * NEXP) return;
        (*b->cards)[(size_t) card].slot_of[(size_t) expert] = slot;
    };
    writer.set_owner = [](void* ctx, int card, int pool, int seat, int owner) {
        Board* b = static_cast<Wr*>(ctx)->b;
        if (card < 0 || card >= NCARD || pool < 0 || pool >= EC_POOLS) return;
        std::vector<int>& own = (*b->cards)[(size_t) card].own[pool];
        if (seat < 0 || seat >= (int) own.size()) return;
        own[(size_t) seat] = owner;
        (*b->cards)[(size_t) card].dirty[pool] = 1;
    };
    fnx::nat::SlotBase firsts;
    firsts.ctx = pool_first;
    firsts.first_slot = [](const void* ctx, int pool) {
        const int* f = static_cast<const int*>(ctx);
        return (pool >= 0 && pool < EC_POOLS) ? f[pool] : 0;
    };
    // ---- seat it, one organ at a time: read the row, copy each card's slice, publish, then keep the bytes alive
    // until the card has them. apply() per action rather than per plan because a read that fails half-way through
    // must leave the organs before it seated and this one not seated at all.
    int landed = 0;
    int fresh = 0;              // organs this boundary put on the cards for the first time: the only growth worth
                                // printing, and the only growth worth waking for
    std::vector<std::vector<char>> staged;
    // One organ's bytes, in the shape a seat holds them: a whole row read straight out of its bank, or a difference
    // added onto the base it was learned on and requantized back into the seat's own formats.  One row at a time,
    // and the staging buffer below is the only copy of it that exists -- 2b's contract is no bulk expansion, because
    // twenty-some banks of composed weights is exactly what makes this box swap (design 1.2).
    auto stage_row = [&](const NatRow& nr, char* dst, std::string& why) -> bool {
        std::size_t got = 0;
        if (!nr.is_delta) return st.banks[(size_t) nr.bank].rd->read_row(nr.row_id, dst, nr.bytes, got, why);
        std::vector<unsigned char> base(nr.bytes);
        if (!st.banks[(size_t) nr.base_bank].rd->read_row(nr.base_row, (char*) base.data(), nr.bytes, got, why)) {
            why = "the base row " + std::to_string(nr.base_row) + ": " + why;
            return false;
        }
        std::vector<unsigned char> drow;
        if (!st.banks[(size_t) nr.bank].rd->read_row_raw(nr.row_id, drow, why)) {
            why = "the delta row " + std::to_string(nr.row_id) + ": " + why;
            return false;
        }
        if (drow.size() != nr.delta_bytes) {
            why = "the delta row " + std::to_string(nr.row_id) + " answered with " + std::to_string(drow.size()) +
                  " bytes and its index says " + std::to_string(nr.delta_bytes);
            return false;
        }
        fnx::delta::Codec codec;
        codec.ctx = &nr;
        codec.to_float = nat_codec_to_float;
        codec.from_float = nat_codec_from_float;
        return fnx::delta::decode_row(st.banks[(size_t) nr.bank].rd->index(), st.banks[(size_t) nr.bank].meta,
                                      drow.data(), drow.size(), base.data(), base.size(), nr.segs, nr.n_segs, codec,
                                      (unsigned char*) dst, nr.bytes, why);
    };
    // An organ that could not be staged, or could not be cut into seats: its seat stays empty, the reason is said
    // once for that organ, and the bank stops being asked about until a restart.
    auto refuse_organ = [&](int oi, const std::string& why) {
        NatRow& nr = st.rows[(size_t) oi];
        nr.ok = false;
        nr.why = why;
        st.ready_valid = false;
        st.verdict[(size_t) oi] = fnx::nat::OUT_REFUSED;
        if (nr.said) return;
        nr.said = true;
        std::fprintf(stderr, "fnx: naturalize: %s: %s and its seat stays empty\n",
                     nat_name(st.organs[(size_t) oi]).c_str(), why.c_str());
    };
    for (const fnx::nat::Action& a : pl2.actions) {
        const int oi = st.ready_org[(size_t) a.organ];
        NatRow& nr = st.rows[(size_t) oi];
        std::string err;
        std::vector<char> stage(nr.bytes);
        // The row's own check value is verified on the way out (Reader's default): the organ that is about to answer
        // under a graph is the one worth checking, and a bank that fails here stops being asked about.
        if (!stage_row(nr, stage.data(), err)) {
            refuse_organ(oi, err);
            continue;
        }
        // ---- the wide row becomes one seat image per card before a byte is published.  A seat is that card's FF
        // slice of the row -- gate's rows, up's rows, and the down rows of those FF columns -- so reading it
        // straight out of the stage at a per-card offset laid card 0's down half over the row's up half, where
        // IQ4_XS bytes were then decoded as IQ4_NL.  That is how a graduation whose sums all added up landed a
        // weight that is not a number; gather_card() cuts the slice instead, and the desk tests check the cut
        // against expert_fill's own row_geometry and fill_row.
        std::vector<std::vector<char>> img((size_t) NCARD);
        bool gathered = true;
        for (int c = 0; c < a.cards_used && gathered; ++c) {
            if (!a.card[c].taken) continue;
            const LayerW& L = cards[(size_t) c].w->L[(size_t) (a.expert / NEXP)];
            const std::size_t need = L.gu_e_stride + L.down_e_stride;
            img[(size_t) c].resize(need);
            if (!fnx::nat::gather_card(nr.wide, c, (const unsigned char*) stage.data(), nr.bytes,
                                       (unsigned char*) img[(size_t) c].data(), need, err))
                gathered = false;
        }
        if (!gathered) {
            refuse_organ(oi, err);
            continue;
        }
        for (int c = 0; c < a.cards_used; ++c) {
            const fnx::nat::Move& mv = a.card[c];
            if (!mv.taken) continue;
            CardM& cm = cards[(size_t) c];
            ExpertCache& ec = cm.w->ec;
            const int p = mv.pool;
            const LayerW& L = cm.w->L[(size_t) (a.expert / NEXP)];
            ck(cudaSetDevice(cm.dev), "set");
            char* at = ec.pool[p] + (size_t) mv.seat * ec.slot_bytes[p];
            ck(cudaMemcpyAsync(at, img[(size_t) c].data(), L.gu_e_stride, cudaMemcpyDefault, (cudaStream_t) 0),
               "naturalize: gate|up");
            ck(cudaMemcpyAsync(at + ec.dn_off[p], img[(size_t) c].data() + L.gu_e_stride, L.down_e_stride,
                               cudaMemcpyDefault, (cudaStream_t) 0), "naturalize: down");
            cm.gu[(size_t) a.expert] = at;
            cm.dn[(size_t) a.expert] = at + ec.dn_off[p];
            // And the row this seat displaced. Its bytes are gone from the seat, so leaving its two addresses
            // pointing here would read the organ's weights twice and the displaced row not at all: it goes back to
            // its page-locked original when the loader made one, and otherwise to a row of the same pool -- the
            // same answer arena_slots() gives a zero boot (engine.cu:1246-1261), and the row the tier's refill
            // replaces the moment its bytes arrive.
            if (mv.victim >= 0) {
                const size_t iv = (size_t) mv.victim;
                const char* hg = (iv < cm.w->ec_host_gu.size()) ? cm.w->ec_host_gu[iv] : nullptr;
                const char* hd = (iv < cm.w->ec_host_dn.size()) ? cm.w->ec_host_dn[iv] : nullptr;
                if (hg && hd) {
                    cm.gu[iv] = hg;
                    cm.dn[iv] = hd;
                } else {
                    const int seat = (iv < cm.w->ec_seat0.size()) ? cm.w->ec_seat0[iv] : -1;
                    const int s = fnx::seat::row_of(seat, ec.s0[p], ec.n[p], mv.victim % NEXP);
                    char* at2 = ec.pool[p] + (size_t) (s - ec.s0[p]) * ec.slot_bytes[p];
                    cm.gu[iv] = at2;
                    cm.dn[iv] = at2 + ec.dn_off[p];
                }
            }
            cm.wrote = true;
        }
        unsigned long long land_gen = 0;   // the ledger generation this seat was stamped at; 0 when none was written
        // FNX_PF_DELTA_SWAP: and what the seat holds now, by name. A difference may only ever be added onto weights
        // that are provably in front of it, so the party that filled the seat is the party that has to say what it
        // filled it with: a delta seat reports its base, a whole-row seat reports the row. A seat nothing can name is
        // a seat that gets the whole row next time, which is the safe answer and the one taken before this switch.
        if (l2::evac::pf_delta_swap()) {
            bool seated = false;
            for (int c = 0; c < a.cards_used; ++c)
                if (a.card[c].taken) seated = true;
            const std::string& hex = nr.is_delta ? nr.base_hex : nr.land_hex;
            l2::evac::Ledger& lg = l2::evac::swap_ledger();
            if (seated && !hex.empty() && hex.size() < 33 && lg.rows() == NL * NEXP) {
                const unsigned long long gen = ++l2::evac::swap_gen();
                l2::evac::BaseKey hk;
                std::memcpy(hk.digest, hex.c_str(), hex.size() + 1);
                hk.row_id = nr.is_delta ? nr.base_row : nr.row_id;
                hk.bytes = nr.bytes;
                hk.crc64 = nr.is_delta ? nr.base_crc : nr.land_crc;
                (void) lg.note_held(a.expert, gen, hk);
                land_gen = gen;
                // And where the seat is. The line above says what a difference may be added onto; this says which
                // slot has to speak up when the arena lends that slot to K/V and the base stops being there.
                for (int c = 0; c < a.cards_used; ++c)
                    if (a.card[c].taken)
                        st.seats.push_back({c, a.card[c].pool, a.card[c].seat, a.expert, gen});
            }
        }
        // The images, not the wide stage, are what the stream still has to read: a seat is what stays alive past
        // this loop, and the wide row is dropped here rather than kept for every organ the boundary seats.
        for (int c = 0; c < a.cards_used; ++c)
            if (!img[(size_t) c].empty()) staged.emplace_back(std::move(img[(size_t) c]));
        fnx::nat::Plan one;
        one.actions.push_back(a);
        one.actions.back().seated_gen = land_gen;
        fnx::nat::apply(one, writer, firsts);
        ++landed;
        // The proof this organ is now sitting on the cards, kept once per ledger line. A seat the arena lends to
        // K/V stops holding it, the next boundary plans it again and the bytes land a second time -- the copy is
        // new, the seat is not, and only the seat belongs in the closing line.
        if (oi >= 0 && (size_t) oi < st.landed_once.size() && !st.landed_once[(size_t) oi]) {
            st.landed_once[(size_t) oi] = 1;
            ++fresh;
        }
    }
    // ---- the tables go back after the bytes have landed: one copy per card, owners only for the pools touched.
    // The staging buffers outlive the sync below for the same reason: an async copy reads its source on the stream,
    // not when the call returns.
    for (int c = 0; c < NCARD; ++c) {
        CardM& cm = cards[(size_t) c];
        if (!cm.wrote) continue;
        ExpertCache& ec = cm.w->ec;
        ck(cudaSetDevice(cm.dev), "set");
        ck(cudaDeviceSynchronize(), "naturalize: bytes landed");
        ck(cudaMemcpy(ec.ep_gu, cm.gu.data(), cm.gu.size() * sizeof(char*), cudaMemcpyHostToDevice),
           "naturalize: tables");
        ck(cudaMemcpy(ec.ep_dn, cm.dn.data(), cm.dn.size() * sizeof(char*), cudaMemcpyHostToDevice),
           "naturalize: tables");
        ck(cudaMemcpy(ec.slot_of, cm.slot_of.data(), cm.slot_of.size() * sizeof(int), cudaMemcpyHostToDevice),
           "naturalize: slots");
        for (int p = 0; p < EC_POOLS; ++p) {
            if (!cm.dirty[p] || ec.n[p] <= 0) continue;
            ck(cudaMemcpy(ec.owner + ec.s0[p], cm.own[p].data(), cm.own[p].size() * sizeof(int),
                          cudaMemcpyHostToDevice), "naturalize: owners");
            cm.dirty[p] = 0;
        }
    }
    staged.clear();
    if (!pl2.why.empty() && !st.why_said) {
        st.why_said = true;
        std::fprintf(stderr, "fnx: naturalize: %s\n", pl2.why.c_str());
    }
    // ---- the ledger, counted once per organ.  `landed` above is how many copies this boundary made, and an organ
    // whose seat the arena lent to K/V between boundaries is copied a second time while it stays the one seat it
    // already was.  Summing the copies is how run/20261224-032246's Run 12a closed with "48 of 48 seat(s) hold a
    // graduation's organs, 33 organ(s) already answered from one" over a 48-organ ledger: 14 seats landed at the
    // first boundary, then 16 + 16 + 2 copies at the next three, and the closing line printed the copies.  The
    // tally below is l2_naturalize.hpp's own -- the function tools/l2_naturalize_test.cpp drives -- so seats plus
    // the cards' answers plus no_room plus refused is the number of records the operator wrote, never more.
    const fnx::nat::Tally tl = fnx::nat::tally(st.verdict, st.landed_once);
    st.seated = tl.seated;
    constexpr int NAT_LOG_SEATS = 256;   // a line every this many seats, so a quiet hour stays quiet
    if (fresh && (st.seated >= st.said_at + NAT_LOG_SEATS || st.said_at == 0)) {
        st.said_at = st.seated;
        std::fprintf(stderr, "fnx: naturalize: %d of %d seat(s) hold a graduation's organs\n", st.seated, quota);
    }
    // Three boundaries that seat nothing *new* is the pass saying it has finished: what is left is either every
    // card's own seat already, or a seat no card can give, and in both cases waking for it twenty times a second
    // forever costs a request more than the seat is worth.  Counting copies here instead of new seats is the other
    // half of the miscount above: a seat that keeps flapping back and forth with the arena kept the pass awake and
    // kept eating its own quota, boundary after boundary.
    st.no_progress = fresh ? 0 : st.no_progress + 1;
    if (st.seated >= quota || st.no_progress >= 3) {
        st.done = true;
        std::fprintf(stderr,
                     "fnx: naturalize: done: %d of %d seat(s) hold a graduation's organs, %d organ(s) already "
                     "answered from one, %d no card can hold, %d refused by this build\n",
                     tl.seated, quota, tl.answered, tl.noroom, tl.refused);
    }
    return landed;
}

// A slot lent to K/V stops holding whatever sat in it, and a naturalized organ is one of the things that can: the
// seat is bought out of the arena pool like any other, and the swap ledger keeps saying "the base is home for this
// row" until somebody says otherwise.  Nobody else can know it happened, so the party that seats the organ keeps the
// seat's address (NatState::seats) and this takes the ledger line back with the slot -- through the very Cancel hook
// l2_naturalize.hpp's undo() uses, so an undo and an arena lend hand a seat back the one way.  A row whose line is
// gone resolves to Whole, which is the safe side: the next plan carries the row instead of a difference onto weights
// it is no longer sure of, and the swap counters stop counting seats that are not there.  Off -- the default -- the
// list is empty, nothing is asked and nothing is printed, exactly as before the switch existed.
void nat_take_back_lent(int card, int pool, int from, int to) {
    if (!l2::evac::pf_delta_swap()) return;
    NatState& st = nat_state();
    if (from >= to || st.seats.empty()) return;
    fnx::nat::Cancel cx;
    cx.ctx = nullptr;
    cx.forget = [](void*, int expert, unsigned long long gen) -> bool {
        // Step 3a's registry goes back with the seat: a difference whose organ has been taken back may not be left
        // adding itself onto weights on the next prompt pass. The fold's own guard is the same generation rule
        // cancel_graduation uses, so an older rollback cannot wipe what a newer boundary wrote.
        if (fnx::deltafold::on()) (void) fnx::deltafold::forget_row(expert, gen);
        return l2::evac::cancel_graduation(expert, gen);
    };
    size_t keep = 0;
    int taken = 0;
    for (const NatSeat& s : st.seats) {
        if (s.card == card && s.pool == pool && s.seat >= from && s.seat < to) {
            if (cx.forget) cx.forget(cx.ctx, s.expert, s.gen);
            ++taken;
        } else
            st.seats[keep++] = s;
    }
    st.seats.resize(keep);
    if (!taken) return;
    std::fprintf(stderr, "fnx: naturalize: %d organ(s) lent their slot to K/V: the swap ledger forgets their bases, "
                         "and those rows travel whole again\n", taken);
}

// lending: the slots' experts to RAM (their tables first), then K/V may write there; giving back: the pages are free,
// the slots come back and are filled again at once (arena_refill). Every card idle first: a window or a prompt pass in
// flight may read a slot being lent, or a page being given back
void Engine::arena_set(int w) {
    if (w == arena_w_) return;
    if (w < arena_base_ || w > arena_cap_) throw std::runtime_error("arena: top " + std::to_string(w) + " outside its range");
    const auto t0 = std::chrono::steady_clock::now();
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const ExpertCache& ec = m_.cards[c].ec;
        ck(cudaSetDevice(b.dev), "set");
        ck(cudaDeviceSynchronize(), "arena: cards idle");
        const int from = arena_slots_for(c, arena_w_), to = arena_slots_for(c, w);
        if (to > ec.n[ec.arena_pool] - EXPERT_WINDOW_SLOTS) throw std::runtime_error("arena: card " + std::to_string(c) + " would keep too few slots");
        arena_slots(ec, from, to, b.st);
        ck(cudaStreamSynchronize(b.st), "arena: slots");
        if (to > from) nat_take_back_lent(c, ec.arena_pool, from, to);   // a lent slot takes its graduation with it
        if (to < from) arena_refill(c, from, to);
    }
    if (w > arena_w_) {
        for (int pg = arena_w_; pg < w; ++pg) free_pages_.push_back(pg);
        // zeroed: they held expert weights, and the draft layer reads K/V it never wrote (batched windows skip it), which
        // as int8 rows and scales could be inf or NaN (the own pages only ever held finite K/V or zeros)
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            const size_t page = kvp_page(c) * sizeof(uint16_t);
            ck(cudaMemset((char*) cb_[c]->pool + (size_t) arena_w_ * page, 0, (size_t) (w - arena_w_) * page), "arena: zero");
        }
        arena_last_lend_ = std::chrono::steady_clock::now();
    } else {
        free_pages_.erase(std::remove_if(free_pages_.begin(), free_pages_.end(), [&](int pg) { return pg >= w; }), free_pages_.end());
    }
    std::sort(free_pages_.begin(), free_pages_.end(), std::greater<int>());
    const int old = arena_w_;
    arena_w_ = w;
    const std::vector<int> now = arena_lent();
    std::string per;
    double gib = 0;
    for (int c = 0; c < NCARD; ++c) {
        const ExpertCache& ec = m_.cards[c].ec;
        per += (c ? " / " : "") + std::to_string(now[(size_t) c]);
        gib = std::max(gib, (double) now[(size_t) c] * ec.slot_bytes[ec.arena_pool] / (1ull << 30));
    }
    std::fprintf(stderr, "fnx: arena: K/V pool %d -> %d pages (own %d, at most %d); slots lent %s (up to %.2f GiB of a card's experts in RAM), in %.1f ms\n",
                 old, w, arena_base_, arena_cap_, per.c_str(), gib,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

void Engine::arena_reclaim(double hold_s) {
    if (!arena_cap_ || arena_w_ == arena_base_) return;
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - arena_last_lend_).count() < hold_s) return;
    int top = arena_base_;
    for (const LaneHost& L : lanes_)
        for (int pg : L.pages) top = std::max(top, pg + 1);
    if (top < arena_w_) arena_set(top);
}

// FNX_ARENA_CHURN=1 (a test): before every window, ARENA_STEP more pages lent and the pool's top then given back to the
// highest page in use (those slots refilled), so lending and giving back run beside every kind of window
void Engine::arena_churn() {
    static const bool on = env_flag("FNX_ARENA_CHURN");
    if (!on || !arena_cap_) return;
    int top = arena_base_;
    for (const LaneHost& L : lanes_)
        for (int pg : L.pages) top = std::max(top, pg + 1);
    arena_set(std::min(arena_cap_, std::max(arena_w_, top) + ARENA_STEP));
    arena_set(top);
}

void Engine::ensure_pages(int n_pos) { ensure_pages_of(cur_, n_pos); }

void Engine::ensure_pages_of(int lane, int n_pos) {
    LaneHost& L = lanes_[(size_t) lane];
    const int need = n_pos / KVP_POS + 1;   // the page of position n_pos too: a block's pooled key can sit one page on
    if (need > cb_[0]->n_pages) throw Refused("context full: " + std::to_string(n_pos) + " positions");
    const size_t had = L.pages.size();
    // with an arena, slots lent for what the free pages lack: at least ARENA_STEP pages at a time
    if (const int short_by = need - (int) had - (int) free_pages_.size(); short_by > 0 && arena_w_ < arena_cap_)
        arena_set(std::min(arena_cap_, arena_w_ + std::max(short_by, ARENA_STEP)));
    if (const int short_by = need - (int) had - (int) free_pages_.size(); short_by > 0 && on_pool_short && !in_pool_short_ && pending_.empty()) {
        const int was = cur_;
        in_pool_short_ = true;
        try {
            on_pool_short(lane, short_by);
        } catch (...) {
            in_pool_short_ = false;
            throw;
        }
        in_pool_short_ = false;
        if (cur_ != was) throw std::runtime_error("on_pool_short left lane " + std::to_string(cur_) + " current, not " + std::to_string(was));
    }
    // all the pages or none: a lane holding pages its device page table lacks would write K/V through stale entries
    if (need - (int) had > (int) free_pages_.size())
        throw Refused("the K/V pool is full (" + std::to_string(n_pos) + " positions on this lane, " + std::to_string(need - (int) had) +
                      " more pages wanted, " + std::to_string(free_pages_.size()) + " free)");
    while ((int) L.pages.size() < need) {
        L.pages.push_back(free_pages_.back());
        free_pages_.pop_back();
    }
    if (L.pages.size() == had) return;
    for (CardBuf* b : cb_) {
        ck(cudaSetDevice(b->dev), "set");
        ck(cudaMemcpy(b->lanes[(size_t) lane].pt + had, L.pages.data() + had, (L.pages.size() - had) * sizeof(int), cudaMemcpyHostToDevice),
           "page table");
    }
}

std::vector<unsigned long long> Engine::probe_counts() const {
    const CardBuf& b = *cb_[0];
    if (!b.probe_cnt) return {};
    std::vector<unsigned long long> v(7);
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(v.data(), b.probe_cnt, 7 * sizeof(unsigned long long), cudaMemcpyDeviceToHost), "probe counts");
    return v;
}

std::vector<unsigned> Engine::route_counts() const {
    // the pass boundary, reached from the front end between requests: a cheap moment to hand the routing feed's
    // pending bytes to its file (off, this returns on one cached bool; a device copy already happens below)
    fnx::l2sim::flush_pending();
    const CardBuf& b = *cb_[0];
    if (!b.route_cnt) return {};
    std::vector<unsigned> v((size_t) 2 * NL * NEXP);
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(v.data(), b.route_cnt, v.size() * sizeof(unsigned), cudaMemcpyDeviceToHost), "route counts");
    // the tally lands here at the pass boundary, which is where a re-lay would happen too: hand it to step 0's
    // dry-run (a table read and a few lines to stderr; nothing of the engine's moves)
    if (l2::dyn_mode() >= 1) l2::note_route_counts(m_, v.data(), v.size());
    if (l2::dyn_mode() >= 2) l2::relay_picks(m_, v.data(), v.size());
    return v;
}

std::vector<unsigned> Engine::route_snapshot() const {
    // the same tally, looked at and left alone: no feed flush, no dry-run, no re-lay. A reply may only peek at the
    // counters while another turn owns the cards, which is exactly when tap=<dir> asks for them (src/tap.hpp).
    const CardBuf& b = *cb_[0];
    if (!b.route_cnt) return {};
    std::vector<unsigned> v((size_t) 2 * NL * NEXP);
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(v.data(), b.route_cnt, v.size() * sizeof(unsigned), cudaMemcpyDeviceToHost), "route snapshot");
    return v;
}

std::vector<float> Engine::last_hidden() const {
    // the head mixer's f32 rows (cb_[0]->mixed, MAXT x N): the newest hidden state of the window that ran last.
    // dd("result_norm") dumps the same buffer the same way (engine.cu:1664); a tap reads it after that window's
    // streams joined, so nothing has to be replayed - just looked at.
    const int rows = head_rows_ > 0 ? head_rows_ : 1;
    CardBuf& b = *cb_[0];
    std::vector<float> out((size_t) rows * N);
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(out.data(), b.mixed, out.size() * sizeof(float), cudaMemcpyDeviceToHost), "hidden tail");
    return out;
}

std::vector<unsigned> Engine::route_trace(size_t from) const {
    const CardBuf& b = *cb_[0];
    if (!b.route_trace) return {};
    unsigned long long n = 0;
    ck(cudaSetDevice(b.dev), "set");
    ck(cudaMemcpy(&n, b.route_trace_len, sizeof n, cudaMemcpyDeviceToHost), "route trace length");
    if (n > b.route_trace_cap) throw std::runtime_error("FNX_ROUTE_TRACE: " + std::to_string(n) + " picks, room for " +
                                                         std::to_string(b.route_trace_cap) + ": raise it");
    if (from >= n) return {};
    std::vector<unsigned> v((size_t) (n - from));
    std::memcpy(v.data(), b.route_trace + from, v.size() * sizeof(unsigned));
    return v;
}

std::vector<int> Engine::graph_key(const std::vector<int>& lanes) const {
    std::vector<int> k(lanes);
    for (int l : lanes) k.push_back(cb_[0]->lanes[(size_t) l].mrope != nullptr);
    k.push_back(cache_live());
    return k;
}

// a lane's states on each card, carved from a run of pool pages: recurrent states, conv histories (two halves), the
// PLE history, the QSA raw-key rings (every attention layer's and the draft layer's)
int Engine::lane_block_pages() const {
    const size_t ring_bytes = (size_t) qsa_ring_rows() * 128 * sizeof(uint16_t);
    int n = 0;   // the most any card needs (pages differ in size between cards)
    for (int c = 0; c < NCARD; ++c) {
        const CardW& w = m_.cards[c];
        size_t bytes = (size_t) 9 * D * 4 + ring_bytes + 256 * 64;   // the PLE history, the draft layer's ring, alignment
        for (int l = 0; l < NL; ++l)
            bytes += is_attn(l) ? ring_bytes : (size_t) w.nv() * HS * HS * 4 + (size_t) 2 * 3 * w.conv_ch() * 4;
        const size_t page = kvp_page(c) * sizeof(uint16_t);
        n = std::max(n, (int) ((bytes + page - 1) / page));
    }
    return n;
}

int Engine::add_lane() {
    if (!pending_.empty() || !rows_pending_.lanes.empty()) throw std::runtime_error("add_lane: a window is not committed");
    const size_t ring_bytes = (size_t) qsa_ring_rows() * 128 * sizeof(uint16_t);
    auto page_bytes = [](int c) { return kvp_page(c) * sizeof(uint16_t); };
    const int n = lane_block_pages();
    // a run of n free pages, highest first
    std::vector<int> fr(free_pages_);
    std::sort(fr.begin(), fr.end());
    int start = -1;
    for (int i = (int) fr.size() - n; i >= 0; --i)
        if (fr[(size_t) i + n - 1] - fr[(size_t) i] == n - 1) {
            start = fr[(size_t) i];
            break;
        }
    // an arena lends the run at its top (a lane's block stays as long as the engine: those slots stay lent)
    if (start < 0 && arena_w_ + n <= arena_cap_) {
        start = arena_w_;
        arena_set(arena_w_ + n);
        std::fprintf(stderr, "fnx: arena: lane %zu's block at pages %d..%d, lent for good (no run of %d free pages below)\n", lanes_.size(),
                     start, start + n - 1, n);
    }
    if (start < 0) throw std::runtime_error("add_lane: no run of " + std::to_string(n) + " free pages in the K/V pool");
    free_pages_.erase(std::remove_if(free_pages_.begin(), free_pages_.end(), [&](int p) { return p >= start && p < start + n; }),
                      free_pages_.end());
    LaneHost h;
    h.block0 = start;
    h.block_n = n;
    lanes_.push_back(h);
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        char* at = (char*) (b.pool + (size_t) start * kvp_page(c));
        ck(cudaMemset(at, 0, (size_t) n * page_bytes(c)), "lane block");
        auto take = [&](size_t bytes) {
            char* p = at;
            at += (bytes + 255) & ~(size_t) 255;
            return p;
        };
        LaneDev L;
        L.pt = dalloc<int>((size_t) b.n_pages);
        L.S.assign(NL, nullptr);
        L.chist.assign(NL, nullptr);
        L.ring.assign(NL, nullptr);
        for (int l = 0; l < NL; ++l) {
            if (is_attn(l)) {
                L.ring[l] = (uint16_t*) take(ring_bytes);
            } else {
                L.S[l] = (float*) take((size_t) w.nv() * HS * HS * 4);
                L.chist[l] = (float*) take((size_t) 2 * 3 * w.conv_ch() * 4);
            }
        }
        L.ple_hist = (float*) take((size_t) 9 * D * 4);
        L.mtp_ring = (uint16_t*) take(ring_bytes);
        L.ctl = dalloc<int>(2);
        b.lanes.push_back(L);
    }
    return (int) lanes_.size() - 1;
}

// the token rows into each of the HC streams, and the PLE rows
void Engine::embed_into(int r, int k, int p0, const std::function<int(int)>& tok_at, const char*) {
    if (!h_.ple) h_.ple = halloc<float>((size_t) MAXT * N);
    std::vector<float> emb((size_t) k * N);
    embed_rows(p0, k, tok_at, emb.data(), h_.ple + (size_t) r * N);
    for (int j = 0; j < k; ++j)
        for (int c = 0; c < HC; ++c) std::memcpy(h_.R0 + (size_t) (r + j) * D + c * N, emb.data() + (size_t) j * N, N * sizeof(float));
}

void Engine::rows_upload(CardBuf& b, int T) {
    ck(cudaMemcpyAsync(b.R, h_.R0, (size_t) T * D * 4, cudaMemcpyHostToDevice, b.st), "R0");
    ck(cudaMemcpyAsync(b.ple_emb, h_.ple, (size_t) T * N * 4, cudaMemcpyHostToDevice, b.st), "ple");
}

void Engine::embed_rows(int p0, int T, const std::function<int(int)>& tok_at_cell, float* emb, float* ple) const {
    std::memset(ple, 0, (size_t) T * N * sizeof(float));
    static const int8_t kv4[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const Tensor& pt = *m_.ple_table;
    const size_t prb = pt.row_bytes();
    // the PLE n-grams read an image cell as the model's image token
    const auto tok_at = [&](int q) -> int64_t {
        const int t = tok_at_cell(q);
        return t >= IMAGE_TOK ? m_.ple_image : t;
    };
    for (int t = 0; t < T; ++t) {
        const int p = p0 + t;
        embed_token(tok_at_cell(p), p, emb + (size_t) t * N);
        // PLE rows: n-grams of this token and the PLE_ORDERS - 1 before it (EOS / sequence start cut the window)
        int64_t ctx[PLE_ORDERS];
        ctx[0] = tok_at(p);
        bool cut = false;
        for (int s = 1; s < PLE_ORDERS; ++s) {
            const int q = p - s;
            const int64_t tk = q >= 0 ? tok_at(q) : -1;
            cut = cut || tk < 0 || tk == m_.ple_eos;
            ctx[s] = cut ? m_.ple_eos : tk;
        }
        for (int n = 2; n <= PLE_ORDERS; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * m_.ple_mult[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * m_.ple_mult[j];
            for (int gi = 0; gi < 8; ++gi) {
                const int h = (n - 2) * 8 + gi;
                const uint64_t r = mixed % m_.ple_vocab[h] + m_.ple_off[h];
                const uint8_t* src = pt.data + r * prb;
                for (int b = 0; b < PLE_DIM / 32; ++b) {
                    float* dst = &ple[(size_t) t * N + h * PLE_DIM + b * 32];
                    uint16_t dh;
                    if (pt.type == T_Q8_0) {
                        std::memcpy(&dh, src + b * 34, 2);
                        const float d = h2f(dh);
                        for (int j = 0; j < 32; ++j) dst[j] = d * (float) (int8_t) src[b * 34 + 2 + j];
                        continue;
                    }
                    std::memcpy(&dh, src + b * 18, 2);   // IQ4_NL
                    const float d = h2f(dh);
                    const uint8_t* qs = src + b * 18 + 2;
                    for (int j = 0; j < 16; ++j) {
                        dst[j] = d * kv4[qs[j] & 15];
                        dst[j + 16] = d * kv4[qs[j] >> 4];
                    }
                }
            }
        }
    }
}

// a sequence's device state on one card, in a fixed order: (pointer, bytes) pieces
std::vector<std::pair<char*, size_t>> state_pieces(CardBuf& b, const CardW& w, bool mtp, int pos, bool kv, unsigned hist_half,
                                                   const std::vector<int>& pages) {
    std::vector<std::pair<char*, size_t>> v;
    const size_t ring_bytes = (size_t) qsa_ring_rows() * 128 * sizeof(uint16_t);
    for (int l = 0; l < NL; ++l) {
        if (is_attn(l)) {
            v.emplace_back((char*) b.qsa_ring[l], ring_bytes);
        } else {
            v.emplace_back((char*) b.S[l], (size_t) w.nv() * HS * HS * sizeof(float));
            v.emplace_back((char*) (b.chist[l] + (size_t) hist_half * 3 * w.conv_ch()), (size_t) 3 * w.conv_ch() * sizeof(float));
        }
    }
    v.emplace_back((char*) b.ple_hist, (size_t) 9 * D * sizeof(float));
    if (mtp) v.emplace_back((char*) b.mtp_qsa_ring, ring_bytes);
    // the pages holding positions 0 .. pos (every layer's K/V rows and pooled keys, the draft layer's too)
    if (kv)
        for (int i = 0; i <= pos / KVP_POS && i < (int) pages.size(); ++i)
            v.emplace_back((char*) (b.pool + (size_t) pages[(size_t) i] * b.pg.page), b.pg.page * sizeof(uint16_t));
    return v;
}

// out[t][r] = W[r] . y[t]: the split Q8_0 kernel, or mmvq for other types
void Engine::dense(const DW& W, const void* y, float* out, CardBuf& b, int T) {
    if (W.s.q) q8s_gemv(W.s, W.n_out, W.n_in, y, out, W.n_out, T, b.st);
    else mmvq(W, 0, b.dense[T], nullptr, 1, y, out, W.n_out, b.st);
}

// an attention layer's mixer after its hc read (mixed in b.xq): q/k/v, the window's K/V into kc/vc at ctl[0], the
// attention, the output projection into b.bo_a
void Engine::attention(int T, CardBuf& b, const CardW& w, const LayerW& L, uint16_t* kc, uint16_t* vc, const int* ctl,
                       uint16_t* qsa_ring, uint16_t* qsa_pooled, int call, unsigned long long* prof) {
    // the indexer first (it reads mixed / its q8 copy, which the projections below leave as they are)
    if (!L.idx_wq) dense(L.idx_qk, b.xq, b.qsa_y, b, T);
    qsa(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, L.idx_qn, L.idx_kn, qsa_ring, qsa_pooled, b.pg, b.qsa_q, b.qsa_scores, b.qsa_cells,
        b.qsa_ncells, max_ctx_ / 4, ctl, T, m_.eps, rope_of(b.mrope), b.att_ring.card, b.st);
    // FNX_DEC_PROF: the window's own selection, before the three projections (dec_prof.hpp)
    if (prof) dp_stamp(prof + dp::S_A_QSA, 1, b.st);
    // q, k and v in one launch, or three: the launch takes the same row-per-warp ladder one matrix alone takes, so
    // the only thing the fused road changes is how many launches carry the same three sums. Its floor is the row
    // count the segmented kernel was built for - 8192 as it has always been, one ladder rung lower with the flag.
    const int qkv_rows = L.wq.n_out + L.wk.n_out + L.wv.n_out;
    if (L.wq.s.q && L.wk.s.q && L.wv.s.q && L.wq.n_in == L.wk.n_in && L.wq.n_in == L.wv.n_in && L.wq.n_in % 16 == 0 &&
        qkv_rows >= (qkv_fuse_on() ? 4096 : 8192)) {
        const Q8S ws[3] = {L.wq.s, L.wk.s, L.wv.s};
        const int rows[3] = {L.wq.n_out, L.wk.n_out, L.wv.n_out};
        float* const outs[3] = {b.qg, b.k, b.v};
        q8s_gemv_segs(ws, rows, outs, rows, 3, L.wq.n_in, b.xq, T, b.st);
    } else {
        dense(L.wq, b.xq, b.qg, b, T);
        dense(L.wk, b.xq, b.k, b, T);
        dense(L.wv, b.xq, b.v, b, T);
    }
    if (prof) dp_stamp(prof + dp::S_A_PREP, 1, b.st);   // what the append costs apart from the projections
    attn_prep_append(b.qg, b.k, b.v, L.q_norm, L.k_norm, kc, vc, b.pg, b.att_ring.card, T, ctl, m_.eps, rope_of(b.mrope), b.st);
    if (prof) dp_stamp(prof + dp::S_A_QKV, 1, b.st);
    attn(b.qg, kc, vc, b.pg, b.att, b.att_ring, (const unsigned*) (ctl + 1), call, ctl, T, b.att_part, b.st, b.qsa_cells, b.qsa_ncells);
    if (prof) dp_stamp(prof + dp::S_A_CORE, 1, b.st);
    quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
    dense(L.wo, b.xq, b.bo_a, b, T);
}

// the FFN half: the hc read with the attention half's write folded in, the shared expert (in the router's and the
// routed gate|up's launches on Q4_K layers, else on the second stream beside the router), the routing and the routed
// experts, the weighted sum across the cards into b.bo_f
void Engine::ffn_half(int T, int call, CardBuf& b, const CardW& w, const LayerW& L, float* R, const int* ctl,
                      unsigned long long* prof, bool full_window) {
    const int P = T * TOPK, ffs = w.ff1 - w.ff0;
    if (prof) dp_stamp(prof + dp::S_FFN, 1, b.st);
    hc_read(R, b.bo_a, b.inj_a, L.hc_norm[1], L.hc_down[1], L.hc_up[1], L.hc_inj[1], m_.eps, b.mixed, b.inj_f, b.hcs, b.ring.err, T, b.st, b.xq);
    // FNX_DEC_PROF: where the hyper-connection read leaves off and the routing begins (dec_prof.hpp)
    if (prof) dp_stamp(prof + dp::S_SUB_HC, 1, b.st);
    // the shared expert (rows P + t of part): its gate|up in the router's launch and its swiglu and down in the routed
    // gate|up's (Q4_K experts), else on the second stream (a fork and a join cost ~5 us more than the launches' blocks)
    // (every expert type moe_gate_up handles; FNX_SH_FUSE=0 puts the non-Q4_K types back on the second stream)
    static const bool sh_all = env_int("FNX_SH_FUSE", 1) != 0;
    const bool sh_in = (L.gu_e.type == T_Q4_K || (sh_all && (L.gu_e.type == T_Q5_K || L.gu_e.type == T_Q5_1 || L.gu_e.type == T_Q4_0 || L.gu_e.type == T_Q8_0 || L.gu_e.type == T_IQ4_NL || L.gu_e.type == T_IQ4_XS || L.gu_e.type == T_IQ3_S || L.gu_e.type == T_IQ3_XXS || L.gu_e.type == T_IQ2_S))) && L.sh_gu.s.q && L.sh_down.s.q && ffs % 32 == 0 && ffs <= SH_MAXF;
    if (!sh_in) {
        ck(cudaEventRecord(b.fork, b.st), "fork");
        ck(cudaStreamWaitEvent(b.st2, b.fork, 0), "fork wait");
        q8s_gemv(L.sh_gu.s, 2 * ffs, N, b.xq, b.sh_gu, 2 * ffs, T, b.st2);
        swiglu_stacked_q8_1(b.sh_gu, b.sh_hq, ffs, T, b.st2);
        q8s_gemv(L.sh_down.s, N, ffs, b.sh_hq, b.part + (size_t) P * N, N, T, b.st2);
        ck(cudaEventRecord(b.join, b.st2), "join");
    }
    const int lyr = (int) (&L - w.L.data());
    // experts in RAM: the router's last block plans this window's slots (the prefetch probe scores the picks against
    // the slots as they were, so with it the plan runs after, in moe_cache)
    const bool live = cache_live() && lyr >= 0 && lyr < NL;
    const bool plan_in_router = live && !b.probe_cnt;
    // FNX_CACHE_TAIL: the copies a layer's plan reserves wait until the window is done with the hyper-connections,
    // and run beside the head instead (kernels.hpp). Every layer keeps a row of its own until then; the layer that
    // still copies inline - the window's last, right before its own gate|up - uses the spare row after them. What the
    // plan reserves is the slot itself, in the tables, so waiting changes nothing for the layers that follow.
    static const bool cache_tail = env_int("FNX_CACHE_TAIL", 1) != 0;
    const bool defer = cache_tail && full_window && live && lyr < NL - 1;
    int* const list_row = (live && b.cache_list) ? b.cache_list + (size_t) (defer ? lyr : NL) * CACHE_LSTRIDE : b.cache_list;
    router_route(L.router, b.mixed, b.logits, T, b.topi, b.topw, b.jobs_gu, b.jobs_dn, b.njobs, b.st, plan_in_router ? &w.ec : nullptr,
                 lyr, list_row, sh_in ? &L.sh_gu.s : nullptr, 2 * ffs, b.xq, b.sh_gu, b.d_cpu_box,
                 b.l2_dec_map, b.l2_dec_on ? b.xq : nullptr, l2::dec::cap(),
                 prof ? prof + dp::S_R_GEMV : nullptr);
    // FNX_DEC_PROF: the router's own launch is behind it; a fused shared expert rode in with it, a non-fused one was
    // launched on the second stream above and is not waited for until moe_down's end
    if (prof) dp_stamp(prof + dp::S_SUB_ROUTER, 1, b.st);
    if (const int l = lyr; l >= 0 && l < NL) {
        if (b.route_cnt) route_count(b.topi, P, b.route_cnt + (size_t) l * NEXP, b.st);
        if (b.route_trace) fnx::route_trace(b.topi, P, l, b.route_trace, b.route_trace_len, b.route_trace_cap, b.st);
        if (b.probe_cnt) {
            if (l > 0)
                probe_score(b.topi, b.probe_guess + (size_t) l * MAXT * TOPK, T, w.ec.n_slots ? w.ec.slot_of + (size_t) l * NEXP : nullptr,
                            b.probe_cnt, b.st);
            if (l + 1 < NL) {
                gemv_f32(w.L[(size_t) l + 1].router, b.mixed, b.probe_logits, NEXP, N, T, b.st);
                probe_guess(b.probe_logits, T, b.probe_guess + (size_t) (l + 1) * MAXT * TOPK, b.st);
            }
        }
        // the planned experts copied into their slots before the MoE kernels read the layer's tables
        if (prof) dp_stamp(prof + dp::S_SUB_TAIL, 1, b.st);
        if (live) {
            if (defer)
                moe_cache_defer(l, L.gu_e_stride, L.down_e_stride, w.ec, list_row, b.st,
                                plan_in_router ? nullptr : b.jobs_gu, b.njobs);
            else
                moe_cache(l, L.gu_e_stride, L.down_e_stride, w.ec, list_row, b.st, plan_in_router ? nullptr : b.jobs_gu, b.njobs,
                          dp::copy_ctr(prof));
        }
    }
    if (prof) dp_stamp(prof + dp::S_GU, 1, b.st);
    if (sh_in) moe_gate_up(L.gu_e, L.gu_e_stride, b.jobs_gu, b.njobs, P, b.xq, b.gu, b.st, &L.sh_down.s, ffs, b.sh_gu, b.part + (size_t) P * N, dp::gu_ctr(prof));
    else moe_gate_up(L.gu_e, L.gu_e_stride, b.jobs_gu, b.njobs, P, b.xq, b.gu, b.st, nullptr, 0, nullptr, nullptr, dp::gu_ctr(prof));
    if (prof) dp_stamp(prof + dp::S_DN, 1, b.st);
    moe_down(L.down_e, L.down_e_stride, b.jobs_dn, b.njobs, P, b.gu, b.part, b.st, dp::dn_ctr(prof));
    if (!sh_in) ck(cudaStreamWaitEvent(b.st, b.join, 0), "join wait");
    // FNX_DEC_PROF: the merge kernel carries its own four stamps (it is where both waits live); a layer with no box
    // still needs its slots filled, or the ruler would read the previous window's numbers for them.
    if (b.d_cpu_box) cpu_moe_merge(b.d_cpu_box, b.part, b.st, prof ? prof + dp::S_MERGE : nullptr);
    else if (prof) dp_stamp(prof + dp::S_MERGE, 4, b.st);
    RingMoe m;
    m.part = b.part;
    m.topw = b.topw;
    m.logits = b.logits;
    ring_sum(b.ring, b.bo_f, T, (const unsigned*) (ctl + 1), call, b.st, m);
    if (prof) dp_stamp(prof + dp::S_END, 1, b.st);
    // 8b-v2: the MoE probes held by this card's two launches report here, past the layer's last stamp. A launch of one
    // costs 0.13..0.15 ms on a busy stream, and issued where the launches themselves sat it landed inside the very
    // spans the ruler times. The one value a probe reads on the device is the layer's job count, which the router wrote
    // before any MoE launch of this layer and nothing past here touches, so reporting late changes no number.
    if (prof) moe_probe_flush(b.st);
}

// every card's work for one window of T rows, in stream order (captured into a graph unless dumping)
void Engine::enqueue(int T, bool dumps) {
    const float eps = m_.eps;
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    auto dd = [&](const std::string& name, int layer, const float* p, int n) {
        if (dumps) dump_dev(name, layer, p, T, n);
    };
    for (int l = 0; l < NL; ++l) {
        const bool pending = l > 0;
        // ---- attention half
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            dp::mark(c, l, dp::S_ATT, b.st);
            // FNX_DEC_PROF: the attention half's own ruler, the same buffer the FFN half below writes (dec_prof.hpp).
            // Null on every other path, so an unmeasured round runs no extra node at all.
            unsigned long long* prof = dp::base(c, l);
            bool apply = pending;
            if (l == PLE_LAYER) {
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                apply = false;
                quantize_q8_1(b.ple_emb, b.xq, N, T, b.st);
                dense(w.ple_key, b.xq, b.ple_key, b, T);
                dense(w.ple_value, b.xq, b.ple_val, b, T);
                ple_post(b.R, b.ple_key, b.ple_val, w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv, w.ple_conv,
                         b.ple_hist, b.ple_hsnap, T, eps, b.st, b.ple_key + (size_t) MAXT * D);
            }
            hc_read(b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                    b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
            if (prof) dp_stamp(prof + dp::S_A_HC, 1, b.st);
            if (!is_attn(l)) {
                const int nv = w.nv(), ch = w.conv_ch();
                // ab beside qkvz in one launch (a fork and a join: ~5 us more). Every width q8s_gemv can do: the rows a
                // warp takes are chosen the way q8s_gemv chooses them, so a model that lands qkvz on 8192 rows by
                // splitting the matrix over two cards still fuses it, and the values do not move (dense.cuh)
                if (qkvz_fuse_on() && L.qkvz.s.q && 2 * nv <= 160 && L.qkvz.n_out >= 4096) {
                    q8s_gemv_f32(L.qkvz.s, L.qkvz.n_out, L.qkvz.n_in, b.xq, b.qkvz, L.ab, b.mixed, b.ab, 2 * nv, T, b.st);
                } else {
                    ck(cudaEventRecord(b.fork, b.st), "fork");
                    ck(cudaStreamWaitEvent(b.st2, b.fork, 0), "fork wait");
                    gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st2);
                    ck(cudaEventRecord(b.join, b.st2), "join");
                    dense(L.qkvz, b.xq, b.qkvz, b, T);
                    ck(cudaStreamWaitEvent(b.st, b.join, 0), "join wait");
                }
                if (prof) dp_stamp(prof + dp::S_A_QKV, 1, b.st);
                gdn_core(b.qkvz, b.ab, b.chist[l], L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.S[l], b.xq, b.ctl, b.gdn_scratch, b.snap[l],
                         b.hsnap[l], w.nk, nv, w.vmap, T, eps, b.st);
                if (prof) dp_stamp(prof + dp::S_A_CORE, 1, b.st);
                dense(L.ssm_out, b.xq, b.bo_a, b, T);
            } else {
                attention(T, b, w, L, b.kc[l], b.vc[l], b.ctl, b.qsa_ring[l], b.qsa_pooled[l], 128 + l, prof);
            }
            dp::mark(c, l, dp::S_RING, b.st);
            ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.ctl + 1), call, b.st);
        });
        ++call;
        dd("hc_mixed", l, cb_[0]->mixed, N);
        dd("mixer_out", l, cb_[0]->bo_a, N);
        // ---- FFN half
        each([&](int c, CardBuf& b, const CardW& w) { ffn_half(T, call, b, w, w.L[l], b.R, b.ctl, dp::base(c, l)); });
        df2_tap_window(l, T);
        ++call;
        dd("ffn_mixed", l, cb_[0]->mixed, N);
        dd("ffn_out", l, cb_[0]->bo_f, N);
        dd("R_pending", l, cb_[0]->R, D);
        dd("inj_ffn", l, cb_[0]->inj_f, HC);
    }
    // ---- head: the final mixer (no injection) with the last write folded in, then this card's vocabulary
    head_rows_ = T;   // the window whose head mixer writes cb_[0]->mixed: h_post's row count (tap=<dir>, src/tap.hpp)
    each([&](int c, CardBuf& b, const CardW& w) {
        dp::mark(c, NL, dp::S_ATT, b.st);
        hc_read(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        // FNX_CACHE_TAIL: this read is the window's last hyper-connection, so forking here keeps the deferred copies
        // beside no hc_read and no hc_write at all (hc.cuh:12 - nothing else may run on the card during a read). The
        // join below is where the window's own stream picks them up, which is before anything else can reach one.
        static const bool cache_tail = env_int("FNX_CACHE_TAIL", 1) != 0;
        const bool tail_run = cache_tail && NL > 1 && cache_live() && b.cache_list && w.ec.n_slots;
        if (tail_run) {
            ck(cudaEventRecord(b.tail_fork, b.st), "tail fork");
            ck(cudaStreamWaitEvent(b.st_tail, b.tail_fork, 0), "tail fork wait");
            moe_cache_tail(w.ec, b.cache_list, b.st_tail, dp::tail(c));
        }
        dense(w.out, b.xq, b.head_logits, b, T);
        argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
        if (unsigned long long* t = tail_run ? dp::tail(c) : nullptr) dp_stamp(t + 2, 1, b.st);
        dp::mark(c, NL, dp::S_RING, b.st);
        if (tail_run) {
            ck(cudaEventRecord(b.tail_join, b.st_tail), "tail join");
            ck(cudaStreamWaitEvent(b.st, b.tail_join, 0), "tail join wait");
            if (unsigned long long* t = dp::tail(c)) dp_stamp(t + 3, 1, b.st);
        }
    });
    dd("result_norm", -1, cb_[0]->mixed, N);
}

// enqueue()'s layers for a window of one row per lane (row r: lanes[r]): the shared work over all rows, the
// sequence's own work (the PLE block, the recurrent core, QSA, the rotation, the K/V append, the attention partials)
// per row with its lane's state and ctl
void Engine::enqueue_batch(const std::vector<int>& lanes) {
    const int T = (int) lanes.size();
    const float eps = m_.eps;
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    for (int l = 0; l < NL; ++l) {
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            bool apply = l > 0;
            if (l == PLE_LAYER) {
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                apply = false;
                quantize_q8_1(b.ple_emb, b.xq, N, T, b.st);
                dense(w.ple_key, b.xq, b.ple_key, b, T);
                dense(w.ple_value, b.xq, b.ple_val, b, T);
                for (int r = 0; r < T; ++r)   // gated and normed rows past every key row (ple_key holds 3 MAXT rows)
                    ple_post(b.R + (size_t) r * D, b.ple_key + (size_t) r * D, b.ple_val + (size_t) r * N, w.ple_norm_key, w.ple_norm_query,
                             w.ple_norm_conv, w.ple_conv, b.lanes[(size_t) lanes[r]].ple_hist, b.ple_hsnap, 1, eps, b.st,
                             b.ple_key + (size_t) MAXT * D);
            }
            hc_read(b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                    b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
            if (!is_attn(l)) {
                const int nv = w.nv();
                gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st);
                dense(L.qkvz, b.xq, b.qkvz, b, T);
                float** rec = b.lane_gdn[(size_t) T];
                const GdnLanes gl{rec + (size_t) l * MAXT, rec + (size_t) (NL + l) * MAXT, b.lane_rows[(size_t) T]};
                gdn_core_lanes(b.qkvz, b.ab, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.gdn_scratch, w.nk, nv, w.vmap, gl, T, eps, b.st);
                dense(L.ssm_out, b.xq, b.bo_a, b, T);
            } else {
                if (!L.idx_wq) dense(L.idx_qk, b.xq, b.qsa_y, b, T);
                else qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
                dense(L.wq, b.xq, b.qg, b, T);
                dense(L.wk, b.xq, b.k, b, T);
                dense(L.wv, b.xq, b.v, b, T);
                const int mp = max_ctx_ / 4;
                for (int r = 0; r < T; ++r) {
                    const LaneDev& LD = b.lanes[(size_t) lanes[r]];
                    KvPages pg = b.pg;   // the card's page size and rows, the lane's table
                    pg.pt = LD.pt;
                    qsa_index(b.qsa_y + (size_t) r * qsa_rows(), L.idx_qn, L.idx_kn, LD.ring[l], b.qsa_pooled[l], pg, b.qsa_q + (size_t) r * 512,
                              LD.ctl, 1, eps, rope_of(LD.mrope), b.st);
                    attn_prep(b.qg + (size_t) r * NQH * 2 * HD, b.k + (size_t) r * NKVH * HD, L.q_norm, L.k_norm, NQH, NKVH, LD.ctl, 1, eps,
                              rope_of(LD.mrope), b.st);
                    kv_append(b.k + (size_t) r * NKVH * HD, b.v + (size_t) r * NKVH * HD, b.kc[l], b.vc[l], pg, b.att_ring.card, 1, LD.ctl,
                              b.st);
                }
                // every row's selection and attention partials at once, each on its lane's position and pages
                const LaneRows lr{b.lane_rows[(size_t) T], b.lane_rows[(size_t) T] + MAXT};
                qsa_select_lanes(b.qsa_q, b.qsa_pooled[l], b.pg, b.qsa_scores, b.qsa_cells, b.qsa_ncells, mp, lr, T, b.att_ring.card, b.st);
                attn_part_lanes(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_part, b.st, b.qsa_cells, b.qsa_ncells, b.att_ring.card);
                attn_finish(b.qg, b.att, b.att_ring, (const unsigned*) (b.ctl + 1), 128 + l, T, b.att_part, b.st);
                quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
                dense(L.wo, b.xq, b.bo_a, b, T);
            }
            ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.ctl + 1), call, b.st);
        });
        ++call;
        each([&](int, CardBuf& b, const CardW& w) { ffn_half(T, call, b, w, w.L[l], b.R, b.ctl, nullptr, false); });
        ++call;
    }
    head_rows_ = T;   // the window whose head mixer writes cb_[0]->mixed: h_post's row count (tap=<dir>, src/tap.hpp)
    each([&](int, CardBuf& b, const CardW& w) {
        hc_read(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        dense(w.out, b.xq, b.head_logits, b, T);
        argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
    });
}

// enqueue_batch()'s layers for a window of several rows a lane (verify_rows): the shared work over all rows as there;
// each lane's own work over its rows as a window of its own does it (the rows chained through its recurrent state, the
// state and histories after each row kept for commit_rows), and every row's selection and attention partials at once,
// each at its own position (row_pos) on its lane's pages
void Engine::enqueue_rows(const std::vector<int>& lanes, const std::vector<int>& counts) {
    const RowSegs sg = row_segs(counts);
    const int T = sg.T, nl = (int) lanes.size();
    const float eps = m_.eps;
    int call = 0;
    auto each = [&](auto&& f) {
        for (int c = 0; c < NCARD; ++c) {
            ck(cudaSetDevice(cb_[c]->dev), "set");
            f(c, *cb_[c], m_.cards[c]);
        }
    };
    for (int l = 0; l < NL; ++l) {
        each([&](int c, CardBuf& b, const CardW& w) {
            const LayerW& L = w.L[l];
            bool apply = l > 0;
            if (l == PLE_LAYER) {
                hc_write(b.R, b.bo_f, b.inj_f, T, b.st);
                apply = false;
                quantize_q8_1(b.ple_emb, b.xq, N, T, b.st);
                dense(w.ple_key, b.xq, b.ple_key, b, T);
                dense(w.ple_value, b.xq, b.ple_val, b, T);
                for (int i = 0; i < nl; ++i) {   // gated and normed rows past every key row (ple_key holds 3 MAXT rows)
                    const size_t r = (size_t) sg.r0[(size_t) i];
                    ple_post(b.R + r * D, b.ple_key + r * D, b.ple_val + r * N, w.ple_norm_key, w.ple_norm_query, w.ple_norm_conv,
                             w.ple_conv, b.lanes[(size_t) lanes[i]].ple_hist, b.ple_hsnap + r * 9 * D, counts[(size_t) i], eps, b.st,
                             b.ple_key + (size_t) MAXT * D);
                }
            }
            hc_read(b.R, apply ? b.bo_f : nullptr, b.inj_f, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed,
                    b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
            if (!is_attn(l)) {
                const int nv = w.nv();
                gemv_f32(L.ab, b.mixed, b.ab, 2 * nv, N, T, b.st);
                dense(L.qkvz, b.xq, b.qkvz, b, T);
                float** rec = b.lane_gdn[(size_t) T];
                for (const RowGroup& g : sg.groups) {
                    const GdnLanes gl{rec + (size_t) l * MAXT + g.s0, rec + (size_t) (NL + l) * MAXT + g.s0, b.seg_ctl[(size_t) T] + g.s0,
                                      b.seg_row0[(size_t) T] + g.s0, b.snap[l], b.hsnap[l]};
                    gdn_core_segs(b.qkvz, b.ab, L.conv, L.dt_bias, L.ssm_a, L.ssm_norm, b.xq, b.gdn_scratch, w.nk, nv, w.vmap, gl, g.n,
                                  g.count, eps, b.st);
                }
                dense(L.ssm_out, b.xq, b.bo_a, b, T);
            } else {
                if (!L.idx_wq) dense(L.idx_qk, b.xq, b.qsa_y, b, T);
                else qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
                dense(L.wq, b.xq, b.qg, b, T);
                dense(L.wk, b.xq, b.k, b, T);
                dense(L.wv, b.xq, b.v, b, T);
                const int mp = max_ctx_ / 4;
                for (int i = 0; i < nl; ++i) {
                    const LaneDev& LD = b.lanes[(size_t) lanes[i]];
                    KvPages pg = b.pg;   // the card's page size and rows, the lane's table
                    pg.pt = LD.pt;
                    const size_t r = (size_t) sg.r0[(size_t) i];
                    const int k = counts[(size_t) i];
                    qsa_index(b.qsa_y + r * qsa_rows(), L.idx_qn, L.idx_kn, LD.ring[l], b.qsa_pooled[l], pg, b.qsa_q + r * 512, LD.ctl, k, eps,
                              rope_of(LD.mrope), b.st);
                    attn_prep(b.qg + r * NQH * 2 * HD, b.k + r * NKVH * HD, L.q_norm, L.k_norm, NQH, NKVH, LD.ctl, k, eps,
                              rope_of(LD.mrope), b.st);
                    kv_append(b.k + r * NKVH * HD, b.v + r * NKVH * HD, b.kc[l], b.vc[l], pg, b.att_ring.card, k, LD.ctl, b.st);
                }
                const LaneRows lr{b.lane_rows[(size_t) T], b.lane_rows[(size_t) T] + MAXT};
                qsa_select_lanes(b.qsa_q, b.qsa_pooled[l], b.pg, b.qsa_scores, b.qsa_cells, b.qsa_ncells, mp, lr, T, b.att_ring.card, b.st);
                attn_part_lanes(b.qg, b.kc[l], b.vc[l], b.pg, lr, T, b.att_part, b.st, b.qsa_cells, b.qsa_ncells, b.att_ring.card);
                attn_finish(b.qg, b.att, b.att_ring, (const unsigned*) (b.ctl + 1), 128 + l, T, b.att_part, b.st);
                quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
                dense(L.wo, b.xq, b.bo_a, b, T);
            }
            ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.ctl + 1), call, b.st);
        });
        ++call;
        each([&](int, CardBuf& b, const CardW& w) { ffn_half(T, call, b, w, w.L[l], b.R, b.ctl, nullptr, false); });
        df2_tap_window(l, T);
        ++call;
    }
    head_rows_ = T;   // the window whose head mixer writes cb_[0]->mixed: h_post's row count (tap=<dir>, src/tap.hpp)
    each([&](int, CardBuf& b, const CardW& w) {
        hc_read(b.R, b.bo_f, b.inj_f, w.head_norm, w.head_down, w.head_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        dense(w.out, b.xq, b.head_logits, b, T);
        argmax(b.head_logits, w.v1 - w.v0, T, w.v0, b.best_v, b.best_i, b.am_keys, b.ring.err, b.st);
    });
}

}  // namespace fnx

namespace fnx {

#if FNX_DF2
// DFlash2 (df2_bridge.hpp): the drafter's card taps the window's rows after the FFN half of the tapped layers, inside the window's graph
void Engine::df2_tap_window(int l, int T) {
    if (!df2_ || df2_slot_[(size_t) l] < 0) return;
    CardBuf& b = *cb_[0];
    ck(cudaSetDevice(b.dev), "set");
    df2::Bridge::tap(b.R, b.bo_f, b.inj_f, T, df2_slot_[(size_t) l], df2_tapw_, (int64_t) df2::kTaps * df2::kNEmbd, b.st);
}

void Engine::df2_attach(df2::Bridge& br) {
    if (br.device() != cb_[0]->dev) throw std::runtime_error("df2_attach: the drafter is not on the first card");
    if (br.lanes() < (int) lanes_.size()) throw std::runtime_error("df2_attach: fewer drafters than lanes");
    if (br.tap_layers().size() != (size_t) df2::kTaps) throw std::runtime_error("df2_attach: the pack taps " + std::to_string(br.tap_layers().size()) + " layers, the engine expects " + std::to_string(df2::kTaps));
    df2_slot_.assign((size_t) NL, -1);
    for (size_t i = 0; i < br.tap_layers().size(); ++i) {
        const int l = br.tap_layers()[i];
        if (l < 0 || l >= NL - 1) throw std::runtime_error("df2_attach: tapped layer " + std::to_string(l) + " is outside the model");
        df2_slot_[(size_t) l] = (int) i;
    }
    ck(cudaSetDevice(cb_[0]->dev), "set");
    df2_tapw_ = dalloc<float>((size_t) MAXT * df2::kTaps * df2::kNEmbd);
    df2_lane_.assign((size_t) br.lanes(), Df2Lane{});
    df2_ = &br;
}
#else
void Engine::df2_tap_window(int, int) {}
void Engine::df2_attach(df2::Bridge&) { throw std::runtime_error("this engine was built without DFlash2"); }
#endif

void Engine::mtp_attach(const Mtp& mtp) {
    if (mtp.cards.size() != (size_t) NCARD) throw std::runtime_error("mtp_attach: the draft layer is not on every card");
    mtp_ = &mtp;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        const MtpCard& mc = mtp.cards[c];
        ck(cudaSetDevice(b.dev), "set");
        b.mtp_emb = dalloc<float>((size_t) MAXT * N);
        b.mtp_en = dalloc<float>((size_t) MAXT * N);
        b.mtp_e2 = dalloc<float>((size_t) MAXT * N);
        b.mtp_src = dalloc<float>((size_t) MAXT * D);
        b.mtp_hn = dalloc<float>((size_t) MAXT * D);
        b.mtp_h2 = dalloc<float>((size_t) MAXT * D);
        b.mtp_R = dalloc<float>((size_t) MAXT * D);
        b.mtp_kc = b.pool + (size_t) (KVP_SLOTS - 1) * kvp_slot(c);   // the draft layer: the pool's last slot
        b.mtp_vc = b.mtp_kc + kvp_rows_halves(c, kv_q8());
        b.lanes[0].mtp_ring = dalloc<uint16_t>((size_t) qsa_ring_rows() * 128);   // lanes after 0 carry theirs in their blocks
        b.mtp_qsa_ring = b.lanes[(size_t) cur_].mtp_ring;
        b.mtp_qsa_pooled = b.mtp_kc + 2 * kvp_rows_halves(c, kv_q8());
        b.mtp_logits = dalloc<float>((size_t) MAXT * std::max(1, mc.dv1 - mc.dv0));
        b.mtp_bv = dalloc<float>(MAXT);
        b.mtp_bi = dalloc<int>(MAXT);
        b.mtp_ctl = dalloc<int>(2);
        b.mtp_lctl = dalloc<int>(2 * MAXT);
        b.mtp_row_pos = dalloc<int>(MAXT);
        b.mtp_lane_rows = dalloc<const int*>((size_t) LANE_ROW_COLS * MAXT);
        b.mtp_pen_l = dalloc<int>((size_t) MAXT * (1 + 2 * PEN_CAP));
        b.mtp_pen_par_l = dalloc<float>((size_t) MAXT * 3);
        b.mtp_tk_v_l = dalloc<float>((size_t) MAXT * TOPK_N);
        b.mtp_tk_i_l = dalloc<int>((size_t) MAXT * TOPK_N);
        b.mtp_tk_err_l = dalloc<unsigned>(MAXT);
        b.mtp_pen = dalloc<int>(1 + 2 * PEN_CAP);
        b.mtp_pen_par = dalloc<float>(3);
        b.mtp_tk_v = dalloc<float>(TOPK_N);
        b.mtp_tk_i = dalloc<int>(TOPK_N);
        b.mtp_tk_err = dalloc<unsigned>(1);
        b.mtp_zero = dalloc<int>(1);
        ck(cudaMemset(b.mtp_zero, 0, 4), "mtp zero");
    }
    if (!h_.mtp_emb) {
        h_.mtp_emb = halloc<float>((size_t) MAXT * N);
        h_.mtp_ctl = halloc<int>(2);
        h_.mtp_lctl = halloc<int>(2 * MAXT);
        h_.mtp_row_pos = halloc<int>(MAXT);
        h_.mtp_pen_l = halloc<int>((size_t) MAXT * NCARD * (1 + 2 * PEN_CAP));
        h_.mtp_pen_par_l = halloc<float>((size_t) MAXT * 3);
        h_.mtp_tk_v_l = halloc<float>((size_t) MAXT * NCARD * TOPK_N);
        h_.mtp_tk_i_l = halloc<int>((size_t) MAXT * NCARD * TOPK_N);
        h_.mtp_tk_err_l = halloc<unsigned>((size_t) MAXT * NCARD);
        h_.mtp_pen = halloc<int>((size_t) NCARD * (1 + 2 * PEN_CAP));
        h_.mtp_pen_par = halloc<float>(3);
        h_.mtp_tk_v = halloc<float>((size_t) NCARD * TOPK_N);
        h_.mtp_tk_i = halloc<int>((size_t) NCARD * TOPK_N);
        h_.mtp_tk_err = halloc<unsigned>(NCARD);
    }
    draft_index_.assign((size_t) m_.vocab, -1);
    for (size_t i = 0; i < mtp.vocab.size(); ++i) draft_index_[(size_t) mtp.vocab[i]] = (int) i;
    // FNX_DYN_DRAFT: with a policy on the draft layer, the frame's buffers are made here (dyn_draft.hpp). Without one
    // this returns at once, and the draft layer is the fixed vocabulary file it always was.
    dd_attach();
    if (!h_.bv) {
        h_.bv = halloc<float>(NCARD * MAXT);
        h_.bi = halloc<int>(NCARD * MAXT);
        h_.err = halloc<unsigned>(NCARD);
    }
}

// one draft-layer window of T rows from b.mtp_src (rows of D) and b.mtp_emb (the tokens' embeddings), cells at
// mtp_ctl[0]: R = fc_hidden(rms(src) w) per stream + fc_embedding(rms(emb) w), then the layer as a main attention
// layer, then the final mixer and this card's draft head rows
void Engine::mtp_enqueue(int T) {
    const float eps = m_.eps;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        const MtpCard& mc = mtp_->cards[c];
        const LayerW& L = mc.L;
        ck(cudaSetDevice(b.dev), "set");
        rms_norm_rows(b.mtp_emb, mc.norm_emb, b.mtp_en, T, N, eps, b.st);
        quantize_q8_1(b.mtp_en, b.xq, N, T, b.st);
        dense(mc.fc_emb, b.xq, b.mtp_e2, b, T);
        rms_norm_rows(b.mtp_src, mc.norm_hid, b.mtp_hn, T, D, eps, b.st);
        quantize_q8_1(b.mtp_hn, b.xq, N, HC * T, b.st);
        for (int r0 = 0; r0 < HC * T; r0 += MAXT)   // every stream of every row through fc_hidden
            q8s_gemv(mc.fc_hid.s, N, N, (const uint8_t*) b.xq + (size_t) r0 * q8_1_bytes(N), b.mtp_h2 + (size_t) r0 * N, N,
                     std::min(MAXT, HC * T - r0), b.st);
        add_streams(b.mtp_h2, b.mtp_e2, b.mtp_R, T, b.st);
        hc_read(b.mtp_R, nullptr, nullptr, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T,
                b.st, b.xq);
        attention(T, b, w, L, b.mtp_kc, b.mtp_vc, b.mtp_ctl, b.mtp_qsa_ring, b.mtp_qsa_pooled, 128);
        ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.mtp_ctl + 1), 0, b.st);
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        ffn_half(T, 1, b, m_.cards[c], mtp_->cards[c].L, b.mtp_R, b.mtp_ctl, nullptr, false);
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const MtpCard& mc = mtp_->cards[c];
        ck(cudaSetDevice(b.dev), "set");
        hc_read(b.mtp_R, b.bo_f, b.inj_f, mc.mix_norm, mc.mix_down, mc.mix_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        dense(mc.head, b.xq, b.mtp_logits, b, T);
        penalize_row(b.mtp_logits + (size_t) (T - 1) * (mc.dv1 - mc.dv0), mc.dv1 - mc.dv0, b.mtp_pen, b.mtp_pen_par, b.st);
        argmax(b.mtp_logits, mc.dv1 - mc.dv0, T, mc.dv0, b.mtp_bv, b.mtp_bi, b.am_keys, b.ring.err, b.st);
    }
}


// The draft layer for several lanes in ONE window (Engine::draft_lanes): mtp_enqueue's layer, with the attention of enqueue_rows' batched windows for the draft
// layer's own K/V slot (each lane's rows at its cells on its pages). Greedy: no penalties, argmax of every row.
void Engine::mtp_enqueue_lanes(const std::vector<DraftReq>& reqs, int T) {
    const float eps = m_.eps;
    const int nl = (int) reqs.size(), mp = max_ctx_ / 4;
    std::vector<int> off((size_t) nl);
    for (int i = 0, o = 0; i < nl; ++i) off[(size_t) i] = o, o += reqs[(size_t) i].T;
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const CardW& w = m_.cards[c];
        const MtpCard& mc = mtp_->cards[c];
        const LayerW& L = mc.L;
        ck(cudaSetDevice(b.dev), "set");
        rms_norm_rows(b.mtp_emb, mc.norm_emb, b.mtp_en, T, N, eps, b.st);
        quantize_q8_1(b.mtp_en, b.xq, N, T, b.st);
        dense(mc.fc_emb, b.xq, b.mtp_e2, b, T);
        rms_norm_rows(b.mtp_src, mc.norm_hid, b.mtp_hn, T, D, eps, b.st);
        quantize_q8_1(b.mtp_hn, b.xq, N, HC * T, b.st);
        for (int r0 = 0; r0 < HC * T; r0 += MAXT)
            q8s_gemv(mc.fc_hid.s, N, N, (const uint8_t*) b.xq + (size_t) r0 * q8_1_bytes(N), b.mtp_h2 + (size_t) r0 * N, N, std::min(MAXT, HC * T - r0), b.st);
        add_streams(b.mtp_h2, b.mtp_e2, b.mtp_R, T, b.st);
        hc_read(b.mtp_R, nullptr, nullptr, L.hc_norm[0], L.hc_down[0], L.hc_up[0], L.hc_inj[0], eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        // the attention as a batched window does it, on the draft layer's slot of the pool
        if (!L.idx_wq) dense(L.idx_qk, b.xq, b.qsa_y, b, T);
        else qsa_proj(L.idx_wq, L.idx_wk, b.mixed, b.qsa_y, T, b.st);
        dense(L.wq, b.xq, b.qg, b, T);
        dense(L.wk, b.xq, b.k, b, T);
        dense(L.wv, b.xq, b.v, b, T);
        for (int i = 0; i < nl; ++i) {
            const LaneDev& LD = b.lanes[(size_t) reqs[(size_t) i].lane];
            KvPages pg = b.pg;
            pg.pt = LD.pt;
            const size_t r = (size_t) off[(size_t) i];
            const int k = reqs[(size_t) i].T;
            const int* lc = b.mtp_lctl + 2 * i;
            qsa_index(b.qsa_y + r * qsa_rows(), L.idx_qn, L.idx_kn, LD.mtp_ring, b.mtp_qsa_pooled, pg, b.qsa_q + r * 512, lc, k, eps, rope_of(LD.mrope), b.st);
            attn_prep(b.qg + r * NQH * 2 * HD, b.k + r * NKVH * HD, L.q_norm, L.k_norm, NQH, NKVH, lc, k, eps, rope_of(LD.mrope), b.st);
            kv_append(b.k + r * NKVH * HD, b.v + r * NKVH * HD, b.mtp_kc, b.mtp_vc, pg, b.att_ring.card, k, lc, b.st);
        }
        const LaneRows lr{b.mtp_lane_rows, b.mtp_lane_rows + MAXT};
        qsa_select_lanes(b.qsa_q, b.mtp_qsa_pooled, b.pg, b.qsa_scores, b.qsa_cells, b.qsa_ncells, mp, lr, T, b.att_ring.card, b.st);
        attn_part_lanes(b.qg, b.mtp_kc, b.mtp_vc, b.pg, lr, T, b.att_part, b.st, b.qsa_cells, b.qsa_ncells, b.att_ring.card);
        attn_finish(b.qg, b.att, b.att_ring, (const unsigned*) (b.mtp_ctl + 1), 128, T, b.att_part, b.st);
        quantize_q8_1(b.att, b.xq, w.nq * HD, T, b.st);
        dense(L.wo, b.xq, b.bo_a, b, T);
        ring_sum(b.ring, b.bo_a, T, (const unsigned*) (b.mtp_ctl + 1), 0, b.st);
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        ck(cudaSetDevice(b.dev), "set");
        ffn_half(T, 1, b, m_.cards[c], mtp_->cards[c].L, b.mtp_R, b.mtp_ctl, nullptr, false);
    }
    for (int c = 0; c < NCARD; ++c) {
        CardBuf& b = *cb_[c];
        const MtpCard& mc = mtp_->cards[c];
        ck(cudaSetDevice(b.dev), "set");
        hc_read(b.mtp_R, b.bo_f, b.inj_f, mc.mix_norm, mc.mix_down, mc.mix_up, nullptr, eps, b.mixed, b.inj_a, b.hcs, b.ring.err, T, b.st, b.xq);
        dense(mc.head, b.xq, b.mtp_logits, b, T);
        const int nv = mc.dv1 - mc.dv0;
        for (int i = 0; i < nl; ++i)   // each lane's last row, penalized as draft() does before the argmax
            if (reqs[(size_t) i].pen)
                penalize_row(b.mtp_logits + (size_t) (off[(size_t) i] + reqs[(size_t) i].T - 1) * nv, nv, b.mtp_pen_l + (size_t) i * (1 + 2 * PEN_CAP),
                             b.mtp_pen_par_l + 3 * i, b.st);
        argmax(b.mtp_logits, mc.dv1 - mc.dv0, T, mc.dv0, b.mtp_bv, b.mtp_bi, b.am_keys, b.ring.err, b.st);
        for (int i = 0; i < nl; ++i)   // and the candidates of the lanes that sample their drafts
            if (reqs[(size_t) i].cands && nv > 0) {
                ck(cudaMemsetAsync(b.mtp_tk_err_l + i, 0, 4, b.st), "draft top err");
                fnx::top_tokens(b.mtp_logits + (size_t) (off[(size_t) i] + reqs[(size_t) i].T - 1) * nv, nv, 1, mc.dv0, b.mtp_zero, b.mtp_zero, b.mtp_zero, 0,
                                b.mtp_pen_par_l + 3 * i, b.mtp_tk_v_l + (size_t) i * TOPK_N, b.mtp_tk_i_l + (size_t) i * TOPK_N, b.mtp_tk_err_l + i, b.st);
            }
    }
}

}  // namespace fnx
